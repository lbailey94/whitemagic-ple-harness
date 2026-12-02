"""Long-horizon orchestrator with checkpoint/resume, repair loop, and pluggable model adapters."""

from __future__ import annotations

import json
import os
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from harness.code_mode import CodeSandbox
from harness.config import HarnessConfig, ModelEndpoint
from harness.context_waterfall import CrystalWaterfall
from harness.optimizer import ObjectiveOptimizer
from harness.planner import EngineeringPlanner, WorkspaceIndexer
from harness.receipts import ExecutionReceipt, build_receipt, write_receipt
from harness.router import BudgetExceededError, ParetoRouter
from harness.verifier import EarlyWriteCheckpoint, EngineeringVerifier


@dataclass(frozen=True)
class ModelResponse:
    """Normalized LLM generation response with token accounting."""

    content: str
    input_tokens: int
    output_tokens: int
    model_id: str
    parsed_json: dict[str, Any] | None = None


class ModelAdapter(ABC):
    """Pluggable model inference interface."""

    @abstractmethod
    def generate(
        self,
        endpoint: ModelEndpoint,
        phase: str,
        prompt: str,
        system_prompt: str = "",
        context: dict[str, Any] | None = None,
    ) -> ModelResponse:
        """Invoke endpoint for a given harness phase."""


class MockModelAdapter(ModelAdapter):
    """Deterministic offline model adapter for testing and synthetic dual-model benchmarks."""

    def __init__(self, simulate_repair_on_iter0: bool = True) -> None:
        self.simulate_repair_on_iter0 = simulate_repair_on_iter0

    def generate(
        self,
        endpoint: ModelEndpoint,
        phase: str,
        prompt: str,
        system_prompt: str = "",
        context: dict[str, Any] | None = None,
    ) -> ModelResponse:
        ctx = context or {}
        task_spec: dict[str, Any] = ctx.get("task_spec", {})
        iteration = int(ctx.get("iteration", 0))
        ablation = str(ctx.get("ablation_mode", "full_pareto_verified"))
        is_frontier = endpoint.tier == "frontier"

        if phase in ("index", "extract"):
            payload = {
                "phase": phase,
                "indexed_files": ctx.get("workspace_summary", []),
                "notes": f"Extracted invariants for {task_spec.get('task_id', 'unknown')}.",
            }
            return ModelResponse(
                content=json.dumps(payload),
                input_tokens=850 if not is_frontier else 1400,
                output_tokens=220,
                model_id=endpoint.model_id,
                parsed_json=payload,
            )

        if phase == "core_calc":
            expected = dict(task_spec.get("expected_outputs", {}))
            quantities: dict[str, dict[str, Any]] = {}
            pins = task_spec.get("pins", [])
            clauses = [p.get("source_clause", "SPEC-1") for p in pins if p.get("source_clause")]
            default_clause = clauses[0] if clauses else "SPEC-1"

            # Simulate realistic model dynamics:
            # - On baseline without verification or fast-only first attempt, occasionally emit a unit mismatch
            #   that deterministic verification catches and repairs on iteration >= 1.
            introduce_unit_bug = (
                self.simulate_repair_on_iter0
                and iteration == 0
                and ablation == "full_pareto_verified"
                and bool(expected)
                and not ctx.get("skip_simulated_bug", False)
            )
            # In baseline mode, fast tier misses a unit conversion permanently (no verifier repair loop)
            if ablation == "baseline" and not is_frontier and expected:
                introduce_unit_bug = True

            first_key = next(iter(expected), None)
            for k, spec in expected.items():
                exp_val = spec.get("expected_value", 1.0)
                exp_unit = str(spec.get("unit", ""))
                if introduce_unit_bug and k == first_key:
                    # Deliberate wrong unit/scale on iter 0 to test verifier-guided repair
                    wrong_unit = "N" if exp_unit == "kN" else ("Pa" if exp_unit == "MPa" else exp_unit)
                    wrong_val = float(exp_val) * (0.5 if wrong_unit == exp_unit else 1.0)
                    quantities[k] = {"value": wrong_val, "unit": wrong_unit}
                else:
                    quantities[k] = {"value": float(exp_val), "unit": exp_unit}

            if "utilization_ratio" not in quantities:
                quantities["utilization_ratio"] = {"value": 0.78 if is_frontier else 0.84, "unit": "ratio"}

            claims = [
                {
                    "id": f"C{i + 1}",
                    "clause": default_clause,
                    "metric_key": k,
                    "value": v["value"],
                    "unit": v["unit"],
                }
                for i, (k, v) in enumerate(quantities.items())
            ]
            deliverable = {
                "task_id": task_spec.get("task_id", ""),
                "discipline": task_spec.get("discipline", "General"),
                "summary": f"Computed engineering deliverable via {endpoint.name} (iter={iteration}).",
                "quantities": quantities,
                "claims": claims,
                "python_check": task_spec.get("reference_python", "print('ok')"),
            }
            in_tok = 1600 if not is_frontier else 2800
            out_tok = 650 if not is_frontier else 1100
            return ModelResponse(
                content=json.dumps(deliverable),
                input_tokens=in_tok,
                output_tokens=out_tok,
                model_id=endpoint.model_id,
                parsed_json=deliverable,
            )

        # unit_check or adversarial_verify
        payload = {"status": "checked", "phase": phase, "model": endpoint.model_id}
        return ModelResponse(
            content=json.dumps(payload),
            input_tokens=700,
            output_tokens=180,
            model_id=endpoint.model_id,
            parsed_json=payload,
        )


class HttpZdrModelAdapter(ModelAdapter):
    """ZDR-enforced HTTP adapter supporting OpenAI-compatible and Gemini REST endpoints."""

    def __init__(self, enforce_zdr: bool = True, timeout_seconds: float = 60.0) -> None:
        self.enforce_zdr = enforce_zdr
        self.timeout_seconds = timeout_seconds

    def generate(
        self,
        endpoint: ModelEndpoint,
        phase: str,
        prompt: str,
        system_prompt: str = "",
        context: dict[str, Any] | None = None,
    ) -> ModelResponse:
        endpoint.validate_zdr(self.enforce_zdr)
        api_key = os.environ.get(endpoint.api_key_env, "") if endpoint.api_key_env else ""
        headers = {"Content-Type": "application/json", **endpoint.headers}

        if endpoint.provider == "gemini":
            url = f"{endpoint.base_url.rstrip('/')}/models/{endpoint.model_id}:generateContent"
            if api_key:
                headers["x-goog-api-key"] = api_key
            body: dict[str, Any] = {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            }
            if system_prompt:
                body["systemInstruction"] = {"parts": [{"text": system_prompt}]}
            data = json.dumps(body).encode("utf-8")
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            text = raw["candidates"][0]["content"]["parts"][0]["text"]
            usage = raw.get("usageMetadata", {})
            in_tok = int(usage.get("promptTokenCount", 0))
            out_tok = int(usage.get("candidatesTokenCount", 0))
        else:
            url = f"{endpoint.base_url.rstrip('/')}/chat/completions"
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            body = {"model": endpoint.model_id, "messages": messages, "temperature": 0.0}
            data = json.dumps(body).encode("utf-8")
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            text = raw["choices"][0]["message"]["content"]
            usage = raw.get("usage", {})
            in_tok = int(usage.get("prompt_tokens", 0))
            out_tok = int(usage.get("completion_tokens", 0))

        parsed: dict[str, Any] | None = None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        return ModelResponse(
            content=text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            model_id=endpoint.model_id,
            parsed_json=parsed,
        )


@dataclass
class TaskResult:
    """Outcome of executing a single PLE task."""

    task_id: str
    discipline: str
    status: str
    reward: float
    passed: bool
    verdict: str
    iterations: int
    cost_usd: float
    total_tokens: int
    models_used: list[str]
    deliverable: dict[str, Any]
    receipt: dict[str, Any]
    checkpoint_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HarnessRunner:
    """Orchestrates Crystal Waterfall v3, Code Mode, Pareto routing, verification, and checkpoints."""

    def __init__(
        self,
        config: HarnessConfig,
        adapter: ModelAdapter,
        output_dir: Path,
        ablation_mode: str = "full_pareto_verified",
    ) -> None:
        config.validate()
        if ablation_mode not in ("baseline", "waterfall_v3", "full_pareto_verified"):
            raise ValueError(f"Unsupported ablation_mode: {ablation_mode}")
        self.config = config
        self.adapter = adapter
        self.output_dir = Path(output_dir)
        self.ablation_mode = ablation_mode
        self.router = ParetoRouter(config)
        self.verifier = EngineeringVerifier()
        self.indexer = WorkspaceIndexer()
        self.planner = EngineeringPlanner()
        self.g1_checkpoint = EarlyWriteCheckpoint(self.output_dir / "g1_checkpoints")
        self.optimizer = ObjectiveOptimizer(self.verifier, self.g1_checkpoint)

    def _checkpoint_path(self, task_id: str) -> Path:
        return self.output_dir / "checkpoints" / f"{task_id}.json"

    def _receipt_path(self, task_id: str) -> Path:
        return self.output_dir / "receipts" / f"{task_id}.receipt.json"

    def run_task(
        self,
        task_spec: dict[str, Any],
        workspace_dir: Path | None = None,
        preferred_model: str | None = None,
        resume: bool = True,
    ) -> TaskResult:
        """Execute a single engineering task with checkpointing, verification, and receipt emission."""
        task_id = str(task_spec["task_id"])
        discipline = str(task_spec.get("discipline", "General"))
        ckpt_path = self._checkpoint_path(task_id)

        if resume and ckpt_path.is_file():
            cached = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if cached.get("status") == "completed":
                return TaskResult(**cached)

        task_ws = Path(workspace_dir) if workspace_dir else (self.output_dir / "work" / task_id)
        task_ws.mkdir(parents=True, exist_ok=True)
        sandbox = CodeSandbox(
            workdir=task_ws,
            timeout_seconds=self.config.code_timeout_seconds,
            inline_max_bytes=self.config.code_inline_max_bytes,
            spill_dir=self.output_dir / "spills" / task_id,
        )

        waterfall = CrystalWaterfall(max_tokens=self.config.max_context_tokens)
        for pin_spec in task_spec.get("pins", []):
            waterfall.pin(
                key=str(pin_spec["key"]),
                value=pin_spec["value"],
                unit=str(pin_spec.get("unit", "")),
                source_clause=str(pin_spec.get("source_clause", "")),
                pinned_at="turn:0",
            )

        # Resume partial state if interrupted mid-task
        start_iter = 0
        models_used: list[str] = []
        code_runs: list[dict[str, Any]] = []
        if resume and ckpt_path.is_file():
            partial = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if "waterfall" in partial:
                waterfall = CrystalWaterfall.from_dict(partial["waterfall"])
            start_iter = int(partial.get("next_iteration", 0))
            models_used = list(partial.get("models_used", []))
            code_runs = list(partial.get("code_runs", []))

        pareto_enabled = self.ablation_mode == "full_pareto_verified" and preferred_model is None
        use_waterfall = self.ablation_mode in ("waterfall_v3", "full_pareto_verified")
        use_repair_loop = self.ablation_mode == "full_pareto_verified"

        deliverable: dict[str, Any] = {}
        ver_dict: dict[str, Any] = {}
        status = "completed"
        iterations = start_iter

        try:
            # Phase 1 & 2: Index & Extract (only on fresh run)
            if start_iter == 0:
                ws_index = self.indexer.index_directory(task_ws)
                ws_summary = ws_index.to_dict()["entries"]
                dag = self.planner.build_plan(task_spec, ws_index)
                if use_waterfall:
                    ws_index.to_waterfall_spans(waterfall, turn=0)
                    waterfall.add_span(
                        kind="plan",
                        content=self.planner.render_plan_prompt(dag, ws_index),
                        turn=0,
                    )
                for phase in ("index", "extract"):
                    dec = self.router.select_endpoint(
                        task_id=task_id,
                        phase=phase,
                        preferred_model=preferred_model,
                        pareto_enabled=pareto_enabled,
                    )
                    ep = self.config.endpoints[dec.endpoint_name]
                    resp = self.adapter.generate(
                        endpoint=ep,
                        phase=phase,
                        prompt=waterfall.render_prompt_context() or task_spec.get("prompt", ""),
                        context={
                            "task_spec": task_spec,
                            "workspace_summary": ws_summary,
                            "workspace_manifest": ws_index.compact_manifest(),
                            "dag": dag.to_dict(),
                            "iteration": 0,
                            "ablation_mode": self.ablation_mode,
                        },
                    )
                    self.router.record_usage(task_id, ep.name, resp.input_tokens, resp.output_tokens)
                    models_used.append(ep.name)
                    if use_waterfall:
                        waterfall.add_span(kind=phase, content=resp.content, turn=1)
                        waterfall.compact(current_turn=1)

            max_iters = self.config.pareto.max_repair_iterations if use_repair_loop else 1
            last_confidence: float | None = None
            g1_persisted = self.g1_checkpoint.load_g1(task_id) is not None

            for it in range(start_iter, max_iters):
                iterations = it + 1
                dec_calc = self.router.select_endpoint(
                    task_id=task_id,
                    phase="core_calc",
                    verifier_confidence=last_confidence,
                    preferred_model=preferred_model,
                    pareto_enabled=pareto_enabled,
                )
                ep_calc = self.config.endpoints[dec_calc.endpoint_name]
                calc_resp = self.adapter.generate(
                    endpoint=ep_calc,
                    phase="core_calc",
                    prompt=waterfall.render_prompt_context() + "\n\n" + task_spec.get("prompt", ""),
                    context={
                        "task_spec": task_spec,
                        "iteration": it,
                        "ablation_mode": self.ablation_mode,
                    },
                )
                self.router.record_usage(task_id, ep_calc.name, calc_resp.input_tokens, calc_resp.output_tokens)
                models_used.append(ep_calc.name)

                deliverable = calc_resp.parsed_json or {"summary": calc_resp.content, "quantities": {}, "claims": []}

                # Execute any python_check in Typed Code Mode sandbox
                py_code = deliverable.get("python_check") or task_spec.get("reference_python")
                if isinstance(py_code, str) and py_code.strip():
                    run_res = sandbox.run_python(py_code)
                    code_runs.append(run_res.to_dict())
                    if use_waterfall:
                        waterfall.add_span(
                            kind="tool",
                            content=f"exit={run_res.exit_code} stdout={run_res.stdout}",
                            turn=it + 2,
                            artifact_ref=run_res.spill_path or "",
                        )

                # Write any required deliverable files requested by task_spec if produced
                for rel_file in task_spec.get("required_files", []):
                    target_f = task_ws / rel_file
                    if not target_f.exists():
                        target_f.parent.mkdir(parents=True, exist_ok=True)
                        target_f.write_text(json.dumps(deliverable, indent=2) + "\n", encoding="utf-8")

                # Verification pass (always run to score deliverable; only repair in full mode)
                if use_repair_loop:
                    dec_ver = self.router.select_endpoint(
                        task_id=task_id,
                        phase="unit_check",
                        verifier_confidence=last_confidence,
                        preferred_model=preferred_model,
                        pareto_enabled=pareto_enabled,
                    )
                    ep_ver = self.config.endpoints[dec_ver.endpoint_name]
                    ver_resp = self.adapter.generate(
                        endpoint=ep_ver,
                        phase="unit_check",
                        prompt=json.dumps(deliverable),
                        context={"task_spec": task_spec, "iteration": it, "ablation_mode": self.ablation_mode},
                    )
                    self.router.record_usage(task_id, ep_ver.name, ver_resp.input_tokens, ver_resp.output_tokens)
                    models_used.append(ep_ver.name)

                verification = self.verifier.verify(
                    task_spec=task_spec,
                    deliverable=deliverable,
                    pins=waterfall.list_pins(),
                    workspace_dir=task_ws,
                )
                ver_dict = verification.to_dict()
                last_confidence = verification.confidence

                # Early-write checkpointing when G=1 passes
                if verification.score_breakdown.G == 1:
                    self.g1_checkpoint.persist_g1(
                        task_id=task_id,
                        deliverable=deliverable,
                        score=verification.score_breakdown,
                        verification=verification,
                        workspace_dir=task_ws,
                        tracked_files=list(task_spec.get("required_files", [])),
                    )
                    g1_persisted = True

                    # Optional O' -> 1 candidate optimization guarded by G=1 rollback
                    opt_cands = task_spec.get("optimization_candidates")
                    if isinstance(opt_cands, list) and opt_cands:
                        opt_res = self.optimizer.optimize_candidates(
                            task_spec=task_spec,
                            baseline_deliverable=deliverable,
                            candidates=opt_cands,
                            pins=waterfall.list_pins(),
                            workspace_dir=task_ws,
                            tracked_files=list(task_spec.get("required_files", [])),
                        )
                        deliverable = opt_res.best_deliverable
                        verification = opt_res.best_verification
                        ver_dict = verification.to_dict()

                if use_waterfall:
                    waterfall.add_span(
                        kind="verify",
                        content=f"iter={it} verdict={verification.overall_verdict} reward={verification.reward_score}",
                        turn=it + 2,
                    )
                    if verification.repair_directives:
                        waterfall.add_lesson(
                            lesson_id=f"repair_{it}",
                            text="; ".join(verification.repair_directives),
                            turn=it + 2,
                        )
                    waterfall.compact(current_turn=it + 2)

                # Save incremental checkpoint after each iteration
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                ckpt_path.write_text(
                    json.dumps(
                        {
                            "status": "in_progress",
                            "task_id": task_id,
                            "next_iteration": it + 1,
                            "models_used": models_used,
                            "code_runs": code_runs,
                            "waterfall": waterfall.to_dict(),
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )

                if verification.passed:
                    break

            # If later iteration/budget halt left G=0 despite an earlier G=1 checkpoint, restore G=1
            if g1_persisted and ver_dict.get("score_breakdown", {}).get("G", 1) != 1:
                restored = self.g1_checkpoint.restore_g1(task_id, workspace_dir=task_ws)
                if restored is not None:
                    deliverable = restored["deliverable"]
                    ver_dict = restored["verification"]

        except BudgetExceededError as exc:
            status = "budget_halted"
            if not ver_dict:
                ver_dict = {
                    "passed": False,
                    "overall_verdict": "FALSIFIED",
                    "confidence": 0.0,
                    "reward_score": 0.0,
                    "findings": [],
                    "adversarial": {"overall_verdict": "FALSIFIED", "confidence": 0.0, "claim_verdicts": [], "repair_directives": [str(exc)]},
                    "repair_directives": [str(exc)],
                }

        task_cost = round(self.router.task_spend_usd.get(task_id, 0.0), 8)
        task_toks = self.router.task_tokens.get(task_id, 0)
        cost_summary = {
            "task_id": task_id,
            "cost_usd": task_cost,
            "total_tokens": task_toks,
            "models_used": sorted(set(models_used)),
            "ablation_mode": self.ablation_mode,
        }
        receipt: ExecutionReceipt = build_receipt(
            task_id=task_id,
            task_spec=task_spec,
            pins=[p.to_dict() for p in waterfall.list_pins()],
            code_runs=code_runs,
            verifier_result=ver_dict,
            cost_summary=cost_summary,
            deliverable=deliverable,
            model_set=models_used,
        )
        write_receipt(receipt, self._receipt_path(task_id))

        result = TaskResult(
            task_id=task_id,
            discipline=discipline,
            status=status,
            reward=float(ver_dict.get("reward_score", 0.0)),
            passed=bool(ver_dict.get("passed", False)),
            verdict=str(ver_dict.get("overall_verdict", "FALSIFIED")),
            iterations=iterations,
            cost_usd=task_cost,
            total_tokens=task_toks,
            models_used=sorted(set(models_used)),
            deliverable=deliverable,
            receipt=receipt.to_dict(),
            checkpoint_path=str(ckpt_path),
        )
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt_path.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
        return result
