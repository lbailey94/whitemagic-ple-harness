#!/usr/bin/env python3
"""Batch runner over PLE tasks directory across one or more models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked as `python3 scripts/run_dev29.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from harness.config import HarnessConfig, ModelEndpoint
from harness.runner import HarnessRunner, HttpZdrModelAdapter, MockModelAdapter


def discover_tasks(tasks_dir: Path) -> list[tuple[dict[str, Any], Path]]:
    """Discover task JSON definitions in sorted order."""
    if not tasks_dir.exists():
        raise FileNotFoundError(f"Tasks directory does not exist: {tasks_dir}")
    discovered: list[tuple[dict[str, Any], Path]] = []

    for entry in sorted(tasks_dir.iterdir()):
        if entry.is_file() and entry.suffix == ".json":
            spec = json.loads(entry.read_text(encoding="utf-8"))
            spec.setdefault("task_id", entry.stem)
            discovered.append((spec, tasks_dir))
        elif entry.is_dir():
            task_file = entry / "task.json"
            if task_file.is_file():
                spec = json.loads(task_file.read_text(encoding="utf-8"))
                spec.setdefault("task_id", entry.name)
                discovered.append((spec, entry))
    return discovered


def load_config(config_path: Path | None, mock: bool, models: list[str]) -> HarnessConfig:
    if config_path is not None:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        endpoints = {
            k: ModelEndpoint(**v) for k, v in raw.get("endpoints", {}).items()
        }
        return HarnessConfig(
            enforce_zdr=bool(raw.get("enforce_zdr", True)),
            max_usd_per_task=float(raw.get("max_usd_per_task", 1.50)),
            max_usd_total=float(raw.get("max_usd_total", 40.00)),
            max_tokens_per_task=int(raw.get("max_tokens_per_task", 250_000)),
            max_tokens_total=int(raw.get("max_tokens_total", 6_000_000)),
            max_context_tokens=int(raw.get("max_context_tokens", 32_000)),
            endpoints=endpoints,
        )

    if mock:
        cfg = HarnessConfig.default_mock_config()
        for m in models:
            if m != "pareto" and m not in cfg.endpoints:
                tier = "frontier" if "frontier" in m or "pro" in m else "fast"
                cfg.endpoints[m] = ModelEndpoint(
                    name=m,
                    provider="mock",
                    base_url=f"mock://{m}",
                    model_id=m,
                    tier=tier,
                    input_cost_per_1m=1.25 if tier == "frontier" else 0.10,
                    output_cost_per_1m=5.00 if tier == "frontier" else 0.40,
                    zdr_verified=True,
                )
        cfg.validate()
        return cfg

    # Live ZDR defaults (Gemini ZDR REST endpoints, requiring env API keys)
    endpoints: dict[str, ModelEndpoint] = {}
    for idx, m in enumerate(models):
        if m == "pareto":
            continue
        tier = "frontier" if ("pro" in m or "frontier" in m or idx > 0) else "fast"
        endpoints[m] = ModelEndpoint(
            name=m,
            provider="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta",
            model_id=m,
            tier=tier,
            input_cost_per_1m=1.25 if tier == "frontier" else 0.15,
            output_cost_per_1m=10.00 if tier == "frontier" else 0.60,
            zdr_verified=True,
            api_key_env="PLE_FRONTIER_API_KEY" if tier == "frontier" else "PLE_FAST_API_KEY",
        )
    cfg = HarnessConfig(enforce_zdr=True, endpoints=endpoints)
    cfg.validate()
    return cfg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run PLE benchmark tasks across configured models.")
    parser.add_argument("--tasks-dir", type=Path, required=True, help="Directory of task JSON specs.")
    parser.add_argument(
        "--models",
        type=str,
        default="fast-mock,frontier-mock",
        help="Comma-separated model names (or 'pareto' for dynamic dual-model routing).",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for checkpoints & receipts.")
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON HarnessConfig file.")
    parser.add_argument("--mock", action="store_true", help="Use deterministic offline MockModelAdapter.")
    parser.add_argument("--resume", action="store_true", help="Resume completed/in-progress task checkpoints.")
    parser.add_argument(
        "--ablation-mode",
        choices=("baseline", "waterfall_v3", "full_pareto_verified"),
        default="full_pareto_verified",
    )
    parser.add_argument("--max-tasks", type=int, default=0, help="Optional limit on number of tasks (0 = all).")
    args = parser.parse_args(argv)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not models:
        raise ValueError("At least one model must be specified via --models.")

    tasks = discover_tasks(args.tasks_dir)
    if args.max_tasks > 0:
        tasks = tasks[: args.max_tasks]
    if not tasks:
        raise ValueError(f"No task JSON specs found in {args.tasks_dir}")

    cfg = load_config(args.config, mock=args.mock, models=models)
    adapter = MockModelAdapter() if args.mock else HttpZdrModelAdapter(enforce_zdr=cfg.enforce_zdr)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_summaries: list[dict[str, Any]] = []

    for model_name in models:
        model_dir = args.output_dir / model_name.replace("/", "_")
        runner = HarnessRunner(
            config=cfg,
            adapter=adapter,
            output_dir=model_dir,
            ablation_mode=args.ablation_mode,
        )
        preferred = None if model_name == "pareto" else model_name
        results = []
        for spec, ws_dir in tasks:
            res = runner.run_task(
                task_spec=spec,
                workspace_dir=ws_dir,
                preferred_model=preferred,
                resume=args.resume,
            )
            results.append(res.to_dict())

        n = len(results)
        mean_reward = round(sum(r["reward"] for r in results) / n, 6)
        mean_cost = round(sum(r["cost_usd"] for r in results) / n, 8)
        total_cost = round(sum(r["cost_usd"] for r in results), 8)
        pass_rate = round(sum(1 for r in results if r["passed"]) / n, 4)

        summary = {
            "model": model_name,
            "ablation_mode": args.ablation_mode,
            "task_count": n,
            "mean_reward": mean_reward,
            "mean_cost_usd": mean_cost,
            "total_cost_usd": total_cost,
            "pass_rate": pass_rate,
            "tasks": [
                {
                    "task_id": r["task_id"],
                    "discipline": r["discipline"],
                    "reward": r["reward"],
                    "passed": r["passed"],
                    "verdict": r["verdict"],
                    "cost_usd": r["cost_usd"],
                    "iterations": r["iterations"],
                    "receipt_sha256": r["receipt"]["receipt_sha256"],
                }
                for r in results
            ],
        }
        (model_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        all_summaries.append(summary)

    print(json.dumps({"runs": [{"model": s["model"], "mean_reward": s["mean_reward"], "mean_cost_usd": s["mean_cost_usd"], "pass_rate": s["pass_rate"]} for s in all_summaries]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
