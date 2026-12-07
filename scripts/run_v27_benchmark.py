#!/usr/bin/env python3
# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Stage, preflight, execute, and summarize the 29-task PLE v2.7 benchmark.

Supports two execution modes without mutating the tracked repository config:
  - ``gemini-4-hydrogen``: official Google-sponsored ``submission.yaml`` via
    ``MODEL_PROXY_URL`` / ``MODEL_PROXY_KEY``.
  - ``colab``: stages an ephemeral ``openai-compatible/`` entry via
    ``scripts/prep_local_entry.py``, verifies ``--model-base-url`` health, and
    runs ``eval/run.py`` with ``--no-export`` unless ``--allow-export`` is set.

Also supports ``--dry-run`` (0.00 CU planning), ``--regrade <run_dir>``, and
``--summarize-only <run_dir>`` for offline post-hoc extraction of ``p``, ``G``,
``O'``, token cache hit rate, USD cost, and Compute Units (CU).
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Callable, Mapping
import urllib.error
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.prep_local_entry import (  # noqa: E402
    DEFAULT_MODEL as DEFAULT_COLAB_MODEL,
    DEFAULT_OUT_DIR as DEFAULT_STAGING_DIR,
    _is_within,
    _load_submission_yaml,
    stage_local_entry,
)

DEFAULT_PLE_REPO = REPO_ROOT.parent / "google-research-ple"
DEFAULT_COLAB_BASE_URL = "http://localhost:4000/v1"

CSV_COLUMNS = (
    "task_id",
    "domain",
    "grading",
    "status",
    "measured",
    "score",
    "reward",
    "p",
    "G",
    "O_prime",
    "exec_status",
    "seconds",
    "input_tokens",
    "cache_tokens",
    "output_tokens",
    "cache_hit_pct",
    "cost_usd",
    "cu",
    "trial",
)


@dataclass(frozen=True)
class RateConfig:
    """Pricing, Compute Unit (CU), and optional estimation assumptions."""

    input_usd_per_1m: float | None = None
    cache_usd_per_1m: float | None = None
    output_usd_per_1m: float | None = None
    cu_rate_per_gpu_hr: float | None = None
    cu_per_1m_input: float | None = None
    cu_per_1m_cache: float | None = None
    cu_per_1m_output: float | None = None
    est_input_tokens_per_task: int | None = None
    est_cache_tokens_per_task: int | None = None
    est_output_tokens_per_task: int | None = None
    est_seconds_per_task: float | None = None

    @property
    def usd_configured(self) -> bool:
        return any(
            v is not None
            for v in (
                self.input_usd_per_1m,
                self.cache_usd_per_1m,
                self.output_usd_per_1m,
            )
        )

    @property
    def cu_configured(self) -> bool:
        return any(
            v is not None
            for v in (
                self.cu_rate_per_gpu_hr,
                self.cu_per_1m_input,
                self.cu_per_1m_cache,
                self.cu_per_1m_output,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _finite_float(value: Any) -> float | None:
    """Return finite float or None for missing/boolean/non-finite inputs."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _nonneg_int(value: Any) -> int:
    """Coerce numeric value to a non-negative integer."""
    num = _finite_float(value)
    if num is None:
        return 0
    return max(0, int(round(num)))


def _parse_dev_set_fallback(text: str) -> dict[str, Any]:
    """Minimal fallback parser for `eval/dev_set.yaml` if PyYAML is absent."""
    tasks: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("- id:"):
            if current is not None:
                tasks.append(current)
            current = {"id": stripped.split(":", 1)[1].strip()}
        elif current is not None and ":" in stripped:
            key, val = stripped.split(":", 1)
            key = key.strip()
            val = val.strip()
            if val.startswith("[") and val.endswith("]"):
                items = [x.strip().strip("'\"") for x in val[1:-1].split(",") if x.strip()]
                current[key] = items
            elif val in ("true", "True"):
                current[key] = True
            elif val in ("false", "False"):
                current[key] = False
            elif val.isdigit():
                current[key] = int(val)
            else:
                current[key] = val.strip("'\"")
    if current is not None:
        tasks.append(current)
    return {"tasks": tasks}


def load_dev_set(ple_repo: Path) -> list[dict[str, Any]]:
    """Load and validate task metadata from `<ple_repo>/eval/dev_set.yaml`."""
    dev_set_path = ple_repo / "eval" / "dev_set.yaml"
    if not dev_set_path.is_file():
        raise FileNotFoundError(f"Missing dev_set.yaml at {dev_set_path}")
    text = dev_set_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text)
    except ImportError:
        loaded = _parse_dev_set_fallback(text)

    if not isinstance(loaded, dict) or not isinstance(loaded.get("tasks"), list):
        raise ValueError(f"Invalid dev_set.yaml structure in {dev_set_path}")

    tasks: list[dict[str, Any]] = []
    for entry in loaded["tasks"]:
        if not isinstance(entry, dict) or not entry.get("id"):
            continue
        tasks.append({
            "id": str(entry["id"]),
            "title": str(entry.get("title") or ""),
            "domain": str(entry.get("domain") or ""),
            "grading": str(entry.get("grading") or ""),
            "time_limit_min": int(entry.get("time_limit_min") or 360),
            "deliverables": list(entry.get("deliverables") or []),
            "final_message": bool(entry.get("final_message", False)),
            "sha256": str(entry.get("sha256") or ""),
        })
    if not tasks:
        raise ValueError(f"No tasks discovered in {dev_set_path}")
    return tasks


def select_tasks(
    all_tasks: list[dict[str, Any]],
    tasks_arg: str | None,
) -> list[dict[str, Any]]:
    """Filter dev_set tasks by comma-separated `--tasks`, preserving dev_set order."""
    if tasks_arg is None:
        return list(all_tasks)
    requested = [part.strip() for part in tasks_arg.split(",") if part.strip()]
    if not requested:
        raise ValueError("--tasks was provided but no task IDs were specified")
    by_id = {task["id"]: task for task in all_tasks}
    unknown = [tid for tid in requested if tid not in by_id]
    if unknown:
        raise ValueError(f"Unknown task ID(s) not in dev_set.yaml: {', '.join(unknown)}")
    seen: set[str] = set()
    ordered: list[dict[str, Any]] = []
    for tid in requested:
        if tid not in seen:
            seen.add(tid)
            ordered.append(by_id[tid])
    return ordered


def load_merged_env(
    env_file: Path | None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Merge process environment with optional `--env-file` NAME=value pairs."""
    merged = dict(os.environ if base_env is None else base_env)
    if env_file is None:
        return merged
    if not env_file.is_file():
        raise FileNotFoundError(f"Missing --env-file: {env_file}")
    text = env_file.read_text(encoding="utf-8-sig")
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[7:].strip()
        if "=" not in stripped:
            raise ValueError(f"{env_file}:{line_no}: expected NAME=value")
        key, raw_val = stripped.split("=", 1)
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(f"{env_file}:{line_no}: invalid env key {key!r}")
        val = raw_val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].rstrip()
        merged[key] = val
    return merged


def _valid_http_url(raw: str) -> bool:
    """Return True if `raw` is an http(s) URL with a non-empty host."""
    parsed = urllib.parse.urlparse(raw.strip())
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def check_endpoint_health(base_url: str, timeout_sec: float = 3.0) -> tuple[bool, str]:
    """Probe OpenAI-compatible `/models` endpoint health."""
    if not _valid_http_url(base_url):
        return False, f"Invalid http(s) URL: {base_url!r}"
    models_url = f"{base_url.rstrip('/')}/models"
    req = urllib.request.Request(models_url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            status = getattr(resp, "status", 200)
            if 200 <= int(status) < 300:
                return True, f"HTTP {status} from {models_url}"
            return False, f"Unexpected HTTP {status} from {models_url}"
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return False, f"Endpoint probe failed for {models_url}: {exc}"


def load_rate_config(
    rates_file: Path | None = None,
    *,
    cu_rate_per_gpu_hr: float | None = None,
    input_usd_per_1m: float | None = None,
    cache_usd_per_1m: float | None = None,
    output_usd_per_1m: float | None = None,
) -> RateConfig:
    """Load optional JSON rate profile and apply CLI rate overrides."""
    raw: dict[str, Any] = {}
    if rates_file is not None:
        if not rates_file.is_file():
            raise FileNotFoundError(f"Missing --rates-file: {rates_file}")
        loaded = json.loads(rates_file.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"--rates-file must contain a JSON object: {rates_file}")
        raw = loaded

    def pick_float(key: str, override: float | None) -> float | None:
        val = override if override is not None else raw.get(key)
        return _finite_float(val)

    def pick_int(key: str) -> int | None:
        val = _finite_float(raw.get(key))
        return max(0, int(round(val))) if val is not None else None

    return RateConfig(
        input_usd_per_1m=pick_float("input_usd_per_1m", input_usd_per_1m),
        cache_usd_per_1m=pick_float("cache_usd_per_1m", cache_usd_per_1m),
        output_usd_per_1m=pick_float("output_usd_per_1m", output_usd_per_1m),
        cu_rate_per_gpu_hr=pick_float("cu_rate_per_gpu_hr", cu_rate_per_gpu_hr),
        cu_per_1m_input=pick_float("cu_per_1m_input", None),
        cu_per_1m_cache=pick_float("cu_per_1m_cache", None),
        cu_per_1m_output=pick_float("cu_per_1m_output", None),
        est_input_tokens_per_task=pick_int("est_input_tokens_per_task"),
        est_cache_tokens_per_task=pick_int("est_cache_tokens_per_task"),
        est_output_tokens_per_task=pick_int("est_output_tokens_per_task"),
        est_seconds_per_task=_finite_float(raw.get("est_seconds_per_task")),
    )


def compute_cost_and_cu(
    *,
    input_tokens: int,
    cached_tokens: int,
    output_tokens: int,
    seconds: float | None,
    rates: RateConfig,
    tokens_measured: bool = True,
) -> dict[str, Any]:
    """Compute USD cost and Compute Units (CU) without inventing unknown rates."""
    uncached_input = max(0, input_tokens - cached_tokens)
    if not rates.usd_configured or not tokens_measured:
        cost_usd = 0.0
        cost_status = "unknown"
    else:
        cost_usd = (
            (uncached_input / 1_000_000.0) * (rates.input_usd_per_1m or 0.0)
            + (cached_tokens / 1_000_000.0) * (rates.cache_usd_per_1m or 0.0)
            + (output_tokens / 1_000_000.0) * (rates.output_usd_per_1m or 0.0)
        )
        cost_status = "known"

    if not rates.cu_configured:
        cu = 0.0
        cu_status = "unknown"
    else:
        cu_val = 0.0
        has_gpu_cu = rates.cu_rate_per_gpu_hr is not None
        has_tok_cu = any(
            v is not None
            for v in (
                rates.cu_per_1m_input,
                rates.cu_per_1m_cache,
                rates.cu_per_1m_output,
            )
        )
        gpu_known = (not has_gpu_cu) or (seconds is not None)
        tok_known = (not has_tok_cu) or tokens_measured
        if has_gpu_cu and seconds is not None:
            cu_val += (max(0.0, float(seconds)) / 3600.0) * float(rates.cu_rate_per_gpu_hr or 0.0)
        if has_tok_cu and tokens_measured:
            cu_val += (
                (uncached_input / 1_000_000.0) * (rates.cu_per_1m_input or 0.0)
                + (cached_tokens / 1_000_000.0) * (rates.cu_per_1m_cache or 0.0)
                + (output_tokens / 1_000_000.0) * (rates.cu_per_1m_output or 0.0)
            )
        cu = cu_val
        cu_status = "known" if (gpu_known and tok_known) else "unknown"

    return {
        "uncached_input_tokens": uncached_input,
        "cost_usd": round(cost_usd, 8),
        "cost_status": cost_status,
        "cu": round(cu, 8),
        "cu_status": cu_status,
    }


def check_budget_caps(
    *,
    total_cost_usd: float | None,
    total_cu: float | None,
    max_usd: float | None,
    max_cu: float | None,
) -> tuple[bool, list[str]]:
    """Validate optional `--max-usd` and `--max-cu` caps."""
    violations: list[str] = []
    if max_usd is not None and total_cost_usd is not None and total_cost_usd > max_usd:
        violations.append(
            f"total_cost_usd {total_cost_usd:.6f} exceeds --max-usd {max_usd:.6f}"
        )
    if max_cu is not None and total_cu is not None and total_cu > max_cu:
        violations.append(f"total_cu {total_cu:.6f} exceeds --max-cu {max_cu:.6f}")
    return len(violations) == 0, violations


def estimate_prerun_budget(
    selected_tasks: list[dict[str, Any]],
    rates: RateConfig,
    *,
    max_usd: float | None,
    max_cu: float | None,
) -> dict[str, Any]:
    """Compute pre-run USD/CU estimates and ceiling without inventing token guesses."""
    n = len(selected_tasks)
    est_cost_usd: float | None = None
    if rates.usd_configured and (
        rates.est_input_tokens_per_task is not None
        or rates.est_output_tokens_per_task is not None
    ):
        in_tok = (rates.est_input_tokens_per_task or 0) * n
        cache_tok = min(in_tok, (rates.est_cache_tokens_per_task or 0) * n)
        out_tok = (rates.est_output_tokens_per_task or 0) * n
        est = compute_cost_and_cu(
            input_tokens=in_tok,
            cached_tokens=cache_tok,
            output_tokens=out_tok,
            seconds=None,
            rates=rates,
            tokens_measured=True,
        )
        est_cost_usd = est["cost_usd"]

    est_cu_expected: float | None = None
    if rates.cu_configured and (
        rates.est_seconds_per_task is not None
        or rates.est_input_tokens_per_task is not None
        or rates.est_output_tokens_per_task is not None
    ):
        in_tok = (rates.est_input_tokens_per_task or 0) * n
        cache_tok = min(in_tok, (rates.est_cache_tokens_per_task or 0) * n)
        out_tok = (rates.est_output_tokens_per_task or 0) * n
        est_sec = (rates.est_seconds_per_task * n) if rates.est_seconds_per_task is not None else None
        est = compute_cost_and_cu(
            input_tokens=in_tok,
            cached_tokens=cache_tok,
            output_tokens=out_tok,
            seconds=est_sec,
            rates=rates,
            tokens_measured=(
                rates.est_input_tokens_per_task is not None
                or rates.est_output_tokens_per_task is not None
            ),
        )
        if est["cu_status"] == "known":
            est_cu_expected = est["cu"]

    cu_ceiling: float | None = None
    if rates.cu_rate_per_gpu_hr is not None:
        total_hours = sum(float(t.get("time_limit_min") or 360) for t in selected_tasks) / 60.0
        cu_ceiling = round(total_hours * float(rates.cu_rate_per_gpu_hr), 6)

    budget_ok, violations = check_budget_caps(
        total_cost_usd=est_cost_usd,
        total_cu=est_cu_expected,
        max_usd=max_usd,
        max_cu=max_cu,
    )
    return {
        "estimated_cost_usd": est_cost_usd,
        "estimated_cu": est_cu_expected,
        "cu_timeout_ceiling": cu_ceiling,
        "cost_status": "estimated" if est_cost_usd is not None else "unknown",
        "cu_status": "estimated" if est_cu_expected is not None else "unknown",
        "budget_ok": budget_ok,
        "budget_violations": violations,
    }


def run_preflight_checks(
    *,
    mode: str,
    ple_repo: Path,
    harness_root: Path,
    env_values: Mapping[str, str],
    staging_dir: Path,
    model_base_url: str,
    regrade_dir: Path | None = None,
    health_checker: Callable[[str], tuple[bool, str]] = check_endpoint_health,
) -> dict[str, Any]:
    """Run non-mutating safety and configuration preflight checks."""
    checks: list[dict[str, Any]] = []

    def add_check(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})

    run_py = ple_repo / "eval" / "run.py"
    add_check("ple_eval_run_py", run_py.is_file(), str(run_py))
    dev_yaml = ple_repo / "eval" / "dev_set.yaml"
    add_check("ple_dev_set_yaml", dev_yaml.is_file(), str(dev_yaml))

    if regrade_dir is not None:
        res_json = regrade_dir / "results.json"
        add_check("regrade_results_json", res_json.is_file(), str(res_json))
    elif mode == "gemini-4-hydrogen":
        sub_yaml = harness_root / "submission.yaml"
        if sub_yaml.is_file():
            sub_data = _load_submission_yaml(sub_yaml)
            model_api = str(sub_data.get("model_api") or "")
            is_h2 = model_api == "google-cloud/gemini-4-hydrogen"
            add_check("submission_model_api", is_h2, f"model_api={model_api!r}")
        else:
            add_check("submission_model_api", False, f"Missing {sub_yaml}")

        proxy_url = str(env_values.get("MODEL_PROXY_URL") or "").strip()
        add_check(
            "model_proxy_url",
            _valid_http_url(proxy_url),
            proxy_url if proxy_url else "MODEL_PROXY_URL is unset",
        )
        proxy_key = str(env_values.get("MODEL_PROXY_KEY") or "").strip()
        add_check(
            "model_proxy_key",
            bool(proxy_key),
            "configured" if proxy_key else "MODEL_PROXY_KEY is unset",
        )
    elif mode == "colab":
        sub_yaml = harness_root / "submission.yaml"
        add_check("source_submission_yaml", sub_yaml.is_file(), str(sub_yaml))
        outside_repo = not _is_within(staging_dir, harness_root)
        add_check(
            "staging_dir_outside_repo",
            outside_repo,
            f"staging_dir={staging_dir}",
        )
        healthy, detail = health_checker(model_base_url)
        add_check("colab_endpoint_health", healthy, detail)
    else:
        add_check("mode_supported", False, f"Unsupported mode {mode!r}")

    return {
        "ok": all(item["ok"] for item in checks),
        "checks": checks,
    }


def build_eval_command(
    *,
    mode: str,
    harness_root: Path,
    staging_dir: Path,
    model_base_url: str,
    allow_export: bool,
    selected_task_ids: list[str] | None,
    all_tasks_count: int,
    trials: int | None = None,
    attempts: int | None = None,
    env_file: Path | None = None,
    out_dir: Path | None = None,
    regrade_dir: Path | None = None,
) -> list[str]:
    """Build exact `uv run python eval/run.py ...` invocation."""
    cmd = ["uv", "run", "python", "eval/run.py"]
    if regrade_dir is not None:
        cmd.extend(["--regrade", str(regrade_dir.resolve())])
        if env_file is not None:
            cmd.extend(["--env-file", str(env_file.resolve())])
        return cmd

    if mode == "gemini-4-hydrogen":
        cmd.append(str(harness_root.resolve()))
    elif mode == "colab":
        cmd.extend([str(staging_dir.resolve()), "--model-base-url", model_base_url])
        if not allow_export:
            cmd.append("--no-export")
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    if selected_task_ids is not None and len(selected_task_ids) < all_tasks_count:
        cmd.extend(["--tasks", ",".join(selected_task_ids)])
    if trials is not None:
        cmd.extend(["--trials", str(trials)])
    if attempts is not None:
        cmd.extend(["--attempts", str(attempts)])
    if env_file is not None:
        cmd.extend(["--env-file", str(env_file.resolve())])
    if out_dir is not None:
        cmd.extend(["--out", str(out_dir.resolve())])
    return cmd


def _extract_gate_g(metrics: Mapping[str, Any]) -> int | None:
    """Extract binary hard-constraint gate G (0 or 1) from verifier metrics.json."""
    if "feasible_all_scenarios" in metrics and metrics["feasible_all_scenarios"] is not None:
        return 1 if bool(metrics["feasible_all_scenarios"]) else 0

    for rate_key in ("hard_rate", "hard_pass_rate"):
        if rate_key in metrics:
            val = _finite_float(metrics.get(rate_key))
            if val is not None:
                return 1 if val >= 1.0 - 1e-9 else 0

    gates = metrics.get("gates")
    if isinstance(gates, Mapping) and "gate_2_connectivity" in gates:
        g2 = gates["gate_2_connectivity"]
        g2_ok = bool(g2.get("passed", False)) if isinstance(g2, Mapping) else bool(g2)
        g1 = gates.get("gate_1_no_hard_clash", True)
        g1_ok = bool(g1.get("passed", False)) if isinstance(g1, Mapping) else bool(g1)
        return 1 if (g1_ok and g2_ok) else 0

    if "G" in metrics and metrics["G"] is not None:
        return 1 if bool(metrics["G"]) else 0
    return None


def _extract_exec_status(metrics: Mapping[str, Any], test_stdout_path: Path) -> str | None:
    """Extract verifier exec_status from metrics.json or test-stdout.txt."""
    for key in ("exec_status", "status"):
        val = metrics.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    if test_stdout_path.is_file():
        try:
            lines = test_stdout_path.read_text(encoding="utf-8", errors="replace").splitlines()
            for line in reversed(lines):
                line_s = line.strip()
                if line_s.startswith("{") and line_s.endswith("}"):
                    parsed = json.loads(line_s)
                    if isinstance(parsed, dict):
                        for key in ("exec_status", "status"):
                            val = parsed.get(key)
                            if isinstance(val, str) and val.strip():
                                return val.strip()
        except (OSError, json.JSONDecodeError):
            pass
    return None


def _parse_verifier_metrics(trial_dir: Path | None) -> dict[str, Any]:
    """Parse `p`, `G`, `O_prime`, and `exec_status` from a trial's verifier folder."""
    empty = {"p": None, "G": None, "O_prime": None, "exec_status": None}
    if trial_dir is None or not trial_dir.is_dir():
        return empty

    verifier_dir = trial_dir / "verifier"
    metrics_path = verifier_dir / "metrics.json"
    stdout_path = verifier_dir / "test-stdout.txt"
    metrics: dict[str, Any] = {}
    if metrics_path.is_file():
        try:
            loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                metrics = loaded
        except (OSError, json.JSONDecodeError):
            metrics = {}

    p_val = _finite_float(metrics.get("mean_p"))
    if p_val is None:
        p_val = _finite_float(metrics.get("p"))

    g_val = _extract_gate_g(metrics) if metrics else None

    o_prime: float | None = None
    for key in ("O_prime", "mean_objective", "objective_raw", "objective"):
        candidate = _finite_float(metrics.get(key))
        if candidate is not None:
            o_prime = candidate
            break

    exec_status = _extract_exec_status(metrics, stdout_path)
    return {
        "p": round(p_val, 6) if p_val is not None else None,
        "G": g_val,
        "O_prime": round(o_prime, 6) if o_prime is not None else None,
        "exec_status": exec_status,
    }


def _run_trial_domain_verifier(task_id: str, trial_dir: Path | None) -> dict[str, Any] | None:
    """Optionally run `harness.domain_verifiers` on `trial/deliverables/`."""
    if trial_dir is None:
        return None
    deliverables_dir = trial_dir / "deliverables"
    if not deliverables_dir.is_dir():
        return None

    from harness.domain_verifiers import get_domain_verifier, normalize_domain_result

    entry = get_domain_verifier(task_id)
    if entry is None:
        return {"matched": False, "task_id": task_id}

    root_dir = deliverables_dir / "files" if (deliverables_dir / "files").is_dir() else deliverables_dir
    final_msg_path = deliverables_dir / "final_message.md"
    final_message = (
        final_msg_path.read_text(encoding="utf-8", errors="replace")
        if final_msg_path.is_file()
        else ""
    )
    raw = entry.module.verify_deliverables(root_dir, final_message=final_message)
    normalized = normalize_domain_result(raw, task_id=task_id, entry=entry)
    return {
        "matched": normalized["matched"],
        "passed": normalized["passed"],
        "score_estimate": normalized["score_estimate"],
        "blocking_errors": normalized["blocking_errors"],
        "check_count": len(normalized["checks"]),
    }


def _git_sha(repo_root: Path) -> str:
    """Return HEAD git SHA for `repo_root` or `'unknown'`."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        sha = proc.stdout.strip()
        return sha if proc.returncode == 0 and sha else "unknown"
    except OSError:
        return "unknown"


def summarize_run_dir(
    run_dir: Path,
    *,
    dev_tasks: list[dict[str, Any]],
    rates: RateConfig,
    max_usd: float | None = None,
    max_cu: float | None = None,
    mode: str | None = None,
    run_domain_verifiers: bool = False,
    harness_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Parse Harbor `results.json` + trial `verifier/metrics.json` into a summary dict."""
    results_path = run_dir / "results.json"
    if not results_path.is_file():
        raise FileNotFoundError(f"Missing results.json in {run_dir}")

    raw_results = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(raw_results, dict) or not isinstance(raw_results.get("tasks"), list):
        raise ValueError(f"Invalid results.json structure in {results_path}")

    dev_by_id = {t["id"]: t for t in dev_tasks}
    task_rows: list[dict[str, Any]] = []

    for row in raw_results["tasks"]:
        if not isinstance(row, dict):
            continue
        task_id = str(row.get("id") or "")
        meta = dev_by_id.get(task_id, {})

        trial_rel = str(row.get("trial") or "")
        trial_dir: Path | None = None
        if trial_rel:
            candidate = Path(trial_rel)
            trial_dir = candidate if candidate.is_absolute() else (run_dir / candidate)

        tokens_raw = row.get("tokens")
        if not isinstance(tokens_raw, Mapping) and trial_dir is not None:
            trial_res_path = trial_dir / "result.json"
            if trial_res_path.is_file():
                try:
                    trial_res = json.loads(trial_res_path.read_text(encoding="utf-8"))
                    usage = (trial_res.get("agent_result") or {}) if isinstance(trial_res, dict) else {}
                    tokens_raw = {
                        k: usage.get(f"n_{k}_tokens")
                        for k in ("input", "cache", "output")
                        if usage.get(f"n_{k}_tokens") is not None
                    }
                except (OSError, json.JSONDecodeError):
                    tokens_raw = None

        tokens_measured = isinstance(tokens_raw, Mapping) and any(
            tokens_raw.get(k) is not None for k in ("input", "cache", "output")
        )
        input_tokens = _nonneg_int(tokens_raw.get("input")) if isinstance(tokens_raw, Mapping) else 0
        cache_tokens = _nonneg_int(tokens_raw.get("cache")) if isinstance(tokens_raw, Mapping) else 0
        cache_tokens = min(cache_tokens, input_tokens) if input_tokens > 0 else cache_tokens
        output_tokens = _nonneg_int(tokens_raw.get("output")) if isinstance(tokens_raw, Mapping) else 0
        cache_hit_pct = round((cache_tokens / input_tokens) * 100.0, 2) if input_tokens > 0 else 0.0

        seconds = _finite_float(row.get("seconds"))
        cost_cu = compute_cost_and_cu(
            input_tokens=input_tokens,
            cached_tokens=cache_tokens,
            output_tokens=output_tokens,
            seconds=seconds,
            rates=rates,
            tokens_measured=tokens_measured,
        )

        verifier_info = _parse_verifier_metrics(trial_dir)
        score = _finite_float(row.get("score"))
        reward = _finite_float(row.get("reward"))
        measured = bool(row.get("measured", False))

        task_entry: dict[str, Any] = {
            "task_id": task_id,
            "domain": str(meta.get("domain") or "unknown"),
            "grading": str(meta.get("grading") or "unknown"),
            "status": str(row.get("status") or ""),
            "kind": str(row.get("kind") or ""),
            "measured": measured,
            "score": round(score, 6) if score is not None else 0.0,
            "reward": round(reward, 6) if reward is not None else None,
            "p": verifier_info["p"],
            "G": verifier_info["G"],
            "O_prime": verifier_info["O_prime"],
            "exec_status": verifier_info["exec_status"],
            "seconds": round(seconds, 3) if seconds is not None else 0.0,
            "input_tokens": input_tokens,
            "cache_tokens": cache_tokens,
            "uncached_input_tokens": cost_cu["uncached_input_tokens"],
            "output_tokens": output_tokens,
            "cache_hit_pct": cache_hit_pct,
            "cost_usd": cost_cu["cost_usd"],
            "cost_status": cost_cu["cost_status"],
            "cu": cost_cu["cu"],
            "cu_status": cost_cu["cu_status"],
            "trial": trial_rel,
        }
        if run_domain_verifiers:
            task_entry["domain_verifier"] = _run_trial_domain_verifier(task_id, trial_dir)
        task_rows.append(task_entry)

    n = len(task_rows)
    p_vals = [t["p"] for t in task_rows if t["p"] is not None]
    o_vals = [t["O_prime"] for t in task_rows if t["O_prime"] is not None]
    g_vals = [t["G"] for t in task_rows if t["G"] is not None]
    g1_count = sum(1 for val in g_vals if val == 1)

    total_input = sum(t["input_tokens"] for t in task_rows)
    total_cache = sum(t["cache_tokens"] for t in task_rows)
    total_uncached = sum(t["uncached_input_tokens"] for t in task_rows)
    total_output = sum(t["output_tokens"] for t in task_rows)
    total_seconds = round(sum(t["seconds"] for t in task_rows), 3)
    total_cost = round(sum(t["cost_usd"] for t in task_rows), 8)
    total_cu = round(sum(t["cu"] for t in task_rows), 8)

    cost_status = "known" if any(t["cost_status"] == "known" for t in task_rows) else "unknown"
    cu_status = "known" if any(t["cu_status"] == "known" for t in task_rows) else "unknown"

    budget_ok, budget_violations = check_budget_caps(
        total_cost_usd=total_cost if cost_status == "known" else None,
        total_cu=total_cu if cu_status == "known" else None,
        max_usd=max_usd,
        max_cu=max_cu,
    )

    inferred_mode = mode
    if not inferred_mode:
        model_str = str(raw_results.get("model") or "")
        inferred_mode = "colab" if model_str.startswith("openai-compatible/") else "gemini-4-hydrogen"

    return {
        "schema_version": "v2.7",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": _git_sha(harness_root),
        "mode": inferred_mode,
        "submission": str(raw_results.get("submission") or ""),
        "model": str(raw_results.get("model") or ""),
        "run_dir": str(run_dir.resolve()),
        "task_count": n,
        "dev_set_task_count": len(dev_tasks),
        "measured_count": sum(1 for t in task_rows if t["measured"]),
        "mean_score": round(sum(t["score"] for t in task_rows) / n, 6) if n > 0 else 0.0,
        "mean_p": round(sum(p_vals) / len(p_vals), 6) if p_vals else None,
        "g_measured_count": len(g_vals),
        "g1_count": g1_count,
        "g1_rate": round(g1_count / n, 6) if n > 0 else 0.0,
        "mean_o_prime": round(sum(o_vals) / len(o_vals), 6) if o_vals else None,
        "total_tokens": {
            "input": total_input,
            "cache": total_cache,
            "uncached_input": total_uncached,
            "output": total_output,
        },
        "cache_hit_pct": round((total_cache / total_input) * 100.0, 2) if total_input > 0 else 0.0,
        "total_cost_usd": total_cost,
        "cost_status": cost_status,
        "total_cu": total_cu,
        "cu_status": cu_status,
        "total_seconds": total_seconds,
        "budget_ok": budget_ok,
        "budget_caps": {"max_usd": max_usd, "max_cu": max_cu},
        "budget_violations": budget_violations,
        "rates": rates.to_dict(),
        "tasks": task_rows,
    }


def write_summary_artifacts(
    summary: dict[str, Any],
    output_dir: Path,
    *,
    emit_pareto_summary: bool = False,
    ablation_mode: str = "v2.7",
) -> dict[str, Path]:
    """Write `v27_benchmark_summary.json`, `.csv`, and optional `run_summary.json`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "v27_benchmark_summary.json"
    csv_path = output_dir / "v27_benchmark_summary.csv"

    json_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for task in summary.get("tasks", []):
            row = {}
            for col in CSV_COLUMNS:
                val = task.get(col)
                row[col] = "" if val is None else val
            writer.writerow(row)

    written: dict[str, Path] = {"json": json_path, "csv": csv_path}
    if emit_pareto_summary:
        tasks = summary.get("tasks", [])
        n = len(tasks)
        rewards = [
            float(t["reward"]) if t["reward"] is not None else float(t["score"])
            for t in tasks
        ]
        mean_reward = round(sum(rewards) / n, 6) if n > 0 else 0.0
        total_cost = float(summary.get("total_cost_usd") or 0.0)
        mean_cost = round(total_cost / n, 8) if n > 0 else 0.0
        passed_count = sum(
            1
            for t in tasks
            if t.get("G") == 1 or (t.get("G") is None and (t.get("reward") or 0.0) >= 0.5)
        )
        pareto_summary = {
            "model": summary.get("model") or "unknown",
            "ablation_mode": ablation_mode,
            "task_count": n,
            "mean_reward": mean_reward,
            "mean_cost_usd": mean_cost,
            "total_cost_usd": total_cost,
            "pass_rate": round(passed_count / n, 4) if n > 0 else 0.0,
        }
        pareto_path = output_dir / "run_summary.json"
        pareto_path.write_text(
            json.dumps(pareto_summary, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        written["pareto"] = pareto_path
    return written


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser for `run_v27_benchmark.py`."""
    parser = argparse.ArgumentParser(
        description="Stage, validate, run, and summarize the 29-task PLE v2.7 benchmark."
    )
    parser.add_argument(
        "--mode",
        choices=("gemini-4-hydrogen", "colab"),
        default="gemini-4-hydrogen",
        help="Execution target mode (default: gemini-4-hydrogen).",
    )
    parser.add_argument(
        "--ple-repo",
        type=Path,
        default=DEFAULT_PLE_REPO,
        help=f"Path to google-research-ple repository (default: {DEFAULT_PLE_REPO}).",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default=None,
        help="Comma-separated dev task IDs (default: all 29 tasks from dev_set.yaml).",
    )
    parser.add_argument("--trials", type=int, default=None, help="Concurrent Harbor trials.")
    parser.add_argument("--attempts", type=int, default=None, help="Max attempts per task.")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional env file for eval/run.py.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Run output directory (or summary output directory with --summarize-only).",
    )
    parser.add_argument(
        "--regrade",
        type=Path,
        default=None,
        metavar="RUN_DIR",
        help="Regrade an existing Harbor run directory via eval/run.py --regrade.",
    )
    parser.add_argument(
        "--summarize-only",
        type=Path,
        default=None,
        metavar="RUN_DIR",
        help="Parse an existing Harbor run directory without launching Harbor.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved plan, task count, preflight checks, and cost/CU ceilings (0.00 CU).",
    )
    parser.add_argument(
        "--strict-preflight",
        action="store_true",
        help="Fail --dry-run with non-zero exit if any preflight check fails.",
    )

    # Colab / local staging options
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=DEFAULT_STAGING_DIR,
        help=f"Ephemeral staging dir for colab mode (default: {DEFAULT_STAGING_DIR}).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_COLAB_MODEL,
        help=f"Model ID after openai-compatible/ in colab mode (default: {DEFAULT_COLAB_MODEL}).",
    )
    parser.add_argument(
        "--model-base-url",
        type=str,
        default=DEFAULT_COLAB_BASE_URL,
        help=f"OpenAI-compatible endpoint base URL in colab mode (default: {DEFAULT_COLAB_BASE_URL}).",
    )
    parser.add_argument("--max-turns", type=int, default=None, help="Override MAX_TURNS in colab staging.")
    parser.add_argument(
        "--compact-at-tokens",
        type=int,
        default=None,
        help="Override COMPACT_AT_TOKENS in colab staging.",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help="Override MAX_OUTPUT_TOKENS in colab staging.",
    )
    parser.add_argument(
        "--allow-export",
        action="store_true",
        help="Allow eval/run.py to export artifacts in colab mode (default passes --no-export).",
    )

    # Cost / Compute Unit accounting & budget caps
    parser.add_argument("--rates-file", type=Path, default=None, help="JSON rate profile path.")
    parser.add_argument("--cu-rate-per-gpu-hr", type=float, default=None, help="CU rate per GPU-hour.")
    parser.add_argument("--input-usd-per-1m", type=float, default=None, help="USD per 1M uncached input tokens.")
    parser.add_argument("--cache-usd-per-1m", type=float, default=None, help="USD per 1M cached input tokens.")
    parser.add_argument("--output-usd-per-1m", type=float, default=None, help="USD per 1M output tokens.")
    parser.add_argument("--max-usd", type=float, default=None, help="Maximum allowed USD budget.")
    parser.add_argument("--max-cu", type=float, default=None, help="Maximum allowed Compute Units (CU).")

    # Extra reporting options
    parser.add_argument(
        "--run-domain-verifiers",
        action="store_true",
        help="Run harness.domain_verifiers on trial/deliverables/ during summarization.",
    )
    parser.add_argument(
        "--emit-pareto-summary",
        action="store_true",
        help="Also emit run_summary.json compatible with scripts/eval_pareto.py.",
    )
    parser.add_argument(
        "--ablation-mode",
        type=str,
        default="v2.7",
        help="ablation_mode label when emitting run_summary.json (default: v2.7).",
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    health_checker: Callable[[str], tuple[bool, str]] = check_endpoint_health,
) -> int:
    """CLI entrypoint for staging, running, and summarizing the PLE v2.7 benchmark."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.summarize_only is not None and args.regrade is not None:
        parser.error("--summarize-only and --regrade are mutually exclusive")

    ple_repo = args.ple_repo.resolve()
    dev_tasks = load_dev_set(ple_repo)
    rates = load_rate_config(
        args.rates_file,
        cu_rate_per_gpu_hr=args.cu_rate_per_gpu_hr,
        input_usd_per_1m=args.input_usd_per_1m,
        cache_usd_per_1m=args.cache_usd_per_1m,
        output_usd_per_1m=args.output_usd_per_1m,
    )

    if args.summarize_only is not None:
        run_dir = args.summarize_only.resolve()
        out_dir = args.out.resolve() if args.out is not None else run_dir
        summary = summarize_run_dir(
            run_dir,
            dev_tasks=dev_tasks,
            rates=rates,
            max_usd=args.max_usd,
            max_cu=args.max_cu,
            mode=None,
            run_domain_verifiers=args.run_domain_verifiers,
            harness_root=REPO_ROOT,
        )
        written = write_summary_artifacts(
            summary,
            out_dir,
            emit_pareto_summary=args.emit_pareto_summary,
            ablation_mode=args.ablation_mode,
        )
        payload = {
            "summary_files": {k: str(v) for k, v in written.items()},
            "summary": summary,
        }
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0 if summary["budget_ok"] else 2

    selected_tasks = select_tasks(dev_tasks, args.tasks)
    selected_ids = [t["id"] for t in selected_tasks]
    env_values = load_merged_env(args.env_file)

    preflight = run_preflight_checks(
        mode=args.mode,
        ple_repo=ple_repo,
        harness_root=REPO_ROOT,
        env_values=env_values,
        staging_dir=args.staging_dir,
        model_base_url=args.model_base_url,
        regrade_dir=args.regrade,
        health_checker=health_checker,
    )

    cmd = build_eval_command(
        mode=args.mode,
        harness_root=REPO_ROOT,
        staging_dir=args.staging_dir,
        model_base_url=args.model_base_url,
        allow_export=args.allow_export,
        selected_task_ids=selected_ids if args.tasks is not None else None,
        all_tasks_count=len(dev_tasks),
        trials=args.trials,
        attempts=args.attempts,
        env_file=args.env_file,
        out_dir=args.out,
        regrade_dir=args.regrade,
    )
    budget_estimate = estimate_prerun_budget(
        selected_tasks,
        rates,
        max_usd=args.max_usd,
        max_cu=args.max_cu,
    )

    plan = {
        "dry_run": bool(args.dry_run),
        "mode": "regrade" if args.regrade is not None else args.mode,
        "ple_repo": str(ple_repo),
        "harness_root": str(REPO_ROOT),
        "task_count": len(selected_tasks),
        "dev_set_task_count": len(dev_tasks),
        "tasks": selected_ids,
        "command": cmd,
        "staging_dir": str(args.staging_dir.resolve()) if args.mode == "colab" else None,
        "model": args.model if args.mode == "colab" else "google-cloud/gemini-4-hydrogen",
        "model_base_url": args.model_base_url if args.mode == "colab" else None,
        "preflight": preflight,
        "budget_estimate": budget_estimate,
        "budget_caps": {"max_usd": args.max_usd, "max_cu": args.max_cu},
    }

    if args.dry_run:
        print(json.dumps(plan, indent=2, allow_nan=False))
        if args.strict_preflight and not preflight["ok"]:
            return 1
        if not budget_estimate["budget_ok"]:
            return 2
        return 0

    if not preflight["ok"]:
        print(json.dumps({"error": "preflight_failed", "plan": plan}, indent=2, allow_nan=False))
        return 1
    if not budget_estimate["budget_ok"]:
        print(json.dumps({"error": "prerun_budget_exceeded", "plan": plan}, indent=2, allow_nan=False))
        return 2

    if args.mode == "colab" and args.regrade is None:
        stage_local_entry(
            source_dir=REPO_ROOT,
            out_dir=args.staging_dir,
            model=args.model,
            model_base_url=args.model_base_url,
            max_turns=args.max_turns,
            compact_at_tokens=args.compact_at_tokens,
            max_output_tokens=args.max_output_tokens,
        )

    proc = subprocess.run(cmd, cwd=str(ple_repo), check=False)
    run_target = args.regrade.resolve() if args.regrade is not None else (args.out.resolve() if args.out is not None else None)
    if run_target is not None and (run_target / "results.json").is_file():
        summary = summarize_run_dir(
            run_target,
            dev_tasks=dev_tasks,
            rates=rates,
            max_usd=args.max_usd,
            max_cu=args.max_cu,
            mode=args.mode,
            run_domain_verifiers=args.run_domain_verifiers,
            harness_root=REPO_ROOT,
        )
        written = write_summary_artifacts(
            summary,
            run_target,
            emit_pareto_summary=args.emit_pareto_summary,
            ablation_mode=args.ablation_mode,
        )
        print(
            json.dumps(
                {
                    "eval_returncode": proc.returncode,
                    "summary_files": {k: str(v) for k, v in written.items()},
                    "budget_ok": summary["budget_ok"],
                },
                indent=2,
                allow_nan=False,
            )
        )
        if not summary["budget_ok"]:
            return 2
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
