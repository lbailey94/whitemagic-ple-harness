#!/usr/bin/env python3
"""Reproducible ablation runner: baseline vs waterfall_v3 vs full_pareto_verified."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from harness.config import HarnessConfig
from harness.runner import HarnessRunner, HttpZdrModelAdapter, MockModelAdapter
from scripts.run_dev29 import discover_tasks, load_config

ABLATION_MODES = ("baseline", "waterfall_v3", "full_pareto_verified")


def run_ablation(
    tasks_dir: Path,
    output_dir: Path,
    mock: bool = True,
    config_path: Path | None = None,
    max_tasks: int = 0,
) -> dict[str, Any]:
    """Run all three ablation modes and return comparison metrics."""
    tasks = discover_tasks(tasks_dir)
    if max_tasks > 0:
        tasks = tasks[:max_tasks]
    if not tasks:
        raise ValueError(f"No tasks found in {tasks_dir}")

    cfg: HarnessConfig = load_config(config_path, mock=mock, models=["fast-mock", "frontier-mock"])
    adapter = MockModelAdapter() if mock else HttpZdrModelAdapter(enforce_zdr=cfg.enforce_zdr)

    rows: list[dict[str, Any]] = []
    for mode in ABLATION_MODES:
        mode_dir = output_dir / mode
        runner = HarnessRunner(config=cfg, adapter=adapter, output_dir=mode_dir, ablation_mode=mode)
        results = [
            runner.run_task(task_spec=spec, workspace_dir=ws_dir, preferred_model=None, resume=False)
            for spec, ws_dir in tasks
        ]
        n = len(results)
        mean_reward = round(sum(r.reward for r in results) / n, 4)
        mean_cost = round(sum(r.cost_usd for r in results) / n, 8)
        pass_rate = round(sum(1 for r in results if r.passed) / n, 4)
        avg_iters = round(sum(r.iterations for r in results) / n, 2)
        rows.append(
            {
                "ablation_mode": mode,
                "task_count": n,
                "mean_reward": mean_reward,
                "mean_cost_usd": mean_cost,
                "pass_rate": pass_rate,
                "avg_iterations": avg_iters,
            }
        )

    report = {"tasks_dir": str(tasks_dir), "ablations": rows}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ablation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run reproducible ablation study across harness modes.")
    parser.add_argument("--tasks-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--max-tasks", type=int, default=0)
    args = parser.parse_args(argv)

    report = run_ablation(
        tasks_dir=args.tasks_dir,
        output_dir=args.output_dir,
        mock=args.mock,
        config_path=args.config,
        max_tasks=args.max_tasks,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
