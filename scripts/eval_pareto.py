#!/usr/bin/env python3
"""Compute Pareto frontier, dual-model coverage, and >=0.138 reward qualification gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def compute_pareto_frontier(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return non-dominated models maximizing mean_reward and minimizing mean_cost_usd."""
    frontier: list[dict[str, Any]] = []
    for p in points:
        dominated = False
        for q in points:
            if q["model"] == p["model"]:
                continue
            better_or_eq_cost = q["mean_cost_usd"] <= p["mean_cost_usd"]
            better_or_eq_reward = q["mean_reward"] >= p["mean_reward"]
            strictly_better = (
                q["mean_cost_usd"] < p["mean_cost_usd"]
                or q["mean_reward"] > p["mean_reward"]
            )
            if better_or_eq_cost and better_or_eq_reward and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(p)
    frontier.sort(key=lambda item: (item["mean_cost_usd"], -item["mean_reward"]))
    return frontier


def evaluate_runs(runs_dir: Path, min_reward: float = 0.138, min_models: int = 2) -> dict[str, Any]:
    """Aggregate run_summary.json reports under runs_dir and check qualification gates."""
    summary_files = sorted(runs_dir.rglob("run_summary.json"))
    if not summary_files:
        raise FileNotFoundError(f"No run_summary.json files found under {runs_dir}")

    models: list[dict[str, Any]] = []
    for sf in summary_files:
        data = json.loads(sf.read_text(encoding="utf-8"))
        models.append(
            {
                "model": data["model"],
                "ablation_mode": data.get("ablation_mode", "unknown"),
                "task_count": int(data["task_count"]),
                "mean_reward": float(data["mean_reward"]),
                "mean_cost_usd": float(data["mean_cost_usd"]),
                "total_cost_usd": float(data["total_cost_usd"]),
                "pass_rate": float(data["pass_rate"]),
                "summary_path": str(sf),
            }
        )

    distinct_models = {m["model"] for m in models}
    frontier = compute_pareto_frontier(models)
    best_reward = max(m["mean_reward"] for m in models)
    dual_model_ok = len(distinct_models) >= min_models
    reward_gate_ok = best_reward >= min_reward
    qualified = dual_model_ok and reward_gate_ok

    return {
        "runs_dir": str(runs_dir),
        "distinct_model_count": len(distinct_models),
        "min_models_required": min_models,
        "dual_model_gate_passed": dual_model_ok,
        "min_reward_threshold": min_reward,
        "best_mean_reward": best_reward,
        "reward_gate_passed": reward_gate_ok,
        "qualified": qualified,
        "models": models,
        "pareto_frontier": frontier,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Pareto cost/reward frontier across benchmark runs.")
    parser.add_argument("--runs-dir", type=Path, required=True, help="Directory containing model run_summary.json files.")
    parser.add_argument("--min-reward", type=float, default=0.138, help="Minimum mean reward qualification gate.")
    parser.add_argument("--min-models", type=int, default=2, help="Minimum distinct models required.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    report = evaluate_runs(args.runs_dir, min_reward=args.min_reward, min_models=args.min_models)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0 if report["qualified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
