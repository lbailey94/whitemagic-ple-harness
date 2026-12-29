# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for scripts/run_v27_benchmark.py (0.00 CU)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from scripts import eval_pareto, run_v27_benchmark

REAL_PLE_REPO = Path.home() / "Desktop" / "front burner" / "repos" / "google-research-ple"
REAL_COLAB_RUN = REAL_PLE_REPO / "runs" / "colab-gemma4-v25-checks-01"


def _write_synthetic_dev_set(ple_repo: Path, count: int = 29) -> list[str]:
    eval_dir = ple_repo / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "run.py").write_text("# stub eval/run.py\n", encoding="utf-8")

    known = [
        ("roof-deck-design", "Structural engineering", "checks"),
        ("data-hall-mep-routing", "Mechanical engineering", "checks"),
        ("wind-diaphragm-shear", "Structural engineering", "checks"),
        ("fire-test-validation-memo", "Mechanical engineering", "rubric"),
        ("eor-review-corrections", "Structural engineering", "checks-judge"),
    ]
    lines = [
        "tasks_repo: google/physical-engineerings-last-exam",
        "tasks_revision: testrev",
        "tasks:",
    ]
    ids: list[str] = []
    for idx in range(count):
        if idx < len(known):
            tid, domain, grading = known[idx]
        else:
            tid = f"synthetic-task-{idx:02d}"
            domain = "Civil engineering"
            grading = "checks" if idx % 2 == 0 else "rubric"
        ids.append(tid)
        lines.extend([
            f"- id: {tid}",
            f"  title: Title for {tid}",
            f"  domain: {domain}",
            f"  grading: {grading}",
            "  time_limit_min: 360",
            "  deliverables: [/app/output/]",
            "  final_message: false",
            f"  sha256: sha{idx:04d}",
        ])
    (eval_dir / "dev_set.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ids


def test_dev_set_discovery_29_tasks_and_selection(tmp_path: Path) -> None:
    expected_ids = _write_synthetic_dev_set(tmp_path, count=29)
    tasks = run_v27_benchmark.load_dev_set(tmp_path)
    assert len(tasks) == 29
    assert [t["id"] for t in tasks] == expected_ids
    assert tasks[0]["domain"] == "Structural engineering"
    assert tasks[3]["grading"] == "rubric"

    subset = run_v27_benchmark.select_tasks(tasks, "wind-diaphragm-shear, roof-deck-design")
    assert [t["id"] for t in subset] == ["wind-diaphragm-shear", "roof-deck-design"]

    with pytest.raises(ValueError, match="Unknown task ID"):
        run_v27_benchmark.select_tasks(tasks, "nonexistent-task")


@pytest.mark.skipif(not (REAL_PLE_REPO / "eval" / "dev_set.yaml").is_file(), reason="Sibling google-research-ple repo absent")
def test_real_ple_dev_set_has_29_tasks() -> None:
    tasks = run_v27_benchmark.load_dev_set(REAL_PLE_REPO)
    assert len(tasks) == 29
    by_id = {t["id"]: t for t in tasks}
    assert by_id["data-hall-mep-routing"]["domain"] == "Mechanical engineering"
    assert by_id["roof-deck-design"]["grading"] == "checks"
    assert by_id["lv-cable-sizing"]["grading"] == "checks-judge"


def test_dry_run_gemini_4_hydrogen_mode(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write_synthetic_dev_set(tmp_path, count=29)
    env_file = tmp_path / "proxy.env"
    env_file.write_text(
        'MODEL_PROXY_URL="http://localhost:4000"\nMODEL_PROXY_KEY=test-secret-key\n',
        encoding="utf-8",
    )
    out_dir = tmp_path / "run-out"

    rc = run_v27_benchmark.main([
        "--mode", "gemini-4-hydrogen",
        "--ple-repo", str(tmp_path),
        "--env-file", str(env_file),
        "--trials", "4",
        "--attempts", "2",
        "--out", str(out_dir),
        "--dry-run",
        "--strict-preflight",
    ])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] is True
    assert plan["mode"] == "gemini-4-hydrogen"
    assert plan["task_count"] == 29
    assert plan["preflight"]["ok"] is True
    assert plan["command"][:4] == ["uv", "run", "python", "eval/run.py"]
    assert str(run_v27_benchmark.REPO_ROOT) in plan["command"]
    assert "--trials" in plan["command"]
    assert "--attempts" in plan["command"]
    assert "--env-file" in plan["command"]
    assert "--out" in plan["command"]
    assert "--tasks" not in plan["command"]

    # Missing proxy settings must fail strict preflight
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("", encoding="utf-8")
    rc_bad = run_v27_benchmark.main(
        [
            "--mode", "gemini-4-hydrogen",
            "--ple-repo", str(tmp_path),
            "--env-file", str(empty_env),
            "--dry-run",
            "--strict-preflight",
        ]
    )
    assert rc_bad == 1


def test_dry_run_colab_mode_and_staging_guard(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write_synthetic_dev_set(tmp_path, count=29)
    staging = tmp_path / "staged-entry"

    rc = run_v27_benchmark.main(
        [
            "--mode", "colab",
            "--ple-repo", str(tmp_path),
            "--staging-dir", str(staging),
            "--model", "google/gemma-4-26b-a4b-it",
            "--model-base-url", "http://localhost:4000/v1",
            "--tasks", "roof-deck-design,wind-diaphragm-shear",
            "--dry-run",
            "--strict-preflight",
        ],
        health_checker=lambda url: (True, f"HTTP 200 from {url}/models"),
    )
    assert rc == 0
    assert not staging.exists(), "--dry-run must not mutate staging dir"
    plan = json.loads(capsys.readouterr().out)
    assert plan["mode"] == "colab"
    assert plan["task_count"] == 2
    assert plan["preflight"]["ok"] is True
    assert "--model-base-url" in plan["command"]
    assert "http://localhost:4000/v1" in plan["command"]
    assert "--no-export" in plan["command"]
    assert "--tasks" in plan["command"]

    # --allow-export omits --no-export
    rc_export = run_v27_benchmark.main(
        [
            "--mode", "colab",
            "--ple-repo", str(tmp_path),
            "--staging-dir", str(staging),
            "--allow-export",
            "--dry-run",
        ],
        health_checker=lambda url: (True, "ok"),
    )
    assert rc_export == 0
    plan_export = json.loads(capsys.readouterr().out)
    assert "--no-export" not in plan_export["command"]

    # Unhealthy endpoint fails strict preflight
    rc_unhealthy = run_v27_benchmark.main(
        [
            "--mode", "colab",
            "--ple-repo", str(tmp_path),
            "--staging-dir", str(staging),
            "--dry-run",
            "--strict-preflight",
        ],
        health_checker=lambda _url: (False, "connection refused"),
    )
    assert rc_unhealthy == 1


def test_dry_run_regrade_and_prerun_budget_cap(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write_synthetic_dev_set(tmp_path, count=29)
    run_dir = tmp_path / "existing-run"
    run_dir.mkdir()
    (run_dir / "results.json").write_text('{"tasks": []}\n', encoding="utf-8")

    rates_file = tmp_path / "rates.json"
    rates_file.write_text(
        json.dumps({
            "input_usd_per_1m": 1.0,
            "cache_usd_per_1m": 0.25,
            "output_usd_per_1m": 4.0,
            "cu_rate_per_gpu_hr": 2.0,
            "est_input_tokens_per_task": 1_000_000,
            "est_cache_tokens_per_task": 500_000,
            "est_output_tokens_per_task": 100_000,
            "est_seconds_per_task": 1800,
        }),
        encoding="utf-8",
    )

    rc = run_v27_benchmark.main([
        "--ple-repo", str(tmp_path),
        "--regrade", str(run_dir),
        "--rates-file", str(rates_file),
        "--max-usd", "5.0",
        "--dry-run",
    ])
    assert rc == 2
    plan = json.loads(capsys.readouterr().out)
    assert plan["mode"] == "regrade"
    assert plan["command"][:5] == ["uv", "run", "python", "eval/run.py", "--regrade"]
    assert plan["budget_estimate"]["budget_ok"] is False
    assert plan["budget_estimate"]["estimated_cost_usd"] > 5.0
    assert plan["budget_estimate"]["estimated_cu"] == pytest.approx(29.0)


def _build_synthetic_harbor_run(run_dir: Path) -> None:
    """Create a realistic Harbor run directory covering all metric shapes."""
    t1 = run_dir / "attempt1" / "jobs" / "dev" / "roof-deck-design__T1"
    (t1 / "verifier").mkdir(parents=True)
    (t1 / "deliverables" / "files").mkdir(parents=True)
    (t1 / "verifier" / "metrics.json").write_text(
        json.dumps({
            "mean_p": 0.5,
            "feasible_all_scenarios": True,
            "mean_objective": 0.8,
            "exec_status": "ok",
            "cost": float("inf"),
        }),
        encoding="utf-8",
    )

    t2 = run_dir / "attempt1" / "jobs" / "dev" / "data-hall-mep-routing__T2"
    (t2 / "verifier").mkdir(parents=True)
    (t2 / "verifier" / "metrics.json").write_text(
        json.dumps({
            "objective": None,
            "gates": {
                "gate_1_no_hard_clash": True,
                "gate_2_connectivity": {"passed": False},
            },
        }),
        encoding="utf-8",
    )

    t3 = run_dir / "attempt1" / "jobs" / "dev" / "wind-diaphragm-shear__T3"
    (t3 / "verifier").mkdir(parents=True)
    (t3 / "verifier" / "metrics.json").write_text(
        json.dumps({
            "mean_p": 0.25,
            "hard_rate": 0.0,
            "objective_raw": 0.0,
        }),
        encoding="utf-8",
    )
    (t3 / "verifier" / "test-stdout.txt").write_text(
        '{"exec_status": "ok", "valid": 1.0}\n',
        encoding="utf-8",
    )
    (t3 / "result.json").write_text(
        json.dumps({
            "agent_result": {
                "n_input_tokens": 500_000,
                "n_cache_tokens": 250_000,
                "n_output_tokens": 50_000,
            }
        }),
        encoding="utf-8",
    )

    results = {
        "submission": "whitemagic-ple-harness",
        "model": "google-cloud/gemini-4-hydrogen",
        "tasks": [
            {
                "id": "roof-deck-design",
                "score": 0.68,
                "reward": 0.68,
                "measured": True,
                "status": "ok",
                "kind": "ok",
                "seconds": 1800,
                "trial": "attempt1/jobs/dev/roof-deck-design__T1",
                "tokens": {"input": 1_000_000, "cache": 750_000, "output": 100_000},
            },
            {
                "id": "data-hall-mep-routing",
                "score": 0.0,
                "reward": 0.0,
                "measured": True,
                "status": "ok",
                "kind": "ok",
                "seconds": 900,
                "trial": "attempt1/jobs/dev/data-hall-mep-routing__T2",
                "tokens": {"input": 400_000, "cache": 200_000, "output": 50_000},
            },
            {
                "id": "wind-diaphragm-shear",
                "score": 0.1,
                "reward": 0.1,
                "measured": True,
                "status": "ok",
                "kind": "ok",
                "seconds": 900,
                "trial": "attempt1/jobs/dev/wind-diaphragm-shear__T3",
                # tokens intentionally omitted here to test result.json fallback
            },
            {
                "id": "fire-test-validation-memo",
                "score": 0.0,
                "reward": None,
                "measured": False,
                "status": "evaluator: timeout",
                "kind": "evaluator",
                "seconds": 0,
                "trial": "",
            },
        ],
    }
    (run_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


def test_summarize_only_metrics_cost_cu_csv_json_and_pareto(tmp_path: Path) -> None:
    ple_repo = tmp_path / "ple"
    _write_synthetic_dev_set(ple_repo, count=29)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _build_synthetic_harbor_run(run_dir)
    out_dir = tmp_path / "summary-out"

    rc = run_v27_benchmark.main([
        "--ple-repo", str(ple_repo),
        "--summarize-only", str(run_dir),
        "--out", str(out_dir),
        "--input-usd-per-1m", "2.0",
        "--cache-usd-per-1m", "0.5",
        "--output-usd-per-1m", "8.0",
        "--cu-rate-per-gpu-hr", "1.5",
        "--run-domain-verifiers",
        "--emit-pareto-summary",
        "--max-usd", "10.0",
        "--max-cu", "10.0",
    ])
    assert rc == 0

    json_path = out_dir / "v27_benchmark_summary.json"
    csv_path = out_dir / "v27_benchmark_summary.csv"
    pareto_path = out_dir / "run_summary.json"
    assert json_path.is_file()
    assert csv_path.is_file()
    assert pareto_path.is_file()

    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert summary["task_count"] == 4
    assert summary["dev_set_task_count"] == 29
    assert summary["measured_count"] == 3
    assert summary["g1_count"] == 1
    assert summary["g1_rate"] == pytest.approx(0.25)
    assert summary["mean_p"] == pytest.approx((0.5 + 0.25) / 2.0)
    assert summary["mean_o_prime"] == pytest.approx((0.8 + 0.0) / 2.0)
    assert summary["total_tokens"] == {
        "input": 1_900_000,
        "cache": 1_200_000,
        "uncached_input": 700_000,
        "output": 200_000,
    }
    assert summary["cache_hit_pct"] == pytest.approx(63.16, abs=0.01)
    # 0.7M * 2.0 + 1.2M * 0.5 + 0.2M * 8.0 = 1.4 + 0.6 + 1.6 = 3.6 USD
    assert summary["total_cost_usd"] == pytest.approx(3.6)
    # (1800 + 900 + 900 + 0) / 3600 * 1.5 = 1.5 CU
    assert summary["total_cu"] == pytest.approx(1.5)
    assert summary["budget_ok"] is True

    by_id = {t["task_id"]: t for t in summary["tasks"]}
    assert by_id["roof-deck-design"]["p"] == 0.5
    assert by_id["roof-deck-design"]["G"] == 1
    assert by_id["roof-deck-design"]["O_prime"] == 0.8
    assert by_id["roof-deck-design"]["domain_verifier"]["matched"] is False
    assert by_id["data-hall-mep-routing"]["p"] is None
    assert by_id["data-hall-mep-routing"]["G"] == 0
    assert by_id["data-hall-mep-routing"]["O_prime"] is None
    assert by_id["wind-diaphragm-shear"]["exec_status"] == "ok"
    assert by_id["wind-diaphragm-shear"]["input_tokens"] == 500_000
    assert by_id["fire-test-validation-memo"]["p"] is None
    assert by_id["fire-test-validation-memo"]["G"] is None
    assert by_id["fire-test-validation-memo"]["O_prime"] is None

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == run_v27_benchmark.CSV_COLUMNS
        rows = list(reader)
    assert len(rows) == 4
    assert rows[3]["task_id"] == "fire-test-validation-memo"
    assert rows[3]["p"] == ""
    assert rows[3]["G"] == ""
    assert rows[3]["O_prime"] == ""

    # Pareto summary compatibility with scripts/eval_pareto.py
    pareto_dir = tmp_path / "pareto-runs"
    (pareto_dir / "m1").mkdir(parents=True)
    (pareto_dir / "m2").mkdir(parents=True)
    (pareto_dir / "m1" / "run_summary.json").write_text(pareto_path.read_text(encoding="utf-8"), encoding="utf-8")
    (pareto_dir / "m2" / "run_summary.json").write_text(
        json.dumps({
            "model": "openai-compatible/gemma4:26b",
            "ablation_mode": "v2.7",
            "task_count": 4,
            "mean_reward": 0.05,
            "mean_cost_usd": 0.1,
            "total_cost_usd": 0.4,
            "pass_rate": 0.0,
        }),
        encoding="utf-8",
    )
    pareto_report = eval_pareto.evaluate_runs(pareto_dir)
    assert pareto_report["qualified"] is True


def test_summarize_only_unknown_rates_and_budget_breach(tmp_path: Path) -> None:
    ple_repo = tmp_path / "ple"
    _write_synthetic_dev_set(ple_repo, count=29)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _build_synthetic_harbor_run(run_dir)

    # Without rates, cost/cu are explicitly marked unknown and 0.0
    out_unknown = tmp_path / "out-unknown"
    rc_unknown = run_v27_benchmark.main([
        "--ple-repo", str(ple_repo),
        "--summarize-only", str(run_dir),
        "--out", str(out_unknown),
    ])
    assert rc_unknown == 0
    summary_unknown = json.loads((out_unknown / "v27_benchmark_summary.json").read_text(encoding="utf-8"))
    assert summary_unknown["total_cost_usd"] == 0.0
    assert summary_unknown["cost_status"] == "unknown"
    assert summary_unknown["total_cu"] == 0.0
    assert summary_unknown["cu_status"] == "unknown"

    # With budget exceeded, exits with code 2 and records violations
    out_breach = tmp_path / "out-breach"
    rc_breach = run_v27_benchmark.main([
        "--ple-repo", str(ple_repo),
        "--summarize-only", str(run_dir),
        "--out", str(out_breach),
        "--input-usd-per-1m", "2.0",
        "--cache-usd-per-1m", "0.5",
        "--output-usd-per-1m", "8.0",
        "--cu-rate-per-gpu-hr", "1.5",
        "--max-usd", "2.0",
        "--max-cu", "1.0",
    ])
    assert rc_breach == 2
    summary_breach = json.loads((out_breach / "v27_benchmark_summary.json").read_text(encoding="utf-8"))
    assert summary_breach["budget_ok"] is False
    assert len(summary_breach["budget_violations"]) == 2


@pytest.mark.skipif(not REAL_COLAB_RUN.is_dir(), reason="Real colab-gemma4-v25-checks-01 fixture absent")
def test_summarize_real_colab_gemma4_v25_checks_01(tmp_path: Path) -> None:
    out_dir = tmp_path / "real-summary"
    rc = run_v27_benchmark.main([
        "--ple-repo", str(REAL_PLE_REPO),
        "--summarize-only", str(REAL_COLAB_RUN),
        "--out", str(out_dir),
        "--cu-rate-per-gpu-hr", "1.0",
        "--run-domain-verifiers",
        "--emit-pareto-summary",
    ])
    assert rc == 0
    summary = json.loads((out_dir / "v27_benchmark_summary.json").read_text(encoding="utf-8"))
    assert summary["task_count"] == 3
    assert summary["dev_set_task_count"] == 29
    assert summary["g1_count"] == 0
    assert summary["cu_status"] == "known"
    assert summary["total_cu"] == pytest.approx((3535 + 1125 + 1157) / 3600.0, abs=1e-4)
    assert summary["cost_status"] == "unknown"
    by_id = {t["task_id"]: t for t in summary["tasks"]}
    assert by_id["roof-deck-design"]["p"] == pytest.approx(0.107143, abs=1e-6)
    assert by_id["roof-deck-design"]["exec_status"] == "ok"
    assert by_id["wind-diaphragm-shear"]["exec_status"] == "ok"
    assert by_id["data-hall-mep-routing"]["G"] == 0
    assert by_id["data-hall-mep-routing"]["p"] is None
