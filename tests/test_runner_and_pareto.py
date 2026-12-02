"""End-to-end tests for CodeSandbox, Merkle receipts, HarnessRunner repair/resume, Pareto & ablations."""

from __future__ import annotations

import json
from pathlib import Path

from harness.code_mode import CodeSandbox
from harness.config import HarnessConfig
from harness.receipts import build_receipt
from harness.runner import HarnessRunner, MockModelAdapter
from scripts.ablate import run_ablation
from scripts.eval_pareto import evaluate_runs
from scripts.run_dev29 import main as run_dev29_main


def _sample_4_discipline_tasks(root: Path) -> Path:
    tasks_dir = root / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        {
            "task_id": "struct_beam_01",
            "discipline": "Structural",
            "prompt": "Compute factored bending moment M_u (kN*m) for uniformly loaded beam.",
            "pins": [
                {"key": "w_u", "value": 24.0, "unit": "kN/m", "source_clause": "ASCE-7-2.3"},
                {"key": "L_span", "value": 6.0, "unit": "m", "source_clause": "AISC-360-F2"},
            ],
            "expected_outputs": {"M_u": {"unit": "kN*m", "expected_value": 108.0, "rel_tol": 0.01}},
            "equations": [{"id": "beam_moment", "lhs": "M_u", "rhs": "w_u * L_span**2 / 8"}],
            "required_files": ["deliverable.json"],
            "reference_python": "w_u = 24.0; L = 6.0; print(f'M_u={w_u * L**2 / 8:.2f} kN*m')",
        },
        {
            "task_id": "civil_culvert_02",
            "discipline": "Civil",
            "prompt": "Compute peak rational runoff Q (m3/s equivalent flow check).",
            "pins": [
                {"key": "C_runoff", "value": 0.65, "unit": "ratio", "source_clause": "FHWA-HEC22"},
                {"key": "i_rain", "value": 80.0, "unit": "mm/hr", "source_clause": "FHWA-HEC22"},
            ],
            "expected_outputs": {"Q_peak": {"unit": "kN", "expected_value": 52.0, "rel_tol": 0.01}},
            "equations": [{"id": "q_balance", "lhs": "Q_peak", "rhs": "C_runoff * i_rain"}],
            "reference_python": "print('Q_peak=52.0')",
        },
        {
            "task_id": "elec_feeder_03",
            "discipline": "Electrical",
            "prompt": "Verify 3-phase feeder apparent power S (kW) and line drop V_drop (V).",
            "pins": [
                {"key": "I_line", "value": 50.0, "unit": "A", "source_clause": "NEC-215.2"},
                {"key": "R_eff", "value": 0.12, "unit": "Ohm", "source_clause": "NEC-Ch9-T9"},
            ],
            "expected_outputs": {"V_drop": {"unit": "V", "expected_value": 6.0, "rel_tol": 0.01}},
            "equations": [{"id": "vdrop_eq", "lhs": "V_drop", "rhs": "I_line * R_eff"}],
            "reference_python": "print('V_drop=6.0 V')",
        },
        {
            "task_id": "mech_shaft_04",
            "discipline": "Mechanical",
            "prompt": "Verify shaft torque T (kN*m) at rated power and speed.",
            "pins": [
                {"key": "P_shaft", "value": 150.0, "unit": "kW", "source_clause": "ASME-B106"},
                {"key": "omega", "value": 100.0, "unit": "1", "source_clause": "ASME-B106"},
            ],
            "expected_outputs": {"T_shaft": {"unit": "kN*m", "expected_value": 1.5, "rel_tol": 0.01}},
            "equations": [{"id": "torque_eq", "lhs": "T_shaft", "rhs": "P_shaft / omega"}],
            "reference_python": "print('T_shaft=1.5 kN*m')",
        },
    ]
    for s in specs:
        tdir = tasks_dir / s["task_id"]
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "task.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")
        (tdir / "inputs.csv").write_text("param,val,unit\nfactor,1.2,ratio\n", encoding="utf-8")
    return tasks_dir


def test_code_sandbox_timeout_spill_and_inspectors(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "data.csv").write_text("id,load_kn\n1,10.5\n2,22.0\n", encoding="utf-8")
    (ws / "spec.json").write_text('{"code": "AISC-360", "grade": "A992"}\n', encoding="utf-8")
    (ws / "plan.dxf").write_text("0\nSECTION\n2\nENTITIES\n0\nLINE\n0\nCIRCLE\n0\nENDSEC\n", encoding="utf-8")

    sb = CodeSandbox(workdir=ws, timeout_seconds=0.5, inline_max_bytes=512)
    # Output spill check
    res_big = sb.run_python("print('X' * 2048)")
    assert res_big.ok is True
    assert res_big.truncated is True
    assert res_big.spill_path is not None
    assert Path(res_big.spill_path).is_file()
    assert len(res_big.stdout.encode("utf-8")) <= 512

    # Timeout check
    res_to = sb.run_python("import time; time.sleep(2.0)")
    assert res_to.ok is False
    assert res_to.timed_out is True

    # File inspectors
    csv_info = sb.inspect_file(ws / "data.csv")
    assert csv_info["row_count"] == 2
    assert csv_info["numeric_stats"]["load_kn"]["max"] == 22.0
    dxf_info = sb.inspect_file(ws / "plan.dxf")
    assert dxf_info["entity_counts"]["LINE"] == 1
    assert dxf_info["entity_counts"]["CIRCLE"] == 1


def test_receipt_is_timestamp_independent() -> None:
    args = dict(
        task_id="t1",
        task_spec={"task_id": "t1"},
        pins=[{"key": "a", "value": 1}],
        code_runs=[{"ok": True, "exit_code": 0, "code_sha256": "abc", "stdout_sha256": "def", "truncated": False, "duration_ms": 12.3}],
        verifier_result={"passed": True, "overall_verdict": "SURVIVED"},
        cost_summary={"cost_usd": 0.001},
        deliverable={"summary": "ok"},
        model_set=["fast-mock", "frontier-mock"],
    )
    r1 = build_receipt(**args, created_at_utc="2026-12-01T00:00:00Z")
    args["code_runs"][0]["duration_ms"] = 99.9
    r2 = build_receipt(**args, created_at_utc="2026-12-02T12:34:56Z")
    assert r1.verify_integrity() is True
    assert r1.receipt_sha256 == r2.receipt_sha256


def test_runner_verifier_repair_loop_and_checkpoint_resume(tmp_path: Path) -> None:
    tasks_dir = _sample_4_discipline_tasks(tmp_path)
    spec = json.loads((tasks_dir / "struct_beam_01" / "task.json").read_text(encoding="utf-8"))
    cfg = HarnessConfig.default_mock_config()
    out_dir = tmp_path / "run"

    runner = HarnessRunner(config=cfg, adapter=MockModelAdapter(simulate_repair_on_iter0=True), output_dir=out_dir)
    res1 = runner.run_task(spec, workspace_dir=tasks_dir / "struct_beam_01", resume=True)
    assert res1.passed is True
    assert res1.verdict == "SURVIVED"
    assert res1.iterations == 2  # iter 0 unit bug caught, repaired on iter 1
    assert set(res1.models_used) == {"fast-mock", "frontier-mock"}
    assert Path(res1.checkpoint_path).is_file()

    # Resume must return cached completed result without spending more budget
    spend_before = runner.router.total_spend_usd
    res2 = runner.run_task(spec, workspace_dir=tasks_dir / "struct_beam_01", resume=True)
    assert res2.receipt["receipt_sha256"] == res1.receipt["receipt_sha256"]
    assert runner.router.total_spend_usd == spend_before


def test_e2e_4_discipline_dual_model_pareto_and_ablation(tmp_path: Path) -> None:
    tasks_dir = _sample_4_discipline_tasks(tmp_path)
    runs_dir = tmp_path / "runs"
    rc = run_dev29_main(
        [
            "--tasks-dir",
            str(tasks_dir),
            "--models",
            "fast-mock,frontier-mock",
            "--mock",
            "--output-dir",
            str(runs_dir),
        ]
    )
    assert rc == 0

    eval_report = evaluate_runs(runs_dir, min_reward=0.138, min_models=2)
    assert eval_report["qualified"] is True
    assert eval_report["dual_model_gate_passed"] is True
    assert eval_report["reward_gate_passed"] is True
    assert eval_report["best_mean_reward"] >= 0.85
    assert len(eval_report["pareto_frontier"]) >= 1

    abl_report = run_ablation(tasks_dir=tasks_dir, output_dir=tmp_path / "ablate", mock=True)
    by_mode = {row["ablation_mode"]: row for row in abl_report["ablations"]}
    assert by_mode["full_pareto_verified"]["mean_reward"] >= by_mode["baseline"]["mean_reward"]
    assert by_mode["full_pareto_verified"]["pass_rate"] == 1.0
