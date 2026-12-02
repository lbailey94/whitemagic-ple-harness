"""Unit tests for PLE scoring dynamics, G=1 early-write checkpointing, and O' optimizer rollback."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

try:  # Pre-import optional scipy outside test body so pytest-hygiene sees no warning-filter leak
    import scipy.optimize  # noqa: F401
except ImportError:
    pass

from harness.context_waterfall import Pin
from harness.optimizer import ObjectiveOptimizer, ParamBound
from harness.verifier import EarlyWriteCheckpoint, EngineeringVerifier, compute_ple_score


def test_ple_scoring_formula_and_g_gate_cap() -> None:
    # G=0 caps s at 0.4 * p regardless of O
    s_infeasible = compute_ple_score(p=0.75, G=0, O=1.0, O_naive=0.2)
    assert s_infeasible.G == 0
    assert s_infeasible.s == pytest.approx(0.30)

    # G=1 unlocks 0.6 * O'
    s_feasible = compute_ple_score(p=1.0, G=1, O=0.6, O_naive=0.2)
    # O' = (0.6 - 0.2) / (1.0 - 0.2) = 0.5 -> s = 0.4*1.0 + 0.6*1*0.5 = 0.70
    assert s_feasible.O_prime == pytest.approx(0.5)
    assert s_feasible.s == pytest.approx(0.70)


def test_early_write_checkpoint_persists_g1_and_restores_mutated_files(tmp_path: Path) -> None:
    verifier = EngineeringVerifier()
    ckpt = EarlyWriteCheckpoint(tmp_path / "ckpts")
    ws = tmp_path / "ws"
    ws.mkdir()

    task_spec = {
        "task_id": "beam_opt_01",
        "required_fields": ["summary", "quantities", "claims"],
        "required_files": ["design.json"],
        "constraints": [
            {"constraint_id": "util_cap", "metric_key": "utilization_ratio", "op": "<=", "limit": 1.0, "unit": "ratio", "hard": True},
        ],
        "objective": {"objective_key": "cost", "bound": 100.0, "direction": "minimize", "o_naive": 0.2},
    }
    pins = [Pin(key="f_y", value=345.0, unit="MPa", source_clause="AISC-360")]

    bad_deliv = {
        "summary": "Infeasible",
        "quantities": {"utilization_ratio": {"value": 1.15, "unit": "ratio"}, "cost": {"value": 90.0, "unit": "1"}},
        "claims": [{"id": "C1", "clause": "AISC-360", "metric_key": "utilization_ratio", "value": 1.15, "unit": "ratio"}],
    }
    (ws / "design.json").write_text(json.dumps(bad_deliv), encoding="utf-8")
    ver_bad = verifier.verify(task_spec, bad_deliv, pins, workspace_dir=ws)
    assert ver_bad.score_breakdown.G == 0
    with pytest.raises(ValueError):
        ckpt.persist_g1("beam_opt_01", bad_deliv, ver_bad.score_breakdown, ver_bad)

    good_deliv = {
        "summary": "Feasible baseline",
        "quantities": {"utilization_ratio": {"value": 0.75, "unit": "ratio"}, "cost": {"value": 160.0, "unit": "1"}},
        "claims": [{"id": "C1", "clause": "AISC-360", "metric_key": "utilization_ratio", "value": 0.75, "unit": "ratio"}],
    }
    (ws / "design.json").write_text(json.dumps(good_deliv, sort_keys=True), encoding="utf-8")
    ver_good = verifier.verify(task_spec, good_deliv, pins, workspace_dir=ws)
    assert ver_good.score_breakdown.G == 1

    ckpt.persist_g1(
        "beam_opt_01",
        good_deliv,
        ver_good.score_breakdown,
        ver_good,
        workspace_dir=ws,
        tracked_files=["design.json"],
    )

    # Corrupt file on disk and verify restore_g1 restores exact G=1 snapshot
    (ws / "design.json").write_text("CORRUPTED", encoding="utf-8")
    restored = ckpt.restore_g1("beam_opt_01", workspace_dir=ws)
    assert restored is not None
    assert json.loads((ws / "design.json").read_text(encoding="utf-8")) == good_deliv


def test_optimizer_improves_objective_and_rolls_back_on_g0_regression(tmp_path: Path) -> None:
    verifier = EngineeringVerifier()
    ckpt = EarlyWriteCheckpoint(tmp_path / "ckpts")
    optimizer = ObjectiveOptimizer(verifier, ckpt)
    ws = tmp_path / "ws"
    ws.mkdir()

    # Design problem: minimize section area x (cost = 10 * x), bound = 100.0 (x_min = 10.0)
    # Hard constraint: stress = 1000 / x <= 100 MPa (so x >= 10.0 is G=1, x < 10.0 is G=0)
    task_spec = {
        "task_id": "truss_opt_02",
        "required_fields": ["summary", "quantities", "claims"],
        "required_files": ["design.json"],
        "constraints": [
            {"constraint_id": "stress_limit", "metric_key": "stress", "op": "<=", "limit": 100.0, "unit": "MPa", "hard": True},
        ],
        "objective": {"objective_key": "cost", "bound": 100.0, "direction": "minimize", "o_naive": 0.25},
    }
    pins = [Pin(key="sigma_allow", value=100.0, unit="MPa", source_clause="AISC-D2")]

    def build_design(params: dict[str, float]) -> dict[str, Any]:
        x = params["area"]
        stress = 1000.0 / max(x, 0.1)
        cost = 10.0 * x
        deliv = {
            "summary": f"Section area={x:.3f}",
            "quantities": {
                "stress": {"value": stress, "unit": "MPa"},
                "cost": {"value": cost, "unit": "1"},
            },
            "claims": [{"id": "C1", "clause": "AISC-D2", "metric_key": "stress", "value": stress, "unit": "MPa"}],
        }
        # Simulate side-effect write to workspace file during optimization
        (ws / "design.json").write_text(json.dumps(deliv), encoding="utf-8")
        return deliv

    res = optimizer.optimize_parametric(
        task_spec=task_spec,
        bounds=[ParamBound(name="area", low=5.0, high=30.0, initial=25.0, step=2.5)],
        builder=build_design,
        pins=pins,
        workspace_dir=ws,
        tracked_files=["design.json"],
        max_iters=30,
        use_scipy=True,
    )

    assert res.baseline_g_feasible is True
    assert res.best_score.G == 1
    assert res.best_score.s > res.initial_score.s
    assert res.best_score.O_prime > res.initial_score.O_prime
    assert res.best_params["area"] >= 10.0
    assert res.rollbacks_count >= 1  # tried infeasible area < 10.0 and rolled back!
    # File on disk must match the verified G=1 best deliverable, never an infeasible step
    on_disk = json.loads((ws / "design.json").read_text(encoding="utf-8"))
    assert on_disk["quantities"]["stress"]["value"] <= 100.0 + 1e-6


def test_optimizer_candidate_rollback_preserves_last_g1_state(tmp_path: Path) -> None:
    verifier = EngineeringVerifier()
    ckpt = EarlyWriteCheckpoint(tmp_path / "ckpts")
    optimizer = ObjectiveOptimizer(verifier, ckpt)

    task_spec = {
        "task_id": "cand_opt_03",
        "required_fields": ["summary", "quantities", "claims"],
        "constraints": [
            {"constraint_id": "deflection", "metric_key": "defl", "op": "<=", "limit": 20.0, "unit": "mm", "hard": True},
        ],
        "objective": {"objective_key": "cost", "bound": 50.0, "direction": "minimize", "o_naive": 0.0},
    }
    pins = [Pin(key="L_defl", value=20.0, unit="mm", source_clause="IBC-1604")]

    base = {
        "summary": "Baseline",
        "quantities": {"defl": {"value": 10.0, "unit": "mm"}, "cost": {"value": 100.0, "unit": "1"}},
        "claims": [{"id": "C1", "clause": "IBC-1604", "metric_key": "defl", "value": 10.0, "unit": "mm"}],
    }
    better_g1 = {
        "summary": "Optimized G=1",
        "quantities": {"defl": {"value": 18.0, "unit": "mm"}, "cost": {"value": 60.0, "unit": "1"}},
        "claims": [{"id": "C1", "clause": "IBC-1604", "metric_key": "defl", "value": 18.0, "unit": "mm"}],
    }
    broken_g0 = {
        "summary": "Broken G=0",
        "quantities": {"defl": {"value": 24.0, "unit": "mm"}, "cost": {"value": 40.0, "unit": "1"}},
        "claims": [{"id": "C1", "clause": "IBC-1604", "metric_key": "defl", "value": 24.0, "unit": "mm"}],
    }

    res = optimizer.optimize_candidates(
        task_spec=task_spec,
        baseline_deliverable=base,
        candidates=[better_g1, broken_g0],
        pins=pins,
    )
    assert res.best_score.G == 1
    assert res.best_deliverable["summary"] == "Optimized G=1"
    assert res.rollbacks_count == 1
    assert res.steps[0].accepted is True
    assert res.steps[1].rolled_back is True
