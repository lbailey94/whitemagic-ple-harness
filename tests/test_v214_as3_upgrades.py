"""Comprehensive unit tests for AS-III Phase A Lane 2 upgrades (v214)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harness.as3_upgrades import (
    BlindFirstVerifier,
    ConstraintSpec,
    MonotonicCEGISGuard,
    SSOTParam,
    SpecLedger,
    check_parametric_ssot,
    extract_iis_unsat_core,
)
from harness.optimizer import ObjectiveOptimizer
from harness.verifier import EarlyWriteCheckpoint, EngineeringVerifier


# ---------------------------------------------------------------------------
# 1. SPEC_LEDGER (Typed Bitemporal Requirement/Amendment Ledger)
# ---------------------------------------------------------------------------


def test_spec_ledger_supersedes_revokes_and_audit(tmp_path: Path) -> None:
    ledger = SpecLedger()
    ledger.add_requirement(
        "REQ-001",
        "Max deflection <= L/240",
        source_doc="RFP_v1.pdf",
        valid_from="2026-12-01T00:00:00Z",
        constraints={"deflection_ratio": 240},
    )
    ledger.add_requirement(
        "REQ-002",
        "Include optional snow-melt sensor",
        source_doc="RFP_v1.pdf",
        valid_from="2026-12-01T00:00:00Z",
    )
    ledger.apply_amendment(
        "AMD-001",
        "Max deflection tightened to <= L/360",
        source_doc="addendum_1.eml",
        supersedes=["REQ-001"],
        revokes=["REQ-002"],
        valid_from="2026-12-05T12:00:00Z",
        constraints={"deflection_ratio": 360},
    )

    active_ids = [e.req_id for e in ledger.active_requirements()]
    assert active_ids == ["AMD-001"]
    assert ledger.entries["REQ-001"].status == "superseded"
    assert ledger.entries["REQ-001"].superseded_by == "AMD-001"
    assert ledger.entries["REQ-002"].status == "revoked"
    assert ledger.entries["REQ-002"].revoked_by == "AMD-001"
    assert ledger.resolve_provenance("REQ-001") == ["REQ-001", "AMD-001"]

    # Audit catches stale claim to REQ-001 and missing AMD-001
    stale_audit = ledger.audit_claimed_requirements(["REQ-001"])
    assert stale_audit["ok"] is False
    assert len(stale_audit["stale_claims"]) == 1
    assert stale_audit["stale_claims"][0]["req_id"] == "REQ-001"
    assert stale_audit["missing_active_reqs"] == ["AMD-001"]

    # Clean claim passes
    ok_audit = ledger.audit_claimed_requirements(["AMD-001"])
    assert ok_audit["ok"] is True

    # JSON persistence round-trip
    out_path = tmp_path / "SPEC_LEDGER.json"
    ledger.save(out_path)
    reloaded = SpecLedger.load(out_path)
    assert [e.req_id for e in reloaded.active_requirements()] == ["AMD-001"]
    assert reloaded.entries["REQ-002"].status == "revoked"

    with pytest.raises(ValueError, match="Self-referential"):
        ledger.apply_amendment("AMD-BAD", "bad", "eml", supersedes=["AMD-BAD"])


# ---------------------------------------------------------------------------
# 2. Phase I Elastic IIS / UNSAT-Core Diagnostics
# ---------------------------------------------------------------------------


def test_iis_extracts_minimal_conflicting_core_across_units() -> None:
    constraints = [
        ConstraintSpec("C_IRREL", "margin", ">=", 0.1),
        ConstraintSpec("C_MIN_LEN", "span_length", ">=", 5.0, unit="m"),
        ConstraintSpec("C_MAX_LEN", "span_length", "<=", 3000.0, unit="mm"),
        ConstraintSpec("C_MAT", "material", "in", ["steel", "aluminum"]),
        ConstraintSpec("C_MAT_NO", "material", "not_in", ["steel", "aluminum"]),
    ]
    report = extract_iis_unsat_core(constraints)
    assert report.feasible is False
    # Minimal core should exclude C_IRREL and isolate the minimal conflict
    assert "C_IRREL" not in report.iis_constraints
    assert len(report.iis_constraints) == 2
    assert set(report.iis_constraints) in (
        {"C_MIN_LEN", "C_MAX_LEN"},
        {"C_MAT", "C_MAT_NO"},
    )
    assert any("[IIS-CONFLICT]" in d for d in report.repair_directives)


def test_iis_assignment_elastic_slack_and_directives() -> None:
    constraints = [
        ConstraintSpec("C_LOAD", "demand", "<=", 100.0, weight=2.0),
        ConstraintSpec("C_SF", "safety_factor", ">=", 1.5, weight=1.0),
    ]
    report = extract_iis_unsat_core(constraints, variables={"demand": 115.0, "safety_factor": 1.6})
    assert report.feasible is False
    assert report.iis_constraints == ["C_LOAD"]
    assert pytest.approx(report.total_elastic_slack, rel=1e-6) == 30.0
    assert len(report.violations) == 1
    assert "115.0" in report.violations[0].explanation
    assert any("delta=15" in d for d in report.repair_directives)


# ---------------------------------------------------------------------------
# 3. Parametric SSOT Consistency Guard
# ---------------------------------------------------------------------------


def test_parametric_ssot_cross_file_unit_and_drift_check(tmp_path: Path) -> None:
    json_f = tmp_path / "summary.json"
    csv_f = tmp_path / "metrics.csv"
    txt_f = tmp_path / "calc.txt"

    json_f.write_text(
        json.dumps({"span_length": {"value": 12000.0, "unit": "mm"}, "safety_factor": 1.65}),
        encoding="utf-8",
    )
    csv_f.write_text("parameter,value,unit\nspan_length,12.0,m\nsafety_factor,1.65,\n", encoding="utf-8")
    txt_f.write_text("span_length = 12.0 m\nsafety_factor: 1.65\n", encoding="utf-8")

    manifest = [
        SSOTParam(name="span_length", value=12.0, unit="m", tol_rel=1e-3),
        SSOTParam(name="safety_factor", value=1.65, unit="", tol_rel=1e-3),
    ]
    ok_rep = check_parametric_ssot(manifest, [json_f, csv_f, txt_f], require_all_present=True)
    assert ok_rep.ok is True
    assert ok_rep.mismatches == []
    assert ok_rep.missing_params == []

    # Introduce numeric drift in CSV and incompatible unit in JSON
    csv_f.write_text("parameter,value,unit\nspan_length,10.5,m\n", encoding="utf-8")
    json_f.write_text(json.dumps({"span_length": {"value": 12.0, "unit": "kg"}}), encoding="utf-8")

    bad_rep = check_parametric_ssot(manifest, [json_f, csv_f, txt_f])
    assert bad_rep.ok is False
    reasons = {m.reason for m in bad_rep.mismatches}
    assert "value_drift" in reasons
    assert any(r.startswith("unit_mismatch") for r in reasons)


# ---------------------------------------------------------------------------
# 4. Measure-Then-Claim (blind-first verifier) + ReLoop L2
# ---------------------------------------------------------------------------


def test_blind_first_measure_then_claim_and_reloop_l2(tmp_path: Path) -> None:
    artifact = tmp_path / "results.json"
    artifact.write_text(json.dumps({"total_cost": 15400.0, "max_stress": 82.5}), encoding="utf-8")

    verifier = BlindFirstVerifier()
    ok_rep = verifier.verify_claims(
        claimed_metrics={"total_cost": 15400.0, "max_stress": 82.5},
        artifact_paths=[artifact],
    )
    assert ok_rep.passed is True
    assert ok_rep.mismatches == []

    # Agent claims wrong cost + unpersisted metric
    bad_rep = verifier.verify_claims(
        claimed_metrics={"total_cost": 12000.0, "unpersisted_metric": 42.0},
        artifact_paths=[artifact],
        require_disk_evidence=True,
    )
    assert bad_rep.passed is False
    assert len(bad_rep.mismatches) == 2
    cost_delta = next(m for m in bad_rep.mismatches if m.metric == "total_cost")
    assert cost_delta.measured_value == 15400.0
    assert cost_delta.claimed_value == 12000.0
    assert cost_delta.delta == 3400.0
    assert "ReLoop L2" in cost_delta.repair_action
    assert "unpersisted_metric" in bad_rep.unverified_claims


# ---------------------------------------------------------------------------
# 5. Monotonic CEGIS Rollback (Guard + ObjectiveOptimizer integration)
# ---------------------------------------------------------------------------


def test_monotonic_cegis_guard_rolls_back_on_g_and_p_regression(tmp_path: Path) -> None:
    tracked = tmp_path / "design.json"
    tracked.write_text('{"x": 10}', encoding="utf-8")

    guard = MonotonicCEGISGuard()
    guard.initialize(G=1, p=0.9, O=50.0, O_prime=0.6, score_s=0.72, tracked_paths=[tracked])

    # Mutate file & regress p (0.9 -> 0.7) at G=1 -> must rollback file!
    tracked.write_text('{"x": 99}', encoding="utf-8")
    dec_p = guard.evaluate_step(
        step_id=1, G=1, p=0.7, O=80.0, O_prime=0.9, score_s=0.82, tracked_paths=[tracked]
    )
    assert dec_p.accepted is False
    assert dec_p.rolled_back is True
    assert dec_p.reason == "cegis_p_regression_rolled_back"
    assert tracked.read_text(encoding="utf-8") == '{"x": 10}'

    # Mutate file & regress G (1 -> 0) -> must rollback file!
    tracked.write_text('{"x": 0}', encoding="utf-8")
    dec_g = guard.evaluate_step(
        step_id=2, G=0, p=0.8, O=90.0, O_prime=0.95, score_s=0.32, tracked_paths=[tracked]
    )
    assert dec_g.accepted is False
    assert dec_g.rolled_back is True
    assert dec_g.reason == "cegis_g_regression_1_to_0"
    assert tracked.read_text(encoding="utf-8") == '{"x": 10}'

    # Monotonic improvement (G=1, p=1.0, O'=0.75) -> accepted
    tracked.write_text('{"x": 12}', encoding="utf-8")
    dec_ok = guard.evaluate_step(
        step_id=3, G=1, p=1.0, O=65.0, O_prime=0.75, score_s=0.85, tracked_paths=[tracked]
    )
    assert dec_ok.accepted is True
    assert dec_ok.rolled_back is False
    assert guard.best is not None and guard.best.p == 1.0


def test_optimizer_cegis_rollback_on_p_regression(tmp_path: Path) -> None:
    verifier = EngineeringVerifier()
    ckpt = EarlyWriteCheckpoint(tmp_path / "ckpts")
    opt = ObjectiveOptimizer(verifier, ckpt)

    task_spec = {
        "task_id": "generic-cegis-test",
        "required_fields": ["summary", "quantities", "claims"],
        "required_files": [],
        "constraints": [
            {"constraint_id": "H1", "metric_key": "x", "op": ">=", "limit": 10.0, "unit": "1", "hard": True},
            {"constraint_id": "S1", "metric_key": "y", "op": "<=", "limit": 5.0, "unit": "1", "hard": False},
        ],
        "equations": [],
        "expected_outputs": {},
        "objective": {"objective_key": "obj", "bound": 10.0, "direction": "maximize", "o_naive": 0.1},
    }
    baseline = {
        "summary": "x=12 y=4 obj=5",
        "quantities": {
            "x": {"value": 12.0, "unit": "1"},
            "y": {"value": 4.0, "unit": "1"},
            "obj": {"value": 5.0, "unit": "1"},
        },
        "claims": [{"id": "C1", "clause": "SPEC", "metric_key": "x", "value": 12.0, "unit": "1"}],
    }
    # Candidate keeps G=1 (x=12) and boosts obj=10 (higher O'), but breaks soft constraint S1 (y=8 -> p drops 1.0 -> 0.5)
    cand_p_regress = {
        "summary": "x=12 y=8 obj=10",
        "quantities": {
            "x": {"value": 12.0, "unit": "1"},
            "y": {"value": 8.0, "unit": "1"},
            "obj": {"value": 10.0, "unit": "1"},
        },
        "claims": [{"id": "C1", "clause": "SPEC", "metric_key": "x", "value": 12.0, "unit": "1"}],
    }
    res = opt.optimize_candidates(
        task_spec=task_spec,
        baseline_deliverable=baseline,
        candidates=[cand_p_regress],
        pins=[],
    )
    assert res.baseline_g_feasible is True
    assert res.rollbacks_count == 1
    assert res.steps[0].rolled_back is True
    assert res.steps[0].reason == "cegis_p_regression_rolled_back"
    assert res.best_score.p == 1.0


# ---------------------------------------------------------------------------
# 6. Zero-Egress / No-Claude / Domain-General Invariants
# ---------------------------------------------------------------------------


def test_as3_upgrades_zero_egress_no_claude_no_task_hardcoding() -> None:
    src = Path(__file__).resolve().parent.parent / "harness" / "as3_upgrades.py"
    text = src.read_text(encoding="utf-8").lower()
    for forbidden in (
        "claude",
        "anthropic",
        "grok",
        "xai",
        "vertex",
        "urllib.request",
        "requests.",
        "httpx",
        "roof-deck-design",
    ):
        assert forbidden not in text, f"Forbidden token {forbidden!r} found in as3_upgrades.py"
