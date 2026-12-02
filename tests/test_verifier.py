"""Unit tests for deterministic SI/Imperial verifier, equation checker, and blind Skeptic."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.context_waterfall import Pin
from harness.verifier import (
    AdversarialClaimVerdict,
    AdversarialReport,
    EngineeringVerifier,
    UnitDimensionError,
    convert_value,
    parse_unit,
    safe_eval_expr,
)


def test_unit_conversions_si_and_imperial() -> None:
    assert convert_value(100.0, "kN", "N") == pytest.approx(100_000.0)
    assert convert_value(10.0, "kip", "kN") == pytest.approx(44.482216, rel=1e-5)
    assert convert_value(1.0, "ksi", "MPa") == pytest.approx(6.894757, rel=1e-5)
    assert convert_value(25.4, "mm", "in") == pytest.approx(1.0, rel=1e-6)
    assert convert_value(10.0, "kip*ft", "kN*m") == pytest.approx(13.558179, rel=1e-5)
    assert convert_value(2.5, "kW", "W") == pytest.approx(2500.0)
    assert convert_value(1000.0, "mA", "A") == pytest.approx(1.0)
    assert convert_value(2.0, "kOhm", "Ohm") == pytest.approx(2000.0)
    _, dim_v = parse_unit("V")
    _, dim_ir = parse_unit("A*Ohm")
    assert dim_v == dim_ir


def test_unit_dimension_mismatch_raises() -> None:
    with pytest.raises(UnitDimensionError):
        convert_value(50.0, "kN", "MPa")
    with pytest.raises(UnitDimensionError):
        convert_value(12.0, "kN*m", "kN")


def test_safe_equation_checker_and_ast_sandbox() -> None:
    verifier = EngineeringVerifier()
    findings = verifier.check_equations(
        equations=[
            {"id": "ohms_law", "lhs": "V_drop", "rhs": "I_load * R_line", "rel_tol": 1e-4},
            {"id": "moment_fail", "lhs": "M_u", "rhs": "w * L**2 / 8", "rel_tol": 1e-3},
        ],
        variables={"V_drop": 24.0, "I_load": 3.0, "R_line": 8.0, "M_u": 10.0, "w": 2.0, "L": 6.0},
    )
    assert findings[0].passed is True
    assert findings[1].passed is False
    assert "Balance equation 'moment_fail'" in findings[1].repair_directive

    with pytest.raises(ValueError):
        safe_eval_expr("__import__('os').system('echo pwn')", {})


def test_deliverable_schema_and_files(tmp_path: Path) -> None:
    verifier = EngineeringVerifier()
    (tmp_path / "calc.json").write_text('{"ok": true}\n', encoding="utf-8")
    findings = verifier.check_deliverables(
        deliverable={"summary": "Beam design", "quantities": {"M_u": {"value": 90.0, "unit": "kN*m"}}},
        required_fields=["summary", "quantities", "claims"],
        workspace_dir=tmp_path,
        required_files=["calc.json", "missing.csv"],
    )
    by_id = {f.check_id: f for f in findings}
    assert by_id["field:summary"].passed is True
    assert by_id["field:claims"].passed is False
    assert by_id["file:calc.json"].passed is True
    assert by_id["file:missing.csv"].passed is False


def test_blind_skeptic_adversarial_verdict_and_isolation(tmp_path: Path) -> None:
    verifier = EngineeringVerifier()
    pins = [Pin(key="f_y", value=345.0, unit="MPa", source_clause="AISC-360-F2")]
    task_spec = {
        "task_id": "struct-01",
        "discipline": "Structural",
        "required_fields": ["summary", "quantities", "claims"],
        "expected_outputs": {"M_n": {"unit": "kN*m", "expected_value": 120.0, "rel_tol": 0.01}},
        "equations": [{"id": "eq1", "lhs": "M_n", "rhs": "120.0"}],
    }

    # Falsified case: utilization_ratio > 1.0 caught by blind Skeptic
    bad_deliv = {
        "summary": "Overstressed beam",
        "quantities": {"M_n": {"value": 120.0, "unit": "kN*m"}, "utilization_ratio": {"value": 1.18, "unit": "ratio"}},
        "claims": [{"id": "C1", "clause": "AISC-360-F2", "metric_key": "M_n", "value": 120.0, "unit": "kN*m"}],
        "internal_scratchpad": "TOP_SECRET_SOLVER_TRACE",
    }

    captured_payloads: list[dict] = []

    def spy_skeptic(payload: dict) -> AdversarialReport:
        captured_payloads.append(payload)
        return verifier._default_blind_skeptic(payload)

    res_bad = verifier.verify(task_spec, bad_deliv, pins, workspace_dir=tmp_path, skeptic_fn=spy_skeptic)
    assert res_bad.passed is False
    assert res_bad.overall_verdict == "FALSIFIED"
    assert any("utilization_ratio" in d for d in res_bad.repair_directives)
    assert "internal_scratchpad" not in captured_payloads[0]

    # Survived case
    good_deliv = {
        "summary": "Compliant beam",
        "quantities": {"M_n": {"value": 120.0, "unit": "kN*m"}, "utilization_ratio": {"value": 0.82, "unit": "ratio"}},
        "claims": [{"id": "C1", "clause": "AISC-360-F2", "metric_key": "M_n", "value": 120.0, "unit": "kN*m"}],
    }
    res_good = verifier.verify(task_spec, good_deliv, pins, workspace_dir=tmp_path)
    assert res_good.passed is True
    assert res_good.overall_verdict == "SURVIVED"
    assert res_good.reward_score >= 0.9

    # Custom weakened adversarial report
    def weakened_skeptic(_: dict) -> AdversarialReport:
        return AdversarialReport(
            overall_verdict="WEAKENED",
            confidence=0.61,
            claim_verdicts=[
                AdversarialClaimVerdict(
                    claim_id="C1",
                    clause="AISC-360-F2",
                    verdict="WEAKENED",
                    confidence=0.61,
                    skeptic_critique="Missing lateral-torsional buckling factor Cb check.",
                    repair_directive="Compute Cb per AISC Eq. F1-1.",
                )
            ],
            repair_directives=["Compute Cb per AISC Eq. F1-1."],
        )

    res_weak = verifier.verify(task_spec, good_deliv, pins, workspace_dir=tmp_path, skeptic_fn=weakened_skeptic)
    assert res_weak.passed is False
    assert res_weak.overall_verdict == "WEAKENED"
    assert res_weak.confidence == pytest.approx(0.61)
