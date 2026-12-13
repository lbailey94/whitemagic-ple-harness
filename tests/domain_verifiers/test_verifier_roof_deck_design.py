"""Pytest suite for verifier_roof_deck_design. All cases are deterministic."""

import json
import zipfile
from pathlib import Path

import pytest

from harness.domain_verifiers.verifier_roof_deck_design import (
    TASK_SPEC,
    check_deck_flexure_asd,
    check_diaphragm_shear_and_chord,
    check_live_load_deflection,
    check_net_uplift_attachment,
    verify_deliverables,
)


def _allowable_moment(se=0.148, fy_ksi=33.0, omega=1.67):
    return (fy_ksi * 1000.0) * se / omega


def test_task_spec_lists_standards_and_traps():
    assert TASK_SPEC["id"] == "roof-deck-design"
    assert TASK_SPEC["grading"] == "checks"
    assert len(TASK_SPEC["governing_standards"]) >= 4
    assert len(TASK_SPEC["fatal_traps"]) >= 6
    assert TASK_SPEC["deliverables"][0].endswith("submission.zip")


def test_flexure_nominal_service_load_passes():
    result = check_deck_flexure_asd(
        dead_load=15.0,
        live_roof_load=20.0,
        span=6.0,
        section_modulus_in3_per_ft=0.148,
        Fy_ksi=33.0,
    )
    assert result.passed
    assert result.measured == pytest.approx(35.0 * 6.0 ** 2 / 8.0 * 12.0)
    assert result.expected == pytest.approx(_allowable_moment())
    assert result.measured < result.expected


def test_flexure_unity_boundary_then_overload():
    se = 0.148
    span = 6.0
    allowable = _allowable_moment(se=se)
    w_unity = allowable * 8.0 / (span ** 2 * 12.0)
    at_limit = check_deck_flexure_asd(w_unity, 0.0, span, se, 33.0)
    over = check_deck_flexure_asd(w_unity + 0.05, 0.0, span, se, 33.0)
    assert at_limit.passed
    assert at_limit.measured == pytest.approx(allowable, rel=1e-9)
    assert not over.passed
    assert over.measured > over.expected


def test_phi_used_as_omega_is_rejected():
    result = check_deck_flexure_asd(15.0, 20.0, 6.0, 0.148, 33.0, omega=0.90)
    assert not result.passed
    assert result.expected == pytest.approx(1.67)
    assert result.measured == pytest.approx(0.90)


def test_span_inches_mislabeled_as_feet_fails_and_inch_label_passes():
    mislabeled = check_deck_flexure_asd(15.0, 20.0, 72.0, 0.148, 33.0, span_unit="ft")
    labeled = check_deck_flexure_asd(15.0, 20.0, 72.0, 0.148, 33.0, span_unit="in")
    feet = check_deck_flexure_asd(15.0, 20.0, 6.0, 0.148, 33.0, span_unit="ft")
    assert not mislabeled.passed
    assert labeled.passed
    assert labeled.measured == pytest.approx(feet.measured)


def test_ksf_magnitude_trap_and_valid_ksf_conversion():
    trapped = check_deck_flexure_asd(15.0, 35.0, 6.0, 0.148, 33.0, live_unit="ksf")
    converted = check_deck_flexure_asd(0.015, 0.020, 6.0, 0.148, 33.0, dead_unit="ksf", live_unit="ksf")
    psi = check_deck_flexure_asd(15.0, 20.0, 6.0, 0.148, 33.0, live_unit="psi")
    assert not trapped.passed
    assert not psi.passed
    assert converted.passed
    assert converted.measured == pytest.approx(35.0 * 36.0 / 8.0 * 12.0)


def test_composite_fill_and_deflection_limit():
    composite = check_deck_flexure_asd(15.0, 20.0, 6.0, 0.148, 33.0, concrete_fill_in=2.5)
    short = check_live_load_deflection(20.0, 6.0, 0.22)
    long = check_live_load_deflection(20.0, 12.0, 0.22)
    length_in = 72.0
    w = 20.0 / 12.0
    delta_6 = 5.0 * w * length_in ** 4 / (384.0 * 29500.0 * 1000.0 * 0.22)
    assert not composite.passed
    assert short.passed
    assert short.measured == pytest.approx(delta_6)
    assert short.expected == pytest.approx(72.0 / 240.0)
    assert not long.passed
    assert long.measured > long.expected


def test_diaphragm_chord_pass_and_shear_failure():
    ok = check_diaphragm_shear_and_chord(12000.0, 80.0, 40.0, 450.0, 8000.0)
    shear_fail = check_diaphragm_shear_and_chord(12000.0, 80.0, 40.0, 250.0, 8000.0)
    pattern_fail = check_diaphragm_shear_and_chord(12000.0, 80.0, 40.0, 450.0, 8000.0, pattern_matches_table=False)
    assert ok.passed
    assert ok.measured == pytest.approx(6000.0 / 8000.0)
    assert not shear_fail.passed
    assert shear_fail.measured == pytest.approx((12000.0 / 40.0) / 250.0)
    assert not pattern_fail.passed


def test_uplift_demand_pass_fail_and_dead_hold_down():
    passing = check_net_uplift_attachment(15.0, 25.0, 30.0)
    failing = check_net_uplift_attachment(15.0, 25.0, 10.0)
    held = check_net_uplift_attachment(20.0, 10.0, 5.0)
    assert passing.passed
    assert passing.measured == pytest.approx(25.0 - 0.6 * 15.0)
    assert not failing.passed
    assert held.passed
    assert held.measured == pytest.approx(0.0)


def _good_note():
    return (
        "GRAVITY moment 1890.0 lb-in\n"
        "DEFLECTION delta 0.090 in limit 0.300\n"
        "DIAPHRAGM shear 300.0 plf\n"
        "CHORD force 6000.0 lb\n"
    )


def _zip_path(tmp_path: Path) -> Path:
    relative = TASK_SPEC["deliverables"][0].lstrip("/")
    return tmp_path / relative


def test_deliverable_zip_pass(tmp_path: Path):
    target = _zip_path(tmp_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr("ROOF_DECK_CALC.txt", _good_note())
    report = verify_deliverables(tmp_path, final_message="")
    assert report["passed"] is True
    assert report["blocking_errors"] == []
    assert report["score_estimate"] == pytest.approx(1.0)


def test_deliverable_empty_corrupt_and_incomplete_cases(tmp_path: Path):
    missing = verify_deliverables(tmp_path)
    assert missing["passed"] is False
    assert missing["score_estimate"] == pytest.approx(0.0)
    assert missing["blocking_errors"]

    empty_path = _zip_path(tmp_path)
    empty_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(empty_path, "w"):
        pass
    empty = verify_deliverables(tmp_path)
    assert empty["passed"] is False
    assert any("missing" in err or "token" in err or "numeric" in err for err in empty["blocking_errors"])

    empty_path.write_bytes(b"not-a-zip")
    corrupt = verify_deliverables(tmp_path)
    assert corrupt["passed"] is False
    assert "corrupt_or_empty_zip" in corrupt["blocking_errors"]

    with zipfile.ZipFile(empty_path, "w") as archive:
        archive.writestr("ROOF_DECK_CALC.txt", "GRAVITY only, no decimals\n")
    weak = verify_deliverables(tmp_path, final_message="TODO placeholder")
    assert weak["passed"] is False
    assert "incomplete_final_message" in weak["blocking_errors"]


def _deck_claims(**overrides) -> dict:
    payload = {
        "dead_load": 20.0,
        "live_roof_load": 20.0,
        "span": 10.0,
        "span_unit": "ft",
        "section_modulus_in3_per_ft": 0.2004,
        "Fy_ksi": 50.0,
        "omega": 1.67,
        "concrete_fill_in": 0.0,
    }
    payload.update(overrides)
    return payload


def _calc_note(cost: str = "125000", omega: bool = True) -> str:
    factor = "Omega_b = 1.67" if omega else "phi = 0.90"
    return (
        f"GRAVITY {factor} span 10.0 ft\n"
        "DEFLECTION 0.090 in\n"
        "DIAPHRAGM 300.0 plf\n"
        "CHORD 6000.0 lb\n"
        f"installed_cost: {cost}\n"
    )


def test_infinite_cost_and_phi_fail(tmp_path: Path):
    target = _zip_path(tmp_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr("ROOF_DECK_CALC.txt", _calc_note(cost="inf", omega=False))
        archive.writestr("deck_claims.json", json.dumps(_deck_claims(omega=0.90)))
    result = verify_deliverables(tmp_path)
    assert result["passed"] is False
    blob = " ".join(result["blocking_errors"]).lower()
    assert "non-finite" in blob or "cost" in blob
    assert "1.67" in blob or "omega" in blob


def test_inches_labeled_as_feet_fail_and_inches_pass(tmp_path: Path):
    target = _zip_path(tmp_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr("ROOF_DECK_CALC.txt", _calc_note())
        archive.writestr("deck_claims.json", json.dumps(_deck_claims(span=120.0, span_unit="ft")))
    bad = verify_deliverables(tmp_path)
    assert bad["passed"] is False
    assert any("span" in err.lower() for err in bad["blocking_errors"])

    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr("ROOF_DECK_CALC.txt", _calc_note())
        archive.writestr("deck_claims.json", json.dumps(_deck_claims(span=120.0, span_unit="in")))
    good = verify_deliverables(tmp_path)
    assert good["passed"] is True
    assert good["blocking_errors"] == []


def test_unity_flexure_boundary_passes_and_overload_fails(tmp_path: Path):
    target = _zip_path(tmp_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr("ROOF_DECK_CALC.txt", _calc_note())
        archive.writestr("deck_claims.json", json.dumps(_deck_claims()))
    ok = verify_deliverables(tmp_path)
    assert ok["passed"] is True
    assert ok["blocking_errors"] == []

    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr("ROOF_DECK_CALC.txt", _calc_note())
        archive.writestr("deck_claims.json", json.dumps(_deck_claims(dead_load=20.5)))
    over = verify_deliverables(tmp_path)
    assert over["passed"] is False


def test_deck_claims_nonfinite_rejected(tmp_path: Path):
    target = _zip_path(tmp_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr("ROOF_DECK_CALC.txt", _calc_note())
        archive.writestr(
            "deck_claims.json",
            '{"dead_load": 20.0, "live_roof_load": 20.0, "span": 10.0, '
            '"section_modulus_in3_per_ft": 0.2004, "Fy_ksi": Infinity}',
        )
    res = verify_deliverables(tmp_path)
    assert res["passed"] is False
    assert any("non-finite" in err.lower() for err in res["blocking_errors"])


def test_integer_only_calc_writeup_passes(tmp_path: Path):
    target = _zip_path(tmp_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr(
            "ROOF_DECK_CALC.txt",
            "GRAVITY moment 1890 lb-in\n"
            "DEFLECTION 1 in\n"
            "DIAPHRAGM shear 300 plf\n"
            "CHORD force 6000 lb\n",
        )
    res = verify_deliverables(tmp_path)
    assert res["passed"] is True


def test_ple_bundle_cannot_be_bypassed_by_calc_txt(tmp_path: Path):
    target = _zip_path(tmp_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    from tests.test_v26_scoring_lift import _good_md_bytes, _register_xlsx_bytes, _roof_deck_xlsx_bytes

    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr("ROOF_DECK_CALC.txt", _calc_note())
        archive.writestr("deck_design.xlsx", _roof_deck_xlsx_bytes(one_row_z1=True, inf_cell=True))
        archive.writestr("constraint_register.xlsx", _register_xlsx_bytes(8))
        archive.writestr("roof_deck_plan.dxf", b"0\nSECTION\n2\nENTITIES\n" + b"0" * 200)
        archive.writestr("design_basis.md", _good_md_bytes())
    res = verify_deliverables(tmp_path)
    assert res["passed"] is False
    assert "stub_deck_sheets" in res["blocking_errors"]
