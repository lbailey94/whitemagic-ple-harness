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


def _full_ple_deck_bytes(
    *,
    z2_gov: str = "S08",
    z2_shear_demand: float = 410.0,
    z1_uplift_demand: float = 67.92,
) -> bytes:
    from tests.test_deliverables_v22 import _make_minimal_xlsx_bytes

    return _make_minimal_xlsx_bytes({
        "Zones": [
            ["zone_id", "span_ft", "deck_type", "area_sf"],
            ["Z1", 8.0, "1.5B20", 4000.0],
            ["Z2", 8.0, "1.5B18", 2400.0],
        ],
        "DesignBasis": [
            ["Param", "Value", "Units"],
            ["PG_PSF", 35.0, "psf"],
            ["IS", 1.0, "factor"],
            ["DECK_SW_PSF", 2.1, "psf"],
            ["ROOFING_DL_PSF", 4.88, "psf"],
            ["Omega_b", 1.67, "ASD"],
        ],
        "Drifts": [
            ["zone_id", "location", "drift_height_ft", "surcharge_psf"],
            ["Z1", "SCR-N", 2.4, 38.5],
            ["Z2", "PARAPET", 1.8, 24.0],
        ],
        "CalcSummary": [
            [
                "zone_id",
                "governing_scenario",
                "gravity_demand_psf",
                "gravity_capacity_psf",
                "shear_demand_plf",
                "shear_capacity_plf",
                "uplift_demand_psf",
                "uplift_capacity_psf",
            ],
            ["Z1", "S09", 45.0, 90.0, 210.0, 500.0, z1_uplift_demand, 80.0],
            ["Z2", z2_gov, 45.0, 90.0, z2_shear_demand, 500.0, 41.8, 80.0],
        ],
        "Diaphragm": [
            ["zone_id", "shear_plf", "chord_lb"],
            ["Z1", 210.0, 4200.0],
            ["Z2", z2_shear_demand, 8200.0],
        ],
        "BOM": [
            ["Mark", "DeckType", "Qty"],
            ["D1", "1.5B20", 40],
            ["D2", "1.5B18", 24],
        ],
    })


def _full_ple_register_bytes(*, extra_rows: list[list[object]] | None = None, omit_domains: bool = False) -> bytes:
    from tests.test_deliverables_v22 import _make_minimal_xlsx_bytes

    rows: list[list[object]] = [
        ["document", "clause", "value", "applies_to"],
        ["ASCE 7-22", "7.3", "Ground snow load pg = 35 psf", "All zones"],
        ["ASCE 7-22", "7.7", "Parapet snow drift surcharge", "PARAPET, SCR-N"],
        ["AISI S100-16", "F1.1", "ASD flexure Omega_b = 1.67", "Z1, Z2"],
        ["IBC 2021", "Table 1604.3", "Live load deflection L/240", "Z1, Z2"],
        ["SDI DDM04", "4.2", "Diaphragm allowable shear 500 plf", "Z1, Z2"],
    ]
    if not omit_domains:
        rows.extend([
            ["ASCE 7-22", "12.10", "Chord and collector axial force check", "Perimeter"],
            ["ASCE 7-22", "30.3", "Net C&C wind uplift and fastener sidelap", "Z1, Z2"],
            ["Project Spec", "01 10 00", "Zone layout, openings, BOM cost basis", "All zones"],
        ])
    else:
        rows.extend([
            ["ASCE 7-22", "7.4", "Flat roof snow slope factor Cs = 1.0", "All zones"],
            ["AISI S100-16", "G5", "Web crippling bearing check", "Supports"],
            ["SDI DDM04", "4.3", "Diaphragm stiffness G' check", "All zones"],
        ])
    if extra_rows:
        rows.extend(extra_rows)
    return _make_minimal_xlsx_bytes({"Register": rows})


def _full_ple_md_bytes(
    *,
    include_scr_n: bool = True,
    include_scr_n_pos: bool = True,
    include_pg: bool = True,
    include_risk_cat: bool = True,
    uplift_note: str | None = None,
) -> bytes:
    parts = ["# Roof Deck Design Basis\n"]
    if include_risk_cat:
        parts.append("Building Classification: Risk Category II per ASCE 7-22 Table 1.5-1.\n")
    if include_pg:
        parts.append("Snow Loads: Ground snow load p_g = 35 psf, Importance Factor I_s = 1.0.\n")
    if include_scr_n:
        if include_scr_n_pos:
            parts.append("Obstruction SCR-N: screen wall located at Grid B-4 (x = 40 ft, y = 164 ft).\n")
        else:
            parts.append("Obstruction SCR-N: drift height 2.4 ft and surcharge 38.5 psf.\n")
    parts.append("Obstruction PARAPET: perimeter wall along roof edge (x = 0..240 ft, y = 0..164 ft).\n")
    if uplift_note is not None:
        parts.append(uplift_note + "\n")
    else:
        parts.append(
            "Wind C&C Uplift: Zone 1 gross uplift qh(GCp - GCpi) = 74.2 psf; "
            "subtracting 0.9*D = 6.28 psf (excluding suspended MEP, without adding dead load to capacity) "
            "yields net uplift = 67.92 psf compared against 80.0 psf fastener capacity.\n"
        )
    parts.append("Governing scenarios S01..S10 evaluated for gravity, lateral diaphragm shear, and uplift.\n")
    return "".join(parts).encode("utf-8")


def _write_ple_zip(
    tmp_path: Path,
    *,
    deck_bytes: bytes,
    reg_bytes: bytes,
    md_bytes: bytes,
) -> Path:
    from tests.test_v26_scoring_lift import _good_dxf_bytes

    target = _zip_path(tmp_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr("deck_design.xlsx", deck_bytes)
        archive.writestr("constraint_register.xlsx", reg_bytes)
        archive.writestr("roof_deck_plan.dxf", _good_dxf_bytes())
        archive.writestr("design_basis.md", md_bytes)
    return tmp_path


def test_task_spec_fatal_traps_cover_ple_failure_modes():
    traps_blob = " ".join(TASK_SPEC["fatal_traps"]).lower()
    assert "uplift_demand_psf" in traps_blob
    assert "governing_scenario" in traps_blob
    assert "risk category" in traps_blob
    assert "constraint_register.xlsx" in traps_blob


def test_ple_bundle_full_clean_submission_passes(tmp_path: Path):
    root = _write_ple_zip(
        tmp_path,
        deck_bytes=_full_ple_deck_bytes(),
        reg_bytes=_full_ple_register_bytes(),
        md_bytes=_full_ple_md_bytes(),
    )
    res = verify_deliverables(root)
    assert res["passed"] is True
    assert res["blocking_errors"] == []


def test_ple_calc_summary_governing_scenario_and_overstress(tmp_path: Path):
    root_mismatch = _write_ple_zip(
        tmp_path / "mismatch",
        deck_bytes=_full_ple_deck_bytes(z2_gov="S02", z2_shear_demand=410.0),
        reg_bytes=_full_ple_register_bytes(),
        md_bytes=_full_ple_md_bytes(),
    )
    res_mismatch = verify_deliverables(root_mismatch)
    assert res_mismatch["passed"] is False
    assert "governing_scenario_dcr_mismatch" in res_mismatch["blocking_errors"]
    failed_msgs = " ".join(c["message"] for c in res_mismatch["checks"] if not c["passed"])
    assert "Z2" in failed_msgs and "S02" in failed_msgs

    root_over = _write_ple_zip(
        tmp_path / "over",
        deck_bytes=_full_ple_deck_bytes(z2_gov="S08", z2_shear_demand=540.0),
        reg_bytes=_full_ple_register_bytes(),
        md_bytes=_full_ple_md_bytes(),
    )
    res_over = verify_deliverables(root_over)
    assert res_over["passed"] is False
    assert "calc_summary_overstressed" in res_over["blocking_errors"]


def test_ple_net_uplift_convention_checks(tmp_path: Path):
    root_cap_add = _write_ple_zip(
        tmp_path / "cap_add",
        deck_bytes=_full_ple_deck_bytes(),
        reg_bytes=_full_ple_register_bytes(),
        md_bytes=_full_ple_md_bytes(
            uplift_note="Gross uplift is checked against effective fastener capacity + 0.9*D counterweight."
        ),
    )
    res_cap_add = verify_deliverables(root_cap_add)
    assert res_cap_add["passed"] is False
    assert "gross_uplift_convention_error" in res_cap_add["blocking_errors"]

    root_gross_num = _write_ple_zip(
        tmp_path / "gross_num",
        deck_bytes=_full_ple_deck_bytes(z1_uplift_demand=74.2),
        reg_bytes=_full_ple_register_bytes(),
        md_bytes=_full_ple_md_bytes(
            uplift_note="Zone 1 gross uplift qh(GCp - GCpi) = 74.2 psf; 0.9*D = 6.28 psf."
        ),
    )
    res_gross_num = verify_deliverables(root_gross_num)
    assert res_gross_num["passed"] is False
    assert "gross_uplift_convention_error" in res_gross_num["blocking_errors"]

    root_raw_def = _write_ple_zip(
        tmp_path / "raw_def",
        deck_bytes=_full_ple_deck_bytes(),
        reg_bytes=_full_ple_register_bytes(),
        md_bytes=_full_ple_md_bytes(
            uplift_note="In CalcSummary, uplift_demand_psf = qh(GCp - GCpi) for all zones."
        ),
    )
    res_raw_def = verify_deliverables(root_raw_def)
    assert res_raw_def["passed"] is False
    assert "gross_uplift_convention_error" in res_raw_def["blocking_errors"]


def test_ple_design_basis_narrative_completeness(tmp_path: Path):
    cases = [
        ("missing_loc", dict(include_scr_n=False)),
        ("unpositioned_loc", dict(include_scr_n_pos=False)),
        ("missing_pg", dict(include_pg=False)),
        ("missing_risk_cat", dict(include_risk_cat=False)),
    ]
    for name, kwargs in cases:
        root = _write_ple_zip(
            tmp_path / name,
            deck_bytes=_full_ple_deck_bytes(),
            reg_bytes=_full_ple_register_bytes(),
            md_bytes=_full_ple_md_bytes(**kwargs),
        )
        res = verify_deliverables(root)
        assert res["passed"] is False, name
        assert "design_basis_incomplete" in res["blocking_errors"], name


def test_ple_constraint_register_hygiene_and_coverage(tmp_path: Path):
    root_nums = _write_ple_zip(
        tmp_path / "too_many_nums",
        deck_bytes=_full_ple_deck_bytes(),
        reg_bytes=_full_ple_register_bytes(
            extra_rows=[["ASCE 7-22", "1.2", "10, 20, 30, 40, 50, 60, 70, 80, 90", "All"]]
        ),
        md_bytes=_full_ple_md_bytes(),
    )
    res_nums = verify_deliverables(root_nums)
    assert res_nums["passed"] is False
    assert "register_row_too_many_numbers" in res_nums["blocking_errors"]

    root_cov = _write_ple_zip(
        tmp_path / "missing_domains",
        deck_bytes=_full_ple_deck_bytes(),
        reg_bytes=_full_ple_register_bytes(omit_domains=True),
        md_bytes=_full_ple_md_bytes(),
    )
    res_cov = verify_deliverables(root_cov)
    assert res_cov["passed"] is False
    assert "incomplete_constraint_register_coverage" in res_cov["blocking_errors"]
    cov_msgs = " ".join(c["message"] for c in res_cov["checks"] if not c["passed"])
    assert "chord/collector/overstrength" in cov_msgs
    assert "150" in cov_msgs
