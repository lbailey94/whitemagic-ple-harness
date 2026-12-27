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


def _v210_clean_deck_bytes(
    *,
    zones_rows: list[list[object]] | None = None,
    bom_rows: list[list[object]] | None = None,
    calc_rows: list[list[object]] | None = None,
) -> bytes:
    from tests.test_deliverables_v22 import _make_minimal_xlsx_bytes

    default_zones: list[list[object]] = [
        ["zone_id", "x0_ft", "y0_ft", "x1_ft", "y1_ft", "gage", "support_pattern", "sidelap_type", "sidelap_per_span"],
        ["Z1", 0, 0, 18, 120, 18, "36/9", "SCREW-10", 4],
        ["Z2", 18, 0, 42, 120, 20, "36/9", "BP", 4],
        ["Z3", 42, 0, 60, 120, 18, "36/7", "SCREW-10", 3],
        ["Z3", 60, 0, 120, 48, 18, "36/7", "SCREW-10", 3],
        ["Z3", 60, 48, 96, 60, 18, "36/7", "SCREW-10", 3],
        ["Z3", 108, 48, 120, 60, 18, "36/7", "SCREW-10", 3],
        ["Z3", 60, 60, 120, 120, 18, "36/7", "SCREW-10", 3],
    ]
    # 120x120 = 14400 sf minus RO-1 [96,108]x[48,60] (144 sf) = 14256 sf
    # Z2 (20 ga) = 24*120 = 2880 sf; Z1+Z3 (18 ga) = 11376 sf
    default_bom: list[list[object]] = [
        ["item", "quantity", "unit"],
        ["deck area 18 gage", 11376, "sf"],
        ["deck area 20 gage", 2880, "sf"],
        ["sidelap connectors SCREW-10", 3200, "ea"],
        ["sidelap connectors BP", 960, "ea"],
    ]
    default_calc: list[list[object]] = [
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
        ["Z1", "S08", 90.2, 176.23, 850.0, 1039.5, 94.2, 119.75],
        ["Z2", "S07", 90.2, 106.0, 450.0, 521.5, 67.9, 80.0],
        ["Z3", "S04", 160.94, 176.23, 600.0, 742.7, 67.2, 99.44],
    ]
    return _make_minimal_xlsx_bytes({
        "Zones": zones_rows if zones_rows is not None else default_zones,
        "DesignBasis": [
            ["key", "value"],
            ["PG_PSF", 63.0],
            ["IS", 1.1],
            ["PF_PSF", 43.66],
            ["COLLATERAL_DL_PSF", 10.5],
            ["DECK_SW_PSF", 2.0],
            ["IE", 1.25],
        ],
        "Drifts": [
            ["location", "face", "peak_surcharge_psf", "band_from_ft", "band_to_ft"],
            ["MEP-PH-1", "W", 104.28, 60.0, 41.2],
            ["PARAPET", "N", 34.01, 119.33, 107.07],
        ],
        "CalcSummary": calc_rows if calc_rows is not None else default_calc,
        "Diaphragm": [
            ["scenario", "direction", "max_shear_plf", "max_deflection_in", "chord_force_kip", "collector_force_kip", "classification"],
            ["S07", "X", 450.0, 0.85, 22.0, 22.0, "SEMI-RIGID"],
            ["S08", "Y", 850.0, 1.32, 24.0, 48.0, "SEMI-RIGID"],
        ],
        "BOM": bom_rows if bom_rows is not None else default_bom,
    })


def _v210_clean_register_bytes(*, extra_rows: list[list[object]] | None = None, omit_framing: bool = False) -> bytes:
    from tests.test_deliverables_v22 import _make_minimal_xlsx_bytes

    rows: list[list[object]] = [
        ["document", "clause", "value", "applies_to"],
        ["T-118", "Section 1", "Rev C governs over prior rev; superseded revisions excluded", "Document precedence"],
        ["DC2-A-STR_Roof_Structure_Model_RevC.ifc", "Model", "120 ft x 120 ft footprint; 6 ft module", "Roof layout"],
        ["Joist_and_Joist_Girder_Schedule.xlsx", "26K9", "6 ft o.c. joist spacing", "All bays"],
        ["Rooftop_Equipment_Schedule.xlsx", "MEP-PH-1", "Obstruction 60..90 ft; clear height 5.0 ft threshold", "Drift"],
        ["S-101", "Plan", "RO-1 opening [96,108]x[48,60]", "No deck over openings"],
        ["EOR-DC-RD-01 Rev 2", "Section 3", "10.5 psf collateral dead load; D + S and 0.9*D load combinations", "All zones"],
        ["NORDECK B-36", "Table 2-1", "2.0 psf for 20 ga, 2.5 psf for 18 ga deck self-weight; 450 psf allowable gravity", "Gravity and uplift"],
        ["EOR-DC-RD-01 Rev 2", "Clause 4.2", "Lr = 20 psf live load", "All zones"],
        ["SNOW-2026-014 Rev 0", "Table 2-1", "Risk Category III UFC 3-301 pg = 63 psf ground snow; gamma = 21 pcf", "All zones"],
        ["EOR-DC-RD-01 Rev 2", "Clause 5.4", "pf = 43.66 psf and drift surcharge", "PARAPET, MEP-PH-1"],
        ["ASCE 7-22", "Chapter 30", "qh = 29.93 psf, zone width a = 12 ft, GCp = -2.8, C&C uplift minus 0.9 dead counterweight", "All zones"],
        ["ASCE 7-22", "Section 12.10", "SDS = 0.44, Ie = 1.25 seismic Omega_0 = 2.0, 20% snow wpx; wind speed 115 mph, 140 kip", "Diaphragm"],
        ["SDI DDM04", "Table 4", "Diaphragm shear Sn = 850 plf, stiffness G' = 35 kip/in, in-plane deflection 1.5 in, SEMI-RIGID", "All zones"],
        ["LAT-2026-003 Rev 1", "Table 6-1", "Chord tensile capacity 58 kip; collector splice 58 kip; frame stiffness 68 kip/in; orthogonal torsion", "Perimeter"],
        ["AISI S100", "G5", "End reaction Rn = 1200 plf, 3.0 in bearing; pull-over Pnov head diameter 0.50 in", "18 and 20 ga"],
        ["NORDECK B-36 2026", "Table 6-2 Note", "20 gage and thicker, 12 in sidelap", "Button punch BP; boundary 36/7 per span"],
        ["2024 IBC", "1604.3", "L/240 live deflection; 0.75 in construction load", "All zones"],
        ["Deck Stock Availability", "Lead Time", "4 weeks; maximum 4 patterns", "Procurement"],
        ["29 CFR 1926.754(e)(3)", "Safety", "Opening cover secured; Cost Plan 3.05 USD/sf rate", "Openings and BOM"],
    ]
    if omit_framing:
        rows = [r for r in rows if "Joist_and_Joist_Girder_Schedule" not in str(r[0]) and "26K9" not in str(r[1])]
    if extra_rows:
        rows.extend(extra_rows)
    return _make_minimal_xlsx_bytes({"Register": rows})


def _v210_clean_md_bytes(*, uplift_line: str | None = None) -> bytes:
    if uplift_line is None:
        uplift_line = (
            "Wind C&C Uplift: gross uplift qh(GCp - GCpi) = 101.2 psf; "
            "subtracting 0.9 * (4.5 + 2.5) = 6.3 psf gives net uplift = 94.9 psf "
            "resisted by phi_t * Pnov / A_trib.\n"
        )
    text = (
        "# Roof Deck Design Basis\n"
        "Building Classification: Risk Category III per ASCE 7-22. Footprint: 120 ft x 120 ft footprint.\n"
        "Governing docs: `DC2-A-STR_Roof_Structure_Model_RevC.ifc`, `Joist_and_Joist_Girder_Schedule.xlsx`, "
        "`Rooftop_Equipment_Schedule.xlsx`, `S-101`, `2024 IBC`, `AISI S100`, `SDI`, `29 CFR 1926.754(e)(3)`. "
        "(Superseded `A-201 Rev B` is excluded.)\n"
        "Framed openings (`RO-1` [96,108]x[48,60]).\n"
        "Snow: Ground snow load p_g = 63 psf; PF_PSF = 43.66 psf. Collateral dead load = 10.5 psf "
        "(1.6 psf for 22 ga, 2.0 psf for 20 ga, 2.5 psf for 18 ga).\n"
        "Obstructions:\n"
        "- `MEP-PH-1` (`x = 60.0 ft` to `90.0 ft`, `y = 60.0 ft` to `120.0 ft`) face W surcharge 104.28 psf.\n"
        "- `PARAPET` (`y = 119.33 ft` along north edge) face N surcharge 34.01 psf.\n"
        + uplift_line
    )
    return text.encode("utf-8")


def test_v210_clean_full_scale_bundle_passes_including_drift_edge_overlap(tmp_path: Path):
    """Z2 [18,42]x[0,120] touches MEP-PH-1 W band [41.2,60] by 0.8 ft; linear decay gives ~60.6 <= 106 psf."""
    root = _write_ple_zip(
        tmp_path,
        deck_bytes=_v210_clean_deck_bytes(),
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=_v210_clean_md_bytes(),
    )
    res = verify_deliverables(root)
    assert res["passed"] is True, res
    assert res["blocking_errors"] == []


def test_v210_uplift_resisted_by_dead_plus_phit_fails(tmp_path: Path):
    root = _write_ple_zip(
        tmp_path,
        deck_bytes=_v210_clean_deck_bytes(),
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=_v210_clean_md_bytes(
            uplift_line="Net LRFD uplift Zone 3 -101.2 psf. Resisted by `0.9 * (4.5 + deck_wt)` plus `phi_t * Pnov / A_trib`.\n"
        ),
    )
    res = verify_deliverables(root)
    assert res["passed"] is False
    assert "gross_uplift_convention_error" in res["blocking_errors"]


def test_v210_zones_geometry_gap_overlap_and_opening_conflict(tmp_path: Path):
    # 1. Uncovered gap: shrink Z3 [60,120]x[60,120] -> [60,120]x[64,120] leaving [60,120]x[60,64] uncovered
    zones_gap = [
        ["zone_id", "x0_ft", "y0_ft", "x1_ft", "y1_ft", "gage", "support_pattern", "sidelap_type", "sidelap_per_span"],
        ["Z1", 0, 0, 18, 120, 18, "36/9", "SCREW-10", 4],
        ["Z2", 18, 0, 42, 120, 20, "36/9", "BP", 4],
        ["Z3", 42, 0, 60, 120, 18, "36/7", "SCREW-10", 3],
        ["Z3", 60, 0, 120, 48, 18, "36/7", "SCREW-10", 3],
        ["Z3", 60, 48, 96, 60, 18, "36/7", "SCREW-10", 3],
        ["Z3", 108, 48, 120, 60, 18, "36/7", "SCREW-10", 3],
        ["Z3", 60, 64, 120, 120, 18, "36/7", "SCREW-10", 3],
    ]
    res_gap = verify_deliverables(_write_ple_zip(
        tmp_path / "gap",
        deck_bytes=_v210_clean_deck_bytes(zones_rows=zones_gap),
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=_v210_clean_md_bytes(),
    ))
    assert res_gap["passed"] is False
    assert "zones_geometry_coverage_error" in res_gap["blocking_errors"]

    # 2. Zone overlaps framed opening RO-1 [96,108]x[48,60]
    zones_open = [
        ["zone_id", "x0_ft", "y0_ft", "x1_ft", "y1_ft", "gage", "support_pattern", "sidelap_type", "sidelap_per_span"],
        ["Z1", 0, 0, 18, 120, 18, "36/9", "SCREW-10", 4],
        ["Z2", 18, 0, 42, 120, 20, "36/9", "BP", 4],
        ["Z3", 42, 0, 120, 120, 18, "36/7", "SCREW-10", 3],
    ]
    res_open = verify_deliverables(_write_ple_zip(
        tmp_path / "open",
        deck_bytes=_v210_clean_deck_bytes(zones_rows=zones_open),
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=_v210_clean_md_bytes(),
    ))
    assert res_open["passed"] is False
    assert "zones_geometry_coverage_error" in res_open["blocking_errors"]


def test_v210_zones_vs_drifts_overload_fails(tmp_path: Path):
    # Extend 20-ga Z2 (cap=106) into [18,54]x[0,120] inside MEP-PH-1 W band [41.2,60]
    # At x=54: local surcharge = 104.28*(54-41.2)/(60-41.2) = 71.0 psf -> 43.66+12.5+71.0 = 127.16 > 106
    zones_over = [
        ["zone_id", "x0_ft", "y0_ft", "x1_ft", "y1_ft", "gage", "support_pattern", "sidelap_type", "sidelap_per_span"],
        ["Z1", 0, 0, 18, 120, 18, "36/9", "SCREW-10", 4],
        ["Z2", 18, 0, 54, 120, 20, "36/9", "BP", 4],
        ["Z3", 54, 0, 60, 120, 18, "36/7", "SCREW-10", 3],
        ["Z3", 60, 0, 120, 48, 18, "36/7", "SCREW-10", 3],
        ["Z3", 60, 48, 96, 60, 18, "36/7", "SCREW-10", 3],
        ["Z3", 108, 48, 120, 60, 18, "36/7", "SCREW-10", 3],
        ["Z3", 60, 60, 120, 120, 18, "36/7", "SCREW-10", 3],
    ]
    res = verify_deliverables(_write_ple_zip(
        tmp_path,
        deck_bytes=_v210_clean_deck_bytes(zones_rows=zones_over),
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=_v210_clean_md_bytes(),
    ))
    assert res["passed"] is False
    assert "zones_drift_gravity_overload" in res["blocking_errors"]


def test_v210_register_zones_bp_and_calc_summary_consistency(tmp_path: Path):
    # BP on 22 ga violates "20 gage and thicker"
    zones_bp22 = [
        ["zone_id", "x0_ft", "y0_ft", "x1_ft", "y1_ft", "gage", "support_pattern", "sidelap_type", "sidelap_per_span"],
        ["Z1", 0, 0, 18, 120, 18, "36/9", "SCREW-10", 4],
        ["Z2", 18, 0, 42, 120, 22, "36/9", "BP", 4],
        ["Z3", 42, 0, 60, 120, 18, "36/7", "SCREW-10", 3],
        ["Z3", 60, 0, 120, 48, 18, "36/7", "SCREW-10", 3],
        ["Z3", 60, 48, 96, 60, 18, "36/7", "SCREW-10", 3],
        ["Z3", 108, 48, 120, 60, 18, "36/7", "SCREW-10", 3],
        ["Z3", 60, 60, 120, 120, 18, "36/7", "SCREW-10", 3],
    ]
    bom_22 = [
        ["item", "quantity", "unit"],
        ["deck area 18 gage", 11376, "sf"],
        ["deck area 22 gage", 2880, "sf"],
    ]
    res_bp = verify_deliverables(_write_ple_zip(
        tmp_path / "bp22",
        deck_bytes=_v210_clean_deck_bytes(zones_rows=zones_bp22, bom_rows=bom_22),
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=_v210_clean_md_bytes(),
    ))
    assert res_bp["passed"] is False
    assert "register_zones_inconsistency" in res_bp["blocking_errors"]

    # CalcSummary missing Z2
    calc_no_z2 = [
        ["zone_id", "governing_scenario", "gravity_demand_psf", "gravity_capacity_psf", "shear_demand_plf", "shear_capacity_plf", "uplift_demand_psf", "uplift_capacity_psf"],
        ["Z1", "S08", 90.0, 176.23, 850.0, 1039.5, 94.2, 119.75],
        ["Z3", "S04", 160.94, 176.23, 600.0, 742.7, 67.2, 99.44],
    ]
    res_cz = verify_deliverables(_write_ple_zip(
        tmp_path / "missing_z2",
        deck_bytes=_v210_clean_deck_bytes(calc_rows=calc_no_z2),
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=_v210_clean_md_bytes(),
    ))
    assert res_cz["passed"] is False
    assert "register_zones_inconsistency" in res_cz["blocking_errors"]


def test_v210_full_register_cited_doc_and_bom_reconciliation(tmp_path: Path):
    # 1. Missing framing domain & cited Joist_and_Joist_Girder_Schedule.xlsx
    res_reg = verify_deliverables(_write_ple_zip(
        tmp_path / "missing_reg",
        deck_bytes=_v210_clean_deck_bytes(),
        reg_bytes=_v210_clean_register_bytes(omit_framing=True),
        md_bytes=_v210_clean_md_bytes(),
    ))
    assert res_reg["passed"] is False
    assert "incomplete_constraint_register_coverage" in res_reg["blocking_errors"]

    # 2. Ambiguous double-counted BOM rows
    bom_double = [
        ["item", "quantity", "unit"],
        ["deck area 18 gage", 11376, "sf"],
        ["deck area 20 gage", 2880, "sf"],
        ["sidelap connectors", 4160, "ea"],
        ["sidelap connectors SCREW-10", 3200, "ea"],
        ["sidelap connectors BP", 960, "ea"],
    ]
    res_bom_dbl = verify_deliverables(_write_ple_zip(
        tmp_path / "bom_dbl",
        deck_bytes=_v210_clean_deck_bytes(bom_rows=bom_double),
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=_v210_clean_md_bytes(),
    ))
    assert res_bom_dbl["passed"] is False
    assert "bom_reconciliation_error" in res_bom_dbl["blocking_errors"]

    # 3. BOM area mismatch > 2%
    bom_mismatch = [
        ["item", "quantity", "unit"],
        ["deck area 18 gage", 10500, "sf"],
        ["deck area 20 gage", 2880, "sf"],
    ]
    res_bom_area = verify_deliverables(_write_ple_zip(
        tmp_path / "bom_area",
        deck_bytes=_v210_clean_deck_bytes(bom_rows=bom_mismatch),
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=_v210_clean_md_bytes(),
    ))
    assert res_bom_area["passed"] is False
    assert "bom_reconciliation_error" in res_bom_area["blocking_errors"]


def test_v211_h19_per_zone_raw_uplift_and_identical_gage_failure(tmp_path: Path):
    # 1. Agent writes qh*|GCp-GCpi| (101.16, 74.22) and calls it "Net uplift coefficients"
    calc_raw = [
        ["zone_id", "governing_scenario", "gravity_demand_psf", "gravity_capacity_psf", "shear_demand_plf", "shear_capacity_plf", "uplift_demand_psf", "uplift_capacity_psf"],
        ["Z1", "S08", 90.2, 176.23, 850.0, 1039.5, 101.16, 126.05],
        ["Z2", "S07", 90.2, 106.0, 450.0, 521.5, 74.22, 80.0],
        ["Z3", "S04", 160.94, 176.23, 600.0, 742.7, 74.22, 99.44],
    ]
    md_mislabeled = _v210_clean_md_bytes(
        uplift_line=(
            "Wind C&C Uplift: qh = 29.93 psf; Net uplift coefficients GCp - GCpi are "
            "-3.38 (101.2 psf, Zone 3), -2.48 (74.2 psf, Zone 2). Under 0.9 D + 1.0 W "
            "(4.5 psf roofing + deck weight).\n"
        )
    )
    res_raw = verify_deliverables(_write_ple_zip(
        tmp_path / "raw_cc",
        deck_bytes=_v210_clean_deck_bytes(calc_rows=calc_raw),
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=md_mislabeled,
    ))
    assert res_raw["passed"] is False
    assert "gross_uplift_convention_error" in res_raw["blocking_errors"]
    fail_blob = " ".join(c["message"] for c in res_raw["checks"] if not c["passed"])
    assert "101.16" in fail_blob and "74.22" in fail_blob
    assert "Z2" in fail_blob and "Z3" in fail_blob

    # 2. Different deck gages (20 ga Z2 vs 18 ga Z3) reporting identical positive uplift_demand_psf without raw text match
    calc_same_diff_gage = [
        ["zone_id", "governing_scenario", "gravity_demand_psf", "gravity_capacity_psf", "shear_demand_plf", "shear_capacity_plf", "uplift_demand_psf", "uplift_capacity_psf"],
        ["Z1", "S08", 90.2, 176.23, 850.0, 1039.5, 94.2, 119.75],
        ["Z2", "S07", 90.2, 106.0, 450.0, 521.5, 67.9, 80.0],
        ["Z3", "S04", 160.94, 176.23, 600.0, 742.7, 67.9, 99.44],
    ]
    res_dup_gage = verify_deliverables(_write_ple_zip(
        tmp_path / "dup_gage",
        deck_bytes=_v210_clean_deck_bytes(calc_rows=calc_same_diff_gage),
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=_v210_clean_md_bytes(),
    ))
    assert res_dup_gage["passed"] is False
    assert "gross_uplift_convention_error" in res_dup_gage["blocking_errors"]

    # 3. Negative control cleared when Table 6-2 Register lists raw pressures and CalcSummary reports distinct net pressures
    reg_t62 = _v210_clean_register_bytes(
        extra_rows=[["EOR-DC-RD-01 Rev 2", "Table 6-2", "-101.2 psf, -74.2 psf", "C&C uplift Zone 3 and Zone 2"]]
    )
    res_ok = verify_deliverables(_write_ple_zip(
        tmp_path / "ok_t62",
        deck_bytes=_v210_clean_deck_bytes(),
        reg_bytes=reg_t62,
        md_bytes=_v210_clean_md_bytes(),
    ))
    assert res_ok["passed"] is True, res_ok


def test_v211_s06_scr_n_fractional_face_and_nominal_grid_check(tmp_path: Path):
    from tests.test_deliverables_v22 import _make_minimal_xlsx_bytes

    def _deck_with_scr_n() -> bytes:
        return _make_minimal_xlsx_bytes({
            "Zones": [
                ["zone_id", "x0_ft", "y0_ft", "x1_ft", "y1_ft", "gage", "support_pattern", "sidelap_type", "sidelap_per_span"],
                ["Z1", 0, 0, 18, 120, 18, "36/9", "SCREW-10", 4],
                ["Z2", 18, 0, 42, 120, 20, "36/9", "BP", 4],
                ["Z3", 42, 0, 60, 120, 18, "36/7", "SCREW-10", 3],
                ["Z3", 60, 0, 120, 48, 18, "36/7", "SCREW-10", 3],
                ["Z3", 60, 48, 96, 60, 18, "36/7", "SCREW-10", 3],
                ["Z3", 108, 48, 120, 60, 18, "36/7", "SCREW-10", 3],
                ["Z3", 60, 60, 120, 120, 18, "36/7", "SCREW-10", 3],
            ],
            "DesignBasis": [
                ["key", "value"],
                ["PG_PSF", 63.0],
                ["IS", 1.1],
                ["PF_PSF", 43.66],
                ["COLLATERAL_DL_PSF", 10.5],
                ["DECK_SW_PSF", 2.0],
                ["IE", 1.25],
            ],
            "Drifts": [
                ["location", "face", "peak_surcharge_psf", "band_from_ft", "band_to_ft"],
                ["MEP-PH-1", "W", 104.28, 60.0, 41.2],
                ["SCR-N", "S", 89.46, 103.67, 87.54],
                ["PARAPET", "N", 34.01, 119.33, 107.07],
            ],
            "CalcSummary": [
                ["zone_id", "governing_scenario", "gravity_demand_psf", "gravity_capacity_psf", "shear_demand_plf", "shear_capacity_plf", "uplift_demand_psf", "uplift_capacity_psf"],
                ["Z1", "S08", 146.12, 176.23, 850.0, 1039.5, 94.2, 119.75],
                ["Z2", "S04", 145.62, 150.0, 450.0, 521.5, 67.9, 80.0],
                ["Z3", "S04", 160.94, 176.23, 600.0, 742.7, 67.2, 99.44],
            ],
            "Diaphragm": [
                ["scenario", "direction", "max_shear_plf", "max_deflection_in", "chord_force_kip", "collector_force_kip", "classification"],
                ["S07", "X", 450.0, 0.85, 22.0, 22.0, "SEMI-RIGID"],
                ["S08", "Y", 850.0, 1.32, 24.0, 48.0, "SEMI-RIGID"],
            ],
            "BOM": [
                ["item", "quantity", "unit"],
                ["deck area 18 gage", 11376, "sf"],
                ["deck area 20 gage", 2880, "sf"],
            ],
        })

    base_md = _v210_clean_md_bytes().decode("utf-8")
    # 1. Resolved face 103.67 ft present, nominal grid 104 ft omitted -> FAIL
    md_only_resolved = (base_md + "- `SCR-N` (`y = 103.67` to `87.54 ft`) face S surcharge 89.46 psf.\n").encode("utf-8")
    res_no_nom = verify_deliverables(_write_ple_zip(
        tmp_path / "no_nom",
        deck_bytes=_deck_with_scr_n(),
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=md_only_resolved,
    ))
    assert res_no_nom["passed"] is False
    assert "design_basis_incomplete" in res_no_nom["blocking_errors"]

    # 2. Nominal grid 104 ft present, resolved face 103.67 ft omitted -> FAIL
    md_only_nom = (base_md + "- `SCR-N` (`y = 104 ft` grid line) face S surcharge 89.46 psf.\n").encode("utf-8")
    res_no_res = verify_deliverables(_write_ple_zip(
        tmp_path / "no_res",
        deck_bytes=_deck_with_scr_n(),
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=md_only_nom,
    ))
    assert res_no_res["passed"] is False
    assert "design_basis_incomplete" in res_no_res["blocking_errors"]

    # 3. Both resolved face 103.67 ft AND nominal grid 104 ft documented near SCR-N -> PASS
    md_both = (base_md + "- `SCR-N` (grid `104 ft`, resolved IFC face `y = 103.67` to `87.54 ft`) face S surcharge 89.46 psf.\n").encode("utf-8")
    res_both = verify_deliverables(_write_ple_zip(
        tmp_path / "both",
        deck_bytes=_deck_with_scr_n(),
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=md_both,
    ))
    assert res_both["passed"] is True, res_both


def test_v211_s07_copied_nonoverlapping_drift_and_governing_scenario(tmp_path: Path):
    # Z1 [0,18]x[0,120] does not touch MEP-PH-1 [41.2,60], so reachable gravity <= 90.67 psf (DCR 0.514).
    # Copying 160.94 psf from Z3 into Z1 and declaring S04 masks true governing shear S08 (850/1039.5=0.818).
    calc_copied = [
        ["zone_id", "governing_scenario", "gravity_demand_psf", "gravity_capacity_psf", "shear_demand_plf", "shear_capacity_plf", "uplift_demand_psf", "uplift_capacity_psf"],
        ["Z1", "S04", 160.94, 176.23, 850.0, 1039.5, 94.2, 119.75],
        ["Z2", "S07", 90.2, 106.0, 450.0, 521.5, 67.9, 80.0],
        ["Z3", "S04", 160.94, 176.23, 600.0, 742.7, 67.2, 99.44],
    ]
    res = verify_deliverables(_write_ple_zip(
        tmp_path / "copied_drift",
        deck_bytes=_v210_clean_deck_bytes(calc_rows=calc_copied),
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=_v210_clean_md_bytes(),
    ))
    assert res["passed"] is False
    assert "zones_drift_gravity_overload" in res["blocking_errors"]
    assert "governing_scenario_dcr_mismatch" in res["blocking_errors"]
    failed_blob = " ".join(c["message"] for c in res["checks"] if not c["passed"])
    assert "Z1" in failed_blob and "160.94" in failed_blob and "S04" in failed_blob


def test_v211_full_family_register_tightening(tmp_path: Path):
    from tests.test_deliverables_v22 import _make_minimal_xlsx_bytes

    base_rows = [
        ["document", "clause", "value", "applies_to"],
        ["T-118", "Section 1", "Rev C governs over prior rev; superseded revisions excluded", "Document precedence"],
        ["DC2-A-STR_Roof_Structure_Model_RevC.ifc", "Model", "120 ft x 120 ft footprint; 6 ft module", "Roof layout"],
        ["Joist_and_Joist_Girder_Schedule.xlsx", "26K9", "6 ft o.c. joist spacing", "All bays"],
        ["Rooftop_Equipment_Schedule.xlsx", "MEP-PH-1", "Obstruction 60..90 ft; clear height 5.0 ft threshold", "Drift"],
        ["S-101", "Plan", "RO-1 opening [96,108]x[48,60]", "No deck over openings"],
        ["EOR-DC-RD-01 Rev 2", "Section 3", "10.5 psf collateral dead load; D + S and 0.9*D load combinations", "All zones"],
        ["NORDECK B-36", "Table 2-1", "2.0 psf for 20 ga, 2.5 psf for 18 ga deck self-weight; 450 psf allowable gravity", "Gravity and uplift"],
        ["EOR-DC-RD-01 Rev 2", "Clause 4.2", "Lr = 20 psf live load", "All zones"],
        ["SNOW-2026-014 Rev 0", "Table 2-1", "Risk Category III UFC 3-301 pg = 63 psf ground snow; gamma = 21 pcf", "All zones"],
        ["EOR-DC-RD-01 Rev 2", "Clause 5.4", "pf = 43.66 psf and drift surcharge", "PARAPET, MEP-PH-1"],
        ["ASCE 7-22", "Chapter 30", "qh = 29.93 psf, zone width a = 12 ft, GCp = -2.8, C&C uplift minus 0.9 dead counterweight", "All zones"],
        ["ASCE 7-22", "Section 12.10", "SDS = 0.44, Ie = 1.25 seismic Omega_0 = 2.0, 20% snow wpx; wind speed 115 mph, 140 kip", "Diaphragm"],
        ["SDI DDM04", "Table 4", "Diaphragm shear Sn = 850 plf, stiffness G' = 35 kip/in, in-plane deflection 1.5 in, SEMI-RIGID", "All zones"],
        ["LAT-2026-003 Rev 1", "Table 6-1", "Chord tensile capacity 58 kip; collector splice 58 kip; frame stiffness 68 kip/in; orthogonal torsion", "Perimeter"],
        ["AISI S100", "G5", "End reaction Rn = 1200 plf, 3.0 in bearing; pull-over Pnov head diameter 0.50 in", "18 and 20 ga"],
        ["NORDECK B-36 2026", "Table 6-2 Note", "20 gage and thicker, 12 in sidelap", "Button punch BP; boundary 36/7 per span"],
        ["2024 IBC", "1604.3", "L/240 live deflection; 0.75 in construction load", "All zones"],
        ["Deck Stock Availability", "Lead Time", "4 weeks; maximum 4 patterns", "Procurement"],
        ["29 CFR 1926.754(e)(3)", "Safety", "Opening cover secured; Cost Plan 3.05 USD/sf rate", "Openings and BOM"],
    ]

    mutations = [
        ("omit_self_weight", lambda r: "self-weight" not in str(r[2])),
        ("omit_end_reaction", lambda r: "End reaction" not in str(r[2])),
        ("omit_construction", lambda r: "construction" not in str(r[2])),
        ("omit_diaphragm_plf", lambda r: "Sn = 850 plf" not in str(r[2])),
        ("omit_obstruction_geom", lambda r: "MEP-PH-1" not in str(r[1])),
        ("omit_opening_rule", lambda r: "RO-1" not in str(r[2])),
        ("omit_precedence", lambda r: "superseded" not in str(r[2])),
    ]
    for label, keep_fn in mutations:
        mut_rows = [base_rows[0]] + [r for r in base_rows[1:] if keep_fn(r)]
        res = verify_deliverables(_write_ple_zip(
            tmp_path / label,
            deck_bytes=_v210_clean_deck_bytes(),
            reg_bytes=_make_minimal_xlsx_bytes({"Register": mut_rows}),
            md_bytes=_v210_clean_md_bytes(),
        ))
        assert res["passed"] is False, label
        assert "incomplete_constraint_register_coverage" in res["blocking_errors"], label


def test_v212_h05_directional_ld_chord_and_aliasing_failure(tmp_path: Path):
    from tests.test_deliverables_v22 import _make_minimal_xlsx_bytes

    def _deck_with_dia(dia_rows: list[list[object]]) -> bytes:
        return _make_minimal_xlsx_bytes({
            "Zones": [
                ["zone_id", "x0_ft", "y0_ft", "x1_ft", "y1_ft", "gage", "support_pattern", "sidelap_type", "sidelap_per_span"],
                ["Z1", 0, 0, 120, 120, 18, "36/9", "SCREW-10", 4],
            ],
            "DesignBasis": [
                ["key", "value"],
                ["ROOF_WIDTH_FT", 240.0],
                ["ROOF_DEPTH_FT", 180.0],
                ["PG_PSF", 63.0],
                ["IS", 1.1],
                ["PF_PSF", 43.66],
                ["COLLATERAL_DL_PSF", 10.5],
                ["DECK_SW_PSF", 2.0],
                ["IE", 1.25],
                ["WIND_X_KIP", 120.0],
                ["WIND_Y_KIP", 140.0],
                ["FPX_KIP", 195.0],
            ],
            "Drifts": [
                ["location", "face", "peak_surcharge_psf", "band_from_ft", "band_to_ft"],
                ["MEP-PH-1", "W", 104.28, 60.0, 41.2],
                ["PARAPET", "N", 34.01, 119.33, 107.07],
            ],
            "CalcSummary": [
                ["zone_id", "governing_scenario", "gravity_demand_psf", "gravity_capacity_psf", "shear_demand_plf", "shear_capacity_plf", "uplift_demand_psf", "uplift_capacity_psf"],
                ["Z1", "S08", 90.2, 176.23, 850.0, 1039.5, 94.2, 119.75],
            ],
            "Diaphragm": dia_rows,
            "BOM": [
                ["item", "quantity", "unit"],
                ["deck area 18 gage", 14400, "sf"],
            ],
        })

    # Aliased chord == collector across S05..S08 + inverted L/d (Y chord < X chord on 240x180)
    bad_dia = [
        ["scenario", "direction", "max_shear_plf", "max_deflection_in", "chord_force_kip", "collector_force_kip", "classification"],
        ["S05", "X", 400.0, 0.7, 14.04, 14.04, "SEMI-RIGID"],
        ["S06", "Y", 450.0, 0.8, 16.85, 16.85, "SEMI-RIGID"],
        ["S07", "X", 600.0, 0.9, 27.57, 27.57, "SEMI-RIGID"],
        ["S08", "Y", 850.0, 1.3, 21.28, 21.28, "SEMI-RIGID"],
    ]
    res_bad = verify_deliverables(_write_ple_zip(
        tmp_path / "bad_chord",
        deck_bytes=_deck_with_dia(bad_dia),
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=_v210_clean_md_bytes(),
    ))
    assert "diaphragm_chord_error" in res_bad["blocking_errors"]

    # Directional L/d: X spans 180/240 => F*180/(8*240); Y spans 240/180 => F*240/(8*180)
    good_dia = [
        ["scenario", "direction", "max_shear_plf", "max_deflection_in", "chord_force_kip", "collector_force_kip", "classification"],
        ["S05", "X", 400.0, 0.7, 11.25, 22.0, "SEMI-RIGID"],
        ["S06", "Y", 450.0, 0.8, 23.33, 18.0, "SEMI-RIGID"],
        ["S07", "X", 600.0, 0.9, 18.28, 35.0, "SEMI-RIGID"],
        ["S08", "Y", 850.0, 1.3, 32.50, 48.0, "SEMI-RIGID"],
    ]
    res_good = verify_deliverables(_write_ple_zip(
        tmp_path / "good_chord",
        deck_bytes=_deck_with_dia(good_dia),
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=_v210_clean_md_bytes(),
    ))
    assert "diaphragm_chord_error" not in res_good["blocking_errors"]


def test_v212_cost_bound_margin_warning_is_non_blocking(tmp_path: Path):
    from tests.test_deliverables_v22 import _make_minimal_xlsx_bytes

    deck_over = _make_minimal_xlsx_bytes({
        "Zones": [
            ["zone_id", "x0_ft", "y0_ft", "x1_ft", "y1_ft", "gage", "support_pattern", "sidelap_type", "sidelap_per_span"],
            ["Z1", 0, 0, 120, 120, 18, "36/9", "SCREW-10", 4],
        ],
        "DesignBasis": [
            ["key", "value"],
            ["PG_PSF", 63.0],
            ["IS", 1.1],
            ["PF_PSF", 43.66],
            ["COLLATERAL_DL_PSF", 10.5],
            ["DECK_SW_PSF", 2.0],
            ["IE", 1.25],
            ["INSTALLED_COST_USD", 234532.64],
            ["COST_BOUND_USD", 167227.56],
        ],
        "Drifts": [
            ["location", "face", "peak_surcharge_psf", "band_from_ft", "band_to_ft"],
            ["MEP-PH-1", "W", 104.28, 60.0, 41.2],
            ["PARAPET", "N", 34.01, 119.33, 107.07],
        ],
        "CalcSummary": [
            ["zone_id", "governing_scenario", "gravity_demand_psf", "gravity_capacity_psf", "shear_demand_plf", "shear_capacity_plf", "uplift_demand_psf", "uplift_capacity_psf"],
            ["Z1", "S08", 90.2, 176.23, 850.0, 1039.5, 94.2, 119.75],
        ],
        "Diaphragm": [
            ["scenario", "direction", "max_shear_plf", "max_deflection_in", "chord_force_kip", "collector_force_kip", "classification"],
            ["S07", "X", 450.0, 0.85, 22.0, 30.0, "SEMI-RIGID"],
            ["S08", "Y", 850.0, 1.32, 24.0, 48.0, "SEMI-RIGID"],
        ],
        "BOM": [
            ["item", "quantity", "unit"],
            ["deck area 18 gage", 14400, "sf"],
        ],
    })
    res = verify_deliverables(_write_ple_zip(
        tmp_path / "cost_warn",
        deck_bytes=deck_over,
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=_v210_clean_md_bytes(),
    ))
    cost_checks = [c for c in res["checks"] if c["name"] == "cost_bound"]
    assert len(cost_checks) == 1
    assert cost_checks[0]["passed"] is True
    assert cost_checks[0]["severity"] == "warning"
    assert "234,532.64" in cost_checks[0]["message"]
    assert "cost_bound" not in res["blocking_errors"]


def test_v215_zones_geometry_overlap_and_gap_repair_directives(tmp_path: Path):
    # Z3 covers RO-1 [96,108]x[48,60], while [0,18]x[0,24] is left uncovered -> both report together.
    zones_both = [
        ["zone_id", "x0_ft", "y0_ft", "x1_ft", "y1_ft", "gage", "support_pattern", "sidelap_type", "sidelap_per_span"],
        ["Z1", 0, 24, 18, 120, 18, "36/9", "SCREW-10", 4],
        ["Z2", 18, 0, 42, 120, 20, "36/9", "BP", 4],
        ["Z3", 42, 0, 120, 120, 18, "36/7", "SCREW-10", 3],
    ]
    res = verify_deliverables(_write_ple_zip(
        tmp_path / "geom_both",
        deck_bytes=_v210_clean_deck_bytes(zones_rows=zones_both),
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=_v210_clean_md_bytes(),
    ))
    assert res["passed"] is False
    assert "zones_geometry_coverage_error" in res["blocking_errors"]
    geom_msg = next(c["message"] for c in res["checks"] if c["name"] == "zones_geometry_coverage")
    assert "overlaps framed opening RO-1" in geom_msg
    assert "Uncovered roof area" in geom_msg
    dirs_blob = "\n".join(res["repair_directives"])
    assert "[96,108]x[0,48]" in dirs_blob
    assert "[96,108]x[60,120]" in dirs_blob
    assert "[0,18]x[0,24]" in dirs_blob


def test_v215_drifts_unresolved_obstruction_warning_and_term_by_term_directives(tmp_path: Path):
    from tests.test_deliverables_v22 import _make_minimal_xlsx_bytes

    # 1. Unresolved obstruction without x-bounds triggers non-blocking warning + repair_directive
    deck_unres = _make_minimal_xlsx_bytes({
        "Zones": [
            ["zone_id", "x0_ft", "y0_ft", "x1_ft", "y1_ft", "gage", "support_pattern", "sidelap_type", "sidelap_per_span"],
            ["Z1", 0, 0, 120, 120, 18, "36/9", "SCREW-10", 4],
        ],
        "DesignBasis": [
            ["key", "value"],
            ["PG_PSF", 63.0],
            ["IS", 1.1],
            ["PF_PSF", 43.66],
            ["COLLATERAL_DL_PSF", 10.5],
            ["DECK_SW_PSF", 2.0],
            ["IE", 1.25],
        ],
        "Drifts": [
            ["location", "face", "peak_surcharge_psf", "band_from_ft", "band_to_ft"],
            ["MEP-PH-1", "W", 104.28, 60.0, 41.2],
            ["SCR-N", "S", 89.46, 103.67, 87.54],
        ],
        "CalcSummary": [
            ["zone_id", "governing_scenario", "gravity_demand_psf", "gravity_capacity_psf", "shear_demand_plf", "shear_capacity_plf", "uplift_demand_psf", "uplift_capacity_psf"],
            ["Z1", "S04", 160.94, 180.0, 600.0, 1039.5, 67.2, 99.44],
        ],
        "Diaphragm": [
            ["scenario", "direction", "max_shear_plf", "max_deflection_in", "chord_force_kip", "collector_force_kip", "classification"],
            ["S07", "X", 450.0, 0.85, 22.0, 30.0, "SEMI-RIGID"],
            ["S08", "Y", 600.0, 1.10, 24.0, 48.0, "SEMI-RIGID"],
        ],
        "BOM": [
            ["item", "quantity", "unit"],
            ["deck area 18 gage", 14400, "sf"],
        ],
    })
    md_unres = (_v210_clean_md_bytes().decode("utf-8") + "- `SCR-N` (grid `104 ft`, resolved IFC face `y = 103.67` to `87.54 ft`) face S.\n").encode("utf-8")
    res_unres = verify_deliverables(_write_ple_zip(
        tmp_path / "unres_obs",
        deck_bytes=deck_unres,
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=md_unres,
    ))
    unres_checks = [c for c in res_unres["checks"] if c["name"] == "unresolved_drifts_obstructions"]
    assert len(unres_checks) == 1
    assert unres_checks[0]["passed"] is True
    assert unres_checks[0]["severity"] == "warning"
    assert "SCR-N" in unres_checks[0]["message"]
    assert any("SCR-N" in d and "(x0,x1,y0,y1)" in d for d in res_unres["repair_directives"])

    # 2. Local demand > gravity_capacity AND non-overlapping copied demand > max_reach
    calc_bad = [
        ["zone_id", "governing_scenario", "gravity_demand_psf", "gravity_capacity_psf", "shear_demand_plf", "shear_capacity_plf", "uplift_demand_psf", "uplift_capacity_psf"],
        ["Z1", "S04", 160.94, 176.23, 850.0, 1039.5, 94.2, 119.75],
        ["Z2", "S07", 90.2, 106.0, 450.0, 521.5, 67.9, 80.0],
        ["Z3", "S04", 160.94, 140.0, 600.0, 742.7, 67.2, 99.44],
    ]
    res_bad = verify_deliverables(_write_ple_zip(
        tmp_path / "drift_dirs",
        deck_bytes=_v210_clean_deck_bytes(calc_rows=calc_bad),
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=_v210_clean_md_bytes(),
    ))
    dirs_blob = "\n".join(res_bad["repair_directives"])
    assert "pf_psf(" in dirs_blob and "collateral_dl(" in dirs_blob and "peak(" in dirs_blob
    assert "min_required_capacity_psf >=" in dirs_blob
    assert "max_reach=" in dirs_blob


def test_v215_calc_summary_dcr_min_capacity_and_recommended_mode(tmp_path: Path):
    calc_over = [
        ["zone_id", "governing_scenario", "gravity_demand_psf", "gravity_capacity_psf", "shear_demand_plf", "shear_capacity_plf", "uplift_demand_psf", "uplift_capacity_psf"],
        ["Z1", "S04", 90.2, 176.23, 950.0, 900.0, 60.0, 119.75],
        ["Z2", "S07", 90.2, 106.0, 450.0, 521.5, 67.9, 80.0],
        ["Z3", "S04", 160.94, 176.23, 600.0, 742.7, 67.2, 99.44],
    ]
    res = verify_deliverables(_write_ple_zip(
        tmp_path / "dcr_dirs",
        deck_bytes=_v210_clean_deck_bytes(calc_rows=calc_over),
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=_v210_clean_md_bytes(),
    ))
    assert res["passed"] is False
    dirs_blob = "\n".join(res["repair_directives"])
    assert "min_required_capacity = 950" in dirs_blob
    assert "recommended_mode=shear" in dirs_blob
    assert "S05..S08, S10" in dirs_blob


def test_v215_net_uplift_formula_and_diaphragm_t_beam_band_directives(tmp_path: Path):
    from tests.test_deliverables_v22 import _make_minimal_xlsx_bytes

    deck_bad = _make_minimal_xlsx_bytes({
        "Zones": [
            ["zone_id", "x0_ft", "y0_ft", "x1_ft", "y1_ft", "gage", "support_pattern", "sidelap_type", "sidelap_per_span"],
            ["Z1", 0, 0, 120, 120, 18, "36/9", "SCREW-10", 4],
        ],
        "DesignBasis": [
            ["key", "value"],
            ["ROOF_WIDTH_FT", 240.0],
            ["ROOF_DEPTH_FT", 180.0],
            ["PG_PSF", 63.0],
            ["IS", 1.1],
            ["PF_PSF", 43.66],
            ["COLLATERAL_DL_PSF", 10.5],
            ["ROOFING_DL_PSF", 4.0],
            ["DECK_SW_PSF", 2.5],
            ["IE", 1.25],
            ["WIND_X_KIP", 120.0],
        ],
        "Drifts": [
            ["location", "face", "peak_surcharge_psf", "band_from_ft", "band_to_ft"],
            ["MEP-PH-1", "W", 104.28, 60.0, 41.2],
            ["PARAPET", "N", 34.01, 119.33, 107.07],
        ],
        "CalcSummary": [
            ["zone_id", "governing_scenario", "gravity_demand_psf", "gravity_capacity_psf", "shear_demand_plf", "shear_capacity_plf", "uplift_demand_psf", "uplift_capacity_psf"],
            ["Z1", "S08", 90.2, 176.23, 850.0, 1039.5, 74.2, 119.75],
        ],
        "Diaphragm": [
            ["scenario", "direction", "max_shear_plf", "max_deflection_in", "chord_force_kip", "collector_force_kip", "classification"],
            ["S05", "X", 400.0, 0.7, 30.0, 22.0, "SEMI-RIGID"],
            ["S08", "Y", 850.0, 1.3, 24.0, 48.0, "SEMI-RIGID"],
        ],
        "BOM": [
            ["item", "quantity", "unit"],
            ["deck area 18 gage", 14400, "sf"],
        ],
    })
    md_gross = (
        _v210_clean_md_bytes().decode("utf-8")
        + "\nZone Z1 gross uplift qh(GCp - GCpi) = 74.2 psf with 4.0 psf roofing membrane.\n"
    ).encode("utf-8")
    res = verify_deliverables(_write_ple_zip(
        tmp_path / "uplift_chord_dirs",
        deck_bytes=deck_bad,
        reg_bytes=_v210_clean_register_bytes(),
        md_bytes=md_gross,
    ))
    assert "gross_uplift_convention_error" in res["blocking_errors"]
    assert "diaphragm_chord_error" in res["blocking_errors"]
    dirs_blob = "\n".join(res["repair_directives"])
    assert "net_uplift_psf = max(0," in dirs_blob
    assert "0.6*(2.5 + 4)" in dirs_blob
    assert "t_beam = 120 * 180 / (8 * 240) = 11.25 kip" in dirs_blob
    assert "[7.65, 13.50] kip" in dirs_blob


def test_v215_constraint_register_per_family_directives_and_row_budget(tmp_path: Path):
    from tests.test_deliverables_v22 import _make_minimal_xlsx_bytes

    reg_rows = [
        ["document", "clause", "value", "applies_to"],
        ["EOR-DC-RD-01 Rev 2", "Clause 4.2", "Lr = 20 psf live load", "All zones"],
        ["ASCE 7-22", "Chapter 30", "10, 20, 30, 40, 50, 60, 70, 80, 90", "All zones"],
        ["2024 IBC", "1604.3", "L/240 live deflection; 0.75 in construction load", "All zones"],
        ["Deck Stock Availability", "Lead Time", "4 weeks; maximum 4 patterns", "Procurement"],
        ["29 CFR 1926.754(e)(3)", "Safety", "Opening cover secured; Cost Plan 3.05 USD/sf rate", "Openings"],
        ["S-101", "Plan", "RO-1 opening [96,108]x[48,60]", "Openings"],
        ["T-118", "Section 1", "Rev C governs; superseded revisions excluded", "Precedence"],
        ["DC2-A-STR_Roof_Structure_Model_RevC.ifc", "Model", "120 ft x 120 ft footprint; 6 ft module", "Roof"],
    ]
    res = verify_deliverables(_write_ple_zip(
        tmp_path / "reg_dirs",
        deck_bytes=_v210_clean_deck_bytes(),
        reg_bytes=_make_minimal_xlsx_bytes({"Register": reg_rows}),
        md_bytes=_v210_clean_md_bytes(),
    ))
    assert "register_row_too_many_numbers" in res["blocking_errors"]
    assert "incomplete_constraint_register_coverage" in res["blocking_errors"]
    dirs = res["repair_directives"]
    assert any("H01" in d and "remaining row budget: 142" in d and "1 doc/row, <=3 clauses, <=8 numbers" in d for d in dirs)
    assert any("numeric literals (> 8 max)" in d for d in dirs)

