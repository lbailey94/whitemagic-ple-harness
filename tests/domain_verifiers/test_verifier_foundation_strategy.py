"""Deterministic tests for the data-campus foundation-strategy verifier."""

import json
import math
import zipfile
from pathlib import Path

import pytest

from harness.domain_verifiers.verifier_foundation_strategy import (
    KSF_PER_KPA,
    TASK_SPEC,
    aggregate_pier_improved_settlement_in,
    check_aggregate_pier_design,
    check_elastic_settlement,
    check_frost_embedment,
    check_gross_pressure_includes_self_weight,
    check_kern_and_bearing,
    check_pressure_unit_label,
    check_six_pad_settlements,
    check_static_bearing_fs,
    drained_meyerhof_q_ult_ksf,
    elastic_settlement_in,
    meyerhof_bearing_factors,
    skempton_undrained_q_ult_ksf,
    verify_deliverables,
)


def test_task_spec_metadata():
    assert TASK_SPEC["id"] == "foundation-strategy"
    assert TASK_SPEC["domain"] == "Civil engineering"
    assert TASK_SPEC["grading"] == "checks-judge"
    assert len(TASK_SPEC["deliverables"]) == 2
    assert len(TASK_SPEC["governing_standards"]) >= 4
    assert len(TASK_SPEC["fatal_traps"]) >= 6


def test_skempton_nominal_and_factor_of_safety():
    q_ult = skempton_undrained_q_ult_ksf(c_ksf=1.0, B_ft=10.0, L_ft=10.0, Df_ft=0.0, gamma_kcf=0.120)
    assert q_ult == pytest.approx(5.14 * 1.2)
    deep = skempton_undrained_q_ult_ksf(c_ksf=1.0, B_ft=10.0, L_ft=10.0, Df_ft=10.0, gamma_kcf=0.120)
    assert deep == pytest.approx(5.14 * 1.2 * 1.2 + 1.20)
    zero_phi = meyerhof_bearing_factors(0.0)
    assert zero_phi["Ngamma"] == 0.0
    assert zero_phi["Nc"] == 5.14
    passed = check_static_bearing_fs(q_ult_ksf=12.0, q_service_ksf=3.0)
    assert passed.passed
    assert passed.measured == pytest.approx(4.0)
    exact = check_static_bearing_fs(q_ult_ksf=9.0, q_service_ksf=3.0)
    assert exact.passed
    assert exact.measured == pytest.approx(3.0)


def test_factor_of_safety_below_code_minimum_fails():
    result = check_static_bearing_fs(q_ult_ksf=6.0, q_service_ksf=3.0)
    assert result.passed is False
    assert result.severity == "fatal"
    assert result.measured == pytest.approx(2.0)
    assert result.expected == 3.0


def test_meyerhof_phi30_and_square_wedge_term():
    fac = meyerhof_bearing_factors(30.0)
    assert fac["Nq"] == pytest.approx(18.401, abs=0.02)
    assert fac["Nc"] == pytest.approx(30.14, abs=0.05)
    assert fac["Ngamma"] == pytest.approx(22.40, abs=0.05)
    q_ult = drained_meyerhof_q_ult_ksf(0.0, 30.0, 0.120, 0.0, 10.0, 10.0)
    expected = 0.5 * 0.120 * 10.0 * fac["Ngamma"] * (1.0 - 0.4)
    assert q_ult == pytest.approx(expected)
    service_ok = check_static_bearing_fs(q_ult, q_ult / 3.0)
    assert service_ok.passed
    service_high = check_static_bearing_fs(q_ult, q_ult / 2.0)
    assert service_high.passed is False
    with pytest.raises(ValueError):
        meyerhof_bearing_factors(50.0)


def test_elastic_settlement_pass_fail_and_bad_modulus():
    delta = elastic_settlement_in(2.0, 8.0, 0.3, 0.8, 500.0)
    assert delta == pytest.approx(12.0 * 2.0 * 8.0 * (1.0 - 0.3 ** 2) * 0.8 / 500.0)
    assert delta < 1.0
    assert check_elastic_settlement(2.0, 8.0, 0.3, 0.8, 500.0).passed
    over = check_elastic_settlement(4.0, 20.0, 0.3, 1.0, 100.0)
    assert over.passed is False
    assert over.measured == pytest.approx(12.0 * 4.0 * 20.0 * 0.91 / 100.0)
    with pytest.raises(ValueError):
        elastic_settlement_in(1.0, 10.0, 0.3, 1.0, 0.0)


def test_pressure_unit_mismatch_trap():
    assert check_pressure_unit_label(4.0, "ksf").passed
    assert check_pressure_unit_label(4000.0, "psf").passed
    assert check_pressure_unit_label(200.0, "kPa").passed
    psf_labeled_ksf = check_pressure_unit_label(4000.0, "ksf")
    assert psf_labeled_ksf.passed is False
    assert psf_labeled_ksf.severity == "fatal"
    ksf_labeled_psf = check_pressure_unit_label(4.0, "psf")
    assert ksf_labeled_psf.passed is False
    assert check_pressure_unit_label(4.0, "tons").passed is False


def test_kern_boundary_and_uplift_rejection():
    on_kern = check_kern_and_bearing(600.0, 6.0, 6.0, 0.0, 600.0, 34.0)
    assert on_kern.passed
    assert on_kern.measured == pytest.approx(100.0 / 3.0)
    bearing_limited = check_kern_and_bearing(600.0, 6.0, 6.0, 0.0, 600.0, 33.0)
    assert bearing_limited.passed is False
    outside = check_kern_and_bearing(600.0, 6.0, 6.0, 0.0, 630.0, 40.0)
    assert outside.passed is False
    assert outside.severity == "fatal"
    assert outside.measured == pytest.approx(1.05)


def test_aggregate_pier_improvement_pass_and_traps():
    delta = aggregate_pier_improved_settlement_in(2.0, 0.20, 10.0)
    assert delta == pytest.approx(2.0 / 2.8)
    good = check_aggregate_pier_design(2.0, 0.20, 10.0, 4.0, 2.0, 20.0)
    assert good.passed
    assert good.measured == pytest.approx(2.0 / 2.8)
    overstressed = check_aggregate_pier_design(2.0, 0.20, 10.0, 4.0, 1.0, 20.0)
    assert overstressed.passed is False
    low_replacement = check_aggregate_pier_design(2.0, 0.01, 10.0, 4.0, 5.0, 40.0)
    assert low_replacement.passed is False
    assert low_replacement.measured == pytest.approx(0.01)
    soft_settlement = check_aggregate_pier_design(3.0, 0.08, 3.0, 1.0, 2.0, 10.0)
    assert soft_settlement.passed is False
    assert soft_settlement.measured == pytest.approx(3.0 / 1.16)


def test_frost_and_six_pad_edges():
    assert check_frost_embedment(48.0, 42.0, False).passed
    shallow = check_frost_embedment(36.0, 42.0, False)
    assert shallow.passed is False
    assert check_frost_embedment(12.0, 42.0, True).passed
    boundary = [1.0, 0.5, 0.5, 0.5, 0.5, 0.5]
    assert check_six_pad_settlements(boundary).passed
    too_much_total = [1.01, 0.5, 0.5, 0.5, 0.5, 0.5]
    assert check_six_pad_settlements(too_much_total).passed is False
    too_much_diff = [0.20, 0.71, 0.20, 0.20, 0.20, 0.20]
    assert check_six_pad_settlements(too_much_diff).passed is False
    assert check_six_pad_settlements([0.2, 0.2, 0.2, 0.2, 0.2]).passed is False
    assert check_six_pad_settlements([0.2, 0.2, 0.2, -0.1, 0.2, 0.2]).passed is False


def test_gross_versus_net_self_weight():
    assert check_gross_pressure_includes_self_weight(400.0, 0.0, True).passed
    missing = check_gross_pressure_includes_self_weight(400.0, 0.0, False)
    assert missing.passed is False
    included = check_gross_pressure_includes_self_weight(400.0, 45.0, False)
    assert included.passed
    assert included.measured == pytest.approx(45.0 / 400.0)


def _pads():
    pads = []
    for index in range(1, 7):
        pads.append(
            {
                "id": f"P{index}",
                "system": "spread_footing",
                "B_ft": 12.0,
                "L_ft": 12.0,
                "q_service_ksf": 2.5,
                "q_allow_ksf": 5.0,
                "settlement_in": 0.40 + 0.02 * (index - 1),
            }
        )
    pads[0]["system"] = "aggregate_pier"
    pads[0]["area_replacement"] = 0.15
    pads[0]["stiffness_ratio"] = 8.0
    return pads


def _write_submission(root: Path, pads):
    folder = root / "dc_structural__foundation_strategy__blind" / "output"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "submission.zip"
    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr(TASK_SPEC and "foundation_strategy.json", json.dumps({"pads": pads}))
    return target


def test_deliverable_zip_passes(tmp_path: Path):
    _write_submission(tmp_path, _pads())
    report = verify_deliverables(tmp_path, final_message="")
    assert report["passed"] is True
    assert report["blocking_errors"] == []
    assert report["score_estimate"] == pytest.approx(100.0)
    names = {item["name"] for item in report["checks"]}
    assert "six_pad_settlement" in names
    assert "pad_bearing_pressure" in names


def test_deliverable_packaging_failures(tmp_path: Path):
    missing = verify_deliverables(tmp_path)
    assert missing["passed"] is False
    assert missing["score_estimate"] == 0.0
    assert missing["blocking_errors"]

    empty_root = tmp_path / "empty"
    folder = empty_root / "dc_structural__foundation_strategy__blind" / "output"
    folder.mkdir(parents=True)
    with zipfile.ZipFile(folder / "submission.zip", "w"):
        pass
    empty = verify_deliverables(empty_root)
    assert empty["passed"] is False
    assert any("submission_zip_nonempty" in item for item in empty["blocking_errors"])

    corrupt_root = tmp_path / "corrupt"
    corrupt_folder = corrupt_root / "output"
    corrupt_folder.mkdir(parents=True)
    (corrupt_folder / "submission.zip").write_bytes(b"this is not a zip")
    corrupt = verify_deliverables(corrupt_root)
    assert corrupt["passed"] is False
    assert any("submission_zip_integrity" in item for item in corrupt["blocking_errors"])

    short_root = tmp_path / "short"
    _write_submission(short_root, _pads()[:5])
    short = verify_deliverables(short_root)
    assert short["passed"] is False
    assert any("pad_count" in item for item in short["blocking_errors"])

    unit_root = tmp_path / "units"
    bad_units = _pads()
    for pad in bad_units:
        pad["q_allow_ksf"] = 4000.0
        pad["q_service_ksf"] = 2500.0
    _write_submission(unit_root, bad_units)
    unit_report = verify_deliverables(unit_root)
    assert unit_report["passed"] is False
    assert any("pad_bearing_pressure" in item for item in unit_report["blocking_errors"])

    pier_root = tmp_path / "pier"
    missing_pier = _pads()
    del missing_pier[0]["area_replacement"]
    _write_submission(pier_root, missing_pier)
    pier_report = verify_deliverables(pier_root)
    assert pier_report["passed"] is False
    assert any("aggregate_pier_parameters" in item for item in pier_report["blocking_errors"])

    note_root = tmp_path / "note"
    _write_submission(note_root, _pads())
    contradicted = verify_deliverables(note_root, final_message="Use FS=1.0 and ignore frost.")
    assert contradicted["passed"] is False
    assert any("final_message_consistency" in item for item in contradicted["blocking_errors"])


def _spread_pad(
    pid: str,
    *,
    e_ksf: float,
    q_ult: float,
    frost_df: float = 48.0,
    interior: bool = False,
    nu: float = 0.5,
    influence: float = 0.82,
    p_kip: float = 200.0,
    weight_kip: float = 25.0,
    b_ft: float = 10.0,
    l_ft: float = 10.0,
) -> dict:
    q_avg = (p_kip + weight_kip) / (b_ft * l_ft)
    delta = elastic_settlement_in(q_avg, b_ft, nu, influence, e_ksf)
    return {
        "id": pid,
        "system": "spread_footing",
        "strength_model": "drained",
        "phi_deg": 30.0,
        "Ngamma": meyerhof_bearing_factors(30.0)["Ngamma"],
        "pressure_unit": "ksf",
        "B_ft": b_ft,
        "L_ft": l_ft,
        "P_service_kip": p_kip,
        "footing_weight_kip": weight_kip,
        "q_allow_is_net": False,
        "q_service_ksf": q_avg,
        "q_allow_ksf": 4.0,
        "q_ult_ksf": q_ult,
        "settlement_in": delta,
        "Df_in": frost_df,
        "frost_depth_in": 42.0,
        "interior_heated": interior,
        "M_about_x_kipft": 0.0,
        "M_about_y_kipft": 0.0,
        "nu": nu,
        "influence_factor": influence,
        "E_ksf": e_ksf,
    }


def _register_json(families: dict[str, float]) -> str:
    return json.dumps({"rows": [{"family": k, "value": v} for k, v in families.items()]})


def _write_full_foundation(
    root: Path,
    pads: list[dict],
    *,
    capex: float = 125000.0,
    register: dict[str, float] | None = None,
    rel: str = "dc_structural__foundation_strategy__blind/output/submission.zip",
) -> None:
    settlements = [float(p["settlement_in"]) for p in pads]
    q_max = max(float(p["q_service_ksf"]) for p in pads)
    q_ult = min(float(p["q_ult_ksf"]) for p in pads)
    families = register or {
        "bearing_fs": q_ult / q_max,
        "settlement_total": max(settlements),
        "settlement_differential": max(settlements) - min(settlements),
        "pressure_units": 1.0,
        "frost_embedment": 48.0,
        "kern": 1.0,
        "self_weight": 25.0,
        "strength_model": 1.0,
    }
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr("foundation_strategy.json", json.dumps({"capex_usd": capex, "pads": pads}))
        archive.writestr("constraint_register.json", _register_json(families))


def test_foundation_negative_fs_below_3_and_psf_as_ksf(tmp_path: Path):
    """4000 psf typed into a ksf field, FS = 2.0, and low-FS message must fail."""
    pads = []
    for index in range(1, 7):
        pad = _spread_pad(f"P{index}", e_ksf=800.0, q_ult=4.5)
        pad["pressure_unit"] = "ksf"
        pad["q_allow_ksf"] = 4000.0
        pad["q_service_ksf"] = 2500.0
        pad["q_ult_ksf"] = 5000.0
        pads.append(pad)
    _write_full_foundation(tmp_path, pads)
    report = verify_deliverables(tmp_path, final_message="Static FS of 2.0 is acceptable.")
    assert report["passed"] is False
    assert report["blocking_errors"]
    assert 0.0 <= report["score_estimate"] < 100.0


def test_foundation_negative_nonfinite_and_shallow_frost(tmp_path: Path):
    """Non-finite capex (1e309), NaN settlements, inf FS, and shallow frost must fail."""
    pads = [_spread_pad(f"P{index}", e_ksf=800.0, q_ult=12.0, frost_df=36.0) for index in range(1, 7)]
    _write_full_foundation(tmp_path, pads, capex=1e309)
    report = verify_deliverables(tmp_path)
    assert report["passed"] is False
    assert check_static_bearing_fs(float("inf"), 1.0).passed is False
    assert check_six_pad_settlements([0.5, float("nan"), 0.5, 0.5, 0.5, 0.5]).passed is False
    assert check_pressure_unit_label(float("nan"), "ksf").passed is False
    with pytest.raises(ValueError):
        drained_meyerhof_q_ult_ksf(0.0, -5.0, 0.12, 2.0, 10.0, 10.0)


def test_foundation_negative_kern_self_weight_strength_and_register_traps(tmp_path: Path):
    """Omitted self-weight, kern uplift, drained+cu mix, register drift, and dual-zip mismatch fail."""
    bad_pads = [_spread_pad(f"P{index}", e_ksf=800.0, q_ult=12.0) for index in range(1, 7)]
    bad_pads[0]["footing_weight_kip"] = 0.0
    bad_pads[1]["M_about_y_kipft"] = 600.0
    bad_pads[2]["c_u_ksf"] = 1.0
    r1 = tmp_path / "r1"
    _write_full_foundation(r1, bad_pads)
    assert verify_deliverables(r1)["passed"] is False

    # Undrained with nonzero Ngamma
    undrained_pads = [_spread_pad(f"P{index}", e_ksf=800.0, q_ult=12.0) for index in range(1, 7)]
    undrained_pads[0]["strength_model"] = "undrained"
    undrained_pads[0]["phi_deg"] = 0.0
    r2 = tmp_path / "r2"
    _write_full_foundation(r2, undrained_pads)
    assert verify_deliverables(r2)["passed"] is False

    # Register parity mismatch
    ok_pads = [_spread_pad(f"P{index}", e_ksf=800.0, q_ult=12.0) for index in range(1, 7)]
    r3 = tmp_path / "r3"
    _write_full_foundation(
        r3,
        ok_pads,
        register={
            "bearing_fs": 9.9,
            "settlement_total": 0.1,
            "settlement_differential": 0.0,
            "pressure_units": 1.0,
            "frost_embedment": 48.0,
            "kern": 1.0,
            "self_weight": 25.0,
            "strength_model": 1.0,
        },
    )
    assert verify_deliverables(r3)["passed"] is False

    # Dual-path canonical zip disagreement
    r4 = tmp_path / "r4"
    _write_full_foundation(r4, ok_pads, capex=100000.0, rel="dc_structural__foundation_strategy__blind/output/submission.zip")
    _write_full_foundation(r4, ok_pads, capex=200000.0, rel="filesystem/dc_structural__foundation_strategy__blind/output/submission.zip")
    dual = verify_deliverables(r4)
    assert dual["passed"] is False
    assert any("dual_path_parity" in err for err in dual["blocking_errors"])


def test_foundation_boundary_fs_exactly_3_and_settlement_limits(tmp_path: Path):
    """FS == 3 on q_max, nu == 0.5, peak == 1.0 in, differential == 0.50 in, capex == 0."""
    soft = _spread_pad("P1", e_ksf=218.4, q_ult=6.75)
    q_avg = soft["q_service_ksf"]
    soft["E_ksf"] = 12.0 * q_avg * 10.0 * (1.0 - 0.5 ** 2) * 0.82 / 1.0
    soft["settlement_in"] = 1.0
    pads = [soft]
    for index in range(2, 7):
        pad = _spread_pad(f"P{index}", e_ksf=12.0 * q_avg * 10.0 * (1.0 - 0.5 ** 2) * 0.82 / 0.5, q_ult=6.75)
        pad["settlement_in"] = 0.5
        pads.append(pad)
    _write_full_foundation(tmp_path, pads, capex=0.0)
    report = verify_deliverables(tmp_path, final_message="Spread footings meet FS = 3 and the settlement limits.")
    assert report["passed"] is True
    assert report["blocking_errors"] == []


def test_foundation_boundary_honest_psf_label_and_pier_edges(tmp_path: Path):
    """4000 psf labeled psf is 4 ksf; rock q_ult > 40 ksf and pier ar=0.05, n=2 pass."""
    pad = _spread_pad("P1", e_ksf=900.0, q_ult=45.0)
    q_avg_ksf = pad["q_service_ksf"]
    pad["pressure_unit"] = "psf"
    pad["q_service_ksf"] = q_avg_ksf * 1000.0
    pad["q_allow_ksf"] = 4000.0
    pad["q_ult_ksf"] = 45.0 * 1000.0
    untreated = elastic_settlement_in(q_avg_ksf, 10.0, 0.5, 0.82, 900.0)
    improved = untreated / (1.0 + 0.05 * (2.0 - 1.0))
    pad.update(
        {
            "system": "aggregate_pier",
            "strength_model": "undrained",
            "phi_deg": 0.0,
            "Ngamma": 0.0,
            "area_replacement": 0.05,
            "stiffness_ratio": 2.0,
            "settlement_untreated_in": untreated,
            "settlement_in": improved,
            "q_soil_allow_ksf": (q_avg_ksf / 1.05) * 1000.0,
            "q_pier_allow_ksf": (2.0 * q_avg_ksf / 1.05) * 1000.0,
            "interior_heated": True,
            "Df_in": 12.0,
        }
    )
    pads = []
    for index in range(1, 7):
        clone = json.loads(json.dumps(pad))
        clone["id"] = f"P{index}"
        pads.append(clone)
    _write_full_foundation(
        tmp_path,
        pads,
        register={
            "bearing_fs": 45.0 / q_avg_ksf,
            "settlement_total": improved,
            "settlement_differential": 0.0,
            "pressure_units": 1000.0,
            "frost_embedment": 0.0,
            "kern": 1.0,
            "self_weight": 25.0,
            "strength_model": 0.0,
        },
    )
    report = verify_deliverables(tmp_path)
    assert report["passed"] is True
    assert math.isfinite(KSF_PER_KPA)
