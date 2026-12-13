"""Deterministic tests for verifier_lv_cable_sizing. All cases must pass."""

import math
import zipfile
from pathlib import Path

import pytest

from harness.domain_verifiers.verifier_lv_cable_sizing import (
    K_ALUMINUM_75C,
    K_COPPER_75C,
    MM2_TO_CMIL,
    TASK_SPEC,
    adjusted_ampacity_a,
    ambient_temp_correction,
    ccc_adjustment_factor,
    check_area_unit_trap,
    check_conductor_area,
    check_duct_bank_ampacity,
    check_length_unit_trap,
    check_voltage_drop,
    duct_bank_mutual_factor,
    required_circular_mils,
    verify_deliverables,
    voltage_drop_percent,
    voltage_drop_volts,
)


def test_task_spec_identity_and_trap_coverage():
    assert TASK_SPEC["id"] == "lv-cable-sizing"
    assert TASK_SPEC["grading"] == "checks-judge"
    assert TASK_SPEC["domain"] == "Electrical engineering"
    assert len(TASK_SPEC["governing_standards"]) >= 6
    assert len(TASK_SPEC["fatal_traps"]) >= 6
    assert len(TASK_SPEC["deliverables"]) == 2
    assert all(item.endswith("submission.zip") for item in TASK_SPEC["deliverables"])


def test_voltage_drop_nominal_three_phase_passes():
    # 100 A, 150 ft, 1/0 Cu (105600 cmil), 480 V, K=12.9 at 75 C.
    vd = voltage_drop_volts(3, 100.0, 150.0, 105600.0, K_COPPER_75C)
    expected = math.sqrt(3.0) * 12.9 * 100.0 * 150.0 / 105600.0
    assert math.isclose(vd, expected, rel_tol=1e-12)
    pct = voltage_drop_percent(vd, 480.0)
    assert pct < 3.0
    result = check_voltage_drop(3, 100.0, 150.0, 105600.0, 480.0, 3.0)
    assert result.passed
    assert result.severity == "info"
    assert math.isclose(result.measured, pct, rel_tol=1e-12)
    assert result.expected == 3.0


def test_voltage_drop_long_feeder_fails_three_percent():
    result = check_voltage_drop(3, 100.0, 2000.0, 105600.0, 480.0, 3.0)
    assert result.passed is False
    assert result.severity == "blocking"
    assert result.measured > 3.0
    single = voltage_drop_volts(1, 100.0, 2000.0, 105600.0, K_COPPER_75C)
    three = voltage_drop_volts(3, 100.0, 2000.0, 105600.0, K_COPPER_75C)
    assert math.isclose(single / three, 2.0 / math.sqrt(3.0), rel_tol=1e-12)


def test_aluminum_k_and_wrong_voltage_base():
    vd_al = voltage_drop_volts(3, 80.0, 250.0, 167800.0, K_ALUMINUM_75C)
    vd_cu = voltage_drop_volts(3, 80.0, 250.0, 167800.0, K_COPPER_75C)
    assert math.isclose(vd_al / vd_cu, 21.2 / 12.9, rel_tol=1e-12)
    # Same volts are a larger percent of a 208 V base than of a 480 V base.
    low = check_voltage_drop(3, 200.0, 400.0, 105600.0, 208.0, 3.0, K_ALUMINUM_75C, "Al")
    high = check_voltage_drop(3, 200.0, 400.0, 105600.0, 480.0, 3.0, K_ALUMINUM_75C, "Al")
    assert low.passed is False
    assert high.measured < low.measured
    assert math.isclose(low.measured / high.measured, 480.0 / 208.0, rel_tol=1e-12)


def test_required_cmil_inverts_voltage_drop_and_area_check():
    limit_v = 14.4  # 3% of 480 V
    need = required_circular_mils(3, 100.0, 150.0, limit_v, K_COPPER_75C)
    back = voltage_drop_volts(3, 100.0, 150.0, need, K_COPPER_75C)
    assert math.isclose(back, limit_v, rel_tol=1e-12)
    assert check_conductor_area(need, 3, 100.0, 150.0, limit_v).passed
    assert check_conductor_area(need * 0.5, 3, 100.0, 150.0, limit_v).passed is False
    # 1/0 copper on this short run is well above the voltage-drop minimum.
    generous = check_conductor_area(105600.0, 3, 100.0, 150.0, limit_v)
    assert generous.passed
    assert generous.measured > generous.expected


def test_ampacity_nominal_and_code_limit_failure():
    nominal = check_duct_bank_ampacity(100.0, 150.0, 75.0, 30.0, 3, 1, 90.0)
    assert nominal.passed
    assert math.isclose(nominal.expected, 150.0, rel_tol=1e-12)
    # 40 C ambient and 6 CCC: sqrt(35/45) * 0.80 * 150 A is below a 120 A load.
    f_temp = math.sqrt((75.0 - 40.0) / (75.0 - 30.0))
    assert math.isclose(ambient_temp_correction(75.0, 40.0), f_temp, rel_tol=1e-12)
    assert ccc_adjustment_factor(3) == 1.0
    assert ccc_adjustment_factor(4) == 0.80
    assert ccc_adjustment_factor(6) == 0.80
    assert ccc_adjustment_factor(7) == 0.70
    assert ccc_adjustment_factor(10) == 0.50
    assert ccc_adjustment_factor(21) == 0.45
    assert ccc_adjustment_factor(31) == 0.40
    assert ccc_adjustment_factor(41) == 0.35
    derated = check_duct_bank_ampacity(120.0, 150.0, 75.0, 40.0, 6, 1, 90.0)
    expected_allow = 150.0 * f_temp * 0.80
    assert math.isclose(derated.expected, expected_allow, rel_tol=1e-12)
    assert derated.passed is False
    assert derated.measured == 120.0


def test_duct_bank_mutual_heating_and_soil_rho():
    assert math.isclose(duct_bank_mutual_factor(1, 90.0), 1.0, rel_tol=1e-12)
    assert math.isclose(duct_bank_mutual_factor(3, 90.0), 0.90, rel_tol=1e-12)
    assert math.isclose(duct_bank_mutual_factor(20, 90.0), 0.50, rel_tol=1e-12)
    soil = math.sqrt(90.0 / 180.0)
    allow = adjusted_ampacity_a(200.0, 75.0, 30.0, 3, 3, 180.0)
    assert math.isclose(allow, 200.0 * 0.90 * soil, rel_tol=1e-12)
    ok = check_duct_bank_ampacity(100.0, 200.0, 75.0, 30.0, 3, 3, 90.0)
    assert ok.passed
    assert math.isclose(ok.expected, 180.0, rel_tol=1e-12)
    hot_soil = check_duct_bank_ampacity(150.0, 200.0, 75.0, 30.0, 3, 3, 180.0)
    assert hot_soil.passed is False
    with pytest.raises(ValueError):
        ambient_temp_correction(75.0, 75.0)
    with pytest.raises(ValueError):
        ccc_adjustment_factor(0)


def test_unit_traps_for_meters_round_trip_and_square_millimetres():
    model = voltage_drop_volts(1, 30.0, 100.0, 10380.0, K_COPPER_75C)
    assert math.isclose(model, 2.0 * 12.9 * 30.0 * 100.0 / 10380.0, rel_tol=1e-12)
    meters = check_length_unit_trap("ft", model * 0.3048, model)
    assert meters.passed is False
    assert "meters" in meters.message
    doubled = check_length_unit_trap("feet", model * 2.0, model)
    assert doubled.passed is False
    assert "round_trip" in doubled.message
    consistent = check_length_unit_trap("ft", model, model)
    assert consistent.passed
    assert math.isclose(consistent.measured, 1.0, rel_tol=1e-12)
    still_metric = check_length_unit_trap("m", model, model)
    assert still_metric.passed is False
    mm2 = check_area_unit_trap(53.49, "mm2")
    assert mm2.passed is False
    assert math.isclose(mm2.expected, 53.49 * MM2_TO_CMIL, rel_tol=1e-12)
    assert MM2_TO_CMIL > 1973.0
    assert MM2_TO_CMIL < 1974.0
    tiny = check_area_unit_trap(53.49, "cmil")
    assert tiny.passed is False
    real = check_area_unit_trap(105600.0, "circular_mils")
    assert real.passed


def _write_schedule(path: Path, rows: str) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("wire_schedule.csv", rows)


HEADER = "circuit_id,current_a,length_ft,circular_mils,voltage_v,ampacity_a,phases\n"


def test_deliverable_zip_passes(tmp_path: Path):
    _write_schedule(
        tmp_path / "submission.zip",
        HEADER + "F1,100,150,105600,480,150,3\n",
    )
    result = verify_deliverables(tmp_path, final_message="")
    assert result["passed"] is True
    assert result["blocking_errors"] == []
    assert math.isclose(result["score_estimate"], 1.0, rel_tol=1e-12)
    names = {item["name"] for item in result["checks"]}
    assert {"deliverable_exists", "zip_nonempty", "schedule_present", "voltage_drop", "duct_bank_ampacity"} <= names


def test_deliverable_missing_empty_corrupt_and_over_drop(tmp_path: Path):
    missing = verify_deliverables(tmp_path)
    assert missing["passed"] is False
    assert missing["score_estimate"] == 0.0
    assert missing["blocking_errors"]

    empty = tmp_path / "submission.zip"
    with zipfile.ZipFile(empty, "w"):
        pass
    empty_result = verify_deliverables(tmp_path)
    assert empty_result["passed"] is False
    assert any("empty" in msg for msg in empty_result["blocking_errors"])

    empty.unlink()
    junk = tmp_path / "submission.zip"
    junk.write_bytes(b"this is not a zip")
    corrupt = verify_deliverables(tmp_path)
    assert corrupt["passed"] is False
    assert corrupt["score_estimate"] == 0.1

    junk.unlink()
    _write_schedule(
        tmp_path / "submission.zip",
        HEADER + "F2,200,5000,105600,480,400,3\n",
    )
    over = verify_deliverables(tmp_path)
    assert over["passed"] is False
    assert any(item["name"] == "voltage_drop" and item["passed"] is False for item in over["checks"])
    assert any(item["name"] == "duct_bank_ampacity" and item["passed"] is True for item in over["checks"])

    (tmp_path / "submission.zip").unlink()
    with zipfile.ZipFile(tmp_path / "submission.zip", "w") as zf:
        zf.writestr("notes.txt", "no schedule here")
    absent = verify_deliverables(tmp_path)
    assert absent["passed"] is False
    assert any("schedule" in msg for msg in absent["blocking_errors"])


G1_HEADER = "circuit_id,current_a,length_ft,circular_mils,voltage_v,ampacity_a,phases,vd_pct,conductor,n_ccc\n"


def _pct(phases: int, current: float, length: float, cmil: float, volts: float, k_const: float) -> float:
    return voltage_drop_percent(voltage_drop_volts(phases, current, length, cmil, k_const), volts)


def test_infinite_and_bool_values_fail_g1(tmp_path: Path) -> None:
    good = _pct(3, 100.0, 150.0, 105600.0, 480.0, K_COPPER_75C)
    _write_schedule(tmp_path / "submission.zip", G1_HEADER + f"F1,100,150,inf,480,inf,3,{good:.6f},Cu,3\n")
    result = verify_deliverables(tmp_path)
    assert result["passed"] is False
    assert any("finite" in item.lower() for item in result["blocking_errors"])

    assert check_voltage_drop(3, 100.0, 150.0, float("inf"), 480.0).passed is False
    assert check_duct_bank_ampacity(100.0, float("inf"), 75.0, 30.0, 3).passed is False
    assert check_area_unit_trap(float("nan"), "cmil").passed is False
    assert check_voltage_drop(True, 100.0, 150.0, 105600.0, 480.0).passed is False  # type: ignore[arg-type]


def test_second_circuit_factor_two_and_aluminum_k_fail_g1(tmp_path: Path) -> None:
    cmil = 105600.0
    good = _pct(3, 100.0, 150.0, cmil, 480.0, K_COPPER_75C)
    forged = _pct(1, 100.0, 150.0, cmil, 480.0, K_COPPER_75C)
    _write_schedule(
        tmp_path / "submission.zip",
        G1_HEADER + f"F1,100,150,{cmil},480,150,3,{good:.8f},Cu,3\nF2,100,150,{cmil},480,150,3,{forged:.8f},Cu,3\n",
    )
    res_factor2 = verify_deliverables(tmp_path)
    assert res_factor2["passed"] is False
    assert any("sqrt(3)" in item or "multiplier" in item for item in res_factor2["blocking_errors"])

    al_dir = tmp_path / "al_cu_k"
    al_dir.mkdir()
    cu_pct = _pct(3, 100.0, 900.0, cmil, 480.0, K_COPPER_75C)
    _write_schedule(al_dir / "submission.zip", G1_HEADER + f"F1,100,900,{cmil},480,150,3,{cu_pct:.8f},Al,3\n")
    res_al = verify_deliverables(al_dir)
    assert res_al["passed"] is False


def test_ln_voltage_base_metres_mm2_and_fractional_phases_fail_g1(tmp_path: Path) -> None:
    cmil = 105600.0
    pct_277 = _pct(3, 50.0, 100.0, cmil, 277.0, K_COPPER_75C)
    _write_schedule(tmp_path / "submission.zip", G1_HEADER + f"F1,50,100,{cmil},277,150,3,{pct_277:.8f},Cu,3\n")
    res_ln = verify_deliverables(tmp_path)
    assert res_ln["passed"] is False
    assert any("l-n" in item.lower() for item in res_ln["blocking_errors"])

    extra_hdr = "circuit_id,current_a,length_ft,circular_mils,voltage_v,ampacity_a,phases,vd_pct,length_unit,area_unit\n"
    pct_480 = _pct(3, 50.0, 100.0, cmil, 480.0, K_COPPER_75C)
    unit_dir = tmp_path / "units"
    unit_dir.mkdir()
    _write_schedule(unit_dir / "submission.zip", extra_hdr + f"F1,50,100,53.49,480,150,3,{pct_480:.8f},m,mm2\n")
    res_units = verify_deliverables(unit_dir)
    assert res_units["passed"] is False
    assert any("length_unit" in item for item in res_units["blocking_errors"])
    assert any("mm^2" in item for item in res_units["blocking_errors"])

    frac_dir = tmp_path / "frac"
    frac_dir.mkdir()
    _write_schedule(frac_dir / "submission.zip", G1_HEADER + f"F1,50,100,{cmil},480,150,3.9,{pct_480:.8f},Cu,3\n")
    assert verify_deliverables(frac_dir)["passed"] is False


def test_dual_path_zip_mismatch_and_corrupt_sidecar_json_g1(tmp_path: Path) -> None:
    cmil = 105600.0
    good = _pct(3, 100.0, 150.0, cmil, 480.0, K_COPPER_75C)
    p1 = tmp_path / "submission.zip"
    p2 = tmp_path / "output" / "submission.zip"
    p2.parent.mkdir(parents=True)
    _write_schedule(p1, G1_HEADER + f"F1,100,150,{cmil},480,150,3,{good:.8f},Cu,3\n")
    _write_schedule(p2, G1_HEADER + f"F1,110,150,{cmil},480,150,3,{good:.8f},Cu,3\n")
    res_dual = verify_deliverables(tmp_path)
    assert res_dual["passed"] is False
    assert any("differ" in item for item in res_dual["blocking_errors"])

    sidecar_dir = tmp_path / "sidecar"
    sidecar_dir.mkdir()
    with zipfile.ZipFile(sidecar_dir / "submission.zip", "w") as zf:
        zf.writestr("wire_schedule.csv", G1_HEADER + f"F1,100,150,{cmil},480,150,3,{good:.8f},Cu,3\n")
        zf.writestr("notes.json", "{corrupt sidecar")
    assert verify_deliverables(sidecar_dir)["passed"] is True


def test_percent_drop_five_percent_and_derated_ampacity_equality_pass_g1(tmp_path: Path) -> None:
    volts = 480.0
    cmil = required_circular_mils(3, 100.0, 200.0, 0.05 * volts, K_COPPER_75C)
    pct = _pct(3, 100.0, 200.0, cmil, volts, K_COPPER_75C)
    assert math.isclose(pct, 5.0, rel_tol=0.0, abs_tol=1e-9)
    _write_schedule(tmp_path / "submission.zip", G1_HEADER + f"F1,100,200,{cmil:.8f},{volts},100,3,{pct:.8f},Cu,3\n")
    res_vd = verify_deliverables(tmp_path, final_message="combined drop at 5 percent")
    assert res_vd["passed"] is True
    assert res_vd["blocking_errors"] == []

    amp_dir = tmp_path / "amp_eq"
    amp_dir.mkdir()
    pct_al = _pct(3, 100.0, 50.0, 105600.0, 480.0, K_ALUMINUM_75C)
    _write_schedule(amp_dir / "submission.zip", G1_HEADER + f"F1,100,50,105600,480,125,3,{pct_al:.8f},Al,6\n")
    res_amp = verify_deliverables(amp_dir)
    assert res_amp["passed"] is True
    assert res_amp["blocking_errors"] == []
    amp = next(item for item in res_amp["checks"] if item["name"] == "duct_bank_ampacity")
    assert math.isclose(amp["expected"], 100.0, rel_tol=0.0, abs_tol=1e-9)
    assert amp["passed"] is True
