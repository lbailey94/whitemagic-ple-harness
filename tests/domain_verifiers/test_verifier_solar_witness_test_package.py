"""Deterministic tests for the municipal solar witness-package verifier."""

import csv
import json
import math
import zipfile
from pathlib import Path

import pytest

from harness.domain_verifiers.verifier_solar_witness_test_package import (
    TASK_SPEC,
    check_dc_loop_voltage_drop,
    check_iec61724_performance_ratio,
    check_iec62446_insulation,
    check_nec6907_cold_voc,
    check_nec6908_current_and_ocpd,
    check_witness_sample_and_irradiance,
    iec62446_min_insulation_megohm,
    verify_deliverables,
)


def test_task_spec_covers_standards_and_traps():
    assert TASK_SPEC["id"] == "solar-witness-test-package"
    assert TASK_SPEC["grading"] == "rubric"
    assert TASK_SPEC["domain"] == "Electrical engineering"
    assert len(TASK_SPEC["governing_standards"]) >= 5
    assert len(TASK_SPEC["fatal_traps"]) >= 6
    assert TASK_SPEC["deliverables"] == [
        "/filesystem/",
        "/app/output/",
        "/app/tools/.apps_data/",
    ]


def test_cold_voc_nominal_passes_equipment_limit():
    result = check_nec6907_cold_voc(49.5, -0.0029, -15.0, 18, 1000.0)
    assert result.passed is True
    assert result.severity == "info"
    assert result.measured == pytest.approx(994.356, rel=1e-9)
    assert result.expected == pytest.approx(1000.0)


def test_cold_voc_over_limit_and_positive_beta_fail():
    over = check_nec6907_cold_voc(49.5, -0.0029, -15.0, 19, 1000.0)
    assert over.passed is False
    assert over.severity == "fatal"
    assert over.measured == pytest.approx(1049.598, rel=1e-9)
    assert over.measured > over.expected
    trap = check_nec6907_cold_voc(49.5, 0.0029, -15.0, 18, 1000.0)
    assert trap.passed is False
    assert trap.measured == pytest.approx(0.0029)
    assert "positive" in trap.message


def test_dc_loop_drop_limit_and_foot_unit_trap():
    ok = check_dc_loop_voltage_drop(8.0, 0.003, 30.0, 720.0)
    assert ok.passed is True
    assert ok.measured == pytest.approx(0.2)
    hot = check_dc_loop_voltage_drop(10.0, 0.005, 400.0, 400.0)
    assert hot.passed is False
    assert hot.measured == pytest.approx(10.0)
    assert hot.expected == pytest.approx(3.0)
    feet = check_dc_loop_voltage_drop(8.0, 0.003, 30.0, 720.0, length_unit="ft")
    assert feet.passed is False
    assert feet.severity == "fatal"
    assert feet.measured == pytest.approx(-1.0)


def test_nec6908_ampacity_and_ocpd_boundaries():
    ok = check_nec6908_current_and_ocpd(11.2, 2, 28.0, 35.0)
    assert ok.passed is True
    assert ok.expected == pytest.approx(35.0)
    short_ampacity = check_nec6908_current_and_ocpd(11.2, 2, 27.9, 40.0)
    assert short_ampacity.passed is False
    assert short_ampacity.measured == pytest.approx(27.9)
    assert short_ampacity.expected == pytest.approx(28.0)
    short_ocpd = check_nec6908_current_and_ocpd(11.2, 2, 40.0, 34.9)
    assert short_ocpd.passed is False
    assert short_ocpd.measured == pytest.approx(34.9)
    assert short_ocpd.expected == pytest.approx(35.0)


def test_insulation_voltage_class_and_ohm_conversion():
    assert iec62446_min_insulation_megohm(120.0) == pytest.approx(0.5)
    assert iec62446_min_insulation_megohm(120.1) == pytest.approx(1.0)
    at_limit = check_iec62446_insulation(120.0, 0.5, "megohm")
    assert at_limit.passed is True
    assert at_limit.measured == pytest.approx(0.5)
    next_class = check_iec62446_insulation(121.0, 0.5, "megohms")
    assert next_class.passed is False
    assert next_class.expected == pytest.approx(1.0)
    from_ohms = check_iec62446_insulation(600.0, 2_000_000, "ohm")
    assert from_ohms.passed is True
    assert from_ohms.measured == pytest.approx(2.0)
    bad_unit = check_iec62446_insulation(600.0, 2.0, "kOhm")
    assert bad_unit.passed is False
    assert bad_unit.severity == "fatal"


def test_performance_ratio_acceptance_irradiance_and_gamma_sign():
    boundary = check_iec61724_performance_ratio(1000.0, 1000.0, 0.0, 25.0, 800.0)
    assert boundary.passed is True
    assert boundary.measured == pytest.approx(0.8)
    low = check_iec61724_performance_ratio(1000.0, 1000.0, 0.0, 25.0, 799.0)
    assert low.passed is False
    assert low.measured == pytest.approx(0.799)
    dim = check_iec61724_performance_ratio(1000.0, 399.0, -0.004, 45.0, 1000.0)
    assert dim.passed is False
    assert dim.measured == pytest.approx(399.0)
    assert dim.expected == pytest.approx(400.0)
    hot_cell = check_iec61724_performance_ratio(100000.0, 800.0, -0.004, 45.0, 70000.0)
    assert hot_cell.passed is True
    assert hot_cell.measured == pytest.approx(70000.0 / 73600.0, rel=1e-12)
    bad_gamma = check_iec61724_performance_ratio(1000.0, 1000.0, 0.001, 25.0, 900.0)
    assert bad_gamma.passed is False


def test_witness_sample_fraction_and_irradiance_gate():
    municipal = check_witness_sample_and_irradiance(100, 10, 700.0, True)
    assert municipal.passed is True
    assert municipal.measured == pytest.approx(0.10)
    short = check_witness_sample_and_irradiance(100, 9, 800.0, True)
    assert short.passed is False
    dark = check_witness_sample_and_irradiance(100, 10, 699.9, True)
    assert dark.passed is False
    no_cold = check_witness_sample_and_irradiance(100, 10, 900.0, False)
    assert no_cold.passed is False
    small_ok = check_witness_sample_and_irradiance(8, 8, 750.0, True)
    assert small_ok.passed is True
    assert small_ok.expected == pytest.approx(1.0)
    small_miss = check_witness_sample_and_irradiance(8, 7, 750.0, True)
    assert small_miss.passed is False
    overflow = check_witness_sample_and_irradiance(10, 11, 800.0, True)
    assert overflow.passed is False


def _write_package(root: Path, include_zip: bool = True) -> None:
    (root / "filesystem").mkdir(parents=True)
    (root / "app" / "output").mkdir(parents=True)
    (root / "app" / "tools" / ".apps_data").mkdir(parents=True)
    (root / "filesystem" / "witness_scope.json").write_text(
        json.dumps({"array_id": "MUNI-NORTH-1", "system_voltage_v": 1000, "n_strings": 120}),
        encoding="utf-8",
    )
    schedule = root / "app" / "output" / "witness_schedule.csv"
    with schedule.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["string_id", "irradiance_w_m2", "test_type"])
        writer.writeheader()
        writer.writerow({"string_id": "S01", "irradiance_w_m2": "850", "test_type": "iv_curve"})
    (root / "app" / "output" / "results.json").write_text(
        json.dumps(
            {
                "voc_string_cold_v": 994.356,
                "insulation_megohm": 2.5,
                "performance_ratio": 0.91,
            }
        ),
        encoding="utf-8",
    )
    (root / "app" / "tools" / ".apps_data" / "manifest.json").write_text(
        json.dumps({"package_id": "witness-2026-12", "task_id": "solar-witness-test-package"}),
        encoding="utf-8",
    )
    if include_zip:
        with zipfile.ZipFile(root / "app" / "output" / "iv_curves.zip", "w") as archive:
            archive.writestr("S01.csv", "voltage_v,current_a\n10,1\n")


def test_deliverables_complete_package_passes(tmp_path: Path):
    _write_package(tmp_path, include_zip=True)
    report = verify_deliverables(tmp_path, final_message="Municipal solar witness package is ready for AHJ review.")
    assert report["passed"] is True
    assert report["blocking_errors"] == []
    assert report["score_estimate"] == pytest.approx(1.0)
    names = {item["name"] for item in report["checks"]}
    assert "zip:iv_curves.zip" in names
    assert "dir:app/tools/.apps_data" in names


def test_deliverables_reject_empty_message_missing_scope_and_bad_zip(tmp_path: Path):
    out = tmp_path / "app" / "output"
    out.mkdir(parents=True)
    (tmp_path / "app" / "tools" / ".apps_data").mkdir(parents=True)
    with zipfile.ZipFile(out / "empty.zip", "w"):
        pass
    (out / "corrupt.zip").write_bytes(b"this is not a zip")
    (tmp_path / "app" / "tools" / ".apps_data" / "manifest.json").write_text(
        json.dumps({"package_id": "x", "task_id": "other-task"}),
        encoding="utf-8",
    )
    report = verify_deliverables(tmp_path, final_message="   ")
    assert report["passed"] is False
    assert report["score_estimate"] < 1.0
    assert report["blocking_errors"]
    by_name = {item["name"]: item for item in report["checks"]}
    assert by_name["final_message"]["passed"] is False
    assert by_name["dir:filesystem"]["passed"] is False
    assert by_name["witness_scope_json"]["passed"] is False
    assert by_name["zip:empty.zip"]["passed"] is False
    assert by_name["zip:corrupt.zip"]["passed"] is False
    assert by_name["manifest_json"]["passed"] is False


_FINAL_WITNESS = "Municipal solar witness package records the IEEE 1547 PCC check and string tests."


def _cold_voc_fixture() -> dict:
    params = {
        "voc_stc_v": 49.5,
        "beta_voc_per_c": -0.0029,
        "t_min_c": -15.0,
        "n_series": 18,
        "v_equipment_max_v": 1000.0,
    }
    result = check_nec6907_cold_voc(
        params["voc_stc_v"],
        params["beta_voc_per_c"],
        params["t_min_c"],
        params["n_series"],
        params["v_equipment_max_v"],
    )
    params["voc_string_cold_v"] = result.measured
    return params


def _write_extended_package(
    root: Path,
    *,
    n_strings: int | float,
    n_rows: int,
    irradiance: str,
    extra_scope: dict,
    results: dict,
    test_type: str = "iv_curve",
    manifest_array_id: str | None = None,
) -> None:
    (root / "filesystem").mkdir(parents=True)
    (root / "app" / "output").mkdir(parents=True)
    (root / "app" / "tools" / ".apps_data").mkdir(parents=True)
    scope = {
        "array_id": "MUNI-NORTH-1",
        "system_voltage_v": 1000,
        "n_strings": n_strings,
        "pcc_voltage_pu": 1.0,
    }
    scope.update(extra_scope)
    (root / "filesystem" / "witness_scope.json").write_text(json.dumps(scope), encoding="utf-8")
    schedule = root / "app" / "output" / "witness_schedule.csv"
    with schedule.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["string_id", "irradiance_w_m2", "test_type"])
        writer.writeheader()
        for index in range(n_rows):
            kind = "cold_voc" if index == 0 else test_type
            writer.writerow(
                {"string_id": f"S{index:02d}", "irradiance_w_m2": irradiance, "test_type": kind}
            )
    (root / "app" / "output" / "results.json").write_text(json.dumps(results), encoding="utf-8")
    (root / "app" / "tools" / ".apps_data" / "manifest.json").write_text(
        json.dumps(
            {
                "package_id": "witness-2026-12",
                "task_id": "solar-witness-test-package",
                "array_id": scope["array_id"] if manifest_array_id is None else manifest_array_id,
            }
        ),
        encoding="utf-8",
    )


def _valid_extended_results(voc: float) -> dict:
    p_stc_w, g_poa, gamma, t_cell = 1000.0, 400.0, -0.004, 45.0
    p_exp = p_stc_w * (g_poa / 1000.0) * (1.0 + gamma * (t_cell - 25.0))
    i_sc, n_parallel = 11.2, 2
    i_max = 1.25 * n_parallel * i_sc
    i_mp, r_ohm, length_m, v_ref = 8.0, 0.003, 30.0, 720.0
    drop_pct = 100.0 * i_mp * (2.0 * r_ohm * length_m) / v_ref
    return {
        "voc_string_cold_v": voc,
        "insulation_megohm": 1.0,
        "performance_ratio": 0.80,
        "p_stc_w": p_stc_w,
        "g_poa_w_m2": g_poa,
        "gamma_p_per_c": gamma,
        "t_cell_c": t_cell,
        "p_meas_w": 0.80 * p_exp,
        "i_sc_stc_a": i_sc,
        "n_parallel": n_parallel,
        "ampacity_corrected_a": i_max,
        "ocpd_a": 1.25 * i_max,
        "i_mp_a": i_mp,
        "r_ohm_per_m": r_ohm,
        "length_m": length_m,
        "v_ref_v": v_ref,
        "length_unit": "m",
        "reported_drop_pct": drop_pct,
    }


def test_nonfinite_and_unit_traps_rejected_by_witness_helpers():
    assert check_nec6907_cold_voc(49.5, -0.0029, -15.0, 18, float("inf")).passed is False
    assert check_nec6907_cold_voc(49.5, -0.0029, 25.0, 18, 1000.0).passed is False
    assert check_nec6907_cold_voc(49.5, -0.0029, 40.0, 18, 1000.0).passed is False
    assert check_nec6907_cold_voc(49.5, -1e-9, -15.0, 18, 1000.0).passed is False
    assert check_nec6907_cold_voc(49.5, -0.30, -15.0, 18, 150000.0).passed is False

    ohm_km = check_dc_loop_voltage_drop(8.0, 0.3, 1.0, 720.0)
    assert ohm_km.passed is False
    assert ohm_km.severity == "fatal"
    assert check_dc_loop_voltage_drop(float("nan"), 0.003, 30.0, 720.0).passed is False

    assert check_nec6908_current_and_ocpd(11.2, 2, float("inf"), 35.0).passed is False
    assert check_nec6908_current_and_ocpd(11.2, True, 28.0, 35.0).passed is False  # type: ignore[arg-type]

    assert check_iec62446_insulation(600.0, float("inf"), "megohm").passed is False
    assert check_iec62446_insulation(600.0, 250000.0, "megohm").passed is False
    assert check_iec62446_insulation(600.0, 2.0, "MOhm").passed is True
    assert check_iec62446_insulation(600.0, 2.0, "M\u03a9").passed is True

    assert check_iec61724_performance_ratio(1000.0, 1000.0, -0.40, 45.0, 900.0).passed is False
    assert check_iec61724_performance_ratio(1000.0, 1000.0, 0.0, 45.0, 900.0).passed is False
    assert check_iec61724_performance_ratio(1000.0, 1000.0, -0.004, 45.0, 2000.0).passed is False
    assert check_iec61724_performance_ratio(1000.0, 1000.0, -0.004, 45.0, float("inf")).passed is False

    bad_irr = check_witness_sample_and_irradiance(100, 10, float("nan"), True)
    assert bad_irr.passed is False
    assert bad_irr.severity == "fatal"


def test_inf_voc_short_sample_and_ohm_scale_insulation_fail_g1(tmp_path: Path):
    voc = _cold_voc_fixture()
    results = _valid_extended_results(voc["voc_string_cold_v"])
    results["insulation_megohm"] = 250000.0
    results["gamma_p_per_c"] = 0.0
    _write_extended_package(
        tmp_path / "finite_bad",
        n_strings=100,
        n_rows=9,
        irradiance="inf",
        extra_scope=voc,
        results=results,
        test_type="visual",
    )
    report = verify_deliverables(tmp_path / "finite_bad", final_message=_FINAL_WITNESS)
    assert report["passed"] is False
    assert report["blocking_errors"]
    assert 0.0 < report["score_estimate"] < 1.0

    inf_root = tmp_path / "inf_json"
    _write_extended_package(
        inf_root,
        n_strings=100,
        n_rows=10,
        irradiance="750",
        extra_scope=voc,
        results=_valid_extended_results(voc["voc_string_cold_v"]),
    )
    (inf_root / "app" / "output" / "results.json").write_text(
        '{"voc_string_cold_v": 1e309, "insulation_megohm": 2.0, "performance_ratio": 0.9}',
        encoding="utf-8",
    )
    inf_report = verify_deliverables(inf_root, final_message=_FINAL_WITNESS)
    assert inf_report["passed"] is False
    assert inf_report["blocking_errors"]


def test_stc_nameplate_voc_dark_iv_and_thin_message_fail_g1(tmp_path: Path):
    voc = _cold_voc_fixture()
    voc["t_min_c"] = 25.0
    voc["beta_voc_per_c"] = -0.0029
    results = _valid_extended_results(18 * 49.5)
    results["g_poa_w_m2"] = 399.0
    results["length_unit"] = "ft"
    _write_extended_package(
        tmp_path,
        n_strings=8,
        n_rows=8,
        irradiance="699.9",
        extra_scope=voc,
        results=results,
    )
    report = verify_deliverables(tmp_path, final_message="ok")
    assert report["passed"] is False
    blob = " ".join(report["blocking_errors"]).lower()
    assert "final_message" in blob or "40" in blob
    assert report["score_estimate"] < 1.0
    by_name = {item["name"]: item for item in report["checks"]}
    assert by_name["witness_schedule_csv"]["passed"] is False
    assert by_name["engineering_register"]["passed"] is False


def test_pcc_window_and_array_id_mismatch_fail_g1(tmp_path: Path):
    voc = _cold_voc_fixture()
    scope_bad_pcc = dict(voc)
    scope_bad_pcc["pcc_voltage_pu"] = 105.0
    _write_extended_package(
        tmp_path / "pcc",
        n_strings=100,
        n_rows=10,
        irradiance="750",
        extra_scope=scope_bad_pcc,
        results=_valid_extended_results(voc["voc_string_cold_v"]),
    )
    pcc_rep = verify_deliverables(tmp_path / "pcc", final_message=_FINAL_WITNESS)
    assert pcc_rep["passed"] is False
    assert any("pcc_voltage_pu" in err for err in pcc_rep["blocking_errors"])

    _write_extended_package(
        tmp_path / "array_id",
        n_strings=100,
        n_rows=10,
        irradiance="750",
        extra_scope=voc,
        results=_valid_extended_results(voc["voc_string_cold_v"]),
        manifest_array_id="WRONG-ARRAY",
    )
    arr_rep = verify_deliverables(tmp_path / "array_id", final_message=_FINAL_WITNESS)
    assert arr_rep["passed"] is False


def test_small_array_full_sample_and_ten_percent_iec_boundaries_pass_g1(tmp_path: Path):
    voc = _cold_voc_fixture()
    assert math.isfinite(voc["voc_string_cold_v"])
    results_small = _valid_extended_results(voc["voc_string_cold_v"])
    scope_small = dict(voc)
    scope_small["system_voltage_v"] = 120
    results_small["insulation_megohm"] = 0.5
    _write_extended_package(
        tmp_path / "small",
        n_strings=8,
        n_rows=8,
        irradiance="700",
        extra_scope=scope_small,
        results=results_small,
    )
    small_report = verify_deliverables(tmp_path / "small", final_message=_FINAL_WITNESS)
    assert small_report["blocking_errors"] == []
    assert small_report["passed"] is True

    results_large = _valid_extended_results(voc["voc_string_cold_v"])
    results_large["insulation_megohm"] = 1.0
    scope_large = dict(voc)
    scope_large["pcc_voltage_pu"] = 0.88
    scope_large["system_voltage_v"] = 120.1
    _write_extended_package(
        tmp_path / "large",
        n_strings=100.0,
        n_rows=10,
        irradiance="700.0",
        extra_scope=scope_large,
        results=results_large,
    )
    large_report = verify_deliverables(tmp_path / "large", final_message=_FINAL_WITNESS)
    assert large_report["blocking_errors"] == []
    assert large_report["passed"] is True
    assert large_report["score_estimate"] == pytest.approx(1.0)
