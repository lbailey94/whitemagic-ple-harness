"""Deterministic tests for the municipal solar witness-package verifier."""

import csv
import json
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
