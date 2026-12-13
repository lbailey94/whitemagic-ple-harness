"""Deterministic tests for slab-on-grade fill compaction acceptance."""

import json
import zipfile
from pathlib import Path

import pytest

from harness.domain_verifiers.verifier_fill_compaction_acceptance import (
    TASK_SPEC,
    check_field_dry_unit_weight,
    check_individual_tests_not_averaged,
    check_lift_thickness,
    check_moisture_window,
    check_oversize_corrected_proctor,
    check_relative_compaction,
    check_test_frequency,
    check_wet_density_not_substituted,
    check_zero_air_voids,
    d4718_corrected_max_dry_unit_weight,
    d4718_corrected_optimum_moisture_percent,
    dry_unit_weight_from_wet,
    verify_deliverables,
    zero_air_voids_dry_unit_weight,
)

PASS_MESSAGE = "Lift accepted at 95.2 percent of ASTM D1557 modified Proctor."


def _report(
    field: float = 123.75,
    maximum: float = 130.0,
    moisture: float = 12.4,
    optimum: float = 12.5,
    proctor: str = "ASTM D1557",
) -> dict:
    return {
        "field_dry_unit_weight": field,
        "max_dry_unit_weight": maximum,
        "field_moisture_percent": moisture,
        "optimum_moisture_percent": optimum,
        "relative_compaction_percent": field / maximum * 100.0,
        "proctor_method": proctor,
    }


def _package(root: Path, report: dict, archive: str = "good") -> None:
    filesystem = root / "filesystem"
    output = root / "app" / "output"
    apps = root / "app" / "tools" / ".apps_data"
    filesystem.mkdir(parents=True)
    output.mkdir(parents=True)
    apps.mkdir(parents=True)
    (filesystem / "slab_fill_notes.txt").write_text(
        "Structural slab-on-grade fill controlled by ASTM D1557.",
        encoding="utf-8",
    )
    payload = json.dumps(report)
    (output / "compaction_acceptance.json").write_text(payload, encoding="utf-8")
    (apps / "manifest.json").write_text(
        json.dumps({"task_id": "fill-compaction-acceptance"}),
        encoding="utf-8",
    )
    zip_path = output / "compaction_package.zip"
    if archive == "good":
        with zipfile.ZipFile(zip_path, "w") as archive_file:
            archive_file.writestr("compaction_acceptance.json", payload)
    elif archive == "empty":
        with zipfile.ZipFile(zip_path, "w") as archive_file:
            archive_file.writestr("readme.txt", b"")
    elif archive == "corrupt":
        zip_path.write_bytes(b"this is not a zip archive")
    else:
        raise AssertionError(archive)


def test_task_spec_lists_standards_and_traps():
    assert TASK_SPEC["id"] == "fill-compaction-acceptance"
    assert TASK_SPEC["title"] == "Acceptance of slab-on-grade fill compaction testing"
    assert TASK_SPEC["domain"] == "Civil engineering"
    assert TASK_SPEC["grading"] == "rubric"
    assert TASK_SPEC["deliverables"] == [
        "/filesystem/",
        "/app/output/",
        "/app/tools/.apps_data/",
    ]
    assert len(TASK_SPEC["governing_standards"]) >= 8
    assert len(TASK_SPEC["fatal_traps"]) >= 6
    assert any("D1557" in item for item in TASK_SPEC["governing_standards"])
    assert any("D4718" in item for item in TASK_SPEC["fatal_traps"])


def test_relative_compaction_passes_nominal_and_exact_boundary():
    nominal = check_relative_compaction(124.5, 130.0, 95.0)
    assert nominal.passed is True
    assert nominal.severity == "info"
    assert nominal.measured["relative_compaction_percent"] == pytest.approx(124.5 / 130.0 * 100.0)
    boundary = check_relative_compaction(123.5, 130.0, 95.0)
    assert boundary.passed is True
    assert boundary.measured["relative_compaction_percent"] == pytest.approx(95.0, abs=1e-6)
    upper = check_relative_compaction(127.4, 130.0, 98.0)
    assert upper.passed is True
    assert upper.measured["relative_compaction_percent"] == pytest.approx(98.0, abs=1e-6)


def test_relative_compaction_rejects_low_result_and_mixed_units():
    low = check_relative_compaction(120.0, 130.0, 95.0)
    assert low.passed is False
    assert low.severity == "major"
    assert low.measured["relative_compaction_percent"] == pytest.approx(120.0 / 130.0 * 100.0)
    just_under = check_relative_compaction(123.4, 130.0, 95.0)
    assert just_under.passed is False
    mixed = check_relative_compaction(19.6, 130.0, 95.0)
    assert mixed.passed is False
    assert mixed.severity == "critical"
    assert "unit" in mixed.message.lower()
    fraction = check_relative_compaction(124.5, 130.0, 0.95)
    assert fraction.passed is False
    assert fraction.severity == "critical"


def test_moisture_window_edges_and_decimal_fraction_trap():
    inside = check_moisture_window(13.0, 12.5, 2.0)
    assert inside.passed is True
    low_edge = check_moisture_window(10.5, 12.5, 2.0)
    high_edge = check_moisture_window(14.5, 12.5, 2.0)
    assert low_edge.passed is True
    assert high_edge.passed is True
    too_wet = check_moisture_window(15.0, 12.5, 2.0)
    too_dry = check_moisture_window(10.49, 12.5, 2.0)
    assert too_wet.passed is False
    assert too_wet.severity == "major"
    assert too_dry.passed is False
    trap = check_moisture_window(0.125, 12.5, 2.0)
    assert trap.passed is False
    assert trap.severity == "critical"
    assert "fraction" in trap.message.lower()


def test_dry_unit_weight_from_wet_density():
    assert dry_unit_weight_from_wet(138.6, 12.0) == pytest.approx(123.75, abs=1e-6)
    matched = check_field_dry_unit_weight(138.6, 12.0, 123.75)
    assert matched.passed is True
    assert matched.measured["computed_dry_unit_weight"] == pytest.approx(123.75, abs=1e-6)
    omitted_conversion = check_field_dry_unit_weight(138.6, 12.0, 120.0)
    assert omitted_conversion.passed is False
    assert omitted_conversion.severity == "major"
    assert omitted_conversion.measured["relative_error_percent"] == pytest.approx(
        abs(123.75 - 120.0) / 123.75 * 100.0,
        abs=1e-4,
    )
    trap = check_field_dry_unit_weight(138.6, 0.12, 123.75)
    assert trap.passed is False
    assert trap.severity == "critical"


def test_zero_air_voids_ceiling_us_and_si():
    us_ceiling = zero_air_voids_dry_unit_weight(12.0, 2.70, 62.4)
    assert us_ceiling == pytest.approx(127.250755, abs=1e-4)
    possible = check_zero_air_voids(123.75, 12.0, 2.70, 62.4)
    assert possible.passed is True
    assert 80.0 < possible.measured["saturation_percent"] < 100.0
    impossible = check_zero_air_voids(130.0, 12.0, 2.70, 62.4)
    assert impossible.passed is False
    assert impossible.severity == "critical"
    si_ceiling = zero_air_voids_dry_unit_weight(12.0, 2.70, 9.81)
    assert si_ceiling == pytest.approx(20.005287, abs=1e-4)
    assert check_zero_air_voids(19.5, 12.0, 2.70, 9.81).passed is True
    assert check_zero_air_voids(21.0, 12.0, 2.70, 9.81).passed is False
    mixed = check_zero_air_voids(19.5, 12.0, 2.70, 62.4)
    assert mixed.passed is False
    assert mixed.severity == "critical"
    fraction = check_zero_air_voids(123.75, 0.12, 2.70, 62.4)
    assert fraction.passed is False
    assert fraction.severity == "critical"


def test_astm_d4718_oversize_correction():
    corrected_density = d4718_corrected_max_dry_unit_weight(120.0, 70.0, 30.0, 2.65, 62.4)
    corrected_moisture = d4718_corrected_optimum_moisture_percent(14.0, 70.0, 2.0, 30.0)
    assert corrected_density == pytest.approx(130.760714, abs=1e-4)
    assert corrected_moisture == pytest.approx(10.4)
    accepted = check_oversize_corrected_proctor(
        120.0, 70.0, 30.0, 2.65, 62.4, corrected_density, 14.0, 2.0, corrected_moisture
    )
    assert accepted.passed is True
    skipped = check_oversize_corrected_proctor(
        120.0, 70.0, 30.0, 2.65, 62.4, 120.0, 14.0, 2.0, corrected_moisture
    )
    assert skipped.passed is False
    assert skipped.severity == "major"
    coarse_density = d4718_corrected_max_dry_unit_weight(120.0, 55.0, 45.0, 2.65, 62.4)
    coarse_moisture = d4718_corrected_optimum_moisture_percent(14.0, 55.0, 2.0, 45.0)
    too_coarse = check_oversize_corrected_proctor(
        120.0, 55.0, 45.0, 2.65, 62.4, coarse_density, 14.0, 2.0, coarse_moisture
    )
    assert too_coarse.passed is False
    assert too_coarse.severity == "critical"
    bad_sum = check_oversize_corrected_proctor(
        120.0, 70.0, 20.0, 2.65, 62.4, corrected_density, 14.0, 2.0, corrected_moisture
    )
    assert bad_sum.passed is False
    assert bad_sum.severity == "critical"


def test_lift_thickness_acceptance_and_unit_trap():
    assert check_lift_thickness(8.0).passed is True
    assert check_lift_thickness(6.0, unit="in").passed is True
    too_thick = check_lift_thickness(9.0, unit="in")
    assert too_thick.passed is False
    assert too_thick.severity == "major"
    millimeters_as_inches = check_lift_thickness(200.0, unit="in")
    assert millimeters_as_inches.passed is False
    assert millimeters_as_inches.severity == "critical"
    assert check_lift_thickness(200.0, unit="mm").passed is True
    assert check_lift_thickness(250.0, unit="mm").passed is False
    inches_as_millimeters = check_lift_thickness(8.0, unit="mm")
    assert inches_as_millimeters.passed is False
    assert inches_as_millimeters.severity == "critical"
    assert check_lift_thickness(20.0, unit="cm").severity == "critical"


def test_test_frequency_acceptance_and_unit_trap():
    at_limit = check_test_frequency(10000.0, 4, 2500.0, "ft2")
    assert at_limit.passed is True
    assert at_limit.measured["area_per_test"] == pytest.approx(2500.0)
    too_sparse = check_test_frequency(10000.0, 3, 2500.0, "ft2")
    assert too_sparse.passed is False
    assert too_sparse.severity == "major"
    assert too_sparse.measured["area_per_test"] == pytest.approx(10000.0 / 3.0)
    metric = check_test_frequency(900.0, 4, 232.0, "m2")
    assert metric.passed is True
    assert check_test_frequency(1000.0, 4, 232.0, "m2").passed is False
    feet_limit_on_meters = check_test_frequency(1000.0, 4, 2500.0, "m2")
    assert feet_limit_on_meters.passed is False
    assert feet_limit_on_meters.severity == "critical"
    meter_limit_on_feet = check_test_frequency(10000.0, 4, 232.0, "ft2")
    assert meter_limit_on_feet.passed is False
    assert meter_limit_on_feet.severity == "critical"
    assert check_test_frequency(10000.0, 0, 2500.0, "ft2").severity == "critical"


def test_wet_density_ratio_cannot_replace_dry_density():
    failing = check_wet_density_not_substituted(120.0, 134.4, 130.0, 95.0)
    assert failing.passed is False
    assert failing.severity == "major"
    assert failing.measured["relative_compaction_percent"] == pytest.approx(120.0 / 130.0 * 100.0)
    assert failing.measured["misleading_wet_ratio_percent"] == pytest.approx(134.4 / 130.0 * 100.0)
    passing = check_wet_density_not_substituted(123.75, 138.6, 130.0, 95.0)
    assert passing.passed is True
    assert passing.measured["misleading_wet_ratio_percent"] == pytest.approx(138.6 / 130.0 * 100.0)
    impossible = check_wet_density_not_substituted(140.0, 138.6, 145.0, 95.0)
    assert impossible.passed is False
    assert impossible.severity == "critical"


def test_individual_tests_control_not_the_average():
    masked = check_individual_tests_not_averaged([98.0, 96.0, 91.0], 95.0)
    assert masked.passed is False
    assert masked.severity == "major"
    assert masked.measured["average_percent"] == pytest.approx(95.0)
    assert masked.measured["failing_count"] == 1
    clean = check_individual_tests_not_averaged([96.0, 95.0, 97.5], 95.0)
    assert clean.passed is True
    assert clean.measured["average_percent"] == pytest.approx((96.0 + 95.0 + 97.5) / 3.0)
    trap = check_individual_tests_not_averaged([0.98, 0.96], 95.0)
    assert trap.passed is False
    assert trap.severity == "critical"
    assert check_individual_tests_not_averaged([], 95.0).severity == "critical"


def test_verify_deliverables_complete_package_passes(tmp_path: Path):
    _package(tmp_path, _report())
    result = verify_deliverables(tmp_path, PASS_MESSAGE)
    assert result["passed"] is True
    assert result["blocking_errors"] == []
    assert result["score_estimate"] == 100.0
    assert len(result["checks"]) == 7
    assert all(item["passed"] for item in result["checks"])
    assert "compaction_report" in [item["name"] for item in result["checks"]]


def test_verify_deliverables_rejects_incomplete_corrupt_and_noncompliant_packages(tmp_path: Path):
    empty = verify_deliverables(tmp_path / "empty", "")
    assert empty["passed"] is False
    assert empty["score_estimate"] == 0.0
    assert len(empty["blocking_errors"]) == 7

    low_root = tmp_path / "low"
    _package(low_root, _report(field=120.0))
    low = verify_deliverables(low_root, PASS_MESSAGE)
    assert low["passed"] is False
    assert any("relative compaction" in item.lower() for item in low["blocking_errors"])

    proctor_root = tmp_path / "proctor"
    _package(proctor_root, _report(proctor="ASTM D698"))
    proctor = verify_deliverables(proctor_root, PASS_MESSAGE)
    assert proctor["passed"] is False
    assert any("D1557" in item for item in proctor["blocking_errors"])

    corrupt_root = tmp_path / "corrupt"
    _package(corrupt_root, _report(), archive="corrupt")
    corrupt = verify_deliverables(corrupt_root, PASS_MESSAGE)
    assert corrupt["passed"] is False
    assert any("archive" in item.lower() for item in corrupt["blocking_errors"])

    blank_root = tmp_path / "blankzip"
    _package(blank_root, _report(), archive="empty")
    blank = verify_deliverables(blank_root, PASS_MESSAGE)
    assert blank["passed"] is False
    assert any("archive" in item.lower() for item in blank["blocking_errors"])

    silent_root = tmp_path / "silent"
    _package(silent_root, _report())
    silent = verify_deliverables(silent_root, "")
    assert silent["passed"] is False
    assert any("final message" in item.lower() for item in silent["blocking_errors"])


def _fill_report(**overrides) -> dict:
    field = 123.75
    maximum = 130.0
    report = {
        "field_dry_unit_weight": field,
        "field_wet_unit_weight": 138.6,
        "max_dry_unit_weight": maximum,
        "field_moisture_percent": 12.0,
        "optimum_moisture_percent": 12.5,
        "relative_compaction_percent": field / maximum * 100.0,
        "relative_compaction_tests": [field / maximum * 100.0, 96.0],
        "proctor_method": "ASTM D1557",
        "specific_gravity": 2.70,
        "water_unit_weight": 62.4,
    }
    report.update(overrides)
    return report


def test_fill_rejects_wet_density_labeled_as_dry(tmp_path: Path):
    wet = 138.6
    maximum = 130.0
    report = _fill_report(
        field_dry_unit_weight=wet,
        field_wet_unit_weight=wet,
        relative_compaction_percent=wet / maximum * 100.0,
        relative_compaction_tests=[wet / maximum * 100.0],
    )
    _package(tmp_path, report)
    result = verify_deliverables(tmp_path, "Lift acceptance claimed at 106.6 percent compaction.")
    assert result["passed"] is False


def test_fill_rejects_density_above_zero_air_voids(tmp_path: Path):
    field = 140.0
    maximum = 145.0
    report = _fill_report(
        field_dry_unit_weight=field,
        field_wet_unit_weight=156.8,
        max_dry_unit_weight=maximum,
        field_moisture_percent=12.0,
        optimum_moisture_percent=12.0,
        relative_compaction_percent=field / maximum * 100.0,
        relative_compaction_tests=[field / maximum * 100.0],
        specific_gravity=2.70,
        water_unit_weight=62.4,
    )
    _package(tmp_path, report)
    result = verify_deliverables(tmp_path, "Lift acceptance claimed at 96.6 percent of Proctor.")
    assert result["passed"] is False


def test_fill_rejects_averaged_failing_test_and_unacceptable_message(tmp_path: Path):
    masked_root = tmp_path / "masked"
    _package(masked_root, _fill_report(relative_compaction_tests=[98.0, 96.0, 91.0]))
    masked = verify_deliverables(masked_root, PASS_MESSAGE)
    assert masked["passed"] is False

    msg_root = tmp_path / "unacceptable_msg"
    _package(msg_root, _fill_report())
    unacceptable = verify_deliverables(msg_root, "Result is unacceptable at 95.2.")
    assert unacceptable["passed"] is False
    accepted = verify_deliverables(msg_root, "Slab fill accepted at 95.2%.")
    assert accepted["passed"] is True


def test_fill_accepts_exact_95_percent_boundary_and_astm_suffix_and_mg_m3(tmp_path: Path):
    boundary_root = tmp_path / "boundary"
    field = 123.5
    maximum = 130.0
    report = _fill_report(
        field_dry_unit_weight=field,
        field_wet_unit_weight=field * 1.105,
        max_dry_unit_weight=maximum,
        field_moisture_percent=10.5,
        optimum_moisture_percent=12.5,
        relative_compaction_percent=95.0,
        relative_compaction_tests=[95.0, 96.2],
    )
    _package(boundary_root, report)
    result = verify_deliverables(boundary_root, "Lift acceptance at 95.0 percent of ASTM D1557.")
    assert result["passed"] is True
    assert result["blocking_errors"] == []

    suffix_root = tmp_path / "suffix"
    _package(suffix_root, _fill_report(proctor_method="ASTM D1557-12"))
    assert verify_deliverables(suffix_root, "Lift acceptance at 95.2 percent of ASTM D1557.")["passed"] is True

    zav_mg = check_zero_air_voids(1.98, 12.0, 2.70, 1.0)
    assert zav_mg.passed is True
    zav_mg_over = check_zero_air_voids(2.05, 12.0, 2.70, 1.0)
    assert zav_mg_over.passed is False
