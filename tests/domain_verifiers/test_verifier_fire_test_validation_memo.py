import math

import pytest

from harness.domain_verifiers import verifier_fire_test_validation_memo as v


def test_task_spec_complete():
    spec = v.TASK_SPEC
    assert spec["id"] == "fire-test-validation-memo"
    assert spec["grading"] == "rubric"
    assert spec["deliverables"] == ["/app/files/"]
    assert "ASTM E119" in spec["governing_standards"]
    assert "EN 1993-1-2" in spec["governing_standards"]
    assert len(spec["fatal_traps"]) >= 6
    assert len(spec["governing_standards"]) >= 5


def test_furnace_knots_and_midspan():
    assert v.astm_e119_furnace_temperature_f(0) == 68.0
    assert v.astm_e119_furnace_temperature_f(5) == 1000.0
    assert v.astm_e119_furnace_temperature_f(10) == 1300.0
    assert v.astm_e119_furnace_temperature_f(60) == 1700.0
    assert v.astm_e119_furnace_temperature_f(480) == 2300.0
    assert v.astm_e119_furnace_temperature_f(15) == pytest.approx(1362.5)
    assert v.astm_e119_furnace_temperature_c(0) == pytest.approx(20.0)
    with pytest.raises(ValueError):
        v.astm_e119_furnace_temperature_f(-0.1)
    with pytest.raises(ValueError):
        v.astm_e119_furnace_temperature_f(480.1)


def test_furnace_area_and_tolerance_bands():
    assert v.standard_furnace_area_f_min(60) == pytest.approx(85670.0)
    assert v.furnace_area_tolerance(30) == 0.10
    assert v.furnace_area_tolerance(60) == 0.10
    assert v.furnace_area_tolerance(61) == 0.075
    assert v.furnace_area_tolerance(120) == 0.075
    assert v.furnace_area_tolerance(121) == 0.05
    area = v.standard_furnace_area_f_min(60)
    assert v.check_furnace_area_compliance(60, area).passed
    assert v.check_furnace_area_compliance(60, area * 1.09).passed
    failed = v.check_furnace_area_compliance(60, area * 1.11)
    assert not failed.passed
    assert failed.severity == "blocking"
    assert failed.expected == pytest.approx(0.10)


def test_unexposed_pass_boundary_and_failures():
    exact = v.check_unexposed_surface(75.0, 325.0, 400.0, "F")
    assert exact.passed
    assert exact.measured == pytest.approx(325.0)
    assert exact.expected == pytest.approx(325.0)
    avg_fail = v.check_unexposed_surface(70.0, 320.1, 390.0, "F")
    assert not avg_fail.passed
    point_fail = v.check_unexposed_surface(70.0, 300.0, 395.1, "F")
    assert not point_fail.passed
    order_fail = v.check_unexposed_surface(70.0, 300.0, 250.0, "F")
    assert not order_fail.passed
    celsius_ok = v.check_unexposed_surface(20.0, 159.0, 201.0, "C")
    assert celsius_ok.passed
    celsius_fail = v.check_unexposed_surface(20.0, 160.0, 201.0, "C")
    assert not celsius_fail.passed


def test_limit_unit_mismatch_trap():
    assert v.check_reported_limit_units(250.0, "F", "average").passed
    assert v.check_reported_limit_units(325.0, "F", "maximum").passed
    assert v.check_reported_limit_units(139.0, "C", "average").passed
    swapped = v.check_reported_limit_units(139.0, "F", "average")
    assert not swapped.passed
    assert swapped.expected == pytest.approx(250.0)
    other = v.check_reported_limit_units(250.0, "C", "average")
    assert not other.passed
    assert not v.check_reported_limit_units(181.0, "F", "maximum").passed


def test_critical_steel_and_applicability():
    mu = 0.6
    expected = 39.19 * math.log(1.0 / (0.9674 * mu**3.833) - 1.0) + 482.0
    assert v.critical_steel_temperature_c(mu) == pytest.approx(expected)
    assert 540.0 < expected < 570.0
    assert v.check_critical_steel_temperature(mu, expected).passed
    assert not v.check_critical_steel_temperature(mu, expected + 25.0).passed
    low = v.check_critical_steel_temperature(0.21, 700.0)
    high = v.check_critical_steel_temperature(0.81, 400.0)
    assert not low.passed
    assert not high.passed
    assert v.check_critical_steel_temperature(0.22).passed
    assert v.check_critical_steel_temperature(0.80).passed


def test_steel_increment_and_timestep_trap():
    theta = 20.0
    specific = 425.0 + 0.773 * theta - 0.00169 * theta**2 + 0.00000222 * theta**3
    assert v.specific_heat_steel_j_per_kgk(theta) == pytest.approx(specific)
    expected = 1.0 / (specific * 7850.0) * 200.0 * 50000.0 * 5.0
    result = v.check_steel_temperature_increment(theta, 200.0, 50000.0, 5.0, 1.0)
    assert result.passed
    assert result.measured == pytest.approx(expected)
    assert 14.0 < result.measured < 15.0
    assert not v.check_steel_temperature_increment(theta, 200.0, 50000.0, 30.0, 1.0).passed
    assert not v.check_steel_temperature_increment(theta, 200.0, 50000.0, 5.0, 1.2).passed
    assert not v.check_steel_temperature_increment(theta, 0.0, 50000.0, 5.0, 1.0).passed
    assert not v.check_steel_temperature_increment(650.0, 200.0, 50000.0, 5.0, 1.0).passed


def test_sim_vs_test_iso_misuse_and_radiation():
    good = v.check_sim_vs_test([100.0, 200.0, 400.0], [110.0, 190.0, 410.0])
    assert good.passed
    assert good.measured == pytest.approx(10.0)
    bad = v.check_sim_vs_test([100.0, 200.0, 300.0], [180.0, 200.0, 300.0])
    assert not bad.passed
    mixed = v.check_sim_vs_test([80.0, 90.0, 100.0], [600.0, 700.0, 800.0])
    assert not mixed.passed
    assert "mixed" in mixed.message
    assert v.check_furnace_temperature_report(10.0, 1300.0).passed
    iso_trap = v.check_furnace_temperature_report(10.0, 20.0 + 345.0 * math.log10(81.0))
    assert not iso_trap.passed
    assert iso_trap.expected == pytest.approx(1300.0)
    flux = v.radiative_heat_flux_w_m2(1000.0, 20.0, 0.7)
    gas_k = 1273.15
    surface_k = 293.15
    expected_flux = 0.7 * v.STEFAN_BOLTZMANN_W_M2_K4 * (gas_k**4 - surface_k**4)
    assert flux == pytest.approx(expected_flux)
    assert 90000.0 < flux < 120000.0
    assert v.check_radiative_flux(1000.0, 20.0, 0.7, flux).passed
    assert not v.check_radiative_flux(1000.0, 20.0, 0.7, flux * 2.0).passed
    with pytest.raises(ValueError):
        v.radiative_heat_flux_w_m2(1000.0, 20.0, 1.4)


def test_rating_not_rounded_up():
    assert v.nominal_rating_min(74.0) == 60.0
    assert v.nominal_rating_min(90.0) == 90.0
    assert v.nominal_rating_min(25.0) == 0.0
    assert v.check_rating_claim(74.0, 60.0).passed
    rounded_up = v.check_rating_claim(74.0, 90.0)
    assert not rounded_up.passed
    assert rounded_up.expected == pytest.approx(60.0)


def _write_memo(directory):
    memo = directory / "validation_memo.md"
    memo.write_text(
        "\n".join(
            [
                "# ASTM E119 validation memo",
                "The simulation was compared with the furnace test.",
                "Average unexposed rise 230 F.",
                "Maximum unexposed rise 310 F.",
                "Furnace area deviation 4.2 percent.",
                "Fire-resistance rating 60 minutes.",
            ]
        ),
        encoding="utf-8",
    )
    return memo


def test_deliverable_pass(tmp_path):
    files = tmp_path / "app" / "files"
    files.mkdir(parents=True)
    _write_memo(files)
    result = v.verify_deliverables(tmp_path, final_message="Criteria satisfied. Rating 60 minutes, RMSE 12.5 C.")
    assert result["passed"] is True
    assert result["score_estimate"] == 100.0
    assert result["blocking_errors"] == []
    assert len(result["checks"]) >= 2


def test_deliverable_empty_corrupt_and_bad_metrics(tmp_path):
    empty_root = tmp_path / "empty"
    (empty_root / "app" / "files").mkdir(parents=True)
    empty = v.verify_deliverables(empty_root, final_message="Rating 60 minutes")
    assert empty["passed"] is False
    assert empty["score_estimate"] < 100.0
    assert any("empty" in item for item in empty["blocking_errors"])

    missing = v.verify_deliverables(tmp_path / "absent", final_message="Rating 60")
    assert missing["passed"] is False
    assert missing["score_estimate"] == 0.0

    corrupt_root = tmp_path / "corrupt"
    corrupt_files = corrupt_root / "app" / "files"
    corrupt_files.mkdir(parents=True)
    _write_memo(corrupt_files)
    (corrupt_files / "bundle.zip").write_bytes(b"PK\x03\x04 not-a-real-zip")
    corrupt = v.verify_deliverables(corrupt_root, final_message="Rating 60 minutes")
    assert corrupt["passed"] is False
    assert any("zip" in item.lower() for item in corrupt["blocking_errors"])

    metrics_root = tmp_path / "metrics"
    metrics_files = metrics_root / "app" / "files"
    metrics_files.mkdir(parents=True)
    _write_memo(metrics_files)
    area = v.standard_furnace_area_f_min(60.0)
    payload = {
        "duration_min": 60,
        "furnace_area_actual_F_min": area * 1.2,
        "initial_unexposed_F": 70,
        "average_unexposed_F": 300,
        "max_unexposed_F": 390,
        "sim_temps_C": [100, 200, 300],
        "test_temps_C": [102, 198, 305],
    }
    (metrics_files / "validation_metrics.json").write_text(v.json.dumps(payload), encoding="utf-8")
    bad_metrics = v.verify_deliverables(metrics_root, final_message="Rating 60 minutes with area error")
    assert bad_metrics["passed"] is False
    assert any("furnace_area_compliance" in item for item in bad_metrics["blocking_errors"])

    quiet = v.verify_deliverables(metrics_root, final_message="criteria satisfied without numbers")
    assert quiet["passed"] is False
    assert any("quantitative" in item for item in quiet["blocking_errors"])


def _fire_metrics(**overrides):
    duration = 60.0
    area = v.standard_furnace_area_f_min(duration)
    payload = {
        "duration_min": duration,
        "furnace_area_actual_F_min": area,
        "initial_unexposed_F": 75.0,
        "average_unexposed_F": 300.0,
        "max_unexposed_F": 380.0,
        "average_rise_limit_F": 250.0,
        "max_rise_limit_F": 325.0,
        "furnace_report_t_min": 60.0,
        "furnace_report_F": v.astm_e119_furnace_temperature_f(60.0),
        "minutes_sustained": 74.0,
        "claimed_rating_min": 60.0,
        "sim_temps_C": [100.0, 200.0, 400.0],
        "test_temps_C": [110.0, 190.0, 410.0],
    }
    payload.update(overrides)
    return payload


def _write_fire(root, metrics, message):
    files = root / "app" / "files"
    files.mkdir(parents=True)
    _write_memo(files)
    if metrics is not None:
        (files / "validation_metrics.json").write_text(v.json.dumps(metrics), encoding="utf-8")
    return v.verify_deliverables(root, final_message=message)


def test_fire_iso_curve_and_rounded_rating_are_not_g1(tmp_path):
    iso_f = 20.0 + 345.0 * math.log10(8.0 * 60.0 + 1.0)
    metrics = _fire_metrics(furnace_report_F=iso_f, minutes_sustained=74.0, claimed_rating_min=90.0)
    result = _write_fire(tmp_path, metrics, "Claimed rating 90 minutes.")
    assert result["passed"] is False
    blob = " ".join(result["blocking_errors"])
    assert "furnace_temperature_report" in blob
    assert "rating_claim" in blob


def test_fire_exact_limits_and_rating_boundary_pass(tmp_path):
    metrics = _fire_metrics(
        initial_unexposed_F=75.0,
        average_unexposed_F=325.0,
        max_unexposed_F=400.0,
        minutes_sustained=90.0,
        claimed_rating_min=90.0,
    )
    result = _write_fire(tmp_path, metrics, "Criteria held for 90 minutes, RMSE 12 C.")
    assert result["passed"] is True
    assert result["blocking_errors"] == []


def test_fire_area_tolerance_boundary_passes_at_60_min(tmp_path):
    area = v.standard_furnace_area_f_min(60.0)
    metrics = _fire_metrics(furnace_area_actual_F_min=area * 1.10)
    result = _write_fire(tmp_path, metrics, "Area deviation 10 percent at 60 minutes.")
    assert result["passed"] is True
    over = _write_fire(tmp_path / "over", _fire_metrics(furnace_area_actual_F_min=area * 1.11), "Area deviation 11 percent.")
    assert over["passed"] is False


def test_fire_nonfinite_and_invalid_metrics_rejected(tmp_path):
    assert not v.check_steel_temperature_increment(20.0, 200.0, float("inf"), 5.0, 1.0).passed
    assert not v.check_steel_temperature_increment(20.0, float("nan"), 50000.0, 5.0, 1.0).passed
    assert not v.check_sim_vs_test([100.0, float("nan")], [100.0, 105.0]).passed
    with pytest.raises(ValueError):
        v.nominal_rating_min(float("inf"))

    bad_type = _write_fire(tmp_path / "bad_type", _fire_metrics(duration_min="not-a-number"), "Rating 60 minutes.")
    assert bad_type["passed"] is False
    assert any("validation_metrics" in err for err in bad_type["blocking_errors"])

    bad_nan_root = tmp_path / "bad_nan"
    bad_nan_files = bad_nan_root / "app" / "files"
    bad_nan_files.mkdir(parents=True)
    _write_memo(bad_nan_files)
    (bad_nan_files / "validation_metrics.json").write_text(
        '{"duration_min": 60, "furnace_area_actual_F_min": NaN, "initial_unexposed_F": 75, '
        '"average_unexposed_F": 300, "max_unexposed_F": 380, "sim_temps_C": [100], "test_temps_C": [100]}',
        encoding="utf-8",
    )
    bad_nan = v.verify_deliverables(bad_nan_root, final_message="Rating 60 minutes.")
    assert bad_nan["passed"] is False

    unit_swap = _write_fire(
        tmp_path / "unit_swap",
        _fire_metrics(average_rise_limit_F=139.0),
        "Rating 60 minutes.",
    )
    assert unit_swap["passed"] is False
    assert any("reported_limit_units" in err for err in unit_swap["blocking_errors"])
