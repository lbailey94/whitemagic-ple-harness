"""Deterministic tests for the office PV permission-to-operate verifier."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from harness.domain_verifiers.verifier_permission_to_operate_memo import (
    ANSI_240_RANGE_A_MAX_V,
    ANSI_240_RANGE_A_MIN_V,
    K_COPPER_OHM_CMIL_PER_FT,
    TASK_SPEC,
    check_ac_voltage_drop_copper,
    check_busbar_120_percent,
    check_pv_source_circuit_ampacity,
    check_service_voltage_range_a,
    check_string_voc_cold,
    verify_deliverables,
)


def _cold_voc(v_oc_stc_v, n_series, beta, t_min, t_stc=25.0):
    return n_series * v_oc_stc_v * (1.0 + beta * (t_min - t_stc))


def _vd_percent(current_a, length_ft, circular_mils, voltage_v):
    return (
        100.0
        * (2.0 * K_COPPER_OHM_CMIL_PER_FT * current_a * length_ft)
        / (circular_mils * voltage_v)
    )


def _write_passing_tree(root: Path) -> None:
    (root / "filesystem").mkdir(parents=True)
    (root / "app" / "output").mkdir(parents=True)
    (root / "app" / "tools" / ".apps_data").mkdir(parents=True)
    (root / "filesystem" / "single_line.txt").write_text(
        "Office PV interconnection single-line, service 240 V.\n",
        encoding="utf-8",
    )
    (root / "app" / "output" / "pto_memo.md").write_text(
        "\n".join(
            [
                "Permission to Operate",
                "Office complex rooftop photovoltaic system.",
                "Interconnection complies with IEEE 1547-2018 and UL 1741 SB.",
                "Cold string voltage is 448 V, within the inverter limit.",
                "Measured service voltage is 240 V.",
                "The single-line diagram is filed with this memo.",
                "NEC 705.12 busbar check and NEC 690.8 ampacity check are attached.",
            ]
        ),
        encoding="utf-8",
    )
    (root / "app" / "tools" / ".apps_data" / "run.json").write_text(
        '{"task": "permission-to-operate-memo"}\n',
        encoding="utf-8",
    )


def test_task_spec_covers_pto_standards_and_traps():
    assert TASK_SPEC["id"] == "permission-to-operate-memo"
    assert TASK_SPEC["grading"] == "rubric"
    assert TASK_SPEC["domain"] == "Electrical engineering"
    assert "/filesystem/" in TASK_SPEC["deliverables"]
    assert "/app/output/" in TASK_SPEC["deliverables"]
    assert "/app/tools/.apps_data/" in TASK_SPEC["deliverables"]
    assert len(TASK_SPEC["governing_standards"]) >= 6
    assert len(TASK_SPEC["fatal_traps"]) >= 6
    blob = " ".join(TASK_SPEC["governing_standards"])
    assert "IEEE 1547" in blob
    assert "NFPA 70" in blob
    assert "ANSI C84.1" in blob


def test_cold_voc_nominal_office_string_passes():
    result = check_string_voc_cold(
        v_oc_stc_v=40.0,
        n_series=10,
        beta_voc_per_c=-0.003,
        t_min_c=-15.0,
        inverter_max_dc_v=600.0,
    )
    expected = _cold_voc(40.0, 10, -0.003, -15.0)
    assert expected < 600.0
    assert result.passed is True
    assert result.severity == "info"
    assert result.measured == pytest.approx(expected)
    assert result.expected == pytest.approx(600.0)
    assert result.name == "string_voc_cold"


def test_cold_voc_exceeds_inverter_max_fails():
    beta = -0.0028
    t_min = -20.0
    expected = _cold_voc(49.5, 14, beta, t_min)
    result = check_string_voc_cold(49.5, 14, beta, t_min, inverter_max_dc_v=600.0)
    assert expected > 600.0
    assert result.passed is False
    assert result.severity == "blocking"
    assert result.measured == pytest.approx(expected)


def test_source_circuit_ampacity_nominal_pass():
    # I_max = 1.25 * 1 * 8 = 10 A; pre-adjustment requirement = 12.5 A.
    result = check_pv_source_circuit_ampacity(
        i_sc_a=8.0,
        n_parallel=1,
        base_ampacity_a=12.5,
        temp_correction=1.0,
        conduit_adjustment=1.0,
    )
    assert result.passed is True
    assert result.measured == pytest.approx(12.5)
    assert result.expected == pytest.approx(10.0)


def test_source_circuit_ampacity_misses_second_125_percent():
    result = check_pv_source_circuit_ampacity(
        i_sc_a=8.0,
        n_parallel=1,
        base_ampacity_a=12.0,
        temp_correction=1.0,
        conduit_adjustment=1.0,
    )
    assert result.passed is False
    assert result.measured == pytest.approx(12.0)
    assert result.expected == pytest.approx(10.0)


def test_source_circuit_ampacity_fails_when_derating_drops_below_imax():
    # Table ampacity clears 12.5 A, but 40 A * 0.5 = 20 A is still below a
    # two-string I_max of 1.25 * 2 * 9 = 22.5 A.
    result = check_pv_source_circuit_ampacity(
        i_sc_a=9.0,
        n_parallel=2,
        base_ampacity_a=40.0,
        temp_correction=0.5,
        conduit_adjustment=1.0,
    )
    assert 40.0 >= 1.25 * 1.25 * 2 * 9.0
    assert result.measured == pytest.approx(20.0)
    assert result.expected == pytest.approx(22.5)
    assert result.passed is False


def test_ac_voltage_drop_pass_and_code_limit_fail():
    passing = check_ac_voltage_drop_copper(
        current_a=10.0,
        length_ft=100.0,
        circular_mils=6450.0,
        voltage_v=200.0,
    )
    assert passing.measured == pytest.approx(2.0)
    assert passing.expected == pytest.approx(3.0)
    assert passing.passed is True

    failing = check_ac_voltage_drop_copper(
        current_a=10.0,
        length_ft=100.0,
        circular_mils=1290.0,
        voltage_v=200.0,
    )
    assert failing.measured == pytest.approx(_vd_percent(10.0, 100.0, 1290.0, 200.0))
    assert failing.measured == pytest.approx(10.0)
    assert failing.passed is False
    assert failing.severity == "blocking"


def test_voltage_drop_rejects_metres_as_unit_trap():
    result = check_ac_voltage_drop_copper(
        current_a=32.0,
        length_ft=30.0,
        circular_mils=41740.0,
        voltage_v=240.0,
        length_unit="m",
    )
    assert result.passed is False
    assert result.measured == pytest.approx(-1.0)
    assert "Unit trap" in result.message
    assert result.severity == "blocking"


def test_busbar_120_percent_boundary_passes_and_overcurrent_fails():
    at_limit = check_busbar_120_percent(
        bus_rating_a=200.0,
        main_ocpd_a=200.0,
        inverter_continuous_ac_a=32.0,
    )
    assert at_limit.measured == pytest.approx(240.0)
    assert at_limit.expected == pytest.approx(240.0)
    assert at_limit.passed is True

    over = check_busbar_120_percent(
        bus_rating_a=200.0,
        main_ocpd_a=200.0,
        inverter_continuous_ac_a=40.0,
    )
    assert over.measured == pytest.approx(250.0)
    assert over.expected == pytest.approx(240.0)
    assert over.passed is False


def test_ansi_c84_range_a_edges():
    assert check_service_voltage_range_a(ANSI_240_RANGE_A_MIN_V).passed is True
    assert check_service_voltage_range_a(ANSI_240_RANGE_A_MAX_V).passed is True
    assert check_service_voltage_range_a(240.0).passed is True
    low = check_service_voltage_range_a(227.9)
    high = check_service_voltage_range_a(252.1)
    assert low.passed is False
    assert high.passed is False
    wrong_nominal = check_service_voltage_range_a(240.0, nominal_v=208.0)
    assert wrong_nominal.passed is False
    assert wrong_nominal.expected == pytest.approx(240.0)


def test_deliverables_complete_package_passes(tmp_path: Path):
    _write_passing_tree(tmp_path)
    report = verify_deliverables(
        tmp_path,
        final_message="Permission to operate the office PV system is recommended.",
    )
    assert report["passed"] is True
    assert report["blocking_errors"] == []
    assert report["score_estimate"] == pytest.approx(100.0)
    assert all(item["passed"] for item in report["checks"])


def test_deliverables_missing_memo_and_corrupt_zip_fail(tmp_path: Path):
    (tmp_path / "filesystem").mkdir(parents=True)
    (tmp_path / "app" / "output").mkdir(parents=True)
    (tmp_path / "app" / "tools" / ".apps_data").mkdir(parents=True)
    (tmp_path / "filesystem" / "broken.zip").write_bytes(b"this is not a zip archive")
    (tmp_path / "app" / "output" / "notes.txt").write_text(
        "Draft only. No interconnection statement.\n",
        encoding="utf-8",
    )
    report = verify_deliverables(tmp_path, final_message="")
    assert report["passed"] is False
    names = {item["name"]: item["passed"] for item in report["checks"]}
    assert names["filesystem_nonempty"] is True
    assert names["pto_memo_substance"] is False
    assert names["zip_integrity"] is False
    assert names["final_message"] is False
    assert report["score_estimate"] < 100.0
    assert report["blocking_errors"]


def test_empty_zip_is_blocking_even_with_a_valid_memo(tmp_path: Path):
    _write_passing_tree(tmp_path)
    empty = tmp_path / "filesystem" / "empty.zip"
    with zipfile.ZipFile(empty, "w") as handle:
        assert handle.namelist() == []
    report = verify_deliverables(
        tmp_path,
        final_message="PTO granted for the office photovoltaic interconnection.",
    )
    assert report["passed"] is False
    zip_check = next(item for item in report["checks"] if item["name"] == "zip_integrity")
    assert zip_check["passed"] is False
    assert zip_check["measured"] == pytest.approx(1.0)
