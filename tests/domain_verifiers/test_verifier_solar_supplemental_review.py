"""Deterministic tests for the solar supplemental interconnection verifier."""

from pathlib import Path

import pytest

from harness.domain_verifiers.verifier_solar_supplemental_review import (
    TASK_SPEC,
    check_cold_voc_vs_system_limit,
    check_ieee1547_continuous_voltage,
    check_interconnection_transformer_loading,
    check_pv_source_circuit_ampacity,
    check_three_phase_voltage_rise,
    verify_deliverables,
)


def test_task_spec_identity():
    assert TASK_SPEC["id"] == "solar-supplemental-review"
    assert TASK_SPEC["domain"] == "Electrical engineering"
    assert TASK_SPEC["grading"] == "rubric"
    assert TASK_SPEC["deliverables"] == [
        "/filesystem/",
        "/app/output/",
        "/app/tools/.apps_data/",
    ]
    assert len(TASK_SPEC["fatal_traps"]) >= 6
    assert any("1547" in item for item in TASK_SPEC["governing_standards"])
    assert any("690" in item for item in TASK_SPEC["governing_standards"])


def test_ampacity_nominal_pass():
    result = check_pv_source_circuit_ampacity(
        isc_a=10.0,
        n_parallel=2,
        conductor_base_ampacity_a=50.0,
        temp_correction=0.91,
        bundling_factor=1.0,
    )
    assert result.passed is True
    assert result.severity == "info"
    assert result.expected == pytest.approx(31.25)
    assert result.measured == pytest.approx(45.5)


def test_ampacity_fails_when_derated_below_code_minimum():
    result = check_pv_source_circuit_ampacity(
        isc_a=10.0,
        n_parallel=2,
        conductor_base_ampacity_a=40.0,
        temp_correction=0.91,
        bundling_factor=0.8,
    )
    assert result.passed is False
    assert result.severity == "blocking"
    assert result.measured == pytest.approx(29.12)
    assert result.expected == pytest.approx(31.25)


def test_ampacity_rejects_percent_style_correction_factor():
    result = check_pv_source_circuit_ampacity(
        isc_a=9.5,
        n_parallel=1,
        conductor_base_ampacity_a=30.0,
        temp_correction=91.0,
        bundling_factor=1.0,
    )
    assert result.passed is False
    assert result.severity == "blocking"
    assert "percent" in result.message


def test_voltage_rise_nominal_pass():
    result = check_three_phase_voltage_rise(
        voltage_ll_v=480.0,
        current_a=100.0,
        length_m=200.0,
        r_ohm_per_m=0.0002,
        x_ohm_per_m=0.0001,
        power_factor=1.0,
        limit_pct=3.0,
    )
    expected_pct = 100.0 * (3.0 ** 0.5) * 100.0 * 200.0 * 0.0002 / 480.0
    assert result.passed is True
    assert result.measured == pytest.approx(expected_pct, rel=1e-12)
    assert result.measured == pytest.approx(1.4433756729740643, rel=1e-9)
    assert result.expected == pytest.approx(3.0)


def test_voltage_rise_limit_and_ohm_per_metre_trap():
    high = check_three_phase_voltage_rise(
        voltage_ll_v=480.0,
        current_a=100.0,
        length_m=800.0,
        r_ohm_per_m=0.0002,
        x_ohm_per_m=0.0001,
        power_factor=1.0,
    )
    expected_pct = 100.0 * (3.0 ** 0.5) * 100.0 * 800.0 * 0.0002 / 480.0
    assert high.passed is False
    assert high.measured == pytest.approx(expected_pct, rel=1e-12)
    assert high.measured == pytest.approx(5.773502691896257, rel=1e-9)
    trap = check_three_phase_voltage_rise(
        voltage_ll_v=480.0,
        current_a=100.0,
        length_m=50.0,
        r_ohm_per_m=0.2,
        x_ohm_per_m=0.0001,
        power_factor=1.0,
    )
    assert trap.passed is False
    assert trap.severity == "blocking"
    assert "ohm/m" in trap.message


def test_cold_voc_pass_fail_and_percent_beta_trap():
    ok = check_cold_voc_vs_system_limit(
        voc_stc_v=45.0,
        n_series=20,
        t_min_c=-10.0,
        beta_voc_per_c=-0.003,
        v_limit_v=1000.0,
    )
    assert ok.passed is True
    assert ok.measured == pytest.approx(994.5)
    cold = check_cold_voc_vs_system_limit(
        voc_stc_v=45.0,
        n_series=20,
        t_min_c=-40.0,
        beta_voc_per_c=-0.003,
        v_limit_v=1000.0,
    )
    assert cold.passed is False
    assert cold.measured == pytest.approx(1075.5)
    assert cold.expected == pytest.approx(1000.0)
    trap = check_cold_voc_vs_system_limit(
        voc_stc_v=45.0,
        n_series=20,
        t_min_c=-10.0,
        beta_voc_per_c=-0.30,
        v_limit_v=1500.0,
    )
    assert trap.passed is False
    assert "percent" in trap.message


def test_transformer_loading_and_ieee1547_window():
    ok = check_interconnection_transformer_loading(400.0, 1.0, 500.0)
    assert ok.passed is True
    assert ok.measured == pytest.approx(0.8)
    overloaded = check_interconnection_transformer_loading(500.0, 0.95, 500.0)
    assert overloaded.passed is False
    assert overloaded.measured == pytest.approx(500.0 / 0.95 / 500.0)
    low_pf = check_interconnection_transformer_loading(100.0, 0.80, 500.0)
    assert low_pf.passed is False
    assert check_ieee1547_continuous_voltage(0.88).passed is True
    assert check_ieee1547_continuous_voltage(1.10).passed is True
    assert check_ieee1547_continuous_voltage(1.05).passed is True
    assert check_ieee1547_continuous_voltage(1.11).passed is False
    assert check_ieee1547_continuous_voltage(0.879).passed is False
    percent = check_ieee1547_continuous_voltage(100.0)
    assert percent.passed is False
    assert "per-unit" in percent.message


def _write_tree(root: Path, memo: str) -> None:
    filesystem = root / "filesystem"
    output = root / "app" / "output"
    apps_data = root / "app" / "tools" / ".apps_data"
    filesystem.mkdir(parents=True)
    output.mkdir(parents=True)
    apps_data.mkdir(parents=True)
    (filesystem / "supplemental_memo.md").write_text(memo, encoding="utf-8")
    (output / "review.json").write_text(
        '{"voltage_rise_pct": 1.44}\n', encoding="utf-8"
    )
    (apps_data / "trace.json").write_text(
        '{"ampacity_a": 45.5}\n', encoding="utf-8"
    )


def test_deliverables_pass(tmp_path: Path):
    memo = (
        "Supplemental interconnection review per IEEE 1547. "
        "Feeder voltage rise is 1.44 percent and conductor ampacity is 45.5 A.\n"
    )
    _write_tree(tmp_path, memo)
    final = (
        "Supplemental interconnection review complete with voltage and ampacity exhibits."
    )
    report = verify_deliverables(tmp_path, final_message=final)
    assert report["passed"] is True
    assert report["score_estimate"] == 1.0
    assert report["blocking_errors"] == []
    assert len(report["checks"]) == 5


def test_deliverables_fail_empty_directories_and_thin_message(tmp_path: Path):
    (tmp_path / "filesystem").mkdir()
    (tmp_path / "app" / "output").mkdir(parents=True)
    (tmp_path / "app" / "tools" / ".apps_data").mkdir(parents=True)
    report = verify_deliverables(tmp_path, final_message="too short")
    assert report["passed"] is False
    assert report["score_estimate"] == 0.0
    assert report["blocking_errors"]
    assert any("empty deliverable directory" in item for item in report["blocking_errors"])
    assert any("final_message" in item for item in report["blocking_errors"])
    absent = verify_deliverables(tmp_path / "missing_root", final_message="")
    assert absent["passed"] is False
    assert any("missing deliverable path" in item for item in absent["blocking_errors"])
