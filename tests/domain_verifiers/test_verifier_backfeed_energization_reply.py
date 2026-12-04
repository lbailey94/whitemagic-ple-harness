"""Deterministic tests for the community-solar backfeed energization verifier."""

from __future__ import annotations

import math
import zipfile
from datetime import date

import pytest

from harness.domain_verifiers.verifier_backfeed_energization_reply import (
    TASK_SPEC,
    check_ansi_c84_upper_band,
    check_backfeed_ampacity,
    check_energization_schedule,
    check_feeder_voltage_rise,
    check_phase_voltage_basis,
    check_power_unit_magnitude,
    check_transformer_reverse_loading,
    line_current_a,
    nec_90c_ambient_factor,
    nec_ccc_factor,
    verify_deliverables,
    voltage_rise_percent,
)


def test_task_spec_covers_standards_and_traps():
    assert TASK_SPEC["id"] == "backfeed-energization-reply"
    assert TASK_SPEC["grading"] == "rubric"
    assert len(TASK_SPEC["governing_standards"]) >= 4
    assert len(TASK_SPEC["fatal_traps"]) >= 6
    assert "/filesystem/" in TASK_SPEC["deliverables"]


def test_voltage_rise_nominal_passes():
    rise = voltage_rise_percent(2000.0, 12470.0, 0.8, 1.2, 0.0)
    assert rise == pytest.approx(100.0 * (2_000_000.0 * 0.8) / (12470.0 ** 2))
    result = check_feeder_voltage_rise(2000.0, 12470.0, 0.8, 1.2, 0.0, limit_pct=5.0)
    assert result.passed is True
    assert result.measured == pytest.approx(rise)
    assert result.measured < 5.0


def test_voltage_rise_and_ansi_band_fail_over_limit():
    result = check_feeder_voltage_rise(2000.0, 12470.0, 8.0, 1.2, 0.0, limit_pct=5.0)
    assert result.passed is False
    assert result.severity == "fatal"
    assert result.measured == pytest.approx(100.0 * (2_000_000.0 * 8.0) / (12470.0 ** 2))
    band = check_ansi_c84_upper_band(result.measured, nominal_pu=1.0)
    assert band.passed is False
    assert band.measured == pytest.approx(1.0 + result.measured / 100.0)
    assert band.measured > 1.05


def test_ampacity_nominal_pass_and_code_limit_fail():
    passing = check_backfeed_ampacity(100.0, 12470.0, 1.0, 200.0, 40.0, 3)
    expected_i = line_current_a(100.0, 12470.0, 1.0)
    assert nec_90c_ambient_factor(40.0) == 0.91
    assert nec_ccc_factor(3) == 1.0
    assert passing.passed is True
    assert passing.measured == pytest.approx(expected_i)
    assert passing.expected == pytest.approx(182.0)

    failing = check_backfeed_ampacity(500.0, 480.0, 1.0, 200.0, 40.0, 6)
    assert nec_ccc_factor(6) == 0.80
    assert failing.expected == pytest.approx(200.0 * 0.91 * 0.80)
    assert failing.measured == pytest.approx(500_000.0 / (math.sqrt(3.0) * 480.0))
    assert failing.passed is False


def test_ampacity_exact_boundary_passes():
    derated = 100.0 * nec_90c_ambient_factor(30.0) * nec_ccc_factor(3)
    assert derated == pytest.approx(100.0)
    export_kw = derated * math.sqrt(3.0) * 480.0 / 1000.0
    result = check_backfeed_ampacity(export_kw, 480.0, 1.0, 100.0, 30.0, 3)
    assert result.passed is True
    assert result.measured == pytest.approx(result.expected)


def test_transformer_pf_trap_and_unity_pass():
    ignored_pf_would_be = 100.0 * 1800.0 / 2000.0
    assert ignored_pf_would_be == pytest.approx(90.0)
    corrected = check_transformer_reverse_loading(1800.0, 0.85, 2000.0, limit_pct=100.0)
    assert corrected.measured == pytest.approx(100.0 * (1800.0 / 0.85) / 2000.0)
    assert corrected.measured > 100.0
    assert corrected.passed is False
    unity = check_transformer_reverse_loading(1800.0, 1.0, 2000.0, limit_pct=100.0)
    assert unity.measured == pytest.approx(90.0)
    assert unity.passed is True


def test_unit_mismatch_and_phase_basis_traps():
    watts_as_kw = check_power_unit_magnitude(2_000_000.0, "kW")
    assert watts_as_kw.passed is False
    assert watts_as_kw.measured == pytest.approx(2_000_000.0)
    kw_as_watts = check_power_unit_magnitude(2000.0, "W")
    assert kw_as_watts.passed is False
    plausible = check_power_unit_magnitude(2000.0, "kW")
    assert plausible.passed is True
    assert plausible.measured == pytest.approx(2000.0)

    system_ll = 12470.0
    v_ln = system_ll / math.sqrt(3.0)
    mislabeled = check_phase_voltage_basis(v_ln, "LL", system_ll)
    assert mislabeled.passed is False
    correct = check_phase_voltage_basis(system_ll, "LL", system_ll)
    assert correct.passed is True
    neutral = check_phase_voltage_basis(v_ln, "LN", system_ll)
    assert neutral.passed is True


def test_energization_window_nominal_weekend_and_early():
    relay = date(2026, 6, 1)
    completion = date(2026, 5, 20)
    pto = date(2026, 5, 1)
    good = check_energization_schedule(date(2026, 6, 3), relay, completion, pto)
    assert date(2026, 6, 3).weekday() == 2
    assert good.passed is True
    assert good.measured == pytest.approx(2.0)
    weekend = check_energization_schedule(date(2026, 6, 6), relay, completion, pto)
    assert date(2026, 6, 6).weekday() == 5
    assert weekend.passed is False
    same_day = check_energization_schedule(date(2026, 6, 1), relay, completion, pto)
    assert same_day.passed is False
    assert same_day.measured == pytest.approx(0.0)


def _write_pass_tree(root):
    fs = root / "filesystem"
    out = root / "app" / "output"
    data = root / "app" / "tools" / ".apps_data"
    fs.mkdir(parents=True)
    out.mkdir(parents=True)
    data.mkdir(parents=True)
    (fs / "reply.txt").write_text(
        "Backfeed energization date: 2026-06-03\nExport: 2000 kW at unity power factor.\n",
        encoding="utf-8",
    )
    (out / "calc.json").write_text('{"export_kw": 2000, "rise_limit_pct": 5}\n', encoding="utf-8")
    (data / "manifest.json").write_text('{"package": "backfeed"}\n', encoding="utf-8")


def test_deliverables_directory_pass(tmp_path):
    _write_pass_tree(tmp_path)
    report = verify_deliverables(
        tmp_path,
        final_message="Backfeed energization date: 2026-06-03 for 2000 kW community solar.",
    )
    assert report["passed"] is True
    assert report["blocking_errors"] == []
    assert report["score_estimate"] == pytest.approx(1.0)


def test_deliverables_missing_empty_message_and_bad_archives(tmp_path):
    empty = verify_deliverables(tmp_path, final_message="")
    assert empty["passed"] is False
    assert any("final_message" in msg for msg in empty["blocking_errors"])

    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "filesystem").mkdir()
    (partial / "filesystem" / "reply.txt").write_text("date 2026-06-03 but no power unit\n", encoding="utf-8")
    missing = verify_deliverables(partial, final_message="Energization date: 2026-06-03")
    assert missing["passed"] is False
    assert missing["score_estimate"] < 1.0

    blank = tmp_path / "blanktree"
    _write_pass_tree(blank)
    (blank / "filesystem" / "reply.txt").write_text("", encoding="utf-8")
    blank_report = verify_deliverables(blank, final_message="Energization date: 2026-06-03")
    assert blank_report["passed"] is False

    empty_zip = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty_zip, "w"):
        pass
    empty_zip_report = verify_deliverables(empty_zip, final_message="Energization date: 2026-06-03")
    assert empty_zip_report["passed"] is False

    corrupt = tmp_path / "corrupt.zip"
    corrupt.write_bytes(b"this is not a zip")
    corrupt_report = verify_deliverables(corrupt, final_message="Energization date: 2026-06-03")
    assert corrupt_report["passed"] is False
    assert any("zip" in msg.lower() or "valid" in msg.lower() for msg in corrupt_report["blocking_errors"])
