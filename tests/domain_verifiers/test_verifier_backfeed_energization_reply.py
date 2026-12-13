"""Deterministic tests for the community-solar backfeed energization verifier."""

from __future__ import annotations

import json
import math
import zipfile
from datetime import date
from pathlib import Path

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


def _claim(**overrides):
    base = {
        "export_kw": 1800.0,
        "export_kvar": 0.0,
        "pf": 1.0,
        "power_unit": "kW",
        "voltage_v": 12470.0,
        "voltage_basis": "LL",
        "system_ll_v": 12470.0,
        "r_ohm": 0.35,
        "x_ohm": 0.55,
        "nameplate_kva": 2000.0,
        "base_ampacity_a": 120.0,
        "ambient_c": 30.0,
        "current_carrying_conductors": 3,
        "pre_energization_pu": 1.0,
        "energization": "2026-06-03",
        "relay_test": "2026-06-01",
        "substantial_completion": "2026-05-20",
        "pto_application": "2026-05-01",
    }
    base.update(overrides)
    return base


def _backfeed_tree(root: Path, claim: dict) -> None:
    fs = root / "filesystem"
    (root / "app" / "output").mkdir(parents=True, exist_ok=True)
    (root / "app" / "tools" / ".apps_data").mkdir(parents=True, exist_ok=True)
    fs.mkdir(parents=True, exist_ok=True)
    (fs / "reply.txt").write_text(json.dumps(claim), encoding="utf-8")
    (root / "app" / "output" / "calc.json").write_text("{}\n", encoding="utf-8")
    (root / "app" / "tools" / ".apps_data" / "manifest.json").write_text("{}\n", encoding="utf-8")


def test_backfeed_stub_prose_and_weekend_are_not_g1(tmp_path):
    """Stub prose with empty calc.json, substring 'kw', or weekend date must fail."""
    _backfeed_tree(tmp_path / "stub", _claim())
    (tmp_path / "stub" / "filesystem" / "reply.txt").write_text(
        "Backfeed energization date: 2026-06-03\nExport: 2000 kW.\n",
        encoding="utf-8",
    )
    assert verify_deliverables(tmp_path / "stub", final_message="Energization date: 2026-06-03")["passed"] is False

    _write_pass_tree(tmp_path / "awkward")
    (tmp_path / "awkward" / "filesystem" / "reply.txt").write_text(
        "Energization date: 2026-06-03\nAn awkward note without export units.\n",
        encoding="utf-8",
    )
    assert verify_deliverables(tmp_path / "awkward", final_message="Energization date: 2026-06-03")["passed"] is False

    _write_pass_tree(tmp_path / "weekend")
    (tmp_path / "weekend" / "filesystem" / "reply.txt").write_text(
        "Energization date: 2026-06-06\nExport: 2000 kW.\n",
        encoding="utf-8",
    )
    assert verify_deliverables(tmp_path / "weekend", final_message="Energization date: 2026-06-06")["passed"] is False


def test_backfeed_pf_and_same_day_are_not_g1(tmp_path):
    """kW treated as kVA, and backfeed on the relay-test day, are fatal."""
    ignored_pf = check_transformer_reverse_loading(1800.0, 0.85, 2000.0)
    assert ignored_pf.passed is False
    assert ignored_pf.measured == pytest.approx(100.0 * (1800.0 / 0.85) / 2000.0)
    same_day = check_energization_schedule(
        date(2026, 6, 1), date(2026, 6, 1), date(2026, 5, 20), date(2026, 5, 1)
    )
    assert same_day.passed is False
    _backfeed_tree(tmp_path, _claim(pf=0.85, energization="2026-06-01"))
    report = verify_deliverables(tmp_path, final_message="Energization date: 2026-06-01")
    assert report["passed"] is False
    assert 0.0 < report["score_estimate"] < 1.0


def test_backfeed_v_ln_basis_ansi_band_and_claimed_rise_traps(tmp_path):
    """V_LN mislabeled as LL, pre_energization_pu over 1.05, and V_LN-inflated rise fail."""
    v_ln = 12470.0 / math.sqrt(3.0)
    _backfeed_tree(tmp_path / "vln", _claim(voltage_v=v_ln, voltage_basis="LL"))
    assert verify_deliverables(tmp_path / "vln", final_message="Energization date: 2026-06-03")["passed"] is False

    _backfeed_tree(tmp_path / "c84", _claim(pre_energization_pu=1.04, r_ohm=1.5))
    c84_report = verify_deliverables(tmp_path / "c84", final_message="Energization date: 2026-06-03")
    assert c84_report["passed"] is False
    assert any(c["name"] == "ansi_c84_band" and not c["passed"] for c in c84_report["checks"])

    bad_rise = 100.0 * (1800.0 * 1000.0 * 0.35 / v_ln) / v_ln
    _backfeed_tree(tmp_path / "rise_trap", _claim(claimed_rise_pct=bad_rise))
    rise_report = verify_deliverables(tmp_path / "rise_trap", final_message="Energization date: 2026-06-03")
    assert rise_report["passed"] is False
    assert any(c["name"] == "claimed_rise_agreement" and not c["passed"] for c in rise_report["checks"])


def test_backfeed_exact_loading_and_relay_hold_pass(tmp_path):
    """100% reverse kVA and the two-calendar-day weekday hold are the pass boundary."""
    loading = check_transformer_reverse_loading(2000.0, 1.0, 2000.0)
    assert loading.passed is True
    assert loading.measured == pytest.approx(100.0)
    hold = check_energization_schedule(
        date(2026, 6, 3), date(2026, 6, 1), date(2026, 6, 3), date(2026, 6, 3)
    )
    assert hold.passed is True
    assert hold.measured == pytest.approx(2.0)
    _backfeed_tree(tmp_path, _claim(export_kw=2000.0, nameplate_kva=2000.0))
    report = verify_deliverables(
        tmp_path,
        final_message="Backfeed energization date: 2026-06-03.",
    )
    assert report["passed"] is True
    assert report["blocking_errors"] == []


def test_backfeed_zip_date_mismatch_and_civil_date(tmp_path):
    """Message date and claim energization date must match inside a zip; civil dates normalize."""
    archive = tmp_path / "reply.zip"
    claim = _claim()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("filesystem/reply.txt", json.dumps(claim))
        zf.writestr("app/output/calc.json", "{}")
        zf.writestr("app/tools/.apps_data/manifest.json", "{}")
    mismatch = verify_deliverables(archive, final_message="Energization date: 2026-06-04")
    assert mismatch["passed"] is False
    assert any("date" in item.lower() for item in mismatch["blocking_errors"])

    civil = verify_deliverables(archive, final_message="Backfeed energization authorized for 3 June 2026.")
    assert civil["passed"] is True
    assert civil["blocking_errors"] == []


def test_backfeed_nonfinite_and_nonpositive_guards(tmp_path):
    """Pure functions and JSON artifacts reject NaN, Inf, bools, and non-positive export_kw."""
    with pytest.raises(ValueError):
        line_current_a(0.0, 12470.0, 1.0)
    with pytest.raises(ValueError):
        line_current_a(float("nan"), 12470.0, 1.0)
    with pytest.raises(ValueError):
        voltage_rise_percent(-100.0, 12470.0, 0.35, 0.55)
    with pytest.raises(ValueError):
        nec_90c_ambient_factor(float("-inf"))
    with pytest.raises(ValueError):
        nec_ccc_factor(True)

    assert check_transformer_reverse_loading(0.0, 1.0, 2000.0).passed is False
    assert check_transformer_reverse_loading(-500.0, 1.0, 2000.0).passed is False
    assert check_transformer_reverse_loading(float("inf"), 1.0, 2000.0).passed is False
    assert check_ansi_c84_upper_band(float("nan")).passed is False
    assert check_power_unit_magnitude(float("nan"), "kW").passed is False
    assert check_phase_voltage_basis(float("inf"), "LL", 12470.0).passed is False

    _write_pass_tree(tmp_path / "nan_json")
    (tmp_path / "nan_json" / "app" / "output" / "calc.json").write_text(
        '{"export_kw": NaN, "rise_limit_pct": 5}\n',
        encoding="utf-8",
    )
    nan_report = verify_deliverables(tmp_path / "nan_json", final_message="Energization date: 2026-06-03")
    assert nan_report["passed"] is False

    _write_pass_tree(tmp_path / "bad_date")
    (tmp_path / "bad_date" / "filesystem" / "reply.txt").write_text(
        "Backfeed energization date: 2026-02-30\nExport: 2000 kW.\n",
        encoding="utf-8",
    )
    bad_date = verify_deliverables(tmp_path / "bad_date", final_message="Energization date: 2026-02-30")
    assert bad_date["passed"] is False
