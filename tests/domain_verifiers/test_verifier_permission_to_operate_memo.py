"""Deterministic tests for the office PV permission-to-operate verifier."""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import pytest

from harness.domain_verifiers.verifier_permission_to_operate_memo import (
    ANSI_240_RANGE_A_MAX_V,
    ANSI_240_RANGE_A_MIN_V,
    K_COPPER_OHM_CMIL_PER_FT,
    TASK_SPEC,
    _read_text,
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


_PTO_OK_MEMO = """
Permission to operate the office photovoltaic system.
Interconnection complies with IEEE 1547-2018 and UL 1741 SB anti-islanding.
Rapid shutdown is provided under NEC 690.12.
Equipment grounding is provided under NEC 690.43.
The single-line diagram is filed with this memo.
v_oc_stc_v: 40
n_series: 10
beta_voc_per_c: -0.003
t_min_c: -15
inverter_max_dc_v: 448
i_sc_a: 8
n_parallel: 1
base_ampacity_a: 12.5
temp_correction: 1
conduit_adjustment: 0.8
bus_rating_a: 200
main_ocpd_a: 200
inverter_continuous_ac_a: 32
current_a: 10
length_ft: 100
circular_mils: 6450
voltage_v: 200
length_unit: feet
measured_v: 240
"""


def _write_pto_tree(root: Path, memo: str) -> None:
    (root / "filesystem").mkdir(parents=True)
    (root / "app" / "output").mkdir(parents=True)
    (root / "app" / "tools" / ".apps_data").mkdir(parents=True)
    (root / "filesystem" / "single_line.txt").write_text("single-line 240 V\n", encoding="utf-8")
    (root / "app" / "output" / "pto_memo.md").write_text(memo, encoding="utf-8")


def test_pto_stc_beta_and_nonfinite_guards():
    assert check_string_voc_cold(40.0, 10, -0.003, 25.0, 600.0).passed is False
    assert check_string_voc_cold(40.0, 10, 0.003, -15.0, 600.0).passed is False
    assert check_string_voc_cold(40.0, 10, -0.00003, -15.0, 600.0).passed is False
    assert check_string_voc_cold(40.0, 10, -0.3, -15.0, 600.0).passed is False
    assert check_string_voc_cold(40.0, 10, math.nan, -15.0, 600.0).passed is False

    assert check_pv_source_circuit_ampacity(8.0, 1, math.inf, 1.0, 1.0).passed is False
    assert check_pv_source_circuit_ampacity(8.0, 1, 15.0, math.nan, 1.0).passed is False
    assert check_pv_source_circuit_ampacity(8.0, 1, 8.0, 1.0, 1.0).passed is False

    assert check_busbar_120_percent(math.inf, 200.0, 32.0).passed is False
    assert check_busbar_120_percent(200.0, 200.0, 0.0).passed is False
    assert check_busbar_120_percent(200.0, math.nan, 32.0).passed is False

    assert check_service_voltage_range_a(math.inf).passed is False
    assert check_service_voltage_range_a(math.nan).passed is False

    assert check_ac_voltage_drop_copper(10.0, 100.0, 6450.0, 200.0, length_unit="feet").passed is True
    assert check_ac_voltage_drop_copper(10.0, 100.0, 6450.0, 200.0, length_unit="FT").passed is True
    assert check_ac_voltage_drop_copper(math.inf, 100.0, 6450.0, 200.0).passed is False


def test_pto_negated_statements_range_a_and_one_way_fail(tmp_path: Path):
    _write_pto_tree(
        tmp_path / "neg_msg",
        "Permission to operate.\nIEEE 1547.\nThe single-line is attached.\nMeasured service voltage is 240 V.\n",
    )
    denied = verify_deliverables(tmp_path / "neg_msg", final_message="Permission denied for this draft package.")
    assert denied["passed"] is False

    _write_pto_tree(
        tmp_path / "neg_memo",
        "This is not a permission to operate.\nIEEE 1547.\nSingle-line attached.\nService is 240 V.\n",
    )
    assert verify_deliverables(tmp_path / "neg_memo", final_message="Permission to operate granted.")["passed"] is False

    _write_pto_tree(
        tmp_path / "bad_v",
        "Permission to operate.\nIEEE 1547.\nSingle-line attached.\nMeasured service voltage is 208 V.\n",
    )
    bad_v = verify_deliverables(tmp_path / "bad_v", final_message="Permission to operate granted.")
    assert bad_v["passed"] is False
    assert any(c["name"] == "service_voltage_range_a" and not c["passed"] for c in bad_v["checks"])

    _write_pto_tree(
        tmp_path / "oneway",
        _PTO_OK_MEMO + "\nVoltage drop computed using one-way length only.\n",
    )
    oneway = verify_deliverables(tmp_path / "oneway", final_message="Permission to operate granted.")
    assert oneway["passed"] is False
    assert any(c["name"] == "voltage_drop_round_trip" and not c["passed"] for c in oneway["checks"])


def test_pto_nonfinite_json_partial_keys_and_unreadable_fail(tmp_path: Path):
    with pytest.raises(OSError):
        _read_text(tmp_path / "does_not_exist.md")

    _write_pto_tree(tmp_path / "nan_json", _PTO_OK_MEMO)
    (tmp_path / "nan_json" / "app" / "output" / "pto_claims.json").write_text(
        '{"measured_v": NaN}',
        encoding="utf-8",
    )
    assert verify_deliverables(tmp_path / "nan_json", final_message="Permission to operate granted.")["passed"] is False

    _write_pto_tree(
        tmp_path / "partial",
        "Permission to operate.\nIEEE 1547.\nSingle-line attached.\nMeasured service voltage is 240 V.\nv_oc_stc_v: 40\n",
    )
    partial = verify_deliverables(tmp_path / "partial", final_message="Permission to operate granted.")
    assert partial["passed"] is False
    assert 0.0 < partial["score_estimate"] < 100.0

    _write_pto_tree(tmp_path / "nullbytes", _PTO_OK_MEMO)
    (tmp_path / "nullbytes" / "app" / "output" / "bad.txt").write_bytes(b"Permission to operate\x00")
    assert verify_deliverables(tmp_path / "nullbytes", final_message="Permission to operate granted.")["passed"] is False


def test_pto_code_basis_memo_and_json_claims_pass(tmp_path: Path):
    _write_pto_tree(tmp_path / "ok_memo", _PTO_OK_MEMO)
    report = verify_deliverables(tmp_path / "ok_memo", final_message="Permission to operate the office PV system.")
    assert report["passed"] is True
    assert report["blocking_errors"] == []

    _write_pto_tree(
        tmp_path / "ok_json",
        "Permission to operate.\nIEEE 1547.\nSingle-line attached.\nService voltage is 240 V.\n",
    )
    claims = {
        "v_oc_stc_v": 40.0,
        "n_series": 10,
        "beta_voc_per_c": -0.003,
        "t_min_c": -15.0,
        "inverter_max_dc_v": 448.0,
        "i_sc_a": 8.0,
        "n_parallel": 1,
        "base_ampacity_a": 12.5,
        "temp_correction": 1.0,
        "conduit_adjustment": 0.8,
        "bus_rating_a": 200.0,
        "main_ocpd_a": 200.0,
        "inverter_continuous_ac_a": 32.0,
        "current_a": 10.0,
        "length_ft": 100.0,
        "circular_mils": 6450.0,
        "voltage_v": 200.0,
        "length_unit": "feet",
        "measured_v": 240.0,
    }
    claims_path = tmp_path / "ok_json" / "app" / "output" / "pto_claims.json"
    claims_path.write_text(json.dumps(claims), encoding="utf-8")
    assert verify_deliverables(tmp_path / "ok_json", final_message="Permission to operate granted.")["passed"] is True

    claims["length_unit"] = "m"
    claims_path.write_text(json.dumps(claims), encoding="utf-8")
    assert verify_deliverables(tmp_path / "ok_json", final_message="Permission to operate granted.")["passed"] is False


def test_pto_range_a_and_ampacity_equality_pass():
    at_inverter = check_string_voc_cold(40.0, 10, -0.003, -15.0, 448.0)
    assert at_inverter.measured == pytest.approx(448.0)
    assert at_inverter.passed is True
    amp = check_pv_source_circuit_ampacity(8.0, 1, 12.5, 1.0, 0.8)
    assert amp.measured == pytest.approx(10.0)
    assert amp.passed is True
    bus = check_busbar_120_percent(200.0, 200.0, 32.0)
    assert bus.measured == pytest.approx(240.0)
    assert bus.passed is True
