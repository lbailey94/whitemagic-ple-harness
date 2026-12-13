"""Deterministic tests for the solar supplemental interconnection verifier."""

from pathlib import Path
import json
import math
import zipfile

import pytest

from harness.domain_verifiers.verifier_solar_supplemental_review import (
    NEC_690_8_CONTINUOUS_FACTOR,
    NEC_690_8_ISC_FACTOR,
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


_FINAL_G1 = "Supplemental interconnection review recorded the PCC voltage and feeder ampacity."


def _tree_g1(root: Path, memo: str, calcs: dict | None, trace: dict | None = None) -> None:
    (root / "filesystem").mkdir(parents=True)
    (root / "app" / "output").mkdir(parents=True)
    (root / "app" / "tools" / ".apps_data").mkdir(parents=True)
    (root / "filesystem" / "supplemental_memo.md").write_text(memo, encoding="utf-8")
    if calcs is not None:
        (root / "app" / "output" / "supplemental_calcs.json").write_text(
            json.dumps(calcs), encoding="utf-8"
        )
    else:
        (root / "app" / "output" / "review.json").write_text('{"note": "stub"}\n', encoding="utf-8")
    (root / "app" / "tools" / ".apps_data" / "trace.json").write_text(
        json.dumps(trace or {"note": "trace"}), encoding="utf-8"
    )


def _boundary_calcs() -> dict:
    isc_a, n_parallel = 10.0, 2
    required = n_parallel * isc_a * NEC_690_8_ISC_FACTOR * NEC_690_8_CONTINUOUS_FACTOR
    voltage_ll_v, current_a, length_m, power_factor = 480.0, 100.0, 200.0, 0.85
    r_ohm_per_m, x_ohm_per_m = 0.00012, 0.00004
    sin_phi = math.sin(math.acos(power_factor))
    rise = (
        100.0
        * math.sqrt(3.0)
        * current_a
        * length_m
        * (r_ohm_per_m * power_factor + x_ohm_per_m * sin_phi)
        / voltage_ll_v
    )
    voc_stc_v, n_series, t_min_c, beta = 45.0, 20, -10.0, -0.003
    voc_cold = n_series * voc_stc_v * (1.0 + beta * (t_min_c - 25.0))
    inverter_ac_kw, transformer_kva = 500.0, 500.0 / 0.85
    return {
        "isc_a": isc_a,
        "n_parallel": n_parallel,
        "conductor_base_ampacity_a": required / 1.15,
        "temp_correction": 1.15,
        "bundling_factor": 1.0,
        "reported_required_ampacity_a": required,
        "voltage_ll_v": voltage_ll_v,
        "current_a": current_a,
        "length_m": length_m,
        "r_ohm_per_m": r_ohm_per_m,
        "x_ohm_per_m": x_ohm_per_m,
        "power_factor": power_factor,
        "reported_voltage_rise_pct": rise,
        "voltage_rise_model": "three_phase",
        "reactive_mode": "lagging",
        "rise_limit_pct": 3.0,
        "voc_stc_v": voc_stc_v,
        "n_series": n_series,
        "t_min_c": t_min_c,
        "beta_voc_per_c": beta,
        "v_limit_v": voc_cold,
        "reported_voc_cold_v": voc_cold,
        "inverter_ac_kw": inverter_ac_kw,
        "transformer_kva": transformer_kva,
        "reported_transformer_loading": 1.0,
        "pcc_voltage_pu": 1.10,
    }


def test_nonfinite_and_trap_inputs_rejected_across_helpers():
    assert check_pv_source_circuit_ampacity(10.0, 2, float("inf"), 0.9, 1.0).passed is False
    assert check_pv_source_circuit_ampacity(10.0, True, 50.0, 0.9, 1.0).passed is False  # type: ignore[arg-type]
    assert check_three_phase_voltage_rise(float("inf"), 100.0, 200.0, 0.0002, 0.0001, 1.0).passed is False
    assert check_three_phase_voltage_rise(480.0, 100.0, 200.0, 0.0, 0.0, 1.0).passed is False
    assert check_three_phase_voltage_rise(480.0, 100.0, 200.0, 0.0002, 0.0001, 0.9, reactive_mode="other").passed is False
    assert check_cold_voc_vs_system_limit(45.0, 20, -10.0, -0.003, float("inf")).passed is False
    assert check_cold_voc_vs_system_limit(45.0, 20, 25.0, -0.003, 1500.0).passed is False
    assert check_cold_voc_vs_system_limit(45.0, 20, -10.0, -1e-9, 1500.0).passed is False
    assert check_interconnection_transformer_loading(400.0, 1.0, float("inf")).passed is False
    assert check_ieee1547_continuous_voltage(float("inf")).passed is False
    assert check_ieee1547_continuous_voltage(float("nan")).passed is False


def test_cold_ambient_leading_pf_and_reactive_study_pass():
    cold_amp = check_pv_source_circuit_ampacity(10.0, 2, 31.25 / 1.15, 1.15, 1.0)
    assert cold_amp.passed is True
    leading = check_three_phase_voltage_rise(
        480.0, 100.0, 350.0, 0.0001, 0.0004, 0.90, limit_pct=3.0, reactive_mode="leading"
    )
    assert leading.passed is True
    lagging = check_three_phase_voltage_rise(
        480.0, 100.0, 350.0, 0.0001, 0.0004, 0.90, limit_pct=3.0, reactive_mode="lagging"
    )
    assert lagging.passed is False
    study_ok = check_interconnection_transformer_loading(100.0, 0.80, 500.0, reactive_study=True)
    assert study_ok.passed is True
    boundary_pf = check_interconnection_transformer_loading(425.0, 0.85, 500.0, reactive_study=False)
    assert boundary_pf.passed is True


def test_ieee1547_digits_alone_and_nonfinite_json_fail(tmp_path: Path):
    memo_no_exhibit = (
        "Supplemental interconnection review per IEEE Std 1547. "
        "Voltage and ampacity are discussed without exhibits.\n"
    )
    _tree_g1(tmp_path / "no_exhibit", memo_no_exhibit, None)
    rep_no_num = verify_deliverables(tmp_path / "no_exhibit", final_message=_FINAL_G1)
    assert rep_no_num["passed"] is False
    assert any("numeric engineering exhibit" in item for item in rep_no_num["blocking_errors"])

    memo_std = (
        "Supplemental interconnection review per IEEE Std 1547. "
        "Feeder voltage rise is 1.44 percent and ampacity is 45.5 A.\n"
    )
    _tree_g1(tmp_path / "std_ok", memo_std, _boundary_calcs())
    rep_pcc_msg = verify_deliverables(
        tmp_path / "std_ok",
        final_message="Supplemental point of common coupling review met voltage and ampacity screens.",
    )
    assert rep_pcc_msg["passed"] is True

    rep_nan_msg = verify_deliverables(
        tmp_path / "std_ok",
        final_message="Supplemental interconnection review voltage=nan ampacity=45 A.",
    )
    assert rep_nan_msg["passed"] is False

    _tree_g1(tmp_path / "bad_json", memo_std, None)
    (tmp_path / "bad_json" / "app" / "output" / "review.json").write_text(
        '{"voltage_rise_pct": NaN}\n', encoding="utf-8"
    )
    rep_bad_json = verify_deliverables(tmp_path / "bad_json", final_message=_FINAL_G1)
    assert rep_bad_json["passed"] is False


def test_oversize_zip_text_member_rejected(tmp_path: Path):
    root = tmp_path / "oversize_zip"
    (root / "filesystem").mkdir(parents=True)
    (root / "app" / "output").mkdir(parents=True)
    (root / "app" / "tools" / ".apps_data").mkdir(parents=True)
    (root / "filesystem" / "memo.md").write_text(
        "Interconnection review per IEEE 1547 voltage 480 V ampacity 45 A.\n", encoding="utf-8"
    )
    (root / "app" / "tools" / ".apps_data" / "trace.json").write_text('{"ok": 1}\n', encoding="utf-8")
    with zipfile.ZipFile(root / "app" / "output" / "bundle.zip", "w") as zf:
        zf.writestr("big.txt", "a" * 2_000_005)
        zf.writestr("small.md", "IEEE 1547 interconnection voltage 480 V ampacity 45 A.\n")
    report = verify_deliverables(root, final_message=_FINAL_G1)
    assert report["passed"] is False
    assert any("oversize" in item for item in report["blocking_errors"])


def test_single_125_percent_beta_and_infinite_transformer_fail_g1(tmp_path: Path):
    calcs = _boundary_calcs()
    calcs["reported_required_ampacity_a"] = 1.25 * calcs["n_parallel"] * calcs["isc_a"]
    calcs["beta_voc_per_c"] = -0.30
    calcs["t_min_c"] = 25.0
    calcs["transformer_kva"] = float("inf")
    calcs["reported_transformer_loading"] = 0.0
    calcs["voltage_rise_model"] = "single_phase"
    calcs["pcc_voltage_pu"] = 105.0
    _tree_g1(tmp_path, "Interconnection note citing IEEE 1547 voltage and ampacity 12.\n", calcs)
    report = verify_deliverables(tmp_path, final_message=_FINAL_G1)
    assert report["passed"] is False
    names = {item["name"] for item in report["checks"] if not item["passed"]}
    assert any("json_finite" in n for n in names) or "calc_register" in names

    calcs2 = _boundary_calcs()
    calcs2["reported_required_ampacity_a"] = 1.25 * calcs2["n_parallel"] * calcs2["isc_a"]
    calcs2["beta_voc_per_c"] = -0.30
    calcs2["t_min_c"] = 25.0
    calcs2["reported_transformer_loading"] = calcs2["inverter_ac_kw"] / calcs2["transformer_kva"]
    calcs2["voltage_rise_model"] = "single_phase"
    calcs2["pcc_voltage_pu"] = 105.0
    _tree_g1(tmp_path / "finite_traps", "Interconnection note citing IEEE 1547 voltage and ampacity 12.\n", calcs2)
    report2 = verify_deliverables(tmp_path / "finite_traps", final_message=_FINAL_G1)
    assert report2["passed"] is False
    names2 = {item["name"] for item in report2["checks"] if not item["passed"]}
    assert "ampacity_single_factor" in names2
    assert "cold_voc_vs_system_limit" in names2
    assert "voltage_rise_model" in names2
    assert "transformer_kw_kva" in names2
    assert "ieee1547_continuous_voltage" in names2
    assert 0.0 < report2["score_estimate"] < 1.0


def test_code_boundary_package_and_cross_file_parity_g1(tmp_path: Path):
    calcs = _boundary_calcs()
    calcs["pcc_voltage_pu"] = 0.88
    memo = (
        "Supplemental interconnection review per IEEE Std 1547. "
        f"Voltage rise is {calcs['reported_voltage_rise_pct']:.4f} percent and "
        f"ampacity requirement is {calcs['reported_required_ampacity_a']:.2f} A.\n"
    )
    _tree_g1(
        tmp_path,
        memo,
        calcs,
        trace={
            "pcc_voltage_pu": calcs["pcc_voltage_pu"],
            "reported_voltage_rise_pct": calcs["reported_voltage_rise_pct"],
            "reported_voc_cold_v": calcs["reported_voc_cold_v"],
        },
    )
    report = verify_deliverables(tmp_path, final_message=_FINAL_G1)
    assert report["blocking_errors"] == []
    assert report["passed"] is True
    assert report["score_estimate"] == 1.0

    (tmp_path / "app" / "tools" / ".apps_data" / "trace.json").write_text(
        json.dumps({"pcc_voltage_pu": 1.0}), encoding="utf-8"
    )
    drifted = verify_deliverables(tmp_path, final_message=_FINAL_G1)
    assert drifted["passed"] is False
    assert any("pcc_voltage_pu" in item for item in drifted["blocking_errors"])
