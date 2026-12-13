"""Deterministic tests for the data-hall MEP routing verifier."""

import math

import pytest

from harness.domain_verifiers.verifier_data_hall_mep_routing import (
    TASK_SPEC,
    check_cable_tray_fill,
    check_chw_pipe_velocity,
    check_datahall_cooling_airflow,
    check_service_clearance,
    check_voltage_drop_3ph,
    verify_deliverables,
)


def test_task_spec_contract():
    assert TASK_SPEC["id"] == "data-hall-mep-routing"
    assert TASK_SPEC["title"].startswith("Clash-free")
    assert TASK_SPEC["domain"] == "Mechanical engineering"
    assert TASK_SPEC["grading"] == "checks"
    assert TASK_SPEC["deliverables"][0].endswith(
        "dc_model__hall_seed000_d000__mep_routing/output/solution.py"
    )
    assert len(TASK_SPEC["governing_standards"]) >= 6
    assert len(TASK_SPEC["fatal_traps"]) >= 6


def test_clearance_nominal_six_inch_gap_passes():
    result = check_service_clearance(0.0, 2.0, 2.5, 4.0, 0.5)
    assert result.passed is True
    assert result.severity == "info"
    assert result.measured["gap"] == pytest.approx(0.5)
    assert result.expected["min_clearance"] == pytest.approx(0.5)


def test_clearance_overlap_is_fatal():
    result = check_service_clearance(0.0, 2.0, 1.5, 3.0, 0.5)
    assert result.passed is False
    assert result.severity == "fatal"
    assert result.measured["gap"] == pytest.approx(-0.5)


def test_clearance_inverted_envelope_fails():
    result = check_service_clearance(2.0, 0.0, 3.0, 4.0, 0.5)
    assert result.passed is False
    assert result.severity == "fatal"


def test_nec_tray_fill_column1_boundary():
    at_limit = check_cable_tray_fill(24.0, 28.0)
    assert at_limit.passed is True
    assert at_limit.measured["allowable_in2"] == pytest.approx(28.0)
    assert at_limit.measured["fill_ratio"] == pytest.approx(1.0)
    over = check_cable_tray_fill(24.0, 28.01)
    assert over.passed is False
    assert over.severity == "major"
    assert over.measured["fill_ratio"] > 1.0
    bogus = check_cable_tray_fill(0.0, 1.0)
    assert bogus.passed is False
    assert bogus.severity == "fatal"


def test_voltage_drop_nominal_under_three_percent():
    result = check_voltage_drop_3ph(480.0, 200.0, 100.0, 500_000, 3.0)
    expected_pct = (
        100.0 * math.sqrt(3.0) * 12.9 * 200.0 * 100.0 / 500_000.0 / 480.0
    )
    assert result.passed is True
    assert result.measured["drop_pct"] == pytest.approx(expected_pct)
    assert result.measured["drop_pct"] < 1.0


def test_voltage_drop_exceeds_three_percent_note():
    result = check_voltage_drop_3ph(480.0, 400.0, 500.0, 250_000, 3.0)
    assert result.passed is False
    assert result.measured["drop_pct"] > 3.0
    assert result.measured["drop_v"] == pytest.approx(
        math.sqrt(3.0) * 12.9 * 400.0 * 500.0 / 250_000.0
    )


def test_voltage_drop_unit_and_phase_traps():
    metric = check_voltage_drop_3ph(
        480.0, 100.0, 30.0, 500_000, length_unit="m", area_unit="mm2"
    )
    assert metric.passed is False
    assert metric.severity == "fatal"
    assert "Unit trap" in metric.message
    single_phase = check_voltage_drop_3ph(480.0, 100.0, 50.0, 500_000, phases=1)
    assert single_phase.passed is False
    assert single_phase.severity == "fatal"
    assert "Phase-count" in single_phase.message


def test_cooling_airflow_matches_standard_air_identity():
    q = (500.0 * 3412.0) / (1.08 * 25.0)
    balanced = check_datahall_cooling_airflow(500.0, 25.0, q)
    assert balanced.passed is True
    assert balanced.measured["q_required_cfm"] == pytest.approx(q)
    short = check_datahall_cooling_airflow(500.0, 25.0, q - 1.0)
    assert short.passed is False
    zero_dt = check_datahall_cooling_airflow(500.0, 0.0, 100_000.0)
    assert zero_dt.passed is False
    assert zero_dt.severity == "fatal"


def test_chw_velocity_inside_and_outside_band():
    ok = check_chw_pipe_velocity(200.0, 6.0)
    assert ok.passed is True
    assert ok.measured["velocity_fps"] == pytest.approx(0.4085 * 200.0 / 36.0)
    fast = check_chw_pipe_velocity(500.0, 3.0)
    assert fast.passed is False
    assert fast.measured["velocity_fps"] == pytest.approx(0.4085 * 500.0 / 9.0)
    assert fast.measured["velocity_fps"] > 8.0
    bad_band = check_chw_pipe_velocity(100.0, 4.0, v_min_fps=8.0, v_max_fps=2.0)
    assert bad_band.passed is False
    assert bad_band.severity == "fatal"


def test_deliverable_package_passes(tmp_path):
    out_dir = tmp_path / "dc_model__hall_seed000_d000__mep_routing" / "output"
    out_dir.mkdir(parents=True)
    (out_dir / "solution.py").write_text(
        "def route():\n    return {'clashes': 0, 'segments': 14}\n",
        encoding="utf-8",
    )
    report = verify_deliverables(tmp_path, final_message="")
    assert report["passed"] is True
    assert report["score_estimate"] == 1.0
    assert report["blocking_errors"] == []
    assert report["checks"][0]["name"] == "deliverable_structure"


def test_deliverable_missing_empty_plaintext_and_zip(tmp_path):
    missing = verify_deliverables(tmp_path)
    assert missing["passed"] is False
    assert missing["score_estimate"] == 0.0
    assert any("Missing deliverable" in item for item in missing["blocking_errors"])

    out_dir = tmp_path / "dc_model__hall_seed000_d000__mep_routing" / "output"
    out_dir.mkdir(parents=True)
    target = out_dir / "solution.py"

    target.write_text("   \n", encoding="utf-8")
    empty = verify_deliverables(tmp_path)
    assert empty["passed"] is False
    assert any("empty" in item.lower() for item in empty["blocking_errors"])

    target.write_text("print('no function')\n", encoding="utf-8")
    unstructured = verify_deliverables(tmp_path)
    assert unstructured["passed"] is False
    assert unstructured["checks"][0]["measured"]["has_def"] == 0.0

    target.write_bytes(b"PK\x03\x04 not a python module")
    zipped = verify_deliverables(tmp_path)
    assert zipped["passed"] is False
    assert any("ZIP" in item for item in zipped["blocking_errors"])


def test_nonfinite_and_zero_length_inputs_fail():
    assert check_service_clearance(0.0, 1.0, math.inf, math.inf, 0.5).passed is False
    assert check_service_clearance(math.nan, 1.0, 2.0, 3.0, 0.5).passed is False
    assert check_cable_tray_fill(math.inf, 10.0).passed is False
    assert check_cable_tray_fill(24.0, math.nan).passed is False
    assert check_voltage_drop_3ph(480.0, 200.0, 100.0, math.inf, 3.0).passed is False
    assert check_voltage_drop_3ph(math.inf, 200.0, 100.0, 500_000, 3.0).passed is False
    assert check_voltage_drop_3ph(480.0, 200.0, 0.0, 500_000, 3.0).passed is False
    assert check_datahall_cooling_airflow(math.inf, 20.0, math.inf).passed is False
    assert check_datahall_cooling_airflow(100.0, 20.0, math.inf).passed is False
    assert check_chw_pipe_velocity(200.0, 4.0, v_min_fps=2.0, v_max_fps=math.inf).passed is False


def test_deliverable_syntax_error_and_invalid_utf8_fail(tmp_path):
    out_dir = tmp_path / "dc_model__hall_seed000_d000__mep_routing" / "output"
    out_dir.mkdir(parents=True)
    target = out_dir / "solution.py"

    target.write_text("def route(:\n    return 1\n", encoding="utf-8")
    syntax_bad = verify_deliverables(tmp_path)
    assert syntax_bad["passed"] is False
    assert syntax_bad["score_estimate"] < 1.0
    assert any("syntax" in msg.lower() for msg in syntax_bad["blocking_errors"])

    target.write_bytes(b"def route(): return 1\n\xff\xfe")
    utf8_bad = verify_deliverables(tmp_path)
    assert utf8_bad["passed"] is False
    assert any("utf-8" in msg.lower() for msg in utf8_bad["blocking_errors"])


def test_ifc_zero_length_and_unreached_crah_negative_controls(tmp_path):
    out_dir = tmp_path / "dc_model__hall_seed000_d000__mep_routing" / "output"
    out_dir.mkdir(parents=True)
    (out_dir / "solution.py").write_text(
        "def route():\n    return {'segments': 2}\n", encoding="utf-8"
    )
    (out_dir / "hall.ifc").write_text(
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#10=IFCCARTESIANPOINT((0.,0.,0.));\n"
        "#11=IFCAXIS2PLACEMENT3D(#10,$,$);\n"
        "#12=IFCLOCALPLACEMENT($,#11);\n"
        "#13=IFCEXTRUDEDAREASOLID(#11,$,$,0.);\n"
        "#14=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#13));\n"
        "#15=IFCPRODUCTDEFINITIONSHAPE($,$,(#14));\n"
        "#16=IFCPIPESEGMENT('s',$,'EmptySeg',$,$,#12,#15,$);\n"
        "#20=IFCFLOWTERMINAL('t',$,'CRAH-03',$,$,#12,$,$);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n",
        encoding="utf-8",
    )
    report = verify_deliverables(tmp_path)
    assert report["passed"] is False
    joined = "\n".join(report["blocking_errors"])
    assert "routed_mm=0.000" in joined
    assert "CRAH-03" in joined
    assert "coordinate" not in joined.lower()
