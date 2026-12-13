"""Deterministic tests for verifier_data_center_site_model.

Run from the directory that contains the verifier module (sys.path already set).
"""

from __future__ import annotations

import math
import zipfile

import pytest

from harness.domain_verifiers.verifier_data_center_site_model import (
    TASK_SPEC,
    check_feeder_voltage_drop,
    check_finish_floor_freeboard,
    check_immediate_settlement,
    check_square_footing_bearing,
    check_storm_conveyance,
    check_structural_fill,
    immediate_settlement_m,
    manning_circular_full_cfs,
    rational_peak_cfs,
    terzaghi_square_q_ult_kpa,
    validate_ifc_text,
    verify_deliverables,
    voltage_drop_volts,
)

_REL = "frontier__DCBim__p6_002/submission/model.ifc"

_VALID_IFC = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');
FILE_NAME('model.ifc','2026-12-03T00:00:00',(''),(''),'','','');
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCPROJECT('0J1$000000000000000001',$,'Data Center Campus',$,$,$,$,(#2),#3);
#2=IFCUNITASSIGNMENT((#4));
#3=IFCOWNERHISTORY($,$,$,.ADDED.,$,$,$,0);
#4=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);
#10=IFCSITE('0J1$000000000000000010',$,'DC Site',$,$,$,$,$,.ELEMENT.,(0.,0.,0.),$,$,0.,$);
#20=IFCBUILDING('0J1$000000000000000020',$,'Data Hall',$,$,$,$,$,.ELEMENT.,$,$,$);
#30=IFCBUILDINGSTOREY('0J1$000000000000000030',$,'Level 1',$,$,$,$,$,.ELEMENT.,0.);
ENDSEC;
END-ISO-10303-21;
"""


def _write_ifc(tmp_path, text: str):
    path = tmp_path / _REL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_task_spec_identity():
    assert TASK_SPEC["id"] == "data-center-site-model"
    assert TASK_SPEC["grading"] == "checks"
    assert TASK_SPEC["deliverables"] == [
        "/app/files/frontier__DCBim__p6_002/submission/model.ifc"
    ]
    assert len(TASK_SPEC["fatal_traps"]) >= 6
    assert len(TASK_SPEC["governing_standards"]) >= 6


def test_bearing_capacity_nominal_pass():
    # gamma=18 kN/m3, Df=1.5 m, B=2 m, phi=30, c=0, P=1000 kN, FS=3
    result = check_square_footing_bearing(1000.0, 2.0, 1.5, 18.0, 0.0, 30, 3.0)
    q_ult = 18.0 * 1.5 * 22.46 + 0.4 * 18.0 * 2.0 * 19.70
    q_allow = q_ult / 3.0
    q_app = 1000.0 / 4.0
    assert abs(terzaghi_square_q_ult_kpa(2.0, 1.5, 18.0, 0.0, 30) - q_ult) < 1e-9
    assert abs(q_ult - 890.10) < 1e-9
    assert abs(q_allow - 296.70) < 1e-9
    assert result.passed is True
    assert result.measured == pytest.approx(q_app)
    assert result.expected == pytest.approx(q_allow)
    assert q_app < q_allow


def test_bearing_overload_and_low_fs_and_bad_phi():
    overload = check_square_footing_bearing(1300.0, 2.0, 1.5, 18.0, 0.0, 30, 3.0)
    assert overload.passed is False
    assert overload.measured == pytest.approx(1300.0 / 4.0)
    assert overload.measured > overload.expected

    low_fs = check_square_footing_bearing(1000.0, 2.0, 1.5, 18.0, 0.0, 30, 2.0)
    assert low_fs.passed is False
    assert low_fs.measured == pytest.approx(2.0)
    assert low_fs.expected == pytest.approx(3.0)

    bad_phi = check_square_footing_bearing(1000.0, 2.0, 1.5, 18.0, 0.0, 32, 3.0)
    assert bad_phi.passed is False
    assert "table" in bad_phi.message.lower() or "interpolation" in bad_phi.message.lower()

    zero = check_square_footing_bearing(1000.0, 0.0, 1.5, 18.0, 0.0, 30, 3.0)
    assert zero.passed is False


def test_settlement_pass_limit_and_unit_trap():
    q_kpa = 250.0
    width = 2.0
    nu = 0.30
    es = 30000.0
    influence = 0.82
    computed_m = immediate_settlement_m(q_kpa, width, nu, es, influence)
    hand = 250.0 * 2.0 * (1.0 - 0.09) * 0.82 / 30000.0
    assert computed_m == pytest.approx(hand)
    assert computed_m == pytest.approx(0.012436666666666665, rel=1e-9)

    ok = check_immediate_settlement(
        q_kpa, width, nu, es, computed_m, "m", 25.0, influence,
    )
    assert ok.passed is True
    assert ok.measured == pytest.approx(computed_m * 1000.0)

    over = check_immediate_settlement(
        q_kpa, width, nu, es, computed_m, "m", 10.0, influence,
    )
    assert over.passed is False
    assert over.measured > over.expected

    trap = check_immediate_settlement(
        q_kpa, width, nu, es, computed_m * 1000.0, "m", 25.0, influence,
    )
    assert trap.passed is False
    assert "unit mismatch" in trap.message.lower()


def test_rational_runoff_units_and_pipe_capacity():
    peak = rational_peak_cfs(0.90, 5.0, 12.0, "acres")
    assert peak == pytest.approx(54.0)
    as_ft2 = rational_peak_cfs(0.90, 5.0, 12.0 * 43560.0, "ft2")
    assert as_ft2 == pytest.approx(peak)

    cap_48 = manning_circular_full_cfs(48.0, 0.013, 0.005)
    # Q = (1.486/0.013) * (pi*D^2/4) * R^(2/3) * sqrt(S), D=4 ft, R=1 ft
    hand = (1.486 / 0.013) * (math.pi * 4.0) * math.sqrt(0.005)
    assert cap_48 == pytest.approx(hand)
    assert 100.0 < cap_48 < 103.0

    conveyed = check_storm_conveyance(peak, cap_48)
    assert conveyed.passed is True

    cap_24 = manning_circular_full_cfs(24.0, 0.013, 0.005)
    undersized = check_storm_conveyance(peak, cap_24)
    assert undersized.passed is False
    assert cap_24 < peak

    mislabeled = rational_peak_cfs(0.90, 5.0, 12.0 * 43560.0, "acres")
    trap = check_storm_conveyance(mislabeled, cap_48)
    assert trap.passed is False
    assert mislabeled > 100000.0


def test_voltage_drop_pass_fail_and_formula_trap():
    drop = voltage_drop_volts(200.0, 200.0, 250000.0, 12.9, 3)
    hand = math.sqrt(3.0) * 12.9 * 200.0 * 200.0 / 250000.0
    assert drop == pytest.approx(hand)
    percent = drop / 480.0 * 100.0
    assert percent < 3.0

    ok = check_feeder_voltage_drop(200.0, 200.0, 250000.0, 480.0, 3, "3ph", 3.0)
    assert ok.passed is True
    assert ok.measured == pytest.approx(percent)

    long = check_feeder_voltage_drop(200.0, 2000.0, 100000.0, 480.0, 3, "3ph", 3.0)
    long_drop = math.sqrt(3.0) * 12.9 * 200.0 * 2000.0 / 100000.0
    long_pct = long_drop / 480.0 * 100.0
    assert long_pct > 3.0
    assert long.passed is False
    assert long.measured == pytest.approx(long_pct)

    trap = check_feeder_voltage_drop(200.0, 200.0, 250000.0, 480.0, 3, "1ph", 3.0)
    assert trap.passed is False
    assert trap.expected == "3ph"


def test_compaction_boundary_moisture_and_wet_density_trap():
    exact = check_structural_fill(19.0, 20.0, 14.0, 12.0)
    assert exact.measured == pytest.approx(95.0)
    assert exact.passed is True

    moisture_edge = check_structural_fill(19.2, 20.0, 14.0, 12.0)
    assert moisture_edge.passed is True

    wet_window = check_structural_fill(19.5, 20.0, 15.1, 12.0)
    assert wet_window.passed is False
    assert wet_window.measured == pytest.approx(97.5)

    short = check_structural_fill(18.9, 20.0, 12.0, 12.0)
    assert short.passed is False
    assert short.measured == pytest.approx(94.5)

    wet_kind = check_structural_fill(19.5, 20.0, 12.0, 12.0, density_kind="wet")
    assert wet_kind.passed is False
    assert wet_kind.measured == "wet"


def test_freeboard_pass_fail_and_metre_conversion():
    ok = check_finish_floor_freeboard(102.0, 100.0, "ft")
    assert ok.passed is True
    assert ok.measured == pytest.approx(2.0)

    short = check_finish_floor_freeboard(101.5, 100.0, "ft")
    assert short.passed is False
    assert short.measured == pytest.approx(1.5)

    # 0.6096 m = 2.0 ft exactly at the conversion constant used by the module
    metric = check_finish_floor_freeboard(100.6096, 100.0, "m")
    assert metric.passed is True
    assert metric.measured == pytest.approx(2.0, abs=1e-6)


def test_validate_ifc_text_and_header_only_failure():
    checks = {item.name: item for item in validate_ifc_text(_VALID_IFC)}
    assert checks["ifc_header"].passed
    assert checks["ifc_site"].passed
    assert checks["ifc_building"].passed
    assert checks["ifc_length_unit"].passed
    header_only = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nEND-ISO-10303-21;\n"
    )
    bad = {item.name: item for item in validate_ifc_text(header_only)}
    assert bad["ifc_header"].passed
    assert bad["ifc_project"].passed is False
    assert bad["ifc_site"].passed is False
    assert bad["ifc_numeric_payload"].passed is False


def test_verify_deliverables_pass(tmp_path):
    _write_ifc(tmp_path, _VALID_IFC)
    report = verify_deliverables(tmp_path, final_message="")
    assert report["passed"] is True
    assert report["blocking_errors"] == []
    assert report["score_estimate"] == pytest.approx(100.0)
    names = [item["name"] for item in report["checks"]]
    assert "deliverable_exists" in names
    assert "ifc_site" in names


def test_verify_deliverables_missing_ignores_final_message(tmp_path):
    report = verify_deliverables(tmp_path, final_message="model.ifc is valid and complete")
    assert report["passed"] is False
    assert report["score_estimate"] == pytest.approx(0.0)
    assert any("missing" in err for err in report["blocking_errors"])


def test_verify_deliverables_header_only_and_archives(tmp_path):
    header_only = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nEND-ISO-10303-21;\n"
    )
    _write_ifc(tmp_path, header_only)
    report = verify_deliverables(tmp_path)
    assert report["passed"] is False
    assert report["score_estimate"] < 100.0
    assert any(item["name"] == "ifc_site" and item["passed"] is False for item in report["checks"])

    empty_zip = tmp_path / "empty_case"
    target = empty_zip / _REL
    target.parent.mkdir(parents=True)
    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr("readme.txt", "no model")
    empty_report = verify_deliverables(empty_zip)
    assert empty_report["passed"] is False
    assert any("model.ifc" in err for err in empty_report["blocking_errors"])

    corrupt = tmp_path / "corrupt_case"
    bad_path = corrupt / _REL
    bad_path.parent.mkdir(parents=True)
    bad_path.write_bytes(b"PK\x03\x04 this is not a real zip")
    corrupt_report = verify_deliverables(corrupt)
    assert corrupt_report["passed"] is False
    assert any("corrupt" in err.lower() or "zip" in err.lower() for err in corrupt_report["blocking_errors"])


def test_verify_deliverables_zip_wrapped_ifc_passes(tmp_path):
    path = tmp_path / _REL
    path.parent.mkdir(parents=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("model.ifc", _VALID_IFC)
    report = verify_deliverables(tmp_path)
    assert report["passed"] is True
    assert report["score_estimate"] == pytest.approx(100.0)


def _ifc_with_body(data_body: str, header_extra: str = "FILE_SCHEMA(('IFC4'));") -> str:
    return (
        "ISO-10303-21;\n"
        "HEADER;\n"
        "FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n"
        "FILE_NAME('model.ifc','2026-12-10T00:00:00',(''),(''),'','','');\n"
        f"{header_extra}\n"
        "ENDSEC;\n"
        "DATA;\n"
        f"{data_body.strip()}\n"
        "ENDSEC;\n"
        "END-ISO-10303-21;\n"
    )


def test_nc_ifc_substring_and_entity_id_bypasses_fail(tmp_path):
    stub_root = tmp_path / "stub"
    _write_ifc(
        stub_root,
        _ifc_with_body(
            """
#1=IFCPROJECTLIBRARY('0J1$000000000000000001',$,'Library',$,$,$,$,$,$);
#4=IFCSIUNIT(*,.MASSUNIT.,$,.GRAM.);
#10=IFCSITE('0J1$000000000000000010',$,'LENGTHUNIT',$,$,$,$,$,.ELEMENT.,$,$,$,$,$);
#30=IFCBUILDINGSTOREY('0J1$000000000000000030',$,'Level',$,$,$,$,$,.ELEMENT.,$);
""",
            header_extra="FILE_DESCRIPTION(('IFC4'),'2;1');",
        ),
    )
    report = verify_deliverables(stub_root, final_message="ISO-10303-21 model is complete")
    assert report["passed"] is False
    assert 0.0 < report["score_estimate"] < 100.0
    by_name = {item["name"]: item for item in report["checks"]}
    assert by_name["ifc_schema"]["passed"] is False
    assert by_name["ifc_project"]["passed"] is False
    assert by_name["ifc_building"]["passed"] is False
    assert by_name["ifc_length_unit"]["passed"] is False
    assert by_name["ifc_numeric_payload"]["passed"] is False


def test_nc_declared_fs2_strip_shape_and_nonfinite_ifc_fail(tmp_path):
    bad_root = tmp_path / "bad_props"
    _write_ifc(
        bad_root,
        _ifc_with_body(
            """
#1=IFCPROJECT('0J1$000000000000000001',$,'DC',$,$,$,$,(#2),#3);
#2=IFCUNITASSIGNMENT((#4));
#3=IFCOWNERHISTORY($,$,$,.ADDED.,$,$,$,0);
#4=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);
#10=IFCSITE('0J1$000000000000000010',$,'DC Site',$,$,$,$,$,.ELEMENT.,(0.,0.,0.),$,$,0.,$);
#20=IFCBUILDING('0J1$000000000000000020',$,'Data Hall',$,$,$,$,$,.ELEMENT.,$,$,$);
#100=IFCPROPERTYSINGLEVALUE('FactorOfSafety',$,IFCREAL(2.0),$);
#101=IFCPROPERTYSINGLEVALUE('NgammaShapeFactor',$,IFCREAL(0.5),$);
"""
        ),
    )
    report = verify_deliverables(bad_root)
    assert report["passed"] is False
    assert 0.0 < report["score_estimate"] < 100.0
    failed = {item["name"] for item in report["checks"] if not item["passed"]}
    assert "permanent_foundation_fs" in failed
    assert "terzaghi_ngamma_shape" in failed

    inf_root = tmp_path / "inf_ifc"
    _write_ifc(
        inf_root,
        _ifc_with_body(
            """
#1=IFCPROJECT('0J1$000000000000000001',$,'DC',$,$,$,$,(#2),#3);
#2=IFCUNITASSIGNMENT((#4));
#3=IFCOWNERHISTORY($,$,$,.ADDED.,$,$,$,0);
#4=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);
#10=IFCSITE('0J1$000000000000000010',$,'DC Site',$,$,$,$,$,.ELEMENT.,(0.,0.,0.),$,$,0.,$);
#20=IFCBUILDING('0J1$000000000000000020',$,'Data Hall',$,$,$,$,$,.ELEMENT.,$,$,$);
#40=IFCCARTESIANPOINT((INF,0.,0.));
#100=IFCPROPERTYSINGLEVALUE('FactorOfSafety',$,IFCREAL(INF),$);
"""
        ),
    )
    inf_report = verify_deliverables(inf_root)
    assert inf_report["passed"] is False
    inf_failed = {item["name"] for item in inf_report["checks"] if not item["passed"]}
    assert "ifc_numeric_payload" in inf_failed
    assert "permanent_foundation_fs" in inf_failed


def test_boundary_bom_and_declared_fs3_shape04_pass(tmp_path):
    path = tmp_path / _REL
    path.parent.mkdir(parents=True, exist_ok=True)
    ifc_text = _ifc_with_body(
        """
#1=IFCPROJECT('0J1$000000000000000001',$,'DC',$,$,$,$,(#2),#3);
#2=IFCUNITASSIGNMENT((#4));
#3=IFCOWNERHISTORY($,$,$,.ADDED.,$,$,$,0);
#4=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);
#10=IFCSITE('0J1$000000000000000010',$,'DC Site',$,$,$,$,$,.ELEMENT.,(0.,0.,0.),$,$,0.,$);
#20=IFCBUILDING('0J1$000000000000000020',$,'Data Hall',$,$,$,$,$,.ELEMENT.,$,$,$);
#40=IFCCARTESIANPOINT((10.,20.,1.));
#100=IFCPROPERTYSINGLEVALUE('FactorOfSafety',$,IFCREAL(3.0),$);
#101=IFCPROPERTYSINGLEVALUE('NgammaShapeFactor',$,IFCREAL(0.4),$);
"""
    )
    path.write_bytes(b"\xef\xbb\xbf\n" + ifc_text.encode("utf-8"))
    report = verify_deliverables(tmp_path, final_message="")
    assert report["passed"] is True
    assert report["score_estimate"] == pytest.approx(100.0)
    by_name = {item["name"]: item for item in report["checks"]}
    assert by_name["permanent_foundation_fs"]["measured"] == pytest.approx(3.0)
    assert by_name["terzaghi_ngamma_shape"]["measured"] == pytest.approx(0.4)


def test_nc_helper_finite_domain_and_floor_guards():
    assert check_square_footing_bearing(1000.0, 2.0, 1.5, 18.0, 0.0, 30, 2.0, min_fs=2.0).passed is False
    assert check_square_footing_bearing(1000.0, 2.0, 1.5, 18.0, 0.0, 30.9, 3.0).passed is False
    assert check_square_footing_bearing(1000.0, 2.0, 1.5, 18.0, 0.0, True, 3.0).passed is False
    assert check_square_footing_bearing(1000.0, math.inf, 1.5, 18.0, 0.0, 30, 3.0).passed is False
    assert check_square_footing_bearing(1000.0, 2.0, 1.5, 18.0, 0.0, 30, 3.0, ngamma_coefficient=0.5).passed is False
    q_ult = terzaghi_square_q_ult_kpa(2.0, 1.5, 18.0, 0.0, 30)
    assert check_square_footing_bearing(1000.0, 2.0, 1.5, 18.0, 0.0, 30, 3.0, reported_q_ult_kpa=q_ult * 1.1).passed is False
    assert check_square_footing_bearing(q_ult / 3.0 * 4.0, 2.0, 1.5, 18.0, 0.0, 30, 3.0, reported_q_ult_kpa=q_ult, ngamma_coefficient=0.4).passed is True

    assert check_immediate_settlement(250.0, 2.0, 0.3, math.inf, 0.0, "mm", 25.0).passed is False
    assert check_immediate_settlement(250.0, 2.0, 2.0, 30000.0, 0.0, "mm", 25.0).passed is False
    assert check_immediate_settlement(-10.0, 2.0, 0.3, 30000.0, 0.0, "mm", 25.0).passed is False
    assert check_storm_conveyance(10.0, math.inf).passed is False
    over_vd = check_feeder_voltage_drop(200.0, 2000.0, 100000.0, 480.0, 3, "3ph", 3.0)
    assert over_vd.passed is False
    assert over_vd.severity == "critical"
    assert check_feeder_voltage_drop(200.0, 200.0, 250000.0, 480.0, 2, "3ph", 3.0).passed is False
    assert check_feeder_voltage_drop(200.0, 200.0, 250000.0, 480.0, 3, "3ph", 3.0, k_copper=0.0).passed is False
    assert check_structural_fill(math.inf, 20.0, 12.0, 12.0).passed is False
    assert check_structural_fill(18.0, 20.0, 12.0, 12.0, min_compaction_percent=85.0).passed is False
    assert check_finish_floor_freeboard(math.inf, 100.0, "ft").passed is False
