"""Deterministic tests for the data-hall MEP routing verifier."""

import math

import pytest

from harness.domain_verifiers.verifier_data_hall_mep_routing import (
    TASK_SPEC,
    check_cable_tray_fill,
    check_chw_pipe_velocity,
    check_datahall_cooling_airflow,
    check_ifc_mep_z_clearances,
    check_routed_ifc_text,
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


class _MiniIfc4Builder:
    """Minimal stdlib IFC4 STEP emitter matching ifcopenshell SweptSolid layout."""

    def __init__(self, parent_offset=(0.0, 0.0, 0.0)):
        self._id = 10
        self.lines = [
            "ISO-10303-21;",
            "HEADER;",
            "FILE_SCHEMA(('IFC4'));",
            "ENDSEC;",
            "DATA;",
        ]
        self._unit = self._add("IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.)")
        pt0 = self._add(
            f"IFCCARTESIANPOINT(({parent_offset[0]},{parent_offset[1]},{parent_offset[2]}))"
        )
        ax0 = self._add(f"IFCAXIS2PLACEMENT3D({pt0},$,$)")
        self.storey_place = self._add(f"IFCLOCALPLACEMENT($,{ax0})")

    def _add(self, stmt: str) -> str:
        eid = f"#{self._id}"
        self._id += 1
        self.lines.append(f"{eid}={stmt};")
        return eid

    def add_rect_segment(
        self,
        ifc_class: str,
        name: str,
        cx: float,
        cy: float,
        z_bot: float,
        w_x: float,
        d_y: float,
        h_z: float,
        yaw_deg: float = 0.0,
        object_type: str = "$",
        predefined_type: str = "$",
    ) -> None:
        rad = math.radians(yaw_deg)
        pt2 = self._add("IFCCARTESIANPOINT((0.,0.))")
        dir2 = self._add("IFCDIRECTION((1.,0.))")
        pos2 = self._add(f"IFCAXIS2PLACEMENT2D({pt2},{dir2})")
        prof = self._add(
            f"IFCRECTANGLEPROFILEDEF(.AREA.,$,{pos2},{w_x},{d_y})"
        )
        pt3 = self._add("IFCCARTESIANPOINT((0.,0.,0.))")
        dz = self._add("IFCDIRECTION((0.,0.,1.))")
        dx = self._add("IFCDIRECTION((1.,0.,0.))")
        pos3 = self._add(f"IFCAXIS2PLACEMENT3D({pt3},{dz},{dx})")
        solid = self._add(
            f"IFCEXTRUDEDAREASOLID({prof},{pos3},{dz},{h_z})"
        )
        rep = self._add(f"IFCSHAPEREPRESENTATION($,'Body','SweptSolid',({solid}))")
        shape = self._add(f"IFCPRODUCTDEFINITIONSHAPE($,$,({rep}))")
        loc_pt = self._add(f"IFCCARTESIANPOINT(({cx},{cy},{z_bot}))")
        ref_dir = self._add(
            f"IFCDIRECTION(({math.cos(rad):.6f},{math.sin(rad):.6f},0.))"
        )
        loc_ax = self._add(f"IFCAXIS2PLACEMENT3D({loc_pt},{dz},{ref_dir})")
        lp = self._add(f"IFCLOCALPLACEMENT({self.storey_place},{loc_ax})")
        self._add(
            f"{ifc_class}('g',$,'{name}',$,{object_type},{lp},{shape},$,{predefined_type})"
        )

    def add_cyl_element(
        self,
        ifc_class: str,
        name: str,
        px: float,
        py: float,
        pz: float,
        radius: float,
        length: float,
        axis: str,
    ) -> None:
        pt2 = self._add("IFCCARTESIANPOINT((0.,0.))")
        dir2 = self._add("IFCDIRECTION((1.,0.))")
        pos2 = self._add(f"IFCAXIS2PLACEMENT2D({pt2},{dir2})")
        prof = self._add(f"IFCCIRCLEPROFILEDEF(.AREA.,$,{pos2},{radius})")
        if axis == "X":
            z_dir, x_dir = "(1.,0.,0.)", "(0.,0.,-1.)"
        elif axis == "Y":
            z_dir, x_dir = "(0.,1.,0.)", "(1.,0.,0.)"
        else:
            z_dir, x_dir = "(0.,0.,1.)", "(1.,0.,0.)"
        pt3 = self._add("IFCCARTESIANPOINT((0.,0.,0.))")
        dz = self._add(f"IFCDIRECTION({z_dir})")
        dx = self._add(f"IFCDIRECTION({x_dir})")
        pos3 = self._add(f"IFCAXIS2PLACEMENT3D({pt3},{dz},{dx})")
        ext_dir = self._add("IFCDIRECTION((0.,0.,1.))")
        solid = self._add(
            f"IFCEXTRUDEDAREASOLID({prof},{pos3},{ext_dir},{length})"
        )
        rep = self._add(f"IFCSHAPEREPRESENTATION($,'Body','SweptSolid',({solid}))")
        shape = self._add(f"IFCPRODUCTDEFINITIONSHAPE($,$,({rep}))")
        loc_pt = self._add(f"IFCCARTESIANPOINT(({px},{py},{pz}))")
        loc_ax = self._add(f"IFCAXIS2PLACEMENT3D({loc_pt},$,$)")
        lp = self._add(f"IFCLOCALPLACEMENT({self.storey_place},{loc_ax})")
        self._add(
            f"{ifc_class}('g',$,'{name}',$,$,{lp},{shape},$,$)"
        )

    def build(self) -> str:
        return "\n".join(self.lines + ["ENDSEC;", "END-ISO-10303-21;"])


def test_task_spec_fatal_traps_cover_v211_mep_rules():
    traps = "\n".join(TASK_SPEC["fatal_traps"]).lower()
    assert "2 mm" in traps or "2mm" in traps
    assert "2600" in traps and "clear_height" in traps
    assert "300" in traps and "tray_stack_headroom" in traps


def test_ifc_3d_clean_mep_layout_passes_all_checks(tmp_path):
    ifc = _MiniIfc4Builder()
    # Trimmed tee joint for CT-1 at Z=[2610, 2737] (gap = 0 mm, trimmed back by half-width 341.5 mm)
    ifc.add_rect_segment(
        "IFCCABLECARRIERSEGMENT", "CT-ENTRY", 329.25, 10260.0, 2610.0, 658.5, 683.0, 127.0
    )
    ifc.add_rect_segment(
        "IFCCABLECARRIERSEGMENT", "CT-TRUNK-W-N", 1000.0, 12960.0, 2610.0, 683.0, 5400.0, 127.0
    )
    # Busway BW-1 (IfcCableSegment) separated horizontally from CT-1, Z=[2610, 2757]
    ifc.add_rect_segment(
        "IFCCABLESEGMENT", "BW-TRUNK-E-1", 18500.0, 6845.0, 2610.0, 128.0, 5390.0, 147.0
    )
    # Overhead CHW pipe stacked >= 300 mm above CT-1: CT top=2737 -> CHW bottom=3040 (gap=303 mm), r=84.15 -> Z_cl=3124.15
    ifc.add_cyl_element(
        "IFCPIPESEGMENT", "CHW-AISLE-CD", 1341.5, 10260.0, 3124.15, 84.15, 5000.0, "X"
    )
    # Under-floor CHW pipe (z_max <= 0) is legal and exempt from 2600mm clear_height
    ifc.add_cyl_element(
        "IFCPIPESEGMENT", "CHW-UNDERFLOOR", 1000.0, 4500.0, -500.0, 84.15, 4000.0, "Y"
    )
    # Ceiling sprinkler >= 2600 mm
    ifc.add_cyl_element(
        "IFCFIRESUPPRESSIONTERMINAL", "SPR-C-01", 1500.0, 1500.0, 3574.6, 25.0, 25.4, "Z"
    )

    text = ifc.build()
    results = check_ifc_mep_z_clearances(text)
    assert len(results) == 3
    assert all(r.passed for r in results), [r.message for r in results]
    clear_res = next(r for r in results if r.name == "ifc_clear_height_check")
    assert clear_res.measured["underfloor_exempt_count"] == 1

    out_dir = tmp_path / "dc_model__hall_seed000_d000__mep_routing" / "output"
    out_dir.mkdir(parents=True)
    (out_dir / "solution.py").write_text(
        "def route():\n    return {'segments': 5}\n", encoding="utf-8"
    )
    (out_dir / "model.ifc").write_text(text, encoding="utf-8")
    report = verify_deliverables(tmp_path)
    assert report["passed"] is True
    assert report["blocking_errors"] == []


def test_ifc_3d_same_service_tee_overlap_fails(tmp_path):
    ifc = _MiniIfc4Builder()
    # Untrimmed X-pipe [0, 1000] at Y=9900 colliding with Y-pipe [9900, 15300] at X=1000 (84.15 mm overlap)
    ifc.add_cyl_element(
        "IFCPIPESEGMENT", "CHW-ENTRY", 0.0, 9900.0, 3000.0, 84.15, 1000.0, "X"
    )
    ifc.add_cyl_element(
        "IFCPIPESEGMENT", "CHW-TRUNK-N", 1000.0, 9900.0, 3000.0, 84.15, 5400.0, "Y"
    )
    # Untrimmed busway tee overlap (IfcCableSegment)
    ifc.add_rect_segment(
        "IFCCABLESEGMENT", "BW-AISLE-AB", 9375.0, 4150.0, 2610.0, 18250.0, 128.0, 147.0
    )
    ifc.add_rect_segment(
        "IFCCABLESEGMENT", "BW-TRUNK-E-1", 18500.0, 6845.0, 2610.0, 128.0, 5390.0, 147.0
    )

    results = check_ifc_mep_z_clearances(ifc.build())
    clash_res = next(r for r in results if r.name == "ifc_hard_clash_check")
    assert clash_res.passed is False
    assert clash_res.measured["clash_count"] == 2
    assert "CHW-ENTRY" in clash_res.message and "CHW-TRUNK-N" in clash_res.message
    assert "BW-AISLE-AB" in clash_res.message and "BW-TRUNK-E-1" in clash_res.message

    out_dir = tmp_path / "dc_model__hall_seed000_d000__mep_routing" / "output"
    out_dir.mkdir(parents=True)
    (out_dir / "solution.py").write_text(
        "def route():\n    return {'segments': 4}\n", encoding="utf-8"
    )
    (out_dir / "model.ifc").write_text(ifc.build(), encoding="utf-8")
    report = verify_deliverables(tmp_path)
    assert report["passed"] is False
    assert any("CHW-ENTRY" in err for err in report["blocking_errors"])


def test_ifc_3d_clear_height_violations_and_underfloor_exempt():
    ifc = _MiniIfc4Builder()
    # Overhead sprinkler at 1890 mm (< 2600 mm)
    ifc.add_cyl_element(
        "IFCFIRESUPPRESSIONTERMINAL", "SPR-A-01", 2300.0, 7200.0, 1890.0, 25.0, 110.0, "Z"
    )
    # Overhead cable tray too low (z_min = 2400 < 2600 mm)
    ifc.add_rect_segment(
        "IFCCABLECARRIERSEGMENT", "CT-LOW", 5000.0, 4860.0, 2400.0, 2000.0, 683.0, 127.0
    )
    # Legal under-floor pipe (z_max = -415.85 <= 0)
    ifc.add_cyl_element(
        "IFCPIPESEGMENT", "CHW-UF", 1000.0, 1000.0, -500.0, 84.15, 2000.0, "X"
    )

    results = check_ifc_mep_z_clearances(ifc.build())
    clear_res = next(r for r in results if r.name == "ifc_clear_height_check")
    assert clear_res.passed is False
    assert clear_res.measured["violation_count"] == 2
    assert clear_res.measured["underfloor_exempt_count"] == 1
    assert "SPR-A-01" in clear_res.message
    assert "1890.0" in clear_res.message
    assert "CT-LOW" in clear_res.message
    assert "CHW-UF" not in clear_res.message


def test_ifc_3d_tray_stack_headroom_violation_and_pass_cases():
    # Violation: CT-1 top 2737mm / BW-1 top 2757mm below CHW-1 bottom 2915.85mm (178.85mm & 158.85mm < 300mm)
    ifc_bad = _MiniIfc4Builder()
    ifc_bad.add_rect_segment(
        "IFCCABLECARRIERSEGMENT", "CT-AISLE-EF", 9300.0, 15660.0, 2610.0, 16600.0, 683.0, 127.0
    )
    ifc_bad.add_cyl_element(
        "IFCPIPESEGMENT", "CHW-AISLE-EF", 1000.0, 15300.0, 3000.0, 84.15, 16800.0, "X"
    )
    ifc_bad.add_rect_segment(
        "IFCCABLESEGMENT", "BW-AISLE-AB", 9375.0, 4150.0, 2610.0, 18250.0, 128.0, 147.0
    )
    ifc_bad.add_cyl_element(
        "IFCPIPESEGMENT", "CHW-TRUNK-PERIM", 1000.0, 600.0, 3000.0, 84.15, 3900.0, "Y"
    )
    res_bad = check_ifc_mep_z_clearances(ifc_bad.build())
    stack_bad = next(r for r in res_bad if r.name == "ifc_tray_stack_headroom_check")
    assert stack_bad.passed is False
    assert stack_bad.measured["violation_count"] == 2
    assert "CT-AISLE-EF" in stack_bad.message and "178.8" in stack_bad.message or "178.9" in stack_bad.message
    assert "BW-AISLE-AB" in stack_bad.message and "158.8" in stack_bad.message or "158.9" in stack_bad.message

    # Pass: non-overlapping XY footprints OR >= 300 mm vertical gap
    ifc_ok = _MiniIfc4Builder()
    ifc_ok.add_rect_segment(
        "IFCCABLECARRIERSEGMENT", "CT-AISLE-EF", 9300.0, 15660.0, 2610.0, 16600.0, 683.0, 127.0
    )
    # Non-overlapping XY (Y=4500) at 179mm gap -> PASS
    ifc_ok.add_cyl_element(
        "IFCPIPESEGMENT", "CHW-AISLE-AB", 1000.0, 4500.0, 3000.0, 84.15, 16800.0, "X"
    )
    # Overlapping XY at Y=15350 with >= 300mm gap (2737 + 300 = 3037 bottom -> Z_cl = 3121.15) -> PASS
    ifc_ok.add_cyl_element(
        "IFCPIPESEGMENT", "CHW-AISLE-EF", 1000.0, 15350.0, 3121.15, 84.15, 16800.0, "X"
    )
    res_ok = check_ifc_mep_z_clearances(ifc_ok.build())
    stack_ok = next(r for r in res_ok if r.name == "ifc_tray_stack_headroom_check")
    assert stack_ok.passed is True


def test_ifc_3d_chained_local_placement_and_metre_units():
    # Verify IFCSIUNIT(...,$,.METRE.) scaling and parent IFCLOCALPLACEMENT offset + yaw
    ifc = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#1=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);\n"
        "#10=IFCCARTESIANPOINT((1.0,2.0,0.0));\n"
        "#11=IFCAXIS2PLACEMENT3D(#10,$,$);\n"
        "#12=IFCLOCALPLACEMENT($,#11);\n"
        "#13=IFCCARTESIANPOINT((0.0,0.0,2.61));\n"
        "#14=IFCDIRECTION((0.,0.,1.));\n"
        "#15=IFCDIRECTION((0.,1.,0.));\n"  # 90 deg yaw: local X (2m) -> world Y, local Y (0.5m) -> world -X
        "#16=IFCAXIS2PLACEMENT3D(#13,#14,#15);\n"
        "#17=IFCLOCALPLACEMENT(#12,#16);\n"
        "#20=IFCCARTESIANPOINT((0.,0.));\n"
        "#21=IFCAXIS2PLACEMENT2D(#20,$);\n"
        "#22=IFCRECTANGLEPROFILEDEF(.AREA.,$,#21,2.0,0.5);\n"
        "#23=IFCCARTESIANPOINT((0.,0.,0.));\n"
        "#24=IFCAXIS2PLACEMENT3D(#23,$,$);\n"
        "#25=IFCEXTRUDEDAREASOLID(#22,#24,#14,0.127);\n"
        "#26=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#25));\n"
        "#27=IFCPRODUCTDEFINITIONSHAPE($,$,(#26));\n"
        "#28=IFCCABLECARRIERSEGMENT('g',$,'CT-ROT',$,$,#17,#27,$,$);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    results = check_ifc_mep_z_clearances(ifc)
    assert all(r.passed for r in results)
    clear_res = next(r for r in results if r.name == "ifc_clear_height_check")
    assert clear_res.measured["checked_count"] == 1


def test_ifc_3d_gate25_proxy_containment_vs_covering_protecting_panel(tmp_path):
    # Gate 2.5 failure: IfcBuildingElementProxy containment roof does NOT grant protecting_panel exemption
    ifc_proxy = _MiniIfc4Builder()
    ifc_proxy.add_rect_segment(
        "IFCBUILDINGELEMENTPROXY",
        "CAC-BC-Roof-W",
        5900.0,
        7200.0,
        2000.0,
        8200.0,
        1400.0,
        55.5,
        object_type="'ContainmentRoof'",
        predefined_type=".USERDEFINED.",
    )
    ifc_proxy.add_cyl_element(
        "IFCFIRESUPPRESSIONTERMINAL", "SPK-BC-1", 2292.0, 7200.0, 1890.0, 25.0, 25.0, "Z"
    )
    ifc_proxy.add_cyl_element(
        "IFCFIRESUPPRESSIONTERMINAL", "SPK-DE-1", 2292.0, 12600.0, 1890.0, 25.0, 25.0, "Z"
    )
    res_proxy = check_ifc_mep_z_clearances(ifc_proxy.build())
    clear_proxy = next(r for r in res_proxy if r.name == "ifc_clear_height_check")
    assert clear_proxy.passed is False
    assert clear_proxy.measured["violation_count"] == 2
    assert clear_proxy.measured["protected_sprinkler_exempt_count"] == 0
    assert clear_proxy.measured["proxy_containment_panels"] == ["CAC-BC-Roof-W"]
    assert "SPK-BC-1" in clear_proxy.message and "CAC-BC-Roof-W" in clear_proxy.message
    assert "IfcCovering" in clear_proxy.message

    # Harbor-valid IfcCovering(.CLADDING.) containment roof + risers + CRAH top connection pass
    ifc_ok = _MiniIfc4Builder()
    ifc_ok.add_rect_segment(
        "IFCCOVERING",
        "CONT-BC-ROOF-01",
        5900.0,
        7200.0,
        2000.0,
        8200.0,
        1400.0,
        55.5,
        predefined_type=".CLADDING.",
    )
    # Non-CLADDING IfcCovering (.FLOORING.) must NOT protect low sprinklers
    ifc_ok.add_rect_segment(
        "IFCCOVERING",
        "FLOOR-ACCESS",
        13500.0,
        10500.0,
        -35.0,
        27000.0,
        21000.0,
        35.0,
        predefined_type=".FLOORING.",
    )
    ifc_ok.add_cyl_element(
        "IFCFIRESUPPRESSIONTERMINAL", "SPK-BC-1", 2292.0, 7200.0, 1890.0, 25.0, 100.0, "Z"
    )
    # Vertical riser from -55 mm to +2620 mm feeding same-service branch at +2620 mm (gap = 0 mm)
    ifc_ok.add_cyl_element(
        "IFCPIPESEGMENT", "CHW-R01", 1495.0, 2834.0, -55.0, 84.15, 2675.0, "Z"
    )
    ifc_ok.add_cyl_element(
        "IFCPIPESEGMENT", "CHW-B01", 1495.0, 2834.0, 2704.15, 84.15, 4000.0, "X"
    )
    # CRAH top connection wholly within CRAH footprint at z_min = 2000 mm
    ifc_ok.add_rect_segment(
        "IFCUNITARYEQUIPMENT",
        "CRAH-A01",
        4500.0,
        3000.0,
        0.0,
        600.0,
        1200.0,
        2000.0,
        object_type="'CRAH'",
        predefined_type=".AIRCONDITIONINGUNIT.",
    )
    ifc_ok.add_cyl_element(
        "IFCPIPESEGMENT", "CHW-DROP-A01", 4500.0, 3000.0, 2000.0, 40.0, 620.0, "Z"
    )
    res_ok = check_ifc_mep_z_clearances(ifc_ok.build())
    assert all(r.passed for r in res_ok), [r.message for r in res_ok]
    clear_ok = next(r for r in res_ok if r.name == "ifc_clear_height_check")
    assert clear_ok.measured["protected_sprinkler_exempt_count"] == 1
    assert clear_ok.measured["underfloor_exempt_count"] == 1
    assert clear_ok.measured["crah_connection_exempt_count"] == 1


def test_ifc_3d_gate25_tray_stack_headroom_and_busway_trunking():
    # Exact Gate 2.5 stack failure: CHW-1 at [2615.85, 2784.15] below CT-1 [2970, 3097] (185.85 mm)
    # and BW-1 (modeled as IfcCableCarrierSegment .CABLETRUNKINGSEGMENT.) [2960, 3107] (175.85 mm)
    ifc = _MiniIfc4Builder()
    ifc.add_rect_segment(
        "IFCCABLECARRIERSEGMENT",
        "CT-ENTRY",
        900.0,
        10250.0,
        2970.0,
        1800.0,
        683.0,
        127.0,
        object_type="'CableTray'",
        predefined_type=".CABLETRAYSEGMENT.",
    )
    ifc.add_rect_segment(
        "IFCCABLECARRIERSEGMENT",
        "BW-HDR-AB",
        9425.0,
        4050.0,
        2960.0,
        18350.0,
        128.0,
        147.0,
        object_type="'Busway'",
        predefined_type=".CABLETRUNKINGSEGMENT.",
    )
    ifc.add_cyl_element(
        "IFCPIPESEGMENT", "CHW-ENTRY", 0.0, 9900.0, 2700.0, 84.15, 1800.0, "X"
    )
    ifc.add_cyl_element(
        "IFCPIPESEGMENT", "CHW-SPINE-S2", 1800.0, 1200.0, 2700.0, 84.15, 3300.0, "Y"
    )
    # CT-1 and BW-1 touching in Z at separate location must NOT be exempted as same-service
    ifc.add_rect_segment(
        "IFCCABLECARRIERSEGMENT",
        "CT-TOUCH",
        22000.0,
        15000.0,
        2610.0,
        1000.0,
        683.0,
        127.0,
        object_type="'CableTray'",
        predefined_type=".CABLETRAYSEGMENT.",
    )
    ifc.add_rect_segment(
        "IFCCABLECARRIERSEGMENT",
        "BW-TOUCH",
        22000.0,
        15000.0,
        2737.0,
        1000.0,
        128.0,
        147.0,
        object_type="'Busway'",
        predefined_type=".CABLETRUNKINGSEGMENT.",
    )
    res = check_ifc_mep_z_clearances(ifc.build())
    stack = next(r for r in res if r.name == "ifc_tray_stack_headroom_check")
    assert stack.passed is False
    assert stack.measured["violation_count"] == 3
    violations = {(v["lower"], v["upper"]): v["gap_mm"] for v in stack.measured["violations"]}
    assert violations[("CHW-ENTRY", "CT-ENTRY")] == pytest.approx(185.85, abs=0.1)
    assert violations[("CHW-SPINE-S2", "BW-HDR-AB")] == pytest.approx(175.85, abs=0.1)
    assert violations[("CT-TOUCH", "BW-TOUCH")] == pytest.approx(0.0, abs=0.1)


def test_routed_ifc_repair_directives_delta_and_no_coordinate_leak(tmp_path):
    ifc_text = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#10=IFCCARTESIANPOINT((0.,0.,0.));\n"
        "#11=IFCCARTESIANPOINT((2000.,0.,0.));\n"
        "#12=IFCPOLYLINE((#10,#11));\n"
        "#13=IFCSHAPEREPRESENTATION($,'Body','Curve2D',(#12));\n"
        "#14=IFCAXIS2PLACEMENT3D(#10,$,$);\n"
        "#15=IFCLOCALPLACEMENT($,#14);\n"
        "#16=IFCPRODUCTDEFINITIONSHAPE($,$,(#13));\n"
        "#17=IFCPIPESEGMENT('1',$,'CHW-MAIN',$,$,#15,#16,$);\n"
        "#20=IFCCARTESIANPOINT((2050.,0.,0.));\n"
        "#21=IFCAXIS2PLACEMENT3D(#20,$,$);\n"
        "#22=IFCLOCALPLACEMENT($,#21);\n"
        "#23=IFCFLOWTERMINAL('t1',$,'PDU-NEAR',$,$,#22,$,$);\n"
        "#30=IFCCARTESIANPOINT((5000.,1000.,500.));\n"
        "#31=IFCAXIS2PLACEMENT3D(#30,$,$);\n"
        "#32=IFCLOCALPLACEMENT($,#31);\n"
        "#33=IFCFLOWTERMINAL('t2',$,'CRAH-FAR',$,$,#32,$,$);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    # Note: PDU-NEAR is 50 mm away (<= 1500 mm proximity), so wait:
    # check_routed_ifc_text considers <= _PROXIMITY_MM (1500 mm) as reached!
    # To test dist_mm <= 100.0 unreached in verify_deliverables, test check_routed_ifc_text
    # directly when a consumer is > 1500 mm OR verify that > 1500 mm gets proximity gap
    # and check <= 100.0 logic via a synthetic CheckResult or custom consumer > 1500?
    # Wait: _PROXIMITY_MM is 1500 mm, so let's verify CRAH-FAR (dx=3000, dy=1000, dz=500, dist=3201.56)
    res = check_routed_ifc_text(ifc_text)
    assert res.passed is False
    assert res.measured["unreached_consumers"] == ["CRAH-FAR"]
    details = res.measured["unreached_details"]
    assert len(details) == 1
    assert details[0]["label"] == "CRAH-FAR"
    assert details[0]["dx_mm"] == pytest.approx(3000.0)
    assert details[0]["dy_mm"] == pytest.approx(1000.0)
    assert details[0]["dz_mm"] == pytest.approx(500.0)
    assert details[0]["dist_mm"] == pytest.approx(3201.56, abs=0.05)
    assert "coordinate" not in res.message.lower()

    out_dir = tmp_path / "dc_model__hall_seed000_d000__mep_routing" / "output"
    out_dir.mkdir(parents=True)
    (out_dir / "solution.py").write_text(
        "def route():\n    return {'segments': 1}\n", encoding="utf-8"
    )
    (out_dir / "hall.ifc").write_text(ifc_text, encoding="utf-8")
    report = verify_deliverables(tmp_path)
    assert report["passed"] is False
    assert "coordinate" not in "\n".join(report["blocking_errors"]).lower()
    directives = "\n".join(report["repair_directives"])
    assert "CRAH-FAR" in directives
    assert "dx_mm=3000.00" in directives
    assert "dy_mm=1000.00" in directives
    assert "dz_mm=500.00" in directives
    assert "dist_mm=3201.56" in directives
    assert "coordinate" not in directives.lower()


def test_hard_clash_escape_vectors_filtered_by_clear_height_and_stack_headroom(tmp_path):
    ifc = _MiniIfc4Builder()
    # Two clashing segments right above 2600 mm clear height:
    # A: x=[0, 1000], y=[5000, 5200], z=[2610, 2710]
    # B: x=[950, 1150], y=[5140, 5600], z=[2610, 2710] -> ox=50, oy=60, oz=100
    # -Z shift (2610 - 102 = 2508 < 2600) is filtered by clear height.
    # +Z shift (oz+2 = 102 -> gap 2 < 300; oz+300 = 400 -> z_max 3110) is blocked by blocker C at z=[2950, 3050].
    # So only +/-X (52 mm) and +/-Y (62 mm) survive, with +/-X ranked top at 52.0 mm!
    ifc.add_rect_segment(
        "IFCCABLECARRIERSEGMENT", "CT-A", 500.0, 5100.0, 2610.0, 1000.0, 200.0, 100.0
    )
    ifc.add_rect_segment(
        "IFCCABLECARRIERSEGMENT", "CT-B", 1050.0, 5370.0, 2610.0, 200.0, 460.0, 100.0
    )
    ifc.add_rect_segment(
        "IFCPIPESEGMENT", "CHW-OVER", 800.0, 5200.0, 3050.0, 1200.0, 600.0, 100.0
    )

    results = check_ifc_mep_z_clearances(ifc.build())
    clash_res = next(r for r in results if r.name == "ifc_hard_clash_check")
    assert clash_res.passed is False
    clash = clash_res.measured["clashes"][0]
    assert clash["min_escape_axis"] in {"-X", "+X"}
    evs = clash["escape_vectors"]
    assert evs, "Expected valid X/Y escape vectors"
    assert evs[0]["shift_mm"] == pytest.approx(52.0)
    assert all(ev["direction"] != "-Z" for ev in evs)
    assert all(ev["direction"] != "+Z" for ev in evs)

    out_dir = tmp_path / "dc_model__hall_seed000_d000__mep_routing" / "output"
    out_dir.mkdir(parents=True)
    (out_dir / "solution.py").write_text(
        "def route():\n    return {'segments': 3}\n", encoding="utf-8"
    )
    (out_dir / "hall.ifc").write_text(ifc.build(), encoding="utf-8")
    report = verify_deliverables(tmp_path)
    assert report["passed"] is False
    directives = "\n".join(report["repair_directives"])
    assert "min_escape_axis" in directives
    assert "52.00 mm" in directives


def test_clear_height_and_tray_stack_repair_directives(tmp_path):
    ifc = _MiniIfc4Builder()
    # Proxy containment panel + protected sprinkler at 1890 mm -> raise_z_mm = 710.0 + convert_to_IfcCovering
    ifc.add_rect_segment(
        "IFCBUILDINGELEMENTPROXY",
        "CAC-BC-Roof-W",
        5900.0,
        7200.0,
        2000.0,
        8200.0,
        1400.0,
        55.5,
        object_type="'ContainmentRoof'",
        predefined_type=".USERDEFINED.",
    )
    ifc.add_cyl_element(
        "IFCFIRESUPPRESSIONTERMINAL", "SPK-BC-1", 2292.0, 7200.0, 1890.0, 25.0, 25.0, "Z"
    )
    # Tray stack violation: CT-1 z=[2610, 2737], CHW-1 z=[2915.85, 3084.15] -> gap=178.85, raise_upper_z_mm=121.2
    ifc.add_rect_segment(
        "IFCCABLECARRIERSEGMENT", "CT-AISLE-EF", 9300.0, 15660.0, 2610.0, 16600.0, 683.0, 127.0
    )
    ifc.add_cyl_element(
        "IFCPIPESEGMENT", "CHW-AISLE-EF", 1000.0, 15300.0, 3000.0, 84.15, 16800.0, "X"
    )

    results = check_ifc_mep_z_clearances(ifc.build())
    clear_res = next(r for r in results if r.name == "ifc_clear_height_check")
    assert clear_res.passed is False
    clear_v = clear_res.measured["violations"][0]
    assert clear_v["raise_z_mm"] == pytest.approx(710.0)
    assert clear_v["proxy_panel"] == "CAC-BC-Roof-W"

    stack_res = next(r for r in results if r.name == "ifc_tray_stack_headroom_check")
    assert stack_res.passed is False
    stack_v = stack_res.measured["violations"][0]
    assert stack_v["lower_z_max_mm"] == pytest.approx(2737.0)
    assert stack_v["upper_z_min_mm"] == pytest.approx(2915.85)
    assert stack_v["raise_upper_z_mm"] == pytest.approx(121.2)

    out_dir = tmp_path / "dc_model__hall_seed000_d000__mep_routing" / "output"
    out_dir.mkdir(parents=True)
    (out_dir / "solution.py").write_text(
        "def route():\n    return {'segments': 3}\n", encoding="utf-8"
    )
    (out_dir / "hall.ifc").write_text(ifc.build(), encoding="utf-8")
    report = verify_deliverables(tmp_path)
    assert report["passed"] is False
    directives = "\n".join(report["repair_directives"])
    assert "convert_to_IfcCovering(PredefinedType='CLADDING')" in directives
    assert "CAC-BC-Roof-W" in directives
    assert "raise_z_mm=710.0" in directives
    assert "raise_upper_z_mm=121.2" in directives
    assert "[2737.00, 2915.85]" in directives


def test_solution_assign_system_relating_system_ast_guard(tmp_path):
    out_dir = tmp_path / "dc_model__hall_seed000_d000__mep_routing" / "output"
    out_dir.mkdir(parents=True)
    sol = out_dir / "solution.py"

    sol.write_text(
        "import ifcopenshell.api\n"
        "def route(model, prod, sys_ent):\n"
        "    ifcopenshell.api.run('system.assign_system', model, products=[prod], relating_system=sys_ent)\n"
        "    return 1\n",
        encoding="utf-8",
    )
    bad_report = verify_deliverables(tmp_path)
    assert bad_report["passed"] is False
    ast_check = next(
        c for c in bad_report["checks"] if c["name"] == "solution_assign_system_kwarg"
    )
    assert ast_check["passed"] is False
    assert ast_check["severity"] == "fatal"
    assert any("relating_system" in err for err in bad_report["blocking_errors"])
    assert any(
        "Replace relating_system=... with system=... in system.assign_system(...) (line 3)"
        in d
        for d in bad_report["repair_directives"]
    )

    sol.write_text(
        "import ifcopenshell.api\n"
        "def route(model, prod, sys_ent):\n"
        "    ifcopenshell.api.run('system.assign_system', model, products=[prod], system=sys_ent)\n"
        "    return 1\n",
        encoding="utf-8",
    )
    good_report = verify_deliverables(tmp_path)
    assert good_report["passed"] is True
    assert good_report["blocking_errors"] == []
    assert good_report["repair_directives"] == []



