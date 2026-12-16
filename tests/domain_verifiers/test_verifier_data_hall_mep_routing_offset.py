"""Deterministic pytest suite for the offset-grid data-hall MEP verifier."""

import math
import zipfile

import pytest

from harness.domain_verifiers.verifier_data_hall_mep_routing_offset import (
    TASK_SPEC,
    check_chw_darcy,
    check_length_unit_consistency,
    check_offset_structural_clearance,
    check_plenum_stack,
    check_route_column_clearance,
    darcy_friction_factor,
    distance_segment_to_aabb_m,
    verify_deliverables,
)


def test_task_spec_contract():
    assert TASK_SPEC["id"] == "data-hall-mep-routing-offset"
    assert TASK_SPEC["domain"] == "Mechanical engineering"
    assert TASK_SPEC["grading"] == "checks"
    assert TASK_SPEC["final_message_required"] is False
    assert len(TASK_SPEC["governing_standards"]) >= 6
    assert len(TASK_SPEC["fatal_traps"]) >= 6
    assert TASK_SPEC["deliverables"][0].endswith(
        "dc_model__hall_seed005_d100__mep_routing/output/solution.py"
    )


def test_column_clearance_nominal_pass():
    # Box [0, 0]..[0.4, 0.4] m. Horizontal segment y=0.2 from x=1 to x=2.
    # Centerline gap is 0.6 m. Occupied half-width 0.15 + 0.025 insulation.
    result = check_route_column_clearance(
        1.0, 0.2, 2.0, 0.2, 0.0, 0.0, 0.4, 0.4, 0.15, 0.025, 0.05
    )
    assert result.passed is True
    assert result.measured == pytest.approx(0.6 - 0.15 - 0.025)
    assert result.details["unit"] == "m"


def test_column_clearance_clash_and_exact_boundary():
    clash = check_route_column_clearance(
        0.2, -1.0, 0.2, 2.0, 0.0, 0.0, 0.4, 0.4, 0.15, 0.0, 0.0
    )
    assert clash.passed is False
    assert clash.measured == pytest.approx(-0.15)

    # Centerline gap 0.6 m, half-width 0.15, insulation 0: clearance 0.45 m.
    at_limit = check_route_column_clearance(
        1.0, 0.2, 2.0, 0.2, 0.0, 0.0, 0.4, 0.4, 0.15, 0.0, 0.45
    )
    assert at_limit.passed is True
    assert at_limit.measured == pytest.approx(0.45)

    over = check_route_column_clearance(
        1.0, 0.2, 2.0, 0.2, 0.0, 0.0, 0.4, 0.4, 0.15, 0.0, 0.4501
    )
    assert over.passed is False


def test_plenum_stack_pass_boundary_and_fail():
    # 400 + 2*25 + 150 + 2*25 + 100 + 100 + (50+50+50+50) = 1050 mm
    gaps = (50.0, 50.0, 50.0, 50.0)
    fit = check_plenum_stack(1200.0, 400.0, 25.0, 150.0, 25.0, 100.0, 100.0, gaps)
    assert fit.passed is True
    assert fit.measured == pytest.approx(1050.0)

    boundary = check_plenum_stack(1050.0, 400.0, 25.0, 150.0, 25.0, 100.0, 100.0, gaps)
    assert boundary.passed is True

    tight = check_plenum_stack(1049.9, 400.0, 25.0, 150.0, 25.0, 100.0, 100.0, gaps)
    assert tight.passed is False
    assert tight.severity == "fatal"


def test_length_unit_mismatch_and_magnitude_trap():
    ok = check_length_unit_consistency(300.0, "mm", "mm", 50.0, 2000.0)
    assert ok.passed is True

    inches_as_label = check_length_unit_consistency(12.0, "in", "mm", 50.0, 2000.0)
    assert inches_as_label.passed is False

    metres_dropped_into_mm = check_length_unit_consistency(0.3, "mm", "mm", 50.0, 2000.0)
    assert metres_dropped_into_mm.passed is False
    assert "plausible" in metres_dropped_into_mm.message


def test_chw_velocity_nominal_pass_and_head_scales_with_length():
    nu = 1.306e-6  # m^2/s, liquid water near 10 C
    diameter = 0.15
    flow = 0.030
    short = check_chw_darcy(flow, diameter, 20.0, 4.5e-5, nu, 2.5, 5.0)
    long = check_chw_darcy(flow, diameter, 40.0, 4.5e-5, nu, 2.5, 10.0)
    area = math.pi * diameter * diameter / 4.0
    velocity = flow / area
    assert short.passed is True
    assert short.measured["velocity_m_s"] == pytest.approx(velocity)
    assert 1.69 < short.measured["velocity_m_s"] < 1.71
    assert short.measured["hf_m"] > 0.0
    assert long.measured["hf_m"] == pytest.approx(2.0 * short.measured["hf_m"])
    assert short.measured["reynolds"] > 5000.0


def test_chw_code_limit_failure_and_bad_diameter():
    nu = 1.306e-6
    fast = check_chw_darcy(0.20, 0.15, 10.0, 4.5e-5, nu, 2.5, 100.0)
    assert fast.passed is False
    assert fast.measured["velocity_m_s"] > 2.5

    bad = check_chw_darcy(0.01, 0.0, 10.0, 4.5e-5, nu, 2.5, 5.0)
    assert bad.passed is False
    assert bad.measured is None

    laminar = darcy_friction_factor(1600.0, 4.5e-5, 0.05)
    assert laminar == pytest.approx(64.0 / 1600.0)


def test_offset_grid_pass_and_architectural_false_pass():
    clear = check_offset_structural_clearance(
        route_x_mm=1000.0,
        arch_column_x_mm=0.0,
        offset_mm=300.0,
        column_half_width_mm=200.0,
        mep_half_width_mm=150.0,
        required_clear_mm=50.0,
    )
    # real column at 300 mm; clearance = 700 - 200 - 150 = 350 mm
    assert clear.passed is True
    assert clear.measured == pytest.approx(350.0)

    trap = check_offset_structural_clearance(
        route_x_mm=600.0,
        arch_column_x_mm=0.0,
        offset_mm=300.0,
        column_half_width_mm=200.0,
        mep_half_width_mm=150.0,
        required_clear_mm=50.0,
    )
    naive = abs(600.0 - 0.0) - 200.0 - 150.0
    assert naive >= 50.0
    assert trap.passed is False
    assert trap.measured == pytest.approx(-50.0)
    assert trap.details["false_architectural_pass"] is True


def test_verify_deliverable_file_pass_and_empty_fail(tmp_path):
    out = tmp_path / "dc_model__hall_seed005_d100__mep_routing" / "output"
    out.mkdir(parents=True)
    (out / "solution.py").write_text("def route():\n    return [600.0, 300.0]\n", encoding="utf-8")
    good = verify_deliverables(tmp_path)
    assert good["passed"] is True
    assert good["score_estimate"] == 1.0
    assert good["blocking_errors"] == []

    (out / "solution.py").write_text("   \n", encoding="utf-8")
    empty = verify_deliverables(tmp_path)
    assert empty["passed"] is False
    assert empty["blocking_errors"]


def test_verify_missing_and_zip_pass_and_corrupt_zip(tmp_path):
    missing = verify_deliverables(tmp_path)
    assert missing["passed"] is False
    assert any("missing deliverable" in msg for msg in missing["blocking_errors"])

    zip_root = tmp_path / "zipcase"
    zip_root.mkdir()
    archive = zip_root / "routing.zip"
    payload = "def route():\n    offset_mm = 300\n    return offset_mm\n"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(
            "dc_model__hall_seed005_d100__mep_routing/output/solution.py",
            payload,
        )
    packed = verify_deliverables(zip_root)
    assert packed["passed"] is True
    assert packed["score_estimate"] == 1.0

    bad_root = tmp_path / "badzip"
    bad_root.mkdir()
    (bad_root / "routing.zip").write_bytes(b"this is not a zip")
    corrupt = verify_deliverables(bad_root)
    assert corrupt["passed"] is False
    assert any("corrupt zip" in msg for msg in corrupt["blocking_errors"])


def test_nonfinite_offset_plenum_clearance_and_zero_flow_fail():
    snapped = check_offset_structural_clearance(
        route_x_mm=1000.0,
        arch_column_x_mm=0.0,
        offset_mm=math.inf,
        column_half_width_mm=200.0,
        mep_half_width_mm=150.0,
        required_clear_mm=50.0,
    )
    assert snapped.passed is False
    assert snapped.severity == "fatal"

    insulated_clash = check_offset_structural_clearance(
        route_x_mm=720.0,
        arch_column_x_mm=0.0,
        offset_mm=300.0,
        column_half_width_mm=200.0,
        mep_half_width_mm=150.0,
        required_clear_mm=50.0,
        insulation_mm=60.0,
    )
    assert insulated_clash.passed is False
    assert insulated_clash.measured == pytest.approx(10.0)

    plenum_inf = check_plenum_stack(
        math.inf, 400.0, 25.0, 150.0, 25.0, 100.0, 100.0, (50.0, 50.0)
    )
    assert plenum_inf.passed is False
    plenum_nan = check_plenum_stack(
        1200.0, math.nan, 25.0, 150.0, 25.0, 100.0, 100.0, (50.0, 50.0)
    )
    assert plenum_nan.passed is False

    zero_seg = check_route_column_clearance(
        5.0, 5.0, 5.0, 5.0, 0.0, 0.0, 0.4, 0.4, 0.05, 0.01, 0.02
    )
    assert zero_seg.passed is False
    assert zero_seg.severity == "fatal"

    inf_seg = check_route_column_clearance(
        math.inf, 0.2, 2.0, 0.2, 0.0, 0.0, 0.4, 0.4, 0.05, 0.01, 0.02
    )
    assert inf_seg.passed is False

    with pytest.raises(ValueError):
        distance_segment_to_aabb_m(math.inf, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        darcy_friction_factor(0.0, 4.5e-5, 0.15)
    with pytest.raises(ValueError):
        darcy_friction_factor(math.nan, 4.5e-5, 0.15)

    nu = 1.306e-6
    assert check_chw_darcy(0.0, 0.15, 20.0, 4.5e-5, nu, 2.5, 5.0).passed is False
    assert check_chw_darcy(0.03, 0.15, 0.0, 4.5e-5, nu, 2.5, 5.0).passed is False
    assert check_chw_darcy(0.03, 0.15, 20.0, 4.5e-5, nu, math.inf, math.inf).passed is False
    assert check_length_unit_consistency(300.0, "mm", "mm", 50.0, math.inf).passed is False
    assert check_length_unit_consistency(math.nan, "mm", "mm", 50.0, 2000.0).passed is False


def test_offset_clearance_with_insulation_passes_at_boundary():
    clear = check_offset_structural_clearance(
        route_x_mm=1000.0,
        arch_column_x_mm=0.0,
        offset_mm=300.0,
        column_half_width_mm=200.0,
        mep_half_width_mm=150.0,
        required_clear_mm=325.0,
        insulation_mm=25.0,
    )
    assert clear.passed is True
    assert clear.measured == pytest.approx(325.0)
    assert clear.details["insulation_mm"] == pytest.approx(25.0)


def test_deliverable_bad_zip_member_invalid_utf8_syntax_and_multi_zip(tmp_path):
    orphan = tmp_path / "orphan"
    orphan.mkdir()
    with zipfile.ZipFile(orphan / "routing.zip", "w") as zf:
        zf.writestr("notes/solution.py", "def route():\n    return [600.0]\n")
    wrong_member = verify_deliverables(orphan)
    assert wrong_member["passed"] is False

    bad_file_root = tmp_path / "badfile"
    out = bad_file_root / "dc_model__hall_seed005_d100__mep_routing" / "output"
    out.mkdir(parents=True)
    sol = out / "solution.py"

    sol.write_bytes(b"def route(): return 1\n\xff\xfe")
    assert verify_deliverables(bad_file_root)["passed"] is False

    sol.write_bytes(b"PK\x03\x04 def route(): return 1")
    assert verify_deliverables(bad_file_root)["passed"] is False

    sol.write_text("def route(:\n    return 1\n", encoding="utf-8")
    assert verify_deliverables(bad_file_root)["passed"] is False

    multi_root = tmp_path / "multizip"
    multi_root.mkdir()
    (multi_root / "00_junk.zip").write_bytes(b"not a zip")
    with zipfile.ZipFile(multi_root / "01_valid.zip", "w") as zf:
        zf.writestr(
            "dc_model__hall_seed005_d100__mep_routing/output/solution.py",
            "def route():\n    return [600.0, 300.0]\n",
        )
    multi = verify_deliverables(multi_root)
    assert multi["passed"] is True
    assert multi["blocking_errors"] == []


def test_offset_deliverable_rejects_zero_length_ifc_when_present(tmp_path):
    zero_ifc = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#10=IFCCARTESIANPOINT((0.,0.,0.));\n"
        "#11=IFCAXIS2PLACEMENT3D(#10,$,$);\n"
        "#12=IFCLOCALPLACEMENT($,#11);\n"
        "#13=IFCEXTRUDEDAREASOLID(#11,$,$,0.);\n"
        "#14=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#13));\n"
        "#15=IFCPRODUCTDEFINITIONSHAPE($,$,(#14));\n"
        "#16=IFCPIPESEGMENT('s',$,'EmptySeg',$,$,#12,#15,$);\n"
        "#20=IFCFLOWTERMINAL('t',$,'CRAH-01',$,$,#12,$,$);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    out = tmp_path / "disk" / "dc_model__hall_seed005_d100__mep_routing" / "output"
    out.mkdir(parents=True)
    (out / "solution.py").write_text("def route():\n    return [600.0]\n", encoding="utf-8")
    (out / "offset.ifc").write_text(zero_ifc, encoding="utf-8")
    disk_res = verify_deliverables(tmp_path / "disk")
    assert disk_res["passed"] is False
    assert any("CRAH-01" in err for err in disk_res["blocking_errors"])

    zip_dir = tmp_path / "zip"
    zip_dir.mkdir()
    with zipfile.ZipFile(zip_dir / "routing.zip", "w") as zf:
        zf.writestr(
            "dc_model__hall_seed005_d100__mep_routing/output/solution.py",
            "def route():\n    return [600.0]\n",
        )
        zf.writestr(
            "dc_model__hall_seed005_d100__mep_routing/output/offset.ifc",
            zero_ifc,
        )
    zip_res = verify_deliverables(zip_dir)
    assert zip_res["passed"] is False
    assert any("routed_mm=0.000" in err for err in zip_res["blocking_errors"])


def _build_offset_ifc(
    *,
    proxy_roof: bool = False,
    stack_gap_mm: float = 303.0,
) -> str:
    """Build a minimal IFC4 STEP model for offset-grid Z-clearance integration tests."""
    roof_class = "IFCBUILDINGELEMENTPROXY" if proxy_roof else "IFCCOVERING"
    roof_obj = "'ContainmentRoof'" if proxy_roof else "$"
    roof_pre = ".USERDEFINED." if proxy_roof else ".CLADDING."
    chw_z_cl = 2737.0 + stack_gap_mm + 84.15
    return "\n".join(
        [
            "ISO-10303-21;",
            "HEADER;",
            "FILE_SCHEMA(('IFC4'));",
            "ENDSEC;",
            "DATA;",
            "#1=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);",
            "#10=IFCCARTESIANPOINT((0.,0.,0.));",
            "#11=IFCAXIS2PLACEMENT3D(#10,$,$);",
            "#12=IFCLOCALPLACEMENT($,#11);",
            "#20=IFCCARTESIANPOINT((0.,0.));",
            "#21=IFCDIRECTION((1.,0.));",
            "#22=IFCAXIS2PLACEMENT2D(#20,#21);",
            "#23=IFCDIRECTION((0.,0.,1.));",
            "#24=IFCDIRECTION((1.,0.,0.));",
            "#25=IFCAXIS2PLACEMENT3D(#10,#23,#24);",
            # Cable tray CT-ENTRY: x=[0,1800], y=[9908.5,10591.5], z=[2610,2737]
            "#30=IFCRECTANGLEPROFILEDEF(.AREA.,$,#22,1800.,683.);",
            "#31=IFCEXTRUDEDAREASOLID(#30,#25,#23,127.);",
            "#32=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#31));",
            "#33=IFCPRODUCTDEFINITIONSHAPE($,$,(#32));",
            "#34=IFCCARTESIANPOINT((900.,10250.,2610.));",
            "#35=IFCAXIS2PLACEMENT3D(#34,#23,#24);",
            "#36=IFCLOCALPLACEMENT(#12,#35);",
            "#37=IFCCABLECARRIERSEGMENT('ct',$,'CT-ENTRY',$,'CableTray',#36,#33,$,.CABLETRAYSEGMENT.);",
            # CHW pipe CHW-ENTRY stacked above CT-ENTRY
            "#40=IFCCIRCLEPROFILEDEF(.AREA.,$,#22,84.15);",
            "#41=IFCDIRECTION((1.,0.,0.));",
            "#42=IFCDIRECTION((0.,0.,-1.));",
            "#43=IFCAXIS2PLACEMENT3D(#10,#41,#42);",
            "#44=IFCEXTRUDEDAREASOLID(#40,#43,#23,1800.);",
            "#45=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#44));",
            "#46=IFCPRODUCTDEFINITIONSHAPE($,$,(#45));",
            f"#47=IFCCARTESIANPOINT((0.,9900.,{chw_z_cl}));",
            "#48=IFCAXIS2PLACEMENT3D(#47,$,$);",
            "#49=IFCLOCALPLACEMENT(#12,#48);",
            "#50=IFCPIPESEGMENT('chw',$,'CHW-ENTRY',$,'ChilledWaterPipe',#49,#46,$,.RIGIDSEGMENT.);",
            # Containment roof: x=[1800,10000], y=[6500,7900], z=[2000,2055.5]
            "#60=IFCRECTANGLEPROFILEDEF(.AREA.,$,#22,8200.,1400.);",
            "#61=IFCEXTRUDEDAREASOLID(#60,#25,#23,55.5);",
            "#62=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#61));",
            "#63=IFCPRODUCTDEFINITIONSHAPE($,$,(#62));",
            "#64=IFCCARTESIANPOINT((5900.,7200.,2000.));",
            "#65=IFCAXIS2PLACEMENT3D(#64,#23,#24);",
            "#66=IFCLOCALPLACEMENT(#12,#65);",
            f"#67={roof_class}('rf',$,'CAC-BC-Roof-W',$,{roof_obj},#66,#63,$,{roof_pre});",
            # In-aisle sprinkler SPK-BC-1 at (2292, 7200, 1890..1990)
            "#70=IFCCIRCLEPROFILEDEF(.AREA.,$,#22,25.);",
            "#71=IFCEXTRUDEDAREASOLID(#70,#25,#23,100.);",
            "#72=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#71));",
            "#73=IFCPRODUCTDEFINITIONSHAPE($,$,(#72));",
            "#74=IFCCARTESIANPOINT((2292.,7200.,1890.));",
            "#75=IFCAXIS2PLACEMENT3D(#74,#23,#24);",
            "#76=IFCLOCALPLACEMENT(#12,#75);",
            "#77=IFCFIRESUPPRESSIONTERMINAL('sp',$,'SPK-BC-1',$,'Sprinkler',#76,#73,$,.SPRINKLER.);",
            # Reached consumer CRAH-01 at x=900, y=9900, z=0
            "#80=IFCCARTESIANPOINT((900.,9900.,0.));",
            "#81=IFCAXIS2PLACEMENT3D(#80,$,$);",
            "#82=IFCLOCALPLACEMENT(#12,#81);",
            "#83=IFCFLOWTERMINAL('cr',$,'CRAH-01',$,$,#82,$,$);",
            "#84=IFCRELCONNECTSELEMENTS('rel',$,$,$,#50,#83);",
            "ENDSEC;",
            "END-ISO-10303-21;",
        ]
    )


def test_offset_deliverable_runs_3d_z_clearances_on_disk_and_zip(tmp_path):
    bad_ifc = _build_offset_ifc(proxy_roof=True, stack_gap_mm=186.0)
    out = tmp_path / "bad_disk" / "dc_model__hall_seed005_d100__mep_routing" / "output"
    out.mkdir(parents=True)
    (out / "solution.py").write_text("def route():\n    return [600.0]\n", encoding="utf-8")
    (out / "model.ifc").write_text(bad_ifc, encoding="utf-8")
    bad_res = verify_deliverables(tmp_path / "bad_disk")
    assert bad_res["passed"] is False
    bad_names = {c["name"]: c for c in bad_res["checks"]}
    assert bad_names["ifc_clear_height_check"]["passed"] is False
    assert bad_names["ifc_tray_stack_headroom_check"]["passed"] is False
    joined = "\n".join(bad_res["blocking_errors"])
    assert "SPK-BC-1" in joined
    assert "CHW-ENTRY" in joined

    good_ifc = _build_offset_ifc(proxy_roof=False, stack_gap_mm=303.0)
    zip_dir = tmp_path / "good_zip"
    zip_dir.mkdir()
    with zipfile.ZipFile(zip_dir / "routing.zip", "w") as zf:
        zf.writestr(
            "dc_model__hall_seed005_d100__mep_routing/output/solution.py",
            "def route():\n    return [600.0]\n",
        )
        zf.writestr(
            "dc_model__hall_seed005_d100__mep_routing/output/model.ifc",
            good_ifc,
        )
    good_res = verify_deliverables(zip_dir)
    assert good_res["passed"] is True, good_res["blocking_errors"]
    good_names = {c["name"]: c for c in good_res["checks"]}
    assert good_names["ifc_hard_clash_check"]["passed"] is True
    assert good_names["ifc_clear_height_check"]["passed"] is True
    assert good_names["ifc_tray_stack_headroom_check"]["passed"] is True
    assert good_res["blocking_errors"] == []

