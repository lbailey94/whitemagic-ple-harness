# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Fair-Play v2.18 tests for discipline-general MEP/spatial and structural gates."""

from __future__ import annotations

import json
from pathlib import Path

from harness.cgr_oracle import (
    EntityAABB,
    check_aabbs_clashes,
    check_ifc_clear_height,
    check_ifc_row_coverage,
    check_ifc_service_entry,
    check_scenario_argmax,
    extract_ifc_aabbs_step,
    parse_mep_spatial_constraints,
)
from harness.domain_verifiers import discipline_mep_spatial, discipline_structural
from tests.test_deliverables_v22 import _make_minimal_xlsx_bytes


def _minimal_ifc_box(
    eid_base: int,
    ifc_type: str,
    name: str,
    cx: float,
    cy: float,
    z0: float,
    wx: float,
    dy: float,
    dz: float,
) -> list[str]:
    """Emit STEP lines for a single extruded rectangular solid in millimetres."""
    b = eid_base
    return [
        f"#{b}=IFCCARTESIANPOINT(({cx:.1f},{cy:.1f},{z0:.1f}));",
        f"#{b+1}=IFCAXIS2PLACEMENT3D(#{b},$,$);",
        f"#{b+2}=IFCLOCALPLACEMENT($,#{b+1});",
        f"#{b+3}=IFCRECTANGLEPROFILEDEF(.AREA.,'P',$,{wx:.1f},{dy:.1f});",
        f"#{b+4}=IFCDIRECTION((0.,0.,1.));",
        f"#{b+5}=IFCEXTRUDEDAREASOLID(#{b+3},$,#{b+4},{dz:.1f});",
        f"#{b+6}=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#{b+5}));",
        f"#{b+7}=IFCPRODUCTDEFINITIONSHAPE($,$,(#{b+6}));",
        f"#{b+8}={ifc_type}('g{b}',$,'{name}',$,$,#{b+2},#{b+7},$);",
    ]


def _write_ifc(path: Path, blocks: list[str]) -> Path:
    lines = [
        "ISO-10303-21;",
        "HEADER;",
        "FILE_SCHEMA(('IFC4'));",
        "ENDSEC;",
        "DATA;",
        "#1=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);",
    ]
    lines.extend(blocks)
    lines.extend(["ENDSEC;", "END-ISO-10303-21;"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_parse_mep_spatial_constraints_dynamic() -> None:
    text = (
        "All distribution runs shall be fed from service entry at (150, 4200) mm within 2000 mm. "
        "Maintain row coverage >= 85% across all equipment bays. "
        "Minimum clear height >= 2.7 m in aisles. "
        "Vertical stack clearance >= 350 mm between overhead tiers."
    )
    c = parse_mep_spatial_constraints(text)
    assert c["entry_points_mm"] == [(150.0, 4200.0)]
    assert c["max_feed_dist_mm"] == 2000.0
    assert c["min_row_coverage"] == 0.85
    assert c["min_clear_height_mm"] == 2700.0
    assert c["min_stack_headroom_mm"] == 350.0


def test_aabb_sort_and_sweep_clash_and_touching_stack_gap() -> None:
    # Equipment vs structural wall clash
    wall = EntityAABB("WALL-1", "IFCWALLSTANDARDCASE", 0, 0, 0, 200, 5000, 3500, "WALL-1")
    unit_bad = EntityAABB("UNIT-1", "IFCUNITARYEQUIPMENT", 150, 1000, 0, 950, 2000, 2200, "UNIT-1")
    unit_ok = EntityAABB("UNIT-2", "IFCUNITARYEQUIPMENT", 250, 1000, 0, 950, 2000, 2200, "UNIT-2")

    rep_bad = check_aabbs_clashes([wall, unit_bad], tol_mm=2.0)
    assert not rep_bad.ok
    assert rep_bad.total_clashes == 1
    assert {rep_bad.top_clashes[0].id_a, rep_bad.top_clashes[0].id_b} == {"WALL-1", "UNIT-1"}

    rep_ok = check_aabbs_clashes([wall, unit_ok], tol_mm=2.0)
    assert rep_ok.ok

    # Small positive vertical gap (e.g. 89mm < 300mm) between stacked MEP segments is flagged;
    # 0mm touching joints (trunk-to-drop) are intentionally ignored by tol_mm < gap.
    pipe = EntityAABB("PIPE-1", "IFCPIPESEGMENT", 1000, 1000, 2800, 4000, 1200, 2900, "PIPE-1")
    tray = EntityAABB("TRAY-1", "IFCCABLECARRIERSEGMENT", 1000, 1000, 2989, 4000, 1400, 3100, "TRAY-1")
    rep_gap = check_aabbs_clashes([pipe, tray], tol_mm=2.0, mep_vertical_gap_mm=300.0)
    assert not rep_gap.ok
    assert rep_gap.total_vertical_gap_violations == 1

    tray_ok = EntityAABB("TRAY-2", "IFCCABLECARRIERSEGMENT", 1000, 1000, 3250, 4000, 1400, 3350, "TRAY-2")
    rep_gap_ok = check_aabbs_clashes([pipe, tray_ok], tol_mm=2.0, mep_vertical_gap_mm=300.0)
    assert rep_gap_ok.ok


def test_step_fallback_swept_disk_and_faceset() -> None:
    ifc_txt = "\n".join([
        "ISO-10303-21;",
        "DATA;",
        "#1=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);",
        "#10=IFCCARTESIANPOINT((0.,0.,3000.));",
        "#11=IFCCARTESIANPOINT((2000.,0.,3000.));",
        "#12=IFCPOLYLINE((#10,#11));",
        "#13=IFCSWEPTDISKSOLID(#12,50.,$,$,$);",
        "#14=IFCSHAPEREPRESENTATION($,'Body','AdvancedSweptSolid',(#13));",
        "#15=IFCPRODUCTDEFINITIONSHAPE($,$,(#14));",
        "#16=IFCCARTESIANPOINT((0.,0.,0.));",
        "#17=IFCAXIS2PLACEMENT3D(#16,$,$);",
        "#18=IFCLOCALPLACEMENT($,#17);",
        "#19=IFCPIPESEGMENT('p1',$,'P-1',$,$,#18,#15,$);",
        "#30=IFCCARTESIANPOINTLIST3D(((0.,0.,0.),(100.,0.,0.),(100.,100.,0.),(0.,0.,500.)));",
        "#31=IFCTRIANGULATEDFACESET(#30,$,.T.,((1,2,3)),$);",
        "#32=IFCSHAPEREPRESENTATION($,'Body','Tessellation',(#31));",
        "#33=IFCPRODUCTDEFINITIONSHAPE($,$,(#32));",
        "#34=IFCCOLUMN('c1',$,'COL-1',$,$,#18,#33,$);",
        "ENDSEC;",
        "END-ISO-10303-21;",
    ])
    boxes = extract_ifc_aabbs_step(ifc_txt)
    by_name = {b.label: b for b in boxes}
    assert "P-1" in by_name and by_name["P-1"].max_x == 2050.0 and by_name["P-1"].min_z == 2950.0
    assert "COL-1" in by_name and by_name["COL-1"].max_z == 500.0


def test_mep_service_entry_coverage_and_clear_height_direct() -> None:
    entry = [(500.0, 500.0)]
    seg_far = EntityAABB("TRAY-A", "IFCCABLECARRIERSEGMENT", 5000, 5000, 3100, 9000, 5400, 3200, "TRAY-A")
    assert not check_ifc_service_entry([seg_far], entry, max_dist_mm=2000.0).ok

    seg_near = EntityAABB("TRAY-B", "IFCCABLECARRIERSEGMENT", 800, 600, 3100, 10800, 1000, 3200, "TRAY-B")
    assert check_ifc_service_entry([seg_near], entry, max_dist_mm=2000.0).ok

    # Row coverage: row spans X=[1000..11000] (10m); short seg covers 5m = 0.50 < 0.80
    r1 = EntityAABB("RACK-A1", "IFCFURNITURE", 1000, 1000, 0, 2000, 2000, 2000, "RACK-A1")
    r2 = EntityAABB("RACK-A2", "IFCFURNITURE", 10000, 1000, 0, 11000, 2000, 2000, "RACK-A2")
    seg_short = EntityAABB("TRAY-S", "IFCCABLECARRIERSEGMENT", 1000, 1200, 3100, 6000, 1600, 3200, "TRAY-S")
    assert not check_ifc_row_coverage([r1, r2, seg_short], min_coverage=0.80, prox_mm=2000.0).ok
    assert check_ifc_row_coverage([r1, r2, seg_near], min_coverage=0.80, prox_mm=2000.0).ok

    # Clear height: overhead terminal at Z=1900 < 2600 fails; at Z=2650 passes
    low_term = EntityAABB("TERM-1", "IFCFIRESUPPRESSIONTERMINAL", 1000, 1000, 1900, 1200, 1200, 2050, "TERM-1")
    high_term = EntityAABB("TERM-2", "IFCFIRESUPPRESSIONTERMINAL", 1000, 1000, 2650, 1200, 1200, 2800, "TERM-2")
    assert not check_ifc_clear_height([low_term], min_clear_height_mm=2600.0).ok
    assert check_ifc_clear_height([high_term], min_clear_height_mm=2600.0).ok


def test_mep_verifier_end_to_end_with_input_ifc_and_instruction(tmp_path: Path) -> None:
    inp = tmp_path / "inputs"
    out = tmp_path / "output"
    inp.mkdir()
    out.mkdir()

    # Background architectural wall in inputs/
    _write_ifc(
        inp / "arch.ifc",
        _minimal_ifc_box(10, "IFCWALLSTANDARDCASE", "EXT-WALL", 100, 2000, 0, 200, 4000, 3500),
    )
    # Failing model: equipment clashes with wall, pipe far from entry, low terminal, tight stack gap
    _write_ifc(
        out / "model.ifc",
        _minimal_ifc_box(20, "IFCUNITARYEQUIPMENT", "AHU-1", 150, 1500, 0, 800, 1000, 2000)
        + _minimal_ifc_box(40, "IFCPIPESEGMENT", "PIPE-1", 8000, 8000, 2800, 2000, 200, 150)
        + _minimal_ifc_box(60, "IFCCABLECARRIERSEGMENT", "TRAY-1", 8000, 8000, 3050, 2000, 400, 100)
        + _minimal_ifc_box(80, "IFCFIRESUPPRESSIONTERMINAL", "HEAD-1", 4000, 2000, 1850, 200, 200, 150),
    )
    instruction = (
        "Route MEP from service entry (500, 500) mm within 2000 mm. "
        "Maintain clear height >= 2600 mm and vertical stack clearance >= 300 mm."
    )
    res_bad = discipline_mep_spatial.verify_deliverables(tmp_path, instruction=instruction)
    assert res_bad["passed"] is False
    failed_checks = {c["name"] for c in res_bad["checks"] if not c["passed"]}
    assert "ifc_spatial_clash" in failed_checks
    assert "ifc_mep_vertical_clearance" in failed_checks
    assert "ifc_service_entry_proximity" in failed_checks
    assert "ifc_clear_height" in failed_checks

    # Passing model: AHU-1 spans X=[800..1600] (clear of EXT-WALL X=[0..200]),
    # PIPE-1 spans X=[500..2500] x Y=[700..900] (clear of EXT-WALL, within 2000mm of entry (500,500)),
    # TRAY-1 at Z=[3250..3350] (400mm clear above PIPE-1 top 2850mm), HEAD-1 bottom Z=2650mm >= 2600mm
    _write_ifc(
        out / "model.ifc",
        _minimal_ifc_box(20, "IFCUNITARYEQUIPMENT", "AHU-1", 1200, 1500, 0, 800, 1000, 2000)
        + _minimal_ifc_box(40, "IFCPIPESEGMENT", "PIPE-1", 1500, 800, 2700, 2000, 200, 150)
        + _minimal_ifc_box(60, "IFCCABLECARRIERSEGMENT", "TRAY-1", 1500, 800, 3250, 2000, 400, 100)
        + _minimal_ifc_box(80, "IFCFIRESUPPRESSIONTERMINAL", "HEAD-1", 4000, 2000, 2650, 200, 200, 150),
    )
    res_ok = discipline_mep_spatial.verify_deliverables(tmp_path, instruction=instruction)
    assert res_ok["passed"] is True, res_ok["blocking_errors"]


def test_structural_register_recall_gate(tmp_path: Path) -> None:
    (tmp_path / "instruction.md").write_text(
        "Document all hard constraints H01..H05 in the constraint register.\n",
        encoding="utf-8",
    )
    bad_reg = _make_minimal_xlsx_bytes({
        "Register": [["ID", "Limit"], ["H01", "10 psf"], ["H02", "20 psf"], ["H03", "30 psf"]],
    })
    (tmp_path / "constraint_register.xlsx").write_bytes(bad_reg)
    res_bad = discipline_structural.verify_deliverables(tmp_path)
    assert res_bad["passed"] is False
    assert any("recall=0.600" in e for e in res_bad["blocking_errors"])

    ok_reg = _make_minimal_xlsx_bytes({
        "Register": [
            ["ID", "Limit"],
            ["H01", "10"], ["H02", "20"], ["H03", "30"], ["H04", "40"], ["H05", "50"],
        ],
    })
    (tmp_path / "constraint_register.xlsx").write_bytes(ok_reg)
    res_ok = discipline_structural.verify_deliverables(tmp_path)
    assert res_ok["passed"] is True


def test_structural_geometric_code_limits_and_deflection_gate(tmp_path: Path) -> None:
    instruction = (
        "Max parapet height <= 42 in. Max embed spacing <= 24 in. "
        "Min pier count >= 4. Min overturning FS >= 1.5. Max deflection <= 0.55 in."
    )
    bad_payload = [{
        "id": "CASE-1",
        "parapet_height_in": 48.0,
        "embed_spacing_in": 30.0,
        "pier_count": 2,
        "overturning_fs": 1.2,
        "max_deflection_in": 0.5724,
    }]
    (tmp_path / "design.json").write_text(json.dumps(bad_payload), encoding="utf-8")
    res_bad = discipline_structural.verify_deliverables(tmp_path, instruction=instruction)
    assert res_bad["passed"] is False
    failed = {c["name"] for c in res_bad["checks"] if not c["passed"]}
    assert "geometric_and_code_limits" in failed
    assert "deflection_and_drift_limits" in failed
    assert any("0.5724" in e and "0.55" in e for e in res_bad["blocking_errors"])

    ok_payload = [{
        "id": "CASE-1",
        "parapet_height_in": 36.0,
        "embed_spacing_in": 18.0,
        "pier_count": 4,
        "overturning_fs": 1.85,
        "max_deflection_in": 0.48,
    }]
    (tmp_path / "design.json").write_text(json.dumps(ok_payload), encoding="utf-8")
    res_ok = discipline_structural.verify_deliverables(tmp_path, instruction=instruction)
    assert res_ok["passed"] is True


def test_parse_mep_spatial_constraints_natural_prose() -> None:
    prose = (
        "- **Connectivity** — every row served along ≥ 80 % of its length by all three services (within 2500 mm across the row).\n"
        "- **Code compliance** — 2600 mm min headroom; 300 mm separation between tray and busway on at least one axis."
    )
    c = parse_mep_spatial_constraints(prose)
    assert c["min_row_coverage"] == 0.80
    assert c["min_clear_height_mm"] == 2600.0
    assert c["min_stack_headroom_mm"] == 300.0


def _make_minimal_pdf_bytes(text: str) -> bytes:
    """Create a valid minimal single-page PDF containing plain ASCII text."""
    esc = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({esc}) Tj ET\n".encode("latin-1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1") + stream + b"endstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(buf)


def test_collect_workspace_spec_text_pdf_xlsx_md(tmp_path: Path, monkeypatch) -> None:
    from harness.domain_verifiers import _common

    proj = tmp_path / "project"
    arch = proj / "90_archive"
    out = tmp_path / "output"
    proj.mkdir()
    arch.mkdir()
    out.mkdir()

    (tmp_path / "task.md").write_text("Task requires H01..H03 and row coverage >= 85%.\n", encoding="utf-8")
    (proj / "criteria.xlsx").write_bytes(_make_minimal_xlsx_bytes({"Criteria": [["Param", "Limit"], ["max_deflection", 0.55]]}))
    (proj / "design_criteria.pdf").write_bytes(_make_minimal_pdf_bytes("Max parapet height <= 42 in."))
    (arch / "old.md").write_text("SUPERSEDED_SENTINEL_999\n", encoding="utf-8")
    (out / "draft.md").write_text("OUTPUT_SENTINEL_888\n", encoding="utf-8")

    # Mock pdftotext if absent, otherwise run real pdftotext too
    import shutil

    real_text = _common.collect_workspace_spec_text(tmp_path, exclude_paths=[tmp_path / "output"])
    assert "H01..H03" in real_text
    assert "max_deflection" in real_text
    assert "SUPERSEDED_SENTINEL_999" not in real_text
    assert "OUTPUT_SENTINEL_888" not in real_text
    if shutil.which("pdftotext"):
        assert "parapet height <= 42" in real_text
    else:
        class _FakeProc:
            returncode = 0
            stdout = "Max parapet height <= 42 in."

        monkeypatch.setattr(_common.subprocess, "run", lambda *a, **kw: _FakeProc())
        mocked_text = _common.collect_workspace_spec_text(tmp_path, exclude_paths=[tmp_path / "output"])
        assert "parapet height <= 42" in mocked_text

    # Feed into structural verifier: PDF/XLSX/MD specs catch violations without instruction= arg
    bad_reg = _make_minimal_xlsx_bytes({"Register": [["ID", "Limit"], ["H01", "10"], ["H02", "20"]]})
    (out / "constraint_register.xlsx").write_bytes(bad_reg)
    (out / "design.json").write_text(json.dumps([{"id": "C1", "deflection_in": 0.62, "parapet_height_in": 48.0}]), encoding="utf-8")
    res = discipline_structural.verify_deliverables(tmp_path)
    assert res["passed"] is False
    assert any("recall=" in e for e in res["blocking_errors"])


def test_structural_reported_vs_rederived_and_dcr_argmax(tmp_path: Path) -> None:
    bad_rows = [{
        "id": "LINE-A",
        "reported_shear": 450.0,
        "rederived_shear": 410.0,
        "reported_chord": 120.0,
        "fe_chord": 120.5,
    }]
    (tmp_path / "compare.json").write_text(json.dumps(bad_rows), encoding="utf-8")
    res_bad = discipline_structural.verify_deliverables(tmp_path)
    assert res_bad["passed"] is False
    assert any("shear" in e and "450" in e and "410" in e for e in res_bad["blocking_errors"])

    # DCR-based governing argmax mismatch
    summary = [{"zone": "Z-1", "governing_case": "C1", "dcr_max": 0.94}]
    scenarios = [
        {"case_id": "C1", "dcr": 0.72},
        {"case_id": "C2", "dcr": 0.94},
    ]
    arep = check_scenario_argmax(summary, scenarios)
    assert not arep.ok
    assert arep.mismatches[0].expected_label == "C2"
