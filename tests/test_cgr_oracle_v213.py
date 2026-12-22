"""Unit & integration tests for the strictly domain-general CGR Feasibility Oracle (v2.13)
and control-loop upgrades (lexicographic lock, no-empty-tool guard, visual-last cap, Ev#7).
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import openpyxl
import pytest

import serve
from harness.cgr_oracle import (
    EntityAABB,
    check_aabbs_clashes,
    check_ifc_aabbs,
    check_input_citations,
    check_scenario_argmax,
    check_workbook_argmax,
    extract_ifc_aabbs_step,
    format_cgr_counterexample,
    load_deliverable_text,
)
from harness.deliverables import ExpectedDeliverable, format_turn0_api_reminders
from harness.optimizer import ObjectiveOptimizer
from harness.verifier import EarlyWriteCheckpoint, EngineeringVerifier


# ---------------------------------------------------------------------------
# 1. Generic 3D AABB minimal-core clash & vertical-gap enumerator
# ---------------------------------------------------------------------------


def test_aabb_overlap_and_vertical_gap_enumerator() -> None:
    boxes = [
        EntityAABB("PIPE-A", "IFCPIPESEGMENT", 0, 0, 2600, 1000, 200, 2780),
        EntityAABB("TRAY-B", "IFCCABLECARRIERSEGMENT", 200, 0, 2950, 1200, 200, 3080),
        EntityAABB("BEAM-C", "IFCBEAM", 500, 50, 2650, 700, 150, 2900),
    ]
    rep = check_aabbs_clashes(boxes, tol_mm=2.0, top_k=5, min_vertical_gap_mm=300.0)
    assert not rep.ok
    assert rep.total_clashes == 1
    assert rep.top_clashes[0].id_a == "PIPE-A"
    assert rep.top_clashes[0].id_b == "BEAM-C"
    assert rep.top_clashes[0].overlap_mm == 100.0
    assert rep.top_clashes[0].entity_type_a == "IFCPIPESEGMENT"
    assert rep.top_clashes[0].entity_type_b == "IFCBEAM"
    assert rep.total_vertical_gap_violations == 2
    gap_pairs = {(g.id_a, g.id_b): g.detail for g in rep.top_gap_violations}
    assert "50.0 mm < 300.0 mm" in gap_pairs[("BEAM-C", "TRAY-B")]
    assert "170.0 mm < 300.0 mm" in gap_pairs[("PIPE-A", "TRAY-B")]


def test_aabb_touching_faces_and_clean_clearance_pass() -> None:
    boxes = [
        EntityAABB("A", "IFCPIPESEGMENT", 0, 0, 0, 100, 100, 100),
        EntityAABB("B", "IFCCABLECARRIERSEGMENT", 100, 0, 0, 200, 100, 100),
        EntityAABB("C", "IFCCABLECARRIERSEGMENT", 0, 0, 450, 100, 100, 550),
    ]
    rep = check_aabbs_clashes(boxes, tol_mm=2.0, min_vertical_gap_mm=300.0)
    assert rep.ok
    assert rep.total_clashes == 0
    assert rep.total_vertical_gap_violations == 0


def test_step_ifc_fallback_parser_and_clash_detection(tmp_path: Path) -> None:
    ifc = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION((''),'2;1');
FILE_NAME('t.ifc','',(''),(''),'','','');
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);
#2=IFCCARTESIANPOINT((0.,0.,0.));
#3=IFCDIRECTION((0.,0.,1.));
#4=IFCDIRECTION((1.,0.,0.));
#5=IFCAXIS2PLACEMENT3D(#2,#3,#4);
#6=IFCLOCALPLACEMENT($,#5);
#7=IFCCARTESIANPOINT((0.,0.));
#8=IFCDIRECTION((1.,0.));
#9=IFCAXIS2PLACEMENT2D(#7,#8);
#10=IFCRECTANGLEPROFILEDEF(.AREA.,$,#9,200.,200.);
#11=IFCEXTRUDEDAREASOLID(#10,#5,#3,1000.);
#12=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#11));
#13=IFCPRODUCTDEFINITIONSHAPE($,$,(#12));
#14=IFCCOLUMN('g1',$,'COL-1',$,'Column',#6,#13,$,$);
#20=IFCCARTESIANPOINT((50.,0.,500.));
#21=IFCAXIS2PLACEMENT3D(#20,#3,#4);
#22=IFCLOCALPLACEMENT($,#21);
#23=IFCRECTANGLEPROFILEDEF(.AREA.,$,#9,400.,100.);
#24=IFCEXTRUDEDAREASOLID(#23,#5,#3,100.);
#25=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#24));
#26=IFCPRODUCTDEFINITIONSHAPE($,$,(#25));
#27=IFCPIPESEGMENT('g2',$,'PIPE-1',$,'Pipe',#22,#26,$,$);
ENDSEC;
END-ISO-10303-21;
"""
    ifc_path = tmp_path / "model.ifc"
    ifc_path.write_text(ifc, encoding="utf-8")
    boxes = extract_ifc_aabbs_step(ifc_path)
    assert len(boxes) == 2
    rep = check_ifc_aabbs(ifc_path, tol_mm=2.0, top_k=5)
    assert not rep.ok
    assert rep.total_clashes == 1
    assert {rep.top_clashes[0].id_a, rep.top_clashes[0].id_b} == {"COL-1", "PIPE-1"}
    assert rep.top_clashes[0].overlap_mm == 100.0
    txt = format_cgr_counterexample(ifc_report=rep)
    assert "[CGR-ORACLE]" in txt
    assert "PIPE-1" in txt


def test_step_ifc_missing_file(tmp_path: Path) -> None:
    rep = check_ifc_aabbs(tmp_path / "missing.ifc")
    assert not rep.ok
    assert rep.parser == "missing"
    assert rep.error is not None


# ---------------------------------------------------------------------------
# 2. Generic input-citation completeness checker
# ---------------------------------------------------------------------------


def test_input_citation_completeness_and_nominal_mismatch() -> None:
    text = (
        "Summary:\n"
        "UNIT-A located at 100 ft elevation.\n"
        "UNIT-B band starts at 163.67 ft and ends at 147.54 ft.\n"
    )
    rep = check_input_citations(
        [
            {"key": "UNIT-A", "value": 100.0, "unit": "ft"},
            {"key": "UNIT-B", "value": 164.0, "unit": "ft"},
            {"key": "UNIT-C", "value": 55.0, "unit": "ft"},
        ],
        text,
        abs_tol=0.05,
        rel_tol=0.0005,
        require_exact_nominal=True,
    )
    assert not rep.ok
    assert rep.checked_count == 3
    by_key = {i.key: i.status for i in rep.issues}
    assert "UNIT-A" not in by_key
    assert by_key["UNIT-B"] == "nominal_unstated"
    assert by_key["UNIT-C"] == "missing_key"


def test_load_deliverable_text_from_zip_xlsx(tmp_path: Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Notes"
    ws.append(["item", "value"])
    ws.append(["STATION-X", 42.5])
    buf = io.BytesIO()
    wb.save(buf)

    zp = tmp_path / "bundle.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("report.md", "STATION-X is set to 42.5 m.")
        zf.writestr("data.xlsx", buf.getvalue())
    text = load_deliverable_text(zp)
    assert "STATION-X" in text
    assert "42.5" in text


# ---------------------------------------------------------------------------
# 3. Generic multi-scenario argmax governing-case cross-checker
# ---------------------------------------------------------------------------


def test_scenario_argmax_detects_wrong_governing_label() -> None:
    summary = [
        {"group_id": "G1", "governing_case": "C2", "shear_demand_kn": 500.0},
        {"group_id": "G2", "governing_case": "C3", "shear_demand_kn": 500.0},
    ]
    scenarios = [
        {"case_id": "C1", "max_shear_kn": 210.0},
        {"case_id": "C2", "max_shear_kn": 390.0},
        {"case_id": "C3", "max_shear_kn": 500.0},
    ]
    rep = check_scenario_argmax(summary, scenarios)
    assert not rep.ok
    assert rep.checked_pairs == 2
    assert len(rep.mismatches) == 1
    m = rep.mismatches[0]
    assert m.row_id == "G1"
    assert m.reported_label == "C2"
    assert m.expected_label == "C3"


def test_workbook_argmax_autodetection_in_zip(tmp_path: Path) -> None:
    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "Summary"
    ws1.append(["zone_id", "governing_scenario", "moment_demand_knm"])
    ws1.append(["Z1", "LC1", 925.5])
    ws2 = wb.create_sheet("Cases")
    ws2.append(["scenario", "max_moment_knm"])
    ws2.append(["LC1", 610.0])
    ws2.append(["LC2", 925.5])
    buf = io.BytesIO()
    wb.save(buf)

    zp = tmp_path / "pkg.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("calc.xlsx", buf.getvalue())

    rep = check_workbook_argmax(zp)
    assert not rep.ok
    assert rep.mismatches[0].reported_label == "LC1"
    assert rep.mismatches[0].expected_label == "LC2"


# ---------------------------------------------------------------------------
# 4. Control-loop upgrades: lexicographic lock, Evolution #7, no-empty-tool, visual-last
# ---------------------------------------------------------------------------


def test_optimizer_lexicographic_lock_on_g0(tmp_path: Path) -> None:
    verifier = EngineeringVerifier()
    ckpt = EarlyWriteCheckpoint(tmp_path / "ckpt")
    opt = ObjectiveOptimizer(verifier, ckpt)
    spec = {
        "task_id": "lex-test",
        "required_fields": ["summary", "quantities", "claims"],
        "constraints": [
            {"id": "c1", "metric_key": "x", "op": "<=", "limit": 10.0, "unit": "mm"},
        ],
    }
    res = opt.optimize_candidates(
        task_spec=spec,
        baseline_deliverable={
            "summary": "bad",
            "quantities": {"x": {"value": 25.0, "unit": "mm"}},
            "claims": [],
        },
        candidates=[],
        pins=[],
    )
    assert not res.baseline_g_feasible
    assert res.lexicographic_phase == "feasibility_locked"
    assert res.lock_reason is not None


def test_evolution_7_no_turn0_ifcopenshell_quickref() -> None:
    quickref = format_turn0_api_reminders(
        "Generate output/model.ifc via ifcopenshell",
        expected_deliverables=[
            ExpectedDeliverable(raw_spec="output/model.ifc", candidates=("/w/output/model.ifc",)),
        ],
        installed_packages={"ifcopenshell": "0.8.4"},
        extensions=[".ifc"],
    )
    assert "[API-QUICKREF ifcopenshell" not in quickref


@pytest.mark.asyncio
async def test_no_empty_tool_guard_rejects_late_g0_prose(tmp_path: Path) -> None:
    """Late empty-tool turns while G=0 must be rejected and re-prompted with CGR counterexample."""
    class FakeSession:
        task = {"session": "cgr-test"}
        workdir = str(tmp_path)
        instruction = "Produce a verified model."
        final_message = ""
        mcp_servers: dict[str, Any] = {}

        def time_left(self) -> float:
            return 600.0

        async def log(self, _msg: str) -> None:
            pass

        async def exec(self, _cmd: str, timeout_sec: int = 30) -> dict[str, Any]:
            return {"output": "", "exit_code": 0}

        async def finish(self, _msg: str = "") -> None:
            pass

    class FakeReply:
        def __init__(self, text: str) -> None:
            self.text = text
            self.calls: dict[str, Any] = {}
            self.finish = "stop"
            self.usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None)

        def message(self) -> dict[str, Any]:
            return {"role": "assistant", "content": self.text}

    agent = serve.Agent(
        session=FakeSession(),
        client=object(),
        model_name="fake",
        state_dir=tmp_path / "state",
        max_turns=10,
    )
    agent.expects_output = False
    agent._verified_g1_achieved = False
    agent._last_cgr_counterexample = "[CGR-ORACLE] 1 clash: (A, B, overlap=50.0mm)"

    calls = {"n": 0}

    async def fake_complete(head: str = "") -> FakeReply:
        calls["n"] += 1
        return FakeReply("Still thinking about it.")

    agent.complete = fake_complete  # type: ignore[method-assign]
    agent.turn_counter = 5  # inside final 35-turn window for max_turns=10
    await agent.run()
    steering_texts = [
        str(m.get("content", ""))
        for m in agent.messages
        if m.get("role") == "user"
    ]
    assert any("[NO-EMPTY-TOOL-GUARD]" in t for t in steering_texts)
    assert any("overlap=50.0mm" in t for t in steering_texts)


@pytest.mark.asyncio
async def test_visual_last_cap_after_g1_passes(tmp_path: Path) -> None:
    """After symbolic feasibility passes, view_image is capped at <=2 final sanity checks."""
    img = tmp_path / "shot.png"
    # Minimal valid 1x1 PNG
    img.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )

    class FakeSession:
        task = {"session": "vis-test"}
        workdir = str(tmp_path)
        instruction = ""
        final_message = ""
        mcp_servers: dict[str, Any] = {}

        async def read_file(self, path: str) -> bytes:
            return Path(path).read_bytes()

    agent = serve.Agent(
        session=FakeSession(),
        client=object(),
        model_name="fake",
        state_dir=tmp_path / "state",
        max_turns=20,
    )
    agent._verified_g1_achieved = True
    agent.visual_last_sanity_cap = 2
    agent._visual_last_sanity_calls = 2

    raw = await agent.view_image(str(img))
    data = json.loads(raw)
    assert data["ok"] is False
    assert data["error"] == "view_image_budget_exceeded"
    assert "visual_last_cap" in data["reason"]
