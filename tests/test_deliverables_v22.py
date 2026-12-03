"""Tests for whitemagic-ple-harness v2.2 general-purpose upgrades."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

import serve
from harness.deliverables import (
    detect_binary_read_rejection,
    extract_expected_deliverables,
    extract_project_roots,
    is_deliverable_path,
)
from tests.test_protocol import _text_turn, _tool_turn
from tests.test_vision_and_pacing import _make_image_bytes, _run_ws_agent


def _make_minimal_xlsx_bytes(sheet_rows: dict[str, list[list[Any]]]) -> bytes:
    """Create a valid XLSX workbook using openpyxl when available, else minimal zip XML."""
    try:
        import openpyxl  # type: ignore[import-not-found]

        wb = openpyxl.Workbook()
        first = True
        for name, rows in sheet_rows.items():
            ws = wb.active if first else wb.create_sheet(title=name)
            if first:
                ws.title = name
                first = False
            for r in rows:
                ws.append(r)
        buf = io.BytesIO()
        wb.save(buf)
        return buf.getvalue()
    except ImportError:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            sheets_xml = "".join(
                f'<sheet name="{name}" sheetId="{idx}" r:id="rId{idx}"/>'
                for idx, name in enumerate(sheet_rows, start=1)
            )
            zf.writestr(
                "xl/workbook.xml",
                '<?xml version="1.0"?><workbook xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                f"<sheets>{sheets_xml}</sheets></workbook>",
            )
            for idx, (name, rows) in enumerate(sheet_rows.items(), start=1):
                cells_xml = "".join(
                    f'<row r="{ri}">'
                    + "".join(
                        f'<c r="A{ri}" t="inlineStr"><is><t>{v}</t></is></c>'
                        for v in row
                        if v is not None
                    )
                    + "</row>"
                    for ri, row in enumerate(rows, start=1)
                )
                zf.writestr(
                    f"xl/worksheets/sheet{idx}.xml",
                    f'<?xml version="1.0"?><worksheet><sheetData>{cells_xml}</sheetData></worksheet>',
                )
        return buf.getvalue()


def test_extract_project_roots_and_expected_deliverables() -> None:
    instruction = (
        "Inspect /filesystem/wind-diaphragm/input/specs.pdf and "
        "produce `output/submission.zip` and output/*.xlsx under /filesystem/wind-diaphragm."
    )
    roots = extract_project_roots(instruction, "/app")
    assert "/app" in roots
    assert "/filesystem/wind-diaphragm" in roots

    expected, expects_output = extract_expected_deliverables(instruction, "/app", project_roots=roots)
    assert expects_output is True
    specs = {e.raw_spec: e for e in expected}
    assert "output/submission.zip" in specs
    assert "/app/output/submission.zip" in specs["output/submission.zip"].candidates
    assert "/filesystem/wind-diaphragm/output/submission.zip" in specs["output/submission.zip"].candidates
    assert "output/*.xlsx" in specs
    assert specs["output/*.xlsx"].is_glob is True


def test_is_deliverable_path_ignores_scratch_scripts_when_output_expected() -> None:
    instruction = "Compute results and save output/submission.zip."
    roots = extract_project_roots(instruction, "/app")
    expected, expects_output = extract_expected_deliverables(instruction, "/app", roots)

    assert is_deliverable_path("extract_pdf.py", "/app/extract_pdf.py", "/app", expected, expects_output) is False
    assert is_deliverable_path("/tmp/helper.py", "/tmp/helper.py", "/app", expected, expects_output) is False
    assert is_deliverable_path("output/submission.zip", "/app/output/submission.zip", "/app", expected, expects_output) is True
    assert is_deliverable_path("output/draft.json", "/app/output/draft.json", "/app", expected, expects_output) is True

    # When no output/ path is requested (e.g. out.json in root), workdir writes still count
    exp_none, out_none = extract_expected_deliverables("Write out.json.", "/app")
    assert out_none is False
    assert is_deliverable_path("out.json", "/app/out.json", "/app", exp_none, out_none) is True


def test_binary_read_rejection_unit() -> None:
    pdf_msg = detect_binary_read_rejection("/app/input/spec.pdf", b"%PDF-1.4\n1 0 obj\n")
    assert pdf_msg is not None
    assert "is a binary file" in pdf_msg
    assert "bash" in pdf_msg

    xlsx_msg = detect_binary_read_rejection("/app/data/calc.xlsx", b"PK\x03\x04fake")
    assert xlsx_msg is not None
    assert "is a binary file" in xlsx_msg

    zip_ext_msg = detect_binary_read_rejection("/app/out.zip", b"not-even-pk-bytes")
    assert zip_ext_msg is not None
    assert "is a binary file" in zip_ext_msg

    ole_msg = detect_binary_read_rejection("/app/legacy.xls", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")
    assert ole_msg is not None
    assert "is a binary file" in ole_msg

    assert detect_binary_read_rejection("/app/notes.txt", b"Plain engineering notes\n") is None


@pytest.mark.asyncio
async def test_turn0_manifest_baseline_and_binary_read_guard(tmp_path: Path) -> None:
    """Verify Turn-0 manifest inventories multi-format files, captures output starter baseline, and blocks binary read_file."""
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    proj_dir = tmp_path / "filesystem" / "roof_task"
    (proj_dir / "input").mkdir(parents=True)
    (proj_dir / "templates").mkdir(parents=True)
    (proj_dir / "output").mkdir(parents=True)

    (proj_dir / "input" / "spec.pdf").write_bytes(
        b"%PDF-1.4\n1 0 obj << /Type /Page >> endobj\n2 0 obj << /Type /Page >> endobj\n"
    )
    (proj_dir / "templates" / "calc.xlsx").write_bytes(
        _make_minimal_xlsx_bytes({"Loads": [["Zone", "Pressure_psf"], ["Corner", 42.5]]})
    )
    (proj_dir / "input" / "plan.dxf").write_text(
        "0\nSECTION\n2\nENTITIES\n0\nLINE\n8\nWALLS\n0\nLWPOLYLINE\n8\nROOF\n0\nENDSEC\n",
        encoding="utf-8",
    )
    with zipfile.ZipFile(proj_dir / "input" / "refs.zip", "w") as zf:
        zf.writestr("readme.txt", "design reference")
    (proj_dir / "input" / "detail.png").write_bytes(_make_image_bytes(640, 480, "PNG"))
    (proj_dir / "input" / "existing.ifc").write_text(
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1=IFCPROJECT('0',$,'P',$,$,$,$,$,$);\nENDSEC;\nEND-ISO-10303-21;\n",
        encoding="utf-8",
    )
    starter_stub = "# starter stub\nprint('todo')\n"
    (proj_dir / "output" / "solution.py").write_text(starter_stub, encoding="utf-8")

    instruction = (
        f"Inspect files in {proj_dir} and edit {proj_dir}/output/solution.py to solve the task."
    )

    turns = [
        _tool_turn("r_pdf", "read_file", {"path": str(proj_dir / "input" / "spec.pdf")}),
        _tool_turn("r_xlsx", "read_file", {"path": str(proj_dir / "templates" / "calc.xlsx")}),
        _tool_turn("r_png", "read_file", {"path": str(proj_dir / "input" / "detail.png")}),
        # First finish attempt should be rejected because output/solution.py is untouched starter stub!
        _text_turn("Claiming done without editing starter stub."),
        # Now edit output/solution.py and finish cleanly
        _tool_turn(
            "w_sol",
            "write_file",
            {"path": str(proj_dir / "output" / "solution.py"), "content": "print('solved v2.2')\n"},
        ),
        _text_turn("Updated output/solution.py and verified."),
    ]

    fake_client, frames, agent = await _run_ws_agent(
        workdir,
        tmp_path / "state",
        turns,
        instruction=instruction,
        max_turns=20,
    )
    assert any(f.get("type") == "done" for f in frames)

    # Check Turn-0 manifest was injected into initial user message and recorded in waterfall
    turn1_user = fake_client.chat.completions.calls[0]["messages"][1]["content"]
    assert "## AUTO-WORKSPACE MANIFEST (Turn 0)" in turn1_user
    assert "[HIGHLIGHT] input/spec.pdf" in turn1_user
    assert "templates/calc.xlsx" in turn1_user
    assert "Loads" in turn1_user
    assert "WALLS" in turn1_user or "LINE" in turn1_user
    assert "refs.zip" in turn1_user
    assert "640x480" in turn1_user
    assert "IFC4" in turn1_user
    assert len(agent.turn0_manifest) <= 11_500
    assert str(proj_dir / "output" / "solution.py") in agent.turn0_output_baselines
    assert any(s.kind == "manifest" for s in agent.waterfall.list_spans())

    # Check binary read_file guards triggered on PDF and XLSX while PNG still auto-attached!
    all_tool_msgs = [
        m["content"]
        for m in fake_client.chat.completions.calls[3]["messages"]
        if m.get("role") == "tool"
    ]
    assert "is a binary file" in all_tool_msgs[0]
    assert "do NOT call read_file on binary/document" in all_tool_msgs[0]
    assert "is a binary file" in all_tool_msgs[1]
    assert "image/png" in all_tool_msgs[2]

    # Check untouched Turn-0 starter stub triggered [DELIVERABLE-MISSING] rejection
    rejected_msgs = json.dumps(fake_client.chat.completions.calls[4]["messages"])
    assert "[DELIVERABLE-MISSING]" in rejected_msgs
    assert "unmodified Turn-0 starter stub" in rejected_msgs


@pytest.mark.asyncio
async def test_scratch_script_does_not_silence_phase_gate_or_critical_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Writing scratch script outside output/ must NOT set has_deliverable_write; Turn 40 & 95 must catch missing output/."""
    monkeypatch.setenv("MAX_TURNS", "100")
    workdir = tmp_path / "app"
    workdir.mkdir()
    (workdir / "output").mkdir()

    instruction = "Extract data and write final deliverable to output/submission.zip."

    # Turn 1 writes a scratch helper script; Turns 2..95 run bash without creating output/submission.zip;
    # Turn 96 attempts tools=[] -> rejected by [DELIVERABLE-MISSING]; Turn 97 writes valid output/submission.zip; Turn 98 finishes.
    turns: list[Any] = [
        _tool_turn("w_scratch", "write_file", {"path": "extract_helper.py", "content": "print('helper')\n"}),
    ]
    turns.extend(_tool_turn(f"b{i}", "bash", {"command": "echo exploring"}) for i in range(2, 96))
    turns.append(_text_turn("Hallucinated output/submission.zip without writing it."))
    # Write real valid zip via python3 in bash on Turn 97
    make_zip_cmd = (
        "python3 -c \"import zipfile; "
        "zf=zipfile.ZipFile('output/submission.zip','w'); "
        "zf.writestr('summary.json','{\\\"ok\\\":true}'); zf.close()\""
    )
    turns.append(_tool_turn("b_zip", "bash", {"command": make_zip_cmd}))
    turns.append(_text_turn("Created output/submission.zip cleanly."))

    fake_client, frames, agent = await _run_ws_agent(
        workdir,
        tmp_path / "state",
        turns,
        instruction=instruction,
    )
    assert any(f.get("type") == "done" for f in frames)

    # Scratch script write on Turn 1 must NOT have silenced Turn 10/40/95 nudges
    turn40_text = json.dumps(fake_client.chat.completions.calls[39]["messages"])
    assert "[PHASE-GATE]" in turn40_text
    assert "output/submission.zip" in turn40_text

    # Turn 95 (wrap_turn = 95) must emit [CRITICAL-DELIVERABLE-MISSING] instead of [WRAP-UP]!
    turn95_msgs = fake_client.chat.completions.calls[94]["messages"]
    turn95_text = json.dumps(turn95_msgs)
    assert "[CRITICAL-DELIVERABLE-MISSING]" in turn95_text
    assert "[WRAP-UP]" not in turn95_text

    # Turn 96 tools=[] hallucination must be rejected by [DELIVERABLE-MISSING]
    turn97_text = json.dumps(fake_client.chat.completions.calls[96]["messages"])
    assert "[DELIVERABLE-MISSING]" in turn97_text
    assert (workdir / "output" / "submission.zip").is_file()


@pytest.mark.asyncio
async def test_output_self_check_catches_bad_zip_xlsx_and_ifc_zero_geometry(tmp_path: Path) -> None:
    """Verify general-purpose output self-check catches corrupt/empty ZIP+XLSX and IFC placement-only zero-geometry."""
    import base64 as _b64

    # Case A: ZIP created during session containing a header-only XLSX with #DIV/0! error and 0-byte file
    workdir_a = tmp_path / "case_a"
    (workdir_a / "output").mkdir(parents=True)
    bad_xlsx = _make_minimal_xlsx_bytes({"Summary": [["Metric", "Val"], ["Ratio", "#DIV/0!"]]})
    good_xlsx = _make_minimal_xlsx_bytes({"Summary": [["Metric", "Val"], ["Ratio", 0.75]]})
    make_bad_zip_cmd = (
        "python3 -c \"import base64, zipfile; "
        f"data=base64.b64decode({_b64.b64encode(bad_xlsx).decode()!r}); "
        "zf=zipfile.ZipFile('output/submission.zip','w'); "
        "zf.writestr('calc.xlsx', data); zf.writestr('empty.txt', ''); zf.close()\""
    )
    fix_zip_cmd = (
        "python3 -c \"import base64, zipfile; "
        f"data=base64.b64decode({_b64.b64encode(good_xlsx).decode()!r}); "
        "zf=zipfile.ZipFile('output/submission.zip','w'); "
        "zf.writestr('calc.xlsx', data); zf.close()\""
    )

    turns_a = [
        _tool_turn("b_bad", "bash", {"command": make_bad_zip_cmd}),
        _text_turn("Done with submission.zip."),
        _tool_turn("b_fix", "bash", {"command": fix_zip_cmd}),
        _text_turn("Fixed submission.zip and verified."),
    ]
    client_a, frames_a, _ = await _run_ws_agent(
        workdir_a,
        tmp_path / "state_a",
        turns_a,
        instruction="Write output/submission.zip.",
        max_turns=10,
    )
    assert any(f.get("type") == "done" for f in frames_a)
    nudge_a = json.dumps(client_a.chat.completions.calls[2]["messages"])
    assert "[OUTPUT-SELF-CHECK]" in nudge_a
    assert "0-byte zip member" in nudge_a or "#DIV/0!" in nudge_a

    # Case B: IFC placement-only / zero-geometry IfcBuildingElementProxy caught by self-check
    workdir_b = tmp_path / "case_b"
    (workdir_b / "output").mkdir(parents=True)
    bad_ifc = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#1=IFCPROJECT('0',$,'P',$,$,$,$,$,$);\n"
        "#2=IFCBUILDINGELEMENTPROXY('1',$,'Seg1',$,$,$,$,$,$);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    good_ifc = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#1=IFCPROJECT('0',$,'P',$,$,$,$,$,$);\n"
        "#2=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#3));\n"
        "#3=IFCEXTRUDEDAREASOLID(#4,$,$,1000.);\n"
        "#5=IFCPIPESEGMENT('1',$,'Pipe1',$,$,$,#6,$,$);\n"
        "#6=IFCPRODUCTDEFINITIONSHAPE($,$,(#2));\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    make_bad_ifc_cmd = (
        "python3 -c \"import base64, pathlib; "
        "pathlib.Path('output/solution.py').write_text('print(1)'); "
        f"pathlib.Path('output/model.ifc').write_bytes(base64.b64decode({_b64.b64encode(bad_ifc.encode()).decode()!r}))\""
    )
    fix_ifc_cmd = (
        "python3 -c \"import base64, pathlib; "
        f"pathlib.Path('output/model.ifc').write_bytes(base64.b64decode({_b64.b64encode(good_ifc.encode()).decode()!r}))\""
    )
    good_deliv = {
        "summary": "MEP pipe routing",
        "quantities": {"routed_length": {"value": 1000.0, "unit": "mm"}},
        "claims": [{"id": "C1", "clause": "IFC4", "metric_key": "routed_length", "value": 1000.0, "unit": "mm"}],
    }
    turns_b = [
        _tool_turn("b_bad_ifc", "bash", {"command": make_bad_ifc_cmd}),
        _tool_turn(
            "v_bad",
            "verify_and_checkpoint",
            {"deliverable": good_deliv, "deliverable_files": ["output/model.ifc"]},
        ),
        _text_turn("Finished MEP routing in output/solution.py and output/model.ifc."),
        _tool_turn("b_ifc", "bash", {"command": fix_ifc_cmd}),
        _tool_turn(
            "v_good",
            "verify_and_checkpoint",
            {"deliverable": good_deliv, "deliverable_files": ["output/model.ifc"]},
        ),
        _text_turn("Fixed IFC4 3D geometry with IfcPipeSegment."),
    ]
    client_b, frames_b, _ = await _run_ws_agent(
        workdir_b,
        tmp_path / "state_b",
        turns_b,
        instruction="Route MEP pipes and save output/solution.py and output/model.ifc.",
        max_turns=12,
    )
    assert any(f.get("type") == "done" for f in frames_b)
    # verify_and_checkpoint on bad IFC must fail G=0 with [OUTPUT-SELF-CHECK] in file_errors
    v_bad_tool_msg = [
        m["content"]
        for m in client_b.chat.completions.calls[2]["messages"]
        if m.get("role") == "tool"
    ][-1]
    assert '"G": 0' in v_bad_tool_msg
    assert "[OUTPUT-SELF-CHECK]" in v_bad_tool_msg

    # Pre-finish self-check also catches bad IFC when tools=[] is attempted
    nudge_b = json.dumps(client_b.chat.completions.calls[3]["messages"])
    assert "[OUTPUT-SELF-CHECK]" in nudge_b
    assert "3D geometry" in nudge_b or "IfcShapeRepresentation" in nudge_b

    # verify_and_checkpoint on good IFC must pass G=1
    v_good_tool_msg = [
        m["content"]
        for m in client_b.chat.completions.calls[5]["messages"]
        if m.get("role") == "tool"
    ][-1]
    assert '"G": 1' in v_good_tool_msg
