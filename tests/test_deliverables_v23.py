"""Tests for whitemagic-ple-harness v2.3 general-purpose upgrades."""

from __future__ import annotations

import json
import subprocess
import types
import zipfile
from pathlib import Path
from typing import Any

import pytest

import serve
from harness.deliverables import (
    PY_SMOKE_BEGIN,
    PY_SMOKE_END,
    SELF_CHECK_BEGIN,
    SELF_CHECK_END,
    build_py_smoke_run_command,
    build_self_check_command,
    extract_marker_json,
)
from tests.test_deliverables_v22 import _make_minimal_xlsx_bytes
from tests.test_protocol import _FakeChoice, _FakeChunk, _FakeDelta, _FakeUsage, _text_turn, _tool_turn
from tests.test_vision_and_pacing import _run_ws_agent


def _empty_length_turn(prompt_tokens: int, completion_tokens: int = 12) -> list[_FakeChunk]:
    return [
        _FakeChunk(
            [_FakeChoice(_FakeDelta(content=""), finish_reason="length")],
            usage=_FakeUsage(prompt_tokens, completion_tokens, 0),
        )
    ]


def _text_turn_with_usage(text: str, prompt_tokens: int) -> list[_FakeChunk]:
    return [
        _FakeChunk(
            [_FakeChoice(_FakeDelta(content=text), finish_reason="stop")],
            usage=_FakeUsage(prompt_tokens, 20, 0),
        )
    ]


def _run_container_cmd(cmd: str, cwd: Path | None = None) -> dict[str, Any]:
    proc = subprocess.run(
        cmd,
        shell=True,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_tool_result_limit_scaling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Agent._tool_result_limit scales dynamically with compact_at()."""
    fake_session = types.SimpleNamespace(
        task={"session": "limit-test"},
        workdir=str(tmp_path),
        instruction="Write output/out.json.",
        limits={},
        mcp_servers=[],
    )

    monkeypatch.setenv("COMPACT_AT_TOKENS", "22000")
    agent_22k = serve.Agent(fake_session, client=object(), model_name="gemini-4-hydrogen", state_dir=tmp_path / "s1")
    assert agent_22k.compact_at() == 22_000
    assert agent_22k._tool_result_limit() == 9_900

    monkeypatch.setenv("COMPACT_AT_TOKENS", "150000")
    agent_150k = serve.Agent(fake_session, client=object(), model_name="gemini-4-hydrogen", state_dir=tmp_path / "s2")
    assert agent_150k._tool_result_limit() == 30_000

    monkeypatch.setenv("COMPACT_AT_TOKENS", "10000")
    agent_10k = serve.Agent(fake_session, client=object(), model_name="gemini-4-hydrogen", state_dir=tmp_path / "s3")
    assert agent_10k._tool_result_limit() == 8_000


@pytest.mark.asyncio
async def test_compaction_on_empty_tools_and_top_of_turn_with_scaled_bash_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify scaled bash clipping, pre-retry compaction on tools=[]/length, and top-of-turn compaction."""
    monkeypatch.setenv("COMPACT_AT_TOKENS", "22000")
    workdir = tmp_path / "app"
    workdir.mkdir()
    (workdir / "output").mkdir()

    # 3 bash turns each printing 20,000 chars -> clipped to ~9,900 chars (~2,475 tok each)
    # Turn 4: tools=[] with finish_reason="length" and prompt_tokens=25000 (> 22000) ->
    # MUST compact BEFORE injecting steering/retry message!
    # Turn 5: writes output/out.json; Turn 6: finishes.
    big_cmd = "python3 -c \"print('X' * 20000)\""
    turns = [
        _tool_turn("b1", "bash", {"command": big_cmd}),
        _tool_turn("b2", "bash", {"command": big_cmd}),
        _tool_turn("b3", "bash", {"command": big_cmd}),
        _empty_length_turn(prompt_tokens=25_000),
        _tool_turn("w1", "write_file", {"path": "output/out.json", "content": '{"ok": true}\n'}),
        _text_turn("Completed output/out.json."),
    ]
    fake_client, frames, agent = await _run_ws_agent(
        workdir,
        tmp_path / "state",
        turns,
        instruction="Produce output/out.json.",
        max_turns=10,
    )
    assert any(f.get("type") == "done" for f in frames)

    # Turn 2 saw clipped Turn-1 bash output (~9,900 chars, well below 30,000)
    turn2_tool_msg = [
        m["content"] for m in fake_client.chat.completions.calls[1]["messages"] if m.get("role") == "tool"
    ][0]
    assert len(turn2_tool_msg) < 10_200
    assert "characters cut" in turn2_tool_msg

    # Turn 5 (after Turn 4 tools=[] / finish="length" with prompt_tokens=25000) MUST see compacted earlier tool results!
    turn5_tool_msgs = [
        m["content"] for m in fake_client.chat.completions.calls[4]["messages"] if m.get("role") == "tool"
    ]
    assert any("removed to save context" in c for c in turn5_tool_msgs)

    # Also directly verify top-of-turn compaction runs BEFORE complete() when prompt_tokens > compact_at()
    # (e.g., if a large unread tool result pushed estimate_prompt_tokens() past compact_at() right before complete).
    agent.messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "A" * 5_000},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "B" * 5_000},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c3", "content": "C" * 5_000},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "next"},
    ]
    agent.compact_at_tokens = 2_000
    agent.prompt_tokens = 0
    compacted = await agent._maybe_compact_proactively()
    assert compacted is True
    assert any("removed to save context" in m["content"] for m in agent.messages if m["role"] == "tool")


def test_xlsx_and_zip_completeness_checks(tmp_path: Path) -> None:
    """Verify multi-sheet empty sheet, 1-row skeleton, sparse Register, and ZIP <400B .md/.txt checks."""
    # 1. Multi-sheet XLSX with an empty/header-only sheet
    empty_sheet_xlsx = tmp_path / "empty_sheet.xlsx"
    empty_sheet_xlsx.write_bytes(
        _make_minimal_xlsx_bytes({
            "Summary": [["Metric", "Val"], ["A", 1], ["B", 2], ["C", 3]],
            "Wind_Loads": [["Zone", "Pressure"]],
            "Shear_Check": [["Wall", "DC"], ["W1", 0.5], ["W2", 0.6], ["W3", 0.7]],
        })
    )
    out_empty = _run_container_cmd(build_self_check_command([str(empty_sheet_xlsx)]))
    parsed_empty = extract_marker_json(out_empty, SELF_CHECK_BEGIN, SELF_CHECK_END)
    assert parsed_empty is not None
    assert parsed_empty["files"][str(empty_sheet_xlsx)]["empty_sheets"] == ["Wind_Loads"]
    assert any("empty/header-only" in iss and "Wind_Loads" in iss for iss in parsed_empty["critical_issues"])

    # 2. 1-row skeleton workbook (e.g., 9 sheets each with 1 dummy row)
    skeleton_xlsx = tmp_path / "skeleton.xlsx"
    skeleton_xlsx.write_bytes(
        _make_minimal_xlsx_bytes({
            f"Sheet_{i}": [["Col1", "Col2"], [f"R{i}", i]]
            for i in range(1, 10)
        })
    )
    out_skel = _run_container_cmd(build_self_check_command([str(skeleton_xlsx)]))
    parsed_skel = extract_marker_json(out_skel, SELF_CHECK_BEGIN, SELF_CHECK_END)
    assert parsed_skel is not None
    assert any("placeholder stubs" in iss and "9/9" in iss for iss in parsed_skel["critical_issues"])

    # 3. Sparse Register / Schedule sheet (< 3 data rows) even when other sheets are full
    sparse_reg_xlsx = tmp_path / "sparse_reg.xlsx"
    sparse_reg_xlsx.write_bytes(
        _make_minimal_xlsx_bytes({
            "Calculations": [["Item", "Val"], ["A", 1], ["B", 2], ["C", 3], ["D", 4]],
            "Summary": [["Item", "Val"], ["X", 10], ["Y", 20], ["Z", 30]],
            "Constraint_Register": [["ID", "Desc"], ["C1", "One row only"]],
        })
    )
    out_reg = _run_container_cmd(build_self_check_command([str(sparse_reg_xlsx)]))
    parsed_reg = extract_marker_json(out_reg, SELF_CHECK_BEGIN, SELF_CHECK_END)
    assert parsed_reg is not None
    assert any("Constraint_Register" in iss and "1 data row" in iss for iss in parsed_reg["critical_issues"])

    # 4. Fully populated multi-sheet XLSX passes cleanly
    full_xlsx = tmp_path / "full.xlsx"
    full_xlsx.write_bytes(
        _make_minimal_xlsx_bytes({
            "Summary": [["K", "V"], ["A", 1], ["B", 2], ["C", 3]],
            "Constraint_Register": [["ID", "Rule"]] + [[f"C{i}", f"clause {i} applies"] for i in range(1, 9)],
            "Schedule": [["Mark", "Size"], ["S1", "10"], ["S2", "20"], ["S3", "30"]],
        })
    )
    out_full = _run_container_cmd(build_self_check_command([str(full_xlsx)]))
    parsed_full = extract_marker_json(out_full, SELF_CHECK_BEGIN, SELF_CHECK_END)
    assert parsed_full is not None
    assert parsed_full["critical_issues"] == []

    # 5. ZIP with stub <400B design_basis.md vs tiny metadata manifest.txt
    stub_zip = tmp_path / "stub_report.zip"
    with zipfile.ZipFile(stub_zip, "w") as zf:
        zf.writestr("calc.xlsx", full_xlsx.read_bytes())
        zf.writestr("design_basis.md", "# Design Basis\nShort stub 209 bytes.\n")
        zf.writestr("manifest.txt", "version=1.0\n")
    out_zip = _run_container_cmd(build_self_check_command([str(stub_zip)]))
    parsed_zip = extract_marker_json(out_zip, SELF_CHECK_BEGIN, SELF_CHECK_END)
    assert parsed_zip is not None
    assert any("design_basis.md" in iss and "stub" in iss for iss in parsed_zip["critical_issues"])
    assert not any("manifest.txt" in iss for iss in parsed_zip["critical_issues"])


@pytest.mark.asyncio
async def test_midrun_self_check_fires_immediately_on_deliverable_creation(tmp_path: Path) -> None:
    """Verify mid-run self-check triggers right after write_file (Turn 1) AND >=Turn 15 bash, separate from pre-finish."""
    # Part A: Turn 1 write_file creating placement-only IFC triggers [OUTPUT-SELF-CHECK (mid-run)] on Turn 2
    workdir_a = tmp_path / "midrun_ifc"
    (workdir_a / "output").mkdir(parents=True)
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
    turns_a = [
        _tool_turn("w1", "write_file", {"path": "output/model.ifc", "content": bad_ifc}),
        # Try finishing immediately without fixing -> pre-finish [OUTPUT-SELF-CHECK] must STILL fire too!
        _text_turn("Claiming done prematurely."),
        _tool_turn("w2", "write_file", {"path": "output/model.ifc", "content": good_ifc}),
        _text_turn("Fixed IFC4 model with 3D pipe geometry."),
    ]
    client_a, frames_a, agent_a = await _run_ws_agent(
        workdir_a,
        tmp_path / "state_a",
        turns_a,
        instruction="Route MEP pipes and save output/model.ifc.",
        max_turns=50,
    )
    assert any(f.get("type") == "done" for f in frames_a)
    turn2_msgs = json.dumps(client_a.chat.completions.calls[1]["messages"])
    assert "[OUTPUT-SELF-CHECK (mid-run)]" in turn2_msgs
    assert "zero 3D geometry" in turn2_msgs or "IfcShapeRepresentation" in turn2_msgs
    # Pre-finish self-check also fired independently on Turn 2's premature finish attempt
    turn3_msgs = json.dumps(client_a.chat.completions.calls[2]["messages"])
    assert "[OUTPUT-SELF-CHECK]" in turn3_msgs
    assert agent_a._midrun_self_check_nudges == 1
    assert agent_a._self_check_nudges == 1

    # Part B: bash on Turn 15 creating a ZIP with stub <400B .md triggers [OUTPUT-SELF-CHECK (mid-run)] on Turn 16
    workdir_b = tmp_path / "midrun_bash"
    (workdir_b / "output").mkdir(parents=True)
    make_bad_zip = (
        "python3 -c \"import zipfile; "
        "zf=zipfile.ZipFile('output/submission.zip','w'); "
        "zf.writestr('design_basis.md','# Stub\\nToo short.\\n'); zf.close()\""
    )
    make_good_zip = (
        "python3 -c \"import zipfile; "
        "zf=zipfile.ZipFile('output/submission.zip','w'); "
        "zf.writestr('design_basis.md','# Full Design Basis\\n' + ('Detailed calculations. ' * 30)); zf.close()\""
    )
    turns_b = (
        [_tool_turn(f"b{i}", "bash", {"command": "echo work"}) for i in range(1, 15)]
        + [_tool_turn("b15", "bash", {"command": make_bad_zip})]
        + [_tool_turn("b16", "bash", {"command": make_good_zip})]
        + [_text_turn("Populated full design_basis.md in output/submission.zip.")]
    )
    client_b, frames_b, _ = await _run_ws_agent(
        workdir_b,
        tmp_path / "state_b",
        turns_b,
        instruction="Produce output/submission.zip.",
        max_turns=50,
    )
    assert any(f.get("type") == "done" for f in frames_b)
    turn16_msgs = json.dumps(client_b.chat.completions.calls[15]["messages"])
    assert "[OUTPUT-SELF-CHECK (mid-run)]" in turn16_msgs
    assert "design_basis.md" in turn16_msgs


@pytest.mark.asyncio
async def test_runnable_py_auto_snapshot_and_finish_rollback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify .py auto-snapshot on exit-0 bash run, pre-finish traceback rejection, and finish() rollback."""
    # Case A: Final-turn edit breaks output/solution.py and hits MAX_TURNS -> finish() restores runnable v1!
    workdir_a = tmp_path / "py_rollback"
    (workdir_a / "output").mkdir(parents=True)
    good_py = (
        "import pathlib, sys\n"
        "out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path('output')\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'model.txt').write_text('RUNNABLE_V1\\n', encoding='utf-8')\n"
    )
    broken_py = (
        "import pathlib, sys\n"
        "raise AttributeError(\"'IFC4.IfcBuildingElementProxy' has no attribute 'ContainsElements'\")\n"
    )
    turns_a = [
        _tool_turn("w1", "write_file", {"path": "output/solution.py", "content": good_py}),
        _tool_turn("b2", "bash", {"command": "python3 output/solution.py /tmp/wm_test_v1"}),
        # Turn 3 of 5 (5 - 3 = 2 <= 3) edits output/solution.py with runtime bug
        _tool_turn("w3", "write_file", {"path": "output/solution.py", "content": broken_py}),
        # Turns 4..6 hit MAX_TURNS=5 without fixing or running output/solution.py
        _tool_turn("b4", "bash", {"command": "echo still working"}),
        _tool_turn("b5", "bash", {"command": "echo hitting max turns"}),
        _tool_turn("b6", "bash", {"command": "echo extra"}),
        _text_turn("Final summary at MAX_TURNS."),
    ]
    client_a, frames_a, agent_a = await _run_ws_agent(
        workdir_a,
        tmp_path / "state_a",
        turns_a,
        instruction="Write runnable output/solution.py.",
        max_turns=5,
    )
    assert any(f.get("type") == "done" for f in frames_a)
    sol_path = workdir_a / "output" / "solution.py"
    # Rolled back on disk to good_py!
    assert sol_path.read_text(encoding="utf-8") == good_py
    assert str(sol_path) in agent_a._last_runnable_py
    # Near-MAX_TURNS warning appeared on Turn 3 write_file result
    turn4_msgs = json.dumps(client_a.chat.completions.calls[3]["messages"])
    assert "before MAX_TURNS" in turn4_msgs
    # Rollback logged to stderr
    assert "ROLLBACK" in capsys.readouterr().err

    # Case B: Pre-finish smoke check rejects broken dirty .py with exact traceback when turns remain
    workdir_b = tmp_path / "py_prefinish"
    (workdir_b / "output").mkdir(parents=True)
    turns_b = [
        _tool_turn("w1", "write_file", {"path": "output/solution.py", "content": broken_py}),
        _text_turn("Claiming done without testing output/solution.py."),
        _tool_turn("w3", "write_file", {"path": "output/solution.py", "content": good_py}),
        _text_turn("Fixed output/solution.py and verified."),
    ]
    client_b, frames_b, _ = await _run_ws_agent(
        workdir_b,
        tmp_path / "state_b",
        turns_b,
        instruction="Write runnable output/solution.py.",
        max_turns=10,
    )
    assert any(f.get("type") == "done" for f in frames_b)
    rejected_msgs = json.dumps(client_b.chat.completions.calls[2]["messages"])
    assert "[OUTPUT-SELF-CHECK]" in rejected_msgs
    assert "ContainsElements" in rejected_msgs
    assert (workdir_b / "output" / "solution.py").read_text(encoding="utf-8") == good_py

    # Direct check of build_py_smoke_run_command
    smoke_out = _run_container_cmd(build_py_smoke_run_command(str(workdir_b / "output" / "solution.py")), cwd=workdir_b)
    smoke_json = extract_marker_json(smoke_out, PY_SMOKE_BEGIN, PY_SMOKE_END)
    assert smoke_json is not None and smoke_json["ok"] is True
