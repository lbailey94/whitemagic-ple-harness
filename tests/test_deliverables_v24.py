"""Tests for whitemagic-ple-harness v2.4 mechanical fixes and NOOA active-turn guard."""

from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import pytest

import serve
from harness.deliverables import (
    CHECK_BEGIN,
    CHECK_END,
    build_disk_check_command,
    extract_expected_deliverables,
    extract_marker_json,
    extract_project_roots,
    is_deliverable_path,
)
from tests.test_protocol import _text_turn, _tool_turn
from tests.test_vision_and_pacing import _run_ws_agent


def test_wind_diaphragm_nested_task_root_anchoring_unit(tmp_path: Path) -> None:
    """Nested task root inside workdir drops shallower parent and flags stray workdir/output files."""
    fs_root = tmp_path / "filesystem"
    task_root = fs_root / "final_batch4__structural_task5_wind_diaphragm_shear__blind"
    (fs_root / "output").mkdir(parents=True)
    (task_root / "input").mkdir(parents=True)
    (task_root / "output").mkdir(parents=True)

    instruction = (
        f"You are working in {task_root}. "
        f"Inspect {task_root}/input/specs.pdf and write your deliverable to "
        f"{task_root}/output/submission.zip. "
        "Write a first COMPLETE version of output/submission.zip."
    )

    roots = extract_project_roots(instruction, str(fs_root))
    assert roots == [str(task_root)]
    assert str(fs_root) not in roots

    expected, expects_output = extract_expected_deliverables(
        instruction, str(fs_root), project_roots=roots
    )
    assert expects_output is True
    assert len(expected) == 1
    assert expected[0].candidates == (f"{task_root}/output/submission.zip",)
    assert f"{fs_root}/output/submission.zip" not in expected[0].candidates

    assert (
        is_deliverable_path(
            "output/submission.zip",
            f"{fs_root}/output/submission.zip",
            str(fs_root),
            expected,
            expects_output,
        )
        is False
    )
    assert (
        is_deliverable_path(
            f"{task_root}/output/submission.zip",
            f"{task_root}/output/submission.zip",
            str(fs_root),
            expected,
            expects_output,
        )
        is True
    )
    assert (
        is_deliverable_path(
            f"{task_root}/output/notes.md",
            f"{task_root}/output/notes.md",
            str(fs_root),
            expected,
            expects_output,
        )
        is True
    )

    # Write a stray file in parent workdir/output/submission.zip -> must NOT satisfy check!
    stray_zip = fs_root / "output" / "submission.zip"
    with zipfile.ZipFile(stray_zip, "w") as zf:
        zf.writestr("calc.txt", "wrong dir")

    cmd = build_disk_check_command(
        roots, expected, baselines={}, expects_output=expects_output, workdir=str(fs_root)
    )
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    parsed = extract_marker_json(proc.stdout, CHECK_BEGIN, CHECK_END)
    assert parsed is not None
    assert parsed["all_satisfied"] is False
    assert parsed["expected_results"][0]["satisfied"] is False
    assert any(sf["path"] == str(stray_zip) for sf in parsed["stray_files"])

    hint = serve.Agent._format_missing_deliverables(parsed)
    assert "STRAY FILE DETECTED" in hint
    assert str(stray_zip) in hint
    assert f"{task_root}/output/submission.zip" in hint


@pytest.mark.asyncio
async def test_wind_diaphragm_path_anchor_e2e_rejects_stray_accepts_anchored(tmp_path: Path) -> None:
    """E2E: Turn-0 injects [PATH-ANCHOR], rejects stray parent output/, accepts anchored task output/."""
    fs_root = tmp_path / "filesystem"
    task_root = fs_root / "final_batch4__structural_task5_wind_diaphragm_shear__blind"
    (task_root / "input").mkdir(parents=True)
    (task_root / "output").mkdir(parents=True)
    (task_root / "input" / "notes.txt").write_text("wind diaphragm shear specs\n", encoding="utf-8")

    instruction = (
        f"You are working in {task_root}. "
        f"Write your deliverable to {task_root}/output/submission.zip. "
        "Write a first COMPLETE version of output/submission.zip."
    )

    make_stray_zip = (
        "python3 -c \"import pathlib, zipfile; "
        "pathlib.Path('output').mkdir(exist_ok=True); "
        "zf=zipfile.ZipFile('output/submission.zip','w'); "
        "zf.writestr('summary.json','{\\\"stray\\\":true}'); zf.close()\""
    )
    make_anchored_zip = (
        f"python3 -c \"import zipfile; "
        f"zf=zipfile.ZipFile('{task_root}/output/submission.zip','w'); "
        f"zf.writestr('summary.json','{{\\\"anchored\\\":true}}'); zf.close()\""
    )

    turns = [
        _tool_turn("b_stray", "bash", {"command": make_stray_zip}),
        _text_turn("Claiming submission.zip is ready."),
        _tool_turn("b_real", "bash", {"command": make_anchored_zip}),
        _text_turn("Wrote anchored submission.zip cleanly."),
    ]

    fake_client, frames, agent = await _run_ws_agent(
        fs_root,
        tmp_path / "state",
        turns,
        instruction=instruction,
        max_turns=10,
    )
    assert any(f.get("type") == "done" for f in frames)
    assert agent.project_roots == [str(task_root)]

    # Turn-0 prompt includes [PATH-ANCHOR]
    turn1_user = fake_client.chat.completions.calls[0]["messages"][1]["content"]
    assert "[PATH-ANCHOR]" in turn1_user
    assert str(fs_root) in turn1_user
    assert str(task_root) in turn1_user

    # Turn 2 finish attempt was rejected with STRAY FILE DETECTED hint
    turn3_msgs = json.dumps(fake_client.chat.completions.calls[2]["messages"])
    assert "[DELIVERABLE-MISSING]" in turn3_msgs
    assert "STRAY FILE DETECTED" in turn3_msgs
    assert (task_root / "output" / "submission.zip").is_file()


@pytest.mark.asyncio
async def test_turn15_runnable_baseline_gate_and_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Starter stub exit-0 is ignored; broken writes trigger Turn-15 gate; valid run locks rollback snapshot."""
    monkeypatch.setenv("MAX_TURNS", "25")
    workdir = tmp_path / "mep_task"
    (workdir / "output").mkdir(parents=True)
    starter = "# starter stub\nprint('starter_ok')\n"
    sol_path = workdir / "output" / "solution.py"
    sol_path.write_text(starter, encoding="utf-8")

    valid_baseline = (
        "import pathlib\n"
        "pathlib.Path('output/result.txt').write_text('baseline_ok\\n')\n"
        "print('BASELINE_OK')\n"
    )
    broken_edit = "import nonexistent_ifcopenshell_dep\nprint('broken')\n"

    instruction = "Edit output/solution.py to route MEP pipes cleanly."

    turns: list[Any] = [
        # Turn 1: running unmodified Turn-0 starter stub exit-0 MUST NOT populate _last_runnable_py
        _tool_turn("b_stub", "bash", {"command": "python3 output/solution.py"}),
        # Turn 2: broken write sets has_deliverable_write=True
        _tool_turn("w_bad", "write_file", {"path": "output/solution.py", "content": broken_edit}),
        # Turn 3: running broken script exits 1 -> bash output must append [RUNNABLE-BASELINE-GATE]
        _tool_turn("b_fail", "bash", {"command": "python3 output/solution.py"}),
    ]
    # Turns 4..14: exploration without an exit-0 modified script
    turns.extend(_tool_turn(f"b_{i}", "bash", {"command": "echo exploring"}) for i in range(4, 15))
    # Turn 15: [RUNNABLE-BASELINE-GATE] fires -> write valid baseline; Turn 16: run exit-0
    turns.append(_tool_turn("w_good", "write_file", {"path": "output/solution.py", "content": valid_baseline}))
    turns.append(_tool_turn("b_good", "bash", {"command": "python3 output/solution.py"}))
    # Turn 17: write broken edit and repeatedly try to finish (3 smoke-check nudges -> 4th finish rolls back)
    turns.append(_tool_turn("w_break", "write_file", {"path": "output/solution.py", "content": broken_edit}))
    turns.append(_text_turn("Done 1."))
    turns.append(_text_turn("Done 2."))
    turns.append(_text_turn("Done 3."))
    turns.append(_text_turn("Done 4."))

    fake_client, frames, agent = await _run_ws_agent(
        workdir,
        tmp_path / "state",
        turns,
        instruction=instruction,
        max_turns=25,
    )
    assert any(f.get("type") == "done" for f in frames)

    # Turn 3 bash failure appended 1-line [RUNNABLE-BASELINE-GATE] reminder
    turn4_tool_msgs = [
        m["content"] for m in fake_client.chat.completions.calls[3]["messages"] if m.get("role") == "tool"
    ]
    assert "[RUNNABLE-BASELINE-GATE]" in turn4_tool_msgs[-1]

    # Turn 15 injected [RUNNABLE-BASELINE-GATE] even though has_deliverable_write was True since Turn 2
    turn15_text = json.dumps(fake_client.chat.completions.calls[14]["messages"])
    assert "[RUNNABLE-BASELINE-GATE]" in turn15_text
    assert starter.encode("utf-8") != agent._last_runnable_py[str(sol_path)]

    # Final file on disk was rolled back to the valid baseline snapshot
    assert sol_path.read_text(encoding="utf-8") == valid_baseline


@pytest.mark.asyncio
async def test_fold_span_active_turn_guard_prevents_orphaning_tool_response(tmp_path: Path) -> None:
    """fold_span clamps end_turn <= turn_counter - 1 and rejects folding only the active turn."""
    workdir = tmp_path / "fold_task"
    (workdir / "output").mkdir(parents=True)
    instruction = "Inspect files and write output/result.txt."

    turns = [
        _tool_turn("b1", "bash", {"command": "echo turn1_probe"}),
        _tool_turn("b2", "bash", {"command": "echo turn2_probe"}),
        _tool_turn("b3", "bash", {"command": "echo turn3_probe"}),
        # Turn 4 asks to fold 1..4 (includes active turn 4!) -> must clamp to 1..3
        _tool_turn(
            "f_clamp",
            "fold_span",
            {"start_turn": 1, "end_turn": 4, "summary_pin": "Probes 1..3 completed."},
        ),
        # Turn 5 asks to fold only active turn 5 -> must return ok=False
        _tool_turn(
            "f_self",
            "fold_span",
            {"start_turn": 5, "end_turn": 5, "summary_pin": "Cannot fold self."},
        ),
        _tool_turn("w_out", "write_file", {"path": "output/result.txt", "content": "ok\n"}),
        _text_turn("Completed output/result.txt."),
    ]

    fake_client, frames, _agent = await _run_ws_agent(
        workdir,
        tmp_path / "state",
        turns,
        instruction=instruction,
        max_turns=12,
    )
    assert any(f.get("type") == "done" for f in frames)

    # Check Turn 5 request: Turn 4's fold_span clamped end_turn=3 and preserved Turn 4 assistant+tool pair
    turn5_msgs = fake_client.chat.completions.calls[4]["messages"]
    f_clamp_res = json.loads(
        next(m["content"] for m in turn5_msgs if m.get("role") == "tool" and m.get("tool_call_id") == "f_clamp").splitlines()[0]
    )
    assert f_clamp_res["ok"] is True
    assert f_clamp_res["end_turn"] == 3
    assert 4 not in f_clamp_res["folded_turns"]
    assert any(
        m.get("role") == "assistant"
        and any(tc.get("id") == "f_clamp" for tc in (m.get("tool_calls") or []))
        for m in turn5_msgs
    )

    # Check Turn 6 request: Turn 5's fold_span(5, 5) was rejected with ok=False
    turn6_msgs = fake_client.chat.completions.calls[5]["messages"]
    f_self_res = json.loads(
        next(m["content"] for m in turn6_msgs if m.get("role") == "tool" and m.get("tool_call_id") == "f_self").splitlines()[0]
    )
    assert f_self_res["ok"] is False
