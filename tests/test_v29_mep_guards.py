"""Regression and unit tests for Gate 2 MEP routing guards, compaction pin preservation, and late-turn rollback."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

import serve
from harness.deliverables import ExpectedDeliverable, format_turn0_api_reminders
from harness.exec_recovery import MAX_HINT_CHARS, diagnose_exec_error
from tests.test_protocol import (
    _FakeChoice,
    _FakeChunk,
    _FakeDelta,
    _FakeToolCallDelta,
    _FakeUsage,
    _text_turn,
    _tool_turn,
)
from tests.test_v28_g1_hillclimb import _local_session
from tests.test_vision_and_pacing import _make_image_bytes, _run_ws_agent


def _multi_tool_turn(calls: list[tuple[str, str, dict[str, Any]]]) -> list[_FakeChunk]:
    deltas = [
        _FakeToolCallDelta(idx, cid, name, json.dumps(args))
        for idx, (cid, name, args) in enumerate(calls)
    ]
    return [
        _FakeChunk(
            [_FakeChoice(_FakeDelta(tool_calls=deltas), finish_reason="tool_calls")],
            usage=_FakeUsage(120, 30, 20),
        )
    ]


# ---------------------------------------------------------------------------
# 1. exec_recovery rules for system.assign_system & IfcDistributionSystem.PredefinedType
# ---------------------------------------------------------------------------


def test_exec_recovery_assign_system_and_predefined_type_rules() -> None:
    hint_assign = diagnose_exec_error(
        "python3 output/solution.py",
        'TypeError: assign_system() got an unexpected keyword argument \'relating_system\'',
        exit_code=1,
    )
    assert hint_assign is not None
    assert hint_assign.startswith("[EXEC-RECOVERY-HINT]")
    assert len(hint_assign) <= MAX_HINT_CHARS
    assert "system.assign_system" in hint_assign
    assert "products=[elem]" in hint_assign
    assert "system=" in hint_assign
    assert "relating_system=" in hint_assign

    hint_power = diagnose_exec_error(
        "python3 output/solution.py",
        'Traceback (most recent call last):\n  sys_bw.PredefinedType = "POWER"\n'
        "RuntimeError: Unable to find keyword in schema: POWER",
        exit_code=1,
    )
    assert hint_power is not None
    assert len(hint_power) <= MAX_HINT_CHARS
    for enum_name in ("CHILLEDWATER", "ELECTRICAL", "DATA", "SIGNAL", "VENTILATION", "LIGHTING", "NOTDEFINED", "USERDEFINED"):
        assert enum_name in hint_power
    assert "POWER" in hint_power

    hint_dist_sys = diagnose_exec_error(
        "python3 output/solution.py",
        "ValueError: Invalid PredefinedType enum on IfcDistributionSystem",
        exit_code=1,
    )
    assert hint_dist_sys is not None
    assert "IfcDistributionSystem.PredefinedType" in hint_dist_sys
    assert "CHILLEDWATER" in hint_dist_sys

    # Negative control: clean exit_code=0 returns None
    assert diagnose_exec_error("python3 output/solution.py", "assign_system ok\n", exit_code=0) is None


# ---------------------------------------------------------------------------
# 2. Turn-0 API reminders include system.assign_system & PredefinedType enums
# ---------------------------------------------------------------------------


def test_turn0_api_reminders_ifcopenshell_system_and_predefined_type() -> None:
    quickref = format_turn0_api_reminders(
        "Route MEP piping and generate output/mep.ifc via output/solution.py",
        expected_deliverables=[
            ExpectedDeliverable(raw_spec="output/mep.ifc", candidates=("/w/output/mep.ifc",)),
            ExpectedDeliverable(raw_spec="output/solution.py", candidates=("/w/output/solution.py",)),
        ],
        installed_packages={"ifcopenshell": "0.8.4"},
        extensions=[".ifc", ".py"],
    )
    assert "[API-QUICKREF ifcopenshell (0.8.4)]" in quickref
    assert "system.assign_system" in quickref
    assert "products=[elem]" in quickref
    assert "system=sys_obj" in quickref
    assert "NOT `relating_system=`" in quickref
    assert "IfcDistributionSystem.PredefinedType" in quickref
    for tok in ("CHILLEDWATER", "ELECTRICAL", "DATA", "VENTILATION", "NOTDEFINED"):
        assert tok in quickref
    assert 'NOT `"POWER"`' in quickref


# ---------------------------------------------------------------------------
# 3. API-QUICKREF pinned & preserved across CrystalWaterfall + Agent compaction
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_api_quickref_pinned_and_preserved_across_compaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workdir = tmp_path / "ifc_ws"
    (workdir / "output").mkdir(parents=True)
    instruction = "Route MEP piping into output/mep.ifc using ifcopenshell and output/solution.py."

    # Force low compact threshold so waterfall.compact() folds spans aggressively
    monkeypatch.setenv("COMPACT_AT_TOKENS", "1024")
    turns = [
        _tool_turn("b1", "bash", {"command": "echo step1"}),
        _tool_turn("w1", "write_file", {"path": "output/solution.py", "content": "print('ok')\n"}),
        _text_turn("Done."),
    ]
    _, frames, agent = await _run_ws_agent(
        workdir,
        tmp_path / "st_compact",
        turns,
        instruction=instruction,
        max_turns=10,
    )
    assert any(f.get("type") == "done" for f in frames)

    pin = agent.waterfall.get_pin("api_quickref")
    if "ifcopenshell" in agent.turn0_installed_packages:
        assert pin is not None
        assert "system.assign_system" in str(pin.value)
        assert "IfcDistributionSystem.PredefinedType" in str(pin.value)

    # Even if we pin a synthetic quickref + add huge spans + compact waterfall & agent, pin survives intact
    synthetic_qr = (
        "[API-QUICKREF ifcopenshell (0.8.4)]\n"
        "- Systems: system.assign_system(m, products=[elem], system=sys_obj) "
        '(NOT relating_system=); PredefinedType in {"CHILLEDWATER","ELECTRICAL","DATA","VENTILATION","NOTDEFINED"} (NOT "POWER").'
    )
    if pin is None:
        agent.waterfall.pin("api_quickref", synthetic_qr, pinned_at="turn:0")
    for idx in range(5):
        agent.waterfall.add_span("tool", f"verbose log line {idx}\n" * 80, turn=idx + 1)
    agent.waterfall.compact(current_turn=10)
    rendered = agent.waterfall.render_prompt_context()
    assert "[API-QUICKREF ifcopenshell" in rendered
    assert "system.assign_system" in rendered
    assert "CHILLEDWATER" in rendered

    # api_quickref pin must NOT falsely satisfy DesignBasis pin audit (governing_standard/load_factors/scenario_matrix)
    audit = agent._design_basis_pin_audit()
    assert audit["complete"] is False
    assert audit["missing"] == ["governing_standard", "load_factors", "scenario_matrix"]

    # Simulate summary compaction boundary via Agent.compact(force=True)
    agent.messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "init"},
    ] + [
        {"role": "assistant", "content": f"step {i}"} if i % 2 == 0 else {"role": "user", "content": f"obs {i} " + ("x" * 200)}
        for i in range(14)
    ]

    async def _fake_stream(*_args: Any, **_kwargs: Any) -> Any:
        return type("R", (), {"finish": "stop", "text": "Condensed notes.", "usage": None})()

    monkeypatch.setattr(agent, "stream", _fake_stream)
    compacted = await agent.compact(force=True, target_tokens=10)
    assert compacted is True
    summary_contents = "\n".join(str(m.get("content", "")) for m in agent.messages)
    assert "system.assign_system" in summary_contents
    assert "[API-QUICKREF ifcopenshell" in summary_contents


# ---------------------------------------------------------------------------
# 4. edit_file marks _dirty_py_deliverables & final-turn smoke check rolls back
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_edit_file_marks_dirty_py_and_final_turn_smoke_check_rolls_back(tmp_path: Path) -> None:
    workdir = tmp_path / "mep_edit_ws"
    (workdir / "output").mkdir(parents=True)
    sol_path = workdir / "output" / "solution.py"

    good_script = (
        "import pathlib\n"
        "pathlib.Path('output/result.txt').write_text('VALID_BASELINE\\n', encoding='utf-8')\n"
        "print('RUN_OK')\n"
    )
    bad_edit_line = "print('RUN_OK')\n"
    broken_replacement = (
        "raise TypeError(\"assign_system() got an unexpected keyword argument 'relating_system'\")\n"
    )

    # Direct edit_file unit check: adds normalized path to _dirty_py_deliverables
    session = _local_session(workdir, "Create and run output/solution.py.")
    direct_agent = serve.Agent(session, client=object(), model_name="gemini-4-hydrogen", state_dir=tmp_path / "st_direct")
    sol_path.write_text(good_script, encoding="utf-8")
    edit_res = await direct_agent.edit_file("output/solution.py", bad_edit_line, broken_replacement)
    assert "replaced 1 occurrence(s)" in edit_res
    assert str(sol_path) in direct_agent._dirty_py_deliverables

    # Full run() E2E: Turn 1 write good, Turn 2 bash exit-0 (locks _last_runnable_py),
    # Turns 3..5 echo, Turn 6 (MAX_TURNS=6) edit_file breaks script WITHOUT bash ->
    # final-turn _smoke_check_dirty_py(rollback_on_fail=True) restores good_script!
    sol_path.unlink()
    turns = [
        _tool_turn("w1", "write_file", {"path": "output/solution.py", "content": good_script}),
        _tool_turn("b2", "bash", {"command": "python3 output/solution.py"}),
        _tool_turn("b3", "bash", {"command": "echo step3"}),
        _tool_turn("b4", "bash", {"command": "echo step4"}),
        _tool_turn("b5", "bash", {"command": "echo step5"}),
        _tool_turn(
            "e6",
            "edit_file",
            {"path": "output/solution.py", "old_text": bad_edit_line, "new_text": broken_replacement},
        ),
        _text_turn("Final summary."),
    ]
    smoke_calls: list[bool] = []
    orig_smoke = serve.Agent._smoke_check_dirty_py

    async def _spy_smoke(self: serve.Agent, rollback_on_fail: bool = False) -> list[str]:
        smoke_calls.append(rollback_on_fail)
        return await orig_smoke(self, rollback_on_fail=rollback_on_fail)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(serve.Agent, "_smoke_check_dirty_py", _spy_smoke)
        _, frames, agent = await _run_ws_agent(
            workdir,
            tmp_path / "st_e2e",
            turns,
            instruction="Create and verify output/solution.py.",
            max_turns=6,
        )

    assert any(f.get("type") == "done" for f in frames)
    assert True in smoke_calls
    assert str(sol_path) not in agent._dirty_py_deliverables
    assert sol_path.read_text(encoding="utf-8") == good_script
    proc = subprocess.run(["python3", str(sol_path)], cwd=str(workdir), capture_output=True, text=True, timeout=10)
    assert proc.returncode == 0
    assert "RUN_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 5. Late-turn edit guard & strengthened Turn-65..75..85 runnable baseline gates
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_late_turn_edit_guard_fires_once_at_max_turns_minus_3(tmp_path: Path) -> None:
    workdir = tmp_path / "late_guard_ws"
    (workdir / "output").mkdir(parents=True)

    turns = [
        _tool_turn("b1", "bash", {"command": "echo t1"}),
        _tool_turn("b2", "bash", {"command": "echo t2"}),
        _tool_turn("b3", "bash", {"command": "echo t3"}),
        _tool_turn("b4", "bash", {"command": "echo t4"}),
        _tool_turn("b5", "bash", {"command": "echo t5"}),
        _tool_turn("b6", "bash", {"command": "echo t6"}),
        _text_turn("Done."),
    ]
    fake_client, frames, agent = await _run_ws_agent(
        workdir,
        tmp_path / "st_late",
        turns,
        instruction="Write output/solution.py and run it.",
        max_turns=6,
    )
    assert any(f.get("type") == "done" for f in frames)
    assert agent._late_turn_edit_guard_sent is True

    # With max_turns=6, guard fires at turn >= max(2, 6 - 3) = 3, and only ONCE.
    assert "[LATE-TURN-EDIT-GUARD]" not in json.dumps(fake_client.chat.completions.calls[0]["messages"])
    assert "[LATE-TURN-EDIT-GUARD]" not in json.dumps(fake_client.chat.completions.calls[1]["messages"])
    turn3_dump = json.dumps(fake_client.chat.completions.calls[2]["messages"])
    assert "[LATE-TURN-EDIT-GUARD]" in turn3_dump
    assert "edit_file" in turn3_dump and "write_file" in turn3_dump
    assert "_last_runnable_py" in turn3_dump
    assert json.dumps(fake_client.chat.completions.calls[5]["messages"]).count("[LATE-TURN-EDIT-GUARD]") == 1


@pytest.mark.asyncio
async def test_runnable_baseline_gate_65_75_85_and_stop_visual_instruction(tmp_path: Path) -> None:
    workdir = tmp_path / "gate_ws"
    (workdir / "output").mkdir(parents=True)
    session = _local_session(workdir, "Inspect PDFs and write output/solution.py.")
    agent = serve.Agent(
        session,
        client=object(),
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "st_gate",
        max_turns=100,
    )

    fired: dict[int, str] = {}
    for turn in (15, 30, 55, 65, 75, 85):
        agent.messages.clear()
        agent.turn_counter = turn
        await agent._maybe_inject_pacing(left=None, initial_budget=None)
        added = "\n".join(str(m.get("content", "")) for m in agent.messages)
        fired[turn] = added
        assert "[RUNNABLE-BASELINE-GATE]" in added, f"missing gate at turn {turn}"

    for turn in (65, 75, 85):
        assert "STOP visual/image exploration NOW" in fired[turn]
        assert "output/solution.py" in fired[turn]
        assert "before turn 80" in fired[turn]

    for turn in (15, 30, 55):
        assert "STOP visual/image exploration NOW" not in fired[turn]


# ---------------------------------------------------------------------------
# 6. Mixed [view_image, bash] loop triggers [IMAGE-BUDGET-CAP] and throttles
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mixed_view_image_bash_loop_triggers_image_budget_cap_and_throttles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAX_CONSECUTIVE_IMAGE_TURNS", "4")
    workdir = tmp_path / "mix_img_ws"
    (workdir / "output").mkdir(parents=True)
    (workdir / "plan.png").write_bytes(_make_image_bytes(320, 240, "PNG"))

    # Turns 1..11 each pair view_image + bash (like cropping loop in Gate 2)
    turns = [
        _multi_tool_turn([
            (f"v{i}", "view_image", {"path": "plan.png"}),
            (f"b{i}", "bash", {"command": f"echo crop_{i}"}),
        ])
        for i in range(1, 12)
    ] + [_text_turn("Done.")]

    fake_client, frames, agent = await _run_ws_agent(
        workdir,
        tmp_path / "st_mix",
        turns,
        instruction="Inspect drawings and produce output/solution.py.",
        max_turns=25,
    )
    assert any(f.get("type") == "done" for f in frames)

    # Pure consecutive_image_turns stayed 0 (blindspot fixed by consecutive_any_image_turns & total_image_turns!)
    assert agent.consecutive_image_turns == 0
    assert agent.consecutive_any_image_turns == 11
    assert agent.total_image_turns == 11

    # Turn 6 (index 5, after 5 turns) has no [IMAGE-BUDGET-CAP] yet
    assert "[IMAGE-BUDGET-CAP]" not in json.dumps(fake_client.chat.completions.calls[5]["messages"])
    # Turn 7 (index 6, after 6 mixed turns) fires [IMAGE-BUDGET-CAP]
    turn7_dump = json.dumps(fake_client.chat.completions.calls[6]["messages"])
    assert "[IMAGE-BUDGET-CAP]" in turn7_dump
    assert "STOP image cropping/viewing NOW" in turn7_dump
    assert "[IMAGE-GUARD]" not in turn7_dump

    # Throttled on turns 8..10 (only 1 occurrence in messages)
    for idx in (7, 8, 9):
        assert json.dumps(fake_client.chat.completions.calls[idx]["messages"]).count("[IMAGE-BUDGET-CAP]") == 1

    # Turn 11 (index 10, 11 - 7 == 4) fires a 2nd [IMAGE-BUDGET-CAP]
    assert json.dumps(fake_client.chat.completions.calls[10]["messages"]).count("[IMAGE-BUDGET-CAP]") == 2


def test_image_budget_cap_total_image_turns_at_turn50_and_clears_after_baseline(tmp_path: Path) -> None:
    workdir = tmp_path / "cap50_ws"
    (workdir / "output").mkdir(parents=True)
    session = _local_session(workdir, "Inspect plans and write output/solution.py.")
    agent = serve.Agent(
        session,
        client=object(),
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "st_cap50",
        max_turns=100,
    )

    # Alternating pattern: consecutive_any_image_turns=1 (<6), total_image_turns=12, turn=49 -> no cap
    agent.consecutive_any_image_turns = 1
    agent.total_image_turns = 12
    agent.turn_counter = 49
    agent._maybe_inject_image_guard()
    assert not any("[IMAGE-BUDGET-CAP]" in str(m.get("content", "")) for m in agent.messages)

    # At turn=50 with total_image_turns=12 and empty _last_runnable_py -> fires [IMAGE-BUDGET-CAP]
    agent.turn_counter = 50
    agent._maybe_inject_image_guard()
    assert any("[IMAGE-BUDGET-CAP]" in str(m.get("content", "")) for m in agent.messages)

    # Once _last_runnable_py is populated, [IMAGE-BUDGET-CAP] stops firing
    agent.messages.clear()
    agent.turn_counter = 60
    agent._last_runnable_py[str(workdir / "output" / "solution.py")] = b"print('ok')\n"
    agent._maybe_inject_image_guard()
    assert not any("[IMAGE-BUDGET-CAP]" in str(m.get("content", "")) for m in agent.messages)
