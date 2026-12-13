"""Unit and regression tests for v2.10 serve.py hardening guards."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import pytest

import serve
import taskbridge
from tests.test_protocol import _FakeStream, _text_turn
from tests.test_v28_g1_hillclimb import _local_session
from tests.test_vision_and_pacing import _make_image_bytes, _run_ws_agent


def _make_local_session(workdir: Path, instruction: str, time_left_val: float | None = None) -> Any:
    sess = _local_session(workdir, instruction)
    sess.time_left = lambda: time_left_val

    async def _noop_usage(*_args: Any, **_kwargs: Any) -> None:
        return None

    sess.usage = _noop_usage
    orig_read = sess.read_file

    async def _safe_read(path: str) -> bytes:
        try:
            return await orig_read(path)
        except FileNotFoundError as exc:
            raise taskbridge.TaskError(f"missing file: {path}") from exc

    sess.read_file = _safe_read
    return sess


class _FlakyCompletions:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        nxt = self._outcomes.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return _FakeStream(nxt)


class _FlakyClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self.chat = types.SimpleNamespace(completions=_FlakyCompletions(outcomes))


class _StatusErr(serve._APIStatusError):
    def __init__(
        self,
        status_code: int,
        message: str = "upstream error",
        headers: dict[str, str] | None = None,
    ) -> None:
        Exception.__init__(self, message)
        self.status_code = status_code
        self.message = message
        self.headers = headers or {}


class RateLimitError(Exception):
    """Custom exception named RateLimitError without _APIStatusError base."""


# ---------------------------------------------------------------------------
# (a) Dedicated jittered backoff for 429 / RESOURCE_EXHAUSTED / RateLimitError
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_429_rate_limit_dedicated_jittered_backoff_spans_over_60s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAX_API_RETRIES", "3")
    workdir = tmp_path / "ws_429"
    workdir.mkdir()

    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    outcomes = [
        _StatusErr(429, "HTTP 429 RESOURCE_EXHAUSTED"),
        RateLimitError("RateLimitError: quota exceeded"),
        RuntimeError("Vertex AI 429 RESOURCE_EXHAUSTED: try again"),
        _StatusErr(429, "Quota window active"),
        _StatusErr(429, "Still cooling down"),
        _text_turn("Recovered after >60s quota window."),
    ]
    client = _FlakyClient(outcomes)
    _, frames, _ = await _run_ws_agent(
        workdir,
        tmp_path / "st_429",
        turns=[],
        sleep_fn=fake_sleep,
        client=client,
    )

    assert len(client.chat.completions.calls) == 6
    assert len(sleeps) == 5
    assert sum(sleeps) > 60.0
    expected_bases = serve.RATE_LIMIT_RETRY_DELAYS[:5]
    for observed, base in zip(sleeps, expected_bases):
        assert 0.8 * base <= observed <= 1.2 * base
    done_frames = [f for f in frames if f.get("type") == "done"]
    assert len(done_frames) == 1
    assert "Recovered" in done_frames[0]["final_message"]


@pytest.mark.asyncio
async def test_429_honors_retry_after_and_respects_out_of_time_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAX_API_RETRIES", "3")
    workdir = tmp_path / "ws_ra"
    workdir.mkdir()

    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    resp_err = RuntimeError("RESOURCE_EXHAUSTED")
    resp_err.response = types.SimpleNamespace(status_code=429, headers={"Retry-After": "42"})  # type: ignore[attr-defined]

    client = _FlakyClient([
        _StatusErr(429, "Rate limited", headers={"Retry-After": "30"}),
        resp_err,
        _text_turn("Succeeded after Retry-After waits."),
    ])
    _, frames, _ = await _run_ws_agent(
        workdir,
        tmp_path / "st_ra",
        turns=[],
        sleep_fn=fake_sleep,
        client=client,
    )
    assert any(f.get("type") == "done" for f in frames)
    assert len(sleeps) == 2
    assert sleeps[0] >= 30.0
    assert sleeps[1] >= 42.0

    # OutOfTime guard: if left - wait < reserve, raises OutOfTime without sleeping
    session = _make_local_session(workdir, "Test time guard.", time_left_val=190.0)
    sleeps_oot: list[float] = []

    async def fake_sleep_oot(delay: float) -> None:
        sleeps_oot.append(delay)

    agent = serve.Agent(
        session,
        client=_FlakyClient([_StatusErr(429, "Quota", headers={"Retry-After": "25"})]),
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "st_oot",
        sleep_fn=fake_sleep_oot,
    )
    agent.messages = [{"role": "user", "content": "hi"}]
    with pytest.raises(serve.OutOfTime):
        await agent.complete(reserve=180.0)
    assert sleeps_oot == []

    # Non-429 errors still use fast schedule [2.0, 5.0, 10.0]
    sleeps_fast: list[float] = []

    async def fake_sleep_fast(delay: float) -> None:
        sleeps_fast.append(delay)

    fast_client = _FlakyClient([
        _StatusErr(502, "Bad Gateway"),
        _StatusErr(503, "Unavailable"),
        _text_turn("Fast recovery."),
    ])
    _, frames_fast, _ = await _run_ws_agent(
        workdir,
        tmp_path / "st_fast",
        turns=[],
        sleep_fn=fake_sleep_fast,
        client=fast_client,
    )
    assert any(f.get("type") == "done" for f in frames_fast)
    assert sleeps_fast == [2.0, 5.0]


# ---------------------------------------------------------------------------
# (b) Tool-level view_image hard cap (total, duplicate, turn >= 60 lock)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_view_image_hard_caps_duplicate_total_and_turn60_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WM_MAX_VIEW_IMAGE_CALLS", "4")
    workdir = tmp_path / "ws_img_cap"
    (workdir / "output").mkdir(parents=True)
    for idx in range(1, 7):
        (workdir / f"sheet_{idx}.png").write_bytes(_make_image_bytes(160, 160, "PNG", color=(idx * 30, 60, 90)))

    session = _make_local_session(workdir, "Inspect sheets and generate output/solution.py.")
    agent = serve.Agent(
        session,
        client=object(),
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "st_img_cap",
        max_turns=100,
    )
    assert agent.max_view_image_calls == 4

    # 1. Duplicate cap: max 2 identical (cpath, crop, page) views
    r1 = json.loads(await agent.view_image("sheet_1.png", crop=[0.0, 0.0, 0.5, 0.5]))
    r2 = json.loads(await agent.view_image("sheet_1.png", crop=[0, 0, 0.5, 0.5]))
    r3 = json.loads(await agent.view_image("sheet_1.png", crop=[0.0, 0.0, 0.5, 0.5]))
    assert r1["ok"] is True
    assert r2["ok"] is True
    assert r3["ok"] is False
    assert r3["error"] == "view_image_budget_exceeded"
    assert "duplicate_cap" in r3["reason"]
    assert agent._view_image_calls == 2
    assert len(agent._pending_images) == 2

    # Different crop or path works up to total cap (4)
    r4 = json.loads(await agent.view_image("sheet_2.png"))
    r5 = json.loads(await agent.view_image("sheet_3.png"))
    r6 = json.loads(await agent.view_image("sheet_4.png"))
    assert r4["ok"] is True
    assert r5["ok"] is True
    assert r6["ok"] is False
    assert r6["error"] == "view_image_budget_exceeded"
    assert "total_cap" in r6["reason"]
    assert agent._view_image_calls == 4
    assert len(agent._pending_images) == 4

    # 2. Turn >= 60 hard lock when no non-stub / verified deliverable exists
    monkeypatch.setenv("WM_MAX_VIEW_IMAGE_CALLS", "24")
    agent2 = serve.Agent(
        session,
        client=object(),
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "st_img_t60",
        max_turns=100,
    )
    agent2.turn_counter = 60
    locked = json.loads(await agent2.view_image("sheet_5.png"))
    assert locked["ok"] is False
    assert locked["error"] == "view_image_budget_exceeded"
    assert "turn_lock" in locked["reason"]
    assert len(agent2._pending_images) == 0

    # Once a non-stub deliverable is recorded (or G=1 verified), turn 60 unlock restores remaining budget
    sol_path = str(workdir / "output" / "solution.py")
    agent2._nonstub_runnable_py.add(sol_path)
    agent2._last_runnable_py[sol_path] = b"print('full')\n"
    unlocked = json.loads(await agent2.view_image("sheet_5.png"))
    assert unlocked["ok"] is True
    assert len(agent2._pending_images) == 1


# ---------------------------------------------------------------------------
# (c) Stub-aware _last_runnable_py & _ifc_snapshot_block_reason
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stub_py_deliverable_does_not_silence_gates_while_preserving_rollback(
    tmp_path: Path,
) -> None:
    workdir = tmp_path / "ws_stub"
    (workdir / "output").mkdir(parents=True)
    instruction = (
        "Design data hall MEP routing with chilled water, busway, and fiber systems "
        "in output/solution.py emitting output/mep.ifc."
    )
    session = _make_local_session(workdir, instruction)
    agent = serve.Agent(
        session,
        client=object(),
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "st_stub",
        max_turns=100,
    )

    stub_ifc = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#1=IFCPROJECT('0',$,'P',$,$,$,$,$,$);\n"
        "#10=IFCCARTESIANPOINT((0.,0.,0.));\n"
        "#11=IFCCARTESIANPOINT((6000.,0.,0.));\n"
        "#12=IFCPOLYLINE((#10,#11));\n"
        "#2=IFCSHAPEREPRESENTATION($,'Body','Curve2D',(#12));\n"
        "#4=IFCAXIS2PLACEMENT3D(#10,$,$);\n"
        "#15=IFCLOCALPLACEMENT($,#4);\n"
        "#6=IFCPRODUCTDEFINITIONSHAPE($,$,(#2));\n"
        "#5=IFCPIPESEGMENT('1',$,'Pipe1',$,$,#15,#6,$);\n"
        "#21=IFCAXIS2PLACEMENT3D(#11,$,$);\n"
        "#22=IFCLOCALPLACEMENT($,#21);\n"
        "#23=IFCFLOWTERMINAL('t1',$,'CRAH-01',$,$,#22,$,$);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    stub_py = (
        "# v2 runnable baseline: initial typed MEP segments (6000mm)\n"
        "import pathlib\n"
        f"pathlib.Path('output/mep.ifc').write_text({stub_ifc!r}, encoding='utf-8')\n"
        "print('STUB_OK')\n"
    )
    sol_path = workdir / "output" / "solution.py"
    sol_path.write_text(stub_py, encoding="utf-8")

    # Direct helper checks
    assert agent._is_stub_py_deliverable(
        str(sol_path),
        stub_py,
        {"routed_length_mm": 6000.0, "segments_with_geometry": 1, "non_spatial_products": 2},
    ) is True
    assert agent._is_stub_py_deliverable(
        str(sol_path),
        "# full multi-system solution\n" + ("x = 1\n" * 100),
        {"routed_length_mm": 45000.0, "segments_with_geometry": 18, "non_spatial_products": 30},
    ) is False

    # Running stub via bash snapshots rollback bytes into _last_runnable_py
    # while keeping _nonstub_runnable_py empty and gates active!
    bash_out = await agent.bash("python3 output/solution.py")
    assert "exit code 0" in bash_out
    assert str(sol_path) in agent._last_runnable_py
    assert str(sol_path) not in agent._nonstub_runnable_py
    assert agent._has_nonstub_runnable_py() is False

    agent.turn_counter = 65
    agent.total_image_turns = 14
    agent.messages.clear()
    await agent._maybe_inject_pacing(left=None, initial_budget=None)
    agent._maybe_inject_image_guard()
    joined = "\n".join(str(m.get("content", "")) for m in agent.messages)
    assert "[RUNNABLE-BASELINE-GATE]" in joined
    assert "[IMAGE-BUDGET-CAP]" in joined

    # view_image remains locked at turn 65 because only a stub exists
    locked = json.loads(await agent.view_image("missing_or_any.png"))
    assert locked["ok"] is False
    assert locked["error"] == "view_image_budget_exceeded"

    # Full non-stub solution (20000mm routed) clears the gates
    full_ifc = stub_ifc.replace("6000.", "20000.")
    full_py = (
        "# Full multi-system routed data hall MEP model\n"
        "import pathlib\n"
        f"pathlib.Path('output/mep.ifc').write_text({full_ifc!r}, encoding='utf-8')\n"
        "print('FULL_OK')\n"
    )
    sol_path.write_text(full_py, encoding="utf-8")
    await agent.bash("python3 output/solution.py")
    assert str(sol_path) in agent._nonstub_runnable_py
    assert agent._has_nonstub_runnable_py() is True

    agent.messages.clear()
    agent.turn_counter = 75
    await agent._maybe_inject_pacing(left=None, initial_budget=None)
    agent._maybe_inject_image_guard()
    joined_after = "\n".join(str(m.get("content", "")) for m in agent.messages)
    assert "[RUNNABLE-BASELINE-GATE]" not in joined_after
    assert "[IMAGE-BUDGET-CAP]" not in joined_after


# ---------------------------------------------------------------------------
# (d) Mandatory early-deliverable & verify_and_checkpoint window by turn 65-70
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_early_verify_gate_fires_at_65_and_70_until_checkpoint_on_disk(
    tmp_path: Path,
) -> None:
    workdir = tmp_path / "ws_verify_gate"
    (workdir / "output").mkdir(parents=True)
    session = _make_local_session(workdir, "Produce output/submission.zip and verify it.")
    agent = serve.Agent(
        session,
        client=object(),
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "st_vg",
        max_turns=100,
    )

    # Below turn 65 -> no [EARLY-VERIFY-GATE]
    agent.turn_counter = 64
    await agent._maybe_inject_pacing(left=None, initial_budget=None)
    assert "[EARLY-VERIFY-GATE]" not in "\n".join(str(m.get("content", "")) for m in agent.messages)

    # Turn 65 -> [EARLY-VERIFY-GATE] fires once
    agent.messages.clear()
    agent.turn_counter = 65
    await agent._maybe_inject_pacing(left=None, initial_budget=None)
    t65_text = "\n".join(str(m.get("content", "")) for m in agent.messages)
    assert "[EARLY-VERIFY-GATE]" in t65_text
    assert "before turn 75" in t65_text

    # Calling verify_and_checkpoint WITHOUT an actual on-disk deliverable must NOT set _verify_checkpoint_called
    await agent.verify_and_checkpoint(
        {
            "summary": "No file yet",
            "quantities": {"cost": {"value": 100.0, "unit": "USD"}},
            "claims": [{"id": "C1", "clause": "ASCE", "metric_key": "cost", "value": 100.0, "unit": "USD"}],
        },
        deliverable_files=[str(workdir / "output" / "submission.zip")],
    )
    assert agent._verify_checkpoint_called is False

    # Turn 70 -> escalated [EARLY-VERIFY-GATE] fires
    agent.messages.clear()
    agent.turn_counter = 70
    await agent._maybe_inject_pacing(left=None, initial_budget=None)
    t70_text = "\n".join(str(m.get("content", "")) for m in agent.messages)
    assert "[EARLY-VERIFY-GATE]" in t70_text
    assert "ESCALATED" in t70_text

    # Once an actual on-disk deliverable exists and verify_and_checkpoint is called, flag flips True
    out_file = workdir / "output" / "report.json"
    out_file.write_text('{"ok": true}\n', encoding="utf-8")
    await agent.verify_and_checkpoint(
        {
            "summary": "Real on-disk file",
            "quantities": {"cost": {"value": 100.0, "unit": "USD"}},
            "claims": [{"id": "C1", "clause": "ASCE", "metric_key": "cost", "value": 100.0, "unit": "USD"}],
        },
        deliverable_files=[str(out_file)],
    )
    assert agent._verify_checkpoint_called is True

    # Short max_turns (< 40) never fires [EARLY-VERIFY-GATE]
    short_agent = serve.Agent(
        session,
        client=object(),
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "st_short",
        max_turns=30,
    )
    short_agent.turn_counter = 70
    await short_agent._maybe_inject_pacing(left=None, initial_budget=None)
    assert "[EARLY-VERIFY-GATE]" not in "\n".join(str(m.get("content", "")) for m in short_agent.messages)
