"""Unit and integration tests for v2 Multimodal Vision, Crystal Image Eviction, and Pacing."""

from __future__ import annotations

import asyncio
import base64
import copy
import io
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from websockets.asyncio.client import connect as ws_connect
from websockets.asyncio.server import serve as ws_serve

import serve
import taskbridge
from harness.context_waterfall import count_active_images, evict_old_images
from tests.test_protocol import _ScriptedClient, _text_turn, _tool_turn


class _SnapshotClient(_ScriptedClient):
    """Deep-copies messages on each create() call so per-turn assertions see exact snapshots."""

    def __init__(self, turns: list[Any]):
        super().__init__(turns)
        orig_create = self.chat.completions.create

        async def snap_create(**kwargs: Any) -> Any:
            res = await orig_create(**kwargs)
            self.chat.completions.calls[-1] = copy.deepcopy(self.chat.completions.calls[-1])
            return res

        self.chat.completions.create = snap_create


def _make_image_bytes(width: int, height: int, fmt: str = "PNG", color: tuple[int, int, int] = (20, 90, 180)) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


async def _run_ws_agent(
    workdir: Path,
    state_dir: Path,
    turns: list[Any],
    max_turns: int | None = None,
    max_active_images: int | None = None,
    max_consecutive_image_turns: int | None = None,
    max_api_retries: int | None = None,
    sleep_fn: Any = None,
    agent_timeout_sec: int = 600,
    client: Any = None,
    instruction: str = "Inspect drawings.",
) -> tuple[Any, list[dict[str, Any]], serve.Agent]:
    fake_client = client if client is not None else _SnapshotClient(turns)
    captured_agent: list[serve.Agent] = []

    async def handler(session: taskbridge.Session) -> str:
        agent = serve.Agent(
            session,
            client=fake_client,
            model_name="gemini-4-hydrogen",
            state_dir=state_dir,
            max_turns=max_turns,
            max_active_images=max_active_images,
            max_consecutive_image_turns=max_consecutive_image_turns,
            max_api_retries=max_api_retries,
            sleep_fn=sleep_fn,
        )
        captured_agent.append(agent)
        return await agent.run()

    async def on_connect(ws: Any) -> None:
        await taskbridge._session(ws, handler)

    received_frames: list[dict[str, Any]] = []
    async with ws_serve(on_connect, "127.0.0.1", 0, max_size=taskbridge.MAX_FRAME, ping_interval=None) as srv:
        port = srv.sockets[0].getsockname()[1]
        async with ws_connect(
            f"ws://127.0.0.1:{port}",
            max_size=taskbridge.MAX_FRAME,
            ping_interval=None,
            proxy=None,
        ) as client_ws:
            await client_ws.send(json.dumps({
                "type": "task",
                "protocol": 1,
                "session": "vision-pacing-test",
                "instruction": instruction,
                "workdir": str(workdir),
                "limits": {
                    "agent_timeout_sec": agent_timeout_sec,
                    "exec_timeout_sec": 60,
                    "max_output_bytes": 100000,
                    "max_write_bytes": 10000000,
                },
                "mcp_servers": [],
            }))

            while True:
                raw = await asyncio.wait_for(client_ws.recv(), timeout=10.0)
                msg = json.loads(raw)
                received_frames.append(msg)
                mtype = msg.get("type")
                if mtype in ("done", "error"):
                    break
                if mtype in ("log", "usage"):
                    continue
                rid = msg["id"]
                if mtype == "exec":
                    proc = await asyncio.create_subprocess_shell(
                        msg["command"],
                        cwd=str(workdir),
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.STDOUT,
                    )
                    out, _ = await proc.communicate()
                    await client_ws.send(json.dumps({
                        "type": "result",
                        "id": rid,
                        "ok": True,
                        "exit_code": proc.returncode,
                        "output": out.decode("utf-8", "replace"),
                        "truncated": False,
                        "timed_out": False,
                    }))
                elif mtype == "write_file":
                    target = workdir / msg["path"] if not msg["path"].startswith("/") else Path(msg["path"])
                    target.parent.mkdir(parents=True, exist_ok=True)
                    data = base64.b64decode(msg["content_b64"])
                    mode = "ab" if msg.get("append") else "wb"
                    with target.open(mode) as fh:
                        fh.write(data)
                    await client_ws.send(json.dumps({"type": "result", "id": rid, "ok": True, "size": target.stat().st_size}))
                elif mtype == "read_file":
                    target = workdir / msg["path"] if not msg["path"].startswith("/") else Path(msg["path"])
                    data = target.read_bytes()
                    await client_ws.send(json.dumps({
                        "type": "result",
                        "id": rid,
                        "ok": True,
                        "content_b64": base64.b64encode(data).decode(),
                        "size": len(data),
                        "truncated": False,
                    }))

    return fake_client, received_frames, captured_agent[0]


def test_process_image_bytes_crop_and_downscale() -> None:
    raw = _make_image_bytes(2400, 1800, fmt="PNG")

    # Downscale only
    res_full = serve.process_image_bytes(raw, crop=None, max_dim=800)
    assert res_full["orig_size"] == [2400, 1800]
    assert res_full["sent_size"] == [800, 600]
    assert res_full["crop"] is None
    assert res_full["data_url"].startswith("data:image/png;base64,")

    # Normalized crop [0.25, 0.25, 0.75, 0.75] -> 1200x900 -> downscaled to 600x450
    res_norm = serve.process_image_bytes(raw, crop=[0.25, 0.25, 0.75, 0.75], max_dim=600)
    assert res_norm["orig_size"] == [2400, 1800]
    assert res_norm["crop"] == [600, 450, 1800, 1350]
    assert res_norm["sent_size"] == [600, 450]

    # Pixel crop [100, 50, 500, 450] -> 400x400
    res_px = serve.process_image_bytes(raw, crop=[100, 50, 500, 450], max_dim=1600)
    assert res_px["orig_size"] == [2400, 1800]
    assert res_px["crop"] == [100, 50, 500, 450]
    assert res_px["sent_size"] == [400, 400]


def test_detect_image_magic_bytes() -> None:
    assert serve.detect_image_mime(_make_image_bytes(16, 16, "PNG")) == "image/png"
    assert serve.detect_image_mime(_make_image_bytes(16, 16, "JPEG")) == "image/jpeg"
    assert serve.detect_image_mime(b"GIF89a\x01\x00\x01\x00") == "image/gif"
    assert serve.detect_image_mime(b"RIFF\x24\x00\x00\x00WEBP") == "image/webp"
    assert serve.detect_image_mime(b"\x00\x01\x02hello") is None


@pytest.mark.asyncio
async def test_view_image_and_read_file_multimodal_injection(tmp_path: Path) -> None:
    """Verify view_image & read_file attach image_url in role=user (never role=tool)."""
    workdir = tmp_path / "app"
    workdir.mkdir()
    (workdir / "A-101.png").write_bytes(_make_image_bytes(2000, 1000, "PNG"))
    (workdir / "M-601.jpg").write_bytes(_make_image_bytes(640, 480, "JPEG"))
    (workdir / "raw.bin").write_bytes(b"\x00\x01\x02\x03binary")

    turns = [
        _tool_turn("v1", "view_image", {"path": "A-101.png", "crop": [0.0, 0.0, 0.5, 1.0], "max_dim": 500, "detail": "high"}),
        _tool_turn("r1", "read_file", {"path": "M-601.jpg"}),
        _tool_turn("r2", "read_file", {"path": "raw.bin"}),
        _text_turn("Read drawings and verified dimensions."),
    ]
    fake_client, frames, _ = await _run_ws_agent(workdir, tmp_path / "state", turns)
    done_frames = [f for f in frames if f.get("type") == "done"]
    assert len(done_frames) == 1

    # Inspect messages sent on Turn 2 (after view_image) and Turn 3 (after read_file M-601.jpg)
    turn2_msgs = fake_client.chat.completions.calls[1]["messages"]
    tool_msgs_t2 = [m for m in turn2_msgs if m["role"] == "tool"]
    assert len(tool_msgs_t2) == 1
    assert isinstance(tool_msgs_t2[0]["content"], str)
    assert "image_url" not in tool_msgs_t2[0]["content"]
    tool_payload = json.loads(tool_msgs_t2[0]["content"].splitlines()[0])
    assert tool_payload["ok"] is True
    assert tool_payload["orig_size"] == [2000, 1000]
    assert tool_payload["crop"] == [0, 0, 1000, 1000]
    assert tool_payload["sent_size"] == [500, 500]

    # Immediately after tool result, there is ONE role="user" message containing image_url
    user_img_msg = turn2_msgs[-1]
    assert user_img_msg["role"] == "user"
    assert isinstance(user_img_msg["content"], list)
    img_parts = [p for p in user_img_msg["content"] if p.get("type") == "image_url"]
    assert len(img_parts) == 1
    assert img_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert img_parts[0]["image_url"]["detail"] == "high"

    # Turn 3: read_file on M-601.jpg auto-detected JPEG and attached image_url in role="user"
    turn3_msgs = fake_client.chat.completions.calls[2]["messages"]
    tool_msgs_t3 = [m for m in turn3_msgs if m["role"] == "tool"]
    assert len(tool_msgs_t3) == 2
    assert "image/jpeg" in tool_msgs_t3[1]["content"]
    assert turn3_msgs[-1]["role"] == "user"
    assert isinstance(turn3_msgs[-1]["content"], list)
    assert any(p.get("type") == "image_url" for p in turn3_msgs[-1]["content"])

    # Turn 4: read_file on raw.bin returned normal binary message with no new image attachment
    turn4_msgs = fake_client.chat.completions.calls[3]["messages"]
    assert "is a binary file" in turn4_msgs[-1]["content"]


@pytest.mark.asyncio
async def test_crystal_image_eviction_keeps_newest_n(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Crystal Image Eviction retains exact MAX_ACTIVE_IMAGES newest images."""
    monkeypatch.setenv("MAX_ACTIVE_IMAGES", "3")
    workdir = tmp_path / "app"
    workdir.mkdir()
    for i in range(1, 6):
        (workdir / f"sheet_{i}.png").write_bytes(_make_image_bytes(200, 200, "PNG", color=(i * 40, 50, 50)))

    turns = [
        _tool_turn(f"v{i}", "view_image", {"path": f"sheet_{i}.png"})
        for i in range(1, 6)
    ] + [_text_turn("Finished inspecting 5 sheets.")]

    fake_client, _, agent = await _run_ws_agent(workdir, tmp_path / "state", turns)
    assert agent.max_active_images == 3

    # Final model call (turn 6) should have at most 3 active image_url payloads (sheets 3, 4, 5)
    final_sent_msgs = fake_client.chat.completions.calls[-1]["messages"]
    assert count_active_images(final_sent_msgs) == 3

    evicted_texts = [
        part["text"]
        for m in final_sent_msgs
        if isinstance(m.get("content"), list)
        for part in m["content"]
        if isinstance(part, dict) and part.get("type") == "text" and "[Evicted visual attachment:" in part.get("text", "")
    ]
    assert len(evicted_texts) == 2
    assert "sheet_1.png" in evicted_texts[0]
    assert "sheet_2.png" in evicted_texts[1]
    assert "call view_image again if needed" in evicted_texts[0]

    # Direct unit test of evict_old_images on a multi-image message
    sample_msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Image: /app/a.png (100x100)"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                {"type": "text", "text": "Image: /app/b.png (100x100)"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBB"}},
                {"type": "text", "text": "Image: /app/c.png (100x100)"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,CCC"}},
            ],
        }
    ]
    evicted_n = evict_old_images(sample_msgs, max_active_images=1)
    assert evicted_n == 2
    assert count_active_images(sample_msgs) == 1
    assert sample_msgs[0]["content"][5]["type"] == "image_url"


@pytest.mark.asyncio
async def test_max_turns_cap_pacing_nudges_and_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify MAX_TURNS hard stop, early-write G=1 pacing nudge, wrap-up nudge, and telemetry."""
    monkeypatch.setenv("MAX_TURNS", "10")
    workdir = tmp_path / "app"
    workdir.mkdir()

    # 12 tool turns without ever writing a deliverable -> hits early-write nudge (turn 5), wrap-up (turn 5), hard stop (turn 10) + finish call
    turns = [_tool_turn(f"b{i}", "bash", {"command": "echo working"}) for i in range(1, 13)] + [
        _text_turn("Final summary at MAX_TURNS.")
    ]
    fake_client, frames, agent = await _run_ws_agent(
        workdir,
        tmp_path / "state",
        turns,
        instruction="Inspect drawings and produce output/solution.py.",
    )

    assert agent.max_turns == 10
    # 10 working turns + 1 finish(tool_choice="none") call = 11 completion calls
    assert len(fake_client.chat.completions.calls) == 11
    assert fake_client.chat.completions.calls[-1]["tool_choice"] == "none"

    done_frames = [f for f in frames if f.get("type") == "done"]
    assert len(done_frames) == 1

    # With MAX_TURNS=10, early_turn = min(10, max(5, int(10 * 0.12))) = 5 and wrap_turn = 5
    turn3_msgs = fake_client.chat.completions.calls[2]["messages"]
    assert not any("[PACING]" in str(m.get("content", "")) for m in turn3_msgs)
    turn5_msgs = fake_client.chat.completions.calls[4]["messages"]
    assert any("[PACING]" in str(m.get("content", "")) for m in turn5_msgs)
    assert any("[CRITICAL-DELIVERABLE-MISSING]" in str(m.get("content", "")) for m in turn5_msgs)
    assert not any("[WRAP-UP]" in str(m.get("content", "")) for m in turn5_msgs)

    # Verify per-turn telemetry output on stderr
    captured_err = capsys.readouterr().err
    assert "[wm-ple] turn=1/10 " in captured_err
    assert "[wm-ple] turn=10/10 " in captured_err
    assert "tools=[bash]" in captured_err


@pytest.mark.asyncio
async def test_early_write_suppresses_pacing_nudge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If a deliverable is written before early_turn, the [PACING] warning is NOT injected."""
    monkeypatch.setenv("MAX_TURNS", "10")
    workdir = tmp_path / "app"
    workdir.mkdir()

    turns = [
        _tool_turn("w1", "write_file", {"path": "output/solution.py", "content": "print('G=1')\n"}),
        _tool_turn("b2", "bash", {"command": "echo step2"}),
        _tool_turn("b3", "bash", {"command": "echo step3"}),
        _tool_turn("b4", "bash", {"command": "echo step4"}),
        _tool_turn("b5", "bash", {"command": "echo step5"}),
        _text_turn("Completed early deliverable."),
    ]
    fake_client, _, agent = await _run_ws_agent(
        workdir,
        tmp_path / "state",
        turns,
        instruction="Inspect drawings and produce output/solution.py.",
    )
    assert agent.has_deliverable_write is True
    turn5_msgs = fake_client.chat.completions.calls[4]["messages"]
    assert not any("[PACING]" in str(m.get("content", "")) for m in turn5_msgs)
    assert any("[WRAP-UP]" in str(m.get("content", "")) for m in turn5_msgs)


@pytest.mark.asyncio
async def test_early_turn10_pacing_and_followups_at_100_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At MAX_TURNS=100, initial [PACING] fires at Turn 10 and follow-ups fire at Turns 25 and 50."""
    monkeypatch.setenv("MAX_TURNS", "100")
    workdir = tmp_path / "app"
    workdir.mkdir()

    # 50 read_file/non-write turns so neither bash nor deliverable write occurs initially, then write output/solution.py
    (workdir / "notes.txt").write_text("spec\n", encoding="utf-8")
    turns = [_tool_turn(f"r{i}", "read_file", {"path": "notes.txt"}) for i in range(1, 51)] + [
        _tool_turn("w51", "write_file", {"path": "output/solution.py", "content": "print('ok')\n"}),
        _text_turn("Done after 51 turns."),
    ]
    fake_client, _, agent = await _run_ws_agent(
        workdir,
        tmp_path / "state",
        turns,
        instruction="Inspect drawings and produce output/solution.py.",
    )
    assert agent.max_turns == 100

    # Turn 9 has no pacing; Turn 10 has initial pacing
    assert not any("[PACING]" in str(m.get("content", "")) for m in fake_client.chat.completions.calls[8]["messages"])
    turn10_pacing = [
        str(m.get("content", ""))
        for m in fake_client.chat.completions.calls[9]["messages"]
        if "[PACING]" in str(m.get("content", ""))
    ]
    assert len(turn10_pacing) == 1
    assert "turn 10/100" in turn10_pacing[0]
    assert "no bash execution or deliverable write" in turn10_pacing[0]

    # Turn 25 adds 25% follow-up; Turn 50 adds 50% follow-up
    turn25_pacing = [
        str(m.get("content", ""))
        for m in fake_client.chat.completions.calls[24]["messages"]
        if "[PACING]" in str(m.get("content", ""))
    ]
    assert len(turn25_pacing) == 2
    assert "25% budget check" in turn25_pacing[1]

    turn50_pacing = [
        str(m.get("content", ""))
        for m in fake_client.chat.completions.calls[49]["messages"]
        if "[PACING]" in str(m.get("content", ""))
    ]
    assert len(turn50_pacing) == 3
    assert "50% budget check" in turn50_pacing[2]


@pytest.mark.asyncio
async def test_structured_first_prompt_and_consecutive_view_image_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify structured-data-first prompt and MAX_CONSECUTIVE_IMAGE_TURNS steering guard."""
    assert "Structured-Data-First" in serve.SYSTEM
    assert "BEFORE calling `view_image`" in serve.SYSTEM

    monkeypatch.setenv("MAX_CONSECUTIVE_IMAGE_TURNS", "4")
    workdir = tmp_path / "app"
    workdir.mkdir()
    (workdir / "plan.png").write_bytes(_make_image_bytes(320, 240, "PNG"))

    # 4 consecutive view_image turns -> Turn 5 sees [IMAGE-GUARD]; Turn 5 runs bash (resets streak);
    # Turns 6-7 view_image again -> streak is only 2, so Turn 7 does NOT re-trigger guard.
    turns = [
        _tool_turn("v1", "view_image", {"path": "plan.png"}),
        _tool_turn("v2", "view_image", {"path": "plan.png"}),
        _tool_turn("v3", "view_image", {"path": "plan.png"}),
        _tool_turn("v4", "view_image", {"path": "plan.png"}),
        _tool_turn("b5", "bash", {"command": "ls -la"}),
        _tool_turn("v6", "view_image", {"path": "plan.png"}),
        _tool_turn("v7", "view_image", {"path": "plan.png"}),
        _text_turn("Finished after inspecting structured files."),
    ]
    fake_client, frames, agent = await _run_ws_agent(workdir, tmp_path / "state", turns)
    assert any(f.get("type") == "done" for f in frames)
    assert agent.max_consecutive_image_turns == 4
    assert agent.has_bash_exec is True

    # Turns 1..4 do not have [IMAGE-GUARD]
    for idx in range(4):
        assert not any("[IMAGE-GUARD]" in str(m.get("content", "")) for m in fake_client.chat.completions.calls[idx]["messages"])

    # Turn 5 (after 4 consecutive view_image turns) receives [IMAGE-GUARD]
    turn5_text = json.dumps(fake_client.chat.completions.calls[4]["messages"])
    assert "[IMAGE-GUARD]" in turn5_text
    assert "4 consecutive turns" in turn5_text
    assert "G=1 candidate deliverable" in turn5_text

    # After Turn 5 bash reset, Turn 7 (streak=2) should have no new [IMAGE-GUARD]
    turn7_guard_count = json.dumps(fake_client.chat.completions.calls[6]["messages"]).count("[IMAGE-GUARD]")
    assert turn7_guard_count == 1


@pytest.mark.asyncio
async def test_retryable_5xx_530_and_connection_reset_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify bounded exponential backoff retry on 530/502 and ConnectionResetError with injectable sleep."""
    monkeypatch.setenv("MAX_API_RETRIES", "3")
    workdir = tmp_path / "app"
    workdir.mkdir()

    class _StatusErr(serve._APIStatusError):
        def __init__(self, status_code: int, message: str = "upstream error") -> None:
            Exception.__init__(self, message)
            self.status_code = status_code
            self.message = message

    class _FlakyCompletions:
        def __init__(self, outcomes: list[Any]) -> None:
            self._outcomes = list(outcomes)
            self.calls: list[dict[str, Any]] = []

        async def create(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            nxt = self._outcomes.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            from tests.test_protocol import _FakeStream

            return _FakeStream(nxt)

    class _FlakyClient:
        def __init__(self, outcomes: list[Any]) -> None:
            import types

            self.chat = types.SimpleNamespace(completions=_FlakyCompletions(outcomes))

    # 1. Transient 530 -> 502 -> ConnectionResetError -> 200 OK on 4th attempt
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    flaky_ok = _FlakyClient([
        _StatusErr(530, "Cloudflare 530"),
        _StatusErr(502, "Bad Gateway"),
        ConnectionResetError("Connection reset by peer"),
        _text_turn("Recovered after transient errors."),
    ])
    client_ok, frames_ok, _ = await _run_ws_agent(
        workdir,
        tmp_path / "state_ok",
        turns=[],
        sleep_fn=fake_sleep,
        client=flaky_ok,
    )
    assert len(client_ok.chat.completions.calls) == 4
    assert sleeps == [2.0, 5.0, 10.0]
    done_ok = [f for f in frames_ok if f.get("type") == "done"]
    assert len(done_ok) == 1
    assert "Recovered" in done_ok[0]["final_message"]

    # 2. Exhausting MAX_API_RETRIES=3 raises after 4 attempts (3 sleeps)
    sleeps_fail: list[float] = []

    async def fake_sleep_fail(delay: float) -> None:
        sleeps_fail.append(delay)

    flaky_exhaust = _FlakyClient([
        _StatusErr(530, "Cloudflare 530 #1"),
        _StatusErr(530, "Cloudflare 530 #2"),
        _StatusErr(503, "Service Unavailable #3"),
        _StatusErr(524, "Origin Timeout #4"),
    ])
    _, frames_err, _ = await _run_ws_agent(
        workdir,
        tmp_path / "state_err",
        turns=[],
        sleep_fn=fake_sleep_fail,
        client=flaky_exhaust,
    )
    assert len(flaky_exhaust.chat.completions.calls) == 4
    assert sleeps_fail == [2.0, 5.0, 10.0]
    assert any(f.get("type") == "error" for f in frames_err)

    # 3. Non-retryable 401 fails immediately with zero sleeps
    sleeps_401: list[float] = []

    async def fake_sleep_401(delay: float) -> None:
        sleeps_401.append(delay)

    client_401 = _FlakyClient([_StatusErr(401, "Unauthorized")])
    _, frames_401, _ = await _run_ws_agent(
        workdir,
        tmp_path / "state_401",
        turns=[],
        sleep_fn=fake_sleep_401,
        client=client_401,
    )
    assert len(client_401.chat.completions.calls) == 1
    assert sleeps_401 == []
    assert any(f.get("type") == "error" for f in frames_401)
