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
    agent_timeout_sec: int = 600,
) -> tuple[_ScriptedClient, list[dict[str, Any]], serve.Agent]:
    fake_client = _SnapshotClient(turns)
    captured_agent: list[serve.Agent] = []

    async def handler(session: taskbridge.Session) -> str:
        agent = serve.Agent(
            session,
            client=fake_client,
            model_name="gemini-4-hydrogen",
            state_dir=state_dir,
            max_turns=max_turns,
            max_active_images=max_active_images,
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
                "instruction": "Inspect drawings and produce output/solution.py.",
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
    """Verify MAX_TURNS hard stop, 30% early-write G=1 pacing nudge, wrap-up nudge, and telemetry."""
    monkeypatch.setenv("MAX_TURNS", "10")
    workdir = tmp_path / "app"
    workdir.mkdir()

    # 12 tool turns without ever writing a deliverable -> hits 30% nudge (turn 3), wrap-up (turn 5), hard stop (turn 10) + finish call
    turns = [_tool_turn(f"b{i}", "bash", {"command": "echo working"}) for i in range(1, 13)] + [
        _text_turn("Final summary at MAX_TURNS.")
    ]
    fake_client, frames, agent = await _run_ws_agent(workdir, tmp_path / "state", turns)

    assert agent.max_turns == 10
    # 10 working turns + 1 finish(tool_choice="none") call = 11 completion calls
    assert len(fake_client.chat.completions.calls) == 11
    assert fake_client.chat.completions.calls[-1]["tool_choice"] == "none"

    done_frames = [f for f in frames if f.get("type") == "done"]
    assert len(done_frames) == 1

    # Inspect messages sent on turn 3 (30% of 10) and turn 5 (10 - 5)
    turn3_msgs = fake_client.chat.completions.calls[2]["messages"]
    assert any("[PACING]" in str(m.get("content", "")) for m in turn3_msgs)
    turn5_msgs = fake_client.chat.completions.calls[4]["messages"]
    assert any("[WRAP-UP]" in str(m.get("content", "")) for m in turn5_msgs)

    # Verify per-turn telemetry output on stderr
    captured_err = capsys.readouterr().err
    assert "[wm-ple] turn=1/10 " in captured_err
    assert "[wm-ple] turn=10/10 " in captured_err
    assert "tools=[bash]" in captured_err


@pytest.mark.asyncio
async def test_early_write_suppresses_30pct_pacing_nudge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If a deliverable is written before 30% budget, the [PACING] warning is NOT injected."""
    monkeypatch.setenv("MAX_TURNS", "10")
    workdir = tmp_path / "app"
    workdir.mkdir()

    turns = [
        _tool_turn("w1", "write_file", {"path": "output/solution.py", "content": "print('G=1')\n"}),
        _tool_turn("b2", "bash", {"command": "echo step2"}),
        _tool_turn("b3", "bash", {"command": "echo step3"}),
        _text_turn("Completed early deliverable."),
    ]
    fake_client, _, agent = await _run_ws_agent(workdir, tmp_path / "state", turns)
    assert agent.has_deliverable_write is True
    turn3_msgs = fake_client.chat.completions.calls[2]["messages"]
    assert not any("[PACING]" in str(m.get("content", "")) for m in turn3_msgs)
