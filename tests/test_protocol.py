"""Protocol, WebSocket serve.py, ZDR runtime, and repo hygiene tests."""

from __future__ import annotations

import asyncio
import base64
import json
import types
from pathlib import Path
from typing import Any

import pytest
import yaml
from websockets.asyncio.client import connect as ws_connect
from websockets.asyncio.server import serve as ws_serve

import serve
import taskbridge
from harness.config import ZDRViolationError


class _FakeDelta:
    def __init__(self, content: str | None = None, tool_calls: list[Any] | None = None):
        self.content = content
        self.tool_calls = tool_calls
        self.reasoning_content = None
        self.reasoning = None
        self.model_extra = {}


class _FakeFunctionDelta:
    def __init__(self, name: str | None = None, arguments: str | None = None):
        self.name = name
        self.arguments = arguments
        self.model_extra = {}


class _FakeToolCallDelta:
    def __init__(self, index: int, call_id: str | None, name: str | None, arguments: str | None):
        self.index = index
        self.id = call_id
        self.function = _FakeFunctionDelta(name=name, arguments=arguments)
        self.model_extra = {}


class _FakeChoice:
    def __init__(self, delta: _FakeDelta, finish_reason: str | None = None):
        self.delta = delta
        self.finish_reason = finish_reason


class _FakeUsage:
    def __init__(self, prompt_tokens: int = 100, completion_tokens: int = 40, cached_tokens: int = 10):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.prompt_tokens_details = types.SimpleNamespace(cached_tokens=cached_tokens)


class _FakeChunk:
    def __init__(self, choices: list[_FakeChoice], usage: _FakeUsage | None = None):
        self.choices = choices
        self.usage = usage


class _FakeStream:
    def __init__(self, chunks: list[_FakeChunk]):
        self._chunks = list(chunks)

    def __aiter__(self):
        self._iter = iter(self._chunks)
        return self

    async def __anext__(self):
        try:
            return next(self._iter)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


class _ScriptedCompletions:
    def __init__(self, turns: list[list[_FakeChunk]]):
        self._turns = list(turns)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> _FakeStream:
        self.calls.append(kwargs)
        chunks = self._turns.pop(0)
        return _FakeStream(chunks)


class _ScriptedClient:
    def __init__(self, turns: list[list[_FakeChunk]]):
        self.chat = types.SimpleNamespace(completions=_ScriptedCompletions(turns))


def _tool_turn(call_id: str, name: str, args: dict[str, Any]) -> list[_FakeChunk]:
    return [
        _FakeChunk([
            _FakeChoice(
                _FakeDelta(
                    tool_calls=[_FakeToolCallDelta(0, call_id, name, json.dumps(args))]
                ),
                finish_reason="tool_calls",
            )
        ], usage=_FakeUsage(120, 30, 20))
    ]


def _text_turn(text: str) -> list[_FakeChunk]:
    return [
        _FakeChunk([
            _FakeChoice(_FakeDelta(content=text), finish_reason="stop")
        ], usage=_FakeUsage(150, 25, 40))
    ]


@pytest.mark.asyncio
async def test_serve_websocket_protocol_g1_checkpoint_and_rollback(tmp_path: Path) -> None:
    """Verify full taskbridge WebSocket roundtrip, G=1 snapshot, and G=0 container file rollback."""
    workdir = tmp_path / "container_app"
    workdir.mkdir()
    (workdir / "loads.csv").write_text("id,load_kn\n1,100\n", encoding="utf-8")

    # Scripted model:
    # 1. index_workspace
    # 2. pin_invariant
    # 3. write_file -> out.json (compliant G=1)
    # 4. verify_and_checkpoint (G=1, snapshots out.json)
    # 5. write_file -> out.json (mutated/broken G=0)
    # 6. verify_and_checkpoint (G=0 -> rolls back out.json to G=1 bytes!)
    # 7. Final text summary
    good_payload = {
        "summary": "Compliant beam",
        "quantities": {"util": {"value": 0.80, "unit": "ratio"}, "cost": {"value": 120.0, "unit": "1"}},
        "claims": [{"id": "C1", "clause": "AISC-360", "metric_key": "util", "value": 0.80, "unit": "ratio"}],
    }
    bad_payload = {
        "summary": "Overstressed beam",
        "quantities": {"util": {"value": 1.25, "unit": "ratio"}, "cost": {"value": 80.0, "unit": "1"}},
        "claims": [{"id": "C1", "clause": "AISC-360", "metric_key": "util", "value": 1.25, "unit": "ratio"}],
    }
    constraints = [{"constraint_id": "max_util", "metric_key": "util", "op": "<=", "limit": 1.0, "unit": "ratio", "hard": True}]

    turns = [
        _tool_turn("c1", "index_workspace", {"workdir": str(workdir)}),
        _tool_turn("c2", "pin_invariant", {"key": "gamma_d", "value": "1.2", "unit": "ratio", "source_clause": "ASCE-7"}),
        _tool_turn("c3", "write_file", {"path": "out.json", "content": json.dumps(good_payload)}),
        _tool_turn(
            "c4",
            "verify_and_checkpoint",
            {"deliverable": good_payload, "constraints": constraints, "deliverable_files": ["out.json"]},
        ),
        _tool_turn("c5", "write_file", {"path": "out.json", "content": json.dumps(bad_payload)}),
        _tool_turn(
            "c6",
            "verify_and_checkpoint",
            {"deliverable": bad_payload, "constraints": constraints, "deliverable_files": ["out.json"]},
        ),
        _text_turn("Delivered verified out.json with G=1."),
    ]
    fake_client = _ScriptedClient(turns)

    async def handler(session: taskbridge.Session) -> str:
        agent = serve.Agent(
            session,
            client=fake_client,
            model_name="gemini-4-hydrogen",
            state_dir=tmp_path / "serve_state",
        )
        return await agent.run()

    async def on_connect(ws):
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
                "session": "test-sess-001",
                "instruction": "Design compliant beam and write out.json.",
                "workdir": str(workdir),
                "limits": {"agent_timeout_sec": 600, "exec_timeout_sec": 60, "max_output_bytes": 100000, "max_write_bytes": 10000000},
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

    done_frames = [f for f in received_frames if f.get("type") == "done"]
    assert len(done_frames) == 1
    assert "out.json" in done_frames[0]["final_message"]
    assert any(f.get("type") == "usage" for f in received_frames)
    assert any(f.get("type") == "log" and "receipt_sha256=" in f.get("text", "") for f in received_frames)

    # Confirm out.json on disk was rolled back to the G=1 compliant deliverable!
    disk_data = json.loads((workdir / "out.json").read_text(encoding="utf-8"))
    assert disk_data["quantities"]["util"]["value"] == pytest.approx(0.80)


@pytest.mark.asyncio
async def test_serve_cancel_protocol_emits_done(tmp_path: Path) -> None:
    """Verify evaluator `cancel` frame interrupts cleanly and emits `done`."""

    class _SlowCompletions:
        async def create(self, **kwargs: Any):
            await asyncio.sleep(30.0)

    slow_client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=_SlowCompletions()))

    async def handler(session: taskbridge.Session) -> str:
        session.final_message = "Partial G=1 work saved."
        agent = serve.Agent(session, client=slow_client, model_name="gemini-4-hydrogen", state_dir=tmp_path / "s")
        return await agent.run()

    async def on_connect(ws):
        await taskbridge._session(ws, handler)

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
                "session": "cancel-test",
                "instruction": "Long task",
                "workdir": str(tmp_path),
                "limits": {"agent_timeout_sec": 600},
                "mcp_servers": [],
            }))
            await asyncio.sleep(0.15)
            await client_ws.send(json.dumps({"type": "cancel", "reason": "timeout"}))
            done_msg = None
            for _ in range(10):
                msg = json.loads(await asyncio.wait_for(client_ws.recv(), timeout=5.0))
                if msg.get("type") == "done":
                    done_msg = msg
                    break
            assert done_msg is not None
            assert "Partial G=1 work saved." in done_msg["final_message"]


def test_zdr_runtime_guard_and_submission_yaml() -> None:
    serve.validate_zdr_runtime(model_name="gemini-4-hydrogen", base_url="https://gateway.example.com/v1")
    serve.validate_zdr_runtime(model_name="gemini-4-hydrogen", base_url="http://host.docker.internal:4000/v1")
    serve.validate_zdr_runtime(model_name="gemini-4-hydrogen", base_url="http://egress:8080/v1")
    serve.validate_zdr_runtime(model_name="gemini-4-hydrogen", base_url="http://172.17.0.1:4000/v1")
    serve.validate_zdr_runtime(model_name="gemini-4-hydrogen", base_url="http://gateway.docker.internal:4000/v1")
    serve.validate_zdr_runtime(model_name="gemini-4-hydrogen", base_url="http://[::1]:4000/v1")

    with pytest.raises(ZDRViolationError):
        serve.validate_zdr_runtime(model_name="qwen:free", base_url="https://openrouter.ai/api/v1")
    with pytest.raises(ZDRViolationError):
        serve.validate_zdr_runtime(model_name="gemini-4-hydrogen", base_url="http://insecure.remote.org/v1")

    repo_root = Path(__file__).resolve().parents[1]
    sub = yaml.safe_load((repo_root / "submission.yaml").read_text(encoding="utf-8"))
    assert sub["name"] == "whitemagic-ple-harness"
    assert sub["model_api"] == "google-cloud/gemini-4-hydrogen"
    assert "{src}/serve.py" in sub["serve"]
    assert "{src}/requirements.txt" in sub["install"]


def test_zero_local_home_leaks_and_apache_license() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    forbidden = "/home/" + "lucas"
    leaks: list[str] = []
    for path in repo_root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in {".git", ".pytest_cache", "__pycache__", ".venv", "runs"} for part in path.parts):
            continue
        if path.suffix in {".py", ".yaml", ".yml", ".md", ".txt", ".toml"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            if forbidden in text:
                leaks.append(path.relative_to(repo_root).as_posix())
    assert leaks == []
    assert "Apache License" in (repo_root / "LICENSE").read_text(encoding="utf-8")
