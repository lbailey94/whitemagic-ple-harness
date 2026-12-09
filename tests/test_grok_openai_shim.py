"""Unit tests for `scripts/grok_openai_shim.py` multimodal `image_url` forwarding & tool parsing."""

from __future__ import annotations

import base64
import io
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from scripts import grok_openai_shim as shim


def _sample_png_bytes() -> bytes:
    return (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00"
        b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
    )


def test_format_prompt_preserves_view_image_multimodal_parts(tmp_path: Path) -> None:
    png_bytes = _sample_png_bytes()
    b64 = base64.b64encode(png_bytes).decode("ascii")
    messages = [
        {"role": "system", "content": "System rules"},
        {"role": "user", "content": "Inspect drawing A-101.png"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "view_image", "arguments": '{"path": "A-101.png"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": '{"ok": true, "path": "/app/files/A-101.png"}'},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Visual attachment(s) from turn 2 (1 image(s)):"},
                {"type": "text", "text": "Image: A-101.png (800x600, orig 2400x1800)"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}},
            ],
        },
    ]
    tools = [{"type": "function", "function": {"name": "pin_invariant", "description": "Pin value", "parameters": {}}}]

    prompt = shim._format_prompt(messages, tools, workspace_dir=tmp_path)

    assert "Visual attachment(s) from turn 2 (1 image(s)):" in prompt
    assert "Image: A-101.png (800x600, orig 2400x1800)" in prompt
    assert "[image_url path=" in prompt
    assert "mime=image/png" in prompt
    assert f"bytes={len(png_bytes)}" in prompt
    assert "detail=high" in prompt
    assert "inspect that file in your workspace first" in prompt

    saved_files = list((tmp_path / "_shim_images").glob("img_*.png"))
    assert len(saved_files) == 1
    assert saved_files[0].read_bytes() == png_bytes


def test_format_prompt_preserves_image_markers_alongside_long_text_and_remote_urls(tmp_path: Path) -> None:
    png_bytes = _sample_png_bytes()
    b64 = base64.b64encode(png_bytes).decode("ascii")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "X" * 9000},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "low"}},
                {"type": "input_image", "image_url": "https://example.org/sheet_2.png", "detail": "auto"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,!!!invalid!!!"}},
            ],
        }
    ]
    prompt = shim._format_prompt(messages, None, workspace_dir=tmp_path)

    assert "...[truncated]..." in prompt
    assert "[image_url path=" in prompt
    assert "detail=low" in prompt
    assert "[image_url url=https://example.org/sheet_2.png detail=auto]" in prompt
    assert "[image_url mime=image/jpeg decode_error=invalid_base64]" in prompt


def test_select_history_keeps_system_and_initial_instruction_on_long_runs(tmp_path: Path) -> None:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "SYSTEM_DIRECTIVE"},
        {"role": "user", "content": "INITIAL_TASK_PROMPT"},
    ]
    for i in range(20):
        messages.append({"role": "assistant", "content": f"step-{i}"})

    prompt = shim._format_prompt(messages, None, workspace_dir=tmp_path)
    assert "SYSTEM_DIRECTIVE" in prompt
    assert "INITIAL_TASK_PROMPT" in prompt
    assert "step-19" in prompt
    assert "step-0" not in prompt


def test_extract_json_obj_handles_preamble_with_braces() -> None:
    raw = (
        "I'll read the workspace image {sheet A-101} first and then call the tool.\n"
        '{"tool_calls": [{"name": "pin_invariant", "arguments": {"key": "span", "value": "24 ft"}}]}'
    )
    parsed = shim._extract_json_obj(raw)
    assert parsed == {"tool_calls": [{"name": "pin_invariant", "arguments": {"key": "span", "value": "24 ft"}}]}


def test_http_endpoint_forwards_image_url_and_blocks_claude_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[tuple[str, str]] = []

    def _fake_call_grok(prompt: str, model: str, workspace_dir: Any = tmp_path) -> tuple[str, dict[str, int]]:
        use_model = model if model.startswith("grok-") else shim.DEFAULT_MODEL
        captured.append((prompt, use_model))
        return (
            'I read the attached image. {"tool_calls": [{"name": "bash", "arguments": {"cmd": "echo ok"}}]}',
            {"prompt_tokens": 120, "completion_tokens": 25, "total_tokens": 145, "prompt_tokens_details": {"cached_tokens": 0}},
        )

    monkeypatch.setattr(shim, "EMPTY_WS", str(tmp_path))
    monkeypatch.setattr(shim, "API_KEY", "test-key")
    monkeypatch.setattr(shim, "_call_grok", _fake_call_grok)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), shim.Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        png_bytes = _sample_png_bytes()
        b64 = base64.b64encode(png_bytes).decode("ascii")
        payload = {
            "model": "claude-sonnet-4-6",
            "stream": False,
            "tools": [{"type": "function", "function": {"name": "bash", "description": "Run cmd", "parameters": {}}}],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Check attached view_image sheet."},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}},
                    ],
                }
            ],
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": "Bearer test-key", "Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        assert len(captured) == 1
        sent_prompt, sent_model = captured[0]
        assert sent_model == shim.DEFAULT_MODEL
        assert "claude" not in sent_model
        assert "[image_url path=" in sent_prompt
        assert body["choices"][0]["finish_reason"] == "tool_calls"
        assert body["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "bash"
    finally:
        srv.shutdown()
        srv.server_close()


def test_call_grok_retries_transient_failure_and_blocks_claude(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    class _FakeProc:
        def __init__(self, rc: int, stdout: str = "", stderr: str = "") -> None:
            self.returncode = rc
            self.stdout = stdout
            self.stderr = stderr

    def _fake_run(cmd: list[str], **_kwargs: Any) -> _FakeProc:
        calls.append(cmd)
        if len(calls) == 1:
            return _FakeProc(1, stderr="Connection lost")
        return _FakeProc(
            0,
            stdout=json.dumps({"result": '{"content": "ok"}', "usage": {"inputTokens": 10, "outputTokens": 5}}),
        )

    monkeypatch.setattr(shim.subprocess, "run", _fake_run)
    monkeypatch.setattr(shim.time, "sleep", lambda _s: None)

    result, usage = shim._call_grok("hello", "claude-opus-4-6", workspace_dir=tmp_path, max_attempts=2)
    assert len(calls) == 2
    model_arg = calls[0][calls[0].index("--model") + 1]
    assert model_arg == shim.DEFAULT_MODEL
    assert "claude" not in model_arg
    assert result == '{"content": "ok"}'
    assert usage["total_tokens"] == 15


@pytest.mark.parametrize(
    ("payload", "expected_names", "expected_args"),
    [
        (
            [{"name": "bash", "arguments": {"cmd": "ls"}}, {"name": "read_file", "args": {"path": "a.txt"}}],
            ["bash", "read_file"],
            ['{"cmd": "ls"}', '{"path": "a.txt"}'],
        ),
        (
            {"tool_calls": {"name": "bash", "arguments": {"cmd": "pwd"}}},
            ["bash"],
            ['{"cmd": "pwd"}'],
        ),
        (
            {"name": "pin_invariant", "args": {"key": "qz", "value": "30"}},
            ["pin_invariant"],
            ['{"key": "qz", "value": "30"}'],
        ),
        (
            {"function": {"name": "bash", "arguments": '{"cmd": "date"}'}},
            ["bash"],
            ['{"cmd": "date"}'],
        ),
        (
            {"tool_calls": [{"function": {"name": "verify", "args": {"ok": True}}}]},
            ["verify"],
            ['{"ok": true}'],
        ),
        (
            {"content": "done"},
            [],
            [],
        ),
    ],
)
def test_rc_e_normalize_tool_calls_shapes(
    payload: Any,
    expected_names: list[str],
    expected_args: list[str],
) -> None:
    tcs = shim._normalize_tool_calls(payload)
    assert [tc["function"]["name"] for tc in tcs] == expected_names
    assert [tc["function"]["arguments"] for tc in tcs] == expected_args
    assert [tc["index"] for tc in tcs] == list(range(len(expected_names)))
    for tc in tcs:
        assert tc["id"].startswith("call_")
        assert tc["type"] == "function"


def test_rc_e_handler_one_shot_json_repair_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def _fake_call_grok(
        prompt: str,
        model: str,
        workspace_dir: Any = tmp_path,
        max_attempts: int = 2,
    ) -> tuple[str, dict[str, int]]:
        calls.append({"prompt": prompt, "model": model, "max_attempts": max_attempts})
        if len(calls) == 1:
            return (
                "I will inspect the files using bash now.",
                {"prompt_tokens": 100, "completion_tokens": 12, "total_tokens": 112},
            )
        return (
            '{"name": "bash", "args": {"cmd": "ls -la"}}',
            {"prompt_tokens": 140, "completion_tokens": 18, "total_tokens": 158},
        )

    monkeypatch.setattr(shim, "EMPTY_WS", str(tmp_path))
    monkeypatch.setattr(shim, "API_KEY", "test-key")
    monkeypatch.setattr(shim, "_call_grok", _fake_call_grok)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), shim.Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        payload = {
            "model": "grok-4.7-low",
            "stream": False,
            "tools": [{"type": "function", "function": {"name": "bash", "description": "Run cmd", "parameters": {}}}],
            "messages": [{"role": "user", "content": "List workspace files."}],
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": "Bearer test-key", "Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        assert len(calls) == 2
        assert calls[1]["max_attempts"] == 1
        assert "not valid tool-call JSON" in calls[1]["prompt"]
        assert "I will inspect the files using bash now." in calls[1]["prompt"]
        assert body["choices"][0]["finish_reason"] == "tool_calls"
        assert body["choices"][0]["message"]["content"] == ""
        tc = body["choices"][0]["message"]["tool_calls"][0]
        assert tc["function"]["name"] == "bash"
        assert json.loads(tc["function"]["arguments"]) == {"cmd": "ls -la"}
        assert body["usage"]["prompt_tokens"] == 240
        assert body["usage"]["completion_tokens"] == 30
        assert body["usage"]["total_tokens"] == 270
    finally:
        srv.shutdown()
        srv.server_close()


def test_call_grok_timeout_error_is_concise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess as sp

    def _raise_timeout(*args: Any, **kwargs: Any) -> Any:
        raise sp.TimeoutExpired(cmd=["cursor-agent", "-p", "SECRET_HUGE_PROMPT"], timeout=300)

    monkeypatch.setattr(shim, "TIMEOUT_SEC", 300)
    monkeypatch.setattr(shim.subprocess, "run", _raise_timeout)
    monkeypatch.setattr(shim.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="cursor-agent timed out after 300s") as exc_info:
        shim._call_grok("hello", "grok-4.7-low", workspace_dir=tmp_path, max_attempts=2)
    assert "SECRET_HUGE_PROMPT" not in str(exc_info.value)
