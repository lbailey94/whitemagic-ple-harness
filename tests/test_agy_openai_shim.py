# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for scripts/agy_openai_shim.py (Path 3b / Option C)."""

from __future__ import annotations

import json
import threading
import time
import urllib.request

import pytest

from scripts import agy_openai_shim as shim


def test_refuses_real_server_without_ack_agy_quota() -> None:
    with pytest.raises(RuntimeError, match="--ack-agy-quota"):
        shim.create_shim_server(
            host="127.0.0.1",
            port=0,
            token="test-token",
            mock=False,
            ack_agy_quota=False,
        )


def test_mock_self_check_auth_model_allowlist_and_cap() -> None:
    res = shim.run_mock_self_check()
    assert res["ok"] is True
    assert res["unauth_status"] == 401
    assert res["forbidden_model_status"] == 400
    assert res["chat_status"] == 200
    assert res["oversize_status"] == 413
    assert res["models_count"] == len(shim.ALLOWED_GEMINI_MODELS)


def test_build_subprocess_env_strips_vertex_claude_proxy() -> None:
    dirty = {
        "PATH": "/usr/bin",
        "VERTEXAI_PROJECT": "p",
        "GOOGLE_APPLICATION_CREDENTIALS": "/tmp/adc.json",
        "MODEL_PROXY_URL": "http://localhost:4000",
        "ANTHROPIC_API_KEY": "sk-ant-123",
    }
    clean = shim.build_subprocess_env(dirty)
    for k in shim.STRIPPED_ENV_KEYS:
        assert k not in clean
    assert clean["NO_VERTEX"] == "1"
    assert clean["NO_CLAUDE"] == "1"
    assert clean["NO_GROK"] == "1"


def test_build_agy_command_safe_flags() -> None:
    cmd = shim.build_agy_command("gemini-4-hydrogen")
    assert cmd[:7] == [
        "agy",
        "-p",
        "--output-format",
        "json",
        "--disable-slash-commands",
        "--no-server",
        "--sandbox",
    ]
    assert cmd[-2:] == ["--model", "gemini-4-hydrogen"]


def test_validate_model_id_blocks_forbidden_and_slash() -> None:
    assert shim.validate_model_id("gemini-4-hydrogen") is None
    assert shim.validate_model_id("claude-opus-5-5") is not None
    assert shim.validate_model_id("grok-3") is not None
    assert shim.validate_model_id("vertex/gemini-4-hydrogen") is not None
    assert shim.validate_model_id("google-cloud/gemini-4-hydrogen") is not None


def test_concurrency_one_lock_serializes_backend() -> None:
    active = 0
    max_active = 0
    guard = threading.Lock()

    def _slow_backend(model: str, prompt: str) -> str:
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with guard:
            active -= 1
        return f"ok:{model}"

    token = "conc-token"
    server = shim.create_shim_server(
        host="127.0.0.1",
        port=0,
        token=token,
        mock=True,
        backend_fn=_slow_backend,
    )
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        def _hit() -> int:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "model": "gemini-4-hydrogen",
                    "messages": [{"role": "user", "content": "hi"}],
                }).encode("utf-8"),
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {token}",
                },
            )
            with opener.open(req, timeout=5.0) as resp:
                return int(resp.status)

        results: list[int] = []
        threads = [threading.Thread(target=lambda: results.append(_hit())) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        assert results == [200, 200, 200]
        assert max_active == 1
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=2.0)
