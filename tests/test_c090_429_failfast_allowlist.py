# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for C-090 429 RPD fail-fast, retry cap, helium allowlist, and image caps."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading
import types
from typing import Any
import urllib.error
import urllib.request

import pytest

from harness.context_waterfall import evict_old_images
from scripts import ai_studio_model_proxy as proxy
import serve
from tests.test_v28_g1_hillclimb import _local_session


def _no_proxy_open(req: urllib.request.Request) -> tuple[int, dict[str, Any]]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=10) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


def _serve_status_sequence(
    responses: list[tuple[int, dict[str, Any], dict[str, str]]],
) -> tuple[HTTPServer, str, list[int]]:
    seen_codes: list[int] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(length)
            idx = min(len(seen_codes), len(responses) - 1)
            code, payload, hdrs = responses[idx]
            seen_codes.append(code)
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            for k, v in hdrs.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    up = HTTPServer(("127.0.0.1", 0), _Handler)
    up_url = f"http://127.0.0.1:{up.server_address[1]}"
    threading.Thread(target=up.serve_forever, daemon=True).start()
    return up, up_url, seen_codes


@pytest.mark.parametrize(
    "payload,headers",
    [
        (
            {
                "error": {
                    "code": 429,
                    "status": "RESOURCE_EXHAUSTED",
                    "message": "Quota exceeded for metric: GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                }
            },
            {},
        ),
        (
            {
                "error": {
                    "code": 429,
                    "message": "Quota exhausted",
                    "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "47014s"}],
                }
            },
            {},
        ),
        (
            {"error": {"code": 429, "message": "Too many requests"}},
            {"Retry-After": "7200"},
        ),
    ],
)
def test_proxy_429_rpd_fails_fast_in_one_attempt(
    payload: dict[str, Any],
    headers: dict[str, str],
) -> None:
    sleeps: list[float] = []
    up, up_url, seen_codes = _serve_status_sequence([(429, payload, headers)])
    srv = proxy.make_proxy_server(
        host="127.0.0.1",
        port=0,
        proxy_key="test-proxy-key",
        gemini_api_key="test-ai-studio-key",
        upstream=up_url,
        sleep_fn=sleeps.append,
    )
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        code, _ = _no_proxy_open(urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"model": "gemini-4-hydrogen", "messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"Authorization": "Bearer test-proxy-key", "Content-Type": "application/json"},
            method="POST",
        ))
        assert code == 429
        assert seen_codes == [429]
        assert sleeps == []
    finally:
        srv.shutdown()
        srv.server_close()
        up.shutdown()
        up.server_close()


def test_proxy_default_max_retries_is_2_for_transient_503() -> None:
    assert proxy.DEFAULT_MAX_RETRIES == 2
    sleeps: list[float] = []
    up, up_url, seen_codes = _serve_status_sequence(
        [(503, {"error": {"code": 503, "message": "overloaded"}}, {})]
    )
    srv = proxy.make_proxy_server(
        host="127.0.0.1",
        port=0,
        proxy_key="test-proxy-key",
        gemini_api_key="test-ai-studio-key",
        upstream=up_url,
        base_backoff_sec=0.01,
        max_backoff_sec=0.05,
        sleep_fn=sleeps.append,
    )
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        code, _ = _no_proxy_open(urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"model": "gemini-4-hydrogen", "messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"Authorization": "Bearer test-proxy-key", "Content-Type": "application/json"},
            method="POST",
        ))
        assert code == 503
        # 1 initial attempt + DEFAULT_MAX_RETRIES (2) retries = 3 total attempts
        assert seen_codes == [503, 503, 503]
        assert len(sleeps) == 2
    finally:
        srv.shutdown()
        srv.server_close()
        up.shutdown()
        up.server_close()


def test_proxy_helium_allowlist_and_claude_grok_rejected() -> None:
    live_models = (
        "gemini-4-helium",
        "gemini-helium",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
    )
    for model in live_models:
        assert model in proxy.ALLOWED_GEMINI_MODELS
        norm, is_judge, err = proxy.normalize_model(model)
        assert err is None
        assert norm == model
        assert is_judge is False

        norm_pref, _, err_pref = proxy.normalize_model(f"google-cloud/{model}")
        assert err_pref is None
        assert norm_pref == model

    for alias, exp_openai, exp_native in (
        ("gemini-helium-low", "low", "LOW"),
        ("gemini-helium-medium", "medium", "MEDIUM"),
        ("gemini-helium-high", "high", "HIGH"),
    ):
        assert alias not in proxy.ALLOWED_GEMINI_MODELS
        norm, is_judge, err = proxy.normalize_model(alias)
        assert err is None
        assert norm == "gemini-4-helium"
        assert is_judge is False

        oai, err_oai = proxy.prepare_openai_payload({"model": f"google-cloud/{alias}", "messages": []})
        assert err_oai is None
        assert oai["model"] == "gemini-4-helium"
        assert oai["reasoning_effort"] == exp_openai

        nat_model, nat_body, err_nat = proxy.prepare_native_payload(alias, {"contents": []})
        assert err_nat is None
        assert nat_model == "gemini-4-helium"
        assert nat_body["generationConfig"]["thinkingConfig"]["thinkingLevel"] == exp_native

    # Tiny explicit maxOutputTokens on helium gets raised to HELIUM_MIN_OUTPUT_TOKENS
    _, nat_floor, err_floor = proxy.prepare_native_payload(
        "gemini-4-helium",
        {"contents": [], "generationConfig": {"maxOutputTokens": 16}},
    )
    assert err_floor is None
    assert nat_floor["generationConfig"]["maxOutputTokens"] == proxy.HELIUM_MIN_OUTPUT_TOKENS

    for disallowed in ("claude-opus-5-5", "claude-sonnet-4-6", "grok-4.7", "xai/grok-3", "anthropic/claude-3"):
        _, _, err = proxy.normalize_model(disallowed)
        assert err is not None
        assert "disallowed" in err


class _StatusErr(serve._APIStatusError):
    def __init__(
        self,
        status_code: int,
        message: str,
        headers: dict[str, str] | None = None,
        body: Any = None,
    ) -> None:
        Exception.__init__(self, message)
        self.status_code = status_code
        self.message = message
        self.headers = headers or {}
        self.body = body


class _AlwaysFailClient:
    def __init__(self, exc: Exception) -> None:
        self._exc = exc
        self.calls = 0

        class _Completions:
            def __init__(self, outer: _AlwaysFailClient) -> None:
                self._outer = outer

            async def create(self, **kwargs: Any) -> Any:
                self._outer.calls += 1
                raise self._outer._exc

        self.chat = types.SimpleNamespace(completions=_Completions(self))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc",
    [
        _StatusErr(429, "Quota exceeded: GenerateRequestsPerDayPerProjectPerModel-FreeTier"),
        _StatusErr(429, "Quota exhausted", body={"retryDelay": "47014s"}),
        _StatusErr(429, "Rate limited", headers={"Retry-After": "4000"}),
    ],
)
async def test_serve_429_rpd_fails_fast_without_retries(
    tmp_path: Path,
    exc: Exception,
) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    session = _local_session(workdir, "test instruction")
    session.time_left = lambda: None
    sleeps: list[float] = []
    client = _AlwaysFailClient(exc)
    agent = serve.Agent(
        session,
        client=client,
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "state",
        max_api_retries=6,
        sleep_fn=sleeps.append,
    )
    assert agent._is_retryable_exception(exc) is False
    with pytest.raises(_StatusErr):
        await agent.complete(stream=False)
    assert client.calls == 1
    assert sleeps == []


def test_serve_env_image_caps_and_eviction(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MAX_ACTIVE_IMAGES", "1")
    monkeypatch.setenv("MAX_CONSECUTIVE_IMAGE_TURNS", "1")
    workdir = tmp_path / "ws_img"
    workdir.mkdir()
    session = _local_session(workdir, "test instruction")
    agent = serve.Agent(
        session,
        client=None,
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "state_img",
    )
    assert agent.max_active_images == 1
    assert agent.max_consecutive_image_turns == 1

    msgs: list[dict[str, Any]] = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}]},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,BBB"}}]},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,CCC"}}]},
    ]
    evicted = evict_old_images(msgs, max_active_images=agent.max_active_images)
    assert evicted == 2
    remaining_urls = [
        part["image_url"]["url"]
        for m in msgs
        for part in m["content"]
        if isinstance(part, dict) and part.get("type") == "image_url"
    ]
    assert remaining_urls == ["data:image/png;base64,CCC"]
