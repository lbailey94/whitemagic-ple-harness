# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for scripts/ai_studio_model_proxy.py ($0, zero Vertex/Claude)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import threading
from typing import Any
import urllib.error
import urllib.request

from scripts import ai_studio_model_proxy as proxy


def _no_proxy_open(req: urllib.request.Request) -> tuple[int, dict[str, Any]]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=10) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


def test_validate_proxy_config_blocks_vertex_and_claude() -> None:
    errs = proxy.validate_proxy_config({
        "VERTEXAI_PROJECT": "proj-x",
        "ANTHROPIC_API_KEY": "sk-ant-123",
        "XAI_API_KEY": "xai-123",
        "MODEL_PROXY_KEY": "pk",
        "GEMINI_API_KEY": "sk-ant-bad",
    }, upstream="https://us-central1-aiplatform.googleapis.com")
    joined = "\n".join(errs)
    assert "VERTEXAI_PROJECT" in joined
    assert "ANTHROPIC_API_KEY" in joined
    assert "XAI_API_KEY" in joined
    assert "Anthropic key" in joined
    assert "forbidden upstream host" in joined

    assert proxy.validate_proxy_config({
        "MODEL_PROXY_KEY": "local-pk",
        "GEMINI_API_KEY": "ai-studio-key",
    }) == []


def test_openai_and_native_proxy_forwarding_and_guards() -> None:
    seen: list[dict[str, Any]] = []

    class _Upstream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen.append({
                "path": self.path,
                "auth": self.headers.get("Authorization"),
                "goog_key": self.headers.get("x-goog-api-key"),
                "body": body,
            })
            if self.path.endswith("/chat/completions"):
                reply = {"id": "ok", "model": body["model"], "choices": [{"message": {"content": "hi"}}]}
            else:
                reply = {"candidates": [{"content": {"parts": [{"text": "native-ok"}]}}]}
            raw = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    up = HTTPServer(("127.0.0.1", 0), _Upstream)
    up_url = f"http://127.0.0.1:{up.server_address[1]}"
    t_up = threading.Thread(target=up.serve_forever, daemon=True)
    t_up.start()

    srv = proxy.make_proxy_server(
        host="127.0.0.1",
        port=0,
        proxy_key="test-proxy-key",
        gemini_api_key="test-ai-studio-key",
        upstream=up_url,
    )
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
    t_srv.start()

    try:
        # 1. Unauthorized -> 401
        code, _ = _no_proxy_open(urllib.request.Request(f"{base}/v1/models"))
        assert code == 401

        # 2. /v1/models lists only verified live Gemini allowlist (zero Claude/Grok/legacy aliases)
        code, data = _no_proxy_open(urllib.request.Request(
            f"{base}/v1/models", headers={"Authorization": "Bearer test-proxy-key"}
        ))
        assert code == 200
        ids = {item["id"] for item in data["data"]}
        assert {"gemini-4-hydrogen", "gemini-4-helium", "gemini-helium", "gemini-3.8-flash"}.issubset(ids)
        assert not (ids & {"gemini-helium-low", "gemini-helium-medium", "gemini-helium-high"})
        assert not any("claude" in i or "grok" in i for i in ids)

        # 3. Harness call sets reasoning_effort=high when omitted
        code, data = _no_proxy_open(urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"model": "gemini-4-hydrogen", "messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"Authorization": "Bearer test-proxy-key", "Content-Type": "application/json"},
            method="POST",
        ))
        assert code == 200 and data["model"] == "gemini-4-hydrogen"
        assert seen[-1]["path"] == "/v1beta/openai/chat/completions"
        assert seen[-1]["auth"] == "Bearer test-ai-studio-key"
        assert seen[-1]["body"]["reasoning_effort"] == "high"

        # 4. Judge suffix stripped WITHOUT injecting reasoning_effort
        code, data = _no_proxy_open(urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"model": "gemini-4-neon-judge", "messages": [{"role": "user", "content": "grade"}]}).encode(),
            headers={"Authorization": "Bearer test-proxy-key", "Content-Type": "application/json"},
            method="POST",
        ))
        assert code == 200 and data["model"] == "gemini-4-neon"
        assert "reasoning_effort" not in seen[-1]["body"]

        # 5. Native Gemini generateContent sets thinkingLevel=HIGH
        code, data = _no_proxy_open(urllib.request.Request(
            f"{base}/v1beta/models/gemini-4-hydrogen:generateContent",
            data=json.dumps({"contents": [{"parts": [{"text": "hi"}]}]}).encode(),
            headers={"x-goog-api-key": "test-proxy-key", "Content-Type": "application/json"},
            method="POST",
        ))
        assert code == 200
        assert seen[-1]["goog_key"] == "test-ai-studio-key"
        assert seen[-1]["body"]["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "HIGH"

        # 6. Claude/Grok models & hosted tools rejected with 400
        for bad_model in ("claude-opus-5-5", "grok-4.7"):
            code, _ = _no_proxy_open(urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({"model": bad_model, "messages": []}).encode(),
                headers={"Authorization": "Bearer test-proxy-key", "Content-Type": "application/json"},
                method="POST",
            ))
            assert code == 400

        # 6b. gemini-4-helium & legacy alias forwarded with min max_tokens floor
        code, data = _no_proxy_open(urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({
                "model": "google-cloud/gemini-4-helium",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 16,
            }).encode(),
            headers={"Authorization": "Bearer test-proxy-key", "Content-Type": "application/json"},
            method="POST",
        ))
        assert code == 200 and data["model"] == "gemini-4-helium"
        assert seen[-1]["body"]["reasoning_effort"] == "high"
        assert seen[-1]["body"]["max_tokens"] == 2048

        code, data = _no_proxy_open(urllib.request.Request(
            f"{base}/v1beta/models/gemini-helium-medium:generateContent",
            data=json.dumps({
                "contents": [{"parts": [{"text": "hi"}]}],
                "generationConfig": {"maxOutputTokens": 16},
            }).encode(),
            headers={"x-goog-api-key": "test-proxy-key", "Content-Type": "application/json"},
            method="POST",
        ))
        assert code == 200
        assert seen[-1]["path"] == "/v1beta/models/gemini-4-helium:generateContent"
        assert seen[-1]["body"]["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "MEDIUM"
        assert seen[-1]["body"]["generationConfig"]["maxOutputTokens"] == 2048

        # Preserve larger explicit maxOutputTokens on gemini-4-helium
        code, _ = _no_proxy_open(urllib.request.Request(
            f"{base}/v1beta/models/gemini-4-helium:generateContent",
            data=json.dumps({
                "contents": [{"parts": [{"text": "hi"}]}],
                "generationConfig": {"maxOutputTokens": 8192},
            }).encode(),
            headers={"x-goog-api-key": "test-proxy-key", "Content-Type": "application/json"},
            method="POST",
        ))
        assert code == 200
        assert seen[-1]["body"]["generationConfig"]["maxOutputTokens"] == 8192

        code, _ = _no_proxy_open(urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({
                "model": "gemini-4-hydrogen",
                "messages": [],
                "tools": [{"type": "web_search"}],
            }).encode(),
            headers={"Authorization": "Bearer test-proxy-key", "Content-Type": "application/json"},
            method="POST",
        ))
        assert code == 400

        # 7. Native hosted tool blocked with 400
        code, _ = _no_proxy_open(urllib.request.Request(
            f"{base}/v1beta/models/gemini-4-hydrogen:generateContent",
            data=json.dumps({"contents": [], "tools": [{"googleSearch": {}}]}).encode(),
            headers={"x-goog-api-key": "test-proxy-key", "Content-Type": "application/json"},
            method="POST",
        ))
        assert code == 400
    finally:
        srv.shutdown()
        srv.server_close()
        up.shutdown()
        up.server_close()


def test_retry_on_transient_429_and_503_with_backoff() -> None:
    attempts: list[int] = []
    sleeps: list[float] = []
    statuses = [503, 429, 200]

    class _FlakyUpstream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(length)
            idx = len(attempts)
            code = statuses[min(idx, len(statuses) - 1)]
            attempts.append(code)
            if code == 200:
                payload = {"id": "ok-after-retry", "model": "gemini-4-hydrogen", "choices": []}
            else:
                payload = {"error": {"code": code, "message": "transient overload"}}
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            if code == 429:
                self.send_header("Retry-After", "2")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    up = HTTPServer(("127.0.0.1", 0), _FlakyUpstream)
    up_url = f"http://127.0.0.1:{up.server_address[1]}"
    threading.Thread(target=up.serve_forever, daemon=True).start()

    srv = proxy.make_proxy_server(
        host="127.0.0.1",
        port=0,
        proxy_key="test-proxy-key",
        gemini_api_key="test-ai-studio-key",
        upstream=up_url,
        max_retries=4,
        base_backoff_sec=0.5,
        max_backoff_sec=5.0,
        sleep_fn=sleeps.append,
    )
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    try:
        code, data = _no_proxy_open(urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"model": "gemini-4-hydrogen", "messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"Authorization": "Bearer test-proxy-key", "Content-Type": "application/json"},
            method="POST",
        ))
        assert code == 200
        assert data["id"] == "ok-after-retry"
        assert attempts == [503, 429, 200]
        assert len(sleeps) == 2
        assert sleeps[1] == 2.0  # honored Retry-After header
    finally:
        srv.shutdown()
        srv.server_close()
        up.shutdown()
        up.server_close()


def test_non_retryable_400_returns_immediately() -> None:
    attempts = 0
    sleeps: list[float] = []

    class _BadReqUpstream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            nonlocal attempts
            length = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(length)
            attempts += 1
            raw = json.dumps({"error": {"message": "bad request"}}).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    up = HTTPServer(("127.0.0.1", 0), _BadReqUpstream)
    up_url = f"http://127.0.0.1:{up.server_address[1]}"
    threading.Thread(target=up.serve_forever, daemon=True).start()

    srv = proxy.make_proxy_server(
        host="127.0.0.1",
        port=0,
        proxy_key="test-proxy-key",
        gemini_api_key="test-ai-studio-key",
        upstream=up_url,
        max_retries=3,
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
        assert code == 400
        assert attempts == 1
        assert sleeps == []
    finally:
        srv.shutdown()
        srv.server_close()
        up.shutdown()
        up.server_close()
