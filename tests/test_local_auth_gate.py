# Copyright 2026 WhiteMagic Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
import urllib.error
import urllib.request

import pytest

from scripts import colab_ple_server
from scripts.local_auth_gate import AuthGateServer, GateConfig
from scripts.prep_local_entry import stage_local_entry

REPO_ROOT = Path(__file__).resolve().parents[1]


class _MockUpstreamServer:
    """Minimal asyncio HTTP/1.1 upstream server simulating Ollama/vLLM."""

    def __init__(self) -> None:
        self.received_requests: list[dict[str, object]] = []
        self._server: asyncio.AbstractServer | None = None
        self.port: int = 0

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        assert self._server.sockets
        self.port = int(self._server.sockets[0].getsockname()[1])

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw_head = await reader.readuntil(b"\r\n\r\n")
            lines = raw_head[:-4].decode("latin-1").split("\r\n")
            method, target, _ = lines[0].split(" ", 2)
            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            content_len = int(headers.get("content-length", "0"))
            body = await reader.readexactly(content_len) if content_len > 0 else b""
            self.received_requests.append(
                {
                    "method": method,
                    "target": target,
                    "headers": headers,
                    "body": body.decode("utf-8", errors="replace"),
                }
            )

            if method == "GET" and target == "/v1/models":
                payload = json.dumps({"object": "list", "data": [{"id": "gemma-4-26b"}]}).encode("utf-8")
                writer.write(
                    (
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: application/json\r\n"
                        f"Content-Length: {len(payload)}\r\n"
                        "Connection: close\r\n"
                        "\r\n"
                    ).encode("ascii")
                    + payload
                )
                await writer.drain()
            elif method == "POST" and target == "/v1/chat/completions":
                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream\r\n"
                    b"Cache-Control: no-cache\r\n"
                    b"Transfer-Encoding: chunked\r\n"
                    b"Connection: close\r\n"
                    b"\r\n"
                )
                await writer.drain()
                events = [
                    'data: {"id":"1","choices":[{"delta":{"role":"assistant"}}]}\n\n',
                    'data: {"id":"1","choices":[{"delta":{"content":"hello "}}]}\n\n',
                    'data: {"id":"1","choices":[{"delta":{"content":"world"},"finish_reason":"stop"}]}\n\n',
                    "data: [DONE]\n\n",
                ]
                for ev in events:
                    raw_ev = ev.encode("utf-8")
                    writer.write(f"{len(raw_ev):x}\r\n".encode("ascii") + raw_ev + b"\r\n")
                    await writer.drain()
                    await asyncio.sleep(0.01)
                writer.write(b"0\r\n\r\n")
                await writer.drain()
            else:
                writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                await writer.drain()
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass


def _sync_http_request(
    url: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with opener.open(req, timeout=5) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


def test_gate_proxies_models_rewrites_host_and_streams_sse(caplog: pytest.LogCaptureFixture) -> None:
    secret_key = "super-secret-gate-token-xyz"

    async def _scenario() -> None:
        upstream = _MockUpstreamServer()
        await upstream.start()
        gate = AuthGateServer(
            GateConfig(
                listen_host="127.0.0.1",
                listen_port=0,
                upstream_url=f"http://127.0.0.1:{upstream.port}",
                api_key=secret_key,
            )
        )
        await gate.start()
        try:
            base = f"http://127.0.0.1:{gate.port}"

            # 1. Valid Bearer GET /v1/models
            status, _hdrs, raw = await asyncio.to_thread(
                _sync_http_request,
                f"{base}/v1/models",
                "GET",
                {"Authorization": f"Bearer {secret_key}", "Host": "evil.example:9999"},
            )
            assert status == 200
            data = json.loads(raw.decode("utf-8"))
            assert data["data"][0]["id"] == "gemma-4-26b"
            assert len(upstream.received_requests) == 1
            up_hdrs = upstream.received_requests[0]["headers"]
            assert isinstance(up_hdrs, dict)
            # Host header rewritten for Ollama compatibility; gate key stripped.
            assert up_hdrs["host"] == f"127.0.0.1:{upstream.port}"
            assert "authorization" not in up_hdrs

            # 2. Valid Bearer streamed POST /v1/chat/completions
            req_payload = json.dumps(
                {
                    "model": "gemma-4-26b",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                }
            ).encode("utf-8")
            status2, hdrs2, raw2 = await asyncio.to_thread(
                _sync_http_request,
                f"{base}/v1/chat/completions",
                "POST",
                {
                    "Authorization": f"Bearer {secret_key}",
                    "Content-Type": "application/json",
                },
                req_payload,
            )
            assert status2 == 200
            assert "text/event-stream" in hdrs2.get("content-type", "")
            text2 = raw2.decode("utf-8")
            assert '"content":"hello "' in text2
            assert '"finish_reason":"stop"' in text2
            assert "data: [DONE]" in text2
        finally:
            await gate.close()
            await upstream.close()

    with caplog.at_level(logging.DEBUG, logger="local_auth_gate"):
        asyncio.run(_scenario())

    # Secrets must NEVER appear in gate logs.
    assert secret_key not in caplog.text


def test_gate_rejects_missing_bad_token_and_non_v1_routes() -> None:
    secret_key = "valid-secret-token"

    async def _scenario() -> None:
        upstream = _MockUpstreamServer()
        await upstream.start()
        gate = AuthGateServer(
            GateConfig(
                listen_host="127.0.0.1",
                listen_port=0,
                upstream_url=f"http://127.0.0.1:{upstream.port}",
                api_key=secret_key,
            )
        )
        await gate.start()
        try:
            base = f"http://127.0.0.1:{gate.port}"
            for target, hdrs in [
                ("/v1/models", {}),
                ("/v1/models", {"Authorization": "Bearer wrong-token"}),
                ("/v1/models", {"Authorization": f"Basic {secret_key}"}),
                ("/v1/chat/completions", {"Authorization": "Bearer "}),
                ("/invocations", {"Authorization": f"Bearer {secret_key}"}),
            ]:
                status, _rh, _rb = await asyncio.to_thread(
                    _sync_http_request,
                    f"{base}{target}",
                    "GET",
                    hdrs,
                )
                assert status == 401
            # None of the rejected requests ever hit upstream.
            assert upstream.received_requests == []
        finally:
            await gate.close()
            await upstream.close()

    asyncio.run(_scenario())


def test_prep_local_entry_stages_openai_compatible_without_mutating_repo(tmp_path: Path) -> None:
    repo_sub_path = REPO_ROOT / "submission.yaml"
    original_repo_sub = repo_sub_path.read_text(encoding="utf-8")
    assert "model_api: google-cloud/gemini-4-hydrogen" in original_repo_sub

    staging_dir = tmp_path / "ple-local-entry"
    staged = stage_local_entry(
        source_dir=REPO_ROOT,
        out_dir=staging_dir,
        model="google/gemma-4-26b-a4b-it",
        model_base_url="https://llm.example.org/v1",
        max_turns=45,
    )

    assert staged == staging_dir.resolve()
    assert not (staged / ".git").exists()
    assert (staged / "serve.py").is_file()
    assert (staged / "taskbridge.py").is_file()

    staged_sub = (staged / "submission.yaml").read_text(encoding="utf-8")
    assert "model_api: openai-compatible/google/gemma-4-26b-a4b-it" in staged_sub
    assert "model_base_url: https://llm.example.org/v1" in staged_sub
    assert 'MAX_TURNS: "45"' in staged_sub

    # Real repo submission.yaml must remain 100% untouched.
    assert repo_sub_path.read_text(encoding="utf-8") == original_repo_sub

    # Refuses staging inside the git repo.
    with pytest.raises(ValueError, match="outside repository"):
        stage_local_entry(source_dir=REPO_ROOT, out_dir=REPO_ROOT / "runs" / "bad-stage")


def test_colab_ple_server_dry_run_vllm_and_ollama_overrides(capsys: pytest.CaptureFixture[str]) -> None:
    rc = colab_ple_server.main(["--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "vllm serve google/gemma-4-26b-a4b-it" in out
    assert "--enable-auto-tool-choice" in out
    assert "--host 127.0.0.1 --port 8000" in out
    assert "cloudflared tunnel --url http://127.0.0.1:4000" in out
    assert "ssh -N -R 8000:127.0.0.1:8000" in out
    assert "eval/run.py" in out
    assert "--model-base-url http://localhost:4000/v1" in out

    rc2 = colab_ple_server.main(["--backend", "ollama", "--model", "gpt-oss:20b", "--dry-run"])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "Backend:  ollama" in out2
    assert "Model:    gpt-oss:20b" in out2
    assert "ollama serve" in out2
    assert "--http-host-header localhost:4000" in out2
    assert "--http-host-header localhost:8000" in out2
    assert "Colab Keep-Alive" in out2

    tunnels = colab_ple_server.build_tunnel_commands(gate_port=4123, upstream_port=8123)
    assert "--http-host-header localhost:4123" in tunnels["cloudflared_quick"]
    assert "--http-host-header localhost:8123" in tunnels["cloudflared_ollama"]
