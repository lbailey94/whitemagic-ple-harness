#!/usr/bin/env python3
# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Opt-in ``agy -p`` OpenAI-compatible HTTP shim (Path 3b / Option C).

Exposes:
  - ``GET  /v1/models``
  - ``POST /v1/chat/completions``

Security & policy controls:
  - Constant-time Bearer token authentication (``hmac.compare_digest``).
  - Strictly requires ``--ack-agy-quota`` to invoke real ``agy`` subprocesses
    (or ``--mock`` for $0 offline testing).
  - Bare Gemini model allowlist only (NO_VERTEX=1, NO_CLAUDE=1, NO_GROK=1).
  - Concurrency=1 execution lock around ``agy`` invocations.
  - Prompt byte cap (default 256 KiB) returning HTTP 413 if exceeded.
  - Strips Vertex/Anthropic/MODEL_PROXY env vars from ``agy`` subprocesses.
  - Uses documented safe flags:
    ``agy -p --output-format json --disable-slash-commands --no-server --sandbox``
  - Never logs Bearer tokens or secrets.

Docker reachability note:
  By default this shim binds ``127.0.0.1``. Docker/Podman verifier containers
  cannot reach host ``127.0.0.1`` directly; binding ``--host 0.0.0.0`` (or a
  Docker bridge IP) exposes the shim to containers and requires strong Bearer
  auth + firewalling.
"""

from __future__ import annotations

import argparse
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import secrets
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping
import urllib.error
import urllib.request

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18789
DEFAULT_MODEL = "gemini-4-hydrogen"
DEFAULT_MAX_PROMPT_BYTES = 262_144
DEFAULT_TIMEOUT_SEC = 180.0

ALLOWED_GEMINI_MODELS = frozenset({
    "gemini-4-argon",
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.1-pro-preview",
    "gemini-helium-medium",
    "gemini-helium-high",
    "gemini-4-hydrogen-medium",
    "gemini-4-hydrogen-high",
    "gemini-4-hydrogen-low",
    "gemini-4-neon-high",
})

FORBIDDEN_MODEL_SUBSTRINGS = (
    "claude",
    "anthropic",
    "opus",
    "sonnet",
    "haiku",
    "grok",
    "vertex",
)

STRIPPED_ENV_KEYS = (
    "VERTEXAI_PROJECT",
    "VERTEXAI_LOCATION",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "MODEL_PROXY_URL",
    "MODEL_PROXY_KEY",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_API_KEY",
)


def validate_model_id(model: str) -> str | None:
    """Return an error string if *model* is not an allowed bare Gemini ID."""
    m = (model or "").strip()
    if not m:
        return "model must be non-empty"
    low = m.lower()
    for bad in FORBIDDEN_MODEL_SUBSTRINGS:
        if bad in low:
            return f"Policy violation: forbidden model {m!r}"
    if "/" in m or any(ch in m for ch in " \t\r\n\x00"):
        return f"model must be a bare Gemini model ID (got {m!r})"
    if m not in ALLOWED_GEMINI_MODELS:
        return f"model {m!r} is not in allowed Gemini model set"
    return None


def check_bearer_auth(auth_header: str, expected_token: str) -> bool:
    """Constant-time Bearer token check."""
    if not expected_token or not auth_header:
        return False
    prefix = "Bearer "
    if not auth_header.startswith(prefix):
        return False
    provided = auth_header[len(prefix):]
    return hmac.compare_digest(provided.encode("utf-8"), expected_token.encode("utf-8"))


def build_subprocess_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return env copy stripped of Vertex/Anthropic/MODEL_PROXY keys."""
    src = os.environ if base_env is None else base_env
    clean = {k: v for k, v in src.items() if k not in STRIPPED_ENV_KEYS}
    clean["NO_VERTEX"] = "1"
    clean["NO_CLAUDE"] = "1"
    clean["NO_GROK"] = "1"
    return clean


def build_agy_command(model: str) -> list[str]:
    """Build documented safe ``agy -p`` command (prompt passed via stdin)."""
    return [
        "agy",
        "-p",
        "--output-format",
        "json",
        "--disable-slash-commands",
        "--no-server",
        "--sandbox",
        "--model",
        model,
    ]


def messages_to_prompt(messages: list[dict[str, Any]]) -> str:
    """Flatten OpenAI chat messages into a deterministic text prompt."""
    parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip().upper()
        content = msg.get("content", "")
        if isinstance(content, list):
            text_chunks = [
                str(item.get("text", ""))
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            content_str = "\n".join(text_chunks)
        else:
            content_str = str(content)
        parts.append(f"[{role}]\n{content_str}")
    return "\n\n".join(parts)


def parse_agy_json_output(raw_stdout: str) -> str:
    """Extract assistant text from ``agy --output-format json`` stdout."""
    text = raw_stdout.strip()
    if not text:
        return ""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return text
    if isinstance(data, dict):
        for key in ("response", "result", "content", "text", "output"):
            val = data.get(key)
            if isinstance(val, str):
                return val
        return json.dumps(data)
    return text


def invoke_agy_subprocess(
    model: str,
    prompt: str,
    *,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> str:
    """Invoke ``agy -p`` safely with stripped env (only called when --ack-agy-quota is set)."""
    cmd = build_agy_command(model)
    env = build_subprocess_env()
    proc = subprocess.run(
        cmd,
        input=prompt,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"agy exited with code {proc.returncode}")
    return parse_agy_json_output(proc.stdout)


def invoke_mock_backend(model: str, prompt: str) -> str:
    """$0 offline mock backend for testing."""
    return json.dumps({
        "ok": True,
        "mock": True,
        "model": model,
        "prompt_bytes": len(prompt.encode("utf-8")),
    })


def create_shim_server(
    *,
    host: str,
    port: int,
    token: str,
    mock: bool = False,
    ack_agy_quota: bool = False,
    max_prompt_bytes: int = DEFAULT_MAX_PROMPT_BYTES,
    backend_fn: Callable[[str, str], str] | None = None,
) -> HTTPServer:
    """Create configured OpenAI-compat HTTPServer (requires --mock or --ack-agy-quota)."""
    if not mock and not ack_agy_quota:
        raise RuntimeError("Refusing to start real agy shim without --ack-agy-quota (or --mock)")
    if not token:
        raise ValueError("Bearer token must be non-empty")

    exec_lock = threading.Lock()
    runner = backend_fn or (invoke_mock_backend if mock else invoke_agy_subprocess)

    class _ShimHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _require_auth(self) -> bool:
            auth = self.headers.get("Authorization", "")
            if not check_bearer_auth(auth, token):
                self._send_json(401, {"error": {"message": "Unauthorized", "type": "auth_error"}})
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            if not self._require_auth():
                return
            if self.path.rstrip("/") == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [
                        {"id": m, "object": "model", "owned_by": "antigravity-shim"}
                        for m in sorted(ALLOWED_GEMINI_MODELS)
                    ],
                })
                return
            self._send_json(404, {"error": {"message": "Not found", "type": "not_found"}})

        def do_POST(self) -> None:  # noqa: N802
            if not self._require_auth():
                return
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": "Not found", "type": "not_found"}})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": {"message": "Invalid Content-Length"}})
                return
            if length > max_prompt_bytes * 2:
                self._send_json(413, {"error": {"message": "Request body exceeds cap"}})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": {"message": "Invalid JSON body"}})
                return

            model = str(body.get("model") or DEFAULT_MODEL).strip()
            model_err = validate_model_id(model)
            if model_err:
                self._send_json(400, {"error": {"message": model_err, "type": "policy_error"}})
                return

            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": {"message": "messages must be a non-empty list"}})
                return

            prompt = messages_to_prompt(messages)
            prompt_bytes = len(prompt.encode("utf-8"))
            if prompt_bytes > max_prompt_bytes:
                self._send_json(
                    413,
                    {"error": {"message": f"Prompt {prompt_bytes} B exceeds cap {max_prompt_bytes} B"}},
                )
                return

            with exec_lock:
                try:
                    content = runner(model, prompt)
                except Exception as exc:  # noqa: BLE001
                    self._send_json(502, {"error": {"message": f"Backend error: {type(exc).__name__}"}})
                    return

            self._send_json(200, {
                "id": f"chatcmpl-agy-{int(time.time())}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": max(1, prompt_bytes // 4),
                    "completion_tokens": max(1, len(content) // 4),
                    "total_tokens": max(2, (prompt_bytes + len(content)) // 4),
                },
            })

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return HTTPServer((host, port), _ShimHandler)


def run_mock_self_check() -> dict[str, Any]:
    """Run $0 offline loopback self-check against the mock shim."""
    token = "mock-self-check-token"
    server = create_shim_server(
        host="127.0.0.1",
        port=0,
        token=token,
        mock=True,
        max_prompt_bytes=4096,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _call(method: str, path: str, auth: str | None, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        headers = {"Content-Type": "application/json"}
        if auth is not None:
            headers["Authorization"] = auth
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method, headers=headers)
        try:
            with opener.open(req, timeout=5.0) as resp:
                return int(resp.status), json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return int(exc.code), json.loads(exc.read().decode("utf-8"))

    try:
        s_models, d_models = _call("GET", "/v1/models", f"Bearer {token}")
        s_unauth, _ = _call("GET", "/v1/models", "Bearer wrong-token")
        s_claude, _ = _call(
            "POST",
            "/v1/chat/completions",
            f"Bearer {token}",
            {"model": "claude-opus-5-5", "messages": [{"role": "user", "content": "hi"}]},
        )
        s_ok, d_ok = _call(
            "POST",
            "/v1/chat/completions",
            f"Bearer {token}",
            {"model": DEFAULT_MODEL, "messages": [{"role": "user", "content": "ping"}]},
        )
        s_big, _ = _call(
            "POST",
            "/v1/chat/completions",
            f"Bearer {token}",
            {"model": DEFAULT_MODEL, "messages": [{"role": "user", "content": "x" * 5000}]},
        )
        return {
            "ok": (
                s_models == 200
                and s_unauth == 401
                and s_claude == 400
                and s_ok == 200
                and s_big == 413
            ),
            "models_count": len(d_models.get("data") or []),
            "unauth_status": s_unauth,
            "forbidden_model_status": s_claude,
            "chat_status": s_ok,
            "chat_model": d_ok.get("model"),
            "oversize_status": s_big,
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Opt-in agy -p OpenAI-compatible HTTP shim (NO_VERTEX/NO_CLAUDE/NO_GROK)."
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--token", default=None, help="Bearer token (or AGY_SHIM_TOKEN env)")
    parser.add_argument("--max-prompt-bytes", type=int, default=DEFAULT_MAX_PROMPT_BYTES)
    parser.add_argument("--mock", action="store_true", help="Run $0 offline mock backend (no agy subprocess)")
    parser.add_argument(
        "--ack-agy-quota",
        action="store_true",
        help="Explicitly acknowledge personal agy quota usage for real subprocesses",
    )
    parser.add_argument("--self-check", action="store_true", help="Run $0 mock loopback self-check and exit")

    args = parser.parse_args(argv)
    if args.self_check:
        if not args.mock:
            print("Error: --self-check requires --mock ($0 offline only).", file=sys.stderr)
            return 2
        res = run_mock_self_check()
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    if not args.mock and not args.ack_agy_quota:
        print(
            "Error: Refusing to start real agy shim without --ack-agy-quota (or pass --mock).",
            file=sys.stderr,
        )
        return 2

    if args.host == "0.0.0.0":
        print(
            "WARNING: Binding 0.0.0.0 for Docker/Podman container reachability. "
            "Ensure Bearer auth is kept secret and firewall rules restrict access.",
            file=sys.stderr,
        )

    token = (args.token or os.environ.get("AGY_SHIM_TOKEN") or "").strip()
    if not token:
        token = secrets.token_urlsafe(24)
        print("Generated ephemeral AGY_SHIM_TOKEN (set AGY_SHIM_TOKEN or --token to reuse).", file=sys.stderr)

    server = create_shim_server(
        host=args.host,
        port=args.port,
        token=token,
        mock=args.mock,
        ack_agy_quota=args.ack_agy_quota,
        max_prompt_bytes=args.max_prompt_bytes,
    )
    print(
        json.dumps({
            "listening": f"http://{args.host}:{server.server_address[1]}/v1",
            "mode": "mock" if args.mock else "agy_subprocess",
            "max_prompt_bytes": args.max_prompt_bytes,
        }),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
