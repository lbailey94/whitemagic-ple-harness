#!/usr/bin/env python3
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

"""Zero-dependency Python 3.12 async HTTP reverse-proxy / Bearer-auth gate.

Sits in front of a local model server (vLLM, SGLang, llama.cpp, or Ollama) or
an SSH/cloudflared-tunneled Colab GPU endpoint:
  - Binds 0.0.0.0:${GATE_PORT:-4000} so Docker/Harbor containers reach it via
    host.docker.internal.
  - Enforces `Authorization: Bearer $MODEL_API_KEY` (fail-closed 401 when unset
    or mismatched) and restricts routes to `/v1` / `/v1/...`.
  - Rewrites the `Host` header to the upstream host:port for Ollama
    compatibility.
  - Streams SSE (`text/event-stream`) and chunked responses immediately without
    buffering.
  - Never logs `MODEL_API_KEY`, `Authorization` headers, or payload secrets.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import hmac
import json
import logging
import os
import signal
import ssl
import sys
import time
from typing import Iterable
from urllib.parse import urlsplit

LOGGER = logging.getLogger("local_auth_gate")

HOP_BY_HOP_HEADERS = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "expect",
})

ALLOWED_PATH_PREFIX = "/v1"
MAX_HEADER_BYTES = 64 * 1024
STREAM_CHUNK_BYTES = 16 * 1024


@dataclass(frozen=True)
class UpstreamTarget:
    """Parsed upstream HTTP(S) target."""

    scheme: str
    host: str
    port: int
    base_path: str
    host_header: str
    use_ssl: bool


@dataclass(frozen=True)
class GateConfig:
    """Configuration for the local Bearer-auth reverse proxy."""

    listen_host: str = "0.0.0.0"
    listen_port: int = 4000
    upstream_url: str = "http://127.0.0.1:8000"
    api_key: str = ""
    upstream_api_key: str = ""
    connect_timeout: float = 30.0
    io_timeout: float = 1800.0


def parse_upstream_url(url: str) -> UpstreamTarget:
    """Parse an upstream HTTP(S) base URL into connection parameters."""
    raw = (url or "").strip()
    if not raw:
        raise ValueError("UPSTREAM_URL must not be empty")
    if "://" not in raw:
        raw = f"http://{raw}"
    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported upstream scheme: {scheme!r}")
    if not parts.hostname:
        raise ValueError(f"Missing hostname in upstream URL: {url!r}")
    port = parts.port or (443 if scheme == "https" else 80)
    host = parts.hostname
    is_default_port = (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    host_fmt = f"[{host}]" if ":" in host else host
    host_header = host_fmt if is_default_port else f"{host_fmt}:{port}"
    base_path = parts.path.rstrip("/")
    return UpstreamTarget(
        scheme=scheme,
        host=host,
        port=port,
        base_path=base_path,
        host_header=host_header,
        use_ssl=(scheme == "https"),
    )


def _is_allowed_path(target: str) -> bool:
    """Return True if the request target path is `/v1` or `/v1/...`."""
    path = target.split("?", 1)[0]
    return path == ALLOWED_PATH_PREFIX or path.startswith(f"{ALLOWED_PATH_PREFIX}/")


def _extract_bearer_token(headers: list[tuple[str, str]]) -> str | None:
    """Extract the Bearer token from request headers without logging it."""
    for name, value in headers:
        if name.lower() == "authorization":
            scheme, sep, token = value.strip().partition(" ")
            if sep and scheme.lower() == "bearer":
                return token.strip()
            return None
    return None


def _is_authorized(headers: list[tuple[str, str]], expected_key: str) -> bool:
    """Constant-time check for `Authorization: Bearer <expected_key>`."""
    if not expected_key:
        return False
    token = _extract_bearer_token(headers)
    if token is None:
        return False
    return hmac.compare_digest(token.encode("utf-8"), expected_key.encode("utf-8"))


def _join_upstream_target(base_path: str, req_target: str) -> str:
    """Combine upstream base path with incoming request path+query."""
    if not req_target.startswith("/"):
        req_target = f"/{req_target}"
    if not base_path:
        return req_target
    if req_target == "/":
        return f"{base_path}/"
    return f"{base_path}{req_target}"


async def _read_http_head(reader: asyncio.StreamReader) -> tuple[str, list[tuple[str, str]]]:
    """Read request/status line and headers up to the blank CRLF line."""
    raw = await reader.readuntil(b"\r\n\r\n")
    if len(raw) > MAX_HEADER_BYTES:
        raise ValueError("HTTP header block exceeds maximum size")
    text = raw[:-4].decode("latin-1")
    lines = text.split("\r\n")
    if not lines or not lines[0].strip():
        raise ValueError("Empty HTTP start line")
    start_line = lines[0]
    headers: list[tuple[str, str]] = []
    for line in lines[1:]:
        if ":" not in line:
            continue
        name, value = line.split(":", 1)
        headers.append((name.strip(), value.lstrip(" \t")))
    return start_line, headers


async def _read_chunked_body(reader: asyncio.StreamReader) -> bytes:
    """Decode an HTTP/1.1 chunked request body."""
    chunks: list[bytes] = []
    while True:
        size_line = await reader.readuntil(b"\r\n")
        size_token = size_line[:-2].split(b";", 1)[0].strip()
        chunk_size = int(size_token, 16)
        if chunk_size == 0:
            # Consume optional trailer headers up to final blank line.
            while True:
                trailer = await reader.readuntil(b"\r\n")
                if trailer == b"\r\n":
                    break
            break
        data = await reader.readexactly(chunk_size)
        crlf = await reader.readexactly(2)
        if crlf != b"\r\n":
            raise ValueError("Malformed chunk terminator")
        chunks.append(data)
    return b"".join(chunks)


async def _read_request_body(
    reader: asyncio.StreamReader,
    headers: list[tuple[str, str]],
) -> bytes:
    """Read the incoming HTTP request body based on Content-Length or chunking."""
    transfer_encoding = ""
    content_length: int | None = None
    for name, value in headers:
        low = name.lower()
        if low == "transfer-encoding":
            transfer_encoding = value.lower()
        elif low == "content-length":
            content_length = int(value.strip())
    if "chunked" in transfer_encoding:
        return await _read_chunked_body(reader)
    if content_length is not None and content_length > 0:
        return await reader.readexactly(content_length)
    return b""


async def _send_json_error(
    writer: asyncio.StreamWriter,
    status: int,
    reason: str,
    message: str,
) -> None:
    """Write a clean HTTP/1.1 JSON error response and flush."""
    payload = json.dumps({"error": {"message": message, "type": "gate_error"}}).encode("utf-8")
    head = (
        f"HTTP/1.1 {status} {reason}\r\n"
        "Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        "Connection: close\r\n"
        "Cache-Control: no-store\r\n"
        "\r\n"
    ).encode("ascii")
    writer.write(head + payload)
    await writer.drain()


def _build_upstream_headers(
    headers: Iterable[tuple[str, str]],
    target: UpstreamTarget,
    body_len: int,
    method: str,
    upstream_api_key: str,
) -> list[tuple[str, str]]:
    """Sanitize and rewrite request headers for upstream forwarding."""
    out: list[tuple[str, str]] = []
    has_content_type = False
    for name, value in headers:
        low = name.lower()
        if low in HOP_BY_HOP_HEADERS or low in ("host", "authorization", "content-length"):
            continue
        if low == "content-type":
            has_content_type = True
        out.append((name, value))

    out.insert(0, ("Host", target.host_header))
    if upstream_api_key:
        out.append(("Authorization", f"Bearer {upstream_api_key}"))
    if body_len > 0 or method.upper() in ("POST", "PUT", "PATCH"):
        out.append(("Content-Length", str(body_len)))
        if not has_content_type and body_len > 0:
            out.append(("Content-Type", "application/json"))
    out.append(("Connection", "close"))
    return out


def _build_downstream_headers(headers: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """Forward upstream response headers while enforcing Connection: close."""
    out: list[tuple[str, str]] = []
    for name, value in headers:
        low = name.lower()
        if low in ("connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "upgrade"):
            continue
        out.append((name, value))
    out.append(("Connection", "close"))
    return out


class AuthGateServer:
    """Asyncio HTTP/1.1 Bearer-auth reverse proxy."""

    def __init__(self, config: GateConfig) -> None:
        self.config = config
        self.target = parse_upstream_url(config.upstream_url)
        self._server: asyncio.AbstractServer | None = None
        self._ssl_ctx: ssl.SSLContext | None = (
            ssl.create_default_context() if self.target.use_ssl else None
        )

    @property
    def port(self) -> int:
        """Bound TCP port (useful when started with listen_port=0)."""
        if self._server is None or not self._server.sockets:
            return self.config.listen_port
        return int(self._server.sockets[0].getsockname()[1])

    async def start(self) -> None:
        """Start listening for incoming HTTP connections."""
        self._server = await asyncio.start_server(
            self._handle_client,
            host=self.config.listen_host,
            port=self.config.listen_port,
        )

    async def serve_forever(self) -> None:
        """Start (if needed) and serve until cancelled."""
        if self._server is None:
            await self.start()
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def close(self) -> None:
        """Stop accepting connections and wait for server socket shutdown."""
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _handle_client(
        self,
        client_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        started = time.monotonic()
        method = "?"
        req_target = "?"
        status_code = 500
        bytes_relayed = 0
        upstream_writer: asyncio.StreamWriter | None = None

        try:
            try:
                start_line, headers = await asyncio.wait_for(
                    _read_http_head(client_reader),
                    timeout=self.config.connect_timeout,
                )
            except (asyncio.IncompleteReadError, ValueError):
                await _send_json_error(client_writer, 400, "Bad Request", "Malformed HTTP request")
                status_code = 400
                return

            parts = start_line.split(" ", 2)
            if len(parts) != 3:
                await _send_json_error(client_writer, 400, "Bad Request", "Malformed request line")
                status_code = 400
                return
            method, req_target, _version = parts

            if not _is_allowed_path(req_target) or not _is_authorized(headers, self.config.api_key):
                await _send_json_error(client_writer, 401, "Unauthorized", "Unauthorized")
                status_code = 401
                return

            if any(k.lower() == "expect" and "100-continue" in v.lower() for k, v in headers):
                client_writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
                await client_writer.drain()

            body = await asyncio.wait_for(
                _read_request_body(client_reader, headers),
                timeout=self.config.connect_timeout,
            )

            try:
                upstream_reader, upstream_writer = await asyncio.wait_for(
                    asyncio.open_connection(
                        self.target.host,
                        self.target.port,
                        ssl=self._ssl_ctx,
                    ),
                    timeout=self.config.connect_timeout,
                )
            except OSError as exc:
                LOGGER.warning("Upstream connection failed: %s", type(exc).__name__)
                await _send_json_error(
                    client_writer,
                    502,
                    "Bad Gateway",
                    "Upstream model server is unreachable",
                )
                status_code = 502
                return

            upstream_path = _join_upstream_target(self.target.base_path, req_target)
            fwd_headers = _build_upstream_headers(
                headers=headers,
                target=self.target,
                body_len=len(body),
                method=method,
                upstream_api_key=self.config.upstream_api_key,
            )
            header_lines = "".join(f"{k}: {v}\r\n" for k, v in fwd_headers)
            request_head = f"{method} {upstream_path} HTTP/1.1\r\n{header_lines}\r\n".encode("latin-1")

            upstream_writer.write(request_head)
            if body:
                upstream_writer.write(body)
            await upstream_writer.drain()

            resp_line, resp_headers = await asyncio.wait_for(
                _read_http_head(upstream_reader),
                timeout=self.config.io_timeout,
            )
            resp_parts = resp_line.split(" ", 2)
            try:
                status_code = int(resp_parts[1])
            except (IndexError, ValueError):
                status_code = 502

            out_headers = _build_downstream_headers(resp_headers)
            resp_head = (
                f"{resp_line}\r\n"
                + "".join(f"{k}: {v}\r\n" for k, v in out_headers)
                + "\r\n"
            ).encode("latin-1")
            client_writer.write(resp_head)
            await client_writer.drain()

            # Stream response chunks immediately to client (zero buffering for SSE).
            while True:
                chunk = await asyncio.wait_for(
                    upstream_reader.read(STREAM_CHUNK_BYTES),
                    timeout=self.config.io_timeout,
                )
                if not chunk:
                    break
                bytes_relayed += len(chunk)
                client_writer.write(chunk)
                await client_writer.drain()

        except (BrokenPipeError, ConnectionResetError, asyncio.IncompleteReadError):
            pass
        except asyncio.TimeoutError:
            status_code = 504
            try:
                await _send_json_error(client_writer, 504, "Gateway Timeout", "Upstream timed out")
            except OSError:
                pass
        except Exception as exc:  # pragma: no cover - defensive boundary
            LOGGER.error("Gate internal error: %s", type(exc).__name__)
        finally:
            elapsed_ms = (time.monotonic() - started) * 1000.0
            safe_path = req_target.split("?", 1)[0]
            LOGGER.info(
                "%s %s -> %s (%d bytes, %.1f ms)",
                method,
                safe_path,
                status_code,
                bytes_relayed,
                elapsed_ms,
            )
            if upstream_writer is not None:
                upstream_writer.close()
                try:
                    await upstream_writer.wait_closed()
                except OSError:
                    pass
            client_writer.close()
            try:
                await client_writer.wait_closed()
            except OSError:
                pass


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for the auth gate."""
    parser = argparse.ArgumentParser(
        description="Zero-dependency HTTP/1.1 Bearer-auth reverse proxy for PLE local/Colab models."
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("GATE_HOST", "0.0.0.0"),
        help="Listen address (default: GATE_HOST or 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("GATE_PORT", "4000")),
        help="Listen port (default: GATE_PORT or 4000)",
    )
    parser.add_argument(
        "--upstream",
        default=os.environ.get("UPSTREAM_URL", "http://127.0.0.1:8000"),
        help="Upstream model server URL (default: UPSTREAM_URL or http://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--io-timeout",
        type=float,
        default=float(os.environ.get("GATE_IO_TIMEOUT", "1800")),
        help="Idle read timeout in seconds for streaming responses (default: 1800)",
    )
    parser.add_argument(
        "--log-level",
        default=os.environ.get("LOG_LEVEL", "INFO"),
        help="Logging level (default: INFO)",
    )
    return parser


async def _run_cli(args: argparse.Namespace) -> int:
    api_key = os.environ.get("MODEL_API_KEY", "").strip()
    if not api_key:
        LOGGER.warning("MODEL_API_KEY is unset; gate will reject all requests with 401.")
    config = GateConfig(
        listen_host=args.host,
        listen_port=args.port,
        upstream_url=args.upstream,
        api_key=api_key,
        upstream_api_key=os.environ.get("UPSTREAM_API_KEY", "").strip(),
        io_timeout=args.io_timeout,
    )
    server = AuthGateServer(config)
    await server.start()
    LOGGER.info(
        "Auth gate listening on http://%s:%d -> %s (auth=%s)",
        config.listen_host,
        server.port,
        config.upstream_url,
        "configured" if api_key else "DISABLED_401",
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:  # pragma: no cover
            pass

    try:
        await stop_event.wait()
    finally:
        await server.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    try:
        return asyncio.run(_run_cli(args))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
