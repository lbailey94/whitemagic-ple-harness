#!/usr/bin/env python3
# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Non-Vertex, zero-Claude AI Studio local proxy for PLE #080 (`google-cloud/gemini-*`).

Drop-in replacement for ``google-research-ple/kit/model_proxy/start.sh`` when
running ``submission.yaml`` (``model_api: google-cloud/gemini-4-hydrogen``) on a
local machine using a direct Google AI Studio ``GEMINI_API_KEY`` instead of
Vertex AI billing.

Strictly enforces NO_VERTEX=1, NO_CLAUDE=1, NO_GROK=1:
  - Refuses to start if ``VERTEXAI_PROJECT``, ``GOOGLE_APPLICATION_CREDENTIALS``,
    ``ANTHROPIC_API_KEY``, ``CLAUDE_API_KEY``, or ``XAI_API_KEY`` is present in
    the environment.
  - Serves only verified live Gemini models in ``ALLOWED_GEMINI_MODELS``
    (rejects Claude, Grok, and unsupported models with HTTP 400).
  - Normalizes legacy ``gemini-helium-{low,medium,high}`` aliases to the live
    ``gemini-4-helium`` model with corresponding default thinking effort.
  - Enforces a minimum ``maxOutputTokens`` / ``max_tokens`` floor of ``2048``
    for non-judge Helium requests when a smaller explicit limit is sent, so
    default thinking tokens cannot silently exhaust tiny output budgets.
  - Forwards OpenAI Chat Completions (``/v1/chat/completions``, incl. SSE
    streaming) and native Gemini (``/v1beta/models/<id>:{generateContent,
    streamGenerateContent}``) directly to ``generativelanguage.googleapis.com``.
  - Strips the ``-judge`` suffix appended by ``eval/run.py`` without raising
    reasoning effort, and sets ``reasoning_effort="high"`` on harness calls that
    omit reasoning settings (matching ``kit/model_proxy/effort_default.py``).
  - Rejects provider-hosted tools (Google Search, URL context, code execution,
    web search, file search, computer use, remote MCP) with HTTP 400.

Pure stdlib Python — zero Vertex SDK, zero LiteLLM dependency.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import email.utils
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import random
import re
import sys
import time
from typing import Any, Mapping
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_UPSTREAM = "https://generativelanguage.googleapis.com"
ALLOWED_UPSTREAM_HOST = "generativelanguage.googleapis.com"
JUDGE_SUFFIX = "-judge"
RETRYABLE_STATUS_CODES = frozenset({429, 502, 503, 504})
DEFAULT_MAX_RETRIES = 2
DEFAULT_BASE_BACKOFF_SEC = 1.5
DEFAULT_MAX_BACKOFF_SEC = 30.0
RPD_RETRY_DELAY_THRESHOLD_SEC = 3600.0
RPD_EXHAUSTION_MARKERS = (
    "generaterequestsperdayperprojectpermodel",
    "perdayperprojectpermodel",
    "requestsperday",
    "daily quota",
)
_RETRY_DELAY_JSON_RE = re.compile(r'"retryDelay"\s*:\s*"([0-9]+(?:\.[0-9]+)?)s"', re.IGNORECASE)

# Verified live non-Claude/non-Grok/non-Vertex Gemini IDs from AI Studio
# GET /v1beta/models?pageSize=200 (C-095 W4 probe, 2027-01-02T00:20Z).
ALLOWED_GEMINI_MODELS = frozenset({
    "gemini-4-argon",
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-4-helium",
    "gemini-helium",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.1-pro-preview",
})

# Legacy plan/proxy aliases that do not exist as direct /v1beta/models IDs.
# Map cleanly to (canonical_live_id, openai_reasoning_effort, native_thinking_level).
LEGACY_MODEL_ALIASES: dict[str, tuple[str, str, str]] = {
    "gemini-helium-low": ("gemini-4-helium", "low", "LOW"),
    "gemini-helium-medium": ("gemini-4-helium", "medium", "MEDIUM"),
    "gemini-helium-high": ("gemini-4-helium", "high", "HIGH"),
}

HELIUM_MODEL_IDS = frozenset({"gemini-4-helium", "gemini-helium"})
# C-095 W4 smoke probe showed gemini-4-helium default thinking consumed 16/16
# maxOutputTokens; raise tiny explicit budgets to avoid empty MAX_TOKENS replies.
HELIUM_MIN_OUTPUT_TOKENS = 2048

FORBIDDEN_ENV_KEYS = (
    "VERTEXAI_PROJECT",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "ANTHROPIC_API_KEY",
    "CLAUDE_API_KEY",
    "XAI_API_KEY",
)

FORBIDDEN_HOST_SUBSTRINGS = ("aiplatform.googleapis.com", "vertex", "anthropic.com", "x.ai")
CHOSEN_EFFORT_KEYS = ("reasoning_effort", "thinking", "output_config", "reasoning", "chat_template_kwargs")

BLOCKED_TOP_LEVEL_KEYS = frozenset({"web_search_options", "mcp_servers"})
BLOCKED_TOOL_TYPES = frozenset({
    "web_search",
    "web_fetch",
    "code_execution",
    "code_interpreter",
    "file_search",
    "computer_use",
    "google_search",
    "url_context",
    "enterprise_web_search",
    "mcp",
})
BLOCKED_GEMINI_TOOL_KEYS = frozenset({
    "googleSearch",
    "google_search",
    "googleSearchRetrieval",
    "google_search_retrieval",
    "enterpriseWebSearch",
    "enterprise_web_search",
    "urlContext",
    "url_context",
    "codeExecution",
    "code_execution",
    "googleMaps",
    "google_maps",
    "computerUse",
    "computer_use",
    "fileSearch",
    "file_search",
    "retrieval",
})

NATIVE_GEMINI_RE = re.compile(
    r"^/v1beta/models/([A-Za-z0-9._-]+):(generateContent|streamGenerateContent)$"
)


def validate_proxy_config(
    env: Mapping[str, str],
    *,
    upstream: str = DEFAULT_UPSTREAM,
    allow_loopback_upstream: bool = False,
) -> list[str]:
    """Fail-closed policy validation for proxy startup."""
    errors: list[str] = []
    for key in FORBIDDEN_ENV_KEYS:
        if (env.get(key) or "").strip():
            errors.append(f"Policy violation: {key} must be unset for non-Vertex AI Studio proxy")

    if not (env.get("MODEL_PROXY_KEY") or "").strip():
        errors.append("Missing MODEL_PROXY_KEY")
    api_key = (env.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        errors.append("Missing GEMINI_API_KEY (AI Studio key required; Vertex ADC forbidden)")
    elif api_key.startswith("sk-ant-"):
        errors.append("Policy violation: GEMINI_API_KEY appears to be an Anthropic key")

    parts = urllib.parse.urlsplit(upstream.strip())
    host = (parts.hostname or "").lower()
    if parts.scheme not in ("http", "https") or not host:
        errors.append(f"Invalid upstream URL: {upstream!r}")
    else:
        for bad in FORBIDDEN_HOST_SUBSTRINGS:
            if bad in host:
                errors.append(f"Policy violation: forbidden upstream host {host!r}")
        is_loopback = host in ("127.0.0.1", "localhost", "::1")
        if host != ALLOWED_UPSTREAM_HOST and not (allow_loopback_upstream and is_loopback):
            errors.append(f"Upstream host must be {ALLOWED_UPSTREAM_HOST!r} (got {host!r})")
        if host == ALLOWED_UPSTREAM_HOST and parts.scheme != "https":
            errors.append("Upstream generativelanguage.googleapis.com must use https://")
    return errors


def _resolve_model_alias(raw_model: str) -> tuple[str, bool, tuple[str, str] | None, str | None]:
    """Strip ``google-cloud/`` or ``-judge``, normalize legacy aliases, enforce allowlist."""
    model = raw_model.strip()
    if model.startswith("google-cloud/"):
        model = model.split("/", 1)[1]
    is_judge = model.endswith(JUDGE_SUFFIX)
    if is_judge:
        model = model[: -len(JUDGE_SUFFIX)]
    alias_effort: tuple[str, str] | None = None
    if model in LEGACY_MODEL_ALIASES:
        canonical, openai_effort, native_level = LEGACY_MODEL_ALIASES[model]
        model = canonical
        alias_effort = (openai_effort, native_level)
    if model not in ALLOWED_GEMINI_MODELS:
        return (
            model,
            is_judge,
            None,
            f"Model {raw_model!r} is disallowed (AI Studio Gemini-only allowlist: "
            f"{', '.join(sorted(ALLOWED_GEMINI_MODELS))}; "
            f"legacy aliases: {', '.join(sorted(LEGACY_MODEL_ALIASES))} -> gemini-4-helium)",
        )
    return model, is_judge, alias_effort, None


def normalize_model(raw_model: str) -> tuple[str, bool, str | None]:
    """Strip optional ``google-cloud/`` or ``-judge`` suffix and enforce Gemini allowlist."""
    model, is_judge, _, err = _resolve_model_alias(raw_model)
    return model, is_judge, err


def find_blocked_tool(payload: Mapping[str, Any]) -> str | None:
    """Reject provider-hosted tools matching PLE fair-play rules."""
    for key in BLOCKED_TOP_LEVEL_KEYS:
        if payload.get(key) is not None:
            return f"blocked parameter {key!r}"
    tools = payload.get("tools")
    if not isinstance(tools, list):
        return None
    for item in tools:
        if not isinstance(item, dict):
            continue
        t_type = str(item.get("type") or "").lower()
        if t_type in BLOCKED_TOOL_TYPES:
            return f"blocked tool type {t_type!r}"
        fn = item.get("function")
        if isinstance(fn, dict) and str(fn.get("name") or "").lower() == "web_search":
            return "blocked tool named 'web_search'"
        for gkey in BLOCKED_GEMINI_TOOL_KEYS:
            if gkey in item:
                return f"blocked Gemini tool key {gkey!r}"
    return None


def prepare_openai_payload(body: Mapping[str, Any]) -> tuple[dict[str, Any], str | None]:
    """Normalize an OpenAI Chat Completions request for AI Studio."""
    model, is_judge, alias_effort, err = _resolve_model_alias(str(body.get("model") or ""))
    if err:
        return {}, err
    blocked = find_blocked_tool(body)
    if blocked:
        return {}, f"the competition gives the harness no web access through the model ({blocked})"
    out = dict(body)
    out["model"] = model
    if not is_judge and not any(out.get(k) is not None for k in CHOSEN_EFFORT_KEYS):
        extra = out.get("extra_body")
        has_extra = isinstance(extra, dict) and any(extra.get(k) is not None for k in CHOSEN_EFFORT_KEYS)
        if not has_extra:
            out["reasoning_effort"] = alias_effort[0] if alias_effort else "high"
    if not is_judge and model in HELIUM_MODEL_IDS:
        for tok_key in ("max_tokens", "max_completion_tokens"):
            val = out.get(tok_key)
            if isinstance(val, int) and not isinstance(val, bool) and val < HELIUM_MIN_OUTPUT_TOKENS:
                out[tok_key] = HELIUM_MIN_OUTPUT_TOKENS
    return out, None


def prepare_native_payload(
    raw_model: str,
    body: Mapping[str, Any],
) -> tuple[str, dict[str, Any], str | None]:
    """Normalize a native Gemini ``generateContent`` request for AI Studio."""
    model, is_judge, alias_effort, err = _resolve_model_alias(raw_model)
    if err:
        return "", {}, err
    blocked = find_blocked_tool(body)
    if blocked:
        return "", {}, f"the competition gives the harness no web access through the model ({blocked})"
    out = dict(body)
    if not is_judge:
        gen_cfg = out.get("generationConfig")
        if not isinstance(gen_cfg, dict):
            gen_cfg = {}
        else:
            gen_cfg = dict(gen_cfg)
        think_cfg = gen_cfg.get("thinkingConfig")
        if not isinstance(think_cfg, dict):
            think_cfg = {}
        else:
            think_cfg = dict(think_cfg)
        if "thinkingLevel" not in think_cfg and "thinkingBudget" not in think_cfg:
            think_cfg["thinkingLevel"] = alias_effort[1] if alias_effort else "HIGH"
            gen_cfg["thinkingConfig"] = think_cfg
        if model in HELIUM_MODEL_IDS:
            max_out = gen_cfg.get("maxOutputTokens")
            if isinstance(max_out, int) and not isinstance(max_out, bool) and max_out < HELIUM_MIN_OUTPUT_TOKENS:
                gen_cfg["maxOutputTokens"] = HELIUM_MIN_OUTPUT_TOKENS
        if gen_cfg:
            out["generationConfig"] = gen_cfg
    return model, out, None


def _build_opener(upstream: str) -> urllib.request.OpenerDirector:
    host = (urllib.parse.urlsplit(upstream).hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def _parse_retry_after_raw(header_val: str | None) -> float | None:
    """Parse HTTP Retry-After header (seconds or HTTP-date) without clamping."""
    if not header_val:
        return None
    raw = header_val.strip()
    try:
        delay = float(raw)
        if delay >= 0:
            return delay
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt is not None:
            delay = dt.timestamp() - time.time()
            return max(0.0, delay)
    except (TypeError, ValueError, OverflowError):
        pass
    return None


def _parse_retry_after(header_val: str | None, max_backoff_sec: float) -> float | None:
    """Parse HTTP Retry-After header (seconds or HTTP-date) clamped to max_backoff_sec."""
    raw = _parse_retry_after_raw(header_val)
    if raw is None:
        return None
    return min(raw, max_backoff_sec)


def is_rpd_exhaustion_error(
    code: int,
    body_bytes: bytes,
    headers: Mapping[str, Any] | None = None,
) -> tuple[bool, str]:
    """Detect daily RPD quota exhaustion on HTTP 429 so proxy fails fast with 0 retries."""
    if int(code) != 429:
        return False, ""
    text = body_bytes.decode("utf-8", errors="replace")
    low = text.lower()
    for marker in RPD_EXHAUSTION_MARKERS:
        if marker in low:
            return True, f"marker:{marker}"
    for m in _RETRY_DELAY_JSON_RE.finditer(text):
        try:
            delay_s = float(m.group(1))
        except ValueError:
            continue
        if delay_s > RPD_RETRY_DELAY_THRESHOLD_SEC:
            return True, f"retryDelay={delay_s:g}s>{RPD_RETRY_DELAY_THRESHOLD_SEC:.0f}s"
    if headers is not None:
        ra_val = headers.get("Retry-After") if hasattr(headers, "get") else None
        if ra_val is None and hasattr(headers, "get"):
            ra_val = headers.get("retry-after")
        ra_secs = _parse_retry_after_raw(str(ra_val) if ra_val is not None else None)
        if ra_secs is not None and ra_secs > RPD_RETRY_DELAY_THRESHOLD_SEC:
            return True, f"Retry-After={ra_secs:.1f}s>{RPD_RETRY_DELAY_THRESHOLD_SEC:.0f}s"
    return False, ""


def _compute_backoff_sec(
    attempt: int,
    *,
    base_backoff_sec: float,
    max_backoff_sec: float,
    retry_after: str | None = None,
) -> float:
    parsed = _parse_retry_after(retry_after, max_backoff_sec)
    if parsed is not None:
        return parsed
    raw = min(max_backoff_sec, base_backoff_sec * (2 ** attempt))
    jitter = 0.85 + 0.30 * random.random()
    return min(max_backoff_sec, raw * jitter)


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def make_proxy_server(
    *,
    host: str,
    port: int,
    proxy_key: str,
    gemini_api_key: str,
    upstream: str = DEFAULT_UPSTREAM,
    timeout_sec: float = 1800.0,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_backoff_sec: float = DEFAULT_BASE_BACKOFF_SEC,
    max_backoff_sec: float = DEFAULT_MAX_BACKOFF_SEC,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance (easy to unit-test)."""
    upstream_base = upstream.rstrip("/")
    opener = _build_opener(upstream_base)

    class _ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _authorized(self) -> bool:
            auth = self.headers.get("Authorization") or ""
            presented = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
            if not presented:
                presented = (self.headers.get("x-goog-api-key") or "").strip()
            return bool(presented) and hmac.compare_digest(presented, proxy_key)

        def _forward(
            self,
            target_url: str,
            body_bytes: bytes,
            headers: dict[str, str],
            *,
            stream: bool,
        ) -> None:
            attempts = max(0, int(max_retries)) + 1
            for attempt in range(attempts):
                req = urllib.request.Request(target_url, data=body_bytes, headers=headers, method="POST")
                try:
                    with opener.open(req, timeout=timeout_sec) as resp:
                        ctype = resp.headers.get("Content-Type") or "application/json"
                        if stream:
                            self.send_response(resp.status)
                            self.send_header("Content-Type", ctype)
                            self.send_header("Cache-Control", "no-cache")
                            self.send_header("Connection", "close")
                            self.end_headers()
                            while True:
                                chunk = resp.read(4096)
                                if not chunk:
                                    break
                                self.wfile.write(chunk)
                                self.wfile.flush()
                        else:
                            data = resp.read()
                            self.send_response(resp.status)
                            self.send_header("Content-Type", ctype)
                            self.send_header("Content-Length", str(len(data)))
                            self.end_headers()
                            self.wfile.write(data)
                        return
                except urllib.error.HTTPError as exc:
                    data = exc.read()
                    code = int(exc.code)
                    is_rpd, rpd_reason = is_rpd_exhaustion_error(code, data, exc.headers)
                    if is_rpd:
                        print(
                            f"ai_studio_model_proxy fail-fast HTTP {code} (no retry): "
                            f"daily RPD exhaustion ({rpd_reason})",
                            file=sys.stderr,
                            flush=True,
                        )
                    elif code in RETRYABLE_STATUS_CODES and attempt + 1 < attempts:
                        delay = _compute_backoff_sec(
                            attempt,
                            base_backoff_sec=base_backoff_sec,
                            max_backoff_sec=max_backoff_sec,
                            retry_after=exc.headers.get("Retry-After") if exc.headers else None,
                        )
                        print(
                            f"ai_studio_model_proxy retry {attempt + 1}/{attempts - 1}: "
                            f"upstream HTTP {code}, sleeping {delay:.2f}s",
                            file=sys.stderr,
                            flush=True,
                        )
                        sleep_fn(delay)
                        continue
                    self.send_response(code)
                    self.send_header("Content-Type", exc.headers.get("Content-Type") or "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    if attempt + 1 < attempts:
                        delay = _compute_backoff_sec(
                            attempt,
                            base_backoff_sec=base_backoff_sec,
                            max_backoff_sec=max_backoff_sec,
                        )
                        print(
                            f"ai_studio_model_proxy retry {attempt + 1}/{attempts - 1}: "
                            f"upstream {type(exc).__name__}, sleeping {delay:.2f}s",
                            file=sys.stderr,
                            flush=True,
                        )
                        sleep_fn(delay)
                        continue
                    self._send_json(502, {"error": {"message": f"upstream error: {type(exc).__name__}"}})
                    return

        def do_GET(self) -> None:  # noqa: N802
            if not self._authorized():
                self._send_json(401, {"error": {"message": "unauthorized"}})
                return
            path = urllib.parse.urlsplit(self.path).path
            if path in ("/v1/models", "/models"):
                models = [
                    {"id": m, "object": "model", "owned_by": "google-ai-studio"}
                    for m in sorted(ALLOWED_GEMINI_MODELS)
                ]
                self._send_json(200, {"object": "list", "data": models})
                return
            if path == "/health":
                self._send_json(200, {"ok": True, "vertex": False, "claude": False})
                return
            self._send_json(400, {"error": {"message": f"unsupported route {path!r}"}})

        def do_POST(self) -> None:  # noqa: N802
            if not self._authorized():
                self._send_json(401, {"error": {"message": "unauthorized"}})
                return
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            length = int(self.headers.get("Content-Length") or "0")
            try:
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw_body.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
            except (ValueError, UnicodeDecodeError) as exc:
                self._send_json(400, {"error": {"message": f"invalid JSON: {exc}"}})
                return

            if path == "/v1/chat/completions":
                normalized, err = prepare_openai_payload(body)
                if err:
                    self._send_json(400, {"error": {"message": err}})
                    return
                target = f"{upstream_base}/v1beta/openai/chat/completions"
                fwd_headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {gemini_api_key}",
                }
                self._forward(
                    target,
                    json.dumps(normalized).encode("utf-8"),
                    fwd_headers,
                    stream=bool(normalized.get("stream")),
                )
                return

            m = NATIVE_GEMINI_RE.fullmatch(path)
            if m:
                raw_model, action = m.group(1), m.group(2)
                model, normalized, err = prepare_native_payload(raw_model, body)
                if err:
                    self._send_json(400, {"error": {"message": err}})
                    return
                qs = f"?{parsed.query}" if parsed.query else ""
                target = f"{upstream_base}/v1beta/models/{model}:{action}{qs}"
                fwd_headers = {
                    "Content-Type": "application/json",
                    "x-goog-api-key": gemini_api_key,
                }
                self._forward(
                    target,
                    json.dumps(normalized).encode("utf-8"),
                    fwd_headers,
                    stream=(action == "streamGenerateContent"),
                )
                return

            self._send_json(400, {"error": {"message": f"unsupported route {path!r}"}})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return _ReusableThreadingHTTPServer((host, port), _ProxyHandler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve google-cloud/gemini-* locally via AI Studio (zero Vertex, zero Claude)."
    )
    parser.add_argument("--host", default=os.environ.get("MODEL_PROXY_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MODEL_PROXY_PORT", "4000")))
    parser.add_argument("--upstream", default=os.environ.get("GOOGLE_GEMINI_BASE_URL", DEFAULT_UPSTREAM))
    parser.add_argument(
        "--max-retries",
        type=int,
        default=int(os.environ.get("PROXY_MAX_RETRIES", str(DEFAULT_MAX_RETRIES))),
    )
    parser.add_argument(
        "--base-backoff-sec",
        type=float,
        default=float(os.environ.get("PROXY_BASE_BACKOFF_SEC", str(DEFAULT_BASE_BACKOFF_SEC))),
    )
    parser.add_argument(
        "--max-backoff-sec",
        type=float,
        default=float(os.environ.get("PROXY_MAX_BACKOFF_SEC", str(DEFAULT_MAX_BACKOFF_SEC))),
    )
    parser.add_argument("--allow-loopback-upstream", action="store_true")
    parser.add_argument("--check", action="store_true", help="Validate policy/env without binding.")
    args = parser.parse_args(argv)

    errors = validate_proxy_config(
        os.environ,
        upstream=args.upstream,
        allow_loopback_upstream=args.allow_loopback_upstream,
    )
    if errors:
        print(json.dumps({"ok": False, "errors": errors}, indent=2))
        return 1
    if args.check:
        print(json.dumps({"ok": True, "vertex": False, "claude": False, "upstream": args.upstream}))
        return 0

    server = make_proxy_server(
        host=args.host,
        port=args.port,
        proxy_key=os.environ["MODEL_PROXY_KEY"],
        gemini_api_key=os.environ["GEMINI_API_KEY"],
        upstream=args.upstream,
        max_retries=args.max_retries,
        base_backoff_sec=args.base_backoff_sec,
        max_backoff_sec=args.max_backoff_sec,
    )
    print(
        f"ai_studio_model_proxy listening on http://{args.host}:{args.port} "
        f"(upstream={args.upstream}, vertex=false, claude=false, "
        f"max_retries={args.max_retries})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
