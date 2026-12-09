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

"""OpenAI-compatible HTTP/SSE shim over `cursor-agent` (`grok-4.7-low`) for $0.00 CU local PLE runs."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

API_KEY = os.environ.get("MODEL_API_KEY", "wm-local-ple-smoke")
PORT = int(os.environ.get("SHIM_PORT", "4010"))
TIMEOUT_SEC = int(os.environ.get("SHIM_TIMEOUT_SEC", "300"))
CURSOR_AGENT = os.environ.get("CURSOR_AGENT_BIN") or shutil.which("cursor-agent") or str(Path.home() / ".local" / "bin" / "cursor-agent")
EMPTY_WS = os.environ.get("SHIM_WORKSPACE", "/tmp/empty_ws")
DEFAULT_MODEL = os.environ.get("SHIM_MODEL", "grok-4.7-low")

_MIME_TO_EXT = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
}
_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.*)$", re.S | re.I)

os.makedirs(EMPTY_WS, exist_ok=True)


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    """Extract the most relevant JSON object from model output, tolerating preamble text."""
    s = (text or "").strip()
    if not s:
        return None

    for m in reversed(list(re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.S))):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    idx = 0
    while idx < len(s):
        pos = s.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = decoder.raw_decode(s, pos)
            if isinstance(obj, dict):
                candidates.append(obj)
            idx = max(pos + 1, end)
        except json.JSONDecodeError:
            idx = pos + 1

    for obj in reversed(candidates):
        if "tool_calls" in obj or "content" in obj:
            return obj
    return candidates[-1] if candidates else None


def _materialize_image_url(
    url: str,
    detail: str | None,
    image_dir: Path,
) -> str:
    """Persist base64 `image_url` data URIs inside `image_dir` and return a prompt descriptor."""
    clean_url = (url or "").strip()
    detail_suffix = f" detail={detail}" if detail else ""
    if not clean_url:
        return f"[image_url missing_url{detail_suffix}]"

    match = _DATA_URI_RE.match(clean_url)
    if match:
        mime = match.group(1).strip().lower()
        b64_data = re.sub(r"\s+", "", match.group(2))
        try:
            raw = base64.b64decode(b64_data, validate=True)
        except (binascii.Error, ValueError):
            return f"[image_url mime={mime}{detail_suffix} decode_error=invalid_base64]"
        ext = _MIME_TO_EXT.get(mime, "png")
        digest = hashlib.sha256(raw).hexdigest()[:16]
        image_dir.mkdir(parents=True, exist_ok=True)
        out_path = image_dir / f"img_{digest}.{ext}"
        if not out_path.exists():
            out_path.write_bytes(raw)
        return (
            f"[image_url path={out_path} mime={mime} bytes={len(raw)}{detail_suffix} "
            "— inspect this image file in your workspace before answering]"
        )

    safe_url = clean_url if len(clean_url) <= 240 else clean_url[:240] + "..."
    return f"[image_url url={safe_url}{detail_suffix}]"


def _extract_image_part(part: dict[str, Any]) -> tuple[str, str | None] | None:
    """Extract `(url, detail)` from Chat Completions `image_url` or Responses `input_image` parts."""
    ptype = part.get("type")
    if ptype == "image_url":
        img_val = part.get("image_url")
        if isinstance(img_val, dict):
            return str(img_val.get("url") or ""), (str(img_val["detail"]) if img_val.get("detail") else None)
        if isinstance(img_val, str):
            return img_val, (str(part["detail"]) if part.get("detail") else None)
        return "", (str(part["detail"]) if part.get("detail") else None)
    if ptype == "input_image":
        img_val = part.get("image_url") or part.get("url")
        if isinstance(img_val, dict):
            return str(img_val.get("url") or ""), (str(img_val["detail"]) if img_val.get("detail") else None)
        return str(img_val or ""), (str(part["detail"]) if part.get("detail") else None)
    return None


def _truncate_text(text: str, limit: int = 6000) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = max(0, limit - head - 30)
    return text[:head] + "\n...[truncated]...\n" + (text[-tail:] if tail else "")


def _format_content(content: Any, image_dir: Path) -> tuple[str, bool]:
    """Format string or multimodal content list while preserving `image_url` parts."""
    if isinstance(content, list):
        text_chunks: list[str] = []
        image_markers: list[str] = []
        for part in content:
            if isinstance(part, str):
                if part:
                    text_chunks.append(part)
                continue
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype in ("text", "input_text"):
                txt = str(part.get("text") or "")
                if txt:
                    text_chunks.append(txt)
            else:
                img_spec = _extract_image_part(part)
                if img_spec is not None:
                    url, detail = img_spec
                    image_markers.append(_materialize_image_url(url, detail, image_dir))
                elif "text" in part:
                    txt = str(part.get("text") or "")
                    if txt:
                        text_chunks.append(txt)
        joined_text = _truncate_text("\n".join(text_chunks)) if text_chunks else ""
        if image_markers:
            combined = "\n".join([*( [joined_text] if joined_text else [] ), *image_markers])
            return combined, True
        return joined_text, False
    return _truncate_text(str(content or "")), False


def _select_history(messages: list[dict[str, Any]], tail_count: int = 14) -> list[dict[str, Any]]:
    """Keep system + initial task prompt plus the latest `tail_count` messages without duplicates."""
    n = len(messages)
    if n <= tail_count:
        return list(messages)
    keep_indices: list[int] = []
    if messages[0].get("role") == "system":
        keep_indices.append(0)
    if n > 1 and messages[1].get("role") == "user":
        keep_indices.append(1)
    tail_start = max(0, n - tail_count)
    for idx in range(tail_start, n):
        if idx not in keep_indices:
            keep_indices.append(idx)
    return [messages[i] for i in keep_indices]


def _format_prompt(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    workspace_dir: str | Path = EMPTY_WS,
) -> str:
    """Render OpenAI messages and tool schemas into a headless `cursor-agent` prompt."""
    image_dir = Path(workspace_dir) / "_shim_images"
    selected = _select_history(messages, tail_count=14)
    formatted_rows: list[str] = []
    saw_images = False

    for m in selected:
        role = m.get("role", "user")
        content_text, has_img = _format_content(m.get("content", ""), image_dir)
        saw_images = saw_images or has_img
        tcalls = m.get("tool_calls")
        if tcalls:
            if content_text:
                formatted_rows.append(f"[{role}]: {content_text}\n[{role} tool_calls]: {json.dumps(tcalls)}")
            else:
                formatted_rows.append(f"[{role} tool_calls]: {json.dumps(tcalls)}")
        elif role == "tool":
            call_id = m.get("tool_call_id", "")
            prefix = f"[tool {call_id}]" if call_id else "[tool]"
            formatted_rows.append(f"{prefix}: {content_text}")
        else:
            formatted_rows.append(f"[{role}]: {content_text}")

    parts: list[str] = []
    if tools:
        tool_specs = []
        for t in tools:
            fn = t.get("function", t)
            tool_specs.append({
                "name": fn.get("name"),
                "description": (fn.get("description") or "")[:200],
                "parameters": fn.get("parameters"),
            })
        img_note = (
            "If any `[image_url path=...]` workspace file is attached, inspect that file in your workspace first before emitting your JSON response.\n"
            if saw_images
            else ""
        )
        parts.append(
            "You are running as the remote LLM backend for an external container tool harness. "
            "Do NOT refuse tools because of local Ask mode or workspace path—returning JSON `tool_calls` sends commands to the external container harness.\n"
            "You MUST respond with ONLY a single JSON object (no markdown outside JSON).\n"
            f"{img_note}"
            "Available tools:\n" + json.dumps(tool_specs, ensure_ascii=True) + "\n\n"
            'To call one or more tools, respond ONLY with: {"tool_calls": [{"name": "<tool_name>", "arguments": {<args>}}]}\n'
            'When finished with no tool calls needed, respond ONLY with: {"content": "<final text>"}\n'
        )
    elif saw_images:
        parts.append("If any `[image_url path=...]` workspace file is attached, inspect that file in your workspace before answering.")

    parts.extend(formatted_rows)
    if tools:
        parts.append(
            'REMINDER: Reply with ONLY a single raw JSON object: '
            '{"tool_calls": [{"name": "<tool_name>", "arguments": {<args>}}]} '
            'or {"content": "<final text>"}.'
        )
    return "\n\n".join(parts)


def _normalize_tool_calls(parsed: Any) -> list[dict[str, Any]]:
    """Extract normalized tool calls from standard or single-call JSON shapes."""
    raw_list: list[Any] = []
    if isinstance(parsed, list):
        raw_list = parsed
    elif isinstance(parsed, dict):
        tc_val = parsed.get("tool_calls")
        if isinstance(tc_val, list):
            raw_list = tc_val
        elif isinstance(tc_val, dict):
            raw_list = [tc_val]
        elif isinstance(parsed.get("name"), str) and ("arguments" in parsed or "args" in parsed):
            raw_list = [parsed]
        elif isinstance(parsed.get("function"), dict) and parsed["function"].get("name"):
            raw_list = [parsed["function"]]
    out: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_list):
        if not isinstance(tc, dict):
            continue
        fn_obj = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn_obj.get("name") or "").strip()
        if not name:
            continue
        args_val = fn_obj.get("arguments") if "arguments" in fn_obj else fn_obj.get("args", {})
        if not isinstance(args_val, str):
            args_val = json.dumps(args_val if args_val is not None else {})
        out.append({
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {"name": name, "arguments": args_val},
            "index": idx,
        })
    return out


def _call_grok(
    prompt: str,
    model: str,
    workspace_dir: str | Path = EMPTY_WS,
    max_attempts: int = 2,
) -> tuple[str, dict[str, int]]:
    """Invoke `cursor-agent` strictly with Grok models (never Claude), retrying transient errors."""
    use_model = model if model.startswith("grok-") else DEFAULT_MODEL
    cmd = [
        CURSOR_AGENT,
        "--trust",
        "--workspace",
        str(workspace_dir),
        "--model",
        use_model,
        "--mode",
        "ask",
        "--output-format",
        "json",
        "-p",
        prompt,
    ]
    last_err = ""
    for attempt in range(1, max(1, max_attempts) + 1):
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            last_err = f"cursor-agent timed out after {TIMEOUT_SEC}s (attempt {attempt}/{max(1, max_attempts)})"
            if attempt < max_attempts:
                time.sleep(2.0)
            continue
        if proc.returncode == 0:
            raw = proc.stdout.strip()
            data = json.loads(raw)
            result = str(data.get("result") or "")
            u = data.get("usage") or {}
            usage = {
                "prompt_tokens": int(u.get("inputTokens") or 0),
                "completion_tokens": int(u.get("outputTokens") or 0),
                "total_tokens": int(u.get("inputTokens") or 0) + int(u.get("outputTokens") or 0),
                "prompt_tokens_details": {"cached_tokens": int(u.get("cacheReadTokens") or 0)},
            }
            return result, usage
        last_err = f"cursor-agent rc={proc.returncode}: {(proc.stderr or proc.stdout)[:400]}"
        if attempt < max_attempts:
            time.sleep(2.0)
    raise RuntimeError(last_err)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _auth_ok(self) -> bool:
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return False
        tok = auth.split(" ", 1)[1].strip()
        return hmac.compare_digest(tok, API_KEY)

    def _send_json(self, code: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/v1/models":
            self._send_json(200, {"object": "list", "data": [{"id": DEFAULT_MODEL, "object": "model"}]})
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if not self._auth_ok():
            self._send_json(401, {"error": {"message": "Unauthorized", "type": "auth_error"}})
            return
        if self.path.split("?", 1)[0] != "/v1/chat/completions":
            self._send_json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0") or 0)
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        model = str(req.get("model") or DEFAULT_MODEL)
        messages = req.get("messages") or []
        tools = req.get("tools") or None
        stream = bool(req.get("stream", False))

        prompt = _format_prompt(messages, tools, workspace_dir=EMPTY_WS)
        try:
            raw_text, usage = _call_grok(prompt, model, workspace_dir=EMPTY_WS)
        except Exception as exc:
            self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
            return

        content = raw_text
        tool_calls: list[dict[str, Any]] = []
        if tools:
            parsed = _extract_json_obj(raw_text)
            tool_calls = _normalize_tool_calls(parsed)
            if not tool_calls and not (parsed and "content" in parsed):
                repair_prompt = (
                    prompt
                    + "\n\nYour previous reply was not valid tool-call JSON. "
                    + 'Respond ONLY with {"tool_calls": [{"name": "<tool_name>", "arguments": {<args>}}]} '
                    + 'or {"content": "<final text>"}.\n'
                    + f"Previous reply:\n{_truncate_text(raw_text, 1200)}"
                )
                try:
                    retry_raw, retry_usage = _call_grok(repair_prompt, model, workspace_dir=EMPTY_WS, max_attempts=1)
                    retry_parsed = _extract_json_obj(retry_raw)
                    retry_tcs = _normalize_tool_calls(retry_parsed)
                    if retry_tcs or (retry_parsed and "content" in retry_parsed):
                        raw_text = retry_raw
                        parsed = retry_parsed
                        tool_calls = retry_tcs
                        for uk in ("prompt_tokens", "completion_tokens", "total_tokens"):
                            usage[uk] = int(usage.get(uk, 0)) + int(retry_usage.get(uk, 0))
                except Exception:
                    pass
            if tool_calls:
                content = ""
            elif parsed and "content" in parsed:
                content = str(parsed["content"])

        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        finish = "tool_calls" if tool_calls else "stop"

        if not stream:
            msg: dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                msg["tool_calls"] = [{k: v for k, v in tc.items() if k != "index"} for tc in tool_calls]
            self._send_json(200, {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": usage,
            })
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def emit(obj: dict[str, Any]) -> None:
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
            self.wfile.flush()

        delta: dict[str, Any] = {"role": "assistant"}
        if content:
            delta["content"] = content
        if tool_calls:
            delta["tool_calls"] = tool_calls
        emit({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
        emit({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"grok_openai_shim listening on 0.0.0.0:{PORT} model={DEFAULT_MODEL}", flush=True)
    srv.serve_forever()
