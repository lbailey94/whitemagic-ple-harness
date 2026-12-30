#!/usr/bin/env python3
# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Non-Vertex, zero-Claude Gemini API judge helper & smoke check for PLE #080.

Strictly enforces NO_VERTEX=1 and NO_CLAUDE=1 when running local evaluation,
regrading, or artifact grading against ``google-research-ple/eval/run.py``.

Why this exists:
  - ``google-research-ple/eval/run.py`` defaults ``JUDGE_MODEL`` to
    ``claude-opus-5-5`` and silently falls back to ``MODEL_PROXY_URL`` (which in
    ``kit/model_proxy/start.sh`` is backed by Vertex AI).
  - Direct AI Studio / Gemini API judging uses ``JUDGE_BASE_URL`` pointing at
    ``https://generativelanguage.googleapis.com/v1beta/openai``, ``JUDGE_API_KEY``
    holding a non-Vertex ``GEMINI_API_KEY``, and ``JUDGE_MODEL`` naming a
    supported Gemini API model.
  - Because ``JUDGE_BASE_URL != MODEL_PROXY_URL``, ``eval/run.py`` does NOT
    append ``-judge`` and automatically allowlists
    ``generativelanguage.googleapis.com`` inside verifier containers.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import ipaddress
import json
import os
from pathlib import Path
import re
import shlex
import sys
import threading
from typing import Any, Mapping
import urllib.error
import urllib.parse
import urllib.request

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GEMINI_NATIVE_BASE_URL = "https://generativelanguage.googleapis.com"
ALLOWED_GEMINI_HOST = "generativelanguage.googleapis.com"
DEFAULT_GEMINI_JUDGE_MODEL = "gemini-4-hydrogen"

DEFAULT_LOCAL_JUDGE_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_LOCAL_JUDGE_MODEL = "wm-judge-fast"
SUPPORTED_LOCAL_JUDGE_MODELS = frozenset({
    "wm-judge-fast",
    "gemma3:1b",
    "gemma3:4b",
    "gemma3:12b",
    "qwen3:8b",
    "qwen2.5:7b",
})
VALID_JUDGE_MODES = ("ai_studio", "local")

SUPPORTED_GEMINI_JUDGE_MODELS = frozenset({
    "gemini-4-argon",
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.1-pro-preview",
})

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

FORBIDDEN_MODEL_SUBSTRINGS = ("claude", "anthropic", "opus", "sonnet", "haiku", "grok")
FORBIDDEN_HOST_SUBSTRINGS = ("aiplatform.googleapis.com", "vertex", "anthropic.com", "x.ai")


def load_env_file(path: Path) -> dict[str, str]:
    """Parse a dotenv-style file without mutating ``os.environ``."""
    values: dict[str, str] = {}
    if not path.is_file():
        raise FileNotFoundError(f"Env file not found: {path}")
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
            val = val[1:-1]
        if key:
            values[key] = val
    return values


def is_local_or_private_host(host: str) -> bool:
    """Return True if *host* is loopback, Docker bridge, or RFC1918 private."""
    h = host.strip().lower().strip("[]")
    if not h:
        return False
    if h in ("127.0.0.1", "localhost", "::1", "host.docker.internal"):
        return True
    try:
        ip = ipaddress.ip_address(h)
        return bool(ip.is_loopback or ip.is_private or ip.is_link_local)
    except ValueError:
        return False


def validate_gemini_judge_config(
    values: Mapping[str, str],
    *,
    mode: str = "ai_studio",
    require_api_key: bool = True,
    allow_loopback_for_test: bool = False,
) -> tuple[dict[str, str], list[str]]:
    """Validate non-Vertex, zero-Claude judge settings fail-closed."""
    errors: list[str] = []
    if mode not in VALID_JUDGE_MODES:
        errors.append(f"Unsupported judge mode {mode!r}; expected one of {VALID_JUDGE_MODES}")
        return {"JUDGE_BASE_URL": "", "JUDGE_MODEL": "", "JUDGE_API_KEY": ""}, errors

    default_url = GEMINI_OPENAI_BASE_URL if mode == "ai_studio" else DEFAULT_LOCAL_JUDGE_BASE_URL
    default_model = DEFAULT_GEMINI_JUDGE_MODEL if mode == "ai_studio" else DEFAULT_LOCAL_JUDGE_MODEL

    base_url = (values.get("JUDGE_BASE_URL") or default_url).strip().rstrip("/")
    model = (values.get("JUDGE_MODEL") or default_model).strip()
    api_key = (values.get("JUDGE_API_KEY") or values.get("GEMINI_API_KEY") or "").strip()

    # Hard policy lock: reject Vertex/Anthropic env vars in source mapping.
    for key in ("VERTEXAI_PROJECT", "GOOGLE_APPLICATION_CREDENTIALS", "ANTHROPIC_API_KEY"):
        if (values.get(key) or "").strip():
            errors.append(f"Policy violation: {key} must be unset for non-Vertex zero-Claude judging")

    if (values.get("MODEL_PROXY_URL") or "").strip():
        errors.append("Policy violation: MODEL_PROXY_URL is set (risk of Vertex fallback in eval/run.py)")

    # Validate URL host & path.
    parts = urllib.parse.urlsplit(base_url)
    host = (parts.hostname or "").lower()
    if parts.scheme not in ("http", "https") or not host:
        errors.append("JUDGE_BASE_URL must be a valid http(s) URL")
    elif parts.query or parts.fragment or "@" in parts.netloc:
        errors.append("JUDGE_BASE_URL must not embed credentials, query, or fragment")
    elif base_url.endswith("/chat/completions"):
        errors.append("JUDGE_BASE_URL must be the OpenAI base URL without /chat/completions")
    else:
        for bad in FORBIDDEN_HOST_SUBSTRINGS:
            if bad in host:
                errors.append(f"Policy violation: forbidden judge host {host!r}")
        if mode == "ai_studio":
            is_loopback = host in ("127.0.0.1", "localhost", "::1")
            if host != ALLOWED_GEMINI_HOST and not (allow_loopback_for_test and is_loopback):
                errors.append(
                    f"JUDGE_BASE_URL host must be {ALLOWED_GEMINI_HOST!r} (got {host!r})"
                )
            if host == ALLOWED_GEMINI_HOST and parts.scheme != "https":
                errors.append("JUDGE_BASE_URL must use https:// for generativelanguage.googleapis.com")
            if host == ALLOWED_GEMINI_HOST and parts.path.rstrip("/") != "/v1beta/openai":
                errors.append(
                    f"JUDGE_BASE_URL path for AI Studio OpenAI compat must be /v1beta/openai (got {parts.path!r})"
                )
        else:
            if not is_local_or_private_host(host):
                errors.append(
                    f"JUDGE_BASE_URL host for --mode local must be loopback or private IP (got {host!r})"
                )

    # Validate model ID (zero Claude/Grok, bare IDs only).
    model_low = model.lower()
    if not model:
        errors.append("JUDGE_MODEL must be non-empty")
    for bad in FORBIDDEN_MODEL_SUBSTRINGS:
        if bad in model_low:
            errors.append(f"Policy violation: forbidden judge model {model!r}")
            break
    if model_low.startswith("vertex") or "/" in model or any(ch in model for ch in " \t\r\n\x00"):
        errors.append(
            f"JUDGE_MODEL must be a bare model ID (e.g. {default_model}), got {model!r}"
        )
    elif mode == "ai_studio" and model not in SUPPORTED_GEMINI_JUDGE_MODELS:
        errors.append(
            f"JUDGE_MODEL {model!r} is not in supported Gemini API set: "
            f"{', '.join(sorted(SUPPORTED_GEMINI_JUDGE_MODELS))}"
        )

    # Validate key without ever echoing its value.
    if mode == "ai_studio":
        if require_api_key and not api_key:
            errors.append("Missing JUDGE_API_KEY (or GEMINI_API_KEY) for non-Vertex AI Studio endpoint")
    else:
        if not api_key:
            api_key = "local-no-key"
    if api_key and re.match(r"^sk-ant-", api_key):
        errors.append("Policy violation: JUDGE_API_KEY appears to be an Anthropic key")

    resolved = {
        "JUDGE_BASE_URL": base_url,
        "JUDGE_MODEL": model,
        "JUDGE_API_KEY": api_key,
    }
    return resolved, errors


def build_sanitized_env(
    base_env: Mapping[str, str],
    resolved_judge: Mapping[str, str],
    *,
    mode: str = "ai_studio",
) -> dict[str, str]:
    """Return a copy of ``base_env`` stripped of Vertex/proxy/Anthropic vars."""
    clean = {k: v for k, v in base_env.items() if k not in STRIPPED_ENV_KEYS}
    clean["JUDGE_BASE_URL"] = resolved_judge["JUDGE_BASE_URL"]
    clean["JUDGE_MODEL"] = resolved_judge["JUDGE_MODEL"]
    clean["JUDGE_API_KEY"] = resolved_judge["JUDGE_API_KEY"]
    if mode == "ai_studio":
        clean["GEMINI_API_KEY"] = resolved_judge["JUDGE_API_KEY"]
        clean["GOOGLE_GEMINI_BASE_URL"] = GEMINI_NATIVE_BASE_URL
    return clean


def build_eval_commands(
    *,
    entry_dir: Path,
    env_file: Path,
    judge_model: str | None = None,
    mode: str = "ai_studio",
    judge_base_url: str | None = None,
    run_dir: Path | None = None,
    tasks: str | None = None,
) -> dict[str, str]:
    """Build exact non-Vertex eval/regrade/artifacts shell invocations."""
    if mode not in VALID_JUDGE_MODES:
        raise ValueError(f"Unsupported mode: {mode!r}")
    resolved_model = judge_model or (
        DEFAULT_GEMINI_JUDGE_MODEL if mode == "ai_studio" else DEFAULT_LOCAL_JUDGE_MODEL
    )
    resolved_base = (
        judge_base_url
        or (GEMINI_OPENAI_BASE_URL if mode == "ai_studio" else DEFAULT_LOCAL_JUDGE_BASE_URL)
    ).rstrip("/")
    q_entry = shlex.quote(str(entry_dir))
    q_env = shlex.quote(str(env_file))
    prefix = (
        "env -u VERTEXAI_PROJECT -u GOOGLE_APPLICATION_CREDENTIALS "
        "-u MODEL_PROXY_URL -u MODEL_PROXY_KEY -u ANTHROPIC_API_KEY "
        f"JUDGE_BASE_URL={shlex.quote(resolved_base)} "
        f"JUDGE_MODEL={shlex.quote(resolved_model)}"
    )
    run_cmd = f"{prefix} uv run python eval/run.py {q_entry} --env-file {q_env}"
    if tasks:
        run_cmd += f" --tasks {shlex.quote(tasks)}"
    artifacts_cmd = f"{prefix} uv run python eval/run.py --artifacts {q_entry} --env-file {q_env}"
    cmds = {"eval_run": run_cmd, "eval_artifacts": artifacts_cmd}
    if run_dir is not None:
        cmds["eval_regrade"] = (
            f"{prefix} uv run python eval/run.py --regrade {shlex.quote(str(run_dir))} --env-file {q_env}"
        )
    return cmds


def render_env_template(
    judge_model: str | None = None,
    *,
    mode: str = "ai_studio",
    judge_base_url: str | None = None,
) -> str:
    """Render a secret-free external env-file template (never writes local.env)."""
    if mode == "local":
        model = judge_model or DEFAULT_LOCAL_JUDGE_MODEL
        base = (judge_base_url or DEFAULT_LOCAL_JUDGE_BASE_URL).rstrip("/")
        return (
            "# PLE #080 Local OpenAI-Compat Judge Env Template (--mode local)\n"
            "# Copy OUTSIDE git repos (e.g. ~/.config/ple/local-judge.env, chmod 600).\n"
            "# NEVER add VERTEXAI_PROJECT, ANTHROPIC_API_KEY, or MODEL_PROXY_URL.\n"
            f"JUDGE_BASE_URL={base}\n"
            "JUDGE_API_KEY=ollama\n"
            f"JUDGE_MODEL={model}\n"
        )
    model = judge_model or DEFAULT_GEMINI_JUDGE_MODEL
    return (
        "# PLE #080 Non-Vertex, Zero-Claude Gemini Judge Env Template\n"
        "# Copy OUTSIDE git repos (e.g. ~/.config/ple/gemini-judge.env, chmod 600).\n"
        "# NEVER commit real keys and NEVER add VERTEXAI_PROJECT or MODEL_PROXY_URL.\n"
        f"GEMINI_API_KEY=<YOUR_AI_STUDIO_GEMINI_API_KEY>\n"
        f"JUDGE_BASE_URL={GEMINI_OPENAI_BASE_URL}\n"
        f"JUDGE_API_KEY=<YOUR_AI_STUDIO_GEMINI_API_KEY>\n"
        f"JUDGE_MODEL={model}\n"
        "# HF_TOKEN=<OPTIONAL_HF_READ_TOKEN>\n"
    )


def _post_chat_completion(
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout_sec: float = 30.0,
) -> tuple[int, dict[str, Any]]:
    url = base_url.rstrip("/") + "/chat/completions"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout_sec) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


def run_mock_transport_smoke(
    model: str | None = None,
    *,
    mode: str = "ai_studio",
) -> dict[str, Any]:
    """Offline $0 smoke test verifying rubric & checks-judge OpenAI-compat payloads."""
    if mode not in VALID_JUDGE_MODES:
        raise ValueError(f"Unsupported mode: {mode!r}")
    resolved_model = model or (
        DEFAULT_GEMINI_JUDGE_MODEL if mode == "ai_studio" else DEFAULT_LOCAL_JUDGE_MODEL
    )
    base_path = "/v1beta/openai" if mode == "ai_studio" else "/v1"
    expected_path = f"{base_path}/chat/completions"
    seen: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            if self.path != expected_path:
                self.send_response(404)
                self.end_headers()
                return
            auth = self.headers.get("Authorization", "")
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen.append({"auth_present": auth.startswith("Bearer "), "body": body})
            reply = {
                "id": "chatcmpl-mock-smoke",
                "object": "chat.completion",
                "model": body.get("model", ""),
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": '{"score": 1.0, "ok": true}'},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 24, "completion_tokens": 12, "total_tokens": 36},
            }
            raw = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        mock_base = f"http://127.0.0.1:{port}{base_path}"
        resolved, errors = validate_gemini_judge_config(
            {
                "JUDGE_BASE_URL": mock_base,
                "JUDGE_MODEL": resolved_model,
                "JUDGE_API_KEY": "mock-judge-key",
            },
            mode=mode,
            allow_loopback_for_test=True,
        )
        assert not errors, errors

        # 1) Simulate rubric grader (eval/run.py -> grade.py): max_completion_tokens
        s1, r1 = _post_chat_completion(
            resolved["JUDGE_BASE_URL"],
            resolved["JUDGE_API_KEY"],
            {
                "model": resolved["JUDGE_MODEL"],
                "messages": [{"role": "user", "content": "rubric smoke"}],
                "max_completion_tokens": 32000,
                "temperature": 0.0,
            },
        )
        # 2) Simulate checks-judge relay (eor/foundation/lv): max_tokens + thinking allowance
        s2, r2 = _post_chat_completion(
            resolved["JUDGE_BASE_URL"],
            resolved["JUDGE_API_KEY"],
            {
                "model": resolved["JUDGE_MODEL"],
                "messages": [{"role": "user", "content": "checks-judge smoke"}],
                "max_tokens": 16000,
                "temperature": 0.0,
            },
        )
        return {
            "ok": s1 == 200 and s2 == 200 and len(seen) == 2,
            "mode": f"offline_mock_0usd_{mode}",
            "vertex_calls": 0,
            "claude_calls": 0,
            "rubric_status": s1,
            "rubric_model": r1.get("model"),
            "checks_judge_status": s2,
            "checks_judge_model": r2.get("model"),
            "auth_headers_ok": all(item["auth_present"] for item in seen),
            "no_judge_suffix": all(
                not str(item["body"].get("model", "")).endswith("-judge") for item in seen
            ),
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate & smoke-test a non-Vertex, zero-Claude Gemini/local judge for PLE #080."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tmpl = sub.add_parser("template", help="Print a secret-free external env-file template.")
    p_tmpl.add_argument("--mode", choices=VALID_JUDGE_MODES, default="ai_studio")
    p_tmpl.add_argument("--model", default=None)
    p_tmpl.add_argument("--base-url", default=None)

    p_val = sub.add_parser("validate", help="Validate an env file or current env fail-closed.")
    p_val.add_argument("--mode", choices=VALID_JUDGE_MODES, default="ai_studio")
    p_val.add_argument("--env-file", type=Path, default=None)
    p_val.add_argument("--allow-missing-key", action="store_true")

    p_smoke = sub.add_parser("smoke", help="Run offline $0 OpenAI-compat transport smoke test.")
    p_smoke.add_argument("--mode", choices=VALID_JUDGE_MODES, default="ai_studio")
    p_smoke.add_argument("--model", default=None)

    p_cmds = sub.add_parser("commands", help="Print sanitized eval/run.py commands.")
    p_cmds.add_argument("--mode", choices=VALID_JUDGE_MODES, default="ai_studio")
    p_cmds.add_argument("--entry-dir", type=Path, required=True)
    p_cmds.add_argument("--env-file", type=Path, required=True)
    p_cmds.add_argument("--model", default=None)
    p_cmds.add_argument("--base-url", default=None)
    p_cmds.add_argument("--run-dir", type=Path, default=None)
    p_cmds.add_argument("--tasks", type=str, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "template":
        print(
            render_env_template(args.model, mode=args.mode, judge_base_url=args.base_url),
            end="",
        )
        return 0
    if args.cmd == "validate":
        values = dict(os.environ)
        if args.env_file is not None:
            values.update(load_env_file(args.env_file))
        resolved, errors = validate_gemini_judge_config(
            values, mode=args.mode, require_api_key=not args.allow_missing_key
        )
        out = {
            "ok": not errors,
            "mode": args.mode,
            "judge_base_url": resolved["JUDGE_BASE_URL"],
            "judge_model": resolved["JUDGE_MODEL"],
            "api_key_present": bool(resolved["JUDGE_API_KEY"]),
            "errors": errors,
        }
        print(json.dumps(out, indent=2))
        return 0 if not errors else 1
    if args.cmd == "smoke":
        res = run_mock_transport_smoke(args.model, mode=args.mode)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.cmd == "commands":
        cmds = build_eval_commands(
            entry_dir=args.entry_dir,
            env_file=args.env_file,
            judge_model=args.model,
            mode=args.mode,
            judge_base_url=args.base_url,
            run_dir=args.run_dir,
            tasks=args.tasks,
        )
        print(json.dumps(cmds, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
