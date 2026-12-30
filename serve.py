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

"""Official PLE WebSocket server (`$PORT`) wired to the WhiteMagic PLE harness.

Integrates:
- `taskbridge` WebSocket protocol v1 (`exec`, `read_file`, `write_file`, `http` MCP, `cancel` -> `done`)
- ZDR runtime endpoint guard (`harness.config`)
- Multi-file workspace indexer & DAG planner (`harness.planner`)
- Crystal Waterfall v3 immutable invariant pins & NOOA compaction (`harness.context_waterfall`)
- Typed Code Mode sandbox (`harness.code_mode`)
- Strict Hard-Constraint Gate (`G=1`) + early-write checkpointing (`harness.verifier`)
- Iterative Objective Optimizer (`O' -> 1`) with automatic `G=1` rollback (`harness.optimizer`)
- Canonical Merkle SHA-256 execution receipts (`harness.receipts`)
"""

from __future__ import annotations

import asyncio
import base64
import email.utils
import hashlib
import inspect
import io
import ipaddress
import json
import math
import os
import posixpath
import random
import re
import shlex
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

try:
    from PIL import Image, ImageOps  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - Pillow is installed via requirements.txt
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]

try:
    import openai  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - allows offline unit testing without openai installed
    openai = None  # type: ignore[assignment]

import taskbridge
from harness.code_mode import CodeSandbox
from harness.config import ZDRViolationError
from harness.context_waterfall import (
    DEFAULT_MAX_ACTIVE_IMAGES,
    CrystalWaterfall,
    PinImmutabilityError,
    count_active_images,
    evict_old_images,
)
from harness.nooa_folding import SpanFoldingManager
from harness.deliverables import (
    CHECK_BEGIN,
    CHECK_END,
    MANIFEST_BEGIN,
    MANIFEST_END,
    PY_SMOKE_BEGIN,
    PY_SMOKE_END,
    SELF_CHECK_BEGIN,
    SELF_CHECK_END,
    ExpectedDeliverable,
    build_disk_check_command,
    build_py_smoke_run_command,
    build_self_check_command,
    build_turn0_manifest_command,
    detect_binary_read_rejection,
    audit_submission_archive,
    extract_expected_deliverables,
    extract_marker_json,
    extract_project_roots,
    format_turn0_api_reminders,
    is_deliverable_path,
)
from harness.as3_upgrades import (
    BlindFirstVerifier,
    MonotonicCEGISGuard,
    SpecLedger,
    check_parametric_ssot,
    extract_iis_unsat_core,
)
from harness.cgr_oracle import (
    check_ifc_aabbs,
    check_workbook_argmax,
    format_cgr_counterexample,
)
from harness.exec_recovery import diagnose_exec_error
from harness.optimizer import ObjectiveOptimizer
from harness.planner import EngineeringPlanner, build_remote_index_command
from harness.receipts import build_receipt, write_receipt
from harness.domain_verifiers import format_domain_guard_brief, match_domain_verifiers
from harness.verifier import EarlyWriteCheckpoint, EngineeringVerifier

if openai is not None:
    _APIError = openai.APIError
    _APIStatusError = openai.APIStatusError
    _OpenAIError = openai.OpenAIError
else:  # pragma: no cover

    class _OpenAIError(Exception):
        pass

    class _APIError(_OpenAIError):
        pass

    class _APIStatusError(_APIError):
        status_code: int = 400


MODEL = os.environ.get("MODEL_NAME", "")
MODEL_API = os.environ.get("MODEL_API", "")
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
RESPONSES_MODELS = ("gpt-6",)
RESPONSES_ONLY = re.compile(
    r"/v1/responses|not supported.{0,80} in /v1/chat/completions"
)
CACHE_MARK = "claude" in MODEL.lower()
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "150000"))
DEFAULT_MAX_TURNS = 120
DEFAULT_MAX_CONSECUTIVE_IMAGE_TURNS = 4
DEFAULT_MAX_VIEW_IMAGE_CALLS = 24
DEFAULT_IMAGE_MAX_DIM = 1600
MAX_IMAGE_PNG_BYTES = 1_500_000
TOOL_RESULT_CHARS = 30_000
DIRECT_MCP_CHARS = 40_000
MAX_TOOLS = 128
KEEP_RECENT_RESULTS = 12
FINISH_MARGIN_SEC = 180
DEFAULT_MAX_API_RETRIES = 6
RETRY_BASE_DELAYS = (2.0, 5.0, 10.0)
RETRY_WAITS = RETRY_BASE_DELAYS
RATE_LIMIT_RETRY_DELAYS = (8.0, 16.0, 28.0, 45.0, 65.0, 65.0, 65.0)
RPD_RETRY_DELAY_THRESHOLD_SEC = 3600.0
RPD_EXHAUSTION_MARKERS = (
    "generaterequestsperdayperprojectpermodel",
    "perdayperprojectpermodel",
    "requestsperday",
    "daily quota",
)
_RETRY_DELAY_JSON_RE = re.compile(r"""['"]retryDelay['"]\s*:\s*['"]([0-9]+(?:\.[0-9]+)?)s['"]""", re.IGNORECASE)
RETRYABLE_5XX_CODES = frozenset({500, 502, 503, 504, 520, 522, 524, 530})
RETRYABLE_STATUS_CODES = frozenset({408, 409, 429}) | RETRYABLE_5XX_CODES
RETRYABLE_EXC_NAMES = frozenset({
    "APIConnectionError",
    "APITimeoutError",
    "BadGatewayError",
    "ChunkedEncodingError",
    "ClientConnectorError",
    "ConnectError",
    "ConnectTimeout",
    "GatewayTimeoutError",
    "IncompleteRead",
    "InternalServerError",
    "MidStreamFallbackError",
    "PoolTimeout",
    "ProtocolError",
    "RateLimitError",
    "ReadError",
    "ReadTimeout",
    "RemoteDisconnected",
    "RemoteProtocolError",
    "ServerDisconnectedError",
    "ServiceUnavailableError",
    "SSLError",
    "StreamCut",
    "TimeoutException",
    "WriteError",
    "WriteTimeout",
})
_STUB_SCRIPT_MARKER_RE = re.compile(
    r"\b(?:v\d+\s+runnable|runnable\s+baseline|initial\s+typed\s+mep\s+segments?|"
    r"minimal\s+(?:runnable\s+)?baseline|starter\s+stub|stub\s+baseline|placeholder)\b",
    re.I,
)
_DATA_HALL_MEP_RE = re.compile(
    r"(?:data[\s_-]*hall|mep[\s_-]*routing|multi[\s_-]*system|multiple\s+systems|all\s+systems)",
    re.I,
)
_MEP_SYSTEM_TOKEN_RE = re.compile(
    r"\b(?:chilled\s+water|chw|condenser\s+water|busway|electrical|power|fiber|data|"
    r"ventilation|duct(?:work)?|sprinkler|fire\s+protection|plumbing|condensate|drain)\b",
    re.I,
)
CONTEXT_FULL = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many"
    r" tokens|prompt is too long|maximum prompt length"
    r"|(input|prompt|request|messages?)\b[^.]{0,40}(too long|exceed)"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
WINDOW_RE = re.compile(
    r"maximum context length (?:is |of )?(\d+)"
    r"|context (?:window|length|size)(?: limit)?(?: is| of)? (\d+)"
    r"|tokens? > (\d+) maximum|maximum number of tokens allowed \((\d+)\)"
    r"|maximum prompt length is (\d+)",
    re.I,
)
PROMPT_RE = re.compile(
    r"(\d+) input tokens|(\d+) in the messages|prompt is too long: (\d+)"
    r"|input token count \((\d+)\)|request contains (\d+) tokens",
    re.I,
)
MIN_OUTPUT = 1024
UNREAD_KEEP = 600
CONTEXT_MARGIN = 1024
UNSUPPORTED = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support|not"
    r" (allowed|permitted)"
    r"|extra (inputs|fields)|unexpected",
    re.I,
)
CALL_FIELDS = {"index", "id", "type", "function"}
FUNCTION_FIELDS = {"name", "arguments"}
DELTA_FIELDS = {
    "role",
    "content",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
    "annotations",
    "reasoning_content",
    "reasoning",
}

_DISALLOWED_ZDR_PATTERNS = (
    ":free",
    "/free",
    "free-tier",
    "free_tier",
    "makersuite",
    "training=true",
    "allow_training",
    "data_retention=true",
)
_SAFE_PROXY_HOSTS = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}
_INTERNAL_DNS_SUFFIXES = (
    ".internal",
    ".local",
    ".localhost",
    ".docker",
    ".svc.cluster.local",
)


def _is_internal_docker_or_proxy_host(host: str) -> bool:
    """True for Docker/proxy service names, internal DNS, and non-public IP literals."""
    name = (host or "").strip().lower().rstrip(".")
    if name.startswith("[") and name.endswith("]"):
        name = name[1:-1]
    if not name:
        return False
    if name in _SAFE_PROXY_HOSTS:
        return True
    if "." not in name and ":" not in name:
        return True
    for suffix in _INTERNAL_DNS_SUFFIXES:
        bare = suffix.lstrip(".")
        if name == bare or name.endswith(suffix):
            return True
    try:
        addr = ipaddress.ip_address(name)
    except ValueError:
        return False
    return bool(addr.is_loopback or addr.is_private or addr.is_link_local or addr.is_unspecified)

SYSTEM = """You are an expert engineering agent working on a task in a Linux container. Your tools act inside it: \
bash (starts in {workdir}), read_file, view_image, write_file, edit_file, plus harness verification/indexing tools \
(index_workspace, pin_invariant, fold_span, verify_and_checkpoint, optimize_objective). The container has no internet access.{mcp}

Scoring & Execution Protocol (s = 0.4 * p + 0.6 * G * O'):
- Structured-Data-First Inspection: A Turn-0 Auto-Workspace Manifest is attached to the task prompt. Read structured/machine-readable \
files FIRST via ONE batch Python script in `bash` (`pymupdf`/`pdftotext`/`pypdf` for PDF — prefer `import pymupdf` over `fitz`, `openpyxl` for XLSX, `ezdxf` for DXF, \
`zipfile` for ZIP) instead of 1-by-1 discovery loops, BEFORE calling `view_image`. Never call `read_file` on binary/document containers \
(.pdf, .xlsx, .zip, .docx, etc.).
- Multimodal Drawings & Images: Reserve `view_image` (with optional `crop=[x0, y0, x1, y1]` to zoom into schedule tables, \
dimensions, notes, or legends) ONLY for scanned/graphical pages without embedded text or raster drawings — NEVER write ASCII-art \
pixel readers or `pgrid` scripts! Avoid spending consecutive turns on `view_image` without running `bash` or writing code.
- Use `pin_invariant` sparingly for final critical constants, code clauses, and design limits (keep raw multi-row tables in scratch JSON/Python files rather than calling `pin_invariant` 1-by-1).
- Do NOT write unrequested scratch files into `output/` or pollute {workdir} when the task asks for clean outputs.
- Phase 1 (G=1 Hard-Constraint Gate FIRST): Compute with python3 code (not by hand), write a working v0 deliverable to the required `output/` \
path early (hard phase-gate by Turn 40, ideally ~10-20% budget), and call `verify_and_checkpoint` to persist a verified G=1 snapshot.
- Phase 2 (O' -> 1 Optimization): Once G=1 is persisted, refine design objective O' toward 1.0 using code/SciPy or `optimize_objective`, \
re-verifying G=1 at every step (any regression automatically rolls back to the last G=1 checkpoint).
- Before finishing: Confirm every required deliverable exists on disk, is non-empty, and passes integrity checks (non-empty ZIP/XLSX without \
`#REF!`/`#DIV/0!`/`inf`/`nan`, every required workbook sheet and constraint register populated with real computed multi-row engineering entries rather than 1-row/3-row stubs, \
valid `.py`, and for `.ifc` models: typed IFC entities with real 3D `IfcShapeRepresentation` geometry, never placement-only proxies).
- You have about {minutes} minutes in total (and at most {max_turns} turns); remaining time is shown after tool outputs.

{plan}

When done, answer without calling a tool: a concise summary of every deliverable (file paths and key verified results)."""

MCP_DIRECT = """

The task also offers its own tools (functions named <server>__<tool>)."""

MCP_CATALOG = """

The task also offers its own tools, listed below by server. Call mcp_find to see parameters, then mcp_call to run it.
{catalog}"""

SUMMARY_PROMPT = """The conversation is getting long, so earlier turns will be removed. Write concise technical notes \
preserving: task requirements, all discovered file paths and numbers, every file created/modified and its verification status, \
G=1 checkpoint status, and remaining steps."""


def validate_zdr_runtime(
    model_name: str | None = None,
    base_url: str | None = None,
    model_api: str | None = None,
) -> None:
    """Enforce ZDR policy on runtime model configuration before issuing requests."""
    name = (model_name if model_name is not None else os.environ.get("MODEL_NAME", "")).strip()
    url = (base_url if base_url is not None else (os.environ.get("MODEL_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "")).strip()
    api = (model_api if model_api is not None else os.environ.get("MODEL_API", "")).strip()
    haystack = " ".join((name, url, api)).lower()
    for pat in _DISALLOWED_ZDR_PATTERNS:
        if pat in haystack:
            raise ZDRViolationError(f"Runtime endpoint/model matched blocked ZDR pattern '{pat}'.")
    if url:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme and parsed.scheme != "https" and not _is_internal_docker_or_proxy_host(host):
            raise ZDRViolationError(f"Remote model URL '{url}' must use HTTPS unless routed through a local proxy.")


def _default_client() -> Any:
    if openai is None:
        return None
    base_url = os.environ.get("MODEL_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    api_key = os.environ.get("MODEL_API_KEY") or os.environ.get("OPENAI_API_KEY") or "none"
    return openai.AsyncOpenAI(
        base_url=base_url,
        api_key=api_key,
        max_retries=0,
        timeout=900,
    )


def tool(
    name: str, description: str, required: list[str], **properties: Any
) -> dict[str, Any]:
    """Build an OpenAI function-tool specification dictionary."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


TOOLS = [
    tool(
        "bash",
        "Run a bash command in the task container and return exit code and output.",
        ["command"],
        command={"type": "string"},
        timeout_sec={"type": "integer", "description": "Stop command after N seconds (default 120)."},
    ),
    tool(
        "read_file",
        "Read a text file from the task container (auto-detects and attaches image files if binary PNG/JPEG/GIF/WEBP).",
        ["path"],
        path={"type": "string"},
    ),
    tool(
        "view_image",
        "Inspect an image file (PNG, JPEG, GIF, WEBP, or PDF page) visually. Supports optional crop=[x0, y0, x1, y1] "
        "(normalized 0.0..1.0 floats OR pixel coordinates > 1) to zoom into schedule tables, legends, or fine print.",
        ["path"],
        path={"type": "string", "description": "Path to the image (or PDF) file in the task container."},
        crop={
            "type": "array",
            "items": {"type": "number"},
            "description": "Optional [x0, y0, x1, y1] bounding box (normalized 0.0..1.0 or pixel coords > 1).",
        },
        max_dim={"type": "integer", "description": "Maximum width or height in pixels after downscaling (default 1600)."},
        detail={"type": "string", "enum": ["low", "high", "auto"], "description": "Vision detail mode (default 'high')."},
        page={"type": "integer", "description": "1-based page number if path is a PDF (default 1)."},
    ),
    tool(
        "write_file",
        "Create or overwrite a file in the task container; parent directories are created.",
        ["path", "content"],
        path={"type": "string"},
        content={"type": "string"},
        append={"type": "boolean", "description": "Append instead of overwriting."},
    ),
    tool(
        "edit_file",
        "Replace exact text in a task container file.",
        ["path", "old_text", "new_text"],
        path={"type": "string"},
        old_text={"type": "string"},
        new_text={"type": "string"},
        replace_all={"type": "boolean"},
    ),
    tool(
        "index_workspace",
        "Run read-only multi-file workspace indexer (PDF/EML/CSV/XLSX/DXF/JSON/YAML/TXT) in the task container.",
        [],
        workdir={"type": "string", "description": "Directory to index (defaults to task workdir)."},
        max_files={"type": "integer", "description": "Maximum files to index (default 200)."},
    ),
    tool(
        "pin_invariant",
        "Pin an immutable engineering invariant (unit, factor, clause) into Crystal Waterfall v3.",
        ["key", "value"],
        key={"type": "string"},
        value={"type": "string"},
        unit={"type": "string"},
        source_clause={"type": "string"},
    ),
    tool(
        "verify_and_checkpoint",
        "Evaluate G=1 hard-constraint gate, compute s=0.4*p+0.6*G*O', and persist early-write G=1 snapshot (with automatic rollback on G=0 if a prior G=1 exists).",
        ["deliverable"],
        deliverable={"type": "object", "description": "Deliverable dict with summary, quantities, claims."},
        constraints={"type": "array", "description": "Optional list of constraint dicts (constraint_id, metric_key, op, limit, unit, hard)."},
        equations={"type": "array", "description": "Optional list of equation dicts (id, lhs, rhs)."},
        expected_outputs={"type": "object", "description": "Optional expected_outputs mapping."},
        objective={"type": "object", "description": "Optional objective spec (objective_key, bound, direction, o_naive)."},
        deliverable_files={"type": "array", "description": "Optional container file paths to snapshot/restore on G=1/G=0."},
    ),
    tool(
        "optimize_objective",
        "Evaluate candidate deliverables toward O' -> 1, re-verifying G=1 at every step and rolling back any G=0 regression.",
        ["baseline_deliverable", "candidates"],
        baseline_deliverable={"type": "object"},
        candidates={"type": "array"},
        constraints={"type": "array"},
        equations={"type": "array"},
        expected_outputs={"type": "object"},
        objective={"type": "object"},
        deliverable_files={"type": "array"},
    ),
    tool(
        "fold_span",
        "NOOA model-curated span folding: replace turns [start_turn, end_turn] with a compact summary_pin while preserving Turn-0 prefix and untouched suffix KV cache, pruning unreferenced scratch turns.",
        ["start_turn", "end_turn", "summary_pin"],
        start_turn={"type": "integer", "description": "First working turn (>=1) to fold."},
        end_turn={"type": "integer", "description": "Last working turn to fold."},
        summary_pin={"type": "string", "description": "Compact summary preserving verified values, file paths, and next steps."},
        drop_unused={"type": "boolean", "description": "Delete unreferenced scratch/discovery turns instead of summarizing them (default true)."},
    ),
]

MCP_TOOLS = [
    tool(
        "mcp_find",
        "Show the description and parameters of the task's MCP tools matching a query.",
        ["query"],
        query={"type": "string"},
    ),
    tool(
        "mcp_call",
        "Run one of the task's MCP tools.",
        ["tool", "arguments"],
        tool={"type": "string"},
        arguments={"type": "object"},
    ),
]


def clip(text: str, limit: int = TOOL_RESULT_CHARS) -> str:
    """Middle-truncate `text` if it exceeds `limit` characters."""
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    return f"{text[:head]}\n[... {len(text) - limit} characters cut ...]\n{text[-(limit - head):]}"


def parse_arguments(call: dict[str, Any]) -> dict[str, Any] | str:
    """Parse tool-call arguments into a dict or return an error string."""

    def reject(constant: str) -> None:
        raise ValueError(f"{constant} is not valid JSON")

    try:
        args = json.loads(call["arguments"] or "{}", parse_constant=reject)
        if not isinstance(args, dict):
            raise ValueError("the arguments must be a JSON object")
        call["arguments"] = (
            json.dumps(args, ensure_ascii=False)
            .encode("utf-8", "replace")
            .decode("utf-8")
        )
        return args
    except ValueError as exc:
        call["arguments"] = "{}"
        return f"error: the arguments are not a valid JSON object ({exc}); send the call again"


def unique_name(name: str, taken: Any) -> str:
    """Truncate `name` to 64 chars and disambiguate duplicates."""
    candidate, n = name[:64], 1
    while candidate in taken:
        n += 1
        candidate = f"{name[:63 - len(str(n))]}_{n}"
    return candidate


def visible(text: str) -> str:
    """Strip `<think>...</think>` blocks from assistant content."""
    return re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S).strip()


def extra_fields(part: Any, known: set[str]) -> dict[str, Any]:
    """Extract provider-specific extra fields from a streamed SDK object."""
    fields = getattr(part, "model_extra", None) or {}
    return {k: v for k, v in fields.items() if k not in known and v is not None}


def merged(old: Any, new: Any, key: str = "") -> Any:
    """Merge streamed delta extra fields."""
    if key == "thinking_blocks" and isinstance(new, list):
        return thinking_blocks(old if isinstance(old, list) else [], new)
    if isinstance(old, dict) and isinstance(new, dict):
        return {**old, **{k: merged(old.get(k), v, k) for k, v in new.items()}}
    if isinstance(old, list) and isinstance(new, list):
        return old + new
    return new


def thinking_blocks(blocks: list[dict[str, Any]], new: list[Any]) -> list[dict[str, Any]]:
    """Accumulate streamed Claude `thinking_blocks` deltas."""
    out = [dict(b) for b in blocks]
    for b in new:
        if not isinstance(b, dict):
            continue
        last = out[-1] if out else None
        if (
            last is None
            or last.get("signature")
            or last.get("data")
            or b.get("data")
            or last.get("type") != b.get("type")
        ):
            out.append(dict(b))
            continue
        last["thinking"] = (last.get("thinking") or "") + (b.get("thinking") or "")
        if b.get("signature"):
            last["signature"] = b["signature"]
    return out


def signed(block: Any) -> bool:
    """Return True if thinking block carries signature or redacted data."""
    return isinstance(block, dict) and bool(block.get("signature") or block.get("data"))


def drop_thinking(message: dict[str, Any], unless: Any = lambda block: False) -> dict[str, Any]:
    """Filter unsigned thinking blocks before sending messages back."""
    if isinstance(message.get("thinking_blocks"), list):
        message["thinking_blocks"] = [b for b in message["thinking_blocks"] if unless(b)]
    fields = message.get("provider_specific_fields")
    if isinstance(fields, dict) and isinstance(fields.get("thinking_blocks"), list):
        message["provider_specific_fields"] = {
            **fields,
            "thinking_blocks": [b for b in fields["thinking_blocks"] if unless(b)],
        }
    return message


def marked(messages: list[dict[str, Any]], model_name: str = "") -> list[dict[str, Any]]:
    """Mark system prompt and newest message for Claude prompt caching."""
    use_mark = ("claude" in model_name.lower()) if model_name else CACHE_MARK
    if not use_mark:
        return messages
    out = list(messages)
    for i in {0, len(out) - 1}:
        m, content = out[i], out[i].get("content")
        if isinstance(content, str) and content:
            out[i] = {
                **m,
                "content": [{"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}],
            }
        else:
            out[i] = {**m, "cache_control": {"type": "ephemeral"}}
    return out


def detect_image_mime(data: bytes) -> str | None:
    """Detect supported raster image MIME type from raw magic bytes."""
    if data.startswith(b"\x89PNG\r\n\x1a\n") or data.startswith(b"\x89PNG"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")) or data.startswith(b"GIF8"):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _resolve_crop_box(crop: Any, width: int, height: int) -> tuple[int, int, int, int]:
    """Parse normalized (0..1) or pixel (>1) [x0, y0, x1, y1] crop coordinates."""
    if not isinstance(crop, (list, tuple)) or len(crop) != 4:
        raise ValueError("crop must be a 4-element list [x0, y0, x1, y1]")
    vals: list[float] = []
    for v in crop:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError("crop coordinates must be numeric")
        vals.append(float(v))
    is_normalized = all(0.0 <= v <= 1.0 for v in vals)
    if is_normalized:
        px0 = int(round(vals[0] * width))
        py0 = int(round(vals[1] * height))
        px1 = int(round(vals[2] * width))
        py1 = int(round(vals[3] * height))
    else:
        px0 = int(round(vals[0]))
        py0 = int(round(vals[1]))
        px1 = int(round(vals[2]))
        py1 = int(round(vals[3]))
    px0 = max(0, min(px0, width))
    px1 = max(0, min(px1, width))
    py0 = max(0, min(py0, height))
    py1 = max(0, min(py1, height))
    if px1 <= px0 or py1 <= py0:
        raise ValueError(f"invalid or empty crop box {crop!r} for image dimensions {width}x{height}")
    return (px0, py0, px1, py1)


def process_image_bytes(
    data: bytes,
    crop: list[float | int] | None = None,
    max_dim: int = DEFAULT_IMAGE_MAX_DIM,
) -> dict[str, Any]:
    """Crop, downscale, and encode image bytes as compact PNG/JPEG data URL via Pillow."""
    if Image is None:
        raise RuntimeError("Pillow is required on the serve side for multimodal image inspection.")
    with Image.open(io.BytesIO(data)) as opened:
        img = ImageOps.exif_transpose(opened) if ImageOps is not None else opened
        img.load()
        orig_w, orig_h = img.size
        applied_crop: list[int] | None = None
        if crop is not None:
            box = _resolve_crop_box(crop, orig_w, orig_h)
            img = img.crop(box)
            applied_crop = list(box)

        dim_cap = max(64, int(max_dim))
        cur_w, cur_h = img.size
        if max(cur_w, cur_h) > dim_cap:
            scale = dim_cap / float(max(cur_w, cur_h))
            new_w = max(1, int(round(cur_w * scale)))
            new_h = max(1, int(round(cur_h * scale)))
            resampling = getattr(Image, "Resampling", Image).LANCZOS
            img = img.resize((new_w, new_h), resampling)

        sent_w, sent_h = img.size
        if img.mode == "P":
            img = img.convert("RGBA" if "transparency" in img.info else "RGB")
        elif img.mode not in ("RGB", "RGBA", "L", "LA"):
            img = img.convert("RGB")

        png_buf = io.BytesIO()
        img.save(png_buf, format="PNG", optimize=True)
        raw_out = png_buf.getvalue()
        out_mime = "image/png"

        if len(raw_out) > MAX_IMAGE_PNG_BYTES:
            if img.mode in ("RGBA", "LA"):
                bg = Image.new("RGB", img.size, (255, 255, 255))
                alpha = img.split()[-1]
                bg.paste(img.convert("RGB"), mask=alpha)
                rgb_img = bg
            else:
                rgb_img = img.convert("RGB")
            jpg_buf = io.BytesIO()
            rgb_img.save(jpg_buf, format="JPEG", quality=85, optimize=True)
            jpg_bytes = jpg_buf.getvalue()
            if len(jpg_bytes) < len(raw_out):
                raw_out = jpg_bytes
                out_mime = "image/jpeg"

    b64 = base64.b64encode(raw_out).decode("ascii")
    return {
        "data_url": f"data:{out_mime};base64,{b64}",
        "mime": out_mime,
        "orig_size": [orig_w, orig_h],
        "sent_size": [sent_w, sent_h],
        "crop": applied_crop,
        "encoded_bytes": len(raw_out),
    }


def response_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Chat Completions history to Responses API input items."""
    items = []
    for m in messages:
        if m["role"] == "tool":
            items.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": m["content"]})
        elif m["role"] != "assistant":
            content = m["content"]
            if isinstance(content, list):
                converted = []
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") == "text":
                        converted.append({"type": "input_text", "text": part.get("text", "")})
                    elif part.get("type") == "image_url":
                        img_info = part.get("image_url") or {}
                        converted.append({
                            "type": "input_image",
                            "image_url": img_info.get("url", ""),
                            **({"detail": img_info["detail"]} if img_info.get("detail") else {}),
                        })
                items.append({"role": m["role"], "content": converted})
            else:
                items.append({"role": m["role"], "content": content})
        elif "output_items" in m:
            calls = iter(m.get("tool_calls") or [])
            for item in m["output_items"]:
                call = next(calls, None) if item.get("type") == "function_call" else None
                if call:
                    item = {
                        **item,
                        "call_id": call["id"],
                        "name": call["function"]["name"],
                        "arguments": call["function"]["arguments"],
                    }
                items.append(item)
        else:
            if m.get("content"):
                items.append({"role": "assistant", "content": m["content"]})
            items += [
                {
                    "type": "function_call",
                    "call_id": c["id"],
                    "name": c["function"]["name"],
                    "arguments": c["function"]["arguments"],
                }
                for c in m.get("tool_calls") or []
            ]
    return items


def chat_usage(usage: Any) -> Any:
    """Normalize Responses API usage into Chat Completions shape."""
    if usage is None:
        return None
    details = getattr(usage, "input_tokens_details", None)
    return types.SimpleNamespace(
        prompt_tokens=usage.input_tokens or 0,
        completion_tokens=usage.output_tokens or 0,
        prompt_tokens_details=types.SimpleNamespace(
            cached_tokens=getattr(details, "cached_tokens", 0) or 0
        ),
    )


class MCPServer(taskbridge.MCPClient):
    """Client wrapper for a task container MCP server."""

    def __init__(self, session: taskbridge.Session, spec: dict[str, Any]):
        super().__init__(session, spec["url"], client="whitemagic-ple-harness")
        self.name = spec["name"]
        self.tools: list[dict[str, Any]] = []

    async def start(self) -> None:
        await self.initialize()
        self.tools = await self.list_tools()

    async def call(self, name: str, arguments: dict[str, Any]) -> str:
        result = await self.call_tool(name, arguments)
        parts = []
        content = result.get("content") if isinstance(result.get("content"), list) else []
        for item in content:
            kind = item.get("type") if isinstance(item, dict) else None
            if kind == "text":
                parts.append(str(item.get("text", "")))
            elif kind == "resource":
                parts.append(json.dumps(item.get("resource"))[:TOOL_RESULT_CHARS])
            elif kind == "resource_link":
                parts.append(json.dumps(item)[:TOOL_RESULT_CHARS])
            else:
                parts.append(f"[{kind or 'unknown'} content not shown]")
        if not parts and result.get("structuredContent") is not None:
            parts.append(json.dumps(result["structuredContent"]))
        text = "\n".join(parts) or "(no content)"
        return f"error: {text}" if result.get("isError") else text


class Reply:
    """Accumulates a streamed chat-completion response and its tool calls."""

    def __init__(self) -> None:
        self.text, self.reasoning, self.calls, self.usage, self.finish = "", "", {}, None, None
        self.extra: dict[str, Any] = {}
        self._by_index: dict[Any, int] = {}
        self._by_id: dict[str, int] = {}
        self._last: int | None = None

    def add_call(self, part: Any) -> None:
        index, call_id = getattr(part, "index", None), getattr(part, "id", None) or ""
        function = getattr(part, "function", None)
        name = (getattr(function, "name", None) or "") if function else ""
        key = self._by_index.get(index) if index is not None else None
        if key is not None and call_id and self.calls[key]["id"] not in ("", call_id):
            key = None
        if key is not None and not call_id and name and self._another_call(self.calls[key], name):
            key = None
        if key is None and call_id:
            key = self._by_id.get(call_id)
        if (
            key is None
            and index is None
            and not call_id
            and self._last is not None
            and not (name and self._another_call(self.calls[self._last], name))
        ):
            key = self._last
        if key is None:
            key = len(self.calls)
            self.calls[key] = {"id": "", "name": "", "arguments": "", "extra": {}, "function_extra": {}}
        if index is not None:
            self._by_index[index] = key
        if call_id:
            self._by_id[call_id] = key
        call = self.calls[key]
        call["id"] = call["id"] or call_id
        call["name"] = call["name"] or name
        call["arguments"] += (getattr(function, "arguments", None) or "") if function else ""
        call["extra"] = merged(call["extra"], extra_fields(part, CALL_FIELDS))
        if function:
            call["function_extra"] = merged(call["function_extra"], extra_fields(function, FUNCTION_FIELDS))
        self._last = key

    @staticmethod
    def _another_call(call: dict[str, Any], name: str) -> bool:
        if not call["name"]:
            return False
        if name != call["name"]:
            return True
        try:
            return isinstance(json.loads(call["arguments"]), dict)
        except ValueError:
            return False

    def message(self) -> dict[str, Any]:
        message: dict[str, Any] = {**self.extra, "role": "assistant", "content": self.text or None}
        if self.calls:
            message["tool_calls"] = [
                {
                    **c["extra"],
                    "id": c["id"],
                    "type": "function",
                    "function": {
                        **c["function_extra"],
                        "name": c["name"],
                        "arguments": c["arguments"],
                    },
                }
                for c in self.calls.values()
            ]
        if self.reasoning:
            message["reasoning_content"] = self.reasoning
        return drop_thinking(message, unless=signed)


class OutOfTime(Exception):
    """Raised when retrying a failed model call would exceed the time budget."""


class CutOff(asyncio.TimeoutError):
    """Raised when a streamed reply is cut off by its per-call deadline."""


class StreamBadRequest(_OpenAIError):
    """Raised when an SSE stream reports a non-retryable bad request error."""


BAD_REQUEST = frozenset({
    "invalid_request_error",
    "context_length_exceeded",
    "invalid_value",
    "invalid_prompt",
})


def stream_error(error: Any) -> _OpenAIError:
    def field(name: str) -> Any:
        return error.get(name) if isinstance(error, dict) else getattr(error, name, None)

    message = str(field("message") or "")
    code_val = field("code")
    try:
        code_num = int(code_val) if code_val is not None and str(code_val).isdigit() else None
    except (TypeError, ValueError):
        code_num = None
    if code_num is not None and (code_num in RETRYABLE_STATUS_CODES or code_num >= 500):
        return StreamCut(f"the stream reported a transient error ({code_num}): {message}")
    named = {field("type"), code_val} & BAD_REQUEST
    if named or CONTEXT_FULL.search(message):
        return StreamBadRequest(message)
    return StreamCut(f"the stream reported an error: {message}")


class StreamCut(_OpenAIError):
    """Raised when an SSE stream ends before reporting a finish reason."""


class Agent:
    """WebSocket session agent wired to Crystal Waterfall v3, Verifier Gate, Optimizer, and Receipts."""

    def __init__(
        self,
        session: taskbridge.Session,
        client: Any = None,
        model_name: str | None = None,
        state_dir: Path | None = None,
        max_turns: int | None = None,
        max_active_images: int | None = None,
        max_consecutive_image_turns: int | None = None,
        max_api_retries: int | None = None,
        sleep_fn: Any = None,
        compact_at_tokens: int | None = None,
    ) -> None:
        self.session = session
        self.model = model_name or os.environ.get("MODEL_NAME", MODEL)
        validate_zdr_runtime(model_name=self.model)
        self.client = client if client is not None else _default_client()
        self.tools = list(TOOLS)
        self.mcp: dict[str, tuple[MCPServer, dict[str, Any]]] = {}
        self.messages: list[dict[str, Any]] = []
        self.prompt_tokens = 0
        self.output_ceiling = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
        self.context_window: int | None = None
        self.max_output = self.output_ceiling
        self.token_limit = "max_completion_tokens"
        effort = os.environ.get("REASONING_EFFORT") or (
            "max" if any(m in self.model.lower() for m in MAX_EFFORT_MODELS) else "high"
        )
        # Argon supports low/medium/high (max reduces reasoning vs high; never send thinkingBudget)
        if "argon" in self.model.lower() and effort.strip().lower() == "max":
            effort = "high"
        self.effort = {"reasoning_effort": effort} if effort else {}
        self.responses = self.model.lower().startswith(RESPONSES_MODELS)
        self.finish_margin = FINISH_MARGIN_SEC
        self.max_turns = max(
            1,
            int(max_turns if max_turns is not None else os.environ.get("MAX_TURNS", str(DEFAULT_MAX_TURNS))),
        )
        self.max_active_images = max(
            0,
            int(
                max_active_images
                if max_active_images is not None
                else os.environ.get("MAX_ACTIVE_IMAGES", str(DEFAULT_MAX_ACTIVE_IMAGES))
            ),
        )
        self.max_consecutive_image_turns = max(
            0,
            int(
                max_consecutive_image_turns
                if max_consecutive_image_turns is not None
                else os.environ.get(
                    "MAX_CONSECUTIVE_IMAGE_TURNS",
                    str(DEFAULT_MAX_CONSECUTIVE_IMAGE_TURNS),
                )
            ),
        )
        self.max_view_image_calls = max(
            0,
            int(os.environ.get("WM_MAX_VIEW_IMAGE_CALLS", str(DEFAULT_MAX_VIEW_IMAGE_CALLS))),
        )
        self.max_api_retries = max(
            0,
            int(
                max_api_retries
                if max_api_retries is not None
                else os.environ.get("MAX_API_RETRIES", str(DEFAULT_MAX_API_RETRIES))
            ),
        )
        self._sleep = sleep_fn if sleep_fn is not None else asyncio.sleep
        self.start_time = time.monotonic()

        # Per-task serve-container scratch directory (never touches /app in task container)
        task_id = str(session.task.get("session") or "default")
        self.task_id = task_id
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if state_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix=f"wm-ple-{task_id[:12]}-")
            self.state_dir = Path(self._temp_dir.name)
        else:
            self.state_dir = Path(state_dir)
            self.state_dir.mkdir(parents=True, exist_ok=True)

        self.compact_at_tokens = max(
            1024,
            int(
                compact_at_tokens
                if compact_at_tokens is not None
                else os.environ.get("COMPACT_AT_TOKENS", str(COMPACT_AT_TOKENS))
            ),
        )
        self.waterfall = CrystalWaterfall(max_tokens=self.compact_at_tokens)
        self.span_folder = SpanFoldingManager()
        self.planner = EngineeringPlanner()
        self.verifier = EngineeringVerifier()
        self.g1_checkpoint = EarlyWriteCheckpoint(self.state_dir / "g1_checkpoints")
        self.optimizer = ObjectiveOptimizer(self.verifier, self.g1_checkpoint)
        self.spec_ledger = SpecLedger()
        self.blind_verifier = BlindFirstVerifier()
        self.cegis_guard = MonotonicCEGISGuard()
        self.sandbox = CodeSandbox(
            workdir=self.state_dir / "sandbox",
            spill_dir=self.state_dir / "spills",
        )
        self.turn_counter = 0
        self.code_runs: list[dict[str, Any]] = []
        self.last_deliverable: dict[str, Any] = {}
        self.last_verification: dict[str, Any] = {}
        self.g1_container_snapshot: dict[str, bytes] = {}
        self.usage_totals = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0}
        self._pending_images: list[dict[str, Any]] = []
        self.has_deliverable_write = False
        self.has_bash_exec = False
        self.consecutive_image_turns = 0
        self.total_image_turns = 0
        self.consecutive_any_image_turns = 0
        self._last_image_budget_cap_turn = -10
        self._view_image_calls = 0
        self._view_image_seen: dict[tuple[str, tuple[float, ...] | None, int], int] = {}
        self._early_pacing_sent = False
        self._pacing_20_sent = False
        self._pacing_25_sent = False
        self._phase_gate_40_sent = False
        self._pacing_50_sent = False
        self._pacing_65_sent = False
        self._pacing_80_sent = False
        self._wrapup_pacing_sent = False
        self._late_turn_edit_guard_sent = False
        self._runnable_gate_turns_sent: set[int] = set()
        self._early_verify_gate_turns_sent: set[int] = set()
        self._auto_domain_verify_t75_ran = False
        self._verify_checkpoint_called = False
        self._verified_g1_achieved = False
        self._g1_snapshot_stale = False
        self._checkpoint_deliverable_hashes: dict[str, str] = {}
        self._no_empty_tool_window = max(0, int(os.environ.get("WM_NO_EMPTY_TOOL_WINDOW", "35")))
        self._no_empty_tool_retries = 0
        self._last_cgr_counterexample: str | None = None
        self.visual_last_sanity_cap = max(0, int(os.environ.get("WM_VISUAL_LAST_SANITY_CAP", "2")))
        self._visual_last_sanity_calls = 0
        self.project_roots: list[str] = extract_project_roots(
            self.session.instruction, self.session.workdir
        )
        self.expected_deliverables, self.expects_output = extract_expected_deliverables(
            self.session.instruction,
            self.session.workdir,
            project_roots=self.project_roots,
        )
        self.turn0_manifest: str = ""
        self.turn0_output_baselines: dict[str, dict[str, Any]] = {}
        self.turn0_installed_packages: dict[str, str] = {}
        self.turn0_missing_packages: list[str] = []
        self.turn0_extensions: list[str] = []
        self._missing_deliverable_retries = 0
        self._self_check_nudges = 0
        self._last_self_checked_hashes: dict[str, str] = {}
        self._midrun_self_check_nudges = 0
        self._midrun_self_check_runs = 0
        self._last_midrun_self_checked_hashes: dict[str, str] = {}
        self._midrun_deliverable_paths_touched: list[str] = []
        self._deliverable_write_hashes: dict[str, str] = {}
        self._last_runnable_py: dict[str, bytes] = {}
        self._nonstub_runnable_py: set[str] = set()
        self._stub_runnable_py: set[str] = set()
        self._dirty_py_deliverables: set[str] = set()
        self._domain_verifier_signatures: set[str] = set()
        self._domain_verifier_nudges = 0
        self._last_domain_result: dict[str, Any] = {}
        self._design_basis_pin_audit_sent = False

    def _append_user_steering(self, text: str) -> None:
        """Append steering text without creating consecutive user messages."""
        if self.messages and self.messages[-1].get("role") == "user":
            content = self.messages[-1].get("content")
            if isinstance(content, list):
                content.append({"type": "text", "text": text})
                return
            if isinstance(content, str):
                self.messages[-1]["content"] = f"{content}\n\n{text}" if content else text
                return
        self.messages.append({"role": "user", "content": text})

    def _early_write_turn(self) -> int:
        """Compute the initial G=1 early-write nudge turn (Turn 10 when MAX_TURNS=100)."""
        base = min(10, max(5, int(self.max_turns * 0.12)))
        return min(max(2, self.max_turns - 1), base) if self.max_turns >= 3 else 1

    async def _collect_turn0_manifest(self) -> str:
        """Run ONE fast container probe before Turn 1 to inventory workspace and output baselines."""
        cmd = build_turn0_manifest_command(
            self.project_roots,
            expected_deliverables=self.expected_deliverables,
        )
        try:
            res = await self.session.exec(cmd, timeout_sec=25)
        except (taskbridge.Cancelled, asyncio.CancelledError):
            raise
        except (taskbridge.TaskError, RuntimeError, ValueError, OSError) as exc:
            await self.session.log(f"turn0_manifest skipped: {exc}")
            return ""
        parsed = extract_marker_json(res.get("output") or "", MANIFEST_BEGIN, MANIFEST_END)
        if not parsed:
            return ""
        manifest_text = str(parsed.get("manifest_text") or "").strip()
        baselines = parsed.get("output_baselines")
        if isinstance(baselines, dict):
            self.turn0_output_baselines = baselines
        installed_pkgs = parsed.get("installed_packages")
        if isinstance(installed_pkgs, dict):
            self.turn0_installed_packages = {str(k): str(v) for k, v in installed_pkgs.items()}
        missing_pkgs = parsed.get("missing_packages")
        if isinstance(missing_pkgs, list):
            self.turn0_missing_packages = [str(x) for x in missing_pkgs]
        exts = parsed.get("extensions")
        if isinstance(exts, list):
            self.turn0_extensions = [str(x) for x in exts]
        if manifest_text:
            self.turn0_manifest = manifest_text
            self.waterfall.add_span("manifest", manifest_text, turn=0)
        return manifest_text

    async def _check_deliverables_on_disk(self) -> dict[str, Any]:
        """Probe container disk for expected deliverables and non-starter output/ files."""
        cmd = build_disk_check_command(
            self.project_roots,
            self.expected_deliverables,
            self.turn0_output_baselines,
            expects_output=self.expects_output,
            workdir=self.session.workdir,
        )
        try:
            res = await self.session.exec(cmd, timeout_sec=15)
        except (taskbridge.Cancelled, asyncio.CancelledError):
            raise
        except (taskbridge.TaskError, RuntimeError, ValueError, OSError) as exc:
            await self.session.log(f"disk_check error: {exc}")
            return {
                "all_satisfied": self.has_deliverable_write,
                "expected_results": [],
                "output_files": [],
                "valid_files": [],
                "probe_error": str(exc),
            }
        parsed = extract_marker_json(res.get("output") or "", CHECK_BEGIN, CHECK_END)
        if not parsed:
            return {
                "all_satisfied": self.has_deliverable_write,
                "expected_results": [],
                "output_files": [],
                "valid_files": [],
            }
        if parsed.get("all_satisfied"):
            self.has_deliverable_write = True
        elif not self.expected_deliverables and not self.expects_output and parsed.get("valid_files"):
            self.has_deliverable_write = True
        return parsed

    @staticmethod
    def _format_missing_deliverables(disk_status: dict[str, Any]) -> str:
        """Format unsatisfied deliverable paths, reasons, and stray parent-cwd hints concisely."""
        parts: list[str] = []
        for er in disk_status.get("expected_results") or []:
            if er.get("satisfied") or er.get("optional"):
                continue
            spec = str(er.get("raw_spec") or "")
            hits = er.get("hits") or []
            if not hits:
                parts.append(f"{spec} (missing)")
            elif any(h.get("unmodified_starter") for h in hits):
                parts.append(f"{spec} (unmodified Turn-0 starter stub)")
            elif any(h.get("size", 0) == 0 for h in hits):
                parts.append(f"{spec} (0 bytes)")
            else:
                parts.append(f"{spec} (invalid)")
        if not parts:
            out_files = disk_status.get("output_files") or []
            if not out_files:
                base_msg = "no files found in output/"
            elif all(f.get("unmodified_starter") for f in out_files):
                base_msg = "only untouched Turn-0 starter file(s) in output/"
            else:
                base_msg = "output/ contains only empty/unmodified file(s)"
        else:
            base_msg = ", ".join(parts)

        stray_files = disk_status.get("stray_files") or []
        if stray_files:
            hints: list[str] = []
            for sf in stray_files[:3]:
                spath = sf.get("path") or ""
                cands = sf.get("expected_candidates") or []
                target = cands[0] if cands else (sf.get("expected_spec") or "the anchored output/ directory")
                hints.append(
                    f"STRAY FILE DETECTED at {spath} ({sf.get('size', 0)}B) — move/write it to {target}"
                )
            base_msg = f"{base_msg}; {'; '.join(hints)}"
        return base_msg

    async def _run_deliverable_self_check(
        self,
        paths: list[str],
        *,
        cost_bound: float | None = None,
        expected_scenarios: list[str] | None = None,
        expected_extensions: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run general-purpose container self-check on deliverable files by extension."""
        clean_paths = [self.path(p) if not p.startswith("/") else p for p in paths if p]
        if not clean_paths:
            return {"files": {}, "critical_issues": []}
        cmd = build_self_check_command(
            clean_paths,
            instruction=self.session.instruction,
            task_id=self.task_id,
            cost_bound=cost_bound,
            expected_scenarios=expected_scenarios,
            expected_extensions=expected_extensions,
        )
        try:
            res = await self.session.exec(cmd, timeout_sec=20)
        except (taskbridge.Cancelled, asyncio.CancelledError):
            raise
        except (taskbridge.TaskError, RuntimeError, ValueError, OSError) as exc:
            await self.session.log(f"self_check error: {exc}")
            return {"files": {}, "critical_issues": [], "probe_error": str(exc)}
        parsed = extract_marker_json(res.get("output") or "", SELF_CHECK_BEGIN, SELF_CHECK_END)
        return parsed or {"files": {}, "critical_issues": []}

    async def _maybe_compact_proactively(self, reply: Reply | None = None) -> bool:
        """Compact context whenever prompt tokens (or estimate) exceed compact_at or length-starved >70%."""
        self.prompt_tokens = max(self.prompt_tokens, self.estimate_prompt_tokens())
        threshold = self.compact_at()
        if self.prompt_tokens > threshold:
            return await self.compact()
        if (
            reply is not None
            and reply.finish == "length"
            and self.prompt_tokens > int(threshold * 0.70)
        ):
            return await self.compact(force=True, target_tokens=int(threshold * 0.70))
        return False

    def _expected_py_deliverables(self) -> list[str]:
        """Return deduplicated expected `.py` deliverable paths from specs and Turn-0 baselines."""
        paths: list[str] = []
        for exp in self.expected_deliverables:
            if exp.is_glob:
                continue
            for cand in exp.candidates:
                if cand.lower().endswith(".py") and cand not in paths:
                    paths.append(cand)
        for base_path in sorted(self.turn0_output_baselines):
            if base_path.lower().endswith(".py") and base_path not in paths:
                paths.append(base_path)
        return paths

    def _is_unmodified_turn0_starter(self, cpath: str, raw: bytes) -> bool:
        """Return True when `raw` matches the captured Turn-0 starter baseline for `cpath`."""
        base_info = self.turn0_output_baselines.get(cpath)
        if not base_info:
            return False
        digest = hashlib.sha256(raw).hexdigest()
        return base_info.get("size") == len(raw) and base_info.get("sha256") == digest

    def _py_mentions_ifc(self, cpath: str, script_text: str) -> bool:
        """True when instruction, expected deliverables, or the script itself names a `.ifc` output."""
        if ".ifc" in (script_text or "").lower():
            return True
        if ".ifc" in (self.session.instruction or "").lower():
            return True
        for exp in self.expected_deliverables:
            blobs = list(getattr(exp, "candidates", []) or [])
            raw_spec = getattr(exp, "raw_spec", "")
            if raw_spec:
                blobs.append(raw_spec)
            if any(".ifc" in str(blob).lower() for blob in blobs):
                return True
        return cpath.lower().endswith(".ifc")

    def _has_nonstub_runnable_py(self) -> bool:
        """True when at least one non-stub runnable `.py` deliverable snapshot exists."""
        if self._nonstub_runnable_py:
            return True
        return any(p not in self._stub_runnable_py for p in self._last_runnable_py)

    def _has_nonstub_or_verified_deliverable(self) -> bool:
        """True when a verified G=1 checkpoint or non-stub deliverable exists."""
        if self._verified_g1_achieved:
            return True
        if (
            self._expected_py_deliverables()
            or self._last_runnable_py
            or self._dirty_py_deliverables
            or self._stub_runnable_py
        ):
            return self._has_nonstub_runnable_py()
        return bool(self.has_deliverable_write)

    def _is_stub_py_deliverable(
        self,
        cpath: str,
        script_text: str,
        ifc_meta: dict[str, Any] | None = None,
    ) -> bool:
        """Detect minimal starter/stub `.py` deliverables that must not silence pacing/image gates."""
        inst = self.session.instruction or ""
        sys_tokens = {m.group(0).lower() for m in _MEP_SYSTEM_TOKEN_RE.finditer(inst)}
        multi_mep_task = bool(_DATA_HALL_MEP_RE.search(inst) or len(sys_tokens) >= 2)
        has_stub_marker = bool(_STUB_SCRIPT_MARKER_RE.search(script_text or ""))

        if isinstance(ifc_meta, dict) and ifc_meta:
            rlen_raw = ifc_meta.get("routed_length_mm")
            rlen = float(rlen_raw) if rlen_raw is not None else None
            n_seg = int(ifc_meta.get("segments_with_geometry") or 0)
            n_prod = int(ifc_meta.get("non_spatial_products") or 0)
            if multi_mep_task and rlen is not None and rlen < 15000.0:
                return True
            if has_stub_marker and ((rlen is not None and rlen < 15000.0) or n_seg <= 6 or n_prod <= 12):
                return True
            return False

        if has_stub_marker and len((script_text or "").splitlines()) <= 80:
            return True
        return False

    async def _inspect_ifc_snapshot(
        self, cpath: str, raw: bytes
    ) -> tuple[str | None, dict[str, Any] | None]:
        """Validate IFC deliverables produced by `cpath`, returning `(block_reason, agg_ifc_meta)`."""
        try:
            script = raw.decode("utf-8")
        except UnicodeDecodeError:
            script = raw.decode("utf-8", "replace")
        hinted = self._py_mentions_ifc(cpath, script)
        probe_paths = [cpath]
        for exp in self.expected_deliverables:
            if getattr(exp, "is_glob", False):
                continue
            for cand in getattr(exp, "candidates", []) or []:
                if str(cand).lower().endswith(".ifc") and str(cand) not in probe_paths:
                    probe_paths.append(str(cand))
        sc = await self._run_deliverable_self_check(probe_paths)
        files = sc.get("files") or {}
        ifc_paths = [path for path in files if str(path).lower().endswith(".ifc")]
        if not hinted and not ifc_paths:
            return None, None
        issues = [str(item) for item in (sc.get("critical_issues") or [])]
        ifc_issues = [
            item for item in issues
            if any(
                tok in item.lower()
                for tok in (".ifc", "ifc ", "routed_length", "connectivity", "unreached", "err_connectivity")
            )
        ]
        agg_meta: dict[str, Any] | None = None
        for path, meta in files.items():
            if str(path).lower().endswith(".ifc") and isinstance(meta, dict):
                if agg_meta is None:
                    agg_meta = {
                        "routed_length_mm": float(meta.get("routed_length_mm") or 0.0),
                        "segments_with_geometry": int(meta.get("segments_with_geometry") or 0),
                        "non_spatial_products": int(meta.get("non_spatial_products") or 0),
                        "flow_with_geometry": int(meta.get("flow_with_geometry") or 0),
                        "connectivity_ok": bool(meta.get("connectivity_ok", True)),
                    }
                else:
                    agg_meta["routed_length_mm"] += float(meta.get("routed_length_mm") or 0.0)
                    agg_meta["segments_with_geometry"] += int(meta.get("segments_with_geometry") or 0)
                    agg_meta["non_spatial_products"] += int(meta.get("non_spatial_products") or 0)
                    agg_meta["flow_with_geometry"] += int(meta.get("flow_with_geometry") or 0)
                    agg_meta["connectivity_ok"] = agg_meta["connectivity_ok"] and bool(meta.get("connectivity_ok", True))
                if meta.get("error"):
                    ifc_issues.append(f"{path}: {meta.get('error')}")
                if hinted:
                    rlen = meta.get("routed_length_mm")
                    if rlen is not None and float(rlen) <= 0.0:
                        ifc_issues.append(
                            f"{path}: routed_length_mm={rlen} <= 0 (zero-length geometry / ERR_CONNECTIVITY)"
                        )
                    unreached = meta.get("unreached_consumers") or []
                    if meta.get("connectivity_ok") is False or unreached:
                        unr_str = ", ".join(str(u) for u in unreached[:15]) if unreached else "disconnected"
                        ifc_issues.append(
                            f"{path}: IFC connectivity failed; unreached consumers: {unr_str}"
                        )
        if ifc_paths and not ifc_issues:
            return None, agg_meta
        detail = ifc_issues[0] if ifc_issues else "no valid .ifc exists"
        return (
            f"[RUNNABLE-BASELINE-GATE] Refused to snapshot {cpath}: "
            f"check_ifc failed or no valid .ifc deliverable ({detail})"
        ), agg_meta

    async def _ifc_snapshot_block_reason(self, cpath: str, raw: bytes) -> str | None:
        """Refuse `_last_runnable_py` when an IFC-producing script lacks a `check_ifc`-clean `.ifc`."""
        blocked, _ = await self._inspect_ifc_snapshot(cpath, raw)
        return blocked

    def _record_runnable_py_snapshot(
        self, cpath: str, raw: bytes, ifc_meta: dict[str, Any] | None
    ) -> bool:
        """Record rollback snapshot and return True if classified as a minimal stub."""
        self._last_runnable_py[cpath] = raw
        script_text = raw.decode("utf-8", "replace")
        if self._is_stub_py_deliverable(cpath, script_text, ifc_meta):
            self._stub_runnable_py.add(cpath)
            self._nonstub_runnable_py.discard(cpath)
            return True
        self._stub_runnable_py.discard(cpath)
        self._nonstub_runnable_py.add(cpath)
        return False

    async def _snapshot_runnable_py_from_bash(self, command: str) -> list[str]:
        """Snapshot deliverable `.py` files after a successful python/python3 bash execution."""
        if not re.search(r"\bpython(?:3(?:\.\d+)?)?\b", command) or "-m py_compile" in command:
            return []
        notes: list[str] = []
        candidates: set[str] = (
            set(self._dirty_py_deliverables)
            | set(self._last_runnable_py.keys())
            | set(self._expected_py_deliverables())
        )
        for match in re.finditer(r"(?:^|[\s'\"=])((?:/[^\s'\"]+/)?output/[^\s'\"]+\.py)\b", command):
            raw_tok = match.group(1)
            cpath = self.path(raw_tok)
            if self._is_deliverable_path(raw_tok, cpath):
                candidates.add(cpath)

        for cpath in sorted(candidates):
            base = posixpath.basename(cpath)
            if cpath in command or base in command:
                try:
                    raw = await self.session.read_file(cpath)
                except (taskbridge.TaskError, RuntimeError, ValueError, OSError):
                    continue
                if not raw or self._is_unmodified_turn0_starter(cpath, raw):
                    continue
                try:
                    compile(raw.decode("utf-8", "strict"), cpath, "exec")
                except (SyntaxError, UnicodeDecodeError):
                    continue
                blocked, ifc_meta = await self._inspect_ifc_snapshot(cpath, raw)
                if blocked:
                    notes.append(blocked)
                    continue
                if self._record_runnable_py_snapshot(cpath, raw, ifc_meta):
                    notes.append(
                        f"[RUNNABLE-BASELINE-GATE] {cpath} is a minimal/stub baseline; rollback snapshot "
                        "saved, but full multi-system deliverable is still required before gates clear."
                    )
                self._dirty_py_deliverables.discard(cpath)
        return notes

    async def _smoke_check_dirty_py(self, rollback_on_fail: bool = False) -> list[str]:
        """Compile + smoke-run dirty `.py` deliverables; snapshot on pass or optionally rollback on fail."""
        failures: list[str] = []
        for cpath in sorted(list(self._dirty_py_deliverables)):
            cmd = build_py_smoke_run_command(
                cpath,
                timeout_sec=30,
                instruction=self.session.instruction or "",
            )
            try:
                res = await self.session.exec(cmd, timeout_sec=40)
            except (taskbridge.Cancelled, asyncio.CancelledError):
                raise
            except (taskbridge.TaskError, RuntimeError, ValueError, OSError) as exc:
                await self.session.log(f"py_smoke error ({cpath}): {exc}")
                continue
            parsed = extract_marker_json(res.get("output") or "", PY_SMOKE_BEGIN, PY_SMOKE_END)
            if parsed and parsed.get("ok"):
                try:
                    raw = await self.session.read_file(cpath)
                    if raw and not self._is_unmodified_turn0_starter(cpath, raw):
                        blocked, ifc_meta = await self._inspect_ifc_snapshot(cpath, raw)
                        if blocked:
                            failures.append(blocked)
                            continue
                        self._record_runnable_py_snapshot(cpath, raw, ifc_meta)
                except (taskbridge.TaskError, RuntimeError, ValueError, OSError):
                    pass
                self._dirty_py_deliverables.discard(cpath)
                continue

            exit_code = (parsed or {}).get("exit_code", 1)
            err_tail = (
                (parsed or {}).get("stderr_tail")
                or (res.get("output") or "")[-1000:]
                or "smoke run failed"
            )
            if rollback_on_fail and cpath in self._last_runnable_py:
                snap = self._last_runnable_py[cpath]
                await self.session.write_file(cpath, snap, append=False)
                self._dirty_py_deliverables.discard(cpath)
                msg = (
                    f"[wm-ple] ROLLBACK {cpath}: final smoke-run failed (exit_code={exit_code}); "
                    f"restored last runnable snapshot ({len(snap)} bytes). "
                    f"Error: {err_tail.splitlines()[-1][:240] if err_tail.splitlines() else ''}"
                )
                print(msg, file=sys.stderr, flush=True)
                await self.session.log(msg)
            else:
                prefix = "[RUNNABLE-BASELINE-GATE] " if (parsed or {}).get("stage") == "check_ifc" else ""
                smoke_hint = diagnose_exec_error(
                    command=cpath,
                    output=err_tail,
                    exit_code=int(exit_code or 1),
                    installed_packages=self.turn0_installed_packages or None,
                    missing_packages=self.turn0_missing_packages or None,
                )
                err_display = f"{err_tail.rstrip()}\n{smoke_hint}" if smoke_hint else err_tail
                failures.append(f"{prefix}{cpath} (exit_code={exit_code}):\n{err_display}")
        return failures

    async def _maybe_run_midrun_self_check(self, tool_names: list[str]) -> None:
        """Run automatic mid-run deliverable self-check on write_file/edit_file or >=Turn 15 bash changes."""
        touched_paths = list(self._midrun_deliverable_paths_touched)
        self._midrun_deliverable_paths_touched.clear()
        ran_bash = "bash" in tool_names
        if (
            self._midrun_self_check_nudges >= 4
            or self._midrun_self_check_runs >= 12
            or self.turn_counter >= self.max_turns
        ):
            return
        if not touched_paths and not (ran_bash and self.turn_counter >= 15):
            return

        target_paths: list[str] = []
        current_hashes: dict[str, str] = {}
        if self.expects_output or self.expected_deliverables or ran_bash:
            disk_status = await self._check_deliverables_on_disk()
            valid_files = disk_status.get("valid_files") or []
            for vf in valid_files:
                if isinstance(vf, dict) and vf.get("path"):
                    p = vf["path"]
                    target_paths.append(p)
                    current_hashes[p] = str(vf.get("sha256") or "")

        for tp in touched_paths:
            if tp not in target_paths:
                target_paths.append(tp)
            if tp not in current_hashes and tp in self._deliverable_write_hashes:
                current_hashes[tp] = self._deliverable_write_hashes[tp]

        if not target_paths or current_hashes == self._last_midrun_self_checked_hashes:
            return
        self._last_midrun_self_checked_hashes = dict(current_hashes)
        self._midrun_self_check_runs += 1
        sc = await self._run_deliverable_self_check(target_paths)
        issues = sc.get("critical_issues") or []
        if issues:
            self._midrun_self_check_nudges += 1
            self._append_user_steering(
                "[OUTPUT-SELF-CHECK (mid-run)] Critical issue(s) found in deliverable(s) on disk:\n"
                + "\n".join(f"- {iss}" for iss in issues[:10])
                + "\nFix these issues before continuing or finalizing."
            )
        await self._maybe_steer_domain_verifier(target_paths)

    async def _maybe_inject_pacing(self, left: float | None, initial_budget: float | None) -> None:
        """Inject hard phase-gate pacing nudges and disk-verified wrap-up / missing-deliverable alerts."""
        early_turn = self._early_write_turn()
        wrap_turn = max(2, self.max_turns - 5) if self.max_turns >= 7 else max(2, self.max_turns - 1)
        turn_20 = min(20, max(early_turn + 1, int(self.max_turns * 0.20)))
        followup_25_turn = max(early_turn + 1, int(self.max_turns * 0.25))
        turn_40_gate = min(40, max(2, int(self.max_turns * 0.40)))
        followup_50_turn = max(followup_25_turn + 1, int(self.max_turns * 0.50))
        turn_65 = min(65, int(self.max_turns * 0.65))
        turn_80 = min(80, int(self.max_turns * 0.80))

        elapsed_ratio = (
            (initial_budget - left) / initial_budget
            if initial_budget is not None and initial_budget > 0 and left is not None
            else 0.0
        )
        time_wrap = (
            left is not None
            and left <= self.finish_margin + 60
            and (initial_budget is None or initial_budget > self.finish_margin + 120)
        )
        wrapping_now = self.turn_counter >= wrap_turn or time_wrap

        need_disk_probe = (
            (not self._wrapup_pacing_sent and wrapping_now and (self.expects_output or bool(self.expected_deliverables)))
            or (
                not self.has_deliverable_write
                and not wrapping_now
                and (
                    (self.max_turns >= 25 and not self._pacing_20_sent and (self.turn_counter >= turn_20 or elapsed_ratio >= 0.20))
                    or (self.max_turns >= 15 and not self._phase_gate_40_sent and (self.turn_counter >= turn_40_gate or elapsed_ratio >= 0.40))
                    or (self.max_turns >= 25 and not self._pacing_65_sent and (self.turn_counter >= turn_65 or elapsed_ratio >= 0.65))
                    or (self.max_turns >= 25 and not self._pacing_80_sent and (self.turn_counter >= turn_80 or elapsed_ratio >= 0.80))
                )
            )
        )
        disk_status: dict[str, Any] | None = None
        if need_disk_probe:
            disk_status = await self._check_deliverables_on_disk()

        if not self.has_deliverable_write:
            action_note = (
                "no bash execution or deliverable write has occurred yet"
                if not self.has_bash_exec
                else "no deliverable has been written or verified yet"
            )
            if not self._early_pacing_sent and (self.turn_counter >= early_turn or elapsed_ratio >= 0.12):
                self._early_pacing_sent = True
                self._append_user_steering(
                    f"[PACING] Early-write check (turn {self.turn_counter}/{self.max_turns}): {action_note}. "
                    "Inspect structured workspace files via bash if needed, then write and verify a clean feasible "
                    "G=1 candidate deliverable NOW (early-write checkpoint) before optimizing O'!"
                )
            elif (
                self.max_turns >= 25
                and self._early_pacing_sent
                and not self._pacing_20_sent
                and not self._wrapup_pacing_sent
                and not wrapping_now
                and (self.turn_counter >= turn_20 or elapsed_ratio >= 0.20)
            ):
                self._pacing_20_sent = True
                if disk_status is None or not disk_status.get("all_satisfied"):
                    missing = self._format_missing_deliverables(disk_status) if disk_status else "output/ deliverables"
                    self._append_user_steering(
                        f"[EARLY-CHECK] Turn {self.turn_counter}/{self.max_turns} (20% budget): "
                        f"deliverable(s) not yet on disk ({missing}). Start synthesizing a v0 candidate deliverable now."
                    )
            elif (
                self._early_pacing_sent
                and not self._pacing_25_sent
                and not self._wrapup_pacing_sent
                and not wrapping_now
                and (self.turn_counter >= followup_25_turn or elapsed_ratio >= 0.25)
            ):
                self._pacing_25_sent = True
                self._append_user_steering(
                    f"[PACING] 25% budget check (turn {self.turn_counter}/{self.max_turns}): {action_note}. "
                    "Write and verify a working G=1 candidate deliverable immediately so your score floor is protected."
                )
            elif (
                self.max_turns >= 15
                and not self._phase_gate_40_sent
                and not self._wrapup_pacing_sent
                and not wrapping_now
                and (self.turn_counter >= turn_40_gate or elapsed_ratio >= 0.40)
            ):
                self._phase_gate_40_sent = True
                if disk_status is None or not disk_status.get("all_satisfied"):
                    missing = self._format_missing_deliverables(disk_status) if disk_status else "expected deliverables"
                    self._append_user_steering(
                        f"[PHASE-GATE] HARD GATE at turn {self.turn_counter}/{self.max_turns}: "
                        f"expected deliverable(s) still missing/unmodified on disk ({missing}). "
                        "STOP further file exploration NOW and write a working v0 deliverable to disk IMMEDIATELY!"
                    )
            elif (
                self._pacing_25_sent
                and not self._pacing_50_sent
                and not self._wrapup_pacing_sent
                and not wrapping_now
                and (self.turn_counter >= followup_50_turn or elapsed_ratio >= 0.50)
            ):
                self._pacing_50_sent = True
                self._append_user_steering(
                    f"[PACING] 50% budget check (turn {self.turn_counter}/{self.max_turns}): {action_note}. "
                    "Stop exploring and write/verify a feasible G=1 deliverable immediately!"
                )
            elif (
                self.max_turns >= 25
                and not self._pacing_65_sent
                and not self._wrapup_pacing_sent
                and not wrapping_now
                and (self.turn_counter >= turn_65 or elapsed_ratio >= 0.65)
            ):
                self._pacing_65_sent = True
                if disk_status is None or not disk_status.get("all_satisfied"):
                    missing = self._format_missing_deliverables(disk_status) if disk_status else "expected deliverables"
                    self._append_user_steering(
                        f"[PHASE-GATE] 65% budget escalation (turn {self.turn_counter}/{self.max_turns}): "
                        f"deliverable(s) STILL missing on disk ({missing}). Write a working deliverable immediately!"
                    )
            elif (
                self.max_turns >= 25
                and not self._pacing_80_sent
                and not self._wrapup_pacing_sent
                and not wrapping_now
                and (self.turn_counter >= turn_80 or elapsed_ratio >= 0.80)
            ):
                self._pacing_80_sent = True
                if disk_status is None or not disk_status.get("all_satisfied"):
                    missing = self._format_missing_deliverables(disk_status) if disk_status else "expected deliverables"
                    self._append_user_steering(
                        f"[PHASE-GATE] 80% budget CRITICAL escalation (turn {self.turn_counter}/{self.max_turns}): "
                        f"deliverable(s) STILL missing on disk ({missing}). Abandon secondary checks and produce the file(s) NOW!"
                    )

        if not self._wrapup_pacing_sent and wrapping_now:
            self._wrapup_pacing_sent = True
            if (self.expects_output or self.expected_deliverables) and disk_status is not None and not disk_status.get("all_satisfied", False):
                missing = self._format_missing_deliverables(disk_status)
                self._append_user_steering(
                    f"[CRITICAL-DELIVERABLE-MISSING] Turn {self.turn_counter}/{self.max_turns}: "
                    f"expected deliverable(s) are STILL missing, empty, or unmodified starter stubs on disk ({missing}). "
                    "Do NOT stop with empty tools! Immediately create and verify the required deliverable(s) in the remaining turns."
                )
            else:
                self._append_user_steering(
                    "[WRAP-UP] Finalize and verify your deliverable on disk and finish cleanly."
                )

        py_targets = self._expected_py_deliverables()
        if py_targets and not self._has_nonstub_runnable_py() and self.max_turns >= 20:
            gate_turns = (15, 30, 55, 65, 75, 85)
            for gate_turn in reversed(gate_turns):
                if self.turn_counter >= gate_turn and gate_turn not in self._runnable_gate_turns_sent:
                    for t_mark in gate_turns:
                        if t_mark <= gate_turn:
                            self._runnable_gate_turns_sent.add(t_mark)
                    targets_str = ", ".join(py_targets[:3])
                    stop_visual = (
                        " STOP visual/image exploration NOW and write + run `output/solution.py` "
                        "NOW to lock a runnable baseline before turn 80."
                        if gate_turn >= 65
                        else ""
                    )
                    self._append_user_steering(
                        f"[RUNNABLE-BASELINE-GATE] Turn {self.turn_counter}/{self.max_turns}: "
                        f"NO modified `{targets_str}` has passed an exit-0 execution via `bash` yet "
                        "(rollback snapshot is still empty). STOP experimental edits and IMMEDIATELY "
                        f"write + run via `bash` a minimal valid exit-0 baseline script for `{targets_str}` "
                        f"so a rollback-safe runnable snapshot is locked in.{stop_visual}"
                    )
                    break

        if self.max_turns >= 40 and not self._verify_checkpoint_called:
            if self.turn_counter >= 75 and not self._auto_domain_verify_t75_ran:
                self._auto_domain_verify_t75_ran = True
                self._early_verify_gate_turns_sent.update({65, 70, 75})
                if disk_status is None and (self.expects_output or self.expected_deliverables):
                    disk_status = await self._check_deliverables_on_disk()
                domain_paths = [
                    vf["path"]
                    for vf in ((disk_status or {}).get("valid_files") or [])
                    if isinstance(vf, dict) and vf.get("path")
                ]
                result = await self._run_domain_verifier(deliverable_paths=domain_paths or None)
                if result.get("matched") and not result.get("passed"):
                    signature = self._domain_error_signature(result)
                    self._domain_verifier_signatures.add(signature)
                    errors = [str(item) for item in (result.get("blocking_errors") or ["domain verification failed"])]
                    repair_dirs = [str(item) for item in (result.get("repair_directives") or []) if str(item).strip()]
                    msg = (
                        f"[EARLY-VERIFY-GATE] [DOMAIN-VERIFIER] Auto-verification at turn {self.turn_counter}/{self.max_turns} "
                        "(no `verify_and_checkpoint()` call yet) FAILED:\n"
                        + "\n".join(f"- {item}" for item in errors[:10])
                    )
                    if repair_dirs:
                        msg += "\nRepair directives:\n" + "\n".join(f"- {d}" for d in repair_dirs[:6])
                    msg += "\nFix these blocking errors immediately and call `verify_and_checkpoint()` on your on-disk deliverable(s)."
                    self._append_user_steering(msg)
                elif result.get("matched") and result.get("passed"):
                    self._append_user_steering(
                        f"[EARLY-VERIFY-GATE] [DOMAIN-VERIFIER] Auto-verification at turn {self.turn_counter}/{self.max_turns} PASSED, "
                        "but `verify_and_checkpoint()` has NOT been called yet. Call `verify_and_checkpoint()` NOW to lock your G=1 checkpoint."
                    )
                else:
                    self._append_user_steering(
                        f"[EARLY-VERIFY-GATE] Turn {self.turn_counter}/{self.max_turns}: "
                        "auto domain verification ran (`matched=False`) and `verify_and_checkpoint()` has STILL NOT been called "
                        "on an actual on-disk deliverable. Generate the deliverable(s) and call `verify_and_checkpoint()` IMMEDIATELY."
                    )
            elif self.turn_counter >= 70 and 70 not in self._early_verify_gate_turns_sent:
                self._early_verify_gate_turns_sent.add(65)
                self._early_verify_gate_turns_sent.add(70)
                self._append_user_steering(
                    f"[EARLY-VERIFY-GATE] ESCALATED MANDATORY GATE at turn {self.turn_counter}/{self.max_turns}: "
                    "`verify_and_checkpoint()` has STILL NOT been called on an actual on-disk deliverable! "
                    "Generate the complete deliverable(s) and call `verify_and_checkpoint()` IMMEDIATELY before turn 75 "
                    "so 25+ turns remain for verifier error remediation and optimization."
                )
            elif self.turn_counter >= 65 and 65 not in self._early_verify_gate_turns_sent:
                self._early_verify_gate_turns_sent.add(65)
                self._append_user_steering(
                    f"[EARLY-VERIFY-GATE] Turn {self.turn_counter}/{self.max_turns}: "
                    "`verify_and_checkpoint()` has not yet been called on an actual on-disk deliverable. "
                    "Generate the complete deliverable(s) and call `verify_and_checkpoint()` before turn 75 "
                    "so 25+ turns remain for remediation and optimization."
                )

        if (
            py_targets
            and not self._late_turn_edit_guard_sent
            and self.turn_counter >= max(2, self.max_turns - 3)
        ):
            self._late_turn_edit_guard_sent = True
            targets_str = ", ".join(py_targets[:3])
            self._append_user_steering(
                f"[LATE-TURN-EDIT-GUARD] Turn {self.turn_counter}/{self.max_turns}: "
                f"NEVER leave an unverified `edit_file`/`write_file` on `{targets_str}` — "
                f"always run `python3 {py_targets[0]}` via `bash` immediately after editing to verify exit 0. "
                "Any failing or unverified late edit will roll back to `_last_runnable_py`."
            )

        if (
            self.turn_counter >= 15
            and not self._design_basis_pin_audit_sent
            and self._is_design_basis_task()
        ):
            self._design_basis_pin_audit_sent = True
            audit = self._design_basis_pin_audit()
            if audit["missing"]:
                self._append_user_steering(
                    f"[DESIGN-BASIS-PIN-AUDIT] Turn {self.turn_counter}/{self.max_turns}: "
                    f"Missing `pin_invariant` entries for {', '.join(audit['missing'])} before `submission.zip` packaging. "
                    "Call `pin_invariant` to lock governing standard, load factors, and scenario matrix now so DesignBasis "
                    "parameters remain invariant across scenarios and compaction."
                )

    def _is_design_basis_task(self) -> bool:
        """True for multi-scenario, submission.zip, or structural engineering tasks."""
        inst = (self.session.instruction or "").lower()
        if ".zip" in inst or "submission.zip" in inst:
            return True
        if any(
            kw in inst
            for kw in (
                "designbasis",
                "design basis",
                "multi-scenario",
                "scenario",
                "diaphragm",
                "roof deck",
            )
        ):
            return True
        for exp in self.expected_deliverables:
            cands = list(getattr(exp, "candidates", []) or [])
            if any(str(c).lower().endswith(".zip") for c in cands):
                return True
        return False

    def _design_basis_pin_audit(self) -> dict[str, Any]:
        """Audit CrystalWaterfall pins for governing standard, load factors, and scenario matrix."""
        pins = self.waterfall.list_pins()
        has_standard = False
        has_load_factors = False
        has_scenarios = False
        for p in pins:
            if p.key == "api_quickref":
                continue
            blob = f"{p.key} {p.value} {p.source_clause}".lower()
            if p.source_clause.strip() or any(
                kw in blob
                for kw in (
                    "standard", "code", "governing", "asce", "aisc", "aci", "aisi",
                    "ibc", "nec", "nfpa", "awc", "sdpws", "ashrae", "bsria",
                )
            ):
                has_standard = True
            if any(
                kw in blob
                for kw in (
                    "load_factor", "factor", "combo", "lrfd", "asd",
                    "omega", "phi", "sds", "wind", "gamma", "load_case",
                )
            ):
                has_load_factors = True
            if any(
                kw in blob
                for kw in ("scenario", "matrix", "scenarios", "w02", "s02", "cases", "zone")
            ):
                has_scenarios = True
        missing: list[str] = []
        if not has_standard:
            missing.append("governing_standard")
        if not has_load_factors:
            missing.append("load_factors")
        if not has_scenarios:
            missing.append("scenario_matrix")
        return {
            "complete": len(missing) == 0,
            "has_standard": has_standard,
            "has_load_factors": has_load_factors,
            "has_scenarios": has_scenarios,
            "missing": missing,
        }

    def _maybe_inject_image_guard(self) -> None:
        """Pause consecutive view_image loops and steer toward bash inspection + G=1 write."""
        if (
            self.max_consecutive_image_turns > 0
            and self.consecutive_image_turns >= self.max_consecutive_image_turns
        ):
            self._append_user_steering(
                f"[IMAGE-GUARD] You called view_image for {self.consecutive_image_turns} consecutive turns "
                "without a non-image action. Pause image inspection now: inspect structured/machine-readable "
                "workspace files (JSON, CSV, YAML, Python, DXF, IFC, PDF text, stubs/checkers) via bash, and "
                "write/test a G=1 candidate deliverable immediately."
            )
        py_targets = self._expected_py_deliverables()
        if (
            py_targets
            and not self._has_nonstub_runnable_py()
            and (
                self.consecutive_any_image_turns >= 6
                or (self.total_image_turns >= 12 and self.turn_counter >= 50)
            )
            and (self.turn_counter - self._last_image_budget_cap_turn) >= 4
        ):
            self._last_image_budget_cap_turn = self.turn_counter
            targets_str = ", ".join(py_targets[:3])
            self._append_user_steering(
                f"[IMAGE-BUDGET-CAP] Turn {self.turn_counter}/{self.max_turns}: "
                f"You have spent {self.total_image_turns} image turn(s) "
                f"({self.consecutive_any_image_turns} consecutive turns calling `view_image`, "
                "including mixed `[view_image, bash]` cropping loops) with NO runnable baseline yet. "
                f"STOP image cropping/viewing NOW and immediately synthesize + smoke-run `{targets_str}` via `bash`!"
            )

    def _flush_pending_images(self) -> None:
        """Append all queued visual attachments as ONE role='user' message after tool results."""
        if not self._pending_images:
            return
        content_blocks: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": f"Visual attachment(s) from turn {self.turn_counter} ({len(self._pending_images)} image(s)):",
            }
        ]
        for att in self._pending_images:
            content_blocks.append({
                "type": "text",
                "text": (
                    f"Image: {att['label']} "
                    f"({att['sent_size'][0]}x{att['sent_size'][1]}, orig {att['orig_size'][0]}x{att['orig_size'][1]})"
                ),
            })
            img_url_obj: dict[str, Any] = {"url": att["data_url"]}
            if att.get("detail") in ("low", "high", "auto"):
                img_url_obj["detail"] = att["detail"]
            content_blocks.append({
                "type": "image_url",
                "image_url": img_url_obj,
            })
        self.messages.append({"role": "user", "content": content_blocks})
        self._pending_images.clear()
        evict_old_images(self.messages, max_active_images=self.max_active_images)

    def _emit_turn_telemetry(self, reply: Reply, tool_names: list[str]) -> None:
        """Emit concise unbuffered per-turn telemetry to stderr."""
        elapsed = max(0.0, time.monotonic() - self.start_time)
        in_tok = (reply.usage.prompt_tokens or 0) if reply.usage is not None else self.prompt_tokens
        out_tok = (reply.usage.completion_tokens or 0) if reply.usage is not None else 0
        imgs = count_active_images(self.messages)
        tools_str = ",".join(tool_names)
        print(
            f"[wm-ple] turn={self.turn_counter}/{self.max_turns} "
            f"elapsed={int(elapsed)}s in={in_tok} out={out_tok} imgs={imgs} tools=[{tools_str}]",
            file=sys.stderr,
            flush=True,
        )

    async def run(self) -> str:
        try:
            self.start_time = time.monotonic()
            mcp = await self.connect_mcp()
            left = self.session.time_left()
            initial_budget = left
            self.finish_margin = FINISH_MARGIN_SEC if left is None else min(FINISH_MARGIN_SEC, max(left, 0) / 4)

            dag = self.planner.build_plan({"task_id": self.task_id, "prompt": self.session.instruction})
            plan_text = self.planner.render_plan_prompt(dag)
            self.waterfall.add_span("plan", plan_text, turn=0)

            manifest_text = await self._collect_turn0_manifest()
            user_prompt = self.session.instruction
            norm_wd = posixpath.normpath(self.session.workdir or "/")
            nested_roots = [
                r
                for r in self.project_roots
                if r != norm_wd and r.startswith(norm_wd.rstrip("/") + "/")
            ]
            if nested_roots:
                anchor_root = self.project_roots[0]
                user_prompt = (
                    f"{user_prompt}\n\n"
                    f"[PATH-ANCHOR] `bash` starts in `{self.session.workdir}`, while task deliverables "
                    f"are anchored to `{anchor_root}` (e.g., `{anchor_root}/output/...`). "
                    f"Always `cd {anchor_root}` or use absolute paths under `{anchor_root}` when reading "
                    f"inputs or writing deliverables; do NOT write deliverables under `{norm_wd}/output/...`."
                )
            if manifest_text:
                user_prompt = (
                    f"{user_prompt}\n\n"
                    f"## AUTO-WORKSPACE MANIFEST (Turn 0)\n{manifest_text}"
                )
            api_reminders = format_turn0_api_reminders(
                self.session.instruction,
                self.expected_deliverables,
                installed_packages=self.turn0_installed_packages or None,
                missing_packages=self.turn0_missing_packages or None,
                extensions=self.turn0_extensions or None,
                manifest_text=manifest_text,
            )
            if api_reminders:
                user_prompt = f"{user_prompt}\n\n{api_reminders}"
                self.waterfall.pin("api_quickref", api_reminders, pinned_at="turn:0")

            matched_domains = match_domain_verifiers(
                instruction=self.session.instruction,
                deliverable_paths=self.expected_deliverables,
                max_matches=2,
            )
            if matched_domains:
                domain_guard = format_domain_guard_brief(matched_domains)
                user_prompt = f"{user_prompt}\n\n{domain_guard}"
                self.waterfall.add_span("domain_guard", domain_guard, turn=0)

            self.messages = [
                {
                    "role": "system",
                    "content": SYSTEM.format(
                        workdir=self.session.workdir,
                        mcp=mcp,
                        minutes=int(left / 60) if left else "unlimited",
                        max_turns=self.max_turns,
                        plan=plan_text,
                    ),
                },
                {"role": "user", "content": user_prompt},
            ]

            nudges, head = 0, ""
            while True:
                self.turn_counter += 1
                left = self.session.time_left()
                if left is not None and left < self.finish_margin:
                    return await self.finish("Time is almost up.")
                if self.turn_counter > self.max_turns:
                    return await self.finish(f"Reached MAX_TURNS ({self.max_turns}).")

                await self._maybe_inject_pacing(left=left, initial_budget=initial_budget)
                self._maybe_inject_image_guard()
                await self._maybe_compact_proactively()

                try:
                    reply = await self.complete(head=head)
                except OutOfTime:
                    return await self.finish("Time is almost up, and the model is not answering.")
                except CutOff:
                    return await self.finish("Time is almost up.")

                arguments = [parse_arguments(call) for call in reply.calls.values()]
                if reply.text or reply.calls:
                    self.messages.append(reply.message())
                text = visible(head + reply.text)
                if text:
                    self.session.final_message = text
                if not reply.calls:
                    self._emit_turn_telemetry(reply, [])
                    await self._maybe_compact_proactively(reply=reply)
                    if visible(reply.text) and reply.finish == "length":
                        nudges, head = 0, head + reply.text
                        self._append_user_steering(
                            f"Your reply was cut off at the {self.max_output}-token output limit. "
                            "Continue where it stopped, and put long content in files with write_file."
                        )
                        continue
                    if visible(reply.text) or nudges >= 2:
                        can_retry = (
                            self.turn_counter < self.max_turns
                            and (left is None or left > self.finish_margin + 30)
                        )
                        if can_retry:
                            if self.expects_output or self.expected_deliverables:
                                disk_status = await self._check_deliverables_on_disk()
                                if (
                                    not disk_status.get("all_satisfied", False)
                                    and self._missing_deliverable_retries < 4
                                ):
                                    self._missing_deliverable_retries += 1
                                    missing_desc = self._format_missing_deliverables(disk_status)
                                    nudges = 0
                                    self._append_user_steering(
                                        f"[DELIVERABLE-MISSING] Finish rejected (attempt {self._missing_deliverable_retries}/4): "
                                        f"expected deliverable(s) are missing, empty, or unmodified starter stubs on disk ({missing_desc}). "
                                        "Do NOT claim completion without actually creating the deliverable file(s) on disk via write_file or bash!"
                                    )
                                    continue

                            if self._dirty_py_deliverables and self._self_check_nudges < 3:
                                py_failures = await self._smoke_check_dirty_py(rollback_on_fail=False)
                                if py_failures:
                                    self._self_check_nudges += 1
                                    nudges = 0
                                    self._append_user_steering(
                                        "[OUTPUT-SELF-CHECK] Python deliverable smoke-run failed:\n"
                                        + "\n".join(f"- {pf}" for pf in py_failures[:4])
                                        + "\nFix the error(s) and re-run via bash before finalizing."
                                    )
                                    continue

                            if self.expects_output or self.expected_deliverables:
                                valid_files = disk_status.get("valid_files") or []
                                target_paths = [
                                    vf["path"] for vf in valid_files if isinstance(vf, dict) and vf.get("path")
                                ]
                                current_hashes = {
                                    vf["path"]: str(vf.get("sha256") or "")
                                    for vf in valid_files
                                    if isinstance(vf, dict) and vf.get("path")
                                }
                                if (
                                    target_paths
                                    and current_hashes != self._last_self_checked_hashes
                                    and self._self_check_nudges < 3
                                ):
                                    self._last_self_checked_hashes = current_hashes
                                    sc = await self._run_deliverable_self_check(target_paths)
                                    issues = sc.get("critical_issues") or []
                                    if issues:
                                        self._self_check_nudges += 1
                                        nudges = 0
                                        self._append_user_steering(
                                            "[OUTPUT-SELF-CHECK] Critical issue(s) found in deliverable(s) on disk:\n"
                                            + "\n".join(f"- {iss}" for iss in issues[:10])
                                            + "\nFix these issues and re-verify before finalizing."
                                        )
                                        continue

                            domain_paths: list[str] = []
                            if self.expects_output or self.expected_deliverables:
                                domain_paths = [
                                    vf["path"]
                                    for vf in (disk_status.get("valid_files") or [])
                                    if isinstance(vf, dict) and vf.get("path")
                                ]
                            if await self._maybe_steer_domain_verifier(domain_paths or None):
                                nudges = 0
                                continue

                            is_prose_only = not self.expects_output and not self.expected_deliverables
                            is_rubric_passed = (
                                self._last_domain_result.get("grading") == "rubric"
                                and self._last_domain_result.get("passed", False)
                                and not self._last_cgr_counterexample
                                and (
                                    is_prose_only
                                    or (disk_status is not None and disk_status.get("all_satisfied", False))
                                )
                            )
                            rubric_ready = is_rubric_passed or (
                                is_prose_only
                                and len(text.strip()) >= 120
                                and (
                                    not self._last_domain_result.get("matched")
                                    or self._last_domain_result.get("passed", False)
                                    or not self._last_domain_result.get("blocking_errors")
                                )
                            )
                            if (
                                is_prose_only
                                and self._last_domain_result.get("grading") == "rubric"
                                and len(text.strip()) < 80
                                and nudges < 1
                            ):
                                nudges += 1
                                self._append_user_steering(
                                    "[RUBRIC-COMPLETENESS] Your final engineering summary is too brief. "
                                    "Provide a structured deliverable including governing code/standard citations, "
                                    "explicit calculation basis/assumptions, unit-tagged engineering quantities, "
                                    "and verified conclusions consistent with any workspace files."
                                )
                                continue

                            no_empty_start = max(1, self.max_turns - self._no_empty_tool_window)
                            if (
                                self._no_empty_tool_window > 0
                                and self.turn_counter >= no_empty_start
                                and not self._verified_g1_achieved
                                and not rubric_ready
                                and self._no_empty_tool_retries < 4
                                and (self._last_cgr_counterexample is not None or self.max_turns >= 40)
                            ):
                                self._no_empty_tool_retries += 1
                                nudges = 0
                                cgr_hint = (
                                    f"\n{self._last_cgr_counterexample}"
                                    if self._last_cgr_counterexample
                                    else "\nRun a deterministic bash self-check or call verify_and_checkpoint() to localize remaining G=0 failures."
                                )
                                self._append_user_steering(
                                    f"[NO-EMPTY-TOOL-GUARD] Turn {self.turn_counter}/{self.max_turns}: "
                                    f"empty-tool prose turn rejected while G=0 (retry {self._no_empty_tool_retries}/4)."
                                    f"{cgr_hint}"
                                )
                                continue

                        if self._dirty_py_deliverables:
                            await self._smoke_check_dirty_py(rollback_on_fail=True)
                        raw_final = text or self.session.final_message
                        if not (raw_final or "").strip():
                            raw_final = self._build_fallback_final_message("")
                            self.session.final_message = raw_final
                        await self._emit_receipt()
                        return raw_final
                    nudges += 1
                    self._append_user_steering(
                        "Continue the task; when done, answer with your summary of the deliverables."
                    )
                    continue

                nudges, head = 0, ""
                self._midrun_deliverable_paths_touched.clear()
                tool_names: list[str] = []
                for call, args in zip(reply.calls.values(), arguments):
                    tool_names.append(call["name"])
                    result = await self.run_tool(call["name"], args) if isinstance(args, dict) else args
                    if reply.finish == "length" and isinstance(args, str):
                        result += f" Your reply hit the {self.max_output}-token output limit; write large files in parts."
                    self.messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})

                left = self.session.time_left()
                if left is not None:
                    self.messages[-1]["content"] += f"\n[{int(left // 60)} minutes left]"
                self._flush_pending_images()
                await self._maybe_run_midrun_self_check(tool_names)
                if tool_names and all(tname == "view_image" for tname in tool_names):
                    self.consecutive_image_turns += 1
                elif tool_names:
                    self.consecutive_image_turns = 0
                if tool_names and "view_image" in tool_names:
                    self.total_image_turns += 1
                    self.consecutive_any_image_turns += 1
                elif tool_names:
                    self.consecutive_any_image_turns = 0
                if self.turn_counter >= self.max_turns and self._dirty_py_deliverables:
                    await self._smoke_check_dirty_py(rollback_on_fail=True)
                self._emit_turn_telemetry(reply, tool_names)
                await self._maybe_compact_proactively()
        finally:
            if self._temp_dir is not None:
                self._temp_dir.cleanup()

    async def _emit_receipt(self) -> None:
        """Build and persist canonical Merkle SHA-256 receipt inside serve scratch dir."""
        receipt = build_receipt(
            task_id=self.task_id,
            task_spec={"task_id": self.task_id, "workdir": self.session.workdir},
            pins=[p.to_dict() for p in self.waterfall.list_pins()],
            code_runs=self.code_runs,
            verifier_result=self.last_verification or {"passed": True, "overall_verdict": "SURVIVED"},
            cost_summary={
                "model": self.model,
                **self.usage_totals,
                "g1_snapshot_files": sorted(self.g1_container_snapshot.keys()),
            },
            deliverable=self.last_deliverable or {"summary": self.session.final_message[:1000]},
            model_set=[self.model] if self.model else [],
        )
        write_receipt(receipt, self.state_dir / "receipt.json")
        await self.session.log(f"receipt_sha256={receipt.receipt_sha256}")

    def _build_fallback_final_message(self, existing_text: str = "") -> str:
        """Synthesize a structured non-empty engineering summary when model exit text is empty."""
        base = (existing_text or "").strip()
        if len(base) >= 40:
            return base
        lines: list[str] = ["## Engineering Deliverable Summary"]
        if base:
            lines.append(base)
        deliv_summary = str((self.last_deliverable or {}).get("summary") or "").strip()
        if deliv_summary:
            lines.append(f"\n### Basis & Scope\n{deliv_summary}")
        quantities = (self.last_deliverable or {}).get("quantities")
        if isinstance(quantities, dict) and quantities:
            lines.append("\n### Verified Quantities")
            for qk, qv in list(quantities.items())[:25]:
                if isinstance(qv, dict):
                    val = qv.get("value")
                    unit = str(qv.get("unit") or "").strip()
                    lines.append(f"- `{qk}`: {val}{f' {unit}' if unit else ''}")
                else:
                    lines.append(f"- `{qk}`: {qv}")
        pins = [p for p in self.waterfall.list_pins() if p.key != "api_quickref"]
        if pins:
            lines.append("\n### Governing Standards & Pinned Parameters")
            for p in pins[:20]:
                clause = f" ({p.source_clause})" if p.source_clause else ""
                unit = f" {p.unit}" if p.unit else ""
                lines.append(f"- `{p.key}` = {p.value}{unit}{clause}")
        files = sorted(self.g1_container_snapshot.keys()) or sorted(self._last_runnable_py.keys())
        if files:
            lines.append("\n### Deliverable Artifacts")
            lines.extend(f"- `{f}`" for f in files[:15])
        if self.last_verification:
            sb = self.last_verification.get("score_breakdown") or {}
            if isinstance(sb, dict) and sb:
                lines.append(
                    f"\n### Verification Status\n"
                    f"G={sb.get('G')}, p={sb.get('p')}, O'={sb.get('O_prime')}, s={sb.get('s')}"
                )
        if len(lines) == 1:
            lines.append(
                f"Execution concluded for workdir `{self.session.workdir}` after {self.turn_counter} turn(s)."
            )
        return "\n".join(lines).strip()

    async def finish(self, why: str) -> str:
        # Ensure container has verified G=1 snapshot if an interrupted step broke G=1,
        # but never clobber post-checkpoint deliverable edits with a stale snapshot.
        if (
            self.g1_container_snapshot
            and not self._g1_snapshot_stale
            and self.last_verification.get("score_breakdown", {}).get("G") == 0
        ):
            await self._restore_container_g1()
        # Roll back any dirty `.py` deliverable whose final edit fails smoke-run when a runnable snapshot exists
        if self._dirty_py_deliverables:
            await self._smoke_check_dirty_py(rollback_on_fail=True)
        await self._maybe_compact_proactively()
        self._append_user_steering(
            f"{why} Stop working now and answer with your final summary: "
            "what you delivered, where, and a structured engineering summary with governing code citations, "
            "calculation basis/assumptions, unit-tagged key results, and exact parity with any deliverable files."
        )
        left = self.session.time_left()
        reserve = 0 if left is None else left - max(5, taskbridge.time_share(left, 30))
        try:
            text = visible((await self.complete(tool_choice="none", reserve=reserve, head="")).text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.session.log(f"finish summary call failed ({type(exc).__name__}: {str(exc)[:200]})")
            text = ""
        final_out = (text or self.session.final_message or "").strip()
        if not final_out:
            final_out = self._build_fallback_final_message("")
        self.session.final_message = final_out
        await self._emit_receipt()
        return final_out

    async def connect_mcp(self) -> str:
        for spec in self.session.mcp_servers:
            server = MCPServer(self.session, spec)
            try:
                await server.start()
            except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
                await self.session.log(f"MCP server {server.name} unavailable: {exc}")
                continue
            for t in server.tools:
                name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
                self.mcp[unique_name(name, self.mcp)] = (server, t)
            await self.session.log(f"MCP server {server.name}: {len(server.tools)} tools")
        if not self.mcp:
            return ""
        functions = [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": (t.get("description") or t["name"])[:1024],
                    "parameters": (
                        {k: v for k, v in (t.get("inputSchema") or {}).items() if k != "$schema"}
                        or {"type": "object", "properties": {}}
                    ),
                },
            }
            for name, (_, t) in self.mcp.items()
        ]
        if len(json.dumps(functions)) <= DIRECT_MCP_CHARS and len(self.tools) + len(functions) <= MAX_TOOLS:
            self.tools += functions
            return MCP_DIRECT
        self.tools += MCP_TOOLS
        servers: dict[str, list[str]] = {}
        for name, (server, _) in self.mcp.items():
            servers.setdefault(server.name, []).append(name)
        return MCP_CATALOG.format(
            catalog="\n".join(f"{s}: {', '.join(names)}" for s, names in servers.items())
        )

    def find_mcp(self, query: str) -> str:
        words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

        def score(item: Any) -> int:
            name, (_, t) = item
            text = f"{name} {t.get('description') or ''}".lower()
            return (query == name) * 100 + sum(w in name.lower() for w in words) * 3 + sum(w in text for w in words)

        best = [item for item in sorted(self.mcp.items(), key=score, reverse=True)[:8] if score(item) > 0]
        if not best:
            return f"no tool matches {query!r}; the names are listed in the system prompt"
        found = [
            f"{name}: {(t.get('description') or '')[:400]}\nparameters: {json.dumps(t.get('inputSchema') or {})}"
            for name, (_, t) in best
        ]
        limit = self._tool_result_limit()
        while len(found) > 1 and len("\n\n".join(found)) > limit:
            found.pop()
        return "\n\n".join(found)

    def _retry_waits(self) -> list[float]:
        """Return bounded exponential backoff delays for MAX_API_RETRIES attempts."""
        waits: list[float] = []
        for idx in range(self.max_api_retries):
            if idx < len(RETRY_BASE_DELAYS):
                waits.append(RETRY_BASE_DELAYS[idx])
            else:
                waits.append(min(60.0, RETRY_BASE_DELAYS[-1] * (2 ** (idx - len(RETRY_BASE_DELAYS) + 1))))
        return waits

    def _rate_limit_retry_waits(self) -> list[float]:
        """Return jittered (±20%) backoff delays spanning >60s Vertex 429 quota windows."""
        if self.max_api_retries <= 0:
            return []
        count = max(self.max_api_retries, len(RATE_LIMIT_RETRY_DELAYS))
        waits: list[float] = []
        for idx in range(count):
            base = RATE_LIMIT_RETRY_DELAYS[idx] if idx < len(RATE_LIMIT_RETRY_DELAYS) else RATE_LIMIT_RETRY_DELAYS[-1]
            jittered = round(base * random.uniform(0.8, 1.2), 3)
            waits.append(jittered)
        return waits

    @staticmethod
    def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
        seen: set[int] = set()
        chain: list[BaseException] = []
        cur: BaseException | None = exc
        while cur is not None and id(cur) not in seen and len(chain) < 8:
            seen.add(id(cur))
            chain.append(cur)
            cur = cur.__cause__ or cur.__context__
        return chain

    @classmethod
    def _extract_status_code(cls, exc: BaseException) -> int | None:
        for node in cls._iter_exception_chain(exc):
            raw = getattr(node, "status_code", getattr(node, "status", None))
            if raw is None:
                resp = getattr(node, "response", None)
                if resp is not None:
                    raw = getattr(resp, "status_code", getattr(resp, "status", None))
            if isinstance(raw, int):
                return raw
            if isinstance(raw, str) and raw.isdigit():
                return int(raw)
        return None

    @classmethod
    def _is_retryable_exception(cls, exc: BaseException) -> bool:
        """True for transient 5xx, 429, MidStreamFallbackError, connection/stream drops, and timeouts."""
        if isinstance(exc, (StreamBadRequest, CutOff, OutOfTime, asyncio.CancelledError)):
            return False
        status = cls._extract_status_code(exc)
        if status is not None and 400 <= status < 500 and status not in RETRYABLE_STATUS_CODES and not cls._is_rate_limit_error(exc):
            return False
        if cls._is_rpd_exhaustion_error(exc):
            return False
        if cls._is_rate_limit_error(exc):
            return True
        if status is not None and (status in RETRYABLE_STATUS_CODES or status >= 500):
            return True
        for node in cls._iter_exception_chain(exc):
            if isinstance(node, (StreamCut, ConnectionError, TimeoutError, asyncio.TimeoutError)):
                return True
            if type(node).__name__ in RETRYABLE_EXC_NAMES:
                return True
        if isinstance(exc, _APIError):
            if isinstance(exc, _APIStatusError):
                return exc.status_code in RETRYABLE_STATUS_CODES or exc.status_code >= 500
            return True
        msg = " ".join(f"{getattr(n, 'message', '') or ''} {n}" for n in cls._iter_exception_chain(exc)).lower()
        return any(
            tok in msg
            for tok in (
                "midstreamfallbackerror",
                "cannot connect to host",
                "remoteprotocolerror",
                "remote protocol error",
                "peer closed connection",
                "incomplete chunked read",
                "connection reset",
                "server disconnected",
                "internalservererror",
                "bad gateway",
                "service unavailable",
                "gateway timeout",
                "error code: 500",
                "error code: 502",
                "error code: 503",
                "error code: 504",
            )
        )

    @classmethod
    def _is_rate_limit_error(cls, exc: BaseException) -> bool:
        """True for HTTP 429 / RESOURCE_EXHAUSTED / RateLimitError exceptions."""
        if cls._extract_status_code(exc) == 429:
            return True
        for node in cls._iter_exception_chain(exc):
            if "ratelimit" in type(node).__name__.lower():
                return True
        msg = f"{getattr(exc, 'message', '') or ''} {exc}".lower()
        return bool(
            re.search(r"(?<!\d)429(?!\d)", msg)
            or "resource_exhausted" in msg
            or "ratelimiterror" in msg
        )

    @classmethod
    def _is_rpd_exhaustion_error(cls, exc: BaseException) -> bool:
        """True for HTTP 429 daily RPD exhaustion (must fail-fast with 0 retries)."""
        if not cls._is_rate_limit_error(exc):
            return False
        parts: list[str] = []
        for node in cls._iter_exception_chain(exc):
            for attr in ("message", "body"):
                val = getattr(node, attr, None)
                if val is not None:
                    parts.append(str(val))
            parts.append(str(node))
            resp = getattr(node, "response", None)
            if resp is not None:
                try:
                    txt = getattr(resp, "text", None)
                    if isinstance(txt, str) and txt:
                        parts.append(txt)
                except Exception:
                    pass
        blob = " ".join(parts)
        low = blob.lower()
        if any(marker in low for marker in RPD_EXHAUSTION_MARKERS):
            return True
        for m in _RETRY_DELAY_JSON_RE.finditer(blob):
            try:
                if float(m.group(1)) > RPD_RETRY_DELAY_THRESHOLD_SEC:
                    return True
            except ValueError:
                continue
        retry_after = cls._extract_retry_after(exc)
        if retry_after is not None and retry_after > RPD_RETRY_DELAY_THRESHOLD_SEC:
            return True
        return False

    @staticmethod
    def _extract_retry_after(exc: BaseException) -> float | None:
        """Extract positive Retry-After seconds from exception or attached HTTP response headers."""
        headers_candidates = [
            getattr(exc, "headers", None),
            getattr(getattr(exc, "response", None), "headers", None),
        ]
        raw_val: Any = None
        for headers in headers_candidates:
            if headers is None:
                continue
            if hasattr(headers, "get"):
                raw_val = headers.get("retry-after") or headers.get("Retry-After")
                if raw_val is None and isinstance(headers, dict):
                    for hk, hv in headers.items():
                        if str(hk).lower() == "retry-after":
                            raw_val = hv
                            break
            if raw_val is not None:
                break
        if raw_val is None:
            return None
        text = str(raw_val).strip()
        if not text:
            return None
        try:
            secs = float(text)
            return secs if math.isfinite(secs) and secs > 0 else None
        except ValueError:
            pass
        try:
            dt = email.utils.parsedate_to_datetime(text)
            if dt is not None:
                secs = dt.timestamp() - time.time()
                return secs if math.isfinite(secs) and secs > 0 else None
        except (TypeError, ValueError, OverflowError):
            pass
        return None

    async def complete(
        self,
        tool_choice: str = "auto",
        reserve: float | None = None,
        head: str | None = None,
        *,
        stream: bool = True,
    ) -> Reply:
        if self.client is None:
            raise RuntimeError("No LLM client available (install openai SDK or inject client).")
        reserve = self.finish_margin if reserve is None else reserve
        std_waits = iter(self._retry_waits())
        rl_waits = iter(self._rate_limit_retry_waits())
        while True:
            try:
                reply = (
                    await self.stream(self.messages, tool_choice, reserve, head)
                    if stream
                    else await self.call_once(self.messages, tool_choice, reserve)
                )
                if reply.finish is None or reply.finish == "error":
                    raise StreamCut("the model response ended without a valid finish reason")
                await self.record(reply)
                return reply
            except (CutOff, asyncio.CancelledError):
                raise
            except StreamBadRequest as exc:
                if await self.remedy(str(exc)):
                    continue
                raise
            except _APIStatusError as exc:
                if exc.status_code == 400 and await self.remedy(str(exc)):
                    continue
                if not self._is_retryable_exception(exc):
                    raise
                failure: Exception = exc
            except Exception as exc:
                if self._is_retryable_exception(exc):
                    failure = exc
                else:
                    raise

            is_rl = self._is_rate_limit_error(failure)
            wait = next(rl_waits, None) if is_rl else next(std_waits, None)
            if wait is None:
                raise failure
            if is_rl:
                retry_after = self._extract_retry_after(failure)
                if retry_after is not None and retry_after > wait:
                    wait = retry_after
            left = self.session.time_left()
            if left is not None and left - wait < reserve:
                await self.session.log(f"model call failed ({str(failure)[:300]}); no time left to wait {wait}s")
                raise OutOfTime(str(failure)[:300]) from failure
            await self.session.log(f"model call failed ({str(failure)[:300]}); again in {wait}s")
            sleep_res = self._sleep(wait)
            if inspect.isawaitable(sleep_res):
                await sleep_res

    async def remedy(self, error: str) -> bool:
        if CONTEXT_FULL.search(error):
            sent, measured = self.max_output, self.learn_context(error)
            if measured and self.room() >= MIN_OUTPUT and self.output_limit() < sent:
                return True
            return bool(
                await self.compact(force=True)
                or (not measured and self.output_limit() < sent)
                or self.cut_unread()
            )
        return (
            self.use_responses(error)
            or self.use_max_tokens(error)
            or self.drop_effort(error)
            or self.shrink_output(error)
        )

    def use_responses(self, error: str) -> bool:
        if self.responses or not RESPONSES_ONLY.search(error):
            return False
        self.responses = True
        return True

    def use_max_tokens(self, error: str) -> bool:
        if (
            self.token_limit != "max_completion_tokens"
            or "max_completion_tokens" not in error
            or not UNSUPPORTED.search(error)
        ):
            return False
        self.token_limit = "max_tokens"
        return True

    def drop_effort(self, error: str) -> bool:
        if not self.effort or not re.search(r"reasoning[._]effort", error):
            return False
        self.effort = {}
        return True

    def shrink_output(self, error: str) -> bool:
        if UNSUPPORTED.search(error):
            return False
        limit = re.search(r"(\d+)\s*\(exclusive\)", error)
        stated = re.search(
            r"at most (\d+)|(\d+), which is the maximum|maximum (?:allowed )?(?:number of )?(?:output|completion) tokens (?:is |of )?(\d+)",
            error,
            re.I,
        )
        if limit:
            new = int(limit.group(1)) - 1
        elif stated:
            new = int(next(g for g in stated.groups() if g))
        elif re.search(r"max_?(completion_)?tokens|maxOutputTokens|output tokens", error, re.I):
            new = self.max_output // 2
        else:
            return False
        if new >= self.max_output or new < MIN_OUTPUT:
            return False
        self.output_ceiling = new
        return True

    def learn_context(self, error: str) -> bool:
        window, prompt = WINDOW_RE.search(error), PROMPT_RE.search(error)
        if window:
            self.context_window = int(next(g for g in window.groups() if g))
        if prompt:
            self.prompt_tokens = int(next(g for g in prompt.groups() if g))
        return bool(prompt and self.context_window)

    def room(self) -> int | None:
        return self.context_window - self.prompt_tokens - CONTEXT_MARGIN if self.context_window else None

    def output_limit(self) -> int:
        room = self.room()
        return self.output_ceiling if room is None else max(MIN_OUTPUT, min(self.output_ceiling, room))

    def compact_at(self) -> int:
        if not self.context_window:
            return self.compact_at_tokens
        room = min(self.output_ceiling, self.context_window // 2)
        return max(
            self.context_window // 4,
            min(self.compact_at_tokens, self.context_window - room - CONTEXT_MARGIN),
        )

    def _tool_result_limit(self) -> int:
        """Scale single tool-output cap with `compact_at()` to prevent single-turn context jumps."""
        return min(TOOL_RESULT_CHARS, max(8_000, int(self.compact_at() * 0.45)))

    def estimate_prompt_tokens(self) -> int:
        return (
            sum(len(json.dumps({k: v for k, v in m.items() if k != "output_items"})) for m in self.messages)
            // 4
        )

    async def call_once(
        self,
        messages: list[dict[str, Any]],
        tool_choice: str,
        reserve: float,
    ) -> Reply:
        """Execute a single non-streaming Chat Completions / Responses call (partial errors never leak)."""
        evict_old_images(messages, max_active_images=self.max_active_images)
        left = self.session.time_left()
        self.max_output = self.output_limit()
        reply = Reply()
        call_timeout = None if left is None else max(0.0, left - reserve)
        started = time.monotonic()

        async def _run_non_stream() -> None:
            if self.responses:
                effort = self.effort.get("reasoning_effort")
                resp = await self.client.responses.create(
                    model=self.model,
                    input=response_input(messages),
                    tools=[{"type": "function", **t["function"], "strict": False} for t in self.tools],
                    tool_choice=tool_choice,
                    stream=False,
                    store=False,
                    include=["reasoning.encrypted_content"],
                    max_output_tokens=self.max_output,
                    **({"reasoning": {"effort": effort}} if effort else {}),
                )
                err = getattr(resp, "error", None)
                if err:
                    raise stream_error(err)
                items = [i.model_dump(exclude_none=True) for i in getattr(resp, "output", None) or []]
                reply.extra = {"output_items": items}
                reply.text = "".join(
                    part.get("text", "")
                    for item in items
                    if item.get("type") == "message"
                    for part in item.get("content") or []
                    if part.get("type") == "output_text"
                )
                for item in items:
                    if item.get("type") == "function_call":
                        reply.calls[len(reply.calls)] = {
                            "id": item.get("call_id") or "",
                            "name": item.get("name") or "",
                            "arguments": item.get("arguments") or "",
                            "extra": {},
                            "function_extra": {},
                        }
                reply.usage = chat_usage(getattr(resp, "usage", None))
                status_val = getattr(resp, "status", "completed")
                reason = getattr(getattr(resp, "incomplete_details", None), "reason", None)
                if status_val == "completed":
                    reply.finish = "tool_calls" if reply.calls else "stop"
                elif status_val == "incomplete":
                    reply.finish = reason if reason == "content_filter" else "length"
                else:
                    reply.finish = None
                return

            resp = await self.client.chat.completions.create(
                model=self.model,
                messages=marked(messages, self.model),
                tools=self.tools,
                tool_choice=tool_choice,
                stream=False,
                **self.effort,
                **{self.token_limit: self.max_output},
            )
            err = getattr(resp, "error", None) or (getattr(resp, "model_extra", None) or {}).get("error")
            if err:
                raise stream_error(err)
            reply.usage = getattr(resp, "usage", None)
            choices = getattr(resp, "choices", None) or []
            if not choices:
                raise StreamCut("non-streaming response contained no choices")
            ch = choices[0]
            reply.finish = getattr(ch, "finish_reason", None)
            msg = getattr(ch, "message", None)
            if msg is not None:
                reply.text = getattr(msg, "content", None) or ""
                reply.reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
                reply.extra = merged(reply.extra, extra_fields(msg, DELTA_FIELDS))
                for idx, part in enumerate(getattr(msg, "tool_calls", None) or []):
                    if not hasattr(part, "index"):
                        try:
                            setattr(part, "index", idx)
                        except Exception:
                            pass
                    reply.add_call(part)

        try:
            await asyncio.wait_for(_run_non_stream(), call_timeout)
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError as exc:
            rem = self.session.time_left()
            outer_expired = call_timeout is not None and (
                (time.monotonic() - started >= max(0.0, call_timeout - 1.0))
                or (rem is not None and rem <= reserve + 1.0)
            )
            if outer_expired:
                raise CutOff() from None
            raise StreamCut(f"transient non-streaming timeout: {exc}") from exc
        except _APIError as exc:
            said = {
                "message": getattr(exc, "message", None) or str(exc),
                "type": getattr(exc, "type", None),
                "code": getattr(exc, "code", None),
            }
            if isinstance(exc, _APIStatusError) or self._is_retryable_exception(exc) or isinstance(stream_error(said), StreamCut):
                raise
            raise StreamBadRequest(said["message"]) from exc
        for n, call in reply.calls.items():
            call["id"] = call["id"] or f"call_{n}_{len(self.messages)}"
            call["name"] = call["name"].split("<|")[0].strip()
        return reply

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tool_choice: str,
        reserve: float,
        head: str | None = None,
    ) -> Reply:
        evict_old_images(messages, max_active_images=self.max_active_images)
        left = self.session.time_left()
        self.max_output = self.output_limit()
        reply = Reply()
        call_timeout = None if left is None else max(0.0, left - reserve)
        started = time.monotonic()

        async def read() -> None:
            if self.responses:
                await self.respond(reply, messages, tool_choice)
                return
            stream = await self.client.chat.completions.create(
                model=self.model,
                messages=marked(messages, self.model),
                tools=self.tools,
                tool_choice=tool_choice,
                stream=True,
                stream_options={"include_usage": True},
                **self.effort,
                **{self.token_limit: self.max_output},
            )
            async for chunk in stream:
                chunk_err = getattr(chunk, "error", None) or (getattr(chunk, "model_extra", None) or {}).get("error")
                if chunk_err:
                    raise stream_error(chunk_err)
                reply.usage = getattr(chunk, "usage", None) or reply.usage
                if not getattr(chunk, "choices", None):
                    continue
                choice = chunk.choices[0]
                reply.finish = getattr(choice, "finish_reason", None) or reply.finish
                if reply.finish == "error":
                    raise StreamCut("stream chunk reported finish_reason=error")
                delta = getattr(choice, "delta", None)
                if delta is None:
                    continue
                reply.text += getattr(delta, "content", None) or ""
                reply.reasoning += getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None) or ""
                reply.extra = merged(reply.extra, extra_fields(delta, DELTA_FIELDS))
                for part in getattr(delta, "tool_calls", None) or []:
                    reply.add_call(part)

        try:
            await asyncio.wait_for(read(), call_timeout)
        except asyncio.CancelledError:
            if head is not None:
                self.session.final_message = visible(head + reply.text) or self.session.final_message
            raise
        except asyncio.TimeoutError as exc:
            rem = self.session.time_left()
            outer_expired = call_timeout is not None and (
                (time.monotonic() - started >= max(0.0, call_timeout - 1.0))
                or (rem is not None and rem <= reserve + 1.0)
            )
            if outer_expired:
                if head is not None:
                    self.session.final_message = visible(head + reply.text) or self.session.final_message
                raise CutOff() from None
            raise StreamCut(f"transient stream timeout: {exc}") from exc
        except _APIError as exc:
            said = {
                "message": getattr(exc, "message", None) or str(exc),
                "type": getattr(exc, "type", None),
                "code": getattr(exc, "code", None),
            }
            if isinstance(exc, _APIStatusError) or self._is_retryable_exception(exc) or isinstance(stream_error(said), StreamCut):
                raise
            raise StreamBadRequest(said["message"]) from exc
        for n, call in reply.calls.items():
            call["id"] = call["id"] or f"call_{n}_{len(self.messages)}"
            call["name"] = call["name"].split("<|")[0].strip()
        return reply

    async def respond(
        self, reply: Reply, messages: list[dict[str, Any]], tool_choice: str
    ) -> None:
        effort = self.effort.get("reasoning_effort")
        stream = await self.client.responses.create(
            model=self.model,
            input=response_input(messages),
            tools=[{"type": "function", **t["function"], "strict": False} for t in self.tools],
            tool_choice=tool_choice,
            stream=True,
            store=False,
            include=["reasoning.encrypted_content"],
            max_output_tokens=self.max_output,
            **({"reasoning": {"effort": effort}} if effort else {}),
        )
        async for event in stream:
            kind = getattr(event, "type", "")
            if kind == "response.output_text.delta":
                reply.text += event.delta or ""
            elif kind in ("error", "response.failed"):
                raise stream_error(getattr(getattr(event, "response", None), "error", None) or event)
            elif kind in ("response.completed", "response.incomplete"):
                done = event.response
                items = [i.model_dump(exclude_none=True) for i in done.output or []]
                reply.extra = {"output_items": items}
                reply.text = "".join(
                    part.get("text", "")
                    for item in items
                    if item.get("type") == "message"
                    for part in item.get("content") or []
                    if part.get("type") == "output_text"
                )
                for item in items:
                    if item.get("type") == "function_call":
                        reply.calls[len(reply.calls)] = {
                            "id": item.get("call_id") or "",
                            "name": item.get("name") or "",
                            "arguments": item.get("arguments") or "",
                            "extra": {},
                            "function_extra": {},
                        }
                reply.usage = chat_usage(done.usage)
                reason = getattr(done.incomplete_details, "reason", None)
                if kind == "response.completed":
                    reply.finish = "tool_calls" if reply.calls else "stop"
                else:
                    reply.finish = reason if reason == "content_filter" else "length"

    async def record(self, reply: Reply) -> None:
        if reply.usage is None:
            self.prompt_tokens = self.estimate_prompt_tokens()
            return
        self.prompt_tokens = reply.usage.prompt_tokens or 0
        await self.report(reply)

    async def report(self, reply: Reply) -> None:
        usage = reply.usage
        if usage is None:
            return
        in_tok = usage.prompt_tokens or 0
        out_tok = usage.completion_tokens or 0
        cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        self.usage_totals["input_tokens"] += in_tok
        self.usage_totals["output_tokens"] += out_tok
        self.usage_totals["cache_read_tokens"] += cached
        await self.session.usage(self.model, in_tok, out_tok, cached)

    async def run_tool(self, name: str, args: dict[str, Any]) -> str:
        await self.session.log(f"{name} {json.dumps(args)[:400]}")
        try:
            if name == "mcp_call":
                name, args = str(args.get("tool", "")), args.get("arguments") or {}
                args = json.loads(args) if isinstance(args, str) else args
                if name not in self.mcp:
                    return f"error: no tool named {name!r}; use mcp_find"
            if name in self.mcp:
                server, t = self.mcp[name]
                return clip(await server.call(t["name"], args), limit=self._tool_result_limit())
            if name == "mcp_find":
                return self.find_mcp(str(args.get("query", "")))
            handler = {
                "bash": self.bash,
                "read_file": self.read_file,
                "view_image": self.view_image,
                "write_file": self.write_file,
                "edit_file": self.edit_file,
                "index_workspace": self.index_workspace,
                "pin_invariant": self.pin_invariant,
                "fold_span": self.fold_span,
                "verify_and_checkpoint": self.verify_and_checkpoint,
                "optimize_objective": self.optimize_objective,
            }.get(name)
            if not handler:
                return f"error: there is no tool named {name}"
            res = await handler(**args)
            return res if name == "bash" else clip(res, limit=self._tool_result_limit())
        except taskbridge.TaskError as exc:
            return f"error: {exc}"
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError, PinImmutabilityError) as exc:
            return f"error: {type(exc).__name__}: {exc}"

    def path(self, path: str) -> str:
        return path if path.startswith("/") else posixpath.join(self.session.workdir, path)

    async def bash(self, command: str, timeout_sec: int = 120) -> str:
        self.has_bash_exec = True
        cap = int(self.session.limits.get("exec_timeout_sec") or 600)
        left = self.session.time_left()
        if left is not None:
            cap = min(cap, max(1, int(left - self.finish_margin)))
        result = await self.session.exec(command, taskbridge.positive_int(timeout_sec, 120, cap))
        runnable_notes: list[str] = []
        if result.get("exit_code") == 0:
            runnable_notes = await self._snapshot_runnable_py_from_bash(command)
        if self._verified_g1_achieved or self.last_verification.get("score_breakdown", {}).get("G") == 1:
            await self._invalidate_if_bash_modified_deliverables()
        note = " (timed out)" if result.get("timed_out") else ""
        out = f"exit code {result['exit_code']}{note}\n{result['output'] or '(no output)'}"
        limit = self._tool_result_limit()
        recovery_hint = diagnose_exec_error(
            command=command,
            output=result.get("output") or "",
            exit_code=int(result.get("exit_code") or 0),
            installed_packages=self.turn0_installed_packages or None,
            missing_packages=self.turn0_missing_packages or None,
        )
        clip_limit = max(1000, limit - len(recovery_hint) - 2) if recovery_hint else limit
        clipped = clip(out, limit=clip_limit)
        if runnable_notes:
            clipped += "\n" + "\n".join(runnable_notes)
        if (
            result.get("exit_code") != 0
            and not self._has_nonstub_runnable_py()
            and re.search(r"\bpython(?:3(?:\.\d+)?)?\b", command)
        ):
            py_targets = self._expected_py_deliverables()
            if any(p in command or posixpath.basename(p) in command for p in py_targets):
                clipped += (
                    "\n[RUNNABLE-BASELINE-GATE] No exit-0 baseline is locked yet; "
                    "make this script exit 0 on a minimal valid baseline first before adding complexity."
                )
        if recovery_hint:
            clipped = f"{clipped}\n{recovery_hint}"
        return clipped

    def _queue_image_attachment(
        self,
        cpath: str,
        data: bytes,
        crop: list[float | int] | None = None,
        max_dim: int = DEFAULT_IMAGE_MAX_DIM,
        detail: str = "high",
        page: int | None = None,
    ) -> dict[str, Any]:
        meta = process_image_bytes(data, crop=crop, max_dim=max_dim)
        label = cpath
        if page is not None:
            label = f"{label}#page={page}"
        if meta["crop"] is not None:
            label = f"{label} crop={meta['crop']}"
        self._pending_images.append({
            "label": label,
            "data_url": meta["data_url"],
            "orig_size": meta["orig_size"],
            "sent_size": meta["sent_size"],
            "crop": meta["crop"],
            "mime": meta["mime"],
            "detail": detail if detail in ("low", "high", "auto") else "high",
        })
        return meta

    async def _render_pdf_page(self, cpath: str, page: int = 1) -> bytes:
        page_num = max(1, int(page))
        tmp_prefix = f"/tmp/wm_pdf_{os.getpid()}_{self.turn_counter}_{page_num}"
        q_path = shlex.quote(cpath)
        q_prefix = shlex.quote(tmp_prefix)
        cmd = (
            f"if command -v pdftoppm >/dev/null 2>&1; then "
            f"pdftoppm -png -r 150 -f {page_num} -l {page_num} -singlefile {q_path} {q_prefix} "
            f"&& test -f {q_prefix}.png && echo RENDER_OK; "
            f"else echo NO_PDFTOPPM; fi"
        )
        res = await self.session.exec(cmd, timeout_sec=30)
        out = res.get("output") or ""
        png_path = f"{tmp_prefix}.png"
        if "RENDER_OK" in out:
            try:
                return await self.session.read_file(png_path)
            finally:
                await self.session.exec(f"rm -f {shlex.quote(png_path)}", timeout_sec=10)
        raise RuntimeError(
            "PDF page rendering requires `pdftoppm` in the task container; "
            "extract text/tables via bash (`pymupdf` / `pdftotext` / `pypdf`) instead."
        )

    @staticmethod
    def _normalize_crop_key(crop: list[float | int] | None) -> tuple[float, ...] | None:
        if not crop:
            return None
        try:
            return tuple(round(float(x), 4) for x in crop)
        except (TypeError, ValueError):
            return None

    async def view_image(
        self,
        path: str,
        crop: list[float | int] | None = None,
        max_dim: int = DEFAULT_IMAGE_MAX_DIM,
        detail: str = "high",
        page: int = 1,
    ) -> str:
        cpath = posixpath.normpath(self.path(path))
        page_num = max(1, int(page))
        crop_key = self._normalize_crop_key(crop)
        view_key = (cpath, crop_key, page_num)
        seen_count = self._view_image_seen.get(view_key, 0)

        cap_reason: str | None = None
        if self.turn_counter >= 60 and not self._has_nonstub_or_verified_deliverable():
            cap_reason = (
                f"turn_lock: turn {self.turn_counter} >= 60 with no non-stub or verified deliverable yet"
            )
        elif self._verified_g1_achieved and self._visual_last_sanity_calls >= self.visual_last_sanity_cap:
            cap_reason = (
                f"visual_last_cap: symbolic feasibility passed; "
                f"{self._visual_last_sanity_calls}/{self.visual_last_sanity_cap} final sanity view_image check(s) used"
            )
        elif self._view_image_calls >= self.max_view_image_calls:
            cap_reason = (
                f"total_cap: {self._view_image_calls}/{self.max_view_image_calls} view_image calls used"
            )
        elif seen_count >= 2:
            cap_reason = (
                f"duplicate_cap: identical view ({cpath}, page={page_num}, crop={crop_key}) "
                f"already viewed {seen_count} times"
            )

        if cap_reason is not None:
            return json.dumps({
                "ok": False,
                "error": "view_image_budget_exceeded",
                "reason": cap_reason,
                "path": cpath,
                "view_image_calls": self._view_image_calls,
                "max_view_image_calls": self.max_view_image_calls,
                "turn": self.turn_counter,
                "hint": (
                    "STOP viewing or cropping images now. Use structured workspace data via bash and "
                    "immediately synthesize/edit + smoke-run the deliverable via bash, then call verify_and_checkpoint."
                ),
            })

        data = await self.session.read_file(cpath)
        rendered_page: int | None = None
        if data.startswith(b"%PDF") or (detect_image_mime(data) is None and cpath.lower().endswith(".pdf")):
            data = await self._render_pdf_page(cpath, page=page_num)
            rendered_page = page_num
        elif detect_image_mime(data) is None:
            raise ValueError(
                f"{cpath} is not a supported image (PNG/JPEG/GIF/WEBP) or PDF; use read_file instead."
            )
        meta = self._queue_image_attachment(
            cpath,
            data,
            crop=crop,
            max_dim=max_dim,
            detail=detail,
            page=rendered_page,
        )
        self._view_image_calls += 1
        if self._verified_g1_achieved:
            self._visual_last_sanity_calls += 1
        self._view_image_seen[view_key] = seen_count + 1
        return json.dumps({
            "ok": True,
            "path": cpath,
            "orig_size": meta["orig_size"],
            "sent_size": meta["sent_size"],
            "crop": meta["crop"],
            "mime": meta["mime"],
            "view_image_calls": self._view_image_calls,
            "max_view_image_calls": self.max_view_image_calls,
            "hint": "Image attached below. Extract exact dimensions/values and pin them via pin_invariant.",
        })

    async def read_file(self, path: str) -> str:
        cpath = self.path(path)
        data = await self.session.read_file(cpath)
        mime = detect_image_mime(data)
        if mime is not None:
            meta = self._queue_image_attachment(cpath, data)
            return json.dumps({
                "ok": True,
                "path": cpath,
                "detected_image": mime,
                "orig_size": meta["orig_size"],
                "sent_size": meta["sent_size"],
                "hint": (
                    "Image auto-detected and attached below. Use view_image(path, crop=...) to zoom into "
                    "schedule tables/fine print, and pin_invariant key extracted values."
                ),
            })
        rejection = detect_binary_read_rejection(cpath, data)
        if rejection is not None:
            return rejection
        return data.decode("utf-8", "replace") or "(empty file)"

    def _is_deliverable_path(self, raw_path: str, cpath: str) -> bool:
        return is_deliverable_path(
            raw_path=raw_path,
            cpath=cpath,
            workdir=self.session.workdir,
            expected_deliverables=self.expected_deliverables,
            expects_output=self.expects_output,
        )

    def _invalidate_post_checkpoint_g1(self) -> None:
        """Invalidate prior G=1 verification and mark container snapshot stale after deliverable edits."""
        if not (self._verified_g1_achieved or self.g1_container_snapshot or self.last_verification):
            return
        self._verified_g1_achieved = False
        if self.g1_container_snapshot:
            self._g1_snapshot_stale = True
        if isinstance(self.last_verification, dict) and self.last_verification:
            sb = self.last_verification.get("score_breakdown")
            if isinstance(sb, dict):
                sb["G"] = 0
            else:
                self.last_verification["score_breakdown"] = {"G": 0}
            if "passed" in self.last_verification:
                self.last_verification["passed"] = False
            self.last_verification["invalidated_after_checkpoint"] = True

    async def _invalidate_if_bash_modified_deliverables(self) -> bool:
        """Detect post-checkpoint deliverable edits/deletions from bash and invalidate G=1 state."""
        modified = False
        for cpath, prev_hash in list(self._checkpoint_deliverable_hashes.items()):
            try:
                data = await self.session.read_file(cpath)
            except (taskbridge.TaskError, RuntimeError, ValueError, OSError):
                modified = True
                break
            cur_hash = hashlib.sha256(data).hexdigest()
            if not prev_hash or cur_hash != prev_hash:
                modified = True
                break
        if not modified and (self.expects_output or self.expected_deliverables):
            disk_status = await self._check_deliverables_on_disk()
            for vf in disk_status.get("valid_files") or []:
                if not isinstance(vf, dict) or not vf.get("path"):
                    continue
                vpath = posixpath.normpath(self.path(str(vf["path"])))
                vhash = str(vf.get("sha256") or "")
                if vpath not in self._checkpoint_deliverable_hashes or (
                    vhash and self._checkpoint_deliverable_hashes[vpath] != vhash
                ):
                    modified = True
                    break
        if modified:
            self._invalidate_post_checkpoint_g1()
        return modified

    def _record_deliverable_write(
        self, path: str, cpath: str, content: str, size: int, append: bool = False
    ) -> str:
        """Track deliverable write hashes, mid-run self-check targets, and dirty `.py` deliverables."""
        cpath = posixpath.normpath(cpath)
        if not self._is_deliverable_path(path, cpath):
            return ""
        self.has_deliverable_write = True
        if cpath not in self._midrun_deliverable_paths_touched:
            self._midrun_deliverable_paths_touched.append(cpath)
        digest = hashlib.sha256(content.encode("utf-8", "replace")).hexdigest()
        self._deliverable_write_hashes[cpath] = f"append:{size}:{digest}" if append else digest
        self._invalidate_post_checkpoint_g1()
        if cpath.lower().endswith(".py"):
            self._dirty_py_deliverables.add(cpath)
            turns_left = self.max_turns - self.turn_counter
            if turns_left <= 3:
                return (
                    f" [NOTE: {max(0, turns_left)} turn(s) left before MAX_TURNS — "
                    f"test-run {path} in `bash` immediately before finishing!]"
                )
        return ""

    async def write_file(self, path: str, content: str, append: bool = False) -> str:
        cpath = self.path(path)
        size = await self.session.write_file(cpath, content, append=bool(append))
        note = ""
        if size > 0:
            note = self._record_deliverable_write(path, cpath, content, size, append=bool(append))
        elif not append and self._is_deliverable_path(path, cpath):
            self._invalidate_post_checkpoint_g1()
        return f"{path} now holds {size} bytes{note}"

    async def edit_file(self, path: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
        cpath = self.path(path)
        text = (await self.session.read_file(cpath)).decode("utf-8")
        count = text.count(old_text) if old_text else 0
        if count == 0:
            return f"error: old_text was not found in {path}"
        if count > 1 and not replace_all:
            return f"error: old_text occurs {count} times in {path}; add context to make it unique, or set replace_all"
        updated = text.replace(old_text, new_text, -1 if replace_all else 1)
        await self.session.write_file(cpath, updated)
        note = ""
        if updated:
            note = self._record_deliverable_write(path, cpath, updated, len(updated.encode("utf-8")))
        elif self._is_deliverable_path(path, cpath):
            self._invalidate_post_checkpoint_g1()
        return f"replaced {count if replace_all else 1} occurrence(s) in {path}{note}"

    async def index_workspace(self, workdir: str | None = None, max_files: int = 200) -> str:
        target = workdir or self.session.workdir
        cmd = build_remote_index_command(target, max_files=max_files)
        res = await self.session.exec(cmd, timeout_sec=60)
        out = res.get("output") or ""
        if res.get("exit_code") not in (None, 0):
            idx_hint = diagnose_exec_error(
                command=cmd,
                output=out,
                exit_code=int(res.get("exit_code") or 1),
                installed_packages=self.turn0_installed_packages or None,
                missing_packages=self.turn0_missing_packages or None,
            )
            if idx_hint:
                out = f"{out.rstrip()}\n{idx_hint}" if out else idx_hint
        self.waterfall.add_span("index", out, turn=self.turn_counter)
        self.waterfall.compact(current_turn=self.turn_counter)
        return out or f"exit_code={res.get('exit_code')}"

    async def pin_invariant(
        self, key: str, value: str, unit: str = "", source_clause: str = ""
    ) -> str:
        parsed_val: Any = value
        try:
            parsed_val = float(value) if ("." in value or "e" in value.lower()) else int(value)
        except ValueError:
            parsed_val = value
        pin = self.waterfall.pin(
            key=key,
            value=parsed_val,
            unit=unit,
            source_clause=source_clause,
            pinned_at=f"turn:{self.turn_counter}",
        )
        return json.dumps({"pinned": pin.to_dict()})

    async def fold_span(
        self,
        start_turn: int,
        end_turn: int,
        summary_pin: str,
        drop_unused: bool = True,
    ) -> str:
        s_turn = max(1, int(start_turn))
        max_completed_turn = self.turn_counter - 1

        # Also guard against an active in-flight assistant turn whose tool_call(s) lack responses
        last_asst_idx = max(
            (i for i, m in enumerate(self.messages) if m.get("role") == "assistant"),
            default=-1,
        )
        if last_asst_idx >= 0:
            tcalls = self.messages[last_asst_idx].get("tool_calls") or []
            if tcalls:
                expected_ids = {tc.get("id") for tc in tcalls if isinstance(tc, dict) and tc.get("id")}
                responded_ids = {
                    m.get("tool_call_id")
                    for m in self.messages[last_asst_idx + 1 :]
                    if m.get("role") == "tool" and m.get("tool_call_id")
                }
                if expected_ids - responded_ids:
                    records = self.span_folder.analyze_turns(self.messages)
                    for rec in records:
                        if last_asst_idx in rec.message_indices:
                            max_completed_turn = min(max_completed_turn, rec.turn_id - 1)
                            break

        e_turn = min(int(end_turn), max_completed_turn)
        if max_completed_turn < 1 or s_turn >= self.turn_counter or e_turn < s_turn:
            self.prompt_tokens = self.estimate_prompt_tokens()
            return json.dumps({
                "ok": False,
                "reason": "cannot_fold_active_or_empty_turn",
                "start_turn": s_turn,
                "end_turn": e_turn,
                "max_completed_turn": max(0, max_completed_turn),
                "folded_turns": [],
                "dropped_unused_turns": [],
                "tokens_before": self.prompt_tokens,
                "tokens_after": self.prompt_tokens,
                "tokens_saved": 0,
                "suffix_preserved_ratio": 1.0,
                "kv_reuse_ratio": 1.0,
            })

        res = self.span_folder.fold_span(
            self.messages,
            start_turn=s_turn,
            end_turn=e_turn,
            summary_pin=str(summary_pin),
            drop_unused=bool(drop_unused),
            inplace=True,
        )
        self.waterfall.fold_spans(keep_recent=2)
        self.prompt_tokens = self.estimate_prompt_tokens()
        return json.dumps({
            "ok": res["ok"],
            "start_turn": res["start_turn"],
            "end_turn": res["end_turn"],
            "folded_turns": res["folded_turns"],
            "dropped_unused_turns": res["dropped_unused_turns"],
            "tokens_before": res["tokens_before"],
            "tokens_after": res["tokens_after"],
            "tokens_saved": res["tokens_saved"],
            "suffix_preserved_ratio": res["suffix_preserved_ratio"],
            "kv_reuse_ratio": res["kv_reuse_ratio"],
        })

    async def _snapshot_container_files(self, paths: list[str]) -> list[str]:
        snap: dict[str, bytes] = {}
        missing: list[str] = []
        for raw_p in paths:
            cpath = self.path(raw_p)
            try:
                data = await self.session.read_file(cpath)
                if not data:
                    missing.append(cpath)
                else:
                    snap[cpath] = data
            except taskbridge.TaskError:
                missing.append(cpath)
        if not missing and snap:
            self.g1_container_snapshot = snap
        return missing

    async def _restore_container_g1(self) -> list[str]:
        restored: list[str] = []
        for cpath, data in self.g1_container_snapshot.items():
            await self.session.write_file(cpath, data, append=False)
            restored.append(cpath)
        return restored

    def _domain_anchor_root(self) -> str:
        """Return the task root the domain verifier should read."""
        for root in self.project_roots:
            if root:
                return root
        return self.session.workdir or "/"

    async def _run_domain_verifier(
        self,
        deliverable_paths: list[str] | None = None,
        final_message: str = "",
        deliverable: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run `EngineeringVerifier.verify_domain` locally, or on files staged from taskbridge."""
        empty: dict[str, Any] = {
            "matched": False,
            "task_id": self.task_id,
            "domain": "",
            "grading": "",
            "passed": False,
            "score_estimate": 0.0,
            "checks": [],
            "blocking_errors": [],
            "repair_directives": [],
            "governing_standards": [],
        }
        verify_fn = getattr(self.verifier, "verify_domain", None)
        if not callable(verify_fn):
            return empty
        anchor = self._domain_anchor_root()
        message = final_message or str(getattr(self.session, "final_message", "") or "")
        paths = list(deliverable_paths) if deliverable_paths is not None else list(self.expected_deliverables)
        try:
            local_ok = anchor != "/" and Path(anchor).is_dir()
        except OSError:
            local_ok = False

        def _invoke_verify(root_arg: Path) -> dict[str, Any]:
            call_kwargs: dict[str, Any] = {
                "final_message": message,
                "instruction": self.session.instruction or "",
                "deliverable_paths": paths,
            }
            try:
                sig = inspect.signature(verify_fn)
                if "deliverable" in sig.parameters:
                    call_kwargs["deliverable"] = deliverable
            except (TypeError, ValueError):
                pass
            res = verify_fn(root_arg, **call_kwargs)
            if isinstance(res, dict) and res.get("matched"):
                chk_reg = getattr(self.verifier, "check_register_completeness", None)
                if callable(chk_reg):
                    reg_ok, reg_errs, reg_dirs = chk_reg(
                        res, root_dir=root_arg if root_arg.is_dir() else None
                    )
                    if not reg_ok:
                        res["passed"] = False
                        be = list(res.get("blocking_errors") or [])
                        for err in reg_errs:
                            if err not in be:
                                be.append(err)
                        res["blocking_errors"] = be
                        rd = list(res.get("repair_directives") or [])
                        for d in reg_dirs:
                            if d not in rd:
                                rd.append(d)
                        res["repair_directives"] = rd
            return res

        try:
            if local_ok:
                res_local = _invoke_verify(Path(anchor))
                self._last_domain_result = res_local
                return res_local

            stage_paths: list[str] = []
            for raw in paths:
                if isinstance(raw, str) and raw:
                    cpath = raw if raw.startswith("/") else self.path(raw)
                    if cpath not in stage_paths:
                        stage_paths.append(cpath)
                    continue
                for cand in getattr(raw, "candidates", []) or []:
                    text = str(cand)
                    if text:
                        cpath = text if text.startswith("/") else self.path(text)
                        if cpath not in stage_paths:
                            stage_paths.append(cpath)
            if (self.expects_output or self.expected_deliverables) and callable(getattr(self.session, "exec", None)):
                try:
                    disk_probe = await self._check_deliverables_on_disk()
                    for vf in (disk_probe.get("valid_files") or []):
                        if isinstance(vf, dict) and vf.get("path"):
                            vpath = str(vf["path"])
                            cpath = vpath if vpath.startswith("/") else self.path(vpath)
                            if cpath not in stage_paths:
                                stage_paths.append(cpath)
                except (taskbridge.Cancelled, asyncio.CancelledError):
                    raise
                except Exception:
                    pass
            with tempfile.TemporaryDirectory(prefix="wm-domain-") as tmp:
                root = Path(tmp)
                anchor_prefix = anchor.rstrip("/") + "/"
                for cpath in stage_paths:
                    try:
                        data = await self.session.read_file(cpath)
                    except (taskbridge.TaskError, RuntimeError, ValueError, OSError):
                        continue
                    if isinstance(data, str):
                        data = data.encode("utf-8")
                    if not data:
                        continue
                    rel = cpath[len(anchor_prefix):] if cpath.startswith(anchor_prefix) else posixpath.basename(cpath)
                    rel = rel.lstrip("/")
                    name = posixpath.basename(cpath) or "deliverable"
                    destinations = []
                    if rel:
                        destinations.append(root / rel)
                    out_dest = root / "output" / name
                    if out_dest not in destinations:
                        destinations.append(out_dest)
                    absolute_rel = cpath.lstrip("/")
                    if absolute_rel and (root / absolute_rel) not in destinations:
                        destinations.append(root / absolute_rel)
                    for dest in destinations:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(data)
                res_staged = _invoke_verify(root)
                self._last_domain_result = res_staged
                return res_staged
        except (taskbridge.Cancelled, asyncio.CancelledError):
            raise
        except Exception as exc:
            await self.session.log(f"domain verifier error: {exc}")
            return empty

    def _domain_error_signature(self, result: dict[str, Any]) -> str:
        payload = {
            "blocking_errors": result.get("blocking_errors") or result.get("checks") or ["domain"],
            "repair_directives": [
                str(item).strip()
                for item in (result.get("repair_directives") or [])
                if str(item).strip()
            ][:8],
        }
        blob = json.dumps(payload, sort_keys=True)[:1200]
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:20]

    async def _maybe_steer_domain_verifier(self, deliverable_paths: list[str] | None = None) -> bool:
        """Inject one bounded `[DOMAIN-VERIFIER]` note. Same error signature never repeats."""
        if self._domain_verifier_nudges >= 3:
            return False
        result = await self._run_domain_verifier(deliverable_paths=deliverable_paths)
        if not result.get("matched") or result.get("passed"):
            return False
        signature = self._domain_error_signature(result)
        if signature in self._domain_verifier_signatures:
            return False
        self._domain_verifier_signatures.add(signature)
        self._domain_verifier_nudges += 1
        errors = [str(item) for item in (result.get("blocking_errors") or ["domain verification failed"])]
        repair_dirs = [str(item) for item in (result.get("repair_directives") or []) if str(item).strip()]
        msg = "[DOMAIN-VERIFIER] Domain checks failed:\n" + "\n".join(f"- {item}" for item in errors[:8])
        if repair_dirs:
            msg += "\nRepair vectors:\n" + "\n".join(f"- {d}" for d in repair_dirs[:8])
        msg += (
            "\nEnsure every required sheet, constraint register, CAD/DXF drawing, PDF/report, "
            "and finite engineering calculation is fully populated before finalizing."
        )
        self._append_user_steering(msg)
        return True

    async def verify_and_checkpoint(
        self,
        deliverable: dict[str, Any],
        constraints: list[dict[str, Any]] | None = None,
        equations: list[dict[str, Any]] | None = None,
        expected_outputs: dict[str, Any] | None = None,
        objective: dict[str, Any] | None = None,
        deliverable_files: list[str] | None = None,
    ) -> str:
        spec = {
            "task_id": self.task_id,
            "required_fields": ["summary", "quantities", "claims"],
            "constraints": constraints or [],
            "equations": equations or [],
            "expected_outputs": expected_outputs or {},
            "objective": objective or {},
        }
        ver = self.verifier.verify(spec, deliverable, self.waterfall.list_pins())
        ver_dict = ver.to_dict()
        prev_snapshot = dict(self.g1_container_snapshot)
        file_errors: list[str] = []
        if deliverable_files and ver.score_breakdown.G == 1:
            file_errors = await self._snapshot_container_files(deliverable_files)
            if file_errors:
                ver_dict["file_errors"] = file_errors

        check_targets = list(deliverable_files or [])
        disk_status: dict[str, Any] | None = None
        if self.expects_output or self.expected_deliverables:
            disk_status = await self._check_deliverables_on_disk()
            if not check_targets:
                check_targets = [
                    vf["path"]
                    for vf in (disk_status.get("valid_files") or [])
                    if isinstance(vf, dict) and vf.get("path")
                ]

        cost_bound: float | None = None
        if isinstance(objective, dict) and objective.get("bound") is not None:
            try:
                cost_bound = float(objective["bound"])
            except (TypeError, ValueError):
                cost_bound = None
        expected_scenarios: list[str] | None = None
        if isinstance(objective, dict) and isinstance(objective.get("scenarios"), (list, tuple)):
            expected_scenarios = [str(s) for s in objective["scenarios"] if str(s).strip()]

        self_check: dict[str, Any] = {}
        ifc_connectivity_failed = False
        if check_targets:
            self_check = await self._run_deliverable_self_check(
                check_targets,
                cost_bound=cost_bound,
                expected_scenarios=expected_scenarios,
            )
            ver_dict["self_check"] = self_check
            for iss in self_check.get("critical_issues") or []:
                file_errors.append(f"[OUTPUT-SELF-CHECK] {iss}")
            for target in check_targets:
                if not str(target).lower().endswith(".zip"):
                    continue
                pre_issues = audit_submission_archive(
                    target,
                    instruction=getattr(self.session, "instruction", "") or "",
                )
                for iss in pre_issues:
                    msg = f"[PRE-SUBMIT] {iss}"
                    if msg not in file_errors:
                        file_errors.append(msg)
                    if any(tok in str(iss).lower() for tok in ("routed_length", "connectivity", "unreached")):
                        ifc_connectivity_failed = True
                if pre_issues:
                    directive = (
                        "Pre-submission guard: keep cost finite (cost < inf), keep deflection/ratio finite, "
                        "and include every required .xlsx/.dxf/.pdf member inside submission.zip."
                    )
                    if directive not in ver.repair_directives:
                        ver.repair_directives.append(directive)
            for fpath, fmeta in (self_check.get("files") or {}).items():
                if str(fpath).lower().endswith(".ifc") and isinstance(fmeta, dict):
                    rlen = fmeta.get("routed_length_mm")
                    if rlen is not None and float(rlen) <= 0.0:
                        ifc_connectivity_failed = True
                        msg = f"[IFC-CONNECTIVITY] {fpath}: routed_length_mm={rlen} <= 0 (zero-length geometry)"
                        if msg not in file_errors:
                            file_errors.append(msg)
                        ver.repair_directives.append(
                            f"Route non-zero 3D IfcFlowSegment geometry in {fpath} (routed_length_mm > 0)."
                        )
                    unreached = fmeta.get("unreached_consumers") or []
                    if fmeta.get("connectivity_ok") is False or unreached:
                        ifc_connectivity_failed = True
                        unr_str = ", ".join(str(u) for u in unreached[:25]) if unreached else "disconnected"
                        msg = f"[IFC-CONNECTIVITY] {fpath}: unreached consumer(s): {unr_str}"
                        if msg not in file_errors:
                            file_errors.append(msg)
                        ver.repair_directives.append(
                            f"Connect routed IFC flow segments to unreached consumer(s): {unr_str}."
                        )
        if ifc_connectivity_failed:
            self.has_deliverable_write = False

        has_disk_deliverable = bool(disk_status and disk_status.get("valid_files"))
        if not has_disk_deliverable and self_check.get("files"):
            for fpath, fmeta in (self_check.get("files") or {}).items():
                if not isinstance(fmeta, dict) or int(fmeta.get("size") or 0) <= 0:
                    continue
                norm_fp = posixpath.normpath(self.path(str(fpath)))
                base_info = self.turn0_output_baselines.get(norm_fp)
                if base_info and base_info.get("size") == fmeta.get("size") and (
                    self.expects_output or self.expected_deliverables
                ):
                    continue
                has_disk_deliverable = True
                break
        if has_disk_deliverable:
            self._verify_checkpoint_called = True

        # P0-2: Finite-cost, finite ratios, and multi-scenario DesignBasis schema + pin audit guard
        quantities = (deliverable or {}).get("quantities") or {}
        if isinstance(quantities, dict):
            for qk, qv in quantities.items():
                val = qv.get("value") if isinstance(qv, dict) else qv
                if isinstance(val, str) and any(
                    tok in str(qk).lower() for tok in ("cost", "defl", "drift", "ratio", "util")
                ) and val.strip().lower() in {
                    "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity", "nan"
                }:
                    file_errors.append(f"[FINITE-GUARD] quantity '{qk}' is non-finite ({val}).")
                    ver.repair_directives.append(
                        f"Compute a finite value for '{qk}' (cost < inf; deflection/ratio must be finite)."
                    )
                elif isinstance(val, (int, float)) and not isinstance(val, bool):
                    fv = float(val)
                    if not math.isfinite(fv):
                        file_errors.append(f"[FINITE-GUARD] quantity '{qk}' is non-finite ({val}).")
                        ver.repair_directives.append(f"Compute finite value for quantity '{qk}'.")
                    elif cost_bound is not None and any(
                        tok in str(qk).lower() for tok in ("cost", "installed_cost", "total_cost")
                    ) and fv >= cost_bound:
                        file_errors.append(
                            f"[FINITE-GUARD] cost '{qk}'={fv} >= bound {cost_bound}."
                        )
                        ver.repair_directives.append(
                            f"Reduce '{qk}' below bound {cost_bound} while maintaining G=1."
                        )
        for cost_key in ("cost", "installed_cost", "total_cost"):
            if cost_key in (deliverable or {}):
                raw_c = deliverable[cost_key]
                try:
                    fc = float(raw_c)
                    if not math.isfinite(fc):
                        file_errors.append(f"[FINITE-GUARD] {cost_key}={raw_c} is non-finite.")
                        ver.repair_directives.append(f"Compute finite {cost_key}.")
                    elif cost_bound is not None and fc >= cost_bound:
                        file_errors.append(f"[FINITE-GUARD] {cost_key}={fc} >= bound {cost_bound}.")
                        ver.repair_directives.append(f"Ensure {cost_key} < {cost_bound}.")
                except (TypeError, ValueError):
                    file_errors.append(f"[FINITE-GUARD] {cost_key}={raw_c!r} is non-numeric.")
                    ver.repair_directives.append(f"Provide numeric finite {cost_key}.")

        db_obj = (deliverable or {}).get("design_basis")
        if db_obj is None:
            db_obj = (deliverable or {}).get("DesignBasis")
        if db_obj is not None:
            if not isinstance(db_obj, dict) or not db_obj:
                file_errors.append("[DESIGN-BASIS] DesignBasis payload is empty or invalid.")
                ver.repair_directives.append("Populate DesignBasis with governing standard, load factors, and parameters.")
            else:
                empty_db = [k for k, v in db_obj.items() if v is None or str(v).strip() == ""]
                if empty_db:
                    file_errors.append(f"[DESIGN-BASIS] Unpopulated DesignBasis key(s): {empty_db[:5]}.")
                    ver.repair_directives.append(f"Populate DesignBasis fields: {empty_db[:5]}.")
        sc_obj = (deliverable or {}).get("scenarios")
        if sc_obj is not None:
            if not isinstance(sc_obj, (list, dict)) or not sc_obj:
                file_errors.append("[DESIGN-BASIS] Multi-scenario matrix 'scenarios' is empty.")
                ver.repair_directives.append("Populate all required scenario entries in 'scenarios'.")
            elif isinstance(sc_obj, list):
                missing_ids = [
                    idx for idx, item in enumerate(sc_obj)
                    if not isinstance(item, dict) or not any(
                        str(item.get(sk) or "").strip() for sk in ("scenario_id", "id", "name", "case")
                    )
                ]
                if missing_ids:
                    file_errors.append(f"[DESIGN-BASIS] Scenario row(s) missing scenario ID: {missing_ids[:5]}.")
                    ver.repair_directives.append("Assign explicit scenario IDs to every scenario row.")

        warnings_list: list[str] = []
        if self._is_design_basis_task():
            pin_audit = self._design_basis_pin_audit()
            ver_dict["pin_audit"] = pin_audit
            if not pin_audit["complete"]:
                warn = (
                    "[DESIGN-BASIS-PIN-AUDIT] Missing pin_invariant entries for: "
                    + ", ".join(pin_audit["missing"])
                )
                warnings_list.append(warn)
                has_zip_target = any(str(t).lower().endswith(".zip") for t in check_targets)
                if self._design_basis_pin_audit_sent and (has_zip_target or db_obj is not None or sc_obj is not None):
                    file_errors.append(warn)
                    ver.repair_directives.append(
                        f"Call pin_invariant for {', '.join(pin_audit['missing'])} before G=1 checkpointing."
                    )

        domain_verification = await self._run_domain_verifier(
            deliverable_paths=check_targets or None,
            final_message=str((deliverable or {}).get("summary") or ""),
            deliverable=deliverable,
        )
        if domain_verification.get("matched"):
            ver_dict["domain_verification"] = domain_verification
            if not domain_verification.get("passed"):
                for err in domain_verification.get("blocking_errors") or ["domain verifier failed"]:
                    file_errors.append(f"[DOMAIN-VERIFIER] {err}")
                for rdir in domain_verification.get("repair_directives") or []:
                    if rdir and rdir not in ver.repair_directives:
                        ver.repair_directives.append(rdir)

        if file_errors:
            ver_dict["file_errors"] = file_errors

        # AS-III: Blind-first Measure-Then-Claim + ReLoop L2 check on persisted targets
        reloop_report = None
        existing_targets = [Path(t) for t in check_targets if Path(t).exists()]
        claimed_q = (deliverable or {}).get("quantities")
        if existing_targets and isinstance(claimed_q, dict) and claimed_q:
            reloop_report = self.blind_verifier.verify_claims(
                claimed_metrics=claimed_q,
                artifact_paths=existing_targets,
                require_disk_evidence=False,
            )
            if not reloop_report.passed:
                for delta in reloop_report.mismatches:
                    file_errors.append(f"[RELOOP-L2] {delta.repair_action}")
                    if delta.repair_action not in ver.repair_directives:
                        ver.repair_directives.append(delta.repair_action)

        # AS-III: Optional workspace SSOT.json / SPEC_LEDGER.json guards
        ssot_path = self.state_dir / "SSOT.json"
        if existing_targets and ssot_path.exists():
            try:
                ssot_manifest = json.loads(ssot_path.read_text(encoding="utf-8"))
                ssot_rep = check_parametric_ssot(ssot_manifest, existing_targets)
                if not ssot_rep.ok:
                    for rdir in ssot_rep.repair_directives:
                        file_errors.append(rdir)
                        if rdir not in ver.repair_directives:
                            ver.repair_directives.append(rdir)
            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                pass

        g_final = 1 if (ver.score_breakdown.G == 1 and not file_errors) else 0
        cegis_decision = self.cegis_guard.evaluate_step(
            step_id=self.turn_counter,
            G=g_final,
            p=ver.score_breakdown.p,
            O=ver.score_breakdown.O,
            O_prime=ver.score_breakdown.O_prime,
            score_s=ver.score_breakdown.s,
            deliverable=deliverable or {},
        )
        if g_final == 0 and isinstance(ver_dict.get("score_breakdown"), dict):
            ver_dict["score_breakdown"]["G"] = 0
            if "passed" in ver_dict:
                ver_dict["passed"] = False
        self.last_verification = ver_dict
        self.last_deliverable = deliverable

        if g_final == 1:
            self._verified_g1_achieved = True
            self._g1_snapshot_stale = False
            ckpt_hashes: dict[str, str] = {}
            for cpath, data in self.g1_container_snapshot.items():
                ckpt_hashes[posixpath.normpath(cpath)] = hashlib.sha256(data).hexdigest()
            for vf in (disk_status or {}).get("valid_files") or []:
                if isinstance(vf, dict) and vf.get("path") and vf.get("sha256"):
                    ckpt_hashes[posixpath.normpath(self.path(str(vf["path"])))] = str(vf["sha256"])
            for target in check_targets:
                norm_t = posixpath.normpath(self.path(str(target)))
                if norm_t not in ckpt_hashes:
                    try:
                        raw_t = await self.session.read_file(norm_t)
                        if raw_t:
                            ckpt_hashes[norm_t] = hashlib.sha256(raw_t).hexdigest()
                    except (taskbridge.TaskError, RuntimeError, ValueError, OSError):
                        pass
            self._checkpoint_deliverable_hashes = ckpt_hashes
            if not (self.expects_output or self.expected_deliverables) or (
                disk_status is not None and disk_status.get("all_satisfied")
            ):
                self.has_deliverable_write = True
            ckpt = self.g1_checkpoint.persist_g1(
                task_id=self.task_id,
                deliverable=deliverable,
                score=ver.score_breakdown,
                verification=ver,
            )
            self.waterfall.add_span(
                "verify",
                f"G=1 persisted s={ver.score_breakdown.s} p={ver.score_breakdown.p} O'={ver.score_breakdown.O_prime}",
                turn=self.turn_counter,
            )
            self._last_cgr_counterexample = None
            resp_payload: dict[str, Any] = {
                "G": 1,
                "score_breakdown": ver.score_breakdown.to_dict(),
                "early_write_checkpoint": str(ckpt),
                "snapshotted_files": sorted(self.g1_container_snapshot.keys()),
            }
            if self_check:
                resp_payload["self_check"] = self_check
            if ver_dict.get("domain_verification"):
                resp_payload["domain_verification"] = ver_dict["domain_verification"]
            if warnings_list:
                resp_payload["warnings"] = warnings_list
            if ver_dict.get("pin_audit"):
                resp_payload["pin_audit"] = ver_dict["pin_audit"]
            return json.dumps(resp_payload)

        self._verified_g1_achieved = False
        self.g1_container_snapshot = prev_snapshot
        restored = []
        if self.g1_container_snapshot:
            restored = await self._restore_container_g1()
            self._g1_snapshot_stale = False
        cgr_ifc = None
        cgr_argmax = None
        with tempfile.TemporaryDirectory(prefix="wm-cgr-") as cgr_tmp:
            for idx, target in enumerate(check_targets):
                tp = Path(target)
                low = tp.name.lower()
                if not low.endswith((".ifc", ".xlsx", ".xlsm", ".zip")):
                    continue
                if not tp.exists():
                    try:
                        raw_bytes = await self.session.read_file(self.path(str(target)))
                    except (taskbridge.TaskError, RuntimeError, ValueError, OSError):
                        continue
                    if not raw_bytes:
                        continue
                    tp = Path(cgr_tmp) / f"{idx}_{tp.name}"
                    tp.write_bytes(raw_bytes if isinstance(raw_bytes, bytes) else raw_bytes.encode("utf-8"))
                if low.endswith(".ifc") and cgr_ifc is None:
                    rep = check_ifc_aabbs(tp, tol_mm=2.0, top_k=5, mep_vertical_gap_mm=300.0)
                    if not rep.ok:
                        cgr_ifc = rep
                elif low.endswith((".xlsx", ".xlsm", ".zip")) and cgr_argmax is None:
                    rep_a = check_workbook_argmax(tp)
                    if not rep_a.ok:
                        cgr_argmax = rep_a
        if (cgr_ifc is not None) or (cgr_argmax is not None):
            self._last_cgr_counterexample = format_cgr_counterexample(
                ifc_report=cgr_ifc,
                argmax_report=cgr_argmax,
            )
        elif ver.repair_directives or file_errors:
            self._last_cgr_counterexample = (
                "[CGR-ORACLE] Last G=0 failure: "
                + "; ".join((ver.repair_directives or file_errors)[:4])[:800]
            )
        self.waterfall.add_lesson(
            f"gate_fail_{self.turn_counter}",
            "; ".join(ver.repair_directives or file_errors)[:400],
            turn=self.turn_counter,
        )
        fail_payload: dict[str, Any] = {
            "G": 0,
            "score_breakdown": ver.score_breakdown.to_dict(),
            "repair_directives": ver.repair_directives,
            "file_errors": file_errors,
            "rolled_back_files": restored,
        }
        if reloop_report is not None and not reloop_report.passed:
            fail_payload["reloop_deltas"] = [m.to_dict() for m in reloop_report.mismatches]
        if cegis_decision.rolled_back:
            fail_payload["cegis_rollback"] = {
                "reason": cegis_decision.reason,
                "best_tuple": cegis_decision.best_tuple,
                "current_tuple": cegis_decision.current_tuple,
            }
        if constraints:
            iis_rep = extract_iis_unsat_core(constraints, variables=(deliverable or {}).get("quantities"))
            if not iis_rep.feasible:
                fail_payload["iis_diagnostics"] = iis_rep.to_dict()
        if self._last_cgr_counterexample:
            fail_payload["cgr_counterexample"] = self._last_cgr_counterexample
        if ver_dict.get("domain_verification"):
            fail_payload["domain_verification"] = ver_dict["domain_verification"]
        if warnings_list:
            fail_payload["warnings"] = warnings_list
        if ver_dict.get("pin_audit"):
            fail_payload["pin_audit"] = ver_dict["pin_audit"]
        return json.dumps(fail_payload)

    async def optimize_objective(
        self,
        baseline_deliverable: dict[str, Any],
        candidates: list[dict[str, Any]],
        constraints: list[dict[str, Any]] | None = None,
        equations: list[dict[str, Any]] | None = None,
        expected_outputs: dict[str, Any] | None = None,
        objective: dict[str, Any] | None = None,
        deliverable_files: list[str] | None = None,
    ) -> str:
        spec = {
            "task_id": self.task_id,
            "required_fields": ["summary", "quantities", "claims"],
            "constraints": constraints or [],
            "equations": equations or [],
            "expected_outputs": expected_outputs or {},
            "objective": objective or {},
        }
        res = self.optimizer.optimize_candidates(
            task_spec=spec,
            baseline_deliverable=baseline_deliverable,
            candidates=candidates,
            pins=self.waterfall.list_pins(),
        )
        self.last_deliverable = res.best_deliverable
        self.last_verification = res.best_verification.to_dict()
        if res.best_score.G == 1 and deliverable_files:
            await self._snapshot_container_files(deliverable_files)
        return json.dumps({
            "baseline_g_feasible": res.baseline_g_feasible,
            "lexicographic_phase": res.lexicographic_phase,
            "lock_reason": res.lock_reason,
            "cgr_counterexample": self._last_cgr_counterexample if not res.baseline_g_feasible else None,
            "initial_score": res.initial_score.to_dict(),
            "best_score": res.best_score.to_dict(),
            "rollbacks_count": res.rollbacks_count,
            "steps": [s.to_dict() for s in res.steps],
            "best_deliverable": res.best_deliverable,
        })

    def unread(self) -> list[dict[str, Any]]:
        last = max((n for n, m in enumerate(self.messages) if m["role"] == "assistant"), default=0)
        return [m for m in self.messages[last:] if m["role"] == "tool"]

    async def compact(self, force: bool = False, target_tokens: int | None = None) -> bool:
        target = target_tokens if target_tokens is not None else self.compact_at()
        self.waterfall.compact(current_turn=self.turn_counter)
        evicted_imgs = evict_old_images(self.messages, max_active_images=self.max_active_images)
        if evicted_imgs:
            await self.session.log(f"context: evicted {evicted_imgs} old visual attachment(s)")
            self.prompt_tokens = self.estimate_prompt_tokens()
            if not force and self.prompt_tokens <= target:
                return True
        if self.turn_counter >= 15:
            prune_res = self.span_folder.prune_unused_spans(
                self.messages,
                current_turn=self.turn_counter,
                inplace=True,
            )
            if prune_res.get("pruned_turns"):
                await self.session.log(
                    f"context: HKUST pruned {len(prune_res['pruned_turns'])} unused turn(s) "
                    f"(-{prune_res['tokens_saved']} tok, kv_reuse={prune_res['kv_reuse_ratio']:.2f})"
                )
                self.prompt_tokens = self.estimate_prompt_tokens()
                if not force and self.prompt_tokens <= target:
                    return True
        unread = {id(m) for m in self.unread()}
        results = [(n, m) for n, m in enumerate(self.messages) if m["role"] == "tool"]
        cuts, size = [], max(self.estimate_prompt_tokens(), self.prompt_tokens)
        primary = results if force else results[:-KEEP_RECENT_RESULTS]
        for n, m in primary:
            if force and size <= target:
                break
            if len(m["content"]) > 600 and id(m) not in unread:
                size -= (len(m["content"]) - 400) // 4
                m["content"] = m["content"][:400] + "\n[... removed to save context; run the tool again if needed ...]"
                cuts.append(n)
        if size > target and not force and len(results) > 2:
            cut_set = set(cuts)
            for n, m in results[:-2]:
                if size <= target:
                    break
                if n in cut_set:
                    continue
                if len(m["content"]) > 600 and id(m) not in unread:
                    size -= (len(m["content"]) - 400) // 4
                    m["content"] = m["content"][:400] + "\n[... removed to save context; run the tool again if needed ...]"
                    cuts.append(n)
                    cut_set.add(n)
        if cuts:
            await self.session.log(f"context: cut {len(cuts)} old tool results")
            self.prompt_tokens = self.estimate_prompt_tokens()
            if not force or not self.context_window or self.prompt_tokens <= target:
                return True
        cut = len(self.messages) - 6
        while cut > 3 and self.messages[cut]["role"] == "tool":
            cut -= 1
        if cut < 10:
            return bool(cuts)
        notes: Reply | None = None
        summary_msgs = self.messages[:cut] + [{"role": "user", "content": SUMMARY_PROMPT}]
        waits = iter(self._retry_waits()[:2])
        while True:
            try:
                notes = await self.stream(summary_msgs, "none", self.finish_margin)
                if notes.finish is None or notes.finish == "error":
                    raise StreamCut("compaction summary stream ended without finish_reason")
                break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._is_retryable_exception(exc):
                    wait = next(waits, None)
                    left = self.session.time_left()
                    if wait is not None and (left is None or left - wait >= self.finish_margin):
                        sleep_res = self._sleep(wait)
                        if inspect.isawaitable(sleep_res):
                            await sleep_res
                        continue
                await self.session.log(f"context: notes failed ({str(exc)[:200] or 'out of time'})")
                return bool(cuts)
        await self.report(notes)
        if notes.finish is None:
            return bool(cuts)
        text = visible(notes.text)
        if not text:
            return bool(cuts)
        if notes.finish == "length":
            text += "\n[the notes were cut off at the output limit]"
        pins_block = self.waterfall.render_prompt_context()
        summary_msg = (
            "Your notes on the work so far (earlier turns were removed to save context):\n"
            + text
            + (f"\n\n{pins_block}" if pins_block else "")
        )
        self.messages = self.messages[:2] + [{"role": "user", "content": summary_msg}] + self.messages[cut:]
        await self.session.log(f"context: replaced {cut - 2} messages with notes + Crystal Waterfall pins")
        self.prompt_tokens = self.estimate_prompt_tokens()
        return True

    def cut_unread(self) -> bool:
        unread = [m for m in self.unread() if len(m["content"]) > 2 * UNREAD_KEEP]
        if not unread:
            return False
        share = None
        if self.context_window:
            rest = self.estimate_prompt_tokens() - sum(len(m["content"]) for m in unread) // 4
            share = (self.compact_at() - rest) * 4 // len(unread)
        for m in unread:
            size = len(m["content"])
            keep = size // 2 if share is None or share >= size - 100 else share
            m["content"] = clip(m["content"], max(UNREAD_KEEP, keep))
        self.prompt_tokens = self.estimate_prompt_tokens()
        return True


async def solve(session: taskbridge.Session) -> str:
    """Entrypoint invoked by `taskbridge.run(solve)` for each evaluator WebSocket task."""
    print(
        f"task: workdir {session.workdir}, model {os.environ.get('MODEL_NAME', MODEL)}, "
        f"{len(session.mcp_servers)} MCP server(s)",
        file=sys.stderr,
    )
    return await Agent(session).run()


if __name__ == "__main__":
    validate_zdr_runtime()
    taskbridge.run(solve)
