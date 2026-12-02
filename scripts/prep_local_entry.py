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

"""Stage an ephemeral local/Colab `openai-compatible/` submission outside git.

Copies the current harness into an ephemeral staging directory (default:
`/tmp/ple-local-entry`), swaps the staged `submission.yaml` to
`model_api: openai-compatible/<model>` + `model_base_url: https://llm.example.org/v1`
+ `MAX_TURNS`, and leaves the real repository's `submission.yaml` untouched for
the official Google-sponsored competition submission (`google-cloud/gemini-4-hydrogen`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import shutil
import sys
from typing import Any

DEFAULT_OUT_DIR = Path("/tmp/ple-local-entry")
DEFAULT_MODEL = "google/gemma-4-26b-a4b-it"
DEFAULT_BASE_URL = "https://llm.example.org/v1"

IGNORE_DIR_NAMES = frozenset({
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "runs",
    "dev_tasks",
    "artifacts",
})

IGNORE_FILE_PREFIXES = (".env",)
IGNORE_FILE_SUFFIXES = (".pyc", ".pyo", ".key", ".pem")


def _load_submission_yaml(path: Path) -> dict[str, Any]:
    """Load `submission.yaml` with PyYAML when available or stdlib fallback."""
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text)
        if not isinstance(loaded, dict):
            raise ValueError("submission.yaml must be a YAML mapping")
        return dict(loaded)
    except ImportError:
        return _parse_simple_submission_yaml(text)


def _unquote_yaml_scalar(raw: str) -> str:
    val = raw.strip()
    if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
        return val[1:-1]
    return val


def _parse_simple_submission_yaml(text: str) -> dict[str, Any]:
    """Minimal fallback parser for the repo's submission.yaml layout."""
    data: dict[str, Any] = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        if ":" not in line:
            i += 1
            continue
        key, rest = line.split(":", 1)
        key = key.strip()
        rest_s = rest.strip()
        if key == "env" and not rest_s:
            env_map: dict[str, str] = {}
            i += 1
            while i < len(lines) and (lines[i].startswith("  ") or not lines[i].strip()):
                sub = lines[i].strip()
                if sub and not sub.startswith("#") and ":" in sub:
                    ek, ev = sub.split(":", 1)
                    env_map[ek.strip()] = _unquote_yaml_scalar(ev)
                i += 1
            data["env"] = env_map
            continue
        if rest_s in (">-", "|", ">", "|-"):
            folded: list[str] = []
            i += 1
            while i < len(lines) and (lines[i].startswith("  ") or not lines[i].strip()):
                if lines[i].strip():
                    folded.append(lines[i].strip())
                i += 1
            data[key] = " ".join(folded)
            continue
        data[key] = _unquote_yaml_scalar(rest_s)
        i += 1
    return data


def _format_submission_yaml(data: dict[str, Any]) -> str:
    """Serialize submission dict to clean YAML complying with `kit/spec.py`."""
    lines: list[str] = []
    for key in ("name", "model_api", "model_base_url", "install", "serve"):
        if key not in data or data[key] is None:
            continue
        val = str(data[key]).strip()
        if key == "install" and "\n" not in val and len(val) > 72 and " && " in val:
            parts = val.split(" && ")
            lines.append("install: >-")
            lines.append(f"  {parts[0]}")
            for part in parts[1:]:
                lines.append(f"  && {part}")
        else:
            lines.append(f"{key}: {val}")

    env = data.get("env")
    if isinstance(env, dict) and env:
        lines.append("env:")
        for ek, ev in env.items():
            # kit/spec.py requires every env value to be a quoted single-line string.
            lines.append(f"  {ek}: {json.dumps(str(ev))}")

    return "\n".join(lines) + "\n"


def _is_within(child: Path, parent: Path) -> bool:
    """Return True if `child` is equal to or nested inside `parent`."""
    c_res = child.resolve()
    p_res = parent.resolve()
    return c_res == p_res or p_res in c_res.parents


def _ignore_filter(directory: str, names: list[str]) -> set[str]:
    """`shutil.copytree` ignore callback excluding git, caches, and secrets."""
    ignored: set[str] = set()
    dir_path = Path(directory)
    for name in names:
        full = dir_path / name
        if name in IGNORE_DIR_NAMES or name.endswith(".egg-info"):
            ignored.add(name)
        elif full.is_file() and (
            name.startswith(IGNORE_FILE_PREFIXES) or name.endswith(IGNORE_FILE_SUFFIXES)
        ):
            ignored.add(name)
    return ignored


def stage_local_entry(
    source_dir: Path,
    out_dir: Path = DEFAULT_OUT_DIR,
    model: str = DEFAULT_MODEL,
    model_base_url: str = DEFAULT_BASE_URL,
    max_turns: int | None = None,
    compact_at_tokens: int | None = None,
    max_output_tokens: int | None = None,
) -> Path:
    """Copy harness to `out_dir` and rewrite staged `submission.yaml` for local runs."""
    src_resolved = source_dir.resolve()
    out_resolved = out_dir.resolve()
    if _is_within(out_resolved, src_resolved):
        raise ValueError(
            f"Staging directory {out_resolved} must be outside repository {src_resolved}"
        )

    sub_path = src_resolved / "submission.yaml"
    if not sub_path.is_file():
        raise FileNotFoundError(f"Missing submission.yaml in {src_resolved}")

    data = _load_submission_yaml(sub_path)
    clean_model = model.strip()
    if clean_model.startswith("openai-compatible/"):
        clean_model = clean_model.split("/", 1)[1]
    if not clean_model:
        raise ValueError("Model name must not be empty")

    data["model_api"] = f"openai-compatible/{clean_model}"
    data["model_base_url"] = model_base_url.strip()

    env = dict(data.get("env") or {})
    if max_turns is not None:
        env["MAX_TURNS"] = str(max_turns)
    else:
        env.setdefault("MAX_TURNS", "100")
    if compact_at_tokens is not None:
        env["COMPACT_AT_TOKENS"] = str(compact_at_tokens)
    if max_output_tokens is not None:
        env["MAX_OUTPUT_TOKENS"] = str(max_output_tokens)
    data["env"] = env

    if out_resolved.exists():
        shutil.rmtree(out_resolved)
    shutil.copytree(src_resolved, out_resolved, ignore=_ignore_filter)

    staged_sub = out_resolved / "submission.yaml"
    staged_sub.write_text(_format_submission_yaml(data), encoding="utf-8")
    return out_resolved


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for prep_local_entry.py."""
    parser = argparse.ArgumentParser(
        description="Stage an ephemeral openai-compatible/ PLE entry outside the git repo."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Source harness directory (default: repo root)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Ephemeral staging directory outside git repo (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Model ID served by vLLM/Ollama after openai-compatible/ (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--model-base-url",
        default=DEFAULT_BASE_URL,
        help=f"Placeholder HTTPS DNS base URL for submission.yaml (default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Set env.MAX_TURNS in staged submission.yaml (default: keep source MAX_TURNS)",
    )
    parser.add_argument(
        "--compact-at-tokens",
        type=int,
        default=None,
        help="Optional override for env.COMPACT_AT_TOKENS in staged submission.yaml",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help="Optional override for env.MAX_OUTPUT_TOKENS in staged submission.yaml",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args(argv)
    staged = stage_local_entry(
        source_dir=args.source,
        out_dir=args.out,
        model=args.model,
        model_base_url=args.model_base_url,
        max_turns=args.max_turns,
        compact_at_tokens=args.compact_at_tokens,
        max_output_tokens=args.max_output_tokens,
    )
    print(f"Staged local entry at: {staged}")
    print(f"Source submission.yaml untouched: {args.source.resolve() / 'submission.yaml'}")
    print("\nNext commands (from google-research-ple):")
    print(f"  uv run python -m kit validate {shlex.quote(str(staged))}")
    print(
        f"  uv run python eval/run.py {shlex.quote(str(staged))} "
        "--env-file local.env --model-base-url http://localhost:4000/v1"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
