# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for non-Vertex, zero-Claude Gemini judge pipeline ($0)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest

from scripts import gemini_judge_pipeline as gjp

REAL_PLE_REPO = Path.home() / "Desktop" / "front burner" / "repos" / "google-research-ple"


def test_valid_ai_studio_gemini_judge_config() -> None:
    resolved, errors = gjp.validate_gemini_judge_config({
        "GEMINI_API_KEY": "test-non-vertex-key",
        "JUDGE_BASE_URL": gjp.GEMINI_OPENAI_BASE_URL,
        "JUDGE_MODEL": "gemini-4-hydrogen",
    })
    assert errors == []
    assert resolved["JUDGE_BASE_URL"] == "https://generativelanguage.googleapis.com/v1beta/openai"
    assert resolved["JUDGE_MODEL"] == "gemini-4-hydrogen"
    assert resolved["JUDGE_API_KEY"] == "test-non-vertex-key"


def test_blocks_vertex_proxy_claude_and_anthropic_paths() -> None:
    # Vertex project + MODEL_PROXY_URL must fail closed
    _, errors = gjp.validate_gemini_judge_config({
        "VERTEXAI_PROJECT": "my-gcp-project",
        "MODEL_PROXY_URL": "http://localhost:4000",
        "JUDGE_MODEL": "claude-opus-5-5",
        "JUDGE_API_KEY": "sk-ant-fake",
    })
    joined = "\n".join(errors)
    assert "VERTEXAI_PROJECT" in joined
    assert "MODEL_PROXY_URL" in joined
    assert "forbidden judge model" in joined
    assert "Anthropic key" in joined

    # aiplatform.googleapis.com endpoint must fail closed
    _, host_errors = gjp.validate_gemini_judge_config({
        "JUDGE_BASE_URL": "https://us-central1-aiplatform.googleapis.com/v1/openai",
        "JUDGE_MODEL": "gemini-4-hydrogen",
        "JUDGE_API_KEY": "test-key",
    })
    assert any("forbidden judge host" in e for e in host_errors)

    # /chat/completions suffix must be rejected
    _, path_errors = gjp.validate_gemini_judge_config({
        "JUDGE_BASE_URL": gjp.GEMINI_OPENAI_BASE_URL + "/chat/completions",
        "JUDGE_MODEL": "gemini-4-hydrogen",
        "JUDGE_API_KEY": "test-key",
    })
    assert any("without /chat/completions" in e for e in path_errors)


def test_build_sanitized_env_strips_vertex_and_proxy() -> None:
    base = {
        "PATH": "/usr/bin",
        "VERTEXAI_PROJECT": "secret-proj",
        "GOOGLE_APPLICATION_CREDENTIALS": "/tmp/adc.json",
        "MODEL_PROXY_URL": "http://localhost:4000",
        "MODEL_PROXY_KEY": "proxy-secret",
        "ANTHROPIC_API_KEY": "sk-ant-x",
    }
    resolved, errors = gjp.validate_gemini_judge_config({
        "GEMINI_API_KEY": "ai-studio-key",
        "JUDGE_MODEL": "gemini-4-neon",
    })
    assert errors == []
    clean = gjp.build_sanitized_env(base, resolved)
    for stripped in gjp.STRIPPED_ENV_KEYS:
        assert stripped not in clean
    assert clean["JUDGE_BASE_URL"] == gjp.GEMINI_OPENAI_BASE_URL
    assert clean["JUDGE_MODEL"] == "gemini-4-neon"
    assert clean["JUDGE_API_KEY"] == "ai-studio-key"
    assert clean["GOOGLE_GEMINI_BASE_URL"] == gjp.GEMINI_NATIVE_BASE_URL


def test_offline_mock_transport_smoke_rubric_and_checks_judge() -> None:
    res = gjp.run_mock_transport_smoke("gemini-4-hydrogen")
    assert res["ok"] is True
    assert res["vertex_calls"] == 0
    assert res["claude_calls"] == 0
    assert res["rubric_status"] == 200
    assert res["checks_judge_status"] == 200
    assert res["auth_headers_ok"] is True
    assert res["no_judge_suffix"] is True


def test_load_env_file_does_not_leak_vertex_local_env(tmp_path: Path) -> None:
    env_file = tmp_path / "vertex.env"
    env_file.write_text(
        "VERTEXAI_PROJECT=proj-1\nMODEL_PROXY_URL=http://localhost:4000\nMODEL_PROXY_KEY=k\n",
        encoding="utf-8",
    )
    vals = gjp.load_env_file(env_file)
    _, errors = gjp.validate_gemini_judge_config(vals)
    assert any("VERTEXAI_PROJECT" in e for e in errors)
    assert any("MODEL_PROXY_URL" in e for e in errors)


@pytest.mark.skipif(
    not (REAL_PLE_REPO / "eval" / "run.py").is_file(),
    reason="Sibling google-research-ple repo absent",
)
def test_parity_with_real_eval_run_judge_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    # Import kit + eval/run.py without invoking Harbor, Docker, or any network call.
    monkeypatch.syspath_prepend(str(REAL_PLE_REPO))
    spec = importlib.util.spec_from_file_location("ple_eval_run", REAL_PLE_REPO / "eval" / "run.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ple_eval_run"] = mod
    try:
        try:
            spec.loader.exec_module(mod)
        except ModuleNotFoundError as exc:
            pytest.skip(f"eval/run.py optional dep missing in pytest env: {exc}")

        resolved, errors = gjp.validate_gemini_judge_config({
            "GEMINI_API_KEY": "dummy-key",
            "JUDGE_BASE_URL": gjp.GEMINI_OPENAI_BASE_URL,
            "JUDGE_MODEL": "gemini-4-hydrogen",
        })
        assert errors == []
        clean = gjp.build_sanitized_env({"PATH": "/usr/bin"}, resolved)

        judge = mod.judge_env(clean, own=None)
        assert judge["JUDGE_BASE_URL"] == gjp.GEMINI_OPENAI_BASE_URL
        assert judge["JUDGE_MODEL"] == "gemini-4-hydrogen"
        assert judge.get("from") is None
        assert mod.judge_problem(judge) is None

        container_env, allowed_host = mod.judge_in_containers(judge, darwin=False)
        assert allowed_host == "generativelanguage.googleapis.com"
        assert container_env["JUDGE_MODEL"] == "gemini-4-hydrogen"  # no -judge suffix
        assert container_env["JUDGE_BASE_URL"] == gjp.GEMINI_OPENAI_BASE_URL
    finally:
        sys.modules.pop("ple_eval_run", None)


def test_local_mode_allows_ollama_and_docker_bridge_and_blocks_forbidden() -> None:
    # Ollama loopback
    resolved, errors = gjp.validate_gemini_judge_config(
        {
            "JUDGE_BASE_URL": "http://127.0.0.1:11434/v1",
            "JUDGE_MODEL": "wm-judge-fast",
        },
        mode="local",
    )
    assert errors == []
    assert resolved["JUDGE_BASE_URL"] == "http://127.0.0.1:11434/v1"
    assert resolved["JUDGE_MODEL"] == "wm-judge-fast"

    # Docker bridge IP
    _, bridge_errors = gjp.validate_gemini_judge_config(
        {
            "JUDGE_BASE_URL": "http://172.17.0.1:11434/v1",
            "JUDGE_MODEL": "gemma3:1b",
        },
        mode="local",
    )
    assert bridge_errors == []

    # Public host must fail in --mode local
    _, public_errors = gjp.validate_gemini_judge_config(
        {
            "JUDGE_BASE_URL": "https://example.com/v1",
            "JUDGE_MODEL": "wm-judge-fast",
        },
        mode="local",
    )
    assert any("loopback or private IP" in e for e in public_errors)

    # Forbidden models/hosts/vars still fail closed in --mode local
    _, policy_errors = gjp.validate_gemini_judge_config(
        {
            "VERTEXAI_PROJECT": "proj",
            "MODEL_PROXY_URL": "http://127.0.0.1:4000",
            "JUDGE_BASE_URL": "http://127.0.0.1:11434/v1",
            "JUDGE_MODEL": "claude-opus-5-5",
        },
        mode="local",
    )
    joined = "\n".join(policy_errors)
    assert "VERTEXAI_PROJECT" in joined
    assert "MODEL_PROXY_URL" in joined
    assert "forbidden judge model" in joined


def test_local_mode_sanitized_env_commands_and_smoke() -> None:
    resolved, errors = gjp.validate_gemini_judge_config(
        {
            "JUDGE_BASE_URL": "http://127.0.0.1:11434/v1",
            "JUDGE_MODEL": "wm-judge-fast",
        },
        mode="local",
    )
    assert errors == []
    clean = gjp.build_sanitized_env({"PATH": "/usr/bin", "VERTEXAI_PROJECT": "x"}, resolved, mode="local")
    assert "VERTEXAI_PROJECT" not in clean
    assert "GOOGLE_GEMINI_BASE_URL" not in clean
    assert clean["JUDGE_BASE_URL"] == "http://127.0.0.1:11434/v1"

    cmds = gjp.build_eval_commands(
        entry_dir=Path("/tmp/entry"),
        env_file=Path("/tmp/local.env"),
        mode="local",
        judge_model="wm-judge-fast",
    )
    assert "http://127.0.0.1:11434/v1" in cmds["eval_run"]
    assert "wm-judge-fast" in cmds["eval_run"]

    smoke = gjp.run_mock_transport_smoke("wm-judge-fast", mode="local")
    assert smoke["ok"] is True
    assert smoke["mode"] == "offline_mock_0usd_local"
