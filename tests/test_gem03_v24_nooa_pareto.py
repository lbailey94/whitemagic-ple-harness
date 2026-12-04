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

"""Tests for PLE v2.4: NOOA span folding, HKUST unused-lesson pruning, Pareto step routing, and AutoFA miner."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import pytest

import serve
import taskbridge
from harness.config import HarnessConfig
from harness.nooa_folding import (
    SpanFoldingManager,
    estimate_messages_tokens,
    fold_span,
    simulate_turn22_cliff_ab,
)
from harness.router import ParetoRouter, classify_step_mode
from scripts.autofa_trace_miner import mine_failure_taxonomy, render_taxonomy_markdown


def _make_turn(turn: int, *, kind: str = "scratch") -> list[dict[str, Any]]:
    cid = f"call_{turn}"
    if kind == "scratch":
        return [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": cid,
                        "type": "function",
                        "function": {"name": "bash", "arguments": json.dumps({"command": f"ls -la scratch_{turn}.log"})},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": cid,
                "content": f"scratch_probe_{turn} " + ("unreferenced_row=0\n" * 45),
            },
        ]
    if kind == "deliverable":
        return [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": "output/design.json", "content": '{"f_c": 35.0}'}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": cid,
                "content": "wrote output/design.json (f_c=35.0 MPa, L_span=6.0 m)",
            },
        ]
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": "python3 output/solve.py"})},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": cid,
            "content": "verified output/design.json -> output/solution.py G=1",
        },
    ]


def test_nooa_fold_span_preserves_prefix_and_suffix_and_drops_unused() -> None:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "Immutable system prompt."},
        {"role": "user", "content": "Produce output/design.json and output/solution.py."},
    ]
    msgs.extend(_make_turn(1, kind="scratch"))
    msgs.extend(_make_turn(2, kind="scratch"))
    msgs.extend(_make_turn(3, kind="deliverable"))
    msgs.extend(_make_turn(4, kind="scratch"))
    msgs.extend(_make_turn(5, kind="verify"))
    msgs.extend(_make_turn(6, kind="verify"))

    res = fold_span(
        msgs,
        start_turn=1,
        end_turn=4,
        summary_pin="Created output/design.json with f_c=35.0 MPa, L_span=6.0 m.",
        drop_unused=True,
    )
    folded = res["messages"]

    assert res["ok"] is True
    assert res["tokens_after"] < res["tokens_before"]
    assert res["suffix_preserved_ratio"] == 1.0
    assert res["kv_reuse_ratio"] > 0.70
    # Turn 0 prefix verbatim
    assert folded[0] == msgs[0]
    assert folded[1] == msgs[1]
    # Untouched suffix (turns 5 & 6 = last 4 messages) verbatim
    assert folded[-4:] == msgs[-4:]
    # Scratch turns 1, 2, 4 dropped; deliverable turn 3 kept in summary
    assert set(res["dropped_unused_turns"]) == {1, 2, 4}
    assert 3 in res["kept_referenced_turns"]
    assert "[NOOA_FOLDED_SPAN turns=1..4]" in folded[2]["content"]
    assert "output/design.json" in folded[2]["content"]

    # Sequential fold over turns 5..5 preserves turn numbering and keeps turn 6 intact
    res2 = fold_span(
        folded,
        start_turn=5,
        end_turn=5,
        summary_pin="Initial verify run passed G=1.",
        drop_unused=True,
    )
    assert res2["ok"] is True
    assert res2["folded_turns"] == [5]
    assert res2["messages"][-2:] == msgs[-2:]


def test_hkust_prune_unused_spans_turn15_plus_deletes_unreferenced_turns() -> None:
    manager = SpanFoldingManager(prune_turn_threshold=15)
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "System prompt."},
        {"role": "user", "content": "Task prompt."},
    ]
    for t in range(1, 18):
        kind = "deliverable" if t == 6 else ("verify" if t >= 15 else "scratch")
        msgs.extend(_make_turn(t, kind=kind))

    # Below Turn 15: does not trigger
    pre_res = manager.prune_unused_spans(msgs, current_turn=10)
    assert pre_res["triggered"] is False
    assert pre_res["tokens_saved"] == 0

    # At Turn 17 (>= 15): deletes unreferenced scratch turns outright without re-summarizing
    post_res = manager.prune_unused_spans(msgs, current_turn=17, keep_recent_turns=3)
    assert post_res["triggered"] is True
    assert post_res["tokens_saved"] > 0
    assert len(post_res["pruned_turns"]) >= 10
    assert 6 in post_res["kept_turns"]
    assert post_res["suffix_preserved_ratio"] == 1.0
    # Ensure no rolling summary message was synthesized
    assert not any("Rolling notes" in str(m.get("content", "")) for m in post_res["messages"])
    # Tool call pairing check: every tool message is immediately preceded by an assistant or tool message
    out_msgs = post_res["messages"]
    for idx, m in enumerate(out_msgs):
        if m.get("role") == "tool":
            assert idx > 0 and out_msgs[idx - 1].get("role") in ("assistant", "tool")


def test_turn22_cliff_ab_simulation_32k_budget() -> None:
    ab = simulate_turn22_cliff_ab(context_budget=32_768, total_turns=24)
    assert ab["budget_tokens"] == 32_768
    passive = ab["passive_rolling"]
    nooa = ab["nooa_hkust"]

    assert passive["cliff_hit"] is True
    assert passive["headroom_tokens"] < ab["min_output_reserve"]
    assert passive["survived_turns"] < 24

    assert nooa["cliff_hit"] is False
    assert nooa["survived_turns"] == 24
    assert nooa["headroom_tokens"] > 10_000
    assert nooa["suffix_kv_reuse_pct"] > 90.0
    assert nooa["pruned_unused_turns"] > 0
    assert ab["peak_token_reduction_pct"] >= 30.0


@pytest.mark.asyncio
async def test_serve_fold_span_tool_and_turn15_pruning(tmp_path: Path) -> None:
    tool_names = {t["function"]["name"] for t in serve.TOOLS}
    assert "fold_span" in tool_names

    class _DummySession:
        session_id = "test-v24-sess"
        task = {"session": "test-v24-sess"}
        instruction = "Build output/solution.py."
        workdir = str(tmp_path)
        limits = {"agent_timeout_sec": 600}
        mcp_servers: list[Any] = []
        final_message = ""

        def time_left(self) -> float:
            return 500.0

        async def log(self, text: str) -> None:
            return None

    fake_client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace()))
    agent = serve.Agent(
        _DummySession(),  # type: ignore[arg-type]
        client=fake_client,
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "state",
        compact_at_tokens=1_500,
    )
    agent.messages = [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "User"},
    ]
    for t in range(1, 17):
        kind = "deliverable" if t == 4 else ("verify" if t >= 15 else "scratch")
        agent.messages.extend(_make_turn(t, kind=kind))
    agent.turn_counter = 17

    # 1. Explicit model-callable fold_span via run_tool
    before_tokens = estimate_messages_tokens(agent.messages)
    out = json.loads(
        await agent.run_tool(
            "fold_span",
            {"start_turn": 1, "end_turn": 6, "summary_pin": "Design params saved in output/design.json."},
        )
    )
    assert out["ok"] is True
    assert out["tokens_after"] < before_tokens
    assert out["suffix_preserved_ratio"] == 1.0

    # 2. Turn-15+ compaction invokes HKUST prune_unused_spans
    agent.turn_counter = 16
    agent.compact_at_tokens = 1_200
    pre_compact = estimate_messages_tokens(agent.messages)
    did_compact = await agent.compact(force=False, target_tokens=pre_compact + 100)
    assert did_compact is True
    assert estimate_messages_tokens(agent.messages) < pre_compact


def test_pareto_classify_step_mode_and_router_integration() -> None:
    r_code_flag = classify_step_mode("Compute beam reactions", has_deterministic_script=True, estimated_tokens=4000)
    assert r_code_flag["mode"] == "plain_code_exec"
    assert r_code_flag["estimated_model_tokens"] == 0
    assert r_code_flag["relative_cost_multiplier"] == 0.0
    assert r_code_flag["estimated_waste_reduction_pct"] > 80.0
    assert r_code_flag["offload_to_local_code"] is True

    r_code_cue = classify_step_mode("Parse PDF schedules and run py_compile + pytest integrity check", estimated_tokens=3000)
    assert r_code_cue["mode"] == "plain_code_exec"
    assert r_code_cue["estimated_model_tokens"] == 0

    r_small = classify_step_mode("Summarize extracted table fields and format markdown report", estimated_tokens=2500)
    assert r_small["mode"] == "delegent_small"
    assert r_small["recommended_tier"] == "fast"
    assert 0.30 <= r_small["relative_cost_multiplier"] <= 0.50

    r_frontier = classify_step_mode(
        "Synthesize structural architecture trade-offs and reconcile multi-sheet physics conflict",
        estimated_tokens=18000,
    )
    assert r_frontier["mode"] == "frontier_judgment"
    assert r_frontier["recommended_tier"] == "frontier"
    assert r_frontier["relative_cost_multiplier"] == 1.0

    cfg = HarnessConfig.default_mock_config()
    router = ParetoRouter(cfg)
    d_local = router.route_step("t1", "Run deterministic checksum verification", has_deterministic_script=True)
    assert d_local["mode"] == "plain_code_exec"
    assert d_local["estimated_cost_usd"] == 0.0
    assert router.total_spend_usd == 0.0

    d_fast = router.route_step("t1", "Format markdown summary of extracted values", estimated_tokens=1500)
    assert d_fast["mode"] == "delegent_small"
    assert d_fast["endpoint_name"] == "fast-mock"

    d_front = router.route_step("t1", "Adversarial verification of physics synthesis", estimated_tokens=4000)
    assert d_front["mode"] == "frontier_judgment"
    assert d_front["endpoint_name"] == "frontier-mock"


def test_autofa_trace_miner_clusters_and_markdown(tmp_path: Path) -> None:
    trace_dir = tmp_path / "traces"
    trace_dir.mkdir()

    (trace_dir / "sim_ledger.jsonl").write_text(
        "\n".join([
            json.dumps({"event": "tool_failure", "error": "ModuleNotFoundError: No module named 'pandas'", "tool": "bash"}),
            json.dumps({"event": "experiment", "status": "discarded", "observed_outcome": "PLE_V22_COMPACT_STARVATION hit 30.7k / 32.7k cliff"}),
            json.dumps({"event": "experiment", "status": "discarded", "observed_outcome": "PLE_V22_STUB_XLSX_AND_TURN100 placeholder stubs 9/9"}),
        ]) + "\n",
        encoding="utf-8",
    )
    (trace_dir / "results.json").write_text(
        json.dumps({"tasks": [{"id": "roof-deck-design", "score": 0.0, "status": "ok"}]}),
        encoding="utf-8",
    )
    (trace_dir / "trial.log").write_text(
        "Error response from daemon: Could not find the file /filesystem/output/submission.zip\n"
        "SyntaxError: unexpected character after line continuation character\n"
        "[... 12000 characters cut ...]\n",
        encoding="utf-8",
    )
    (trace_dir / "trajectory.json").write_text(
        json.dumps({
            "steps": [
                {"step_id": 22, "source": "agent", "message": "done after 23 requests; all_satisfied: false; read_pdf miss"},
            ]
        }),
        encoding="utf-8",
    )

    report = mine_failure_taxonomy(scan_paths=[trace_dir])
    assert report["autofa_compatible"] is True
    assert report["files_scanned"] == 4
    assert report["total_failure_events"] >= 5

    by_id = {c["cluster_id"]: c for c in report["clusters"]}
    assert by_id["context_cliff_32k"]["count"] >= 1
    assert by_id["turn_cutoff_hallucination"]["count"] >= 1
    assert by_id["stub_deliverable"]["count"] >= 1
    assert by_id["pdf_dxf_parse_miss"]["count"] >= 1
    assert by_id["atomic_edit_abort"]["count"] >= 1
    assert by_id["output_spill"]["count"] >= 1
    assert by_id["exec_runtime_error"]["count"] >= 1
    assert by_id["context_cliff_32k"]["evidence_pointers"]
    assert "NOOA" in by_id["context_cliff_32k"]["v24_fix_mapping"]

    md = render_taxonomy_markdown(report)
    assert "AutoFA Failure Taxonomy" in md
    assert "Turn-22 Cliff A/B Simulation" in md
    assert "32,768" in md
