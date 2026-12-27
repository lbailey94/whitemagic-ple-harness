"""Unit and regression tests for v2.12 serve.py early-verify & post-checkpoint invalidation guards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import serve
from tests.test_protocol import _text_turn
from tests.test_v210_serve_guards import _FlakyClient, _make_local_session


def _make_session(workdir: Path, instruction: str) -> Any:
    session = _make_local_session(workdir, instruction)
    orig_write = session.write_file

    async def _sized_write(cpath: str, data: bytes | str, append: bool = False) -> int:
        await orig_write(cpath, data, append=append)
        return Path(cpath).stat().st_size

    session.write_file = _sized_write
    return session


def _sample_deliverable(summary: str = "Valid design") -> dict[str, Any]:
    return {
        "summary": summary,
        "quantities": {"cost": {"value": 100.0, "unit": "USD"}},
        "claims": [{"id": "C1", "clause": "ASCE", "metric_key": "cost", "value": 100.0, "unit": "USD"}],
    }


# ---------------------------------------------------------------------------
# (a) Auto-run _run_domain_verifier by turn 75 when verify_and_checkpoint unused
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_turn75_auto_runs_domain_verifier_feeds_failures_and_avoids_duplicates(
    tmp_path: Path,
) -> None:
    workdir = tmp_path / "ws_t75_fail"
    (workdir / "output").mkdir(parents=True)
    report_path = workdir / "output" / "report.json"
    report_path.write_text('{"ok": false}\n', encoding="utf-8")

    session = _make_session(workdir, "Produce output/report.json and verify it.")
    agent = serve.Agent(
        session,
        client=object(),
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "st_t75_fail",
        max_turns=100,
    )

    calls: list[dict[str, Any]] = []

    def fake_verify_domain(root_arg: Path, **kwargs: Any) -> dict[str, Any]:
        calls.append({"root": str(root_arg), **kwargs})
        return {
            "matched": True,
            "task_id": agent.task_id,
            "domain": "structural",
            "grading": "deterministic",
            "passed": False,
            "score_estimate": 0.25,
            "checks": [{"id": "H05", "passed": False}],
            "blocking_errors": ["H05 chord check failed on S05", "S06 grid 164 ft unstated"],
            "repair_directives": ["Populate H05 L/d chord rows and state SCR-N grid 164 ft."],
            "governing_standards": ["ASCE 7-22"],
        }

    agent.verifier.verify_domain = fake_verify_domain  # type: ignore[method-assign]

    # Turn 65 & 70 only inject steering without running _run_domain_verifier
    agent.turn_counter = 65
    await agent._maybe_inject_pacing(left=None, initial_budget=None)
    assert len(calls) == 0

    agent.messages.clear()
    agent.turn_counter = 70
    await agent._maybe_inject_pacing(left=None, initial_budget=None)
    assert len(calls) == 0

    # Turn 75 auto-runs _run_domain_verifier once and feeds failures back clearly
    agent.messages.clear()
    agent.turn_counter = 75
    await agent._maybe_inject_pacing(left=None, initial_budget=None)
    assert len(calls) == 1
    assert any("report.json" in str(p) for p in (calls[0].get("deliverable_paths") or []))

    t75_msg = "\n".join(str(m.get("content", "")) for m in agent.messages)
    assert "[EARLY-VERIFY-GATE]" in t75_msg
    assert "[DOMAIN-VERIFIER]" in t75_msg
    assert "H05 chord check failed on S05" in t75_msg
    assert "S06 grid 164 ft unstated" in t75_msg
    assert "Populate H05 L/d chord rows" in t75_msg
    assert "verify_and_checkpoint()" in t75_msg

    # Subsequent turns (>= 76) must NOT duplicate the turn-75 auto-run
    agent.messages.clear()
    agent.turn_counter = 76
    await agent._maybe_inject_pacing(left=None, initial_budget=None)
    agent.turn_counter = 80
    await agent._maybe_inject_pacing(left=None, initial_budget=None)
    assert len(calls) == 1
    assert "[DOMAIN-VERIFIER]" not in "\n".join(str(m.get("content", "")) for m in agent.messages)


@pytest.mark.asyncio
async def test_turn75_auto_domain_verifier_skips_when_checkpointed_and_handles_pass(
    tmp_path: Path,
) -> None:
    workdir = tmp_path / "ws_t75_pass"
    (workdir / "output").mkdir(parents=True)
    report_path = workdir / "output" / "report.json"
    report_path.write_text('{"ok": true}\n', encoding="utf-8")
    session = _make_session(workdir, "Produce output/report.json and verify it.")

    # 1. If verify_and_checkpoint was already called on disk, turn 75 does not auto-run
    agent_ckpt = serve.Agent(
        session,
        client=object(),
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "st_ckpt",
        max_turns=100,
    )
    ckpt_calls = 0

    def fake_verify_ckpt(_root: Path, **_kwargs: Any) -> dict[str, Any]:
        nonlocal ckpt_calls
        ckpt_calls += 1
        return {"matched": True, "passed": True, "blocking_errors": [], "repair_directives": []}

    agent_ckpt.verifier.verify_domain = fake_verify_ckpt  # type: ignore[method-assign]
    agent_ckpt._verify_checkpoint_called = True
    agent_ckpt.turn_counter = 75
    await agent_ckpt._maybe_inject_pacing(left=None, initial_budget=None)
    assert ckpt_calls == 0

    # 2. If domain verifier passes at turn 75 without verify_and_checkpoint, steer to call it once
    agent_pass = serve.Agent(
        session,
        client=object(),
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "st_pass",
        max_turns=100,
    )
    pass_calls = 0

    def fake_verify_pass(_root: Path, **_kwargs: Any) -> dict[str, Any]:
        nonlocal pass_calls
        pass_calls += 1
        return {"matched": True, "passed": True, "blocking_errors": [], "repair_directives": []}

    agent_pass.verifier.verify_domain = fake_verify_pass  # type: ignore[method-assign]
    agent_pass.turn_counter = 75
    await agent_pass._maybe_inject_pacing(left=None, initial_budget=None)
    assert pass_calls == 1
    msg = "\n".join(str(m.get("content", "")) for m in agent_pass.messages)
    assert "PASSED" in msg
    assert "verify_and_checkpoint()" in msg

    agent_pass.turn_counter = 76
    await agent_pass._maybe_inject_pacing(left=None, initial_budget=None)
    assert pass_calls == 1


# ---------------------------------------------------------------------------
# (b) Post-checkpoint deliverable modifications invalidate G=1 & prevent stale restore
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_post_checkpoint_write_edit_bash_invalidates_g1_and_prevents_stale_restore(
    tmp_path: Path,
) -> None:
    workdir = tmp_path / "ws_inval"
    (workdir / "output").mkdir(parents=True)
    report_path = workdir / "output" / "report.json"
    v1_text = '{"version": 1}\n'
    report_path.write_text(v1_text, encoding="utf-8")

    session = _make_session(workdir, "Produce output/report.json and verify it.")
    finish_client = _FlakyClient([_text_turn("Finished with latest deliverable.")])
    agent = serve.Agent(
        session,
        client=finish_client,
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "st_inval",
        max_turns=100,
    )

    # Checkpoint v1 at G=1
    res1 = json.loads(
        await agent.verify_and_checkpoint(
            _sample_deliverable("v1"),
            deliverable_files=["output/report.json"],
        )
    )
    assert res1["G"] == 1
    assert agent._verified_g1_achieved is True
    assert agent.last_verification["score_breakdown"]["G"] == 1
    assert agent._g1_snapshot_stale is False
    assert str(report_path) in agent.g1_container_snapshot

    # 1) Post-checkpoint write_file invalidates G=1 and marks snapshot stale
    await agent.write_file("output/report.json", '{"version": 2}\n')
    assert agent._verified_g1_achieved is False
    assert agent.last_verification["score_breakdown"]["G"] == 0
    assert agent.last_verification["passed"] is False
    assert agent._g1_snapshot_stale is True

    # Re-checkpoint v2 -> G=1 restored cleanly
    res2 = json.loads(
        await agent.verify_and_checkpoint(
            _sample_deliverable("v2"),
            deliverable_files=["output/report.json"],
        )
    )
    assert res2["G"] == 1
    assert agent._verified_g1_achieved is True
    assert agent.last_verification["score_breakdown"]["G"] == 1
    assert agent._g1_snapshot_stale is False

    # 2) Post-checkpoint edit_file invalidates G=1
    edit_res = await agent.edit_file("output/report.json", '"version": 2', '"version": 3')
    assert "replaced 1 occurrence" in edit_res
    assert agent._verified_g1_achieved is False
    assert agent.last_verification["score_breakdown"]["G"] == 0
    assert agent._g1_snapshot_stale is True

    # Re-checkpoint v3 -> G=1 restored cleanly
    res3 = json.loads(
        await agent.verify_and_checkpoint(
            _sample_deliverable("v3"),
            deliverable_files=["output/report.json"],
        )
    )
    assert res3["G"] == 1
    assert agent._verified_g1_achieved is True
    assert agent._g1_snapshot_stale is False

    # 3) Read-only bash does NOT invalidate G=1
    ro_out = await agent.bash("cat output/report.json")
    assert '"version": 3' in ro_out
    assert agent._verified_g1_achieved is True
    assert agent.last_verification["score_breakdown"]["G"] == 1
    assert agent._g1_snapshot_stale is False

    # 4) Mutating bash modifies deliverable -> invalidates G=1 and prevents stale restore in finish()
    mut_out = await agent.bash(
        """python3 -c "import pathlib; pathlib.Path('output/report.json').write_text('{\\"version\\": 4}\\n')" """
    )
    assert "exit code 0" in mut_out
    assert agent._verified_g1_achieved is False
    assert agent.last_verification["score_breakdown"]["G"] == 0
    assert agent._g1_snapshot_stale is True

    restore_calls = 0
    orig_restore = agent._restore_container_g1

    async def spy_restore() -> list[str]:
        nonlocal restore_calls
        restore_calls += 1
        return await orig_restore()

    agent._restore_container_g1 = spy_restore  # type: ignore[method-assign]
    await agent.finish("Reached MAX_TURNS (100).")

    assert restore_calls == 0
    assert json.loads(report_path.read_text(encoding="utf-8")) == {"version": 4}
    assert agent.last_verification["score_breakdown"]["G"] == 0
    assert (agent.state_dir / "receipt.json").is_file()


@pytest.mark.asyncio
async def test_verify_and_checkpoint_file_errors_resets_g1_and_preserves_prior_snapshot(
    tmp_path: Path,
) -> None:
    workdir = tmp_path / "ws_file_err"
    (workdir / "output").mkdir(parents=True)
    report_path = workdir / "output" / "report.json"
    v1_text = '{"version": 1}\n'
    report_path.write_text(v1_text, encoding="utf-8")

    session = _make_session(workdir, "Produce output/report.json and verify it.")
    agent = serve.Agent(
        session,
        client=object(),
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "st_file_err",
        max_turns=100,
    )

    # First checkpoint succeeds (domain verifier passes)
    agent.verifier.verify_domain = lambda *_a, **_kw: {  # type: ignore[method-assign]
        "matched": True,
        "passed": True,
        "blocking_errors": [],
        "repair_directives": [],
    }
    res1 = json.loads(
        await agent.verify_and_checkpoint(
            _sample_deliverable("v1"),
            deliverable_files=["output/report.json"],
        )
    )
    assert res1["G"] == 1
    assert agent._verified_g1_achieved is True

    # Edit to v2, then checkpoint fails domain_verification even though dict verifier passes G=1
    await agent.write_file("output/report.json", '{"version": 2}\n')
    agent.verifier.verify_domain = lambda *_a, **_kw: {  # type: ignore[method-assign]
        "matched": True,
        "passed": False,
        "blocking_errors": ["domain regression in v2"],
        "repair_directives": ["Fix v2 regression"],
    }
    res2 = json.loads(
        await agent.verify_and_checkpoint(
            _sample_deliverable("v2"),
            deliverable_files=["output/report.json"],
        )
    )
    assert res2["G"] == 0
    assert agent._verified_g1_achieved is False
    assert agent.last_verification["score_breakdown"]["G"] == 0
    assert agent.last_verification["passed"] is False
    # Prior v1 snapshot must NOT be overwritten by failing v2; rollback restores v1
    assert report_path.read_text(encoding="utf-8") == v1_text


@pytest.mark.asyncio
async def test_maybe_steer_domain_verifier_injects_repair_vectors_and_hashes_directives(
    tmp_path: Path,
) -> None:
    workdir = tmp_path / "ws_steer_vec"
    (workdir / "output").mkdir(parents=True)
    session = _make_session(workdir, "Produce output/report.json and verify it.")
    agent = serve.Agent(
        session,
        client=object(),
        model_name="gemini-4-hydrogen",
        state_dir=tmp_path / "st_steer_vec",
        max_turns=100,
    )

    state = {"dirs": ["Split Zone Z1 around RO-1", "Set S07 chord in [15.0, 22.0] kip"]}
    agent.verifier.verify_domain = lambda *_a, **_kw: {  # type: ignore[method-assign]
        "matched": True,
        "passed": False,
        "blocking_errors": ["zones_geometry_coverage_error"],
        "repair_directives": list(state["dirs"]),
    }

    assert await agent._maybe_steer_domain_verifier() is True
    msg1 = str(agent.messages[-1]["content"])
    assert "[DOMAIN-VERIFIER]" in msg1
    assert "Repair vectors:" in msg1
    assert "- Split Zone Z1 around RO-1" in msg1
    assert "- Set S07 chord in [15.0, 22.0] kip" in msg1

    # Identical blocking_errors + repair_directives is deduplicated
    assert await agent._maybe_steer_domain_verifier() is False

    # Updated repair_directives yields a distinct signature and steers again
    state["dirs"] = ["Add filler [0,18]x[0,24]"]
    assert await agent._maybe_steer_domain_verifier() is True
    msg2 = str(agent.messages[-1]["content"])
    assert "- Add filler [0,18]x[0,24]" in msg2
