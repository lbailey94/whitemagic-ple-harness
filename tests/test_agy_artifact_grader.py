# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for scripts/agy_artifact_grader.py (Path 2 / Option B)."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import agy_artifact_grader as aag


def _build_synthetic_run(tmp_path: Path) -> tuple[Path, Path, Path]:
    run_dir = tmp_path / "run1"
    art_r = run_dir / "artifacts" / "rubric-task"
    (art_r / "files").mkdir(parents=True)
    (art_r / "final_message.md").write_text("A" * 500, encoding="utf-8")
    (art_r / "files" / "memo.md").write_text("# Memo\nThermal bias explained.", encoding="utf-8")
    (art_r / "files" / "plot.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 128)
    (art_r / "files" / "bundle.zip").write_bytes(b"PK\x03\x04" + b"\x01" * 64)

    art_c = run_dir / "artifacts" / "checks-task"
    (art_c / "files").mkdir(parents=True)
    (art_c / "final_message.md").write_text("Completed checks deliverable.", encoding="utf-8")
    (art_c / "files" / "data.csv").write_text("col1,col2\n1,2\n", encoding="utf-8")

    results_payload = {
        "score": 0.25,
        "tasks": [
            {"id": "rubric-task", "score": 0.5},
            {"id": "checks-task", "score": 0.0},
        ],
    }
    (run_dir / "results.json").write_text(json.dumps(results_payload), encoding="utf-8")

    dev_set = tmp_path / "dev_set.yaml"
    dev_set.write_text(
        "tasks:\n"
        "  - id: rubric-task\n"
        "    title: Rubric Task\n"
        "    domain: Mechanical\n"
        "    grading: rubric\n"
        "  - id: checks-task\n"
        "    title: Checks Task\n"
        "    domain: Structural\n"
        "    grading: checks\n",
        encoding="utf-8",
    )

    tasks_dir = tmp_path / "tasks"
    rt_tests = tasks_dir / "rubric-task" / "tests" / "grader"
    rt_tests.mkdir(parents=True)
    (tasks_dir / "rubric-task" / "instruction.md").write_text("Write a validation memo.", encoding="utf-8")
    (rt_tests / "criteria.json").write_text(
        json.dumps({
            "criteria": [
                {"index": 0, "criteria": "Criterion zero", "numerical_weight": 10},
                {"index": 1, "criteria": "Criterion one", "numerical_weight": 5},
            ]
        }),
        encoding="utf-8",
    )

    ct_tests = tasks_dir / "checks-task" / "tests" / "grading"
    ct_tests.mkdir(parents=True)
    (ct_tests / "judge.py").write_text(
        'PROMPT_VERSION = "v1.0"\n'
        'ITEMS = [("J1", "Explain conflict", "design_basis.md", "value_text")]\n'
        'PROMPT = "Judge {items}"\n',
        encoding="utf-8",
    )
    return run_dir, dev_set, tasks_dir


def test_pack_bounded_slices_and_no_base64_blowup(tmp_path: Path) -> None:
    run_dir, dev_set, tasks_dir = _build_synthetic_run(tmp_path)
    out_dir = tmp_path / "packet"
    res = aag.pack_run(
        run_dir=run_dir,
        dev_set_path=dev_set,
        out_dir=out_dir,
        tasks_dir=tasks_dir,
        max_final_chars=100,
        max_slice_chars=50,
    )
    assert res["ok"] is True
    assert res["task_count"] == 2
    packet = json.loads((out_dir / "grading_packet.json").read_text(encoding="utf-8"))
    rt = packet["tasks"]["rubric-task"]
    assert rt["final_message"]["truncated"] is True
    assert len(rt["final_message"]["excerpt"]) == 100
    assert any(p.endswith("plot.png") for p in rt["image_paths"])
    # Binary & image files are NOT in text_slices
    slice_paths = [s["path"] for s in rt["text_slices"]]
    assert slice_paths == ["memo.md"]
    assert len(rt["grading_spec"]["rubric_criteria"]) == 2

    ct = packet["tasks"]["checks-task"]
    assert ct["grading_spec"]["checks_judge"]["items"][0]["id"] == "J1"
    assert (out_dir / "grading_packet.md").is_file()


def test_validate_verdict_weighted_mean_and_failures(tmp_path: Path) -> None:
    run_dir, dev_set, tasks_dir = _build_synthetic_run(tmp_path)
    out_dir = tmp_path / "packet"
    aag.pack_run(run_dir=run_dir, dev_set_path=dev_set, out_dir=out_dir, tasks_dir=tasks_dir)
    packet = json.loads((out_dir / "grading_packet.json").read_text(encoding="utf-8"))

    good_verdict = {
        "grader": "antigravity-native",
        "model": "gemini-4-hydrogen",
        "tasks": {
            "rubric-task": {
                "criteria": [
                    {"id": "0", "score": 1.0},
                    {"id": "1", "score": 0.0},
                ]
            },
            "checks-task": {
                "criteria": [
                    {"id": "J1", "score": 0.5},
                ]
            },
        },
    }
    summary, errors = aag.validate_verdict(good_verdict, packet)
    assert errors == []
    # rubric-task: (1*10 + 0*5)/15 = 0.666667
    assert summary["tasks"]["rubric-task"]["weighted_mean"] == round(10.0 / 15.0, 6)
    assert summary["tasks"]["checks-task"]["weighted_mean"] == 0.5

    bad_verdict = {
        "tasks": {
            "rubric-task": {
                "criteria": [{"id": "0", "score": 1.5}]  # out of range + missing id "1"
            }
        }
    }
    _, bad_errors = aag.validate_verdict(bad_verdict, packet)
    assert any("out of [0, 1]" in e for e in bad_errors)
    assert any("missing expected criteria" in e for e in bad_errors)


def test_ingest_writes_agy_files_without_mutating_results_json(tmp_path: Path) -> None:
    run_dir, dev_set, tasks_dir = _build_synthetic_run(tmp_path)
    out_dir = tmp_path / "packet"
    aag.pack_run(run_dir=run_dir, dev_set_path=dev_set, out_dir=out_dir, tasks_dir=tasks_dir)

    orig_results_bytes = (run_dir / "results.json").read_bytes()
    verdict_path = tmp_path / "verdict.json"
    verdict_path.write_text(
        json.dumps({
            "grader": "antigravity-native",
            "model": "gemini-4-hydrogen",
            "tasks": {
                "rubric-task": {"criteria": [{"id": "0", "score": 1.0}, {"id": "1", "score": 1.0}]},
                "checks-task": {"criteria": [{"id": "J1", "score": 0.5}]},
            },
        }),
        encoding="utf-8",
    )
    res = aag.ingest_verdict(
        run_dir=run_dir,
        verdict_path=verdict_path,
        packet_path=out_dir / "grading_packet.json",
    )
    assert res["ok"] is True
    assert res["agy_overall_score"] == 0.75
    assert (run_dir / "results.json").read_bytes() == orig_results_bytes
    assert (run_dir / "results.agy.json").is_file()
    assert (run_dir / "results.agy.md").is_file()
