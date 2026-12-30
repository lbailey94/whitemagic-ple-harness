#!/usr/bin/env python3
# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Antigravity-native artifact grader for PLE runs (Path 2 / Option B).

Zero-proxy, zero-ToS-risk offline grading workflow:
  1. ``pack``:     Assemble a bounded JSON + Markdown grading packet from
                   ``runs/<run>/``, ``eval/dev_set.yaml``, and optional task
                   definitions (never base64-encoding images or blowing up).
  2. ``validate``: Validate a JSON verdict file (scores in ``[0, 1]``,
                   expected criteria if packet provided) and compute weighted
                   means.
  3. ``ingest``:   Write validated ``results.agy.json`` and compact
                   ``results.agy.md`` without ever mutating ``results.json``.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping
import yaml

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg"})
TEXT_EXTENSIONS = frozenset({
    ".md", ".txt", ".py", ".json", ".csv", ".yaml", ".yml",
    ".toml", ".log", ".xml", ".html", ".sh", ".ini", ".cfg",
})


def _sha256_prefix(path: Path, length: int = 12) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:length]


def _classify_file(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        return "image"
    if ext in TEXT_EXTENSIONS:
        return "text"
    return "binary"


def _read_bounded_text(path: Path, max_chars: int) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    total = len(raw)
    truncated = total > max_chars
    excerpt = raw[:max_chars]
    return {
        "excerpt": excerpt,
        "total_chars": total,
        "truncated": truncated,
    }


def load_dev_set(path: Path) -> dict[str, dict[str, Any]]:
    """Load ``eval/dev_set.yaml`` into a ``{task_id: meta}`` mapping."""
    if not path.is_file():
        raise FileNotFoundError(f"dev_set.yaml not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    tasks = data.get("tasks") or []
    out: dict[str, dict[str, Any]] = {}
    for entry in tasks:
        if isinstance(entry, dict) and entry.get("id"):
            out[str(entry["id"])] = entry
    return out


def _extract_checks_judge_prompts(judge_py: Path) -> dict[str, Any] | None:
    """Safely extract ITEMS and PROMPT from a checks-judge ``judge.py`` via AST."""
    try:
        tree = ast.parse(judge_py.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return None
    extracted: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("ITEMS", "PROMPT", "PROMPT_VERSION"):
                try:
                    extracted[name.lower()] = ast.literal_eval(node.value)
                except (ValueError, SyntaxError):
                    pass
    if not extracted:
        return None
    items_raw = extracted.get("items")
    norm_items: list[dict[str, Any]] = []
    if isinstance(items_raw, list):
        for item in items_raw:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                norm_items.append({
                    "id": str(item[0]),
                    "description": str(item[1]),
                    "source": str(item[2]) if len(item) > 2 else "",
                    "value_type": str(item[3]) if len(item) > 3 else "",
                })
    return {
        "kind": "checks_judge",
        "prompt_version": extracted.get("prompt_version", ""),
        "prompt_template": str(extracted.get("prompt", ""))[:2000],
        "items": norm_items,
    }


def extract_task_grading_spec(task_dir: Path | None, max_slice_chars: int = 4000) -> dict[str, Any]:
    """Extract rubric criteria or checks-judge prompts from a task directory."""
    spec: dict[str, Any] = {"rubric_criteria": [], "checks_judge": None, "instruction_excerpt": None}
    if task_dir is None or not task_dir.is_dir():
        return spec

    instr = task_dir / "instruction.md"
    if instr.is_file():
        spec["instruction_excerpt"] = _read_bounded_text(instr, max_slice_chars)

    criteria_json = task_dir / "tests" / "grader" / "criteria.json"
    verifier_json = task_dir / "tests" / "verifier_config.json"
    raw_criteria: list[dict[str, Any]] = []
    if criteria_json.is_file():
        try:
            data = json.loads(criteria_json.read_text(encoding="utf-8"))
            raw_criteria = list(data.get("criteria") or [])
        except (json.JSONDecodeError, OSError):
            raw_criteria = []
    elif verifier_json.is_file():
        try:
            data = json.loads(verifier_json.read_text(encoding="utf-8"))
            for idx, item in enumerate(data.get("criteria") or []):
                if not isinstance(item, dict):
                    continue
                cfg = item.get("config_input") if isinstance(item.get("config_input"), dict) else item
                raw_criteria.append({
                    "index": item.get("verifier_index", idx),
                    "criteria": cfg.get("criteria", ""),
                    "criterion_type": cfg.get("criterion_type", ""),
                    "severity_level": cfg.get("severity_level", ""),
                    "numerical_weight": cfg.get("numerical_weight", 1.0),
                    "expected_file_type": cfg.get("expected_file_type", ""),
                    "is_primary_objective": cfg.get("is_primary_objective", False),
                })
        except (json.JSONDecodeError, OSError):
            raw_criteria = []

    for idx, c in enumerate(raw_criteria):
        if not isinstance(c, dict):
            continue
        spec["rubric_criteria"].append({
            "id": str(c.get("index", idx)),
            "criteria": str(c.get("criteria", "")),
            "criterion_type": str(c.get("criterion_type", "")),
            "severity_level": str(c.get("severity_level", "")),
            "numerical_weight": float(c.get("numerical_weight", 1.0) or 1.0),
            "expected_file_type": str(c.get("expected_file_type", "")),
            "is_primary_objective": bool(c.get("is_primary_objective", False)),
        })

    judge_py = task_dir / "tests" / "grading" / "judge.py"
    if judge_py.is_file():
        spec["checks_judge"] = _extract_checks_judge_prompts(judge_py)

    return spec


def pack_run(
    *,
    run_dir: Path,
    dev_set_path: Path,
    out_dir: Path,
    tasks_dir: Path | None = None,
    task_filter: list[str] | None = None,
    max_final_chars: int = 8000,
    max_slice_chars: int = 4000,
    max_files: int = 20,
) -> dict[str, Any]:
    """Assemble bounded JSON + Markdown grading packets for a PLE run."""
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    dev_meta = load_dev_set(dev_set_path)
    results_path = run_dir / "results.json"
    results_data: dict[str, Any] = {}
    if results_path.is_file():
        results_data = json.loads(results_path.read_text(encoding="utf-8"))

    resolved_tasks_dir = tasks_dir
    if resolved_tasks_dir is None:
        if (run_dir / "tasks").is_dir():
            resolved_tasks_dir = run_dir / "tasks"
        elif results_data.get("tasks_dir"):
            candidate = Path(str(results_data["tasks_dir"]))
            if candidate.is_dir():
                resolved_tasks_dir = candidate

    artifacts_dir = run_dir / "artifacts"
    discovered_ids: list[str] = []
    if artifacts_dir.is_dir():
        for child in sorted(artifacts_dir.iterdir()):
            if child.is_dir() and not child.name.startswith("."):
                discovered_ids.append(child.name)
    for item in results_data.get("tasks") or []:
        tid = str(item.get("id", ""))
        if tid and tid not in discovered_ids:
            discovered_ids.append(tid)

    if task_filter:
        wanted = set(task_filter)
        discovered_ids = [tid for tid in discovered_ids if tid in wanted]

    results_by_id = {
        str(item["id"]): item
        for item in (results_data.get("tasks") or [])
        if isinstance(item, dict) and item.get("id")
    }

    packed_tasks: dict[str, dict[str, Any]] = {}
    for tid in discovered_ids:
        t_art = artifacts_dir / tid
        final_msg_path = t_art / "final_message.md"
        final_msg = (
            _read_bounded_text(final_msg_path, max_final_chars)
            if final_msg_path.is_file()
            else {"excerpt": "", "total_chars": 0, "truncated": False}
        )

        files_root = t_art / "files"
        deliverables: list[dict[str, Any]] = []
        image_paths: list[str] = []
        text_slices: list[dict[str, Any]] = []

        if files_root.is_dir():
            all_files = sorted(p for p in files_root.rglob("*") if p.is_file())
            for idx, fpath in enumerate(all_files):
                rel = str(fpath.relative_to(files_root))
                kind = _classify_file(fpath)
                size = fpath.stat().st_size
                if idx < max_files:
                    deliverables.append({
                        "path": rel,
                        "size_bytes": size,
                        "sha256_prefix": _sha256_prefix(fpath),
                        "kind": kind,
                    })
                    if kind == "image":
                        image_paths.append(str(fpath))
                    elif kind == "text":
                        bounded = _read_bounded_text(fpath, max_slice_chars)
                        text_slices.append({"path": rel, **bounded})

        t_dir = (resolved_tasks_dir / tid) if resolved_tasks_dir is not None else None
        grading_spec = extract_task_grading_spec(t_dir, max_slice_chars=max_slice_chars)
        meta = dev_meta.get(tid, {})
        res_row = results_by_id.get(tid, {})

        packed_tasks[tid] = {
            "task_id": tid,
            "title": meta.get("title", ""),
            "domain": meta.get("domain", ""),
            "grading": meta.get("grading", ""),
            "baseline_score": res_row.get("score"),
            "final_message": final_msg,
            "deliverables_manifest": deliverables,
            "image_paths": image_paths,
            "text_slices": text_slices,
            "grading_spec": grading_spec,
        }

    packet = {
        "format": "ple_agy_grading_packet_v1",
        "run_dir": str(run_dir),
        "dev_set": str(dev_set_path),
        "tasks_dir": str(resolved_tasks_dir) if resolved_tasks_dir else None,
        "task_count": len(packed_tasks),
        "tasks": packed_tasks,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "grading_packet.json"
    md_path = out_dir / "grading_packet.md"
    json_path.write_text(json.dumps(packet, indent=2), encoding="utf-8")
    md_path.write_text(_render_packet_markdown(packet), encoding="utf-8")
    return {
        "ok": True,
        "task_count": len(packed_tasks),
        "task_ids": list(packed_tasks.keys()),
        "json_path": str(json_path),
        "md_path": str(md_path),
    }


def _render_packet_markdown(packet: Mapping[str, Any]) -> str:
    lines: list[str] = [
        "# PLE Antigravity Grading Packet",
        f"- Run: `{packet.get('run_dir')}`",
        f"- Tasks: {packet.get('task_count', 0)}",
        "",
    ]
    tasks: Mapping[str, Any] = packet.get("tasks") or {}
    for tid, t in tasks.items():
        lines.append(f"## {tid}")
        if t.get("title"):
            lines.append(f"- Title: {t['title']} ({t.get('domain', '')}, grading={t.get('grading', '')})")
        if t.get("baseline_score") is not None:
            lines.append(f"- Baseline score: `{t['baseline_score']}`")
        fm = t.get("final_message") or {}
        lines.append(f"- Final message chars: {fm.get('total_chars', 0)} (truncated={fm.get('truncated', False)})")
        if fm.get("excerpt"):
            lines.append("```markdown")
            lines.append(fm["excerpt"][:1500])
            lines.append("```")
        manifest = t.get("deliverables_manifest") or []
        lines.append(f"- Deliverables ({len(manifest)}):")
        for d in manifest[:10]:
            lines.append(f"  - `{d['path']}` ({d['kind']}, {d['size_bytes']} B)")
        if t.get("image_paths"):
            lines.append("- Image paths:")
            for img in t["image_paths"]:
                lines.append(f"  - `{img}`")
        spec = t.get("grading_spec") or {}
        rc = spec.get("rubric_criteria") or []
        if rc:
            lines.append(f"- Rubric criteria ({len(rc)}):")
            for c in rc[:15]:
                lines.append(f"  - [{c['id']}] (w={c['numerical_weight']}): {c['criteria'][:180]}")
        cj = spec.get("checks_judge")
        if cj and cj.get("items"):
            lines.append(f"- Checks-judge items ({len(cj['items'])}):")
            for item in cj["items"]:
                lines.append(f"  - [{item['id']}]: {item['description'][:180]}")
        lines.append("")
    return "\n".join(lines)


def validate_verdict(
    verdict: Mapping[str, Any],
    packet: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Validate a verdict JSON mapping and compute weighted means."""
    errors: list[str] = []
    tasks_raw = verdict.get("tasks")
    if not isinstance(tasks_raw, Mapping) or not tasks_raw:
        errors.append("Verdict must contain a non-empty 'tasks' object")
        return {"ok": False, "errors": errors, "overall_score": None, "tasks": {}}, errors

    packet_tasks = (packet or {}).get("tasks") or {}
    task_summaries: dict[str, dict[str, Any]] = {}
    task_means: list[float] = []

    for tid, t_val in tasks_raw.items():
        if not isinstance(t_val, Mapping):
            errors.append(f"Task {tid!r}: entry must be an object")
            continue
        criteria_list = t_val.get("criteria")
        if not isinstance(criteria_list, list) or not criteria_list:
            errors.append(f"Task {tid!r}: 'criteria' must be a non-empty list")
            continue

        expected_weights: dict[str, float] = {}
        if tid in packet_tasks:
            spec = packet_tasks[tid].get("grading_spec") or {}
            for rc in spec.get("rubric_criteria") or []:
                expected_weights[str(rc["id"])] = float(rc.get("numerical_weight", 1.0))
            cj = spec.get("checks_judge") or {}
            for item in cj.get("items") or []:
                expected_weights[str(item["id"])] = 1.0

        seen_ids: set[str] = set()
        weighted_sum = 0.0
        total_weight = 0.0
        for idx, c in enumerate(criteria_list):
            if not isinstance(c, Mapping):
                errors.append(f"Task {tid!r} criterion[{idx}]: must be an object")
                continue
            cid = str(c.get("id", idx))
            seen_ids.add(cid)
            score = c.get("score")
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
                errors.append(f"Task {tid!r} criterion {cid!r}: score must be a finite number")
                continue
            score_f = float(score)
            if score_f < 0.0 or score_f > 1.0:
                errors.append(f"Task {tid!r} criterion {cid!r}: score {score_f} out of [0, 1]")
                continue

            weight_raw = c.get("weight", expected_weights.get(cid, 1.0))
            if isinstance(weight_raw, bool) or not isinstance(weight_raw, (int, float)) or not math.isfinite(float(weight_raw)) or float(weight_raw) <= 0.0:
                errors.append(f"Task {tid!r} criterion {cid!r}: weight must be > 0")
                continue
            weight_f = float(weight_raw)
            weighted_sum += score_f * weight_f
            total_weight += weight_f

        if expected_weights:
            missing = sorted(set(expected_weights) - seen_ids)
            if missing:
                errors.append(f"Task {tid!r}: missing expected criteria IDs: {missing}")

        if total_weight > 0.0:
            mean = round(weighted_sum / total_weight, 6)
            task_means.append(mean)
            task_summaries[str(tid)] = {
                "weighted_mean": mean,
                "criteria_count": len(criteria_list),
                "total_weight": round(total_weight, 6),
            }

    if packet_tasks:
        missing_tasks = sorted(set(packet_tasks) - set(tasks_raw))
        if missing_tasks:
            errors.append(f"Missing expected tasks from packet: {missing_tasks}")

    overall = round(sum(task_means) / len(task_means), 6) if task_means else None
    summary = {
        "ok": not errors,
        "errors": errors,
        "overall_score": overall,
        "tasks": task_summaries,
    }
    return summary, errors


def ingest_verdict(
    *,
    run_dir: Path,
    verdict_path: Path,
    packet_path: Path | None = None,
    out_json: Path | None = None,
    out_md: Path | None = None,
) -> dict[str, Any]:
    """Validate verdict and write ``results.agy.json`` + ``results.agy.md`` (never mutates ``results.json``)."""
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    packet = json.loads(packet_path.read_text(encoding="utf-8")) if packet_path else None
    summary, errors = validate_verdict(verdict, packet)
    if errors:
        return summary

    results_path = run_dir / "results.json"
    baseline_by_id: dict[str, float | None] = {}
    baseline_overall: float | None = None
    if results_path.is_file():
        res_data = json.loads(results_path.read_text(encoding="utf-8"))
        baseline_overall = res_data.get("score")
        for row in res_data.get("tasks") or []:
            if isinstance(row, dict) and row.get("id"):
                baseline_by_id[str(row["id"])] = row.get("score")

    agy_tasks: list[dict[str, Any]] = []
    for tid, t_sum in summary["tasks"].items():
        base = baseline_by_id.get(tid)
        agy_score = t_sum["weighted_mean"]
        delta = round(agy_score - float(base), 6) if isinstance(base, (int, float)) else None
        agy_tasks.append({
            "id": tid,
            "agy_score": agy_score,
            "baseline_score": base,
            "delta": delta,
            "criteria_count": t_sum["criteria_count"],
            "total_weight": t_sum["total_weight"],
        })

    out_payload = {
        "format": "ple_results_agy_v1",
        "grader": verdict.get("grader", "antigravity-native"),
        "model": verdict.get("model", ""),
        "run_dir": str(run_dir),
        "agy_overall_score": summary["overall_score"],
        "baseline_overall_score": baseline_overall,
        "tasks": agy_tasks,
    }

    target_json = out_json or (run_dir / "results.agy.json")
    target_md = out_md or (run_dir / "results.agy.md")
    target_json.parent.mkdir(parents=True, exist_ok=True)
    target_md.parent.mkdir(parents=True, exist_ok=True)
    target_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    md_lines = [
        "# Antigravity Artifact Grading Summary",
        f"- Run: `{run_dir}`",
        f"- Grader: `{out_payload['grader']}` (model: `{out_payload['model'] or 'n/a'}`)",
        f"- AGY overall score: `{out_payload['agy_overall_score']}` (baseline: `{baseline_overall}`)",
        "",
        "| Task | AGY Score | Baseline | Delta | Criteria |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in agy_tasks:
        md_lines.append(
            f"| {row['id']} | {row['agy_score']} | {row['baseline_score']} | {row['delta']} | {row['criteria_count']} |"
        )
    target_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "ok": True,
        "agy_overall_score": out_payload["agy_overall_score"],
        "baseline_overall_score": baseline_overall,
        "out_json": str(target_json),
        "out_md": str(target_md),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Antigravity-native PLE artifact grader (pack / validate / ingest)."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Pack a run into bounded JSON + Markdown grading packets.")
    p_pack.add_argument("--run-dir", type=Path, required=True)
    p_pack.add_argument("--dev-set", type=Path, required=True)
    p_pack.add_argument("--out-dir", type=Path, required=True)
    p_pack.add_argument("--tasks-dir", type=Path, default=None)
    p_pack.add_argument("--tasks", type=str, default=None, help="Comma-separated task IDs")
    p_pack.add_argument("--max-final-chars", type=int, default=8000)
    p_pack.add_argument("--max-slice-chars", type=int, default=4000)
    p_pack.add_argument("--max-files", type=int, default=20)

    p_val = sub.add_parser("validate", help="Validate a JSON verdict file and compute weighted mean.")
    p_val.add_argument("--verdict", type=Path, required=True)
    p_val.add_argument("--packet", type=Path, default=None)

    p_ing = sub.add_parser("ingest", help="Write results.agy.json + results.agy.md without mutating results.json.")
    p_ing.add_argument("--run-dir", type=Path, required=True)
    p_ing.add_argument("--verdict", type=Path, required=True)
    p_ing.add_argument("--packet", type=Path, default=None)
    p_ing.add_argument("--out-json", type=Path, default=None)
    p_ing.add_argument("--out-md", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "pack":
        task_filter = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None
        res = pack_run(
            run_dir=args.run_dir,
            dev_set_path=args.dev_set,
            out_dir=args.out_dir,
            tasks_dir=args.tasks_dir,
            task_filter=task_filter,
            max_final_chars=args.max_final_chars,
            max_slice_chars=args.max_slice_chars,
            max_files=args.max_files,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "validate":
        verdict = json.loads(args.verdict.read_text(encoding="utf-8"))
        packet = json.loads(args.packet.read_text(encoding="utf-8")) if args.packet else None
        res, errors = validate_verdict(verdict, packet)
        print(json.dumps(res, indent=2))
        return 0 if not errors else 1
    if args.cmd == "ingest":
        res = ingest_verdict(
            run_dir=args.run_dir,
            verdict_path=args.verdict,
            packet_path=args.packet,
            out_json=args.out_json,
            out_md=args.out_md,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
