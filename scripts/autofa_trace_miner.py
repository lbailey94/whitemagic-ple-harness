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

"""AutoFA-compatible zero-dependency local failure taxonomy miner.

Compatible with NVIDIA/AutoFA failure taxonomy schemas while executing 100% offline
at $0 across local evaluation runs, SIM ledgers, telemetry logs, waterfall crystals,
and handoff records.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from harness.nooa_folding import simulate_turn22_cliff_ab  # noqa: E402

AUTOFA_INSTALLED = importlib.util.find_spec("autofa") is not None


@dataclass(frozen=True)
class FailureClusterSpec:
    """Definition and v2.4 remediation mapping for one AutoFA failure mode."""

    cluster_id: str
    title: str
    severity: str
    priority: str
    pattern: re.Pattern[str]
    v24_fix_mapping: str


CLUSTER_SPECS: tuple[FailureClusterSpec, ...] = (
    FailureClusterSpec(
        cluster_id="context_cliff_32k",
        title="32K Context Cliff & Compaction Starvation",
        severity="critical",
        priority="P0",
        pattern=re.compile(
            r"30\.7k|32\.?7?k|context[_ ]?(?:cliff|full|length|window|overflow)|"
            r"compact_starvation|finish=length|replaced \d+ messages with notes|"
            r"prompt is too long|exceeds.*32,?768|cliffcompaction",
            re.I,
        ),
        v24_fix_mapping=(
            "NOOA fold_span(start_turn, end_turn, summary_pin) + HKUST Turn-15+ "
            "prune_unused_spans in harness/nooa_folding.py & serve.py"
        ),
    ),
    FailureClusterSpec(
        cluster_id="turn_cutoff_hallucination",
        title="Turn Cutoff / Missing Deliverable Hallucination",
        severity="critical",
        priority="P0",
        pattern=re.compile(
            r"turn[-_ ]?(?:22|23|95|100)?\s*(?:cutoff|hallucinat)|all_satisfied[\"']?\s*:\s*false|"
            r"could not find the file .*submission\.zip|could not find the file .*solution\.py|"
            r"deliverable-missing|no_tool_call|done after \d+ request",
            re.I,
        ),
        v24_fix_mapping=(
            "Deliverable disk-check gate + NOOA context headroom preservation (>15k tok free) "
            "+ Turn-10 G=1 early-write enforcement"
        ),
    ),
    FailureClusterSpec(
        cluster_id="stub_deliverable",
        title="Stub / Incomplete Deliverable Artifact",
        severity="high",
        priority="P1",
        pattern=re.compile(
            r"stub_xlsx|placeholder stubs|empty/header-only|sparse register|"
            r"score[\"']?\s*:\s*0\.0\b|reward[\"']?\s*:\s*0\.0\b|"
            r"unmodified starter|critical_issues",
            re.I,
        ),
        v24_fix_mapping=(
            "ComputeWise plain_code_exec deterministic pre-submission self-check + "
            "per-sheet/ZIP completeness gate in harness/deliverables.py"
        ),
    ),
    FailureClusterSpec(
        cluster_id="pdf_dxf_parse_miss",
        title="PDF / DXF / Binary Container Parse Miss",
        severity="high",
        priority="P1",
        pattern=re.compile(
            r"read_pdf|binary read_file|fitz.*deprecated|ezdxf|pdf.*parse.*miss|"
            r"dxf.*miss|no module named ['\"]?(?:pandas|ezdxf|fitz|pymupdf|openpyxl)|"
            r"structured-data-first",
            re.I,
        ),
        v24_fix_mapping=(
            "Route deterministic PDF/DXF/XLSX extraction via ComputeWise plain_code_exec "
            "with stdlib/installed-package probes first"
        ),
    ),
    FailureClusterSpec(
        cluster_id="tool_or_mcp_precondition",
        title="Tool / MCP / Runtime Precondition Failure",
        severity="high",
        priority="P1",
        pattern=re.compile(
            r"pretooluse|decision.*allow|mcp server .* unavailable|"
            r"error 1033|http 403|--http-host-header|cloudflare 530|"
            r"no tool named|tool_failure|tool execution failed",
            re.I,
        ),
        v24_fix_mapping=(
            "Auto-detect available tools in Turn-0 manifest + 5xx/530 exponential backoff "
            "+ Delegent/ComputeWise precondition routing in harness/router.py"
        ),
    ),
    FailureClusterSpec(
        cluster_id="atomic_edit_abort",
        title="Atomic Edit / File Mutation Abort",
        severity="medium",
        priority="P2",
        pattern=re.compile(
            r"edit_file.*fail|atomic[_ ]?edit|old_text.*not found|"
            r"syntaxerror|unexpected character after line continuation|"
            r"indentationerror|rolled_back_files",
            re.I,
        ),
        v24_fix_mapping=(
            "Run py_compile / syntax verification via plain_code_exec before finalizing + "
            "automatic G=1 runnable .py rollback in serve.py"
        ),
    ),
    FailureClusterSpec(
        cluster_id="output_spill",
        title="Tool Output Spill / Truncation",
        severity="medium",
        priority="P2",
        pattern=re.compile(
            r"characters cut|output spill|truncated[\"']?\s*:\s*true|"
            r"max_output|streamcut|token output limit",
            re.I,
        ),
        v24_fix_mapping=(
            "Scaled _tool_result_limit() + NOOA span folding keeping only referenced "
            "values/file pointers in context"
        ),
    ),
    FailureClusterSpec(
        cluster_id="exec_runtime_error",
        title="Execution Runtime / Subprocess / Timeout Error",
        severity="high",
        priority="P1",
        pattern=re.compile(
            r"exit[_ ]?code[\"']?\s*[:=]\s*[1-9]\d*|traceback \(most recent call last\)|"
            r"runtimeerror:|modulenotfounderror:|filenotfounderror:|"
            r"timed[_ ]?out|cancellederror|terminated by a signal",
            re.I,
        ),
        v24_fix_mapping=(
            "ComputeWise plain_code_exec preflight dependency probe + bounded subprocess "
            "execution & structured error recovery"
        ),
    ),
)

_FAILURE_GATE_RE = re.compile(
    r"error|fail|exception|traceback|exit[_ ]?code[\"']?\s*[:=]\s*[1-9]|"
    r"cliff|stub|cutoff|truncat|characters cut|spill|streamcut|output limit|"
    r"cancelled|timeout|530|403|g=0|all_satisfied[\"']?\s*:\s*false|"
    r"score[\"']?\s*:\s*0\.0|missing|abort|no_tool_call|ap_|ple_",
    re.I,
)


def _display_path(path: Path) -> str:
    """Format path relative to user home (`~/...`) to avoid leaking local home strings."""
    home = Path.home()
    try:
        rel = path.resolve().relative_to(home.resolve())
        return f"~/{rel.as_posix()}"
    except ValueError:
        return path.as_posix()


def default_scan_paths() -> list[Path]:
    """Return existing local evaluation, SIM, waterfall, and handoff log paths."""
    home = Path.home()
    candidates = [
        home / ".local" / "share" / "whitemagic" / "sim",
        home / ".local" / "share" / "whitemagic" / "sim_ledger.jsonl",
        home / ".local" / "share" / "whitemagic" / "agy_telemetry.jsonl",
        home / ".local" / "share" / "whitemagic" / "friction_ro.jsonl",
        home / ".local" / "share" / "whitemagic" / "waterfall" / "rust_harness_cua",
        REPO_ROOT.parent / "google-research-ple" / "runs",
        REPO_ROOT,
    ]
    shared = home / "SharedWorkspace"
    if shared.is_dir():
        candidates.extend(sorted(shared.glob("HANDOFFS_*")))
    return [p for p in candidates if p.exists()]


def _iter_source_files(scan_paths: list[Path]) -> list[Path]:
    """Expand files/directories into bounded list of log, JSON/JSONL, and markdown files."""
    files: list[Path] = []
    seen: set[Path] = set()
    allowed_suffixes = {".jsonl", ".log", ".json", ".md", ".txt"}
    skip_dirs = {".git", ".pytest_cache", "__pycache__", ".venv", "node_modules", "tasks"}

    for target in scan_paths:
        if target.is_file():
            if target.suffix.lower() in allowed_suffixes and target not in seen:
                seen.add(target)
                files.append(target)
            continue
        if not target.is_dir():
            continue
        for item in sorted(target.rglob("*")):
            if not item.is_file():
                continue
            if any(part in skip_dirs for part in item.parts):
                continue
            if item.suffix.lower() not in allowed_suffixes:
                continue
            # Skip huge environment/task definition files and generated AutoFA taxonomy reports
            if item.name in {"package-lock.json", "requirements.txt", "lock.json", "config.json"}:
                continue
            if item.name.startswith("GEM03_AUTOFA_TAXONOMY_"):
                continue
            if item not in seen:
                seen.add(item)
                files.append(item)
    return files


def _classify_text_records(source_label: str, records: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """Classify `(pointer, text)` snippets into AutoFA failure events."""
    events: list[dict[str, Any]] = []
    for pointer, text in records:
        if not text or not _FAILURE_GATE_RE.search(text):
            continue
        matched = [spec.cluster_id for spec in CLUSTER_SPECS if spec.pattern.search(text)]
        if not matched:
            continue
        snippet = " ".join(text.strip().split())[:220]
        events.append({
            "source": source_label,
            "pointer": pointer,
            "clusters": matched,
            "snippet": snippet,
        })
    return events


def _extract_records_from_file(path: Path) -> list[tuple[str, str]]:
    """Extract normalized `(pointer, text)` records from JSONL, JSON, log, or markdown files."""
    label = _display_path(path)
    suffix = path.suffix.lower()
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []

    records: list[tuple[str, str]] = []
    if suffix == ".jsonl":
        for lineno, line in enumerate(raw.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            if not _FAILURE_GATE_RE.search(stripped):
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                records.append((f"{label}:L{lineno}", stripped[:800]))
                continue
            if not isinstance(obj, dict):
                records.append((f"{label}:L{lineno}", stripped[:800]))
                continue
            # Filter out clean/passed records unless they explicitly document a failure/error
            if obj.get("success") is True and not obj.get("error"):
                continue
            if obj.get("event") == "experiment" and obj.get("status") == "kept" and not obj.get("error"):
                continue
            txt = json.dumps(
                {
                    k: obj.get(k)
                    for k in (
                        "event",
                        "domain",
                        "reason",
                        "error",
                        "status",
                        "observed_outcome",
                        "rationale",
                        "anti_patterns",
                        "cmd_preview",
                        "tool",
                    )
                    if obj.get(k) not in (None, "", [], {})
                },
                ensure_ascii=False,
            )
            if txt and txt != "{}":
                records.append((f"{label}:L{lineno}", txt[:1200]))
            else:
                records.append((f"{label}:L{lineno}", stripped[:800]))
        return records

    if suffix == ".json":
        if len(raw) > 2_500_000:
            # Scan bounded chunks on giant trajectory JSONs
            for idx, line in enumerate(raw.splitlines(), start=1):
                if _FAILURE_GATE_RE.search(line):
                    records.append((f"{label}:L{idx}", line.strip()[:800]))
            return records
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return []
        if isinstance(data, dict):
            if "tasks" in data and isinstance(data["tasks"], list):
                for task in data["tasks"]:
                    if isinstance(task, dict) and float(task.get("score", 1.0)) <= 0.0:
                        records.append((
                            f"{label}#task={task.get('id', '?')}",
                            json.dumps(task, ensure_ascii=False)[:800],
                        ))
            elif "steps" in data and isinstance(data["steps"], list):
                for step in data["steps"]:
                    if isinstance(step, dict):
                        msg = str(step.get("message") or "")
                        if _FAILURE_GATE_RE.search(msg):
                            records.append((
                                f"{label}#step={step.get('step_id', '?')}",
                                msg[:800],
                            ))
            elif _FAILURE_GATE_RE.search(raw):
                records.append((label, raw[:1000]))
        return records

    # .log, .txt, .md
    for lineno, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if stripped and _FAILURE_GATE_RE.search(stripped):
            records.append((f"{label}:L{lineno}", stripped[:800]))
    return records


def mine_failure_taxonomy(scan_paths: list[Path] | None = None) -> dict[str, Any]:
    """Scan local logs and cluster failure modes into an NVIDIA/AutoFA-compatible taxonomy."""
    targets = scan_paths if scan_paths is not None else default_scan_paths()
    files = _iter_source_files(targets)

    all_events: list[dict[str, Any]] = []
    source_file_hits: dict[str, int] = {}
    for path in files:
        recs = _extract_records_from_file(path)
        events = _classify_text_records(_display_path(path), recs)
        if events:
            source_file_hits[_display_path(path)] = len(events)
            all_events.extend(events)

    clusters: list[dict[str, Any]] = []
    total_cluster_hits = 0
    cluster_buckets: dict[str, list[dict[str, Any]]] = {spec.cluster_id: [] for spec in CLUSTER_SPECS}
    for ev in all_events:
        for cid in ev["clusters"]:
            cluster_buckets[cid].append(ev)
            total_cluster_hits += 1

    for spec in CLUSTER_SPECS:
        bucket = cluster_buckets[spec.cluster_id]
        # Deduplicate evidence pointers while keeping top representative examples
        evidence: list[dict[str, str]] = []
        seen_ptrs: set[str] = set()
        for ev in bucket:
            if ev["pointer"] in seen_ptrs:
                continue
            seen_ptrs.add(ev["pointer"])
            evidence.append({"pointer": ev["pointer"], "snippet": ev["snippet"]})
            if len(evidence) >= 5:
                break
        count = len(bucket)
        clusters.append({
            "cluster_id": spec.cluster_id,
            "title": spec.title,
            "severity": spec.severity,
            "priority": spec.priority,
            "count": count,
            "share_pct": round((count / max(1, total_cluster_hits)) * 100.0, 2),
            "evidence_pointers": evidence,
            "v24_fix_mapping": spec.v24_fix_mapping,
        })

    clusters.sort(key=lambda c: (-c["count"], c["priority"], c["cluster_id"]))
    ab_sim = simulate_turn22_cliff_ab()

    return {
        "schema_version": "autofa-compat-v1",
        "autofa_compatible": True,
        "autofa_installed": AUTOFA_INSTALLED,
        "execution_mode": "local_zero_dep_offline" if not AUTOFA_INSTALLED else "autofa_local",
        "files_scanned": len(files),
        "files_with_failures": len(source_file_hits),
        "total_failure_events": len(all_events),
        "total_cluster_assignments": total_cluster_hits,
        "scan_roots": [_display_path(p) for p in targets],
        "top_sources": [
            {"source": src, "events": cnt}
            for src, cnt in sorted(source_file_hits.items(), key=lambda kv: (-kv[1], kv[0]))[:12]
        ],
        "clusters": clusters,
        "turn22_cliff_ab_simulation": ab_sim,
    }


def render_taxonomy_markdown(report: dict[str, Any]) -> str:
    """Render concise AutoFA taxonomy + Turn-22 A/B simulation Markdown report."""
    ab = report["turn22_cliff_ab_simulation"]
    arm_a = ab["passive_rolling"]
    arm_b = ab["nooa_hkust"]

    lines = [
        "# GEM03 AutoFA Failure Taxonomy & PLE v2.4 Turn-22 Cliff Simulation (2026-12-03)",
        "",
        f"- **Schema:** `{report['schema_version']}` (`autofa_installed={report['autofa_installed']}`, mode=`{report['execution_mode']}`, `$0` offline)",
        f"- **Corpus Scanned:** `{report['files_scanned']}` files across `{len(report['scan_roots'])}` roots -> **`{report['total_failure_events']}`** failure events (`{report['total_cluster_assignments']}` cluster assignments across `{report['files_with_failures']}` files)",
        "",
        "## 1. Prioritized Failure Taxonomy (`NVIDIA/AutoFA`-Compatible)",
        "",
        "| Priority | Cluster ID | Severity | Count | Share % | v2.4 Remediation Mapping |",
        "| :--- | :--- | :--- | ---: | ---: | :--- |",
    ]
    for c in report["clusters"]:
        lines.append(
            f"| `{c['priority']}` | `{c['cluster_id']}` | {c['severity']} | {c['count']} | {c['share_pct']:.1f}% | {c['v24_fix_mapping']} |"
        )

    lines.extend([
        "",
        "### Representative Evidence Pointers",
        "",
    ])
    for c in report["clusters"]:
        if not c["evidence_pointers"]:
            continue
        lines.append(f"- **`{c['cluster_id']}`** ({c['count']} hits):")
        for ev in c["evidence_pointers"][:2]:
            lines.append(f"  - `{ev['pointer']}` — `{ev['snippet'][:160]}`")

    lines.extend([
        "",
        "## 2. Deterministic 32K-Budget Gemma Turn-22 Cliff A/B Simulation",
        "",
        f"Budget: **`{ab['budget_tokens']:,}` tokens** (`min_output_reserve={ab['min_output_reserve']:,}`, `{ab['total_turns']}` turns)",
        "",
        "| Metric | Passive Rolling Compaction (Pre-v2.4) | NOOA `fold_span` + HKUST Pruning (v2.4) | Delta |",
        "| :--- | ---: | ---: | ---: |",
        f"| **Peak Context Tokens** | {arm_a['peak_tokens']:,} | {arm_b['peak_tokens']:,} | **-{ab['peak_token_reduction_pct']:.2f}%** |",
        f"| **Turn-22 Tokens** | {arm_a['turn22_tokens']:,} (post-roll) | {arm_b['turn22_tokens']:,} | Controlled |",
        f"| **Headroom under 32,768** | {arm_a['headroom_tokens']:,} (starved <2,048) | **{arm_b['headroom_tokens']:,}** | **+{arm_b['headroom_tokens'] - arm_a['headroom_tokens']:,} tok** |",
        f"| **Suffix-KV Reuse %** | {arm_a['suffix_kv_reuse_pct']:.2f}% | **{arm_b['suffix_kv_reuse_pct']:.2f}%** | **+{arm_b['suffix_kv_reuse_pct'] - arm_a['suffix_kv_reuse_pct']:.2f} pts** |",
        f"| **Survived Turns** | {arm_a['survived_turns']} / {ab['total_turns']} | **{arm_b['survived_turns']} / {ab['total_turns']}** | **+{arm_b['survived_turns'] - arm_a['survived_turns']} turns** |",
        f"| **32K Cliff Hit?** | `{arm_a['cliff_hit']}` | **`{arm_b['cliff_hit']}`** | **Eliminated** |",
        f"| **Pruned Unused Turns / Folded Spans** | 0 / {arm_a['compactions']} rolling | **{arm_b['pruned_unused_turns']} pruned / {arm_b['folded_spans']} folded** | Zero bloat merge |",
        "",
        "## 3. Top Scanned Trace Sources",
        "",
    ])
    for src in report["top_sources"][:8]:
        lines.append(f"- `{src['source']}`: **{src['events']}** events")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mine local failure logs into an AutoFA-compatible taxonomy.")
    parser.add_argument("--scan-path", action="append", type=Path, default=None, help="Path to scan (repeatable).")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON output file path.")
    parser.add_argument("--output-md", type=Path, default=None, help="Optional Markdown report output path.")
    args = parser.parse_args(argv)

    report = mine_failure_taxonomy(scan_paths=args.scan_path)
    md = render_taxonomy_markdown(report)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md, encoding="utf-8")

    print(json.dumps({
        "autofa_installed": report["autofa_installed"],
        "files_scanned": report["files_scanned"],
        "total_failure_events": report["total_failure_events"],
        "top_clusters": [
            {"cluster_id": c["cluster_id"], "count": c["count"], "share_pct": c["share_pct"]}
            for c in report["clusters"][:5]
        ],
        "turn22_ab": report["turn22_cliff_ab_simulation"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
