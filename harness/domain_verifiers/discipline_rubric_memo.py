# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Discipline-general rubric memo, spec, cost/BOM & SSOT verifier (fair-play compliant)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from harness.as3_upgrades import extract_artifact_metrics
from harness.domain_verifiers._common import (
    CODE_CITATION_RE,
    UNIT_NUMBER_RE,
    collect_artifacts,
    collect_prose_corpus,
    iter_by_ext,
    make_result,
    scan_text_placeholders,
    scan_xlsx_integrity,
)

TASK_SPEC: dict[str, Any] = {
    "id": "rubric-memo",
    "title": "Engineering Memos, Specifications, Cost Estimates & Bundles",
    "domain": "rubric-memo",
    "grading": "rubric",
    "deliverables": [".md", ".txt", ".pdf", ".xlsx", ".json", ".csv", ".zip"],
    "governing_standards": [
        "IBC",
        "ASCE",
        "ASTM",
        "NFPA",
        "IEEE",
        "ASHRAE",
        "NEC",
        "AISC",
        "ACI",
    ],
    "keywords": [
        "memo", "memorandum", "report", "specification", "spec", "estimate",
        "cost", "bom", "takeoff", "summary", "review", "response", "reply",
        "letter", "submittal", "basis", "assumptions", "superseded", "revision",
        "deliverable", "package", "compliance",
    ],
    "fatal_traps": [
        "Cite governing codes/standards and state calculation basis/assumptions explicitly.",
        "Tag quantitative metrics with explicit engineering units.",
        "Eliminate all #REF!/#DIV/0!/#VALUE!/#N/A errors, NaN/Inf, and TODO/TBD placeholders.",
        "Keep numeric claims consistent across JSON, CSV, XLSX, and markdown artifacts (SSOT parity).",
        "Identify and disregard superseded revisions when multiple document versions exist.",
    ],
}

_BASIS_RE = re.compile(r"\b(basis|assumption|methodology|criteria|governing|code|standard|scope)\b", re.IGNORECASE)
_SUPERSEDED_RE = re.compile(r"\b(supersed|obsolete|void|replaced by|prior rev|rev\.?\s*\d+)\b", re.IGNORECASE)


def _check_cross_artifact_ssot(artifacts: dict[str, bytes]) -> list[str]:
    """Flag obvious numeric drift for identical normalized keys across structured files."""
    per_file: dict[str, dict[str, float]] = {}
    for name, data in iter_by_ext(artifacts, ".json", ".csv", ".xlsx"):
        try:
            metrics = extract_artifact_metrics(name, data)
        except Exception:
            continue
        if metrics:
            per_file[name] = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
    if len(per_file) < 2:
        return []
    seen: dict[str, tuple[str, float]] = {}
    drifts: list[str] = []
    for fname, mmap in per_file.items():
        for k, val in mmap.items():
            if k not in seen:
                seen[k] = (fname, val)
                continue
            prev_file, prev_val = seen[k]
            if prev_file == fname:
                continue
            denom = max(abs(prev_val), abs(val), 1e-9)
            if abs(prev_val - val) / denom > 0.05 and abs(prev_val - val) > 1e-3:
                drifts.append(
                    f"SSOT drift on '{k}': {prev_file}={prev_val:g} vs {fname}={val:g}."
                )
                if len(drifts) >= 5:
                    return drifts
    return drifts


def verify_deliverables(root_dir: Path | str, final_message: str = "") -> dict[str, Any]:
    artifacts = collect_artifacts(root_dir)
    checks: list[dict[str, Any]] = []
    blocking: list[str] = []
    directives: list[str] = []

    corpus = collect_prose_corpus(artifacts, final_message)
    has_content = bool(artifacts) or bool(corpus.strip())
    checks.append({
        "name": "deliverable_presence",
        "passed": has_content,
        "detail": f"{len(artifacts)} artifact(s), {len(corpus)} prose char(s)",
    })
    if not has_content:
        blocking.append("No deliverables or memo text found.")
        directives.append("Produce a non-empty engineering memo/bundle before finishing.")
        return make_result(TASK_SPEC, checks, blocking, directives)

    # 1. Governing code citations
    has_citations = bool(CODE_CITATION_RE.search(corpus))
    checks.append({
        "name": "governing_code_citations",
        "passed": has_citations,
        "detail": "code citation found" if has_citations else "no standard citation detected",
    })
    if not has_citations:
        directives.append("Cite applicable governing codes/standards in the memo or final summary.")

    # 2. Explicit calculation basis / assumptions
    has_basis = bool(_BASIS_RE.search(corpus))
    checks.append({
        "name": "explicit_calculation_basis",
        "passed": has_basis,
        "detail": "basis/assumptions language found" if has_basis else "basis/assumptions section missing",
    })
    if not has_basis:
        directives.append("State the calculation basis, assumptions, and governing criteria explicitly.")

    # 3. Unit-tagged numbers
    unit_hits = len(UNIT_NUMBER_RE.findall(corpus))
    checks.append({
        "name": "unit_tagged_quantities",
        "passed": unit_hits > 0,
        "detail": f"{unit_hits} unit-tagged value(s) detected",
    })
    if unit_hits == 0:
        directives.append("Include explicit engineering units alongside quantitative results.")

    # 4. Superseded-document awareness (informational)
    superseded_noted = bool(_SUPERSEDED_RE.search(corpus))
    checks.append({
        "name": "superseded_doc_awareness",
        "passed": True,
        "detail": "superseded/revision tracking referenced" if superseded_noted else "no superseded-doc conflict noted",
    })

    # 5. Excel integrity
    xlsx_errs, xlsx_dirs, parsed_books = scan_xlsx_integrity(artifacts)
    checks.append({
        "name": "xlsx_integrity",
        "passed": len(xlsx_errs) == 0,
        "detail": f"{len(parsed_books)} workbook(s) scanned; {len(xlsx_errs)} error(s)",
    })
    blocking.extend(xlsx_errs)
    directives.extend(xlsx_dirs)

    # 6. Placeholders & error tokens
    ph_errs, ph_dirs = scan_text_placeholders(artifacts, final_message)
    checks.append({
        "name": "no_placeholders_or_error_tokens",
        "passed": len(ph_errs) == 0,
        "detail": f"{len(ph_errs)} placeholder/error hit(s)",
    })
    blocking.extend(ph_errs)
    directives.extend(ph_dirs)

    # 7. Cross-artifact SSOT parity via as3_upgrades
    ssot_drifts = _check_cross_artifact_ssot(artifacts)
    checks.append({
        "name": "cross_artifact_ssot_parity",
        "passed": len(ssot_drifts) == 0,
        "detail": f"{len(ssot_drifts)} SSOT drift(s) detected",
    })
    blocking.extend(ssot_drifts)
    if ssot_drifts:
        directives.append("Reconcile conflicting numeric metrics across JSON, CSV, and XLSX deliverables.")

    return make_result(TASK_SPEC, checks, blocking, directives)
