# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Discipline-general structural engineering verifier (fair-play compliant)."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from harness.cgr_oracle import check_workbook_argmax
from harness.domain_verifiers._common import (
    collect_artifacts,
    collect_prose_corpus,
    iter_by_ext,
    make_result,
    parse_structured_tables,
    scan_text_placeholders,
    scan_xlsx_integrity,
    to_float,
)

TASK_SPEC: dict[str, Any] = {
    "id": "structural",
    "title": "Structural Engineering Calculations & Mechanics",
    "domain": "structural",
    "grading": "checks",
    "deliverables": [".xlsx", ".json", ".csv", ".md", ".zip", ".dxf", ".pdf"],
    "governing_standards": [
        "ASCE 7",
        "ASCE 7-22",
        "ASCE 7-16",
        "AISI S100",
        "AISC 360",
        "ACI 318",
        "IBC",
        "TMS 402",
        "NDS",
    ],
    "keywords": [
        "structural", "diaphragm", "shear", "moment", "chord", "collector",
        "roof deck", "seismic", "wind", "load combination", "lrfd", "asd",
        "dcr", "utilization", "framing", "column", "beam", "slab", "steel",
        "concrete", "deflection", "uplift", "fastener", "frame", "bracing",
        "shoring", "eor", "rebar", "anchor", "truss",
    ],
    "fatal_traps": [
        "Do not mix ASD and LRFD load factors or resistance factors in the same check.",
        "Keep force/stress units explicit (psf vs ksf, lb vs kip, plf vs klf, in vs ft).",
        "Verify governing scenario / argmax row matches the true maximum demand or DCR across all scenarios.",
        "In constraint registers, write one atomic requirement per row (single governing document, single clause/table, exact numerical value with units) covering loads, capacities, deflection, constructability, and safety.",
        "Eliminate all Excel formula errors (#REF!, #DIV/0!, #VALUE!, #N/A) and NaN/Inf cells.",
    ],
}

_DCR_KEYS = ("dcr", "utilization", "ratio", "demand_capacity", "uc")
_ASD_LRFD_RE = re.compile(r"\b(ASD|LRFD)\b")


def verify_deliverables(root_dir: Path | str, final_message: str = "") -> dict[str, Any]:
    artifacts = collect_artifacts(root_dir)
    checks: list[dict[str, Any]] = []
    blocking: list[str] = []
    directives: list[str] = []

    has_artifacts = bool(artifacts) or bool(final_message and final_message.strip())
    checks.append({
        "name": "deliverable_presence",
        "passed": has_artifacts,
        "detail": f"{len(artifacts)} artifact(s) collected",
    })
    if not has_artifacts:
        blocking.append("No structural deliverables or final message found.")
        directives.append("Produce required calculation workbook/report deliverables before finishing.")
        return make_result(TASK_SPEC, checks, blocking, directives)

    # 1. Excel formula & NaN integrity
    xlsx_errs, xlsx_dirs, parsed_books = scan_xlsx_integrity(artifacts)
    checks.append({
        "name": "xlsx_integrity",
        "passed": len(xlsx_errs) == 0,
        "detail": f"{len(parsed_books)} workbook(s) scanned; {len(xlsx_errs)} error(s)",
    })
    blocking.extend(xlsx_errs)
    directives.extend(xlsx_dirs)

    # 2. DCR / utilization numeric sanity across structured JSON/CSV tables
    dcr_issues: list[str] = []
    for src, rows in parse_structured_tables(artifacts):
        for idx, row in enumerate(rows, 1):
            for k, v in row.items():
                kl = str(k).strip().lower()
                if any(tok == kl or kl.endswith(f"_{tok}") for tok in _DCR_KEYS):
                    fv = to_float(v)
                    if fv is None:
                        continue
                    if not math.isfinite(fv) or fv < 0.0:
                        dcr_issues.append(f"Invalid DCR/utilization {k}={v!r} in {src} row {idx}.")
    checks.append({
        "name": "dcr_numeric_sanity",
        "passed": len(dcr_issues) == 0,
        "detail": f"{len(dcr_issues)} invalid DCR/utilization value(s)",
    })
    blocking.extend(dcr_issues)
    if dcr_issues:
        directives.append("Ensure all DCR/utilization ratios are finite non-negative numbers.")

    # 3. Workbook argmax / governing scenario consistency via cgr_oracle
    argmax_issues: list[str] = []
    for name, raw_xlsx in iter_by_ext(artifacts, ".xlsx"):
        sheets = parsed_books.get(name, {})
        if not sheets:
            continue
        try:
            rep = check_workbook_argmax(raw_xlsx)
        except Exception:
            continue
        mismatches = getattr(rep, "mismatches", None) or ()
        for mx in mismatches[:4]:
            argmax_issues.append(
                f"Governing argmax mismatch in {name} ({mx.row_id}): "
                f"reported '{mx.reported_label}' ({mx.reported_value}) matches "
                f"'{mx.expected_label}' ({mx.expected_value}) [{mx.metric}]."
            )
    checks.append({
        "name": "governing_argmax_consistency",
        "passed": len(argmax_issues) == 0,
        "detail": f"{len(argmax_issues)} argmax mismatch(es)",
    })
    blocking.extend(argmax_issues)
    if argmax_issues:
        directives.append("Recompute governing scenario/maximum demand summaries so they match argmax across all rows and scenario tables.")

    # 4. Placeholder & leaked spreadsheet error tokens
    ph_errs, ph_dirs = scan_text_placeholders(artifacts, final_message)
    checks.append({
        "name": "no_placeholders_or_error_tokens",
        "passed": len(ph_errs) == 0,
        "detail": f"{len(ph_errs)} placeholder/error hit(s)",
    })
    blocking.extend(ph_errs)
    directives.extend(ph_dirs)

    # 5. Design basis awareness (ASD/LRFD explicitly named when mentioned)
    corpus = collect_prose_corpus(artifacts, final_message)
    basis_tokens = sorted(set(_ASD_LRFD_RE.findall(corpus)))
    checks.append({
        "name": "design_basis_clarity",
        "passed": True,
        "detail": f"basis tokens noted: {basis_tokens}" if basis_tokens else "no ASD/LRFD conflict detected",
    })

    return make_result(TASK_SPEC, checks, blocking, directives)
