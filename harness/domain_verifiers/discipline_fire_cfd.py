# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Discipline-general fire safety & CFD simulation verifier (fair-play compliant)."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from harness.domain_verifiers._common import (
    CODE_CITATION_RE,
    UNIT_NUMBER_RE,
    collect_artifacts,
    collect_prose_corpus,
    make_result,
    parse_structured_tables,
    scan_text_placeholders,
    scan_xlsx_integrity,
    to_float,
)

TASK_SPEC: dict[str, Any] = {
    "id": "fire-cfd",
    "title": "Fire Protection, Smoke Control, CFD & Mesh Validation",
    "domain": "fire-cfd",
    "grading": "rubric",
    "deliverables": [".md", ".xlsx", ".csv", ".json", ".pdf", ".zip"],
    "governing_standards": [
        "NFPA 72",
        "NFPA 92",
        "NFPA 101",
        "NFPA 13",
        "SFPE",
        "ASTM E119",
        "ASTM E84",
        "IFC",
    ],
    "keywords": [
        "fire", "fds", "cfd", "smoke", "mesh", "resolution", "convergence",
        "residual", "grid", "validation", "heat release", "hrr", "egress",
        "alarm", "suppression", "sprinkler", "tenability", "visibility",
        "temperature", "les", "turbulence", "solver", "time step",
    ],
    "fatal_traps": [
        "Report mesh cell sizes, convergence criteria, and validation tolerances with explicit units.",
        "Ensure solver residuals, cell counts, and temperatures are finite and physically plausible.",
        "Cite applicable governing standards (NFPA, SFPE, ASTM) in validation memos.",
        "Do not leave TODO/TBD placeholders or spreadsheet error tokens in outputs.",
    ],
}

_CONCLUSION_RE = re.compile(r"\b(conclud|recommend|pass(?:ed|es)?|fail(?:ed|s)?|accept(?:ed|able)?|converg)\w*", re.IGNORECASE)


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
        blocking.append("No fire/CFD deliverables or validation memo found.")
        directives.append("Produce required fire/CFD analysis memo and supporting data.")
        return make_result(TASK_SPEC, checks, blocking, directives)

    # 1. Numeric convergence / mesh sanity in structured tables
    num_errors: list[str] = []
    for src, rows in parse_structured_tables(artifacts):
        for idx, row in enumerate(rows, 1):
            for k, v in row.items():
                kl = str(k).strip().lower()
                fv = to_float(v)
                if fv is None:
                    continue
                if "residual" in kl and (not math.isfinite(fv) or fv < 0.0):
                    num_errors.append(f"Invalid residual {k}={v!r} in {src} row {idx}.")
                elif kl in ("cell_count", "n_cells", "mesh_cells", "cells") and (not math.isfinite(fv) or fv <= 0):
                    num_errors.append(f"Invalid mesh cell count {k}={v!r} in {src} row {idx}.")
    checks.append({
        "name": "cfd_mesh_numeric_sanity",
        "passed": len(num_errors) == 0,
        "detail": f"{len(num_errors)} convergence/mesh numeric issue(s)",
    })
    blocking.extend(num_errors)
    if num_errors:
        directives.append("Ensure all solver residuals are finite non-negative and mesh cell counts are positive.")

    # 2. Validation memo completeness (citations, units, conclusion)
    has_citations = bool(CODE_CITATION_RE.search(corpus))
    has_units = bool(UNIT_NUMBER_RE.search(corpus))
    has_conclusion = bool(_CONCLUSION_RE.search(corpus))
    memo_ok = has_citations and has_units and has_conclusion
    checks.append({
        "name": "validation_memo_completeness",
        "passed": memo_ok,
        "detail": f"citations={has_citations}, units={has_units}, conclusion={has_conclusion}",
    })
    if not memo_ok:
        directives.append(
            "Include governing code citations (NFPA/SFPE/ASTM), unit-tagged quantities, and an explicit convergence/validation conclusion."
        )

    # 3. Excel integrity
    xlsx_errs, xlsx_dirs, parsed_books = scan_xlsx_integrity(artifacts)
    checks.append({
        "name": "xlsx_integrity",
        "passed": len(xlsx_errs) == 0,
        "detail": f"{len(parsed_books)} workbook(s) scanned; {len(xlsx_errs)} error(s)",
    })
    blocking.extend(xlsx_errs)
    directives.extend(xlsx_dirs)

    # 4. Placeholder scan
    ph_errs, ph_dirs = scan_text_placeholders(artifacts, final_message)
    checks.append({
        "name": "no_placeholders_or_error_tokens",
        "passed": len(ph_errs) == 0,
        "detail": f"{len(ph_errs)} placeholder/error hit(s)",
    })
    blocking.extend(ph_errs)
    directives.extend(ph_dirs)

    return make_result(TASK_SPEC, checks, blocking, directives)
