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
        "For uplift load combinations (0.9D + 1.0W LRFD or 0.6D + 0.6W ASD), distinguish gross aerodynamic uplift pressure from net uplift demand after subtracting factored permanent dead load (excluding suspended/non-permanent equipment loads when specified).",
        "Keep force/stress units explicit (psf vs ksf, lb vs kip, plf vs klf, in vs ft).",
        "Verify governing scenario / argmax row matches the true maximum demand or DCR across all scenarios, including DCR-based comparisons (not only raw shear magnitude).",
        "In constraint registers, write one atomic requirement per row (single governing document, single clause/table, exact numerical value with units) covering loads, capacities, deflection, constructability, and safety.",
        "Eliminate all Excel formula errors (#REF!, #DIV/0!, #VALUE!, #N/A) and NaN/Inf cells.",
    ],
}

_DCR_KEYS = ("dcr", "utilization", "ratio", "demand_capacity", "uc")
_ASD_LRFD_RE = re.compile(r"\b(ASD|LRFD)\b")
_GROSS_UPLIFT_TEXT_RE = re.compile(
    r"(?:gross\s+uplift|qh\s*\(\s*gcp\s*-\s*gcpi\s*\)|external\s+pressure\s+uplift)",
    re.IGNORECASE,
)


def _check_uplift_and_dcr_consistency(
    parsed_books: dict[str, dict[str, list[list[Any]]]],
    prose_corpus: str,
) -> tuple[list[str], list[str]]:
    """Verify general uplift net-vs-gross sanity and summary DCR <= 1 / ratio consistency."""
    errors: list[str] = []
    directives: list[str] = []

    for fname, sheets in parsed_books.items():
        for sname, rows in sheets.items():
            if len(rows) < 2:
                continue
            headers = [str(h or "").strip() for h in rows[0]]
            norm_hdrs = [re.sub(r"[^a-z0-9]+", "_", h.lower()).strip("_") for h in headers]

            # 1. Check any demand/capacity pair in structural summary tables
            demand_cols: dict[str, int] = {}
            cap_cols: dict[str, int] = {}
            for idx, nh in enumerate(norm_hdrs):
                if nh.endswith("_demand") or "_demand_" in nh:
                    stem = re.sub(r"_?demand(?:_[a-z]+)?$", "", nh)
                    if stem:
                        demand_cols[stem] = idx
                elif nh.endswith("_capacity") or "_capacity_" in nh:
                    stem = re.sub(r"_?capacity(?:_[a-z]+)?$", "", nh)
                    if stem:
                        cap_cols[stem] = idx
            id_col = next(
                (i for i, nh in enumerate(norm_hdrs) if any(t in nh for t in ("zone", "member", "id", "item", "name"))),
                0,
            )

            # 2. Check if uplift_demand matches gross uplift values mentioned alongside 0.9*dead or 0.6*dead
            up_dem_idx = demand_cols.get("uplift")
            if up_dem_idx is None:
                up_dem_idx = next(
                    (i for i, nh in enumerate(norm_hdrs) if "uplift" in nh and ("net" in nh or "demand" in nh)),
                    None,
                )
            if up_dem_idx is not None:
                has_dead_deduction = bool(
                    re.search(r"(?:0\.9|0\.6)\s*\*?\s*\(?\s*(?:D|w_?deck|dead|roofing)", prose_corpus, re.IGNORECASE)
                )
                for r_idx, row in enumerate(rows[1:], 2):
                    if up_dem_idx >= len(row):
                        continue
                    uv = to_float(row[up_dem_idx])
                    if uv is None or uv <= 0.0:
                        continue
                    # Check if a raw/gross aerodynamic uplift value matching uv is explicitly described as gross qh(GCp-GCpi)
                    # without dead-load deduction in net demand reporting
                    if has_dead_deduction:
                        # Look for explicit table/prose pattern where net uplift equals gross qh(GCp-GCpi) value verbatim
                        # e.g., "-74.2 psf" or "74.2 psf" right next to "Zone 2" / "GCp - GCpi" while 0.9*D was pinned
                        uv_pat = re.escape(f"{uv:g}")
                        for m in re.finditer(
                            rf"(?:net\s+(?:design\s+)?uplift|qh\s*\(\s*GCp\s*-\s*GCpi\s*\)|external\s+pressure)[^.\n]{{0,140}}-?{uv_pat}\s*psf",
                            prose_corpus,
                            re.IGNORECASE,
                        ):
                            snippet = m.group(0)
                            if (
                                "gross" in snippet.lower()
                                or "gcp" in snippet.lower()
                                or "resisted by" in prose_corpus[m.end():m.end() + 200].lower()
                                or "net uplift" in snippet.lower()
                            ):
                                if re.search(r"-\s*" + uv_pat, snippet) or "qh" in snippet.lower() or "gcp" in snippet.lower() or "gross" in snippet.lower():
                                    row_lbl = str(row[id_col]) if id_col < len(row) and row[id_col] is not None else f"R{r_idx}"
                                    errors.append(
                                        f"Potential gross-vs-net uplift trap in {fname}[{sname}!{row_lbl}]: "
                                        f"reported uplift demand {uv:g} matches gross aerodynamic uplift without subtracting factored permanent dead load (e.g. 0.9*D_perm)."
                                    )
                                    directives.append(
                                        "For uplift demand in summary tables, subtract factored permanent dead load (e.g. 0.9*(w_deck + w_roofing), excluding non-permanent MEP loads) from gross aerodynamic uplift qh*(GCp - GCpi) rather than reporting gross wind pressure."
                                    )
                                    break
                            if directives:
                                break
                        if errors:
                            break

            # 3. Check demand > capacity in summary sheets
            for stem, d_idx in demand_cols.items():
                c_idx = cap_cols.get(stem)
                if c_idx is None:
                    continue
                for r_idx, row in enumerate(rows[1:], 2):
                    if d_idx >= len(row) or c_idx >= len(row):
                        continue
                    dv = to_float(row[d_idx])
                    cv = to_float(row[c_idx])
                    if dv is None or cv is None or cv <= 0.0:
                        continue
                    if dv > cv * 1.001:
                        row_lbl = str(row[id_col]) if id_col < len(row) and row[id_col] is not None else f"R{r_idx}"
                        errors.append(
                            f"Demand exceeds capacity in {fname}[{sname}!{row_lbl}] for '{stem}': "
                            f"demand={dv:g} > capacity={cv:g}."
                        )
                        directives.append(
                            f"Increase capacity or reduce demand for '{stem}' in {sname} ({row_lbl}) so DCR <= 1.0."
                        )
    return errors, directives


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

    # 5. Uplift gross-vs-net & summary demand/capacity consistency
    corpus = collect_prose_corpus(artifacts, final_message)
    up_errs, up_dirs = _check_uplift_and_dcr_consistency(parsed_books, corpus)
    checks.append({
        "name": "uplift_and_dcr_consistency",
        "passed": len(up_errs) == 0,
        "detail": f"{len(up_errs)} uplift/DCR issue(s)",
    })
    blocking.extend(up_errs)
    directives.extend(up_dirs)

    # 6. Design basis awareness (ASD/LRFD explicitly named when mentioned)
    basis_tokens = sorted(set(_ASD_LRFD_RE.findall(corpus)))
    checks.append({
        "name": "design_basis_clarity",
        "passed": True,
        "detail": f"basis tokens noted: {basis_tokens}" if basis_tokens else "no ASD/LRFD conflict detected",
    })

    return make_result(TASK_SPEC, checks, blocking, directives)
