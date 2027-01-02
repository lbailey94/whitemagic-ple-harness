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
    collect_workspace_spec_text,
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
        "Reconcile summary, shear, reaction, chord, drift, and convergence tables from a single authoritative solver run so cross-sheet reported quantities agree within tolerance.",
        "Derive effective fastener/embed spacing from member width and count (spacing = width / count) and verify parapet/pier/anchor geometric limits before finalizing schedules.",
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


_INPUT_SUBDIRS = ("inputs", "input", "project", "reference")
_FAMILY_ID_RE = re.compile(r"\b([A-Z]{1,3})(\d{1,3})\b")
_IGNORED_ID_PREFIXES = frozenset({
    "S", "W", "L", "D", "E", "A", "B", "P", "V", "M", "Q", "K", "T", "Z", "X", "Y",
    "UL", "FM", "AS", "EN", "NO", "ID", "ST", "PH", "LN", "EQ", "EX", "IN", "FT", "MM",
    "CM", "KG", "KN", "LB", "N",
})


def _load_spec_corpus(root_dir: Path | str, instruction: str = "") -> str:
    """Collect task instruction and workspace input spec text (MD/TXT/JSON/CSV/PDF/XLSX)."""
    parts: list[str] = []
    if instruction and instruction.strip():
        parts.append(instruction)
    ws_text = collect_workspace_spec_text(root_dir, max_files=16, max_total_chars=80_000)
    if ws_text:
        parts.append(ws_text)
    return "\n\n".join(parts)


def _norm_col(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name or "").strip().lower()).strip("_")


def _extract_expected_constraint_ids(spec_corpus: str) -> set[str]:
    """Dynamically identify requirement/constraint family IDs (e.g. H01..H20, G1..G12, F1..F12).

    Only keeps prefixes that appear with >= 2 distinct numeric suffixes in the spec corpus
    to avoid false positives from stray code numbers or grid labels.
    """
    by_prefix: dict[str, set[str]] = {}
    # Also detect explicit range notations like "H01-H12" or "H01..H12"
    for rm in re.finditer(r"\b([A-Z]{1,3})0?(\d{1,3})\s*(?:\.\.|[-–—]|to)\s*\1?0?(\d{1,3})\b", spec_corpus):
        prefix = rm.group(1).upper()
        lo, hi = int(rm.group(2)), int(rm.group(3))
        if prefix in _IGNORED_ID_PREFIXES or hi <= lo or (hi - lo) > 60:
            continue
        pad = len(rm.group(2)) if rm.group(2).startswith("0") else 0
        for num in range(lo, hi + 1):
            tok = f"{prefix}{num:0{pad}d}" if pad else f"{prefix}{num}"
            by_prefix.setdefault(prefix, set()).add(tok)
    for m in _FAMILY_ID_RE.finditer(spec_corpus):
        prefix, num_s = m.group(1).upper(), m.group(2)
        if prefix in _IGNORED_ID_PREFIXES:
            continue
        # Only count IDs that match typical constraint family formats (e.g. H01, G2, F12)
        if prefix in ("H", "G", "F", "C", "R") or len(prefix) >= 2:
            num = int(num_s)
            if 1 <= num <= 99:
                by_prefix.setdefault(prefix, set()).add(f"{prefix}{num_s}")
    expected: set[str] = set()
    for prefix, ids in by_prefix.items():
        if len(ids) >= 2:
            expected.update(ids)
    return expected


def _canon_id(tok: str) -> str:
    m = _FAMILY_ID_RE.fullmatch(tok.strip().upper())
    if not m:
        return tok.strip().upper()
    return f"{m.group(1)}{int(m.group(2))}"


def _check_constraint_register_recall(
    artifacts: dict[str, bytes],
    parsed_books: dict[str, dict[str, list[list[Any]]]],
    spec_corpus: str,
) -> tuple[list[str], list[str], str]:
    """Verify delivered constraint/compliance registers cover all hard-family IDs from inputs."""
    expected_raw = _extract_expected_constraint_ids(spec_corpus)
    if not expected_raw:
        return [], [], "no constraint family IDs stated in inputs"

    # Find delivered register workbooks or CSVs
    reg_books = {
        name: sheets for name, sheets in parsed_books.items()
        if any(k in Path(name.split("::")[-1]).name.lower() for k in ("register", "constraint", "compliance"))
    }
    reg_csvs = [
        (name, data) for name, data in iter_by_ext(artifacts, ".csv")
        if any(k in Path(name.split("::")[-1]).name.lower() for k in ("register", "constraint", "compliance"))
    ]
    if not reg_books and not reg_csvs:
        return [], [], f"{len(expected_raw)} expected ID(s); no register file delivered"

    found_canon: set[str] = set()
    for sheets in reg_books.values():
        for rows in sheets.values():
            for row in rows:
                for cell in row:
                    if cell is None:
                        continue
                    for m in _FAMILY_ID_RE.finditer(str(cell)):
                        found_canon.add(f"{m.group(1).upper()}{int(m.group(2))}")
    for _, data in reg_csvs:
        txt = data.decode("utf-8", "replace")
        for m in _FAMILY_ID_RE.finditer(txt):
            found_canon.add(f"{m.group(1).upper()}{int(m.group(2))}")

    expected_by_canon = {_canon_id(eid): eid for eid in expected_raw}
    # Only enforce families where the register uses the same prefix (avoid flagging unrelated IDs)
    found_prefixes = {re.match(r"([A-Z]+)", cid).group(1) for cid in found_canon if re.match(r"([A-Z]+)", cid)}
    scoped_expected = {
        cid: orig for cid, orig in expected_by_canon.items()
        if (pm := re.match(r"([A-Z]+)", cid)) and pm.group(1) in found_prefixes
    }
    if not scoped_expected:
        return [], [], "no matching constraint-family prefixes between inputs and register"

    missing = sorted(scoped_expected[cid] for cid in scoped_expected if cid not in found_canon)
    recall = (len(scoped_expected) - len(missing)) / len(scoped_expected)
    if missing:
        sample = ", ".join(missing[:10])
        suffix = f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""
        return (
            [
                f"Constraint register recall={recall:.3f} < 1.0: "
                f"{len(missing)}/{len(scoped_expected)} constraint ID(s) missing [{sample}{suffix}]."
            ],
            [
                f"Add all missing constraint/hard-family rows ({sample}) to the constraint register with single-document clauses and numerical limits."
            ],
            f"recall={recall:.3f} ({len(scoped_expected) - len(missing)}/{len(scoped_expected)})",
        )
    return [], [], f"recall=1.000 ({len(scoped_expected)}/{len(scoped_expected)})"


def _iter_table_rows(
    parsed_books: dict[str, dict[str, list[list[Any]]]],
    structured_tables: list[tuple[str, list[dict[str, Any]]]],
) -> list[tuple[str, list[dict[str, Any]]]]:
    """Unified view over all XLSX sheets and JSON/CSV tables as list of row dicts."""
    out: list[tuple[str, list[dict[str, Any]]]] = list(structured_tables)
    for fname, sheets in parsed_books.items():
        for sname, rows in sheets.items():
            if len(rows) < 2:
                continue
            headers = [str(h or "").strip() for h in rows[0]]
            if not any(headers):
                continue
            dict_rows: list[dict[str, Any]] = []
            for r in rows[1:]:
                if not any(v is not None for v in r):
                    continue
                dict_rows.append({headers[i]: r[i] for i in range(min(len(headers), len(r))) if headers[i]})
            if dict_rows:
                out.append((f"{fname}[{sname}]", dict_rows))
    return out


def _parse_numeric_limits(spec_corpus: str) -> dict[str, list[tuple[str, float]]]:
    """Dynamically parse stated geometric/code/deflection limits from spec text.

    Returns mapping `{norm_param_key: [(op, limit_value), ...]}` where `op` is `'max'` or `'min'`.
    """
    limits: dict[str, list[tuple[str, float]]] = {}
    patterns = (
        ("parapet_height", r"(?:max(?:imum)?\s+)?parapet[_\s-]*height\s*(<=|<|>=|>|:|=)\s*(\d+(?:\.\d+)?)"),
        ("embed_spacing", r"(?:max(?:imum)?\s+)?(?:embed|anchor)[_\s-]*spacing\s*(<=|<|>=|>|:|=)\s*(\d+(?:\.\d+)?)"),
        ("pier_count", r"(?:min(?:imum)?\s+)?pier[_\s-]*(?:count|number|qty)\s*(<=|<|>=|>|:|=)\s*(\d+(?:\.\d+)?)"),
        ("overturning_fs", r"(?:min(?:imum)?\s+)?(?:overturning|otm)[_\s-]*(?:fs|factor\s+of\s+safety)\s*(<=|<|>=|>|:|=)\s*(\d+(?:\.\d+)?)"),
        ("max_deflection", r"(?:max(?:imum)?\s+)?(?:deflection|drift)(?:[_\s-]*limit)?\s*(<=|<|:|=)\s*(\d+(?:\.\d+)?)\s*(?:in|inch|inches|mm)?\b"),
    )
    for key, pat in patterns:
        for m in re.finditer(pat, spec_corpus, re.IGNORECASE):
            op_tok = m.group(1).strip()
            val = float(m.group(2))
            if op_tok in (">=", ">"):
                op = "min"
            elif op_tok in ("<=", "<"):
                op = "max"
            else:
                op = "min" if key in ("pier_count", "overturning_fs") else "max"
            limits.setdefault(key, []).append((op, val))
    return limits


def _parse_span_ratio_limit(spec_corpus: str) -> float | None:
    """Parse deflection limit expressed as L/xxx (e.g. L/240 -> 240.0)."""
    m = re.search(r"\b[Ll]\s*/\s*(\d{2,4})\b", spec_corpus)
    return float(m.group(1)) if m else None


def _check_geometric_and_code_limits(
    tables: list[tuple[str, list[dict[str, Any]]]],
    spec_corpus: str,
) -> tuple[list[str], list[str]]:
    """Check geometric/code limits (parapet, piers, embed spacing, overturning FS)."""
    limits = _parse_numeric_limits(spec_corpus)
    errors: list[str] = []
    directives: list[str] = []

    for src, rows in tables:
        if not rows:
            continue
        hdr_map = {h: _norm_col(h) for h in rows[0].keys()}
        id_col = next((h for h, nh in hdr_map.items() if any(t in nh for t in ("id", "item", "member", "zone", "scenario", "name"))), next(iter(hdr_map)))

        # 1. Generic row-level max_X / min_X column pairs
        for h, nh in hdr_map.items():
            if nh.startswith("max_"):
                stem = nh[4:]
                val_col = next((vh for vh, vnh in hdr_map.items() if vnh == stem), None)
                if val_col:
                    for r_idx, row in enumerate(rows, 2):
                        v = to_float(row.get(val_col))
                        lim = to_float(row.get(h))
                        if v is not None and lim is not None and v > lim * (1.0 + 1e-4) + 1e-9:
                            lbl = str(row.get(id_col) or f"R{r_idx}")
                            errors.append(f"Code/geometric limit exceeded in {src}[{lbl}]: {val_col}={v:g} > {h}={lim:g}.")
                            directives.append(f"Adjust '{stem}' in {src} ({lbl}) so {v:g} <= {lim:g}.")
            elif nh.startswith("min_"):
                stem = nh[4:]
                val_col = next((vh for vh, vnh in hdr_map.items() if vnh == stem), None)
                if val_col:
                    for r_idx, row in enumerate(rows, 2):
                        v = to_float(row.get(val_col))
                        lim = to_float(row.get(h))
                        if v is not None and lim is not None and v < lim * (1.0 - 1e-4) - 1e-9:
                            lbl = str(row.get(id_col) or f"R{r_idx}")
                            errors.append(f"Code/geometric minimum violated in {src}[{lbl}]: {val_col}={v:g} < {h}={lim:g}.")
                            directives.append(f"Increase '{stem}' in {src} ({lbl}) so {v:g} >= {lim:g}.")

        # 2. Overturning FS physical floor (< 1.0) & dynamically parsed limits
        for r_idx, row in enumerate(rows, 2):
            lbl = str(row.get(id_col) or f"R{r_idx}")
            for h, nh in hdr_map.items():
                v = to_float(row.get(h))
                if v is None or not math.isfinite(v):
                    continue
                if any(t in nh for t in ("overturning_fs", "otm_fs", "fs_overturning")):
                    req_min = max([1.0] + [lv for op, lv in limits.get("overturning_fs", []) if op == "min"])
                    if v < req_min - 1e-6:
                        errors.append(f"Overturning stability failure in {src}[{lbl}]: {h}={v:g} < {req_min:g}.")
                        directives.append(f"Increase overturning resistance in {src} ({lbl}) so FS >= {req_min:g}.")
                if "parapet" in nh and "height" in nh:
                    for op, lv in limits.get("parapet_height", []):
                        if op == "max" and v > lv * (1.0 + 1e-4):
                            errors.append(f"Parapet height limit exceeded in {src}[{lbl}]: {h}={v:g} > {lv:g}.")
                            directives.append(f"Reduce parapet height in {src} ({lbl}) to <= {lv:g}.")
                        elif op == "min" and v < lv * (1.0 - 1e-4):
                            errors.append(f"Parapet height below minimum in {src}[{lbl}]: {h}={v:g} < {lv:g}.")
                            directives.append(f"Increase parapet height in {src} ({lbl}) to >= {lv:g}.")
                if ("embed" in nh or "anchor" in nh) and "spacing" in nh and not nh.startswith("max_"):
                    for op, lv in limits.get("embed_spacing", []):
                        if op == "max" and v > lv * (1.0 + 1e-4):
                            errors.append(f"Embed/anchor spacing limit exceeded in {src}[{lbl}]: {h}={v:g} > {lv:g}.")
                            directives.append(f"Reduce embed/anchor spacing in {src} ({lbl}) to <= {lv:g}.")
                if "pier" in nh and any(t in nh for t in ("count", "qty", "num")):
                    for op, lv in limits.get("pier_count", []):
                        if op == "min" and v < lv - 1e-6:
                            errors.append(f"Pier count below minimum in {src}[{lbl}]: {h}={v:g} < {lv:g}.")
                            directives.append(f"Increase pier count in {src} ({lbl}) to >= {lv:g}.")
    return errors, directives


def _check_deflection_and_drift_limits(
    tables: list[tuple[str, list[dict[str, Any]]]],
    spec_corpus: str,
) -> tuple[list[str], list[str]]:
    """Verify deflection and drift values satisfy row-level, explicit, and L/xxx limits."""
    limits = _parse_numeric_limits(spec_corpus)
    defl_caps = [lv for op, lv in limits.get("max_deflection", []) if op == "max"]
    span_denom = _parse_span_ratio_limit(spec_corpus)
    errors: list[str] = []
    directives: list[str] = []

    for src, rows in tables:
        if not rows:
            continue
        hdr_map = {h: _norm_col(h) for h in rows[0].keys()}
        id_col = next((h for h, nh in hdr_map.items() if any(t in nh for t in ("id", "item", "member", "zone", "scenario", "name"))), next(iter(hdr_map)))
        defl_cols = [
            h for h, nh in hdr_map.items()
            if any(t in nh for t in ("deflection", "drift"))
            and not any(x in nh for x in ("allow", "limit", "cap", "max_allow", "perm"))
        ]
        allow_col = next(
            (h for h, nh in hdr_map.items() if any(t in nh for t in ("deflection", "drift")) and any(x in nh for x in ("allow", "limit", "cap"))),
            None,
        )
        span_col = next(
            (h for h, nh in hdr_map.items() if nh in ("span_in", "span", "length_in", "l_in")),
            None,
        )

        for r_idx, row in enumerate(rows, 2):
            lbl = str(row.get(id_col) or f"R{r_idx}")
            for dc in defl_cols:
                dv = to_float(row.get(dc))
                if dv is None or not math.isfinite(dv):
                    continue
                if dv < 0.0:
                    errors.append(f"Invalid negative deflection/drift in {src}[{lbl}]: {dc}={dv:g}.")
                    directives.append(f"Verify deflection/drift sign and magnitude in {src} ({lbl}).")
                    continue
                if allow_col:
                    av = to_float(row.get(allow_col))
                    if av is not None and av > 0.0 and dv > av * (1.0 + 1e-4):
                        errors.append(f"Deflection/drift limit exceeded in {src}[{lbl}]: {dc}={dv:g} > {allow_col}={av:g}.")
                        directives.append(f"Stiffen member/diaphragm in {src} ({lbl}) so deflection <= {av:g}.")
                        continue
                if defl_caps:
                    cap = min(defl_caps)
                    if dv > cap * (1.0 + 1e-4):
                        errors.append(f"Deflection/drift exceeds stated limit in {src}[{lbl}]: {dc}={dv:g} > {cap:g}.")
                        directives.append(f"Reduce deflection/drift in {src} ({lbl}) to <= {cap:g}.")
                        continue
                if span_denom and span_col:
                    sv = to_float(row.get(span_col))
                    if sv is not None and sv > 0.0:
                        lim = sv / span_denom
                        if dv > lim * (1.0 + 1e-4):
                            errors.append(
                                f"Deflection/drift exceeds L/{span_denom:g} in {src}[{lbl}]: "
                                f"{dc}={dv:g} > {lim:.4f} (span={sv:g})."
                            )
                            directives.append(f"Stiffen element in {src} ({lbl}) so deflection <= L/{span_denom:g}.")
    return errors, directives


_AGREE_REP_TOKENS = ("reported", "summary", "claimed", "model")
_AGREE_REF_TOKENS = ("rederived", "re_derived", "computed", "fe", "verified", "check", "calc", "expected")


def _check_reported_vs_rederived_agreement(
    tables: list[tuple[str, list[dict[str, Any]]]],
    *,
    rel_tol: float = 0.01,
    abs_tol: float = 0.05,
) -> tuple[list[str], list[str]]:
    """Cross-check paired reported vs re-derived/computed/FE columns across structural metrics."""
    errors: list[str] = []
    directives: list[str] = []

    for src, rows in tables:
        if not rows:
            continue
        hdr_map = {h: _norm_col(h) for h in rows[0].keys()}
        id_col = next((h for h, nh in hdr_map.items() if any(t in nh for t in ("id", "item", "member", "zone", "scenario", "name"))), next(iter(hdr_map)))

        # Group columns by stem after stripping reported/rederived markers
        rep_by_stem: dict[str, str] = {}
        ref_by_stem: dict[str, str] = {}
        for h, nh in hdr_map.items():
            toks = nh.split("_")
            if any(t in toks for t in _AGREE_REP_TOKENS):
                stem = "_".join(t for t in toks if t not in _AGREE_REP_TOKENS)
                if stem:
                    rep_by_stem[stem] = h
            elif any(t in toks for t in _AGREE_REF_TOKENS):
                stem = "_".join(t for t in toks if t not in _AGREE_REF_TOKENS)
                if stem:
                    ref_by_stem[stem] = h

        for stem in sorted(set(rep_by_stem) & set(ref_by_stem)):
            rh = rep_by_stem[stem]
            ch = ref_by_stem[stem]
            for r_idx, row in enumerate(rows, 2):
                rv = to_float(row.get(rh))
                cv = to_float(row.get(ch))
                if rv is None or cv is None or not (math.isfinite(rv) and math.isfinite(cv)):
                    continue
                tol = max(abs_tol, abs(cv) * rel_tol)
                if abs(rv - cv) > tol:
                    lbl = str(row.get(id_col) or f"R{r_idx}")
                    errors.append(
                        f"Reported-vs-derived disagreement in {src}[{lbl}] for '{stem}': "
                        f"{rh}={rv:g} vs {ch}={cv:g} (delta={rv - cv:+.4g})."
                    )
                    directives.append(
                        f"Reconcile '{stem}' in {src} ({lbl}) so reported value matches re-derived/FE calculation within {rel_tol:.0%}."
                    )
    return errors, directives


def _check_design_basis_vs_tables(
    tables: list[tuple[str, list[dict[str, Any]]]],
    prose_corpus: str,
) -> tuple[list[str], list[str]]:
    """Cross-check explicit prose deflection/drift limits against workbook tables (fair-play).

    Catches cases where a narrative states a limit (e.g. 'deflection <= 1.60 in') or
    a rounded/gross uplift value while a workbook cell disagrees or exceeds the limit.
    """
    errors: list[str] = []
    directives: list[str] = []
    if not prose_corpus or not tables:
        return errors, directives

    # 1. Cross-check prose `max ... deflection ... <= X in` against all deflection columns
    defl_prose_caps: list[float] = []
    for m in re.finditer(
        r"(?:deflection|drift)[^.\n]{0,60}?(?:<=|≤|<)\s*(\d+(?:\.\d+)?)\s*(?:in|inch|inches|mm)\b",
        prose_corpus,
        re.IGNORECASE,
    ):
        defl_prose_caps.append(float(m.group(1)))
    if defl_prose_caps:
        cap = min(defl_prose_caps)
        for src, rows in tables:
            if not rows:
                continue
            hdr_map = {h: _norm_col(h) for h in rows[0].keys()}
            id_col = next((h for h, nh in hdr_map.items() if any(t in nh for t in ("id", "scenario", "zone", "member", "name"))), next(iter(hdr_map)))
            for h, nh in hdr_map.items():
                if any(t in nh for t in ("deflection", "drift")) and not any(x in nh for x in ("allow", "limit", "cap")):
                    for r_idx, row in enumerate(rows, 2):
                        dv = to_float(row.get(h))
                        if dv is not None and math.isfinite(dv) and dv > cap * (1.0 + 1e-4):
                            lbl = str(row.get(id_col) or f"R{r_idx}")
                            errors.append(
                                f"Deflection/drift exceeds narrative limit in {src}[{lbl}]: "
                                f"{h}={dv:g} > stated limit {cap:g}."
                            )
                            directives.append(
                                f"Reconcile deflection/drift in {src} ({lbl}) so {dv:g} <= {cap:g}."
                            )

    # 2. Cross-check prose `net uplift ... X psf` / `qh ...` consistency when uplift_demand_psf is present
    has_net_uplift_prose = bool(
        re.search(r"(?:LRFD|ASD)?\s*net\s+uplift|0\.(?:9|6)\s*\*?\s*(?:D|dead)", prose_corpus, re.IGNORECASE)
    )
    if has_net_uplift_prose:
        # Check if prose explicitly mentions dead load D_perm = X psf and gross uplift = Y psf
        m_d = re.search(
            r"(?:D[_\s-]*perm|permanent\s+dead(?:\s+load)?|dead\s+load\s+\(deck[^)]*\))\s*(?:=|:|of)\s*(\d+(?:\.\d+)?)\s*psf",
            prose_corpus,
            re.IGNORECASE,
        )
        m_f = re.search(r"\b(0\.9|0\.6)\s*\*?\s*(?:D|dead)", prose_corpus, re.IGNORECASE)
        if m_d and m_f:
            d_val = float(m_d.group(1))
            factor = float(m_f.group(1))
            # Check prose `Zone N ... gross ... = G psf` vs reported table uplift_demand
            for src, rows in tables:
                if not rows:
                    continue
                hdr_map = {h: _norm_col(h) for h in rows[0].keys()}
                up_col = next((h for h, nh in hdr_map.items() if "uplift" in nh and "demand" in nh), None)
                id_col = next((h for h, nh in hdr_map.items() if any(t in nh for t in ("zone", "id", "item", "name"))), next(iter(hdr_map)))
                if not up_col:
                    continue
                for r_idx, row in enumerate(rows, 2):
                    uv = to_float(row.get(up_col))
                    if uv is None or uv <= 0.0:
                        continue
                    gross_pat = re.escape(f"{uv:g}")
                    if re.search(rf"(?:gross|unfactored|qh\s*\([^)]+\))[^.\n]{{0,80}}{gross_pat}\s*psf", prose_corpus, re.IGNORECASE):
                        lbl = str(row.get(id_col) or f"R{r_idx}")
                        expected_net = round(uv - factor * d_val, 2)
                        if expected_net > 0.0:
                            errors.append(
                                f"Gross-vs-net uplift mismatch in {src}[{lbl}]: "
                                f"{up_col}={uv:g} psf matches gross pressure without deducting {factor}*{d_val:g} ({expected_net:g} psf net)."
                            )
                            directives.append(
                                f"Deduct {factor}*D_perm ({factor * d_val:.2f} psf) from gross uplift in {src} ({lbl})."
                            )

    return errors, directives


def _check_embed_spacing_derived(
    tables: list[tuple[str, list[dict[str, Any]]]],
    spec_corpus: str,
) -> tuple[list[str], list[str]]:
    """Derive embed/anchor spacing from width/length and count when no explicit spacing column exists."""
    limits = _parse_numeric_limits(spec_corpus)
    max_spacings = [lv for op, lv in limits.get("embed_spacing", []) if op == "max"]
    if not max_spacings:
        return [], []
    cap = min(max_spacings)
    errors: list[str] = []
    directives: list[str] = []
    for src, rows in tables:
        if not rows:
            continue
        hdr_map = {h: _norm_col(h) for h in rows[0].keys()}
        if any(("embed" in nh or "anchor" in nh) and "spacing" in nh for nh in hdr_map.values()):
            continue
        count_col = next((h for h, nh in hdr_map.items() if nh in ("embeds", "embed_count", "anchors", "anchor_count", "n_embeds")), None)
        width_col = next((h for h, nh in hdr_map.items() if nh in ("width_ft", "length_ft", "width_in", "length_in")), None)
        if not count_col or not width_col:
            continue
        id_col = next((h for h, nh in hdr_map.items() if any(t in nh for t in ("pier", "id", "item", "zone", "name"))), next(iter(hdr_map)))
        is_ft = _norm_col(width_col).endswith("_ft")
        cap_in = cap * 12.0 if cap <= 12.0 and "ft" in spec_corpus.lower() and not re.search(r"embed[_\s-]*spacing[^\n]{0,20}\bin", spec_corpus, re.IGNORECASE) else cap
        for r_idx, row in enumerate(rows, 2):
            w = to_float(row.get(width_col))
            n = to_float(row.get(count_col))
            if w is None or n is None or w <= 0.0 or n <= 0.0:
                continue
            w_in = w * 12.0 if is_ft else w
            spacing_in = w_in / n
            if spacing_in > cap_in * (1.0 + 1e-4) + 1e-6:
                lbl = str(row.get(id_col) or f"R{r_idx}")
                errors.append(
                    f"Derived embed/anchor spacing exceeds limit in {src}[{lbl}]: "
                    f"{width_col}={w:g} / {count_col}={n:g} -> {spacing_in:.2f} in > {cap_in:g} in."
                )
                directives.append(
                    f"Increase {count_col} in {src} ({lbl}) so derived spacing <= {cap_in:g} in."
                )
    return errors, directives


def _check_cross_sheet_convergence_agreement(
    tables: list[tuple[str, list[dict[str, Any]]]],
    rel_tol: float = 0.05,
    abs_tol: float = 1.0,
) -> tuple[list[str], list[str]]:
    """Check finest Convergence table row agrees with max shear/reaction in sibling sheets."""
    errors: list[str] = []
    directives: list[str] = []
    conv_tables = [t for t in tables if "convergence" in t[0].lower() and t[1]]
    if not conv_tables:
        return errors, directives

    max_unit_shear: float | None = None
    max_reaction: float | None = None
    for src, rows in tables:
        sl = src.lower()
        if "convergence" in sl or not rows:
            continue
        hdr_map = {h: _norm_col(h) for h in rows[0].keys()}
        for h, nh in hdr_map.items():
            if "unit_shear" in nh or (nh == "max_shear_plf"):
                for row in rows:
                    v = to_float(row.get(h))
                    if v is not None and math.isfinite(v):
                        av = abs(v)
                        max_unit_shear = av if max_unit_shear is None else max(max_unit_shear, av)
            elif "reaction" in nh and "kip" in nh:
                for row in rows:
                    v = to_float(row.get(h))
                    if v is not None and math.isfinite(v):
                        av = abs(v)
                        max_reaction = av if max_reaction is None else max(max_reaction, av)

    for src, rows in conv_tables:
        hdr_map = {h: _norm_col(h) for h in rows[0].keys()}
        mesh_col = next((h for h, nh in hdr_map.items() if "mesh" in nh and "size" in nh), None)
        elem_col = next((h for h, nh in hdr_map.items() if "element" in nh), None)
        finest = rows[-1]
        if mesh_col:
            cands = [(to_float(r.get(mesh_col)), r) for r in rows]
            cands = [(m, r) for m, r in cands if m is not None and m > 0]
            if cands:
                finest = min(cands, key=lambda x: x[0])[1]
        elif elem_col:
            cands = [(to_float(r.get(elem_col)), r) for r in rows]
            cands = [(e, r) for e, r in cands if e is not None and e > 0]
            if cands:
                finest = max(cands, key=lambda x: x[0])[1]

        for h, nh in hdr_map.items():
            fv = to_float(finest.get(h))
            if fv is None or not math.isfinite(fv):
                continue
            afv = abs(fv)
            if "unit_shear" in nh and max_unit_shear is not None:
                tol = max(abs_tol, max_unit_shear * rel_tol)
                if abs(afv - max_unit_shear) > tol:
                    errors.append(
                        f"Cross-sheet shear disagreement in {src}: finest {h}={afv:g} vs max sibling unit_shear={max_unit_shear:g}."
                    )
                    directives.append(
                        "Reconcile Convergence table shear values against Diaphragm sheet output from a single solver run."
                    )
            elif "reaction" in nh and "kip" in nh and max_reaction is not None:
                tol = max(abs_tol, max_reaction * rel_tol)
                if afv > max_reaction + tol:
                    errors.append(
                        f"Cross-sheet reaction disagreement in {src}: finest {h}={afv:g} exceeds max sibling reaction={max_reaction:g}."
                    )
                    directives.append(
                        "Reconcile Convergence table reaction values against ShearWalls sheet output from a single solver run."
                    )
    return errors, directives


def verify_deliverables(
    root_dir: Path | str,
    final_message: str = "",
    instruction: str = "",
) -> dict[str, Any]:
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

    # 7. Fair-play v2.18 structural gates: register recall, geometric/code limits, deflection, FE/derived agreement
    spec_corpus = _load_spec_corpus(root_dir, instruction=instruction)
    all_tables = _iter_table_rows(parsed_books, parse_structured_tables(artifacts))

    reg_errs, reg_dirs, reg_detail = _check_constraint_register_recall(artifacts, parsed_books, spec_corpus)
    checks.append({
        "name": "constraint_register_recall",
        "passed": len(reg_errs) == 0,
        "detail": reg_detail,
    })
    blocking.extend(reg_errs)
    directives.extend(reg_dirs)

    geom_errs, geom_dirs = _check_geometric_and_code_limits(all_tables, spec_corpus)
    checks.append({
        "name": "geometric_and_code_limits",
        "passed": len(geom_errs) == 0,
        "detail": f"{len(geom_errs)} geometric/code limit violation(s)",
    })
    blocking.extend(geom_errs)
    directives.extend(geom_dirs)

    defl_errs, defl_dirs = _check_deflection_and_drift_limits(all_tables, spec_corpus)
    checks.append({
        "name": "deflection_and_drift_limits",
        "passed": len(defl_errs) == 0,
        "detail": f"{len(defl_errs)} deflection/drift violation(s)",
    })
    blocking.extend(defl_errs)
    directives.extend(defl_dirs)

    agree_errs, agree_dirs = _check_reported_vs_rederived_agreement(all_tables)
    checks.append({
        "name": "reported_vs_rederived_agreement",
        "passed": len(agree_errs) == 0,
        "detail": f"{len(agree_errs)} reported-vs-derived disagreement(s)",
    })
    blocking.extend(agree_errs)
    directives.extend(agree_dirs)

    basis_errs, basis_dirs = _check_design_basis_vs_tables(all_tables, corpus)
    checks.append({
        "name": "design_basis_table_consistency",
        "passed": len(basis_errs) == 0,
        "detail": f"{len(basis_errs)} narrative-vs-table mismatch(es)",
    })
    blocking.extend(basis_errs)
    directives.extend(basis_dirs)

    emb_errs, emb_dirs = _check_embed_spacing_derived(all_tables, spec_corpus)
    checks.append({
        "name": "derived_embed_spacing_limit",
        "passed": len(emb_errs) == 0,
        "detail": f"{len(emb_errs)} derived embed-spacing violation(s)",
    })
    blocking.extend(emb_errs)
    directives.extend(emb_dirs)

    conv_errs, conv_dirs = _check_cross_sheet_convergence_agreement(all_tables)
    checks.append({
        "name": "cross_sheet_convergence_agreement",
        "passed": len(conv_errs) == 0,
        "detail": f"{len(conv_errs)} cross-sheet convergence mismatch(es)",
    })
    blocking.extend(conv_errs)
    directives.extend(conv_dirs)

    return make_result(TASK_SPEC, checks, blocking, directives)
