# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Discipline-general geotechnical & civil engineering verifier (fair-play compliant)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from harness.domain_verifiers._common import (
    collect_artifacts,
    iter_by_ext,
    make_result,
    parse_structured_tables,
    scan_text_placeholders,
    scan_xlsx_integrity,
    to_float,
)

TASK_SPEC: dict[str, Any] = {
    "id": "geotech-civil",
    "title": "Geotechnical, Foundations, Hydraulics & Site Civil Engineering",
    "domain": "geotech-civil",
    "grading": "checks-judge",
    "deliverables": [".xlsx", ".json", ".csv", ".dxf", ".ifc", ".md", ".zip"],
    "governing_standards": [
        "ASTM",
        "AASHTO",
        "AWWA",
        "IBC Chapter 18",
        "ASCE 20",
        "FHWA",
        "USACE",
    ],
    "keywords": [
        "geotechnical", "foundation", "footing", "settlement", "bearing", "soil",
        "compaction", "proctor", "fill", "pile", "pier", "caisson", "mat",
        "spillway", "hydraulic", "stormwater", "grading", "site model", "excavation",
        "retaining", "slope", "landscape", "civil", "ksf", "psf", "subgrade",
    ],
    "fatal_traps": [
        "Do not enter bearing pressure in psf where ksf is expected (factor of 1000 error).",
        "Verify static bearing factor of safety meets project/code minimum (typically FS >= 3.0).",
        "Ensure compaction percentage, settlement, and hydraulic quantities are finite and unit-consistent.",
        "Eliminate all Excel formula errors and NaN/Inf cells.",
    ],
}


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
        blocking.append("No geotechnical/civil deliverables or final message found.")
        directives.append("Produce required civil/geotechnical calculation deliverables before finishing.")
        return make_result(TASK_SPEC, checks, blocking, directives)

    # 1. Generic bearing pressure, FS, compaction & settlement sanity across tables
    geo_errors: list[str] = []
    geo_dirs: list[str] = []
    for src, rows in parse_structured_tables(artifacts):
        for idx, row in enumerate(rows, 1):
            rid = str(row.get("id") or row.get("name") or f"row_{idx}")
            for pkey in ("q_allow_ksf", "q_service_ksf", "bearing_ksf"):
                if pkey in row and row[pkey] not in (None, ""):
                    pv = to_float(row[pkey])
                    if pv is None or not math.isfinite(pv) or pv <= 0:
                        geo_errors.append(f"Invalid bearing pressure {rid}.{pkey}={row[pkey]!r} in {src}.")
                        geo_dirs.append(f"Provide a finite positive ksf value for {rid}.{pkey}.")
                    elif str(row.get("pressure_unit") or "ksf").strip().lower() == "ksf" and pv > 200.0:
                        geo_errors.append(
                            f"Unit/scale trap on {rid}.{pkey}={pv} ksf in {src} "
                            f"(likely psf entered without /1000 conversion)."
                        )
                        geo_dirs.append(f"Convert {rid}.{pkey} from psf to ksf (divide by 1000).")
            for fs_key in ("bearing_fs", "fs_bearing"):
                if fs_key in row and row[fs_key] not in (None, ""):
                    fv = to_float(row[fs_key])
                    if fv is None or not math.isfinite(fv) or fv < 3.0:
                        geo_errors.append(f"Bearing FS below 3.0 on {rid} ({src}): {fs_key}={row[fs_key]!r}.")
                        geo_dirs.append(f"Resize foundation {rid} so static bearing FS >= 3.0.")
            for c_key in ("compaction_pct", "relative_compaction_pct"):
                if c_key in row and row[c_key] not in (None, ""):
                    cv = to_float(row[c_key])
                    if cv is None or not math.isfinite(cv) or cv <= 0.0 or cv > 120.0:
                        geo_errors.append(f"Out-of-range compaction {rid}.{c_key}={row[c_key]!r} in {src}.")
                        geo_dirs.append(f"Verify Proctor compaction percentage bounds (0 < pct <= 120) for {rid}.")
            for s_key in ("settlement_in", "settlement_mm"):
                if s_key in row and row[s_key] not in (None, ""):
                    sv = to_float(row[s_key])
                    if sv is None or not math.isfinite(sv) or sv < 0.0:
                        geo_errors.append(f"Invalid settlement {rid}.{s_key}={row[s_key]!r} in {src}.")
                        geo_dirs.append(f"Provide finite non-negative settlement for {rid}.")
    checks.append({
        "name": "bearing_settlement_compaction_sanity",
        "passed": len(geo_errors) == 0,
        "detail": f"{len(geo_errors)} geotech/civil numeric issue(s)",
    })
    blocking.extend(geo_errors)
    directives.extend(geo_dirs)

    # 2. DXF / IFC basic non-empty readability check
    cad_files = iter_by_ext(artifacts, ".dxf", ".ifc")
    cad_errors: list[str] = []
    for name, data in cad_files:
        text = data.decode("utf-8", "replace")
        if len(text.strip()) < 20:
            cad_errors.append(f"CAD/BIM file {name} appears empty or truncated.")
    checks.append({
        "name": "cad_bim_readability",
        "passed": len(cad_errors) == 0,
        "detail": f"{len(cad_files)} CAD/BIM file(s) checked; {len(cad_errors)} issue(s)",
    })
    blocking.extend(cad_errors)
    if cad_errors:
        directives.append("Re-export non-empty valid DXF/IFC geometry deliverables.")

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
