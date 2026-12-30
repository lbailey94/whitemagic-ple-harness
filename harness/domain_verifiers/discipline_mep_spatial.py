# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Discipline-general MEP & spatial/BIM verifier (fair-play compliant)."""

from __future__ import annotations

import ast
import math
import tempfile
from pathlib import Path
from typing import Any

from harness.cgr_oracle import check_ifc_aabbs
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
    "id": "mep-spatial",
    "title": "MEP Systems, Thermal/Hydronic & Spatial BIM/IFC",
    "domain": "mep-spatial",
    "grading": "checks",
    "deliverables": [".ifc", ".py", ".xlsx", ".json", ".csv", ".md", ".zip"],
    "governing_standards": [
        "ASHRAE",
        "ASHRAE 90.1",
        "ASHRAE 62.1",
        "IMC",
        "IPC",
        "NFPA 13",
        "IECC",
        "SMACNA",
    ],
    "keywords": [
        "mep", "hvac", "chiller", "cooling", "duct", "piping", "pipe", "plumbing",
        "hydronic", "airflow", "cfm", "gpm", "thermal", "heat rejection", "flush",
        "data hall", "bim", "ifc", "routing", "clash", "clearance", "elevation",
        "conduit", "cable tray", "takeoff", "mechanical", "life cycle cost",
        "sprinkler", "diffuser", "ventilation",
    ],
    "fatal_traps": [
        "Check IFC 3D entity bounding boxes for BOTH cross-service AND same-service hard clashes (> 2 mm), trimming branch segments at trunk faces so T-junctions never overlap; verify all-pair clashes including architectural/structural columns, walls, slabs, and containment roofs.",
        "Simultaneously verify 3D clash-freedom AND network connectivity after every routing adjustment (service-entry feed continuity, row/branch coverage >= 80%, and terminal/equipment proximity reachability).",
        "Maintain >= 300 mm vertical access clearance between stacked overhead MEP runs and >= 2600 mm minimum clear headroom below overhead distribution (or route under-floor, checking slab clear envelope).",
        "Ensure Python BIM/routing scripts parse cleanly with zero syntax errors and run deterministically.",
        "Keep airflow/hydronic/thermal units consistent (CFM vs L/s, GPM vs L/min, BTU/h vs kW vs tons) and include insulation thickness in pipe clash geometry.",
        "Eliminate all Excel formula errors and NaN/Inf cells in schedules and takeoffs.",
    ],
}

_NONNEG_FLOW_KEYS = ("cfm", "gpm", "kw", "btuh", "btu_h", "tons", "ton", "flow", "capacity")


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
        blocking.append("No MEP/spatial deliverables or final message found.")
        directives.append("Produce required IFC/schedule/script deliverables before finishing.")
        return make_result(TASK_SPEC, checks, blocking, directives)

    # 1. IFC 3D spatial clash & stacked MEP vertical-clearance detection via cgr_oracle
    ifc_files = iter_by_ext(artifacts, ".ifc")
    clash_errors: list[str] = []
    gap_errors: list[str] = []
    if ifc_files:
        with tempfile.TemporaryDirectory(prefix="wm_ifc_chk_") as tmpd:
            for idx, (name, data) in enumerate(ifc_files):
                tmp_ifc = Path(tmpd) / f"model_{idx}.ifc"
                tmp_ifc.write_bytes(data)
                try:
                    rep = check_ifc_aabbs(tmp_ifc, tol_mm=2.0, top_k=5, mep_vertical_gap_mm=300.0)
                except Exception as exc:
                    clash_errors.append(f"IFC parse error on {name}: {exc}")
                    continue
                if rep is not None and getattr(rep, "top_clashes", None):
                    n_clashes = int(getattr(rep, "total_clashes", len(rep.top_clashes)))
                    samples = "; ".join(
                        f"{c.id_a} x {c.id_b} (overlap={c.overlap_mm}mm)"
                        for c in rep.top_clashes[:3]
                    )
                    clash_errors.append(
                        f"IFC hard clash(es) detected in {name}: {n_clashes} overlapping pair(s) [{samples}]."
                    )
                if rep is not None and getattr(rep, "top_gap_violations", None):
                    n_gaps = int(getattr(rep, "total_vertical_gap_violations", len(rep.top_gap_violations)))
                    gsamples = "; ".join(
                        f"{g.id_a} x {g.id_b} ({g.detail})"
                        for g in rep.top_gap_violations[:3]
                    )
                    gap_errors.append(
                        f"IFC MEP stacked vertical clearance violation(s) in {name}: {n_gaps} pair(s) [{gsamples}]."
                    )
    checks.append({
        "name": "ifc_spatial_clash",
        "passed": len(clash_errors) == 0,
        "detail": f"{len(ifc_files)} IFC file(s) checked; {len(clash_errors)} clash issue(s)",
    })
    checks.append({
        "name": "ifc_mep_vertical_clearance",
        "passed": len(gap_errors) == 0,
        "detail": f"{len(ifc_files)} IFC file(s) checked; {len(gap_errors)} vertical-gap issue(s)",
    })
    blocking.extend(clash_errors)
    blocking.extend(gap_errors)
    if clash_errors:
        directives.append(
            "Resolve all IFC 3D bounding-box clashes (> 2 mm), including same-service trunk-to-branch overlaps at T-junctions, and re-export."
        )
    if gap_errors:
        directives.append(
            "Increase vertical tier spacing between stacked overhead MEP runs to >= 300 mm clear (or offset horizontally)."
        )

    # 2. Python script AST syntax sanity
    py_files = iter_by_ext(artifacts, ".py")
    py_errors: list[str] = []
    for name, data in py_files:
        src = data.decode("utf-8", "replace")
        try:
            ast.parse(src, filename=name)
        except SyntaxError as exc:
            py_errors.append(f"Python syntax error in {name}: L{exc.lineno} {exc.msg}")
    checks.append({
        "name": "python_ast_syntax",
        "passed": len(py_errors) == 0,
        "detail": f"{len(py_files)} script(s) parsed; {len(py_errors)} error(s)",
    })
    blocking.extend(py_errors)
    if py_errors:
        directives.append("Fix Python syntax errors in routing/BIM scripts before submission.")

    # 3. Airflow / thermal / hydronic numeric sanity
    flow_errors: list[str] = []
    for src, rows in parse_structured_tables(artifacts):
        for idx, row in enumerate(rows, 1):
            for k, v in row.items():
                kl = str(k).strip().lower()
                if any(tok == kl or kl.endswith(f"_{tok}") for tok in _NONNEG_FLOW_KEYS):
                    fv = to_float(v)
                    if fv is None:
                        continue
                    if not math.isfinite(fv) or fv < 0.0:
                        flow_errors.append(f"Invalid flow/thermal value {k}={v!r} in {src} row {idx}.")
    checks.append({
        "name": "mep_numeric_unit_sanity",
        "passed": len(flow_errors) == 0,
        "detail": f"{len(flow_errors)} invalid flow/thermal value(s)",
    })
    blocking.extend(flow_errors)
    if flow_errors:
        directives.append("Ensure all flow, thermal, and capacity metrics are finite non-negative numbers.")

    # 4. Excel integrity
    xlsx_errs, xlsx_dirs, parsed_books = scan_xlsx_integrity(artifacts)
    checks.append({
        "name": "xlsx_integrity",
        "passed": len(xlsx_errs) == 0,
        "detail": f"{len(parsed_books)} workbook(s) scanned; {len(xlsx_errs)} error(s)",
    })
    blocking.extend(xlsx_errs)
    directives.extend(xlsx_dirs)

    # 5. Placeholder scan
    ph_errs, ph_dirs = scan_text_placeholders(artifacts, final_message)
    checks.append({
        "name": "no_placeholders_or_error_tokens",
        "passed": len(ph_errs) == 0,
        "detail": f"{len(ph_errs)} placeholder/error hit(s)",
    })
    blocking.extend(ph_errs)
    directives.extend(ph_dirs)

    return make_result(TASK_SPEC, checks, blocking, directives)
