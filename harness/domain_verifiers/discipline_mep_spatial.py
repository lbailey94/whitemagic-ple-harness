# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Discipline-general MEP & spatial/BIM verifier (fair-play compliant)."""

from __future__ import annotations

import ast
import math
import tempfile
from pathlib import Path
from typing import Any

from harness.cgr_oracle import (
    _STRUCTURAL_OBSTACLE_IFC_TYPES,
    check_aabbs_clashes,
    check_ifc_clear_height,
    check_ifc_row_coverage,
    check_ifc_service_entry,
    extract_ifc_aabbs,
    parse_mep_spatial_constraints,
)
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


_INPUT_SUBDIRS = ("inputs", "input", "project", "reference")


def _load_spec_corpus(root_dir: Path | str, instruction: str = "") -> str:
    """Collect task instruction and readable input spec text for dynamic constraint parsing."""
    parts: list[str] = []
    if instruction and instruction.strip():
        parts.append(instruction)
    root = Path(root_dir)
    if root.is_dir():
        for name in ("instruction.md", "README.md", "spec.md", "requirements.md", "basis.md"):
            p = root / name
            if p.is_file() and p.stat().st_size <= 500_000:
                parts.append(p.read_text(encoding="utf-8", errors="replace"))
        for sub in _INPUT_SUBDIRS:
            sd = root / sub
            if not sd.is_dir():
                continue
            for p in sorted(sd.rglob("*")):
                if p.is_file() and p.suffix.lower() in (".md", ".txt", ".json", ".yaml", ".yml", ".csv"):
                    if p.stat().st_size <= 500_000:
                        parts.append(p.read_text(encoding="utf-8", errors="replace"))
    return "\n\n".join(parts)


def _load_input_structural_boxes(root_dir: Path | str) -> list[Any]:
    """Load structural obstacle AABBs from any input/background IFC in the workspace."""
    root = Path(root_dir)
    if not root.is_dir():
        return []
    boxes: list[Any] = []
    for sub in _INPUT_SUBDIRS:
        sd = root / sub
        if not sd.is_dir():
            continue
        for p in sorted(sd.rglob("*.ifc")):
            try:
                found, _ = extract_ifc_aabbs(p)
            except Exception:
                continue
            for b in found:
                if b.entity_type in _STRUCTURAL_OBSTACLE_IFC_TYPES:
                    boxes.append(b)
    return boxes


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
        blocking.append("No MEP/spatial deliverables or final message found.")
        directives.append("Produce required IFC/schedule/script deliverables before finishing.")
        return make_result(TASK_SPEC, checks, blocking, directives)

    # Dynamically parse any spatial constraints stated in instruction / input specs
    spec_corpus = _load_spec_corpus(root_dir, instruction=instruction)
    constraints = parse_mep_spatial_constraints(spec_corpus)
    entry_points = constraints["entry_points_mm"]
    max_feed_dist_mm = constraints["max_feed_dist_mm"] or 2500.0
    min_row_coverage = constraints["min_row_coverage"]
    min_clear_height_mm = constraints["min_clear_height_mm"]
    min_stack_headroom_mm = constraints["min_stack_headroom_mm"] or 300.0

    # 1. IFC 3D spatial clash, vertical clearance, entry proximity, row coverage & clear height
    ifc_files = iter_by_ext(artifacts, ".ifc")
    clash_errors: list[str] = []
    gap_errors: list[str] = []
    entry_errors: list[str] = []
    coverage_errors: list[str] = []
    clear_height_errors: list[str] = []
    missing_ifc_note = ""
    if not ifc_files:
        py_files_early = iter_by_ext(artifacts, ".py")
        if py_files_early and any(b"ifc" in data.lower() for _, data in py_files_early):
            missing_ifc_note = " (generator .py present without exported .ifc)"
    input_struct_boxes = _load_input_structural_boxes(root_dir) if ifc_files else []
    if ifc_files:
        with tempfile.TemporaryDirectory(prefix="wm_ifc_chk_") as tmpd:
            for idx, (name, data) in enumerate(ifc_files):
                tmp_ifc = Path(tmpd) / f"model_{idx}.ifc"
                tmp_ifc.write_bytes(data)
                try:
                    deliv_boxes, parser_name = extract_ifc_aabbs(tmp_ifc)
                except Exception as exc:
                    clash_errors.append(f"IFC parse error on {name}: {exc}")
                    continue

                # Merge structural obstacles from input/background IFC if absent by label
                existing_labels = {b.label for b in deliv_boxes}
                merged_boxes = list(deliv_boxes)
                for sb in input_struct_boxes:
                    if sb.label not in existing_labels:
                        merged_boxes.append(sb)

                rep = check_aabbs_clashes(
                    merged_boxes,
                    tol_mm=2.0,
                    top_k=5,
                    mep_vertical_gap_mm=min_stack_headroom_mm,
                    parser_name=parser_name,
                )
                if rep.top_clashes:
                    n_clashes = int(rep.total_clashes)
                    samples = "; ".join(
                        f"{c.id_a} x {c.id_b} (overlap={c.overlap_mm}mm)"
                        for c in rep.top_clashes[:3]
                    )
                    clash_errors.append(
                        f"IFC hard clash(es) detected in {name}: {n_clashes} overlapping pair(s) [{samples}]."
                    )
                if rep.top_gap_violations:
                    n_gaps = int(rep.total_vertical_gap_violations)
                    gsamples = "; ".join(
                        f"{g.id_a} x {g.id_b} ({g.detail})"
                        for g in rep.top_gap_violations[:3]
                    )
                    gap_errors.append(
                        f"IFC MEP stacked vertical clearance violation(s) in {name}: {n_gaps} pair(s) [{gsamples}]."
                    )

                if entry_points:
                    er = check_ifc_service_entry(
                        deliv_boxes,
                        entry_points,
                        max_dist_mm=max_feed_dist_mm,
                    )
                    for iss in er.issues[:5]:
                        entry_errors.append(f"{name}: {iss.message}")

                if min_row_coverage is not None:
                    cr = check_ifc_row_coverage(
                        merged_boxes,
                        min_coverage=min_row_coverage,
                        prox_mm=max_feed_dist_mm,
                    )
                    for iss in cr.issues[:5]:
                        coverage_errors.append(f"{name}: {iss.message}")

                if min_clear_height_mm is not None:
                    hr = check_ifc_clear_height(
                        deliv_boxes,
                        min_clear_height_mm=min_clear_height_mm,
                    )
                    for iss in hr.issues[:5]:
                        clear_height_errors.append(f"{name}: {iss.message}")

    checks.append({
        "name": "ifc_spatial_clash",
        "passed": len(clash_errors) == 0,
        "detail": f"{len(ifc_files)} IFC file(s) checked{missing_ifc_note}; {len(clash_errors)} clash issue(s)",
    })
    checks.append({
        "name": "ifc_mep_vertical_clearance",
        "passed": len(gap_errors) == 0,
        "detail": f"{len(ifc_files)} IFC file(s) checked (min={min_stack_headroom_mm:g}mm); {len(gap_errors)} vertical-gap issue(s)",
    })
    checks.append({
        "name": "ifc_service_entry_proximity",
        "passed": len(entry_errors) == 0,
        "detail": (
            f"{len(entry_points)} entry point(s) checked (max={max_feed_dist_mm:g}mm); {len(entry_errors)} issue(s)"
            if entry_points
            else "no entry coordinates specified in inputs"
        ),
    })
    checks.append({
        "name": "ifc_row_coverage",
        "passed": len(coverage_errors) == 0,
        "detail": (
            f"min_coverage={min_row_coverage:.2f}; {len(coverage_errors)} issue(s)"
            if min_row_coverage is not None
            else "no minimum row coverage specified in inputs"
        ),
    })
    checks.append({
        "name": "ifc_clear_height",
        "passed": len(clear_height_errors) == 0,
        "detail": (
            f"min_clear_height={min_clear_height_mm:g}mm; {len(clear_height_errors)} issue(s)"
            if min_clear_height_mm is not None
            else "no minimum clear height specified in inputs"
        ),
    })
    blocking.extend(clash_errors)
    blocking.extend(gap_errors)
    blocking.extend(entry_errors)
    blocking.extend(coverage_errors)
    blocking.extend(clear_height_errors)
    if clash_errors:
        directives.append(
            "Resolve all IFC 3D bounding-box clashes (> 2 mm), including equipment-vs-wall/slab and same-service T-junction overlaps, and re-export."
        )
    if gap_errors:
        directives.append(
            f"Increase vertical tier spacing between stacked overhead MEP runs to >= {min_stack_headroom_mm:g} mm clear (or offset horizontally)."
        )
    if entry_errors:
        directives.append(
            f"Route each distribution system so at least one segment originates within {max_feed_dist_mm:g} mm of the specified service-entry coordinate(s)."
        )
    if coverage_errors:
        directives.append(
            f"Extend distribution runs along each consumer row/zone to achieve >= {min_row_coverage:.0%} geometric coverage."
            if min_row_coverage is not None
            else "Extend distribution runs to satisfy stated row coverage requirements."
        )
    if clear_height_errors:
        directives.append(
            f"Raise overhead MEP runs and terminals so bottom elevation is >= {min_clear_height_mm:g} mm clear above floor."
            if min_clear_height_mm is not None
            else "Raise overhead MEP elements to satisfy stated clear-height requirements."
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
