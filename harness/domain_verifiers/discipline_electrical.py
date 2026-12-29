# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Discipline-general electrical engineering verifier (fair-play compliant)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from harness.domain_verifiers._common import (
    collect_artifacts,
    make_result,
    parse_structured_tables,
    scan_text_placeholders,
    scan_xlsx_integrity,
    to_float,
)

TASK_SPEC: dict[str, Any] = {
    "id": "electrical",
    "title": "Electrical Engineering, Power Distribution & NEC Compliance",
    "domain": "electrical",
    "grading": "checks-judge",
    "deliverables": [".xlsx", ".json", ".csv", ".md", ".zip", ".pdf"],
    "governing_standards": [
        "NEC",
        "NFPA 70",
        "IEEE",
        "IEEE 1547",
        "IEEE 242",
        "NEMA",
        "UL",
        "ANSI C84.1",
    ],
    "keywords": [
        "electrical", "cable", "conductor", "ampacity", "voltage drop", "feeder",
        "breaker", "switchgear", "transformer", "interconnection", "energization",
        "backfeed", "solar", "pv", "inverter", "medium voltage", "low voltage",
        "derating", "division 26", "short circuit", "arc flash", "grounding",
        "witness test", "permission to operate", "utility", "capacity",
    ],
    "fatal_traps": [
        "Use sqrt(3)*K*I*L/CMIL for 3-phase voltage drop and 2*K*I*L/CMIL for 1-phase (never swap).",
        "Distinguish line-to-line (V_LL) from line-to-neutral (V_LN) voltage bases.",
        "Apply ambient temperature and conduit fill derating factors before checking ampacity >= load.",
        "Eliminate all Excel formula errors and NaN/Inf cells in cable and panel schedules.",
    ],
}

_VD_REQUIRED = ("phases", "current_a", "length_ft", "circular_mils", "voltage_v")


def verify_voltage_drop_rows(rows: list[dict[str, Any]], source: str) -> tuple[list[str], list[str]]:
    """Generic NEC/conductor physics check for 1-ph ``2*K*I*L`` vs 3-ph ``sqrt(3)*K*I*L``."""
    errors: list[str] = []
    directives: list[str] = []
    for idx, r in enumerate(rows, 1):
        if not all(k in r for k in _VD_REQUIRED):
            continue
        cid = str(r.get("circuit_id") or r.get("id") or f"row_{idx}")
        phases_f = to_float(r.get("phases"))
        cur_a = to_float(r.get("current_a"))
        len_ft = to_float(r.get("length_ft"))
        cmil = to_float(r.get("circular_mils"))
        volts = to_float(r.get("voltage_v"))
        if None in (phases_f, cur_a, len_ft, cmil, volts):
            errors.append(f"Circuit {cid} in {source} has non-numeric voltage-drop schedule field(s).")
            directives.append(f"Provide finite numeric voltage-drop fields for circuit {cid}.")
            continue
        assert phases_f is not None and cur_a is not None and len_ft is not None and cmil is not None and volts is not None
        phases = int(phases_f)
        if (
            not all(math.isfinite(v) for v in (cur_a, len_ft, cmil, volts))
            or phases not in (1, 3)
            or cmil <= 0
            or volts <= 0
            or cur_a < 0
            or len_ft < 0
        ):
            errors.append(f"Circuit {cid} in {source} has invalid/non-finite voltage-drop inputs.")
            directives.append(f"Use finite positive inputs and phases in {{1, 3}} for circuit {cid}.")
            continue
        rep_raw = r.get("vd_pct") if r.get("vd_pct") not in (None, "") else r.get("voltage_drop_pct")
        if rep_raw not in (None, ""):
            rep_f = to_float(rep_raw)
            if rep_f is None or not math.isfinite(rep_f):
                errors.append(f"Voltage-drop claim on {cid} in {source} is non-numeric/non-finite: {rep_raw!r}.")
                directives.append(f"Provide a finite numeric vd_pct for circuit {cid}.")
            else:
                mat = str(r.get("conductor") or r.get("material") or "Cu").strip().lower()
                k_const = 21.2 if mat in ("al", "aluminum", "aluminium") else 12.9
                exp_mult = math.sqrt(3.0) if phases == 3 else 2.0
                trap_mult = 2.0 if phases == 3 else math.sqrt(3.0)
                exp_pct = (exp_mult * k_const * cur_a * len_ft / cmil) / volts * 100.0
                trap_pct = (trap_mult * k_const * cur_a * len_ft / cmil) / volts * 100.0
                if exp_pct > 0 and abs(rep_f - trap_pct) / max(trap_pct, 1e-9) < 0.03 and abs(rep_f - exp_pct) / exp_pct > 0.08:
                    if phases == 3:
                        errors.append(
                            f"3-phase voltage drop factor trap on {cid} ({source}): reported {rep_f:.3f}% "
                            f"matches 1-phase 2*K*I*L ({trap_pct:.3f}%) instead of 3-phase sqrt(3)*K*I*L ({exp_pct:.3f}%)."
                        )
                        directives.append(
                            f"Use 3-phase sqrt(3)*K*I*L and L-L voltage base for circuit {cid} %VD."
                        )
                    else:
                        errors.append(
                            f"1-phase voltage drop factor trap on {cid} ({source}): reported {rep_f:.3f}% "
                            f"matches 3-phase sqrt(3)*K*I*L ({trap_pct:.3f}%) instead of 1-phase 2*K*I*L ({exp_pct:.3f}%)."
                        )
                        directives.append(
                            f"Use 1-phase 2*K*I*L for circuit {cid} %VD instead of 3-phase sqrt(3)."
                        )
        ampacity = to_float(r.get("ampacity_a"))
        if ampacity is not None and (not math.isfinite(ampacity) or ampacity <= 0):
            errors.append(f"Circuit {cid} in {source} has invalid ampacity_a={r.get('ampacity_a')!r}.")
            directives.append(f"Provide finite positive ampacity_a for circuit {cid}.")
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
        blocking.append("No electrical deliverables or final message found.")
        directives.append("Produce required electrical schedules/memos before finishing.")
        return make_result(TASK_SPEC, checks, blocking, directives)

    # 1. Voltage drop & ampacity physics checks across JSON/CSV tables
    vd_errors: list[str] = []
    vd_dirs: list[str] = []
    tables_checked = 0
    for src, rows in parse_structured_tables(artifacts):
        tables_checked += 1
        errs, dirs = verify_voltage_drop_rows(rows, src)
        vd_errors.extend(errs)
        vd_dirs.extend(dirs)
    checks.append({
        "name": "voltage_drop_and_ampacity_physics",
        "passed": len(vd_errors) == 0,
        "detail": f"{tables_checked} table(s) inspected; {len(vd_errors)} issue(s)",
    })
    blocking.extend(vd_errors)
    directives.extend(vd_dirs)

    # 2. Excel integrity
    xlsx_errs, xlsx_dirs, parsed_books = scan_xlsx_integrity(artifacts)
    checks.append({
        "name": "xlsx_integrity",
        "passed": len(xlsx_errs) == 0,
        "detail": f"{len(parsed_books)} workbook(s) scanned; {len(xlsx_errs)} error(s)",
    })
    blocking.extend(xlsx_errs)
    directives.extend(xlsx_dirs)

    # 3. Placeholder scan
    ph_errs, ph_dirs = scan_text_placeholders(artifacts, final_message)
    checks.append({
        "name": "no_placeholders_or_error_tokens",
        "passed": len(ph_errs) == 0,
        "detail": f"{len(ph_errs)} placeholder/error hit(s)",
    })
    blocking.extend(ph_errs)
    directives.extend(ph_dirs)

    return make_result(TASK_SPEC, checks, blocking, directives)
