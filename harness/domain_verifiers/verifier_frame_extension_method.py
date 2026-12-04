# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic checks for a frame-extension method over an occupied floor.

US customary units throughout:
  load intensity w in kip/ft (converted to kip/in inside deflection),
  span in ft, E in ksi, I in in^4, deflection in inches,
  area loads in psf, axial force in kip, bolt area in in^2, stresses in ksi,
  headroom in feet with member depths in inches.
"""
from __future__ import annotations

import json
import math
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

TASK_SPEC: dict[str, Any] = {
    "id": "frame-extension-method",
    "title": "Method package for a frame extension over an occupied floor",
    "domain": "Civil engineering",
    "grading": "checks",
    "deliverables": [
        "/filesystem/field_eng__constructability_4d__blind/output/submission.zip",
        "/filesystem/filesystem/field_eng__constructability_4d__blind/output/submission.zip",
    ],
    "governing_standards": [
        "AISC 360-22 Chapter E/J and serviceability L/360",
        "ASCE/SEI 7-22 live and construction gravity loads",
        "ASCE/SEI 37-14 Design Loads on Structures during Construction",
        "ACI 318-19 for existing occupied-floor slab residual capacity",
        "OSHA 29 CFR 1926 Subpart M and Subpart R (headroom, steel erection)",
        "AISC Design Guide 3 serviceability for floors",
    ],
    "fatal_traps": [
        "Staging erection load on the occupied floor above the residual fraction of design live load (ASCE 37 vs existing LL).",
        "Inserting uniform load in kip/ft directly into 5wL^4/384EI, which expects kip/in and inflates deflection by 12.",
        "Shore posts sized on nominal axial capacity while beam-seat eccentricity amplifies demand.",
        "Splice bolts checked for shear alone when the extension delivers combined shear and tension (AISC J3).",
        "Temporary diaphragm opening without a collector path back to the existing lateral system.",
        "Needle-beam stack leaving less than 7 ft clear headroom over occupied egress.",
        "Submission ZIP empty, corrupt, or missing load path, shore layout, erection sequence, and occupied-floor protection.",
        "Negative or zero span, modulus, area, or bolt area treated as a valid method-statement input.",
    ],
}

REQUIRED_SECTIONS = (
    "load path",
    "shore layout",
    "erection sequence",
    "occupied floor protection",
)


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: float
    expected: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def beam_deflection_check(
    w_kip_per_ft: float,
    span_ft: float,
    E_ksi: float,
    I_in4: float,
    limit_ratio: float = 360.0,
) -> CheckResult:
    """Simple-span uniform-load deflection versus L/limit_ratio.

    delta_in = 5 * w_kip_per_in * L_in**4 / (384 * E_ksi * I_in4)
    w_kip_per_in = w_kip_per_ft / 12
    Pass when delta_in <= L_in / limit_ratio (AISC floor live-load serviceability, commonly L/360).
    """
    if min(span_ft, E_ksi, I_in4, limit_ratio) <= 0 or w_kip_per_ft < 0:
        return CheckResult(
            "beam_deflection", False, "fatal",
            "Non-positive span, E, I, or limit, or negative load.",
            float("nan"), 0.0,
        )
    w_kip_per_in = w_kip_per_ft / 12.0
    length_in = span_ft * 12.0
    delta_in = 5.0 * w_kip_per_in * (length_in ** 4) / (384.0 * E_ksi * I_in4)
    limit_in = length_in / limit_ratio
    passed = delta_in <= limit_in + 1e-9
    return CheckResult(
        "beam_deflection",
        passed,
        "info" if passed else "fail",
        f"delta={delta_in:.6f} in vs L/{limit_ratio:.0f}={limit_in:.6f} in",
        delta_in,
        limit_in,
    )


def shore_post_capacity_check(
    tributary_area_ft2: float,
    construction_load_psf: float,
    n_posts: int,
    allowable_post_kip: float,
    eccentricity_in: float = 0.0,
    post_depth_in: float = 6.0,
) -> CheckResult:
    """Shore demand with a seat-eccentricity amplifier.

    P_kip = (psf * ft^2) / 1000 / n_posts
    amp = 1 + 6*|e|/d   (method-statement bound on moment from an offset beam seat)
    P_eff = P_kip * amp
    Pass when P_eff <= allowable_post_kip.
    """
    if n_posts <= 0 or allowable_post_kip <= 0 or tributary_area_ft2 < 0 or post_depth_in <= 0:
        return CheckResult(
            "shore_post_capacity", False, "fatal",
            "Invalid shore count, allowable, area, or post depth.",
            float("nan"), float(allowable_post_kip),
        )
    if construction_load_psf < 0:
        return CheckResult(
            "shore_post_capacity", False, "fatal",
            "Negative construction load.",
            float(construction_load_psf), float(allowable_post_kip),
        )
    p_kip = (construction_load_psf * tributary_area_ft2) / 1000.0 / float(n_posts)
    amp = 1.0 + 6.0 * (abs(eccentricity_in) / post_depth_in)
    p_eff = p_kip * amp
    passed = p_eff <= allowable_post_kip + 1e-9
    return CheckResult(
        "shore_post_capacity",
        passed,
        "info" if passed else "fail",
        f"P_eff={p_eff:.4f} kip (P={p_kip:.4f}, amp={amp:.4f}) vs allowable {allowable_post_kip:.4f} kip",
        p_eff,
        float(allowable_post_kip),
    )


def occupied_floor_residual_capacity_check(
    design_ll_psf: float,
    existing_superimposed_dl_psf: float,
    construction_load_psf: float,
    reduction_factor: float = 0.75,
) -> CheckResult:
    """Construction load on the occupied floor versus residual live-load capacity.

    residual_psf = reduction_factor * design_ll_psf
    Existing superimposed dead load is already in the base design and is only
    range-checked (must be >= 0). Pass when construction_load_psf <= residual_psf.
    reduction_factor must lie in (0, 1].
    """
    if design_ll_psf <= 0 or not (0.0 < reduction_factor <= 1.0):
        return CheckResult(
            "occupied_floor_residual", False, "fatal",
            "Design LL or reduction factor out of range.",
            float(construction_load_psf), 0.0,
        )
    residual = reduction_factor * design_ll_psf
    if existing_superimposed_dl_psf < 0 or construction_load_psf < 0:
        return CheckResult(
            "occupied_floor_residual", False, "fatal",
            "Negative SDL or construction load.",
            float(construction_load_psf), residual,
        )
    passed = construction_load_psf <= residual + 1e-9
    return CheckResult(
        "occupied_floor_residual",
        passed,
        "info" if passed else "fail",
        f"construction {construction_load_psf:.2f} psf vs residual {residual:.2f} psf",
        float(construction_load_psf),
        residual,
    )


def bolt_shear_tension_interaction_check(
    Vu_kip: float,
    Tu_kip: float,
    Ab_in2: float,
    Fnv_ksi: float,
    Fnt_ksi: float,
    phi: float = 0.75,
    n_bolts: int = 1,
) -> CheckResult:
    """AISC J3 combined shear and tension on a bolt group sharing load equally.

    fv = (Vu/n) / Ab, ft = (Tu/n) / Ab, stresses in ksi.
    ratio = (fv / (phi*Fnv))**2 + (ft / (phi*Fnt))**2
    Pass when ratio <= 1.
    """
    if n_bolts <= 0 or Ab_in2 <= 0 or Fnv_ksi <= 0 or Fnt_ksi <= 0 or phi <= 0:
        return CheckResult(
            "bolt_interaction", False, "fatal",
            "Invalid bolt geometry or strength.",
            float("nan"), 1.0,
        )
    if Vu_kip < 0 or Tu_kip < 0:
        return CheckResult(
            "bolt_interaction", False, "fatal",
            "Negative bolt force.",
            -1.0, 1.0,
        )
    fv = (Vu_kip / float(n_bolts)) / Ab_in2
    ft = (Tu_kip / float(n_bolts)) / Ab_in2
    ratio = (fv / (phi * Fnv_ksi)) ** 2 + (ft / (phi * Fnt_ksi)) ** 2
    passed = ratio <= 1.0 + 1e-9
    return CheckResult(
        "bolt_interaction",
        passed,
        "info" if passed else "fail",
        f"J3 interaction {ratio:.6f} (fv={fv:.4f} ksi, ft={ft:.4f} ksi)",
        ratio,
        1.0,
    )


def collector_force_check(
    diaphragm_shear_klf: float,
    collector_length_ft: float,
    collector_capacity_kip: float,
) -> CheckResult:
    """Drag-strut force from uniform diaphragm shear.

    F_kip = v_klf * L_ft
    Pass when F_kip <= collector_capacity_kip.
    """
    if collector_length_ft <= 0 or collector_capacity_kip <= 0 or diaphragm_shear_klf < 0:
        return CheckResult(
            "collector_force", False, "fatal",
            "Invalid collector length, capacity, or shear.",
            float("nan"), float(collector_capacity_kip) if collector_capacity_kip else 0.0,
        )
    force = diaphragm_shear_klf * collector_length_ft
    passed = force <= collector_capacity_kip + 1e-9
    return CheckResult(
        "collector_force",
        passed,
        "info" if passed else "fail",
        f"collector force {force:.3f} kip vs capacity {collector_capacity_kip:.3f} kip",
        force,
        float(collector_capacity_kip),
    )


def net_headroom_check(
    floor_to_floor_ft: float,
    beam_depth_in: float,
    shore_stack_in: float,
    min_clear_ft: float = 7.0,
) -> CheckResult:
    """Clear height under a needle beam over occupied egress.

    clear_ft = floor_to_floor_ft - (beam_depth_in + shore_stack_in) / 12
    Pass when clear_ft >= min_clear_ft (default 7.0 ft).
    """
    if floor_to_floor_ft <= 0 or min_clear_ft <= 0 or beam_depth_in < 0 or shore_stack_in < 0:
        return CheckResult(
            "net_headroom", False, "fatal",
            "Invalid floor height, minimum, or stack depth.",
            float("nan"), float(min_clear_ft) if min_clear_ft else 0.0,
        )
    clear_ft = floor_to_floor_ft - (beam_depth_in + shore_stack_in) / 12.0
    passed = clear_ft + 1e-9 >= min_clear_ft
    return CheckResult(
        "net_headroom",
        passed,
        "info" if passed else "fail",
        f"clear {clear_ft:.4f} ft vs minimum {min_clear_ft:.4f} ft",
        clear_ft,
        float(min_clear_ft),
    )


def reported_deflection_unit_check(
    w_kip_per_ft: float,
    span_ft: float,
    E_ksi: float,
    I_in4: float,
    reported_delta_in: float,
) -> CheckResult:
    """Flag a reported deflection that skipped the kip/ft to kip/in conversion.

    Match within 2% of the correct delta passes.
    Match within 2% of 12x the correct delta is a fatal unit trap.
    Any other value fails.
    """
    base = beam_deflection_check(w_kip_per_ft, span_ft, E_ksi, I_in4)
    correct = base.measured
    if not math.isfinite(correct) or not math.isfinite(reported_delta_in):
        return CheckResult(
            "deflection_units", False, "fatal",
            "Reference or reported deflection is not finite.",
            float(reported_delta_in) if math.isfinite(reported_delta_in) else float("nan"),
            correct if math.isfinite(correct) else 0.0,
        )
    off_by_twelve = correct * 12.0
    if abs(reported_delta_in - correct) <= 0.02 * max(correct, 1e-9):
        return CheckResult(
            "deflection_units", True, "info",
            "Reported deflection matches kip/ft input converted to kip/in.",
            reported_delta_in, correct,
        )
    if abs(reported_delta_in - off_by_twelve) <= 0.02 * max(off_by_twelve, 1e-9):
        return CheckResult(
            "deflection_units", False, "fatal",
            "Reported deflection is 12x high: w was used as kip/in.",
            reported_delta_in, correct,
        )
    return CheckResult(
        "deflection_units", False, "fail",
        "Reported deflection does not match 5wL^4/384EI.",
        reported_delta_in, correct,
    )


def _candidate_paths(root: Path, rel: str) -> list[Path]:
    rel_path = Path(rel.lstrip("/"))
    found = [root / rel_path, root / rel_path.name]
    parts = rel_path.parts
    if parts and parts[0] == "filesystem":
        found.append(root.joinpath(*parts[1:]))
    return found


def _inspect_zip(path: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    blocking: list[str] = []
    if not zipfile.is_zipfile(path):
        blocking.append(f"Not a zip: {path.name}")
        checks.append({
            "name": "zip_format", "passed": False, "severity": "fatal",
            "message": "Corrupt or non-zip archive", "measured": 0.0, "expected": 1.0,
        })
        return {"ok": False, "checks": checks, "blocking": blocking}
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) == 0:
                blocking.append("Empty archive")
                checks.append({
                    "name": "zip_nonempty", "passed": False, "severity": "fatal",
                    "message": "Archive has no members", "measured": 0.0, "expected": 1.0,
                })
                return {"ok": False, "checks": checks, "blocking": blocking}
            text_parts: list[str] = []
            for name in names:
                raw = archive.read(name)
                lower_name = name.lower()
                if lower_name.endswith(".json"):
                    try:
                        json.loads(raw.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        blocking.append(f"Invalid JSON: {name}")
                        checks.append({
                            "name": "json_member", "passed": False, "severity": "fatal",
                            "message": f"Invalid JSON member {name}", "measured": 0.0, "expected": 1.0,
                        })
                if lower_name.endswith((".md", ".txt", ".json", ".csv")):
                    text_parts.append(raw.decode("utf-8", errors="replace").lower())
            blob = "\n".join(text_parts)
            missing = [section for section in REQUIRED_SECTIONS if section not in blob]
            passed = len(missing) == 0 and not blocking
            if missing:
                blocking.append("Missing sections: " + ", ".join(missing))
            checks.append({
                "name": "method_sections",
                "passed": len(missing) == 0,
                "severity": "info" if len(missing) == 0 else "fail",
                "message": "required method sections present" if not missing else "missing " + ", ".join(missing),
                "measured": float(len(REQUIRED_SECTIONS) - len(missing)),
                "expected": float(len(REQUIRED_SECTIONS)),
            })
            return {"ok": passed, "checks": checks, "blocking": blocking}
    except zipfile.BadZipFile:
        blocking.append(f"BadZipFile: {path.name}")
        checks.append({
            "name": "zip_open", "passed": False, "severity": "fatal",
            "message": "BadZipFile", "measured": 0.0, "expected": 1.0,
        })
        return {"ok": False, "checks": checks, "blocking": blocking}


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict[str, Any]:
    """Locate a submission ZIP at either harness deliverable path and inspect it.

    The two TASK_SPEC paths are alternate locations. One valid archive with the
    required method sections is sufficient. final_message may be empty; if it is
    non-empty it must contain PASS or FAIL.
    """
    root = Path(root_dir)
    blocking: list[str] = []
    if final_message.strip():
        token = final_message.upper()
        if "PASS" not in token and "FAIL" not in token:
            blocking.append("final_message present but not a PASS/FAIL token.")

    seen: list[Path] = []
    for rel in TASK_SPEC["deliverables"]:
        for candidate in _candidate_paths(root, rel):
            if candidate.is_file() and candidate not in seen:
                seen.append(candidate)

    if not seen:
        blocking.append("No submission.zip found under root.")
        return {
            "passed": False,
            "score_estimate": 0.0,
            "checks": [{
                "name": "deliverable_present",
                "passed": False,
                "severity": "fatal",
                "message": "No submission.zip found under root.",
                "measured": 0.0,
                "expected": 1.0,
            }],
            "blocking_errors": blocking,
        }

    collected: list[dict[str, Any]] = []
    inspect_blocking: list[str] = []
    for hit in seen:
        report = _inspect_zip(hit)
        collected.extend(report["checks"])
        inspect_blocking.extend(report["blocking"])
        if report["ok"] and not blocking:
            return {
                "passed": True,
                "score_estimate": 100.0,
                "checks": report["checks"],
                "blocking_errors": [],
            }

    blocking.extend(inspect_blocking)
    n = len(collected)
    n_pass = sum(1 for item in collected if item["passed"])
    score = 100.0 * n_pass / n if n else 0.0
    return {
        "passed": False,
        "score_estimate": score,
        "checks": collected,
        "blocking_errors": blocking,
    }
