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

import hashlib
import json
import math
import re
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
METHOD_MEMBER = "method.json"
REGISTER_MEMBER = "constraint_register.json"
REQUIRED_REGISTER_FAMILIES = (
    "deflection_units",
    "residual_floor",
    "shore_eccentricity",
    "bolt_interaction",
    "collector",
    "headroom",
    "finite_cost",
    "span_positive",
)
METHOD_KEYS = (
    "w_kip_per_ft",
    "span_ft",
    "E_ksi",
    "I_in4",
    "limit_ratio",
    "reported_delta_in",
    "tributary_area_ft2",
    "construction_load_psf",
    "n_posts",
    "allowable_post_kip",
    "eccentricity_in",
    "post_depth_in",
    "design_ll_psf",
    "existing_superimposed_dl_psf",
    "reduction_factor",
    "Vu_kip",
    "Tu_kip",
    "Ab_in2",
    "Fnv_ksi",
    "Fnt_ksi",
    "phi",
    "n_bolts",
    "diaphragm_shear_klf",
    "collector_length_ft",
    "collector_capacity_kip",
    "floor_to_floor_ft",
    "beam_depth_in",
    "shore_stack_in",
    "min_clear_ft",
    "installed_cost",
)
_NONFINITE_TOKENS = frozenset({"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity", "nan"})
_TEXT_NONFINITE_RE = re.compile(r"(?i)(?:=|:)\s*[+-]?(?:inf(?:inity)?|nan)(?![A-Za-z0-9_])")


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
    if not all(math.isfinite(v) for v in (w_kip_per_ft, span_ft, E_ksi, I_in4, limit_ratio)):
        return CheckResult(
            "beam_deflection", False, "fatal",
            "Deflection inputs must be finite.",
            float("nan"), 0.0,
        )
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
    if not (math.isfinite(delta_in) and math.isfinite(limit_in)):
        return CheckResult(
            "beam_deflection", False, "fatal",
            "Computed deflection is not finite.",
            float("nan"), 0.0,
        )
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
    if (
        isinstance(n_posts, bool)
        or not all(
            math.isfinite(float(v))
            for v in (tributary_area_ft2, construction_load_psf, n_posts, allowable_post_kip, eccentricity_in, post_depth_in)
        )
    ):
        return CheckResult(
            "shore_post_capacity", False, "fatal",
            "Shore post inputs must be finite.",
            float("nan"), 0.0,
        )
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
    if not math.isfinite(p_eff):
        return CheckResult(
            "shore_post_capacity", False, "fatal",
            "Effective shore load is not finite.",
            float("nan"), float(allowable_post_kip),
        )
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
    if not all(
        math.isfinite(v)
        for v in (design_ll_psf, existing_superimposed_dl_psf, construction_load_psf, reduction_factor)
    ):
        return CheckResult(
            "occupied_floor_residual", False, "fatal",
            "Occupied floor residual inputs must be finite.",
            float("nan"), 0.0,
        )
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
    if (
        isinstance(n_bolts, bool)
        or not all(math.isfinite(float(v)) for v in (Vu_kip, Tu_kip, Ab_in2, Fnv_ksi, Fnt_ksi, phi, n_bolts))
    ):
        return CheckResult(
            "bolt_interaction", False, "fatal",
            "Bolt interaction inputs must be finite.",
            float("nan"), 1.0,
        )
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
    if not math.isfinite(ratio):
        return CheckResult(
            "bolt_interaction", False, "fatal",
            "Bolt interaction ratio is not finite.",
            float("nan"), 1.0,
        )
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
    if not all(math.isfinite(v) for v in (diaphragm_shear_klf, collector_length_ft, collector_capacity_kip)):
        return CheckResult(
            "collector_force", False, "fatal",
            "Collector inputs must be finite.",
            float("nan"), 0.0,
        )
    if collector_length_ft <= 0 or collector_capacity_kip <= 0 or diaphragm_shear_klf < 0:
        return CheckResult(
            "collector_force", False, "fatal",
            "Invalid collector length, capacity, or shear.",
            float("nan"), float(collector_capacity_kip) if collector_capacity_kip else 0.0,
        )
    force = diaphragm_shear_klf * collector_length_ft
    if not math.isfinite(force):
        return CheckResult(
            "collector_force", False, "fatal",
            "Collector force is not finite.",
            float("nan"), float(collector_capacity_kip),
        )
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
    if not all(math.isfinite(v) for v in (floor_to_floor_ft, beam_depth_in, shore_stack_in, min_clear_ft)):
        return CheckResult(
            "net_headroom", False, "fatal",
            "Headroom inputs must be finite.",
            float("nan"), 7.0,
        )
    if floor_to_floor_ft <= 0 or min_clear_ft <= 0 or beam_depth_in < 0 or shore_stack_in < 0:
        return CheckResult(
            "net_headroom", False, "fatal",
            "Invalid floor height, minimum, or stack depth.",
            float("nan"), float(min_clear_ft) if min_clear_ft else 0.0,
        )
    clear_ft = floor_to_floor_ft - (beam_depth_in + shore_stack_in) / 12.0
    if not math.isfinite(clear_ft):
        return CheckResult(
            "net_headroom", False, "fatal",
            "Clear height is not finite.",
            float("nan"), float(min_clear_ft),
        )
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


class _NonFiniteJsonError(ValueError):
    pass


def _reject_nonfinite_json_constant(token: str) -> None:
    raise _NonFiniteJsonError(f"Non-finite JSON constant {token!r} is not allowed.")


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be numeric, not bool")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is not numeric") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _scan_json_nonfinite(obj: Any, prefix: str = "$") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for key, val in obj.items():
            hits.extend(_scan_json_nonfinite(val, f"{prefix}.{key}"))
            if len(hits) >= 5:
                return hits
    elif isinstance(obj, list):
        for idx, val in enumerate(obj):
            hits.extend(_scan_json_nonfinite(val, f"{prefix}[{idx}]"))
            if len(hits) >= 5:
                return hits
    elif isinstance(obj, float) and not math.isfinite(obj):
        hits.append(f"{prefix} is non-finite ({obj})")
    elif isinstance(obj, str) and obj.strip().lower() in _NONFINITE_TOKENS:
        hits.append(f"{prefix} has non-finite token {obj!r}")
    return hits


def _close(reported: float, expected: float, rel: float = 0.02, abs_tol: float = 0.02) -> bool:
    scale = max(abs(expected), abs(reported), 1e-9)
    return abs(reported - expected) <= max(abs_tol, rel * scale)


def _section_hits(text: str) -> list[str]:
    """Require each section phrase on a line that does not negate or stub it."""
    missing: list[str] = []
    for section in REQUIRED_SECTIONS:
        ok = False
        for line in text.lower().splitlines():
            idx = line.find(section)
            if idx < 0:
                continue
            prefix = line[:idx]
            suffix = line[idx + len(section) :]
            if re.search(r"\b(no|not|without|missing|omit|omitted|none|tbd|todo|placeholder)\b", prefix):
                continue
            if section == "load path" and prefix.endswith("un"):
                continue
            if re.match(r"^\s*[:\-]?\s*(?:not\s+provided|not\s+shown|missing|none|tbd|todo|placeholder|n/?a|omit(?:ted)?)\b", suffix):
                continue
            ok = True
            break
        if not ok:
            missing.append(section)
    return missing


def _evaluate_method(spec: dict[str, Any]) -> list[CheckResult]:
    missing = [key for key in METHOD_KEYS if key not in spec]
    if missing:
        return [CheckResult("method_schema", False, "fatal", f"method.json missing {missing[0]}.", float(len(missing)), float(len(METHOD_KEYS)))]
    try:
        vals = {key: _finite(spec[key], key) for key in METHOD_KEYS}
        n_posts = int(spec["n_posts"])
        n_bolts = int(spec["n_bolts"])
        if float(n_posts) != vals["n_posts"] or float(n_bolts) != vals["n_bolts"]:
            raise ValueError("n_posts and n_bolts must be integers")
    except (TypeError, ValueError) as exc:
        return [CheckResult("method_schema", False, "fatal", str(exc), float("nan"), 0.0)]
    if vals["limit_ratio"] < 360.0 or vals["reduction_factor"] <= 0.0 or vals["reduction_factor"] > 0.75:
        return [CheckResult("method_schema", False, "fatal", "limit_ratio must be >= 360 and occupied residual factor in (0, 0.75].", vals["reduction_factor"], 0.75)]
    if vals["installed_cost"] < 0.0:
        return [CheckResult("installed_cost", False, "fatal", "installed_cost must be finite and >= 0.", vals["installed_cost"], 0.0)]
    checks = [
        beam_deflection_check(vals["w_kip_per_ft"], vals["span_ft"], vals["E_ksi"], vals["I_in4"], vals["limit_ratio"]),
        reported_deflection_unit_check(vals["w_kip_per_ft"], vals["span_ft"], vals["E_ksi"], vals["I_in4"], vals["reported_delta_in"]),
        shore_post_capacity_check(vals["tributary_area_ft2"], vals["construction_load_psf"], n_posts, vals["allowable_post_kip"], vals["eccentricity_in"], vals["post_depth_in"]),
        occupied_floor_residual_capacity_check(vals["design_ll_psf"], vals["existing_superimposed_dl_psf"], vals["construction_load_psf"], vals["reduction_factor"]),
        bolt_shear_tension_interaction_check(vals["Vu_kip"], vals["Tu_kip"], vals["Ab_in2"], vals["Fnv_ksi"], vals["Fnt_ksi"], vals["phi"], n_bolts),
        collector_force_check(vals["diaphragm_shear_klf"], vals["collector_length_ft"], vals["collector_capacity_kip"]),
        net_headroom_check(vals["floor_to_floor_ft"], vals["beam_depth_in"], vals["shore_stack_in"], vals["min_clear_ft"]),
    ]
    text = json.dumps(spec).lower()
    if vals["Tu_kip"] > 0.0 and ("shear only" in text or "shear alone" in text):
        checks.append(CheckResult("bolt_interaction", False, "fatal", "Combined shear and tension marked shear-only.", vals["Tu_kip"], 0.0))
    fatalized: list[CheckResult] = []
    for item in checks:
        if item.passed:
            fatalized.append(item)
        else:
            fatalized.append(CheckResult(item.name, False, "fatal", item.message, item.measured, item.expected))
    return fatalized


def _check_frame_register(payload: bytes, spec: dict[str, Any] | None) -> list[CheckResult]:
    try:
        rows = json.loads(payload.decode("utf-8"), parse_constant=_reject_nonfinite_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, _NonFiniteJsonError) as exc:
        return [CheckResult("constraint_register", False, "fatal", f"Register is not finite UTF-8 JSON: {exc}", 0.0, 1.0)]
    nonfinite = _scan_json_nonfinite(rows, REGISTER_MEMBER)
    if nonfinite:
        return [CheckResult("constraint_register", False, "fatal", "; ".join(nonfinite), 0.0, 1.0)]
    items = rows.get("rows") if isinstance(rows, dict) else rows
    if not isinstance(items, list):
        return [CheckResult("constraint_register", False, "fatal", "Register rows must be a list.", 0.0, 8.0)]
    families: dict[str, float] = {}
    for row in items:
        if not isinstance(row, dict) or "family" not in row or "value" not in row:
            return [CheckResult("constraint_register", False, "fatal", "Each register row needs family and value.", 0.0, 1.0)]
        try:
            families[str(row["family"])] = _finite(row["value"], str(row["family"]))
        except ValueError as exc:
            return [CheckResult("constraint_register", False, "fatal", str(exc), 0.0, 1.0)]
    missing = [name for name in REQUIRED_REGISTER_FAMILIES if name not in families]
    if missing or len(items) < 8:
        return [CheckResult("constraint_register", False, "fatal", f"Register missing {missing or 'rows'}.", float(len(items)), 8.0)]
    results = [CheckResult("constraint_register", True, "info", "Eight finite register families present.", float(len(items)), 8.0)]
    if spec is not None and all(k in spec for k in ("reported_delta_in", "construction_load_psf", "installed_cost", "span_ft", "diaphragm_shear_klf", "collector_length_ft")):
        try:
            comparisons = (
                ("deflection_units", _finite(spec["reported_delta_in"], "reported_delta_in")),
                ("residual_floor", _finite(spec["construction_load_psf"], "construction_load_psf")),
                ("finite_cost", _finite(spec["installed_cost"], "installed_cost")),
                ("span_positive", _finite(spec["span_ft"], "span_ft")),
                ("collector", _finite(spec["diaphragm_shear_klf"], "diaphragm_shear_klf") * _finite(spec["collector_length_ft"], "collector_length_ft")),
            )
        except ValueError:
            comparisons = ()
        for fam, expected in comparisons:
            if not _close(families[fam], expected):
                results.append(CheckResult("constraint_register", False, "fatal", f"Register {fam} disagrees with method.json.", families[fam], expected))
    return results


def _canonical_paths(root: Path) -> list[Path]:
    found: list[Path] = []
    seen_resolved: set[Path] = set()
    for rel in TASK_SPEC["deliverables"]:
        rel_path = Path(rel.lstrip("/"))
        options = [root / rel_path]
        if rel_path.parts and rel_path.parts[0] == "filesystem":
            options.append(root.joinpath(*rel_path.parts[1:]))
        for candidate in options:
            if candidate.is_file():
                resolved = candidate.resolve()
                if resolved not in seen_resolved:
                    seen_resolved.add(resolved)
                    found.append(candidate)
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
            bad = archive.testzip()
            if bad is not None:
                blocking.append(f"Corrupt zip member: {bad}")
                checks.append({
                    "name": "zip_integrity", "passed": False, "severity": "fatal",
                    "message": f"Corrupt member {bad}", "measured": 0.0, "expected": 1.0,
                })
                return {"ok": False, "checks": checks, "blocking": blocking}
            names = archive.namelist()
            if len(names) == 0:
                blocking.append("Empty archive")
                checks.append({
                    "name": "zip_nonempty", "passed": False, "severity": "fatal",
                    "message": "Archive has no members", "measured": 0.0, "expected": 1.0,
                })
                return {"ok": False, "checks": checks, "blocking": blocking}
            text_parts: list[str] = []
            method_raw: bytes | None = None
            register_raw: bytes | None = None
            for name in names:
                raw = archive.read(name)
                lower_name = name.lower()
                if lower_name == METHOD_MEMBER or lower_name.endswith("/" + METHOD_MEMBER):
                    method_raw = raw
                if lower_name == REGISTER_MEMBER or lower_name.endswith("/" + REGISTER_MEMBER):
                    register_raw = raw
                if lower_name.endswith(".json"):
                    try:
                        parsed = json.loads(raw.decode("utf-8"), parse_constant=_reject_nonfinite_json_constant)
                    except (UnicodeDecodeError, json.JSONDecodeError, _NonFiniteJsonError) as exc:
                        blocking.append(f"Invalid JSON: {name} ({exc})")
                        checks.append({
                            "name": "json_member", "passed": False, "severity": "fatal",
                            "message": f"Invalid JSON member {name}", "measured": 0.0, "expected": 1.0,
                        })
                        parsed = None
                    if parsed is not None:
                        nonfinite = _scan_json_nonfinite(parsed, name)
                        if nonfinite:
                            blocking.append("; ".join(nonfinite))
                            checks.append({
                                "name": "json_finite", "passed": False, "severity": "fatal",
                                "message": "; ".join(nonfinite), "measured": 0.0, "expected": 1.0,
                            })
                        if isinstance(parsed, dict):
                            for cost_key in ("installed_cost", "cost_usd", "total_cost"):
                                if cost_key in parsed and parsed[cost_key] is not None:
                                    try:
                                        if _finite(parsed[cost_key], cost_key) < 0.0:
                                            raise ValueError(f"{cost_key} must be >= 0")
                                    except ValueError as exc:
                                        blocking.append(f"{name}: {exc}")
                                        checks.append({
                                            "name": "installed_cost", "passed": False, "severity": "fatal",
                                            "message": str(exc), "measured": 0.0, "expected": 0.0,
                                        })
                if lower_name.endswith((".md", ".txt", ".json", ".csv")):
                    try:
                        text_parts.append(raw.decode("utf-8").lower())
                    except UnicodeDecodeError as exc:
                        blocking.append(f"Invalid UTF-8 in {name}: {exc}")
                        checks.append({
                            "name": "utf8_member", "passed": False, "severity": "fatal",
                            "message": f"Invalid UTF-8 in {name}", "measured": 0.0, "expected": 1.0,
                        })
            blob = "\n".join(text_parts)
            missing = _section_hits(blob)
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

            spec: dict[str, Any] | None = None
            if method_raw is not None:
                try:
                    loaded = json.loads(method_raw.decode("utf-8"), parse_constant=_reject_nonfinite_json_constant)
                except (UnicodeDecodeError, json.JSONDecodeError, _NonFiniteJsonError) as exc:
                    blocking.append(f"method.json: {exc}")
                    loaded = None
                if isinstance(loaded, dict):
                    spec = loaded
                    for item in _evaluate_method(spec):
                        checks.append(item.as_dict())
                        if not item.passed:
                            blocking.append(f"{item.name}: {item.message}")
                elif loaded is not None:
                    blocking.append("method.json root must be an object.")
                    checks.append({"name": "method_schema", "passed": False, "severity": "fatal", "message": "method.json root must be an object.", "measured": 0.0, "expected": 1.0})

            if register_raw is not None:
                for item in _check_frame_register(register_raw, spec):
                    checks.append(item.as_dict())
                    if not item.passed:
                        blocking.append(f"{item.name}: {item.message}")

            passed = len(missing) == 0 and not blocking and all(c["passed"] for c in checks)
            return {"ok": passed, "checks": checks, "blocking": blocking}
    except zipfile.BadZipFile:
        blocking.append(f"BadZipFile: {path.name}")
        checks.append({
            "name": "zip_open", "passed": False, "severity": "fatal",
            "message": "BadZipFile", "measured": 0.0, "expected": 1.0,
        })
        return {"ok": False, "checks": checks, "blocking": blocking}


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict[str, Any]:
    """Locate submission ZIP(s) at harness deliverable paths and inspect them.

    Canonical deliverable paths are checked first (with dual-path parity if both
    exist). Root output/submission.zip or submission.zip are fallbacks only when
    no canonical deliverable archive exists.
    """
    root = Path(root_dir)
    blocking: list[str] = []
    if final_message.strip():
        lowered = final_message.lower()
        if re.search(r"(?<![A-Z])FAIL(?![A-Z])", final_message.upper()):
            blocking.append("final_message reports FAIL.")
        elif _TEXT_NONFINITE_RE.search(final_message) or any(flag in lowered for flag in ("todo", "placeholder", "not calculated")):
            blocking.append("final_message is incomplete or reports non-finite values.")

    canonical = _canonical_paths(root)
    seen: list[Path] = list(canonical)
    if not seen:
        for fallback in (root / "output" / "submission.zip", root / "submission.zip"):
            if fallback.is_file():
                seen.append(fallback)
                break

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

    if len(canonical) >= 2:
        digests: list[tuple[str | None, str | None]] = []
        for hit in canonical:
            try:
                with zipfile.ZipFile(hit) as archive:
                    names = archive.namelist()
                    m_name = next((n for n in names if n == METHOD_MEMBER or n.endswith("/" + METHOD_MEMBER)), None)
                    r_name = next((n for n in names if n == REGISTER_MEMBER or n.endswith("/" + REGISTER_MEMBER)), None)
                    m_dig = None if m_name is None else hashlib.sha256(archive.read(m_name)).hexdigest()
                    r_dig = None if r_name is None else hashlib.sha256(archive.read(r_name)).hexdigest()
                    digests.append((m_dig, r_dig))
            except zipfile.BadZipFile:
                digests.append(("bad", "bad"))
        if len(set(digests)) != 1:
            blocking.append("Canonical submission zips disagree.")

    collected: list[dict[str, Any]] = []
    inspect_blocking: list[str] = []
    all_ok = True
    for hit in seen:
        report = _inspect_zip(hit)
        collected.extend(report["checks"])
        inspect_blocking.extend(report["blocking"])
        if not report["ok"]:
            all_ok = False

    blocking.extend(inspect_blocking)
    n = len(collected)
    n_pass = sum(1 for item in collected if item["passed"])
    score = 100.0 * n_pass / n if n else 0.0
    if all_ok and not blocking:
        return {
            "passed": True,
            "score_estimate": 100.0,
            "checks": collected,
            "blocking_errors": [],
        }

    return {
        "passed": False,
        "score_estimate": score,
        "checks": collected,
        "blocking_errors": blocking,
    }
