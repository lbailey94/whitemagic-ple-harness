# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic checks for clash-free data-hall MEP routing on an offset structural grid.

Units are explicit in every function name and docstring. Linear geometry for the
plan clash check is in metres. Plenum stacking and the grid-offset audit are in
millimetres. Chilled-water hydraulics are SI: cubic metres per second, metres,
metres squared per second, and metres of fluid head.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import re
import sys
import zipfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:
    from harness.domain_verifiers.verifier_data_hall_mep_routing import (
        check_ifc_mep_z_clearances,
        check_routed_ifc_text,
    )
except ImportError:  # pragma: no cover - fallback when loaded standalone by path
    _sibling = Path(__file__).with_name("verifier_data_hall_mep_routing.py")
    _spec = importlib.util.spec_from_file_location(
        "_wm_domain_verifier_data_hall_mep_routing", _sibling
    )
    if _spec is None or _spec.loader is None:
        raise
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _mod
    _spec.loader.exec_module(_mod)
    check_ifc_mep_z_clearances = _mod.check_ifc_mep_z_clearances
    check_routed_ifc_text = _mod.check_routed_ifc_text


TASK_SPEC: dict[str, Any] = {
    "id": "data-hall-mep-routing-offset",
    "title": "Clash-free MEP routing through a data hall on an offset structural grid",
    "domain": "Mechanical engineering",
    "grading": "checks",
    "deliverables": [
        "/app/files/dc_model__hall_seed005_d100__mep_routing/output/solution.py"
    ],
    "final_message_required": False,
    "governing_standards": [
        "ASHRAE TC 9.9 Thermal Guidelines for Data Processing Environments",
        "ASHRAE Standard 90.1-2022",
        "SMACNA HVAC Duct Construction Standards — Metal and Flexible",
        "NFPA 75 Standard for the Fire Protection of Information Technology Equipment",
        "NFPA 13 Standard for the Installation of Sprinkler Systems",
        "NFPA 70 National Electrical Code (Articles 110, 300, and 645)",
        "International Mechanical Code (IMC) 2021",
        "ASCE 7-22 Minimum Design Loads and Associated Criteria",
        "AISC 360-22 Specification for Structural Steel Buildings",
        "BICSI 002-2019 Data Center Design and Implementation Best Practices",
        "ASHRAE Handbook — Fundamentals, Duct and Pipe Design chapters",
    ],
    "fatal_traps": [
        "Snapping MEP centerlines to the architectural grid while columns remain on a translated structural grid, so a route that looks centered in a bay clips a column flange.",
        "Reporting centerline-to-centerline separation as clearance and omitting column half-width, duct or pipe half-width, and insulation build.",
        "Mixing millimetres and inches on the grid offset (12 in entered as 12 mm, or 300 mm entered as 0.3 mm).",
        "Stacking only bare metal dimensions in the ceiling plenum and omitting CHW insulation, duct liner, hanger zone, and the NFPA 13 sprinkler deflector drop.",
        "Treating a non-zero architectural-grid clearance as proof of a clash-free route when the structural offset consumes that entire gap.",
        "Computing chilled-water velocity from GPM or L/s while the Darcy routine assumes m^3/s, understating velocity by orders of magnitude.",
        "Packaging an empty or non-numeric solution.py, or a corrupt ZIP, at dc_model__hall_seed005_d100__mep_routing/output/solution.py.",
        "Ignoring the jog required where an offset grid shifts the hot-aisle corridor relative to the column-free band, so tray bend radius and duct fittings re-enter the column exclusion zone.",
        "Accepting IfcFlowSegment or IfcFlowFitting geometry whose routed length is zero, or a named CRAH consumer the route never reaches.",
        "Treating a non-finite grid offset, plenum depth, Darcy limit, or zero-length centerline as clearance or headroom.",
    ],
}

_MODEL_DIR = "dc_model__hall_seed005_d100__mep_routing"
_DELIVERABLE_SUFFIX = f"{_MODEL_DIR}/output/solution.py"
_G = 9.80665  # m/s^2, standard gravity


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: Any
    expected: Any
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _orient(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _on_segment(
    ax: float, ay: float, bx: float, by: float, cx: float, cy: float, tol: float = 1e-12
) -> bool:
    return (
        min(ax, bx) - tol <= cx <= max(ax, bx) + tol
        and min(ay, by) - tol <= cy <= max(ay, by) + tol
    )


def _segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    o1 = _orient(a[0], a[1], b[0], b[1], c[0], c[1])
    o2 = _orient(a[0], a[1], b[0], b[1], d[0], d[1])
    o3 = _orient(c[0], c[1], d[0], d[1], a[0], a[1])
    o4 = _orient(c[0], c[1], d[0], d[1], b[0], b[1])
    if o1 * o2 < 0.0 and o3 * o4 < 0.0:
        return True
    if o1 == 0.0 and _on_segment(a[0], a[1], b[0], b[1], c[0], c[1]):
        return True
    if o2 == 0.0 and _on_segment(a[0], a[1], b[0], b[1], d[0], d[1]):
        return True
    if o3 == 0.0 and _on_segment(c[0], c[1], d[0], d[1], a[0], a[1]):
        return True
    return o4 == 0.0 and _on_segment(c[0], c[1], d[0], d[1], b[0], b[1])


def _dist_point_segment(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    abx = bx - ax
    aby = by - ay
    ab2 = abx * abx + aby * aby
    if ab2 <= 0.0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / ab2))
    return math.hypot(px - (ax + t * abx), py - (ay + t * aby))


def _dist_segment_segment(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> float:
    if _segments_intersect(a, b, c, d):
        return 0.0
    return min(
        _dist_point_segment(a[0], a[1], c[0], c[1], d[0], d[1]),
        _dist_point_segment(b[0], b[1], c[0], c[1], d[0], d[1]),
        _dist_point_segment(c[0], c[1], a[0], a[1], b[0], b[1]),
        _dist_point_segment(d[0], d[1], a[0], a[1], b[0], b[1]),
    )


def _point_in_aabb(
    px: float, py: float, xmin: float, ymin: float, xmax: float, ymax: float
) -> bool:
    return xmin <= px <= xmax and ymin <= py <= ymax


def _dist_point_aabb(
    px: float, py: float, xmin: float, ymin: float, xmax: float, ymax: float
) -> float:
    dx = max(xmin - px, 0.0, px - xmax)
    dy = max(ymin - py, 0.0, py - ymax)
    return math.hypot(dx, dy)


def distance_segment_to_aabb_m(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
) -> float:
    """Minimum distance in metres from a centerline segment to an axis-aligned solid.

    A segment that enters the rectangle has distance 0. Otherwise the distance is
    the minimum of endpoint-to-rectangle and segment-to-each-edge distances.
    """
    if not all(
        math.isfinite(v) for v in (x1, y1, x2, y2, xmin, ymin, xmax, ymax)
    ):
        raise ValueError("Route and column geometry must be finite metres.")
    if xmin > xmax or ymin > ymax:
        raise ValueError("AABB minimums must not exceed maximums")
    if _point_in_aabb(x1, y1, xmin, ymin, xmax, ymax) or _point_in_aabb(
        x2, y2, xmin, ymin, xmax, ymax
    ):
        return 0.0
    edges = (
        ((xmin, ymin), (xmax, ymin)),
        ((xmax, ymin), (xmax, ymax)),
        ((xmax, ymax), (xmin, ymax)),
        ((xmin, ymax), (xmin, ymin)),
    )
    seg = ((x1, y1), (x2, y2))
    edge_dist = min(_dist_segment_segment(seg[0], seg[1], e0, e1) for e0, e1 in edges)
    end_dist = min(
        _dist_point_aabb(x1, y1, xmin, ymin, xmax, ymax),
        _dist_point_aabb(x2, y2, xmin, ymin, xmax, ymax),
    )
    return min(edge_dist, end_dist)


def check_route_column_clearance(
    x1_m: float,
    y1_m: float,
    x2_m: float,
    y2_m: float,
    column_xmin_m: float,
    column_ymin_m: float,
    column_xmax_m: float,
    column_ymax_m: float,
    mep_half_width_m: float,
    insulation_m: float,
    required_clearance_m: float,
) -> CheckResult:
    """Residual plan clearance from an insulated MEP half-width to a column face.

    clearance = distance(centerline, solid) - mep_half_width - insulation.
    The route passes when clearance >= required_clearance. All quantities are metres.
    A negative clearance is a physical clash.
    """
    name = "route_column_clearance"
    coords = (
        x1_m,
        y1_m,
        x2_m,
        y2_m,
        column_xmin_m,
        column_ymin_m,
        column_xmax_m,
        column_ymax_m,
        mep_half_width_m,
        insulation_m,
        required_clearance_m,
    )
    if not all(math.isfinite(v) for v in coords):
        return CheckResult(
            name=name,
            passed=False,
            severity="fatal",
            message="Route and column geometry must be finite metres.",
            measured=None,
            expected=required_clearance_m,
        )
    if math.hypot(x2_m - x1_m, y2_m - y1_m) <= 0.0:
        return CheckResult(
            name=name,
            passed=False,
            severity="fatal",
            message="Zero-length centerline is not a route.",
            measured=0.0,
            expected=required_clearance_m,
        )
    if min(mep_half_width_m, insulation_m, required_clearance_m) < 0.0:
        return CheckResult(
            name=name,
            passed=False,
            severity="fatal",
            message="Half-width, insulation, and required clearance must be non-negative metres.",
            measured=None,
            expected=required_clearance_m,
        )
    try:
        centerline_gap = distance_segment_to_aabb_m(
            x1_m,
            y1_m,
            x2_m,
            y2_m,
            column_xmin_m,
            column_ymin_m,
            column_xmax_m,
            column_ymax_m,
        )
    except ValueError as exc:
        return CheckResult(
            name=name,
            passed=False,
            severity="fatal",
            message=str(exc),
            measured=None,
            expected=required_clearance_m,
        )
    clearance = centerline_gap - mep_half_width_m - insulation_m
    passed = clearance + 1e-12 >= required_clearance_m
    return CheckResult(
        name=name,
        passed=passed,
        severity="info" if passed else "fatal",
        message=(
            "Insulated route clears the column exclusion zone."
            if passed
            else "Insulated route violates the column clearance on the structural grid."
        ),
        measured=clearance,
        expected=required_clearance_m,
        details={
            "centerline_gap_m": centerline_gap,
            "mep_half_width_m": mep_half_width_m,
            "insulation_m": insulation_m,
            "unit": "m",
        },
    )


def check_plenum_stack(
    available_mm: float,
    duct_height_mm: float,
    duct_insulation_mm: float,
    pipe_od_mm: float,
    pipe_insulation_mm: float,
    tray_depth_mm: float,
    sprinkler_drop_mm: float,
    gaps_mm: Sequence[float],
) -> CheckResult:
    """Vertical fit of insulated services inside the ceiling interstitial.

    stack = duct_height + 2*duct_insulation + pipe_od + 2*pipe_insulation
            + tray_depth + sprinkler_drop + sum(gaps).
    All inputs are millimetres. Two insulation thicknesses are added because
    insulation builds on both sides of a duct or pipe in the stacking direction.
    Passes when stack <= available depth.
    """
    name = "plenum_stack"
    parts = [
        available_mm,
        duct_height_mm,
        duct_insulation_mm,
        pipe_od_mm,
        pipe_insulation_mm,
        tray_depth_mm,
        sprinkler_drop_mm,
        *list(gaps_mm),
    ]
    if not all(math.isfinite(p) for p in parts):
        return CheckResult(
            name=name,
            passed=False,
            severity="fatal",
            message="Plenum dimensions must be finite millimetres.",
            measured=None,
            expected=available_mm,
        )
    if any(p < 0.0 for p in parts):
        return CheckResult(
            name=name,
            passed=False,
            severity="fatal",
            message="Plenum dimensions must be non-negative millimetres.",
            measured=None,
            expected=available_mm,
        )
    stack = (
        duct_height_mm
        + 2.0 * duct_insulation_mm
        + pipe_od_mm
        + 2.0 * pipe_insulation_mm
        + tray_depth_mm
        + sprinkler_drop_mm
        + float(sum(gaps_mm))
    )
    passed = stack <= available_mm + 1e-9
    return CheckResult(
        name=name,
        passed=passed,
        severity="info" if passed else "fatal",
        message=(
            "Insulated MEP stack fits the interstitial depth."
            if passed
            else "Insulated MEP stack exceeds the interstitial depth."
        ),
        measured=stack,
        expected=available_mm,
        details={"unit": "mm", "gap_sum_mm": float(sum(gaps_mm))},
    )


def darcy_friction_factor(reynolds: float, epsilon_m: float, diameter_m: float) -> float:
    """Darcy friction factor. Laminar f = 64/Re; turbulent uses Swamee-Jain.

    Swamee-Jain:
        f = 0.25 / (log10(eps/(3.7 D) + 5.74/Re^0.9))^2
    Valid as an explicit turbulent approximation for Re above about 5000 and
    relative roughness about 1e-6 to 1e-2. epsilon and diameter are metres.
    """
    if not all(math.isfinite(v) for v in (reynolds, epsilon_m, diameter_m)):
        raise ValueError("Darcy inputs must be finite")
    if diameter_m <= 0.0:
        raise ValueError("diameter_m must be positive")
    if reynolds <= 0.0:
        raise ValueError("reynolds must be positive")
    if reynolds < 2300.0:
        return 64.0 / reynolds
    rel = epsilon_m / diameter_m
    if rel < 0.0:
        raise ValueError("roughness must be non-negative")
    term = rel / 3.7 + 5.74 / (reynolds ** 0.9)
    if term <= 0.0:
        raise ValueError("Swamee-Jain argument must be positive")
    return 0.25 / (math.log10(term) ** 2)


def check_chw_darcy(
    flow_m3_s: float,
    diameter_m: float,
    length_m: float,
    roughness_m: float,
    nu_m2_s: float,
    v_max_m_s: float,
    hf_max_m: float,
) -> CheckResult:
    """Chilled-water velocity and Darcy-Weisbach head loss.

    A = pi D^2 / 4
    v = Q / A
    Re = v D / nu
    hf = f (L/D) v^2 / (2 g)

    Q is m^3/s, D and L and roughness are metres, nu is m^2/s, hf is metres of
    fluid. Passes when 0 <= v <= v_max and 0 <= hf <= hf_max.
    """
    name = "chw_darcy"
    expected = {"v_max_m_s": v_max_m_s, "hf_max_m": hf_max_m}
    dims = (
        flow_m3_s,
        diameter_m,
        length_m,
        roughness_m,
        nu_m2_s,
        v_max_m_s,
        hf_max_m,
    )
    if (
        not all(math.isfinite(v) for v in dims)
        or diameter_m <= 0.0
        or nu_m2_s <= 0.0
        or length_m <= 0.0
        or roughness_m < 0.0
        or flow_m3_s <= 0.0
        or v_max_m_s <= 0.0
        or hf_max_m <= 0.0
    ):
        return CheckResult(
            name=name,
            passed=False,
            severity="fatal",
            message="CHW flow, diameter, length, viscosity, and limits must be finite and physically positive.",
            measured=None,
            expected=expected,
        )
    area = math.pi * diameter_m * diameter_m / 4.0
    velocity = flow_m3_s / area
    reynolds = velocity * diameter_m / nu_m2_s
    try:
        friction = darcy_friction_factor(reynolds, roughness_m, diameter_m)
    except ValueError as exc:
        return CheckResult(
            name=name,
            passed=False,
            severity="fatal",
            message=str(exc),
            measured=None,
            expected=expected,
        )
    hf = friction * (length_m / diameter_m) * velocity * velocity / (2.0 * _G)
    passed = velocity <= v_max_m_s + 1e-12 and hf <= hf_max_m + 1e-12
    return CheckResult(
        name=name,
        passed=passed,
        severity="info" if passed else "fatal",
        message=(
            "CHW velocity and Darcy head loss are within the stated limits."
            if passed
            else "CHW velocity or Darcy head loss exceeds the stated limit."
        ),
        measured={"velocity_m_s": velocity, "hf_m": hf, "reynolds": reynolds, "f": friction},
        expected=expected,
        details={"unit_flow": "m^3/s", "unit_head": "m", "g_m_s2": _G},
    )


def check_offset_structural_clearance(
    route_x_mm: float,
    arch_column_x_mm: float,
    offset_mm: float,
    column_half_width_mm: float,
    mep_half_width_mm: float,
    required_clear_mm: float,
    insulation_mm: float = 0.0,
) -> CheckResult:
    """One-dimensional clearance after shifting the column onto the structural grid.

    real_column_x = architectural_column_x + offset.
    clearance = |route_x - real_column_x| - column_half_width - mep_half_width - insulation.
    Millimetres. A design that only subtracts the architectural column location
    is unsafe whenever offset is nonzero. Passes when clearance >= required.
    """
    name = "offset_structural_clearance"
    dims = (
        column_half_width_mm,
        mep_half_width_mm,
        required_clear_mm,
        insulation_mm,
    )
    if (
        not all(
            math.isfinite(v)
            for v in (route_x_mm, arch_column_x_mm, offset_mm, *dims)
        )
        or min(dims) < 0.0
    ):
        return CheckResult(
            name=name,
            passed=False,
            severity="fatal",
            message="Coordinates, half-widths, insulation, and required clearance must be finite millimetres.",
            measured=None,
            expected=required_clear_mm,
        )
    real_column_x = arch_column_x_mm + offset_mm
    architectural_clearance = (
        abs(route_x_mm - arch_column_x_mm)
        - column_half_width_mm
        - mep_half_width_mm
        - insulation_mm
    )
    clearance = (
        abs(route_x_mm - real_column_x)
        - column_half_width_mm
        - mep_half_width_mm
        - insulation_mm
    )
    passed = clearance + 1e-9 >= required_clear_mm
    false_architectural_pass = (
        architectural_clearance + 1e-9 >= required_clear_mm and not passed
    )
    if passed:
        message = "Route clears the offset structural column."
    elif false_architectural_pass:
        message = (
            "Architectural-grid clearance would pass, but the structural offset causes a clash."
        )
    else:
        message = "Route does not clear the offset structural column."
    return CheckResult(
        name=name,
        passed=passed,
        severity="info" if passed else "fatal",
        message=message,
        measured=clearance,
        expected=required_clear_mm,
        details={
            "unit": "mm",
            "real_column_x_mm": real_column_x,
            "architectural_clearance_mm": architectural_clearance,
            "false_architectural_pass": false_architectural_pass,
            "insulation_mm": insulation_mm,
        },
    )


def check_length_unit_consistency(
    value: float,
    unit: str,
    expected_unit: str,
    min_plausible: float,
    max_plausible: float,
) -> CheckResult:
    """Reject a length whose unit label or magnitude does not match the declared system.

    Passes only when unit == expected_unit and min_plausible <= value <= max_plausible.
    This catches an inch offset labeled mm, and a metre value dropped into a mm field
    (for example 0.3 where 300 mm was intended) when plausible bounds are set for the bay.
    """
    name = "length_unit_consistency"
    if not all(math.isfinite(v) for v in (value, min_plausible, max_plausible)):
        return CheckResult(
            name=name,
            passed=False,
            severity="fatal",
            message="Length value and plausible bounds must be finite.",
            measured={"value": value, "unit": unit},
            expected={"unit": expected_unit, "min": min_plausible, "max": max_plausible},
        )
    if min_plausible > max_plausible:
        return CheckResult(
            name=name,
            passed=False,
            severity="fatal",
            message="Plausible bounds are inverted.",
            measured=value,
            expected={"unit": expected_unit, "min": min_plausible, "max": max_plausible},
        )
    unit_ok = unit.strip().lower() == expected_unit.strip().lower()
    magnitude_ok = min_plausible <= value <= max_plausible
    passed = unit_ok and magnitude_ok
    if not unit_ok:
        message = f"Unit '{unit}' does not match expected '{expected_unit}'."
    elif not magnitude_ok:
        message = "Magnitude is outside the plausible range for the declared unit."
    else:
        message = "Length unit and magnitude are consistent."
    return CheckResult(
        name=name,
        passed=passed,
        severity="info" if passed else "fatal",
        message=message,
        measured={"value": value, "unit": unit},
        expected={"unit": expected_unit, "min": min_plausible, "max": max_plausible},
    )


def _score(checks: list[dict[str, Any]]) -> float:
    if not checks:
        return 0.0
    passed = sum(1 for c in checks if c.get("passed"))
    return round(passed / len(checks), 4)


def _python_content_errors(text: str) -> list[str]:
    errors: list[str] = []
    if not text.strip():
        errors.append("solution.py is empty")
        return errors
    if "\ufffd" in text:
        errors.append("solution.py is not valid UTF-8")
        return errors
    try:
        ast.parse(text)
    except SyntaxError as exc:
        errors.append(f"solution.py has a Python syntax error: {exc.msg}")
    if not re.search(r"^\s*(?:async\s+)?def\s+\w+\s*\(", text, re.MULTILINE):
        errors.append("solution.py is missing a function definition")
    if re.search(r"[0-9]", text) is None:
        errors.append("solution.py is missing required numeric route data")
    return errors


def _ifc_outputs(root: Path) -> list[Path]:
    out = root / _MODEL_DIR / "output"
    if not out.is_dir():
        return []
    return sorted(path for path in out.glob("*.ifc") if path.is_file())


def _zip_members_named_solution(
    path: Path,
) -> tuple[list[str], list[tuple[str, str]], list[str]]:
    """Return (matching solution texts, (ifc_name, ifc_text) pairs, blocking errors)."""
    blocking: list[str] = []
    try:
        with zipfile.ZipFile(path) as zf:
            names = [
                n
                for n in zf.namelist()
                if not n.endswith("/")
                and n.replace("\\", "/").lstrip("/").endswith(_DELIVERABLE_SUFFIX)
            ]
            if not names:
                blocking.append(
                    f"{path.name} does not contain {_DELIVERABLE_SUFFIX}"
                )
                return [], [], blocking
            texts = [zf.read(name).decode("utf-8") for name in names]
            ifc_entries: list[tuple[str, str]] = []
            for member in sorted(zf.namelist()):
                if not member.endswith("/") and member.lower().endswith(".ifc"):
                    try:
                        ifc_text = zf.read(member).decode("utf-8")
                    except UnicodeDecodeError:
                        ifc_text = ""
                    ifc_entries.append((Path(member).name, ifc_text))
            return texts, ifc_entries, blocking
    except zipfile.BadZipFile:
        blocking.append(f"corrupt zip archive: {path.name}")
        return [], [], blocking
    except UnicodeDecodeError:
        blocking.append(f"solution.py in {path.name} is not valid UTF-8")
        return [], [], blocking


def _check_ifc_entries(
    entries: list[tuple[str, str]],
    checks: list[CheckResult],
    blocking: list[str],
) -> None:
    for ifc_name, ifc_text in entries:
        routed = check_routed_ifc_text(ifc_text)
        checks.append(
            CheckResult(
                name=routed.name,
                passed=routed.passed,
                severity=routed.severity,
                message=routed.message,
                measured=routed.measured,
                expected=routed.expected,
                details={"file": ifc_name},
            )
        )
        if not routed.passed:
            blocking.append(f"{ifc_name}: {routed.message}")
        for z_check in check_ifc_mep_z_clearances(ifc_text):
            checks.append(
                CheckResult(
                    name=z_check.name,
                    passed=z_check.passed,
                    severity=z_check.severity,
                    message=z_check.message,
                    measured=z_check.measured,
                    expected=z_check.expected,
                    details={"file": ifc_name},
                )
            )
            if not z_check.passed:
                blocking.append(f"{ifc_name}: {z_check.message}")


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict[str, Any]:
    """Verify the PLE solution.py path, including ZIP packaging and IFC geometry.

    Accepts root/dc_model__hall_seed005_d100__mep_routing/output/solution.py
    or a ZIP anywhere under root whose member path ends with that suffix and
    whose extracted text satisfies the same content rules. An empty file,
    non-UTF-8/invalid Python, or a corrupt archive is a blocking error. Any
    delivered ``*.ifc`` files are validated with ``check_routed_ifc_text``.
    final_message is not required.
    """
    root = Path(root_dir)
    checks: list[CheckResult] = []
    blocking: list[str] = []
    target = root / _DELIVERABLE_SUFFIX

    if target.is_file():
        raw = target.read_bytes()
        if raw.startswith(b"PK"):
            content_errors = ["solution.py begins with PK zip magic, not Python"]
        else:
            try:
                text = raw.decode("utf-8")
                content_errors = _python_content_errors(text)
            except UnicodeDecodeError:
                content_errors = ["solution.py is not valid UTF-8"]
        ok = not content_errors
        checks.append(
            CheckResult(
                name="deliverable_solution_py",
                passed=ok,
                severity="info" if ok else "fatal",
                message="solution.py meets path and content rules."
                if ok
                else "; ".join(content_errors),
                measured={"bytes": target.stat().st_size, "path": _DELIVERABLE_SUFFIX},
                expected="non-empty UTF-8 Python with a function and numeric data",
            )
        )
        blocking.extend(content_errors)
        disk_ifcs: list[tuple[str, str]] = []
        for ifc_path in _ifc_outputs(root):
            try:
                ifc_text = ifc_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                ifc_text = ""
            disk_ifcs.append((ifc_path.name, ifc_text))
        _check_ifc_entries(disk_ifcs, checks, blocking)
    else:
        zip_paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".zip")
        if not zip_paths:
            message = f"missing deliverable {_DELIVERABLE_SUFFIX}"
            checks.append(
                CheckResult(
                    name="deliverable_solution_py",
                    passed=False,
                    severity="fatal",
                    message=message,
                    measured=None,
                    expected=_DELIVERABLE_SUFFIX,
                )
            )
            blocking.append(message)
        else:
            found_ok = False
            zip_checks: list[CheckResult] = []
            zip_blocking: list[str] = []
            winning_ifcs: list[tuple[str, str]] = []
            for zp in zip_paths:
                texts, ifc_entries, zip_errors = _zip_members_named_solution(zp)
                if zip_errors and not texts:
                    zip_blocking.extend(zip_errors)
                    zip_checks.append(
                        CheckResult(
                            name="deliverable_zip",
                            passed=False,
                            severity="fatal",
                            message="; ".join(zip_errors),
                            measured=str(zp),
                            expected=f"readable zip containing {_DELIVERABLE_SUFFIX}",
                        )
                    )
                    continue
                member_errors: list[str] = []
                for text in texts:
                    member_errors = _python_content_errors(text)
                    if not member_errors:
                        found_ok = True
                        break
                if found_ok:
                    checks.append(
                        CheckResult(
                            name="deliverable_zip",
                            passed=True,
                            severity="info",
                            message="ZIP contains a usable solution.py.",
                            measured=str(zp),
                            expected=_DELIVERABLE_SUFFIX,
                        )
                    )
                    zip_blocking.clear()
                    winning_ifcs = ifc_entries
                    break
                zip_checks.append(
                    CheckResult(
                        name="deliverable_zip",
                        passed=False,
                        severity="fatal",
                        message="; ".join(member_errors) or "solution.py in zip failed content checks",
                        measured=str(zp),
                        expected=_DELIVERABLE_SUFFIX,
                    )
                )
                zip_blocking.extend(member_errors)
            if found_ok:
                _check_ifc_entries(winning_ifcs, checks, blocking)
            else:
                checks.extend(zip_checks)
                blocking.extend(zip_blocking)
                if not blocking:
                    blocking.append("no usable solution.py in zip archives")

    if final_message.strip() and not TASK_SPEC["final_message_required"]:
        checks.append(
            CheckResult(
                name="final_message_not_required",
                passed=True,
                severity="info",
                message="A final message was supplied even though grading does not require one.",
                measured=len(final_message),
                expected=0,
            )
        )

    check_dicts = [c.to_dict() for c in checks]
    passed = not blocking and all(c.passed for c in checks) and len(checks) > 0
    return {
        "passed": passed,
        "score_estimate": 1.0 if passed else _score(check_dicts),
        "checks": check_dicts,
        "blocking_errors": blocking,
    }
