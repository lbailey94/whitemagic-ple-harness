# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic checks for seismic diaphragm shears and shear-wall loads.

Units are US customary unless a symbol states otherwise:
- force: kip (1 kip = 1000 lbf)
- unit shear and uniform diaphragm load: plf (lbf/ft)
- length: ft
- spectral acceleration S_DS: g (dimensionless multiplier)
- period: s

Diaphragm design force: ASCE/SEI 7-22 Section 12.10.1.1.
Vertical distribution: ASCE/SEI 7-22 Section 12.8.3.
Accidental eccentricity: ASCE/SEI 7-22 Section 12.8.4.2.
Chord equilibrium uses the simple-beam moment w*L^2/8 divided by diaphragm depth.
"""

from __future__ import annotations

import json
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path


TASK_SPEC: dict = {
    "id": "seismic-diaphragm-shear",
    "title": "Seismic diaphragm shears and shear-wall loads",
    "domain": "Structural engineering",
    "grading": "checks",
    "deliverables": [
        "/filesystem/final_batch4__structural_task6_seismic_diaphragm_shear__blind/output/submission.zip"
    ],
    "governing_standards": [
        "ASCE/SEI 7-22 Chapters 11 and 12 (Sections 12.8.3, 12.8.4.2, and 12.10.1.1)",
        "ACI 318-19 Chapter 12 (diaphragms, chords, and collectors)",
        "AISC 341-22 Seismic Provisions for Structural Steel Buildings",
        "AISC 360-22 Specification for Structural Steel Buildings",
        "AWC SDPWS-2021 Special Design Provisions for Wind and Seismic",
        "TMS 402/602-22 Building Code Requirements and Specification for Masonry Structures",
        "IBC 2021 International Building Code (adopts ASCE 7 by reference)",
    ],
    "fatal_traps": [
        "Reporting F_px = (sum F_i / sum w_i) * w_px without clamping to the ASCE 7-22 Section 12.10.1.1 limits 0.2*S_DS*I_e*w_px and 0.4*S_DS*I_e*w_px.",
        "Computing diaphragm unit shear on the span (the direction of loading) instead of the depth parallel to the shear-wall line, or reporting V/depth in kip/ft as though it were plf and dropping the 1000 lbf/kip factor.",
        "Sizing diaphragm chords from a fixed-end moment w*L^2/12, or dividing the simple-beam moment by the span, instead of T = w*L^2/(8*d).",
        "Assigning the collector the full edge shear v*L rather than v times the collector length outboard of the shear wall, or ignoring centered versus end wall placement.",
        "Splitting rigid-diaphragm story shear equally or by tributary width instead of by relative lateral rigidity, V_i = V*R_i/sum(R).",
        "Taking accidental torsion eccentricity as 5 percent of the plan dimension parallel to the seismic force, or as 10 percent of the perpendicular dimension, instead of 0.05 times the perpendicular plan dimension (ASCE 7-22 Section 12.8.4.2).",
        "Inverting the shear-wall overturning couple to V*L/h instead of C = V*h/L, where the couple arm is the wall length in plan.",
        "Using vertical-distribution exponent k = 1 for T > 0.5 s instead of k = 2 for T >= 2.5 s and k = 1 + (T-0.5)/2 between those periods (ASCE 7-22 Section 12.8.3).",
    ],
}

REQUIRED_MEMBER = "diaphragm_calc.json"
REQUIRED_NUMERIC_KEYS = ("Fpx_kip", "unit_shear_plf", "chord_force_kip", "wall_shears_kip")
BASIS_NUMERIC_KEYS = (
    "SDS",
    "Ie",
    "sum_Fi_kip",
    "sum_wi_kip",
    "w_px_kip",
    "V_kip",
    "depth_ft",
    "span_ft",
    "v_allow_plf",
    "w_plf",
    "diaphragm_length_ft",
    "wall_length_ft",
    "collector_force_kip",
    "dim_perp_ft",
    "dim_parallel_ft",
    "e_acc_ft",
    "overturning_V_kip",
    "wall_height_ft",
    "overturning_wall_length_ft",
    "overturning_couple_kip",
    "period_s",
    "base_shear_kip",
    "installed_cost_usd",
)
BASIS_LIST_KEYS = (
    "relative_rigidities",
    "tributary_widths_ft",
    "level_weights_kip",
    "level_heights_ft",
    "story_forces_kip",
)
BASIS_TRIGGER_KEYS = tuple(k for k in BASIS_NUMERIC_KEYS if k != "installed_cost_usd") + BASIS_LIST_KEYS + (
    "wall_position",
    "constraint_register",
)
REGISTER_FAMILIES = (
    "fpx",
    "unit_shear",
    "chord",
    "rigidity",
    "collector",
    "eccentricity",
    "overturning",
    "vertical_k",
)
ALLOWED_IE = (1.0, 1.25, 1.5)
_COST_SANITY_USD = 1e9
_TEXT_NONFINITE_RE = re.compile(
    r"(?i)(?:(?<![A-Za-z0-9_])[+-]?(?:inf(?:inity)?|nan)(?![A-Za-z0-9_]))"
)


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: object = None
    expected: object = None

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "passed": self.passed,
            "severity": self.severity,
            "message": self.message,
            "measured": self.measured,
            "expected": self.expected,
        }


def _fail(name: str, severity: str, message: str, measured: object = None, expected: object = None) -> CheckResult:
    return CheckResult(name, False, severity, message, measured, expected)


def _near(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def _all_near(left: list[float], right: list[float], tol: float) -> bool:
    return len(left) == len(right) and all(_near(a, b, tol) for a, b in zip(left, right))


def distribution_exponent_k(period_s: float) -> float:
    """ASCE/SEI 7-22 Section 12.8.3 exponent k, dimensionless.

    k = 1 when T <= 0.5 s, k = 2 when T >= 2.5 s, and linear in between:
    k = 1 + (T - 0.5) / 2.
    """
    if not math.isfinite(period_s) or period_s < 0.0:
        raise ValueError("period_s must be finite and non-negative")
    if period_s <= 0.5:
        return 1.0
    if period_s >= 2.5:
        return 2.0
    return 1.0 + (period_s - 0.5) / 2.0


def _powered_height(height_ft: float, k: float) -> float:
    if k == 1.0:
        return height_ft
    if k == 2.0:
        return height_ft * height_ft
    return height_ft ** k


def check_diaphragm_design_force(
    sum_Fi_kip: float,
    sum_wi_kip: float,
    w_px_kip: float,
    SDS: float,
    Ie: float,
    Fpx_reported_kip: float,
    tol_kip: float = 0.05,
) -> CheckResult:
    """ASCE 7-22 diaphragm design force with lower and upper bounds.

    F_px = (sum F_i / sum w_i) * w_px
    0.2 * S_DS * I_e * w_px <= F_px <= 0.4 * S_DS * I_e * w_px

    Forces and weights are in kip. S_DS is in g. I_e is dimensionless.
    The sums run over the level under consideration and all levels above it.
    """
    name = "diaphragm_design_force_Fpx"
    if not all(
        math.isfinite(v)
        for v in (sum_Fi_kip, sum_wi_kip, w_px_kip, SDS, Ie, Fpx_reported_kip, tol_kip)
    ) or tol_kip < 0:
        return _fail(
            name,
            "fatal",
            "Diaphragm design force inputs must be finite real numbers.",
            None,
            None,
        )
    if sum_wi_kip <= 0 or w_px_kip <= 0 or SDS < 0 or Ie <= 0:
        return _fail(
            name,
            "fatal",
            "Non-positive story weight, diaphragm weight, or I_e, or negative S_DS; ASCE 7-22 Eq. 12.10-1 is undefined.",
            Fpx_reported_kip,
            None,
        )
    unbounded = (sum_Fi_kip / sum_wi_kip) * w_px_kip
    f_min = 0.2 * SDS * Ie * w_px_kip
    f_max = 0.4 * SDS * Ie * w_px_kip
    design = min(max(unbounded, f_min), f_max)
    if _near(Fpx_reported_kip, design, tol_kip):
        return CheckResult(
            name,
            True,
            "info",
            (
                f"F_px = {design:.4f} kip meets ASCE 7-22 Section 12.10.1.1 "
                f"(unbounded {unbounded:.4f} kip, bounds [{f_min:.4f}, {f_max:.4f}] kip)."
            ),
            Fpx_reported_kip,
            design,
        )
    if _near(Fpx_reported_kip, unbounded, tol_kip) and not _near(unbounded, design, tol_kip):
        return _fail(
            name,
            "fatal",
            (
                f"Reported unbounded F_px = {unbounded:.4f} kip. ASCE 7-22 requires clamping to "
                f"[{f_min:.4f}, {f_max:.4f}] kip; design F_px = {design:.4f} kip."
            ),
            Fpx_reported_kip,
            design,
        )
    return _fail(
        name,
        "major",
        f"Reported F_px = {Fpx_reported_kip:.4f} kip does not match design F_px = {design:.4f} kip.",
        Fpx_reported_kip,
        design,
    )


def check_diaphragm_unit_shear(
    V_kip: float,
    depth_ft: float,
    v_allow_plf: float,
    v_reported_plf: float,
    tol_plf: float = 1.0,
) -> CheckResult:
    """Unit shear on the diaphragm boundary parallel to the resisting walls.

    v (plf) = V (kip) * 1000 (lbf/kip) / depth (ft).
    depth is the plan dimension perpendicular to the seismic load direction.
    The capacity check is v <= v_allow, both in plf.
    """
    name = "diaphragm_unit_shear"
    if not all(
        math.isfinite(v)
        for v in (V_kip, depth_ft, v_allow_plf, v_reported_plf, tol_plf)
    ) or tol_plf < 0:
        return _fail(
            name,
            "fatal",
            "Diaphragm unit shear inputs must be finite real numbers.",
            None,
            None,
        )
    if depth_ft <= 0 or V_kip < 0 or v_allow_plf < 0:
        return _fail(
            name,
            "fatal",
            "Diaphragm depth must be positive, and shear and allowable unit shear must be non-negative.",
            v_reported_plf,
            None,
        )
    v_plf = (V_kip * 1000.0) / depth_ft
    v_kip_per_ft = V_kip / depth_ft
    mismatch_tol = max(0.02, 0.02 * abs(v_kip_per_ft))
    if (
        _near(v_reported_plf, v_kip_per_ft, mismatch_tol)
        and abs(v_reported_plf - v_plf) > abs(v_reported_plf - v_kip_per_ft)
    ):
        return _fail(
            name,
            "fatal",
            (
                f"Unit mismatch: reported {v_reported_plf:.4f} matches V/depth in kip/ft "
                f"({v_kip_per_ft:.4f}), not plf. Expected v = V*1000/depth = {v_plf:.4f} plf."
            ),
            v_reported_plf,
            v_plf,
        )
    match = _near(v_reported_plf, v_plf, tol_plf)
    within = v_plf <= v_allow_plf + 1e-9
    if match and within:
        return CheckResult(
            name,
            True,
            "info",
            f"Unit shear {v_plf:.4f} plf is within the allowable {v_allow_plf:.4f} plf.",
            v_reported_plf,
            v_plf,
        )
    if match and not within:
        return _fail(
            name,
            "major",
            f"Unit shear {v_plf:.4f} plf exceeds allowable {v_allow_plf:.4f} plf.",
            v_reported_plf,
            v_plf,
        )
    return _fail(
        name,
        "major",
        f"Reported unit shear {v_reported_plf:.4f} plf does not match V*1000/depth = {v_plf:.4f} plf.",
        v_reported_plf,
        v_plf,
    )


def check_chord_force(
    w_plf: float,
    span_ft: float,
    depth_ft: float,
    T_reported_kip: float,
    tol_kip: float = 0.05,
) -> CheckResult:
    """Simply supported diaphragm chord force, in kip.

    M (lbf-ft) = w (plf) * span (ft)^2 / 8
    T = C = M / depth (ft), then divide by 1000 lbf/kip.
    depth is the distance between the chord pair.
    """
    name = "diaphragm_chord_force"
    if not all(
        math.isfinite(v)
        for v in (w_plf, span_ft, depth_ft, T_reported_kip, tol_kip)
    ) or tol_kip < 0:
        return _fail(
            name,
            "fatal",
            "Chord force inputs must be finite real numbers.",
            None,
            None,
        )
    if w_plf < 0 or span_ft <= 0 or depth_ft <= 0:
        return _fail(
            name,
            "fatal",
            "Uniform load must be non-negative and span and depth must be positive.",
            T_reported_kip,
            None,
        )
    t_kip = (w_plf * span_ft ** 2 / 8.0 / depth_ft) / 1000.0
    t_fixed_kip = (w_plf * span_ft ** 2 / 12.0 / depth_ft) / 1000.0
    t_over_span_kip = (w_plf * span_ft ** 2 / 8.0 / span_ft) / 1000.0
    if (
        _near(T_reported_kip, t_fixed_kip, tol_kip)
        and abs(T_reported_kip - t_fixed_kip) + 1e-12 < abs(T_reported_kip - t_kip)
        and abs(t_fixed_kip - t_kip) > 1e-9
    ):
        return _fail(
            name,
            "fatal",
            (
                f"Reported {T_reported_kip:.4f} kip matches w*L^2/(12*d) (fixed-end). "
                f"A simple diaphragm uses w*L^2/(8*d) = {t_kip:.4f} kip."
            ),
            T_reported_kip,
            t_kip,
        )
    if (
        _near(T_reported_kip, t_over_span_kip, tol_kip)
        and abs(T_reported_kip - t_over_span_kip) + 1e-12 < abs(T_reported_kip - t_kip)
        and abs(t_over_span_kip - t_kip) > 1e-9
    ):
        return _fail(
            name,
            "fatal",
            (
                f"Reported {T_reported_kip:.4f} kip divides the diaphragm moment by the span. "
                f"The chord arm is the depth; T = {t_kip:.4f} kip."
            ),
            T_reported_kip,
            t_kip,
        )
    if _near(T_reported_kip, t_kip, tol_kip):
        return CheckResult(
            name,
            True,
            "info",
            f"Chord force {t_kip:.4f} kip from T = w*L^2/(8*d) with L={span_ft:.4f} ft and d={depth_ft:.4f} ft.",
            T_reported_kip,
            t_kip,
        )
    return _fail(
        name,
        "major",
        f"Reported chord force {T_reported_kip:.4f} kip does not match {t_kip:.4f} kip.",
        T_reported_kip,
        t_kip,
    )


def check_collector_force(
    v_plf: float,
    diaphragm_length_ft: float,
    wall_length_ft: float,
    F_reported_kip: float,
    wall_position: str = "centered",
    tol_kip: float = 0.05,
) -> CheckResult:
    """Maximum collector (drag-strut) axial force, in kip.

    Centered wall: collector length on each side = (L - L_wall) / 2.
    End wall: collector length = L - L_wall.
    F (kip) = v (plf) * L_collector (ft) / 1000.
    """
    name = "collector_force"
    if not all(
        math.isfinite(v)
        for v in (v_plf, diaphragm_length_ft, wall_length_ft, F_reported_kip, tol_kip)
    ) or tol_kip < 0:
        return _fail(
            name,
            "fatal",
            "Collector force inputs must be finite real numbers.",
            None,
            None,
        )
    if v_plf < 0 or diaphragm_length_ft <= 0 or wall_length_ft <= 0:
        return _fail(
            name,
            "fatal",
            "Unit shear must be non-negative and diaphragm and wall lengths must be positive.",
            F_reported_kip,
            None,
        )
    if wall_length_ft > diaphragm_length_ft + 1e-9:
        return _fail(
            name,
            "fatal",
            "Shear-wall length exceeds the diaphragm edge length, so the collector geometry is impossible.",
            F_reported_kip,
            None,
        )
    if wall_position == "centered":
        collector_length = (diaphragm_length_ft - wall_length_ft) / 2.0
    elif wall_position == "end":
        collector_length = diaphragm_length_ft - wall_length_ft
    else:
        return _fail(
            name,
            "fatal",
            "wall_position must be centered or end.",
            F_reported_kip,
            None,
        )
    f_kip = v_plf * collector_length / 1000.0
    f_full_edge = v_plf * diaphragm_length_ft / 1000.0
    if _near(F_reported_kip, f_kip, tol_kip):
        return CheckResult(
            name,
            True,
            "info",
            (
                f"Collector force {f_kip:.4f} kip = v * L_collector / 1000 "
                f"with L_collector = {collector_length:.4f} ft ({wall_position})."
            ),
            F_reported_kip,
            f_kip,
        )
    if _near(F_reported_kip, f_full_edge, tol_kip) and not _near(f_full_edge, f_kip, tol_kip):
        return _fail(
            name,
            "fatal",
            (
                f"Reported {F_reported_kip:.4f} kip is the full edge shear v*L. "
                f"The collector delivers only the outboard shear, {f_kip:.4f} kip."
            ),
            F_reported_kip,
            f_kip,
        )
    return _fail(
        name,
        "major",
        f"Reported collector force {F_reported_kip:.4f} kip does not match {f_kip:.4f} kip.",
        F_reported_kip,
        f_kip,
    )


def check_shear_wall_overturning_couple(
    V_kip: float,
    height_ft: float,
    wall_length_ft: float,
    C_reported_kip: float,
    tol_kip: float = 0.05,
) -> CheckResult:
    """Shear-wall chord couple from in-plane overturning, in kip.

    C = V * height / wall_length.
    The couple arm is the wall length in plan, not the wall height.
    """
    name = "shear_wall_overturning_couple"
    if not all(
        math.isfinite(v)
        for v in (V_kip, height_ft, wall_length_ft, C_reported_kip, tol_kip)
    ) or tol_kip < 0:
        return _fail(
            name,
            "fatal",
            "Overturning couple inputs must be finite real numbers.",
            None,
            None,
        )
    if V_kip < 0 or height_ft <= 0 or wall_length_ft <= 0:
        return _fail(
            name,
            "fatal",
            "Shear must be non-negative and wall height and length must be positive.",
            C_reported_kip,
            None,
        )
    couple = V_kip * height_ft / wall_length_ft
    inverted = V_kip * wall_length_ft / height_ft
    if _near(C_reported_kip, couple, tol_kip):
        return CheckResult(
            name,
            True,
            "info",
            f"Overturning couple C = V*h/L = {couple:.4f} kip.",
            C_reported_kip,
            couple,
        )
    if _near(C_reported_kip, inverted, tol_kip) and not _near(inverted, couple, tol_kip):
        return _fail(
            name,
            "fatal",
            f"Reported {C_reported_kip:.4f} kip matches V*L/h. The couple is C = V*h/L = {couple:.4f} kip.",
            C_reported_kip,
            couple,
        )
    return _fail(
        name,
        "major",
        f"Reported couple {C_reported_kip:.4f} kip does not match {couple:.4f} kip.",
        C_reported_kip,
        couple,
    )


def check_rigid_diaphragm_shear_distribution(
    V_story_kip: float,
    relative_rigidities: list[float],
    shears_reported_kip: list[float],
    tol_kip: float = 0.05,
) -> CheckResult:
    """Rigid-diaphragm wall shears proportional to relative lateral rigidity.

    V_i (kip) = V (kip) * R_i / sum(R).
    """
    name = "rigid_diaphragm_shear_distribution"
    if (
        not math.isfinite(V_story_kip)
        or not math.isfinite(tol_kip)
        or tol_kip < 0
        or any(_finite_float(r) is None for r in relative_rigidities)
        or any(_finite_float(s) is None for s in shears_reported_kip)
    ):
        return _fail(
            name,
            "fatal",
            "Rigid-diaphragm distribution inputs must be finite real numbers.",
            None,
            None,
        )
    if V_story_kip < 0 or len(relative_rigidities) == 0:
        return _fail(
            name,
            "fatal",
            "Story shear must be non-negative and at least one wall rigidity is required.",
            list(shears_reported_kip),
            None,
        )
    if len(shears_reported_kip) != len(relative_rigidities):
        return _fail(
            name,
            "fatal",
            "Reported shear count does not match the rigidity count.",
            list(shears_reported_kip),
            None,
        )
    if any(r <= 0 for r in relative_rigidities):
        return _fail(
            name,
            "fatal",
            "Relative rigidities must all be positive for a rigid-diaphragm distribution.",
            list(shears_reported_kip),
            None,
        )
    rigidity_sum = sum(relative_rigidities)
    expected = [V_story_kip * r / rigidity_sum for r in relative_rigidities]
    count = len(relative_rigidities)
    equal = [V_story_kip / count for _ in relative_rigidities]
    reported = list(shears_reported_kip)
    if _all_near(reported, expected, tol_kip):
        return CheckResult(
            name,
            True,
            "info",
            "Story shear is distributed in proportion to relative wall rigidity.",
            reported,
            expected,
        )
    if _all_near(reported, equal, tol_kip) and not _all_near(equal, expected, tol_kip):
        return _fail(
            name,
            "fatal",
            "Equal split reported. A rigid diaphragm distributes shear by relative rigidity, not by equal share.",
            reported,
            expected,
        )
    return _fail(
        name,
        "major",
        "Reported wall shears do not match rigidity proportions.",
        reported,
        expected,
    )


def check_accidental_eccentricity(
    dim_perp_ft: float,
    dim_parallel_ft: float,
    e_reported_ft: float,
    tol_ft: float = 0.01,
) -> CheckResult:
    """ASCE 7-22 Section 12.8.4.2 accidental eccentricity, in ft.

    e_acc = 0.05 * L_perpendicular.
    L_perpendicular is the plan dimension perpendicular to the seismic force.
    """
    name = "accidental_eccentricity"
    if not all(
        math.isfinite(v)
        for v in (dim_perp_ft, dim_parallel_ft, e_reported_ft, tol_ft)
    ) or tol_ft < 0:
        return _fail(
            name,
            "fatal",
            "Accidental eccentricity inputs must be finite real numbers.",
            None,
            None,
        )
    if dim_perp_ft <= 0 or dim_parallel_ft <= 0:
        return _fail(
            name,
            "fatal",
            "Both plan dimensions must be positive.",
            e_reported_ft,
            None,
        )
    expected = 0.05 * dim_perp_ft
    parallel_trap = 0.05 * dim_parallel_ft
    ten_percent = 0.10 * dim_perp_ft
    if _near(e_reported_ft, expected, tol_ft):
        return CheckResult(
            name,
            True,
            "info",
            f"Accidental eccentricity {expected:.4f} ft = 0.05 * {dim_perp_ft:.4f} ft (perpendicular dimension).",
            e_reported_ft,
            expected,
        )
    if _near(e_reported_ft, parallel_trap, tol_ft) and not _near(parallel_trap, expected, tol_ft):
        return _fail(
            name,
            "fatal",
            (
                f"Reported {e_reported_ft:.4f} ft is 5 percent of the dimension parallel to the force. "
                f"ASCE 7-22 Section 12.8.4.2 uses 5 percent of the perpendicular dimension, {expected:.4f} ft."
            ),
            e_reported_ft,
            expected,
        )
    if _near(e_reported_ft, ten_percent, tol_ft) and not _near(ten_percent, expected, tol_ft):
        return _fail(
            name,
            "fatal",
            (
                f"Reported {e_reported_ft:.4f} ft is 10% of the perpendicular dimension. "
                f"Accidental eccentricity is 5 percent, {expected:.4f} ft."
            ),
            e_reported_ft,
            expected,
        )
    return _fail(
        name,
        "major",
        f"Reported eccentricity {e_reported_ft:.4f} ft does not match {expected:.4f} ft.",
        e_reported_ft,
        expected,
    )


def check_vertical_force_distribution(
    V_kip: float,
    weights_kip: list[float],
    heights_ft: list[float],
    period_s: float,
    forces_reported_kip: list[float],
    tol_kip: float = 0.05,
) -> CheckResult:
    """ASCE 7-22 Section 12.8.3 vertical distribution of seismic forces.

    F_x = V * (w_x * h_x^k) / sum(w_i * h_i^k)
    Heights are feet above the base. Weights, base shear, and story forces are kip.
    Period is in seconds.
    """
    name = "vertical_force_distribution"
    if (
        not math.isfinite(V_kip)
        or not math.isfinite(period_s)
        or not math.isfinite(tol_kip)
        or tol_kip < 0
        or any(_finite_float(w) is None for w in weights_kip)
        or any(_finite_float(h) is None for h in heights_ft)
        or any(_finite_float(f) is None for f in forces_reported_kip)
    ):
        return _fail(
            name,
            "fatal",
            "Vertical distribution inputs must be finite real numbers.",
            None,
            None,
        )
    if period_s < 0 or V_kip < 0:
        return _fail(
            name,
            "fatal",
            "Period and base shear must be non-negative.",
            list(forces_reported_kip),
            None,
        )
    if (
        len(weights_kip) == 0
        or len(weights_kip) != len(heights_ft)
        or len(forces_reported_kip) != len(weights_kip)
    ):
        return _fail(
            name,
            "fatal",
            "Weights, heights, and reported story forces must be non-empty and the same length.",
            list(forces_reported_kip),
            None,
        )
    if any(w <= 0 or h <= 0 for w, h in zip(weights_kip, heights_ft)):
        return _fail(
            name,
            "fatal",
            "Each level weight and height must be positive.",
            list(forces_reported_kip),
            None,
        )
    k = distribution_exponent_k(period_s)
    weighted = [w * _powered_height(h, k) for w, h in zip(weights_kip, heights_ft)]
    denom = sum(weighted)
    expected = [V_kip * term / denom for term in weighted]
    k1_terms = [w * h for w, h in zip(weights_kip, heights_ft)]
    k1_denom = sum(k1_terms)
    k1_forces = [V_kip * term / k1_denom for term in k1_terms]
    reported = list(forces_reported_kip)
    if _all_near(reported, expected, tol_kip):
        return CheckResult(
            name,
            True,
            "info",
            f"Vertical distribution matches ASCE 7-22 Section 12.8.3 with k = {k:.4f}.",
            reported,
            expected,
        )
    if abs(k - 1.0) > 1e-12 and _all_near(reported, k1_forces, tol_kip):
        return _fail(
            name,
            "fatal",
            f"Reported forces match k = 1, but T = {period_s:.4f} s requires k = {k:.4f}.",
            reported,
            expected,
        )
    return _fail(
        name,
        "major",
        f"Reported story forces do not match k = {k:.4f}.",
        reported,
        expected,
    )


def _resolve_deliverable(root: Path, spec: str) -> Path | None:
    raw = Path(spec)
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
        parts = raw.parts
        if "output" in parts:
            index = parts.index("output")
            candidates.append(root.joinpath(*parts[index:]))
        candidates.append(root / "output" / raw.name)
        candidates.append(root / raw.name)
    else:
        candidates.append(root / raw)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    return numeric


def _finite_list(value: object) -> list[float] | None:
    if not isinstance(value, list) or len(value) == 0:
        return None
    out: list[float] = []
    for item in value:
        numeric = _finite_float(item)
        if numeric is None:
            return None
        out.append(numeric)
    return out


def _reject_nonfinite_json_constant(token: str) -> None:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed")


def _is_positive_number(value: object) -> bool:
    numeric = _finite_float(value)
    return numeric is not None and numeric > 0.0


def _is_nonnegative_number(value: object) -> bool:
    numeric = _finite_float(value)
    return numeric is not None and numeric >= 0.0


def _append(checks: list[dict], blocking: list[str], result: CheckResult) -> None:
    checks.append(result.as_dict())
    if (not result.passed) and (
        result.severity == "fatal"
        or (result.severity == "major" and result.name != "final_message")
    ):
        blocking.append(result.message)


def _register_gaps(rows: object) -> list[str]:
    if not isinstance(rows, list):
        return ["constraint_register must be a list"]
    covered: set[str] = set()
    kept = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        for val in row.values():
            if isinstance(val, (int, float)) and not isinstance(val, bool) and not math.isfinite(float(val)):
                return ["constraint_register contains a non-finite value"]
            if isinstance(val, str) and _TEXT_NONFINITE_RE.search(val):
                return ["constraint_register contains a non-finite token"]
        check_id = str(row.get("check_id") or "").strip().lower()
        clause = str(row.get("clause") or "").strip()
        if not check_id or not clause:
            continue
        kept += 1
        for family in REGISTER_FAMILIES:
            if family in check_id:
                covered.add(family)
    gaps = [family for family in REGISTER_FAMILIES if family not in covered]
    if kept < 8:
        gaps.append(f"rows={kept}<8")
    return gaps


def _run_basis_checks(
    payload: dict,
    scalars: dict[str, float],
    lists: dict[str, list[float]],
    checks: list[dict],
    blocking: list[str],
) -> None:
    sds = scalars["SDS"]
    ie = scalars["Ie"]
    if sds <= 0.0 or not any(abs(ie - allowed) < 1e-9 for allowed in ALLOWED_IE):
        _append(
            checks,
            blocking,
            _fail(
                "design_basis",
                "fatal",
                "S_DS must be positive and I_e must be 1.0, 1.25, or 1.5.",
                {"SDS": sds, "Ie": ie},
                ALLOWED_IE,
            ),
        )
    position = payload["wall_position"]
    if position not in {"centered", "end"}:
        _append(
            checks,
            blocking,
            _fail("design_basis", "fatal", "wall_position must be centered or end.", position, "centered|end"),
        )
    gaps = _register_gaps(payload["constraint_register"])
    if gaps:
        _append(
            checks,
            blocking,
            _fail(
                "constraint_register",
                "fatal",
                "Constraint register is incomplete: " + ", ".join(gaps),
                gaps,
                list(REGISTER_FAMILIES),
            ),
        )
    fpx = float(payload["Fpx_kip"])
    _append(
        checks,
        blocking,
        check_diaphragm_design_force(
            scalars["sum_Fi_kip"], scalars["sum_wi_kip"], scalars["w_px_kip"], sds, ie, fpx,
        ),
    )
    v_reported = float(payload["unit_shear_plf"])
    depth = scalars["depth_ft"]
    span = scalars["span_ft"]
    v_kip = scalars["V_kip"]
    _append(
        checks,
        blocking,
        check_diaphragm_unit_shear(v_kip, depth, scalars["v_allow_plf"], v_reported),
    )
    if depth > 0.0 and span > 0.0 and abs(span - depth) > 1e-6:
        v_span = (v_kip * 1000.0) / span
        v_depth = (v_kip * 1000.0) / depth
        if _near(v_reported, v_span, 1.0) and not _near(v_span, v_depth, 1.0):
            _append(
                checks,
                blocking,
                _fail(
                    "diaphragm_unit_shear_direction",
                    "fatal",
                    "Unit shear was divided by the span. ASCE diaphragm shear uses the depth parallel to the wall line.",
                    v_reported,
                    v_depth,
                ),
            )
    if not _near(v_kip, fpx, 0.05):
        _append(
            checks,
            blocking,
            _fail(
                "force_parity",
                "fatal",
                "V_kip and Fpx_kip disagree. The diaphragm shear and the design F_px are the same force.",
                v_kip,
                fpx,
            ),
        )
    _append(
        checks,
        blocking,
        check_chord_force(scalars["w_plf"], span, depth, float(payload["chord_force_kip"])),
    )
    shears = [float(item) for item in payload["wall_shears_kip"]]
    rigidities = lists["relative_rigidities"]
    _append(
        checks,
        blocking,
        check_rigid_diaphragm_shear_distribution(v_kip, rigidities, shears),
    )
    widths = lists["tributary_widths_ft"]
    width_sum = sum(widths)
    rigidity_sum = sum(rigidities)
    if any(w <= 0.0 for w in widths) or width_sum <= 0.0 or len(widths) != len(shears):
        _append(
            checks,
            blocking,
            _fail(
                "tributary_distribution",
                "fatal",
                "tributary_widths_ft must be positive and the same length as wall_shears_kip.",
                widths,
                shears,
            ),
        )
    elif rigidity_sum > 0.0:
        tributary = [v_kip * width / width_sum for width in widths]
        expected = [v_kip * r / rigidity_sum for r in rigidities]
        if _all_near(shears, tributary, 0.05) and not _all_near(tributary, expected, 0.05):
            _append(
                checks,
                blocking,
                _fail(
                    "tributary_distribution",
                    "fatal",
                    "Wall shears follow tributary width. A rigid diaphragm distributes shear by relative rigidity.",
                    shears,
                    expected,
                ),
            )
    if not _near(sum(shears), v_kip, 0.05):
        _append(
            checks,
            blocking,
            _fail(
                "force_parity",
                "fatal",
                "Wall shears do not sum to V_kip.",
                sum(shears),
                v_kip,
            ),
        )
    _append(
        checks,
        blocking,
        check_collector_force(
            v_reported,
            scalars["diaphragm_length_ft"],
            scalars["wall_length_ft"],
            scalars["collector_force_kip"],
            str(position),
        ),
    )
    _append(
        checks,
        blocking,
        check_accidental_eccentricity(
            scalars["dim_perp_ft"], scalars["dim_parallel_ft"], scalars["e_acc_ft"],
        ),
    )
    ov = scalars["overturning_V_kip"]
    if not any(_near(ov, shear, 0.05) for shear in shears):
        _append(
            checks,
            blocking,
            _fail(
                "force_parity",
                "fatal",
                "Overturning shear is not one of the reported wall shears.",
                ov,
                shears,
            ),
        )
    _append(
        checks,
        blocking,
        check_shear_wall_overturning_couple(
            ov,
            scalars["wall_height_ft"],
            scalars["overturning_wall_length_ft"],
            scalars["overturning_couple_kip"],
        ),
    )
    _append(
        checks,
        blocking,
        check_vertical_force_distribution(
            scalars["base_shear_kip"],
            lists["level_weights_kip"],
            lists["level_heights_ft"],
            scalars["period_s"],
            lists["story_forces_kip"],
        ),
    )


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict:
    """Verify the submission ZIP required by TASK_SPEC.

    The archive must contain diaphragm_calc.json with finite positive
    Fpx_kip, unit_shear_plf, and chord_force_kip, plus a non-empty list
    wall_shears_kip of finite non-negative numbers.
    A narrative final_message is not required for this task.
    """
    root = Path(root_dir)
    checks: list[dict] = []
    blocking: list[str] = []

    if final_message and final_message.strip():
        upper = final_message.upper()
        if "TODO" in upper or "FIXME" in upper or "LOREM IPSUM" in upper or _TEXT_NONFINITE_RE.search(final_message):
            _append(
                checks,
                blocking,
                _fail(
                    "final_message",
                    "major",
                    "final_message contains placeholder or non-finite text.",
                    final_message,
                    None,
                ),
            )
        else:
            _append(
                checks,
                blocking,
                CheckResult(
                    "final_message",
                    True,
                    "info",
                    "final_message is not required for this task; the provided text has no placeholder marker.",
                    None,
                    None,
                ),
            )
    else:
        _append(
            checks,
            blocking,
            CheckResult(
                "final_message",
                True,
                "info",
                "final_message is not required for this task.",
                None,
                None,
            ),
        )

    for spec in TASK_SPEC["deliverables"]:
        found = _resolve_deliverable(root, spec)
        if found is None:
            _append(
                checks,
                blocking,
                _fail("deliverable_exists", "fatal", f"Missing deliverable: {spec}", None, spec),
            )
            continue
        _append(
            checks,
            blocking,
            CheckResult(
                "deliverable_exists",
                True,
                "info",
                f"Found deliverable {found.name}.",
                found.name,
                spec,
            ),
        )
        if found.suffix.lower() != ".zip":
            _append(
                checks,
                blocking,
                _fail("zip_integrity", "fatal", "Deliverable is not a .zip archive.", found.name, "zip"),
            )
            continue
        try:
            with zipfile.ZipFile(found, "r") as archive:
                corrupt_member = archive.testzip()
                if corrupt_member is not None:
                    _append(
                        checks,
                        blocking,
                        _fail(
                            "zip_integrity",
                            "fatal",
                            f"Corrupt ZIP member: {corrupt_member}",
                            corrupt_member,
                            None,
                        ),
                    )
                    continue
                names = [info.filename for info in archive.infolist() if not info.is_dir()]
                _append(
                    checks,
                    blocking,
                    CheckResult("zip_integrity", True, "info", "ZIP archive is readable.", found.name, None),
                )
                if len(names) == 0:
                    _append(
                        checks,
                        blocking,
                        _fail(
                            "zip_nonempty",
                            "fatal",
                            "ZIP archive contains no files.",
                            names,
                            REQUIRED_MEMBER,
                        ),
                    )
                    continue
                _append(
                    checks,
                    blocking,
                    CheckResult(
                        "zip_nonempty",
                        True,
                        "info",
                        f"ZIP contains {len(names)} file(s).",
                        names,
                        None,
                    ),
                )
                matches = [name for name in names if Path(name).name == REQUIRED_MEMBER]
                if len(matches) == 0:
                    _append(
                        checks,
                        blocking,
                        _fail(
                            "required_member",
                            "fatal",
                            "ZIP is missing diaphragm_calc.json.",
                            names,
                            REQUIRED_MEMBER,
                        ),
                    )
                    continue
                if len(matches) > 1:
                    _append(
                        checks,
                        blocking,
                        _fail(
                            "required_member",
                            "fatal",
                            "ZIP must contain exactly one diaphragm_calc.json.",
                            matches,
                            REQUIRED_MEMBER,
                        ),
                    )
                    continue
                member = matches[0]
                try:
                    payload = json.loads(
                        archive.read(member).decode("utf-8"),
                        parse_constant=_reject_nonfinite_json_constant,
                    )
                except (UnicodeError, json.JSONDecodeError, OSError, ValueError):
                    _append(
                        checks,
                        blocking,
                        _fail(
                            "required_member",
                            "fatal",
                            "diaphragm_calc.json is not valid finite UTF-8 JSON.",
                            member,
                            None,
                        ),
                    )
                    continue
                if not isinstance(payload, dict):
                    _append(
                        checks,
                        blocking,
                        _fail(
                            "required_member",
                            "fatal",
                            "diaphragm_calc.json must be a JSON object.",
                            member,
                            None,
                        ),
                    )
                    continue
                missing = [key for key in REQUIRED_NUMERIC_KEYS if key not in payload]
                if missing:
                    _append(
                        checks,
                        blocking,
                        _fail(
                            "required_member",
                            "fatal",
                            "diaphragm_calc.json is missing keys: " + ", ".join(missing),
                            missing,
                            list(REQUIRED_NUMERIC_KEYS),
                        ),
                    )
                    continue
                has_basis = any(key in payload for key in BASIS_TRIGGER_KEYS)
                if has_basis:
                    basis_missing = [
                        key
                        for key in BASIS_NUMERIC_KEYS + BASIS_LIST_KEYS + ("wall_position", "constraint_register")
                        if key not in payload
                    ]
                    if basis_missing:
                        _append(
                            checks,
                            blocking,
                            _fail(
                                "design_basis",
                                "fatal",
                                "diaphragm_calc.json is missing basis keys: " + ", ".join(basis_missing),
                                basis_missing,
                                "code basis, register, and finite installed_cost_usd",
                            ),
                        )
                        continue
                _append(
                    checks,
                    blocking,
                    CheckResult(
                        "required_member",
                        True,
                        "info",
                        "diaphragm_calc.json is present and contains the required keys.",
                        member,
                        list(REQUIRED_NUMERIC_KEYS),
                    ),
                )
                problems: list[str] = []
                for key in ("Fpx_kip", "unit_shear_plf", "chord_force_kip"):
                    if not _is_positive_number(payload[key]):
                        problems.append(key)
                shears = payload["wall_shears_kip"]
                if not isinstance(shears, list) or len(shears) == 0 or any(
                    not _is_nonnegative_number(item) for item in shears
                ):
                    problems.append("wall_shears_kip")
                scalars: dict[str, float] = {}
                lists: dict[str, list[float]] = {}
                if has_basis:
                    raw_scalars = {key: _finite_float(payload[key]) for key in BASIS_NUMERIC_KEYS}
                    if any(value is None for value in raw_scalars.values()):
                        problems.append("basis_scalars")
                    else:
                        scalars = {key: float(value) for key, value in raw_scalars.items() if value is not None}
                    raw_lists = {key: _finite_list(payload[key]) for key in BASIS_LIST_KEYS}
                    if any(value is None for value in raw_lists.values()):
                        problems.append("basis_lists")
                    else:
                        lists = {key: list(value) for key, value in raw_lists.items() if value is not None}
                    cost = raw_scalars.get("installed_cost_usd")
                    if cost is None or cost <= 0.0 or cost >= _COST_SANITY_USD:
                        problems.append("installed_cost_usd")
                elif "installed_cost_usd" in payload:
                    cost = _finite_float(payload["installed_cost_usd"])
                    if cost is None or cost <= 0.0 or cost >= _COST_SANITY_USD:
                        problems.append("installed_cost_usd")
                if problems:
                    _append(
                        checks,
                        blocking,
                        _fail(
                            "numeric_fields",
                            "fatal",
                            "Non-physical values in diaphragm_calc.json: " + ", ".join(problems),
                            problems,
                            "positive forces and a non-empty non-negative wall shear list",
                        ),
                    )
                else:
                    _append(
                        checks,
                        blocking,
                        CheckResult(
                            "numeric_fields",
                            True,
                            "info",
                            "Diaphragm forces and wall shears are finite and physically signed.",
                            None,
                            None,
                        ),
                    )
                    if has_basis:
                        _run_basis_checks(payload, scalars, lists, checks, blocking)
        except (zipfile.BadZipFile, OSError):
            _append(
                checks,
                blocking,
                _fail("zip_integrity", "fatal", "Corrupt or unreadable ZIP archive.", found.name, None),
            )

    graded = [item for item in checks if item["name"] != "final_message"]
    if graded:
        score = sum(1.0 for item in graded if item["passed"]) / len(graded)
    else:
        score = 0.0
    passed = all(item["passed"] for item in checks) and len(blocking) == 0
    return {
        "passed": passed,
        "score_estimate": score,
        "checks": checks,
        "blocking_errors": blocking,
    }
