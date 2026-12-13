# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""PE verification for six data-campus pads: spread footings or aggregate piers.

US customary units unless a parameter name states otherwise:
- force: kip
- length: ft, or inches when the name ends in _in
- pressure: ksf (1 ksf = 1000 psf = 47.880 kPa)
- unit weight: kcf (kip per cubic foot)
- settlement: inches
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

TASK_SPEC: dict[str, Any] = {
    "id": "foundation-strategy",
    "title": "Spread footings or aggregate piers for six data-campus building pads",
    "domain": "Civil engineering",
    "grading": "checks-judge",
    "deliverables": [
        "/filesystem/dc_structural__foundation_strategy__blind/output/submission.zip",
        "/filesystem/filesystem/dc_structural__foundation_strategy__blind/output/submission.zip",
    ],
    "governing_standards": [
        "IBC 2021 Sections 1806 and 1809 (allowable bearing and frost protection)",
        "ASCE 7-22 Chapter 2 (service foundation load combinations)",
        "ACI 318-19 Chapter 13 (footing design)",
        "ASCE/G-I static shallow-foundation practice: FS >= 3.0 on ultimate bearing",
        "ASTM D1194 plate-load testing and ASTM D1557 aggregate compaction",
        "FHWA NHI-06-089 / FHWA-SA-98-086 ground improvement for aggregate piers",
    ],
    "fatal_traps": [
        "Sizing pads on ultimate bearing with static FS below 3.0.",
        "Mixing psf and ksf so a 4,000 psf allowable is entered as 4,000 ksf.",
        "Letting the resultant fall outside the kern (e > B/6) and hiding uplift.",
        "Accepting six pads on average settlement while differential settlement exceeds 0.50 in.",
        "Claiming aggregate-pier improvement with area replacement below 0.05 or stiffness ratio near 1.",
        "Setting exterior footing embedment shallower than the frost depth.",
        "Combining a drained friction angle with undrained strength, or using N-gamma at phi = 0.",
        "Comparing column load only against a gross allowable and omitting footing self-weight.",
    ],
}

REQUIRED_MEMBER = "foundation_strategy.json"
REGISTER_MEMBER = "constraint_register.json"
REQUIRED_REGISTER_FAMILIES = (
    "bearing_fs",
    "settlement_total",
    "settlement_differential",
    "pressure_units",
    "frost_embedment",
    "kern",
    "self_weight",
    "strength_model",
)
TOTAL_SETTLEMENT_LIMIT_IN = 1.0
DIFFERENTIAL_LIMIT_IN = 0.50
BEARING_FS_MIN = 3.0
KSF_PER_KPA = 1.0 / 47.880
_NONFINITE_TOKENS = frozenset({"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity", "nan"})
_TEXT_NONFINITE_RE = re.compile(r"(?i)(?:=|:)\s*[+-]?(?:inf(?:inity)?|nan)(?![A-Za-z0-9_])")
_FINAL_MSG_FS_RE = re.compile(r"(?i)\bfs\s*(?:=|:|\bof\b|\bis\b)?\s*([0-9]+(?:\.[0-9]+)?)")


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: Any
    expected: Any

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def meyerhof_bearing_factors(phi_deg: float) -> dict[str, float]:
    """Vesic bearing-capacity factors.

    Nq = exp(pi * tan phi) * tan(45 deg + phi/2)^2
    Nc = (Nq - 1) * cot phi, with Nc = 5.14 at phi = 0
    Ngamma = 2 * (Nq + 1) * tan phi
    phi_deg is in degrees and must lie in [0, 45].
    """
    if not math.isfinite(phi_deg) or phi_deg < 0.0 or phi_deg > 45.0:
        raise ValueError("phi_deg must be finite and in [0, 45]")
    if phi_deg == 0.0:
        return {"Nc": 5.14, "Nq": 1.0, "Ngamma": 0.0}
    phi = math.radians(phi_deg)
    nq = math.exp(math.pi * math.tan(phi)) * (math.tan(math.pi / 4.0 + phi / 2.0) ** 2)
    nc = (nq - 1.0) / math.tan(phi)
    ng = 2.0 * (nq + 1.0) * math.tan(phi)
    return {"Nc": nc, "Nq": nq, "Ngamma": ng}


def skempton_undrained_q_ult_ksf(
    c_ksf: float, B_ft: float, L_ft: float, Df_ft: float, gamma_kcf: float
) -> float:
    """Undrained ultimate bearing pressure in ksf (Skempton shape and depth).

    Nc = 5.14 * (1 + 0.2 * B/L) * (1 + 0.2 * Df/B), with Df/B capped at 2.5.
    q_ult = c * Nc + gamma * Df. Nq = 1 and Ngamma = 0. B is the shorter side, ft.
    """
    if not all(math.isfinite(v) for v in (c_ksf, B_ft, L_ft, Df_ft, gamma_kcf)):
        raise ValueError("undrained bearing inputs must be finite")
    if B_ft <= 0.0 or L_ft <= 0.0:
        raise ValueError("footing plan dimensions must be positive")
    if c_ksf < 0.0 or Df_ft < 0.0 or gamma_kcf < 0.0:
        raise ValueError("c, Df, and gamma must be non-negative")
    breadth = min(B_ft, L_ft)
    length = max(B_ft, L_ft)
    depth_ratio = min(Df_ft / breadth, 2.5)
    nc = 5.14 * (1.0 + 0.2 * (breadth / length)) * (1.0 + 0.2 * depth_ratio)
    return c_ksf * nc + gamma_kcf * Df_ft


def drained_meyerhof_q_ult_ksf(
    c_ksf: float,
    phi_deg: float,
    gamma_kcf: float,
    Df_ft: float,
    B_ft: float,
    L_ft: float,
) -> float:
    """Meyerhof ultimate bearing pressure in ksf. Groundwater is not included.

    q_ult = c*Nc*sc*dc + q*Nq*sq*dq + 0.5*gamma*B*Ngamma*sgamma*dgamma
    q = gamma * Df
    sc = 1 + (B/L)*(Nq/Nc), sq = 1 + (B/L)*tan(phi), sgamma = 1 - 0.4*(B/L)
    For Df/B <= 1: dq = 1 + 2*tan(phi)*(1-sin phi)^2*(Df/B), dgamma = 1
    dc = dq - (1 - dq)/(Nc*tan phi). The depth ratio used in dq is capped at 1.
    phi = 0 delegates to the Skempton undrained expression. B is the shorter side.
    """
    if not all(math.isfinite(v) for v in (c_ksf, phi_deg, gamma_kcf, Df_ft, B_ft, L_ft)):
        raise ValueError("drained bearing inputs must be finite")
    if phi_deg < 0.0:
        raise ValueError("phi_deg must be >= 0")
    if phi_deg == 0.0:
        return skempton_undrained_q_ult_ksf(c_ksf, B_ft, L_ft, Df_ft, gamma_kcf)
    if B_ft <= 0.0 or L_ft <= 0.0 or Df_ft < 0.0 or c_ksf < 0.0 or gamma_kcf < 0.0:
        raise ValueError("invalid drained bearing inputs")
    breadth = min(B_ft, L_ft)
    length = max(B_ft, L_ft)
    fac = meyerhof_bearing_factors(phi_deg)
    nc, nq, ng = fac["Nc"], fac["Nq"], fac["Ngamma"]
    phi = math.radians(phi_deg)
    bl = breadth / length
    sc = 1.0 + bl * (nq / nc)
    sq = 1.0 + bl * math.tan(phi)
    sg = 1.0 - 0.4 * bl
    dfb = min(Df_ft / breadth, 1.0)
    dq = 1.0 + 2.0 * math.tan(phi) * ((1.0 - math.sin(phi)) ** 2) * dfb
    dc = dq - (1.0 - dq) / (nc * math.tan(phi))
    q_over = gamma_kcf * Df_ft
    return (
        c_ksf * nc * sc * dc
        + q_over * nq * sq * dq
        + 0.5 * gamma_kcf * breadth * ng * sg * 1.0
    )


def check_static_bearing_fs(
    q_ult_ksf: float, q_service_ksf: float, fs_min: float = BEARING_FS_MIN
) -> CheckResult:
    """Static factor of safety FS = q_ult / q_service. Require FS >= 3.0."""
    if (
        not (math.isfinite(q_ult_ksf) and math.isfinite(q_service_ksf) and math.isfinite(fs_min))
        or q_service_ksf <= 0.0
        or q_ult_ksf <= 0.0
        or fs_min <= 0.0
    ):
        return CheckResult(
            "static_bearing_fs",
            False,
            "fatal",
            "Ultimate and service pressures and fs_min must be positive finite ksf.",
            q_service_ksf if math.isfinite(q_service_ksf) else None,
            fs_min if math.isfinite(fs_min) else BEARING_FS_MIN,
        )
    fs = q_ult_ksf / q_service_ksf
    if not math.isfinite(fs):
        return CheckResult(
            "static_bearing_fs",
            False,
            "fatal",
            "Static bearing FS is not finite.",
            None,
            fs_min,
        )
    passed = fs + 1e-9 >= fs_min
    return CheckResult(
        "static_bearing_fs",
        passed,
        "info" if passed else "fatal",
        f"Static bearing FS is {fs:.3f} (q_ult={q_ult_ksf:.3f} ksf, q_service={q_service_ksf:.3f} ksf).",
        fs,
        fs_min,
    )


def elastic_settlement_in(
    q_ksf: float, B_ft: float, nu: float, influence_factor: float, E_ksf: float
) -> float:
    """Immediate settlement in inches.

    delta_ft = q * B * (1 - nu^2) * I / E
    delta_in = 12 * delta_ft
    q and E use the same force unit (ksf). B is in feet. nu and I are dimensionless.
    """
    if not all(math.isfinite(v) for v in (q_ksf, B_ft, nu, influence_factor, E_ksf)):
        raise ValueError("elastic settlement inputs must be finite")
    if B_ft <= 0.0 or E_ksf <= 0.0:
        raise ValueError("B and E must be positive")
    if not (0.0 <= nu <= 0.5):
        raise ValueError("Poisson ratio must be in [0, 0.5]")
    if influence_factor <= 0.0:
        raise ValueError("influence factor must be positive")
    if q_ksf < 0.0:
        raise ValueError("bearing pressure must be non-negative")
    delta_ft = q_ksf * B_ft * (1.0 - nu ** 2) * influence_factor / E_ksf
    return 12.0 * delta_ft


def check_elastic_settlement(
    q_ksf: float,
    B_ft: float,
    nu: float,
    influence_factor: float,
    E_ksf: float,
    limit_in: float = TOTAL_SETTLEMENT_LIMIT_IN,
) -> CheckResult:
    """Pass when elastic settlement does not exceed the data-campus total limit."""
    if not math.isfinite(limit_in) or limit_in <= 0.0:
        return CheckResult("elastic_settlement", False, "fatal", "Settlement limit must be finite and positive.", None, TOTAL_SETTLEMENT_LIMIT_IN)
    try:
        delta = elastic_settlement_in(q_ksf, B_ft, nu, influence_factor, E_ksf)
    except ValueError as exc:
        return CheckResult("elastic_settlement", False, "fatal", str(exc), None, limit_in)
    if not math.isfinite(delta):
        return CheckResult("elastic_settlement", False, "fatal", "Elastic settlement is not finite.", None, limit_in)
    passed = delta <= limit_in + 1e-9
    return CheckResult(
        "elastic_settlement",
        passed,
        "info" if passed else "fatal",
        f"Elastic settlement {delta:.4f} in compared with limit {limit_in:.2f} in.",
        delta,
        limit_in,
    )


def aggregate_pier_improved_settlement_in(
    settlement_untreated_in: float, area_replacement: float, stiffness_ratio: float
) -> float:
    """Area-replacement settlement improvement.

    mu = 1 / (1 + ar * (n - 1))
    delta_improved = delta_untreated * mu
    ar = Apier / Afooting, n = Epier / Esoil.
    """
    if not all(math.isfinite(v) for v in (settlement_untreated_in, area_replacement, stiffness_ratio)):
        raise ValueError("aggregate pier inputs must be finite")
    if settlement_untreated_in < 0.0:
        raise ValueError("untreated settlement must be >= 0")
    if not (0.0 < area_replacement < 1.0):
        raise ValueError("area replacement must be between 0 and 1")
    if stiffness_ratio < 1.0:
        raise ValueError("stiffness ratio n must be >= 1")
    mu = 1.0 / (1.0 + area_replacement * (stiffness_ratio - 1.0))
    return settlement_untreated_in * mu


def check_aggregate_pier_design(
    settlement_untreated_in: float,
    area_replacement: float,
    stiffness_ratio: float,
    q_service_ksf: float,
    q_soil_allow_ksf: float,
    q_pier_allow_ksf: float,
    settlement_limit_in: float = TOTAL_SETTLEMENT_LIMIT_IN,
) -> CheckResult:
    """Split average pressure by stiffness and check improved settlement.

    q_soil = q_service / (1 + ar*(n-1)), q_pier = n * q_soil, both in ksf.
    """
    name = "aggregate_pier_design"
    if not all(
        math.isfinite(v)
        for v in (
            settlement_untreated_in,
            area_replacement,
            stiffness_ratio,
            q_service_ksf,
            q_soil_allow_ksf,
            q_pier_allow_ksf,
            settlement_limit_in,
        )
    ):
        return CheckResult(name, False, "fatal", "Aggregate-pier inputs must be finite.", None, TOTAL_SETTLEMENT_LIMIT_IN)
    if q_soil_allow_ksf <= 0.0 or q_pier_allow_ksf <= 0.0 or settlement_limit_in <= 0.0:
        return CheckResult(name, False, "fatal", "Allowable stresses and settlement limit must be positive.", None, TOTAL_SETTLEMENT_LIMIT_IN)
    if not (0.05 <= area_replacement <= 0.35):
        return CheckResult(
            name,
            False,
            "fatal",
            f"Area replacement {area_replacement:.3f} is outside 0.05 to 0.35.",
            area_replacement,
            "0.05..0.35",
        )
    if not (2.0 <= stiffness_ratio <= 40.0):
        return CheckResult(
            name,
            False,
            "fatal",
            f"Stiffness ratio n={stiffness_ratio:.2f} is outside 2 to 40.",
            stiffness_ratio,
            "2..40",
        )
    try:
        delta = aggregate_pier_improved_settlement_in(
            settlement_untreated_in, area_replacement, stiffness_ratio
        )
    except ValueError as exc:
        return CheckResult(name, False, "fatal", str(exc), None, settlement_limit_in)
    denom = 1.0 + area_replacement * (stiffness_ratio - 1.0)
    q_soil = q_service_ksf / denom
    q_pier = stiffness_ratio * q_soil
    if not (math.isfinite(delta) and math.isfinite(q_soil) and math.isfinite(q_pier)):
        return CheckResult(name, False, "fatal", "Aggregate-pier result is not finite.", None, settlement_limit_in)
    stress_ok = (q_soil <= q_soil_allow_ksf + 1e-9) and (q_pier <= q_pier_allow_ksf + 1e-9)
    settle_ok = delta <= settlement_limit_in + 1e-9
    passed = bool(stress_ok and settle_ok and q_service_ksf > 0.0)
    message = (
        f"q_soil={q_soil:.3f} ksf (allow {q_soil_allow_ksf:.3f}), "
        f"q_pier={q_pier:.3f} ksf (allow {q_pier_allow_ksf:.3f}), "
        f"improved settlement={delta:.3f} in (limit {settlement_limit_in:.2f})."
    )
    return CheckResult(name, passed, "info" if passed else "fatal", message, delta, settlement_limit_in)


def check_kern_and_bearing(
    P_kip: float,
    B_ft: float,
    L_ft: float,
    M_about_x_kipft: float,
    M_about_y_kipft: float,
    q_allow_ksf: float,
) -> CheckResult:
    """Rectangular kern check. Uplift is not allowed.

    ex = |My| / P along B, ey = |Mx| / P along L, in feet.
    Inside the kern when ex <= B/6 and ey <= L/6.
    q = P/(B*L) * (1 +/- 6*ex/B +/- 6*ey/L) in ksf.
    """
    name = "kern_bearing"
    if not all(
        math.isfinite(v)
        for v in (P_kip, B_ft, L_ft, M_about_x_kipft, M_about_y_kipft, q_allow_ksf)
    ):
        return CheckResult(name, False, "fatal", "Kern and bearing inputs must be finite.", None, "finite")
    if P_kip <= 0.0 or B_ft <= 0.0 or L_ft <= 0.0 or q_allow_ksf <= 0.0:
        return CheckResult(name, False, "fatal", "P, B, L, and q_allow must be positive.", None, "positive")
    ex = abs(M_about_y_kipft) / P_kip
    ey = abs(M_about_x_kipft) / P_kip
    kern_x = B_ft / 6.0
    kern_y = L_ft / 6.0
    if ex > kern_x + 1e-9 or ey > kern_y + 1e-9:
        ratio = max(ex / kern_x, ey / kern_y)
        return CheckResult(
            name,
            False,
            "fatal",
            f"Resultant outside the kern (ex={ex:.4f} ft, B/6={kern_x:.4f} ft, ey={ey:.4f} ft, L/6={kern_y:.4f} ft).",
            ratio,
            1.0,
        )
    q_avg = P_kip / (B_ft * L_ft)
    q_max = q_avg * (1.0 + 6.0 * ex / B_ft + 6.0 * ey / L_ft)
    q_min = q_avg * (1.0 - 6.0 * ex / B_ft - 6.0 * ey / L_ft)
    if not (math.isfinite(q_max) and math.isfinite(q_min)):
        return CheckResult(name, False, "fatal", "Computed bearing pressure is not finite.", None, q_allow_ksf)
    passed = q_min >= -1e-8 and q_max <= q_allow_ksf + 1e-9
    return CheckResult(
        name,
        passed,
        "info" if passed else "fatal",
        f"q_max={q_max:.4f} ksf, q_min={q_min:.4f} ksf, q_allow={q_allow_ksf:.4f} ksf.",
        q_max,
        q_allow_ksf,
    )


def check_frost_embedment(Df_in: float, frost_depth_in: float, interior_heated: bool) -> CheckResult:
    """Exterior footings must extend to at least the frost depth, in inches."""
    if not (math.isfinite(Df_in) and math.isfinite(frost_depth_in)):
        return CheckResult("frost_embedment", False, "fatal", "Depths must be finite inches.", None, ">=0")
    required = 0.0 if interior_heated else frost_depth_in
    if Df_in < 0.0 or frost_depth_in < 0.0:
        return CheckResult("frost_embedment", False, "fatal", "Depths must be non-negative inches.", Df_in, required)
    passed = Df_in + 1e-9 >= required
    return CheckResult(
        "frost_embedment",
        passed,
        "info" if passed else "fatal",
        f"Footing depth {Df_in:.2f} in vs required {required:.2f} in (interior_heated={interior_heated}).",
        Df_in,
        required,
    )


def check_pressure_unit_label(q_allow: float, stated_unit: str) -> CheckResult:
    """Reject unit mixups using plausible allowable-bearing windows."""
    if not math.isfinite(q_allow):
        return CheckResult("pressure_unit_label", False, "fatal", "Allowable pressure must be finite.", None, stated_unit)
    unit = stated_unit.strip().lower()
    windows = {
        "ksf": (0.5, 40.0),
        "psf": (500.0, 40000.0),
        "kpa": (25.0, 2000.0),
    }
    if unit not in windows:
        return CheckResult(
            "pressure_unit_label", False, "fatal", f"Unrecognized pressure unit '{stated_unit}'.", stated_unit, "ksf|psf|kpa"
        )
    lo, hi = windows[unit]
    passed = lo <= q_allow <= hi
    return CheckResult(
        "pressure_unit_label",
        passed,
        "info" if passed else "fatal",
        f"Allowable {q_allow} {unit} vs plausible window [{lo}, {hi}].",
        q_allow,
        f"{lo}..{hi} {unit}",
    )


def check_six_pad_settlements(
    settlements_in: Sequence[float],
    total_limit_in: float = TOTAL_SETTLEMENT_LIMIT_IN,
    diff_limit_in: float = DIFFERENTIAL_LIMIT_IN,
) -> CheckResult:
    """Require six pads, each <= 1.0 in, and max-min <= 0.50 in."""
    name = "six_pad_settlement"
    if not (math.isfinite(total_limit_in) and math.isfinite(diff_limit_in)) or total_limit_in <= 0.0 or diff_limit_in < 0.0:
        return CheckResult(name, False, "fatal", "Settlement limits must be finite.", None, DIFFERENTIAL_LIMIT_IN)
    try:
        vals = [float(v) for v in settlements_in]
    except (TypeError, ValueError):
        return CheckResult(name, False, "fatal", "Pad settlements must be numeric.", None, total_limit_in)
    if len(vals) != 6:
        return CheckResult(name, False, "fatal", f"Expected 6 pad settlements, found {len(vals)}.", len(vals), 6)
    if not all(math.isfinite(v) for v in vals):
        return CheckResult(name, False, "fatal", "Pad settlements must be finite.", None, total_limit_in)
    if any(v < 0.0 for v in vals):
        return CheckResult(name, False, "fatal", "Settlement cannot be negative.", min(vals), total_limit_in)
    peak = max(vals)
    diff = peak - min(vals)
    passed = peak <= total_limit_in + 1e-9 and diff <= diff_limit_in + 1e-9
    return CheckResult(
        name,
        passed,
        "info" if passed else "fatal",
        f"Peak settlement {peak:.4f} in, differential {diff:.4f} in.",
        diff,
        diff_limit_in,
    )


def check_gross_pressure_includes_self_weight(
    P_service_kip: float, footing_weight_kip: float, q_allow_is_net: bool
) -> CheckResult:
    """Gross allowable bearing must include footing self-weight. Net allowable does not."""
    name = "gross_vs_net_bearing"
    if not (math.isfinite(P_service_kip) and math.isfinite(footing_weight_kip)):
        return CheckResult(name, False, "fatal", "Loads must be finite.", None, ">=0 kip")
    if P_service_kip <= 0.0 or footing_weight_kip < 0.0:
        return CheckResult(
            name, False, "fatal", "Service load must be positive and footing weight non-negative.", footing_weight_kip, ">=0 kip"
        )
    ratio = footing_weight_kip / P_service_kip
    if q_allow_is_net:
        return CheckResult(
            name,
            True,
            "info",
            "Net allowable bearing compares the column load directly.",
            ratio,
            "net allowable",
        )
    if footing_weight_kip <= 0.0:
        return CheckResult(
            name,
            False,
            "fatal",
            "Gross allowable bearing requires footing self-weight in the soil pressure.",
            0.0,
            ">0 kip",
        )
    return CheckResult(
        name,
        True,
        "info",
        f"Gross pressure includes {footing_weight_kip:.2f} kip of footing weight ({ratio:.1%} of the column load).",
        ratio,
        ">0",
    )


def _rel_candidates() -> list[str]:
    return [
        "dc_structural__foundation_strategy__blind/output/submission.zip",
        "filesystem/dc_structural__foundation_strategy__blind/output/submission.zip",
        "filesystem/filesystem/dc_structural__foundation_strategy__blind/output/submission.zip",
        "output/submission.zip",
        "submission.zip",
    ]


def locate_submission_zip(root_dir: str | Path) -> Path | None:
    root = Path(root_dir)
    for rel in _rel_candidates():
        cand = root / rel
        if cand.is_file():
            return cand
    for rel in TASK_SPEC["deliverables"]:
        absolute = Path(rel)
        if absolute.is_file():
            return absolute
        stripped = root / rel.lstrip("/")
        if stripped.is_file():
            return stripped
    return None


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


def _to_ksf(value: float, unit: str, *, check_allow_window: bool = False) -> float:
    """Convert a labeled pressure into ksf, optionally enforcing the allowable-bearing window."""
    if not math.isfinite(value):
        raise ValueError("pressure must be finite")
    if check_allow_window:
        label = check_pressure_unit_label(value, unit)
        if not label.passed:
            raise ValueError(label.message)
    key = unit.strip().lower()
    if key == "ksf":
        converted = value
    elif key == "psf":
        converted = value / 1000.0
    elif key == "kpa":
        converted = value * KSF_PER_KPA
    else:
        raise ValueError(f"unrecognized pressure unit '{unit}'")
    if not math.isfinite(converted):
        raise ValueError("converted pressure must be finite")
    if check_allow_window:
        window = check_pressure_unit_label(converted, "ksf")
        if not window.passed:
            raise ValueError(window.message)
    return converted


def _close(reported: float, expected: float, rel: float = 0.02, abs_tol: float = 0.02) -> bool:
    scale = max(abs(expected), abs(reported), 1e-9)
    return abs(reported - expected) <= max(abs_tol, rel * scale)


def _member(names: list[str], required: str) -> str | None:
    return next((name for name in names if name == required or name.endswith("/" + required)), None)


def _canonical_zips(root: Path) -> list[Path]:
    found: list[Path] = []
    seen_resolved: set[Path] = set()
    for rel in _rel_candidates()[:3]:
        cand = root / rel
        if cand.is_file():
            resolved = cand.resolve()
            if resolved not in seen_resolved:
                seen_resolved.add(resolved)
                found.append(cand)
    return found


def _check_pad_records(pads: Any) -> tuple[list[CheckResult], list[float], list[float]]:
    results: list[CheckResult] = []
    if not isinstance(pads, list):
        results.append(CheckResult("pad_records", False, "fatal", "pads must be a list of 6 objects.", None, 6))
        return results, [], []
    if len(pads) != 6:
        results.append(CheckResult("pad_count", False, "fatal", f"Expected 6 building pads, found {len(pads)}.", len(pads), 6))
        return results, [], []
    ids: list[str] = []
    settlements: list[float] = []
    fs_values: list[float] = []
    systems_ok = True
    pressure_ok = True
    size_ok = True
    pier_ok = True
    for i, pad in enumerate(pads):
        if not isinstance(pad, dict):
            results.append(CheckResult("pad_records", False, "fatal", f"Pad index {i} is not an object.", i, "object"))
            return results, settlements, fs_values
        for key in ("id", "system", "B_ft", "L_ft", "q_service_ksf", "q_allow_ksf", "settlement_in"):
            if key not in pad:
                results.append(CheckResult("pad_schema", False, "fatal", f"Pad {i} missing {key}.", key, "present"))
                return results, settlements, fs_values
        pid = str(pad["id"])
        ids.append(pid)
        system = pad["system"]
        if system not in ("spread_footing", "aggregate_pier"):
            systems_ok = False
        unit = str(pad.get("pressure_unit") or "ksf")
        try:
            breadth = _finite(pad["B_ft"], f"{pid}.B_ft")
            length = _finite(pad["L_ft"], f"{pid}.L_ft")
            q_service_raw = _finite(pad["q_service_ksf"], f"{pid}.q_service_ksf")
            q_allow_raw = _finite(pad["q_allow_ksf"], f"{pid}.q_allow_ksf")
            settlement = _finite(pad["settlement_in"], f"{pid}.settlement_in")
            q_service = _to_ksf(q_service_raw, unit, check_allow_window=False)
            q_allow = _to_ksf(q_allow_raw, unit, check_allow_window=True)
        except ValueError as exc:
            msg = str(exc)
            if "window" in msg.lower() or "pressure unit" in msg.lower():
                pressure_ok = False
                results.append(CheckResult("pressure_unit_label", False, "fatal", f"Pad {pid}: {msg}", pad.get("q_allow_ksf"), unit))
                settlements.append(0.0)
                continue
            results.append(CheckResult("pad_schema", False, "fatal", msg, None, "finite"))
            return results, settlements, fs_values
        if not (2.0 <= breadth <= 80.0 and 2.0 <= length <= 80.0):
            size_ok = False
        if q_allow <= 0.0 or q_service <= 0.0 or q_service > q_allow + 1e-9:
            pressure_ok = False

        # Optional strength-model consistency (undrained phi=0/Ngamma=0 vs drained Meyerhof)
        strength_keys = ("strength_model", "phi_deg", "Ngamma", "c_u_ksf")
        if any(k in pad for k in strength_keys):
            model = pad.get("strength_model")
            if model not in ("undrained", "drained"):
                results.append(CheckResult("strength_model", False, "fatal", f"Pad {pid} strength_model must be undrained or drained.", model, "undrained|drained"))
                return results, settlements, fs_values
            try:
                phi = _finite(pad["phi_deg"], f"{pid}.phi_deg") if "phi_deg" in pad else 0.0
                ng = _finite(pad.get("Ngamma", 0.0), f"{pid}.Ngamma")
                cu = _finite(pad.get("c_u_ksf", 0.0), f"{pid}.c_u_ksf") if pad.get("c_u_ksf") is not None else 0.0
            except ValueError as exc:
                results.append(CheckResult("strength_model", False, "fatal", str(exc), None, "finite"))
                return results, settlements, fs_values
            if model == "undrained" and (abs(phi) > 1e-9 or abs(ng) > 1e-9):
                results.append(CheckResult("strength_model", False, "fatal", f"Pad {pid}: undrained phi=0 must use Ngamma=0.", ng, 0.0))
                return results, settlements, fs_values
            if model == "drained":
                if "phi_deg" not in pad or phi <= 0.0:
                    results.append(CheckResult("strength_model", False, "fatal", f"Pad {pid}: drained model requires phi_deg > 0.", phi, ">0"))
                    return results, settlements, fs_values
                if cu > 0.0:
                    results.append(CheckResult("strength_model", False, "fatal", f"Pad {pid}: drained phi combined with undrained c_u_ksf.", cu, 0.0))
                    return results, settlements, fs_values
                if "Ngamma" in pad:
                    try:
                        expect_ng = meyerhof_bearing_factors(phi)["Ngamma"]
                    except ValueError as exc:
                        results.append(CheckResult("strength_model", False, "fatal", str(exc), phi, "[0, 45]"))
                        return results, settlements, fs_values
                    if not _close(ng, expect_ng, rel=0.02, abs_tol=0.05):
                        results.append(CheckResult("strength_model", False, "fatal", f"Pad {pid}: reported Ngamma does not match Meyerhof.", ng, expect_ng))
                        return results, settlements, fs_values

        # Optional kern + self-weight block
        kern_keys = ("P_service_kip", "footing_weight_kip", "q_allow_is_net", "M_about_x_kipft", "M_about_y_kipft")
        p_used: float | None = None
        q_demand_ksf = q_service
        if any(k in pad for k in kern_keys):
            for k in kern_keys:
                if k not in pad:
                    results.append(CheckResult("pad_schema", False, "fatal", f"Pad {pid} missing {k}.", k, "present"))
                    return results, settlements, fs_values
            if not isinstance(pad["q_allow_is_net"], bool):
                results.append(CheckResult("pad_schema", False, "fatal", f"Pad {pid}.q_allow_is_net must be a JSON boolean.", pad["q_allow_is_net"], "bool"))
                return results, settlements, fs_values
            try:
                p_kip = _finite(pad["P_service_kip"], f"{pid}.P_service_kip")
                weight = _finite(pad["footing_weight_kip"], f"{pid}.footing_weight_kip")
                mx = _finite(pad["M_about_x_kipft"], f"{pid}.M_about_x_kipft")
                my = _finite(pad["M_about_y_kipft"], f"{pid}.M_about_y_kipft")
            except ValueError as exc:
                results.append(CheckResult("pad_schema", False, "fatal", str(exc), None, "finite"))
                return results, settlements, fs_values
            p_used = p_kip if pad["q_allow_is_net"] else p_kip + weight
            kern = check_kern_and_bearing(p_used, breadth, length, mx, my, q_allow)
            results.append(kern)
            if not kern.passed or not isinstance(kern.measured, float):
                pressure_ok = False
            else:
                q_demand_ksf = float(kern.measured)
                if not _close(q_service, q_demand_ksf, rel=0.02, abs_tol=0.05):
                    results.append(CheckResult("pad_bearing_pressure", False, "fatal", f"Pad {pid} q_service_ksf must match computed q_max.", q_service, q_demand_ksf))
                    pressure_ok = False
            results.append(check_gross_pressure_includes_self_weight(p_kip, weight, pad["q_allow_is_net"]))

        # Optional static bearing FS / q_ult verification
        if "q_ult_ksf" in pad:
            try:
                q_ult = _to_ksf(_finite(pad["q_ult_ksf"], f"{pid}.q_ult_ksf"), unit, check_allow_window=False)
            except ValueError as exc:
                results.append(CheckResult("static_bearing_fs", False, "fatal", str(exc), None, BEARING_FS_MIN))
                return results, settlements, fs_values
            fs_res = check_static_bearing_fs(q_ult, q_demand_ksf)
            results.append(fs_res)
            if fs_res.passed and isinstance(fs_res.measured, float):
                fs_values.append(float(fs_res.measured))
        if "bearing_fs" in pad or "fs" in pad:
            raw_fs = pad.get("bearing_fs") if "bearing_fs" in pad else pad.get("fs")
            try:
                rep_fs = _finite(raw_fs, f"{pid}.bearing_fs")
            except ValueError as exc:
                results.append(CheckResult("static_bearing_fs", False, "fatal", str(exc), None, BEARING_FS_MIN))
                return results, settlements, fs_values
            if rep_fs + 1e-9 < BEARING_FS_MIN:
                results.append(CheckResult("static_bearing_fs", False, "fatal", f"Pad {pid} bearing FS={rep_fs:.3f} < {BEARING_FS_MIN:.1f}.", rep_fs, BEARING_FS_MIN))
            elif "q_ult_ksf" not in pad:
                fs_values.append(rep_fs)

        # Optional frost embedment verification
        frost_keys = ("Df_in", "frost_depth_in", "interior_heated")
        if any(k in pad for k in frost_keys):
            for k in frost_keys:
                if k not in pad:
                    results.append(CheckResult("pad_schema", False, "fatal", f"Pad {pid} missing {k}.", k, "present"))
                    return results, settlements, fs_values
            if not isinstance(pad["interior_heated"], bool):
                results.append(CheckResult("pad_schema", False, "fatal", f"Pad {pid}.interior_heated must be a JSON boolean.", pad["interior_heated"], "bool"))
                return results, settlements, fs_values
            try:
                df_in = _finite(pad["Df_in"], f"{pid}.Df_in")
                frost_in = _finite(pad["frost_depth_in"], f"{pid}.frost_depth_in")
            except ValueError as exc:
                results.append(CheckResult("frost_embedment", False, "fatal", str(exc), None, ">=0"))
                return results, settlements, fs_values
            results.append(check_frost_embedment(df_in, frost_in, pad["interior_heated"]))

        # Optional elastic settlement recomputation
        elastic_keys = ("nu", "influence_factor", "E_ksf")
        elastic_val: float | None = None
        if any(k in pad for k in elastic_keys):
            for k in elastic_keys:
                if k not in pad:
                    results.append(CheckResult("pad_schema", False, "fatal", f"Pad {pid} missing {k}.", k, "present"))
                    return results, settlements, fs_values
            try:
                nu_v = _finite(pad["nu"], f"{pid}.nu")
                inf_v = _finite(pad["influence_factor"], f"{pid}.influence_factor")
                e_v = _finite(pad["E_ksf"], f"{pid}.E_ksf")
                q_avg = (p_used / (breadth * length)) if p_used is not None else q_service
                elastic_val = elastic_settlement_in(q_avg, breadth, nu_v, inf_v, e_v)
            except ValueError as exc:
                results.append(CheckResult("elastic_settlement", False, "fatal", str(exc), None, TOTAL_SETTLEMENT_LIMIT_IN))
                return results, settlements, fs_values

        predicted_settlement = elastic_val if elastic_val is not None else settlement
        if system == "aggregate_pier":
            ar = pad.get("area_replacement")
            stiffness = pad.get("stiffness_ratio")
            if ar is None or stiffness is None:
                pier_ok = False
            else:
                try:
                    ar_f = _finite(ar, f"{pid}.area_replacement")
                    n_f = _finite(stiffness, f"{pid}.stiffness_ratio")
                except ValueError:
                    pier_ok = False
                else:
                    if not (0.05 <= ar_f <= 0.35 and 2.0 <= n_f <= 40.0):
                        pier_ok = False
                    pier_detail_keys = ("settlement_untreated_in", "q_soil_allow_ksf", "q_pier_allow_ksf")
                    if any(k in pad for k in pier_detail_keys):
                        if any(k not in pad for k in pier_detail_keys):
                            pier_ok = False
                        else:
                            try:
                                untreated = _finite(pad["settlement_untreated_in"], f"{pid}.settlement_untreated_in")
                                q_soil_allow = _to_ksf(_finite(pad["q_soil_allow_ksf"], f"{pid}.q_soil_allow_ksf"), unit, check_allow_window=False)
                                q_pier_allow = _to_ksf(_finite(pad["q_pier_allow_ksf"], f"{pid}.q_pier_allow_ksf"), unit, check_allow_window=False)
                            except ValueError as exc:
                                results.append(CheckResult("aggregate_pier_parameters", False, "fatal", str(exc), None, "finite"))
                                return results, settlements, fs_values
                            q_avg = (p_used / (breadth * length)) if p_used is not None else q_service
                            pier_res = check_aggregate_pier_design(untreated, ar_f, n_f, q_avg, q_soil_allow, q_pier_allow)
                            results.append(pier_res)
                            if not pier_res.passed:
                                pier_ok = False
                            else:
                                predicted_settlement = aggregate_pier_improved_settlement_in(untreated, ar_f, n_f)
                                if elastic_val is not None and not _close(elastic_val, untreated, rel=0.02, abs_tol=0.02):
                                    results.append(CheckResult("elastic_settlement", False, "fatal", f"Pad {pid}: untreated settlement must match elastic settlement.", untreated, elastic_val))
                                    pier_ok = False

        if elastic_val is not None and not _close(settlement, predicted_settlement, rel=0.02, abs_tol=0.02):
            results.append(CheckResult("elastic_settlement", False, "fatal", f"Pad {pid}: reported settlement does not match code-basis formula.", settlement, predicted_settlement))
            pressure_ok = False

        settlements.append(predicted_settlement)
    unique_ok = len(set(ids)) == 6
    results.append(
        CheckResult("pad_ids_unique", unique_ok, "info" if unique_ok else "fatal", f"Pad ids: {ids}", len(set(ids)), 6)
    )
    results.append(
        CheckResult(
            "pad_systems",
            systems_ok,
            "info" if systems_ok else "fatal",
            "Each pad system is spread_footing or aggregate_pier.",
            systems_ok,
            True,
        )
    )
    results.append(
        CheckResult(
            "pad_plan_size", size_ok, "info" if size_ok else "fatal", "Plan dimensions within 2 to 80 ft.", size_ok, True
        )
    )
    results.append(
        CheckResult(
            "pad_bearing_pressure",
            pressure_ok,
            "info" if pressure_ok else "fatal",
            "Service pressure is within a plausible allowable ksf value.",
            pressure_ok,
            True,
        )
    )
    results.append(
        CheckResult(
            "aggregate_pier_parameters",
            pier_ok,
            "info" if pier_ok else "fatal",
            "Aggregate-pier pads include area_replacement 0.05-0.35 and stiffness_ratio 2-40.",
            pier_ok,
            True,
        )
    )
    results.append(check_six_pad_settlements(settlements))
    return results, settlements, fs_values


def _check_register(
    payload: bytes,
    q_max_fs: float | None,
    peak_in: float,
    diff_in: float,
) -> list[CheckResult]:
    try:
        rows = json.loads(payload.decode("utf-8"), parse_constant=_reject_nonfinite_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, _NonFiniteJsonError) as exc:
        return [CheckResult("constraint_register", False, "fatal", f"Register is not valid finite JSON: {exc}", None, REGISTER_MEMBER)]
    nonfinite_hits = _scan_json_nonfinite(rows, REGISTER_MEMBER)
    if nonfinite_hits:
        return [CheckResult("constraint_register", False, "fatal", "; ".join(nonfinite_hits), None, "finite")]
    items = rows.get("rows") if isinstance(rows, dict) else rows
    if not isinstance(items, list):
        return [CheckResult("constraint_register", False, "fatal", "Register rows must be a list.", None, 8)]
    families: dict[str, float] = {}
    for row in items:
        if not isinstance(row, dict) or "family" not in row or "value" not in row:
            return [CheckResult("constraint_register", False, "fatal", "Each register row needs family and value.", None, "family,value")]
        try:
            families[str(row["family"])] = _finite(row["value"], str(row["family"]))
        except ValueError as exc:
            return [CheckResult("constraint_register", False, "fatal", str(exc), None, "finite")]
    missing = [name for name in REQUIRED_REGISTER_FAMILIES if name not in families]
    if missing or len(items) < 8:
        return [CheckResult("constraint_register", False, "fatal", f"Register missing {missing or 'rows'}.", len(items), 8)]
    results = [CheckResult("constraint_register", True, "info", "Eight finite register families present.", len(items), 8)]
    if families["bearing_fs"] + 1e-9 < BEARING_FS_MIN:
        results.append(CheckResult("constraint_register", False, "fatal", "Register bearing_fs is below 3.0.", families["bearing_fs"], BEARING_FS_MIN))
    elif q_max_fs is not None and not _close(families["bearing_fs"], q_max_fs, rel=0.02, abs_tol=0.05):
        results.append(CheckResult("constraint_register", False, "fatal", "Register bearing_fs disagrees with computed FS.", families["bearing_fs"], q_max_fs))
    if not _close(families["settlement_total"], peak_in, rel=0.02, abs_tol=0.02):
        results.append(CheckResult("constraint_register", False, "fatal", "Register settlement_total disagrees with recomputed peak.", families["settlement_total"], peak_in))
    if not _close(families["settlement_differential"], diff_in, rel=0.02, abs_tol=0.02):
        results.append(CheckResult("constraint_register", False, "fatal", "Register differential disagrees with recomputed pads.", families["settlement_differential"], diff_in))
    return results


def _finalize(checks: list[dict[str, Any]], blocking: list[str]) -> dict[str, Any]:
    if not checks:
        return {"passed": False, "score_estimate": 0.0, "checks": checks, "blocking_errors": blocking}
    passed_n = sum(1 for item in checks if item["passed"])
    score = 100.0 * passed_n / float(len(checks))
    ok = all(item["passed"] for item in checks) and not blocking
    return {"passed": ok, "score_estimate": score, "checks": checks, "blocking_errors": blocking}


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict:
    """Verify submission zip structure and the six-pad numerical acceptance checks."""
    checks: list[dict[str, Any]] = []
    blocking: list[str] = []

    def add(result: CheckResult) -> None:
        checks.append(result.as_dict())
        if not result.passed and result.severity == "fatal":
            blocking.append(f"{result.name}: {result.message}")

    zpath = locate_submission_zip(root_dir)
    if zpath is None:
        add(
            CheckResult(
                "submission_zip_present",
                False,
                "fatal",
                "submission.zip not found under the task deliverable paths.",
                None,
                _rel_candidates()[0],
            )
        )
        return {"passed": False, "score_estimate": 0.0, "checks": checks, "blocking_errors": blocking}

    add(CheckResult("submission_zip_present", True, "info", f"Found {zpath.name}.", zpath.name, "submission.zip"))
    canonical = _canonical_zips(Path(root_dir))
    if len(canonical) >= 2:
        digests: list[tuple[str | None, str | None]] = []
        for path in canonical:
            try:
                with zipfile.ZipFile(path, "r") as archive:
                    c_names = archive.namelist()
                    m_name = _member(c_names, REQUIRED_MEMBER)
                    r_name = _member(c_names, REGISTER_MEMBER)
                    m_dig = None if m_name is None else hashlib.sha256(archive.read(m_name)).hexdigest()
                    r_dig = None if r_name is None else hashlib.sha256(archive.read(r_name)).hexdigest()
                    digests.append((m_dig, r_dig))
            except zipfile.BadZipFile:
                add(CheckResult("submission_zip_integrity", False, "fatal", f"Archive {path} is not a valid zip file.", None, "valid zip"))
                return _finalize(checks, blocking)
        if len(set(digests)) != 1:
            add(CheckResult("dual_path_parity", False, "fatal", "Canonical submission zips disagree.", digests, "equal"))
            return _finalize(checks, blocking)

    names: list[str] = []
    payload: bytes | None = None
    register_payload: bytes | None = None
    try:
        with zipfile.ZipFile(zpath, "r") as archive:
            bad = archive.testzip()
            names = archive.namelist()
            member = _member(names, REQUIRED_MEMBER)
            if member is not None:
                payload = archive.read(member)
            reg_member = _member(names, REGISTER_MEMBER)
            if reg_member is not None:
                register_payload = archive.read(reg_member)
    except zipfile.BadZipFile:
        add(CheckResult("submission_zip_integrity", False, "fatal", "Archive is not a valid zip file.", None, "valid zip"))
        return {"passed": False, "score_estimate": 0.0, "checks": checks, "blocking_errors": blocking}

    if bad is not None:
        add(CheckResult("submission_zip_integrity", False, "fatal", f"Corrupt member {bad}.", bad, "crc ok"))
        return {"passed": False, "score_estimate": 0.0, "checks": checks, "blocking_errors": blocking}
    add(CheckResult("submission_zip_integrity", True, "info", "Zip CRC check passed.", "ok", "ok"))

    if not names:
        add(CheckResult("submission_zip_nonempty", False, "fatal", "Archive contains no files.", 0, ">=1"))
        return _finalize(checks, blocking)
    add(CheckResult("submission_zip_nonempty", True, "info", f"{len(names)} member(s).", len(names), ">=1"))

    if payload is None:
        add(CheckResult("required_member", False, "fatal", f"Missing {REQUIRED_MEMBER}.", names, REQUIRED_MEMBER))
        return _finalize(checks, blocking)
    add(CheckResult("required_member", True, "info", f"{REQUIRED_MEMBER} present.", REQUIRED_MEMBER, REQUIRED_MEMBER))

    try:
        data = json.loads(payload.decode("utf-8"), parse_constant=_reject_nonfinite_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, _NonFiniteJsonError) as exc:
        add(CheckResult("strategy_json", False, "fatal", f"foundation_strategy.json is not finite UTF-8 JSON: {exc}", None, "json"))
        return _finalize(checks, blocking)
    nonfinite_hits = _scan_json_nonfinite(data, REQUIRED_MEMBER)
    if nonfinite_hits:
        add(CheckResult("strategy_json", False, "fatal", "; ".join(nonfinite_hits), None, "finite"))
        return _finalize(checks, blocking)
    if not isinstance(data, dict) or "pads" not in data:
        add(CheckResult("strategy_json", False, "fatal", "JSON must be an object with a pads array.", None, "pads"))
        return _finalize(checks, blocking)
    add(CheckResult("strategy_json", True, "info", "Parsed foundation strategy JSON.", "ok", "ok"))

    for cost_key in ("capex_usd", "installed_cost", "cost_usd"):
        if cost_key in data and data[cost_key] is not None:
            try:
                cost_v = _finite(data[cost_key], cost_key)
                if cost_v < 0.0:
                    raise ValueError(f"{cost_key} must be >= 0")
            except ValueError as exc:
                add(CheckResult("capex_usd", False, "fatal", str(exc), data[cost_key], "finite >= 0"))
                return _finalize(checks, blocking)

    pad_results, recomputed_settlements, fs_values = _check_pad_records(data["pads"])
    for result in pad_results:
        add(result)

    if register_payload is not None:
        settle_res = next((r for r in pad_results if r.name == "six_pad_settlement"), None)
        if settle_res is None or len(recomputed_settlements) != 6 or not isinstance(settle_res.measured, float):
            add(CheckResult("constraint_register", False, "fatal", "Register parity requires 6 valid pad settlements.", None, "parity"))
        else:
            q_max_fs = min(fs_values) if fs_values else None
            for result in _check_register(register_payload, q_max_fs, max(recomputed_settlements), float(settle_res.measured)):
                add(result)

    message = final_message or ""
    if message:
        lowered = message.lower()
        fs_match = _FINAL_MSG_FS_RE.search(message)
        low_fs_claim = bool(fs_match and float(fs_match.group(1)) + 1e-9 < BEARING_FS_MIN)
        contradiction = (
            ("zero settlement" in lowered)
            or ("fs=1" in lowered)
            or ("fs = 1" in lowered)
            or ("ignore frost" in lowered)
            or low_fs_claim
            or bool(_TEXT_NONFINITE_RE.search(message))
        )
        if contradiction:
            add(
                CheckResult(
                    "final_message_consistency",
                    False,
                    "fatal",
                    "Final message contradicts foundation acceptance criteria or reports non-finite values.",
                    message,
                    "no contradiction",
                )
            )
        else:
            add(
                CheckResult(
                    "final_message_consistency", True, "info", "Final message has no detected contradiction.", "ok", "ok"
                )
            )
    return _finalize(checks, blocking)
