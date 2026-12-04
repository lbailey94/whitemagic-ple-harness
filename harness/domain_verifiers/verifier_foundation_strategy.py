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

import json
import math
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
TOTAL_SETTLEMENT_LIMIT_IN = 1.0
DIFFERENTIAL_LIMIT_IN = 0.50
BEARING_FS_MIN = 3.0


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
    if phi_deg < 0.0 or phi_deg > 45.0:
        raise ValueError("phi_deg must be in [0, 45]")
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
    if phi_deg <= 0.0:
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
    if q_service_ksf <= 0.0 or q_ult_ksf <= 0.0:
        return CheckResult(
            "static_bearing_fs",
            False,
            "fatal",
            "Ultimate and service pressures must be positive ksf.",
            q_service_ksf,
            fs_min,
        )
    fs = q_ult_ksf / q_service_ksf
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
    if B_ft <= 0.0 or E_ksf <= 0.0:
        raise ValueError("B and E must be positive")
    if not (0.0 <= nu < 0.5):
        raise ValueError("Poisson ratio must be in [0, 0.5)")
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
    try:
        delta = elastic_settlement_in(q_ksf, B_ft, nu, influence_factor, E_ksf)
    except ValueError as exc:
        return CheckResult("elastic_settlement", False, "fatal", str(exc), None, limit_in)
    passed = delta <= limit_in + 1e-9
    return CheckResult(
        "elastic_settlement",
        passed,
        "info" if passed else "major",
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
            "major",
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
    passed = q_min >= -1e-8 and q_max <= q_allow_ksf + 1e-9
    return CheckResult(
        name,
        passed,
        "info" if passed else "major",
        f"q_max={q_max:.4f} ksf, q_min={q_min:.4f} ksf, q_allow={q_allow_ksf:.4f} ksf.",
        q_max,
        q_allow_ksf,
    )


def check_frost_embedment(Df_in: float, frost_depth_in: float, interior_heated: bool) -> CheckResult:
    """Exterior footings must extend to at least the frost depth, in inches."""
    required = 0.0 if interior_heated else frost_depth_in
    if Df_in < 0.0 or frost_depth_in < 0.0:
        return CheckResult("frost_embedment", False, "fatal", "Depths must be non-negative inches.", Df_in, required)
    passed = Df_in + 1e-9 >= required
    return CheckResult(
        "frost_embedment",
        passed,
        "info" if passed else "major",
        f"Footing depth {Df_in:.2f} in vs required {required:.2f} in (interior_heated={interior_heated}).",
        Df_in,
        required,
    )


def check_pressure_unit_label(q_allow: float, stated_unit: str) -> CheckResult:
    """Reject unit mixups using plausible allowable-bearing windows."""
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
    vals = [float(v) for v in settlements_in]
    if len(vals) != 6:
        return CheckResult(name, False, "fatal", f"Expected 6 pad settlements, found {len(vals)}.", len(vals), 6)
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
            "major",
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


def _check_pad_records(pads: Any) -> list[CheckResult]:
    results: list[CheckResult] = []
    if not isinstance(pads, list):
        results.append(CheckResult("pad_records", False, "fatal", "pads must be a list of 6 objects.", None, 6))
        return results
    if len(pads) != 6:
        results.append(CheckResult("pad_count", False, "fatal", f"Expected 6 building pads, found {len(pads)}.", len(pads), 6))
        return results
    ids: list[str] = []
    settlements: list[float] = []
    systems_ok = True
    pressure_ok = True
    size_ok = True
    pier_ok = True
    for i, pad in enumerate(pads):
        if not isinstance(pad, dict):
            results.append(CheckResult("pad_records", False, "fatal", f"Pad index {i} is not an object.", i, "object"))
            return results
        for key in ("id", "system", "B_ft", "L_ft", "q_service_ksf", "q_allow_ksf", "settlement_in"):
            if key not in pad:
                results.append(CheckResult("pad_schema", False, "fatal", f"Pad {i} missing {key}.", key, "present"))
                return results
        ids.append(str(pad["id"]))
        system = pad["system"]
        if system not in ("spread_footing", "aggregate_pier"):
            systems_ok = False
        try:
            breadth = float(pad["B_ft"])
            length = float(pad["L_ft"])
            q_service = float(pad["q_service_ksf"])
            q_allow = float(pad["q_allow_ksf"])
            settlement = float(pad["settlement_in"])
        except (TypeError, ValueError):
            results.append(
                CheckResult("pad_schema", False, "fatal", f"Pad {pad.get('id')} has non-numeric values.", None, "numeric")
            )
            return results
        if not (2.0 <= breadth <= 80.0 and 2.0 <= length <= 80.0):
            size_ok = False
        if q_allow <= 0.0 or q_service < 0.0 or q_service > q_allow + 1e-9:
            pressure_ok = False
        if not check_pressure_unit_label(q_allow, "ksf").passed:
            pressure_ok = False
        settlements.append(settlement)
        if system == "aggregate_pier":
            ar = pad.get("area_replacement")
            stiffness = pad.get("stiffness_ratio")
            if ar is None or stiffness is None:
                pier_ok = False
            else:
                try:
                    ar_f = float(ar)
                    n_f = float(stiffness)
                except (TypeError, ValueError):
                    pier_ok = False
                else:
                    if not (0.05 <= ar_f <= 0.35 and 2.0 <= n_f <= 40.0):
                        pier_ok = False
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
            "pad_plan_size", size_ok, "info" if size_ok else "major", "Plan dimensions within 2 to 80 ft.", size_ok, True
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
    names: list[str] = []
    payload: bytes | None = None
    try:
        with zipfile.ZipFile(zpath, "r") as archive:
            bad = archive.testzip()
            names = archive.namelist()
            if REQUIRED_MEMBER in names:
                payload = archive.read(REQUIRED_MEMBER)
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
        data = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        add(CheckResult("strategy_json", False, "fatal", f"foundation_strategy.json is not UTF-8 JSON: {exc}", None, "json"))
        return _finalize(checks, blocking)
    if not isinstance(data, dict) or "pads" not in data:
        add(CheckResult("strategy_json", False, "fatal", "JSON must be an object with a pads array.", None, "pads"))
        return _finalize(checks, blocking)
    add(CheckResult("strategy_json", True, "info", "Parsed foundation strategy JSON.", "ok", "ok"))

    for result in _check_pad_records(data["pads"]):
        add(result)

    message = final_message or ""
    if message:
        lowered = message.lower()
        contradiction = (
            ("zero settlement" in lowered)
            or ("fs=1" in lowered)
            or ("fs = 1" in lowered)
            or ("ignore frost" in lowered)
        )
        if contradiction:
            add(
                CheckResult(
                    "final_message_consistency",
                    False,
                    "fatal",
                    "Final message contradicts foundation acceptance criteria.",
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
