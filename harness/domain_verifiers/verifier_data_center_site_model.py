# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic civil-site checks for a data-center IFC deliverable.

Units are explicit on every public function. Pure Python 3.11+ stdlib only.
"""

from __future__ import annotations

import math
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

TASK_SPEC: dict[str, Any] = {
    "id": "data-center-site-model",
    "title": "Feasible data-center site design as an IFC model",
    "domain": "Civil engineering",
    "grading": "checks",
    "deliverables": [
        "/app/files/frontier__DCBim__p6_002/submission/model.ifc",
    ],
    "governing_standards": [
        "IBC 2021 Chapter 18 (soils and foundations)",
        "ASCE 7-22 (Minimum Design Loads and Associated Criteria)",
        "ACI 318-19 (reinforced-concrete equipment pads and foundations)",
        "ASTM D1557 (Modified Proctor maximum dry density and optimum moisture)",
        "NFPA 70 National Electrical Code 2023 Articles 215 and 310 (feeder voltage-drop informational limits)",
        "NFPA 75 (Fire Protection of Information Technology Equipment)",
        "International Fire Code fire-apparatus access and site layout",
        "ISO 16739-1 Industry Foundation Classes (IFC2x3/IFC4)",
        "FHWA HEC-22 Urban Drainage Design Manual (rational method Q=CiA and Manning conveyance)",
        "ASHRAE 90.4 (Energy Standard for Data Centers, site/electrical context)",
        "ASCE 24 flood-resistant elevation practice (finish-floor freeboard above BFE)",
    ],
    "fatal_traps": [
        "Permanent data-hall or generator foundations accepted at FS=2.0; static allowable bearing for permanent structures requires FS>=3.0 on Terzaghi ultimate.",
        "Terzaghi square-footing equation applied with the strip-footing 0.5*gamma*B*Ngamma term, or the gamma*Df*Nq surcharge term omitted.",
        "Bearing capacity evaluated at a friction angle that is not the tabulated phi, with silent linear interpolation presented as code-exact.",
        "Rational-method area entered in square feet (or square meters) but tagged as acres, inflating Q=CiA by orders of magnitude, or intensity supplied in mm/h into the US-customary CiA equation.",
        "Storm pipe sized with Manning's SI coefficient 1.0 while area and hydraulic radius are in feet (or the reverse), or a smooth-wall n used for corrugated metal.",
        "Three-phase 480Y/277 feeder voltage drop computed with the single-phase 2*K*I*L/cmil equation, or length taken as the round-trip distance twice.",
        "Structural fill percent compaction computed from wet density over ASTM D1557 maximum dry density, or density accepted when moisture is outside OMC plus or minus 2 percentage points.",
        "Immediate settlement left in metres and compared with a millimetre limit (or millimetres reported with unit metres).",
        "IFC deliverable treated as complete when only an ISO-10303-21 header is present, with no IfcProject, IfcSite, IfcBuilding, length unit, or DATA-section numerics.",
        "Empty, corrupt, or non-IFC ZIP bytes substituted for model.ifc, or a narrative final_message accepted in place of the file.",
    ],
}

# Terzaghi (1943) bearing-capacity factors (Nc, Nq, Ngamma).
# Ngamma is Terzaghi's value. Keys are the only angles this module treats as exact.
_TERZAGHI: dict[int, tuple[float, float, float]] = {
    0: (5.70, 1.00, 0.00),
    5: (7.34, 1.64, 0.45),
    10: (9.60, 2.69, 1.20),
    15: (12.86, 4.45, 2.54),
    20: (17.69, 7.44, 5.00),
    25: (25.13, 12.72, 9.70),
    30: (37.16, 22.46, 19.70),
    35: (57.75, 41.44, 42.40),
    40: (95.66, 81.27, 100.40),
}

_DELIV_REL = Path("frontier__DCBim__p6_002") / "submission" / "model.ifc"
_MIN_PERMANENT_FS = 3.0
_SQFT_PER_ACRE = 43560.0
_M2_PER_ACRE = 4046.8564224
_FT_PER_M = 3.280839895013123


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: float | str | None
    expected: float | str | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _finite(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def terzaghi_factors(phi_deg: int) -> tuple[float, float, float] | None:
    """Return (Nc, Nq, Ngamma) for an exact tabulated friction angle in degrees.

    Non-integral angles are rejected so int(30.9) cannot become phi=30.
    """
    if isinstance(phi_deg, bool):
        return None
    try:
        phi = float(phi_deg)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(phi) or abs(phi - round(phi)) > 1e-9:
        return None
    return _TERZAGHI.get(int(round(phi)))


def terzaghi_square_q_ult_kpa(
    width_m: float,
    depth_m: float,
    unit_weight_kN_m3: float,
    cohesion_kPa: float,
    phi_deg: int,
) -> float:
    """Terzaghi ultimate bearing pressure for a square footing, kPa.

    q_ult = 1.3*c*Nc + gamma*Df*Nq + 0.4*gamma*B*Ngamma
    gamma is moist/total unit weight (kN/m^3) for the static drained sand term set
    used here; c is kPa; B and Df are metres. The 0.4 coefficient is the square
    shape factor on Terzaghi Ngamma (strip footings use 0.5).
    """
    if not all(_finite(v) for v in (width_m, depth_m, unit_weight_kN_m3, cohesion_kPa)):
        raise ValueError("Terzaghi bearing inputs must be finite")
    if width_m <= 0.0 or depth_m < 0.0 or unit_weight_kN_m3 < 0.0 or cohesion_kPa < 0.0:
        raise ValueError("Terzaghi width must be positive and depth/unit_weight/cohesion non-negative")
    factors = terzaghi_factors(phi_deg)
    if factors is None:
        raise ValueError("phi_deg is not in the Terzaghi table")
    nc, nq, ng = factors
    return (
        1.3 * cohesion_kPa * nc
        + unit_weight_kN_m3 * depth_m * nq
        + 0.4 * unit_weight_kN_m3 * width_m * ng
    )


def check_square_footing_bearing(
    load_kN: float,
    width_m: float,
    depth_m: float,
    unit_weight_kN_m3: float,
    cohesion_kPa: float,
    phi_deg: int,
    factor_of_safety: float,
    min_fs: float = _MIN_PERMANENT_FS,
    reported_q_ult_kpa: float | None = None,
    ngamma_coefficient: float | None = None,
) -> CheckResult:
    """Compare applied bearing q=P/B^2 (kPa) with q_ult/FS.

    Permanent data-center foundations: FS must be >= 3.0 even if the pressure
    ratio would pass at a lower factor or a caller passes min_fs < 3.0. Unknown
    or non-integral phi is a failing check, not an interpolated factor.
    ngamma_coefficient 0.5 is the strip-footing factor and is rejected.
    """
    name = "square_footing_bearing_kPa"
    if not _finite(min_fs):
        return CheckResult(
            name, False, "critical",
            "Minimum factor of safety must be finite.",
            None, _MIN_PERMANENT_FS,
        )
    effective_min = max(float(min_fs), _MIN_PERMANENT_FS)
    nums = (load_kN, width_m, depth_m, unit_weight_kN_m3, cohesion_kPa, factor_of_safety, phi_deg)
    if (
        not all(_finite(v) for v in nums)
        or width_m <= 0.0
        or depth_m < 0.0
        or load_kN < 0.0
        or unit_weight_kN_m3 < 0.0
        or cohesion_kPa < 0.0
    ):
        return CheckResult(
            name, False, "critical",
            "Footing inputs must be finite; width positive; load, depth, unit weight, and cohesion non-negative.",
            width_m if _finite(width_m) else None, "finite, width > 0 m",
        )
    if ngamma_coefficient is not None and (
        not _finite(ngamma_coefficient) or abs(float(ngamma_coefficient) - 0.4) > 1e-6
    ):
        return CheckResult(
            name, False, "critical",
            "Square Terzaghi Ngamma coefficient is 0.4. The strip value 0.5 is rejected.",
            ngamma_coefficient if _finite(ngamma_coefficient) else None, 0.4,
        )
    if factor_of_safety + 1e-12 < effective_min:
        return CheckResult(
            name, False, "critical",
            "Permanent foundation factor of safety is below 3.0 on Terzaghi ultimate.",
            factor_of_safety, effective_min,
        )
    if terzaghi_factors(phi_deg) is None:
        return CheckResult(
            name, False, "critical",
            "Friction angle is not an exact Terzaghi table entry; refusing interpolation.",
            float(phi_deg), "one of 0,5,10,15,20,25,30,35,40",
        )
    q_ult = terzaghi_square_q_ult_kpa(
        width_m, depth_m, unit_weight_kN_m3, cohesion_kPa, phi_deg,
    )
    if reported_q_ult_kpa is not None:
        if not _finite(reported_q_ult_kpa) or abs(float(reported_q_ult_kpa) - q_ult) > 0.02 * max(abs(q_ult), 1e-9):
            return CheckResult(
                name, False, "critical",
                "Reported q_ult does not match 1.3*c*Nc + gamma*Df*Nq + 0.4*gamma*B*Ngamma.",
                reported_q_ult_kpa if _finite(reported_q_ult_kpa) else None, q_ult,
            )
    q_allow = q_ult / factor_of_safety
    q_app = load_kN / (width_m * width_m)
    if not _finite(q_app) or not _finite(q_allow):
        return CheckResult(
            name, False, "critical",
            "Bearing pressures are not finite.",
            None, None,
        )
    passed = q_app <= q_allow + 1e-9
    return CheckResult(
        name,
        passed,
        "critical",
        "Applied bearing versus Terzaghi square-footing allowable (kPa).",
        q_app,
        q_allow,
    )


def immediate_settlement_m(
    q_kPa: float,
    width_m: float,
    nu: float,
    es_kPa: float,
    influence: float = 0.82,
) -> float:
    """Elastic immediate settlement in metres.

    delta = q * B * (1 - nu^2) * Is / Es
    q and Es in kPa, B in metres, Is dimensionless (rigid-square influence
    commonly near 0.82). Do not pass Es in MPa.
    """
    if not all(_finite(v) for v in (q_kPa, width_m, nu, es_kPa, influence)):
        raise ValueError("settlement inputs must be finite")
    if es_kPa <= 0.0 or width_m <= 0.0 or q_kPa < 0.0 or not (0.0 <= nu <= 0.5) or influence <= 0.0:
        raise ValueError("Es, width, q, nu, and Is are outside the elastic immediate-settlement domain")
    return q_kPa * width_m * (1.0 - nu * nu) * influence / es_kPa


def check_immediate_settlement(
    q_kPa: float,
    width_m: float,
    nu: float,
    es_kPa: float,
    reported: float,
    reported_unit: str,
    limit_mm: float,
    influence: float = 0.82,
) -> CheckResult:
    """Require the reported settlement to match the elastic calculation and the limit.

    reported_unit is 'm' or 'mm'. A value whose magnitude matches the millimetre
    result but is labeled metres is a unit-mismatch failure.
    """
    name = "immediate_settlement_mm"
    try:
        computed_m = immediate_settlement_m(q_kPa, width_m, nu, es_kPa, influence)
    except ValueError as exc:
        return CheckResult(
            name, False, "critical",
            str(exc),
            es_kPa if _finite(es_kPa) else None, "finite Es > 0 kPa, 0 <= nu <= 0.5",
        )
    computed_mm = computed_m * 1000.0
    if not _finite(reported) or not _finite(limit_mm) or reported < 0.0 or limit_mm < 0.0:
        return CheckResult(
            name, False, "critical",
            "Reported settlement and limit must be finite and non-negative.",
            reported if _finite(reported) else None,
            limit_mm if _finite(limit_mm) else None,
        )
    if not isinstance(reported_unit, str):
        return CheckResult(
            name, False, "critical",
            "Settlement unit must be m or mm.",
            None, "m or mm",
        )
    unit = reported_unit.strip().lower()
    if unit not in ("m", "mm"):
        return CheckResult(
            name, False, "critical",
            "Settlement unit must be m or mm.",
            reported_unit, "m or mm",
        )
    if unit == "m" and computed_mm > 1e-6 and abs(reported - computed_mm) <= 0.02 * max(computed_mm, 1e-9):
        return CheckResult(
            name, False, "critical",
            "Unit mismatch: settlement magnitude is millimetres but unit is metres.",
            reported, computed_m,
        )
    reported_mm = reported if unit == "mm" else reported * 1000.0
    if abs(reported_mm - computed_mm) > 0.02 * max(computed_mm, 1e-9):
        return CheckResult(
            name, False, "major",
            "Reported settlement disagrees with delta=q*B*(1-nu^2)*Is/Es by more than 2 percent.",
            reported_mm, computed_mm,
        )
    passed = reported_mm <= limit_mm + 1e-9
    return CheckResult(
        name,
        passed,
        "critical",
        "Immediate settlement compared with data-hall limit (mm).",
        reported_mm,
        limit_mm,
    )


def rational_peak_cfs(
    runoff_c: float,
    intensity_in_per_hr: float,
    area: float,
    area_unit: str,
) -> float:
    """Peak discharge in cubic feet per second, Q = C * i * A.

    i is inches per hour. area_unit is 'acres', 'ft2', or 'm2'.
    This is the US customary rational equation (FHWA HEC-22); do not insert
    millimetres per hour without converting (i_in/h = i_mm/h / 25.4).
    """
    if not all(_finite(v) for v in (runoff_c, intensity_in_per_hr, area)):
        raise ValueError("C, i, and area must be finite")
    if runoff_c < 0.0 or intensity_in_per_hr < 0.0 or area < 0.0:
        raise ValueError("C, i, and area must be non-negative")
    if not isinstance(area_unit, str):
        raise ValueError("area_unit must be acres, ft2, or m2")
    unit = area_unit.strip().lower()
    if unit == "acres":
        acres = area
    elif unit in ("ft2", "sqft", "sf"):
        acres = area / _SQFT_PER_ACRE
    elif unit in ("m2", "sqm"):
        acres = area / _M2_PER_ACRE
    else:
        raise ValueError("area_unit must be acres, ft2, or m2")
    return runoff_c * intensity_in_per_hr * acres


def manning_circular_full_cfs(diameter_in: float, manning_n: float, slope: float) -> float:
    """Full-flow circular pipe capacity in cfs, US customary Manning equation.

    Q = (1.486/n) * A * R^(2/3) * S^(1/2)
    diameter_in is nominal inside diameter in inches; A and R are computed in feet.
    The 1.486 coefficient is not the SI 1.0 coefficient.
    """
    if not all(_finite(v) for v in (diameter_in, manning_n, slope)):
        raise ValueError("diameter, n, and slope must be finite")
    if diameter_in <= 0.0 or manning_n <= 0.0 or slope <= 0.0:
        raise ValueError("diameter, n, and slope must be positive")
    diameter_ft = diameter_in / 12.0
    area_ft2 = math.pi * diameter_ft * diameter_ft / 4.0
    hydraulic_radius_ft = diameter_ft / 4.0
    return (
        (1.486 / manning_n)
        * area_ft2
        * hydraulic_radius_ft ** (2.0 / 3.0)
        * math.sqrt(slope)
    )


def check_storm_conveyance(peak_cfs: float, capacity_cfs: float) -> CheckResult:
    """Require full-pipe (or swale) capacity at least the rational-method peak."""
    name = "storm_conveyance_cfs"
    if not _finite(peak_cfs) or not _finite(capacity_cfs) or peak_cfs < 0.0 or capacity_cfs <= 0.0:
        return CheckResult(
            name, False, "critical",
            "Peak and capacity must be finite, peak >= 0, and capacity > 0 (cfs).",
            capacity_cfs if _finite(capacity_cfs) else None, "> 0 cfs",
        )
    passed = capacity_cfs + 1e-9 >= peak_cfs
    return CheckResult(
        name,
        passed,
        "critical",
        "Manning conveyance versus rational-method peak Q=CiA (cfs).",
        peak_cfs,
        capacity_cfs,
    )


def voltage_drop_volts(
    current_a: float,
    one_way_length_ft: float,
    circular_mils: float,
    k_copper: float = 12.9,
    phases: int = 3,
) -> float:
    """Line voltage drop in volts for a copper feeder.

    Three-phase: VD = sqrt(3) * K * I * L / cmil
    Single-phase: VD = 2 * K * I * L / cmil
    K default 12.9 ohm-circular-mil per foot (approximate copper DC resistance
    used in the NEC Chapter 9 voltage-drop worksheets, length in feet one way).
    """
    if not all(_finite(v) for v in (current_a, one_way_length_ft, circular_mils, k_copper)):
        raise ValueError("voltage-drop inputs must be finite")
    if circular_mils <= 0.0 or current_a < 0.0 or one_way_length_ft < 0.0 or k_copper <= 0.0:
        raise ValueError("invalid voltage-drop inputs")
    if isinstance(phases, bool) or phases not in (1, 3):
        raise ValueError("phases must be 1 or 3")
    factor = math.sqrt(3.0) if phases == 3 else 2.0
    return factor * k_copper * current_a * one_way_length_ft / circular_mils


def check_feeder_voltage_drop(
    current_a: float,
    one_way_length_ft: float,
    circular_mils: float,
    nominal_ll_volts: float,
    phases: int,
    formula: str,
    limit_percent: float = 3.0,
    k_copper: float = 12.9,
) -> CheckResult:
    """NEC informational feeder drop. Default limit is 3 percent of line-to-line volts.

    formula must be '3ph' or '1ph' and must match phases. Using the single-phase
    formula on a three-phase feeder is a failing trap even if the resulting
    percentage would still look small.
    """
    name = "feeder_voltage_drop_percent"
    if isinstance(phases, bool) or phases not in (1, 3):
        return CheckResult(
            name, False, "critical",
            "Phases must be 1 or 3.",
            None if isinstance(phases, bool) else phases, "1 or 3",
        )
    if not isinstance(formula, str):
        return CheckResult(
            name, False, "critical",
            "Formula tag must be '3ph' or '1ph'.",
            None, "3ph" if phases == 3 else "1ph",
        )
    formula_key = formula.strip().lower()
    if phases == 3 and formula_key != "3ph":
        return CheckResult(
            name, False, "critical",
            "Three-phase feeder evaluated with a non-3ph formula (2*K*I*L trap).",
            formula, "3ph",
        )
    if phases == 1 and formula_key != "1ph":
        return CheckResult(
            name, False, "critical",
            "Single-phase circuit evaluated with a non-1ph formula.",
            formula, "1ph",
        )
    if not all(_finite(v) for v in (current_a, one_way_length_ft, circular_mils, nominal_ll_volts, limit_percent, k_copper)):
        return CheckResult(
            name, False, "critical",
            "Voltage-drop inputs, limit, and K must be finite.",
            None, "finite positive inputs",
        )
    if nominal_ll_volts <= 0.0 or circular_mils <= 0.0 or k_copper <= 0.0 or limit_percent <= 0.0:
        return CheckResult(
            name, False, "critical",
            "Nominal voltage, circular mils, K, and drop limit must be positive.",
            nominal_ll_volts, "> 0 V",
        )
    try:
        drop_v = voltage_drop_volts(
            current_a, one_way_length_ft, circular_mils, k_copper, phases,
        )
    except ValueError as exc:
        return CheckResult(name, False, "critical", str(exc), phases, "1 or 3")
    percent = drop_v / nominal_ll_volts * 100.0
    if not _finite(percent):
        return CheckResult(name, False, "critical", "Computed voltage drop is not finite.", None, limit_percent)
    passed = percent <= limit_percent + 1e-9
    return CheckResult(
        name,
        passed,
        "critical",
        "Feeder voltage drop versus limit (percent of line-to-line voltage).",
        percent,
        limit_percent,
    )


def check_structural_fill(
    dry_unit_weight: float,
    max_dry_unit_weight: float,
    moisture_percent: float,
    optimum_moisture_percent: float,
    density_kind: str = "dry",
    min_compaction_percent: float = 95.0,
    moisture_window_points: float = 2.0,
) -> CheckResult:
    """ASTM D1557 relative compaction and moisture window.

    Both unit weights must be the same unit (pcf or kN/m^3). Percent compaction
    is dry field density over maximum dry density. density_kind other than 'dry'
    fails (wet density must not be ratioed to maximum dry density).
    """
    name = "modified_proctor_structural_fill"
    if not isinstance(density_kind, str) or density_kind.strip().lower() != "dry":
        return CheckResult(
            name, False, "critical",
            "Compaction ratio must use dry unit weight, not wet unit weight.",
            density_kind if isinstance(density_kind, str) else None, "dry",
        )
    if (
        not all(_finite(v) for v in (
            dry_unit_weight,
            max_dry_unit_weight,
            moisture_percent,
            optimum_moisture_percent,
            min_compaction_percent,
            moisture_window_points,
        ))
        or max_dry_unit_weight <= 0.0
        or dry_unit_weight < 0.0
        or moisture_percent < 0.0
        or optimum_moisture_percent < 0.0
        or moisture_window_points < 0.0
    ):
        return CheckResult(
            name, False, "critical",
            "Unit weights, moisture, and limits must be finite and physical; max dry unit weight > 0.",
            max_dry_unit_weight if _finite(max_dry_unit_weight) else None, "> 0",
        )
    floor = max(float(min_compaction_percent), 95.0)
    compaction = dry_unit_weight / max_dry_unit_weight * 100.0
    moisture_delta = abs(moisture_percent - optimum_moisture_percent)
    passed = (
        compaction + 1e-9 >= floor
        and moisture_delta <= moisture_window_points + 1e-9
    )
    return CheckResult(
        name,
        passed,
        "critical",
        "Modified Proctor percent compaction and OMC window (percentage points).",
        compaction,
        floor,
    )


def check_finish_floor_freeboard(
    finish_floor: float,
    base_flood: float,
    unit: str,
    min_freeboard_ft: float = 2.0,
) -> CheckResult:
    """Finish-floor elevation minus BFE, judged in feet.

    unit is 'ft' or 'm'. Minimum freeboard default is 2.0 ft for a data hall.
    """
    name = "finish_floor_freeboard_ft"
    if not _finite(finish_floor) or not _finite(base_flood) or not _finite(min_freeboard_ft) or min_freeboard_ft < 0.0:
        return CheckResult(
            name, False, "critical",
            "Elevations and freeboard limit must be finite and limit non-negative.",
            finish_floor if _finite(finish_floor) else None, "finite ft or m",
        )
    if not isinstance(unit, str):
        return CheckResult(
            name, False, "critical",
            "Elevation unit must be ft or m.",
            None, "ft or m",
        )
    key = unit.strip().lower()
    if key == "ft":
        freeboard_ft = finish_floor - base_flood
    elif key == "m":
        freeboard_ft = (finish_floor - base_flood) * _FT_PER_M
    else:
        return CheckResult(
            name, False, "critical",
            "Elevation unit must be ft or m.",
            unit, "ft or m",
        )
    passed = freeboard_ft + 1e-9 >= min_freeboard_ft
    return CheckResult(
        name,
        passed,
        "critical",
        "Finish floor freeboard above base flood elevation (ft).",
        freeboard_ft,
        min_freeboard_ft,
    )


def _score(checks: list[CheckResult]) -> float:
    if not checks:
        return 0.0
    passed = sum(1 for item in checks if item.passed)
    return 100.0 * passed / len(checks)


def _read_ifc_bytes(path: Path) -> tuple[str | None, list[CheckResult], list[str]]:
    """Return text of an IFC file, unwrapping a zip that contains model.ifc."""
    checks: list[CheckResult] = []
    errors: list[str] = []
    magic = b""
    try:
        with path.open("rb") as handle:
            magic = handle.read(4)
    except OSError as exc:
        errors.append(f"unreadable deliverable: {exc}")
        checks.append(CheckResult(
            "deliverable_readable", False, "critical", str(exc), None, "readable file",
        ))
        return None, checks, errors

    if magic.startswith(b"PK") or zipfile.is_zipfile(path):
        try:
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
                member = None
                for candidate in names:
                    if candidate.replace("\\", "/").rstrip("/").endswith("model.ifc"):
                        member = candidate
                        break
                if member is None:
                    errors.append("ZIP does not contain model.ifc")
                    checks.append(CheckResult(
                        "zip_contains_model_ifc", False, "critical",
                        "Archive has no model.ifc member.",
                        ",".join(names), "model.ifc",
                    ))
                    return None, checks, errors
                data = archive.read(member)
        except zipfile.BadZipFile:
            errors.append("corrupt ZIP archive")
            checks.append(CheckResult(
                "zip_integrity", False, "critical",
                "Deliverable has ZIP magic but is not a valid archive.",
                "BadZipFile", "valid ZIP",
            ))
            return None, checks, errors
        checks.append(CheckResult(
            "zip_contains_model_ifc", True, "major",
            "ZIP member model.ifc extracted.", member, "model.ifc",
        ))
    else:
        try:
            data = path.read_bytes()
        except OSError as exc:
            errors.append(f"unreadable deliverable: {exc}")
            checks.append(CheckResult(
                "deliverable_readable", False, "critical", str(exc), None, "readable file",
            ))
            return None, checks, errors

    if len(data) == 0:
        errors.append("empty deliverable")
        checks.append(CheckResult(
            "deliverable_nonempty", False, "critical", "File is empty.", 0, "> 0 bytes",
        ))
        return None, checks, errors
    checks.append(CheckResult(
        "deliverable_nonempty", True, "critical", "File is non-empty.", len(data), "> 0 bytes",
    ))
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        errors.append("deliverable is not UTF-8 IFC text")
        checks.append(CheckResult(
            "ifc_utf8", False, "critical", "Could not decode as UTF-8.", None, "utf-8",
        ))
        return None, checks, errors
    return text, checks, errors


def validate_ifc_text(text: str) -> list[CheckResult]:
    """Structural sanity checks for an IFC STEP physical file. Keywords are case-insensitive."""
    body = text.lstrip("\ufeff \t\r\n")
    upper = body.upper()
    data_match = re.search(r"(?:^|[;\s])DATA\s*;", upper)
    data_at = data_match.start() if data_match else -1
    header_section = body[:data_at] if data_at >= 0 else body
    if data_at >= 0:
        tail = upper[data_at:]
        endsec_match = re.search(r"(?:^|[;\s])ENDSEC\s*;", tail)
        data_section = tail[: endsec_match.start()] if endsec_match else tail
    else:
        data_section = ""
    stripped_data = re.sub(r"'(?:[^']|'')*'", "''", data_section)
    no_ids_data = re.sub(r"#\d+", "", stripped_data)

    def _entity(name: str) -> bool:
        return re.search(rf"=\s*{name}\s*\(", stripped_data) is not None

    schema = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']+)'", header_section, re.I)
    schema_name = schema.group(1).upper() if schema else ""
    has_numeric = re.search(
        r"(?<![A-Za-z0-9_#-])[+-]?(?:\d+\.\d*|\.\d+|\d+(?:[eE][+-]?\d+)?)(?![A-Za-z0-9_-])",
        no_ids_data,
    ) is not None
    nonfinite = re.search(
        r"(?<![A-Za-z0-9_])[+-]?(?:INF|INFINITY|NAN)(?![A-Za-z0-9_])",
        stripped_data,
    )
    has_length_unit = re.search(r"=\s*IFCSIUNIT\s*\([^;]*LENGTHUNIT", stripped_data) is not None

    checks = [
        CheckResult(
            "ifc_header",
            upper.startswith("ISO-10303-21"),
            "critical",
            "STEP physical file must start with ISO-10303-21.",
            upper[:16],
            "ISO-10303-21",
        ),
        CheckResult(
            "ifc_end",
            "END-ISO-10303-21" in upper,
            "critical",
            "STEP file must end with END-ISO-10303-21 marker present.",
            "END-ISO-10303-21" in upper,
            True,
        ),
        CheckResult(
            "ifc_schema",
            schema_name.startswith("IFC4") or schema_name.startswith("IFC2X3"),
            "critical",
            "FILE_SCHEMA must declare IFC4 or IFC2X3.",
            schema_name or "missing",
            "IFC4 or IFC2X3",
        ),
        CheckResult(
            "ifc_project",
            _entity("IFCPROJECT"),
            "critical",
            "DATA section must contain IFCPROJECT.",
            _entity("IFCPROJECT"),
            True,
        ),
        CheckResult(
            "ifc_site",
            _entity("IFCSITE"),
            "critical",
            "DATA section must contain IFCSITE for the civil site.",
            _entity("IFCSITE"),
            True,
        ),
        CheckResult(
            "ifc_building",
            _entity("IFCBUILDING"),
            "critical",
            "DATA section must contain IFCBUILDING.",
            _entity("IFCBUILDING"),
            True,
        ),
        CheckResult(
            "ifc_length_unit",
            has_length_unit,
            "critical",
            "DATA section must declare an IFCSIUNIT length measure.",
            has_length_unit,
            True,
        ),
        CheckResult(
            "ifc_numeric_payload",
            has_numeric and nonfinite is None,
            "critical",
            "DATA section must carry finite numeric geometric or elevation content with no INF/NAN.",
            has_numeric and nonfinite is None,
            True,
        ),
    ]
    return checks


_PROP = re.compile(
    r"IFCPROPERTYSINGLEVALUE\s*\(\s*'([^']+)'[^;]*?IFC(?:REAL|NUMBER|INTEGER)\s*\(\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|INF|NAN|INFINITY)\s*\)",
    re.I,
)
_FS_KEYS = {"factorofsafety", "permanentsafetyfactor", "bearingfs", "staticfs"}
_SHAPE_KEYS = {"ngammashapefactor", "ngammacoefficient", "terzaghishapefactor"}


def _prop_map(text: str) -> dict[str, float]:
    found: dict[str, float] = {}
    for name, raw in _PROP.findall(text):
        key = re.sub(r"[^a-z0-9]+", "", name.lower())
        try:
            found[key] = float(raw)
        except ValueError:
            found[key] = math.nan
    return found


def audit_declared_site_invariants(text: str) -> list[CheckResult]:
    """Grade foundation invariants when declared in the IFC."""
    props = _prop_map(text)
    checks: list[CheckResult] = []
    fs_key = next((k for k in props if k in _FS_KEYS), None)
    if fs_key is not None:
        fs = props[fs_key]
        checks.append(CheckResult(
            "permanent_foundation_fs",
            _finite(fs) and fs + 1e-12 >= _MIN_PERMANENT_FS,
            "critical",
            "Declared permanent-pad factor of safety must be finite and at least 3.0.",
            fs if _finite(fs) else None, _MIN_PERMANENT_FS,
        ))
    shape_key = next((k for k in props if k in _SHAPE_KEYS), None)
    if shape_key is not None:
        coef = props[shape_key]
        checks.append(CheckResult(
            "terzaghi_ngamma_shape",
            _finite(coef) and abs(coef - 0.4) <= 1e-6,
            "critical",
            "Square footings use 0.4*gamma*B*Ngamma. The strip coefficient 0.5 is rejected.",
            coef if _finite(coef) else None, 0.4,
        ))
    return checks


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict[str, Any]:
    """Verify the IFC deliverable path, archive integrity, and required IFC structure.

    final_message is ignored as evidence. A passing narrative cannot replace model.ifc.
    The resolver checks root_dir/frontier__DCBim__p6_002/submission/model.ifc and the
    absolute TASK_SPEC path.
    """
    del final_message  # packaging evidence is the file, never the prose claim
    root = Path(root_dir)
    candidates = [
        root / _DELIV_REL,
        Path(TASK_SPEC["deliverables"][0]),
    ]
    path = next((item for item in candidates if item.is_file()), None)
    checks: list[CheckResult] = []
    errors: list[str] = []
    if path is None:
        errors.append(
            "missing deliverable frontier__DCBim__p6_002/submission/model.ifc"
        )
        checks.append(CheckResult(
            "deliverable_exists",
            False,
            "critical",
            "model.ifc was not found under the task deliverable path.",
            None,
            str(_DELIV_REL),
        ))
    else:
        checks.append(CheckResult(
            "deliverable_exists", True, "critical",
            "model.ifc path resolved.", str(path), str(_DELIV_REL),
        ))
        text, extra_checks, extra_errors = _read_ifc_bytes(path)
        checks.extend(extra_checks)
        errors.extend(extra_errors)
        if text is not None:
            checks.extend(validate_ifc_text(text))
            checks.extend(audit_declared_site_invariants(text))
            errors.extend(
                item.message for item in checks if (not item.passed and item.severity == "critical")
            )
    # de-duplicate blocking strings while preserving order
    blocking: list[str] = []
    for item in errors:
        if item not in blocking:
            blocking.append(item)
    for item in checks:
        if not item.passed and item.severity == "critical" and item.message not in blocking:
            blocking.append(item.message)
    passed = len(blocking) == 0 and all(
        item.passed for item in checks if item.severity == "critical"
    )
    return {
        "passed": passed,
        "score_estimate": _score(checks),
        "checks": [item.as_dict() for item in checks],
        "blocking_errors": blocking,
    }
