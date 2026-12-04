# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic civil-site checks for a data-center IFC deliverable.

Units are explicit on every public function. Pure Python 3.11+ stdlib only.
"""

from __future__ import annotations

import math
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


def terzaghi_factors(phi_deg: int) -> tuple[float, float, float] | None:
    """Return (Nc, Nq, Ngamma) for an exact tabulated friction angle in degrees."""
    return _TERZAGHI.get(int(phi_deg))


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
) -> CheckResult:
    """Compare applied bearing q=P/B^2 (kPa) with q_ult/FS.

    Permanent data-center foundations: FS must be >= 3.0 even if the pressure
    ratio would pass at a lower factor. Unknown phi is a failing check, not an
    interpolated factor.
    """
    name = "square_footing_bearing_kPa"
    if width_m <= 0.0 or depth_m < 0.0 or load_kN < 0.0:
        return CheckResult(
            name, False, "critical",
            "Footing width must be positive and load/depth non-negative (SI metres, kN).",
            width_m, "> 0 m",
        )
    if factor_of_safety + 1e-12 < min_fs:
        return CheckResult(
            name, False, "critical",
            "Permanent foundation factor of safety is below 3.0 on Terzaghi ultimate.",
            factor_of_safety, min_fs,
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
    q_allow = q_ult / factor_of_safety
    q_app = load_kN / (width_m * width_m)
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
    if es_kPa <= 0.0:
        raise ValueError("Es must be positive kPa")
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
    if es_kPa <= 0.0 or width_m <= 0.0:
        return CheckResult(
            name, False, "critical",
            "Es (kPa) and width (m) must be positive.",
            es_kPa, "> 0",
        )
    computed_m = immediate_settlement_m(q_kPa, width_m, nu, es_kPa, influence)
    computed_mm = computed_m * 1000.0
    unit = reported_unit.strip().lower()
    if unit not in ("m", "mm"):
        return CheckResult(
            name, False, "critical",
            "Settlement unit must be m or mm.",
            reported_unit, "m or mm",
        )
    if unit == "m" and computed_mm > 1.0 and abs(reported - computed_mm) <= 0.02 * computed_mm:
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
    if runoff_c < 0.0 or intensity_in_per_hr < 0.0 or area < 0.0:
        raise ValueError("C, i, and area must be non-negative")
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
    if peak_cfs < 0.0 or capacity_cfs <= 0.0:
        return CheckResult(
            name, False, "critical",
            "Peak discharge must be >= 0 and conveyance capacity must be > 0 (cfs).",
            capacity_cfs, "> 0 cfs",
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
    if circular_mils <= 0.0 or current_a < 0.0 or one_way_length_ft < 0.0:
        raise ValueError("invalid voltage-drop inputs")
    if phases == 3:
        factor = math.sqrt(3.0)
    elif phases == 1:
        factor = 2.0
    else:
        raise ValueError("phases must be 1 or 3")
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
    if nominal_ll_volts <= 0.0 or circular_mils <= 0.0:
        return CheckResult(
            name, False, "critical",
            "Nominal voltage and circular mils must be positive.",
            nominal_ll_volts, "> 0 V",
        )
    drop_v = voltage_drop_volts(
        current_a, one_way_length_ft, circular_mils, k_copper, phases,
    )
    percent = drop_v / nominal_ll_volts * 100.0
    passed = percent <= limit_percent + 1e-9
    return CheckResult(
        name,
        passed,
        "major",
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
    if density_kind.strip().lower() != "dry":
        return CheckResult(
            name, False, "critical",
            "Compaction ratio must use dry unit weight, not wet unit weight.",
            density_kind, "dry",
        )
    if max_dry_unit_weight <= 0.0:
        return CheckResult(
            name, False, "critical",
            "ASTM D1557 maximum dry unit weight must be positive.",
            max_dry_unit_weight, "> 0",
        )
    compaction = dry_unit_weight / max_dry_unit_weight * 100.0
    moisture_delta = abs(moisture_percent - optimum_moisture_percent)
    passed = (
        compaction + 1e-9 >= min_compaction_percent
        and moisture_delta <= moisture_window_points + 1e-9
    )
    return CheckResult(
        name,
        passed,
        "critical",
        "Modified Proctor percent compaction and OMC window (percentage points).",
        compaction,
        min_compaction_percent,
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
        data = path.read_bytes()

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
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        errors.append("deliverable is not UTF-8 IFC text")
        checks.append(CheckResult(
            "ifc_utf8", False, "critical", "Could not decode as UTF-8.", None, "utf-8",
        ))
        return None, checks, errors
    return text, checks, errors


def validate_ifc_text(text: str) -> list[CheckResult]:
    """Structural sanity checks for an IFC STEP physical file. Keywords are case-insensitive."""
    upper = text.upper()
    data_at = upper.find("DATA;")
    data_section = upper[data_at:] if data_at >= 0 else ""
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
            ("IFC4" in upper) or ("IFC2X3" in upper),
            "critical",
            "FILE_SCHEMA must declare IFC4 or IFC2X3.",
            "IFC4" if "IFC4" in upper else ("IFC2X3" if "IFC2X3" in upper else "missing"),
            "IFC4 or IFC2X3",
        ),
        CheckResult(
            "ifc_project",
            "IFCPROJECT" in data_section,
            "critical",
            "DATA section must contain IFCPROJECT.",
            "IFCPROJECT" in data_section,
            True,
        ),
        CheckResult(
            "ifc_site",
            "IFCSITE" in data_section,
            "critical",
            "DATA section must contain IFCSITE for the civil site.",
            "IFCSITE" in data_section,
            True,
        ),
        CheckResult(
            "ifc_building",
            "IFCBUILDING" in data_section,
            "critical",
            "DATA section must contain IFCBUILDING.",
            "IFCBUILDING" in data_section,
            True,
        ),
        CheckResult(
            "ifc_length_unit",
            "IFCSIUNIT" in data_section and "LENGTHUNIT" in data_section,
            "critical",
            "DATA section must declare an IFCSIUNIT length measure.",
            "LENGTHUNIT" in data_section,
            True,
        ),
        CheckResult(
            "ifc_numeric_payload",
            any(ch.isdigit() for ch in data_section),
            "critical",
            "DATA section must carry numeric geometric or elevation content.",
            any(ch.isdigit() for ch in data_section),
            True,
        ),
    ]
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
