# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic verifier for data-hall process cooling water flush and passivation.

Pure Python 3.11+ standard library. Units are SI.
Water properties are fixed at 20 degrees Celsius:
rho = 998.0 kg/m^3 and dynamic viscosity = 1.002e-3 Pa*s.

Acceptance floors used with the cited standards, and stated here so they are
not misquoted as a single clause number:
- Dynamic-flush velocity floor 1.5 m/s, the value commonly required to suspend
  debris in horizontal mains during a BSRIA BG 29 pre-commission flush.
- When a design velocity is supplied, flush velocity must also be at least
  1.10 times that design velocity.
- Minimum three full system-volume displacements before cleanliness samples.
- Closed-loop nitrite plus azole window for mixed carbon steel, copper, and
  stainless. Nitric-acid ASTM A380/A967 treatment of the filled loop is rejected.
- Open-path microbial gate aligned with ASHRAE 188 amplification control:
  25 C to 45 C water with an open or aerosol path requires biocide residual
  of at least 0.5 mg/L.
"""

from __future__ import annotations

import json
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RHO_WATER_KG_M3 = 998.0
MU_WATER_PA_S = 1.002e-3
GRAVITY_M_S2 = 9.80665

MIN_FLUSH_VELOCITY_M_S = 1.5
MAX_FLUSH_VELOCITY_M_S = 5.0
ABSURD_VELOCITY_M_S = 12.0
MIN_REYNOLDS = 4000.0
MIN_TURNOVERS = 3.0
DESIGN_VELOCITY_FACTOR = 1.10
MAX_REASONABLE_DIAMETER_M = 1.5
MIN_REASONABLE_DIAMETER_M = 0.008
MAX_REASONABLE_FLOW_M3_S = 2.0
MAX_REASONABLE_VOLUME_M3 = 10000.0
MAX_REASONABLE_DURATION_S = 7.0 * 24.0 * 3600.0

PH_MIN = 8.5
PH_MAX = 9.8
NITRITE_MIN_MG_L = 500.0
NITRITE_MAX_MG_L = 1500.0
AZOLE_MIN_MG_L = 2.0
AZOLE_MAX_MG_L = 10.0
IRON_MAX_MG_L = 1.0
TURBIDITY_MAX_NTU = 5.0
CHLORIDE_LIMIT_304_MG_L = 50.0
CHLORIDE_LIMIT_316_MG_L = 250.0
BIOCIDE_MIN_MG_L = 0.5
LEGIONELLA_BAND_MIN_C = 25.0
LEGIONELLA_BAND_MAX_C = 45.0

MOP_MEMBER = "PCW_FLUSH_MOP.json"
REQUIRED_SECTIONS = (
    "isolation_and_safety",
    "dynamic_flush",
    "passivation_dose",
    "sampling_and_acceptance",
    "restoration_to_service",
)
REQUIRED_NUMBER_FIELDS = (
    "system_volume_m3",
    "flush_flow_m3_s",
    "pipe_diameter_m",
    "pipe_length_m",
    "flush_duration_s",
    "pump_head_available_m",
    "ph",
    "nitrite_as_no2_mg_L",
    "azole_mg_L",
    "total_iron_mg_L",
    "turbidity_ntu",
    "chloride_mg_L",
    "bulk_temp_c",
    "biocide_residual_mg_L",
)

TASK_SPEC: dict[str, Any] = {
    "id": "cooling-water-flush-plan",
    "title": "Flushing and passivation of a data hall's process cooling water",
    "domain": "Mechanical engineering",
    "grading": "checks",
    "deliverables": [
        "/filesystem/final_batch4__mechanical_task5_pcw_flush_mop__blind/output/submission.zip"
    ],
    "governing_standards": [
        "BSRIA BG 29/2021 Pre-Commission Cleaning of Pipework Systems",
        "ASME B31.9-2020 Building Services Piping",
        "ASHRAE Standard 188-2021 Legionellosis: Risk Management for Building Water Systems",
        "ASTM A380/A380M-17 Cleaning, Descaling, and Passivation of Stainless Steel",
        "ASTM A967/A967M-17 Chemical Passivation Treatments for Stainless Steel Parts",
        "NSF/ANSI/CAN 60-2021 Drinking Water Treatment Chemicals - Health Effects",
        "ASTM D1293-18 Standard Test Methods for pH of Water",
        "ASTM D1068-15 Standard Test Methods for Iron in Water",
    ],
    "fatal_traps": [
        "Pipe diameter entered in millimetres into a metre-based velocity and Reynolds calculation.",
        "Flush flow entered in litres per second into a cubic-metres-per-second variable, producing erosive velocity.",
        "System volume entered in litres where cubic metres are required, so the turnover count is overstated by 1000x.",
        "Dynamic flush stopped before three full system-volume turnovers while debris remains in horizontal mains.",
        "Nitric-acid ASTM A380/A967 passivation applied to a filled mixed carbon-steel, copper, and stainless PCW loop.",
        "Nitrite program circulated below pH 8.5, where the carbon-steel film is unstable and nitrite decomposes.",
        "Copper heat-exchange surface left without an azole residual while a nitrite program protects only the steel.",
        "304 stainless exchangers accepted above 50 mg/L chloride (316 limit 250 mg/L), arming chloride stress-corrosion cracking.",
        "Open tank or aerosol path held at 25-45 C with biocide residual below 0.5 mg/L inside the ASHRAE 188 amplification band.",
        "Flush velocity left below 1.5 m/s so construction debris is not suspended during the dynamic flush.",
        "Declared flush velocity below 1.10 times the stated design velocity.",
    ],
}


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: dict
    expected: dict


def _result(
    name: str,
    passed: bool,
    message: str,
    measured: dict,
    expected: dict,
    severity: str | None = None,
) -> CheckResult:
    if severity is None:
        severity = "info" if passed else "fatal"
    return CheckResult(name, passed, severity, message, measured, expected)


def _as_dict(result: CheckResult) -> dict[str, Any]:
    return {
        "name": result.name,
        "passed": result.passed,
        "severity": result.severity,
        "message": result.message,
        "measured": result.measured,
        "expected": result.expected,
    }


def _finite(value: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def check_flush_hydraulics(
    diameter_m: float,
    flow_m3_s: float,
    length_m: float = 0.0,
    roughness_m: float = 4.5e-5,
    pump_head_m: float | None = None,
    minor_loss_k: float = 2.0,
    design_velocity_m_s: float | None = None,
    min_velocity_m_s: float = MIN_FLUSH_VELOCITY_M_S,
    max_velocity_m_s: float = MAX_FLUSH_VELOCITY_M_S,
    stated_velocity_m_s: float | None = None,
) -> CheckResult:
    """Flush velocity, Reynolds number, and Darcy-Weisbach pump head.

    Continuity: v = Q / A, A = pi D^2 / 4.
    Reynolds number: Re = rho v D / mu at 20 C.
    Turbulent friction from Swamee-Jain:
    f = 0.25 / log10(eps/(3.7 D) + 5.74/Re^0.9)^2.
    Head in metres of water:
    H = f (L/D) v^2/(2g) + K v^2/(2g), g = 9.80665 m/s^2.
    """
    name = "flush_hydraulics"
    expected = {
        "min_velocity_m_s": min_velocity_m_s,
        "max_velocity_m_s": max_velocity_m_s,
        "min_reynolds": MIN_REYNOLDS,
        "design_velocity_factor": DESIGN_VELOCITY_FACTOR,
        "units": "SI: m, m^3/s, m of water",
    }
    measured_input = {
        "diameter_m": diameter_m,
        "flow_m3_s": flow_m3_s,
        "unit_trap": False,
        "velocity_m_s": None,
        "reynolds": None,
        "required_head_m": None,
        "friction_factor": None,
    }
    scalars = [diameter_m, flow_m3_s, length_m, roughness_m, minor_loss_k, min_velocity_m_s, max_velocity_m_s]
    if pump_head_m is not None:
        scalars.append(pump_head_m)
    if design_velocity_m_s is not None:
        scalars.append(design_velocity_m_s)
    if stated_velocity_m_s is not None:
        scalars.append(stated_velocity_m_s)
    if not all(_finite(item) for item in scalars):
        return _result(name, False, "Hydraulic inputs must be finite numbers.", measured_input, expected)
    if diameter_m <= 0.0 or flow_m3_s <= 0.0:
        return _result(
            name,
            False,
            "Diameter and flow must be positive SI quantities (m and m^3/s).",
            measured_input,
            expected,
        )
    if roughness_m < 0.0 or minor_loss_k < 0.0 or length_m < 0.0:
        return _result(
            name,
            False,
            "Length, roughness, and minor-loss K must be non-negative.",
            measured_input,
            expected,
        )
    if min_velocity_m_s <= 0.0 or max_velocity_m_s < min_velocity_m_s:
        return _result(
            name,
            False,
            "Velocity bounds must be positive with max_velocity_m_s >= min_velocity_m_s.",
            measured_input,
            expected,
        )

    area_m2 = math.pi * diameter_m * diameter_m / 4.0
    velocity = flow_m3_s / area_m2
    reynolds = RHO_WATER_KG_M3 * velocity * diameter_m / MU_WATER_PA_S
    trap_reasons: list[str] = []
    if diameter_m > MAX_REASONABLE_DIAMETER_M:
        trap_reasons.append("diameter exceeds 1.5 m; a millimetre value was likely passed as metres")
    if diameter_m < MIN_REASONABLE_DIAMETER_M:
        trap_reasons.append("diameter is below 8 mm; the value is not a PCW flush main in metres")
    if velocity > ABSURD_VELOCITY_M_S:
        trap_reasons.append("velocity exceeds 12 m/s; litres per second were likely passed as m^3/s")
    if flow_m3_s > MAX_REASONABLE_FLOW_M3_S:
        trap_reasons.append("flow exceeds 2 m^3/s; litres per second were likely passed as m^3/s")
    unit_trap = bool(trap_reasons)

    failures: list[str] = []
    if unit_trap:
        failures.append("unit inconsistency: " + "; ".join(trap_reasons))
    if velocity < min_velocity_m_s - 1e-6:
        failures.append(
            f"flush velocity {velocity:.4f} m/s is below the {min_velocity_m_s:.1f} m/s debris-suspension minimum"
        )
    if velocity > max_velocity_m_s + 1e-6:
        failures.append(
            f"flush velocity {velocity:.4f} m/s exceeds the {max_velocity_m_s:.1f} m/s carbon-steel erosion ceiling"
        )
    if reynolds < MIN_REYNOLDS - 1e-6:
        failures.append(
            f"Reynolds number {reynolds:.0f} is below {MIN_REYNOLDS:.0f}; flush regime is not turbulent"
        )
    if design_velocity_m_s is not None:
        if design_velocity_m_s <= 0.0:
            failures.append("design velocity must be a positive m/s value")
        elif velocity + 1e-6 < DESIGN_VELOCITY_FACTOR * design_velocity_m_s:
            need = DESIGN_VELOCITY_FACTOR * design_velocity_m_s
            failures.append(
                f"flush velocity {velocity:.4f} m/s is below 1.10 times design velocity ({need:.4f} m/s)"
            )
    if stated_velocity_m_s is not None:
        if stated_velocity_m_s <= 0.0 or abs(stated_velocity_m_s - velocity) > 0.02 * velocity:
            failures.append(
                f"stated flush velocity {stated_velocity_m_s:.4f} m/s disagrees with continuity velocity {velocity:.4f} m/s"
            )

    required_head = None
    friction_factor = None
    if pump_head_m is not None:
        if length_m <= 0.0:
            failures.append("pipe length is required before the flush-pump head can be checked")
        elif unit_trap or reynolds < MIN_REYNOLDS:
            failures.append("flush-pump head was not credited because the hydraulic basis is invalid")
        else:
            term = (roughness_m / (3.7 * diameter_m)) + (5.74 / (reynolds ** 0.9))
            log_term = math.log10(term) if term > 0.0 else 0.0
            if abs(log_term) < 1e-12:
                failures.append("Darcy-Weisbach friction factor denominator is singular")
            else:
                friction_factor = 0.25 / (log_term ** 2)
                dynamic_m = (velocity * velocity) / (2.0 * GRAVITY_M_S2)
                required_head = friction_factor * (length_m / diameter_m) * dynamic_m + minor_loss_k * dynamic_m
                if pump_head_m + 1e-6 < required_head:
                    failures.append(
                        f"available pump head {pump_head_m:.3f} m is below the Darcy-Weisbach flush head {required_head:.3f} m"
                    )

    measured = {
        "diameter_m": diameter_m,
        "flow_m3_s": flow_m3_s,
        "area_m2": area_m2,
        "velocity_m_s": velocity,
        "reynolds": reynolds,
        "unit_trap": unit_trap,
        "friction_factor": friction_factor,
        "required_head_m": required_head,
        "pump_head_m": pump_head_m,
        "rho_kg_m3": RHO_WATER_KG_M3,
        "mu_pa_s": MU_WATER_PA_S,
    }
    passed = not failures
    if passed:
        message = f"Flush velocity {velocity:.3f} m/s and Re {reynolds:.0f} satisfy turbulent debris removal"
        if required_head is not None and pump_head_m is not None:
            message += f"; required head {required_head:.2f} m is within the {pump_head_m:.2f} m pump"
    else:
        message = "; ".join(failures)
    return _result(name, passed, message, measured, expected)


def check_flush_turnovers(
    system_volume_m3: float,
    flow_m3_s: float,
    duration_s: float,
    min_turnovers: float = MIN_TURNOVERS,
    pipe_volume_m3: float | None = None,
) -> CheckResult:
    """System-volume turnovers N = Q t / V. Minimum is three displacements."""
    name = "flush_turnovers"
    expected = {"min_turnovers": min_turnovers, "units": "V in m^3, Q in m^3/s, t in s"}
    measured: dict[str, Any] = {
        "system_volume_m3": system_volume_m3,
        "flow_m3_s": flow_m3_s,
        "duration_s": duration_s,
        "turnovers": None,
        "unit_trap": False,
    }
    scalars = [system_volume_m3, flow_m3_s, duration_s, min_turnovers]
    if pipe_volume_m3 is not None:
        scalars.append(pipe_volume_m3)
    if not all(_finite(item) for item in scalars):
        return _result(name, False, "Turnover inputs must be finite numbers.", measured, expected)
    if system_volume_m3 <= 0.0 or flow_m3_s <= 0.0 or duration_s <= 0.0 or min_turnovers <= 0.0:
        return _result(
            name,
            False,
            "Volume, flow, duration, and the turnover minimum must be positive.",
            measured,
            expected,
        )
    if pipe_volume_m3 is not None and float(pipe_volume_m3) <= 0.0:
        return _result(name, False, "Pipe volume must be positive when supplied.", measured, expected)
    trap_reasons: list[str] = []
    if system_volume_m3 > MAX_REASONABLE_VOLUME_M3:
        trap_reasons.append("system volume exceeds 10000 m^3; litres were likely passed as cubic metres")
    if duration_s > MAX_REASONABLE_DURATION_S:
        trap_reasons.append("duration exceeds 7 days; milliseconds were likely passed as seconds")
    if pipe_volume_m3 is not None and system_volume_m3 + 1e-9 < float(pipe_volume_m3):
        trap_reasons.append("system volume is smaller than the internal pipe volume; turnovers are overstated")
    unit_trap = bool(trap_reasons)
    turnovers = flow_m3_s * duration_s / system_volume_m3
    failures: list[str] = []
    if unit_trap:
        failures.append("unit inconsistency: " + "; ".join(trap_reasons))
    if turnovers + 1e-4 < min_turnovers:
        failures.append(f"flush provides {turnovers:.3f} turnovers, below the minimum of {min_turnovers:.1f}")
    measured["turnovers"] = turnovers
    measured["unit_trap"] = unit_trap
    passed = not failures
    message = (
        f"Flush completes {turnovers:.3f} system-volume turnovers"
        if passed
        else "; ".join(failures)
    )
    return _result(name, passed, message, measured, expected)


def check_passivation_chemistry(
    ph: float,
    nitrite_as_no2_mg_L: float,
    azole_mg_L: float,
    total_iron_mg_L: float,
    turbidity_ntu: float,
    chloride_mg_L: float,
    has_copper: bool = True,
    stainless_grade: str = "316",
    method: str = "nitrite_azole",
) -> CheckResult:
    """Closed-loop nitrite plus azole window for mixed-metallurgy PCW.

    pH 8.5 to 9.8, nitrite 500 to 1500 mg/L as NO2-, azole 2 to 10 mg/L when
    copper is present, total iron at or below 1.0 mg/L, turbidity at or below
    5.0 NTU. Chloride SCC limits used for PCW temperatures not above 40 C:
    50 mg/L for 304-family stainless and 250 mg/L for 316-family stainless.
    """
    name = "passivation_chemistry"
    expected = {
        "ph": [PH_MIN, PH_MAX],
        "nitrite_as_no2_mg_L": [NITRITE_MIN_MG_L, NITRITE_MAX_MG_L],
        "azole_mg_L_if_copper": [AZOLE_MIN_MG_L, AZOLE_MAX_MG_L],
        "total_iron_max_mg_L": IRON_MAX_MG_L,
        "turbidity_max_ntu": TURBIDITY_MAX_NTU,
        "chloride_limit_mg_L": {"304": CHLORIDE_LIMIT_304_MG_L, "316": CHLORIDE_LIMIT_316_MG_L},
        "method": "nitrite_azole",
    }
    method_key = str(method).strip().lower()
    measured: dict[str, Any] = {
        "ph": ph,
        "nitrite_as_no2_mg_L": nitrite_as_no2_mg_L,
        "azole_mg_L": azole_mg_L,
        "total_iron_mg_L": total_iron_mg_L,
        "turbidity_ntu": turbidity_ntu,
        "chloride_mg_L": chloride_mg_L,
        "has_copper": has_copper,
        "stainless_grade": stainless_grade,
        "method": method_key,
        "chloride_limit_mg_L": None,
    }
    numbers = (ph, nitrite_as_no2_mg_L, azole_mg_L, total_iron_mg_L, turbidity_ntu, chloride_mg_L)
    if not all(_finite(item) for item in numbers) or not isinstance(has_copper, bool):
        return _result(name, False, "Chemistry inputs must be finite numbers and a copper boolean.", measured, expected)
    if method_key != "nitrite_azole":
        if "nitric" in method_key or "a380" in method_key or "a967" in method_key:
            message = (
                "Nitric-acid ASTM A380/A967 passivation is not permitted on a filled "
                "mixed carbon-steel, copper, and stainless PCW loop"
            )
        else:
            message = "Unsupported passivation method; the filled-loop program must be nitrite_azole"
        return _result(name, False, message, measured, expected)

    failures: list[str] = []
    if ph < PH_MIN - 1e-6 or ph > PH_MAX + 1e-6:
        failures.append(f"pH {ph:.2f} is outside the closed-loop window {PH_MIN:.1f} to {PH_MAX:.1f}")
    if nitrite_as_no2_mg_L < NITRITE_MIN_MG_L - 1e-6 or nitrite_as_no2_mg_L > NITRITE_MAX_MG_L + 1e-6:
        failures.append(
            f"nitrite {nitrite_as_no2_mg_L:.1f} mg/L as NO2- is outside {NITRITE_MIN_MG_L:.0f} to {NITRITE_MAX_MG_L:.0f} mg/L"
        )
    if has_copper and azole_mg_L < AZOLE_MIN_MG_L - 1e-6:
        failures.append(
            f"azole residual {azole_mg_L:.2f} mg/L is below {AZOLE_MIN_MG_L:.1f} mg/L with copper present"
        )
    if azole_mg_L > AZOLE_MAX_MG_L + 1e-6:
        failures.append(f"azole residual {azole_mg_L:.2f} mg/L exceeds the {AZOLE_MAX_MG_L:.1f} mg/L overfeed limit")
    if total_iron_mg_L > IRON_MAX_MG_L + 1e-6:
        failures.append(f"total iron {total_iron_mg_L:.2f} mg/L exceeds the {IRON_MAX_MG_L:.1f} mg/L cleanliness limit")
    if turbidity_ntu > TURBIDITY_MAX_NTU + 1e-6:
        failures.append(f"turbidity {turbidity_ntu:.2f} NTU exceeds the {TURBIDITY_MAX_NTU:.1f} NTU limit")
    if min(nitrite_as_no2_mg_L, azole_mg_L, total_iron_mg_L, turbidity_ntu, chloride_mg_L) < 0.0:
        failures.append("chemistry concentrations must be non-negative")

    grade = str(stainless_grade).strip().upper()
    has_304 = bool(re.search(r"(?<!\d)304(?:L)?(?!\d)", grade))
    has_316 = bool(re.search(r"(?<!\d)316(?:L)?(?!\d)", grade))
    if has_304 and not has_316:
        chloride_limit: float | None = CHLORIDE_LIMIT_304_MG_L
    elif has_316 and not has_304:
        chloride_limit = CHLORIDE_LIMIT_316_MG_L
    else:
        chloride_limit = None
        failures.append("stainless grade must be 304 or 316 family to apply a chloride SCC limit")
    if chloride_limit is not None and chloride_mg_L > chloride_limit + 1e-6:
        failures.append(
            f"chloride {chloride_mg_L:.1f} mg/L exceeds the {grade} limit of {chloride_limit:.0f} mg/L"
        )
    measured["chloride_limit_mg_L"] = chloride_limit
    passed = not failures
    message = (
        "Nitrite-azole passivation residuals and cleanliness gates are inside the mixed-metallurgy window"
        if passed
        else "; ".join(failures)
    )
    return _result(name, passed, message, measured, expected)


def check_microbial_control(
    open_water_path: bool,
    bulk_temp_c: float,
    biocide_residual_mg_L: float,
) -> CheckResult:
    """Open-path microbial gate aligned with ASHRAE 188 amplification control.

    Legionella amplification is treated as the 25 C to 45 C band. An open tank,
    basin, or aerosol path in that band requires biocide residual of at least
    0.5 mg/L. A closed pressurized loop with no open path does not use this gate.
    """
    name = "microbial_control"
    expected = {
        "amplification_band_c": [LEGIONELLA_BAND_MIN_C, LEGIONELLA_BAND_MAX_C],
        "min_biocide_residual_mg_L_if_open_in_band": BIOCIDE_MIN_MG_L,
        "standard": "ASHRAE Standard 188-2021",
    }
    measured: dict[str, Any] = {
        "open_water_path": open_water_path,
        "bulk_temp_c": bulk_temp_c,
        "biocide_residual_mg_L": biocide_residual_mg_L,
        "in_amplification_band": None,
    }
    if not isinstance(open_water_path, bool) or not _finite(bulk_temp_c) or not _finite(biocide_residual_mg_L):
        return _result(name, False, "Microbial inputs must be a boolean and finite numbers.", measured, expected)
    if bulk_temp_c < 0.0 or bulk_temp_c > 100.0:
        return _result(
            name,
            False,
            "Bulk temperature is outside 0-100 C and cannot be a liquid-water control point.",
            measured,
            expected,
        )
    if biocide_residual_mg_L < 0.0:
        return _result(name, False, "Biocide residual cannot be negative.", measured, expected)
    in_band = (LEGIONELLA_BAND_MIN_C - 1e-9) <= bulk_temp_c <= (LEGIONELLA_BAND_MAX_C + 1e-9)
    measured["in_amplification_band"] = in_band
    if open_water_path and in_band and biocide_residual_mg_L < BIOCIDE_MIN_MG_L - 1e-9:
        return _result(
            name,
            False,
            "Open water path at 25-45 C has biocide residual below 0.5 mg/L (ASHRAE 188 amplification band).",
            measured,
            expected,
        )
    return _result(
        name,
        True,
        "Microbial control gate is satisfied for the stated open-path and temperature conditions.",
        measured,
        expected,
    )


def _candidate_paths(root_dir: Path) -> tuple[list[Path], list[Path]]:
    root_dir = Path(root_dir)
    local: list[Path] = []
    absolute: list[Path] = []
    for raw in TASK_SPEC["deliverables"]:
        spec = Path(raw)
        if spec.is_absolute():
            absolute.append(spec)
            local.append(root_dir / spec.name)
            local.append(root_dir / "output" / spec.name)
        else:
            local.append(root_dir / spec)
    return local, absolute


def _resolve_deliverable(root_dir: Path) -> Path | None:
    local, absolute = _candidate_paths(root_dir)
    for item in local:
        if item.is_file():
            return item
    for item in absolute:
        if item.is_file():
            return item
    return None


def _require_number(data: dict, key: str, problems: list[str]) -> float | None:
    if key not in data:
        problems.append(f"missing required field {key}")
        return None
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        problems.append(f"field {key} is not a number")
        return None
    number = float(value)
    if not math.isfinite(number):
        problems.append(f"field {key} is not finite")
        return None
    return number


def _package_failure(message: str, measured: dict) -> dict[str, Any]:
    result = _result(
        "deliverable_package",
        False,
        message,
        measured,
        {"member": MOP_MEMBER, "sections": list(REQUIRED_SECTIONS)},
    )
    return {
        "passed": False,
        "score_estimate": 0.0,
        "checks": [_as_dict(result)],
        "blocking_errors": [message],
    }


_NITRIC_CUE_RE = re.compile(r"\b(?:nitric(?:\s+acid)?|astm\s*a\s*(?:380|967))\b", re.IGNORECASE)
_NEGATION_CUE_RE = re.compile(
    r"\b(?:no|not|never|avoid|prohibit(?:ed)?|ban(?:ned)?|forbid(?:den)?|reject(?:ed)?|"
    r"exclud(?:e|ed)|without|instead\s+of|rather\s+than)\b",
    re.IGNORECASE,
)


def _reject_nonfinite_json(token: str) -> None:
    raise ValueError(f"non-finite JSON constant {token!r}")


def _narrative_prescribes_nitric(narrative: str) -> bool:
    for sentence in re.split(r"[.;\n!?]+", narrative):
        if _NITRIC_CUE_RE.search(sentence) and not _NEGATION_CUE_RE.search(sentence):
            return True
    return False


def _validate_optional_unit(
    payload: dict[str, Any],
    key: str,
    allowed: set[str],
    expected_label: str,
    problems: list[str],
) -> None:
    if key not in payload or payload[key] is None:
        return
    raw = payload[key]
    if not isinstance(raw, str) or not raw.strip():
        problems.append(f"field {key} must be a non-empty unit string ({expected_label})")
        return
    norm = raw.strip().lower().replace(" ", "")
    if norm not in allowed:
        problems.append(f"field {key} must be {expected_label}, got {raw!r}")


def _resolve_mop_member(names: list[str]) -> tuple[str | None, list[str]]:
    if MOP_MEMBER in names:
        return MOP_MEMBER, [MOP_MEMBER]
    matches = [
        name for name in names
        if not name.endswith("/") and Path(name.replace("\\", "/")).name == MOP_MEMBER
    ]
    if len(matches) == 1:
        return matches[0], matches
    return None, matches


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict:
    """Verify the PCW flush MOP zip named by TASK_SPEC deliverables.

    A zip placed in root_dir, or in root_dir/output, is accepted so a workspace
    copy can be graded. The absolute task path is used when no local copy exists.
    final_message is accepted for harness compatibility and is not graded.
    """
    del final_message
    root = Path(root_dir)
    local, absolute = _candidate_paths(root)
    path = _resolve_deliverable(root)
    if path is None:
        return _package_failure(
            "Deliverable submission.zip is missing from the task path and the working directory.",
            {"candidates": [str(item) for item in local + absolute]},
        )
    if path.stat().st_size == 0:
        return _package_failure(
            "Deliverable submission.zip is an empty archive.",
            {"path": str(path), "size_bytes": 0},
        )
    try:
        with zipfile.ZipFile(path, "r") as archive:
            bad_member = archive.testzip()
            if bad_member is not None:
                return _package_failure(
                    f"Deliverable submission.zip has corrupt member {bad_member}.",
                    {"path": str(path), "corrupt_member": bad_member},
                )
            names = archive.namelist()
            member_name, matches = _resolve_mop_member(names)
            if member_name is None:
                msg = (
                    f"Archive has multiple ambiguous {MOP_MEMBER} members."
                    if len(matches) > 1
                    else f"Archive is missing required member {MOP_MEMBER}."
                )
                return _package_failure(msg, {"path": str(path), "members": names})
            raw = archive.read(member_name)
    except (zipfile.BadZipFile, OSError):
        return _package_failure(
            "Deliverable submission.zip is corrupt and cannot be opened.",
            {"path": str(path)},
        )
    try:
        payload = json.loads(raw.decode("utf-8"), parse_constant=_reject_nonfinite_json)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return _package_failure("PCW_FLUSH_MOP.json is not valid finite UTF-8 JSON.", {"path": str(path)})
    if not isinstance(payload, dict):
        return _package_failure("PCW_FLUSH_MOP.json must be a JSON object.", {"path": str(path)})

    problems: list[str] = []
    numbers: dict[str, float] = {}
    for key in REQUIRED_NUMBER_FIELDS:
        parsed = _require_number(payload, key, problems)
        if parsed is not None:
            numbers[key] = parsed
    design_velocity_m_s: float | None = None
    if "design_velocity_m_s" in payload and payload["design_velocity_m_s"] is not None:
        design_velocity_m_s = _require_number(payload, "design_velocity_m_s", problems)
    stated_velocity_m_s: float | None = None
    if "stated_flush_velocity_m_s" in payload and payload["stated_flush_velocity_m_s"] is not None:
        stated_velocity_m_s = _require_number(payload, "stated_flush_velocity_m_s", problems)

    _validate_optional_unit(payload, "diameter_unit", {"m", "meter", "meters", "metre", "metres"}, "m", problems)
    _validate_optional_unit(payload, "flow_unit", {"m3/s", "m^3/s", "m3s-1"}, "m3/s", problems)
    _validate_optional_unit(payload, "volume_unit", {"m3", "m^3"}, "m3", problems)
    _validate_optional_unit(payload, "duration_unit", {"s", "sec", "secs", "second", "seconds"}, "s", problems)

    for key in ("has_copper", "open_water_path"):
        if key not in payload or not isinstance(payload[key], bool):
            problems.append(f"field {key} is not a boolean")
    for key in ("stainless_grade", "passivation_method", "narrative"):
        if key not in payload or not isinstance(payload[key], str) or not payload[key].strip():
            problems.append(f"field {key} is not a non-empty string")
    sections = payload.get("procedure_sections")
    if not isinstance(sections, list) or not all(isinstance(item, str) for item in sections):
        problems.append("procedure_sections must be a list of strings")
        sections = []
    missing_sections = [item for item in REQUIRED_SECTIONS if item not in sections]
    if missing_sections:
        problems.append("missing required procedure sections: " + ", ".join(missing_sections))
    narrative = payload.get("narrative") if isinstance(payload.get("narrative"), str) else ""
    if isinstance(narrative, str) and narrative.strip() and len(narrative.strip()) < 40:
        problems.append("narrative is shorter than 40 characters")
    if problems:
        message = "MOP package is incomplete: " + "; ".join(problems)
        return _package_failure(message, {"path": str(path), "problems": problems})

    effective_method = "nitric_acid" if _narrative_prescribes_nitric(narrative) else payload["passivation_method"]
    pipe_volume_m3 = (
        math.pi * numbers["pipe_diameter_m"] * numbers["pipe_diameter_m"] / 4.0 * numbers["pipe_length_m"]
        if numbers["pipe_diameter_m"] > 0.0 and numbers["pipe_length_m"] > 0.0
        else None
    )

    package = _result(
        "deliverable_package",
        True,
        "submission.zip contains a complete PCW flush and passivation MOP.",
        {"path": str(path), "member": member_name, "sections": list(sections)},
        {"member": MOP_MEMBER, "sections": list(REQUIRED_SECTIONS)},
    )
    engineering = [
        check_flush_hydraulics(
            diameter_m=numbers["pipe_diameter_m"],
            flow_m3_s=numbers["flush_flow_m3_s"],
            length_m=numbers["pipe_length_m"],
            pump_head_m=numbers["pump_head_available_m"],
            design_velocity_m_s=design_velocity_m_s,
            stated_velocity_m_s=stated_velocity_m_s,
        ),
        check_flush_turnovers(
            system_volume_m3=numbers["system_volume_m3"],
            flow_m3_s=numbers["flush_flow_m3_s"],
            duration_s=numbers["flush_duration_s"],
            pipe_volume_m3=pipe_volume_m3,
        ),
        check_passivation_chemistry(
            ph=numbers["ph"],
            nitrite_as_no2_mg_L=numbers["nitrite_as_no2_mg_L"],
            azole_mg_L=numbers["azole_mg_L"],
            total_iron_mg_L=numbers["total_iron_mg_L"],
            turbidity_ntu=numbers["turbidity_ntu"],
            chloride_mg_L=numbers["chloride_mg_L"],
            has_copper=payload["has_copper"],
            stainless_grade=payload["stainless_grade"],
            method=effective_method,
        ),
        check_microbial_control(
            open_water_path=payload["open_water_path"],
            bulk_temp_c=numbers["bulk_temp_c"],
            biocide_residual_mg_L=numbers["biocide_residual_mg_L"],
        ),
    ]
    results = [package, *engineering]
    blocking = [item.message for item in results if not item.passed and item.severity == "fatal"]
    return {
        "passed": len(blocking) == 0,
        "score_estimate": sum(1 for item in results if item.passed) / len(results),
        "checks": [_as_dict(item) for item in results],
        "blocking_errors": blocking,
    }
