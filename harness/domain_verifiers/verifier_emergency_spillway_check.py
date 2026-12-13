# SPDX-License-Identifier: Apache-2.0
"""Plan-check verifier for an emergency spillway.

US customary lengths are feet, discharges are cubic feet per second, and
velocities are feet per second. SI lengths are metres and discharges are
cubic metres per second. Residual freeboard criteria are stored in feet.

Broad-crested weir (USBR Design of Small Dams; USACE EM 1110-2-1603):
    Le = L - 2 * (N * Kp + Ka) * H
    Q  = C * Le * H ** 1.5
    C_US = 3.09 for feet and cfs.
    C_SI = C_US * (ft^3 to m^3) / (ft to m) ** 2.5

Manning exit channel, trapezoidal section, side slope z horizontal to 1 vertical:
    A = y * (b + z * y)
    P = b + 2 * y * sqrt(1 + z * z)
    R = A / P
    Q = (k / n) * A * R ** (2/3) * sqrt(S)
    k = 0.3048 ** (-1/3) in US customary units and 1.0 in SI.

Residual freeboard (USDA NRCS TR-60 default minimum):
    F = Z_settled_dam - Z_routed_maximum_water_surface
    F >= 1.0 ft unless the caller supplies a stricter minimum.
"""

from __future__ import annotations

import json
import math
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

M_PER_FT = 0.3048
CMS_PER_CFS = M_PER_FT ** 3
G_M_S2 = 9.80665
G_FT_S2 = G_M_S2 / M_PER_FT
C_WEIR_US = 3.09
C_WEIR_SI = C_WEIR_US * CMS_PER_CFS / (M_PER_FT ** 2.5)
MANNING_K_SI = 1.0
MANNING_K_US = 1.0 / (M_PER_FT ** (1.0 / 3.0))
US_WEIR_C_RANGE = (2.50, 3.30)
SI_WEIR_C_RANGE = (1.40, 1.85)
APPROACH_HEAD_FRACTION = 0.05
MIN_RESIDUAL_FREEBOARD_FT = 1.0
DISCHARGE_TOLERANCE = 1.0e-4
VELOCITY_TOLERANCE = 1.0e-6
FREEBOARD_TOLERANCE_FT = 1.0e-9

TASK_SPEC: dict[str, Any] = {
    "id": "emergency-spillway-check",
    "title": "Emergency spillway check behind a plan-check comment",
    "domain": "Civil engineering",
    "grading": "rubric",
    "deliverables": [
        "/filesystem/",
        "/app/output/",
        "/app/tools/.apps_data/",
    ],
    "governing_standards": [
        "USACE EM 1110-2-1603 Hydraulic Design of Spillways",
        "USBR Design of Small Dams, 3rd Edition (1987), Chapter 9 Spillways",
        "USDA NRCS Technical Release 60 (TR-60) Earth Dams and Reservoirs",
        "USDA NRCS Conservation Practice Standard Code 378 Pond",
        "USDA NRCS National Engineering Handbook Part 628 Dams, Chapter 50 Earth Spillways",
        "FEMA P-93 Federal Guidelines for Dam Safety",
    ],
    "fatal_traps": [
        "Using Manning k=1.0 with foot-second geometry or k=1.486 with metres, which rescales exit-channel discharge by about 1.486.",
        "Entering a broad-crested coefficient near 1.70 (SI) in a cfs/ft calculation, or near 3.09 (US) in an m3/s calculation.",
        "Measuring weir head from the channel invert, the principal spillway crest, or normal pool instead of from the emergency spillway crest.",
        "Omitting approach velocity head Va^2/(2g) when it exceeds 5 percent of the static head on the crest.",
        "Using gross crest length and ignoring abutment and pier contractions Le = L - 2*(N*Kp+Ka)*H.",
        "Reporting residual freeboard from normal pool, or comparing inch or metre differences with the 1.0 ft TR-60 residual-freeboard minimum without conversion.",
        "Sizing the spillway for peak reservoir inflow instead of routed_outflow through the emergency spillway.",
        "Entering trapezoidal side slopes as V:H when the section formula expects H:V, which corrupts area, velocity, and the erosion check.",
    ],
}

NUMERIC_REPORT_KEYS = (
    "design_discharge_cfs",
    "spillway_capacity_cfs",
    "residual_freeboard_ft",
    "exit_velocity_fps",
)
STRING_REPORT_KEYS = (
    "discharge_basis",
    "max_wse_basis",
)
REQUIRED_REPORT_KEYS = NUMERIC_REPORT_KEYS + STRING_REPORT_KEYS


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: float | None
    expected: float | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fail(
    name: str,
    message: str,
    measured: float | None = None,
    expected: float | None = None,
    severity: str = "fatal",
) -> CheckResult:
    return CheckResult(name, False, severity, message, measured, expected)


_TEXT_NONFINITE_RE = re.compile(
    r"(?i)(?:=|:)\s*[+-]?(?:inf(?:inity)?|nan)(?![A-Za-z0-9_])"
)


class _NonFiniteJsonError(ValueError):
    pass


def _reject_nonfinite_json_constant(token: str) -> None:
    raise _NonFiniteJsonError(f"Non-finite JSON constant {token!r} is not allowed.")


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def manning_unit_constant(unit_system: str) -> float:
    if unit_system == "US":
        return MANNING_K_US
    if unit_system == "SI":
        return MANNING_K_SI
    raise ValueError("unit_system must be US or SI")


def approach_velocity_head(velocity: float, unit_system: str = "US") -> float:
    if not _is_finite_number(velocity):
        raise ValueError("approach velocity must be a finite number")
    if velocity < 0.0:
        raise ValueError("approach velocity cannot be negative")
    gravity = G_FT_S2 if unit_system == "US" else G_M_S2
    if unit_system not in ("US", "SI"):
        raise ValueError("unit_system must be US or SI")
    return velocity * velocity / (2.0 * gravity)


def effective_weir_length(
    length: float,
    head: float,
    k_a: float = 0.10,
    n_piers: int = 0,
    k_p: float = 0.01,
) -> float:
    """Contracted crest length. Length and head must share one unit system."""
    if not (_is_finite_number(length) and _is_finite_number(head) and _is_finite_number(k_a) and _is_finite_number(k_p)):
        raise ValueError("weir geometry parameters must be finite numbers")
    if isinstance(n_piers, bool) or not _is_finite_number(n_piers) or not float(n_piers).is_integer() or int(n_piers) < 0:
        raise ValueError("n_piers must be a non-negative integer")
    return length - 2.0 * (int(n_piers) * k_p + k_a) * head


def weir_discharge(
    length: float,
    head: float,
    unit_system: str = "US",
    discharge_coefficient: float | None = None,
    k_a: float = 0.10,
    n_piers: int = 0,
    k_p: float = 0.01,
) -> float:
    """Broad-crested discharge. US returns cfs; SI returns m3/s."""
    if unit_system not in ("US", "SI"):
        raise ValueError("unit_system must be US or SI")
    if not (_is_finite_number(length) and _is_finite_number(head)):
        raise ValueError("crest length and head must be finite numbers")
    if length <= 0.0 or head <= 0.0:
        raise ValueError("crest length and head must be positive")
    coefficient = C_WEIR_US if unit_system == "US" else C_WEIR_SI
    if discharge_coefficient is not None:
        if not _is_finite_number(discharge_coefficient) or float(discharge_coefficient) <= 0.0:
            raise ValueError("discharge_coefficient must be a finite positive number")
        coefficient = float(discharge_coefficient)
    crest_length = effective_weir_length(length, head, k_a, n_piers, k_p)
    if crest_length <= 0.0:
        raise ValueError("effective crest length is non-positive")
    return coefficient * crest_length * head ** 1.5


def check_broad_crested_weir_capacity(
    length: float,
    static_head: float,
    required_discharge: float,
    unit_system: str = "US",
    discharge_coefficient: float | None = None,
    approach_velocity: float = 0.0,
    include_approach_head: bool = True,
    head_datum: str = "crest",
    k_a: float = 0.10,
    n_piers: int = 0,
    k_p: float = 0.01,
) -> CheckResult:
    """Capacity of a contracted broad-crested emergency spillway crest."""
    name = "broad_crested_weir_capacity"
    if unit_system not in ("US", "SI"):
        return _fail(name, "unit_system must be US or SI")
    if head_datum != "crest":
        return _fail(
            name,
            "Weir head must be measured above the emergency spillway crest, not from the invert or another datum.",
        )
    if not (
        _is_finite_number(length)
        and _is_finite_number(static_head)
        and _is_finite_number(required_discharge)
        and _is_finite_number(approach_velocity)
        and _is_finite_number(k_a)
        and _is_finite_number(k_p)
    ):
        return _fail(name, "Weir inputs must be finite numbers.")
    if isinstance(n_piers, bool) or not _is_finite_number(n_piers) or not float(n_piers).is_integer() or int(n_piers) < 0:
        return _fail(name, "Pier count must be a non-negative integer.")
    if length <= 0.0 or static_head <= 0.0 or required_discharge <= 0.0 or approach_velocity < 0.0:
        return _fail(
            name,
            "Crest length, static head, and required discharge must be positive.",
            measured=static_head,
            expected=required_discharge,
        )
    if discharge_coefficient is None:
        coefficient = C_WEIR_US if unit_system == "US" else C_WEIR_SI
    else:
        if not _is_finite_number(discharge_coefficient):
            return _fail(name, "Weir coefficient must be a finite number.")
        coefficient = float(discharge_coefficient)
        low, high = US_WEIR_C_RANGE if unit_system == "US" else SI_WEIR_C_RANGE
        if not (low <= coefficient <= high):
            canonical = C_WEIR_US if unit_system == "US" else C_WEIR_SI
            return _fail(
                name,
                "Weir coefficient is outside the band for the stated unit system.",
                measured=coefficient,
                expected=canonical,
            )
    velocity_head = approach_velocity_head(approach_velocity, unit_system)
    material_limit = APPROACH_HEAD_FRACTION * static_head
    if (not include_approach_head) and velocity_head > material_limit:
        return _fail(
            name,
            "Approach velocity head exceeds 5 percent of static head and was omitted.",
            measured=velocity_head,
            expected=material_limit,
        )
    total_head = static_head + (velocity_head if include_approach_head else 0.0)
    try:
        discharge = weir_discharge(
            length,
            total_head,
            unit_system,
            coefficient,
            k_a,
            n_piers,
            k_p,
        )
    except ValueError as exc:
        return _fail(name, str(exc), measured=total_head, expected=required_discharge)
    passed = discharge + DISCHARGE_TOLERANCE >= required_discharge
    unit_label = "cfs" if unit_system == "US" else "m3/s"
    message = (
        f"Broad-crested capacity is {discharge:.6f} {unit_label} at total head {total_head:.6f}."
    )
    if not passed:
        message = message + " Capacity is below the required routed discharge."
    return CheckResult(
        name,
        passed,
        "info" if passed else "major",
        message,
        discharge,
        required_discharge,
    )


def exit_channel_hydraulics(
    bottom_width: float,
    depth: float,
    side_slope: float,
    manning_n: float,
    bed_slope: float,
    unit_system: str = "US",
    manning_k: float | None = None,
) -> dict[str, float]:
    """Normal-depth trapezoidal hydraulics. side_slope is horizontal over vertical."""
    if unit_system not in ("US", "SI"):
        raise ValueError("unit_system must be US or SI")
    if not all(_is_finite_number(v) for v in (bottom_width, depth, side_slope, manning_n, bed_slope)):
        raise ValueError("channel geometry, roughness, and bed slope must be finite numbers")
    if bottom_width <= 0.0 or depth <= 0.0 or side_slope < 0.0 or manning_n <= 0.0 or bed_slope <= 0.0:
        raise ValueError("width, depth, n, and bed slope must be positive")
    if manning_k is not None:
        if not _is_finite_number(manning_k) or float(manning_k) <= 0.0:
            raise ValueError("manning_k must be a finite positive number")
        k_value = float(manning_k)
    else:
        k_value = manning_unit_constant(unit_system)
    area = depth * (bottom_width + side_slope * depth)
    wetted = bottom_width + 2.0 * depth * math.sqrt(1.0 + side_slope * side_slope)
    top_width = bottom_width + 2.0 * side_slope * depth
    if area <= 0.0 or wetted <= 0.0 or top_width <= 0.0:
        raise ValueError("channel section is degenerate")
    radius = area / wetted
    discharge = (k_value / manning_n) * area * radius ** (2.0 / 3.0) * math.sqrt(bed_slope)
    velocity = discharge / area
    gravity = G_FT_S2 if unit_system == "US" else G_M_S2
    froude = velocity / math.sqrt(gravity * (area / top_width))
    if not (math.isfinite(discharge) and math.isfinite(velocity) and math.isfinite(froude)):
        raise ValueError("channel hydraulics produced non-finite values")
    return {
        "area": area,
        "wetted_perimeter": wetted,
        "hydraulic_radius": radius,
        "top_width": top_width,
        "discharge": discharge,
        "velocity": velocity,
        "froude": froude,
        "manning_k": k_value,
    }


def check_exit_channel_manning(
    bottom_width: float,
    depth: float,
    side_slope: float,
    manning_n: float,
    slope: float,
    required_discharge: float,
    v_allowable: float,
    unit_system: str = "US",
    manning_k_override: float | None = None,
    side_slope_basis: str = "H:V",
) -> CheckResult:
    """Exit-channel capacity and permissible-velocity plan check."""
    name = "exit_channel_manning"
    if side_slope_basis != "H:V":
        return _fail(
            name,
            "Side slope must be supplied as horizontal:vertical. V:H inverts the trapezoid area.",
        )
    if unit_system not in ("US", "SI"):
        return _fail(name, "unit_system must be US or SI")
    if not all(
        _is_finite_number(v)
        for v in (bottom_width, depth, side_slope, manning_n, slope, required_discharge, v_allowable)
    ):
        return _fail(name, "Channel geometry, discharge, and allowable velocity must be finite numbers.")
    canonical_k = manning_unit_constant(unit_system)
    if manning_k_override is None:
        k_value = canonical_k
    else:
        if not _is_finite_number(manning_k_override):
            return _fail(name, "Manning unit constant override must be a finite number.")
        k_value = float(manning_k_override)
    if abs(k_value - canonical_k) > 0.01 * canonical_k:
        return _fail(
            name,
            "Manning unit constant does not match the stated unit system.",
            measured=k_value,
            expected=canonical_k,
        )
    if (
        bottom_width <= 0.0
        or depth <= 0.0
        or side_slope < 0.0
        or manning_n <= 0.0
        or slope <= 0.0
        or required_discharge <= 0.0
        or v_allowable <= 0.0
    ):
        return _fail(name, "Channel geometry, discharge, and allowable velocity must be positive.")
    try:
        hydraulics = exit_channel_hydraulics(
            bottom_width,
            depth,
            side_slope,
            manning_n,
            slope,
            unit_system,
            k_value,
        )
    except ValueError as exc:
        return _fail(name, str(exc))
    velocity = hydraulics["velocity"]
    discharge = hydraulics["discharge"]
    if velocity > v_allowable + VELOCITY_TOLERANCE:
        return CheckResult(
            name,
            False,
            "major",
            f"Exit velocity {velocity:.6f} exceeds the lining limit; Froude number is {hydraulics['froude']:.6f}.",
            velocity,
            v_allowable,
        )
    passed = discharge + DISCHARGE_TOLERANCE >= required_discharge
    message = (
        f"Exit channel conveys {discharge:.6f} at velocity {velocity:.6f} and Froude {hydraulics['froude']:.6f}."
    )
    if not passed:
        message = message + " Conveyance is below the required routed discharge."
    return CheckResult(
        name,
        passed,
        "info" if passed else "major",
        message,
        discharge,
        required_discharge,
    )


def _length_to_feet(value: float, elevation_units: str) -> float:
    if elevation_units == "ft":
        return value
    if elevation_units == "m":
        return value / M_PER_FT
    raise ValueError("elevation units must be ft or m so the 1 ft freeboard criterion is not misapplied")


def check_residual_freeboard(
    dam_crest_elev: float,
    max_wse_elev: float,
    spillway_crest_elev: float,
    min_residual_ft: float = MIN_RESIDUAL_FREEBOARD_FT,
    elevation_units: str = "ft",
    wse_basis: str = "routed_maximum",
    reported_head: float | None = None,
    head_tolerance_ft: float = 0.05,
) -> CheckResult:
    """Residual freeboard from the routed maximum water surface to the settled dam crest."""
    name = "residual_freeboard"
    if wse_basis != "routed_maximum":
        return _fail(
            name,
            "Water-surface basis must be routed_maximum. Normal pool is not the emergency design surface.",
        )
    if not all(
        _is_finite_number(v)
        for v in (dam_crest_elev, max_wse_elev, spillway_crest_elev, min_residual_ft, head_tolerance_ft)
    ):
        return _fail(name, "Elevation and freeboard parameters must be finite numbers.")
    if reported_head is not None and not _is_finite_number(reported_head):
        return _fail(name, "Reported head must be a finite number.")
    if min_residual_ft <= 0.0 or head_tolerance_ft < 0.0:
        return _fail(name, "Freeboard criterion must be positive.")
    try:
        dam_ft = _length_to_feet(dam_crest_elev, elevation_units)
        wse_ft = _length_to_feet(max_wse_elev, elevation_units)
        crest_ft = _length_to_feet(spillway_crest_elev, elevation_units)
        reported_ft = None if reported_head is None else _length_to_feet(reported_head, elevation_units)
    except ValueError as exc:
        return _fail(name, str(exc))
    if crest_ft >= dam_ft:
        return _fail(
            name,
            "Emergency spillway crest is at or above the settled top of dam.",
            measured=dam_ft - crest_ft,
            expected=min_residual_ft,
        )
    design_head = wse_ft - crest_ft
    residual = dam_ft - wse_ft
    if design_head <= 0.0:
        return _fail(
            name,
            "Routed maximum water surface is not above the emergency spillway crest.",
            measured=design_head,
            expected=head_tolerance_ft,
        )
    if reported_ft is not None and abs(reported_ft - design_head) > head_tolerance_ft:
        return _fail(
            name,
            "Reported weir head does not match the elevation difference from crest to routed maximum water surface.",
            measured=design_head,
            expected=reported_ft,
        )
    passed = residual + FREEBOARD_TOLERANCE_FT >= min_residual_ft
    message = f"Residual freeboard is {residual:.6f} ft and design head is {design_head:.6f} ft."
    if not passed:
        message = message + " Residual freeboard is below the TR-60 minimum."
    return CheckResult(
        name,
        passed,
        "info" if passed else "major",
        message,
        residual,
        min_residual_ft,
    )


def _relative_deliverable(spec: str) -> Path:
    return Path(spec.strip().strip("/"))


def _zip_has_prefix(names: list[str], relative: Path) -> bool:
    prefix = relative.as_posix().strip("/")
    if prefix == "":
        return False
    for name in names:
        normalized = name.strip("/")
        if normalized == prefix or normalized.startswith(prefix + "/"):
            return True
    return False


def _basis_float(basis: dict[str, Any], key: str) -> float:
    value = basis.get(key)
    if not _is_finite_number(value):
        raise ValueError(f"hydraulic_basis.{key} must be a finite number")
    return float(value)


def _basis_float_default(basis: dict[str, Any], key: str, default: float) -> float:
    if key not in basis or basis[key] is None:
        return default
    return _basis_float(basis, key)


def _basis_int_default(basis: dict[str, Any], key: str, default: int) -> int:
    if key not in basis or basis[key] is None:
        return default
    val = _basis_float(basis, key)
    if not val.is_integer() or int(val) < 0:
        raise ValueError(f"hydraulic_basis.{key} must be a non-negative integer")
    return int(val)


def check_report_hydraulics(report: dict[str, Any]) -> list[CheckResult]:
    """Bind reported cfs, fps, and freeboard to the weir, Manning, and elevation formulas."""
    name = "hydraulic_basis"
    basis = report.get("hydraulic_basis")
    if not isinstance(basis, dict):
        return [_fail(name, "hydraulic_basis object is required")]
    unit_system = str(basis.get("unit_system") or "")
    if unit_system not in ("US", "SI"):
        return [_fail(name, "unit_system must be US or SI")]
    raw_include = basis.get("include_approach_head", True)
    if raw_include is None:
        include_approach_head = True
    elif isinstance(raw_include, bool):
        include_approach_head = raw_include
    else:
        return [_fail(name, "hydraulic_basis.include_approach_head must be a boolean")]
    try:
        discharge_coefficient = (
            None if basis.get("discharge_coefficient") is None else _basis_float(basis, "discharge_coefficient")
        )
        manning_k = None if basis.get("manning_k") is None else _basis_float(basis, "manning_k")
        reported_head = None if basis.get("reported_head") is None else _basis_float(basis, "reported_head")
        demand_cfs = _basis_float(report, "design_discharge_cfs")
        required_q = demand_cfs if unit_system == "US" else demand_cfs * CMS_PER_CFS
        bottom_width = _basis_float(basis, "bottom_width")
        depth = _basis_float(basis, "depth")
        side_slope = _basis_float(basis, "side_slope")
        manning_n = _basis_float(basis, "manning_n")
        bed_slope = _basis_float(basis, "bed_slope")
        v_allowable = _basis_float(basis, "v_allowable")
        dam_crest_elev = _basis_float(basis, "dam_crest_elev")
        max_wse_elev = _basis_float(basis, "max_wse_elev")
        spillway_crest_elev = _basis_float(basis, "spillway_crest_elev")
        weir = check_broad_crested_weir_capacity(
            length=_basis_float(basis, "weir_length"),
            static_head=_basis_float(basis, "static_head"),
            required_discharge=required_q,
            unit_system=unit_system,
            discharge_coefficient=discharge_coefficient,
            approach_velocity=_basis_float_default(basis, "approach_velocity", 0.0),
            include_approach_head=include_approach_head,
            head_datum=str(basis.get("head_datum") or "crest"),
            k_a=_basis_float_default(basis, "k_a", 0.10),
            n_piers=_basis_int_default(basis, "n_piers", 0),
            k_p=_basis_float_default(basis, "k_p", 0.01),
        )
        channel = check_exit_channel_manning(
            bottom_width=bottom_width,
            depth=depth,
            side_slope=side_slope,
            manning_n=manning_n,
            slope=bed_slope,
            required_discharge=required_q,
            v_allowable=v_allowable,
            unit_system=unit_system,
            manning_k_override=manning_k,
            side_slope_basis=str(basis.get("side_slope_basis") or "H:V"),
        )
        freeboard = check_residual_freeboard(
            dam_crest_elev=dam_crest_elev,
            max_wse_elev=max_wse_elev,
            spillway_crest_elev=spillway_crest_elev,
            elevation_units=str(basis.get("elevation_units") or "ft"),
            wse_basis=str(report.get("max_wse_basis") or ""),
            reported_head=reported_head,
        )
    except (TypeError, ValueError) as exc:
        return [_fail(name, str(exc))]

    results = [weir, channel, freeboard]
    if weir.passed and weir.measured is not None:
        capacity_cfs = float(weir.measured) if unit_system == "US" else float(weir.measured) / CMS_PER_CFS
        reported_q = _basis_float(report, "spillway_capacity_cfs")
        match_q = abs(reported_q - capacity_cfs) <= max(DISCHARGE_TOLERANCE, 1e-3 * abs(capacity_cfs))
        results.append(
            CheckResult(
                "report_capacity_formula",
                match_q,
                "fatal" if not match_q else "info",
                "spillway_capacity_cfs must match the broad-crested weir in the stated unit system",
                reported_q,
                capacity_cfs,
            )
        )
    if channel.passed and channel.measured is not None:
        hydraulics = exit_channel_hydraulics(
            bottom_width,
            depth,
            side_slope,
            manning_n,
            bed_slope,
            unit_system,
            manning_k,
        )
        velocity_fps = hydraulics["velocity"] if unit_system == "US" else hydraulics["velocity"] / M_PER_FT
        reported_v = _basis_float(report, "exit_velocity_fps")
        match_v = abs(reported_v - velocity_fps) <= max(1e-3, 1e-3 * abs(velocity_fps))
        results.append(
            CheckResult(
                "report_velocity_formula",
                match_v,
                "fatal" if not match_v else "info",
                "exit_velocity_fps must match Manning velocity for the stated section",
                reported_v,
                velocity_fps,
            )
        )
    if freeboard.passed and freeboard.measured is not None:
        reported_f = _basis_float(report, "residual_freeboard_ft")
        match_f = abs(reported_f - float(freeboard.measured)) <= 1e-3
        results.append(
            CheckResult(
                "report_freeboard_formula",
                match_f,
                "fatal" if not match_f else "info",
                "residual_freeboard_ft must equal settled crest minus routed maximum water surface",
                reported_f,
                float(freeboard.measured),
            )
        )
    return results


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict[str, Any]:
    """Verify the PLE deliverable tree, report numbers, and closing plan-check message.

    score_estimate is the fraction of checks that passed, from 0.0 to 1.0.
    """
    root = Path(root_dir)
    checks: list[dict[str, Any]] = []
    blocking: list[str] = []

    def add(
        name: str,
        passed: bool,
        severity: str,
        message: str,
        measured: float | None = None,
        expected: float | None = None,
    ) -> None:
        checks.append(CheckResult(name, passed, severity, message, measured, expected).as_dict())
        if (not passed) and severity in ("fatal", "major"):
            blocking.append(message)

    if not root.is_dir():
        add("root_exists", False, "fatal", "Root deliverable directory is missing.", 0.0, 1.0)
        return {
            "passed": False,
            "score_estimate": 0.0,
            "checks": checks,
            "blocking_errors": blocking,
        }

    zip_names: list[str] = []
    zip_filesystem_nonempty_count = 0
    for archive_path in sorted(root.glob("*.zip")):
        try:
            with zipfile.ZipFile(archive_path, "r") as archive:
                names = archive.namelist()
                if len(names) == 0:
                    add(
                        "zip_nonempty",
                        False,
                        "fatal",
                        f"Empty archive: {archive_path.name}",
                        0.0,
                        1.0,
                    )
                else:
                    corrupt_member = archive.testzip()
                    if corrupt_member is not None:
                        add(
                            "zip_crc",
                            False,
                            "fatal",
                            f"Corrupt ZIP member: {corrupt_member}",
                            0.0,
                            1.0,
                        )
                    else:
                        add(
                            "zip_readable",
                            True,
                            "info",
                            f"Readable archive {archive_path.name}",
                            float(len(names)),
                            1.0,
                        )
                        zip_names.extend(names)
                        for info in archive.infolist():
                            normalized = info.filename.strip("/")
                            if not info.is_dir() and normalized.startswith("filesystem/") and info.file_size > 0:
                                zip_filesystem_nonempty_count += 1
        except (zipfile.BadZipFile, OSError):
            add(
                "zip_readable",
                False,
                "fatal",
                f"Corrupt or unreadable archive: {archive_path.name}",
                0.0,
                1.0,
            )

    for spec in TASK_SPEC["deliverables"]:
        relative = _relative_deliverable(spec)
        present = (root / relative).is_dir() or _zip_has_prefix(zip_names, relative)
        add(
            f"deliverable:{spec}",
            present,
            "info" if present else "fatal",
            "present" if present else f"Missing deliverable {spec}",
            1.0 if present else 0.0,
            1.0,
        )

    filesystem_dir = root / "filesystem"
    if filesystem_dir.is_dir():
        file_count = 0
        for candidate in filesystem_dir.rglob("*"):
            if candidate.is_file() and candidate.stat().st_size > 0:
                file_count += 1
        total_files = file_count if file_count > 0 else zip_filesystem_nonempty_count
        files_ok = total_files >= 1
        add(
            "filesystem_nonempty",
            files_ok,
            "info" if files_ok else "fatal",
            "filesystem contains plan or calculation files"
            if files_ok
            else "filesystem directory is empty or contains only zero-byte files",
            float(total_files),
            1.0,
        )
    elif zip_filesystem_nonempty_count >= 1:
        add(
            "filesystem_nonempty",
            True,
            "info",
            "filesystem archive entries contain plan or calculation files",
            float(zip_filesystem_nonempty_count),
            1.0,
        )
    else:
        add(
            "filesystem_nonempty",
            False,
            "fatal",
            "Missing filesystem directory",
            0.0,
            1.0,
        )

    report: dict[str, Any] | None = None
    report_path = root / "app" / "output" / "spillway_check.json"
    if report_path.is_file():
        parsed = False
        loaded: Any = None
        try:
            loaded = json.loads(
                report_path.read_text(encoding="utf-8"),
                parse_constant=_reject_nonfinite_json_constant,
            )
            parsed = True
        except (UnicodeDecodeError, OSError, json.JSONDecodeError, _NonFiniteJsonError):
            add("report_json", False, "fatal", "spillway_check.json is corrupt or non-finite", 0.0, 1.0)
        if parsed and isinstance(loaded, dict):
            report = loaded
            add("report_json", True, "info", "Parsed spillway_check.json", 1.0, 1.0)
        elif parsed:
            add("report_json", False, "fatal", "spillway_check.json must be a JSON object", 0.0, 1.0)
    else:
        add("report_json", False, "fatal", "Missing /app/output/spillway_check.json", 0.0, 1.0)

    if report is not None:
        missing = [key for key in REQUIRED_REPORT_KEYS if key not in report]
        if missing:
            add(
                "report_keys",
                False,
                "fatal",
                "Missing report fields: " + ", ".join(missing),
                float(len(REQUIRED_REPORT_KEYS) - len(missing)),
                float(len(REQUIRED_REPORT_KEYS)),
            )
        else:
            add(
                "report_keys",
                True,
                "info",
                "Required report fields present",
                float(len(REQUIRED_REPORT_KEYS)),
                float(len(REQUIRED_REPORT_KEYS)),
            )
            numbers_ok = all(_is_finite_number(report[key]) for key in NUMERIC_REPORT_KEYS)
            add(
                "report_numbers",
                numbers_ok,
                "info" if numbers_ok else "fatal",
                "required numeric fields present" if numbers_ok else "required fields must be finite numbers",
                1.0 if numbers_ok else 0.0,
                1.0,
            )
            if numbers_ok:
                capacity = float(report["spillway_capacity_cfs"])
                demand = float(report["design_discharge_cfs"])
                freeboard = float(report["residual_freeboard_ft"])
                velocity = float(report["exit_velocity_fps"])
                capacity_ok = demand > 0.0 and capacity + DISCHARGE_TOLERANCE >= demand
                add(
                    "report_capacity",
                    capacity_ok,
                    "info" if capacity_ok else "fatal",
                    "capacity covers design discharge"
                    if capacity_ok
                    else "spillway capacity below design discharge",
                    capacity,
                    demand,
                )
                freeboard_ok = freeboard + FREEBOARD_TOLERANCE_FT >= MIN_RESIDUAL_FREEBOARD_FT
                add(
                    "report_freeboard",
                    freeboard_ok,
                    "info" if freeboard_ok else "fatal",
                    "residual freeboard meets 1.0 ft minimum"
                    if freeboard_ok
                    else "residual freeboard below 1.0 ft",
                    freeboard,
                    MIN_RESIDUAL_FREEBOARD_FT,
                )
                velocity_ok = velocity > 0.0
                add(
                    "report_velocity",
                    velocity_ok,
                    "info" if velocity_ok else "fatal",
                    "exit velocity is positive" if velocity_ok else "exit velocity must be positive",
                    velocity,
                    None,
                )
                if "hydraulic_basis" in report:
                    for item in check_report_hydraulics(report):
                        add(
                            item.name,
                            item.passed,
                            "fatal" if not item.passed else "info",
                            item.message,
                            item.measured,
                            item.expected,
                        )
            discharge_basis_ok = report.get("discharge_basis") == "routed_outflow"
            add(
                "report_discharge_basis",
                discharge_basis_ok,
                "info" if discharge_basis_ok else "fatal",
                "design discharge is routed_outflow"
                if discharge_basis_ok
                else "design discharge must be routed_outflow, not peak inflow",
                1.0 if discharge_basis_ok else 0.0,
                1.0,
            )
            wse_basis_ok = report.get("max_wse_basis") == "routed_maximum"
            add(
                "report_wse_basis",
                wse_basis_ok,
                "info" if wse_basis_ok else "fatal",
                "maximum water surface is routed_maximum"
                if wse_basis_ok
                else "maximum water surface must be routed_maximum, not normal pool",
                1.0 if wse_basis_ok else 0.0,
                1.0,
            )

    folded = final_message.lower()
    message_ok = (
        bool(final_message.strip())
        and not _TEXT_NONFINITE_RE.search(final_message)
        and any(character.isdigit() for character in final_message)
        and any(token in folded for token in ("spillway", "freeboard", "discharge", "cfs"))
    )
    add(
        "final_message",
        message_ok,
        "info" if message_ok else "fatal",
        "final message documents a numeric spillway conclusion"
        if message_ok
        else "final_message must state a numeric spillway, freeboard, discharge, or cfs conclusion",
        1.0 if message_ok else 0.0,
        1.0,
    )

    score = (sum(1 for item in checks if item["passed"]) / len(checks)) if checks else 0.0
    return {
        "passed": len(blocking) == 0,
        "score_estimate": score,
        "checks": checks,
        "blocking_errors": blocking,
    }
