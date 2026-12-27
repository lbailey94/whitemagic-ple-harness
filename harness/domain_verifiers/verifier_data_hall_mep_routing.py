# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic checks for clash-free data-hall MEP routing.

US Customary units are stated on each formula. Python 3.11+ stdlib only.
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

TASK_SPEC: dict[str, Any] = {
    "id": "data-hall-mep-routing",
    "title": "Clash-free MEP routing through a data hall",
    "domain": "Mechanical engineering",
    "grading": "checks",
    "deliverables": [
        "/app/files/dc_model__hall_seed000_d000__mep_routing/output/solution.py"
    ],
    "governing_standards": [
        "NFPA 70 (NEC) Article 392 and Chapter 9 Table 8",
        "NFPA 70 210.19(A) Informational Note No. 4 and 215.2(A)(1) Informational Note No. 2 (voltage drop)",
        "ASHRAE TC 9.9 Thermal Guidelines for Data Processing Environments",
        "ASHRAE Handbook—Fundamentals (standard-air factor 1.08)",
        "ASHRAE 90.1 Energy Standard for Sites and Buildings",
        "TIA-942-B Telecommunications Infrastructure Standard for Data Centers",
        "NFPA 75 Standard for the Fire Protection of Information Technology Equipment",
        "ASME B31.9 Building Services Piping",
    ],
    "fatal_traps": [
        "Declaring MEP services clash-free when axis-aligned envelopes overlap or the residual gap is below the required installation clearance",
        "Sizing cable-tray fill on full width times loading depth instead of NEC Table 392.22(A) Column 1 allowable area, (7/6) in² per inch of inside width",
        "Applying the single-phase drop 2·K·I·L to a three-phase feeder instead of √3·K·I·L",
        "Entering metres or mm² into the copper K=12.9 ohm·cmil/ft formula without conversion",
        "Computing data-hall airflow without Q_cfm=(kW·3412)/(1.08·ΔT_°F) or with a non-positive supply-to-return temperature rise",
        "Using nominal pipe size or a bare GPM/area ratio instead of v_fps=0.4085·GPM/d_internal_in²",
        "Accepting an empty, non-Python, or ZIP-masquerading solution.py as a routing deliverable",
        "Letting CHW velocity leave the 2–8 ft/s band or feeder drop exceed the stated percent limit while still accepting the route",
        "Accepting IfcFlowSegment or IfcFlowFitting geometry whose routed length is zero, or a named CRAH consumer the route never reaches",
        "Accepting a non-finite clearance, tray width, voltage, circular-mil area, airflow, or velocity band",
        "Leaving same-service tee or elbow segments untrimmed at centerline intersections so their 3D solids overlap (> 2 mm) in a hard clash",
        "Routing overhead MEP segments or sprinklers below the TIA-942 clear_height minimum (< 2600 mm above finished floor; under-floor/risers with z_min <= floor_z + 1 mm and sprinklers under IfcCovering PredefinedType='CLADDING' are exempt)",
        "Modeling containment roofs as IfcBuildingElementProxy instead of IfcCovering (PredefinedType='CLADDING'), stripping in-aisle sprinklers of their Harbor protecting_panel clear_height exemption",
        "Stacking overhead MEP runs with overlapping XY footprints and < 300 mm vertical access headroom (ANSI/TIA-569-B / TIA-942 tray_stack_headroom)",
    ],
}

_MODEL_DIR = "dc_model__hall_seed000_d000__mep_routing"


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: Any
    expected: Any

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_service_clearance(
    a_low: float,
    a_high: float,
    b_low: float,
    b_high: float,
    min_clearance: float,
    *,
    unit: str = "ft",
) -> CheckResult:
    """Free gap between two occupied 1-D intervals.

    Gap is positive clear space. Overlap is returned as a negative penetration.
    Passes when gap >= min_clearance. A typical stacked data-hall service
    clearance is 0.5 ft (150 mm). ``unit`` is a label only; inputs must already
    share that unit.
    """
    if not all(
        math.isfinite(v) for v in (a_low, a_high, b_low, b_high, min_clearance)
    ):
        return CheckResult(
            name="service_clearance",
            passed=False,
            severity="fatal",
            message=f"Service clearance inputs in {unit} must be finite",
            measured={
                "a_low": float(a_low),
                "a_high": float(a_high),
                "b_low": float(b_low),
                "b_high": float(b_high),
                "min_clearance": float(min_clearance),
            },
            expected={"finite": 1.0},
        )
    if a_high < a_low or b_high < b_low:
        return CheckResult(
            name="service_clearance",
            passed=False,
            severity="fatal",
            message=f"Inverted interval in {unit}: high < low",
            measured={
                "a_low": float(a_low),
                "a_high": float(a_high),
                "b_low": float(b_low),
                "b_high": float(b_high),
            },
            expected={"ordered_intervals": 1.0},
        )
    if min_clearance < 0:
        return CheckResult(
            name="service_clearance",
            passed=False,
            severity="fatal",
            message="Minimum clearance cannot be negative",
            measured={"min_clearance": float(min_clearance)},
            expected={"min_clearance_ge": 0.0},
        )
    if a_high <= b_low:
        gap = b_low - a_high
    elif b_high <= a_low:
        gap = a_low - b_high
    else:
        gap = -(min(a_high, b_high) - max(a_low, b_low))
    passed = gap + 1e-9 >= min_clearance
    return CheckResult(
        name="service_clearance",
        passed=passed,
        severity="info" if passed else "fatal",
        message=(
            f"Clear gap {gap:.4f} {unit} meets minimum {min_clearance:.4f} {unit}"
            if passed
            else f"Clash or tight gap {gap:.4f} {unit} < required {min_clearance:.4f} {unit}"
        ),
        measured={"gap": float(gap)},
        expected={"min_clearance": float(min_clearance)},
    )


def check_cable_tray_fill(inside_width_in: float, cable_area_in2: float) -> CheckResult:
    """NEC Table 392.22(A) Column 1 fill for multiconductor cables smaller than 4/0 AWG.

    Tabulated allowable area follows A_allow_in2 = (7/6) * inside_width_in
    (6 in → 7 in², 12 in → 14 in², 24 in → 28 in², 36 in → 42 in²).
    Passes when cable_area_in2 <= A_allow.
    """
    if not (math.isfinite(inside_width_in) and math.isfinite(cable_area_in2)):
        return CheckResult(
            name="cable_tray_fill_nec392",
            passed=False,
            severity="fatal",
            message="Tray inside width and cable area must be finite",
            measured={
                "inside_width_in": float(inside_width_in),
                "cable_area_in2": float(cable_area_in2),
            },
            expected={"finite": 1.0},
        )
    if inside_width_in <= 0 or cable_area_in2 < 0:
        return CheckResult(
            name="cable_tray_fill_nec392",
            passed=False,
            severity="fatal",
            message="Tray inside width must be positive and cable area cannot be negative",
            measured={
                "inside_width_in": float(inside_width_in),
                "cable_area_in2": float(cable_area_in2),
            },
            expected={"inside_width_in_gt": 0.0},
        )
    allowable = (7.0 / 6.0) * inside_width_in
    ratio = cable_area_in2 / allowable
    passed = cable_area_in2 <= allowable + 1e-9
    return CheckResult(
        name="cable_tray_fill_nec392",
        passed=passed,
        severity="info" if passed else "major",
        message=(
            f"Cable area {cable_area_in2:.3f} in^2 vs NEC Col.1 allowable {allowable:.3f} in^2"
        ),
        measured={
            "cable_area_in2": float(cable_area_in2),
            "allowable_in2": float(allowable),
            "fill_ratio": float(ratio),
        },
        expected={"allowable_in2": float(allowable), "fill_ratio_max": 1.0},
    )


def check_voltage_drop_3ph(
    voltage_ll_v: float,
    current_a: float,
    length_ft: float,
    cmil: float,
    limit_pct: float = 3.0,
    *,
    length_unit: str = "ft",
    area_unit: str = "cmil",
    phases: int = 3,
) -> CheckResult:
    """Three-phase line-to-line voltage drop, uncoated copper at 75 °C.

    V_drop = sqrt(3) * K * I * L / cmil
    with K = 12.9 ohm·cmil/ft (NEC Chapter 9, Table 8).
    drop_pct = 100 * V_drop / V_LL.
    Length must be one-way feet and area circular mils. ``phases`` must be 3
    so the single-phase 2·K·I·L form cannot be substituted silently.
    The default limit is the NEC branch-circuit informational note of 3%.
    """
    if length_unit != "ft" or area_unit != "cmil":
        return CheckResult(
            name="voltage_drop_3ph",
            passed=False,
            severity="fatal",
            message=(
                "Unit trap: K=12.9 requires length_unit='ft' and area_unit='cmil', "
                f"got {length_unit!r} and {area_unit!r}"
            ),
            measured={"accepted_units": 0.0},
            expected={"length_unit": "ft", "area_unit": "cmil"},
        )
    if phases != 3:
        return CheckResult(
            name="voltage_drop_3ph",
            passed=False,
            severity="fatal",
            message="Phase-count trap: use √3 for three-phase, not the single-phase factor 2",
            measured={"phases": float(phases)},
            expected={"phases": 3.0},
        )
    if (
        not all(
            math.isfinite(v)
            for v in (voltage_ll_v, current_a, length_ft, cmil, limit_pct)
        )
        or voltage_ll_v <= 0
        or current_a < 0
        or length_ft <= 0
        or cmil <= 0
        or limit_pct <= 0
    ):
        return CheckResult(
            name="voltage_drop_3ph",
            passed=False,
            severity="fatal",
            message="Non-physical voltage, current, length, circular mils, or percent limit",
            measured={
                "voltage_ll_v": float(voltage_ll_v),
                "current_a": float(current_a),
                "length_ft": float(length_ft),
                "cmil": float(cmil),
                "limit_pct": float(limit_pct),
            },
            expected={"positive_electrical_inputs": 1.0},
        )
    k_cu_75c = 12.9
    drop_v = math.sqrt(3.0) * k_cu_75c * current_a * length_ft / cmil
    drop_pct = 100.0 * drop_v / voltage_ll_v
    passed = drop_pct <= limit_pct + 1e-9
    return CheckResult(
        name="voltage_drop_3ph",
        passed=passed,
        severity="info" if passed else "major",
        message=f"Three-phase copper drop {drop_pct:.3f}% vs limit {limit_pct:.3f}%",
        measured={
            "drop_v": float(drop_v),
            "drop_pct": float(drop_pct),
            "k_ohm_cmil_per_ft": k_cu_75c,
        },
        expected={"limit_pct": float(limit_pct)},
    )


def check_datahall_cooling_airflow(
    it_load_kw: float,
    delta_t_f: float,
    supply_cfm: float,
    *,
    margin: float = 1.0,
) -> CheckResult:
    """Supply airflow required to remove an IT load at standard air density.

    Q_cfm = (P_kW * 3412 Btu/h per kW) / (1.08 Btu/(h·cfm·°F) * ΔT_°F)
    where 1.08 = 0.075 lb/ft³ * 0.24 Btu/(lb·°F) * 60 min/h.
    Passes when supply_cfm >= margin * Q_cfm. ΔT is the supply-to-return rise.
    """
    if (
        not all(math.isfinite(v) for v in (it_load_kw, delta_t_f, supply_cfm, margin))
        or it_load_kw < 0
        or delta_t_f <= 0
        or supply_cfm < 0
        or margin <= 0
    ):
        return CheckResult(
            name="datahall_cooling_airflow",
            passed=False,
            severity="fatal",
            message="IT load and supply must be >= 0; delta-T and margin must be > 0",
            measured={
                "it_load_kw": float(it_load_kw),
                "delta_t_f": float(delta_t_f),
                "supply_cfm": float(supply_cfm),
                "margin": float(margin),
            },
            expected={"delta_t_f_gt": 0.0},
        )
    q_req = (it_load_kw * 3412.0) / (1.08 * delta_t_f)
    required = margin * q_req
    passed = supply_cfm + 1e-6 >= required
    return CheckResult(
        name="datahall_cooling_airflow",
        passed=passed,
        severity="info" if passed else "major",
        message=f"Supply {supply_cfm:.1f} cfm vs required {required:.1f} cfm",
        measured={"supply_cfm": float(supply_cfm), "q_required_cfm": float(q_req)},
        expected={"required_cfm": float(required), "standard_air_factor": 1.08},
    )


def check_chw_pipe_velocity(
    flow_gpm: float,
    internal_diameter_in: float,
    v_min_fps: float = 2.0,
    v_max_fps: float = 8.0,
) -> CheckResult:
    """Mean chilled-water velocity from internal diameter.

    v_fps = 0.4085 * Q_gpm / d_in^2
    because 576 / (448.831 * pi) ≈ 0.4085 when flow is US gpm and diameter is inches.
    The default band 2–8 ft/s limits noise, erosion, and distribution pumping energy.
    Diameter is internal, not nominal.
    """
    if (
        not all(
            math.isfinite(v)
            for v in (flow_gpm, internal_diameter_in, v_min_fps, v_max_fps)
        )
        or flow_gpm < 0
        or internal_diameter_in <= 0
        or v_min_fps < 0
        or v_max_fps <= v_min_fps
    ):
        return CheckResult(
            name="chw_pipe_velocity",
            passed=False,
            severity="fatal",
            message="Non-physical flow, internal diameter, or velocity band",
            measured={
                "flow_gpm": float(flow_gpm),
                "internal_diameter_in": float(internal_diameter_in),
                "v_min_fps": float(v_min_fps),
                "v_max_fps": float(v_max_fps),
            },
            expected={"ordered_positive_band": 1.0},
        )
    velocity = 0.4085 * flow_gpm / (internal_diameter_in ** 2)
    passed = (v_min_fps - 1e-9) <= velocity <= (v_max_fps + 1e-9)
    return CheckResult(
        name="chw_pipe_velocity",
        passed=passed,
        severity="info" if passed else "major",
        message=(
            f"CHW velocity {velocity:.3f} ft/s vs [{v_min_fps:.2f}, {v_max_fps:.2f}] ft/s"
        ),
        measured={"velocity_fps": float(velocity)},
        expected={"v_min_fps": float(v_min_fps), "v_max_fps": float(v_max_fps)},
    )


_SEGMENT_TYPES = {
    "IFCFLOWSEGMENT",
    "IFCPIPESEGMENT",
    "IFCDUCTSEGMENT",
    "IFCCABLECARRIERSEGMENT",
    "IFCCABLESEGMENT",
}
_ROUTED_TYPES = _SEGMENT_TYPES | {
    "IFCFLOWFITTING",
    "IFCPIPEFITTING",
    "IFCDUCTFITTING",
    "IFCCABLECARRIERFITTING",
}
_SPRINKLER_TYPES = {"IFCFIRESUPPRESSIONTERMINAL"}
_CONTAINMENT_TYPES = {"IFCCOVERING"}
_PROXY_TYPES = {"IFCBUILDINGELEMENTPROXY"}
_CRAH_TYPES = {"IFCUNITARYEQUIPMENT"}
_SPACE_TYPES = {"IFCSPACE"}
_PLAN_EPS_MM = 1.0
_BUSWAY_TOKENS = frozenset(
    {"BUSWAY", "BUSBAR", "BUSDUCT", "BUS", "BW1", "CABLETRUNKINGSEGMENT"}
)
_CONTAINMENT_TOKENS = frozenset(
    {"CONTAINMENT", "CONTAINMENTROOF", "CONT", "CAC", "ROOF", "CLADDING"}
)
_SUPPORT_VETO_TOKENS = frozenset({"SUPPORT", "HANGER"})
_NON_CONTAINMENT_PROXY_TOKENS = (
    _BUSWAY_TOKENS
    | frozenset(
        {
            "CABLETRAY",
            "TRAY",
            "LADDER",
            "CHILLEDWATER",
            "CHW",
            "PIPE",
            "CRAH",
            "PDU",
            "SPRINKLER",
        }
    )
)
_CONSUMER_TYPES = {"IFCFLOWTERMINAL", "IFCENERGYCONVERSIONDEVICE"}
_PROXIMITY_MM = 1500.0
_IDENTITY_ROT: tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
] = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)


def _split_top_args(body: str) -> list[str]:
    args: list[str] = []
    buf: list[str] = []
    depth = 0
    in_q = False
    for ch in body:
        if ch == "'":
            in_q = not in_q
            buf.append(ch)
        elif not in_q and ch == "(":
            depth += 1
            buf.append(ch)
        elif not in_q and ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif not in_q and depth == 0 and ch == ",":
            args.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        args.append("".join(buf).strip())
    return args


def _finite_floats(text: str) -> list[float]:
    out: list[float] = []
    for raw in re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text):
        try:
            val = float(raw)
        except ValueError:
            continue
        if math.isfinite(val):
            out.append(val)
    return out


def _pt_dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _add_pts(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _surface_unreached(ids: list[str]) -> list[str]:
    """Sort consumer ids with CRAH names first. Names only — no coordinates or target length."""
    return sorted(ids, key=lambda s: (0 if s.upper().startswith("CRAH") else 1, s))


def _parse_ifc_length_scale_mm(raw: str) -> float:
    if re.search(
        r"IFCSIUNIT\s*\([^)]*(?:'LENGTHUNIT'|\.LENGTHUNIT\.)\s*,\s*\$\s*,\s*\.METRE\.",
        raw,
        re.IGNORECASE,
    ):
        return 1000.0
    if re.search(
        r"IFCSIUNIT\s*\([^)]*(?:'LENGTHUNIT'|\.LENGTHUNIT\.)\s*,\s*\.CENTI\.",
        raw,
        re.IGNORECASE,
    ):
        return 10.0
    return 1.0


def _parse_ifc_entities(raw: str) -> dict[int, tuple[str, str]]:
    entities: dict[int, tuple[str, str]] = {}
    for match in re.finditer(
        r"#(\d+)\s*=\s*(IFC[A-Z0-9_]+)\s*\(([^;]*?)\)\s*;", raw, re.IGNORECASE | re.DOTALL
    ):
        entities[int(match.group(1))] = (match.group(2).upper(), match.group(3))
    return entities


def _ifc_ref(token: str) -> int | None:
    s = token.strip()
    if s.startswith("#") and s[1:].isdigit():
        return int(s[1:])
    return None


def _ifc_name(args: list[str], eid: int) -> str:
    if len(args) >= 3:
        raw_name = args[2].strip()
        if raw_name.startswith("'") and raw_name.endswith("'") and len(raw_name) >= 2:
            cleaned = raw_name[1:-1].strip()
            if cleaned:
                return cleaned
    return f"#{eid}"


def _ifc_str_arg(args: list[str], idx: int) -> str:
    if len(args) <= idx:
        return ""
    raw = args[idx].strip()
    if raw.startswith("'") and raw.endswith("'") and len(raw) >= 2:
        return raw[1:-1].strip()
    if raw.startswith(".") and raw.endswith(".") and len(raw) >= 2:
        return raw[1:-1].strip()
    return ""


def _tokenize_ifc_words(*texts: str) -> set[str]:
    words: set[str] = set()
    for text in texts:
        if not text:
            continue
        parts = [
            w.upper()
            for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+", text)
        ]
        words.update(parts)
        for i in range(len(parts) - 1):
            words.add(parts[i] + parts[i + 1])
    return words


def check_routed_ifc_text(text: str) -> CheckResult:
    """Require IfcFlowSegment/IfcFlowFitting length > 0 and reached consumers.

    Measured length is taken from the file. The message names unreached consumers
    and does not propose coordinates, a target length, or a route.
    """
    raw = text or ""
    scale = _parse_ifc_length_scale_mm(raw)
    entities = _parse_ifc_entities(raw)

    def _point(pid: int) -> tuple[float, float, float] | None:
        ent = entities.get(pid)
        if not ent or ent[0] != "IFCCARTESIANPOINT":
            return None
        nums = [n * scale for n in _finite_floats(ent[1])]
        if len(nums) >= 2:
            return (nums[0], nums[1], nums[2] if len(nums) > 2 else 0.0)
        return None

    def _placement(pid: int, depth: int = 0) -> tuple[float, float, float] | None:
        if depth > 10 or pid not in entities:
            return None
        tp, body = entities[pid]
        if tp != "IFCLOCALPLACEMENT":
            return None
        args = _split_top_args(body)
        origin = (0.0, 0.0, 0.0)
        if args and args[0].startswith("#"):
            parent = _placement(int(args[0][1:]), depth + 1)
            if parent is not None:
                origin = parent
        if len(args) >= 2 and args[1].startswith("#"):
            axis = entities.get(int(args[1][1:]))
            if axis and axis[0].startswith("IFCAXIS2PLACEMENT"):
                ax_args = _split_top_args(axis[1])
                if ax_args and ax_args[0].startswith("#"):
                    pt = _point(int(ax_args[0][1:]))
                    if pt is not None:
                        return _add_pts(origin, pt)
        return origin

    def _item_len(
        iid: int, origin: tuple[float, float, float]
    ) -> tuple[float, list[tuple[float, float, float]]]:
        ent = entities.get(iid)
        if not ent:
            return 0.0, []
        tp, body = ent
        args = _split_top_args(body)
        if tp == "IFCEXTRUDEDAREASOLID":
            depth_vals = _finite_floats(args[3]) if len(args) >= 4 else []
            dist = depth_vals[0] * scale if depth_vals and depth_vals[0] > 0.0 else 0.0
            p0 = origin
            if len(args) >= 2 and args[1].startswith("#"):
                axis = entities.get(int(args[1][1:]))
                if axis:
                    ax_args = _split_top_args(axis[1])
                    if ax_args and ax_args[0].startswith("#"):
                        pt = _point(int(ax_args[0][1:]))
                        if pt is not None:
                            p0 = _add_pts(origin, pt)
            if dist <= 0.0:
                return 0.0, []
            return dist, [p0, (p0[0], p0[1], p0[2] + dist)]
        if tp == "IFCPOLYLINE":
            pts = [_add_pts(origin, p) for pid in re.findall(r"#(\d+)", body) if (p := _point(int(pid)))]
            length = sum(_pt_dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
            return (length, [pts[0], pts[-1]]) if length > 0.0 and pts else (0.0, [])
        if tp == "IFCSWEPTDISKSOLID" and args and args[0].startswith("#"):
            return _item_len(int(args[0][1:]), origin)
        return 0.0, []

    adj: dict[int, set[int]] = {}

    def _link(a: int, b: int) -> None:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)

    for eid, (tp, body) in entities.items():
        if tp in {"IFCRELCONNECTSPORTS", "IFCRELCONNECTSPORTTOELEMENT", "IFCRELCONNECTSELEMENTS"}:
            refs = [int(x) for x in re.findall(r"#(\d+)", body)]
            for i in range(len(refs) - 1):
                _link(refs[i], refs[i + 1])
        elif tp in {"IFCRELNESTS", "IFCRELAGGREGATES"}:
            args = _split_top_args(body)
            if len(args) >= 6:
                for origin_id in re.findall(r"#(\d+)", args[4]):
                    for member_id in re.findall(r"#(\d+)", args[5]):
                        _link(int(origin_id), int(member_id))

    routed_mm = 0.0
    endpoints: list[tuple[float, float, float]] = []
    routed_ids: set[int] = set()
    consumers: list[tuple[int, str, tuple[float, float, float] | None]] = []
    for eid, (tp, body) in entities.items():
        args = _split_top_args(body)
        origin = (0.0, 0.0, 0.0)
        if len(args) >= 6 and args[5].startswith("#"):
            placed = _placement(int(args[5][1:]))
            if placed is not None:
                origin = placed
        if tp in _CONSUMER_TYPES:
            label = f"#{eid}"
            if len(args) >= 3 and args[2].startswith("'") and len(args[2]) >= 2:
                name = args[2].strip("'").strip()
                if name:
                    label = name
            cpos = placed if len(args) >= 6 and args[5].startswith("#") else None
            consumers.append((eid, label, cpos if len(args) >= 6 and args[5].startswith("#") else None))
            continue
        if tp not in _ROUTED_TYPES:
            continue
        routed_ids.add(eid)
        if len(args) < 7 or not args[6].startswith("#"):
            continue
        shape = entities.get(int(args[6][1:]))
        if not shape or shape[0] != "IFCPRODUCTDEFINITIONSHAPE":
            continue
        for rep_id in re.findall(r"#(\d+)", shape[1]):
            rep = entities.get(int(rep_id))
            if not rep or rep[0] != "IFCSHAPEREPRESENTATION":
                continue
            rep_args = _split_top_args(rep[1])
            items = rep_args[3] if len(rep_args) >= 4 else rep[1]
            for item_id in re.findall(r"#(\d+)", items):
                length, pts = _item_len(int(item_id), origin)
                if length > 0.0:
                    routed_mm += length
                    endpoints.extend(pts)

    reached = set(routed_ids)
    queue = list(routed_ids)
    while queue:
        cur = queue.pop()
        for nxt in adj.get(cur, ()):
            if nxt not in reached:
                reached.add(nxt)
                queue.append(nxt)

    unreached: list[str] = []
    unreached_details: list[dict[str, Any]] = []
    for eid, label, cpos in consumers:
        ok = eid in reached
        if not ok and cpos is not None and endpoints:
            ok = any(_pt_dist(cpos, ep) <= _PROXIMITY_MM for ep in endpoints)
        if not ok:
            unreached.append(label)
            if endpoints and cpos is not None:
                nearest_ep = min(endpoints, key=lambda ep: _pt_dist(cpos, ep))
                unreached_details.append(
                    {
                        "label": label,
                        "dx_mm": round(cpos[0] - nearest_ep[0], 2),
                        "dy_mm": round(cpos[1] - nearest_ep[1], 2),
                        "dz_mm": round(cpos[2] - nearest_ep[2], 2),
                        "dist_mm": round(_pt_dist(cpos, nearest_ep), 2),
                    }
                )
    unreached = _surface_unreached(unreached)
    unreached_details.sort(
        key=lambda d: (0 if str(d["label"]).upper().startswith("CRAH") else 1, str(d["label"]))
    )
    routed_mm = round(routed_mm, 3)
    passed = routed_mm > 0.0 and not unreached
    if routed_mm <= 0.0:
        message = (
            f"routed_mm={routed_mm:.3f} <= 0; empty-segment "
            "IfcFlowSegment/IfcFlowFitting geometry rejected"
        )
        if unreached:
            message += "; unreached consumer(s): " + ", ".join(unreached[:25])
    elif unreached:
        message = "unreached consumer(s): " + ", ".join(unreached[:25])
    else:
        message = f"routed_mm={routed_mm:.3f} > 0; named consumers reached"
    return CheckResult(
        name="routed_ifc_geometry",
        passed=passed,
        severity="info" if passed else "fatal",
        message=message,
        measured={
            "routed_mm": float(routed_mm),
            "unreached_consumers": list(unreached),
            "unreached_details": unreached_details[:25],
        },
        expected={"routed_mm_gt": 0.0, "unreached_consumers": []},
    )


@dataclass(frozen=True)
class _IfcElementAABB:
    eid: int
    ifc_type: str
    name: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float
    predefined_type: str = ""
    object_type: str = ""
    description: str = ""


@dataclass(frozen=True)
class _IfcSceneAABBs:
    segments: list[_IfcElementAABB]
    sprinklers: list[_IfcElementAABB]
    containment_panels: list[_IfcElementAABB]
    proxy_panels: list[_IfcElementAABB]
    crah_units: list[_IfcElementAABB]
    spaces: list[_IfcElementAABB]


_Vec3 = tuple[float, float, float]
_Mat3 = tuple[_Vec3, _Vec3, _Vec3]
_AABB6 = tuple[float, float, float, float, float, float]


def _vec_dot(a: _Vec3, b: _Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vec_cross(a: _Vec3, b: _Vec3) -> _Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vec_norm(v: _Vec3) -> _Vec3 | None:
    mag = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if mag <= 1e-12:
        return None
    return (v[0] / mag, v[1] / mag, v[2] / mag)


def _mat_mul_vec(m: _Mat3, v: _Vec3) -> _Vec3:
    return (_vec_dot(m[0], v), _vec_dot(m[1], v), _vec_dot(m[2], v))


def _mat_mul(a: _Mat3, b: _Mat3) -> _Mat3:
    b_cols = (
        (b[0][0], b[1][0], b[2][0]),
        (b[0][1], b[1][1], b[2][1]),
        (b[0][2], b[1][2], b[2][2]),
    )
    return (
        (_vec_dot(a[0], b_cols[0]), _vec_dot(a[0], b_cols[1]), _vec_dot(a[0], b_cols[2])),
        (_vec_dot(a[1], b_cols[0]), _vec_dot(a[1], b_cols[1]), _vec_dot(a[1], b_cols[2])),
        (_vec_dot(a[2], b_cols[0]), _vec_dot(a[2], b_cols[1]), _vec_dot(a[2], b_cols[2])),
    )


def _basis_from_axes(z_dir: _Vec3 | None, x_ref: _Vec3 | None) -> _Mat3:
    z = (_vec_norm(z_dir) if z_dir is not None else None) or (0.0, 0.0, 1.0)
    ref = x_ref
    if ref is None:
        ref = (0.0, 1.0, 0.0) if abs(_vec_dot((1.0, 0.0, 0.0), z)) > 0.999 else (1.0, 0.0, 0.0)
    proj = _vec_dot(ref, z)
    x = _vec_norm((ref[0] - proj * z[0], ref[1] - proj * z[1], ref[2] - proj * z[2]))
    if x is None:
        fallback = (0.0, 1.0, 0.0) if abs(z[0]) > 0.9 else (1.0, 0.0, 0.0)
        proj_fb = _vec_dot(fallback, z)
        x = _vec_norm(
            (fallback[0] - proj_fb * z[0], fallback[1] - proj_fb * z[1], fallback[2] - proj_fb * z[2])
        ) or (1.0, 0.0, 0.0)
    y = _vec_norm(_vec_cross(z, x)) or (0.0, 1.0, 0.0)
    return (
        (x[0], y[0], z[0]),
        (x[1], y[1], z[1]),
        (x[2], y[2], z[2]),
    )


def _aabb_union(a: _AABB6 | None, b: _AABB6 | None) -> _AABB6 | None:
    if a is None:
        return b
    if b is None:
        return a
    return (
        min(a[0], b[0]),
        max(a[1], b[1]),
        min(a[2], b[2]),
        max(a[3], b[3]),
        min(a[4], b[4]),
        max(a[5], b[5]),
    )


def _aabb_from_points(pts: list[_Vec3]) -> _AABB6 | None:
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))


def _segment_service_kind(seg: _IfcElementAABB) -> str:
    if seg.ifc_type == "IFCPIPESEGMENT":
        return "chw_pipe"
    if seg.ifc_type == "IFCCABLESEGMENT":
        return "busway"
    if seg.ifc_type == "IFCDUCTSEGMENT":
        return "duct"
    words = _tokenize_ifc_words(seg.name, seg.object_type, seg.description, seg.predefined_type)
    if seg.ifc_type == "IFCCABLECARRIERSEGMENT":
        if seg.predefined_type == "CABLETRUNKINGSEGMENT" or (words & _BUSWAY_TOKENS):
            return "busway"
        if seg.name.upper().startswith(("BW-", "BW_")):
            return "busway"
        return "cable_tray"
    if words & _BUSWAY_TOKENS or seg.name.upper().startswith(("BW-", "BW_")):
        return "busway"
    if words & {"CHILLEDWATER", "CHW", "DN100", "PIPE"}:
        return "chw_pipe"
    if words & {"CABLETRAY", "TRAY", "LADDER", "TELECOM", "CT1"}:
        return "cable_tray"
    return "flow"


def _is_proxy_containment(elem: _IfcElementAABB) -> bool:
    words = _tokenize_ifc_words(elem.name, elem.object_type, elem.description)
    if words & _SUPPORT_VETO_TOKENS:
        return False
    return bool(words & _CONTAINMENT_TOKENS)


def _within_plan_mm(
    inner: _IfcElementAABB, outer: _IfcElementAABB, eps: float = _PLAN_EPS_MM
) -> bool:
    return (
        inner.x_min >= outer.x_min - eps
        and inner.y_min >= outer.y_min - eps
        and inner.x_max <= outer.x_max + eps
        and inner.y_max <= outer.y_max + eps
    )


def _find_protecting_panel(
    head: _IfcElementAABB,
    panels: list[_IfcElementAABB],
    eps: float = _PLAN_EPS_MM,
) -> _IfcElementAABB | None:
    """Return the containment panel protecting ``head``, matching Harbor protecting_panel."""
    for panel in panels:
        if _within_plan_mm(head, panel, eps=eps) and head.z_max <= panel.z_min + eps:
            return panel
    return None


def _extract_ifc_3d_scene_aabbs(text: str) -> _IfcSceneAABBs:
    """Parse world-space 3D AABBs (mm) for MEP segments, sprinklers, panels, CRAHs, and hall space."""
    raw = text or ""
    scale = _parse_ifc_length_scale_mm(raw)
    entities = _parse_ifc_entities(raw)

    def _point(pid: int | None) -> _Vec3 | None:
        if pid is None:
            return None
        ent = entities.get(pid)
        if not ent or ent[0] != "IFCCARTESIANPOINT":
            return None
        nums = [n * scale for n in _finite_floats(ent[1])]
        if len(nums) >= 2:
            return (nums[0], nums[1], nums[2] if len(nums) > 2 else 0.0)
        return None

    def _direction(did: int | None) -> _Vec3 | None:
        if did is None:
            return None
        ent = entities.get(did)
        if not ent or ent[0] != "IFCDIRECTION":
            return None
        nums = _finite_floats(ent[1])
        if len(nums) >= 2:
            return (nums[0], nums[1], nums[2] if len(nums) > 2 else 0.0)
        return None

    def _axis2_3d(aid: int | None) -> tuple[_Vec3, _Mat3]:
        if aid is None:
            return ((0.0, 0.0, 0.0), _IDENTITY_ROT)
        ent = entities.get(aid)
        if not ent or not ent[0].startswith("IFCAXIS2PLACEMENT"):
            return ((0.0, 0.0, 0.0), _IDENTITY_ROT)
        args = _split_top_args(ent[1])
        loc = (_point(_ifc_ref(args[0])) if args else None) or (0.0, 0.0, 0.0)
        if ent[0] == "IFCAXIS2PLACEMENT2D":
            ref2 = _direction(_ifc_ref(args[1])) if len(args) >= 2 else None
            if ref2 is not None:
                norm2 = math.hypot(ref2[0], ref2[1])
                if norm2 > 1e-12:
                    ux, uy = ref2[0] / norm2, ref2[1] / norm2
                    return (loc, ((ux, -uy, 0.0), (uy, ux, 0.0), (0.0, 0.0, 1.0)))
            return (loc, _IDENTITY_ROT)
        z_dir = _direction(_ifc_ref(args[1])) if len(args) >= 2 else None
        x_ref = _direction(_ifc_ref(args[2])) if len(args) >= 3 else None
        return (loc, _basis_from_axes(z_dir, x_ref))

    def _axis2_2d(aid: int | None) -> tuple[float, float, float, float]:
        if aid is None:
            return (0.0, 0.0, 1.0, 0.0)
        ent = entities.get(aid)
        if not ent or ent[0] != "IFCAXIS2PLACEMENT2D":
            return (0.0, 0.0, 1.0, 0.0)
        args = _split_top_args(ent[1])
        pt = (_point(_ifc_ref(args[0])) if args else None) or (0.0, 0.0, 0.0)
        ref = _direction(_ifc_ref(args[1])) if len(args) >= 2 else None
        if ref is not None:
            norm = math.hypot(ref[0], ref[1])
            if norm > 1e-12:
                return (pt[0], pt[1], ref[0] / norm, ref[1] / norm)
        return (pt[0], pt[1], 1.0, 0.0)

    def _local_placement(pid: int | None, depth: int = 0) -> tuple[_Vec3, _Mat3]:
        if pid is None or depth > 16 or pid not in entities:
            return ((0.0, 0.0, 0.0), _IDENTITY_ROT)
        tp, body = entities[pid]
        if tp != "IFCLOCALPLACEMENT":
            return ((0.0, 0.0, 0.0), _IDENTITY_ROT)
        args = _split_top_args(body)
        parent_o, parent_r = (
            _local_placement(_ifc_ref(args[0]), depth + 1)
            if args
            else ((0.0, 0.0, 0.0), _IDENTITY_ROT)
        )
        rel_o, rel_r = _axis2_3d(_ifc_ref(args[1])) if len(args) >= 2 else ((0.0, 0.0, 0.0), _IDENTITY_ROT)
        return (_add_pts(parent_o, _mat_mul_vec(parent_r, rel_o)), _mat_mul(parent_r, rel_r))

    def _apply_2d(pos2d: tuple[float, float, float, float], x: float, y: float) -> _Vec3:
        cx, cy, ux, uy = pos2d
        return (cx + x * ux - y * uy, cy + x * uy + y * ux, 0.0)

    def _item_aabb(iid: int | None, elem_o: _Vec3, elem_r: _Mat3, depth: int = 0) -> _AABB6 | None:
        if iid is None or depth > 8 or iid not in entities:
            return None
        tp, body = entities[iid]
        args = _split_top_args(body)
        if tp == "IFCEXTRUDEDAREASOLID" and len(args) >= 4:
            depth_vals = _finite_floats(args[3])
            if not depth_vals or depth_vals[0] <= 0.0:
                return None
            ext_depth = depth_vals[0] * scale
            prof_id = _ifc_ref(args[0])
            if prof_id is None or prof_id not in entities:
                return None
            prof_tp, prof_body = entities[prof_id]
            prof_args = _split_top_args(prof_body)
            solid_o, solid_r = _axis2_3d(_ifc_ref(args[1]))
            total_o = _add_pts(elem_o, _mat_mul_vec(elem_r, solid_o))
            total_r = _mat_mul(elem_r, solid_r)
            ed_raw = _direction(_ifc_ref(args[2]))
            ed = (_vec_norm(ed_raw) if ed_raw is not None else None) or (0.0, 0.0, 1.0)
            ext_vec: _Vec3 = (ed[0] * ext_depth, ed[1] * ext_depth, ed[2] * ext_depth)

            if prof_tp in {"IFCRECTANGLEPROFILEDEF", "IFCRECTANGLEHOLLOWPROFILEDEF"} and len(prof_args) >= 5:
                x_vals = _finite_floats(prof_args[3])
                y_vals = _finite_floats(prof_args[4])
                if not x_vals or not y_vals or x_vals[0] <= 0.0 or y_vals[0] <= 0.0:
                    return None
                hx = 0.5 * x_vals[0] * scale
                hy = 0.5 * y_vals[0] * scale
                pos2d = _axis2_2d(_ifc_ref(prof_args[2]))
                base_pts = [
                    _apply_2d(pos2d, -hx, -hy),
                    _apply_2d(pos2d, hx, -hy),
                    _apply_2d(pos2d, hx, hy),
                    _apply_2d(pos2d, -hx, hy),
                ]
                world_pts = [
                    _add_pts(total_o, _mat_mul_vec(total_r, pt))
                    for bpt in base_pts
                    for pt in (bpt, _add_pts(bpt, ext_vec))
                ]
                return _aabb_from_points(world_pts)

            if prof_tp in {"IFCCIRCLEPROFILEDEF", "IFCCIRCLEHOLLOWPROFILEDEF"} and len(prof_args) >= 4:
                r_vals = _finite_floats(prof_args[3])
                if not r_vals or r_vals[0] <= 0.0:
                    return None
                radius = r_vals[0] * scale
                pos2d = _axis2_2d(_ifc_ref(prof_args[2]))
                c0 = _apply_2d(pos2d, 0.0, 0.0)
                p0 = _add_pts(total_o, _mat_mul_vec(total_r, c0))
                p1 = _add_pts(total_o, _mat_mul_vec(total_r, _add_pts(c0, ext_vec)))
                normal = _mat_mul_vec(total_r, (0.0, 0.0, 1.0))
                ext_x = radius * math.sqrt(max(0.0, 1.0 - normal[0] * normal[0]))
                ext_y = radius * math.sqrt(max(0.0, 1.0 - normal[1] * normal[1]))
                ext_z = radius * math.sqrt(max(0.0, 1.0 - normal[2] * normal[2]))
                return (
                    min(p0[0], p1[0]) - ext_x,
                    max(p0[0], p1[0]) + ext_x,
                    min(p0[1], p1[1]) - ext_y,
                    max(p0[1], p1[1]) + ext_y,
                    min(p0[2], p1[2]) - ext_z,
                    max(p0[2], p1[2]) + ext_z,
                )

            if prof_tp == "IFCARBITRARYCLOSEDPROFILEDEF" and len(prof_args) >= 3:
                curve_id = _ifc_ref(prof_args[2])
                if curve_id is not None and curve_id in entities and entities[curve_id][0] == "IFCPOLYLINE":
                    poly_pts = [
                        pt
                        for pid_str in re.findall(r"#(\d+)", entities[curve_id][1])
                        if (pt := _point(int(pid_str))) is not None
                    ]
                    if len(poly_pts) >= 3:
                        world_pts = [
                            _add_pts(total_o, _mat_mul_vec(total_r, pt))
                            for bpt in poly_pts
                            for pt in (bpt, _add_pts(bpt, ext_vec))
                        ]
                        return _aabb_from_points(world_pts)
            return None

        if tp == "IFCSWEPTDISKSOLID" and len(args) >= 2:
            r_vals = _finite_floats(args[1])
            dir_id = _ifc_ref(args[0])
            if (
                r_vals
                and r_vals[0] > 0.0
                and dir_id is not None
                and dir_id in entities
                and entities[dir_id][0] == "IFCPOLYLINE"
            ):
                radius = r_vals[0] * scale
                pts = [
                    _add_pts(elem_o, _mat_mul_vec(elem_r, pt))
                    for pid_str in re.findall(r"#(\d+)", entities[dir_id][1])
                    if (pt := _point(int(pid_str))) is not None
                ]
                box = _aabb_from_points(pts)
                if box is not None:
                    return (
                        box[0] - radius,
                        box[1] + radius,
                        box[2] - radius,
                        box[3] + radius,
                        box[4] - radius,
                        box[5] + radius,
                    )
            return None

        if tp in {"IFCBOOLEANCLIPPINGRESULT", "IFCBOOLEANRESULT"} and len(args) >= 2:
            return _item_aabb(_ifc_ref(args[1]), elem_o, elem_r, depth + 1)

        if tp == "IFCMAPPEDITEM" and len(args) >= 2:
            src_id = _ifc_ref(args[0])
            if src_id is not None and src_id in entities and entities[src_id][0] == "IFCREPRESENTATIONMAP":
                src_args = _split_top_args(entities[src_id][1])
                map_o, map_r = _axis2_3d(_ifc_ref(src_args[0])) if src_args else ((0.0, 0.0, 0.0), _IDENTITY_ROT)
                rep_id = _ifc_ref(src_args[1]) if len(src_args) >= 2 else None
                if rep_id is not None and rep_id in entities and entities[rep_id][0] == "IFCSHAPEREPRESENTATION":
                    rep_args = _split_top_args(entities[rep_id][1])
                    items = rep_args[3] if len(rep_args) >= 4 else entities[rep_id][1]
                    combined: _AABB6 | None = None
                    sub_o = _add_pts(elem_o, _mat_mul_vec(elem_r, map_o))
                    sub_r = _mat_mul(elem_r, map_r)
                    for item_str in re.findall(r"#(\d+)", items):
                        combined = _aabb_union(combined, _item_aabb(int(item_str), sub_o, sub_r, depth + 1))
                    return combined
            return None

        return None

    target_types = (
        _SEGMENT_TYPES
        | _SPRINKLER_TYPES
        | _CONTAINMENT_TYPES
        | _PROXY_TYPES
        | _CRAH_TYPES
        | _SPACE_TYPES
    )
    segments: list[_IfcElementAABB] = []
    sprinklers: list[_IfcElementAABB] = []
    containment_panels: list[_IfcElementAABB] = []
    proxy_panels: list[_IfcElementAABB] = []
    crah_units: list[_IfcElementAABB] = []
    spaces: list[_IfcElementAABB] = []
    for eid, (tp, body) in entities.items():
        if tp not in target_types:
            continue
        args = _split_top_args(body)
        if len(args) < 7:
            continue
        shape_id = _ifc_ref(args[6])
        if shape_id is None or shape_id not in entities or entities[shape_id][0] != "IFCPRODUCTDEFINITIONSHAPE":
            continue
        elem_o, elem_r = _local_placement(_ifc_ref(args[5]))
        box: _AABB6 | None = None
        for rep_str in re.findall(r"#(\d+)", entities[shape_id][1]):
            rep = entities.get(int(rep_str))
            if not rep or rep[0] != "IFCSHAPEREPRESENTATION":
                continue
            rep_args = _split_top_args(rep[1])
            items = rep_args[3] if len(rep_args) >= 4 else rep[1]
            for item_str in re.findall(r"#(\d+)", items):
                box = _aabb_union(box, _item_aabb(int(item_str), elem_o, elem_r))
        if box is None:
            continue
        predefined = _ifc_str_arg(args, 8).upper()
        obj_type = _ifc_str_arg(args, 4)
        desc = _ifc_str_arg(args, 3)
        rec = _IfcElementAABB(
            eid=eid,
            ifc_type=tp,
            name=_ifc_name(args, eid),
            x_min=box[0],
            x_max=box[1],
            y_min=box[2],
            y_max=box[3],
            z_min=box[4],
            z_max=box[5],
            predefined_type=predefined,
            object_type=obj_type,
            description=desc,
        )
        if tp in _SEGMENT_TYPES:
            segments.append(rec)
        elif tp in _SPRINKLER_TYPES:
            sprinklers.append(rec)
        elif tp in _CONTAINMENT_TYPES:
            if predefined == "CLADDING":
                containment_panels.append(rec)
            elif predefined != "FLOORING":
                proxy_panels.append(rec)
        elif tp in _PROXY_TYPES:
            words = _tokenize_ifc_words(rec.name, obj_type, desc)
            if not (words & _SUPPORT_VETO_TOKENS) and not (words & _NON_CONTAINMENT_PROXY_TOKENS):
                proxy_panels.append(rec)
        elif tp in _CRAH_TYPES:
            crah_units.append(rec)
        elif tp in _SPACE_TYPES:
            spaces.append(rec)
    return _IfcSceneAABBs(
        segments=segments,
        sprinklers=sprinklers,
        containment_panels=containment_panels,
        proxy_panels=proxy_panels,
        crah_units=crah_units,
        spaces=spaces,
    )


def _extract_ifc_3d_aabbs(
    text: str,
) -> tuple[list[_IfcElementAABB], list[_IfcElementAABB]]:
    """Parse world-space 3D AABBs (mm) for routed MEP segments and sprinklers."""
    scene = _extract_ifc_3d_scene_aabbs(text)
    return scene.segments, scene.sprinklers


def _shifted_aabb(elem: _IfcElementAABB, dx: float, dy: float, dz: float) -> _IfcElementAABB:
    return _IfcElementAABB(
        eid=elem.eid,
        ifc_type=elem.ifc_type,
        name=elem.name,
        x_min=elem.x_min + dx,
        x_max=elem.x_max + dx,
        y_min=elem.y_min + dy,
        y_max=elem.y_max + dy,
        z_min=elem.z_min + dz,
        z_max=elem.z_max + dz,
        predefined_type=elem.predefined_type,
        object_type=elem.object_type,
        description=elem.description,
    )


def _shifted_segment_is_valid(
    orig: _IfcElementAABB,
    shifted: _IfcElementAABB,
    orig_idx: int,
    segments: list[_IfcElementAABB],
    crah_units: list[_IfcElementAABB],
    floor_z: float,
    min_clear_height_mm: float,
    min_stack_headroom_mm: float,
    clash_tol_mm: float,
) -> bool:
    was_underfloor = orig.z_min <= floor_z + _PLAN_EPS_MM
    crah_exempt = shifted.ifc_type in _SEGMENT_TYPES and any(
        _within_plan_mm(shifted, crah) and shifted.z_min >= crah.z_max - _PLAN_EPS_MM
        for crah in crah_units
    )
    if not (was_underfloor and shifted.z_min <= floor_z + _PLAN_EPS_MM) and not crah_exempt:
        if shifted.z_min + 1e-6 < floor_z + min_clear_height_mm:
            return False

    for k, seg in enumerate(segments):
        if k == orig_idx:
            continue
        sx = min(shifted.x_max, seg.x_max) - max(shifted.x_min, seg.x_min)
        sy = min(shifted.y_max, seg.y_max) - max(shifted.y_min, seg.y_min)
        sz = min(shifted.z_max, seg.z_max) - max(shifted.z_min, seg.z_min)
        if sx > clash_tol_mm and sy > clash_tol_mm and sz > clash_tol_mm:
            return False
        if sx > _PLAN_EPS_MM and sy > _PLAN_EPS_MM and sz <= clash_tol_mm:
            lower, upper = (shifted, seg) if shifted.z_max <= seg.z_max else (seg, shifted)
            gap = upper.z_min - lower.z_max
            if not (
                _segment_service_kind(lower) == _segment_service_kind(upper)
                and gap <= _PLAN_EPS_MM
            ):
                if gap + 1e-6 < min_stack_headroom_mm:
                    return False
    return True


def _compute_clash_escape_vectors(
    a_idx: int,
    b_idx: int,
    segments: list[_IfcElementAABB],
    crah_units: list[_IfcElementAABB],
    floor_z: float,
    min_clear_height_mm: float,
    min_stack_headroom_mm: float,
    clash_tol_mm: float,
) -> list[dict[str, Any]]:
    candidates: list[tuple[tuple[float, int, int, int], dict[str, Any]]] = []
    seen: set[tuple[str, str]] = set()
    axis_order = {"X": 0, "Y": 1, "Z": 2}

    for elem_rank, (target_idx, partner_idx) in enumerate(((a_idx, b_idx), (b_idx, a_idx))):
        target = segments[target_idx]
        partner = segments[partner_idx]
        for axis in ("X", "Y", "Z"):
            if axis == "X":
                t_min, t_max = target.x_min, target.x_max
                o_min, o_max = partner.x_min, partner.x_max
            elif axis == "Y":
                t_min, t_max = target.y_min, target.y_max
                o_min, o_max = partner.y_min, partner.y_max
            else:
                t_min, t_max = target.z_min, target.z_max
                o_min, o_max = partner.z_min, partner.z_max

            for sign in (-1, 1):
                direction = f"{'+' if sign > 0 else '-'}{axis}"
                base_clear = (t_max - o_min) if sign < 0 else (o_max - t_min)
                margins = [clash_tol_mm]
                if axis == "Z" and min_stack_headroom_mm > clash_tol_mm:
                    margins.append(min_stack_headroom_mm)
                for margin in margins:
                    shift_mm = base_clear + margin
                    if shift_mm <= 0.0:
                        continue
                    dx = sign * shift_mm if axis == "X" else 0.0
                    dy = sign * shift_mm if axis == "Y" else 0.0
                    dz = sign * shift_mm if axis == "Z" else 0.0
                    shifted = _shifted_aabb(target, dx, dy, dz)
                    if not _shifted_segment_is_valid(
                        target,
                        shifted,
                        target_idx,
                        segments,
                        crah_units,
                        floor_z,
                        min_clear_height_mm,
                        min_stack_headroom_mm,
                        clash_tol_mm,
                    ):
                        continue
                    key = (target.name, direction)
                    if key in seen:
                        continue
                    seen.add(key)
                    vec = {
                        "element": target.name,
                        "axis": axis,
                        "direction": direction,
                        "shift_mm": round(shift_mm, 2),
                        "dx_mm": round(dx, 2),
                        "dy_mm": round(dy, 2),
                        "dz_mm": round(dz, 2),
                    }
                    sort_key = (
                        round(shift_mm, 4),
                        elem_rank,
                        axis_order[axis],
                        0 if sign > 0 else 1,
                    )
                    candidates.append((sort_key, vec))
                    break

    candidates.sort(key=lambda item: item[0])
    return [vec for _, vec in candidates]


def check_ifc_mep_z_clearances(
    text: str,
    min_clear_height_mm: float = 2600.0,
    min_stack_headroom_mm: float = 300.0,
    clash_tol_mm: float = 2.0,
) -> list[CheckResult]:
    """Deterministic 3D AABB hard-clash, TIA-942 clear-height, and TIA-569-B stack-headroom checks."""
    scene = _extract_ifc_3d_scene_aabbs(text)
    segments = scene.segments
    sprinklers = scene.sprinklers
    floor_z = min((s.z_min for s in scene.spaces), default=0.0)

    # 1. Hard clash check across 3D routed MEP segments
    clashes: list[dict[str, Any]] = []
    for idx, a in enumerate(segments):
        for offset_j, b in enumerate(segments[idx + 1 :], start=idx + 1):
            ox = min(a.x_max, b.x_max) - max(a.x_min, b.x_min)
            if ox <= clash_tol_mm:
                continue
            oy = min(a.y_max, b.y_max) - max(a.y_min, b.y_min)
            if oy <= clash_tol_mm:
                continue
            oz = min(a.z_max, b.z_max) - max(a.z_min, b.z_min)
            if oz <= clash_tol_mm:
                continue
            escape_vectors = _compute_clash_escape_vectors(
                idx,
                offset_j,
                segments,
                scene.crah_units,
                floor_z,
                min_clear_height_mm,
                min_stack_headroom_mm,
                clash_tol_mm,
            )
            clashes.append(
                {
                    "a": a.name,
                    "b": b.name,
                    "overlap_mm": [round(ox, 2), round(oy, 2), round(oz, 2)],
                    "escape_vectors": escape_vectors,
                    "min_escape_axis": escape_vectors[0]["direction"] if escape_vectors else None,
                }
            )
    clash_ok = len(clashes) == 0
    if not segments:
        clash_msg = "No 3D extruded MEP segments found"
    elif clash_ok:
        clash_msg = f"0 hard clashes across {len(segments)} 3D MEP segments (tol={clash_tol_mm:.1f} mm)"
    else:
        clash_msg = f"{len(clashes)} hard clash(es) (> {clash_tol_mm:.1f} mm): " + "; ".join(
            f"{c['a']} x {c['b']} ({c['overlap_mm'][0]:.1f}x{c['overlap_mm'][1]:.1f}x{c['overlap_mm'][2]:.1f} mm)"
            for c in clashes[:15]
        )
    clash_res = CheckResult(
        name="ifc_hard_clash_check",
        passed=clash_ok,
        severity="info" if clash_ok else "fatal",
        message=clash_msg,
        measured={
            "segment_count": len(segments),
            "clash_count": len(clashes),
            "clashes": clashes[:25],
        },
        expected={"clash_count": 0, "clash_tol_mm": float(clash_tol_mm)},
    )

    # 2. Clear-height check (>= 2600 mm above finished floor; matches Harbor dcgrade.rules.clear_height)
    clear_violations: list[dict[str, Any]] = []
    checked_count = 0
    underfloor_exempt = 0
    protected_sprinkler_exempt = 0
    crah_connection_exempt = 0
    for space in scene.spaces:
        checked_count += 1
        height = space.z_max - space.z_min
        if height < min_clear_height_mm - _PLAN_EPS_MM:
            z_min_mm = round(height, 2)
            clear_violations.append(
                {
                    "name": space.name,
                    "type": space.ifc_type,
                    "z_min_mm": z_min_mm,
                    "raise_z_mm": round(min_clear_height_mm - z_min_mm, 1),
                }
            )
    for elem in (*segments, *sprinklers):
        if elem.z_min <= floor_z + _PLAN_EPS_MM:
            underfloor_exempt += 1
            continue
        if (
            elem.ifc_type in _SPRINKLER_TYPES
            and _find_protecting_panel(elem, scene.containment_panels) is not None
        ):
            protected_sprinkler_exempt += 1
            continue
        if elem.ifc_type in _SEGMENT_TYPES and any(
            _within_plan_mm(elem, crah) and elem.z_min >= crah.z_max - _PLAN_EPS_MM
            for crah in scene.crah_units
        ):
            crah_connection_exempt += 1
            continue
        checked_count += 1
        headroom = elem.z_min - floor_z
        if headroom + 1e-6 < min_clear_height_mm:
            z_min_mm = round(headroom, 2)
            entry: dict[str, Any] = {
                "name": elem.name,
                "type": elem.ifc_type,
                "z_min_mm": z_min_mm,
                "raise_z_mm": round(min_clear_height_mm - z_min_mm, 1),
            }
            if elem.ifc_type in _SPRINKLER_TYPES:
                proxy = _find_protecting_panel(elem, scene.proxy_panels)
                if proxy is not None:
                    entry["proxy_panel"] = proxy.name
                    entry["proxy_type"] = proxy.ifc_type
            clear_violations.append(entry)
    proxy_containment_names = [
        p.name for p in scene.proxy_panels if p.ifc_type == "IFCBUILDINGELEMENTPROXY" and _is_proxy_containment(p)
    ]
    clear_ok = len(clear_violations) == 0
    if (
        checked_count == 0
        and underfloor_exempt == 0
        and protected_sprinkler_exempt == 0
        and crah_connection_exempt == 0
    ):
        clear_msg = "No 3D overhead MEP segments or sprinklers found"
    elif clear_ok:
        clear_msg = (
            f"All {checked_count} overhead MEP segments/sprinklers meet >= {min_clear_height_mm:.1f} mm "
            f"clear height ({underfloor_exempt} under-floor/riser exempt, "
            f"{protected_sprinkler_exempt} containment-protected sprinkler exempt)"
        )
    else:
        def _fmt_clear(v: dict[str, Any]) -> str:
            base = f"{v['name']} underside {v['z_min_mm']:.1f} mm < {min_clear_height_mm:.1f} mm"
            if "proxy_panel" in v:
                return (
                    f"{base} (below {v['proxy_type']} '{v['proxy_panel']}'; "
                    "requires IfcCovering PredefinedType='CLADDING' for protecting_panel)"
                )
            return base

        clear_msg = (
            f"{len(clear_violations)} clear_height violation(s) (< {min_clear_height_mm:.1f} mm): "
            + "; ".join(_fmt_clear(v) for v in clear_violations[:15])
        )
    clear_res = CheckResult(
        name="ifc_clear_height_check",
        passed=clear_ok,
        severity="info" if clear_ok else "fatal",
        message=clear_msg,
        measured={
            "checked_count": checked_count,
            "underfloor_exempt_count": underfloor_exempt,
            "protected_sprinkler_exempt_count": protected_sprinkler_exempt,
            "crah_connection_exempt_count": crah_connection_exempt,
            "containment_panel_count": len(scene.containment_panels),
            "proxy_containment_panels": proxy_containment_names[:25],
            "violation_count": len(clear_violations),
            "violations": clear_violations[:25],
        },
        expected={"min_clear_height_mm": float(min_clear_height_mm), "violation_count": 0},
    )

    # 3. Tray / overhead stack headroom check (>= 300 mm clear vertical gap when XY footprints overlap)
    overhead_segs = [s for s in segments if s.z_max > floor_z + _PLAN_EPS_MM]
    stack_violations: list[dict[str, Any]] = []
    stacked_pairs = 0
    for idx, a in enumerate(segments):
        for b in segments[idx + 1 :]:
            ox = min(a.x_max, b.x_max) - max(a.x_min, b.x_min)
            if ox <= _PLAN_EPS_MM:
                continue
            oy = min(a.y_max, b.y_max) - max(a.y_min, b.y_min)
            if oy <= _PLAN_EPS_MM:
                continue
            oz = min(a.z_max, b.z_max) - max(a.z_min, b.z_min)
            if oz > clash_tol_mm:
                continue
            lower, upper = (a, b) if a.z_max <= b.z_max else (b, a)
            gap = upper.z_min - lower.z_max
            if (
                _segment_service_kind(lower) == _segment_service_kind(upper)
                and gap <= _PLAN_EPS_MM
            ):
                continue
            stacked_pairs += 1
            if gap + 1e-6 < min_stack_headroom_mm:
                stack_violations.append(
                    {
                        "lower": lower.name,
                        "upper": upper.name,
                        "gap_mm": round(gap, 2),
                        "lower_z_max_mm": round(lower.z_max, 2),
                        "upper_z_min_mm": round(upper.z_min, 2),
                        "raise_upper_z_mm": round(min_stack_headroom_mm - gap, 1),
                    }
                )
    stack_ok = len(stack_violations) == 0
    if not segments:
        stack_msg = "No 3D overhead MEP segments found"
    elif stack_ok:
        stack_msg = (
            f"All {stacked_pairs} stacked overhead MEP pair(s) meet >= {min_stack_headroom_mm:.1f} mm headroom"
        )
    else:
        stack_msg = (
            f"{len(stack_violations)} tray_stack_headroom violation(s) (< {min_stack_headroom_mm:.1f} mm): "
            + "; ".join(
                f"{v['lower']} below {v['upper']} gap {v['gap_mm']:.1f} mm < {min_stack_headroom_mm:.1f} mm"
                for v in stack_violations[:15]
            )
        )
    stack_res = CheckResult(
        name="ifc_tray_stack_headroom_check",
        passed=stack_ok,
        severity="info" if stack_ok else "fatal",
        message=stack_msg,
        measured={
            "overhead_segment_count": len(overhead_segs),
            "checked_segment_count": len(segments),
            "stacked_pair_count": stacked_pairs,
            "violation_count": len(stack_violations),
            "violations": stack_violations[:25],
        },
        expected={"min_stack_headroom_mm": float(min_stack_headroom_mm), "violation_count": 0},
    )

    return [clash_res, clear_res, stack_res]


def _ifc_outputs(root: Path) -> list[Path]:
    out = root / _MODEL_DIR / "output"
    if not out.is_dir():
        return []
    return sorted(path for path in out.glob("*.ifc") if path.is_file())


def _resolve_deliverable(root: Path, spec: str) -> Path:
    parts = Path(spec).parts
    if _MODEL_DIR in parts:
        idx = parts.index(_MODEL_DIR)
        return root.joinpath(*parts[idx:])
    return root / spec.lstrip("/")


def _is_assign_system_relating_kwarg_call(node: ast.Call) -> bool:
    if not any(kw.arg == "relating_system" for kw in node.keywords):
        return False
    func = node.func
    if isinstance(func, ast.Attribute) and func.attr == "assign_system":
        return True
    if isinstance(func, ast.Name) and func.id == "assign_system":
        return True
    is_run = (isinstance(func, ast.Attribute) and func.attr == "run") or (
        isinstance(func, ast.Name) and func.id == "run"
    )
    if is_run:
        if (
            node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "system.assign_system"
        ):
            return True
        for kw in node.keywords:
            if (
                kw.arg == "usecase"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value == "system.assign_system"
            ):
                return True
    return False


def _find_assign_system_relating_kwarg_lines(tree: ast.AST) -> list[int]:
    lines = {
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _is_assign_system_relating_kwarg_call(node)
    }
    return sorted(lines)


def _emit_routed_repair_directives(
    ifc_name: str, routed: CheckResult, repair_directives: list[str]
) -> None:
    if routed.passed:
        return
    routed_val = float(routed.measured.get("routed_mm", 0.0))
    details = routed.measured.get("unreached_details") or []
    unreached = routed.measured.get("unreached_consumers") or []
    if routed_val <= 0.0:
        suffix = f" (unreached: {', '.join(unreached[:25])})" if unreached else ""
        repair_directives.append(
            f"{ifc_name}: Populate non-zero routed IfcFlowSegment/IfcFlowFitting geometry and connect consumers{suffix}."
        )
        return
    detailed_labels: set[str] = set()
    for d in details:
        label = str(d["label"])
        detailed_labels.add(label)
        dx = float(d["dx_mm"])
        dy = float(d["dy_mm"])
        dz = float(d["dz_mm"])
        dist = float(d["dist_mm"])
        if dist <= 100.0:
            repair_directives.append(
                f"{ifc_name}: Consumer {label} is within {dist:.2f} mm of a routed endpoint "
                f"(dx_mm={dx:.2f}, dy_mm={dy:.2f}, dz_mm={dz:.2f}, dist_mm={dist:.2f}) but disconnected; "
                "add IfcRelConnectsPorts/IfcRelConnectsElements."
            )
        else:
            repair_directives.append(
                f"{ifc_name}: Consumer {label} has a proximity gap "
                f"(dx_mm={dx:.2f}, dy_mm={dy:.2f}, dz_mm={dz:.2f}, dist_mm={dist:.2f}); "
                "extend routed branch by relative delta and connect via IfcRelConnectsPorts/IfcRelConnectsElements."
            )
    for label in unreached:
        if label not in detailed_labels:
            repair_directives.append(
                f"{ifc_name}: Connect unreached consumer {label} via IfcRelConnectsPorts/IfcRelConnectsElements."
            )


def _emit_z_clearance_repair_directives(
    ifc_name: str, z_check: CheckResult, repair_directives: list[str]
) -> None:
    if z_check.passed:
        return
    if z_check.name == "ifc_hard_clash_check":
        for c in z_check.measured.get("clashes") or []:
            ox, oy, oz = c["overlap_mm"]
            evs = c.get("escape_vectors") or []
            if evs:
                top = evs[0]
                repair_directives.append(
                    f"{ifc_name}: Hard clash {c['a']} x {c['b']} ({ox:.1f}x{oy:.1f}x{oz:.1f} mm): "
                    f"shift {top['element']} along min_escape_axis {top['direction']} by {top['shift_mm']:.2f} mm "
                    f"(dx_mm={top['dx_mm']:.2f}, dy_mm={top['dy_mm']:.2f}, dz_mm={top['dz_mm']:.2f})."
                )
            else:
                repair_directives.append(
                    f"{ifc_name}: Hard clash {c['a']} x {c['b']} ({ox:.1f}x{oy:.1f}x{oz:.1f} mm): "
                    "reroute one segment to eliminate 3D overlap while preserving >= 2600 mm clear height and >= 300 mm stack headroom."
                )
    elif z_check.name == "ifc_clear_height_check":
        min_clear = float(z_check.expected.get("min_clear_height_mm", 2600.0))
        for v in z_check.measured.get("violations") or []:
            if "proxy_panel" in v:
                repair_directives.append(
                    f"{ifc_name}: Clear height violation on {v['name']} (z_min_mm={v['z_min_mm']:.1f} < {min_clear:.1f}): "
                    f"convert_to_IfcCovering(PredefinedType='CLADDING') for {v['proxy_panel']} "
                    f"(or raise {v['name']} by raise_z_mm={v['raise_z_mm']:.1f} mm)."
                )
            else:
                repair_directives.append(
                    f"{ifc_name}: Clear height violation on {v['name']} (z_min_mm={v['z_min_mm']:.1f} < {min_clear:.1f}): "
                    f"raise {v['name']} by raise_z_mm={v['raise_z_mm']:.1f} mm."
                )
    elif z_check.name == "ifc_tray_stack_headroom_check":
        min_headroom = float(z_check.expected.get("min_stack_headroom_mm", 300.0))
        for v in z_check.measured.get("violations") or []:
            repair_directives.append(
                f"{ifc_name}: Tray stack headroom violation between {v['lower']} and {v['upper']} "
                f"([{v['lower_z_max_mm']:.2f}, {v['upper_z_min_mm']:.2f}] mm, gap={v['gap_mm']:.2f} < {min_headroom:.1f} mm): "
                f"raise {v['upper']} by raise_upper_z_mm={v['raise_upper_z_mm']:.1f} mm."
            )


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict[str, Any]:
    """Check the TASK_SPEC solution.py path under ``root_dir``.

    The file must be non-empty UTF-8 Python that defines a function and contains
    at least one digit (quantitative routing content). ZIP magic and missing
    paths are blocking.
    """
    root = Path(root_dir)
    checks: list[dict[str, Any]] = []
    blocking: list[str] = []
    repair_directives: list[str] = []
    spec = TASK_SPEC["deliverables"][0]
    path = _resolve_deliverable(root, spec)
    if not path.is_file():
        blocking.append(f"Missing deliverable: {path}")
        checks.append(
            CheckResult(
                name="deliverable_exists",
                passed=False,
                severity="fatal",
                message=f"Expected solution.py at {path}",
                measured={"exists": 0.0},
                expected={"exists": 1.0},
            ).to_dict()
        )
    else:
        raw = path.read_bytes()
        if raw.startswith(b"PK"):
            blocking.append("Deliverable is a ZIP archive, not a Python module")
            checks.append(
                CheckResult(
                    name="deliverable_not_zip",
                    passed=False,
                    severity="fatal",
                    message="File begins with PK zip magic",
                    measured={"zip_magic": 1.0},
                    expected={"zip_magic": 0.0},
                ).to_dict()
            )
        elif len(raw.strip()) == 0:
            blocking.append("Deliverable is empty")
            checks.append(
                CheckResult(
                    name="deliverable_nonempty",
                    passed=False,
                    severity="fatal",
                    message="solution.py is empty",
                    measured={"bytes": 0.0},
                    expected={"bytes_gt": 0.0},
                ).to_dict()
            )
        else:
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                blocking.append("Deliverable is not valid UTF-8 Python")
                text = ""
            syntax_ok = False
            parsed_tree: ast.AST | None = None
            if text:
                try:
                    parsed_tree = ast.parse(text)
                    syntax_ok = True
                except SyntaxError as exc:
                    blocking.append(f"solution.py has a Python syntax error: {exc.msg}")
            has_def = bool(re.search(r"^\s*(?:async\s+)?def\s+\w+\s*\(", text, re.MULTILINE))
            has_number = bool(re.search(r"\d", text))
            ok = bool(text) and syntax_ok and has_def and has_number
            if not ok and (not text or syntax_ok):
                blocking.append(
                    "solution.py must define a function and include quantitative route data"
                )
            checks.append(
                CheckResult(
                    name="deliverable_structure",
                    passed=ok,
                    severity="info" if ok else "fatal",
                    message=(
                        "Python function with numeric routing content"
                        if ok
                        else "Invalid Python syntax, missing function definition, or missing numeric content"
                    ),
                    measured={
                        "has_def": 1.0 if has_def else 0.0,
                        "has_number": 1.0 if has_number else 0.0,
                    },
                    expected={"has_def": 1.0, "has_number": 1.0},
                ).to_dict()
            )
            if syntax_ok and parsed_tree is not None:
                bad_assign_lines = _find_assign_system_relating_kwarg_lines(parsed_tree)
                if bad_assign_lines:
                    line_list = ", ".join(str(ln) for ln in bad_assign_lines)
                    blocking.append(
                        f"solution.py: system.assign_system(..., relating_system=...) on line(s) {line_list} causes ifcopenshell TypeError; use system=..."
                    )
                    checks.append(
                        CheckResult(
                            name="solution_assign_system_kwarg",
                            passed=False,
                            severity="fatal",
                            message=(
                                "solution.py passes relating_system=... to system.assign_system "
                                f"on line(s) {line_list}; use system=..."
                            ),
                            measured={"bad_lines": bad_assign_lines, "count": len(bad_assign_lines)},
                            expected={"bad_call_count": 0},
                        ).to_dict()
                    )
                    for ln in bad_assign_lines:
                        repair_directives.append(
                            f"Replace relating_system=... with system=... in system.assign_system(...) (line {ln}) to avoid ifcopenshell TypeError."
                        )
    for ifc_path in _ifc_outputs(root):
        try:
            ifc_text = ifc_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            ifc_text = ""
        routed = check_routed_ifc_text(ifc_text)
        checks.append(routed.to_dict())
        if not routed.passed:
            blocking.append(f"{ifc_path.name}: {routed.message}")
            _emit_routed_repair_directives(ifc_path.name, routed, repair_directives)
        for z_check in check_ifc_mep_z_clearances(ifc_text):
            checks.append(z_check.to_dict())
            if not z_check.passed:
                blocking.append(f"{ifc_path.name}: {z_check.message}")
                _emit_z_clearance_repair_directives(ifc_path.name, z_check, repair_directives)
    if final_message.strip():
        checks.append(
            CheckResult(
                name="final_message_recorded",
                passed=True,
                severity="info",
                message="final_message is recorded; grading remains file-based",
                measured={"chars": float(len(final_message))},
                expected={"file_based_grading": 1.0},
            ).to_dict()
        )
    n = len(checks)
    n_pass = sum(1 for c in checks if c["passed"])
    if n and n_pass == n and not blocking:
        score = 1.0
    elif n:
        score = n_pass / n
    else:
        score = 0.0
    dedup_directives = list(dict.fromkeys(repair_directives))
    return {
        "passed": bool(n) and n_pass == n and not blocking,
        "score_estimate": float(score),
        "checks": checks,
        "blocking_errors": blocking,
        "repair_directives": dedup_directives,
    }
