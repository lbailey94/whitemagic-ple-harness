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


_ROUTED_TYPES = {
    "IFCFLOWSEGMENT",
    "IFCPIPESEGMENT",
    "IFCDUCTSEGMENT",
    "IFCCABLECARRIERSEGMENT",
    "IFCFLOWFITTING",
    "IFCPIPEFITTING",
    "IFCDUCTFITTING",
    "IFCCABLECARRIERFITTING",
}
_CONSUMER_TYPES = {"IFCFLOWTERMINAL", "IFCENERGYCONVERSIONDEVICE"}
_PROXIMITY_MM = 1500.0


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


def check_routed_ifc_text(text: str) -> CheckResult:
    """Require IfcFlowSegment/IfcFlowFitting length > 0 and reached consumers.

    Measured length is taken from the file. The message names unreached consumers
    and does not propose coordinates, a target length, or a route.
    """
    raw = text or ""
    scale = 1.0
    if re.search(r"IFCSIUNIT\s*\([^)]*'LENGTHUNIT'\s*,\s*\$\s*,\s*\.METRE\.", raw, re.I):
        scale = 1000.0
    elif re.search(r"IFCSIUNIT\s*\([^)]*'LENGTHUNIT'\s*,\s*\.CENTI\.", raw, re.I):
        scale = 10.0

    entities: dict[int, tuple[str, str]] = {}
    for match in re.finditer(
        r"#(\d+)\s*=\s*(IFC[A-Z0-9_]+)\s*\(([^;]*?)\)\s*;", raw, re.I | re.S
    ):
        entities[int(match.group(1))] = (match.group(2).upper(), match.group(3))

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
    for eid, label, cpos in consumers:
        ok = eid in reached
        if not ok and cpos is not None and endpoints:
            ok = any(_pt_dist(cpos, ep) <= _PROXIMITY_MM for ep in endpoints)
        if not ok:
            unreached.append(label)
    unreached = _surface_unreached(unreached)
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
        measured={"routed_mm": float(routed_mm), "unreached_consumers": list(unreached)},
        expected={"routed_mm_gt": 0.0, "unreached_consumers": []},
    )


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


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict[str, Any]:
    """Check the TASK_SPEC solution.py path under ``root_dir``.

    The file must be non-empty UTF-8 Python that defines a function and contains
    at least one digit (quantitative routing content). ZIP magic and missing
    paths are blocking.
    """
    root = Path(root_dir)
    checks: list[dict[str, Any]] = []
    blocking: list[str] = []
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
            if text:
                try:
                    ast.parse(text)
                    syntax_ok = True
                except SyntaxError as exc:
                    blocking.append(f"solution.py has a Python syntax error: {exc.msg}")
            has_def = bool(re.search(r"^\s*(?:async\s+)?def\s+\w+\s*\(", text, re.M))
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
    for ifc_path in _ifc_outputs(root):
        try:
            ifc_text = ifc_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            ifc_text = ""
        routed = check_routed_ifc_text(ifc_text)
        checks.append(routed.to_dict())
        if not routed.passed:
            blocking.append(f"{ifc_path.name}: {routed.message}")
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
    return {
        "passed": bool(n) and n_pass == n and not blocking,
        "score_estimate": float(score),
        "checks": checks,
        "blocking_errors": blocking,
    }
