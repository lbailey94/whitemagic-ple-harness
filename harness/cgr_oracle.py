# Copyright 2026 WhiteMagic Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Strictly domain-general Counterexample-Guided Repair (CGR) Feasibility Oracle.

Provides zero-network, deterministic symbolic feasibility checks over arbitrary
engineering deliverables with ZERO task-specific names or constants:
  1. Generic 3D AABB / bounding-box minimal-core clash & vertical-gap enumerator
     for any `.ifc` model (uses `ifcopenshell` when installed, with a pure-Python
     STEP/IFC4 placement + extrusion fallback).
  2. Generic spec-to-deliverable input-citation completeness checker for any
     structured report, workbook, or ZIP archive.
  3. Generic multi-scenario `argmax` governing-case cross-checker across any
     scenario table and summary table (auto-detected from headers or explicit).
"""

from __future__ import annotations

import io
import math
import re
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Generic 3D AABB types & IFC STEP fallback parser
# ---------------------------------------------------------------------------

_NON_SOLID_IFC_TYPES = frozenset({
    "IFCPROJECT",
    "IFCSITE",
    "IFCBUILDING",
    "IFCBUILDINGSTOREY",
    "IFCSPACE",
    "IFCOPENINGELEMENT",
    "IFCGRID",
    "IFCGRIDAXIS",
    "IFCANNOTATION",
    "IFCDISTRIBUTIONSYSTEM",
    "IFCSYSTEM",
})

_DEFAULT_SKIP_PAIR_TYPES = frozenset({
    "IFCSLAB",
    "IFCWALL",
    "IFCWALLSTANDARDCASE",
    "IFCROOF",
})

_MEP_SEGMENT_IFC_TYPES = frozenset({
    "IFCCABLECARRIERSEGMENT",
    "IFCCABLESEGMENT",
    "IFCPIPESEGMENT",
    "IFCDUCTSEGMENT",
    "IFCFLOWSEGMENT",
})


@dataclass(frozen=True)
class EntityAABB:
    """Axis-aligned bounding box in millimetres for a single 3D entity."""

    entity_id: str
    entity_type: str
    min_x: float
    min_y: float
    min_z: float
    max_x: float
    max_y: float
    max_z: float
    name: str = ""

    @property
    def label(self) -> str:
        return self.name or self.entity_id

    @property
    def bbox(self) -> tuple[float, float, float, float, float, float]:
        return (
            round(self.min_x, 2),
            round(self.min_y, 2),
            round(self.min_z, 2),
            round(self.max_x, 2),
            round(self.max_y, 2),
            round(self.max_z, 2),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ClashCounterexample:
    """Minimal-core 3D AABB overlap counterexample between two entities."""

    id_a: str
    id_b: str
    entity_type_a: str
    entity_type_b: str
    overlap_mm: float
    overlap_axes_mm: tuple[float, float, float]
    overlap_vol_mm3: float
    kind: str = "aabb_overlap"
    detail: str = ""

    def as_tuple(self) -> tuple[str, str, str, str, float]:
        return (
            self.id_a,
            self.id_b,
            self.entity_type_a,
            self.entity_type_b,
            self.overlap_mm,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class IFCClashReport:
    """Aggregate report from generic 3D AABB clash & clearance enumeration."""

    ok: bool
    entity_count: int
    total_clashes: int
    total_vertical_gap_violations: int
    top_clashes: list[ClashCounterexample] = field(default_factory=list)
    top_gap_violations: list[ClashCounterexample] = field(default_factory=list)
    parser: str = "step_fallback"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "entity_count": self.entity_count,
            "total_clashes": self.total_clashes,
            "total_vertical_gap_violations": self.total_vertical_gap_violations,
            "top_clashes": [c.to_dict() for c in self.top_clashes],
            "top_gap_violations": [c.to_dict() for c in self.top_gap_violations],
            "parser": self.parser,
            "error": self.error,
        }


# --- minimal 3x4 affine math (no numpy required) ---

Vec3 = tuple[float, float, float]
Mat4 = tuple[
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
]

_IDENTITY: Mat4 = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)


def _norm3(v: Vec3) -> Vec3:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n < 1e-12:
        return (0.0, 0.0, 1.0)
    return (v[0] / n, v[1] / n, v[2] / n)


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _mat4_mul(a: Mat4, b: Mat4) -> Mat4:
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4))
        for i in range(4)
    )  # type: ignore[return-value]


def _mat4_apply(m: Mat4, p: Vec3) -> Vec3:
    return (
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    )


def _axis2_placement_3d_mat(
    origin: Vec3,
    axis_z: Vec3 | None,
    ref_x: Vec3 | None,
) -> Mat4:
    z = _norm3(axis_z) if axis_z is not None else (0.0, 0.0, 1.0)
    if ref_x is not None:
        dot_xz = _dot(ref_x, z)
        rx = (ref_x[0] - dot_xz * z[0], ref_x[1] - dot_xz * z[1], ref_x[2] - dot_xz * z[2])
        if math.sqrt(_dot(rx, rx)) < 1e-9:
            rx = (1.0, 0.0, 0.0) if abs(z[0]) < 0.9 else (0.0, 1.0, 0.0)
        x = _norm3(rx)
    else:
        fallback = (1.0, 0.0, 0.0) if abs(z[0]) < 0.9 else (0.0, 1.0, 0.0)
        dot_xz = _dot(fallback, z)
        x = _norm3((fallback[0] - dot_xz * z[0], fallback[1] - dot_xz * z[1], fallback[2] - dot_xz * z[2]))
    y = _norm3(_cross(z, x))
    return (
        (x[0], y[0], z[0], origin[0]),
        (x[1], y[1], z[1], origin[1]),
        (x[2], y[2], z[2], origin[2]),
        (0.0, 0.0, 0.0, 1.0),
    )


# --- pure-Python STEP parser ---

_STEP_LINE_RE = re.compile(r"^\s*#(\d+)\s*=\s*([A-Z0-9_]+)\s*\((.*)\)\s*;\s*$")
_STEP_REF_RE = re.compile(r"#(\d+)")
_STEP_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[Ee][-+]?\d+)?")


def _split_step_args(arg_str: str) -> list[str]:
    """Split top-level comma-separated STEP entity arguments."""
    args: list[str] = []
    depth = 0
    in_str = False
    start = 0
    i = 0
    n = len(arg_str)
    while i < n:
        ch = arg_str[i]
        if ch == "'":
            if in_str and i + 1 < n and arg_str[i + 1] == "'":
                i += 2
                continue
            in_str = not in_str
        elif not in_str:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0:
                args.append(arg_str[start:i].strip())
                start = i + 1
        i += 1
    tail = arg_str[start:].strip()
    if tail or args:
        args.append(tail)
    return args


def _step_ref(token: str) -> int | None:
    t = token.strip()
    if t.startswith("#") and t[1:].isdigit():
        return int(t[1:])
    return None


def _step_refs(token: str) -> list[int]:
    return [int(m) for m in _STEP_REF_RE.findall(token)]


def _step_str(token: str) -> str:
    t = token.strip()
    if len(t) >= 2 and t[0] == "'" and t[-1] == "'":
        return t[1:-1].replace("''", "'")
    return ""


def _step_float(token: str, default: float = 0.0) -> float:
    m = _STEP_NUM_RE.search(token)
    return float(m.group(0)) if m else default


def _step_tuple_floats(token: str) -> tuple[float, ...]:
    inner = token.strip()
    if inner.startswith("(") and inner.endswith(")"):
        inner = inner[1:-1]
    return tuple(float(m) for m in _STEP_NUM_RE.findall(inner))


def _parse_step_entities(ifc_text: str) -> dict[int, tuple[str, list[str]]]:
    entities: dict[int, tuple[str, list[str]]] = {}
    buf = ""
    for raw_line in ifc_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("/*"):
            continue
        if line.startswith("#"):
            buf = line
        elif buf:
            buf += " " + line
        else:
            continue
        if buf.endswith(";"):
            m = _STEP_LINE_RE.match(buf)
            if m:
                eid = int(m.group(1))
                etype = m.group(2).upper()
                args = _split_step_args(m.group(3))
                entities[eid] = (etype, args)
            buf = ""
    return entities


def _detect_length_unit_to_mm(entities: dict[int, tuple[str, list[str]]]) -> float:
    """Return multiplier converting IFC length coordinates to millimetres."""
    for etype, args in entities.values():
        if etype == "IFCSIUNIT" and len(args) >= 4:
            unit_type = args[1].strip().upper()
            prefix = args[2].strip().upper()
            name = args[3].strip().upper()
            if "LENGTHUNIT" in unit_type and "METRE" in name:
                if "MILLI" in prefix:
                    return 1.0
                if "CENTI" in prefix:
                    return 10.0
                if "DECI" in prefix:
                    return 100.0
                if "KILO" in prefix:
                    return 1_000_000.0
                return 1000.0
    return 1000.0


def _resolve_placement_mat(
    eid: int | None,
    entities: dict[int, tuple[str, list[str]]],
    cache: dict[int, Mat4],
    depth: int = 0,
) -> Mat4:
    if eid is None or depth > 32:
        return _IDENTITY
    if eid in cache:
        return cache[eid]
    rec = entities.get(eid)
    if rec is None:
        return _IDENTITY
    etype, args = rec
    if etype == "IFCLOCALPLACEMENT" and len(args) >= 2:
        parent_id = _step_ref(args[0])
        rel_id = _step_ref(args[1])
        parent_mat = _resolve_placement_mat(parent_id, entities, cache, depth + 1)
        rel_mat = _resolve_placement_mat(rel_id, entities, cache, depth + 1)
        out = _mat4_mul(parent_mat, rel_mat)
        cache[eid] = out
        return out
    if etype == "IFCAXIS2PLACEMENT3D" and len(args) >= 1:
        origin = (0.0, 0.0, 0.0)
        loc_id = _step_ref(args[0])
        if loc_id is not None and loc_id in entities and entities[loc_id][0] == "IFCCARTESIANPOINT":
            coords = _step_tuple_floats(entities[loc_id][1][0])
            if len(coords) >= 2:
                origin = (coords[0], coords[1], coords[2] if len(coords) >= 3 else 0.0)
        axis_z: Vec3 | None = None
        if len(args) >= 2:
            aid = _step_ref(args[1])
            if aid is not None and aid in entities and entities[aid][0] == "IFCDIRECTION":
                d = _step_tuple_floats(entities[aid][1][0])
                if len(d) >= 3:
                    axis_z = (d[0], d[1], d[2])
        ref_x: Vec3 | None = None
        if len(args) >= 3:
            rid = _step_ref(args[2])
            if rid is not None and rid in entities and entities[rid][0] == "IFCDIRECTION":
                d = _step_tuple_floats(entities[rid][1][0])
                if len(d) >= 3:
                    ref_x = (d[0], d[1], d[2])
        out = _axis2_placement_3d_mat(origin, axis_z, ref_x)
        cache[eid] = out
        return out
    return _IDENTITY


def _axis2_placement_2d_local(
    pid: int | None,
    entities: dict[int, tuple[str, list[str]]],
) -> tuple[float, float, float, float]:
    """Return (cx, cy, cos_t, sin_t) for an IfcAxis2Placement2D."""
    if pid is None or pid not in entities:
        return (0.0, 0.0, 1.0, 0.0)
    etype, args = entities[pid]
    if etype != "IFCAXIS2PLACEMENT2D" or not args:
        return (0.0, 0.0, 1.0, 0.0)
    cx, cy = 0.0, 0.0
    loc_id = _step_ref(args[0])
    if loc_id is not None and loc_id in entities and entities[loc_id][0] == "IFCCARTESIANPOINT":
        c = _step_tuple_floats(entities[loc_id][1][0])
        if len(c) >= 2:
            cx, cy = c[0], c[1]
    cos_t, sin_t = 1.0, 0.0
    if len(args) >= 2:
        did = _step_ref(args[1])
        if did is not None and did in entities and entities[did][0] == "IFCDIRECTION":
            d = _step_tuple_floats(entities[did][1][0])
            if len(d) >= 2:
                n = math.hypot(d[0], d[1])
                if n > 1e-9:
                    cos_t, sin_t = d[0] / n, d[1] / n
    return (cx, cy, cos_t, sin_t)


def _profile_local_points(
    prof_id: int | None,
    entities: dict[int, tuple[str, list[str]]],
) -> list[tuple[float, float]]:
    if prof_id is None or prof_id not in entities:
        return []
    ptype, pargs = entities[prof_id]
    if ptype == "IFCRECTANGLEPROFILEDEF" and len(pargs) >= 5:
        pos_id = _step_ref(pargs[2])
        wx = _step_float(pargs[3])
        dy = _step_float(pargs[4])
        cx, cy, ct, st = _axis2_placement_2d_local(pos_id, entities)
        hx, hy = wx / 2.0, dy / 2.0
        pts = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
        return [(cx + ct * x - st * y, cy + st * x + ct * y) for x, y in pts]
    if ptype == "IFCCIRCLEPROFILEDEF" and len(pargs) >= 4:
        pos_id = _step_ref(pargs[2])
        r = _step_float(pargs[3])
        cx, cy, _, _ = _axis2_placement_2d_local(pos_id, entities)
        return [(cx - r, cy - r), (cx + r, cy - r), (cx + r, cy + r), (cx - r, cy + r)]
    if ptype == "IFCARBITRARYCLOSEDPROFILEDEF" and len(pargs) >= 3:
        curve_id = _step_ref(pargs[2])
        if curve_id is not None and curve_id in entities:
            ctype, cargs = entities[curve_id]
            if ctype == "IFCPOLYLINE" and cargs:
                pts_2d: list[tuple[float, float]] = []
                for rid in _step_refs(cargs[0]):
                    if rid in entities and entities[rid][0] == "IFCCARTESIANPOINT":
                        coords = _step_tuple_floats(entities[rid][1][0])
                        if len(coords) >= 2:
                            pts_2d.append((coords[0], coords[1]))
                return pts_2d
    return []


def _item_world_points(
    item_id: int,
    parent_mat: Mat4,
    entities: dict[int, tuple[str, list[str]]],
    cache: dict[int, Mat4],
) -> list[Vec3]:
    rec = entities.get(item_id)
    if rec is None:
        return []
    itype, iargs = rec
    if itype == "IFCEXTRUDEDAREASOLID" and len(iargs) >= 4:
        prof_pts = _profile_local_points(_step_ref(iargs[0]), entities)
        if not prof_pts:
            return []
        solid_mat = _resolve_placement_mat(_step_ref(iargs[1]), entities, cache)
        world_mat = _mat4_mul(parent_mat, solid_mat)
        dir_id = _step_ref(iargs[2])
        ext_dir: Vec3 = (0.0, 0.0, 1.0)
        if dir_id is not None and dir_id in entities and entities[dir_id][0] == "IFCDIRECTION":
            d = _step_tuple_floats(entities[dir_id][1][0])
            if len(d) >= 3:
                ext_dir = _norm3((d[0], d[1], d[2]))
        depth = _step_float(iargs[3])
        dx, dy, dz = ext_dir[0] * depth, ext_dir[1] * depth, ext_dir[2] * depth
        pts: list[Vec3] = []
        for x, y in prof_pts:
            pts.append(_mat4_apply(world_mat, (x, y, 0.0)))
            pts.append(_mat4_apply(world_mat, (x + dx, y + dy, dz)))
        return pts
    if itype == "IFCMAPPEDITEM" and len(iargs) >= 1:
        # Handle representation map lightly if encountered
        rep_map_id = _step_ref(iargs[0])
        if rep_map_id is not None and rep_map_id in entities:
            rm_type, rm_args = entities[rep_map_id]
            if rm_type == "IFCREPRESENTATIONMAP" and len(rm_args) >= 2:
                map_mat = _resolve_placement_mat(_step_ref(rm_args[0]), entities, cache)
                mapped_rep_id = _step_ref(rm_args[1])
                if mapped_rep_id is not None and mapped_rep_id in entities:
                    _, mr_args = entities[mapped_rep_id]
                    if len(mr_args) >= 4:
                        comb = _mat4_mul(parent_mat, map_mat)
                        out: list[Vec3] = []
                        for sub_id in _step_refs(mr_args[3]):
                            out.extend(_item_world_points(sub_id, comb, entities, cache))
                        return out
    if itype == "IFCSWEPTDISKSOLID" and len(iargs) >= 2:
        directrix_id = _step_ref(iargs[0])
        radius = _step_float(iargs[1])
        pts_d: list[Vec3] = []
        if directrix_id is not None and directrix_id in entities:
            dtype, dargs = entities[directrix_id]
            if dtype == "IFCPOLYLINE" and dargs:
                for rid in _step_refs(dargs[0]):
                    if rid in entities and entities[rid][0] == "IFCCARTESIANPOINT":
                        coords = _step_tuple_floats(entities[rid][1][0])
                        if len(coords) >= 2:
                            z = coords[2] if len(coords) >= 3 else 0.0
                            wp = _mat4_apply(parent_mat, (coords[0], coords[1], z))
                            if radius > 0.0:
                                pts_d.append((wp[0] - radius, wp[1] - radius, wp[2] - radius))
                                pts_d.append((wp[0] + radius, wp[1] + radius, wp[2] + radius))
                            else:
                                pts_d.append(wp)
        return pts_d
    if itype in ("IFCPOLYGONALFACESET", "IFCTRIANGULATEDFACESET") and len(iargs) >= 1:
        plist_id = _step_ref(iargs[0])
        if plist_id is not None and plist_id in entities and entities[plist_id][0] == "IFCCARTESIANPOINTLIST3D":
            pl_args = entities[plist_id][1]
            if pl_args:
                nums = [float(m) for m in _STEP_NUM_RE.findall(pl_args[0])]
                pts_f: list[Vec3] = []
                for k in range(0, len(nums) - 2, 3):
                    pts_f.append(_mat4_apply(parent_mat, (nums[k], nums[k + 1], nums[k + 2])))
                return pts_f
    if itype in ("IFCBOOLEANRESULT", "IFCBOOLEANCLIPPINGRESULT") and len(iargs) >= 2:
        op1 = _step_ref(iargs[1])
        if op1 is not None:
            return _item_world_points(op1, parent_mat, entities, cache)
    return []


def extract_ifc_aabbs_step(ifc_path_or_text: str | Path) -> list[EntityAABB]:
    """Pure-Python STEP/IFC4 parser extracting world-space AABBs in mm."""
    if isinstance(ifc_path_or_text, Path) or (
        isinstance(ifc_path_or_text, str) and "\n" not in ifc_path_or_text and Path(ifc_path_or_text).exists()
    ):
        text = Path(ifc_path_or_text).read_text(encoding="utf-8", errors="replace")
    else:
        text = str(ifc_path_or_text)
    entities = _parse_step_entities(text)
    if not entities:
        return []
    scale_mm = _detect_length_unit_to_mm(entities)
    mat_cache: dict[int, Mat4] = {}
    boxes: list[EntityAABB] = []

    for eid, (etype, args) in entities.items():
        if etype in _NON_SOLID_IFC_TYPES or len(args) < 7:
            continue
        # Standard IfcProduct attribute layout:
        # (GlobalId, OwnerHistory, Name, Description, ObjectType, ObjectPlacement, Representation, ...)
        placement_id = _step_ref(args[5])
        rep_id = _step_ref(args[6])
        if placement_id is None or rep_id is None:
            continue
        if rep_id not in entities or entities[rep_id][0] != "IFCPRODUCTDEFINITIONSHAPE":
            continue
        name = _step_str(args[2])
        pds_args = entities[rep_id][1]
        if len(pds_args) < 3:
            continue
        shape_rep_ids = _step_refs(pds_args[2])
        world_mat = _resolve_placement_mat(placement_id, entities, mat_cache)
        world_pts: list[Vec3] = []
        for srid in shape_rep_ids:
            srec = entities.get(srid)
            if srec is None or srec[0] != "IFCSHAPEREPRESENTATION" or len(srec[1]) < 4:
                continue
            for item_id in _step_refs(srec[1][3]):
                world_pts.extend(_item_world_points(item_id, world_mat, entities, mat_cache))
        if not world_pts:
            continue
        xs = [p[0] * scale_mm for p in world_pts]
        ys = [p[1] * scale_mm for p in world_pts]
        zs = [p[2] * scale_mm for p in world_pts]
        boxes.append(
            EntityAABB(
                entity_id=name or f"#{eid}",
                entity_type=etype,
                min_x=min(xs),
                min_y=min(ys),
                min_z=min(zs),
                max_x=max(xs),
                max_y=max(ys),
                max_z=max(zs),
                name=name,
            )
        )
    return boxes


def extract_ifc_aabbs(ifc_path: str | Path) -> tuple[list[EntityAABB], str]:
    """Extract world-space AABBs (mm) using ifcopenshell if available, else STEP fallback."""
    path = Path(ifc_path)
    try:
        import ifcopenshell  # type: ignore[import-not-found]
        import ifcopenshell.geom  # type: ignore[import-not-found]

        model = ifcopenshell.open(str(path))
        unit_scale_mm = 1000.0
        for u in model.by_type("IfcSIUnit"):
            if getattr(u, "UnitType", "") == "LENGTHUNIT" and getattr(u, "Name", "") == "METRE":
                prefix = getattr(u, "Prefix", None)
                if prefix == "MILLI":
                    unit_scale_mm = 1.0
                elif prefix == "CENTI":
                    unit_scale_mm = 10.0
                break
        # ifcopenshell.geom returns vertices in metres regardless of file unit prefix
        _ = unit_scale_mm
        settings = ifcopenshell.geom.settings()
        settings.set(settings.USE_WORLD_COORDS, True)
        boxes: list[EntityAABB] = []
        for prod in model.by_type("IfcProduct"):
            etype = prod.is_a().upper()
            if etype in _NON_SOLID_IFC_TYPES or getattr(prod, "Representation", None) is None:
                continue
            try:
                shape = ifcopenshell.geom.create_shape(settings, prod)
                verts = shape.geometry.verts
                if not verts or len(verts) < 9:
                    continue
                xs = [verts[i] * 1000.0 for i in range(0, len(verts), 3)]
                ys = [verts[i] * 1000.0 for i in range(1, len(verts), 3)]
                zs = [verts[i] * 1000.0 for i in range(2, len(verts), 3)]
                name = str(getattr(prod, "Name", "") or "")
                boxes.append(
                    EntityAABB(
                        entity_id=name or f"#{prod.id()}",
                        entity_type=etype,
                        min_x=min(xs),
                        min_y=min(ys),
                        min_z=min(zs),
                        max_x=max(xs),
                        max_y=max(ys),
                        max_z=max(zs),
                        name=name,
                    )
                )
            except Exception:
                continue
        if boxes:
            return boxes, "ifcopenshell"
    except ImportError:
        pass
    except Exception:
        pass
    return extract_ifc_aabbs_step(path), "step_fallback"


def check_aabbs_clashes(
    boxes: Sequence[EntityAABB],
    *,
    tol_mm: float = 2.0,
    top_k: int = 5,
    min_vertical_gap_mm: float | None = None,
    mep_vertical_gap_mm: float | None = None,
    ignore_same_type_pairs: bool = False,
    skip_structural_shell_pairs: bool = True,
    parser_name: str = "aabbs",
) -> IFCClashReport:
    """Enumerate minimal-core 3D AABB overlaps and optional vertical-gap violations."""
    # Sort-and-sweep along X axis for fast exact AABB broad-phase (O(n log n + k))
    ordered = sorted(boxes, key=lambda bx: bx.min_x)
    n = len(ordered)
    clashes: list[ClashCounterexample] = []
    gap_violations: list[ClashCounterexample] = []

    for i in range(n):
        a = ordered[i]
        for j in range(i + 1, n):
            b = ordered[j]
            if b.min_x > a.max_x - tol_mm:
                break
            if ignore_same_type_pairs and a.entity_type == b.entity_type:
                continue
            if (
                skip_structural_shell_pairs
                and a.entity_type in _DEFAULT_SKIP_PAIR_TYPES
                and b.entity_type in _DEFAULT_SKIP_PAIR_TYPES
            ):
                continue

            ox = min(a.max_x, b.max_x) - max(a.min_x, b.min_x)
            oy = min(a.max_y, b.max_y) - max(a.min_y, b.min_y)
            oz = min(a.max_z, b.max_z) - max(a.min_z, b.min_z)

            if ox > tol_mm and oy > tol_mm and oz > tol_mm:
                min_pen = min(ox, oy, oz)
                vol = ox * oy * oz
                clashes.append(
                    ClashCounterexample(
                        id_a=a.label,
                        id_b=b.label,
                        entity_type_a=a.entity_type,
                        entity_type_b=b.entity_type,
                        overlap_mm=round(min_pen, 2),
                        overlap_axes_mm=(round(ox, 2), round(oy, 2), round(oz, 2)),
                        overlap_vol_mm3=round(vol, 1),
                        kind="aabb_overlap",
                        detail=(
                            f"overlap ({ox:.1f}, {oy:.1f}, {oz:.1f}) mm "
                            f"[min={min_pen:.1f} mm]"
                        ),
                    )
                )
            elif ox > tol_mm and oy > tol_mm:
                # Non-overlapping in Z but overlapping in plan (XY)
                if b.min_z >= a.max_z - tol_mm:
                    gap = max(0.0, b.min_z - a.max_z)
                    lo, hi = a, b
                elif a.min_z >= b.max_z - tol_mm:
                    gap = max(0.0, a.min_z - b.max_z)
                    lo, hi = b, a
                else:
                    continue
                if min_vertical_gap_mm is not None and 0.0 <= gap < min_vertical_gap_mm - tol_mm:
                    gap_violations.append(
                        ClashCounterexample(
                            id_a=lo.label,
                            id_b=hi.label,
                            entity_type_a=lo.entity_type,
                            entity_type_b=hi.entity_type,
                            overlap_mm=round(min_vertical_gap_mm - gap, 2),
                            overlap_axes_mm=(round(ox, 2), round(oy, 2), round(gap, 2)),
                            overlap_vol_mm3=0.0,
                            kind="vertical_gap",
                            detail=(
                                f"plan-overlap vertical gap {gap:.1f} mm < "
                                f"{min_vertical_gap_mm:.1f} mm"
                            ),
                        )
                    )
                elif (
                    mep_vertical_gap_mm is not None
                    and a.entity_type in _MEP_SEGMENT_IFC_TYPES
                    and b.entity_type in _MEP_SEGMENT_IFC_TYPES
                    and tol_mm < gap < mep_vertical_gap_mm - tol_mm
                ):
                    gap_violations.append(
                        ClashCounterexample(
                            id_a=lo.label,
                            id_b=hi.label,
                            entity_type_a=lo.entity_type,
                            entity_type_b=hi.entity_type,
                            overlap_mm=round(mep_vertical_gap_mm - gap, 2),
                            overlap_axes_mm=(round(ox, 2), round(oy, 2), round(gap, 2)),
                            overlap_vol_mm3=0.0,
                            kind="vertical_gap",
                            detail=(
                                f"MEP stacked vertical gap {gap:.1f} mm < "
                                f"{mep_vertical_gap_mm:.1f} mm"
                            ),
                        )
                    )

    clashes.sort(key=lambda c: (c.overlap_mm, c.overlap_vol_mm3), reverse=True)
    gap_violations.sort(key=lambda c: c.overlap_mm, reverse=True)
    ok = (not clashes) and (not gap_violations)
    return IFCClashReport(
        ok=ok,
        entity_count=n,
        total_clashes=len(clashes),
        total_vertical_gap_violations=len(gap_violations),
        top_clashes=clashes[: max(1, top_k)],
        top_gap_violations=gap_violations[: max(1, top_k)],
        parser=parser_name,
    )


def check_ifc_aabbs(
    ifc_path: str | Path,
    *,
    tol_mm: float = 2.0,
    top_k: int = 5,
    min_vertical_gap_mm: float | None = None,
    mep_vertical_gap_mm: float | None = None,
    ignore_same_type_pairs: bool = False,
    skip_structural_shell_pairs: bool = True,
) -> IFCClashReport:
    """Inspect any `.ifc` deliverable and return top-k 3D AABB minimal-core clashes."""
    path = Path(ifc_path)
    if not path.exists():
        return IFCClashReport(
            ok=False,
            entity_count=0,
            total_clashes=0,
            total_vertical_gap_violations=0,
            parser="missing",
            error=f"IFC file not found: {path}",
        )
    try:
        boxes, parser = extract_ifc_aabbs(path)
    except Exception as exc:
        return IFCClashReport(
            ok=False,
            entity_count=0,
            total_clashes=0,
            total_vertical_gap_violations=0,
            parser="error",
            error=str(exc),
        )
    return check_aabbs_clashes(
        boxes,
        tol_mm=tol_mm,
        top_k=top_k,
        min_vertical_gap_mm=min_vertical_gap_mm,
        mep_vertical_gap_mm=mep_vertical_gap_mm,
        ignore_same_type_pairs=ignore_same_type_pairs,
        skip_structural_shell_pairs=skip_structural_shell_pairs,
        parser_name=parser,
    )


# ---------------------------------------------------------------------------
# Generic MEP spatial constraint parsing & deterministic checks (Fair-Play)
# ---------------------------------------------------------------------------

_MEP_OVERHEAD_IFC_TYPES = frozenset({
    "IFCFIRESUPPRESSIONTERMINAL",
    "IFCAIRTERMINAL",
    "IFCCABLECARRIERSEGMENT",
    "IFCCABLESEGMENT",
    "IFCPIPESEGMENT",
    "IFCDUCTSEGMENT",
    "IFCFLOWSEGMENT",
})

_MEP_CONSUMER_IFC_TYPES = frozenset({
    "IFCAIRTERMINAL",
    "IFCUNITARYEQUIPMENT",
    "IFCELECTRICDISTRIBUTIONBOARD",
    "IFCELECTRICAPPLIANCE",
    "IFCDISTRIBUTIONCONTROLELEMENT",
    "IFCFURNITURE",
    "IFCSYSTEMFURNITUREELEMENT",
})

_STRUCTURAL_OBSTACLE_IFC_TYPES = frozenset({
    "IFCWALL",
    "IFCWALLSTANDARDCASE",
    "IFCSLAB",
    "IFCCOLUMN",
    "IFCBEAM",
    "IFCROOF",
})


@dataclass(frozen=True)
class SpatialCheckIssue:
    """Single discipline-general MEP spatial constraint violation."""

    check: str
    entity_or_zone: str
    measured: float
    required: float
    unit: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SpatialCheckReport:
    """Aggregate report for a generic MEP spatial constraint check."""

    ok: bool
    checked_count: int
    issues: list[SpatialCheckIssue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checked_count": self.checked_count,
            "issues": [i.to_dict() for i in self.issues],
        }


def _unit_to_mm(val: float, unit: str | None) -> float:
    u = (unit or "mm").strip().lower()
    if u in ("m", "meter", "meters", "metre", "metres"):
        return val * 1000.0
    if u in ("cm",):
        return val * 10.0
    if u in ("ft", "foot", "feet"):
        return val * 304.8
    if u in ("in", "inch", "inches"):
        return val * 25.4
    return val


def parse_mep_spatial_constraints(text: str) -> dict[str, Any]:
    """Dynamically extract generic MEP spatial limits from instruction/spec text.

    Returns a dict with any detected keys (all distances normalized to mm):
      - ``entry_points_mm``: list[tuple[float, float]]
      - ``max_feed_dist_mm``: float | None
      - ``min_row_coverage``: float | None (0..1)
      - ``min_clear_height_mm``: float | None
      - ``min_stack_headroom_mm``: float | None
    """
    src = text or ""
    entry_points: list[tuple[float, float]] = []
    seen_pts: set[tuple[float, float]] = set()
    for m in re.finditer(
        r"(?:service\s*[-_]?\s*entry|feed\s*[-_]?\s*point|entry\s*[-_]?\s*point|"
        r"main\s+feed|utility\s+entry|riser\s+entry|fed\s+(?:from|near|within))"
        r"[^.\n]{0,120}?\(\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)"
        r"(?:\s*,\s*[-+]?\d+(?:\.\d+)?)?\s*\)\s*(mm|cm|m|ft)?",
        src,
        re.IGNORECASE,
    ):
        x = _unit_to_mm(float(m.group(1)), m.group(3))
        y = _unit_to_mm(float(m.group(2)), m.group(3))
        pt = (round(x, 2), round(y, 2))
        if pt not in seen_pts:
            seen_pts.add(pt)
            entry_points.append(pt)

    max_feed_dist_mm: float | None = None
    m_fd = re.search(
        r"(?:within|max(?:imum)?\s+feed\s+dist(?:ance)?|feed\s+dist(?:ance)?\s*(?:<=|<|of|:))"
        r"\s*(\d+(?:\.\d+)?)\s*(mm|cm|m|ft)\b",
        src,
        re.IGNORECASE,
    )
    if m_fd:
        max_feed_dist_mm = _unit_to_mm(float(m_fd.group(1)), m_fd.group(2))

    min_row_coverage: float | None = None
    m_cov = re.search(
        r"(?:row|rack|zone|aisle|served\s+along|coverage)[^.\n]{0,45}?"
        r"(?:>=|≥|>|at\s+least|:|of)?\s*(\d+(?:\.\d+)?)\s*(%|pct)(?=\s|[.,;):]|$)",
        src,
        re.IGNORECASE,
    )
    if m_cov:
        raw = float(m_cov.group(1))
        if 1.0 < raw <= 100.0:
            min_row_coverage = raw / 100.0
    if min_row_coverage is None:
        m_cov2 = re.search(
            r"(?:row|rack|zone|aisle)?\s*coverage\s*(?:>=|≥|>|at\s+least|:|of)?\s*"
            r"(0\.\d+|1\.0)\b",
            src,
            re.IGNORECASE,
        )
        if m_cov2:
            raw = float(m_cov2.group(1))
            if 0.0 < raw <= 1.0:
                min_row_coverage = raw

    min_clear_height_mm: float | None = None
    m_ch = re.search(
        r"(?:(\d+(?:\.\d+)?)\s*(mm|cm|m|ft)\s+(?:min(?:imum)?\s+)?(?:clear[_\s-]*height|headroom|clear\s+elevation))|"
        r"(?:(?:clear[_\s-]*height|headroom|clear\s+elevation|min[_\s-]*clear[_\s-]*z)"
        r"\s*(?:>=|≥|>|at\s+least|:|=|of)?\s*(\d+(?:\.\d+)?)\s*(mm|cm|m|ft)\b)",
        src,
        re.IGNORECASE,
    )
    if m_ch:
        if m_ch.group(1):
            min_clear_height_mm = _unit_to_mm(float(m_ch.group(1)), m_ch.group(2))
        else:
            min_clear_height_mm = _unit_to_mm(float(m_ch.group(3)), m_ch.group(4))

    min_stack_headroom_mm: float | None = None
    m_sh = re.search(
        r"(?:(\d+(?:\.\d+)?)\s*(mm|cm|m|ft)\s+(?:min(?:imum)?\s+)?(?:vertical\s+)?(?:separation|clearance|stack[_\s-]*headroom))|"
        r"(?:(?:stack[_\s-]*(?:headroom|clearance)|vertical[_\s-]*(?:clearance|gap|separation|headroom)|"
        r"tray[_\s-]*stack[_\s-]*headroom)"
        r"\s*(?:>=|≥|>|at\s+least|:|=|of)?\s*(\d+(?:\.\d+)?)\s*(mm|cm|m|ft)\b)",
        src,
        re.IGNORECASE,
    )
    if m_sh:
        if m_sh.group(1):
            min_stack_headroom_mm = _unit_to_mm(float(m_sh.group(1)), m_sh.group(2))
        else:
            min_stack_headroom_mm = _unit_to_mm(float(m_sh.group(3)), m_sh.group(4))

    return {
        "entry_points_mm": entry_points,
        "max_feed_dist_mm": max_feed_dist_mm,
        "min_row_coverage": min_row_coverage,
        "min_clear_height_mm": min_clear_height_mm,
        "min_stack_headroom_mm": min_stack_headroom_mm,
    }


def _point_to_aabb_xy_dist(px: float, py: float, b: EntityAABB) -> float:
    dx = max(b.min_x - px, 0.0, px - b.max_x)
    dy = max(b.min_y - py, 0.0, py - b.max_y)
    return math.hypot(dx, dy)


def _aabb_xy_dist(a: EntityAABB, b: EntityAABB) -> float:
    dx = max(a.min_x - b.max_x, 0.0, b.min_x - a.max_x)
    dy = max(a.min_y - b.max_y, 0.0, b.min_y - a.max_y)
    return math.hypot(dx, dy)


def check_ifc_service_entry(
    boxes: Sequence[EntityAABB],
    entry_points_mm: Sequence[tuple[float, float]],
    *,
    max_dist_mm: float = 2500.0,
) -> SpatialCheckReport:
    """Verify every MEP distribution segment system originates within max_dist_mm of an entry point."""
    if not entry_points_mm or not boxes:
        return SpatialCheckReport(ok=True, checked_count=0, issues=[])

    by_sys: dict[str, list[EntityAABB]] = {}
    for b in boxes:
        if b.entity_type in _MEP_SEGMENT_IFC_TYPES:
            by_sys.setdefault(b.entity_type, []).append(b)
    if not by_sys:
        return SpatialCheckReport(ok=True, checked_count=0, issues=[])

    issues: list[SpatialCheckIssue] = []
    checked = 0
    for sys_type, segs in sorted(by_sys.items()):
        checked += 1
        best_dist = min(
            _point_to_aabb_xy_dist(ex, ey, s)
            for ex, ey in entry_points_mm
            for s in segs
        )
        if best_dist > max_dist_mm:
            pts_lbl = ", ".join(f"({ex:g}, {ey:g})" for ex, ey in entry_points_mm[:3])
            issues.append(
                SpatialCheckIssue(
                    check="service_entry_proximity",
                    entity_or_zone=sys_type,
                    measured=round(best_dist, 1),
                    required=round(max_dist_mm, 1),
                    unit="mm",
                    message=(
                        f"{sys_type} nearest segment is {best_dist:.1f} mm from service entry "
                        f"[{pts_lbl}] (exceeds max {max_dist_mm:.1f} mm)."
                    ),
                )
            )
    return SpatialCheckReport(ok=len(issues) == 0, checked_count=checked, issues=issues)


_ROW_GROUP_RE = re.compile(r"\b(?:ROW|RACK|AISLE|ZONE|BAY)[-_ ]?([A-Z]|\d+)(?=\d|[-_ ]|$)", re.IGNORECASE)


def _group_consumer_row(label: str) -> str | None:
    m = _ROW_GROUP_RE.search(label or "")
    if m:
        return f"ROW-{m.group(1).upper()}"
    return None


def check_ifc_row_coverage(
    boxes: Sequence[EntityAABB],
    *,
    min_coverage: float = 0.80,
    prox_mm: float = 2500.0,
) -> SpatialCheckReport:
    """Check fraction of each consumer row's XY span covered by each MEP segment system."""
    if not boxes:
        return SpatialCheckReport(ok=True, checked_count=0, issues=[])

    by_sys: dict[str, list[EntityAABB]] = {}
    rows: dict[str, list[EntityAABB]] = {}
    for b in boxes:
        if b.entity_type in _MEP_SEGMENT_IFC_TYPES:
            by_sys.setdefault(b.entity_type, []).append(b)
        if b.entity_type in _MEP_CONSUMER_IFC_TYPES or _group_consumer_row(b.label):
            if b.entity_type not in _STRUCTURAL_OBSTACLE_IFC_TYPES and b.entity_type not in _MEP_SEGMENT_IFC_TYPES:
                rk = _group_consumer_row(b.label)
                if rk:
                    rows.setdefault(rk, []).append(b)

    if not by_sys or not rows:
        return SpatialCheckReport(ok=True, checked_count=0, issues=[])

    issues: list[SpatialCheckIssue] = []
    checked = 0
    for sys_type, segs in sorted(by_sys.items()):
        for row_id, members in sorted(rows.items()):
            checked += 1
            r_min_x = min(m.min_x for m in members)
            r_max_x = max(m.max_x for m in members)
            r_min_y = min(m.min_y for m in members)
            r_max_y = max(m.max_y for m in members)
            span_x = r_max_x - r_min_x
            span_y = r_max_y - r_min_y
            use_x = span_x >= span_y
            r_lo = r_min_x if use_x else r_min_y
            r_hi = r_max_x if use_x else r_max_y
            total_span = r_hi - r_lo
            if total_span <= 1e-3:
                covered_ratio = 1.0 if any(_aabb_xy_dist(m, s) <= prox_mm for m in members for s in segs) else 0.0
            else:
                # Merge projected covered intervals along row's dominant axis
                intervals: list[tuple[float, float]] = []
                for s in segs:
                    if not any(_aabb_xy_dist(m, s) <= prox_mm for m in members):
                        continue
                    s_lo = max(r_lo, s.min_x if use_x else s.min_y)
                    s_hi = min(r_hi, s.max_x if use_x else s.max_y)
                    if s_hi > s_lo:
                        intervals.append((s_lo, s_hi))
                if not intervals:
                    covered_ratio = 0.0
                else:
                    intervals.sort()
                    cur_lo, cur_hi = intervals[0]
                    covered = 0.0
                    for ilo, ihi in intervals[1:]:
                        if ilo <= cur_hi:
                            cur_hi = max(cur_hi, ihi)
                        else:
                            covered += cur_hi - cur_lo
                            cur_lo, cur_hi = ilo, ihi
                    covered += cur_hi - cur_lo
                    covered_ratio = min(1.0, covered / total_span)
            if covered_ratio < min_coverage - 1e-6:
                issues.append(
                    SpatialCheckIssue(
                        check="row_coverage",
                        entity_or_zone=f"{sys_type}:{row_id}",
                        measured=round(covered_ratio, 4),
                        required=round(min_coverage, 4),
                        unit="ratio",
                        message=(
                            f"{sys_type} coverage on {row_id} is {covered_ratio:.3f} "
                            f"< required {min_coverage:.3f}."
                        ),
                    )
                )
    return SpatialCheckReport(ok=len(issues) == 0, checked_count=checked, issues=issues)


def check_ifc_clear_height(
    boxes: Sequence[EntityAABB],
    *,
    min_clear_height_mm: float,
    floor_z_mm: float = 0.0,
    ignore_underfloor_z_mm: float = 100.0,
) -> SpatialCheckReport:
    """Flag overhead MEP runs/terminals whose bottom elevation intrudes below min_clear_height_mm."""
    if not boxes or min_clear_height_mm <= 0.0:
        return SpatialCheckReport(ok=True, checked_count=0, issues=[])

    issues: list[SpatialCheckIssue] = []
    checked = 0
    for b in boxes:
        if b.entity_type not in _MEP_OVERHEAD_IFC_TYPES:
            continue
        rel_z = b.min_z - floor_z_mm
        if rel_z <= ignore_underfloor_z_mm:
            continue
        checked += 1
        if rel_z < min_clear_height_mm - 1.0:
            issues.append(
                SpatialCheckIssue(
                    check="clear_height",
                    entity_or_zone=f"{b.label} [{b.entity_type}]",
                    measured=round(rel_z, 1),
                    required=round(min_clear_height_mm, 1),
                    unit="mm",
                    message=(
                        f"Overhead element {b.label} [{b.entity_type}] bottom Z={rel_z:.1f} mm "
                        f"< required clear height {min_clear_height_mm:.1f} mm."
                    ),
                )
            )
    return SpatialCheckReport(ok=len(issues) == 0, checked_count=checked, issues=issues)


# ---------------------------------------------------------------------------
# Generic spec-to-deliverable input-citation completeness checker
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CitationIssue:
    """Single missing or unstated input-citation finding."""

    key: str
    expected_value: float | str | None
    unit: str
    status: str  # "missing_key" | "value_mismatch" | "nominal_unstated"
    message: str
    found_values: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CitationReport:
    """Completeness report comparing extracted spec items against deliverables."""

    ok: bool
    checked_count: int
    issues: list[CitationIssue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checked_count": self.checked_count,
            "issues": [i.to_dict() for i in self.issues],
        }


_NUM_TOKEN_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def _extract_numbers_near(text: str, key: str, window: int = 120) -> list[float]:
    vals: list[float] = []
    for m in re.finditer(re.escape(key), text, flags=re.IGNORECASE):
        lo = max(0, m.start() - 20)
        hi = min(len(text), m.end() + window)
        snippet = text[lo:hi]
        for nm in _NUM_TOKEN_RE.finditer(snippet):
            raw = nm.group(0).replace(",", "")
            try:
                vals.append(float(raw))
            except ValueError:
                continue
    return vals


def check_input_citations(
    spec_items: Mapping[str, float | str] | Sequence[Mapping[str, Any]],
    deliverable_text: str,
    *,
    rel_tol: float = 0.01,
    abs_tol: float = 0.05,
    require_exact_nominal: bool = True,
) -> CitationReport:
    """Verify every named spec parameter/entity appears with its value in deliverable text.

    Accepts either:
      - a mapping `{name: value}` (e.g., extracted from input drawings/specs), or
      - a sequence of dicts with keys `key`/`name`, `value`, optional `unit`.
    """
    normalized: list[tuple[str, float | str | None, str]] = []
    if isinstance(spec_items, Mapping):
        for k, v in spec_items.items():
            normalized.append((str(k), v, ""))
    else:
        for item in spec_items:
            k = str(item.get("key") or item.get("name") or item.get("id") or "").strip()
            if not k:
                continue
            normalized.append((k, item.get("value"), str(item.get("unit") or "")))

    text = deliverable_text or ""
    issues: list[CitationIssue] = []

    for key, expected, unit in normalized:
        if not re.search(re.escape(key), text, flags=re.IGNORECASE):
            issues.append(
                CitationIssue(
                    key=key,
                    expected_value=expected,
                    unit=unit,
                    status="missing_key",
                    message=f"Input item '{key}' is not cited in deliverable text.",
                )
            )
            continue

        if expected is None:
            continue

        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            exp_f = float(expected)
            found = _extract_numbers_near(text, key)
            exact_hit = any(
                abs(v - exp_f) <= max(abs_tol, abs(exp_f) * rel_tol) for v in found
            )
            if not exact_hit:
                # Check if a nearby rounded number exists (e.g. 163.67 vs 164)
                approx_hit = any(abs(v - exp_f) <= max(0.5, abs(exp_f) * 0.02) for v in found)
                if approx_hit and not require_exact_nominal:
                    continue
                status = "nominal_unstated" if approx_hit else "value_mismatch"
                u_sfx = f" {unit}" if unit else ""
                issues.append(
                    CitationIssue(
                        key=key,
                        expected_value=exp_f,
                        unit=unit,
                        status=status,
                        message=(
                            f"Input item '{key}' expected value {exp_f:g}{u_sfx} "
                            f"not explicitly stated near citation (found: {found[:6]})."
                        ),
                        found_values=found[:6],
                    )
                )
        elif isinstance(expected, str) and expected.strip():
            if not re.search(re.escape(expected.strip()), text, flags=re.IGNORECASE):
                issues.append(
                    CitationIssue(
                        key=key,
                        expected_value=expected,
                        unit=unit,
                        status="value_mismatch",
                        message=(
                            f"Input item '{key}' expected value '{expected}' "
                            f"not stated in deliverable text."
                        ),
                    )
                )

    return CitationReport(
        ok=len(issues) == 0,
        checked_count=len(normalized),
        issues=issues,
    )


def _flatten_workbook_to_text(wb_bytes: bytes) -> str:
    import openpyxl  # local import keeps module lightweight

    wb = openpyxl.load_workbook(io.BytesIO(wb_bytes), data_only=True)
    parts: list[str] = []
    for name in wb.sheetnames:
        ws = wb[name]
        parts.append(f"[SHEET: {name}]")
        for row in ws.iter_rows(values_only=True):
            vals = [str(v) for v in row if v is not None]
            if vals:
                parts.append(" | ".join(vals))
    return "\n".join(parts)


def load_deliverable_text(path: str | Path) -> str:
    """Extract searchable plain text from a markdown/text file, XLSX, or ZIP archive."""
    p = Path(path)
    if not p.exists():
        return ""
    suffix = p.suffix.lower()
    if suffix == ".zip":
        chunks: list[str] = []
        with zipfile.ZipFile(p) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                low = info.filename.lower()
                if low.endswith((".md", ".txt", ".csv", ".json", ".yaml", ".yml")):
                    chunks.append(f"[FILE: {info.filename}]")
                    chunks.append(zf.read(info.filename).decode("utf-8", errors="replace"))
                elif low.endswith((".xlsx", ".xlsm")):
                    try:
                        chunks.append(f"[FILE: {info.filename}]")
                        chunks.append(_flatten_workbook_to_text(zf.read(info.filename)))
                    except Exception:
                        continue
        return "\n".join(chunks)
    if suffix in (".xlsx", ".xlsm"):
        return _flatten_workbook_to_text(p.read_bytes())
    return p.read_text(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Generic multi-scenario argmax governing-case cross-checker
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArgmaxCounterexample:
    """Mismatch between a reported governing scenario and computed argmax."""

    row_id: str
    metric: str
    reported_label: str
    reported_value: float
    expected_label: str
    expected_value: float
    delta: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ArgmaxReport:
    """Audit report from generic multi-scenario argmax cross-checking."""

    ok: bool
    checked_pairs: int
    mismatches: list[ArgmaxCounterexample] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checked_pairs": self.checked_pairs,
            "mismatches": [m.to_dict() for m in self.mismatches],
        }


def _to_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    s = str(val).strip().replace(",", "")
    if not s:
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def _norm_header(h: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(h or "").strip().lower()).strip("_")


def check_scenario_argmax(
    summary_rows: Sequence[Mapping[str, Any]],
    scenario_rows: Sequence[Mapping[str, Any]],
    *,
    summary_id_col: str | None = None,
    governing_col: str | None = None,
    scenario_id_col: str | None = None,
    metric_pairs: Sequence[tuple[str, str]] | None = None,
    rel_tol: float = 0.005,
    abs_tol: float = 0.05,
) -> ArgmaxReport:
    """Cross-check reported governing scenario labels against computed argmax values.

    Zero task-specific column or scenario names: auto-detects `governing_*` and
    `scenario`/`case` headers when not explicitly provided.
    """
    if not summary_rows or not scenario_rows:
        return ArgmaxReport(ok=True, checked_pairs=0, mismatches=[])

    sum_headers = list(summary_rows[0].keys())
    scen_headers = list(scenario_rows[0].keys())

    gov_col = governing_col or next(
        (h for h in sum_headers if any(t in _norm_header(h) for t in ("governing", "controlling", "critical"))),
        None,
    )
    sid_col = scenario_id_col or next(
        (h for h in scen_headers if _norm_header(h) in ("scenario", "scenario_id", "case", "case_id", "load_case", "combo", "combination", "run_id")),
        None,
    )
    row_id_col = summary_id_col or next(
        (h for h in sum_headers if h != gov_col and any(t in _norm_header(h) for t in ("id", "zone", "member", "item", "group", "location", "name"))),
        sum_headers[0],
    )

    if not gov_col or not sid_col:
        return ArgmaxReport(ok=True, checked_pairs=0, mismatches=[])

    # Compute argmax for every numeric column in scenario_rows
    scen_max: dict[str, tuple[str, float]] = {}
    for col in scen_headers:
        if col == sid_col:
            continue
        best: tuple[str, float] | None = None
        for r in scenario_rows:
            v = _to_float(r.get(col))
            lbl = str(r.get(sid_col) or "").strip()
            if v is None or not lbl:
                continue
            if best is None or v > best[1]:
                best = (lbl, v)
        if best is not None:
            scen_max[col] = best

    mismatches: list[ArgmaxCounterexample] = []
    checked = 0

    for srow in summary_rows:
        row_id = str(srow.get(row_id_col) or "").strip()
        rep_label = str(srow.get(gov_col) or "").strip()
        if not rep_label:
            continue

        if metric_pairs:
            candidate_cols = [(sc, mc) for sc, mc in metric_pairs if sc in srow and mc in scen_max]
        else:
            # Generic match: pair each numeric demand/max column in summary with
            # any scenario column whose argmax value equals the reported value
            # (within tolerance), preferring shared domain tokens (e.g. "shear").
            candidate_cols = []
            for sc in sum_headers:
                sc_norm = _norm_header(sc)
                if sc in (gov_col, row_id_col) or "capacity" in sc_norm or "allow" in sc_norm:
                    continue
                sv = _to_float(srow.get(sc))
                if sv is None:
                    continue
                sc_tokens = set(sc_norm.split("_")) - {"max", "min", "demand", "value", "plf", "psf", "kpa", "kn", "kip", "mm", "in", "ft"}
                for mc, (_, max_val) in scen_max.items():
                    mc_norm = _norm_header(mc)
                    mc_tokens = set(mc_norm.split("_")) - {"max", "min", "demand", "value", "plf", "psf", "kpa", "kn", "kip", "mm", "in", "ft"}
                    is_dcr_pair = (
                        any(t in sc_norm for t in ("dcr", "util", "ratio"))
                        and any(t in mc_norm for t in ("dcr", "util", "ratio"))
                    )
                    if is_dcr_pair or (sc_tokens and mc_tokens and (sc_tokens & mc_tokens)):
                        candidate_cols.append((sc, mc))

        for sum_col, scen_col in candidate_cols:
            rep_val = _to_float(srow.get(sum_col))
            if rep_val is None or scen_col not in scen_max:
                continue
            exp_label, exp_val = scen_max[scen_col]
            tol = max(abs_tol, abs(exp_val) * rel_tol)
            if abs(rep_val - exp_val) <= tol:
                checked += 1
                if rep_label.upper() != exp_label.upper():
                    mismatches.append(
                        ArgmaxCounterexample(
                            row_id=row_id,
                            metric=f"{sum_col} vs {scen_col}",
                            reported_label=rep_label,
                            reported_value=round(rep_val, 4),
                            expected_label=exp_label,
                            expected_value=round(exp_val, 4),
                            delta=round(rep_val - exp_val, 4),
                        )
                    )

    return ArgmaxReport(
        ok=len(mismatches) == 0,
        checked_pairs=checked,
        mismatches=mismatches,
    )


def _sheet_to_dicts(ws: Any) -> list[dict[str, Any]]:
    rows = list(ws.iter_rows(values_only=True))
    if len(rows) < 2:
        return []
    headers = [str(h or "").strip() for h in rows[0]]
    if not any(headers):
        return []
    out: list[dict[str, Any]] = []
    for raw in rows[1:]:
        if not any(v is not None for v in raw):
            continue
        out.append({headers[i]: raw[i] for i in range(len(headers)) if headers[i]})
    return out


def check_workbook_argmax(
    xlsx_path_or_bytes: str | Path | bytes,
    *,
    rel_tol: float = 0.005,
    abs_tol: float = 0.05,
) -> ArgmaxReport:
    """Auto-discover summary & scenario sheets in any `.xlsx` (or `.zip`) and check argmax."""
    import openpyxl

    raw_bytes: bytes | None = None
    if isinstance(xlsx_path_or_bytes, bytes):
        raw_bytes = xlsx_path_or_bytes
    else:
        p = Path(xlsx_path_or_bytes)
        if not p.exists():
            return ArgmaxReport(ok=True, checked_pairs=0, mismatches=[])
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as zf:
                for info in zf.infolist():
                    if info.filename.lower().endswith((".xlsx", ".xlsm")) and "register" not in info.filename.lower():
                        rep = check_workbook_argmax(zf.read(info.filename), rel_tol=rel_tol, abs_tol=abs_tol)
                        if rep.mismatches or rep.checked_pairs > 0:
                            return rep
            return ArgmaxReport(ok=True, checked_pairs=0, mismatches=[])
        raw_bytes = p.read_bytes()

    wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), data_only=True)
    tables = {name: _sheet_to_dicts(wb[name]) for name in wb.sheetnames}

    sum_tables: list[tuple[str, list[dict[str, Any]]]] = []
    scen_tables: list[tuple[str, list[dict[str, Any]]]] = []
    for name, rows in tables.items():
        if not rows:
            continue
        hdrs = {_norm_header(h) for h in rows[0].keys()}
        if any(any(t in h for t in ("governing", "controlling", "critical")) for h in hdrs):
            sum_tables.append((name, rows))
        if hdrs & {"scenario", "scenario_id", "case", "case_id", "load_case", "combo", "combination", "run_id"}:
            scen_tables.append((name, rows))

    all_mismatches: list[ArgmaxCounterexample] = []
    total_checked = 0
    for _, srows in sum_tables:
        for _, scrows in scen_tables:
            rep = check_scenario_argmax(srows, scrows, rel_tol=rel_tol, abs_tol=abs_tol)
            total_checked += rep.checked_pairs
            all_mismatches.extend(rep.mismatches)
    return ArgmaxReport(
        ok=len(all_mismatches) == 0,
        checked_pairs=total_checked,
        mismatches=all_mismatches,
    )


# ---------------------------------------------------------------------------
# Minimal-core counterexample receipt formatter
# ---------------------------------------------------------------------------


def format_cgr_counterexample(
    *,
    ifc_report: IFCClashReport | None = None,
    citation_report: CitationReport | None = None,
    argmax_report: ArgmaxReport | None = None,
    max_chars: int = 1200,
) -> str:
    """Format a compact, domain-general CGR minimal-core counterexample string."""
    lines: list[str] = ["[CGR-ORACLE] Minimal-core feasibility counterexample(s):"]
    if ifc_report and not ifc_report.ok:
        lines.append(
            f"- 3D AABB ({ifc_report.parser}, {ifc_report.entity_count} entities): "
            f"{ifc_report.total_clashes} hard clash(es), "
            f"{ifc_report.total_vertical_gap_violations} vertical-gap violation(s)"
        )
        for c in ifc_report.top_clashes[:5]:
            lines.append(
                f"  * ({c.id_a} [{c.entity_type_a}], {c.id_b} [{c.entity_type_b}], "
                f"overlap={c.overlap_mm:.1f}mm)"
            )
        for g in ifc_report.top_gap_violations[:3]:
            lines.append(
                f"  * ({g.id_a} [{g.entity_type_a}], {g.id_b} [{g.entity_type_b}], {g.detail})"
            )
    if citation_report and not citation_report.ok:
        lines.append(f"- Input citations: {len(citation_report.issues)} missing/unstated item(s)")
        for iss in citation_report.issues[:5]:
            lines.append(f"  * [{iss.status}] {iss.message}")
    if argmax_report and not argmax_report.ok:
        lines.append(f"- Governing argmax: {len(argmax_report.mismatches)} mismatch(es)")
        for m in argmax_report.mismatches[:5]:
            lines.append(
                f"  * {m.row_id}: reported '{m.reported_label}' ({m.reported_value}) "
                f"matches argmax '{m.expected_label}' ({m.expected_value}) [{m.metric}]"
            )
    out = "\n".join(lines)
    if len(out) <= max_chars:
        return out
    return out[: max_chars - 3].rstrip() + "..."
