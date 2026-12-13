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

"""Deterministic structured error-recovery hints for container bash executions."""

from __future__ import annotations

import re

MAX_HINT_CHARS = 600

_ERROR_SIGNAL_RE = re.compile(
    r"Traceback \(most recent call last\):|"
    r"(?:ModuleNotFoundError|ImportError|SyntaxError|IndentationError|"
    r"AttributeError|TypeError|FileNotFoundError|NameError|ValueError):|"
    r"Unable to find keyword in schema:|"
    r"unexpected EOF while looking for matching",
)

_MISSING_MOD_RE = re.compile(
    r"(?:ModuleNotFoundError|ImportError):\s*No module named ['\"]([^'\"]+)['\"]"
)
_CANNOT_IMPORT_RE = re.compile(
    r"ImportError:\s*cannot import name ['\"]([^'\"]+)['\"] from ['\"]([^'\"]+)['\"]"
)
_INLINE_PY_C_RE = re.compile(r"\bpython(?:3(?:\.\d+)?)?\b[^\n]*\s-c\b")
_SYNTAX_ERR_RE = re.compile(
    r"SyntaxError:|IndentationError:|unexpected EOF while looking for matching|"
    r"unterminated string literal|unexpected character after line continuation|bash: -c:"
)

_IFC_CONTEXT_RE = re.compile(
    r"ifcopenshell|Unable to find keyword in schema|\bIfc[A-Z]\w+|"
    r"assign_container|assign_object|assign_representation|assign_system|relating_system|"
    r"PredefinedType|add_unit|add_si_unit|"
    r"edit_object_placement|createIfcSIUnit|get_enumerations|"
    r"file['\"]?\s+object has no attribute ['\"]enum['\"]|ContainsElements",
)

_IFC_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"assign_container|assign_object"),
        "v0.8 spatial.assign_container(..., products=[elem], relating_structure=storey) & "
        "aggregate.assign_object(..., products=[elem], relating_object=parent) require plural products=[...]",
    ),
    (
        re.compile(r"assign_system|relating_system"),
        'ifcopenshell.api.run("system.assign_system", model, products=[elem], system=sys_obj) '
        "(kwarg is system=, NOT relating_system=, and plural products=[...])",
    ),
    (
        re.compile(
            r"IfcDistributionSystem|PredefinedType.*POWER|"
            r"PredefinedType.*(?:enum|invalid|Unable to find keyword)|"
            r"(?:invalid|unknown|bad).*PredefinedType|"
            r"Unable to find keyword in schema:\s*['\"]?POWER['\"]?"
        ),
        'IfcDistributionSystem.PredefinedType valid IFC4 enums are "CHILLEDWATER", "ELECTRICAL", '
        '"DATA", "SIGNAL", "VENTILATION", "LIGHTING", "NOTDEFINED", "USERDEFINED" (NOT "POWER")',
    ),
    (
        re.compile(r"aggregate\.assign_representation|assign_representation"),
        "use geometry.assign_representation(model, product=elem, representation=rep) (under geometry, not aggregate)",
    ),
    (
        re.compile(
            r"unit\.add_unit|add_si_unit.*name|Unable to find keyword in schema|"
            r"get_enumerations|file['\"]?\s+object has no attribute ['\"]enum['\"]|file\.enum"
        ),
        "no unit.add_unit/name=; use ifcopenshell.api.unit.add_si_unit(model, unit_type='LENGTHUNIT', prefix='MILLI') "
        "(enum ends in UNIT; createIfcSIUnit is functools.partial)",
    ),
    (
        re.compile(r"edit_object_placement|location\s*=|'float' object is not subscriptable"),
        "geometry.edit_object_placement(model, product=elem, matrix=M) needs a 4x4 2D float matrix (not location= or 1D tuple)",
    ),
    (
        re.compile(r"\bIfcProfileType\b"),
        "IfcProfileType is an enum string ('AREA'/'CURVE'), not an entity (ProfileType='AREA')",
    ),
    (
        re.compile(r"\bIfcArbitraryClosedCurve\b"),
        "use IfcArbitraryClosedProfileDef(ProfileType='AREA', OuterCurve=polyline) (IfcArbitraryClosedCurve does not exist)",
    ),
    (
        re.compile(r"\bIfcRectangleProfileDef\b"),
        "IfcRectangleProfileDef needs ProfileType='AREA' and Position=IfcAxis2Placement2D or None",
    ),
    (
        re.compile(r"\bIfcExtrudedAreaSolid\b"),
        "IfcExtrudedAreaSolid.ExtrudedDirection needs model.createIfcDirection((0.0,0.0,1.0)) and Position=IfcAxis2Placement3D or None",
    ),
    (
        re.compile(r"\bIfcCartesianPoint\b"),
        "IfcCartesianPoint.Coordinates expects a float sequence (float(x), float(y), float(z))",
    ),
    (
        re.compile(r"ContainsElements"),
        "IfcProject has no ContainsElements; use project.IsDecomposedBy or model.by_type('IfcProduct') "
        "(ContainsElements is on IfcSpatialStructureElement)",
    ),
)

_CAD_XLSX_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?:WriteOnly)?Worksheet['\"]?\s+object has no attribute ['\"]save['\"]"),
        "openpyxl: call wb.save(path) on the Workbook (wb), not on a Worksheet (ws).",
    ),
    (
        re.compile(r"set_pos|set_location"),
        "ezdxf v1.3+: Text has no set_pos/set_location; use msp.add_text(txt).set_placement((x, y)) or dxf.insert=(x, y).",
    ),
    (
        re.compile(r"Table\.new|dxftype\s*=\s*['\"]LAYER['\"]"),
        "ezdxf v1.3+: use doc.layers.add(name, color=...) instead of Table.new(..., dxftype='LAYER').",
    ),
    (
        re.compile(r"LayerTable['\"]?\s+object has no attribute ['\"]keys['\"]"),
        "ezdxf v1.3+: LayerTable has no .keys(); use [l.dxf.name for l in doc.layers] or 'NAME' in doc.layers.",
    ),
    (
        re.compile(r"has no attribute ['\"]dxft['\"]"),
        "ezdxf: call e.dxftype() with parentheses, not .dxft.",
    ),
)


def _clamp_hint(body: str) -> str:
    hint = f"[EXEC-RECOVERY-HINT] {body.strip()}"
    if len(hint) <= MAX_HINT_CHARS:
        return hint
    return hint[: MAX_HINT_CHARS - 3].rstrip() + "..."


def _diagnose_missing_module(
    mod: str,
    installed_packages: dict[str, str] | None,
    missing_packages: list[str] | None,
) -> str:
    base = mod.split(".", 1)[0].lower()
    installed = installed_packages or {}
    if base == "pandas":
        return _clamp_hint(
            "pandas is not installed. Use openpyxl for .xlsx/.xlsm, csv for .csv/.tsv, "
            "and numpy for numeric arrays/tables. Do NOT import pandas."
        )
    if base in ("pypdf", "pypdf2"):
        alts: list[str] = []
        if "pymupdf" in installed or "fitz" in installed:
            alts.append("import pymupdf; doc = pymupdf.open(path)")
        if "pdfplumber" in installed:
            alts.append("pdfplumber")
        alts.append("pdftotext via subprocess")
        return _clamp_hint(
            f"{mod} is not installed. Use {' or '.join(alts)} instead of importing {mod}."
        )
    if base == "fitz":
        return _clamp_hint(
            "fitz is missing/deprecated; use import pymupdf (pymupdf.open(path)) or pdftotext."
        )
    avail = ", ".join(sorted(installed)[:8])
    miss = ", ".join((missing_packages or [])[:6])
    extra = f" Installed: [{avail}]." if avail else ""
    if miss:
        extra += f" Missing (do not import): [{miss}]."
    return _clamp_hint(f"Module '{mod}' is not installed.{extra} Use stdlib or installed libraries.")


def diagnose_exec_error(
    command: str,
    output: str,
    exit_code: int,
    installed_packages: dict[str, str] | None = None,
    missing_packages: list[str] | None = None,
) -> str | None:
    """Return a bounded `[EXEC-RECOVERY-HINT]` for known container runtime failures, else None."""
    out = output or ""
    cmd = command or ""
    if "[EXEC-RECOVERY-HINT]" in out:
        return None
    if exit_code == 0 and not _ERROR_SIGNAL_RE.search(out):
        return None

    if "aggregate.assign_representation" in out or "aggregate.assign_representation" in cmd:
        return _clamp_hint(
            "ifcopenshell v0.8/IFC4: use geometry.assign_representation(model, product=elem, representation=rep) "
            "(under geometry, not aggregate)"
        )

    m_mod = _MISSING_MOD_RE.search(out)
    if m_mod:
        return _diagnose_missing_module(m_mod.group(1), installed_packages, missing_packages)
    m_cannot = _CANNOT_IMPORT_RE.search(out)
    if m_cannot:
        return _clamp_hint(
            f"ImportError: cannot import '{m_cannot.group(1)}' from '{m_cannot.group(2)}'. "
            f"Inspect available symbols via dir({m_cannot.group(2)}) or use a documented API alternative."
        )

    if _SYNTAX_ERR_RE.search(out):
        if _INLINE_PY_C_RE.search(cmd) or 'File "<string>"' in out or "bash: -c:" in out:
            return _clamp_hint(
                "Inline python3 -c quoting/multiline SyntaxError. Write a .py file with write_file "
                "(or use python3 - <<'EOF') instead of nested quotes in python3 -c."
            )
        return _clamp_hint(
            "Python SyntaxError/IndentationError. Fix quotes/indentation via write_file or edit_file "
            "and verify with python3 -m py_compile <file>."
        )

    if _IFC_CONTEXT_RE.search(out) or _IFC_CONTEXT_RE.search(cmd):
        ifc_hints = [msg for pat, msg in _IFC_RULES if pat.search(out)]
        if ifc_hints:
            return _clamp_hint("ifcopenshell v0.8/IFC4: " + "; ".join(ifc_hints))
        if "ifcopenshell" in out.lower():
            return _clamp_hint(
                "ifcopenshell v0.8/IFC4: use products=[elem] (plural), geometry.assign_representation, "
                "unit.add_si_unit(model, unit_type='LENGTHUNIT'), 4x4 matrix in edit_object_placement, "
                "and IfcDirection/IfcAxis2Placement2D/3D entities."
            )

    cad_hints = [msg for pat, msg in _CAD_XLSX_RULES if pat.search(out)]
    if cad_hints:
        return _clamp_hint("; ".join(cad_hints))
    if "ezdxf" in out.lower() and ("AttributeError" in out or "DXF" in out):
        return _clamp_hint(
            "ezdxf v1.3+: use doc.layers.add(name), [l.dxf.name for l in doc.layers], "
            "e.dxftype(), and text.set_placement((x, y))."
        )

    if "FileNotFoundError" in out or "No such file or directory" in out:
        return _clamp_hint(
            "FileNotFoundError: check cwd vs project root ([PATH-ANCHOR]/Turn-0 manifest), "
            "use absolute paths, list parent dirs with ls, and os.makedirs(os.path.dirname(p), exist_ok=True) before writing."
        )

    if exit_code != 0 and any(
        k in out for k in ("TypeError", "AttributeError", "RuntimeError", "ValueError", "KeyError")
    ):
        return _clamp_hint(
            "Runtime error: check exact API signature/attributes with inspect.signature(...) or dir(...) in a short script before editing."
        )

    return None
