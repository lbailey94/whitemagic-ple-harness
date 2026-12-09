# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared XLSX extraction utilities with pure-stdlib XML fallback."""

from __future__ import annotations

import io
import math
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
from typing import Any

_XLSX_ERROR_TOKENS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "#NULL!")
_NONFINITE_TOKENS = frozenset({"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity", "nan"})


def is_nonfinite_cell(value: Any) -> bool:
    """Return True if ``value`` represents a non-finite float or inf/nan token."""
    if isinstance(value, bool) or isinstance(value, int):
        return False
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, str):
        return value.strip().lower() in _NONFINITE_TOKENS
    return False


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _col_index_from_ref(cell_ref: str) -> int | None:
    m = re.match(r"^([A-Za-z]+)", (cell_ref or "").strip())
    if not m:
        return None
    col = 0
    for ch in m.group(1).upper():
        col = col * 26 + (ord(ch) - ord("A") + 1)
    return max(0, col - 1)


def _coerce_numeric_token(raw: str) -> int | float | str:
    s = (raw or "").strip()
    if not s:
        return ""
    if s.lower() in _NONFINITE_TOKENS:
        return s
    try:
        fv = float(s)
        if not math.isfinite(fv):
            return s
        if "." not in s and "e" not in s.lower():
            return int(s)
        return fv
    except ValueError:
        return s


def _extract_xlsx_sheets_stdlib(
    raw_bytes: bytes,
    label: str = "workbook.xlsx",
) -> tuple[dict[str, list[list[Any]]], list[str]]:
    """Pure-stdlib ZIP+XML fallback for reading XLSX sheets when openpyxl is absent."""
    issues: list[str] = []
    sheets: dict[str, list[list[Any]]] = {}
    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
        names = set(zf.namelist())
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root:
                if _local_tag(si.tag) != "si":
                    continue
                parts = [el.text or "" for el in si.iter() if _local_tag(el.tag) == "t"]
                shared_strings.append("".join(parts))

        rels_map: dict[str, str] = {}
        if "xl/_rels/workbook.xml.rels" in names:
            rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            for rel in rels_root:
                rid = rel.attrib.get("Id") or ""
                target = (rel.attrib.get("Target") or "").lstrip("/")
                if target and not target.startswith("xl/"):
                    target = posixpath.normpath(posixpath.join("xl", target))
                if rid and target:
                    rels_map[rid] = target

        sheet_targets: list[tuple[str, str]] = []
        if "xl/workbook.xml" in names:
            wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
            for el in wb_root.iter():
                if _local_tag(el.tag) != "sheet":
                    continue
                sname = el.attrib.get("name") or f"Sheet{len(sheet_targets) + 1}"
                rid = ""
                for ak, av in el.attrib.items():
                    if _local_tag(ak) == "id":
                        rid = av
                        break
                target = rels_map.get(rid, "")
                if not target or target not in names:
                    cand = f"xl/worksheets/sheet{len(sheet_targets) + 1}.xml"
                    target = cand if cand in names else ""
                if target:
                    sheet_targets.append((sname, target))

        if not sheet_targets:
            ws_files = sorted(n for n in names if n.startswith("xl/worksheets/") and n.endswith(".xml"))
            sheet_targets = [(posixpath.splitext(posixpath.basename(wf))[0], wf) for wf in ws_files]

        for sname, wf in sheet_targets:
            xml_bytes = zf.read(wf)
            xml_text = xml_bytes.decode("utf-8", "replace")
            if re.search(r">\s*[+-]?(?:inf(?:inity)?|nan)\s*<", xml_text, re.I):
                issues.append(f"{label} {wf}: non-finite value in worksheet XML")
            ws_root = ET.fromstring(xml_bytes)
            non_empty_rows: list[list[Any]] = []
            for r_idx, row_el in enumerate(ws_root.iter()):
                if _local_tag(row_el.tag) != "row":
                    continue
                if r_idx >= 5000:
                    break
                row_vals: list[Any] = []
                row_num = int(row_el.attrib.get("r") or (len(non_empty_rows) + 1))
                for c_el in row_el:
                    if _local_tag(c_el.tag) != "c":
                        continue
                    c_ref = c_el.attrib.get("r") or ""
                    col_idx = _col_index_from_ref(c_ref)
                    if col_idx is None:
                        col_idx = len(row_vals)
                    while len(row_vals) <= col_idx:
                        row_vals.append(None)
                    ctype = c_el.attrib.get("t") or "n"
                    val_el = next((ch for ch in c_el if _local_tag(ch.tag) == "v"), None)
                    f_el = next((ch for ch in c_el if _local_tag(ch.tag) == "f"), None)
                    is_el = next((ch for ch in c_el if _local_tag(ch.tag) == "is"), None)
                    raw_v = val_el.text if val_el is not None and val_el.text is not None else ""
                    parsed: Any = None
                    if ctype == "s":
                        try:
                            s_idx = int(raw_v)
                            parsed = shared_strings[s_idx] if 0 <= s_idx < len(shared_strings) else raw_v
                        except ValueError:
                            parsed = raw_v
                    elif ctype == "inlineStr":
                        if is_el is not None:
                            parsed = "".join(t.text or "" for t in is_el.iter() if _local_tag(t.tag) == "t")
                        else:
                            parsed = raw_v
                    elif ctype == "b":
                        parsed = raw_v.strip() in ("1", "true", "TRUE")
                    elif ctype in ("str", "e"):
                        parsed = raw_v
                    else:
                        parsed = _coerce_numeric_token(raw_v) if raw_v != "" else (
                            f"={f_el.text}" if f_el is not None and f_el.text else None
                        )
                    for cand in (parsed, f"={f_el.text}" if f_el is not None and f_el.text else None):
                        if isinstance(cand, str) and any(tok in cand for tok in _XLSX_ERROR_TOKENS):
                            issues.append(f"{label} sheet {sname} R{row_num}C{col_idx + 1}: error token {cand}")
                        elif is_nonfinite_cell(cand):
                            issues.append(f"{label} sheet {sname} R{row_num}C{col_idx + 1}: non-finite value {cand}")
                    row_vals[col_idx] = parsed
                if any(v is not None and str(v).strip() != "" for v in row_vals):
                    non_empty_rows.append(row_vals)
            sheets[sname] = non_empty_rows
    return sheets, issues


def extract_xlsx_sheets(
    raw_bytes: bytes,
    label: str = "workbook.xlsx",
) -> tuple[dict[str, list[list[Any]]], list[str]]:
    """Extract non-empty worksheet rows and detect formula/non-finite errors."""
    try:
        import openpyxl  # type: ignore[import-not-found]
    except ImportError:
        return _extract_xlsx_sheets_stdlib(raw_bytes, label)

    issues: list[str] = []
    sheets: dict[str, list[list[Any]]] = {}
    wb_f = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=False)
    wb_v = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
    try:
        for sname in wb_f.sheetnames:
            ws_f = wb_f[sname]
            ws_v = wb_v[sname]
            rows_f = [list(r) for r in ws_f.iter_rows(values_only=True)]
            rows_v = [list(r) for r in ws_v.iter_rows(values_only=True)]
            non_empty_rows: list[list[Any]] = []
            max_rows = max(len(rows_f), len(rows_v))
            for r_idx in range(min(max_rows, 5000)):
                rf = rows_f[r_idx] if r_idx < len(rows_f) else []
                rv = rows_v[r_idx] if r_idx < len(rows_v) else []
                merged: list[Any] = []
                max_cols = max(len(rf), len(rv))
                for c_idx in range(max_cols):
                    vf = rf[c_idx] if c_idx < len(rf) else None
                    vv = rv[c_idx] if c_idx < len(rv) else None
                    for candidate in (vf, vv):
                        if isinstance(candidate, str) and any(tok in candidate for tok in _XLSX_ERROR_TOKENS):
                            issues.append(f"{label} sheet {sname} R{r_idx + 1}C{c_idx + 1}: error token {candidate}")
                        elif is_nonfinite_cell(candidate):
                            issues.append(f"{label} sheet {sname} R{r_idx + 1}C{c_idx + 1}: non-finite value {candidate}")
                    merged.append(vv if vv is not None else vf)
                if any(v is not None and str(v).strip() != "" for v in merged):
                    non_empty_rows.append(merged)
            sheets[sname] = non_empty_rows
    finally:
        wb_f.close()
        wb_v.close()
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
            for wf in zf.namelist():
                if wf.startswith("xl/worksheets/") and wf.endswith(".xml"):
                    xml = zf.read(wf).decode("utf-8", "replace")
                    if re.search(r">\s*[+-]?(?:inf(?:inity)?|nan)\s*<", xml, re.I):
                        issues.append(f"{label} {wf}: non-finite value in worksheet XML")
                        break
    except Exception:
        pass
    return sheets, issues
