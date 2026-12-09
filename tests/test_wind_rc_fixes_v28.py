# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for v2.8 Wind Diaphragm & Harness root-cause fixes (RC-A .. RC-D)."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import openpyxl
import pytest

from harness.deliverables import SELF_CHECK_BEGIN, SELF_CHECK_END, build_self_check_command, extract_marker_json
from harness.domain_verifiers import verifier_wind_diaphragm_shear as wind_v
from harness.xlsx_utils import extract_xlsx_sheets


def _run_self_check(paths: list[Path], instruction: str = "") -> dict[str, Any]:
    cmd = build_self_check_command([str(p) for p in paths], instruction=instruction)
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=45)
    assert proc.returncode == 0, proc.stderr
    parsed = extract_marker_json(proc.stdout, SELF_CHECK_BEGIN, SELF_CHECK_END)
    assert parsed is not None, proc.stdout
    return parsed


def _build_xlsx_bytes(sheets: dict[str, list[list[Any]]]) -> bytes:
    wb = openpyxl.Workbook()
    first = True
    for sname, rows in sheets.items():
        ws = wb.active if first else wb.create_sheet(title=sname)
        if first:
            ws.title = sname
            first = False
        for row in rows:
            ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


def _build_synthetic_xml_xlsx(
    *,
    include_errors: bool = False,
    include_nonfinite: bool = False,
) -> bytes:
    """Build a minimal valid XLSX archive containing sharedStrings, inlineStr, numbers, booleans, and formulas."""
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
        '</Types>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Summary" sheetId="1" r:id="rId1"/></sheets>'
        '</workbook>'
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>'
        '</Relationships>'
    )
    shared_strings = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="2" uniqueCount="2">'
        '<si><t>HeaderShared</t></si>'
        '<si><t>RowShared</t></si>'
        '</sst>'
    )
    row2_extra = ""
    if include_errors:
        row2_extra += '<c r="H2" t="e"><v>#REF!</v></c>'
    if include_nonfinite:
        row2_extra += '<c r="I2" t="str"><v>inf</v></c><c r="J2" t="str"><v>nan</v></c>'
    sheet1 = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetData>'
        '<row r="1">'
        '<c r="A1" t="s"><v>0</v></c>'
        '<c r="B1" t="inlineStr"><is><t>InlineCol</t></is></c>'
        '<c r="C1"><v>10</v></c>'
        '<c r="D1" t="n"><v>2.5</v></c>'
        '<c r="E1" t="b"><v>1</v></c>'
        '<c r="F1" t="b"><v>0</v></c>'
        '<c r="G1"><f>C1+D1</f><v>12.5</v></c>'
        '</row>'
        '<row r="2">'
        '<c r="A2" t="s"><v>1</v></c>'
        '<c r="B2" t="inlineStr"><is><t>InlineVal</t></is></c>'
        '<c r="C2"><v>7</v></c>'
        '<c r="D2" t="n"><v>3.25</v></c>'
        '<c r="E2" t="b"><v>1</v></c>'
        '<c r="F2" t="b"><v>0</v></c>'
        '<c r="G2"><f>SUM(C1:C2)</f></c>'
        f'{row2_extra}'
        '</row>'
        '</sheetData>'
        '</worksheet>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/sharedStrings.xml", shared_strings)
        zf.writestr("xl/worksheets/sheet1.xml", sheet1)
    return buf.getvalue()


def _make_dxf_bytes(layers: list[str]) -> bytes:
    layer_records = "\n".join(
        f"0\nLAYER\n2\n{ly}\n100\nAcDbSymbolTableRecord\n100\nAcDbLayerTableRecord\n2\n{ly}\n70\n0\n62\n7\n6\nCONTINUOUS"
        for ly in layers
    )
    return (
        "0\nSECTION\n2\nHEADER\n0\nENDSEC\n"
        "0\nSECTION\n2\nTABLES\n0\nTABLE\n2\nLAYER\n"
        f"{layer_records}\n"
        "0\nENDTAB\n0\nENDSEC\n"
        "0\nSECTION\n2\nENTITIES\n"
        "0\nLINE\n8\n" + (layers[0] if layers else "0") + "\n10\n0.0\n20\n0.0\n11\n120.0\n21\n0.0\n"
        "0\nENDSEC\n0\nEOF\n"
    ).encode("utf-8")


def _make_valid_wind_lateral_sheets() -> dict[str, list[list[Any]]]:
    return {
        "DeckZones": [
            ["Zone", "g_prime", "capacity", "area", "cost"],
            ["Z1", 520.0, 600.0, 2400.0, 12000.0],
            ["Z2", 480.0, 550.0, 1800.0, 9500.0],
        ],
        "ChordSchedule": [
            ["ChordID", "length", "cost"],
            ["CH-N", 120.0, 4200.0],
            ["CH-S", 120.0, 4200.0],
            ["CH-W", 60.0, 2100.0],
        ],
        "Piers": [
            ["PierID", "width", "thickness", "top_z", "k_kip"],
            ["P1", 12.0, 1.0, 18.0, 45.0],
            ["P2", 12.0, 1.0, 18.0, 45.0],
        ],
        "ShearWalls": [
            ["WallID", "line_load_plf", "reaction_lb"],
            ["W-W", 240.0, 14400.0],
            ["W-E", 240.0, 14400.0],
        ],
        "Diaphragm": [
            ["SpanID", "unit_shear_plf"],
            ["D1", 240.0],
            ["D2", 210.0],
        ],
        "Chords": [
            ["Member", "chord_force_lb"],
            ["North", 18000.0],
            ["South", 18000.0],
        ],
        "Drift": [
            ["Story", "drift_in", "ratio"],
            ["Roof", 0.35, 0.25],
            ["Wall", 0.20, 0.15],
        ],
        "Convergence": [
            ["Mesh", "max_unit_shear", "key_reaction"],
            ["Coarse", 238.0, 14300.0],
            ["Fine", 240.0, 14400.0],
        ],
        "Cost": [
            ["Item", "cost"],
            ["Deck", 21500.0],
            ["Chords", 8400.0],
        ],
    }


def _make_valid_register_sheets(rows_count: int = 8) -> dict[str, list[list[Any]]]:
    rows: list[list[Any]] = [["ID", "Clause", "Parameter", "Value", "Unit"]]
    for i in range(1, rows_count + 1):
        rows.append([f"C{i}", "ASCE 7-22 Eq. 26.10-1", f"qz_zone_{i}", 25.0 + i, "psf"])
    return {"Register": rows}


def _make_pdf_bytes(text: str = "Wind diaphragm engineering calculations") -> bytes:
    body = f"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\n({text})\n" + ("0" * 520) + "\n%%EOF\n"
    return body.encode("utf-8")


# ---------------------------------------------------------------------------
# RC-A: shared XLSX extraction + pure-stdlib fallback + openpyxl requirement
# ---------------------------------------------------------------------------


def test_rc_a_requirements_pins_openpyxl() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    req_lines = [ln.strip() for ln in (repo_root / "requirements.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert "openpyxl>=3.1" in req_lines


def test_rc_a_extract_xlsx_sheets_openpyxl_and_stdlib_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    clean_xlsx = _build_synthetic_xml_xlsx(include_errors=False, include_nonfinite=False)

    sheets_ox, issues_ox = extract_xlsx_sheets(clean_xlsx, "clean.xlsx")
    assert issues_ox == []
    assert "Summary" in sheets_ox
    expected_rows = [
        ["HeaderShared", "InlineCol", 10, 2.5, True, False, 12.5],
        ["RowShared", "InlineVal", 7, 3.25, True, False, "=SUM(C1:C2)"],
    ]
    assert sheets_ox["Summary"] == expected_rows

    monkeypatch.setitem(sys.modules, "openpyxl", None)
    sheets_std, issues_std = extract_xlsx_sheets(clean_xlsx, "clean.xlsx")
    assert issues_std == []
    assert sheets_std == {"Summary": expected_rows}

    bad_xlsx = _build_synthetic_xml_xlsx(include_errors=True, include_nonfinite=True)
    _, bad_issues_std = extract_xlsx_sheets(bad_xlsx, "bad.xlsx")
    joined_std = "\n".join(bad_issues_std)
    assert "#REF!" in joined_std
    assert "non-finite" in joined_std

    monkeypatch.undo()
    _, bad_issues_ox = extract_xlsx_sheets(bad_xlsx, "bad.xlsx")
    joined_ox = "\n".join(bad_issues_ox)
    assert "#REF!" in joined_ox
    assert "non-finite" in joined_ox


# ---------------------------------------------------------------------------
# RC-B: templates/ schema + DXF layer parity in deliverables & wind verifier
# ---------------------------------------------------------------------------


def test_rc_b_template_parity_deliverables_and_wind_verifier(tmp_path: Path) -> None:
    tmpl_dir = tmp_path / "templates"
    out_dir = tmp_path / "output"
    tmpl_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    lat_sheets = _make_valid_wind_lateral_sheets()
    reg_sheets = _make_valid_register_sheets()
    req_layers = ["DIAPHRAGM_ZONES", "SHEAR_WALLS", "CHORDS"]

    # Write templates
    (tmpl_dir / "lateral_schedule_template.xlsx").write_bytes(
        _build_xlsx_bytes({k: [v[0]] for k, v in lat_sheets.items()})
    )
    (tmpl_dir / "constraint_register_template.xlsx").write_bytes(
        _build_xlsx_bytes({"Register": [reg_sheets["Register"][0]]})
    )
    (tmpl_dir / "diaphragm_plan_template.dxf").write_bytes(_make_dxf_bytes(req_layers))

    zip_path = out_dir / "submission.zip"

    def _write_bundle(
        use_lat: dict[str, list[list[Any]]],
        use_layers: list[str],
    ) -> None:
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("lateral_schedule.xlsx", _build_xlsx_bytes(use_lat))
            zf.writestr("constraint_register.xlsx", _build_xlsx_bytes(reg_sheets))
            zf.writestr("diaphragm_plan.dxf", _make_dxf_bytes(use_layers))
            zf.writestr("calculations.pdf", _make_pdf_bytes())
            zf.writestr("design_basis.md", "# Wind Diaphragm Design Basis\n" + ("ASCE 7-22 compliance details. " * 20))

    # 1. Matching bundle passes both check_zip and wind verifier
    _write_bundle(lat_sheets, req_layers)
    sc_ok = _run_self_check([zip_path])
    assert sc_ok["critical_issues"] == []
    assert wind_v._check_template_parity(tmp_path, lat_sheets, reg_sheets, _make_dxf_bytes(req_layers)) == []
    res_ok = wind_v.verify_deliverables(tmp_path)
    assert res_ok["passed"] is True, res_ok["blocking_errors"]

    # 2. Missing sheet fails
    missing_sheet_lat = {k: v for k, v in lat_sheets.items() if k != "Piers"}
    _write_bundle(missing_sheet_lat, req_layers)
    sc_ms = _run_self_check([zip_path])
    assert any("missing template sheet" in iss and "Piers" in iss for iss in sc_ms["critical_issues"])
    assert any("missing template sheet Piers" in iss for iss in wind_v._check_template_parity(tmp_path, missing_sheet_lat, reg_sheets, _make_dxf_bytes(req_layers)))
    res_ms = wind_v.verify_deliverables(tmp_path)
    assert res_ms["passed"] is False
    assert any("Piers" in e for e in res_ms["blocking_errors"])

    # 3. Missing column fails
    missing_col_lat = {k: [list(r) for r in v] for k, v in lat_sheets.items()}
    missing_col_lat["ShearWalls"] = [row[:-1] for row in missing_col_lat["ShearWalls"]]
    _write_bundle(missing_col_lat, req_layers)
    sc_mc = _run_self_check([zip_path])
    assert any("missing template column(s)" in iss and "ShearWalls" in iss for iss in sc_mc["critical_issues"])
    assert any("ShearWalls missing template column(s)" in iss for iss in wind_v._check_template_parity(tmp_path, missing_col_lat, reg_sheets, _make_dxf_bytes(req_layers)))
    res_mc = wind_v.verify_deliverables(tmp_path)
    assert res_mc["passed"] is False
    assert any("ShearWalls" in e for e in res_mc["blocking_errors"])

    # 4. Missing DXF layer fails
    _write_bundle(lat_sheets, ["DIAPHRAGM_ZONES", "SHEAR_WALLS"])
    sc_ml = _run_self_check([zip_path])
    assert any("missing template DXF layer(s)" in iss and "CHORDS" in iss for iss in sc_ml["critical_issues"])
    assert any("CHORDS" in iss for iss in wind_v._check_template_parity(tmp_path, lat_sheets, reg_sheets, _make_dxf_bytes(["DIAPHRAGM_ZONES"])))
    res_ml = wind_v.verify_deliverables(tmp_path)
    assert res_ml["passed"] is False
    assert any("CHORDS" in e for e in res_ml["blocking_errors"])


# ---------------------------------------------------------------------------
# RC-C: all-zero physics column guard (check_xlsx_bytes + wind verifier)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sheet_name",
    ["ShearWalls", "Diaphragm", "Chords", "Convergence", "DeckZones", "ChordSchedule", "Piers"],
)
def test_rc_c_all_zero_physics_column_guard(tmp_path: Path, sheet_name: str) -> None:
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True)
    lat_sheets = _make_valid_wind_lateral_sheets()

    # Zero out all numeric data cells in the target sheet
    hdr = lat_sheets[sheet_name][0]
    lat_sheets[sheet_name] = [hdr] + [
        [row[0]] + [0.0 for _ in row[1:]]
        for row in lat_sheets[sheet_name][1:]
    ]

    xlsx_path = out_dir / "lateral_schedule.xlsx"
    xlsx_path.write_bytes(_build_xlsx_bytes(lat_sheets))
    sc_bad = _run_self_check([xlsx_path])
    if sheet_name in ("ShearWalls", "Diaphragm", "Chords", "Convergence"):
        assert any(
            f"sheet {sheet_name}: all-zero physics column" in iss
            for iss in sc_bad["critical_issues"]
        ), sc_bad["critical_issues"]

    zip_path = out_dir / "submission.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("lateral_schedule.xlsx", _build_xlsx_bytes(lat_sheets))
        zf.writestr("constraint_register.xlsx", _build_xlsx_bytes(_make_valid_register_sheets()))
        zf.writestr("diaphragm_plan.dxf", _make_dxf_bytes(["DIAPHRAGM_ZONES"]))
        zf.writestr("calculations.pdf", _make_pdf_bytes())
        zf.writestr("design_basis.md", "# Design Basis\n" + ("Wind diaphragm engineering basis. " * 20))

    res = wind_v.verify_deliverables(tmp_path)
    assert res["passed"] is False
    assert any(
        f"{sheet_name} lacks positive finite numeric values" in err
        for err in res["blocking_errors"]
    ), res["blocking_errors"]


# ---------------------------------------------------------------------------
# RC-D: register hygiene (SUPERSEDED citations + near-zero <= 1e-3 physics values)
# ---------------------------------------------------------------------------


def test_rc_d_register_hygiene_superseded_and_near_zero_physics(tmp_path: Path) -> None:
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True)

    # 1. SUPERSEDED citation flagged in both check_xlsx_bytes and wind verifier
    reg_sup = _make_valid_register_sheets()
    reg_sup["Register"][2] = ["C2", "ASCE 7-16 (SUPERSEDED)", "qz_zone_2", 27.0, "psf"]
    reg_sup_path = out_dir / "constraint_register.xlsx"
    reg_sup_path.write_bytes(_build_xlsx_bytes(reg_sup))

    sc_sup = _run_self_check([reg_sup_path])
    assert any("SUPERSEDED" in iss for iss in sc_sup["critical_issues"]), sc_sup["critical_issues"]
    hyg_sup = wind_v._check_register_hygiene(reg_sup)
    assert any("SUPERSEDED" in h for h in hyg_sup)

    # 2. Near-zero <= 1e-3 physics value flagged in both check_xlsx_bytes and wind verifier
    reg_zero = _make_valid_register_sheets()
    reg_zero["Register"][3] = ["C3", "ASCE 7-22 Eq. 26.10-1", "ke_elevation_factor", 0.0005, "1"]
    reg_zero_path = out_dir / "constraint_register.xlsx"
    reg_zero_path.write_bytes(_build_xlsx_bytes(reg_zero))

    sc_zero = _run_self_check([reg_zero_path])
    assert any("near-zero physics value" in iss for iss in sc_zero["critical_issues"]), sc_zero["critical_issues"]
    hyg_zero = wind_v._check_register_hygiene(reg_zero)
    assert any("near-zero physics value" in h for h in hyg_zero)

    # 3. Clean register passes both
    reg_clean = _make_valid_register_sheets()
    reg_clean_path = out_dir / "constraint_register.xlsx"
    reg_clean_path.write_bytes(_build_xlsx_bytes(reg_clean))
    sc_clean = _run_self_check([reg_clean_path])
    assert sc_clean["critical_issues"] == []
    assert wind_v._check_register_hygiene(reg_clean) == []

    # 4. End-to-end wind verifier rejects near-zero register bundle
    zip_path = out_dir / "submission.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("lateral_schedule.xlsx", _build_xlsx_bytes(_make_valid_wind_lateral_sheets()))
        zf.writestr("constraint_register.xlsx", _build_xlsx_bytes(reg_zero))
        zf.writestr("diaphragm_plan.dxf", _make_dxf_bytes(["DIAPHRAGM_ZONES"]))
        zf.writestr("calculations.pdf", _make_pdf_bytes())
        zf.writestr("design_basis.md", "# Design Basis\n" + ("Wind diaphragm engineering basis. " * 20))
    res_bad = wind_v.verify_deliverables(tmp_path)
    assert res_bad["passed"] is False
    assert any("hygiene error" in e for e in res_bad["blocking_errors"])
