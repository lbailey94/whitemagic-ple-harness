"""Negative controls for the pre-submission finite-scalar and extension guard."""

from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path

from harness.deliverables import (
    SELF_CHECK_BEGIN,
    SELF_CHECK_END,
    audit_submission_archive,
    build_self_check_command,
    extract_marker_json,
)
from harness.domain_verifiers.verifier_roof_deck_design import (
    _finite_scalar_column_issues,
    verify_deliverables as verify_roof,
)
from harness.domain_verifiers.verifier_wind_diaphragm_shear import (
    _check_numeric_sheet_bounds,
    verify_deliverables as verify_wind,
)
from tests.test_deliverables_v22 import _make_minimal_xlsx_bytes
from tests.test_v26_scoring_lift import (
    _good_md_bytes,
    _register_xlsx_bytes,
    _roof_deck_xlsx_bytes,
    _wind_lateral_xlsx_bytes,
)

_INSTRUCTION = "Package .xlsx, .dxf, and .pdf inside output/submission.zip."


def _run_cmd(cmd: str) -> str:
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=45)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_inf_cost_and_deflection_ratio_are_rejected(tmp_path: Path) -> None:
    xlsx = _make_minimal_xlsx_bytes({
        "Cost": [["Item", "TotalCost", "defl_ratio"], ["Deck", "inf", "Infinity"]],
        "Drift": [["Zone", "drift_in"], ["N", "nan"]],
    })
    zip_path = tmp_path / "submission.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("schedule.xlsx", xlsx)
        zf.writestr("plan.dxf", b"0\nSECTION\n2\nENTITIES\n0\nENDSEC\n0\nEOF\n")
        zf.writestr("report.pdf", b"%PDF-1.4\n" + b"0" * 80 + b"\n%%EOF\n")
        zf.writestr(
            "summary.json",
            '{"installed_cost": Infinity, "deflection_ratio": Infinity}',
        )

    host_issues = "\n".join(audit_submission_archive(str(zip_path), instruction=_INSTRUCTION))
    assert "non-finite" in host_issues
    assert "cost" in host_issues
    assert "deflection/ratio" in host_issues

    parsed = extract_marker_json(
        _run_cmd(build_self_check_command([str(zip_path)], instruction=_INSTRUCTION)),
        SELF_CHECK_BEGIN,
        SELF_CHECK_END,
    )
    assert parsed is not None
    joined = "\n".join(parsed["critical_issues"])
    assert "non-finite" in joined
    assert "cost < inf" in joined or "non-finite cost" in joined

    roof_hits = _finite_scalar_column_issues({
        "CalcSummary": [["Check", "Utilization", "TotalCost"], ["Flexure", "inf", "Infinity"]],
    })
    assert roof_hits
    assert any("cost" in hit for hit in roof_hits)

    cost_ok, cost_msg = _check_numeric_sheet_bounds(
        [["Item", "TotalCost"], ["Deck", "inf"]],
        "Cost",
        ("cost",),
        1e9,
    )
    assert cost_ok is False
    assert "non-finite" in cost_msg

    roof_root = tmp_path / "roof_inf"
    roof_zip = roof_root / "output" / "submission.zip"
    roof_zip.parent.mkdir(parents=True)
    with zipfile.ZipFile(roof_zip, "w") as zf:
        zf.writestr("deck_design.xlsx", _roof_deck_xlsx_bytes(inf_cell=True))
        zf.writestr("constraint_register.xlsx", _register_xlsx_bytes(8))
        zf.writestr("roof_deck_plan.dxf", b"0\nSECTION\n2\nENTITIES\n0\nLINE\n8\n0\n" + b"0" * 180)
        zf.writestr("design_basis.md", _good_md_bytes())
    roof_res = verify_roof(roof_root)
    assert roof_res["passed"] is False
    assert "nonfinite_cost_or_ratio" in roof_res["blocking_errors"]


def test_missing_dxf_and_pdf_block_submission_zip(tmp_path: Path) -> None:
    xlsx = _make_minimal_xlsx_bytes({
        "Summary": [["Metric", "TotalCost"], ["Deck", 12000.0]],
    })
    zip_path = tmp_path / "submission.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("schedule.xlsx", xlsx)
        zf.writestr("summary.json", json.dumps({"total_cost": 12000.0}))

    host_issues = "\n".join(audit_submission_archive(str(zip_path), instruction=_INSTRUCTION))
    assert "missing expected artifact extension" in host_issues
    assert ".dxf" in host_issues
    assert ".pdf" in host_issues

    parsed = extract_marker_json(
        _run_cmd(build_self_check_command([str(zip_path)], instruction=_INSTRUCTION)),
        SELF_CHECK_BEGIN,
        SELF_CHECK_END,
    )
    assert parsed is not None
    joined = "\n".join(parsed["critical_issues"])
    assert "missing expected artifact extension" in joined
    assert ".dxf" in joined and ".pdf" in joined

    complete = tmp_path / "complete.zip"
    with zipfile.ZipFile(complete, "w") as zf:
        zf.writestr("schedule.xlsx", xlsx)
        zf.writestr("plan.dxf", b"0\nSECTION\n2\nENTITIES\n0\nENDSEC\n0\nEOF\n" + b" " * 40)
        zf.writestr("report.pdf", b"%PDF-1.4\n1 0 obj<<>>endobj\n" + b"0" * 40)
    assert audit_submission_archive(str(complete), instruction=_INSTRUCTION) == []

    wind_root = tmp_path / "wind_missing_drawings"
    wind_zip = wind_root / "output" / "submission.zip"
    wind_zip.parent.mkdir(parents=True)
    with zipfile.ZipFile(wind_zip, "w") as zf:
        zf.writestr("lateral_schedule.xlsx", _wind_lateral_xlsx_bytes())
        zf.writestr("constraint_register.xlsx", _register_xlsx_bytes(8))
        zf.writestr("design_basis.md", _good_md_bytes())
    wind_res = verify_wind(wind_root)
    assert wind_res["passed"] is False
    names = {item["name"] for item in wind_res["checks"] if item["passed"] is False}
    assert "diaphragm_plan_dxf" in names
    assert "calculations_pdf" in names
