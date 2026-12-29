"""Targeted unit tests for PLE v2.8 G=0 -> G=1 & Safe-Rollback O' Hillclimb P0/P1 interventions."""

from __future__ import annotations

import json
import math
import subprocess
import types
import zipfile
from pathlib import Path
from typing import Any

import pytest

import serve
from harness.deliverables import (
    PY_SMOKE_BEGIN,
    PY_SMOKE_END,
    SELF_CHECK_BEGIN,
    SELF_CHECK_END,
    build_py_smoke_run_command,
    build_self_check_command,
    extract_marker_json,
)
from harness.verifier import EngineeringVerifier
from tests.test_deliverables_v22 import _make_minimal_xlsx_bytes
from tests.test_protocol import _text_turn, _tool_turn
from tests.test_vision_and_pacing import _run_ws_agent


def _run_cmd(cmd: str) -> str:
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=45)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def _local_session(workdir: Path, instruction: str, task_id: str = "v28-test") -> Any:
    async def _noop_log(_msg: str) -> None:
        return None

    async def _local_exec(cmd: str, timeout_sec: int = 30) -> dict[str, Any]:
        proc = subprocess.run(
            cmd, shell=True, cwd=str(workdir), capture_output=True, text=True, timeout=timeout_sec
        )
        return {
            "exit_code": proc.returncode,
            "output": (proc.stdout or "") + (proc.stderr or ""),
            "timed_out": False,
        }

    async def _local_read(cpath: str) -> bytes:
        return Path(cpath).read_bytes()

    async def _local_write(cpath: str, data: bytes | str, append: bool = False) -> None:
        raw = data.encode("utf-8") if isinstance(data, str) else data
        p = Path(cpath)
        p.parent.mkdir(parents=True, exist_ok=True)
        if append and p.exists():
            p.write_bytes(p.read_bytes() + raw)
        else:
            p.write_bytes(raw)

    return types.SimpleNamespace(
        task={"session": task_id},
        workdir=str(workdir),
        instruction=instruction,
        limits={},
        mcp_servers=[],
        final_message="",
        log=_noop_log,
        exec=_local_exec,
        read_file=_local_read,
        write_file=_local_write,
    )


def _dxf_bytes_with_text(text_line: str) -> bytes:
    return (
        "0\nSECTION\n2\nHEADER\n0\nENDSEC\n"
        "0\nSECTION\n2\nENTITIES\n"
        "0\nLINE\n8\nDECK\n10\n0.0\n20\n0.0\n11\n120.0\n21\n0.0\n"
        f"0\nTEXT\n8\nNOTES\n10\n5.0\n20\n5.0\n40\n2.5\n1\n{text_line}\n"
        "0\nENDSEC\n0\nEOF\n"
    ).encode("utf-8")


def _pdf_bytes_with_text(text_line: str) -> bytes:
    body = f"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\n({text_line})\n" + ("0" * 300) + "\n%%EOF\n"
    return body.encode("utf-8")


# ---------------------------------------------------------------------------
# P0-1: ERR_CONNECTIVITY / non-zero IfcFlowSegment length & connectivity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_1_ifc_connectivity_rejects_zero_length_and_unreached_consumers(tmp_path: Path) -> None:
    workdir = tmp_path / "mep_ws"
    task_out = workdir / "dc_model__hall_seed000_d000__mep_routing" / "output"
    task_out.mkdir(parents=True)
    ifc_path = task_out / "mep_routed.ifc"
    py_path = task_out / "solution.py"

    # 1. Zero-length pipe segment + disconnected CRAH-01 & CRAH-02
    bad_ifc = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#1=IFCPROJECT('0',$,'P',$,$,$,$,$,$);\n"
        "#2=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#3));\n"
        "#3=IFCEXTRUDEDAREASOLID(#4,$,$,0.);\n"
        "#4=IFCAXIS2PLACEMENT3D(#10,$,$);\n"
        "#10=IFCCARTESIANPOINT((0.,0.,0.));\n"
        "#11=IFCLOCALPLACEMENT($,#4);\n"
        "#5=IFCPIPESEGMENT('1',$,'Pipe1',$,$,#11,#6,$);\n"
        "#6=IFCPRODUCTDEFINITIONSHAPE($,$,(#2));\n"
        "#20=IFCCARTESIANPOINT((9000.,0.,0.));\n"
        "#21=IFCAXIS2PLACEMENT3D(#20,$,$);\n"
        "#22=IFCLOCALPLACEMENT($,#21);\n"
        "#23=IFCFLOWTERMINAL('t1',$,'CRAH-01',$,$,#22,$,$);\n"
        "#24=IFCFLOWTERMINAL('t2',$,'CRAH-02',$,$,#22,$,$);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    ifc_path.write_text(bad_ifc, encoding="utf-8")
    py_code = f"import pathlib, sys\npathlib.Path(sys.argv[1], 'mep_routed.ifc').write_text({bad_ifc!r})\n"
    py_path.write_text(py_code, encoding="utf-8")

    sc = extract_marker_json(
        _run_cmd(build_self_check_command([str(ifc_path)], instruction="Route MEP pipes to CRAH terminals.")),
        SELF_CHECK_BEGIN,
        SELF_CHECK_END,
    )
    assert sc is not None
    meta = sc["files"][str(ifc_path)]
    assert meta["routed_length_mm"] == 0.0
    assert meta["connectivity_ok"] is False
    assert "CRAH-01" in meta["unreached_consumers"]
    assert "CRAH-02" in meta["unreached_consumers"]
    assert any("routed_length_mm" in iss for iss in sc["critical_issues"])
    assert any("CRAH-01" in iss for iss in sc["critical_issues"])

    smoke = extract_marker_json(
        _run_cmd(build_py_smoke_run_command(str(py_path), instruction="Route MEP pipes to CRAH terminals.")),
        PY_SMOKE_BEGIN,
        PY_SMOKE_END,
    )
    assert smoke is not None and smoke["ok"] is False and smoke["stage"] == "check_ifc"

    session = _local_session(workdir, "Route MEP pipes in output/solution.py to CRAH-01 and CRAH-02.")
    agent = serve.Agent(session, client=object(), model_name="gemini-4-hydrogen", state_dir=tmp_path / "st1")
    block_reason = await agent._ifc_snapshot_block_reason(str(py_path), py_code.encode("utf-8"))
    assert block_reason is not None
    assert "CRAH-01" in block_reason or "routed_length" in block_reason

    deliv = {
        "summary": "MEP route",
        "quantities": {"routed_length_mm": {"value": 0.0, "unit": "mm"}},
        "claims": [{"id": "C1", "clause": "ASHRAE", "metric_key": "routed_length_mm", "value": 0.0, "unit": "mm"}],
    }
    fail_chk = json.loads(await agent.verify_and_checkpoint(deliv, deliverable_files=[str(ifc_path)]))
    assert fail_chk["G"] == 0
    assert agent.has_deliverable_write is False
    assert any("CRAH-01" in d for d in fail_chk["repair_directives"])

    # 2. Connected pipe reaching CRAH-01 (via endpoint proximity) & CRAH-02 (via IfcRelConnectsPorts)
    good_ifc = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#1=IFCPROJECT('0',$,'P',$,$,$,$,$,$);\n"
        "#10=IFCCARTESIANPOINT((0.,0.,0.));\n"
        "#11=IFCCARTESIANPOINT((9000.,0.,0.));\n"
        "#12=IFCPOLYLINE((#10,#11));\n"
        "#2=IFCSHAPEREPRESENTATION($,'Body','Curve2D',(#12));\n"
        "#4=IFCAXIS2PLACEMENT3D(#10,$,$);\n"
        "#15=IFCLOCALPLACEMENT($,#4);\n"
        "#6=IFCPRODUCTDEFINITIONSHAPE($,$,(#2));\n"
        "#5=IFCPIPESEGMENT('1',$,'Pipe1',$,$,#15,#6,$);\n"
        "#21=IFCAXIS2PLACEMENT3D(#11,$,$);\n"
        "#22=IFCLOCALPLACEMENT($,#21);\n"
        "#23=IFCFLOWTERMINAL('t1',$,'CRAH-01',$,$,#22,$,$);\n"
        "#30=IFCDISTRIBUTIONPORT('p1',$,'P1',$,$,$,$);\n"
        "#31=IFCDISTRIBUTIONPORT('p2',$,'P2',$,$,$,$);\n"
        "#32=IFCRELNESTS('n1',$,$,$,#5,(#30));\n"
        "#33=IFCRELNESTS('n2',$,$,$,#24,(#31));\n"
        "#34=IFCRELCONNECTSPORTS('cp1',$,$,$,#30,#31,$);\n"
        "#24=IFCFLOWTERMINAL('t2',$,'CRAH-02',$,$,$,$,$);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    ifc_path.write_text(good_ifc, encoding="utf-8")
    good_py_code = (
        "import pathlib, sys\n"
        "def build_route():\n"
        f"    pathlib.Path(sys.argv[1], 'mep_routed.ifc').write_text({good_ifc!r})\n"
        "    return 9000\n"
        "if __name__ == '__main__':\n"
        "    build_route()\n"
    )
    py_path.write_text(good_py_code, encoding="utf-8")

    sc_ok = extract_marker_json(
        _run_cmd(build_self_check_command([str(ifc_path)], instruction="Route MEP pipes to CRAH terminals.")),
        SELF_CHECK_BEGIN,
        SELF_CHECK_END,
    )
    assert sc_ok is not None and sc_ok["critical_issues"] == []
    assert sc_ok["files"][str(ifc_path)]["routed_length_mm"] == pytest.approx(9000.0)
    assert sc_ok["files"][str(ifc_path)]["connectivity_ok"] is True
    assert sc_ok["files"][str(ifc_path)]["unreached_consumers"] == []

    assert await agent._ifc_snapshot_block_reason(str(py_path), good_py_code.encode("utf-8")) is None
    pass_chk = json.loads(
        await agent.verify_and_checkpoint(
            {
                "summary": "Connected MEP route",
                "quantities": {"routed_length_mm": {"value": 9000.0, "unit": "mm"}},
                "claims": [{"id": "C1", "clause": "ASHRAE", "metric_key": "routed_length_mm", "value": 9000.0, "unit": "mm"}],
            },
            deliverable_files=[str(ifc_path)],
        )
    )
    assert pass_chk["G"] == 1, pass_chk


# ---------------------------------------------------------------------------
# P0-2: Finite-cost & multi-scenario DesignBasis guard + Turn-15 pin audit
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_2_finite_cost_design_basis_schema_and_turn15_pin_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workdir = tmp_path / "wind_ws"
    (workdir / "output").mkdir(parents=True)
    zip_path = workdir / "output" / "submission.zip"

    bad_xlsx = _make_minimal_xlsx_bytes({
        "DesignBasis": [["Param", "Value"], ["GoverningStandard", ""], ["LoadFactor", 1.0]],
        "Scenarios": [["ScenarioID", "Shear_plf", "TotalCost"], ["", 210.0, 50000.0], ["W02", 220.0, 99999.0]],
    })
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("lateral.xlsx", bad_xlsx)
        zf.writestr("summary.json", json.dumps({"cost": float("inf"), "DesignBasis": {}, "scenarios": []}))

    sc_bad = extract_marker_json(
        _run_cmd(
            build_self_check_command(
                [str(zip_path)],
                instruction="Design wind diaphragm across scenarios W02..W04 with cost < 40000.",
            )
        ),
        SELF_CHECK_BEGIN,
        SELF_CHECK_END,
    )
    assert sc_bad is not None
    joined = "\n".join(sc_bad["critical_issues"])
    assert "Unpopulated" in joined or "unpopulated" in joined
    assert "blank/placeholder scenario IDs" in joined
    assert "cost/ratio bound violation" in joined
    assert "non-finite" in joined
    assert "W03" in joined

    # Turn-15 DesignBasis pin audit fires once when pins missing, and verify_and_checkpoint blocks G=1
    good_xlsx = _make_minimal_xlsx_bytes({
        "DesignBasis": [["Param", "Value"], ["GoverningStandard", "ASCE 7-22"], ["LoadFactor", 1.0]],
        "Scenarios": [
            ["ScenarioID", "Shear_plf", "TotalCost"],
            ["W02", 210.0, 20000.0],
            ["W03", 220.0, 20000.0],
            ["W04", 230.0, 20000.0],
        ],
    })
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("lateral.xlsx", good_xlsx)
        zf.writestr("summary.json", json.dumps({"installed_cost": 20000.0, "DesignBasis": {"std": "ASCE 7-22"}, "scenarios": [{"id": "W02"}, {"id": "W03"}, {"id": "W04"}]}))

    monkeypatch.setenv("MAX_TURNS", "22")
    turns = [_tool_turn(f"b_{i}", "bash", {"command": "echo check"}) for i in range(1, 16)]
    turns.append(_text_turn("Finished."))
    turns.append(_text_turn("Confirmed."))
    fake_client, frames, _ws_agent = await _run_ws_agent(
        workdir,
        tmp_path / "st_p02",
        turns,
        instruction="Design multi-scenario structural truss across W02..W04 and write output/submission.zip.",
        max_turns=22,
    )
    assert any(f.get("type") == "done" for f in frames)
    turn15_msgs = json.dumps(fake_client.chat.completions.calls[14]["messages"])
    assert "[DESIGN-BASIS-PIN-AUDIT]" in turn15_msgs

    # Local agent with Turn-15 audit marked fired: without pins / with cost >= bound -> blocks G=1
    session = _local_session(
        workdir,
        "Design multi-scenario structural truss across W02..W04 and write output/submission.zip.",
    )
    agent = serve.Agent(session, client=object(), model_name="gemini-4-hydrogen", state_dir=tmp_path / "st_p02_local")
    agent._design_basis_pin_audit_sent = True

    over_bound = json.loads(
        await agent.verify_and_checkpoint(
            {
                "summary": "Multi-scenario design",
                "quantities": {"installed_cost": {"value": 55000.0, "unit": "ratio"}},
                "claims": [{"id": "C1", "clause": "ASCE 7-22", "metric_key": "installed_cost", "value": 55000.0, "unit": "ratio"}],
                "design_basis": {"standard": "ASCE 7-22"},
                "scenarios": [{"scenario_id": "W02"}, {"scenario_id": "W03"}, {"scenario_id": "W04"}],
            },
            objective={"bound": 40000.0, "scenarios": ["W02", "W03", "W04"]},
            deliverable_files=[str(zip_path)],
        )
    )
    assert over_bound["G"] == 0
    assert any("DESIGN-BASIS-PIN-AUDIT" in e or "FINITE-GUARD" in e for e in over_bound["file_errors"])

    # Pin standard, load factor, and scenario matrix -> passes G=1
    await agent.pin_invariant("governing_standard", "ASCE 7-22", "", "ASCE 7-22 Ch.27")
    await agent.pin_invariant("load_factor_wind", "1.0", "", "ASCE 7-22 2.4.1")
    await agent.pin_invariant("scenario_matrix", "W02,W03,W04", "", "Spec")
    ok_res = json.loads(
        await agent.verify_and_checkpoint(
            {
                "summary": "Multi-scenario design",
                "quantities": {"installed_cost": {"value": 20000.0, "unit": "ratio"}},
                "claims": [{"id": "C1", "clause": "ASCE 7-22 Ch.27", "metric_key": "installed_cost", "value": 20000.0, "unit": "ratio"}],
                "design_basis": {"standard": "ASCE 7-22"},
                "scenarios": [{"scenario_id": "W02"}, {"scenario_id": "W03"}, {"scenario_id": "W04"}],
            },
            objective={"bound": 40000.0, "scenarios": ["W02", "W03", "W04"]},
            deliverable_files=[str(zip_path)],
        )
    )
    assert ok_res["G"] == 1, ok_res


# ---------------------------------------------------------------------------
# P0-3: Domain-verifier-backed constraint register completeness floor
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_3_constraint_register_completeness_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workdir = tmp_path / "reg_ws"
    (workdir / "output").mkdir(parents=True)
    out_file = workdir / "output" / "result.json"
    out_file.write_text('{"ok": true}\n', encoding="utf-8")

    reg_state = {"rows_filed": 3, "unregistered": ["F8_PIER_DRIFT"], "precision": 0.4}

    def _fake_verify_domain(self: Any, root_dir: Path, **kwargs: Any) -> dict[str, Any]:
        return {
            "matched": True,
            "task_id": "wind-diaphragm-shear",
            "domain": "structural",
            "grading": "checks",
            "passed": True,
            "score_estimate": 0.9,
            "checks": [{"name": "diaphragm", "passed": True}],
            "blocking_errors": [],
            "governing_standards": ["ASCE 7-22"],
            **reg_state,
        }

    monkeypatch.setattr(serve.EngineeringVerifier, "verify_domain", _fake_verify_domain)
    session = _local_session(workdir, "Design wind diaphragm and write output/result.json.")
    agent = serve.Agent(session, client=object(), model_name="gemini-4-hydrogen", state_dir=tmp_path / "st_p03")
    deliv = {
        "summary": "Wind design",
        "quantities": {"util": {"value": 0.6, "unit": "ratio"}},
        "claims": [{"id": "C1", "clause": "ASCE 7-22", "metric_key": "util", "value": 0.6, "unit": "ratio"}],
    }

    fail_res = json.loads(await agent.verify_and_checkpoint(deliv, deliverable_files=[str(out_file)]))
    assert fail_res["G"] == 0
    assert any("rows_filed=3" in e for e in fail_res["file_errors"])
    assert any("F8_PIER_DRIFT" in e for e in fail_res["file_errors"])
    assert any("precision" in e for e in fail_res["file_errors"])
    assert len(fail_res["repair_directives"]) >= 3

    reg_state.update({"rows_filed": 10, "unregistered": [], "precision": 0.85})
    pass_res = json.loads(await agent.verify_and_checkpoint(deliv, deliverable_files=[str(out_file)]))
    assert pass_res["G"] == 1


# ---------------------------------------------------------------------------
# P1-1: Cross-artifact DXF/PDF/XLSX/JSON parity inside submission.zip
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_1_cross_artifact_parity_and_missing_extensions_in_zip(tmp_path: Path) -> None:
    workdir = tmp_path / "parity_ws"
    (workdir / "output").mkdir(parents=True)
    zip_path = workdir / "output" / "submission.zip"

    # 1. Missing .pdf and .dxf when instruction asks for .xlsx, .dxf, .pdf, .json + scalar drift
    xlsx_bytes = _make_minimal_xlsx_bytes({
        "DesignBasis": [["Param", "Value"], ["total_cost", 25000.0], ["max_shear_plf", 310.0]],
        "Summary": [["Metric", "Val"], ["total_cost", 25000.0], ["max_shear_plf", 310.0]],
    })
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("schedule.xlsx", xlsx_bytes)
        zf.writestr("summary.json", json.dumps({"total_cost": 45000.0, "max_shear_plf": 310.0}))

    sc_miss = extract_marker_json(
        _run_cmd(
            build_self_check_command(
                [str(zip_path)],
                instruction="Package .xlsx, .dxf, .pdf, and .json inside output/submission.zip.",
            )
        ),
        SELF_CHECK_BEGIN,
        SELF_CHECK_END,
    )
    assert sc_miss is not None
    joined = "\n".join(sc_miss["critical_issues"])
    assert "missing expected artifact extension" in joined
    assert "[CROSS-ARTIFACT-PARITY]" in joined

    # 2. All extensions present & matching scalars across XLSX, JSON, DXF, PDF -> passes G=1
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("schedule.xlsx", xlsx_bytes)
        zf.writestr("summary.json", json.dumps({"total_cost": 25000.0, "max_shear_plf": 310.0}))
        zf.writestr("plan.dxf", _dxf_bytes_with_text("total_cost=25000.0 max_shear_plf=310.0"))
        zf.writestr("report.pdf", _pdf_bytes_with_text("total_cost=25000.0 max_shear_plf=310.0"))

    sc_ok = extract_marker_json(
        _run_cmd(
            build_self_check_command(
                [str(zip_path)],
                instruction="Package .xlsx, .dxf, .pdf, and .json inside output/submission.zip.",
            )
        ),
        SELF_CHECK_BEGIN,
        SELF_CHECK_END,
    )
    assert sc_ok is not None and sc_ok["critical_issues"] == []

    session = _local_session(
        workdir,
        "Package .xlsx, .dxf, .pdf, and .json inside output/submission.zip.",
        task_id="parity-ok",
    )
    agent = serve.Agent(session, client=object(), model_name="gemini-4-hydrogen", state_dir=tmp_path / "st_p11")
    await agent.pin_invariant("governing_standard", "ASCE 7-22", "", "ASCE 7-22")
    await agent.pin_invariant("load_factor", "1.0", "", "ASCE 7-22")
    await agent.pin_invariant("scenario_matrix", "W02", "", "Spec")
    res_ok = json.loads(
        await agent.verify_and_checkpoint(
            {
                "summary": "Parity clean",
                "quantities": {"total_cost": {"value": 25000.0, "unit": "ratio"}},
                "claims": [{"id": "C1", "clause": "ASCE 7-22", "metric_key": "total_cost", "value": 25000.0, "unit": "ratio"}],
            },
            deliverable_files=[str(zip_path)],
        )
    )
    assert res_ok["G"] == 1


# ---------------------------------------------------------------------------
# P1-2: checks-judge automatic check_unit_consistency() & manifest checks
# ---------------------------------------------------------------------------


def test_p1_2_checks_judge_unit_consistency_and_multi_package_checks(tmp_path: Path) -> None:
    verifier = EngineeringVerifier()

    # 1. foundation-strategy: psf-as-ksf trap + wrong pad count -> fail; 6 valid pads -> pass
    fnd_bad = tmp_path / "fnd_bad"
    (fnd_bad / "output").mkdir(parents=True)
    bad_pads = [
        {"id": f"P{i}", "system": "spread_footing", "B_ft": 10.0, "L_ft": 10.0, "q_service_ksf": 2.5, "q_allow_ksf": 4000.0, "settlement_in": 0.4}
        for i in range(1, 6)
    ]
    with zipfile.ZipFile(fnd_bad / "output" / "submission.zip", "w") as zf:
        zf.writestr("foundation_strategy.json", json.dumps({"pads": bad_pads}))
    res_fnd_bad = verifier.verify_domain(
        fnd_bad,
        instruction="Evaluate foundation bearing pressure and settlement per IBC Chapter 18 and ASTM.",
    )
    assert res_fnd_bad["passed"] is False
    assert any("psf" in e or "scale trap" in e.lower() for e in res_fnd_bad["blocking_errors"])

    fnd_ok = tmp_path / "fnd_ok"
    (fnd_ok / "output").mkdir(parents=True)
    good_pads = [
        {"id": f"P{i}", "system": "spread_footing", "B_ft": 10.0, "L_ft": 10.0, "q_service_ksf": 2.5, "q_allow_ksf": 4.0, "settlement_in": 0.4 + 0.05 * i, "bearing_fs": 3.2}
        for i in range(1, 7)
    ]
    with zipfile.ZipFile(fnd_ok / "output" / "submission.zip", "w") as zf:
        zf.writestr("foundation_strategy.json", json.dumps({"pads": good_pads}))
    res_fnd_ok = verifier.verify_domain(
        fnd_ok,
        instruction="Evaluate foundation bearing pressure and settlement per IBC Chapter 18 and ASTM.",
        deliverable={"quantities": {"q_allow": {"value": 4.0, "unit": "ksf", "expected_unit": "ksf"}}},
    )
    assert res_fnd_ok["passed"] is True

    # 2. electrical VD: 3-phase single-phase factor-2 trap -> fail; sqrt(3) -> pass
    lv_bad = tmp_path / "lv_bad"
    (lv_bad / "output").mkdir(parents=True)
    trap_vd_pct = (2.0 * 12.9 * 80.0 * 150.0 / 66360.0) / 480.0 * 100.0
    with zipfile.ZipFile(lv_bad / "output" / "submission.zip", "w") as zf:
        zf.writestr(
            "wire_schedule.json",
            json.dumps({
                "circuits": [{
                    "circuit_id": "FDR-1",
                    "phases": 3,
                    "current_a": 80.0,
                    "length_ft": 150.0,
                    "circular_mils": 66360.0,
                    "voltage_v": 480.0,
                    "ampacity_a": 130.0,
                    "vd_pct": trap_vd_pct,
                }]
            }),
        )
    res_lv_bad = verifier.verify_domain(
        lv_bad,
        instruction="Size 3-phase feeder cable per NEC / NFPA 70 voltage drop limits.",
    )
    assert res_lv_bad["passed"] is False
    assert any("sqrt(3)" in e for e in res_lv_bad["blocking_errors"])

    lv_ok = tmp_path / "lv_ok"
    (lv_ok / "output").mkdir(parents=True)
    good_vd_pct = (math.sqrt(3.0) * 12.9 * 80.0 * 150.0 / 66360.0) / 480.0 * 100.0
    with zipfile.ZipFile(lv_ok / "output" / "submission.zip", "w") as zf:
        zf.writestr(
            "wire_schedule.json",
            json.dumps({
                "circuits": [{
                    "circuit_id": "FDR-1",
                    "phases": 3,
                    "current_a": 80.0,
                    "length_ft": 150.0,
                    "circular_mils": 66360.0,
                    "voltage_v": 480.0,
                    "ampacity_a": 130.0,
                    "vd_pct": good_vd_pct,
                }]
            }),
        )
    res_lv_ok = verifier.verify_domain(
        lv_ok,
        instruction="Size 3-phase feeder cable per NEC / NFPA 70 voltage drop limits.",
    )
    assert res_lv_ok["passed"] is True

    # 3. structural multi-package: 1 bid package + unit mismatch -> fail; 2 distinct packages -> pass
    eor_bad = tmp_path / "eor_bad"
    eor_bad_zip = eor_bad / "output" / "submission.zip"
    eor_bad_zip.parent.mkdir(parents=True)
    with zipfile.ZipFile(eor_bad_zip, "w") as zf:
        zf.writestr(
            "eor_corrections.json",
            json.dumps({
                "eor_seal": True,
                "packages": [{"package_id": "BP-1", "corrections": [{"item": 1, "sheet": "S101", "comment": "Use 1.2D+1.6L = 120 kips"}]}],
            }),
        )
    res_eor_bad = verifier.verify_domain(
        eor_bad,
        instruction="Structural review corrections per ASCE 7-22 and AISC 360.",
        deliverable={"quantities": {"shear": {"value": 10.0, "unit": "kN", "expected_unit": "mm"}}},
    )
    assert res_eor_bad["passed"] is False
    assert any("unit_consistency" in k or "bid package" in " ".join(res_eor_bad["blocking_errors"]).lower() for k in res_eor_bad)

    eor_ok = tmp_path / "eor_ok"
    eor_ok_zip = eor_ok / "output" / "submission.zip"
    eor_ok_zip.parent.mkdir(parents=True)
    with zipfile.ZipFile(eor_ok_zip, "w") as zf:
        zf.writestr(
            "eor_corrections.json",
            json.dumps({
                "eor_seal": True,
                "packages": [
                    {"package_id": "BP-1", "corrections": [{"item": 1, "sheet": "S101", "comment": "Verify 120 kip chord"}]},
                    {"package_id": "BP-2", "corrections": [{"item": 1, "sheet": "S201", "comment": "Verify 450 plf shear"}]},
                ],
            }),
        )
    res_eor_ok = verifier.verify_domain(
        eor_ok,
        instruction="Structural review corrections per ASCE 7-22 and AISC 360.",
    )
    assert res_eor_ok["passed"] is True

    # 4. w1b-08/10 verifier.py hunks: dual-zip register lookup, psf unit guard, Al K=21.2 / 1-ph / fail-closed
    fnd_psf = tmp_path / "fnd_psf"
    fnd_psf_zip = fnd_psf / "output" / "submission.zip"
    fnd_psf_zip.parent.mkdir(parents=True)
    psf_pads = [
        {"id": f"P{i}", "system": "spread_footing", "B_ft": 10.0, "L_ft": 10.0, "q_service_ksf": 2500.0, "q_allow_ksf": 4000.0, "pressure_unit": "psf", "settlement_in": 0.4, "bearing_fs": 3.5}
        for i in range(1, 7)
    ]
    # Sparse 2-row constraint_register.json inside canonical dual path must trigger check_register_completeness
    with zipfile.ZipFile(fnd_psf_zip, "w") as zf:
        zf.writestr("foundation_strategy.json", json.dumps({"pads": psf_pads}))
        zf.writestr("constraint_register.json", json.dumps({"rows": [{"family": "bearing_fs", "value": 3.5}]}))
    res_fnd_psf = verifier.verify_domain(
        fnd_psf,
        instruction="Evaluate foundation bearing pressure and settlement per IBC Chapter 18 and ASTM.",
    )
    assert res_fnd_psf["passed"] is False
    assert not any("without /1000 conversion" in e for e in res_fnd_psf["blocking_errors"])
    assert any("incomplete" in e.lower() or "missing" in e.lower() for e in res_fnd_psf["blocking_errors"])

    # 1-phase Al K=21.2 trap (using sqrt(3) instead of 2) + non-numeric vd_pct fail-closed
    lv_1ph_al = tmp_path / "lv_1ph_al"
    (lv_1ph_al / "output").mkdir(parents=True)
    bad_1ph_al_vd = (math.sqrt(3.0) * 21.2 * 40.0 * 100.0 / 26240.0) / 240.0 * 100.0
    with zipfile.ZipFile(lv_1ph_al / "output" / "submission.zip", "w") as zf:
        zf.writestr(
            "wire_schedule.json",
            json.dumps({
                "circuits": [
                    {
                        "circuit_id": "AL-1PH",
                        "phases": 1,
                        "conductor": "Al",
                        "current_a": 40.0,
                        "length_ft": 100.0,
                        "circular_mils": 26240.0,
                        "voltage_v": 240.0,
                        "ampacity_a": 65.0,
                        "vd_pct": bad_1ph_al_vd,
                    },
                    {
                        "circuit_id": "BAD-STR",
                        "phases": 3,
                        "current_a": 80.0,
                        "length_ft": 100.0,
                        "circular_mils": 66360.0,
                        "voltage_v": 480.0,
                        "ampacity_a": 130.0,
                        "vd_pct": "not-a-number",
                    },
                ]
            }),
        )
    res_lv_1ph_al = verifier.verify_domain(
        lv_1ph_al,
        instruction="Size 1-phase and 3-phase feeder cables per NEC / NFPA 70 voltage drop limits.",
    )
    assert res_lv_1ph_al["passed"] is False
    assert any("1-phase voltage drop factor trap" in e for e in res_lv_1ph_al["blocking_errors"])
    assert any("non-numeric" in e for e in res_lv_1ph_al["blocking_errors"])
