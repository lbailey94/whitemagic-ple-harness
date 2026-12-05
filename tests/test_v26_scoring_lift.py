"""Tests for whitemagic-ple-harness v2.6 scoring-lift fixes."""

from __future__ import annotations

import json
import subprocess
import types
import zipfile
from pathlib import Path
from typing import Any

import pytest

import serve
from harness.config import ZDRViolationError
from harness.deliverables import (
    PY_SMOKE_BEGIN,
    PY_SMOKE_END,
    SELF_CHECK_BEGIN,
    SELF_CHECK_END,
    build_py_smoke_run_command,
    build_self_check_command,
    extract_marker_json,
)
from harness.domain_verifiers import (
    verifier_roof_deck_design,
    verifier_wind_diaphragm_shear,
)
from tests.test_deliverables_v22 import _make_minimal_xlsx_bytes
from tests.test_protocol import _text_turn, _tool_turn
from tests.test_vision_and_pacing import _run_ws_agent


def _run_cmd(cmd: str) -> str:
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=45)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def _good_dxf_bytes() -> bytes:
    return (
        "0\nSECTION\n2\nHEADER\n0\nENDSEC\n"
        "0\nSECTION\n2\nENTITIES\n"
        "0\nLINE\n8\nDECK\n10\n0.0\n20\n0.0\n11\n120.0\n21\n0.0\n"
        "0\nLINE\n8\nWALLS\n10\n0.0\n20\n0.0\n11\n0.0\n21\n60.0\n"
        "0\nLINE\n8\nCHORDS\n10\n0.0\n20\n60.0\n11\n120.0\n21\n60.0\n"
        "0\nENDSEC\n0\nEOF\n"
    ).encode("utf-8")


def _good_pdf_bytes() -> bytes:
    body = "%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\n" + ("0" * 520) + "\n%%EOF\n"
    return body.encode("utf-8")


def _good_md_bytes() -> bytes:
    return (
        "# Engineering Design Basis\n\n"
        "Governing codes: ASCE 7-22, IBC 2024, AWC SDPWS-2021, AISI S100-16.\n"
        + ("Detailed load combinations, diaphragm shear, chord, collector, and drift methodology. " * 6)
    ).encode("utf-8")


def _register_xlsx_bytes(row_count: int = 8) -> bytes:
    rows: list[list[Any]] = [["ClauseID", "Code", "Requirement", "Status"]]
    for idx in range(1, row_count + 1):
        rows.append([f"CR-{idx:02d}", "ASCE 7-22", f"Verify load case and limit state {idx}", "PASS"])
    return _make_minimal_xlsx_bytes({"Constraint_Register": rows})


def _wind_lateral_xlsx_bytes(*, stub: bool = False, drift_inf: bool = False) -> bytes:
    sheets: dict[str, list[list[Any]]] = {}
    for sname in (
        "DeckZones",
        "ChordSchedule",
        "Piers",
        "ShearWalls",
        "Diaphragm",
        "Chords",
        "Drift",
        "Convergence",
        "Cost",
    ):
        if stub:
            sheets[sname] = [["ID", "Value"], [f"{sname}-1", 1.0]]
        elif sname == "Drift":
            val: Any = "inf" if drift_inf else 0.24
            sheets[sname] = [
                ["Zone", "Drift_in", "Limit_in", "Status"],
                ["North", val, 0.50, "OK"],
                ["South", 0.31, 0.50, "OK"],
            ]
        elif sname == "Cost":
            sheets[sname] = [
                ["Item", "Quantity", "UnitCost", "TotalCost"],
                ["RoofDeck", 4800, 3.25, 15600.0],
                ["Collectors", 12, 420.0, 5040.0],
            ]
        else:
            sheets[sname] = [
                ["Item", "Val1", "Val2"],
                [f"{sname}-A", 120.0, 1.0],
                [f"{sname}-B", 240.0, 2.0],
            ]
    return _make_minimal_xlsx_bytes(sheets)


def _roof_deck_xlsx_bytes(*, one_row_z1: bool = False, dup_drifts: bool = False, inf_cell: bool = False) -> bytes:
    if one_row_z1:
        return _make_minimal_xlsx_bytes({
            "Zones": [["Zone", "Span_ft"], ["Z1", 6.0]],
            "DesignBasis": [["Param", "Val"], ["Fy_ksi", 33.0]],
            "Drifts": [["Zone", "Delta_in"], ["Z1", 0.12]],
            "CalcSummary": [["Check", "Ratio"], ["Flexure", 0.55]],
            "Diaphragm": [["Zone", "Shear_plf"], ["Z1", 180.0]],
            "BOM": [["Mark", "Qty"], ["B1", 10]],
        })
    drift_rows: list[list[Any]] = [["Zone", "LoadCase", "Delta_in", "Limit_in"]]
    if dup_drifts:
        drift_rows.extend([["Z1", "Lr", 0.125, 0.30], ["Z1", "Lr", 0.125, 0.30]])
    else:
        drift_rows.extend([["Z1", "Lr", 0.125, 0.30], ["Z2", "Lr", 0.184, 0.30]])
    val_flex: Any = "inf" if inf_cell else 0.62
    return _make_minimal_xlsx_bytes({
        "Zones": [["Zone", "Span_ft", "Load_psf"], ["Z1", 6.0, 35.0], ["Z2", 7.5, 40.0]],
        "DesignBasis": [["Param", "Value"], ["Fy_ksi", 33.0], ["Omega_b", 1.67]],
        "Drifts": drift_rows,
        "CalcSummary": [["Check", "Utilization"], ["Flexure", val_flex], ["Uplift", 0.48]],
        "Diaphragm": [["Zone", "Shear_plf", "Chord_lb"], ["Z1", 210.0, 4200.0], ["Z2", 245.0, 5100.0]],
        "BOM": [["Mark", "DeckType", "Qty"], ["D1", "1.5B20", 24], ["D2", "1.5B18", 16]],
    })


def test_py_smoke_rejects_empty_ifc_and_accepts_valid_and_non_ifc(tmp_path: Path) -> None:
    bad_py = tmp_path / "bad_mep.py"
    bad_py.write_text(
        "import pathlib, sys\n"
        "out = pathlib.Path(sys.argv[1]) / 'model.ifc'\n"
        "out.write_text(\n"
        "    'ISO-10303-21;\\nHEADER;\\nFILE_SCHEMA((\"IFC4\"));\\nENDSEC;\\nDATA;\\n'\n"
        "    '#1=IFCPROJECT(\"0\",$,\"P\",$,$,$,$,$,$);\\n'\n"
        "    '#2=IFCBUILDINGELEMENTPROXY(\"1\",$,\"Stub\",$,$,$,$,$,$);\\n'\n"
        "    'ENDSEC;\\nEND-ISO-10303-21;\\n'\n"
        ")\n",
        encoding="utf-8",
    )
    out_bad = _run_cmd(build_py_smoke_run_command(str(bad_py), instruction="Route MEP pipes into model.ifc"))
    parsed_bad = extract_marker_json(out_bad, PY_SMOKE_BEGIN, PY_SMOKE_END)
    assert parsed_bad is not None
    assert parsed_bad["ok"] is False
    assert parsed_bad["stage"] == "check_ifc"

    good_py = tmp_path / "good_mep.py"
    good_py.write_text(
        "import pathlib, sys\n"
        "out = pathlib.Path(sys.argv[1]) / 'model.ifc'\n"
        "out.write_text(\n"
        "    'ISO-10303-21;\\nHEADER;\\nFILE_SCHEMA((\"IFC4\"));\\nENDSEC;\\nDATA;\\n'\n"
        "    '#1=IFCPROJECT(\"0\",$,\"P\",$,$,$,$,$,$);\\n'\n"
        "    '#2=IFCSHAPEREPRESENTATION($,\"Body\",\"SweptSolid\",(#3));\\n'\n"
        "    '#3=IFCEXTRUDEDAREASOLID(#4,$,$,1000.);\\n'\n"
        "    '#5=IFCPIPESEGMENT(\"1\",$,\"Pipe1\",$,$,$,#6,$,$);\\n'\n"
        "    '#6=IFCPRODUCTDEFINITIONSHAPE($,$,(#2));\\n'\n"
        "    'ENDSEC;\\nEND-ISO-10303-21;\\n'\n"
        ")\n",
        encoding="utf-8",
    )
    out_good = _run_cmd(build_py_smoke_run_command(str(good_py), instruction="Route MEP pipes into model.ifc"))
    parsed_good = extract_marker_json(out_good, PY_SMOKE_BEGIN, PY_SMOKE_END)
    assert parsed_good is not None
    assert parsed_good["ok"] is True

    non_ifc_py = tmp_path / "calc.py"
    non_ifc_py.write_text(
        "import pathlib, sys\n"
        "pathlib.Path(sys.argv[1], 'result.txt').write_text('ok\\n')\n",
        encoding="utf-8",
    )
    out_non_ifc = _run_cmd(build_py_smoke_run_command(str(non_ifc_py), instruction="Compute beam loads."))
    parsed_non_ifc = extract_marker_json(out_non_ifc, PY_SMOKE_BEGIN, PY_SMOKE_END)
    assert parsed_non_ifc is not None
    assert parsed_non_ifc["ok"] is True


@pytest.mark.asyncio
async def test_runnable_py_snapshot_gate_blocks_bad_ifc_and_allows_valid_or_non_ifc(tmp_path: Path) -> None:
    workdir = tmp_path / "mep_gate"
    (workdir / "output").mkdir(parents=True)

    bad_mep = (
        "import pathlib\n"
        "pathlib.Path('output/model.ifc').write_text(\n"
        "    'ISO-10303-21;\\nHEADER;\\nFILE_SCHEMA((\"IFC4\"));\\nENDSEC;\\nDATA;\\n'\n"
        "    '#1=IFCPROJECT(\"0\",$,\"P\",$,$,$,$,$,$);\\n'\n"
        "    '#2=IFCBUILDINGELEMENTPROXY(\"1\",$,\"Proxy\",$,$,$,$,$,$);\\n'\n"
        "    'ENDSEC;\\nEND-ISO-10303-21;\\n'\n"
        ")\n"
    )
    good_mep = (
        "import pathlib\n"
        "pathlib.Path('output/model.ifc').write_text(\n"
        "    'ISO-10303-21;\\nHEADER;\\nFILE_SCHEMA((\"IFC4\"));\\nENDSEC;\\nDATA;\\n'\n"
        "    '#1=IFCPROJECT(\"0\",$,\"P\",$,$,$,$,$,$);\\n'\n"
        "    '#2=IFCSHAPEREPRESENTATION($,\"Body\",\"SweptSolid\",(#3));\\n'\n"
        "    '#3=IFCEXTRUDEDAREASOLID(#4,$,$,1000.);\\n'\n"
        "    '#5=IFCPIPESEGMENT(\"1\",$,\"Pipe1\",$,$,$,#6,$,$);\\n'\n"
        "    '#6=IFCPRODUCTDEFINITIONSHAPE($,$,(#2));\\n'\n"
        "    'ENDSEC;\\nEND-ISO-10303-21;\\n'\n"
        ")\n"
    )
    non_ifc = "import pathlib\npathlib.Path('output/notes.txt').write_text('done\\n')\n"

    turns = [
        _tool_turn("w_bad", "write_file", {"path": "output/mep.py", "content": bad_mep}),
        _tool_turn("b_bad", "bash", {"command": "python3 output/mep.py"}),
        _tool_turn("w_good", "write_file", {"path": "output/mep.py", "content": good_mep}),
        _tool_turn("b_good", "bash", {"command": "python3 output/mep.py"}),
        _tool_turn("w_calc", "write_file", {"path": "output/calc.py", "content": non_ifc}),
        _tool_turn("b_calc", "bash", {"command": "python3 output/calc.py"}),
        _text_turn("Done."),
    ]
    fake_client, frames, agent = await _run_ws_agent(
        workdir,
        tmp_path / "state",
        turns,
        instruction="Route MEP pipes and write output/mep.py, output/model.ifc, and output/calc.py.",
        max_turns=12,
    )
    assert any(f.get("type") == "done" for f in frames)
    b_bad_out = fake_client.chat.completions.calls[2]["messages"][-1]["content"]
    assert "[RUNNABLE-BASELINE-GATE]" in b_bad_out
    assert str(workdir / "output" / "mep.py") in agent._last_runnable_py
    assert agent._last_runnable_py[str(workdir / "output" / "mep.py")].decode("utf-8") == good_mep
    assert str(workdir / "output" / "calc.py") in agent._last_runnable_py


@pytest.mark.asyncio
async def test_verify_domain_wired_in_checkpoint_steering_and_remote_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) verify_and_checkpoint + pre-finish/midrun steering with matched=True
    workdir = tmp_path / "domain_ws"
    (workdir / "output").mkdir(parents=True)
    out_file = workdir / "output" / "result.json"
    out_file.write_text('{"value": 10.0}\n', encoding="utf-8")

    state = {"passed": False}

    def _fake_verify_domain(self: Any, root_dir: Path, **kwargs: Any) -> dict[str, Any]:
        if state["passed"]:
            return {
                "matched": True,
                "task_id": "synthetic-domain",
                "domain": "structural",
                "passed": True,
                "score_estimate": 1.0,
                "checks": [{"name": "eq", "passed": True}],
                "blocking_errors": [],
                "governing_standards": ["ASCE 7-22"],
            }
        return {
            "matched": True,
            "task_id": "synthetic-domain",
            "domain": "structural",
            "passed": False,
            "score_estimate": 0.0,
            "checks": [{"name": "eq", "passed": False}],
            "blocking_errors": ["missing equilibrium check"],
            "governing_standards": ["ASCE 7-22"],
        }

    monkeypatch.setattr(serve.EngineeringVerifier, "verify_domain", _fake_verify_domain)

    async def _noop_log(_msg: str) -> None:
        return None

    async def _local_exec(cmd: str, timeout_sec: int = 30) -> dict[str, Any]:
        proc = subprocess.run(cmd, shell=True, cwd=str(workdir), capture_output=True, text=True, timeout=timeout_sec)
        return {"exit_code": proc.returncode, "output": (proc.stdout or "") + (proc.stderr or ""), "timed_out": False}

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

    fake_session = types.SimpleNamespace(
        task={"session": "domain-chk"},
        workdir=str(workdir),
        instruction="Design roof system per ASCE 7-22 and write output/result.json.",
        limits={},
        mcp_servers=[],
        final_message="",
        log=_noop_log,
        exec=_local_exec,
        read_file=_local_read,
        write_file=_local_write,
    )
    agent = serve.Agent(fake_session, client=object(), model_name="gemini-4-hydrogen", state_dir=tmp_path / "s_chk")
    deliv_payload = {
        "summary": "verified structural design",
        "quantities": {"util": {"value": 0.5, "unit": "ratio"}},
        "claims": [{"id": "C1", "clause": "ASCE-7", "metric_key": "util", "value": 0.5, "unit": "ratio"}],
    }
    constraints = [{"constraint_id": "max_util", "metric_key": "util", "op": "<=", "limit": 1.0, "unit": "ratio", "hard": True}]

    fail_resp = json.loads(
        await agent.verify_and_checkpoint(deliv_payload, constraints=constraints, deliverable_files=[str(out_file)])
    )
    assert fail_resp["G"] == 0
    assert fail_resp["domain_verification"]["matched"] is True
    assert any("[DOMAIN-VERIFIER]" in err for err in fail_resp["file_errors"])

    state["passed"] = True
    pass_resp = json.loads(
        await agent.verify_and_checkpoint(deliv_payload, constraints=constraints, deliverable_files=[str(out_file)])
    )
    assert pass_resp["G"] == 1
    assert pass_resp["domain_verification"]["passed"] is True

    # 2) Steering deduplication + mid-run/pre-finish steering via _run_ws_agent
    state["passed"] = False
    turns = [
        _tool_turn("w1", "write_file", {"path": "output/result.json", "content": '{"v": 1}\n'}),
        _text_turn("First finish attempt."),
        _text_turn("Second finish attempt."),
    ]
    fake_client, frames, agent_ws = await _run_ws_agent(
        workdir,
        tmp_path / "s_ws",
        turns,
        instruction="Design roof system per ASCE 7-22 and write output/result.json.",
        max_turns=8,
    )
    assert any(f.get("type") == "done" for f in frames)
    all_user_msgs = [
        m["content"] for call in fake_client.chat.completions.calls for m in call["messages"] if m.get("role") == "user"
    ]
    domain_nudges = [m for m in all_user_msgs if "[DOMAIN-VERIFIER]" in m]
    assert len(domain_nudges) >= 1
    assert agent_ws._domain_verifier_nudges == 1

    # 3) Remote staging path when anchor does not exist locally
    seen_roots: list[Path] = []
    seen_files: list[bool] = []

    def _remote_verify(self: Any, root_dir: Path, **kwargs: Any) -> dict[str, Any]:
        seen_roots.append(root_dir)
        seen_files.append((root_dir / "output" / "remote.txt").is_file())
        return {
            "matched": True,
            "task_id": "remote-task",
            "domain": "structural",
            "passed": True,
            "score_estimate": 1.0,
            "checks": [],
            "blocking_errors": [],
            "governing_standards": [],
        }

    monkeypatch.setattr(serve.EngineeringVerifier, "verify_domain", _remote_verify)

    async def _fake_read(cpath: str) -> bytes:
        if cpath.endswith("remote.txt"):
            return b"remote deliverable bytes"
        raise FileNotFoundError(cpath)

    remote_session = types.SimpleNamespace(
        task={"session": "remote-chk"},
        workdir="/nonexistent_container_workdir",
        instruction="Write output/remote.txt.",
        limits={},
        mcp_servers=[],
        final_message="",
        read_file=_fake_read,
        log=_noop_log,
    )
    remote_agent = serve.Agent(remote_session, client=object(), model_name="gemini-4-hydrogen", state_dir=tmp_path / "s_rem")
    res_remote = await remote_agent._run_domain_verifier(deliverable_paths=["/nonexistent_container_workdir/output/remote.txt"])
    assert res_remote["passed"] is True
    assert seen_files == [True]


def test_zdr_runtime_allows_internal_docker_and_rejects_remote_http() -> None:
    for url in (
        "http://egress:8080/v1",
        "http://172.17.0.1:4000/v1",
        "http://gateway.docker.internal:4000/v1",
        "http://[::1]:4000/v1",
    ):
        serve.validate_zdr_runtime(model_name="gemini-4-hydrogen", base_url=url)

    with pytest.raises(ZDRViolationError):
        serve.validate_zdr_runtime(model_name="gemini-4-hydrogen", base_url="http://insecure.remote.org/v1")
    with pytest.raises(ZDRViolationError):
        serve.validate_zdr_runtime(model_name="gemini:free", base_url="http://egress:8080/v1")


def test_ple_bundle_verifiers_and_check_xlsx_bytes(tmp_path: Path) -> None:
    # A. Wind diaphragm real PLE ZIP: pass vs 1-row stub / inf / 3-row register
    wind_root = tmp_path / "wind_ok"
    wind_zip = wind_root / "output" / "submission.zip"
    wind_zip.parent.mkdir(parents=True)
    with zipfile.ZipFile(wind_zip, "w") as zf:
        zf.writestr("lateral_schedule.xlsx", _wind_lateral_xlsx_bytes())
        zf.writestr("constraint_register.xlsx", _register_xlsx_bytes(8))
        zf.writestr("diaphragm_plan.dxf", _good_dxf_bytes())
        zf.writestr("calculations.pdf", _good_pdf_bytes())
        zf.writestr("design_basis.md", _good_md_bytes())
    assert verifier_wind_diaphragm_shear.verify_deliverables(wind_root)["passed"] is True

    wind_bad = tmp_path / "wind_bad"
    wind_bad_zip = wind_bad / "output" / "submission.zip"
    wind_bad_zip.parent.mkdir(parents=True)
    with zipfile.ZipFile(wind_bad_zip, "w") as zf:
        zf.writestr("lateral_schedule.xlsx", _wind_lateral_xlsx_bytes(stub=True, drift_inf=True))
        zf.writestr("constraint_register.xlsx", _register_xlsx_bytes(3))
        zf.writestr("diaphragm_plan.dxf", _good_dxf_bytes())
        zf.writestr("calculations.pdf", _good_pdf_bytes())
        zf.writestr("design_basis.md", _good_md_bytes())
    wind_bad_res = verifier_wind_diaphragm_shear.verify_deliverables(wind_bad)
    assert wind_bad_res["passed"] is False
    assert any("1-row stub" in err or "non-finite" in err for err in wind_bad_res["blocking_errors"])
    assert any("constraint_register.xlsx" in err for err in wind_bad_res["blocking_errors"])

    # B. Roof deck real PLE ZIP: pass vs 1-row Z1 dummy / duplicate drifts / inf / 3-row register
    roof_root = tmp_path / "roof_ok"
    roof_zip = roof_root / "output" / "submission.zip"
    roof_zip.parent.mkdir(parents=True)
    with zipfile.ZipFile(roof_zip, "w") as zf:
        zf.writestr("deck_design.xlsx", _roof_deck_xlsx_bytes())
        zf.writestr("constraint_register.xlsx", _register_xlsx_bytes(8))
        zf.writestr("roof_deck_plan.dxf", _good_dxf_bytes())
        zf.writestr("design_basis.md", _good_md_bytes())
    assert verifier_roof_deck_design.verify_deliverables(roof_root)["passed"] is True

    roof_bad = tmp_path / "roof_bad"
    roof_bad_zip = roof_bad / "output" / "submission.zip"
    roof_bad_zip.parent.mkdir(parents=True)
    with zipfile.ZipFile(roof_bad_zip, "w") as zf:
        zf.writestr("deck_design.xlsx", _roof_deck_xlsx_bytes(one_row_z1=True))
        zf.writestr("constraint_register.xlsx", _register_xlsx_bytes(3))
        zf.writestr("roof_deck_plan.dxf", _good_dxf_bytes())
        zf.writestr("design_basis.md", _good_md_bytes())
    roof_bad_res = verifier_roof_deck_design.verify_deliverables(roof_bad)
    assert roof_bad_res["passed"] is False
    assert "stub_deck_sheets" in roof_bad_res["blocking_errors"]
    assert "sparse_constraint_register" in roof_bad_res["blocking_errors"]

    roof_dup = tmp_path / "roof_dup"
    roof_dup_zip = roof_dup / "output" / "submission.zip"
    roof_dup_zip.parent.mkdir(parents=True)
    with zipfile.ZipFile(roof_dup_zip, "w") as zf:
        zf.writestr("deck_design.xlsx", _roof_deck_xlsx_bytes(dup_drifts=True, inf_cell=True))
        zf.writestr("constraint_register.xlsx", _register_xlsx_bytes(8))
        zf.writestr("roof_deck_plan.dxf", _good_dxf_bytes())
        zf.writestr("design_basis.md", _good_md_bytes())
    roof_dup_res = verifier_roof_deck_design.verify_deliverables(roof_dup)
    assert roof_dup_res["passed"] is False
    assert "nonfinite_or_formula_error" in roof_dup_res["blocking_errors"]
    assert "duplicate_placeholder_drifts" in roof_dup_res["blocking_errors"]

    # C. check_xlsx_bytes generalizable checks: inf/nan, <8 register rows, >=50% 1-row skeleton sheets
    bad_xlsx = tmp_path / "general_bad.xlsx"
    bad_xlsx.write_bytes(
        _make_minimal_xlsx_bytes({
            "Constraint_Register": [["ID", "Rule"]] + [[f"C{i}", f"rule {i}"] for i in range(1, 4)],
            "Summary": [["K", "V"], ["A", "inf"], ["B", "nan"]],
            "Sheet3": [["K", "V"], ["X", 1]],
            "Sheet4": [["K", "V"], ["Y", 2]],
        })
    )
    sc_out = _run_cmd(build_self_check_command([str(bad_xlsx)]))
    parsed = extract_marker_json(sc_out, SELF_CHECK_BEGIN, SELF_CHECK_END)
    assert parsed is not None
    issues = parsed["critical_issues"]
    assert any("at least 8" in iss for iss in issues)
    assert any("non-finite" in iss for iss in issues)
    assert any("placeholder stubs" in iss for iss in issues)
