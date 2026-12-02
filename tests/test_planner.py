"""Unit tests for multi-file WorkspaceIndexer (60+ messy files), DAG planner, and runner integration."""

from __future__ import annotations

import json
import zipfile
from email.message import EmailMessage
from pathlib import Path

import pytest

from harness.config import HarnessConfig
from harness.context_waterfall import CrystalWaterfall
from harness.planner import DAGNode, EngineeringPlanner, ExecutionDAG, WorkspaceIndexer
from harness.runner import HarnessRunner, MockModelAdapter


def _build_messy_engineering_workspace(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    # Create 65 heterogeneous files across nested folders
    (root / "specs").mkdir(exist_ok=True)
    (root / "cad").mkdir(exist_ok=True)
    (root / "correspondence").mkdir(exist_ok=True)
    (root / "data").mkdir(exist_ok=True)

    # 1. EML with attachment metadata and engineering units
    msg = EmailMessage()
    msg["Subject"] = "RE: Slab Loading Update per ASCE-7"
    msg["From"] = "eor@engineering.example"
    msg["To"] = "team@engineering.example"
    msg.set_content("Updated live load is 4.8 kPa and beam span is 9.0 m.")
    msg.add_attachment(b"dummy", maintype="application", subtype="octet-stream", filename="addendum.pdf")
    (root / "correspondence" / "load_update.eml").write_bytes(msg.as_bytes())

    # 2. Minimal synthetic PDF (works even without pypdf installed)
    (root / "specs" / "basis.pdf").write_bytes(
        b"%PDF-1.4\n1 0 obj << /Title (Foundation Basis) >> endobj\n"
        b"2 0 obj << /Type /Page >> endobj\n"
        b"Bearing pressure 250 kPa per ACI-318.\n%%EOF\n"
    )

    # 3. Minimal synthetic XLSX zip archive (works even without openpyxl installed)
    with zipfile.ZipFile(root / "data" / "schedule.xlsx", "w") as zf:
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0"?><workbook><sheets><sheet name="Loads"/><sheet name="Costs"/></sheets></workbook>',
        )

    # 4. DXF, JSON, YAML, CSV, TXT files (total >= 65 files)
    (root / "cad" / "plan.dxf").write_text("0\nSECTION\n2\nENTITIES\n0\nLINE\n0\nLWPOLYLINE\n0\nENDSEC\n", encoding="utf-8")
    (root / "specs" / "params.json").write_text('{"f_c": 35.0, "unit": "MPa"}\n', encoding="utf-8")
    (root / "specs" / "codes.yaml").write_text("structural: AISC-360\nwind: ASCE-7\n", encoding="utf-8")
    (root / "data" / "loads.csv").write_text("member,load_kn,span_m\nB1,120.5,6.0\nB2,140.0,7.5\n", encoding="utf-8")

    for i in range(58):
        (root / "data" / f"sensor_log_{i:02d}.txt").write_text(
            f"Record {i}: stress 185.0 MPa under ASCE-7 combination.\n",
            encoding="utf-8",
        )


def test_workspace_indexer_handles_65_messy_files_with_graceful_fallbacks(tmp_path: Path) -> None:
    ws = tmp_path / "messy_project"
    _build_messy_engineering_workspace(ws)

    indexer = WorkspaceIndexer()
    idx = indexer.index_directory(ws, max_files=200)

    assert idx.total_files == 65
    assert idx.by_ext[".eml"] == 1
    assert idx.by_ext[".pdf"] == 1
    assert idx.by_ext[".xlsx"] == 1
    assert idx.by_ext[".dxf"] == 1
    assert idx.by_ext[".yaml"] == 1
    assert idx.by_ext[".txt"] == 58

    by_path = {e.rel_path: e for e in idx.entries}
    assert "Slab Loading Update" in by_path["correspondence/load_update.eml"].summary
    assert "addendum.pdf" in by_path["correspondence/load_update.eml"].metadata["attachments"]
    assert "Loads" in str(by_path["data/schedule.xlsx"].metadata["sheets"])
    assert by_path["cad/plan.dxf"].metadata["entity_counts"]["LINE"] == 1

    manifest = idx.compact_manifest(max_chars=4000)
    assert len(manifest) <= 4000
    assert "65 file(s)" in manifest

    # Wire into CrystalWaterfall v3 with immutable pin preservation
    wf = CrystalWaterfall(max_tokens=400, fold_trigger_ratio=0.5)
    wf.pin("f_c", 35.0, unit="MPa", source_clause="ACI-318")
    spans = idx.to_waterfall_spans(wf, turn=0, chunk_size=20)
    assert len(spans) == 4
    wf.compact(current_turn=1)
    assert wf.get_pin("f_c") is not None
    assert wf.get_pin("f_c").value == 35.0


def test_dag_planner_ordering_and_cycle_detection() -> None:
    planner = EngineeringPlanner()
    dag = planner.build_plan({"task_id": "t1"})
    order = [n.node_id for n in dag.topological_order()]
    assert order[0] == "index_workspace"
    assert order.index("checkpoint_g1") < order.index("optimize_objective")
    assert order[-1] == "final_audit"

    bad_dag = ExecutionDAG()
    bad_dag.add_node(DAGNode("a", "p", "d", depends_on=("b",)))
    bad_dag.add_node(DAGNode("b", "p", "d", depends_on=("a",)))
    with pytest.raises(ValueError, match="cycle"):
        bad_dag.topological_order()


def test_runner_integrates_g1_early_write_and_optimizer_rollback(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    task_spec = {
        "task_id": "runner_opt_01",
        "discipline": "Structural",
        "prompt": "Design compliant beam.",
        "pins": [{"key": "f_y", "value": 345.0, "unit": "MPa", "source_clause": "AISC-360"}],
        "expected_outputs": {"M_u": {"unit": "kN*m", "expected_value": 100.0, "rel_tol": 0.05}},
        "constraints": [
            {"constraint_id": "max_util", "metric_key": "utilization_ratio", "op": "<=", "limit": 1.0, "unit": "ratio", "hard": True},
        ],
        "objective": {"objective_key": "utilization_ratio", "bound": 1.0, "direction": "maximize", "o_naive": 0.5},
        "required_files": ["deliverable.json"],
        "optimization_candidates": [
            {
                "summary": "Better utilization G=1",
                "quantities": {
                    "M_u": {"value": 100.0, "unit": "kN*m"},
                    "utilization_ratio": {"value": 0.92, "unit": "ratio"},
                },
                "claims": [{"id": "C1", "clause": "AISC-360", "metric_key": "M_u", "value": 100.0, "unit": "kN*m"}],
            },
            {
                "summary": "Violates hard constraint G=0",
                "quantities": {
                    "M_u": {"value": 100.0, "unit": "kN*m"},
                    "utilization_ratio": {"value": 1.25, "unit": "ratio"},
                },
                "claims": [{"id": "C1", "clause": "AISC-360", "metric_key": "M_u", "value": 100.0, "unit": "kN*m"}],
            },
        ],
    }

    cfg = HarnessConfig.default_mock_config()
    runner = HarnessRunner(config=cfg, adapter=MockModelAdapter(simulate_repair_on_iter0=False), output_dir=tmp_path / "out")
    res = runner.run_task(task_spec, workspace_dir=ws, resume=False)
    assert res.passed is True
    assert res.deliverable["summary"] == "Better utilization G=1"
    assert (tmp_path / "out" / "g1_checkpoints" / "runner_opt_01" / "g1_checkpoint.json").is_file()
