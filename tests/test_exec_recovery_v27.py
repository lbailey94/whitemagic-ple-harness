"""Unit and regression tests for whitemagic-ple-harness v2.7 exec recovery and probes."""

from __future__ import annotations

import builtins
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

import serve
from harness.code_mode import CodeSandbox
from harness.deliverables import (
    MANIFEST_BEGIN,
    MANIFEST_END,
    ExpectedDeliverable,
    _wrap_python3_script,
    build_turn0_manifest_command,
    extract_marker_json,
    format_turn0_api_reminders,
)
from harness.exec_recovery import MAX_HINT_CHARS, diagnose_exec_error
from harness.planner import WorkspaceIndexer, build_remote_index_command
from tests.test_protocol import _text_turn, _tool_turn
from tests.test_vision_and_pacing import _run_ws_agent


def test_exec_recovery_clean_exit0_returns_none() -> None:
    assert diagnose_exec_error("python3 ok.py", "all good\n42\n", exit_code=0) is None
    assert diagnose_exec_error("ls -la", "file.txt\n", exit_code=0) is None


def test_exec_recovery_exit0_with_traceback_triggers_hint() -> None:
    out = "Traceback (most recent call last):\n  File 'a.py', line 1\nModuleNotFoundError: No module named 'pandas'\n"
    hint = diagnose_exec_error("python3 a.py || true", out, exit_code=0)
    assert hint is not None
    assert hint.startswith("[EXEC-RECOVERY-HINT]")
    assert "openpyxl" in hint
    assert len(hint) <= MAX_HINT_CHARS


@pytest.mark.parametrize(
    ("output", "installed", "expected_tokens"),
    [
        (
            "ModuleNotFoundError: No module named 'pandas'",
            {"openpyxl": "3.1.5", "numpy": "2.0.0"},
            ("openpyxl", "csv", "numpy"),
        ),
        (
            "ModuleNotFoundError: No module named 'pypdf'",
            {"pymupdf": "1.24.0", "openpyxl": "3.1.5"},
            ("pymupdf", "pymupdf.open"),
        ),
        (
            "ModuleNotFoundError: No module named 'pypdf'",
            {"pdfplumber": "0.11.0"},
            ("pdfplumber", "pdftotext"),
        ),
        (
            "ModuleNotFoundError: No module named 'fitz'",
            {"pymupdf": "1.24.0"},
            ("import pymupdf",),
        ),
        (
            "ModuleNotFoundError: No module named 'reportlab'",
            {"openpyxl": "3.1.5", "numpy": "2.0.0"},
            ("reportlab", "openpyxl"),
        ),
    ],
)
def test_exec_recovery_missing_packages(
    output: str,
    installed: dict[str, str],
    expected_tokens: tuple[str, ...],
) -> None:
    hint = diagnose_exec_error(
        "python3 run.py",
        output,
        exit_code=1,
        installed_packages=installed,
        missing_packages=["pandas", "pypdf", "reportlab"],
    )
    assert hint is not None
    assert hint.startswith("[EXEC-RECOVERY-HINT]")
    assert len(hint) <= MAX_HINT_CHARS
    for tok in expected_tokens:
        assert tok in hint


@pytest.mark.parametrize(
    ("command", "output", "expected_tokens"),
    [
        (
            "python3 route.py",
            "TypeError: assign_container() got an unexpected keyword argument 'product'",
            ("products=[elem]", "relating_structure"),
        ),
        (
            "python3 route.py",
            "TypeError: assign_object() got an unexpected keyword argument 'product'",
            ("products=[elem]", "relating_object"),
        ),
        (
            "python3 route.py",
            "AttributeError: module 'ifcopenshell.api.aggregate' has no attribute 'assign_representation'",
            ("geometry.assign_representation",),
        ),
        (
            "python3 route.py",
            "AttributeError: module 'ifcopenshell.api.unit' has no attribute 'add_unit'",
            ("add_si_unit", "LENGTHUNIT"),
        ),
        (
            "python3 route.py",
            "TypeError: add_si_unit() got an unexpected keyword argument 'name'",
            ("add_si_unit", "LENGTHUNIT"),
        ),
        (
            "python3 route.py",
            "TypeError: edit_object_placement() got an unexpected keyword argument 'location'",
            ("4x4", "matrix="),
        ),
        (
            "python3 -c 'import ifcopenshell.api.geometry as g; g.edit_object_placement(f, product=p, matrix=[1,0,0])'",
            "TypeError: 'float' object is not subscriptable",
            ("4x4", "matrix="),
        ),
        (
            "python3 route.py",
            "RuntimeError: Entity IfcProfileType not found in schema IFC4",
            ("enum string", "'AREA'"),
        ),
        (
            "python3 route.py",
            "RuntimeError: Entity IfcArbitraryClosedCurve not found in schema IFC4",
            ("IfcArbitraryClosedProfileDef",),
        ),
        (
            "python3 route.py",
            "RuntimeError: IfcRectangleProfileDef.Position expects IfcAxis2Placement2D",
            ("IfcAxis2Placement2D",),
        ),
        (
            "python3 route.py",
            "RuntimeError: IfcExtrudedAreaSolid.ExtrudedDirection invalid",
            ("createIfcDirection",),
        ),
        (
            "python3 route.py",
            "TypeError: IfcCartesianPoint.Coordinates invalid value",
            ("float sequence",),
        ),
        (
            "python3 route.py",
            "AttributeError: entity instance of type 'IFC4.IfcProject' has no attribute 'ContainsElements'",
            ("IsDecomposedBy",),
        ),
        (
            "python3 route.py",
            "AttributeError: 'functools.partial' object has no attribute 'get_enumerations'",
            ("functools.partial", "LENGTHUNIT"),
        ),
        (
            "python3 route.py",
            "AttributeError: 'file' object has no attribute 'enum'",
            ("add_si_unit", "LENGTHUNIT"),
        ),
        (
            "python3 route.py",
            "RuntimeError: Unable to find keyword in schema: LENGTH",
            ("LENGTHUNIT",),
        ),
        (
            "python3 route.py",
            "TypeError: assign_system() got an unexpected keyword argument 'relating_system'",
            ("system.assign_system", "products=[elem]", "system="),
        ),
        (
            "python3 route.py",
            "Traceback:\n  sys_bw.PredefinedType = 'POWER'\nRuntimeError: Unable to find keyword in schema: POWER",
            ("IfcDistributionSystem.PredefinedType", "CHILLEDWATER", "ELECTRICAL", "NOTDEFINED", "POWER"),
        ),
        (
            "python3 route.py",
            "ValueError: Invalid PredefinedType on IfcDistributionSystem",
            ("CHILLEDWATER", "ELECTRICAL", "DATA", "SIGNAL", "VENTILATION", "LIGHTING", "NOTDEFINED", "USERDEFINED"),
        ),
    ],
)
def test_exec_recovery_ifcopenshell_v08_and_ifc4(
    command: str, output: str, expected_tokens: tuple[str, ...]
) -> None:
    hint = diagnose_exec_error(command, output, exit_code=1)
    assert hint is not None
    assert hint.startswith("[EXEC-RECOVERY-HINT]")
    assert len(hint) <= MAX_HINT_CHARS
    for tok in expected_tokens:
        assert tok in hint


@pytest.mark.parametrize(
    ("output", "expected_tokens"),
    [
        (
            "AttributeError: 'Text' object has no attribute 'set_pos'",
            ("set_placement((x, y))",),
        ),
        (
            "AttributeError: 'Text' object has no attribute 'set_location'",
            ("set_placement((x, y))",),
        ),
        (
            "ezdxf.lldxf.const.DXFTypeError: Table.new(..., dxftype='LAYER') invalid",
            ("doc.layers.add",),
        ),
        (
            "AttributeError: 'LayerTable' object has no attribute 'keys'",
            ("l.dxf.name for l in doc.layers",),
        ),
        (
            "AttributeError: 'Line' object has no attribute 'dxft'",
            ("e.dxftype()",),
        ),
        (
            "AttributeError: 'LWPolyline' object has no attribute 'dxft'",
            ("e.dxftype()",),
        ),
        (
            "AttributeError: 'Worksheet' object has no attribute 'save'",
            ("wb.save(path)", "Workbook"),
        ),
    ],
)
def test_exec_recovery_ezdxf_and_openpyxl(
    output: str, expected_tokens: tuple[str, ...]
) -> None:
    hint = diagnose_exec_error("python3 draw.py", output, exit_code=1)
    assert hint is not None
    assert hint.startswith("[EXEC-RECOVERY-HINT]")
    assert len(hint) <= MAX_HINT_CHARS
    for tok in expected_tokens:
        assert tok in hint


def test_exec_recovery_syntax_error_and_file_not_found() -> None:
    inline_hint = diagnose_exec_error(
        'python3 -c "print(\\"hi)"',
        "  File '<string>', line 1\nSyntaxError: unterminated string literal",
        exit_code=1,
    )
    assert inline_hint is not None
    assert inline_hint.startswith("[EXEC-RECOVERY-HINT]")
    assert "write_file" in inline_hint
    assert len(inline_hint) <= MAX_HINT_CHARS

    file_syntax_hint = diagnose_exec_error(
        "python3 calc.py",
        '  File "calc.py", line 10\nSyntaxError: invalid syntax',
        exit_code=1,
    )
    assert file_syntax_hint is not None
    assert "py_compile" in file_syntax_hint

    fnf_hint = diagnose_exec_error(
        "python3 run.py",
        "FileNotFoundError: [Errno 2] No such file or directory: 'output/model.ifc'",
        exit_code=1,
    )
    assert fnf_hint is not None
    assert "PATH-ANCHOR" in fnf_hint or "makedirs" in fnf_hint
    assert len(fnf_hint) <= MAX_HINT_CHARS


def test_turn0_manifest_command_probes_packages_and_tools(tmp_path: Path) -> None:
    ws = tmp_path / "proj"
    (ws / "input").mkdir(parents=True)
    (ws / "input" / "notes.txt").write_text("design basis\n", encoding="utf-8")

    cmd = build_turn0_manifest_command([str(ws)])
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert "DeprecationWarning" not in proc.stderr

    parsed = extract_marker_json(proc.stdout, MANIFEST_BEGIN, MANIFEST_END)
    assert parsed is not None
    assert isinstance(parsed.get("installed_packages"), dict)
    assert isinstance(parsed.get("missing_packages"), list)
    assert isinstance(parsed.get("installed_tools"), dict)
    assert isinstance(parsed.get("missing_tools"), list)

    probed = set(parsed["installed_packages"]) | set(parsed["missing_packages"])
    for pkg in (
        "openpyxl",
        "ezdxf",
        "ifcopenshell",
        "pymupdf",
        "fitz",
        "pypdf",
        "pdfplumber",
        "pandas",
        "numpy",
        "scipy",
        "reportlab",
        "shapely",
        "trimesh",
    ):
        assert pkg in probed

    manifest_text = parsed["manifest_text"]
    assert "Python packages: installed=[" in manifest_text
    assert "missing=[" in manifest_text
    assert "do NOT import missing packages" in manifest_text
    assert "CLI tools: installed=[" in manifest_text


@pytest.mark.asyncio
async def test_agent_collects_turn0_packages_and_appends_bash_recovery_hint(
    tmp_path: Path,
) -> None:
    workdir = tmp_path / "app"
    workdir.mkdir()
    (workdir / "output").mkdir()
    instruction = f"Write {workdir}/output/result.txt."

    turns = [
        _tool_turn(
            "b_err",
            "bash",
            {"command": "python3 -c \"import pandas\""},
        ),
        _tool_turn(
            "b_ok",
            "bash",
            {"command": "python3 -c \"print('clean_ok')\""},
        ),
        _tool_turn(
            "w_out",
            "write_file",
            {"path": str(workdir / "output" / "result.txt"), "content": "done\n"},
        ),
        _text_turn("Finished."),
    ]
    fake_client, frames, agent = await _run_ws_agent(
        workdir,
        tmp_path / "state",
        turns,
        instruction=instruction,
        max_turns=10,
    )
    assert any(f.get("type") == "done" for f in frames)
    assert isinstance(agent.turn0_installed_packages, dict)
    assert isinstance(agent.turn0_missing_packages, list)
    assert "pandas" in agent.turn0_missing_packages

    turn1_user = fake_client.chat.completions.calls[0]["messages"][1]["content"]
    assert "Python packages: installed=[" in turn1_user

    tool_msgs = [
        m["content"]
        for m in fake_client.chat.completions.calls[2]["messages"]
        if m.get("role") == "tool"
    ]
    assert "[EXEC-RECOVERY-HINT]" in tool_msgs[0]
    assert "openpyxl" in tool_msgs[0]
    assert "[EXEC-RECOVERY-HINT]" not in tool_msgs[1]


def _install_fake_pymupdf(
    monkeypatch: pytest.MonkeyPatch, *, text: str = "Bearing pressure 300 kPa per ACI-318."
) -> None:
    real_import = builtins.__import__

    class _FakePage:
        def get_text(self) -> str:
            return text

    class _FakeDoc:
        def __init__(self, _path: str) -> None:
            self._pages = [_FakePage(), _FakePage()]

        def __len__(self) -> int:
            return len(self._pages)

        def __getitem__(self, idx: int) -> _FakePage:
            return self._pages[idx]

        def close(self) -> None:
            return None

    fake_pymupdf = types.SimpleNamespace(open=lambda path: _FakeDoc(path))
    monkeypatch.setitem(sys.modules, "pymupdf", fake_pymupdf)
    monkeypatch.delitem(sys.modules, "pypdf", raising=False)

    def _blocked_pypdf_import(name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0) -> Any:
        if name == "pypdf" or name.startswith("pypdf."):
            raise ImportError("No module named 'pypdf'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _blocked_pypdf_import)


def test_pymupdf_fallback_in_planner_and_code_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "spec.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n1 0 obj << /Type /Page >> endobj\n%%EOF\n")
    _install_fake_pymupdf(monkeypatch)

    indexer = WorkspaceIndexer()
    idx = indexer.index_directory(tmp_path)
    assert len(idx.entries) == 1
    entry = idx.entries[0]
    assert entry.parser_used == "pymupdf"
    assert entry.metadata["pages"] == 2
    assert "300 kPa" in entry.summary

    sandbox = CodeSandbox(workdir=tmp_path)
    info = sandbox.inspect_file(pdf_path)
    assert info["kind"] == "pdf"
    assert info["parser"] == "pymupdf"
    assert info["pages"] == 2
    assert "Bearing pressure" in info["preview"]


def test_pymupdf_fallback_in_turn0_inspect_pdf_subprocess(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "drawing.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")

    fake_pkg_dir = tmp_path / "fake_site"
    fake_pkg_dir.mkdir()
    (fake_pkg_dir / "pymupdf.py").write_text(
        "__version__ = '1.24.99'\n"
        "class _P:\n"
        "    def get_text(self):\n"
        "        return 'Structural notes'\n"
        "class _D:\n"
        "    def __len__(self): return 3\n"
        "    def __getitem__(self, i): return _P()\n"
        "    def close(self): pass\n"
        "def open(path): return _D()\n",
        encoding="utf-8",
    )
    (fake_pkg_dir / "fitz.py").write_text(
        "raise AssertionError('should prefer pymupdf over fitz')\n",
        encoding="utf-8",
    )

    cmd = build_turn0_manifest_command([str(ws)])
    env = {"PYTHONPATH": str(fake_pkg_dir), "PATH": "/usr/bin:/bin"}
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30, env=env)
    assert proc.returncode == 0, proc.stderr
    parsed = extract_marker_json(proc.stdout, MANIFEST_BEGIN, MANIFEST_END)
    assert parsed is not None
    assert parsed["installed_packages"]["pymupdf"] == "1.24.99"
    assert "pdf 3p text=True sample_chars=48" in parsed["manifest_text"]


@pytest.mark.parametrize(
    "dir_name",
    [
        "quote'single",
        'quote"double',
        "expand$HOME`id`$(echo pwned)",
        "spaces and;semicolon&amp",
    ],
)
def test_base64_quote_safety_remote_index_and_wrap_script(
    tmp_path: Path, dir_name: str
) -> None:
    ws = tmp_path / dir_name
    ws.mkdir(parents=True)
    (ws / "notes.txt").write_text("line1 $HOME 'single' \"double\"\nline2\n", encoding="utf-8")
    (ws / "table.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (ws / "mail.eml").write_bytes(b"Subject: Structural $Update 'v2.7'\n\nBody\n")
    (ws / "raw.bin").write_bytes(b"\x00\x01\x02\x03")

    idx_cmd = build_remote_index_command(str(ws), max_files=50)
    assert "base64.b64decode" in idx_cmd
    idx_proc = subprocess.run(idx_cmd, shell=True, capture_output=True, text=True, timeout=20)
    assert idx_proc.returncode == 0, idx_proc.stderr
    idx_data = json.loads(idx_proc.stdout)
    assert idx_data["total_files"] == 4
    by_path = {e["path"]: e for e in idx_data["entries"]}
    assert "Structural $Update 'v2.7'" in by_path["mail.eml"]["info"]
    assert by_path["raw.bin"]["info"] == "binary"
    assert by_path["table.csv"]["info"] == "a,b | 1,2"

    manifest_cmd = build_turn0_manifest_command([str(ws)])
    assert "base64.b64decode" in manifest_cmd
    m_proc = subprocess.run(manifest_cmd, shell=True, capture_output=True, text=True, timeout=20)
    assert m_proc.returncode == 0, m_proc.stderr
    parsed = extract_marker_json(m_proc.stdout, MANIFEST_BEGIN, MANIFEST_END)
    assert parsed is not None
    assert dir_name in parsed["manifest_text"]
    assert ".eml" in parsed["extensions"]

    tricky_payload = "print(\"a'b $USER `uname` \\n\\x00ok\")"
    wrapped = _wrap_python3_script(tricky_payload)
    w_proc = subprocess.run(wrapped, shell=True, capture_output=True, text=True, timeout=20)
    assert w_proc.returncode == 0, w_proc.stderr
    assert "a'b $USER `uname`" in w_proc.stdout


def test_complementary_exec_recovery_cannot_import_generic_runtime_and_sandbox(
    tmp_path: Path,
) -> None:
    cannot_hint = diagnose_exec_error(
        "python3 a.py",
        "ImportError: cannot import name 'FooBar' from 'ifcopenshell.api'",
        exit_code=1,
    )
    assert cannot_hint is not None
    assert "FooBar" in cannot_hint
    assert len(cannot_hint) <= MAX_HINT_CHARS

    # Already-annotated output is not double-annotated
    assert diagnose_exec_error("python3 a.py", f"err\n{cannot_hint}", exit_code=1) is None

    # Generic runtime_error triggers on exit_code != 0, never on clean exit_code == 0
    rt_hint = diagnose_exec_error("python3 a.py", "KeyError: 'missing_col'", exit_code=1)
    assert rt_hint is not None
    assert "inspect.signature" in rt_hint
    assert diagnose_exec_error("python3 a.py", "KeyError: 'missing_col'", exit_code=0) is None

    # CodeSandbox.run_python annotates stderr within inline_max_bytes
    sb = CodeSandbox(workdir=tmp_path, timeout_seconds=5.0, inline_max_bytes=900)
    res_fail = sb.run_python(
        "import nonexistent_pandas_pkg",
        installed_packages={"openpyxl": "3.1.5"},
        missing_packages=["pandas"],
    )
    assert res_fail.ok is False
    assert "[EXEC-RECOVERY-HINT]" in res_fail.stderr
    assert len(res_fail.stderr.encode("utf-8")) <= 900

    # Turn-0 API reminders respect relevance and missing packages
    ifc_ref = format_turn0_api_reminders(
        "Build output/model.ifc",
        expected_deliverables=[ExpectedDeliverable(raw_spec="output/model.ifc", candidates=("/w/output/model.ifc",))],
        installed_packages={"ifcopenshell": "0.8.4"},
        missing_packages=["ezdxf"],
        extensions=[".ifc", ".dxf"],
    )
    assert "[API-QUICKREF ifcopenshell (0.8.4)]" in ifc_ref
    assert "system.assign_system" in ifc_ref
    assert "IfcDistributionSystem.PredefinedType" in ifc_ref
    assert "[API-QUICKREF ezdxf]" not in ifc_ref


@pytest.mark.asyncio
async def test_serve_e2e_turn0_api_quickref_and_index_workspace_base64(tmp_path: Path) -> None:
    workdir = tmp_path / "mep 'proj' $1"
    (workdir / "input").mkdir(parents=True)
    (workdir / "output").mkdir(parents=True)
    (workdir / "input" / "spec.txt").write_text("Produce output/summary.xlsx.\n", encoding="utf-8")

    instruction = "Write summary into output/summary.xlsx using openpyxl."
    turns: list[Any] = [
        _tool_turn("idx_1", "index_workspace", {}),
        _tool_turn("write_ok", "write_file", {"path": "output/summary.txt", "content": "ok\n"}),
        _text_turn("Done."),
        _text_turn("Done."),
    ]
    fake_client, frames, agent = await _run_ws_agent(
        workdir,
        tmp_path / "state",
        turns,
        instruction=instruction,
        max_turns=10,
    )
    assert any(f.get("type") == "done" for f in frames)
    turn1_user = fake_client.chat.completions.calls[0]["messages"][1]["content"]
    if "openpyxl" in agent.turn0_installed_packages:
        assert "[API-QUICKREF openpyxl]" in turn1_user
    turn2_msgs = fake_client.chat.completions.calls[1]["messages"]
    idx_out = next(m["content"] for m in turn2_msgs if m.get("tool_call_id") == "idx_1")
    assert '"total_files": 1' in idx_out
