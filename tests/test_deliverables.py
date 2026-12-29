"""P0 routed-geometry guard: routed_mm=0 and empty segments are rejected via self-check.

Also verifies the discipline-general MEP/spatial verifier runs cleanly on IFC/Python outputs.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from harness.deliverables import SELF_CHECK_BEGIN, SELF_CHECK_END, build_self_check_command, extract_marker_json
from harness.domain_verifiers import discipline_mep_spatial

_ZERO = (
    "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
    "#1=IFCPROJECT('0',$,'P',$,$,$,$,$,$);\n"
    "#2=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#3));\n"
    "#3=IFCEXTRUDEDAREASOLID(#4,$,$,0.);\n"
    "#4=IFCAXIS2PLACEMENT3D(#10,$,$);\n"
    "#10=IFCCARTESIANPOINT((0.,0.,0.));\n"
    "#11=IFCLOCALPLACEMENT($,#4);\n"
    "#5=IFCPIPESEGMENT('1',$,'Pipe1',$,$,#11,#6,$);\n"
    "#6=IFCPRODUCTDEFINITIONSHAPE($,$,(#2));\n"
    "#23=IFCFLOWTERMINAL('t1',$,'CRAH-01',$,$,#11,$,$);\n"
    "#24=IFCFLOWTERMINAL('t2',$,'CRAH-02',$,$,#11,$,$);\n"
    "ENDSEC;\nEND-ISO-10303-21;\n"
)

_FITTING = (
    "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
    "#10=IFCCARTESIANPOINT((0.,0.,0.));\n"
    "#11=IFCAXIS2PLACEMENT3D(#10,$,$);\n"
    "#12=IFCLOCALPLACEMENT($,#11);\n"
    "#13=IFCEXTRUDEDAREASOLID(#11,$,$,0.);\n"
    "#14=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#13));\n"
    "#15=IFCPRODUCTDEFINITIONSHAPE($,$,(#14));\n"
    "#16=IFCPIPESEGMENT('s',$,'EmptySeg',$,$,#12,#15,$);\n"
    "#20=IFCCARTESIANPOINT((0.,0.,4000.));\n"
    "#21=IFCAXIS2PLACEMENT3D(#20,$,$);\n"
    "#22=IFCLOCALPLACEMENT($,#21);\n"
    "#23=IFCEXTRUDEDAREASOLID(#11,$,$,4000.);\n"
    "#24=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#23));\n"
    "#25=IFCPRODUCTDEFINITIONSHAPE($,$,(#24));\n"
    "#26=IFCFLOWFITTING('f',$,'Elbow',$,$,#12,#25,$);\n"
    "#30=IFCFLOWTERMINAL('t',$,'CRAH-01',$,$,#22,$,$);\n"
    "ENDSEC;\nEND-ISO-10303-21;\n"
)

_GOOD = (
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


def _assert_no_answer_leak(message: str) -> None:
    lowered = message.lower()
    assert "coordinate" not in lowered
    assert "l_opt" not in lowered
    assert "(9000" not in message
    assert "(0.,0.,8000" not in message


def test_discipline_mep_spatial_verifies_python_and_ifc(tmp_path: Path) -> None:
    out = tmp_path / "mep_project" / "output"
    out.mkdir(parents=True)
    (out / "solution.py").write_text("def route():\n    return {'segments': 1}\n", encoding="utf-8")
    alone = discipline_mep_spatial.verify_deliverables(tmp_path)
    assert alone["passed"] is True

    (out / "broken.py").write_text("def route(:\n    pass\n", encoding="utf-8")
    bad_py = discipline_mep_spatial.verify_deliverables(tmp_path)
    assert bad_py["passed"] is False
    assert any("syntax error" in err.lower() for err in bad_py["blocking_errors"])
    (out / "broken.py").unlink()

    (out / "mep.ifc").write_text(_GOOD, encoding="utf-8")
    accepted = discipline_mep_spatial.verify_deliverables(tmp_path)
    assert accepted["passed"] is True
    assert accepted["blocking_errors"] == []


def _self_check(path: Path) -> dict:
    proc = subprocess.run(
        build_self_check_command([str(path)], instruction="Route MEP pipes to CRAH terminals."),
        shell=True,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = extract_marker_json(proc.stdout, SELF_CHECK_BEGIN, SELF_CHECK_END)
    assert parsed is not None
    return parsed


def test_self_check_rejects_zero_length_and_accepts_routed_fixtures(tmp_path: Path) -> None:
    bad = tmp_path / "empty_segment.ifc"
    bad.write_text(_ZERO, encoding="utf-8")
    rejected = _self_check(bad)
    meta = rejected["files"][str(bad)]
    assert meta["routed_length_mm"] == 0.0
    assert meta["connectivity_ok"] is False
    assert meta["unreached_consumers"] == ["CRAH-01", "CRAH-02"]
    joined = "\n".join(rejected["critical_issues"])
    assert "routed_length_mm" in joined
    assert "empty-segment" in joined
    assert "CRAH-01" in joined and "CRAH-02" in joined
    _assert_no_answer_leak(joined)

    fit = tmp_path / "fitting.ifc"
    fit.write_text(_FITTING, encoding="utf-8")
    fitting = _self_check(fit)
    assert fitting["critical_issues"] == []
    assert fitting["files"][str(fit)]["routed_length_mm"] == pytest.approx(4000.0)
    assert fitting["files"][str(fit)]["connectivity_ok"] is True
    assert fitting["files"][str(fit)]["unreached_consumers"] == []

    good = tmp_path / "routed.ifc"
    good.write_text(_GOOD, encoding="utf-8")
    accepted = _self_check(good)
    assert accepted["critical_issues"] == []
    assert accepted["files"][str(good)]["routed_length_mm"] == pytest.approx(9000.0)
    assert accepted["files"][str(good)]["unreached_consumers"] == []
