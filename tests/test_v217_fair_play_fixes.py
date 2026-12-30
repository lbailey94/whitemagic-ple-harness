# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and regression tests for PLE v2.17 Fair-Play MEP & structural fixes."""

from __future__ import annotations

import math
import re
import zipfile
from pathlib import Path

from harness.cgr_oracle import EntityAABB, check_aabbs_clashes
from harness.deliverables import _CHECK_IFC_BODY
from harness.domain_verifiers import discipline_mep_spatial, discipline_structural
from tests.test_deliverables_v22 import _make_minimal_xlsx_bytes


def test_ifc_connectivity_rotated_extrusion_segment_proximity_and_sprinkler_exclusion() -> None:
    ns = {"cfg": {"routing_expected": True}, "re": re, "math": math}
    exec(_CHECK_IFC_BODY, ns)

    # Synthetic IFC4 model with:
    # - rotated IfcPipeSegment extruded along +X via IfcAxis2Placement3D
    # - IfcCableSegment (busway) rotated along +X
    # - IfcUnitaryEquipment (terminal) 1800 mm lateral from segment midpoint (within 2500 mm)
    # - IfcFireSuppressionTerminal (sprinkler) 15000 mm away (must be excluded from reachability)
    ifc_text = "\n".join([
        "ISO-10303-21;",
        "HEADER;",
        "FILE_DESCRIPTION((''),'2;1');",
        "FILE_NAME('m.ifc','',(''),(''),'','','');",
        "FILE_SCHEMA(('IFC4'));",
        "ENDSEC;",
        "DATA;",
        "#1=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);",
        "#2=IFCDIRECTION((0.,0.,1.));",
        "#3=IFCDIRECTION((1.,0.,0.));",
        "#4=IFCCARTESIANPOINT((0.,0.));",
        "#5=IFCAXIS2PLACEMENT2D(#4,$);",
        "#6=IFCCIRCLEPROFILEDEF(.AREA.,$,#5,80.);",
        "#7=IFCEXTRUDEDAREASOLID(#6,$,#2,12000.);",
        "#8=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#7));",
        "#9=IFCPRODUCTDEFINITIONSHAPE($,$,(#8));",
        "#10=IFCCARTESIANPOINT((1000.,3000.,-400.));",
        "#11=IFCAXIS2PLACEMENT3D(#10,#3,#2);",
        "#12=IFCLOCALPLACEMENT($,#11);",
        "#13=IFCPIPESEGMENT('p1',$,'PIPE-RUN-1',$,'Pipe',#12,#9,$,.RIGIDSEGMENT.);",
        "#14=IFCRECTANGLEPROFILEDEF(.AREA.,$,#5,120.,140.);",
        "#15=IFCEXTRUDEDAREASOLID(#14,$,#2,12000.);",
        "#16=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',(#15));",
        "#17=IFCPRODUCTDEFINITIONSHAPE($,$,(#16));",
        "#18=IFCCARTESIANPOINT((1000.,3000.,2700.));",
        "#19=IFCAXIS2PLACEMENT3D(#18,#3,#2);",
        "#20=IFCLOCALPLACEMENT($,#19);",
        "#21=IFCCABLESEGMENT('b1',$,'BUSWAY-RUN-1',$,'Busway',#20,#17,$,.BUSBARSEGMENT.);",
        "#22=IFCCARTESIANPOINT((7000.,4800.,0.));",
        "#23=IFCAXIS2PLACEMENT3D(#22,#2,#3);",
        "#24=IFCLOCALPLACEMENT($,#23);",
        "#25=IFCUNITARYEQUIPMENT('u1',$,'UNIT-A1',$,'Unit',#24,$,$);",
        "#26=IFCCARTESIANPOINT((22000.,18000.,3570.));",
        "#27=IFCAXIS2PLACEMENT3D(#26,#2,#3);",
        "#28=IFCLOCALPLACEMENT($,#27);",
        "#29=IFCFIRESUPPRESSIONTERMINAL('s1',$,'HEAD-01',$,'Sprinkler',#28,$,$);",
        "ENDSEC;",
        "END-ISO-10303-21;",
    ])
    res, issues = ns["_check_ifc_text_fallback"](ifc_text, "synthetic.ifc")
    assert res["connectivity_ok"] is True
    assert res["unreached_consumers"] == []
    assert res["routed_length_mm"] == 24000.0
    assert issues == []


def test_cgr_detects_ifccablesegment_vertical_gap() -> None:
    boxes = [
        EntityAABB("BUSWAY-1", "IFCCABLESEGMENT", 0, 500, 2600, 2000, 630, 2750),
        EntityAABB("TRAY-1", "IFCCABLECARRIERSEGMENT", 0, 400, 2880, 2000, 900, 3010),
    ]
    rep = check_aabbs_clashes(boxes, tol_mm=2.0, top_k=5, mep_vertical_gap_mm=300.0)
    assert not rep.ok
    assert rep.total_vertical_gap_violations == 1
    assert rep.top_gap_violations[0].id_a == "BUSWAY-1"
    assert "130.0 mm < 300.0 mm" in rep.top_gap_violations[0].detail


def test_discipline_structural_flags_gross_uplift_and_dcr_exceedance(tmp_path: Path) -> None:
    # 1. Gross-vs-net uplift trap: summary reports gross -74.2 psf value even though 0.9*dead deduction applies
    bad_root = tmp_path / "gross_uplift"
    (bad_root / "output").mkdir(parents=True)
    xlsx_bad = _make_minimal_xlsx_bytes({
        "Summary": [
            ["zone_id", "governing_scenario", "uplift_demand_psf", "uplift_capacity_psf"],
            ["Z-A", "S09", 74.2, 99.44],
        ],
    })
    with zipfile.ZipFile(bad_root / "output" / "submission.zip", "w") as zf:
        zf.writestr("calc.xlsx", xlsx_bad)
        zf.writestr(
            "basis.md",
            "LRFD uplift (0.9*D_perm + 1.0W): gross pressure qh(GCp-GCpi) = -74.2 psf, resisted by 0.9*(w_deck + w_roofing).\n",
        )
    res_bad = discipline_structural.verify_deliverables(bad_root)
    assert res_bad["passed"] is False
    assert any("gross-vs-net uplift trap" in err.lower() for err in res_bad["blocking_errors"])

    # 2. Demand > capacity exceedance in summary table is flagged
    over_root = tmp_path / "over_dcr"
    (over_root / "output").mkdir(parents=True)
    xlsx_over = _make_minimal_xlsx_bytes({
        "Summary": [
            ["zone_id", "governing_scenario", "shear_demand_plf", "shear_capacity_plf"],
            ["Z-B", "S08", 810.0, 742.7],
        ],
    })
    with zipfile.ZipFile(over_root / "output" / "submission.zip", "w") as zf:
        zf.writestr("calc.xlsx", xlsx_over)
    res_over = discipline_structural.verify_deliverables(over_root)
    assert res_over["passed"] is False
    assert any("demand exceeds capacity" in err.lower() for err in res_over["blocking_errors"])

    # 3. Clean net uplift design passes
    ok_root = tmp_path / "net_uplift_ok"
    (ok_root / "output").mkdir(parents=True)
    xlsx_ok = _make_minimal_xlsx_bytes({
        "Summary": [
            ["zone_id", "governing_scenario", "uplift_demand_psf", "uplift_capacity_psf"],
            ["Z-A", "S09", 67.9, 99.44],
        ],
    })
    with zipfile.ZipFile(ok_root / "output" / "submission.zip", "w") as zf:
        zf.writestr("calc.xlsx", xlsx_ok)
        zf.writestr(
            "basis.md",
            "LRFD uplift (0.9*D_perm + 1.0W): gross pressure qh(GCp-GCpi) = -74.2 psf, net uplift = 67.9 psf after 0.9*(w_deck + w_roofing).\n",
        )
    res_ok = discipline_structural.verify_deliverables(ok_root)
    assert res_ok["passed"] is True


def test_discipline_mep_spatial_fatal_traps_mention_connectivity_and_all_pair_clashes() -> None:
    traps = " ".join(discipline_mep_spatial.TASK_SPEC["fatal_traps"]).lower()
    assert "all-pair clashes" in traps
    assert "connectivity" in traps
