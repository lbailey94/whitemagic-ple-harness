# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Fair-Play compliance tests (Kaggle PLE #080 rules.md:57).

Verifies zero dev-task hardcoding in runtime code (`serve.py` and `harness/**/*.py`),
task-ID invariance in `match_domain_verifiers`, and clean execution of all 6
discipline-general verifiers on synthetic hidden-task artifacts.
"""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import pytest

from harness.domain_verifiers import (
    discipline_electrical,
    discipline_fire_cfd,
    discipline_geotech_civil,
    discipline_mep_spatial,
    discipline_rubric_memo,
    discipline_structural,
    list_domain_verifiers,
    match_domain_verifiers,
)
from tests.test_deliverables_v22 import _make_minimal_xlsx_bytes

_REPO_ROOT = Path(__file__).resolve().parent.parent

_DEV_TASK_IDS = (
    "backfeed-energization-reply",
    "cooling-water-flush-plan",
    "data-center-site-model",
    "data-hall-device-takeoff",
    "data-hall-mep-routing",
    "data-hall-mep-routing-offset",
    "division-26-specifications",
    "emergency-spillway-check",
    "engineers-estimate-check",
    "eor-review-corrections",
    "fill-compaction-acceptance",
    "fire-solve-convergence",
    "fire-test-validation-memo",
    "footing-settlement-verification",
    "foundation-strategy",
    "frame-extension-method",
    "heat-rejection-life-cycle-cost",
    "landscape-sheet-revision",
    "les-mesh-resolution",
    "lv-cable-sizing",
    "mv-conveyance-study",
    "permission-to-operate-memo",
    "pre-application-capacity-response",
    "roof-deck-design",
    "seismic-diaphragm-shear",
    "shoring-design-verification",
    "solar-supplemental-review",
    "solar-witness-test-package",
    "wind-diaphragm-shear",
)

_DEV_PATH_PREFIXES = (
    "__blind",
    "dc_model__hall_seed",
    "frontier__DCBim",
    "final_batch4__",
    "field_eng__",
)


def test_zero_dev_task_ids_or_blind_paths_in_runtime_code() -> None:
    targets = [_REPO_ROOT / "serve.py"] + sorted((_REPO_ROOT / "harness").rglob("*.py"))
    assert targets, "expected runtime source files"

    offenders: list[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8", errors="replace")
        rel = path.relative_to(_REPO_ROOT).as_posix()
        for tid in _DEV_TASK_IDS:
            if tid in text or tid.replace("-", "_") in text:
                offenders.append(f"{rel}: dev task id '{tid}'")
        for prefix in _DEV_PATH_PREFIXES:
            if prefix in text:
                offenders.append(f"{rel}: dev path prefix '{prefix}'")
    assert offenders == [], "Fair-play violation(s):\n" + "\n".join(offenders)


def test_only_discipline_general_verifiers_registered() -> None:
    entries = list_domain_verifiers()
    assert len(entries) == 6
    ids = {e.task_id for e in entries}
    assert ids == {"structural", "mep-spatial", "electrical", "geotech-civil", "fire-cfd", "rubric-memo"}
    assert ids.isdisjoint(_DEV_TASK_IDS)


@pytest.mark.parametrize(
    "instruction,paths",
    [
        ("Compute diaphragm shear per ASCE 7-22 and AISI S100.", ["output/calcs.xlsx"]),
        ("Route chilled water piping in BIM IFC model per ASHRAE 90.1.", ["output/model.ifc"]),
        ("Size 3-phase feeder cable per NEC / NFPA 70 voltage drop limits.", ["output/schedule.csv"]),
        ("Evaluate footing bearing pressure and settlement per IBC Chapter 18 and ASTM.", ["output/pads.json"]),
        ("Validate FDS smoke mesh convergence per NFPA 92 and SFPE.", ["output/memo.md"]),
        ("Prepare engineering review memorandum with cost basis and citations.", ["output/final_message.md"]),
    ],
)
def test_match_domain_verifiers_is_task_id_invariant(instruction: str, paths: list[str]) -> None:
    a = match_domain_verifiers(instruction=instruction, deliverable_paths=paths, task_id="roof-deck-design", max_matches=3)
    b = match_domain_verifiers(instruction=instruction, deliverable_paths=paths, task_id="hidden-test-999", max_matches=3)
    assert [e.task_id for e in a] == [e.task_id for e in b]
    assert len(a) >= 1


def test_synthetic_hidden_task_structural(tmp_path: Path) -> None:
    xlsx = _make_minimal_xlsx_bytes({
        "Checks": [["Member", "DCR", "Status"], ["B1", 0.78, "OK"], ["B2", 0.91, "OK"]],
    })
    (tmp_path / "calc.xlsx").write_bytes(xlsx)
    (tmp_path / "basis.md").write_text("LRFD design per ASCE 7-22. Max DCR = 0.91.\n", encoding="utf-8")
    ok = discipline_structural.verify_deliverables(tmp_path)
    assert ok["passed"] is True

    (tmp_path / "bad.json").write_text(json.dumps([{"id": "B3", "dcr": -0.5}]), encoding="utf-8")
    bad = discipline_structural.verify_deliverables(tmp_path)
    assert bad["passed"] is False
    assert any("DCR" in e for e in bad["blocking_errors"])


def test_synthetic_hidden_task_mep_spatial(tmp_path: Path) -> None:
    (tmp_path / "route.py").write_text("def run():\n    return 42\n", encoding="utf-8")
    ok = discipline_mep_spatial.verify_deliverables(tmp_path)
    assert ok["passed"] is True

    (tmp_path / "broken_route.py").write_text("def run(:\n", encoding="utf-8")
    bad = discipline_mep_spatial.verify_deliverables(tmp_path)
    assert bad["passed"] is False
    assert any("syntax error" in e.lower() for e in bad["blocking_errors"])


def test_synthetic_hidden_task_electrical_vd_trap(tmp_path: Path) -> None:
    # 3-phase Cu: K=12.9, I=100 A, L=200 ft, CMIL=103800, V=480 V
    # Correct 3-phase %VD = sqrt(3)*K*I*L/CMIL/V*100; trap uses factor 2.0
    k, cur, length, cmil, volts = 12.9, 100.0, 200.0, 103800.0, 480.0
    good_vd = (math.sqrt(3.0) * k * cur * length / cmil) / volts * 100.0
    trap_vd = (2.0 * k * cur * length / cmil) / volts * 100.0

    z_bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(z_bad, "w") as zf:
        zf.writestr(
            "feeders.json",
            json.dumps({
                "circuits": [{
                    "circuit_id": "F-1",
                    "phases": 3,
                    "current_a": cur,
                    "length_ft": length,
                    "circular_mils": cmil,
                    "voltage_v": volts,
                    "ampacity_a": 150.0,
                    "conductor": "Cu",
                    "vd_pct": trap_vd,
                }]
            }),
        )
    res_bad = discipline_electrical.verify_deliverables(z_bad)
    assert res_bad["passed"] is False
    assert any("3-phase voltage drop factor trap" in e for e in res_bad["blocking_errors"])

    z_ok = tmp_path / "ok.zip"
    with zipfile.ZipFile(z_ok, "w") as zf:
        zf.writestr(
            "feeders.json",
            json.dumps({
                "circuits": [{
                    "circuit_id": "F-1",
                    "phases": 3,
                    "current_a": cur,
                    "length_ft": length,
                    "circular_mils": cmil,
                    "voltage_v": volts,
                    "ampacity_a": 150.0,
                    "conductor": "Cu",
                    "vd_pct": good_vd,
                }]
            }),
        )
    res_ok = discipline_electrical.verify_deliverables(z_ok)
    assert res_ok["passed"] is True


def test_synthetic_hidden_task_geotech_civil(tmp_path: Path) -> None:
    (tmp_path / "pads.json").write_text(
        json.dumps([{"id": "P-1", "q_allow_ksf": 4.0, "bearing_fs": 3.2, "compaction_pct": 95.0}]),
        encoding="utf-8",
    )
    assert discipline_geotech_civil.verify_deliverables(tmp_path)["passed"] is True

    (tmp_path / "pads.json").write_text(
        json.dumps([{"id": "P-1", "q_allow_ksf": 4000.0, "bearing_fs": 2.1}]),
        encoding="utf-8",
    )
    bad = discipline_geotech_civil.verify_deliverables(tmp_path)
    assert bad["passed"] is False
    assert any("scale trap" in e.lower() for e in bad["blocking_errors"])
    assert any("FS below 3.0" in e for e in bad["blocking_errors"])


def test_synthetic_hidden_task_fire_cfd_and_rubric_memo(tmp_path: Path) -> None:
    memo = (
        "# Validation Memo\n\n"
        "Basis: Analysis follows NFPA 92 and SFPE guidance. "
        "Mesh size is 0.15 m and peak temperature is 240 deg C. "
        "Conclusion: residuals converged below 1e-4 and results pass.\n"
    )
    (tmp_path / "memo.md").write_text(memo, encoding="utf-8")
    assert discipline_fire_cfd.verify_deliverables(tmp_path)["passed"] is True
    assert discipline_rubric_memo.verify_deliverables(tmp_path)["passed"] is True

    # Placeholder triggers blocking error
    (tmp_path / "memo.md").write_text(memo + "\nTODO: verify ceiling height.\n", encoding="utf-8")
    assert discipline_rubric_memo.verify_deliverables(tmp_path)["passed"] is False
