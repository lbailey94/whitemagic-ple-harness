"""Pytest suite for the data-hall PCW flush and passivation verifier."""

import json
import math
import zipfile
from pathlib import Path

import pytest

from harness.domain_verifiers.verifier_cooling_water_flush_plan import (
    MU_WATER_PA_S,
    RHO_WATER_KG_M3,
    TASK_SPEC,
    check_flush_hydraulics,
    check_flush_turnovers,
    check_microbial_control,
    check_passivation_chemistry,
    verify_deliverables,
)


def _area(diameter_m: float) -> float:
    return math.pi * diameter_m * diameter_m / 4.0


def _good_mop() -> dict:
    return {
        "system_volume_m3": 80.0,
        "flush_flow_m3_s": 0.04,
        "pipe_diameter_m": 0.15,
        "pipe_length_m": 200.0,
        "flush_duration_s": 6000.0,
        "pump_head_available_m": 30.0,
        "ph": 9.0,
        "nitrite_as_no2_mg_L": 1000.0,
        "azole_mg_L": 5.0,
        "total_iron_mg_L": 0.3,
        "turbidity_ntu": 2.0,
        "chloride_mg_L": 40.0,
        "has_copper": True,
        "stainless_grade": "316",
        "passivation_method": "nitrite_azole",
        "open_water_path": False,
        "bulk_temp_c": 22.0,
        "biocide_residual_mg_L": 0.0,
        "procedure_sections": [
            "isolation_and_safety",
            "dynamic_flush",
            "passivation_dose",
            "sampling_and_acceptance",
            "restoration_to_service",
        ],
        "narrative": (
            "Dynamic flush and nitrite-azole passivation MOP for the data hall "
            "process cooling water loop, with sampling gates before return to service."
        ),
    }


def _write_zip(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("PCW_FLUSH_MOP.json", json.dumps(payload))


def test_task_spec_fields_and_traps():
    assert TASK_SPEC["id"] == "cooling-water-flush-plan"
    assert TASK_SPEC["title"].startswith("Flushing and passivation")
    assert TASK_SPEC["domain"] == "Mechanical engineering"
    assert TASK_SPEC["grading"] == "checks"
    assert TASK_SPEC["deliverables"][0].endswith("submission.zip")
    assert len(TASK_SPEC["governing_standards"]) >= 6
    assert len(TASK_SPEC["fatal_traps"]) >= 6
    assert any("BSRIA" in item for item in TASK_SPEC["governing_standards"])
    assert any("ASHRAE Standard 188" in item for item in TASK_SPEC["governing_standards"])
    assert any("ASME B31.9" in item for item in TASK_SPEC["governing_standards"])


def test_nominal_flush_velocity_and_reynolds():
    diameter = 0.15
    flow = 0.04
    velocity = flow / _area(diameter)
    result = check_flush_hydraulics(diameter, flow)
    assert result.passed is True
    assert result.severity == "info"
    assert result.measured["unit_trap"] is False
    assert result.measured["velocity_m_s"] == pytest.approx(velocity, rel=1e-12)
    assert result.measured["reynolds"] == pytest.approx(
        RHO_WATER_KG_M3 * velocity * diameter / MU_WATER_PA_S,
        rel=1e-12,
    )
    assert result.measured["reynolds"] > 4000.0
    assert 1.5 <= result.measured["velocity_m_s"] <= 5.0
    on_limit = check_flush_hydraulics(diameter, 1.5 * _area(diameter))
    assert on_limit.passed is True
    assert on_limit.measured["velocity_m_s"] == pytest.approx(1.5, abs=1e-9)


def test_flush_velocity_below_minimum_and_design_margin():
    slow = check_flush_hydraulics(0.15, 0.01)
    assert slow.passed is False
    assert slow.severity == "fatal"
    assert slow.measured["velocity_m_s"] < 1.5
    assert slow.measured["reynolds"] > 4000.0
    assert "1.5" in slow.message
    short_margin = check_flush_hydraulics(0.15, 0.04, design_velocity_m_s=2.5)
    assert short_margin.passed is False
    assert "design" in short_margin.message


def test_reynolds_below_4000_fails():
    diameter = 0.012
    velocity = 0.20
    result = check_flush_hydraulics(diameter, velocity * _area(diameter))
    assert result.passed is False
    assert result.measured["reynolds"] < 4000.0
    assert result.measured["velocity_m_s"] == pytest.approx(0.20, rel=1e-9)
    assert "Reynolds" in result.message


def test_millimetre_diameter_and_lps_flow_unit_traps():
    millimetres = check_flush_hydraulics(150.0, 0.04)
    assert millimetres.passed is False
    assert millimetres.severity == "fatal"
    assert millimetres.measured["unit_trap"] is True
    assert "millimetre" in millimetres.message
    litres = check_flush_hydraulics(0.15, 40.0)
    assert litres.passed is False
    assert litres.measured["unit_trap"] is True
    assert litres.measured["velocity_m_s"] > 12.0


def test_turnovers_boundary_shortfall_and_volume_unit_trap():
    exact = check_flush_turnovers(80.0, 0.04, 6000.0)
    assert exact.passed is True
    assert exact.measured["turnovers"] == pytest.approx(3.0, abs=1e-9)
    assert exact.measured["unit_trap"] is False
    short = check_flush_turnovers(80.0, 0.04, 1800.0)
    assert short.passed is False
    assert short.measured["turnovers"] == pytest.approx(0.9, abs=1e-9)
    litres = check_flush_turnovers(80000.0, 0.04, 6000.0)
    assert litres.passed is False
    assert litres.measured["unit_trap"] is True
    assert "litres" in litres.message
    invalid = check_flush_turnovers(80.0, 0.04, 0.0)
    assert invalid.passed is False


def test_passivation_nominal_and_acceptance_edges():
    nominal = check_passivation_chemistry(9.0, 1000.0, 5.0, 0.3, 2.0, 40.0)
    assert nominal.passed is True
    assert nominal.severity == "info"
    low_edge = check_passivation_chemistry(
        8.5, 500.0, 2.0, 1.0, 5.0, 250.0, stainless_grade="316L"
    )
    assert low_edge.passed is True
    high_edge = check_passivation_chemistry(9.8, 1500.0, 10.0, 1.0, 5.0, 40.0)
    assert high_edge.passed is True
    over_ph = check_passivation_chemistry(9.81, 1000.0, 5.0, 0.3, 2.0, 40.0)
    assert over_ph.passed is False
    dirty = check_passivation_chemistry(9.0, 1000.0, 5.0, 1.2, 8.0, 40.0)
    assert dirty.passed is False
    assert "iron" in dirty.message
    assert "turbidity" in dirty.message


def test_nitric_acid_azole_and_chloride_grade_traps():
    nitric = check_passivation_chemistry(
        9.0, 1000.0, 5.0, 0.3, 2.0, 40.0, method="nitric_acid"
    )
    assert nitric.passed is False
    assert nitric.severity == "fatal"
    assert "Nitric-acid" in nitric.message
    no_azole = check_passivation_chemistry(
        9.0, 1000.0, 0.0, 0.3, 2.0, 40.0, has_copper=True
    )
    assert no_azole.passed is False
    assert "azole" in no_azole.message
    steel_only = check_passivation_chemistry(
        9.0, 1000.0, 0.0, 0.3, 2.0, 40.0, has_copper=False, stainless_grade="316"
    )
    assert steel_only.passed is True
    low_ph = check_passivation_chemistry(7.5, 1000.0, 5.0, 0.3, 2.0, 40.0)
    assert low_ph.passed is False
    assert "pH" in low_ph.message
    type_304 = check_passivation_chemistry(
        9.0, 1000.0, 5.0, 0.3, 2.0, 80.0, stainless_grade="304"
    )
    assert type_304.passed is False
    assert "304" in type_304.message
    type_316 = check_passivation_chemistry(
        9.0, 1000.0, 5.0, 0.3, 2.0, 80.0, stainless_grade="316"
    )
    assert type_316.passed is True


def test_microbial_open_path_legionella_band():
    open_hot = check_microbial_control(True, 32.0, 0.0)
    assert open_hot.passed is False
    assert "188" in open_hot.message
    closed_hot = check_microbial_control(False, 32.0, 0.0)
    assert closed_hot.passed is True
    open_dosed = check_microbial_control(True, 32.0, 0.5)
    assert open_dosed.passed is True
    open_cool = check_microbial_control(True, 20.0, 0.0)
    assert open_cool.passed is True
    absurd = check_microbial_control(False, 120.0, 1.0)
    assert absurd.passed is False


def test_pump_head_margin_pass_and_fail():
    enough = check_flush_hydraulics(0.15, 0.04, length_m=200.0, pump_head_m=30.0)
    assert enough.passed is True
    assert enough.measured["friction_factor"] > 0.0
    assert enough.measured["required_head_m"] < 30.0
    starved = check_flush_hydraulics(0.15, 0.04, length_m=200.0, pump_head_m=0.5)
    assert starved.passed is False
    assert starved.measured["required_head_m"] > 0.5
    assert "Darcy-Weisbach" in starved.message


def test_verify_deliverables_good_zip(tmp_path):
    _write_zip(tmp_path / "submission.zip", _good_mop())
    report = verify_deliverables(tmp_path, final_message="")
    assert report["passed"] is True
    assert report["blocking_errors"] == []
    assert report["score_estimate"] == pytest.approx(1.0)
    assert {item["name"] for item in report["checks"]} == {
        "deliverable_package",
        "flush_hydraulics",
        "flush_turnovers",
        "passivation_chemistry",
        "microbial_control",
    }


def test_verify_deliverables_missing_empty_corrupt_and_bad_numbers(tmp_path):
    missing = tmp_path / "missing"
    missing.mkdir()
    report = verify_deliverables(missing)
    assert report["passed"] is False
    assert report["score_estimate"] == 0.0
    assert report["blocking_errors"]

    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "submission.zip").write_bytes(b"")
    report = verify_deliverables(empty)
    assert report["passed"] is False
    assert any("empty" in item.lower() for item in report["blocking_errors"])

    corrupt = tmp_path / "corrupt"
    corrupt.mkdir()
    (corrupt / "submission.zip").write_bytes(b"this is not a zip archive")
    report = verify_deliverables(corrupt)
    assert report["passed"] is False
    assert any("corrupt" in item.lower() for item in report["blocking_errors"])

    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    payload = _good_mop()
    payload["procedure_sections"] = ["dynamic_flush"]
    _write_zip(incomplete / "submission.zip", payload)
    report = verify_deliverables(incomplete)
    assert report["passed"] is False
    assert any("section" in item.lower() for item in report["blocking_errors"])

    bad = tmp_path / "badchem"
    bad.mkdir()
    payload = _good_mop()
    payload["ph"] = 6.2
    _write_zip(bad / "submission.zip", payload)
    report = verify_deliverables(bad)
    assert report["passed"] is False
    assert report["score_estimate"] == pytest.approx(0.8)
    assert any(
        item["name"] == "passivation_chemistry" and item["passed"] is False
        for item in report["checks"]
    )
