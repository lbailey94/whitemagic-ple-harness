"""Pytest suite for verifier_seismic_diaphragm_shear.

Every assertion is deterministic and uses the same closed-form arithmetic
as the verifier. US customary units: kip, plf, ft, and seconds.
"""

import json
import zipfile
from pathlib import Path

from harness.domain_verifiers.verifier_seismic_diaphragm_shear import (
    TASK_SPEC,
    check_accidental_eccentricity,
    check_chord_force,
    check_collector_force,
    check_diaphragm_design_force,
    check_diaphragm_unit_shear,
    check_rigid_diaphragm_shear_distribution,
    check_shear_wall_overturning_couple,
    check_vertical_force_distribution,
    distribution_exponent_k,
    verify_deliverables,
)


def _good_payload():
    return {
        "Fpx_kip": 60.0,
        "unit_shear_plf": 600.0,
        "chord_force_kip": 8.0,
        "wall_shears_kip": [25.0, 75.0],
    }


def _write_zip(path: Path, payload, member="diaphragm_calc.json"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        if payload is not None:
            archive.writestr(member, json.dumps(payload))


def test_task_spec_metadata():
    assert TASK_SPEC["id"] == "seismic-diaphragm-shear"
    assert TASK_SPEC["title"] == "Seismic diaphragm shears and shear-wall loads"
    assert TASK_SPEC["grading"] == "checks"
    assert TASK_SPEC["domain"] == "Structural engineering"
    assert len(TASK_SPEC["governing_standards"]) >= 5
    assert len(TASK_SPEC["fatal_traps"]) >= 6
    assert TASK_SPEC["deliverables"][0].endswith("submission.zip")
    assert any("ASCE/SEI 7-22" in item for item in TASK_SPEC["governing_standards"])
    assert any("12.10" in item for item in TASK_SPEC["fatal_traps"])


def test_distribution_exponent_boundaries():
    assert distribution_exponent_k(0.0) == 1.0
    assert distribution_exponent_k(0.5) == 1.0
    assert distribution_exponent_k(1.5) == 1.5
    assert distribution_exponent_k(2.5) == 2.0
    assert distribution_exponent_k(4.0) == 2.0


def test_fpx_nominal_interior():
    result = check_diaphragm_design_force(150.0, 500.0, 200.0, 1.0, 1.0, 60.0)
    assert result.passed is True
    assert result.severity == "info"
    assert result.expected == 60.0
    assert result.measured == 60.0


def test_fpx_lower_bound_and_unbounded_trap():
    design_min = 0.2 * 1.0 * 1.0 * 200.0
    clamped = check_diaphragm_design_force(50.0, 500.0, 200.0, 1.0, 1.0, design_min)
    assert clamped.passed is True
    assert clamped.expected == design_min
    trap = check_diaphragm_design_force(50.0, 500.0, 200.0, 1.0, 1.0, 20.0)
    assert trap.passed is False
    assert trap.severity == "fatal"
    assert trap.expected == design_min
    assert "clamping" in trap.message


def test_fpx_upper_bound_and_zero_weight():
    design_max = 0.4 * 1.0 * 1.0 * 200.0
    capped = check_diaphragm_design_force(400.0, 500.0, 200.0, 1.0, 1.0, design_max)
    assert capped.passed is True
    assert capped.expected == design_max
    trap = check_diaphragm_design_force(400.0, 500.0, 200.0, 1.0, 1.0, 160.0)
    assert trap.passed is False
    assert trap.severity == "fatal"
    assert trap.expected == design_max
    bad = check_diaphragm_design_force(100.0, 0.0, 200.0, 1.0, 1.0, 40.0)
    assert bad.passed is False
    assert bad.severity == "fatal"
    assert bad.expected is None


def test_unit_shear_capacity_and_unit_mismatch():
    ok = check_diaphragm_unit_shear(24.0, 40.0, 800.0, 600.0)
    assert ok.passed is True
    assert ok.expected == 600.0
    over = check_diaphragm_unit_shear(24.0, 40.0, 500.0, 600.0)
    assert over.passed is False
    assert over.severity == "major"
    assert "exceeds" in over.message
    mismatch = check_diaphragm_unit_shear(24.0, 40.0, 800.0, 0.6)
    assert mismatch.passed is False
    assert mismatch.severity == "fatal"
    assert "kip/ft" in mismatch.message
    assert mismatch.expected == 600.0
    zero_depth = check_diaphragm_unit_shear(24.0, 0.0, 800.0, 600.0)
    assert zero_depth.passed is False
    assert zero_depth.severity == "fatal"


def test_chord_force_and_formula_traps():
    ok = check_chord_force(400.0, 80.0, 40.0, 8.0)
    assert ok.passed is True
    assert ok.expected == 8.0
    fixed = (400.0 * 80.0 ** 2 / 12.0 / 40.0) / 1000.0
    fixed_result = check_chord_force(400.0, 80.0, 40.0, fixed)
    assert fixed_result.passed is False
    assert fixed_result.severity == "fatal"
    assert "w*L^2/(8*d)" in fixed_result.message
    over_span = (400.0 * 80.0 ** 2 / 8.0 / 80.0) / 1000.0
    span_result = check_chord_force(400.0, 80.0, 40.0, over_span)
    assert over_span == 4.0
    assert span_result.passed is False
    assert span_result.severity == "fatal"
    assert span_result.expected == 8.0


def test_collector_positions_and_full_edge_trap():
    centered = check_collector_force(600.0, 100.0, 40.0, 18.0, "centered")
    assert centered.passed is True
    assert centered.expected == 18.0
    end = check_collector_force(600.0, 100.0, 40.0, 36.0, "end")
    assert end.passed is True
    assert end.expected == 36.0
    full = check_collector_force(600.0, 100.0, 40.0, 60.0, "centered")
    assert full.passed is False
    assert full.severity == "fatal"
    assert full.expected == 18.0
    flush = check_collector_force(600.0, 40.0, 40.0, 0.0, "centered")
    assert flush.passed is True
    assert flush.expected == 0.0
    longer = check_collector_force(600.0, 40.0, 50.0, 0.0, "centered")
    assert longer.passed is False
    assert longer.severity == "fatal"


def test_overturning_couple_and_inverted_arm():
    ok = check_shear_wall_overturning_couple(30.0, 12.0, 20.0, 18.0)
    assert ok.passed is True
    assert ok.expected == 18.0
    inverted = check_shear_wall_overturning_couple(30.0, 12.0, 20.0, 50.0)
    assert inverted.passed is False
    assert inverted.severity == "fatal"
    assert inverted.expected == 18.0


def test_rigid_distribution_and_equal_share_trap():
    ok = check_rigid_diaphragm_shear_distribution(100.0, [1.0, 3.0], [25.0, 75.0])
    assert ok.passed is True
    assert ok.expected == [25.0, 75.0]
    trap = check_rigid_diaphragm_shear_distribution(100.0, [1.0, 3.0], [50.0, 50.0])
    assert trap.passed is False
    assert trap.severity == "fatal"
    assert trap.expected == [25.0, 75.0]
    bad = check_rigid_diaphragm_shear_distribution(100.0, [1.0, 0.0], [100.0, 0.0])
    assert bad.passed is False
    assert bad.severity == "fatal"
    mismatch = check_rigid_diaphragm_shear_distribution(100.0, [1.0, 3.0], [100.0])
    assert mismatch.passed is False
    assert mismatch.severity == "fatal"


def test_accidental_eccentricity_traps():
    expected = 0.05 * 120.0
    ok = check_accidental_eccentricity(120.0, 80.0, expected)
    assert ok.passed is True
    assert ok.expected == expected
    parallel = check_accidental_eccentricity(120.0, 80.0, 0.05 * 80.0)
    assert parallel.passed is False
    assert parallel.severity == "fatal"
    assert parallel.expected == expected
    ten = check_accidental_eccentricity(120.0, 80.0, 0.10 * 120.0)
    assert ten.passed is False
    assert ten.severity == "fatal"
    assert "10%" in ten.message


def test_vertical_distribution_k_and_trap():
    short = check_vertical_force_distribution(
        90.0, [100.0, 100.0], [15.0, 30.0], 0.5, [30.0, 60.0]
    )
    assert short.passed is True
    assert short.expected == [30.0, 60.0]
    long = check_vertical_force_distribution(
        50.0, [100.0, 100.0], [10.0, 20.0], 2.5, [10.0, 40.0]
    )
    assert long.passed is True
    assert long.expected == [10.0, 40.0]
    k1_reported = [50.0 * 1000.0 / 3000.0, 50.0 * 2000.0 / 3000.0]
    trap = check_vertical_force_distribution(
        50.0, [100.0, 100.0], [10.0, 20.0], 2.5, k1_reported
    )
    assert trap.passed is False
    assert trap.severity == "fatal"
    assert "k = 1" in trap.message
    negative = check_vertical_force_distribution(50.0, [100.0], [10.0], -0.1, [50.0])
    assert negative.passed is False
    assert negative.severity == "fatal"


def test_deliverable_pass_and_nested_member(tmp_path):
    zip_path = tmp_path / "output" / "submission.zip"
    _write_zip(zip_path, _good_payload(), member="calc/diaphragm_calc.json")
    result = verify_deliverables(tmp_path)
    assert result["passed"] is True
    assert result["score_estimate"] == 1.0
    assert result["blocking_errors"] == []
    names = [item["name"] for item in result["checks"]]
    assert "deliverable_exists" in names
    assert "numeric_fields" in names


def test_deliverable_missing_corrupt_empty_and_bad_content(tmp_path):
    missing = verify_deliverables(tmp_path)
    assert missing["passed"] is False
    assert missing["score_estimate"] == 0.0
    assert len(missing["blocking_errors"]) >= 1

    corrupt_path = tmp_path / "output" / "submission.zip"
    corrupt_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path.write_bytes(b"this is not a zip")
    corrupt = verify_deliverables(tmp_path)
    assert corrupt["passed"] is False
    assert any(
        ("Corrupt" in message) or ("unreadable" in message)
        for message in corrupt["blocking_errors"]
    )

    empty_root = tmp_path / "empty_case"
    empty_path = empty_root / "output" / "submission.zip"
    empty_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(empty_path, "w"):
        pass
    empty = verify_deliverables(empty_root)
    assert empty["passed"] is False
    assert any("no files" in message for message in empty["blocking_errors"])

    keys_root = tmp_path / "keys_case"
    _write_zip(keys_root / "output" / "submission.zip", {"Fpx_kip": 60.0})
    keys = verify_deliverables(keys_root)
    assert keys["passed"] is False
    assert any("missing keys" in message for message in keys["blocking_errors"])

    numbers_root = tmp_path / "numbers_case"
    payload = _good_payload()
    payload["Fpx_kip"] = 0.0
    _write_zip(numbers_root / "output" / "submission.zip", payload)
    numbers = verify_deliverables(numbers_root)
    assert numbers["passed"] is False
    assert any("Non-physical" in message for message in numbers["blocking_errors"])

    note_root = tmp_path / "note_case"
    _write_zip(note_root / "output" / "submission.zip", _good_payload())
    noted = verify_deliverables(note_root, final_message="TODO finish the collector table")
    assert noted["passed"] is False
    assert noted["score_estimate"] == 1.0
    assert noted["blocking_errors"] == []
