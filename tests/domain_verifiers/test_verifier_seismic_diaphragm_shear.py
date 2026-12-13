"""Pytest suite for verifier_seismic_diaphragm_shear.

Every assertion is deterministic and uses the same closed-form arithmetic
as the verifier. US customary units: kip, plf, ft, and seconds.
"""

import json
import math
import zipfile
from pathlib import Path

import pytest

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


def _register():
    families = (
        "fpx",
        "unit_shear",
        "chord",
        "rigidity",
        "collector",
        "eccentricity",
        "overturning",
        "vertical_k",
    )
    return [{"check_id": family, "clause": "ASCE 7-22 basis filed"} for family in families]


def _seismic_payload(**overrides):
    payload = {
        "SDS": 1.0,
        "Ie": 1.0,
        "sum_Fi_kip": 150.0,
        "sum_wi_kip": 500.0,
        "w_px_kip": 200.0,
        "Fpx_kip": 60.0,
        "V_kip": 60.0,
        "depth_ft": 100.0,
        "span_ft": 80.0,
        "v_allow_plf": 800.0,
        "unit_shear_plf": 600.0,
        "w_plf": 400.0,
        "chord_force_kip": 3.2,
        "wall_position": "centered",
        "diaphragm_length_ft": 100.0,
        "wall_length_ft": 40.0,
        "collector_force_kip": 18.0,
        "dim_perp_ft": 120.0,
        "dim_parallel_ft": 80.0,
        "e_acc_ft": 6.0,
        "relative_rigidities": [1.0, 3.0],
        "tributary_widths_ft": [10.0, 10.0],
        "wall_shears_kip": [15.0, 45.0],
        "overturning_V_kip": 45.0,
        "wall_height_ft": 12.0,
        "overturning_wall_length_ft": 20.0,
        "overturning_couple_kip": 27.0,
        "period_s": 0.5,
        "base_shear_kip": 90.0,
        "level_weights_kip": [100.0, 100.0],
        "level_heights_ft": [15.0, 30.0],
        "story_forces_kip": [30.0, 60.0],
        "installed_cost_usd": 250000.0,
        "constraint_register": _register(),
    }
    payload.update(overrides)
    return payload


def _write_seismic(root: Path, payload: dict) -> None:
    path = root / "output" / "submission.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("calc/diaphragm_calc.json", json.dumps(payload))


def test_seismic_unclamped_fpx_fails_g1(tmp_path):
    """Unbounded F_px = 20 kip; ASCE 7-22 12.10.1.1 lower clamp is 40 kip."""
    payload = _seismic_payload(
        sum_Fi_kip=50.0,
        Fpx_kip=20.0,
        V_kip=40.0,
        depth_ft=80.0,
        span_ft=120.0,
        unit_shear_plf=500.0,
        v_allow_plf=500.0,
        w_plf=500.0,
        chord_force_kip=11.25,
        wall_shears_kip=[10.0, 30.0],
        overturning_V_kip=30.0,
        overturning_couple_kip=18.0,
        collector_force_kip=15.0,
    )
    _write_seismic(tmp_path, payload)
    report = verify_deliverables(tmp_path)
    assert report["passed"] is False
    assert 0.0 < report["score_estimate"] < 1.0
    assert any("clamp" in message.lower() or "f_px" in message.lower() for message in report["blocking_errors"])


def test_seismic_kip_per_ft_unit_shear_fails_g1(tmp_path):
    """600 plf reported as V/depth = 0.6 kip/ft, plus small-V kip/ft check."""
    payload = _seismic_payload(unit_shear_plf=0.6)
    _write_seismic(tmp_path, payload)
    report = verify_deliverables(tmp_path)
    assert report["passed"] is False
    blob = " ".join(report["blocking_errors"]).lower()
    assert "kip/ft" in blob or "plf" in blob
    small_v = check_diaphragm_unit_shear(0.05, 100.0, 800.0, 0.0005)
    assert small_v.passed is False
    assert small_v.severity == "fatal"


def test_seismic_chord_tributary_register_and_duplicate_traps_fail_g1(tmp_path):
    fixed_small = check_chord_force(100.0, 10.0, 10.0, (100.0 * 100.0 / 12.0 / 10.0) / 1000.0)
    assert fixed_small.passed is False
    assert fixed_small.severity == "fatal"
    assert "fixed-end" in fixed_small.message

    trib_root = tmp_path / "trib"
    _write_seismic(
        trib_root,
        _seismic_payload(
            tributary_widths_ft=[10.0, 10.0],
            relative_rigidities=[1.0, 3.0],
            wall_shears_kip=[30.0, 30.0],
            overturning_V_kip=30.0,
            overturning_couple_kip=18.0,
        ),
    )
    trib_report = verify_deliverables(trib_root)
    assert trib_report["passed"] is False
    assert any("tributary" in msg.lower() for msg in trib_report["blocking_errors"])

    reg_root = tmp_path / "reg"
    _write_seismic(reg_root, _seismic_payload(constraint_register=[{"check_id": "fpx", "clause": "12.10"}]))
    reg_report = verify_deliverables(reg_root)
    assert reg_report["passed"] is False
    assert any("register" in msg.lower() for msg in reg_report["blocking_errors"])

    dup_path = tmp_path / "dup" / "output" / "submission.zip"
    dup_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dup_path, "w") as archive:
        archive.writestr("a/diaphragm_calc.json", json.dumps(_seismic_payload()))
        archive.writestr("b/diaphragm_calc.json", json.dumps(_good_payload()))
    dup_report = verify_deliverables(tmp_path / "dup")
    assert dup_report["passed"] is False
    assert any("exactly one" in msg.lower() for msg in dup_report["blocking_errors"])


def test_seismic_nonfinite_and_cost_sanity_fail_g1(tmp_path):
    assert check_diaphragm_design_force(float("inf"), 500.0, 200.0, 1.0, 1.0, 80.0).passed is False
    assert check_diaphragm_unit_shear(24.0, 40.0, float("inf"), 600.0).passed is False
    assert check_chord_force(400.0, 80.0, 40.0, float("nan")).passed is False
    assert check_collector_force(600.0, 100.0, 40.0, float("inf")).passed is False
    assert check_shear_wall_overturning_couple(30.0, 12.0, 20.0, float("nan")).passed is False
    assert check_rigid_diaphragm_shear_distribution(100.0, [1.0, 3.0], [25.0, float("nan")]).passed is False
    assert check_accidental_eccentricity(120.0, 80.0, float("inf")).passed is False
    assert check_vertical_force_distribution(50.0, [100.0], [10.0], float("nan"), [50.0]).passed is False
    with pytest.raises(ValueError):
        distribution_exponent_k(float("nan"))

    cost_root = tmp_path / "cost"
    _write_seismic(cost_root, _seismic_payload(installed_cost_usd=1e12))
    assert verify_deliverables(cost_root)["passed"] is False

    nan_zip = tmp_path / "nan_json" / "output" / "submission.zip"
    nan_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(nan_zip, "w") as archive:
        archive.writestr("diaphragm_calc.json", '{"Fpx_kip": NaN, "unit_shear_plf": 600, "chord_force_kip": 8, "wall_shears_kip": [60]}')
    assert verify_deliverables(tmp_path / "nan_json")["passed"] is False

    msg_root = tmp_path / "nan_msg"
    _write_seismic(msg_root, _seismic_payload())
    assert verify_deliverables(msg_root, final_message="Fpx = inf kip")["passed"] is False


def test_seismic_interior_fpx_and_exact_k_pass_g1(tmp_path):
    """T = 0.5 s is the k = 1 boundary. F_px = 60 kip sits inside [40, 80]."""
    _write_seismic(tmp_path, _seismic_payload())
    report = verify_deliverables(tmp_path)
    assert report["passed"] is True
    assert report["blocking_errors"] == []


def test_seismic_upper_clamp_and_allowable_shear_pass_g1(tmp_path):
    """F_px is exactly 0.4*S_DS*I_e*w_px and unit shear equals the allowable."""
    payload = _seismic_payload(
        sum_Fi_kip=400.0,
        Fpx_kip=80.0,
        V_kip=80.0,
        depth_ft=100.0,
        span_ft=50.0,
        unit_shear_plf=800.0,
        v_allow_plf=800.0,
        w_plf=200.0,
        chord_force_kip=0.625,
        wall_position="end",
        diaphragm_length_ft=50.0,
        wall_length_ft=20.0,
        collector_force_kip=24.0,
        dim_perp_ft=50.0,
        dim_parallel_ft=100.0,
        e_acc_ft=2.5,
        relative_rigidities=[1.0, 1.0],
        tributary_widths_ft=[10.0, 30.0],
        wall_shears_kip=[40.0, 40.0],
        overturning_V_kip=40.0,
        wall_height_ft=10.0,
        overturning_wall_length_ft=20.0,
        overturning_couple_kip=20.0,
        period_s=2.5,
        base_shear_kip=50.0,
        level_weights_kip=[100.0, 100.0],
        level_heights_ft=[10.0, 20.0],
        story_forces_kip=[10.0, 40.0],
        installed_cost_usd=0.01,
    )
    _write_seismic(tmp_path, payload)
    report = verify_deliverables(tmp_path)
    assert report["passed"] is True
    assert report["blocking_errors"] == []
