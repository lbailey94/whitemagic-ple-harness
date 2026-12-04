"""Pytest suite for verifier_frame_extension_method. All cases are deterministic."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from harness.domain_verifiers.verifier_frame_extension_method import (
    TASK_SPEC,
    beam_deflection_check,
    bolt_shear_tension_interaction_check,
    collector_force_check,
    net_headroom_check,
    occupied_floor_residual_capacity_check,
    reported_deflection_unit_check,
    shore_post_capacity_check,
    verify_deliverables,
)

METHOD_TEXT = (
    "Load path: new W-shape to needle beam to shore posts to occupied slab.\n"
    "Shore layout: four posts at quarter points, 1 in seat eccentricity.\n"
    "Erection sequence: protect occupants, set shores, land extension, release.\n"
    "Occupied floor protection: plywood, residual LL limit 75 psf.\n"
)


def _expected_delta(w_kip_per_ft: float, span_ft: float, e_ksi: float, i_in4: float) -> float:
    w_per_in = w_kip_per_ft / 12.0
    length_in = span_ft * 12.0
    return 5.0 * w_per_in * (length_in ** 4) / (384.0 * e_ksi * i_in4)


def _write_zip(path: Path, members: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name, body in members.items():
            archive.writestr(name, body)


def test_task_spec_identity():
    assert TASK_SPEC["id"] == "frame-extension-method"
    assert TASK_SPEC["grading"] == "checks"
    assert len(TASK_SPEC["governing_standards"]) >= 4
    assert len(TASK_SPEC["fatal_traps"]) >= 6
    assert len(TASK_SPEC["deliverables"]) == 2


def test_beam_deflection_nominal_pass():
    w, span, e_mod, inertia = 0.5, 20.0, 29000.0, 800.0
    result = beam_deflection_check(w, span, e_mod, inertia, 360.0)
    expected_delta = _expected_delta(w, span, e_mod, inertia)
    assert result.passed is True
    assert result.measured == pytest.approx(expected_delta)
    assert result.expected == pytest.approx(240.0 / 360.0)
    assert result.measured < result.expected


def test_beam_deflection_limit_failure():
    result = beam_deflection_check(2.0, 30.0, 29000.0, 100.0, 360.0)
    assert result.passed is False
    assert result.severity == "fail"
    assert result.measured > result.expected


def test_beam_deflection_rejects_bad_inputs():
    result = beam_deflection_check(1.0, 0.0, 29000.0, 500.0)
    assert result.passed is False
    assert result.severity == "fatal"


def test_shore_post_with_eccentricity_pass():
    # P = 100 psf * 120 ft^2 / 1000 / 4 = 3.0 kip; amp = 1 + 6*(1/6) = 2; P_eff = 6
    result = shore_post_capacity_check(120.0, 100.0, 4, 8.0, eccentricity_in=1.0, post_depth_in=6.0)
    assert result.passed is True
    assert result.measured == pytest.approx(6.0)
    assert result.expected == pytest.approx(8.0)


def test_shore_post_eccentricity_exceeds_allowable():
    result = shore_post_capacity_check(120.0, 100.0, 4, 5.0, eccentricity_in=1.0, post_depth_in=6.0)
    assert result.passed is False
    assert result.measured == pytest.approx(6.0)
    assert result.measured > result.expected


def test_occupied_floor_residual_bounds():
    ok = occupied_floor_residual_capacity_check(100.0, 15.0, 75.0, 0.75)
    assert ok.passed is True
    assert ok.measured == pytest.approx(75.0)
    assert ok.expected == pytest.approx(75.0)
    over = occupied_floor_residual_capacity_check(100.0, 15.0, 75.1, 0.75)
    assert over.passed is False
    assert over.severity == "fail"
    trap = occupied_floor_residual_capacity_check(100.0, -1.0, 10.0, 0.75)
    assert trap.passed is False
    assert trap.severity == "fatal"


def test_bolt_interaction_pass_and_fail():
    ab = 0.4418
    # fv = 10/2/0.4418, phi*Fnv = 0.75*54 = 40.5, tension = 0
    ok = bolt_shear_tension_interaction_check(10.0, 0.0, ab, 54.0, 90.0, 0.75, 2)
    fv = (10.0 / 2.0) / ab
    ratio = (fv / 40.5) ** 2
    assert ok.passed is True
    assert ok.measured == pytest.approx(ratio)
    assert ratio < 1.0
    bad = bolt_shear_tension_interaction_check(40.0, 40.0, ab, 54.0, 90.0, 0.75, 1)
    assert bad.passed is False
    assert bad.measured > 1.0


def test_collector_and_headroom_edges():
    collector = collector_force_check(1.5, 20.0, 30.0)
    assert collector.passed is True
    assert collector.measured == pytest.approx(30.0)
    short = collector_force_check(2.0, 20.0, 30.0)
    assert short.passed is False
    assert short.measured == pytest.approx(40.0)
    clear = net_headroom_check(10.0, 12.0, 0.0, 7.0)
    assert clear.passed is True
    assert clear.measured == pytest.approx(9.0)
    tight = net_headroom_check(7.5, 12.0, 0.0, 7.0)
    assert tight.passed is False
    assert tight.measured == pytest.approx(6.5)


def test_deflection_unit_trap_detection():
    w, span, e_mod, inertia = 0.8, 24.0, 29000.0, 600.0
    correct = _expected_delta(w, span, e_mod, inertia)
    good = reported_deflection_unit_check(w, span, e_mod, inertia, correct)
    assert good.passed is True
    assert good.severity == "info"
    trapped = reported_deflection_unit_check(w, span, e_mod, inertia, correct * 12.0)
    assert trapped.passed is False
    assert trapped.severity == "fatal"
    assert trapped.expected == pytest.approx(correct)


def test_deliverable_zip_pass(tmp_path: Path):
    dest = tmp_path / "filesystem" / "field_eng__constructability_4d__blind" / "output" / "submission.zip"
    _write_zip(dest, {"method.md": METHOD_TEXT, "shore.json": json.dumps({"shore_count": 4})})
    report = verify_deliverables(tmp_path, "")
    assert report["passed"] is True
    assert report["score_estimate"] == pytest.approx(100.0)
    assert report["blocking_errors"] == []


def test_deliverable_missing_section_and_corrupt_and_absent(tmp_path: Path):
    missing = tmp_path / "absent"
    none_report = verify_deliverables(missing)
    assert none_report["passed"] is False
    assert none_report["score_estimate"] == pytest.approx(0.0)
    assert none_report["blocking_errors"]

    partial_root = tmp_path / "partial"
    partial = partial_root / "filesystem" / "field_eng__constructability_4d__blind" / "output" / "submission.zip"
    _write_zip(partial, {"method.md": "Load path only, no other headings.\n"})
    partial_report = verify_deliverables(partial_root)
    assert partial_report["passed"] is False
    assert any("shore layout" in err for err in partial_report["blocking_errors"])

    bad_root = tmp_path / "bad"
    bad = bad_root / "submission.zip"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(b"this is not a zip archive")
    bad_report = verify_deliverables(bad_root)
    assert bad_report["passed"] is False
    assert any("Not a zip" in err or "not a zip" in err.lower() for err in bad_report["blocking_errors"])

    empty_root = tmp_path / "empty"
    empty = empty_root / "filesystem" / "filesystem" / "field_eng__constructability_4d__blind" / "output" / "submission.zip"
    empty.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(empty, "w"):
        pass
    empty_report = verify_deliverables(empty_root)
    assert empty_report["passed"] is False
    assert any("Empty archive" in err for err in empty_report["blocking_errors"])
