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


def _method_spec(**overrides: float) -> dict:
    span_ft, e_ksi, i_in4, limit_ratio = 20.0, 29000.0, 500.0, 360.0
    length_in = span_ft * 12.0
    limit_in = length_in / limit_ratio
    w = limit_in * 384.0 * e_ksi * i_in4 * 12.0 / (5.0 * (length_in ** 4))
    spec = {
        "w_kip_per_ft": w,
        "span_ft": span_ft,
        "E_ksi": e_ksi,
        "I_in4": i_in4,
        "limit_ratio": limit_ratio,
        "reported_delta_in": limit_in,
        "tributary_area_ft2": 100.0,
        "construction_load_psf": 75.0,
        "n_posts": 4,
        "allowable_post_kip": 5.0,
        "eccentricity_in": 1.0,
        "post_depth_in": 6.0,
        "design_ll_psf": 100.0,
        "existing_superimposed_dl_psf": 15.0,
        "reduction_factor": 0.75,
        "Vu_kip": 10.0,
        "Tu_kip": 8.0,
        "Ab_in2": 0.4418,
        "Fnv_ksi": 54.0,
        "Fnt_ksi": 90.0,
        "phi": 0.75,
        "n_bolts": 4,
        "diaphragm_shear_klf": 1.5,
        "collector_length_ft": 20.0,
        "collector_capacity_kip": 30.0,
        "floor_to_floor_ft": 8.0,
        "beam_depth_in": 12.0,
        "shore_stack_in": 0.0,
        "min_clear_ft": 7.0,
        "installed_cost": 48000.0,
    }
    spec.update(overrides)
    return spec


def _frame_register(spec: dict) -> dict[str, float]:
    return {
        "deflection_units": float(spec["reported_delta_in"]),
        "residual_floor": float(spec["construction_load_psf"]),
        "shore_eccentricity": float(spec["eccentricity_in"]),
        "bolt_interaction": float(spec["Tu_kip"]),
        "collector": float(spec["diaphragm_shear_klf"]) * float(spec["collector_length_ft"]),
        "headroom": 7.0,
        "finite_cost": float(spec["installed_cost"]),
        "span_positive": float(spec["span_ft"]),
    }


def _write_frame_package(
    root: Path,
    spec: dict,
    *,
    prose: str = METHOD_TEXT,
    register: dict[str, float] | None = None,
    rel: str = "filesystem/field_eng__constructability_4d__blind/output/submission.zip",
) -> None:
    reg = register or _frame_register(spec)
    _write_zip(
        root / rel,
        {
            "method.md": prose,
            "method.json": json.dumps(spec),
            "constraint_register.json": json.dumps({"rows": [{"family": k, "value": v} for k, v in reg.items()]}),
        },
    )


def test_frame_negative_unit_trap_and_residual_overload(tmp_path: Path):
    """Phrase-complete prose with 12x kip/in unit trap and residual overload must fail."""
    spec = _method_spec(reported_delta_in=_method_spec()["reported_delta_in"] * 12.0, construction_load_psf=100.0)
    _write_frame_package(tmp_path, spec)
    report = verify_deliverables(tmp_path, final_message="Method checks PASS the section list.")
    assert report["passed"] is False
    assert 0.0 <= report["score_estimate"] < 100.0
    assert any("deflection_units" in err for err in report["blocking_errors"])
    assert any("occupied_floor_residual" in err for err in report["blocking_errors"])


def test_frame_negative_negated_sections_and_nonfinite_cost(tmp_path: Path):
    """Negated headings, 1e309 cost, non-positive span, and FAIL final_message must fail."""
    prose = (
        "no load path is shown.\n"
        "shore layout: not provided.\n"
        "erection sequence: missing.\n"
        "occupied floor protection: none.\n"
    )
    spec = _method_spec(installed_cost=1e309, span_ft=0.0, reported_delta_in=0.0)
    _write_frame_package(tmp_path, spec, prose=prose)
    report = verify_deliverables(tmp_path, final_message="FAIL headroom.")
    assert report["passed"] is False
    assert any("Missing sections" in err for err in report["blocking_errors"])
    assert any("final_message reports FAIL" in err for err in report["blocking_errors"])


def test_frame_negative_nonfinite_checks_shear_only_utf8_and_dual_parity(tmp_path: Path):
    """Non-finite check inputs are fatal; shear-only bolt note, bad UTF-8, and dual-zip drift fail."""
    assert beam_deflection_check(1.0, 20.0, float("nan"), 500.0).severity == "fatal"
    assert shore_post_capacity_check(100.0, float("inf"), 4, 5.0).severity == "fatal"
    assert occupied_floor_residual_capacity_check(100.0, 10.0, float("nan")).severity == "fatal"
    assert bolt_shear_tension_interaction_check(10.0, float("inf"), 0.44, 54.0, 90.0).severity == "fatal"
    assert collector_force_check(float("nan"), 20.0, 30.0).severity == "fatal"
    assert net_headroom_check(10.0, float("inf"), 0.0).severity == "fatal"

    # Negated headings alone without method.json must still fail
    neg_only = tmp_path / "neg_only"
    _write_zip(
        neg_only / "filesystem" / "field_eng__constructability_4d__blind" / "output" / "submission.zip",
        {
            "method.md": (
                "unload path only.\n"
                "shore layout: not provided.\n"
                "erection sequence: missing.\n"
                "occupied floor protection: none.\n"
            )
        },
    )
    assert verify_deliverables(neg_only)["passed"] is False

    # Shear-only bolt claim with Tu > 0
    shear_only = tmp_path / "shear_only"
    spec = _method_spec(allowable_post_kip=3.75, note="bolts checked for shear only")
    _write_frame_package(shear_only, spec)
    assert verify_deliverables(shear_only)["passed"] is False

    # Bad UTF-8 in .md must fail instead of decode-replace pass
    bad_utf8 = tmp_path / "bad_utf8"
    zip_path = bad_utf8 / "filesystem" / "field_eng__constructability_4d__blind" / "output" / "submission.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("method.md", METHOD_TEXT)
        archive.writestr("notes.txt", b"\xff\xfe\xfa")
    assert verify_deliverables(bad_utf8)["passed"] is False

    # Canonical dual-path disagreement & root stub cannot mask broken canonical zip
    dual = tmp_path / "dual"
    _write_frame_package(
        dual,
        _method_spec(allowable_post_kip=3.75),
        rel="filesystem/field_eng__constructability_4d__blind/output/submission.zip",
    )
    _write_frame_package(
        dual,
        _method_spec(allowable_post_kip=3.75, installed_cost=99000.0),
        rel="field_eng__constructability_4d__blind/output/submission.zip",
    )
    assert verify_deliverables(dual)["passed"] is False


def test_frame_boundary_deflection_at_L360_and_headroom_7ft(tmp_path: Path):
    """delta == L/360, clear == 7.0 ft, collector == capacity, construction == 0.75 LL pass."""
    spec = _method_spec(allowable_post_kip=3.75, collector_capacity_kip=30.0)
    _write_frame_package(tmp_path, spec)
    report = verify_deliverables(tmp_path, final_message="Erection narrative filed with the method package.")
    assert report["passed"] is True
    assert report["blocking_errors"] == []


def test_frame_boundary_zero_tension_bolts_and_zero_cost(tmp_path: Path):
    """Tu = 0 is valid shear-only; installed_cost = 0 and eccentricity = 0 pass."""
    spec = _method_spec(Tu_kip=0.0, installed_cost=0.0, eccentricity_in=0.0, allowable_post_kip=1.875)
    _write_frame_package(tmp_path, spec)
    report = verify_deliverables(tmp_path)
    assert report["passed"] is True
