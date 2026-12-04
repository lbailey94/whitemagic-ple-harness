"""Deterministic pytest suite for the offset-grid data-hall MEP verifier."""

import math
import zipfile

import pytest

from harness.domain_verifiers.verifier_data_hall_mep_routing_offset import (
    TASK_SPEC,
    check_chw_darcy,
    check_length_unit_consistency,
    check_offset_structural_clearance,
    check_plenum_stack,
    check_route_column_clearance,
    darcy_friction_factor,
    verify_deliverables,
)


def test_task_spec_contract():
    assert TASK_SPEC["id"] == "data-hall-mep-routing-offset"
    assert TASK_SPEC["domain"] == "Mechanical engineering"
    assert TASK_SPEC["grading"] == "checks"
    assert TASK_SPEC["final_message_required"] is False
    assert len(TASK_SPEC["governing_standards"]) >= 6
    assert len(TASK_SPEC["fatal_traps"]) >= 6
    assert TASK_SPEC["deliverables"][0].endswith(
        "dc_model__hall_seed005_d100__mep_routing/output/solution.py"
    )


def test_column_clearance_nominal_pass():
    # Box [0, 0]..[0.4, 0.4] m. Horizontal segment y=0.2 from x=1 to x=2.
    # Centerline gap is 0.6 m. Occupied half-width 0.15 + 0.025 insulation.
    result = check_route_column_clearance(
        1.0, 0.2, 2.0, 0.2, 0.0, 0.0, 0.4, 0.4, 0.15, 0.025, 0.05
    )
    assert result.passed is True
    assert result.measured == pytest.approx(0.6 - 0.15 - 0.025)
    assert result.details["unit"] == "m"


def test_column_clearance_clash_and_exact_boundary():
    clash = check_route_column_clearance(
        0.2, -1.0, 0.2, 2.0, 0.0, 0.0, 0.4, 0.4, 0.15, 0.0, 0.0
    )
    assert clash.passed is False
    assert clash.measured == pytest.approx(-0.15)

    # Centerline gap 0.6 m, half-width 0.15, insulation 0: clearance 0.45 m.
    at_limit = check_route_column_clearance(
        1.0, 0.2, 2.0, 0.2, 0.0, 0.0, 0.4, 0.4, 0.15, 0.0, 0.45
    )
    assert at_limit.passed is True
    assert at_limit.measured == pytest.approx(0.45)

    over = check_route_column_clearance(
        1.0, 0.2, 2.0, 0.2, 0.0, 0.0, 0.4, 0.4, 0.15, 0.0, 0.4501
    )
    assert over.passed is False


def test_plenum_stack_pass_boundary_and_fail():
    # 400 + 2*25 + 150 + 2*25 + 100 + 100 + (50+50+50+50) = 1050 mm
    gaps = (50.0, 50.0, 50.0, 50.0)
    fit = check_plenum_stack(1200.0, 400.0, 25.0, 150.0, 25.0, 100.0, 100.0, gaps)
    assert fit.passed is True
    assert fit.measured == pytest.approx(1050.0)

    boundary = check_plenum_stack(1050.0, 400.0, 25.0, 150.0, 25.0, 100.0, 100.0, gaps)
    assert boundary.passed is True

    tight = check_plenum_stack(1049.9, 400.0, 25.0, 150.0, 25.0, 100.0, 100.0, gaps)
    assert tight.passed is False
    assert tight.severity == "fatal"


def test_length_unit_mismatch_and_magnitude_trap():
    ok = check_length_unit_consistency(300.0, "mm", "mm", 50.0, 2000.0)
    assert ok.passed is True

    inches_as_label = check_length_unit_consistency(12.0, "in", "mm", 50.0, 2000.0)
    assert inches_as_label.passed is False

    metres_dropped_into_mm = check_length_unit_consistency(0.3, "mm", "mm", 50.0, 2000.0)
    assert metres_dropped_into_mm.passed is False
    assert "plausible" in metres_dropped_into_mm.message


def test_chw_velocity_nominal_pass_and_head_scales_with_length():
    nu = 1.306e-6  # m^2/s, liquid water near 10 C
    diameter = 0.15
    flow = 0.030
    short = check_chw_darcy(flow, diameter, 20.0, 4.5e-5, nu, 2.5, 5.0)
    long = check_chw_darcy(flow, diameter, 40.0, 4.5e-5, nu, 2.5, 10.0)
    area = math.pi * diameter * diameter / 4.0
    velocity = flow / area
    assert short.passed is True
    assert short.measured["velocity_m_s"] == pytest.approx(velocity)
    assert 1.69 < short.measured["velocity_m_s"] < 1.71
    assert short.measured["hf_m"] > 0.0
    assert long.measured["hf_m"] == pytest.approx(2.0 * short.measured["hf_m"])
    assert short.measured["reynolds"] > 5000.0


def test_chw_code_limit_failure_and_bad_diameter():
    nu = 1.306e-6
    fast = check_chw_darcy(0.20, 0.15, 10.0, 4.5e-5, nu, 2.5, 100.0)
    assert fast.passed is False
    assert fast.measured["velocity_m_s"] > 2.5

    bad = check_chw_darcy(0.01, 0.0, 10.0, 4.5e-5, nu, 2.5, 5.0)
    assert bad.passed is False
    assert bad.measured is None

    laminar = darcy_friction_factor(1600.0, 4.5e-5, 0.05)
    assert laminar == pytest.approx(64.0 / 1600.0)


def test_offset_grid_pass_and_architectural_false_pass():
    clear = check_offset_structural_clearance(
        route_x_mm=1000.0,
        arch_column_x_mm=0.0,
        offset_mm=300.0,
        column_half_width_mm=200.0,
        mep_half_width_mm=150.0,
        required_clear_mm=50.0,
    )
    # real column at 300 mm; clearance = 700 - 200 - 150 = 350 mm
    assert clear.passed is True
    assert clear.measured == pytest.approx(350.0)

    trap = check_offset_structural_clearance(
        route_x_mm=600.0,
        arch_column_x_mm=0.0,
        offset_mm=300.0,
        column_half_width_mm=200.0,
        mep_half_width_mm=150.0,
        required_clear_mm=50.0,
    )
    naive = abs(600.0 - 0.0) - 200.0 - 150.0
    assert naive >= 50.0
    assert trap.passed is False
    assert trap.measured == pytest.approx(-50.0)
    assert trap.details["false_architectural_pass"] is True


def test_verify_deliverable_file_pass_and_empty_fail(tmp_path):
    out = tmp_path / "dc_model__hall_seed005_d100__mep_routing" / "output"
    out.mkdir(parents=True)
    (out / "solution.py").write_text("def route():\n    return [600.0, 300.0]\n", encoding="utf-8")
    good = verify_deliverables(tmp_path)
    assert good["passed"] is True
    assert good["score_estimate"] == 1.0
    assert good["blocking_errors"] == []

    (out / "solution.py").write_text("   \n", encoding="utf-8")
    empty = verify_deliverables(tmp_path)
    assert empty["passed"] is False
    assert empty["blocking_errors"]


def test_verify_missing_and_zip_pass_and_corrupt_zip(tmp_path):
    missing = verify_deliverables(tmp_path)
    assert missing["passed"] is False
    assert any("missing deliverable" in msg for msg in missing["blocking_errors"])

    zip_root = tmp_path / "zipcase"
    zip_root.mkdir()
    archive = zip_root / "routing.zip"
    payload = "def route():\n    offset_mm = 300\n    return offset_mm\n"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(
            "dc_model__hall_seed005_d100__mep_routing/output/solution.py",
            payload,
        )
    packed = verify_deliverables(zip_root)
    assert packed["passed"] is True
    assert packed["score_estimate"] == 1.0

    bad_root = tmp_path / "badzip"
    bad_root.mkdir()
    (bad_root / "routing.zip").write_bytes(b"this is not a zip")
    corrupt = verify_deliverables(bad_root)
    assert corrupt["passed"] is False
    assert any("corrupt zip" in msg for msg in corrupt["blocking_errors"])
