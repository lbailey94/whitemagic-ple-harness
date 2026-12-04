"""Deterministic tests for the emergency spillway plan-check verifier."""

import json
import math
import zipfile
from pathlib import Path

import pytest

from harness.domain_verifiers.verifier_emergency_spillway_check import (
    C_WEIR_SI,
    C_WEIR_US,
    G_FT_S2,
    MANNING_K_US,
    MIN_RESIDUAL_FREEBOARD_FT,
    TASK_SPEC,
    CheckResult,
    check_broad_crested_weir_capacity,
    check_exit_channel_manning,
    check_residual_freeboard,
    effective_weir_length,
    exit_channel_hydraulics,
    verify_deliverables,
    weir_discharge,
)


def test_task_spec_contract():
    assert TASK_SPEC["id"] == "emergency-spillway-check"
    assert TASK_SPEC["title"] == "Emergency spillway check behind a plan-check comment"
    assert TASK_SPEC["domain"] == "Civil engineering"
    assert TASK_SPEC["grading"] == "rubric"
    assert TASK_SPEC["deliverables"] == [
        "/filesystem/",
        "/app/output/",
        "/app/tools/.apps_data/",
    ]
    assert len(TASK_SPEC["governing_standards"]) >= 4
    assert len(TASK_SPEC["fatal_traps"]) >= 6
    joined = " ".join(TASK_SPEC["fatal_traps"]).lower()
    assert "manning" in joined
    assert "freeboard" in joined
    assert "approach" in joined
    assert 1.69 < C_WEIR_SI < 1.72
    assert MANNING_K_US == pytest.approx(1.486, abs=0.002)


def test_weir_formula_and_nominal_capacity():
    length = 50.0
    head = 2.0
    contracted = effective_weir_length(length, head, k_a=0.10, n_piers=0, k_p=0.01)
    assert contracted == pytest.approx(49.6)
    discharge = weir_discharge(length, head)
    assert discharge == pytest.approx(C_WEIR_US * contracted * head ** 1.5)
    assert 420.0 < discharge < 450.0
    passing = check_broad_crested_weir_capacity(length, head, 400.0)
    assert isinstance(passing, CheckResult)
    assert passing.passed
    assert passing.measured == pytest.approx(discharge)
    assert passing.expected == pytest.approx(400.0)
    short = check_broad_crested_weir_capacity(length, head, 500.0)
    assert short.passed is False
    assert short.severity == "major"
    assert short.measured == pytest.approx(discharge)


def test_weir_capacity_limit_and_shortfall():
    discharge = weir_discharge(20.0, 4.0)
    assert effective_weir_length(20.0, 4.0) == pytest.approx(19.2)
    assert discharge == pytest.approx(C_WEIR_US * 19.2 * 8.0)
    at_limit = check_broad_crested_weir_capacity(20.0, 4.0, discharge)
    assert at_limit.passed
    above_limit = check_broad_crested_weir_capacity(20.0, 4.0, discharge + 1.0)
    assert above_limit.passed is False
    assert above_limit.measured == pytest.approx(discharge)
    invalid = check_broad_crested_weir_capacity(10.0, 0.0, 100.0)
    assert invalid.passed is False
    assert invalid.severity == "fatal"
    with pytest.raises(ValueError):
        weir_discharge(10.0, 0.0)


def test_weir_unit_coefficient_trap():
    us_with_si = check_broad_crested_weir_capacity(
        50.0,
        2.0,
        100.0,
        unit_system="US",
        discharge_coefficient=1.70,
    )
    assert us_with_si.passed is False
    assert us_with_si.severity == "fatal"
    assert us_with_si.measured == pytest.approx(1.70)
    assert us_with_si.expected == pytest.approx(C_WEIR_US)
    si_with_us = check_broad_crested_weir_capacity(
        15.0,
        0.60,
        1.0,
        unit_system="SI",
        discharge_coefficient=3.09,
    )
    assert si_with_us.passed is False
    assert si_with_us.severity == "fatal"
    assert si_with_us.measured == pytest.approx(3.09)
    assert si_with_us.expected == pytest.approx(C_WEIR_SI)


def test_weir_head_datum_and_approach_head_traps():
    invert = check_broad_crested_weir_capacity(40.0, 1.5, 50.0, head_datum="invert")
    assert invert.passed is False
    assert invert.severity == "fatal"
    velocity_head = 6.0 ** 2 / (2.0 * G_FT_S2)
    assert velocity_head > 0.05 * 1.0
    omitted = check_broad_crested_weir_capacity(
        length=40.0,
        static_head=1.0,
        required_discharge=50.0,
        approach_velocity=6.0,
        include_approach_head=False,
    )
    assert omitted.passed is False
    assert omitted.severity == "fatal"
    assert omitted.measured == pytest.approx(velocity_head)
    assert omitted.expected == pytest.approx(0.05)
    included = check_broad_crested_weir_capacity(
        length=40.0,
        static_head=1.0,
        required_discharge=50.0,
        approach_velocity=6.0,
        include_approach_head=True,
    )
    assert included.passed
    assert included.measured > 50.0


def test_manning_hand_calculation_and_limits():
    bottom = 20.0
    depth = 2.0
    side = 3.0
    roughness = 0.035
    slope = 0.01
    hydraulics = exit_channel_hydraulics(bottom, depth, side, roughness, slope, "US")
    area = depth * (bottom + side * depth)
    wetted = bottom + 2.0 * depth * math.sqrt(1.0 + side * side)
    radius = area / wetted
    discharge = (MANNING_K_US / roughness) * area * radius ** (2.0 / 3.0) * math.sqrt(slope)
    velocity = discharge / area
    top_width = bottom + 2.0 * side * depth
    froude = velocity / math.sqrt(G_FT_S2 * (area / top_width))
    assert hydraulics["area"] == pytest.approx(52.0)
    assert hydraulics["discharge"] == pytest.approx(discharge)
    assert hydraulics["velocity"] == pytest.approx(velocity)
    assert hydraulics["froude"] == pytest.approx(froude)
    assert 290.0 < hydraulics["discharge"] < 320.0
    assert 5.4 < hydraulics["velocity"] < 6.2
    passing = check_exit_channel_manning(
        bottom_width=bottom,
        depth=depth,
        side_slope=side,
        manning_n=roughness,
        slope=slope,
        required_discharge=hydraulics["discharge"],
        v_allowable=hydraulics["velocity"],
    )
    assert passing.passed
    assert passing.measured == pytest.approx(hydraulics["discharge"])
    too_fast = check_exit_channel_manning(
        bottom_width=bottom,
        depth=depth,
        side_slope=side,
        manning_n=roughness,
        slope=slope,
        required_discharge=hydraulics["discharge"] - 1.0,
        v_allowable=hydraulics["velocity"] - 0.05,
    )
    assert too_fast.passed is False
    assert too_fast.measured == pytest.approx(hydraulics["velocity"])
    assert too_fast.expected == pytest.approx(hydraulics["velocity"] - 0.05)
    undersized = check_exit_channel_manning(
        bottom_width=bottom,
        depth=depth,
        side_slope=side,
        manning_n=roughness,
        slope=slope,
        required_discharge=hydraulics["discharge"] + 50.0,
        v_allowable=hydraulics["velocity"] + 5.0,
    )
    assert undersized.passed is False
    assert undersized.measured == pytest.approx(hydraulics["discharge"])
    assert undersized.expected == pytest.approx(hydraulics["discharge"] + 50.0)


def test_manning_unit_and_sideslope_traps():
    us_with_si_k = check_exit_channel_manning(
        bottom_width=20.0,
        depth=2.0,
        side_slope=3.0,
        manning_n=0.035,
        slope=0.01,
        required_discharge=100.0,
        v_allowable=8.0,
        unit_system="US",
        manning_k_override=1.0,
    )
    assert us_with_si_k.passed is False
    assert us_with_si_k.severity == "fatal"
    assert us_with_si_k.measured == pytest.approx(1.0)
    assert us_with_si_k.expected == pytest.approx(MANNING_K_US)
    si_with_us_k = check_exit_channel_manning(
        bottom_width=6.0,
        depth=0.6,
        side_slope=3.0,
        manning_n=0.035,
        slope=0.01,
        required_discharge=1.0,
        v_allowable=3.0,
        unit_system="SI",
        manning_k_override=MANNING_K_US,
    )
    assert si_with_us_k.passed is False
    assert si_with_us_k.severity == "fatal"
    assert si_with_us_k.expected == pytest.approx(1.0)
    inverted = check_exit_channel_manning(
        bottom_width=20.0,
        depth=2.0,
        side_slope=3.0,
        manning_n=0.035,
        slope=0.01,
        required_discharge=100.0,
        v_allowable=8.0,
        side_slope_basis="V:H",
    )
    assert inverted.passed is False
    assert inverted.severity == "fatal"


def test_freeboard_pass_boundary_and_overtopping():
    nominal = check_residual_freeboard(100.0, 98.5, 96.5, reported_head=2.0)
    assert nominal.passed
    assert nominal.measured == pytest.approx(1.5)
    assert nominal.expected == pytest.approx(MIN_RESIDUAL_FREEBOARD_FT)
    boundary = check_residual_freeboard(100.0, 99.0, 97.0)
    assert boundary.passed
    assert boundary.measured == pytest.approx(1.0)
    short = check_residual_freeboard(100.0, 99.2, 97.0)
    assert short.passed is False
    assert short.severity == "major"
    assert short.measured == pytest.approx(0.8)
    assert short.expected == pytest.approx(1.0)
    overtopped = check_residual_freeboard(100.0, 101.0, 97.0)
    assert overtopped.passed is False
    assert overtopped.measured == pytest.approx(-1.0)
    metres = check_residual_freeboard(
        dam_crest_elev=100.0 * 0.3048,
        max_wse_elev=98.5 * 0.3048,
        spillway_crest_elev=96.5 * 0.3048,
        elevation_units="m",
    )
    assert metres.passed
    assert metres.measured == pytest.approx(1.5, abs=1.0e-6)


def test_freeboard_basis_unit_and_head_traps():
    normal_pool = check_residual_freeboard(100.0, 98.5, 96.5, wse_basis="normal_pool")
    assert normal_pool.passed is False
    assert normal_pool.severity == "fatal"
    inches = check_residual_freeboard(1200.0, 1182.0, 1158.0, elevation_units="in")
    assert inches.passed is False
    assert inches.severity == "fatal"
    mismatch = check_residual_freeboard(100.0, 98.5, 96.5, reported_head=3.0)
    assert mismatch.passed is False
    assert mismatch.severity == "fatal"
    assert mismatch.measured == pytest.approx(2.0)
    assert mismatch.expected == pytest.approx(3.0)
    crest_too_high = check_residual_freeboard(100.0, 99.0, 100.5)
    assert crest_too_high.passed is False
    assert crest_too_high.severity == "fatal"


def _populate_valid_tree(root: Path) -> str:
    filesystem = root / "filesystem"
    filesystem.mkdir(parents=True)
    (filesystem / "C-501_emergency_spillway.txt").write_text(
        "Plan and profile: auxiliary spillway crest, exit channel, and settled top of dam.",
        encoding="utf-8",
    )
    output = root / "app" / "output"
    output.mkdir(parents=True)
    report = {
        "design_discharge_cfs": 400.0,
        "spillway_capacity_cfs": 474.624,
        "residual_freeboard_ft": 1.5,
        "exit_velocity_fps": 5.8,
        "discharge_basis": "routed_outflow",
        "max_wse_basis": "routed_maximum",
    }
    (output / "spillway_check.json").write_text(json.dumps(report), encoding="utf-8")
    apps_data = root / "app" / "tools" / ".apps_data"
    apps_data.mkdir(parents=True)
    (apps_data / "session.json").write_text("{}", encoding="utf-8")
    return (
        "Emergency spillway capacity 474.624 cfs exceeds the routed design discharge "
        "with 1.5 ft residual freeboard; plan-check comment cleared."
    )


def test_deliverables_valid_package(tmp_path: Path):
    message = _populate_valid_tree(tmp_path)
    result = verify_deliverables(tmp_path, final_message=message)
    assert result["passed"] is True
    assert result["blocking_errors"] == []
    assert result["score_estimate"] == 1.0
    assert all(item["passed"] for item in result["checks"])


def test_deliverables_reject_bad_packages(tmp_path: Path):
    (tmp_path / "notes.zip").write_bytes(b"not-a-zip")
    corrupt = verify_deliverables(tmp_path, final_message="")
    assert corrupt["passed"] is False
    assert corrupt["score_estimate"] < 1.0
    assert any("Corrupt or unreadable archive" in message for message in corrupt["blocking_errors"])
    empty_root = tmp_path / "empty_case"
    empty_root.mkdir()
    with zipfile.ZipFile(empty_root / "empty.zip", "w"):
        pass
    empty = verify_deliverables(empty_root, final_message="spillway freeboard 1.0 ft")
    assert empty["passed"] is False
    assert any("Empty archive" in message for message in empty["blocking_errors"])
    short_root = tmp_path / "short"
    short_root.mkdir()
    message = _populate_valid_tree(short_root)
    report_path = short_root / "app" / "output" / "spillway_check.json"
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    payload["spillway_capacity_cfs"] = 10.0
    payload["discharge_basis"] = "peak_inflow"
    report_path.write_text(json.dumps(payload), encoding="utf-8")
    short = verify_deliverables(short_root, final_message=message)
    assert short["passed"] is False
    assert any("capacity" in message.lower() for message in short["blocking_errors"])
    assert any("routed_outflow" in message for message in short["blocking_errors"])
    silent = verify_deliverables(short_root, final_message="looks fine")
    assert silent["passed"] is False
    assert any("final_message" in message for message in silent["blocking_errors"])


def test_deliverables_empty_filesystem_file(tmp_path: Path):
    message = _populate_valid_tree(tmp_path)
    for path in (tmp_path / "filesystem").iterdir():
        path.unlink()
    (tmp_path / "filesystem" / "blank.txt").write_text("", encoding="utf-8")
    result = verify_deliverables(tmp_path, final_message=message)
    assert result["passed"] is False
    assert result["score_estimate"] < 1.0
    assert any("empty" in message.lower() for message in result["blocking_errors"])
