"""Deterministic tests for the emergency spillway plan-check verifier."""

import json
import math
import zipfile
from pathlib import Path

import pytest

from harness.domain_verifiers.verifier_emergency_spillway_check import (
    C_WEIR_SI,
    C_WEIR_US,
    CMS_PER_CFS,
    G_FT_S2,
    MANNING_K_SI,
    MANNING_K_US,
    M_PER_FT,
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


def _us_g1_report(
    *,
    coefficient=None,
    manning_k=None,
    capacity=None,
    velocity=None,
    k_a: float = 0.10,
    **basis_overrides,
) -> tuple[dict, str]:
    basis = {
        "unit_system": "US",
        "weir_length": 50.0,
        "static_head": 2.0,
        "approach_velocity": 0.0,
        "include_approach_head": True,
        "head_datum": "crest",
        "discharge_coefficient": coefficient,
        "k_a": k_a,
        "n_piers": 0,
        "k_p": 0.01,
        "bottom_width": 20.0,
        "depth": 3.0,
        "side_slope": 3.0,
        "manning_n": 0.030,
        "bed_slope": 0.005,
        "manning_k": manning_k,
        "side_slope_basis": "H:V",
        "v_allowable": 8.0,
        "dam_crest_elev": 100.0,
        "max_wse_elev": 99.0,
        "spillway_crest_elev": 97.0,
        "elevation_units": "ft",
    }
    basis.update(basis_overrides)
    q = weir_discharge(
        basis["weir_length"],
        basis["static_head"],
        "US",
        coefficient if coefficient is not None else C_WEIR_US,
        k_a=basis["k_a"],
        n_piers=basis["n_piers"],
        k_p=basis["k_p"],
    )
    hydraulic = exit_channel_hydraulics(
        basis["bottom_width"],
        basis["depth"],
        basis["side_slope"],
        basis["manning_n"],
        basis["bed_slope"],
        "US",
        manning_k,
    )
    report = {
        "design_discharge_cfs": q,
        "spillway_capacity_cfs": q if capacity is None else capacity,
        "residual_freeboard_ft": 1.0,
        "exit_velocity_fps": hydraulic["velocity"] if velocity is None else velocity,
        "discharge_basis": "routed_outflow",
        "max_wse_basis": "routed_maximum",
        "hydraulic_basis": basis,
    }
    message = f"Emergency spillway capacity {report['spillway_capacity_cfs']:.3f} cfs with 1.0 ft residual freeboard."
    return report, message


def _write_g1_tree(root: Path, report: dict, message: str) -> None:
    _populate_valid_tree(root)
    (root / "app" / "output" / "spillway_check.json").write_text(json.dumps(report), encoding="utf-8")


def test_g1_rejects_si_weir_coefficient_and_si_manning_k_in_us(tmp_path: Path):
    coeff_root = tmp_path / "coeff"
    report, message = _us_g1_report(coefficient=1.70)
    _write_g1_tree(coeff_root, report, message)
    coeff_res = verify_deliverables(coeff_root, final_message=message)
    assert coeff_res["passed"] is False
    assert any("coefficient" in item.lower() or "weir" in item.lower() for item in coeff_res["blocking_errors"])

    k_root = tmp_path / "manning_k"
    report_k, message_k = _us_g1_report(manning_k=1.0)
    _write_g1_tree(k_root, report_k, message_k)
    k_res = verify_deliverables(k_root, final_message=message_k)
    assert k_res["passed"] is False
    assert any("manning" in item.lower() for item in k_res["blocking_errors"])


def test_g1_rejects_vh_sideslope_datum_omitted_approach_and_nonfinite(tmp_path: Path):
    vh_root = tmp_path / "vh"
    report_vh, msg_vh = _us_g1_report(side_slope_basis="V:H")
    _write_g1_tree(vh_root, report_vh, msg_vh)
    assert verify_deliverables(vh_root, final_message=msg_vh)["passed"] is False

    datum_root = tmp_path / "datum"
    report_datum, msg_datum = _us_g1_report(head_datum="invert")
    _write_g1_tree(datum_root, report_datum, msg_datum)
    assert verify_deliverables(datum_root, final_message=msg_datum)["passed"] is False

    app_root = tmp_path / "approach"
    report_app, msg_app = _us_g1_report(static_head=1.0, approach_velocity=6.0, include_approach_head=False)
    _write_g1_tree(app_root, report_app, msg_app)
    assert verify_deliverables(app_root, final_message=msg_app)["passed"] is False

    mismatch_root = tmp_path / "mismatch"
    report_mis, msg_mis = _us_g1_report(capacity=999.0)
    _write_g1_tree(mismatch_root, report_mis, msg_mis)
    assert verify_deliverables(mismatch_root, final_message=msg_mis)["passed"] is False

    # Non-finite JSON constants, non-UTF-8 report, and non-finite final_message are rejected cleanly.
    nan_root = tmp_path / "nan_json"
    _populate_valid_tree(nan_root)
    (nan_root / "app" / "output" / "spillway_check.json").write_text(
        '{"design_discharge_cfs": 400, "spillway_capacity_cfs": NaN, "residual_freeboard_ft": 1.5, '
        '"exit_velocity_fps": 5.8, "discharge_basis": "routed_outflow", "max_wse_basis": "routed_maximum"}',
        encoding="utf-8",
    )
    assert verify_deliverables(nan_root, final_message="Spillway capacity 400 cfs.")["passed"] is False

    utf8_root = tmp_path / "bad_utf8"
    _populate_valid_tree(utf8_root)
    (utf8_root / "app" / "output" / "spillway_check.json").write_bytes(b"\xff\xfe\xfd")
    assert verify_deliverables(utf8_root, final_message="Spillway capacity 400 cfs.")["passed"] is False

    assert verify_deliverables(tmp_path / "coeff_msg", final_message="spillway cfs=nan")["passed"] is False
    assert check_broad_crested_weir_capacity(float("nan"), 2.0, 100.0).passed is False
    assert check_exit_channel_manning(20.0, 2.0, 3.0, 0.03, 0.01, float("inf"), 8.0).passed is False
    assert check_residual_freeboard(100.0, 99.0, float("nan")).passed is False


def test_g1_passes_us_si_zero_contraction_and_zip_filesystem(tmp_path: Path):
    us_root = tmp_path / "us_ok"
    report_us, msg_us = _us_g1_report(k_a=0.0)
    assert report_us["residual_freeboard_ft"] == 1.0
    assert report_us["spillway_capacity_cfs"] == pytest.approx(
        weir_discharge(50.0, 2.0, "US", C_WEIR_US, k_a=0.0)
    )
    _write_g1_tree(us_root, report_us, msg_us)
    us_res = verify_deliverables(us_root, final_message=msg_us)
    assert us_res["passed"] is True
    assert us_res["blocking_errors"] == []

    # SI section reported in cfs/fps/ft must pass without double-converting required_discharge.
    si_root = tmp_path / "si_ok"
    q_cms = weir_discharge(15.0, 0.60, "SI", C_WEIR_SI, k_a=0.10)
    hydraulic = exit_channel_hydraulics(6.0, 0.90, 3.0, 0.030, 0.005, "SI", MANNING_K_SI)
    si_report = {
        "design_discharge_cfs": q_cms / CMS_PER_CFS,
        "spillway_capacity_cfs": q_cms / CMS_PER_CFS,
        "residual_freeboard_ft": 1.0,
        "exit_velocity_fps": hydraulic["velocity"] / M_PER_FT,
        "discharge_basis": "routed_outflow",
        "max_wse_basis": "routed_maximum",
        "hydraulic_basis": {
            "unit_system": "SI",
            "weir_length": 15.0,
            "static_head": 0.60,
            "approach_velocity": 0.0,
            "include_approach_head": True,
            "head_datum": "crest",
            "discharge_coefficient": C_WEIR_SI,
            "k_a": 0.10,
            "n_piers": 0,
            "k_p": 0.01,
            "bottom_width": 6.0,
            "depth": 0.90,
            "side_slope": 3.0,
            "manning_n": 0.030,
            "bed_slope": 0.005,
            "manning_k": MANNING_K_SI,
            "side_slope_basis": "H:V",
            "v_allowable": 3.0,
            "dam_crest_elev": 30.48,
            "max_wse_elev": 30.1752,
            "spillway_crest_elev": 29.5656,
            "elevation_units": "m",
        },
    }
    si_msg = f"Spillway capacity {si_report['spillway_capacity_cfs']:.3f} cfs and residual freeboard 1.0 ft."
    _write_g1_tree(si_root, si_report, si_msg)
    si_res = verify_deliverables(si_root, final_message=si_msg)
    assert si_res["passed"] is True
    assert si_res["score_estimate"] == pytest.approx(1.0)

    # ZIP-contained /filesystem/ passes when on-disk filesystem directory is absent.
    zip_root = tmp_path / "zip_fs"
    _write_g1_tree(zip_root, report_us, msg_us)
    for item in (zip_root / "filesystem").iterdir():
        item.unlink()
    (zip_root / "filesystem").rmdir()
    with zipfile.ZipFile(zip_root / "submission.zip", "w") as archive:
        archive.writestr("filesystem/C-501_emergency_spillway.txt", "Emergency spillway plan and profile.")
    zip_res = verify_deliverables(zip_root, final_message=msg_us)
    assert zip_res["passed"] is True
