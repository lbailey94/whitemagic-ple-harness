"""Deterministic pytest suite for the Division 26 Army-facility verifier."""

import json
import zipfile
from pathlib import Path

import pytest

from harness.domain_verifiers.verifier_division_26_specifications import (
    AMPACITY_CU_75C,
    AMPACITY_CU_90C,
    BRANCH_VD_LIMIT_PERCENT,
    CONTINUOUS_FACTOR,
    K_ALUMINUM_OHM_CMIL_PER_FT,
    K_COPPER_OHM_CMIL_PER_FT,
    REQUIRED_ZIP_MEMBERS,
    TASK_SPEC,
    allowable_ampacity_cu,
    check_ampacity,
    check_branch_voltage_drop,
    check_ocpd,
    required_conductor_ampacity,
    verify_deliverables,
    voltage_drop_volts,
)


def test_task_spec_identity_and_traps():
    assert TASK_SPEC["id"] == "division-26-specifications"
    assert TASK_SPEC["grading"] == "checks"
    assert TASK_SPEC["domain"] == "Electrical engineering"
    assert len(TASK_SPEC["governing_standards"]) >= 6
    assert len(TASK_SPEC["fatal_traps"]) >= 6
    assert TASK_SPEC["deliverables"][0].endswith("submission.zip")
    assert "NFPA 70" in TASK_SPEC["governing_standards"][0]


def test_voltage_drop_nominal_branch_passes():
    # 15 A, 60 ft, 10 AWG = 10380 cmil, copper, 120 V single-phase.
    # VD = 2 * 12.9 * 15 * 60 / 10380 = 2.236994 V = 1.864162%.
    result = check_branch_voltage_drop(15, 60, 10380, 120)
    expected_v = 2.0 * K_COPPER_OHM_CMIL_PER_FT * 15 * 60 / 10380
    assert result.passed is True
    assert result.severity == "info"
    assert result.expected == BRANCH_VD_LIMIT_PERCENT
    assert result.measured == pytest.approx(expected_v / 120.0 * 100.0)
    assert result.measured < 3.0


def test_voltage_drop_exceeds_three_percent_branch_limit():
    # 20 A, 100 ft, 12 AWG = 6530 cmil. VD = 7.901991 V = 6.584992%.
    result = check_branch_voltage_drop(20, 100, 6530, 120)
    assert result.passed is False
    assert result.severity == "fatal"
    assert result.measured == pytest.approx(2.0 * 12.9 * 20 * 100 / 6530 / 120.0 * 100.0)
    assert result.measured > 5.0


def test_three_phase_drop_is_sqrt3_over_two_of_single_phase():
    single = voltage_drop_volts(40, 150, 41740, phases=1, material="copper")
    three = voltage_drop_volts(40, 150, 41740, phases=3, material="copper")
    assert three == pytest.approx(single * (3.0 ** 0.5) / 2.0)
    assert three < single


def test_aluminum_drop_uses_higher_k_than_copper():
    copper = voltage_drop_volts(30, 200, 66360, material="copper")
    aluminum = voltage_drop_volts(30, 200, 66360, material="aluminum")
    assert aluminum / copper == pytest.approx(K_ALUMINUM_OHM_CMIL_PER_FT / K_COPPER_OHM_CMIL_PER_FT)
    assert aluminum > copper


def test_meter_length_matches_feet_and_bad_unit_is_fatal():
    in_feet = voltage_drop_volts(15, 60, 10380, length_unit="ft")
    in_meters = voltage_drop_volts(15, 18.288, 10380, length_unit="m")
    assert in_meters == pytest.approx(in_feet, rel=1e-6)
    trapped = check_branch_voltage_drop(15, 60, 10380, 120, length_unit="meters")
    assert trapped.passed is False
    assert trapped.severity == "fatal"
    assert trapped.measured == -1.0
    assert "length_unit" in trapped.message


def test_ampacity_nominal_pass_and_bundled_ambient_fail():
    # 10 AWG, 3 CCC, 30 C: min(40, 35) = 35 A. 24 A continuous requires 30 A.
    passing = check_ampacity(10, 3, 30, 24, 0)
    assert passing.passed is True
    assert passing.measured == pytest.approx(35.0)
    assert passing.expected == pytest.approx(24 * CONTINUOUS_FACTOR)
    # 12 AWG, 6 CCC at 80%, 40 C at 0.91: 30 * 0.8 * 0.91 = 21.84 A, cap 25 A.
    # 20 A continuous requires 25 A, so the derated conductor fails.
    failing = check_ampacity(12, 6, 40, 20, 0)
    assert failing.passed is False
    assert failing.measured == pytest.approx(AMPACITY_CU_90C[12] * 0.80 * 0.91)
    assert failing.measured < AMPACITY_CU_75C[12]
    assert failing.expected == pytest.approx(25.0)


def test_termination_cap_and_ocpd_continuous_factor():
    # 4 CCC would derate 10 AWG 90 C from 40 A to 32 A, but the 75 C cap is 35 A,
    # so three or fewer conductors stay at the 35 A termination limit.
    assert allowable_ampacity_cu(10, 3, 30) == pytest.approx(35.0)
    assert allowable_ampacity_cu(10, 4, 30) == pytest.approx(32.0)
    covered = check_ocpd(16, 0, 20)
    assert covered.passed is True
    assert covered.expected == pytest.approx(20.0)
    forgot_125 = check_ocpd(20, 0, 20)
    assert forgot_125.passed is False
    assert forgot_125.expected == pytest.approx(required_conductor_ampacity(20, 0))
    assert forgot_125.expected == pytest.approx(25.0)
    not_standard = check_ocpd(16, 0, 19)
    assert not_standard.passed is False
    mixed = check_ocpd(16, 10, 30)
    assert mixed.passed is True
    assert mixed.expected == pytest.approx(1.25 * 16 + 10)


def _deliverable_path(root: Path) -> Path:
    return root / TASK_SPEC["deliverables"][0].lstrip("/")


def _write_submission(path: Path, interior: str | None = None, calcs: dict | None = None, short: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    common = "UFGS 26 05 00 common work results for Army electrical systems per UFC 3-501-01."
    if interior is None:
        interior = "UFGS 26 20 00 interior distribution shall comply with NFPA 70 and UFC 3-520-01."
    generator = "Diesel generator set per NFPA 110 and UFGS 26 32 13 for the facility emergency loads."
    if short:
        common = "too short"
    if calcs is None:
        calcs = {"voltage_drop_percent": 1.86, "allowable_ampacity_a": 35, "ocpd_a": 20}
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(REQUIRED_ZIP_MEMBERS[0], common)
        archive.writestr(REQUIRED_ZIP_MEMBERS[1], interior)
        archive.writestr(REQUIRED_ZIP_MEMBERS[2], generator)
        archive.writestr(REQUIRED_ZIP_MEMBERS[3], json.dumps(calcs))


def test_deliverable_package_passes(tmp_path: Path):
    path = _deliverable_path(tmp_path)
    _write_submission(path)
    report = verify_deliverables(tmp_path, final_message="")
    assert report["passed"] is True
    assert report["blocking_errors"] == []
    assert report["score_estimate"] == pytest.approx(1.0)
    names = {item["name"] for item in report["checks"]}
    assert "spec_cites_nec" in names
    assert "calc_voltage_drop_percent" in names
    assert "calc_allowable_ampacity_a" in names
    assert "calc_ocpd_a" in names


def test_missing_empty_and_trap_packages_fail(tmp_path: Path):
    missing = verify_deliverables(tmp_path)
    assert missing["passed"] is False
    assert any("missing deliverable" in item for item in missing["blocking_errors"])

    empty_path = _deliverable_path(tmp_path)
    empty_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(empty_path, "w") as archive:
        archive.writestr("readme.txt", "placeholder only")
    empty = verify_deliverables(tmp_path)
    assert empty["passed"] is False
    assert any("missing zip members" in item for item in empty["blocking_errors"])

    corrupt_path = _deliverable_path(tmp_path)
    corrupt_path.write_bytes(b"this is not a zip archive")
    corrupt = verify_deliverables(tmp_path)
    assert corrupt["passed"] is False
    assert any("not a zip" in item for item in corrupt["blocking_errors"])

    _write_submission(
        _deliverable_path(tmp_path),
        interior="Interior distribution section without the required electrical code citation here.",
        calcs={"voltage_drop_percent": 0, "allowable_ampacity_a": 35, "ocpd_a": 20},
    )
    trapped = verify_deliverables(tmp_path)
    assert trapped["passed"] is False
    assert any("NFPA 70" in item or "NEC" in item for item in trapped["blocking_errors"])
    assert any("voltage_drop_percent" in item for item in trapped["blocking_errors"])

    _write_submission(_deliverable_path(tmp_path), short=True)
    short = verify_deliverables(tmp_path)
    assert short["passed"] is False
    assert any("too short" in item for item in short["blocking_errors"])
