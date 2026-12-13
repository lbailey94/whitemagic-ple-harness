"""Deterministic pytest suite for the Division 26 Army-facility verifier."""

import json
import math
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


def _g1_basis(**overrides) -> dict:
    data = {
        "phases": 3,
        "material": "copper",
        "length_unit": "ft",
        "current_a": 40.0,
        "one_way_length": 150.0,
        "circular_mils": 41740.0,
        "source_voltage_v": 480.0,
        "circuit_role": "branch",
        "awg": 10,
        "n_ccc": 3,
        "ambient_c": 30.0,
        "continuous_a": 16.0,
        "noncontinuous_a": 0.0,
        "ocpd_a": 20,
    }
    data.update(overrides)
    drop = voltage_drop_volts(
        data["current_a"],
        data["one_way_length"],
        data["circular_mils"],
        data["phases"],
        data["material"],
        data["length_unit"],
    )
    data["voltage_drop_percent"] = drop / data["source_voltage_v"] * 100.0
    if data["material"] == "copper":
        data["allowable_ampacity_a"] = allowable_ampacity_cu(
            int(data["awg"]),
            int(data["n_ccc"]),
            data["ambient_c"],
        )
    else:
        data["allowable_ampacity_a"] = required_conductor_ampacity(
            data["continuous_a"],
            data["noncontinuous_a"],
        )
    return data


def test_g1_rejects_single_phase_multiplier_and_branch_over_limit(tmp_path: Path):
    data = _g1_basis()
    wrong = 2.0 * 12.9 * data["current_a"] * data["one_way_length"] / data["circular_mils"]
    data["voltage_drop_percent"] = wrong / data["source_voltage_v"] * 100.0
    _write_submission(_deliverable_path(tmp_path), calcs=data)
    report = verify_deliverables(tmp_path)
    assert report["passed"] is False
    assert any("voltage" in item.lower() or "phase" in item.lower() for item in report["blocking_errors"])

    # Branch drop above 3% (even if under 5% total limit) must fail.
    branch_over = _g1_basis(phases=1, source_voltage_v=120.0, current_a=20.0, one_way_length=150.0, circular_mils=16510.0)
    assert 3.0 < branch_over["voltage_drop_percent"] < 5.0
    _write_submission(_deliverable_path(tmp_path), calcs=branch_over)
    branch_report = verify_deliverables(tmp_path)
    assert branch_report["passed"] is False


def test_g1_rejects_copper_k_on_aluminum_and_ampacity_ocpd_traps(tmp_path: Path):
    data = _g1_basis(
        material="aluminum",
        phases=1,
        source_voltage_v=120.0,
        one_way_length=80.0,
        current_a=20.0,
        circular_mils=10380.0,
    )
    copper_k = 2.0 * 12.9 * data["current_a"] * data["one_way_length"] / data["circular_mils"]
    data["voltage_drop_percent"] = copper_k / data["source_voltage_v"] * 100.0
    _write_submission(_deliverable_path(tmp_path), calcs=data)
    aluminum = verify_deliverables(tmp_path)
    assert aluminum["passed"] is False

    # Bundled + ambient derated 12 AWG copper is 21.84 A, not 25 A (75 C column).
    bad_amp = _g1_basis(awg=12, n_ccc=6, ambient_c=40.0, continuous_a=16.0, ocpd_a=20)
    bad_amp["allowable_ampacity_a"] = 25.0
    _write_submission(_deliverable_path(tmp_path), calcs=bad_amp)
    assert verify_deliverables(tmp_path)["passed"] is False

    # 100% continuous sizing (20 A OCPD for 20 A continuous) omits 125% factor.
    bad_ocpd = _g1_basis(continuous_a=20.0, ocpd_a=20)
    _write_submission(_deliverable_path(tmp_path), calcs=bad_ocpd)
    assert verify_deliverables(tmp_path)["passed"] is False

    # Stub 1/1/1 with non-standard OCPD must fail even without basis keys.
    _write_submission(
        _deliverable_path(tmp_path),
        calcs={"voltage_drop_percent": 1, "allowable_ampacity_a": 1, "ocpd_a": 1},
    )
    assert verify_deliverables(tmp_path)["passed"] is False


def test_g1_rejects_nonfinite_necessary_substring_and_nonutf8_zip(tmp_path: Path):
    # Raw NaN/Infinity JSON constant rejected.
    path = _deliverable_path(tmp_path)
    _write_submission(path)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(REQUIRED_ZIP_MEMBERS[0], "UFGS 26 05 00 common work results for Army electrical systems per UFC 3-501-01.")
        archive.writestr(REQUIRED_ZIP_MEMBERS[1], "NECESSARY interior distribution practices only without code citation.")
        archive.writestr(REQUIRED_ZIP_MEMBERS[2], "Diesel generator set per NFPA 110 and UFGS 26 32 13 for facility emergency loads.")
        archive.writestr(REQUIRED_ZIP_MEMBERS[3], '{"voltage_drop_percent": Infinity, "allowable_ampacity_a": 35, "ocpd_a": 20}')
    res = verify_deliverables(tmp_path)
    assert res["passed"] is False
    assert any("NFPA 70" in item or "NEC" in item for item in res["blocking_errors"])
    assert any("JSON" in item or "finite" in item for item in res["blocking_errors"])

    # Non-UTF-8 bytes must produce a fatal check instead of raising UnicodeDecodeError.
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(REQUIRED_ZIP_MEMBERS[0], "UFGS 26 05 00 common work results for Army electrical systems per UFC 3-501-01.")
        archive.writestr(REQUIRED_ZIP_MEMBERS[1], b"\xff\xfe\xfd invalid utf-8 text")
        archive.writestr(REQUIRED_ZIP_MEMBERS[2], "Diesel generator set per NFPA 110 and UFGS 26 32 13 for facility emergency loads.")
        archive.writestr(REQUIRED_ZIP_MEMBERS[3], json.dumps(_g1_basis()))
    bad_utf8 = verify_deliverables(tmp_path)
    assert bad_utf8["passed"] is False
    assert any("utf-8" in item.lower() for item in bad_utf8["blocking_errors"])

    # Library checks reject non-finite inputs cleanly.
    assert check_branch_voltage_drop(float("inf"), 60, 10380, 120).passed is False
    assert check_branch_voltage_drop(15, 60, 10380, float("inf")).passed is False
    assert check_ampacity(10, 3, float("-inf"), 16, 0).passed is False
    assert check_ocpd(16, 0, float("nan")).passed is False
    with pytest.raises(ValueError):
        voltage_drop_volts(float("nan"), 60, 10380)


def test_g1_passes_three_phase_meter_aluminum_and_exact_ocpd(tmp_path: Path):
    data = _g1_basis()
    assert data["voltage_drop_percent"] < 3.0
    _write_submission(_deliverable_path(tmp_path), calcs=data)
    report = verify_deliverables(tmp_path)
    assert report["passed"] is True
    assert report["blocking_errors"] == []

    # 18.288 m is 60 ft. 16 A continuous requires exactly 20 A. Full code name passes.
    meter_data = _g1_basis(
        phases=1,
        length_unit="m",
        one_way_length=18.288,
        current_a=15.0,
        circular_mils=10380.0,
        source_voltage_v=120.0,
        continuous_a=16.0,
        ocpd_a=20,
    )
    _write_submission(
        _deliverable_path(tmp_path),
        interior="Interior distribution shall follow the National Electrical Code for branch circuits.",
        calcs=meter_data,
    )
    meter_report = verify_deliverables(tmp_path)
    assert meter_report["passed"] is True
    assert meter_report["score_estimate"] == pytest.approx(1.0)

    # Aluminum kcmil feeder without integer AWG key passes when VD and OCPD are valid.
    al_data = _g1_basis(
        material="aluminum",
        circuit_role="feeder",
        phases=3,
        source_voltage_v=480.0,
        one_way_length=200.0,
        current_a=100.0,
        circular_mils=250000.0,
        continuous_a=80.0,
        ocpd_a=100,
    )
    al_data.pop("awg")
    al_data["allowable_ampacity_a"] = 205.0
    _write_submission(_deliverable_path(tmp_path), calcs=al_data)
    al_report = verify_deliverables(tmp_path)
    assert al_report["passed"] is True
