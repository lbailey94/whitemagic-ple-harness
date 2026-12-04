import math
import zipfile
from pathlib import Path

import pytest

from harness.domain_verifiers.verifier_mv_conveyance_study import (
    TASK_SPEC,
    check_cable_voltage_class,
    check_feeder_ampacity,
    check_feeder_voltage_drop_percent,
    check_system_voltage_basis,
    check_three_phase_demand_current,
    feeder_voltage_drop_percent,
    minimum_cable_class_kv,
    three_phase_current_a,
    verify_deliverables,
)


def test_task_spec_metadata():
    assert TASK_SPEC['id'] == 'mv-conveyance-study'
    assert TASK_SPEC['domain'] == 'Electrical engineering'
    assert TASK_SPEC['grading'] == 'checks'
    assert len(TASK_SPEC['governing_standards']) >= 5
    assert len(TASK_SPEC['fatal_traps']) >= 6
    assert TASK_SPEC['deliverables'][0].endswith('output/submission.zip')


def test_demand_current_nominal_5000_kva():
    v_ll = 13800.0
    kva = 5000.0
    expected = kva * 1000.0 / (math.sqrt(3.0) * v_ll)
    assert three_phase_current_a(kva, v_ll) == pytest.approx(expected)
    result = check_three_phase_demand_current(kva, v_ll, expected)
    assert result.passed
    assert result.measured == pytest.approx(expected)
    assert result.expected == pytest.approx(209.184655, rel=1e-5)


def test_demand_current_single_phase_formula_fails():
    v_ll = 13800.0
    kva = 5000.0
    wrong = kva * 1000.0 / v_ll
    result = check_three_phase_demand_current(kva, v_ll, wrong)
    assert not result.passed
    assert result.severity == 'critical'
    assert 'single-phase' in result.message
    assert result.measured == pytest.approx(wrong)
    assert result.expected == pytest.approx(three_phase_current_a(kva, v_ll))


def test_voltage_basis_unit_traps():
    ok_v = check_system_voltage_basis(13800, 'V')
    ok_kv = check_system_voltage_basis(13.8, 'kV')
    as_volts = check_system_voltage_basis(13.8, 'V')
    as_kilovolts = check_system_voltage_basis(13800, 'kV')
    assert ok_v.passed and ok_kv.passed
    assert ok_v.measured == pytest.approx(13800)
    assert not as_volts.passed
    assert not as_kilovolts.passed


def test_voltage_drop_nominal_pass_and_formula():
    kwargs = dict(
        current_a=200.0,
        v_ll_v=13800.0,
        r_ohm_per_kft=0.10,
        x_ohm_per_kft=0.08,
        pf=0.9,
        length_kft=0.5,
    )
    sin_phi = math.sqrt(1.0 - 0.81)
    z_eff = 0.10 * 0.9 + 0.08 * sin_phi
    expected_pct = 100.0 * math.sqrt(3.0) * 200.0 * z_eff * 0.5 / 13800.0
    assert feeder_voltage_drop_percent(**kwargs) == pytest.approx(expected_pct)
    result = check_feeder_voltage_drop_percent(**kwargs, limit_percent=3.0)
    assert result.passed
    assert result.measured == pytest.approx(expected_pct)
    assert result.measured < 3.0


def test_voltage_drop_over_limit_and_volt_unit_trap():
    long_run = check_feeder_voltage_drop_percent(
        current_a=200.0,
        v_ll_v=13800.0,
        r_ohm_per_kft=0.10,
        x_ohm_per_kft=0.08,
        pf=0.9,
        length_kft=25.0,
        limit_percent=3.0,
    )
    assert not long_run.passed
    assert long_run.measured == pytest.approx(long_run.measured)
    assert long_run.measured > 3.0
    assert long_run.expected == pytest.approx(3.0)
    trapped = check_feeder_voltage_drop_percent(
        current_a=200.0,
        v_ll_v=13.8,
        r_ohm_per_kft=0.10,
        x_ohm_per_kft=0.08,
        pf=0.9,
        length_kft=0.5,
    )
    assert not trapped.passed
    assert '13800' in trapped.message


def test_ampacity_pass_and_boundary_fail():
    passing = check_feeder_ampacity(300.0, 500.0, 0.90, 0.88)
    assert passing.passed
    assert passing.measured == pytest.approx(500.0 * 0.90 * 0.88)
    assert passing.expected == pytest.approx(375.0)
    failing = check_feeder_ampacity(300.0, 420.0, 0.90, 0.80)
    assert not failing.passed
    assert failing.measured == pytest.approx(302.4)
    assert failing.expected == pytest.approx(375.0)


def test_ampacity_derate_and_continuous_factor_traps():
    degrees = check_feeder_ampacity(100.0, 400.0, 75.0, 0.8)
    percent = check_feeder_ampacity(100.0, 400.0, 0.9, 80.0)
    shaved = check_feeder_ampacity(100.0, 400.0, 1.0, 1.0, continuous_factor=0.8)
    assert not degrees.passed
    assert not percent.passed
    assert not shaved.passed
    assert 'per-unit' in degrees.message
    assert '125%' in shaved.message


def test_cable_class_13_8_kv_and_boundary():
    assert minimum_cable_class_kv(13.8) == 15.0
    assert check_cable_voltage_class(13.8, 15.0).passed
    assert check_cable_voltage_class(13.8, 25.0).passed
    low = check_cable_voltage_class(13.8, 8.0)
    five = check_cable_voltage_class(13.8, 5.0)
    assert not low.passed and not five.passed
    assert low.expected == pytest.approx(15.0)
    assert check_cable_voltage_class(15.0, 15.0).passed
    assert not check_cable_voltage_class(15.01, 15.0).passed
    assert minimum_cable_class_kv(15.01) == 25.0


def test_negative_load_and_pf_raise():
    with pytest.raises(ValueError):
        three_phase_current_a(-1.0, 13800.0)
    with pytest.raises(ValueError):
        feeder_voltage_drop_percent(10.0, 13800.0, 0.1, 0.1, 1.2, 0.2)


def _write_study(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('conveyance_study.csv', text)


def test_deliverable_zip_pass(tmp_path: Path):
    zp = tmp_path / 'output' / 'submission.zip'
    _write_study(
        zp,
        'system_kv_ll,13.8\nvoltage_drop_percent,1.2\nampacity_a,396\n',
    )
    report = verify_deliverables(tmp_path, final_message='')
    assert report['passed'] is True
    assert report['score_estimate'] == pytest.approx(1.0)
    assert report['blocking_errors'] == []


def test_deliverable_missing_corrupt_and_narrative(tmp_path: Path):
    missing = verify_deliverables(tmp_path, final_message='The 13.8 kV voltage drop is fine.')
    assert missing['passed'] is False
    assert any('submission.zip' in msg for msg in missing['blocking_errors'])
    bad = tmp_path / 'output' / 'submission.zip'
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(b'not-a-zip')
    corrupt = verify_deliverables(tmp_path)
    assert corrupt['passed'] is False
    assert any('valid zip' in msg for msg in corrupt['blocking_errors'])
    empty = tmp_path / 'empty_case'
    _write_study(empty / 'output' / 'submission.zip', 'feeder,ok\n')
    thin = verify_deliverables(empty)
    assert thin['passed'] is False
    assert any('13.8' in msg for msg in thin['blocking_errors'])
