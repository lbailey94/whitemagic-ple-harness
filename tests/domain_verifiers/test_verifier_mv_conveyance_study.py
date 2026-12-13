import json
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
from tests.test_deliverables_v22 import _make_minimal_xlsx_bytes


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


def _mv_body(**overrides: float) -> str:
    i_5000 = 5000.0 * 1000.0 / (math.sqrt(3.0) * 13800.0)
    sin_phi = math.sqrt(1.0 - 0.81)
    z_eff = 0.05 * 0.9 + 0.04 * sin_phi
    vd = 100.0 * math.sqrt(3.0) * i_5000 * z_eff * 0.4 / 13800.0
    fields = {
        'load_kva': 5000.0,
        'system_kv': 13.8,
        'current_a': i_5000,
        'cable_class_kv': 15.0,
        'installed_cost': 250000.0,
        'continuous_load_a': 200.0,
        'table_ampacity_a': 320.0,
        'temp_correction': 0.91,
        'grouping_factor': 0.86,
        'r_ohm_per_kft': 0.05,
        'x_ohm_per_kft': 0.04,
        'pf': 0.9,
        'length_kft': 0.4,
        'voltage_drop_percent': vd,
    }
    fields.update(overrides)
    return ''.join(f'{key},{value}\n' for key, value in fields.items())


def test_nonfinite_and_nonstandard_inputs_rejected():
    with pytest.raises(ValueError):
        three_phase_current_a(math.inf, 13800.0)
    with pytest.raises(ValueError):
        feeder_voltage_drop_percent(100.0, 13800.0, 0.05, 0.04, 0.9, math.nan)
    with pytest.raises(ValueError):
        minimum_cable_class_kv(math.inf)

    assert check_three_phase_demand_current(5000.0, 13800.0, math.inf).passed is False
    assert check_system_voltage_basis(math.nan, 'kV').passed is False
    assert check_feeder_voltage_drop_percent(100.0, 13800.0, 0.05, 0.04, 0.9, math.inf).passed is False
    assert check_feeder_ampacity(200.0, math.inf, 1.0, 1.0).passed is False
    assert check_cable_voltage_class(13.8, math.inf).passed is False
    assert check_cable_voltage_class(13.8, 14.0).passed is False


def test_demand_current_rejects_one_decade_low_1380v():
    wrong_i = 5000.0 * 1000.0 / (math.sqrt(3.0) * 1380.0)
    res = check_three_phase_demand_current(5000.0, 1380.0, wrong_i)
    assert res.passed is False
    assert '13800' in res.message


def test_mv_keyword_stub_with_single_phase_and_inf_cost_fails(tmp_path: Path):
    text = _mv_body(
        current_a=5000.0 * 1000.0 / 13800.0,
        cable_class_kv=8.0,
        installed_cost=math.inf,
    )
    _write_study(tmp_path / 'output' / 'submission.zip', text + 'voltage drop\nampacity\n13.8\n')
    report = verify_deliverables(tmp_path)
    assert report['passed'] is False
    assert 0.0 < report['score_estimate'] < 1.0
    assert report['blocking_errors']


def test_mv_1380_volt_basis_and_dropped_sqrt3_fail(tmp_path: Path):
    wrong_i = 5000.0 * 1000.0 / 1380.0
    computed = feeder_voltage_drop_percent(wrong_i, 1380.0, 0.05, 0.04, 0.9, 0.4)
    text = (
        'load_kva,5000\nv_ll_v,1380\ncurrent_a,%.8f\ncable_class_kv,15\n'
        'installed_cost,1000\ncontinuous_load_a,200\ntable_ampacity_a,400\n'
        'temp_correction,1\ngrouping_factor,1\nr_ohm_per_kft,0.05\n'
        'x_ohm_per_kft,0.04\npf,0.9\nlength_kft,0.4\nvoltage_drop_percent,%.8f\n'
        % (wrong_i, computed / math.sqrt(3.0))
    )
    _write_study(tmp_path / 'output' / 'submission.zip', text)
    report = verify_deliverables(tmp_path)
    assert report['passed'] is False
    assert any('sqrt(3)' in err for err in report['blocking_errors'])


def test_mv_table_310_16_null_bytes_and_bad_json_fail(tmp_path: Path):
    _write_study(
        tmp_path / 't310' / 'output' / 'submission.zip',
        'system_kv_ll,13.8\nvoltage_drop_percent,1.2\nampacity_a,396\n# based on NEC Table 310.16 THHN\n',
    )
    assert verify_deliverables(tmp_path / 't310')['passed'] is False

    zp_bin = tmp_path / 'bin' / 'output' / 'submission.zip'
    zp_bin.parent.mkdir(parents=True)
    with zipfile.ZipFile(zp_bin, 'w') as archive:
        archive.writestr('conveyance_study.csv', b'system_kv_ll,13.8\x00ampacity\n')
    assert verify_deliverables(tmp_path / 'bin')['passed'] is False

    zp_json = tmp_path / 'badjson' / 'output' / 'submission.zip'
    zp_json.parent.mkdir(parents=True)
    with zipfile.ZipFile(zp_json, 'w') as archive:
        archive.writestr('study.json', '{"system_kv": 13.8, "installed_cost": Infinity, "ampacity": 396}')
    assert verify_deliverables(tmp_path / 'badjson')['passed'] is False


def test_mv_consistent_study_13800v_and_xlsx_pass(tmp_path: Path):
    _write_study(tmp_path / 'ok' / 'output' / 'submission.zip', _mv_body())
    report = verify_deliverables(tmp_path / 'ok')
    assert report['passed'] is True
    assert report['blocking_errors'] == []

    text_13800v = _mv_body().replace('system_kv,13.8\n', 'v_ll_v,13800\n') + '13800 V conveyance ampacity\n'
    _write_study(tmp_path / 'v13800' / 'output' / 'submission.zip', text_13800v)
    assert verify_deliverables(tmp_path / 'v13800')['passed'] is True

    xlsx_ok = _make_minimal_xlsx_bytes({
        'Summary': [['Metric', 'Value'], ['system_kv_ll', 13.8], ['ampacity_a', 396.0], ['voltage_drop_percent', 1.2], ['installed_cost', 150000.0]],
    })
    zp_xlsx = tmp_path / 'xlsx_ok' / 'output' / 'submission.zip'
    zp_xlsx.parent.mkdir(parents=True)
    with zipfile.ZipFile(zp_xlsx, 'w') as archive:
        archive.writestr('conveyance.xlsx', xlsx_ok)
    assert verify_deliverables(tmp_path / 'xlsx_ok')['passed'] is True

    xlsx_inf = _make_minimal_xlsx_bytes({
        'Summary': [['Metric', 'TotalCost'], ['13.8 kV ampacity', 'inf']],
    })
    zp_xlsx_bad = tmp_path / 'xlsx_bad' / 'output' / 'submission.zip'
    zp_xlsx_bad.parent.mkdir(parents=True)
    with zipfile.ZipFile(zp_xlsx_bad, 'w') as archive:
        archive.writestr('conveyance.xlsx', xlsx_inf)
    assert verify_deliverables(tmp_path / 'xlsx_bad')['passed'] is False


def test_mv_equality_boundaries_pass(tmp_path: Path):
    current = 200.0
    z_eff = 414.0 / (current * math.sqrt(3.0))
    load_kva = current * math.sqrt(3.0) * 13800.0 / 1000.0
    text = _mv_body(
        load_kva=load_kva,
        current_a=current,
        continuous_load_a=200.0,
        table_ampacity_a=250.0,
        temp_correction=1.0,
        grouping_factor=1.0,
        r_ohm_per_kft=z_eff,
        x_ohm_per_kft=0.0,
        pf=1.0,
        length_kft=1.0,
        voltage_drop_percent=3.0,
        cable_class_kv=15.0,
        installed_cost=1.0,
    )
    _write_study(tmp_path / 'output' / 'submission.zip', text)
    assert verify_deliverables(tmp_path)['passed'] is True
