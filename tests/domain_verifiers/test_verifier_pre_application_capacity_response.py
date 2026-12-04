'''Pytest suite for the feeder-capacity pre-application verifier.'''
import math
import zipfile
from pathlib import Path

import pytest

from harness.domain_verifiers.verifier_pre_application_capacity_response import (
    TASK_SPEC,
    adjustment_factor,
    check_ansi_c84_range_a,
    check_conductor_area_units,
    check_derated_ampacity,
    check_equipment_sccr,
    check_feeder_voltage_drop,
    check_nec_215_2_feeder,
    check_spare_feeder_capacity,
    check_three_phase_line_current,
    check_voltage_drop_phase_multiplier,
    k_method_voltage_drop_volts,
    temperature_correction_factor,
    three_phase_line_current_a,
    transformer_symmetrical_fault_amps,
    verify_deliverables,
    voltage_drop_volts,
)


def test_task_spec_identity():
    assert TASK_SPEC['id'] == 'pre-application-capacity-response'
    assert TASK_SPEC['domain'] == 'Electrical engineering'
    assert TASK_SPEC['grading'] == 'rubric'
    assert TASK_SPEC['final_message'] is True
    assert TASK_SPEC['deliverables'] == [
        '/filesystem/',
        '/app/output/',
        '/app/tools/.apps_data/',
    ]
    assert len(TASK_SPEC['governing_standards']) >= 6
    assert len(TASK_SPEC['fatal_traps']) >= 6


def test_three_phase_current_nominal_and_sqrt3_trap():
    expected = three_phase_line_current_a(500.0, 480.0)
    good = check_three_phase_line_current(500.0, 480.0, expected)
    assert good.passed
    assert good.severity == 'info'
    assert math.isclose(expected, 500000.0 / (math.sqrt(3.0) * 480.0))
    wrong = check_three_phase_line_current(500.0, 480.0, 500.0 * 1000.0 / 480.0)
    assert not wrong.passed
    assert wrong.severity == 'fatal'
    assert math.isclose(wrong.expected, expected)


def test_nec_215_2_pass_and_both_failure_legs():
    ok = check_nec_215_2_feeder(400.0, 320.0, 200.0, 50.0)
    assert ok.passed
    assert ok.measured > 0.0
    before = check_nec_215_2_feeder(280.0, 260.0, 200.0, 50.0)
    assert not before.passed
    assert before.severity == 'fatal'
    after = check_nec_215_2_feeder(400.0, 240.0, 200.0, 50.0)
    assert not after.passed
    assert after.severity == 'fatal'


def test_bundling_table_temperature_and_derate_limit():
    assert adjustment_factor(1) == 1.0
    assert adjustment_factor(3) == 1.0
    assert adjustment_factor(4) == 0.80
    assert adjustment_factor(6) == 0.80
    assert adjustment_factor(7) == 0.70
    assert adjustment_factor(9) == 0.70
    assert adjustment_factor(10) == 0.50
    assert adjustment_factor(20) == 0.50
    assert adjustment_factor(21) == 0.45
    assert adjustment_factor(30) == 0.45
    assert adjustment_factor(31) == 0.40
    assert adjustment_factor(40) == 0.40
    assert adjustment_factor(41) == 0.35
    assert math.isclose(temperature_correction_factor(90.0, 40.0), math.sqrt(50.0 / 60.0))
    assert math.isclose(temperature_correction_factor(90.0, 30.0), 1.0)
    at_limit = check_derated_ampacity(300.0, 90.0, 30.0, 6, 240.0)
    assert at_limit.passed
    assert math.isclose(at_limit.measured, 240.0)
    over = check_derated_ampacity(300.0, 90.0, 30.0, 6, 240.1)
    assert not over.passed
    hot = temperature_correction_factor(90.0, 40.0) * adjustment_factor(6) * 300.0
    hot_check = check_derated_ampacity(300.0, 90.0, 40.0, 6, hot)
    assert hot_check.passed
    assert math.isclose(hot_check.measured, hot)


def test_voltage_drop_nominal_boundary_k_method_and_phase_trap():
    nominal = check_feeder_voltage_drop(300.0, 200.0, 0.05, 0.04, 0.9, 480.0)
    assert nominal.passed
    assert nominal.measured < 3.0
    long_run = check_feeder_voltage_drop(300.0, 5000.0, 0.05, 0.04, 0.9, 480.0)
    assert not long_run.passed
    assert long_run.measured > 3.0
    vd_200 = voltage_drop_volts(300.0, 200.0, 0.05, 0.04, 0.9, 3)
    length = 200.0 * (0.03 * 480.0) / vd_200
    edge = check_feeder_voltage_drop(300.0, length, 0.05, 0.04, 0.9, 480.0)
    assert edge.passed
    assert edge.measured <= 3.0 + 1e-6
    copper = k_method_voltage_drop_volts(200.0, 150.0, 250000.0, phases=3, conductor='Cu')
    assert math.isclose(copper, math.sqrt(3.0) * 12.9 * 200.0 * 150.0 / 250000.0)
    aluminum = k_method_voltage_drop_volts(100.0, 100.0, 100000.0, phases=1, conductor='Al')
    assert math.isclose(aluminum, 2.0 * 21.2 * 100.0 * 100.0 / 100000.0)
    correct = voltage_drop_volts(300.0, 200.0, 0.05, 0.04, 0.9, 3)
    single = voltage_drop_volts(300.0, 200.0, 0.05, 0.04, 0.9, 1)
    bad = check_voltage_drop_phase_multiplier(300.0, 200.0, 0.05, 0.04, 0.9, single, 3)
    assert not bad.passed
    assert bad.severity == 'fatal'
    good = check_voltage_drop_phase_multiplier(300.0, 200.0, 0.05, 0.04, 0.9, correct, 3)
    assert good.passed


def test_area_units_fault_spare_capacity_and_voltage_band():
    good_area = check_conductor_area_units(250.0, 'kcmil', 250000.0)
    assert good_area.passed
    assert math.isclose(good_area.expected, 250000.0)
    trap = check_conductor_area_units(250.0, 'kcmil', 250.0)
    assert not trap.passed
    assert trap.severity == 'fatal'
    isc = transformer_symmetrical_fault_amps(1500.0, 480.0, 0.0575)
    assert math.isclose(isc, three_phase_line_current_a(1500.0, 480.0) / 0.0575)
    assert check_equipment_sccr(1500.0, 480.0, 0.0575, isc).passed
    assert not check_equipment_sccr(1500.0, 480.0, 0.0575, isc - 1.0).passed
    spare = check_spare_feeder_capacity(800.0, 500.0, 200.0, 50.0)
    assert spare.passed
    assert math.isclose(spare.measured, 300.0)
    assert math.isclose(spare.expected, 300.0)
    assert not check_spare_feeder_capacity(800.0, 500.0, 200.0, 50.1).passed
    assert not check_spare_feeder_capacity(400.0, 450.0, 0.0, 0.0).passed
    assert check_ansi_c84_range_a(456.0, 480.0).passed
    assert check_ansi_c84_range_a(504.0, 480.0).passed
    assert check_ansi_c84_range_a(480.0, 480.0).passed
    assert not check_ansi_c84_range_a(455.0, 480.0).passed
    assert not check_ansi_c84_range_a(505.0, 480.0).passed


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        three_phase_line_current_a(-1.0, 480.0)
    with pytest.raises(ValueError):
        temperature_correction_factor(75.0, 75.0)
    with pytest.raises(ValueError):
        adjustment_factor(0)
    with pytest.raises(ValueError):
        voltage_drop_volts(10.0, 10.0, 0.1, 0.0, 0.9, phases=2)
    with pytest.raises(ValueError):
        transformer_symmetrical_fault_amps(1000.0, 480.0, 0.0)
    with pytest.raises(ValueError):
        k_method_voltage_drop_volts(10.0, 10.0, 0.0)


def _populate_ok(root: Path, output_body: str) -> None:
    (root / 'filesystem').mkdir(parents=True)
    (root / 'app' / 'output').mkdir(parents=True)
    (root / 'app' / 'tools' / '.apps_data').mkdir(parents=True)
    (root / 'filesystem' / 'request.txt').write_text('pre-application request\n', encoding='utf-8')
    (root / 'app' / 'output' / 'capacity_response.md').write_text(output_body, encoding='utf-8')
    (root / 'app' / 'tools' / '.apps_data' / 'calc.json').write_text('calc-ok\n', encoding='utf-8')


def test_verify_deliverables_pass(tmp_path: Path):
    _populate_ok(
        tmp_path,
        'Response: available feeder capacity is 320 amperes at 480 volts.\n',
    )
    result = verify_deliverables(
        tmp_path,
        final_message='Granted 320 A of feeder capacity at 480 V.',
    )
    assert result['passed'] is True
    assert result['score_estimate'] == 100.0
    assert result['blocking_errors'] == []
    assert len(result['checks']) >= 6


def test_verify_deliverables_missing_tree(tmp_path: Path):
    result = verify_deliverables(tmp_path, final_message='320 A available')
    assert result['passed'] is False
    assert result['blocking_errors']
    assert any('filesystem' in msg for msg in result['blocking_errors'])
    assert result['score_estimate'] < 100.0


def test_verify_deliverables_corrupt_zip(tmp_path: Path):
    _populate_ok(
        tmp_path,
        'Feeder capacity available: 180 amperes at 208 volts.\n',
    )
    (tmp_path / 'filesystem' / 'bad.zip').write_bytes(b'this is not a zip archive')
    result = verify_deliverables(tmp_path, final_message='180 amperes granted')
    assert result['passed'] is False
    assert any('corrupt' in msg for msg in result['blocking_errors'])


def test_verify_deliverables_empty_zip_and_blank_output(tmp_path: Path):
    _populate_ok(tmp_path, 'no numeric engineering content here\n')
    empty = tmp_path / 'app' / 'tools' / '.apps_data' / 'empty.zip'
    with zipfile.ZipFile(empty, 'w'):
        pass
    result = verify_deliverables(tmp_path, final_message='')
    assert result['passed'] is False
    assert any('empty archive' in msg for msg in result['blocking_errors'])
    assert any('final_message' in msg for msg in result['blocking_errors'])
