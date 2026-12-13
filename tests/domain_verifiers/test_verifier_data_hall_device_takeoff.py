'''Pytest suite for the data-hall device takeoff verifier.'''

import csv
import io
import json
import math
import zipfile
from pathlib import Path

import pytest

from harness.domain_verifiers.verifier_data_hall_device_takeoff import (
    AWG_CU_CMIL,
    TASK_SPEC,
    bundle_adjustment_factor,
    check_ampacity_derating,
    check_continuous_load_sizing,
    check_data_hall_device_takeoff,
    check_harmonic_neutral_ccc,
    check_path_redundancy_capacity,
    check_priced_bom,
    check_three_phase_voltage_drop,
    code_required_ccc,
    three_phase_drop_volts,
    verify_deliverables,
    whip_continuous_kw,
)


def test_task_spec_identifies_checks_and_traps():
    assert TASK_SPEC['id'] == 'data-hall-device-takeoff'
    assert TASK_SPEC['title'].startswith('Device takeoff')
    assert TASK_SPEC['domain'] == 'Electrical engineering'
    assert TASK_SPEC['grading'] == 'checks'
    assert TASK_SPEC['final_message_required'] is False
    assert len(TASK_SPEC['governing_standards']) >= 6
    assert len(TASK_SPEC['fatal_traps']) >= 6
    assert TASK_SPEC['deliverables'][0].endswith('/output/submission.zip')
    assert 'NFPA 70-2023' in TASK_SPEC['governing_standards'][0]


def test_continuous_load_passes_on_exact_125_percent_boundary():
    result = check_continuous_load_sizing(16.0, 20.0, 20.0, copper_awg=12)
    assert result.passed is True
    assert result.severity == 'info'
    assert result.measured['required_a'] == pytest.approx(20.0)
    assert result.expected['ocpd_not_above_240_4_d'] == 20


def test_continuous_load_rejects_undersize_and_small_conductor_ocpd():
    undersized = check_continuous_load_sizing(24.0, 25.0, 30.0)
    assert undersized.passed is False
    assert undersized.severity == 'fatal'
    assert undersized.measured['required_a'] == pytest.approx(30.0)
    small = check_continuous_load_sizing(16.0, 25.0, 30.0, copper_awg=12)
    assert small.passed is False
    assert '240.4(D)' in small.message
    negative = check_continuous_load_sizing(-1.0, 20.0, 20.0)
    assert negative.passed is False


def test_voltage_drop_branch_limit_feeder_limit_and_formula():
    cm = AWG_CU_CMIL[10]
    assert cm == 10380
    drop = three_phase_drop_volts(20.0, 200.0, cm)
    expected = (math.sqrt(3.0) * 12.9 * 20.0 * 200.0) / cm
    assert drop == pytest.approx(expected, rel=1e-12)
    percent = drop / 208.0 * 100.0
    assert 3.0 < percent < 5.0
    branch = check_three_phase_voltage_drop(20.0, 200.0, cm, 208.0, max_drop_percent=3.0)
    feeder = check_three_phase_voltage_drop(20.0, 200.0, cm, 208.0, max_drop_percent=5.0)
    short = check_three_phase_voltage_drop(20.0, 80.0, cm, 208.0, max_drop_percent=3.0)
    negative = check_three_phase_voltage_drop(-5.0, 80.0, cm, 208.0)
    assert branch.passed is False
    assert feeder.passed is True
    assert short.passed is True
    assert negative.passed is False
    assert short.measured['drop_v'] == pytest.approx((math.sqrt(3.0) * 12.9 * 20.0 * 80.0) / cm)


def test_voltage_drop_rejects_meter_inputs_as_unit_trap():
    trapped = check_three_phase_voltage_drop(
        20.0, 24.384, AWG_CU_CMIL[10], 208.0, max_drop_percent=3.0, length_unit='m',
    )
    assert trapped.passed is False
    assert trapped.severity == 'fatal'
    assert trapped.expected['length_unit'] == 'ft'
    feet = check_three_phase_voltage_drop(
        20.0, 80.0, AWG_CU_CMIL[10], 208.0, max_drop_percent=3.0, length_unit='feet',
    )
    assert feet.passed is True


def test_ampacity_derating_harmonic_neutral_and_bundle_table():
    assert bundle_adjustment_factor(3) == 1.0
    assert bundle_adjustment_factor(4) == 0.80
    assert bundle_adjustment_factor(6) == 0.80
    assert bundle_adjustment_factor(7) == 0.70
    assert bundle_adjustment_factor(9) == 0.70
    assert bundle_adjustment_factor(10) == 0.50
    assert bundle_adjustment_factor(20) == 0.50
    assert bundle_adjustment_factor(21) == 0.40
    assert bundle_adjustment_factor(30) == 0.40
    assert bundle_adjustment_factor(31) == 0.35
    assert bundle_adjustment_factor(40) == 0.35
    assert bundle_adjustment_factor(41) == 0.30
    assert code_required_ccc(3, True, False) == 3
    assert code_required_ccc(3, True, True) == 4
    assert code_required_ccc(1, True, False) == 2
    ok = check_ampacity_derating(
        base_ampacity_90c_a=40.0,
        ambient_c=40.0,
        ungrounded_count=3,
        neutral_present=True,
        major_nonlinear_load=True,
        termination_ampacity_75c_a=35.0,
        continuous_load_a=20.0,
        designer_allowable_a=29.12,
        designer_ccc_count=4,
    )
    assert ok.passed is True
    assert ok.measured['ccc'] == 4
    assert ok.measured['bundle_factor'] == 0.80
    assert ok.measured['temp_factor'] == 0.91
    assert ok.measured['adjusted_ampacity_a'] == pytest.approx(29.12, abs=1e-6)
    assert ok.measured['required_ampacity_a'] == pytest.approx(25.0)
    missed_neutral = check_harmonic_neutral_ccc(3, True, True, 3)
    assert missed_neutral.passed is False
    overclaimed = check_ampacity_derating(
        40.0, 40.0, 3, True, True, 35.0, 20.0, designer_allowable_a=40.0, designer_ccc_count=4,
    )
    assert overclaimed.passed is False
    overloaded = check_ampacity_derating(
        40.0, 40.0, 3, True, True, 35.0, 30.0, designer_allowable_a=29.12, designer_ccc_count=4,
    )
    assert overloaded.passed is False
    assert overloaded.measured['required_ampacity_a'] == pytest.approx(37.5)
    off_table = check_ampacity_derating(40.0, 90.0, 3, True, True, 35.0, 20.0)
    assert off_table.passed is False
    with pytest.raises(ValueError):
        bundle_adjustment_factor(0)


def test_device_takeoff_dual_cord_partial_rack_and_whip():
    nominal = check_data_hall_device_takeoff(
        250.0, 10.0, 2, 50, counted_racks=25, whip_breaker_a=60.0, voltage_ll=208.0,
    )
    assert nominal.passed is True
    assert nominal.measured['racks'] == 25
    assert nominal.measured['expected_pdu'] == 50
    assert nominal.measured['whip_continuous_kw'] == pytest.approx(math.sqrt(3.0) * 208.0 * 60.0 * 0.8 / 1000.0)
    assert whip_continuous_kw(208.0, 60.0) > 10.0
    half = check_data_hall_device_takeoff(250.0, 10.0, 2, 25, counted_racks=25)
    assert half.passed is False
    partial = check_data_hall_device_takeoff(251.0, 10.0, 2, 52, counted_racks=26, whip_breaker_a=60.0)
    assert partial.passed is True
    assert partial.measured['racks'] == 26
    weak_whip = check_data_hall_device_takeoff(250.0, 10.0, 2, 50, counted_racks=25, whip_breaker_a=30.0)
    assert weak_whip.passed is False
    assert whip_continuous_kw(208.0, 30.0) < 10.0
    assert check_path_redundancy_capacity(250.0, 2, 250.0).passed is True
    assert check_path_redundancy_capacity(250.0, 2, 125.0).passed is False
    assert check_data_hall_device_takeoff(0.0, 10.0, 2, 0, counted_racks=0).passed is True


def test_priced_bom_rollforward_extensions_and_tax_traps():
    lines = [
        {'qty': 50, 'unit_price_usd': '850.00', 'extended_price_usd': '42500.00'},
        {'qty': 25, 'unit_price_usd': '1200.00', 'extended_price_usd': '30000.00'},
        {'qty': 50, 'unit_price_usd': '45.50', 'extended_price_usd': '2275.00'},
    ]
    good = check_priced_bom(lines, 0.08, 80757.00)
    assert good.passed is True
    assert good.expected['subtotal_usd'] == pytest.approx(74775.00)
    assert good.expected['total_usd'] == pytest.approx(80757.00)
    bad_ext = [dict(lines[0], extended_price_usd='100.00'), lines[1], lines[2]]
    assert check_priced_bom(bad_ext, 0.08, 80757.00).passed is False
    assert check_priced_bom(lines, 0.08, 74775.08).passed is False
    percent_not_fraction = check_priced_bom(lines, 8, 80757.00)
    assert percent_not_fraction.passed is False
    assert percent_not_fraction.severity == 'fatal'


def _bom_csv() -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerows([
        ['tag', 'description', 'qty', 'unit', 'unit_price_usd', 'extended_price_usd'],
        ['PDU-60A', 'Rack PDU', '50', 'ea', '850.00', '42500.00'],
        ['RPP', 'Remote power panel', '25', 'ea', '1200.00', '30000.00'],
        ['WHIP', '60A whip', '50', 'ea', '45.50', '2275.00'],
    ])
    return buf.getvalue()


def _summary(pdu_count: int = 50, rack_count: int = 25) -> dict:
    return {
        'it_load_kw': 250,
        'kw_per_rack': 10,
        'rack_count': rack_count,
        'pdus_per_rack': 2,
        'pdu_count': pdu_count,
        'subtotal_usd': 74775.00,
        'tax_rate': 0.08,
        'total_usd': 80757.00,
    }


def _write_zip(root: Path, *, mode: str = 'valid', pdu_count: int = 50) -> None:
    dest = root / 'output' / 'submission.zip'
    dest.parent.mkdir(parents=True, exist_ok=True)
    if mode == 'missing':
        return
    if mode == 'corrupt':
        dest.write_bytes(b'this is not a zip archive')
        return
    with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        if mode == 'empty':
            return
        zf.writestr('bom.csv', _bom_csv())
        zf.writestr('takeoff_summary.json', json.dumps(_summary(pdu_count=pdu_count)))


def test_verify_deliverables_accepts_complete_priced_package(tmp_path: Path):
    _write_zip(tmp_path, mode='valid')
    result = verify_deliverables(tmp_path, final_message='')
    assert result['passed'] is True
    assert result['blocking_errors'] == []
    assert result['score_estimate'] == 100.0
    names = [item['name'] for item in result['checks']]
    assert 'priced_bom' in names
    assert 'data_hall_device_takeoff' in names
    assert all(item['passed'] for item in result['checks'])


def test_verify_deliverables_rejects_missing_corrupt_empty_and_half_takeoff(tmp_path: Path):
    missing = verify_deliverables(tmp_path)
    assert missing['passed'] is False
    assert missing['score_estimate'] == 0.0
    assert missing['blocking_errors']

    corrupt_root = tmp_path / 'corrupt'
    _write_zip(corrupt_root, mode='corrupt')
    corrupt = verify_deliverables(corrupt_root)
    assert corrupt['passed'] is False
    assert any('ZIP' in msg or 'zip' in msg for msg in corrupt['blocking_errors'])

    empty_root = tmp_path / 'empty'
    _write_zip(empty_root, mode='empty')
    empty = verify_deliverables(empty_root)
    assert empty['passed'] is False
    assert any('no files' in msg for msg in empty['blocking_errors'])

    half_root = tmp_path / 'half'
    _write_zip(half_root, mode='valid', pdu_count=25)
    half = verify_deliverables(half_root)
    assert half['passed'] is False
    assert half['score_estimate'] < 100.0
    assert any('PDU' in msg for msg in half['blocking_errors'])


def _custom_bom(pdu_qty: str, pdu_unit: str, pdu_ext: str, whip_qty: str = '50') -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerows([
        ['tag', 'description', 'qty', 'unit', 'unit_price_usd', 'extended_price_usd'],
        ['PDU-60A', 'Rack PDU', pdu_qty, 'ea', pdu_unit, pdu_ext],
        ['RPP', 'Remote power panel', '25', 'ea', '1200.00', '30000.00'],
        ['WHIP', '60A whip', whip_qty, 'ea', '45.50', '2275.00'],
    ])
    return buf.getvalue()


def _circuit_row(*, ocpd: float = 20.0, single_phase_trap: bool = False, length_unit: str = 'ft') -> dict:
    current = 16.0
    length_ft = 40.0
    cmil = float(AWG_CU_CMIL[12])
    voltage = 208.0
    drop_pct = (math.sqrt(3.0) * 12.9 * current * length_ft / cmil) / voltage * 100.0
    trap_pct = (2.0 * 12.9 * current * length_ft / cmil) / voltage * 100.0
    return {
        'continuous_load_a': 16.0,
        'ocpd_rating_a': ocpd,
        'conductor_ampacity_a': 20.0,
        'copper_awg': 12,
        'current_a': current,
        'one_way_length_ft': length_ft,
        'length_unit': length_unit,
        'circular_mils': cmil,
        'voltage_ll': voltage,
        'max_drop_percent': 3.0,
        'vd_percent': trap_pct if single_phase_trap else drop_pct,
    }


def _write_custom_zip(root: Path, summary_payload: str | dict, bom_text: str | None = None, *, utf8_bom: bool = False) -> None:
    dest = root / 'output' / 'submission.zip'
    dest.parent.mkdir(parents=True, exist_ok=True)
    bom = bom_text if bom_text is not None else _bom_csv()
    summary_str = summary_payload if isinstance(summary_payload, str) else json.dumps(summary_payload)
    prefix = '\ufeff' if utf8_bom else ''
    with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('bom.csv', (prefix + bom).encode('utf-8'))
        zf.writestr('takeoff_summary.json', (prefix + summary_str).encode('utf-8'))


def test_nc_bom_qty_parity_and_dual_cord_2n_must_fail(tmp_path: Path):
    parity_root = tmp_path / 'parity'
    _write_custom_zip(parity_root, _summary(), _custom_bom('25', '1700.00', '42500.00', whip_qty='25'))
    report = verify_deliverables(parity_root, final_message='BOM total reconciles and takeoff complete')
    assert report['passed'] is False
    assert 0.0 < report['score_estimate'] < 100.0
    blob = ' '.join(report['blocking_errors'])
    assert 'PDU' in blob or 'whip' in blob

    one_cord_root = tmp_path / 'one_cord'
    one_cord_summary = _summary(pdu_count=25)
    one_cord_summary['pdus_per_rack'] = 1
    _write_custom_zip(one_cord_root, one_cord_summary)
    one_cord = verify_deliverables(one_cord_root)
    assert one_cord['passed'] is False
    assert any('Dual-cord' in msg for msg in one_cord['blocking_errors'])


def test_nc_circuits_whip_utility_and_redundancy_traps_fail(tmp_path: Path):
    bad_summary = _summary()
    bad_summary.update({
        'whip_breaker_a': 30,
        'voltage_ll': 208,
        'utility_it_kw': 500,
        'kw_per_path': 125,
        'circuits': [_circuit_row(ocpd=16.0, single_phase_trap=True)],
    })
    _write_custom_zip(tmp_path, bad_summary)
    report = verify_deliverables(tmp_path)
    assert report['passed'] is False
    blob = ' '.join(report['blocking_errors']).lower()
    assert '125 percent' in blob
    assert 'single-phase' in blob
    assert 'whip' in blob
    assert 'redundant' in blob

    empty_circuits_root = tmp_path / 'empty_circuits'
    empty_summary = _summary()
    empty_summary['circuits'] = []
    _write_custom_zip(empty_circuits_root, empty_summary)
    empty_report = verify_deliverables(empty_circuits_root)
    assert empty_report['passed'] is False
    assert any('empty' in msg.lower() for msg in empty_report['blocking_errors'])


def test_nc_nonfinite_and_empty_bom_fail_without_crashing(tmp_path: Path):
    inf_json_root = tmp_path / 'inf_json'
    _write_custom_zip(inf_json_root, '{"it_load_kw": Infinity, "total_usd": 1e309}')
    inf_report = verify_deliverables(inf_json_root)
    assert inf_report['passed'] is False
    assert inf_report['blocking_errors']

    empty_bom_root = tmp_path / 'empty_bom'
    empty_bom = 'tag,description,qty,unit,unit_price_usd,extended_price_usd\n'
    zero_summary = _summary(pdu_count=0, rack_count=0)
    zero_summary.update({'it_load_kw': 0, 'subtotal_usd': 0, 'total_usd': 0})
    _write_custom_zip(empty_bom_root, zero_summary, empty_bom)
    empty_bom_report = verify_deliverables(empty_bom_root)
    assert empty_bom_report['passed'] is False
    assert any('no lines' in msg.lower() for msg in empty_bom_report['blocking_errors'])

    assert check_continuous_load_sizing(math.inf, 20.0, 20.0).passed is False
    assert check_three_phase_voltage_drop(20.0, 80.0, AWG_CU_CMIL[10], 208.0, k=0.0).passed is False
    assert check_three_phase_voltage_drop(
        16.0, 40.0, AWG_CU_CMIL[12], 208.0,
        reported_drop_percent=_circuit_row(single_phase_trap=True)['vd_percent'],
    ).passed is False
    assert check_harmonic_neutral_ccc(0, True, True, 2).passed is False
    assert check_data_hall_device_takeoff(250.0, math.inf, 2, 0, counted_racks=0).passed is False
    assert check_data_hall_device_takeoff(250.0, 10.0, 2, 50, counted_racks=25, whip_breaker_a=math.inf).passed is False
    assert check_priced_bom([], 0.0, 0.0).passed is False


def test_boundary_extended_takeoff_and_utf8_bom_pass(tmp_path: Path):
    good = _summary()
    good.update({
        'whip_breaker_a': 60,
        'voltage_ll': 208,
        'utility_it_kw': 250,
        'kw_per_path': 250,
        'circuits': [
            {
                **_circuit_row(ocpd=20.0, single_phase_trap=False),
                'base_ampacity_90c_a': 40.0,
                'ambient_c': 40.0,
                'ungrounded_count': 3,
                'neutral_present': True,
                'major_nonlinear_load': True,
                'termination_ampacity_75c_a': 35.0,
                'designer_allowable_a': 29.12,
                'designer_ccc_count': 4,
            }
        ],
    })
    _write_custom_zip(tmp_path, good, utf8_bom=True)
    report = verify_deliverables(tmp_path, final_message='')
    assert report['passed'] is True
    assert report['blocking_errors'] == []
    assert report['score_estimate'] == 100.0
