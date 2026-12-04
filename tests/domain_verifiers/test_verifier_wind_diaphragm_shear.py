'''Pytest checks for the wind diaphragm shear verifier.

Nominal geometry used throughout:
    w = 200 plf, L = 80 ft, b = 40 ft, centered wall Lw = 20 ft
    v = 200*80/(2*40) = 200 plf
    R = 200*80/2 = 8000 lb
    T = 200*80**2/(8*40) = 4000 lb
    Fc = 200*(40-20)/2 = 2000 lb
'''

import json
import zipfile
from pathlib import Path

import pytest

from harness.domain_verifiers.verifier_wind_diaphragm_shear import (
    PE_CHECKLIST,
    TASK_SPEC,
    check_chord_force,
    check_collector_force,
    check_diaphragm_aspect_ratio,
    check_diaphragm_unit_shear,
    check_plf_to_n_per_m,
    check_shear_wall_reaction,
    check_tributary_line_load,
    check_unit_consistency,
    check_velocity_pressure,
    chord_force_lb,
    collector_force_lb,
    diaphragm_unit_shear_plf,
    plf_to_n_per_m,
    velocity_pressure_psf,
    verify_deliverables,
)


def _payload(**overrides):
    data = {
        'line_load_plf': 200.0,
        'span_ft': 80.0,
        'depth_ft': 40.0,
        'wall_length_ft': 20.0,
        'unit_shear_plf': 200.0,
        'chord_force_lb': 4000.0,
        'collector_force_lb': 2000.0,
        'shear_wall_reaction_lb': 8000.0,
        'governing_standard': 'ASCE 7-22',
    }
    data.update(overrides)
    return data


def _write_zip(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('diaphragm_results.json', json.dumps(payload))


def test_task_spec_identifies_wind_diaphragm_problem():
    assert TASK_SPEC['id'] == 'wind-diaphragm-shear'
    assert TASK_SPEC['title'] == 'Roof diaphragm shears and shear-wall loads for wind'
    assert TASK_SPEC['domain'] == 'Structural engineering'
    assert TASK_SPEC['grading'] == 'checks'
    assert TASK_SPEC['deliverables'] == [
        '/filesystem/final_batch4__structural_task5_wind_diaphragm_shear__blind/output/submission.zip'
    ]
    assert len(TASK_SPEC['governing_standards']) >= 4
    assert len(TASK_SPEC['fatal_traps']) >= 6
    assert len(PE_CHECKLIST) >= 8
    assert any('ASCE' in item for item in TASK_SPEC['governing_standards'])
    assert any('SDPWS' in item for item in TASK_SPEC['governing_standards'])


def test_velocity_pressure_nominal_asce7_equation():
    expected = 0.00256 * 0.85 * 1.0 * 0.85 * 1.0 * (120.0 ** 2)
    assert velocity_pressure_psf(120.0, 0.85, 1.0, 0.85, 1.0) == expected
    result = check_velocity_pressure(120.0, 0.85, 1.0, 0.85, 1.0, expected)
    assert result.passed is True
    assert result.measured == expected
    assert result.expected == expected
    wrong = check_velocity_pressure(120.0, 0.85, 1.0, 0.85, 1.0, expected + 1.0)
    assert wrong.passed is False
    assert wrong.severity == 'major'
    assert wrong.measured == expected + 1.0
    assert wrong.expected == expected


def test_velocity_pressure_rejects_si_speed_and_low_mph():
    si = check_velocity_pressure(53.6, 0.85, 1.0, 0.85, 1.0, 26.6, speed_unit='m/s')
    assert si.passed is False
    assert si.severity == 'blocking'
    assert si.expected is None
    assert 'mph' in si.message
    low = check_velocity_pressure(40.0, 0.85, 1.0, 0.85, 1.0, 10.0, speed_unit='mph')
    assert low.passed is False
    assert low.measured == 40.0
    assert low.expected == 85.0
    zero_kd = check_velocity_pressure(100.0, 0.85, 1.0, 0.0, 1.0, 0.0)
    assert zero_kd.passed is False
    assert zero_kd.severity == 'blocking'


def test_unit_shear_nominal_limit_and_calculator_guard():
    assert diaphragm_unit_shear_plf(200.0, 80.0, 40.0) == 200.0
    at_capacity = check_diaphragm_unit_shear(200.0, 80.0, 40.0, 200.0)
    assert at_capacity.passed is True
    assert at_capacity.measured == 200.0
    assert at_capacity.expected == 200.0
    with_margin = check_diaphragm_unit_shear(200.0, 80.0, 40.0, 250.0)
    assert with_margin.passed is True
    assert with_margin.expected == 250.0
    overstressed = check_diaphragm_unit_shear(200.0, 80.0, 40.0, 199.0)
    assert overstressed.passed is False
    assert overstressed.severity == 'major'
    assert overstressed.measured == 200.0
    assert overstressed.expected == 199.0
    zero = check_diaphragm_unit_shear(0.0, 80.0, 40.0, 0.0)
    assert zero.passed is True
    assert zero.measured == 0.0
    with pytest.raises(ValueError):
        diaphragm_unit_shear_plf(100.0, 40.0, 0.0)


def test_unit_shear_detects_omitted_half_and_depth_swap():
    omitted_half = check_diaphragm_unit_shear(
        200.0,
        80.0,
        40.0,
        1000.0,
        reported_v_plf=400.0,
    )
    assert omitted_half.passed is False
    assert omitted_half.severity == 'blocking'
    assert omitted_half.measured == 400.0
    assert omitted_half.expected == 200.0
    depth_swap = check_diaphragm_unit_shear(
        200.0,
        80.0,
        40.0,
        1000.0,
        reported_v_plf=100.0,
    )
    assert depth_swap.passed is False
    assert depth_swap.expected == 200.0
    assert depth_swap.measured == 100.0


def test_chord_force_nominal_overstress_and_lever_arm_trap():
    assert chord_force_lb(200.0, 80.0, 40.0) == 4000.0
    at_capacity = check_chord_force(200.0, 80.0, 40.0, 4000.0)
    assert at_capacity.passed is True
    assert at_capacity.measured == 4000.0
    assert at_capacity.expected == 4000.0
    overstressed = check_chord_force(200.0, 80.0, 40.0, 3999.0)
    assert overstressed.passed is False
    assert overstressed.severity == 'major'
    assert overstressed.measured == 4000.0
    assert overstressed.expected == 3999.0
    lever_arm = check_chord_force(
        200.0,
        80.0,
        40.0,
        10000.0,
        reported_chord_lb=2000.0,
    )
    assert lever_arm.passed is False
    assert lever_arm.severity == 'blocking'
    assert lever_arm.measured == 2000.0
    assert lever_arm.expected == 4000.0


def test_collector_centered_end_zero_wall_and_overlength():
    assert collector_force_lb(200.0, 40.0, 20.0, 'centered') == 2000.0
    assert collector_force_lb(200.0, 40.0, 20.0, 'end') == 4000.0
    assert collector_force_lb(200.0, 40.0, 40.0, 'centered') == 0.0
    centered = check_collector_force(200.0, 40.0, 20.0, 2000.0, 'centered')
    assert centered.passed is True
    assert centered.measured == 2000.0
    assert centered.expected == 2000.0
    end_wall = check_collector_force(200.0, 40.0, 20.0, 4000.0, 'end')
    assert end_wall.passed is True
    assert end_wall.measured == 4000.0
    short_capacity = check_collector_force(200.0, 40.0, 20.0, 1999.0, 'centered')
    assert short_capacity.passed is False
    assert short_capacity.severity == 'major'
    assert short_capacity.measured == 2000.0
    full_length = check_collector_force(200.0, 40.0, 40.0, 0.0, 'centered')
    assert full_length.passed is True
    assert full_length.measured == 0.0
    zero_wall = check_collector_force(200.0, 40.0, 0.0, 5000.0)
    assert zero_wall.passed is False
    assert zero_wall.severity == 'blocking'
    too_long = check_collector_force(200.0, 40.0, 41.0, 5000.0)
    assert too_long.passed is False
    assert too_long.severity == 'blocking'


def test_aspect_ratio_sdpws_limits():
    blocked = check_diaphragm_aspect_ratio(160.0, 40.0, 'wsp_blocked')
    assert blocked.passed is True
    assert blocked.measured == 4.0
    assert blocked.expected == 4.0
    blocked_over = check_diaphragm_aspect_ratio(161.0, 40.0, 'wsp_blocked')
    assert blocked_over.passed is False
    assert blocked_over.severity == 'blocking'
    assert blocked_over.measured == 161.0 / 40.0
    assert blocked_over.expected == 4.0
    unblocked = check_diaphragm_aspect_ratio(120.0, 40.0, 'wsp_unblocked')
    assert unblocked.passed is True
    assert unblocked.measured == 3.0
    unblocked_over = check_diaphragm_aspect_ratio(121.0, 40.0, 'wsp_unblocked')
    assert unblocked_over.passed is False
    assert unblocked_over.expected == 3.0
    straight = check_diaphragm_aspect_ratio(80.0, 40.0, 'single_straight_sheathing')
    assert straight.passed is True
    assert straight.measured == 2.0
    straight_over = check_diaphragm_aspect_ratio(81.0, 40.0, 'single_straight_sheathing')
    assert straight_over.passed is False
    assert straight_over.expected == 2.0
    unknown = check_diaphragm_aspect_ratio(40.0, 40.0, 'gypsum')
    assert unknown.passed is False


def test_shear_wall_reaction_flexible_tributary_only():
    ok = check_shear_wall_reaction(200.0, 80.0, 8000.0)
    assert ok.passed is True
    assert ok.measured == 8000.0
    assert ok.expected == 8000.0
    forgot_half = check_shear_wall_reaction(200.0, 80.0, 16000.0)
    assert forgot_half.passed is False
    assert forgot_half.severity == 'major'
    assert forgot_half.measured == 16000.0
    assert forgot_half.expected == 8000.0
    rigid = check_shear_wall_reaction(
        200.0,
        80.0,
        8000.0,
        distribution='rigid_stiffness',
    )
    assert rigid.passed is False
    assert rigid.severity == 'blocking'
    assert rigid.expected is None


def test_tributary_line_load_and_unit_consistency():
    line = check_tributary_line_load(25.0, 16.0, 400.0)
    assert line.passed is True
    assert line.measured == 400.0
    assert line.expected == 400.0
    inch_trap = check_tributary_line_load(25.0, 16.0, 25.0)
    assert inch_trap.passed is False
    assert inch_trap.severity == 'blocking'
    assert inch_trap.measured == 25.0
    assert inch_trap.expected == 400.0
    assert check_unit_consistency('plf', 'ft', 'ft').passed is True
    assert check_unit_consistency('kN/m', 'm', 'm').passed is True
    assert check_unit_consistency('N/m', 'meter', 'meters').passed is True
    mixed = check_unit_consistency('plf', 'm', 'ft')
    assert mixed.passed is False
    assert mixed.severity == 'blocking'
    pressure_as_line = check_unit_consistency('psf', 'ft', 'ft')
    assert pressure_as_line.passed is False


def test_plf_to_newton_per_metre_conversion():
    expected = plf_to_n_per_m(100.0)
    assert expected == 100.0 * 4.4482216152605 / 0.3048
    good = check_plf_to_n_per_m(100.0, expected)
    assert good.passed is True
    assert good.measured == expected
    assert good.expected == expected
    identity_trap = check_plf_to_n_per_m(100.0, 100.0)
    assert identity_trap.passed is False
    assert identity_trap.severity == 'blocking'
    assert identity_trap.measured == 100.0
    assert identity_trap.expected == expected
    with pytest.raises(ValueError):
        plf_to_n_per_m(-1.0)


def test_verify_deliverables_accepts_consistent_zip(tmp_path):
    relative = TASK_SPEC['deliverables'][0].lstrip('/')
    _write_zip(tmp_path / relative, _payload())
    result = verify_deliverables(tmp_path, final_message='not graded')
    assert result['passed'] is True
    assert result['score_estimate'] == 1.0
    assert result['blocking_errors'] == []
    names = {item['name'] for item in result['checks']}
    assert names == {
        'deliverable_exists',
        'archive_readable',
        'diaphragm_unit_shear',
        'chord_force',
        'collector_force',
        'shear_wall_reaction',
        'diaphragm_aspect_ratio',
        'governing_standard_citation',
    }
    assert all(item['passed'] is True for item in result['checks'])


def test_verify_deliverables_accepts_output_subdir_zip(tmp_path):
    _write_zip(tmp_path / 'output' / 'submission.zip', _payload())
    result = verify_deliverables(tmp_path)
    assert result['passed'] is True
    assert result['score_estimate'] == 1.0
    assert result['blocking_errors'] == []


def test_verify_deliverables_rejects_missing_corrupt_and_inconsistent(tmp_path):
    missing = verify_deliverables(tmp_path / 'missing_case')
    assert missing['passed'] is False
    assert missing['score_estimate'] == 0.0
    assert missing['blocking_errors']
    assert set(missing.keys()) == {'passed', 'score_estimate', 'checks', 'blocking_errors'}

    corrupt_dir = tmp_path / 'corrupt'
    corrupt_dir.mkdir()
    (corrupt_dir / 'submission.zip').write_bytes(b'this is not a zip')
    corrupt = verify_deliverables(corrupt_dir)
    assert corrupt['passed'] is False
    assert any(item['name'] == 'archive_readable' and item['passed'] is False for item in corrupt['checks'])

    empty_dir = tmp_path / 'empty'
    empty_dir.mkdir()
    (empty_dir / 'submission.zip').write_bytes(b'')
    empty = verify_deliverables(empty_dir)
    assert empty['passed'] is False

    nojson_dir = tmp_path / 'nojson'
    nojson_path = nojson_dir / 'submission.zip'
    nojson_path.parent.mkdir()
    with zipfile.ZipFile(nojson_path, 'w') as archive:
        archive.writestr('readme.txt', 'no diaphragm results')
    nojson = verify_deliverables(nojson_dir)
    assert nojson['passed'] is False

    nested_dir = tmp_path / 'nestedjson'
    nested_path = nested_dir / 'submission.zip'
    nested_path.parent.mkdir()
    with zipfile.ZipFile(nested_path, 'w') as archive:
        archive.writestr('calcs/diaphragm_results.json', json.dumps(_payload()))
    nested = verify_deliverables(nested_dir)
    assert nested['passed'] is False

    incomplete_dir = tmp_path / 'incomplete'
    _write_zip(incomplete_dir / 'submission.zip', {'unit_shear_plf': 200.0})
    incomplete = verify_deliverables(incomplete_dir)
    assert incomplete['passed'] is False
    assert any(item['name'] == 'results_schema' and item['passed'] is False for item in incomplete['checks'])

    bad_shear_dir = tmp_path / 'bad_shear'
    _write_zip(bad_shear_dir / 'submission.zip', _payload(unit_shear_plf=999.0))
    bad_shear = verify_deliverables(bad_shear_dir)
    assert bad_shear['passed'] is False
    shear_checks = [item for item in bad_shear['checks'] if item['name'] == 'diaphragm_unit_shear']
    assert len(shear_checks) == 1
    assert shear_checks[0]['passed'] is False
    assert shear_checks[0]['measured'] == 999.0
    assert shear_checks[0]['expected'] == 200.0

    wide = _payload(
        span_ft=200.0,
        unit_shear_plf=500.0,
        chord_force_lb=25000.0,
        collector_force_lb=5000.0,
        shear_wall_reaction_lb=20000.0,
    )
    wide_dir = tmp_path / 'wide'
    _write_zip(wide_dir / 'submission.zip', wide)
    wide_result = verify_deliverables(wide_dir)
    assert wide_result['passed'] is False
    assert wide_result['score_estimate'] == 0.875
    aspect_checks = [item for item in wide_result['checks'] if item['name'] == 'diaphragm_aspect_ratio']
    assert len(aspect_checks) == 1
    assert aspect_checks[0]['passed'] is False
    assert aspect_checks[0]['measured'] == 5.0
    assert aspect_checks[0]['expected'] == 4.0

    end_collector = _payload(collector_force_lb=4000.0)
    end_dir = tmp_path / 'end_collector'
    _write_zip(end_dir / 'submission.zip', end_collector)
    end_result = verify_deliverables(end_dir)
    assert end_result['passed'] is False
    collector_checks = [item for item in end_result['checks'] if item['name'] == 'collector_force']
    assert len(collector_checks) == 1
    assert collector_checks[0]['passed'] is False
    assert collector_checks[0]['measured'] == 4000.0
    assert collector_checks[0]['expected'] == 2000.0
