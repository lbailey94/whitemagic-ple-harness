'''Deterministic tests for spread-footing settlement verification on clay.'''

import math
import zipfile
from pathlib import Path

import pytest

from harness.domain_verifiers.verifier_footing_settlement_verification import (
    ANGULAR_DISTORTION_LIMIT,
    BEARING_FS_MIN,
    GAMMA_W_KN_M3,
    NC_STRIP,
    TASK_SPEC,
    check_angular_distortion,
    check_effective_stress_used,
    check_immediate_elastic_settlement,
    check_primary_consolidation_settlement,
    check_secondary_compression,
    check_stress_increase_2to1,
    check_undrained_bearing_capacity,
    corner_influence_factor,
    flexible_center_immediate_settlement_mm,
    midlayer_effective_stress_kpa,
    primary_consolidation_settlement_mm,
    secondary_compression_mm,
    skempton_nc,
    stress_increase_2to1_kpa,
    undrained_net_bearing_fs,
    verify_deliverables,
)


def test_task_spec_contract():
    assert TASK_SPEC['id'] == 'footing-settlement-verification'
    assert TASK_SPEC['domain'] == 'Civil engineering'
    assert TASK_SPEC['grading'] == 'rubric'
    assert TASK_SPEC['deliverables'] == [
        '/filesystem/',
        '/app/output/',
        '/app/tools/.apps_data/',
    ]
    assert len(TASK_SPEC['governing_standards']) >= 6
    assert len(TASK_SPEC['fatal_traps']) >= 6
    assert TASK_SPEC['final_message_required'] is True
    assert NC_STRIP == pytest.approx(2.0 + math.pi)
    assert BEARING_FS_MIN == pytest.approx(3.0)
    assert ANGULAR_DISTORTION_LIMIT == pytest.approx(1.0 / 500.0)
    assert GAMMA_W_KN_M3 == pytest.approx(9.81)


def test_nc_clay_consolidation_passes_under_40mm():
    h_m, e0, cc = 2.0, 0.8, 0.2
    sigma0, dsig = 100.0, 25.0
    expected = (cc * h_m / (1.0 + e0)) * math.log10((sigma0 + dsig) / sigma0) * 1000.0
    got = primary_consolidation_settlement_mm(h_m, e0, cc, sigma0, dsig)
    assert got == pytest.approx(expected)
    assert got == pytest.approx(21.535558, abs=1e-3)
    result = check_primary_consolidation_settlement(h_m, e0, cc, sigma0, dsig, 40.0)
    assert result.passed is True
    assert result.severity == 'info'
    assert result.measured == pytest.approx(got)
    assert result.expected == pytest.approx(40.0)
    assert result.name == 'primary_consolidation_settlement'


def test_consolidation_over_allowable_is_fatal():
    result = check_primary_consolidation_settlement(2.0, 0.8, 0.2, 100.0, 25.0, 20.0)
    assert result.passed is False
    assert result.severity == 'fatal'
    assert result.measured == pytest.approx(
        primary_consolidation_settlement_mm(2.0, 0.8, 0.2, 100.0, 25.0)
    )
    assert result.measured > result.expected


def test_oc_recompression_is_much_smaller_than_virgin_cc():
    s_oc = primary_consolidation_settlement_mm(2.0, 0.8, 0.30, 100.0, 25.0, 200.0, 0.04)
    s_re = (0.04 * 2.0 / 1.8) * math.log10(1.25) * 1000.0
    s_virgin = (0.30 * 2.0 / 1.8) * math.log10(1.25) * 1000.0
    assert s_oc == pytest.approx(s_re)
    assert s_oc < s_virgin / 5.0
    result = check_primary_consolidation_settlement(
        2.0, 0.8, 0.30, 100.0, 25.0, 25.0, 200.0, 0.04,
    )
    assert result.passed is True
    assert result.measured == pytest.approx(s_oc)


def test_oc_two_limb_matches_hand_formula():
    h_m, e0, cr, cc = 2.0, 0.8, 0.05, 0.25
    sigma0, sigma_p, dsig = 80.0, 100.0, 50.0
    final = sigma0 + dsig
    expected_m = (cr * h_m / (1.0 + e0)) * math.log10(sigma_p / sigma0)
    expected_m += (cc * h_m / (1.0 + e0)) * math.log10(final / sigma_p)
    got = primary_consolidation_settlement_mm(h_m, e0, cc, sigma0, dsig, sigma_p, cr)
    assert got == pytest.approx(expected_m * 1000.0)
    virgin_mm = (cc * h_m / (1.0 + e0)) * math.log10(final / sigma0) * 1000.0
    assert got < virgin_mm
    assert check_primary_consolidation_settlement(
        h_m, e0, cc, sigma0, dsig, 50.0, sigma_p, cr,
    ).passed is True
    assert check_primary_consolidation_settlement(
        h_m, e0, cc, sigma0, dsig, 30.0, sigma_p, cr,
    ).passed is False


def test_missing_recompression_index_and_inverted_cr_fail_closed():
    missing = check_primary_consolidation_settlement(
        2.0, 0.8, 0.30, 100.0, 25.0, 50.0, 200.0, None,
    )
    assert missing.passed is False
    assert 'Cr' in missing.message
    inverted = check_primary_consolidation_settlement(
        2.0, 0.8, 0.20, 100.0, 25.0, 40.0, 200.0, 0.50,
    )
    assert inverted.passed is False
    assert inverted.severity == 'major'
    bad_stress = check_primary_consolidation_settlement(
        2.0, 0.8, 0.20, 0.0, 25.0, 40.0,
    )
    assert bad_stress.passed is False
    unloading = check_primary_consolidation_settlement(
        2.0, 0.8, 0.20, 100.0, -5.0, 40.0,
    )
    assert unloading.passed is False
    with pytest.raises(ValueError):
        primary_consolidation_settlement_mm(2.0, 0.8, 0.2, 0.0, 25.0)


def test_natural_log_would_overstate_settlement():
    h_m, e0, cc, sigma0, dsig = 2.0, 0.8, 0.2, 100.0, 25.0
    s_mm = primary_consolidation_settlement_mm(h_m, e0, cc, sigma0, dsig)
    s_ln_mm = (cc * h_m / (1.0 + e0)) * math.log((sigma0 + dsig) / sigma0) * 1000.0
    assert s_mm == pytest.approx((cc * h_m / (1.0 + e0)) * math.log10(1.25) * 1000.0)
    assert s_ln_mm == pytest.approx(s_mm * math.log(10.0))
    assert s_ln_mm > s_mm * 2.0


def test_square_footing_bearing_passes_fs_3():
    fs = undrained_net_bearing_fs(2.0, 2.0, 1.0, 50.0, 400.0)
    nc = (2.0 + math.pi) * (1.0 + 0.2) * (1.0 + 0.2 * 0.5)
    assert skempton_nc(2.0, 2.0, 1.0) == pytest.approx(nc)
    assert fs == pytest.approx(50.0 * nc / 100.0)
    assert fs > 3.0
    result = check_undrained_bearing_capacity(2.0, 2.0, 1.0, 50.0, 400.0)
    assert result.passed is True
    assert result.measured == pytest.approx(fs)
    assert result.expected == pytest.approx(3.0)
    swapped = undrained_net_bearing_fs(2.0, 2.0, 1.0, 50.0, 400.0)
    assert undrained_net_bearing_fs(2.0, 2.0, 1.0, 50.0, 400.0) == pytest.approx(swapped)


def test_bearing_below_fs_3_fails():
    fs = undrained_net_bearing_fs(2.0, 2.0, 1.0, 50.0, 500.0)
    nc = skempton_nc(2.0, 2.0, 1.0)
    assert fs == pytest.approx(50.0 * nc / 125.0)
    assert fs < 3.0
    result = check_undrained_bearing_capacity(2.0, 2.0, 1.0, 50.0, 500.0)
    assert result.passed is False
    assert result.severity == 'fatal'
    assert result.measured == pytest.approx(fs)


def test_skempton_shape_depth_and_cap():
    nc_square = skempton_nc(2.0, 2.0, 0.0)
    nc_strip = skempton_nc(2.0, 40.0, 0.0)
    assert nc_square == pytest.approx((2.0 + math.pi) * 1.2)
    assert nc_strip == pytest.approx((2.0 + math.pi) * (1.0 + 0.2 * (2.0 / 40.0)))
    assert nc_square > nc_strip
    capped = skempton_nc(2.0, 2.0, 8.0)
    expected_cap = (2.0 + math.pi) * 1.2 * (1.0 + 0.2 * 2.5)
    uncapped = (2.0 + math.pi) * 1.2 * (1.0 + 0.2 * 4.0)
    assert capped == pytest.approx(expected_cap)
    assert capped < uncapped
    assert skempton_nc(4.0, 2.0, 1.0) == pytest.approx(skempton_nc(2.0, 4.0, 1.0))


def test_immediate_settlement_flexible_center_passes():
    influence = corner_influence_factor(1.0)
    assert influence == pytest.approx((2.0 / math.pi) * math.log(1.0 + math.sqrt(2.0)))
    s_mm = flexible_center_immediate_settlement_mm(100.0, 2.0, 2.0, 15000.0, 0.5)
    assert s_mm == pytest.approx(20.0 * influence)
    assert s_mm == pytest.approx(11.222, abs=1e-2)
    result = check_immediate_elastic_settlement(
        100.0, 2.0, 2.0, 15000.0, 25.0, nu=0.5, cu_kpa=50.0,
    )
    assert result.passed is True
    assert result.measured == pytest.approx(s_mm)
    wide = flexible_center_immediate_settlement_mm(80.0, 4.0, 2.0, 12000.0, 0.5)
    swapped = flexible_center_immediate_settlement_mm(80.0, 2.0, 4.0, 12000.0, 0.5)
    assert wide == pytest.approx(swapped)


def test_immediate_settlement_modulus_unit_trap():
    result = check_immediate_elastic_settlement(
        100.0, 2.0, 2.0, 15.0, 25.0, nu=0.5, cu_kpa=50.0,
    )
    assert result.passed is False
    assert result.severity == 'major'
    assert result.measured == pytest.approx(15.0 / 50.0)
    assert 'unit' in result.message.lower()
    stiff = check_immediate_elastic_settlement(
        100.0, 2.0, 2.0, 50.0 * 3001.0, 25.0, nu=0.5, cu_kpa=50.0,
    )
    assert stiff.passed is False
    assert stiff.severity == 'major'
    at_floor = check_immediate_elastic_settlement(
        100.0, 2.0, 2.0, 2000.0, 100.0, nu=0.5, cu_kpa=50.0,
    )
    assert at_floor.passed is True
    assert at_floor.measured == pytest.approx(
        flexible_center_immediate_settlement_mm(100.0, 2.0, 2.0, 2000.0, 0.5)
    )


def test_undrained_poisson_ratio_trap():
    result = check_immediate_elastic_settlement(
        100.0, 2.0, 2.0, 15000.0, 25.0, nu=0.3, cu_kpa=50.0,
    )
    assert result.passed is False
    assert result.severity == 'major'
    assert result.measured == pytest.approx(0.3)
    assert result.expected == pytest.approx(0.5)


def test_immediate_settlement_exceeds_limit():
    s_mm = flexible_center_immediate_settlement_mm(150.0, 3.0, 3.0, 2000.0, 0.5)
    assert s_mm > 100.0
    result = check_immediate_elastic_settlement(150.0, 3.0, 3.0, 2000.0, 25.0, nu=0.5)
    assert result.passed is False
    assert result.severity == 'fatal'
    assert result.measured == pytest.approx(s_mm)


def test_stress_increase_2to1_exact_and_z0_trap():
    dsig = stress_increase_2to1_kpa(800.0, 2.0, 4.0, 2.0)
    assert dsig == pytest.approx(800.0 / 24.0)
    result = check_stress_increase_2to1(800.0, 2.0, 4.0, 2.0)
    assert result.passed is True
    assert result.measured == pytest.approx(800.0 / 24.0)
    assert result.expected == pytest.approx(800.0 / 8.0)
    at_contact = check_stress_increase_2to1(800.0, 2.0, 4.0, 0.0)
    assert at_contact.passed is False
    assert 'contact pressure' in at_contact.message
    with pytest.raises(ValueError):
        stress_increase_2to1_kpa(800.0, 2.0, 4.0, -1.0)
    negative_depth = check_stress_increase_2to1(800.0, 2.0, 4.0, -1.0)
    assert negative_depth.passed is False


def test_angular_distortion_limit_1_over_500():
    at_limit = check_angular_distortion(20.0, 10.0)
    assert at_limit.passed is True
    assert at_limit.measured == pytest.approx(0.002)
    assert at_limit.expected == pytest.approx(1.0 / 500.0)
    comfortable = check_angular_distortion(10.0, 8.0)
    assert comfortable.passed is True
    assert comfortable.measured == pytest.approx(0.00125)
    excessive = check_angular_distortion(20.0, 8.0)
    assert excessive.passed is False
    assert excessive.severity == 'fatal'
    assert excessive.measured == pytest.approx(0.0025)


def test_secondary_compression_exact_log_cycle():
    s_mm = secondary_compression_mm(0.01, 3.0, 1.0, 1.0, 100.0)
    assert s_mm == pytest.approx(30.0)
    assert check_secondary_compression(0.01, 3.0, 1.0, 1.0, 100.0, 40.0).passed is True
    failed = check_secondary_compression(0.01, 3.0, 1.0, 1.0, 100.0, 20.0)
    assert failed.passed is False
    assert failed.measured == pytest.approx(30.0)
    assert check_secondary_compression(0.01, 3.0, 1.0, 5.0, 5.0, 40.0).passed is False


def test_effective_stress_not_total_stress():
    sigma_eff = midlayer_effective_stress_kpa(6.0, 2.0, 18.0, 20.0)
    hand = 18.0 * 2.0 + (20.0 - 9.81) * 4.0
    assert sigma_eff == pytest.approx(hand)
    assert sigma_eff == pytest.approx(76.76)
    good = check_effective_stress_used(6.0, 2.0, 18.0, 20.0, hand)
    assert good.passed is True
    assert good.measured == pytest.approx(hand)
    claimed_total = 18.0 * 2.0 + 20.0 * 4.0
    bad = check_effective_stress_used(6.0, 2.0, 18.0, 20.0, claimed_total)
    assert bad.passed is False
    assert bad.severity == 'fatal'
    assert 'total' in bad.message.lower()
    assert bad.expected == pytest.approx(hand)
    dry = midlayer_effective_stress_kpa(3.0, 5.0, 18.0, 20.0)
    assert dry == pytest.approx(54.0)


def _scaffold_passing_tree(root: Path) -> None:
    (root / 'filesystem').mkdir(parents=True)
    (root / 'filesystem' / 'model.txt').write_text(
        'spread footing B=2.0 m on clay\n', encoding='utf-8',
    )
    output = root / 'app' / 'output'
    output.mkdir(parents=True)
    (output / 'settlement_report.txt').write_text(
        'settlement_mm: 21.54\nfactor_of_safety: 3.39\n', encoding='utf-8',
    )
    apps = root / 'app' / 'tools' / '.apps_data'
    apps.mkdir(parents=True)
    (apps / 'run.json').write_text(
        '{"task": "footing-settlement-verification"}\n', encoding='utf-8',
    )


def test_deliverables_directory_pass(tmp_path: Path):
    _scaffold_passing_tree(tmp_path)
    result = verify_deliverables(
        tmp_path,
        final_message='Verified primary settlement 21.54 mm and bearing FS 3.39.',
    )
    assert set(result) == {'passed', 'score_estimate', 'checks', 'blocking_errors'}
    assert result['passed'] is True
    assert result['score_estimate'] == pytest.approx(100.0)
    assert result['blocking_errors'] == []
    assert len(result['checks']) >= 4


def test_deliverables_empty_missing_and_blank_message(tmp_path: Path):
    missing = verify_deliverables(tmp_path / 'does_not_exist', final_message='settlement 1 mm')
    assert missing['passed'] is False
    assert missing['score_estimate'] == pytest.approx(0.0)
    empty = verify_deliverables(tmp_path, final_message='settlement 10 mm')
    assert empty['passed'] is False
    assert empty['score_estimate'] < 100.0
    assert len(empty['blocking_errors']) >= 1
    _scaffold_passing_tree(tmp_path)
    (tmp_path / 'filesystem' / 'model.txt').unlink()
    hollow = verify_deliverables(tmp_path, final_message='settlement 21.54 mm')
    assert hollow['passed'] is False
    prose = verify_deliverables(
        tmp_path,
        final_message='settlement looks acceptable',
    )
    assert prose['passed'] is False
    assert any('numeric' in item.lower() for item in prose['blocking_errors'])


def test_deliverables_zip_pass_corrupt_and_empty(tmp_path: Path):
    packaged = tmp_path / 'packaged'
    packaged.mkdir()
    zip_path = packaged / 'submission.zip'
    with zipfile.ZipFile(zip_path, 'w') as archive:
        archive.writestr('filesystem/model.txt', 'spread footing on clay\n')
        archive.writestr(
            'app/output/settlement_report.txt',
            'settlement_mm: 12.0\nfactor_of_safety: 3.50\n',
        )
        archive.writestr('app/tools/.apps_data/run.json', '{"ok": true}\n')
    good = verify_deliverables(
        packaged,
        final_message='Settlement is 12.0 mm with FS 3.50',
    )
    assert good['passed'] is True
    assert good['score_estimate'] == pytest.approx(100.0)
    direct = verify_deliverables(
        zip_path,
        final_message='Settlement is 12.0 mm with FS 3.50',
    )
    assert direct['passed'] is True
    corrupt_dir = tmp_path / 'corrupt'
    corrupt_dir.mkdir()
    (corrupt_dir / 'submission.zip').write_bytes(b'this is not a zip')
    corrupt = verify_deliverables(corrupt_dir, final_message='settlement 12 mm')
    assert corrupt['passed'] is False
    assert any('corrupt' in item.lower() for item in corrupt['blocking_errors'])
    empty_dir = tmp_path / 'emptyzip'
    empty_dir.mkdir()
    with zipfile.ZipFile(empty_dir / 'submission.zip', 'w'):
        pass
    empty = verify_deliverables(empty_dir, final_message='settlement 5 mm')
    assert empty['passed'] is False
    assert any('empty' in item.lower() for item in empty['blocking_errors'])


def _foot_register(**overrides):
    payload = {
        'load_combination': 'D+0.5L',
        'consolidation': {
            'H_m': 2.0, 'e0': 0.8, 'Cc': 0.30, 'Cr': 0.04,
            'sigma0_kpa': 100.0, 'delta_sigma_kpa': 25.0, 'sigma_p_kpa': 200.0,
            's_allow_mm': 25.0,
            'reported_mm': primary_consolidation_settlement_mm(2.0, 0.8, 0.30, 100.0, 25.0, 200.0, 0.04),
        },
        'bearing': {
            'B_m': 2.0, 'L_m': 2.0, 'Df_m': 1.0, 'cu_kpa': 50.0, 'P_service_kN': 400.0,
            'reported_fs': undrained_net_bearing_fs(2.0, 2.0, 1.0, 50.0, 400.0),
        },
        'angular': {'delta_mm': 20.0, 'span_m': 10.0},
    }
    payload.update(overrides)
    return payload


def _write_foot(root: Path, register: dict, message: str) -> dict:
    import json
    (root / 'filesystem').mkdir(parents=True)
    (root / 'filesystem' / 'model.txt').write_text('spread footing B=2 m\n', encoding='utf-8')
    output = root / 'app' / 'output'
    output.mkdir(parents=True)
    apps = root / 'app' / 'tools' / '.apps_data'
    apps.mkdir(parents=True)
    (apps / 'run.json').write_text('{"task":"footing"}\n', encoding='utf-8')
    (output / 'settlement_register.json').write_text(json.dumps(register), encoding='utf-8')
    return verify_deliverables(root, final_message=message)


def test_footing_ln_and_strength_combo_are_not_g1(tmp_path: Path):
    h_m, e0, cc, sigma0, dsig = 2.0, 0.8, 0.2, 100.0, 25.0
    ln_mm = (cc * h_m / (1.0 + e0)) * math.log((sigma0 + dsig) / sigma0) * 1000.0
    register = _foot_register(
        load_combination='1.2D+1.6L',
        consolidation={
            'H_m': h_m, 'e0': e0, 'Cc': cc, 'sigma0_kpa': sigma0,
            'delta_sigma_kpa': dsig, 'sigma_p_kpa': None, 'Cr': None,
            's_allow_mm': 80.0, 'reported_mm': ln_mm,
        },
    )
    result = _write_foot(tmp_path, register, 'Settlement reported with FS 3.2.')
    assert result['passed'] is False
    blob = ' '.join(result['blocking_errors']).lower()
    assert 'strength' in blob or 'log10' in blob


def test_footing_nan_consolidation_is_not_g1():
    result = check_primary_consolidation_settlement(2.0, 0.8, 0.2, float('nan'), 25.0, 40.0)
    assert result.passed is False
    infinite_fs = check_undrained_bearing_capacity(2.0, 2.0, 1.0, float('inf'), 400.0)
    assert infinite_fs.passed is False
    assert check_immediate_elastic_settlement(100.0, 2.0, 2.0, float('inf'), 25.0).passed is False
    assert check_stress_increase_2to1(float('inf'), 2.0, 2.0, 1.0).passed is False
    assert check_angular_distortion(float('nan'), 10.0).passed is False
    assert check_secondary_compression(0.01, 3.0, 1.0, 1.0, float('inf'), 40.0).passed is False
    assert check_effective_stress_used(6.0, 2.0, 18.0, 20.0, float('nan')).passed is False


def test_footing_oc_recompression_and_distortion_limit_pass(tmp_path: Path):
    result = _write_foot(
        tmp_path,
        _foot_register(),
        'Primary consolidation is within the service limit and FS is above 3.',
    )
    assert result['passed'] is True
    assert result['blocking_errors'] == []
    at_limit = check_angular_distortion(20.0, 10.0)
    assert at_limit.passed is True
    assert at_limit.measured == pytest.approx(1.0 / 500.0)


def test_footing_consolidation_and_equals_format_pass(tmp_path: Path):
    (tmp_path / 'filesystem').mkdir(parents=True)
    (tmp_path / 'filesystem' / 'model.txt').write_text('spread footing B=2.0 m\n', encoding='utf-8')
    output = tmp_path / 'app' / 'output'
    output.mkdir(parents=True)
    (output / 'report.txt').write_text('consolidation 18 mm, factor of safety 3.4\n', encoding='utf-8')
    apps = tmp_path / 'app' / 'tools' / '.apps_data'
    apps.mkdir(parents=True)
    (apps / 'run.json').write_text('{"task": "footing-settlement-verification"}\n', encoding='utf-8')
    result = verify_deliverables(tmp_path, final_message='Consolidation=18 mm, FS=3.4')
    assert result['passed'] is True
