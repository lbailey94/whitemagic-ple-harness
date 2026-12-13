# SPDX-License-Identifier: Apache-2.0
'''Deterministic tests for verifier_eor_review_corrections.'''

import json
import math
import zipfile

import pytest

from harness.domain_verifiers.verifier_eor_review_corrections import (
    PE_CHECKLIST,
    TASK_SPEC,
    aci_phi_mn_kip_ft,
    bolt_shear_capacity_kip,
    check_aci_rectangular_flexure,
    check_aisc_compact_flexure,
    check_bolt_group_shear,
    check_diaphragm_chord_force,
    check_diaphragm_unit_shear,
    check_lrfd_gravity_combination,
    check_reported_flexural_strength,
    check_seismic_story_drift,
    check_shear_depth_units,
    diaphragm_chord_force_kip,
    factored_gravity_demand_kip,
    phi_mn_kip_ft,
    verify_deliverables,
)


def test_task_spec_metadata():
    assert TASK_SPEC['id'] == 'eor-review-corrections'
    assert TASK_SPEC['title'] == "Issue an engineer-of-record review's corrections to two bid packages"
    assert TASK_SPEC['domain'] == 'Structural engineering'
    assert TASK_SPEC['grading'] == 'checks-judge'
    assert len(TASK_SPEC['deliverables']) == 2
    assert all(item.endswith('submission.zip') for item in TASK_SPEC['deliverables'])
    assert len(TASK_SPEC['fatal_traps']) >= 6
    blob = ' '.join(TASK_SPEC['governing_standards'])
    assert 'ASCE/SEI 7-22' in blob
    assert 'AISC 360-22' in blob
    assert 'ACI 318-19' in blob
    assert len(PE_CHECKLIST) >= 6


def test_lrfd_nominal_combination_passes():
    D, L, Lr = 100.0, 40.0, 20.0
    manual = 1.2 * D + 1.6 * L + 0.5 * Lr
    assert manual == pytest.approx(194.0)
    assert factored_gravity_demand_kip(D, L, Lr) == pytest.approx(manual)
    result = check_lrfd_gravity_combination(D, L, manual, Lr_kip=Lr)
    assert result.passed is True
    assert result.severity == 'info'
    assert result.measured == pytest.approx(manual)
    assert result.expected == pytest.approx(manual)
    reduced = check_lrfd_gravity_combination(10.0, 10.0, 1.2 * 10.0 + 1.6 * 10.0)
    assert reduced.passed is True


def test_lrfd_omitted_live_factor_fails():
    D, L, Lr = 100.0, 40.0, 20.0
    wrong = 1.2 * D + 1.0 * L + 0.5 * Lr
    assert wrong == pytest.approx(170.0)
    result = check_lrfd_gravity_combination(D, L, wrong, Lr_kip=Lr)
    assert result.passed is False
    assert result.severity == 'fatal'
    assert result.expected == pytest.approx(194.0)
    assert result.measured == pytest.approx(wrong)


def test_lrfd_negative_load_rejected():
    with pytest.raises(ValueError):
        factored_gravity_demand_kip(-5.0, 10.0, 0.0)


def test_diaphragm_chord_nominal_passes():
    # F = 0.5 * 60**2 / 8 / 30 = 7.5 kip exactly (0.5 is binary-exact).
    assert diaphragm_chord_force_kip(0.5, 60.0, 30.0) == 7.5
    result = check_diaphragm_chord_force(0.5, 60.0, 30.0, 7.5)
    assert result.passed is True
    assert result.measured == 7.5
    assert result.expected == 7.5


def test_diaphragm_chord_inch_span_trap_fails():
    trapped = check_diaphragm_chord_force(0.5, 60.0, 30.0, 7.5 * 144.0)
    assert trapped.passed is False
    assert 'Unit mismatch' in trapped.message
    assert trapped.expected == 7.5
    assert trapped.measured == 1080.0
    other = check_diaphragm_chord_force(0.5, 60.0, 30.0, 12.0)
    assert other.passed is False
    assert 'Unit mismatch' not in other.message


def test_diaphragm_nonpositive_depth_rejected():
    with pytest.raises(ValueError):
        check_diaphragm_chord_force(0.5, 60.0, 0.0, 7.5)
    with pytest.raises(ValueError):
        check_diaphragm_unit_shear(10.0, 0.0, 1.0)


def test_aisc_flexure_capacity_bounds():
    Fy, Zx, Lb, Lp = 50.0, 120.0, 6.0, 8.0
    cap = phi_mn_kip_ft(Fy, Zx)
    assert cap == pytest.approx(0.90 * Fy * Zx / 12.0)
    assert cap == pytest.approx(450.0)
    assert check_aisc_compact_flexure(Fy, Zx, Lb, Lp, cap).passed is True
    at_lp = check_aisc_compact_flexure(Fy, Zx, Lp, Lp, cap)
    assert at_lp.passed is True
    over = check_aisc_compact_flexure(Fy, Zx, Lb, Lp, cap + 1.0)
    assert over.passed is False
    assert over.measured == pytest.approx(cap + 1.0)
    assert over.expected == pytest.approx(cap)


def test_aisc_lb_exceeds_lp():
    result = check_aisc_compact_flexure(50.0, 120.0, 12.0, 8.0, 100.0)
    assert result.passed is False
    assert 'Lp' in result.message


def test_flexural_strength_unit_and_phi_traps():
    Fy, Zx = 50.0, 120.0
    kip_ft = 0.90 * Fy * Zx / 12.0
    kip_in = 0.90 * Fy * Zx
    nominal = Fy * Zx / 12.0
    assert kip_ft == pytest.approx(450.0)
    assert kip_in == pytest.approx(5400.0)
    assert nominal == pytest.approx(500.0)
    assert check_reported_flexural_strength(Fy, Zx, kip_ft, 'kip-ft').passed is True
    inch = check_reported_flexural_strength(Fy, Zx, kip_in, 'kip-ft')
    assert inch.passed is False
    assert 'kip-in' in inch.message
    missing_phi = check_reported_flexural_strength(Fy, Zx, nominal, 'kip-ft')
    assert missing_phi.passed is False
    assert '0.90' in missing_phi.message


def test_aci_tension_controlled_nominal():
    b, d, As, fy, fc = 12.0, 21.5, 1.32, 60.0, 4.0
    a = As * fy / (0.85 * fc * b)
    assert a < d
    phi_mn = 0.90 * As * fy * (d - a / 2.0) / 12.0
    got = aci_phi_mn_kip_ft(b, d, As, fy, fc)
    assert got == pytest.approx(phi_mn)
    assert got == pytest.approx(121.94470588235295)
    assert check_aci_rectangular_flexure(b, d, As, fy, fc, got).passed is True
    over = check_aci_rectangular_flexure(b, d, As, fy, fc, got + 10.0)
    assert over.passed is False
    assert over.expected == pytest.approx(got)


def test_aci_not_tension_controlled():
    result = check_aci_rectangular_flexure(12.0, 16.0, 6.0, 60.0, 4.0, 100.0)
    assert result.passed is False
    assert 'tension-controlled' in result.message


def test_story_drift_category_ii_limit():
    # delta = 5*1/1 = 5 in; h = 200 in; ratio = 0.025 exactly at the II limit.
    result = check_seismic_story_drift(1.0, 200.0, 5.0, 1.0, 'II')
    assert result.passed is True
    assert result.measured == pytest.approx(0.025)
    assert result.expected == pytest.approx(0.025)


def test_story_drift_category_iv_exceeds():
    ratio = (5.0 * 1.0 / 1.5) / 180.0
    assert ratio > 0.015
    result = check_seismic_story_drift(1.0, 180.0, 5.0, 1.5, 'IV')
    assert result.passed is False
    assert result.expected == pytest.approx(0.015)
    assert result.measured == pytest.approx(ratio)


def test_story_drift_bad_category_rejected():
    with pytest.raises(ValueError):
        check_seismic_story_drift(0.5, 180.0, 5.0, 1.0, 'V')


def test_unit_shear_and_depth_units():
    at_limit = check_diaphragm_unit_shear(90.0, 30.0, 3.0)
    assert at_limit.passed is True
    assert at_limit.measured == pytest.approx(3.0)
    over = check_diaphragm_unit_shear(90.0, 30.0, 2.9)
    assert over.passed is False
    trap = check_shear_depth_units(120.0, 480.0, 'inches', 5.0)
    assert trap.passed is False
    assert 'Unit mismatch' in trap.message
    assert trap.expected == pytest.approx(40.0)
    ok = check_shear_depth_units(120.0, 40.0, 'ft', 3.0)
    assert ok.passed is True
    assert ok.measured == pytest.approx(3.0)


def test_bolt_group_shear():
    d, n, planes, Fnv = 0.75, 4, 1, 54.0
    manual = n * 0.75 * Fnv * (math.pi * d * d / 4.0) * planes
    cap = bolt_shear_capacity_kip(d, n, planes, Fnv)
    assert cap == pytest.approx(manual)
    assert check_bolt_group_shear(d, n, planes, Fnv, cap).passed is True
    over = check_bolt_group_shear(d, n, planes, Fnv, cap + 0.05)
    assert over.passed is False
    assert over.expected == pytest.approx(cap)


def _two_packages():
    return {
        'eor_seal': True,
        'packages': [
            {
                'package_id': 'BP-STRUCT-01',
                'corrections': [
                    {
                        'item': 1,
                        'sheet': 'S-201',
                        'comment': 'Set chord force to 7.5 kip from F = wL**2/(8d).',
                    },
                ],
            },
            {
                'package_id': 'BP-STRUCT-02',
                'corrections': [
                    {
                        'item': 1,
                        'sheet': 'S-301',
                        'comment': 'Mu exceeds phiMn of 450 kip-ft; upsize the beam.',
                    },
                ],
            },
        ],
    }


def _primary(root):
    return root / 'filesystem' / 'dc_structural__eor_revision__blind' / 'output' / 'submission.zip'


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, 'w') as zf:
        zf.writestr('eor_corrections.json', json.dumps(payload))


def test_verify_good_zip(tmp_path):
    _write(_primary(tmp_path), _two_packages())
    report = verify_deliverables(tmp_path, final_message='')
    assert report['passed'] is True
    assert report['score_estimate'] == 1.0
    assert report['blocking_errors'] == []
    names = {item['name']: item['passed'] for item in report['checks']}
    assert names['zip_located'] is True
    assert names['two_bid_packages'] is True
    assert names['eor_seal'] is True


def test_verify_alternate_path(tmp_path):
    path = (
        tmp_path
        / 'filesystem'
        / 'filesystem'
        / 'dc_structural__eor_revision__blind'
        / 'output'
        / 'submission.zip'
    )
    _write(path, _two_packages())
    report = verify_deliverables(tmp_path)
    assert report['passed'] is True
    assert report['score_estimate'] == 1.0


def test_verify_missing(tmp_path):
    report = verify_deliverables(tmp_path)
    assert report['passed'] is False
    assert report['score_estimate'] < 0.5
    assert report['blocking_errors']
    assert any(item['name'] == 'zip_located' and item['passed'] is False for item in report['checks'])


def test_verify_corrupt(tmp_path):
    path = _primary(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'not a zip archive')
    report = verify_deliverables(tmp_path)
    assert report['passed'] is False
    assert any(item['name'] == 'zip_readable' and item['passed'] is False for item in report['checks'])


def test_verify_empty_zip(tmp_path):
    path = _primary(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, 'w'):
        pass
    report = verify_deliverables(tmp_path)
    assert report['passed'] is False
    assert any(item['name'] == 'zip_nonempty' and item['passed'] is False for item in report['checks'])


def test_verify_single_package_fails(tmp_path):
    payload = {
        'eor_seal': True,
        'packages': [
            {
                'package_id': 'BP-ONLY',
                'corrections': [
                    {'item': 1, 'sheet': 'S-101', 'comment': 'Increase chord to 8 kip.'},
                ],
            },
        ],
    }
    _write(_primary(tmp_path), payload)
    report = verify_deliverables(tmp_path)
    assert report['passed'] is False
    assert any(item['name'] == 'two_bid_packages' and item['passed'] is False for item in report['checks'])


def _twin(root):
    return root / 'filesystem' / 'filesystem' / 'dc_structural__eor_revision__blind' / 'output' / 'submission.zip'


def _eor_payload_with_calcs(reported_factor_on_live: float) -> dict:
    dead, live, roof = 100.0, 40.0, 20.0
    reported = 1.2 * dead + reported_factor_on_live * live + 0.5 * roof
    calc = {
        'id': 'lrfd_gravity',
        'D_kip': dead,
        'L_kip': live,
        'Lr_kip': roof,
        'reported_U_kip': reported,
    }
    return {
        'eor_seal': True,
        'packages': [
            {
                'package_id': 'BP-STRUCT-01',
                'calcs': [calc],
                'corrections': [{'item': 1, 'sheet': 'S-201', 'comment': 'Gravity combo item 1.'}],
            },
            {
                'package_id': 'BP-STRUCT-02',
                'calcs': [dict(calc)],
                'corrections': [{'item': 1.0, 'sheet': 'S-301', 'comment': 'Matching combo item 1.'}],
            },
        ],
    }


def test_nonfinite_inputs_rejected_by_eor_helpers():
    inf = float('inf')
    nan = float('nan')
    with pytest.raises(ValueError):
        factored_gravity_demand_kip(inf, 10.0, 0.0)
    with pytest.raises(ValueError):
        diaphragm_chord_force_kip(0.5, nan, 30.0)
    with pytest.raises(ValueError):
        phi_mn_kip_ft(inf, 120.0)
    with pytest.raises(ValueError):
        aci_phi_mn_kip_ft(12.0, nan, 1.32, 60.0, 4.0)
    with pytest.raises(ValueError):
        bolt_shear_capacity_kip(0.75, True, 1, 54.0)  # type: ignore[arg-type]

    assert check_lrfd_gravity_combination(100.0, 40.0, inf, 20.0).passed is False
    assert check_diaphragm_chord_force(0.5, 60.0, 30.0, nan).passed is False
    assert check_reported_flexural_strength(50.0, 120.0, inf, 'kip-ft').passed is False


def test_drift_and_shear_reported_ratio_traps():
    # Unamplified elastic drift ratio delta_xe/h_sx = 1/180 = 0.00556 vs amplified 5*1/(1.5*180) = 0.0185
    unamplified = check_seismic_story_drift(1.0, 180.0, 5.0, 1.5, 'IV', reported_ratio=1.0 / 180.0)
    assert unamplified.passed is False
    assert 'amplified' in unamplified.message.lower()

    wrong_v = check_diaphragm_unit_shear(90.0, 30.0, 3.5, reported_v_kip_per_ft=90.0 / 360.0)
    assert wrong_v.passed is False
    assert 'V/d' in wrong_v.message


def test_verify_rejects_wrong_lrfd_comment_digit_stub_and_nonfinite(tmp_path):
    bad_lrfd = _two_packages()
    bad_lrfd['packages'][0]['corrections'][0]['comment'] = 'Use 1.2D+1.0L for gravity beam check.'
    _write(_primary(tmp_path), bad_lrfd)
    r_lrfd = verify_deliverables(tmp_path)
    assert r_lrfd['passed'] is False
    assert any(c['name'] == 'lrfd_gravity_combination' and c['passed'] is False for c in r_lrfd['checks'])

    stub_dir = tmp_path / 'stub_case'
    stub = _two_packages()
    stub['packages'][0]['corrections'][0]['comment'] = 'item 1'
    _write(_primary(stub_dir), stub)
    r_stub = verify_deliverables(stub_dir)
    assert r_stub['passed'] is False
    assert any(c['name'] == 'correction_numbers_in_text' and c['passed'] is False for c in r_stub['checks'])

    inf_dir = tmp_path / 'inf_case'
    inf_zip = _primary(inf_dir)
    inf_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(inf_zip, 'w') as zf:
        zf.writestr(
            'eor_corrections.json',
            '{"eor_seal": true, "packages": [{"package_id": "BP-1", "corrections": [{"item": NaN, "sheet": "S1", "comment": "10 kip"}]}]}',
        )
    r_inf = verify_deliverables(inf_dir)
    assert r_inf['passed'] is False
    assert any(c['name'] == 'corrections_json' and c['passed'] is False for c in r_inf['checks'])


def test_verify_lrfd_calcs_at_1_0_is_g0_and_1_6_passes(tmp_path):
    bad_dir = tmp_path / 'bad_lrfd'
    _write(_primary(bad_dir), _eor_payload_with_calcs(1.0))
    bad_report = verify_deliverables(bad_dir)
    assert bad_report['passed'] is False
    assert any(c['name'] == 'lrfd_gravity_combination' and c['passed'] is False for c in bad_report['checks'])

    ok_dir = tmp_path / 'ok_lrfd'
    payload = _eor_payload_with_calcs(1.6)
    assert payload['packages'][0]['calcs'][0]['reported_U_kip'] == pytest.approx(
        factored_gravity_demand_kip(100.0, 40.0, 20.0),
    )
    _write(_primary(ok_dir), payload)
    ok_report = verify_deliverables(ok_dir)
    assert ok_report['passed'] is True
    assert ok_report['blocking_errors'] == []


def test_verify_dual_path_parity_and_nested_member(tmp_path):
    div_dir = tmp_path / 'divergent'
    _write(_primary(div_dir), _eor_payload_with_calcs(1.6))
    _write(_twin(div_dir), _eor_payload_with_calcs(1.0))
    div_report = verify_deliverables(div_dir)
    assert div_report['passed'] is False
    assert any(c['name'] == 'dual_path_parity' and c['passed'] is False for c in div_report['checks'])

    same_dir = tmp_path / 'identical'
    payload = _eor_payload_with_calcs(1.6)
    _write(_primary(same_dir), payload)
    _write(_twin(same_dir), payload)
    same_report = verify_deliverables(same_dir)
    assert same_report['passed'] is True
    assert any(c['name'] == 'dual_path_parity' and c['passed'] is True for c in same_report['checks'])

    nested_dir = tmp_path / 'nested'
    nested_zip = _primary(nested_dir)
    nested_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(nested_zip, 'w') as zf:
        zf.writestr('output/eor_corrections.json', json.dumps(payload))
    nested_report = verify_deliverables(nested_dir)
    assert nested_report['passed'] is True


def test_verify_invalid_calc_inputs_fail_cleanly_without_crashing(tmp_path):
    payload = _eor_payload_with_calcs(1.6)
    payload['packages'][0]['calcs'][0]['D_kip'] = -10.0
    payload['packages'][1]['calcs'].append({
        'id': 'aci_rectangular_flexure',
        'b_in': 12.0,
        'd_in': 16.0,
        'As_in2': 6.0,
        'fy_ksi': 60.0,
        'fc_ksi': 4.0,
        'Mu_kipft': 100.0,
    })
    _write(_primary(tmp_path), payload)
    report = verify_deliverables(tmp_path)
    assert report['passed'] is False
    assert any(c['name'] == 'lrfd_gravity' and c['passed'] is False for c in report['checks'])
    assert any(c['name'] == 'aci_rectangular_flexure' and c['passed'] is False for c in report['checks'])
