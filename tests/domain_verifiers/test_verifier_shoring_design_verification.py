'''Deterministic tests for verifier_shoring_design_verification.'''

import json
import zipfile

import pytest

from harness.domain_verifiers.verifier_shoring_design_verification import (
    PE_CHECKLIST,
    TASK_SPEC,
    check_basal_heave,
    check_cantilever_embedment,
    check_lagging_flexure,
    check_osha_protective_system,
    check_strut_apparent_pressure,
    peck_apparent_pressure,
    rankine_ka,
    rankine_kp,
    run_nominal_suite,
    theoretical_cantilever_embedment,
    verify_deliverables,
)


def test_task_spec_and_nominal_suite():
    assert TASK_SPEC['id'] == 'shoring-design-verification'
    assert TASK_SPEC['domain'] == 'Civil engineering'
    assert TASK_SPEC['grading'] == 'rubric'
    assert TASK_SPEC['deliverables'] == [
        '/filesystem/',
        '/app/output/',
        '/app/tools/.apps_data/',
    ]
    assert len(TASK_SPEC['governing_standards']) >= 8
    assert len(TASK_SPEC['fatal_traps']) >= 6
    assert len(PE_CHECKLIST) >= 8
    results = run_nominal_suite()
    assert len(results) == 5
    assert all(item.passed for item in results)
    heave = results[1]
    demand = 120.0 * 20.0 + 140.0
    assert heave.measured == pytest.approx(5.14 * 1500.0 / demand)
    assert heave.measured > 1.50


def test_rankine_ka_kp_and_sand_strut_nominal():
    assert rankine_ka(30.0) == pytest.approx(1.0 / 3.0, rel=1e-9)
    assert rankine_kp(30.0) == pytest.approx(3.0, rel=1e-9)
    us = check_strut_apparent_pressure(
        soil_kind='sand',
        gamma=120.0,
        height=20.0,
        phi_deg=30.0,
        spacing_h=8.0,
        trib_v=10.0,
        area=8.0,
        fy=36.0,
        surcharge=0.0,
        unit_system='us',
    )
    assert us.passed is True
    assert us.measured == pytest.approx(41.6, abs=0.02)
    assert us.expected == pytest.approx(0.60 * 36.0 * 8.0)
    assert us.measured < us.expected
    ka = rankine_ka(32.0)
    pressure = peck_apparent_pressure(
        soil_kind='cohesionless',
        gamma=115.0,
        height=18.0,
        phi_deg=32.0,
        surcharge=250.0,
        unit_system='us',
    )
    assert pressure == pytest.approx(0.65 * ka * 115.0 * 18.0 + ka * 250.0)
    si = check_strut_apparent_pressure(
        soil_kind='sand',
        gamma=18.9,
        height=6.0,
        phi_deg=30.0,
        spacing_h=2.5,
        trib_v=3.0,
        area=2000.0,
        fy=250.0,
        unit_system='si',
    )
    assert si.passed is True
    assert si.measured == pytest.approx(184.275, abs=0.05)
    assert si.expected == pytest.approx(300.0, abs=0.01)


def test_strut_undersized_member_and_unit_mismatch():
    undersized = check_strut_apparent_pressure(
        soil_kind='sand',
        gamma=120.0,
        height=20.0,
        phi_deg=30.0,
        spacing_h=8.0,
        trib_v=10.0,
        area=1.0,
        fy=36.0,
        unit_system='us',
    )
    assert undersized.passed is False
    assert undersized.severity == 'fatal'
    assert undersized.measured == pytest.approx(41.6, abs=0.02)
    assert undersized.expected == pytest.approx(0.60 * 36.0 * 1.0)
    assert undersized.measured > undersized.expected
    mixed = check_strut_apparent_pressure(
        soil_kind='sand',
        gamma=18.0,
        height=6.0,
        phi_deg=30.0,
        spacing_h=8.0,
        trib_v=10.0,
        area=8.0,
        fy=36.0,
        unit_system='us',
    )
    assert mixed.passed is False
    assert 'inconsistent' in mixed.message
    mixed_si = check_strut_apparent_pressure(
        soil_kind='sand',
        gamma=120.0,
        height=6.0,
        phi_deg=30.0,
        spacing_h=2.0,
        trib_v=2.0,
        area=2000.0,
        fy=250.0,
        unit_system='si',
    )
    assert mixed_si.passed is False
    assert 'inconsistent' in mixed_si.message
    with pytest.raises(ValueError):
        peck_apparent_pressure(
            soil_kind='sand',
            gamma=120.0,
            height=10.0,
            phi_deg=30.0,
            surcharge=-5.0,
        )
    bad_area = check_strut_apparent_pressure(
        soil_kind='sand',
        gamma=120.0,
        height=10.0,
        phi_deg=30.0,
        spacing_h=8.0,
        trib_v=5.0,
        area=-1.0,
        fy=36.0,
    )
    assert bad_area.passed is False


def test_clay_peck_diagrams_and_wrong_class():
    stiff = peck_apparent_pressure(
        soil_kind='stiff_clay',
        gamma=120.0,
        height=20.0,
        su=1000.0,
        surcharge=200.0,
        unit_system='us',
    )
    assert stiff == pytest.approx(0.40 * 120.0 * 20.0 + 200.0)
    soft = peck_apparent_pressure(
        soil_kind='soft_clay',
        gamma=120.0,
        height=20.0,
        su=400.0,
        surcharge=100.0,
        unit_system='us',
    )
    assert soft == pytest.approx(120.0 * 20.0 - 4.0 * 400.0 + 100.0)
    with pytest.raises(ValueError):
        peck_apparent_pressure(
            soil_kind='stiff_clay',
            gamma=120.0,
            height=20.0,
            su=400.0,
            unit_system='us',
        )
    with pytest.raises(ValueError):
        peck_apparent_pressure(
            soil_kind='soft_clay',
            gamma=120.0,
            height=20.0,
            su=1000.0,
            unit_system='us',
        )
    wrong = check_strut_apparent_pressure(
        soil_kind='stiff_clay',
        gamma=120.0,
        height=20.0,
        su=400.0,
        spacing_h=8.0,
        trib_v=10.0,
        area=8.0,
        fy=36.0,
        unit_system='us',
    )
    assert wrong.passed is False
    assert wrong.severity == 'fatal'


def test_basal_heave_pass_fail_and_su_unit_trap():
    passing = check_basal_heave(
        su_below_base=2000.0,
        gamma=110.0,
        height=10.0,
        surcharge=100.0,
        unit_system='us',
    )
    assert passing.passed is True
    assert passing.measured == pytest.approx(5.14 * 2000.0 / (110.0 * 10.0 + 100.0))
    assert passing.measured == pytest.approx(8.5666667, rel=1e-4)
    failing = check_basal_heave(
        su_below_base=500.0,
        gamma=120.0,
        height=25.0,
        surcharge=500.0,
        unit_system='us',
    )
    assert failing.passed is False
    assert failing.measured == pytest.approx(5.14 * 500.0 / (120.0 * 25.0 + 500.0))
    assert failing.measured < 1.50
    near = check_basal_heave(
        su_below_base=1400.0,
        gamma=100.0,
        height=48.0,
        surcharge=0.0,
        unit_system='us',
    )
    assert near.passed is False
    assert near.measured == pytest.approx(7196.0 / 4800.0, rel=1e-6)
    assert near.measured < 1.50
    ksf_trap = check_basal_heave(
        su_below_base=1.5,
        gamma=120.0,
        height=15.0,
        surcharge=0.0,
        unit_system='us',
    )
    assert ksf_trap.passed is False
    assert ksf_trap.severity == 'fatal'
    assert 'inconsistent' in ksf_trap.message
    gamma_trap = check_basal_heave(
        su_below_base=50.0,
        gamma=120.0,
        height=8.0,
        surcharge=10.0,
        unit_system='si',
    )
    assert gamma_trap.passed is False
    zero_height = check_basal_heave(
        su_below_base=1000.0,
        gamma=120.0,
        height=0.0,
        surcharge=0.0,
    )
    assert zero_height.passed is False


def test_embedment_geometry_fs_groundwater_and_depth_trap():
    d_req = theoretical_cantilever_embedment(15.0, 30.0, 1.5)
    assert d_req == pytest.approx(18.357, abs=0.01)
    assert rankine_kp(30.0) / 1.5 / rankine_ka(30.0) == pytest.approx(6.0, rel=1e-9)
    short = check_cantilever_embedment(
        height=15.0,
        embedment_provided=d_req - 0.1,
        phi_deg=30.0,
        passive_fs=1.5,
        dewatered=True,
        groundwater_above_subgrade=False,
    )
    assert short.passed is False
    assert short.expected == pytest.approx(d_req)
    exact = check_cantilever_embedment(
        height=15.0,
        embedment_provided=d_req,
        phi_deg=30.0,
        passive_fs=1.5,
    )
    assert exact.passed is True
    full_kp = check_cantilever_embedment(
        height=15.0,
        embedment_provided=100.0,
        phi_deg=30.0,
        passive_fs=1.0,
    )
    assert full_kp.passed is False
    assert '1.50' in full_kp.message
    wet = check_cantilever_embedment(
        height=15.0,
        embedment_provided=100.0,
        phi_deg=30.0,
        passive_fs=1.5,
        dewatered=False,
        groundwater_above_subgrade=True,
    )
    assert wet.passed is False
    assert 'dewatering' in wet.message
    appendix = check_cantilever_embedment(
        height=25.0,
        embedment_provided=80.0,
        phi_deg=30.0,
        depth_ft=25.0,
        engineered_design=False,
        dewatered=True,
        groundwater_above_subgrade=False,
    )
    assert appendix.passed is False
    assert '20' in appendix.message
    with pytest.raises(ValueError):
        rankine_ka(0.0)
    with pytest.raises(ValueError):
        rankine_kp(50.0)
    bad_phi = check_cantilever_embedment(
        height=10.0,
        embedment_provided=50.0,
        phi_deg=0.0,
    )
    assert bad_phi.passed is False


def test_lagging_flexure_clear_span_thickness_and_unit_trap():
    sigma_ok = (300.0 * 5.0 ** 2 / 8.0) * 12.0 / (2.0 * 4.0 ** 2)
    assert sigma_ok == pytest.approx(351.5625)
    ok = check_lagging_flexure(
        pressure=300.0,
        clear_span=5.0,
        thickness_in=4.0,
        fb_allow_psi=1500.0,
    )
    assert ok.passed is True
    assert ok.measured == pytest.approx(sigma_ok)
    sigma_bad = (400.0 * 8.0 ** 2 / 8.0) * 12.0 / (2.0 * 3.0 ** 2)
    assert sigma_bad == pytest.approx(2133.333333, rel=1e-6)
    center_to_center = check_lagging_flexure(
        pressure=400.0,
        clear_span=8.0,
        thickness_in=3.0,
        fb_allow_psi=1500.0,
    )
    assert center_to_center.passed is False
    assert center_to_center.measured == pytest.approx(sigma_bad)
    clear = check_lagging_flexure(
        pressure=400.0,
        clear_span=4.0,
        thickness_in=3.0,
        fb_allow_psi=1500.0,
    )
    assert clear.passed is True
    assert clear.measured == pytest.approx((400.0 * 4.0 ** 2 / 8.0) * 12.0 / 18.0)
    boundary = check_lagging_flexure(
        pressure=200.0,
        clear_span=4.0,
        thickness_in=2.0,
        fb_allow_psi=2000.0,
    )
    assert boundary.passed is True
    assert boundary.measured == pytest.approx(600.0)
    thin = check_lagging_flexure(
        pressure=200.0,
        clear_span=4.0,
        thickness_in=1.999,
        fb_allow_psi=2000.0,
    )
    assert thin.passed is False
    assert 'minimum' in thin.message
    unit = check_lagging_flexure(
        pressure=300.0,
        clear_span=5.0,
        thickness_in=4.0,
        fb_allow_psi=1500.0,
        unit_system='si',
    )
    assert unit.passed is False
    assert 'US customary' in unit.message
    mix = check_lagging_flexure(
        pressure=15.0,
        clear_span=5.0,
        thickness_in=3.0,
        fb_allow_psi=1500.0,
    )
    assert mix.passed is False
    assert 'mix-up' in mix.message


def test_osha_protective_system_limits():
    shallow = check_osha_protective_system(
        depth_ft=5.0,
        protective_system_provided=False,
        soil_type='b',
    )
    assert shallow.passed is True
    trigger = check_osha_protective_system(
        depth_ft=5.01,
        protective_system_provided=False,
        soil_type='B',
    )
    assert trigger.passed is False
    type_c_ok = check_osha_protective_system(
        depth_ft=12.0,
        protective_system_provided=False,
        soil_type='C',
        slope_horizontal_to_vertical=1.5,
    )
    assert type_c_ok.passed is True
    type_a_slope_on_c = check_osha_protective_system(
        depth_ft=12.0,
        protective_system_provided=False,
        soil_type='C',
        slope_horizontal_to_vertical=0.75,
    )
    assert type_a_slope_on_c.passed is False
    assert type_a_slope_on_c.expected == pytest.approx(1.5)
    at_20 = check_osha_protective_system(
        depth_ft=20.0,
        protective_system_provided=False,
        soil_type='C',
        slope_horizontal_to_vertical=1.5,
    )
    assert at_20.passed is True
    over_20 = check_osha_protective_system(
        depth_ft=20.1,
        protective_system_provided=False,
        soil_type='C',
        slope_horizontal_to_vertical=1.5,
    )
    assert over_20.passed is False
    shielded = check_osha_protective_system(
        depth_ft=24.0,
        protective_system_provided=True,
        soil_type='A',
    )
    assert shielded.passed is True
    bad_soil = check_osha_protective_system(
        depth_ft=8.0,
        protective_system_provided=True,
        soil_type='D',
    )
    assert bad_soil.passed is False


def test_verify_deliverables_extracted_tree_passes(tmp_path):
    (tmp_path / 'filesystem').mkdir()
    (tmp_path / 'app' / 'output').mkdir(parents=True)
    (tmp_path / 'app' / 'tools' / '.apps_data').mkdir(parents=True)
    (tmp_path / 'filesystem' / 'cover.txt').write_text('index', encoding='utf-8')
    (tmp_path / 'app' / 'output' / 'shoring_calc.json').write_text(
        json.dumps({'shoring': 'revised', 'embedment_ft': 20.5, 'basal_heave_fs': 2.2}),
        encoding='utf-8',
    )
    (tmp_path / 'app' / 'tools' / '.apps_data' / 'run.txt').write_text('session', encoding='utf-8')
    report = verify_deliverables(
        tmp_path,
        final_message='Revised shoring embedment is 20.5 ft and basal heave FS is 2.2',
    )
    assert report['passed'] is True
    assert report['blocking_errors'] == []
    assert report['score_estimate'] == 1.0
    assert all(item['passed'] for item in report['checks'])
    assert {item['name'] for item in report['checks']} >= {
        'zip_integrity',
        'deliverable:filesystem/',
        'deliverable:app/output/',
        'deliverable:app/tools/.apps_data/',
        'design_record_numbers',
        'final_message',
    }


def test_verify_deliverables_zip_passes(tmp_path):
    archive = tmp_path / 'package.zip'
    with zipfile.ZipFile(archive, 'w') as handle:
        handle.writestr('filesystem/readme.txt', 'revised shoring design file')
        handle.writestr(
            'app/output/shoring_calc.json',
            json.dumps({'shoring': 'revised', 'embedment_ft': 20.5}),
        )
        handle.writestr('app/tools/.apps_data/meta.csv', 'item,value, strut_kip,41.6')
    report = verify_deliverables(
        tmp_path,
        final_message='Revised shoring embedment is 20.5 ft',
    )
    assert report['passed'] is True
    assert report['blocking_errors'] == []
    assert report['score_estimate'] == 1.0


def test_verify_deliverables_rejects_bad_packages(tmp_path):
    missing = verify_deliverables(tmp_path / 'does-not-exist', final_message='shoring 1')
    assert missing['passed'] is False
    assert missing['score_estimate'] == 0.0
    assert 'root_dir missing' in missing['blocking_errors']
    bad = tmp_path / 'bad.zip'
    bad.write_bytes(b'not-a-zip')
    corrupt = verify_deliverables(tmp_path, final_message='')
    assert corrupt['passed'] is False
    assert 'corrupt zip' in corrupt['blocking_errors']
    empty_root = tmp_path / 'emptycase'
    empty_root.mkdir()
    with zipfile.ZipFile(empty_root / 'empty.zip', 'w'):
        pass
    empty = verify_deliverables(empty_root, final_message='no numbers here')
    assert empty['passed'] is False
    assert 'empty zip' in empty['blocking_errors']
    partial = tmp_path / 'partial'
    partial.mkdir()
    (partial / 'filesystem').mkdir()
    (partial / 'filesystem' / 'note.txt').write_text('shoring embedment 10 ft', encoding='utf-8')
    report = verify_deliverables(partial, final_message='Shoring embedment is 10 ft')
    assert report['passed'] is False
    assert any('app/output/' in err for err in report['blocking_errors'])
    assert any('app/tools/.apps_data/' in err for err in report['blocking_errors'])
