'''Pytest suite for the condenser-water heat-rejection life-cycle cost verifier.'''

import json
import zipfile
from pathlib import Path

import pytest

from harness.domain_verifiers.verifier_heat_rejection_life_cycle_cost import (
    BTU_H_PER_TON,
    EVAP_GPM_PER_GPM_F,
    HEAT_BTU_H_PER_GPM_F,
    HOURS_PER_YEAR,
    KW_PER_HP,
    MIN_PRACTICAL_APPROACH_F,
    TASK_SPEC,
    WATER_HP_DIVISOR,
    annual_energy_kwh,
    blowdown_gpm,
    check_condenser_heat_rejection,
    check_discount_escalation_basis,
    check_discount_rate_decimal,
    check_life_cycle_cost,
    check_makeup_water_balance,
    check_pump_and_runtime,
    check_range_temperature_unit,
    check_tower_approach,
    condenser_heat_rejection_btu_h,
    drift_gpm,
    evaporation_gpm,
    life_cycle_cost,
    makeup_gpm,
    pump_input_kw,
    single_present_worth,
    tons_from_btu_h,
    upv_escalating,
    upw_uniform,
    verify_deliverables,
)


def _zip_path(root: Path) -> Path:
    path = root / TASK_SPEC['deliverables'][0].lstrip('/')
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _valid_payload() -> dict:
    return {
        'initial_cost': 250000,
        'lcc_total': 610000,
        'study_period_years': 20,
        'discount_rate': 0.03,
        'heat_rejection_tons': 500,
    }


def _write_summary(path: Path, payload: dict) -> None:
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('lcc_summary.json', json.dumps(payload))


def test_task_spec_metadata():
    assert TASK_SPEC['id'] == 'heat-rejection-life-cycle-cost'
    assert TASK_SPEC['title'] == 'Life-cycle cost of a condenser-water heat rejection replacement'
    assert TASK_SPEC['domain'] == 'Mechanical engineering'
    assert TASK_SPEC['grading'] == 'checks'
    assert TASK_SPEC['deliverables'] == [
        '/filesystem/final_batch4__mechanical_task3_ct_heat_lcc__blind/output/submission.zip'
    ]
    assert len(TASK_SPEC['fatal_traps']) >= 6
    blob = ' '.join(TASK_SPEC['governing_standards'])
    assert 'NIST Handbook 135' in blob
    assert '10 CFR 436' in blob
    assert 'ASTM E917' in blob
    assert 'ASHRAE Standard 90.1' in blob
    assert 'CTI ATC-105' in blob
    assert 'ASME PTC 23' in blob
    assert HEAT_BTU_H_PER_GPM_F == 500.0
    assert BTU_H_PER_TON == 12000.0
    assert EVAP_GPM_PER_GPM_F == 0.001
    assert WATER_HP_DIVISOR == 3960.0
    assert KW_PER_HP == 0.746
    assert HOURS_PER_YEAR == 8760.0
    assert MIN_PRACTICAL_APPROACH_F == 5.0


def test_heat_rejection_nominal_tons_and_btuh_trap():
    q_btu_h = condenser_heat_rejection_btu_h(2, 12)
    assert q_btu_h == 12000.0
    assert tons_from_btu_h(q_btu_h) == 1.0
    nominal = check_condenser_heat_rejection(1000, 10)
    assert nominal.passed is True
    assert nominal.measured == pytest.approx(500.0 * 1000.0 * 10.0 / 12000.0)
    claimed = check_condenser_heat_rejection(2, 12, claimed_tons=1.0)
    assert claimed.passed is True
    assert claimed.measured == pytest.approx(1.0)
    btu_trap = check_condenser_heat_rejection(2, 12, claimed_tons=q_btu_h)
    assert btu_trap.passed is False
    assert btu_trap.severity == 'critical'
    assert '12000' in btu_trap.message
    mismatch = check_condenser_heat_rejection(2, 12, claimed_tons=50.0)
    assert mismatch.passed is False
    assert mismatch.severity == 'major'
    wide_range = check_condenser_heat_rejection(100, 50)
    assert wide_range.passed is False
    assert wide_range.expected == 40.0
    assert check_condenser_heat_rejection(0, 10).passed is False
    assert check_condenser_heat_rejection(100, -5).passed is False
    with pytest.raises(ValueError):
        condenser_heat_rejection_btu_h(-1, 10)
    with pytest.raises(ValueError):
        tons_from_btu_h(0)


def test_approach_thermodynamic_and_selection_limits():
    ok = check_tower_approach(85, 78)
    assert ok.passed is True
    assert ok.measured == 7.0
    at_minimum = check_tower_approach(83, 78)
    assert at_minimum.passed is True
    assert at_minimum.measured == 5.0
    below = check_tower_approach(82, 78)
    assert below.passed is False
    assert below.severity == 'major'
    assert below.measured == 4.0
    saturated = check_tower_approach(78, 78)
    assert saturated.passed is False
    assert saturated.severity == 'critical'
    assert saturated.measured == 0.0
    crossed = check_tower_approach(70, 78)
    assert crossed.passed is False
    assert crossed.severity == 'critical'
    assert crossed.measured == -8.0
    custom = check_tower_approach(84, 80, min_approach_f=3.0)
    assert custom.passed is True
    strict = check_tower_approach(84, 80, min_approach_f=5.0)
    assert strict.passed is False


def test_makeup_water_balance_and_unit_traps():
    assert blowdown_gpm(20.0, 5.0) == 5.0
    assert drift_gpm(2000.0, 0.0) == 0.0
    evap = evaporation_gpm(800, 10)
    makeup = makeup_gpm(800, 10, 4, 0.0)
    assert evap == pytest.approx(0.001 * 800 * 10)
    assert makeup / evap == pytest.approx(4.0 / 3.0)
    assert makeup == pytest.approx(evap + evap / 3.0)
    balanced = check_makeup_water_balance(800, 10, 4, 0.0, claimed_makeup_gpm=makeup)
    assert balanced.passed is True
    assert balanced.measured == pytest.approx(makeup)
    evaporation_only = check_makeup_water_balance(800, 10, 4, 0.0, claimed_makeup_gpm=evap)
    assert evaporation_only.passed is False
    assert evaporation_only.severity == 'critical'
    assert 'blowdown' in evaporation_only.message
    at_cycle_limit = check_makeup_water_balance(1000, 10, 12, 0.0)
    assert at_cycle_limit.passed is True
    high_cycles = check_makeup_water_balance(1000, 10, 12.01, 0.0)
    assert high_cycles.passed is False
    assert high_cycles.severity == 'major'
    assert check_makeup_water_balance(1000, 10, 1, 0.0).passed is False
    assert check_makeup_water_balance(1000, 10, 0.5, 0.0).severity == 'critical'
    with pytest.raises(ValueError):
        blowdown_gpm(10.0, 1.0)
    with pytest.raises(ValueError):
        drift_gpm(1000.0, 0.01)
    assert check_makeup_water_balance(1000, 10, 4, 0.01).passed is False
    assert check_range_temperature_unit(10, 'F').passed is True
    assert check_range_temperature_unit(10, 'degF').passed is True
    assert check_range_temperature_unit(12, '\u00b0F').passed is True
    celsius = check_range_temperature_unit(10, 'C')
    assert celsius.passed is False
    assert celsius.severity == 'critical'
    assert check_range_temperature_unit(10, '\u00b0C').passed is False
    assert check_range_temperature_unit(10, 'Celsius').passed is False
    assert check_range_temperature_unit(10, 'K').passed is False
    assert check_range_temperature_unit(0, 'F').passed is False
    assert check_range_temperature_unit(10, 'Rankine').passed is False


def test_present_worth_factors_and_lcc_components():
    assert upw_uniform(0.1, 1) == pytest.approx(1.0 / 1.1)
    assert upv_escalating(0.03, 0.0, 1) == pytest.approx(1.0 / 1.03)
    assert upv_escalating(0.03, 0.03, 10) == pytest.approx(10.0 / 1.03)
    assert upv_escalating(0.04, 0.04, 15) == pytest.approx(15.0 / 1.04)
    for years in (1, 10, 25):
        assert upv_escalating(0.03, 0.0, years) == pytest.approx(upw_uniform(0.03, years))
    assert upv_escalating(0.03, 0.04, 20) > upv_escalating(0.03, 0.0, 20)
    assert upv_escalating(0.03, -0.02, 5) > 0.0
    assert upv_escalating(0.03, -0.02, 5) < upv_escalating(0.03, 0.0, 5)
    assert single_present_worth(1000, 0.03, 0) == 1000
    compound = single_present_worth(5000, 0.03, 10)
    simple = 5000 / (1 + 0.03 * 10)
    assert compound == pytest.approx(5000 / ((1.03) ** 10))
    assert abs(compound - simple) / simple > 0.01
    capital_only = life_cycle_cost(100000, 0, 0, 0, 0.03, 0.0, 0.0, 10)
    assert capital_only == pytest.approx(100000)
    with_residual = life_cycle_cost(100000, 0, 0, 0, 0.03, 0.0, 0.0, 10, residual_value=20000)
    credit = single_present_worth(20000, 0.03, 10)
    assert with_residual == pytest.approx(100000 - credit)
    assert with_residual < capital_only
    base = life_cycle_cost(10000, 0, 0, 0, 0.03, 0.0, 0.0, 20)
    with_replacement = life_cycle_cost(
        10000, 0, 0, 0, 0.03, 0.0, 0.0, 20, replacement_cost=4000, replacement_year=15
    )
    assert with_replacement == pytest.approx(base + single_present_worth(4000, 0.03, 15))
    total = life_cycle_cost(
        1000.0,
        100.0,
        40.0,
        25.0,
        0.03,
        0.02,
        0.01,
        8,
        replacement_cost=200.0,
        replacement_year=4,
        residual_value=150.0,
    )
    manual = (
        1000.0
        + single_present_worth(200.0, 0.03, 4)
        + 100.0 * upv_escalating(0.03, 0.02, 8)
        + 40.0 * upv_escalating(0.03, 0.01, 8)
        + 25.0 * upw_uniform(0.03, 8)
        - single_present_worth(150.0, 0.03, 8)
    )
    assert total == pytest.approx(manual)
    checked = check_life_cycle_cost(
        10000, 2000, 500, 300, 0.03, 0.01, 0.0, 20, residual_value=1000, operating_hours=2000
    )
    assert checked.passed is True
    assert checked.measured == pytest.approx(
        life_cycle_cost(10000, 2000, 500, 300, 0.03, 0.01, 0.0, 20, residual_value=1000)
    )
    omitted = check_life_cycle_cost(100000, 0, 0, 0, 0.03, 0.0, 0.0, 10, operating_hours=2500)
    assert omitted.passed is False
    assert omitted.severity == 'critical'
    wrapped_negative = check_life_cycle_cost(1000, 0, 0, 0, 0.03, 0.0, 0.0, 5, residual_value=-10)
    assert wrapped_negative.passed is False
    with pytest.raises(ValueError):
        upw_uniform(0.03, 0)
    with pytest.raises(ValueError):
        upv_escalating(0.03, -1.0, 5)
    with pytest.raises(ValueError):
        life_cycle_cost(100000, 0, 0, 0, 0.03, 0.0, 0.0, 10, replacement_cost=50000, replacement_year=30)
    with pytest.raises(ValueError):
        life_cycle_cost(1000, 0, 0, 0, 0.03, 0.0, 0.0, 10, replacement_cost=100)
    with pytest.raises(ValueError):
        life_cycle_cost(100000, 5000, 0, 0, 3.0, 0.0, 0.0, 10)
    with pytest.raises(ValueError):
        life_cycle_cost(-5, 0, 0, 0, 0.03, 0.0, 0.0, 5)


def test_discount_basis_percent_trap():
    assert check_discount_rate_decimal(0.03).passed is True
    assert check_discount_rate_decimal(0.20).passed is True
    percent = check_discount_rate_decimal(3)
    assert percent.passed is False
    assert percent.severity == 'critical'
    assert percent.measured == 3
    assert percent.expected == 0.03
    assert check_discount_rate_decimal(0.0).passed is False
    assert check_discount_rate_decimal(0.21).passed is False
    assert check_discount_rate_decimal(0.49).passed is False
    real_ok = check_discount_escalation_basis(0.03, 0.01, 0.0, 'real')
    assert real_ok.passed is True
    real_inflated = check_discount_escalation_basis(0.03, 0.02, 0.02, 'real')
    assert real_inflated.passed is False
    assert real_inflated.severity == 'critical'
    nominal_ok = check_discount_escalation_basis(0.05, 0.01, 0.02, 'nominal')
    assert nominal_ok.passed is True
    nominal_missing_inflation = check_discount_escalation_basis(0.05, 0.0, 0.0, 'nominal')
    assert nominal_missing_inflation.passed is False
    nominal_rate_too_low = check_discount_escalation_basis(0.03, 0.04, 0.04, 'nominal')
    assert nominal_rate_too_low.passed is False
    assert check_discount_escalation_basis(0.03, 0.0, 0.0, 'mixed').passed is False
    assert check_discount_escalation_basis(3.0, 0.0, 0.0, 'real').passed is False


def test_pump_power_and_hours_bounds():
    kw = pump_input_kw(3960, 1.0, 1.0, 1.0)
    assert kw == pytest.approx(0.746)
    expected = (1000 * 50 * 1.0 * 0.746) / (3960 * 0.75 * 0.95)
    assert pump_input_kw(1000, 50, 0.75, 0.95) == pytest.approx(expected)
    assert annual_energy_kwh(10, 8760) == pytest.approx(87600)
    full_year = check_pump_and_runtime(3960, 1, 1, 1, 8760)
    assert full_year.passed is True
    assert full_year.measured == pytest.approx(0.746 * 8760)
    assert check_pump_and_runtime(3960, 1, 1, 1, 8761).passed is False
    assert check_pump_and_runtime(100, 50, 1.01, 0.9, 1000).passed is False
    assert check_pump_and_runtime(100, 50, 0.8, 0.0, 1000).passed is False
    assert check_pump_and_runtime(100, -5, 0.7, 0.9, 100).passed is False
    with pytest.raises(ValueError):
        annual_energy_kwh(10, 8760.1)
    with pytest.raises(ValueError):
        pump_input_kw(100, 40, 1.2, 0.9)


def test_deliverable_package_passes(tmp_path: Path):
    _write_summary(_zip_path(tmp_path), _valid_payload())
    result = verify_deliverables(tmp_path, final_message='')
    assert result['passed'] is True
    assert result['score_estimate'] == 100.0
    assert result['blocking_errors'] == []
    assert result['checks']
    assert all(item['passed'] for item in result['checks'])
    names = {item['name'] for item in result['checks']}
    assert 'lcc_summary_present' in names
    assert 'discount_rate_decimal' in names
    assert 'lcc_magnitude' in names


def test_deliverable_missing_empty_and_corrupt(tmp_path: Path):
    missing_root = verify_deliverables(tmp_path / 'does-not-exist')
    assert missing_root['passed'] is False
    assert missing_root['blocking_errors']
    missing = verify_deliverables(tmp_path)
    assert missing['passed'] is False
    assert missing['score_estimate'] == 50.0
    assert any('Missing deliverable' in message for message in missing['blocking_errors'])
    empty_file = _zip_path(tmp_path)
    empty_file.write_bytes(b'')
    empty_bytes = verify_deliverables(tmp_path)
    assert empty_bytes['passed'] is False
    assert any('empty' in message.lower() for message in empty_bytes['blocking_errors'])
    empty_archive = _zip_path(tmp_path)
    with zipfile.ZipFile(empty_archive, 'w'):
        pass
    empty_zip = verify_deliverables(tmp_path)
    assert empty_zip['passed'] is False
    assert any('no files' in message.lower() for message in empty_zip['blocking_errors'])
    assert empty_zip['score_estimate'] == pytest.approx(66.6667, abs=1e-4)
    corrupt = _zip_path(tmp_path)
    corrupt.write_bytes(b'not a zip')
    bad = verify_deliverables(tmp_path)
    assert bad['passed'] is False
    assert any('valid ZIP' in message for message in bad['blocking_errors'])


def test_deliverable_schema_rate_and_magnitude_failures(tmp_path: Path):
    path = _zip_path(tmp_path)
    _write_summary(path, {'initial_cost': 1})
    incomplete = verify_deliverables(tmp_path)
    assert incomplete['passed'] is False
    assert any('missing keys' in message for message in incomplete['blocking_errors'])
    broken = dict(_valid_payload())
    broken['discount_rate'] = 3
    _write_summary(path, broken)
    percent_rate = verify_deliverables(tmp_path)
    assert percent_rate['passed'] is False
    rate_checks = [item for item in percent_rate['checks'] if item['name'] == 'discount_rate_decimal']
    assert rate_checks and rate_checks[0]['passed'] is False
    zero_total = dict(_valid_payload())
    zero_total['lcc_total'] = 0
    _write_summary(path, zero_total)
    zero = verify_deliverables(tmp_path)
    assert zero['passed'] is False
    assert any(item['name'] == 'lcc_magnitude' and item['passed'] is False for item in zero['checks'])
    fractional_years = dict(_valid_payload())
    fractional_years['study_period_years'] = 20.5
    _write_summary(path, fractional_years)
    years = verify_deliverables(tmp_path)
    assert years['passed'] is False
    assert any(item['name'] == 'study_period' and item['passed'] is False for item in years['checks'])
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('lcc_summary.json', '{not json')
    invalid = verify_deliverables(tmp_path)
    assert invalid['passed'] is False
    assert any('not valid JSON' in message for message in invalid['blocking_errors'])


def _full_heat_payload(**overrides) -> dict:
    flow_gpm = 1000.0
    range_f = 10.0
    tons = flow_gpm * range_f * 500.0 / 12000.0
    payload = {
        'initial_cost': 100000.0,
        'lcc_total': 180000.0,
        'study_period_years': 20,
        'discount_rate': 0.03,
        'heat_rejection_tons': tons,
        'dollar_basis': 'real',
        'general_inflation': 0.0,
        'energy_escalation': 0.0,
        'annual_energy_cost': 4000.0,
        'annual_water_cost': 800.0,
        'annual_om_cost': 500.0,
    }
    payload.update(overrides)
    return payload


def test_heat_negative_controls_basis_and_first_cost_only(tmp_path: Path):
    path = _zip_path(tmp_path)

    _write_summary(path, _full_heat_payload(dollar_basis='nominal', discount_rate=0.05, general_inflation=0.0))
    nom_zero = verify_deliverables(tmp_path)
    assert nom_zero['passed'] is False
    assert any(c['name'] == 'discount_escalation_basis' and not c['passed'] for c in nom_zero['checks'])

    _write_summary(path, _full_heat_payload(dollar_basis='real', discount_rate=0.03, general_inflation=0.02, energy_escalation=0.02))
    real_inf = verify_deliverables(tmp_path)
    assert real_inf['passed'] is False
    assert any(c['name'] == 'discount_escalation_basis' and not c['passed'] for c in real_inf['checks'])

    _write_summary(path, _full_heat_payload(lcc_total=100000.0, annual_energy_cost=0.0, annual_water_cost=0.0, annual_om_cost=0.0))
    first_only = verify_deliverables(tmp_path)
    assert first_only['passed'] is False
    assert any(c['name'] == 'lcc_operating_present_worth' and not c['passed'] for c in first_only['checks'])

    _write_summary(path, _valid_payload() | {'lcc_total': 250000})
    minimal_first_only = verify_deliverables(tmp_path)
    assert minimal_first_only['passed'] is False
    assert any(c['name'] == 'lcc_operating_present_worth' and not c['passed'] for c in minimal_first_only['checks'])

    base_lcc = life_cycle_cost(100000.0, 4000.0, 800.0, 500.0, 0.03, 0.0, 0.0, 20, residual_value=0.0)
    pw_res = single_present_worth(30000.0, 0.03, 20)
    _write_summary(path, _full_heat_payload(residual_value=30000.0, lcc_total=base_lcc + pw_res))
    added_res = verify_deliverables(tmp_path)
    assert added_res['passed'] is False
    assert any(c['name'] == 'life_cycle_cost' and not c['passed'] for c in added_res['checks'])


def test_heat_negative_controls_physics_and_nonfinite_bool(tmp_path: Path):
    path = _zip_path(tmp_path)

    _write_summary(path, _full_heat_payload(flow_gpm=1000.0, range_f=10.0, heat_rejection_tons=500.0 * 1000.0 * 10.0))
    btuh_as_tons = verify_deliverables(tmp_path)
    assert btuh_as_tons['passed'] is False
    assert any(c['name'] == 'condenser_heat_rejection' and not c['passed'] for c in btuh_as_tons['checks'])

    _write_summary(path, _full_heat_payload(flow_gpm=1000.0, range_f=10.0, range_unit='C'))
    celsius = verify_deliverables(tmp_path)
    assert celsius['passed'] is False
    assert any(c['name'] == 'evaporation_range_unit' and not c['passed'] for c in celsius['checks'])

    _write_summary(path, _full_heat_payload(leaving_water_f=78.0, wet_bulb_f=78.0))
    approach = verify_deliverables(tmp_path)
    assert approach['passed'] is False
    assert any(c['name'] == 'tower_approach' and not c['passed'] for c in approach['checks'])

    _write_summary(path, _full_heat_payload(flow_gpm=1000.0, range_f=10.0, cycles=4.0, claimed_makeup_gpm=10.0))
    evap_only = verify_deliverables(tmp_path)
    assert evap_only['passed'] is False
    assert any(c['name'] == 'makeup_water_balance' and not c['passed'] for c in evap_only['checks'])

    _write_summary(
        path,
        _full_heat_payload(flow_gpm=1000.0, head_ft=50.0, eta_pump=0.8, eta_motor=0.95, equivalent_full_load_hours=9000.0),
    )
    bad_hours = verify_deliverables(tmp_path)
    assert bad_hours['passed'] is False
    assert any(c['name'] == 'pump_power_and_runtime' and not c['passed'] for c in bad_hours['checks'])

    _write_summary(path, _full_heat_payload(study_period_years=True))
    bool_years = verify_deliverables(tmp_path)
    assert bool_years['passed'] is False
    assert any(c['name'] == 'lcc_summary_numbers' and not c['passed'] for c in bool_years['checks'])

    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr(
            'lcc_summary.json',
            '{"initial_cost": 100000, "lcc_total": NaN, "study_period_years": 20, "discount_rate": 0.03, "heat_rejection_tons": 416.7}',
        )
    nan_res = verify_deliverables(tmp_path)
    assert nan_res['passed'] is False
    assert any(c['name'] == 'lcc_summary_numbers' and not c['passed'] for c in nan_res['checks'])


def test_heat_real_and_nominal_boundaries_pass(tmp_path: Path):
    path = _zip_path(tmp_path)
    mk = makeup_gpm(1000.0, 10.0, 4.0)
    lcc = life_cycle_cost(100000.0, 4000.0, 800.0, 500.0, 0.03, 0.0, 0.0, 20, residual_value=15000.0)
    _write_summary(
        path,
        _full_heat_payload(
            lcc_total=lcc,
            residual_value=15000.0,
            flow_gpm=1000.0,
            range_f=10.0,
            range_unit='F',
            leaving_water_f=83.0,
            wet_bulb_f=78.0,
            cycles=4.0,
            claimed_makeup_gpm=mk,
            head_ft=50.0,
            eta_pump=0.8,
            eta_motor=0.95,
            equivalent_full_load_hours=4000.0,
        ),
    )
    real_res = verify_deliverables(tmp_path)
    assert real_res['passed'] is True
    assert real_res['blocking_errors'] == []

    _write_summary(
        path,
        _full_heat_payload(
            discount_rate=0.20,
            dollar_basis='nominal',
            general_inflation=0.02,
            energy_escalation=0.02,
            study_period_years=1,
            lcc_total=105000.0,
        ),
    )
    nominal_cap = verify_deliverables(tmp_path)
    assert nominal_cap['passed'] is True
    assert nominal_cap['blocking_errors'] == []
