# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

'''Condenser-water heat-rejection replacement life-cycle cost verifier.

US customary units throughout.

Heat rejection (industry condenser-water factor):
    Q_Btu_per_h = 500 * flow_gpm * range_F
    500 stands for 8.34 lb/gal * 60 min/h * 1 Btu/(lb-F), rounded from 500.4.
    tons = Q_Btu_per_h / 12000

Evaporation rule of thumb (ASHRAE/CTI: about 1 percent of circulation per 10 F of range):
    evaporation_gpm = 0.001 * flow_gpm * range_F
    Derivation: lb/h evaporated = Q / h_fg with h_fg = 1000 Btu/lb, then
    gpm = (Q/1000) / (8.34*60). Combined with the rounded 500 factor this is 0.000999,
    so the 0.001 coefficient is the accepted engineering rule. It is per degree Fahrenheit.

Blowdown and drift:
    blowdown_gpm = evaporation_gpm / (cycles - 1), cycles > 1
    drift_gpm = drift_fraction * flow_gpm
    makeup_gpm = evaporation + blowdown + drift

Pump wire input:
    kW = flow_gpm * head_ft * specific_gravity * 0.746 / (3960 * eta_pump * eta_motor)
    3960 is the standard water-horsepower divisor (33000 ft-lbf/min/hp / 8.33 lb/gal).
    0.746 kW/hp is the conventional mechanical-horsepower conversion.
    Equivalent full-load hours must lie in [0, 8760].

Present worth (NIST Handbook 135, end-of-year payments). The base annual energy or
water amount is the year-1 price; escalation applies in later years:
    UPV*(d, e, n) = (1 - ((1+e)/(1+d))**n) / (d - e)    if d != e
    UPV*(d, e, n) = n / (1+d)                            if d == e
    UPW(d, n) = ((1+d)**n - 1) / (d * (1+d)**n)
    P = F / (1+d)**n
    LCC = initial + PW(replacement) + PW(energy) + PW(water) + PW(O&M) - PW(residual)
Discount rates are decimals (0.03 means 3 percent) and must match real vs nominal dollars.
'''

from __future__ import annotations

import json
import math
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

HEAT_BTU_H_PER_GPM_F = 500.0
BTU_H_PER_TON = 12000.0
EVAP_GPM_PER_GPM_F = 0.001
WATER_HP_DIVISOR = 3960.0
KW_PER_HP = 0.746
HOURS_PER_YEAR = 8760.0
MIN_PRACTICAL_APPROACH_F = 5.0
MAX_REASONABLE_DRIFT_FRACTION = 0.002
MAX_OPEN_TOWER_CYCLES = 12.0
DISCOUNT_RATE_DECIMAL_MAX = 0.20
STUDY_YEARS_MAX = 40
_RATE_ABS_EPS = 1e-12

REQUIRED_LCC_KEYS = (
    'initial_cost',
    'lcc_total',
    'study_period_years',
    'discount_rate',
    'heat_rejection_tons',
)

BASIS_KEYS = (
    'dollar_basis',
    'general_inflation',
    'energy_escalation',
)

ANNUAL_COST_KEYS = (
    'annual_energy_cost',
    'annual_water_cost',
    'annual_om_cost',
)

TASK_SPEC: dict[str, Any] = {
    'id': 'heat-rejection-life-cycle-cost',
    'title': 'Life-cycle cost of a condenser-water heat rejection replacement',
    'domain': 'Mechanical engineering',
    'grading': 'checks',
    'deliverables': [
        '/filesystem/final_batch4__mechanical_task3_ct_heat_lcc__blind/output/submission.zip'
    ],
    'governing_standards': [
        'NIST Handbook 135 Life-Cycle Costing Manual for the Federal Energy Management Program',
        '10 CFR 436 Subpart A Methodology and Procedures for Life Cycle Cost Analyses',
        'ASTM E917 Standard Practice for Measuring Life-Cycle Costs of Buildings and Building Systems',
        'OMB Circular A-94 Guidelines and Discount Rates for Benefit-Cost Analysis of Federal Programs',
        'ASHRAE Standard 90.1 Energy Standard for Sites and Buildings Except Low-Rise Residential Buildings',
        'CTI ATC-105 Acceptance Test Code for Water Cooling Towers',
        'CTI STD-201 Standard for the Certification of Water-Cooling Tower Thermal Performance',
        'ASME PTC 23-2003 Atmospheric Water Cooling Equipment',
    ],
    'fatal_traps': [
        'Mixing a nominal discount rate with constant (real) dollar cash flows, or a real discount rate with inflated cash flows, which double-counts or drops inflation relative to NIST Handbook 135 and 10 CFR 436.',
        'Entering the discount rate as a percent (for example 3) instead of a decimal (0.03), which collapses present-worth factors toward zero and understates life-cycle operating cost.',
        'Cycles of concentration less than or equal to 1, which makes blowdown undefined or negative and breaks the condenser-water mass balance.',
        'Cooling-tower approach less than or equal to zero (leaving water temperature at or below entering wet-bulb), which is thermodynamically impossible for an open evaporative tower.',
        'Applying the 0.001 gpm-per-gpm-per-degree evaporation coefficient to a range stated in Celsius; the coefficient is defined per degree Fahrenheit (10 C of range is 18 F).',
        'Reporting condenser heat rejection from 500*gpm*range as tons, or forgetting the 12000 Btu/h per ton conversion.',
        'Omitting blowdown (and drift) from makeup water so water cost is only evaporation, understating makeup by the factor cycles/(cycles-1).',
        'Treating residual or salvage value as a positive cost, or failing to subtract its present worth; using arithmetic (1+d)*n instead of compound (1+d)**n.',
        'Annual equivalent full-load hours greater than 8760, or pump/fan efficiency outside the open interval (0, 1].',
        'Life-cycle cost reduced to first cost only, with energy, water, and O&M present worth omitted for a heat-rejection plant that operates many hours per year.',
    ],
}


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: float | None
    expected: float | None


def _finite(value: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _require_year_count(years: int, label: str) -> int:
    if isinstance(years, bool) or not isinstance(years, int):
        raise ValueError(f'{label} must be an int')
    if years < 1:
        raise ValueError(f'{label} must be >= 1')
    return years


def condenser_heat_rejection_btu_h(flow_gpm: float, range_f: float) -> float:
    if not _finite(flow_gpm) or not _finite(range_f):
        raise ValueError('flow_gpm and range_f must be finite')
    if flow_gpm <= 0.0 or range_f <= 0.0:
        raise ValueError('flow_gpm and range_f must be positive')
    return HEAT_BTU_H_PER_GPM_F * float(flow_gpm) * float(range_f)


def tons_from_btu_h(q_btu_h: float) -> float:
    if not _finite(q_btu_h) or q_btu_h <= 0.0:
        raise ValueError('q_btu_h must be positive and finite')
    return float(q_btu_h) / BTU_H_PER_TON


def check_condenser_heat_rejection(
    flow_gpm: float,
    range_f: float,
    claimed_tons: float | None = None,
    ton_rtol: float = 0.01,
) -> CheckResult:
    name = 'condenser_heat_rejection'
    try:
        q_btu_h = condenser_heat_rejection_btu_h(flow_gpm, range_f)
        tons = tons_from_btu_h(q_btu_h)
    except ValueError as exc:
        return CheckResult(name, False, 'critical', str(exc), None, None)
    if range_f > 40.0:
        return CheckResult(
            name,
            False,
            'major',
            'Condenser-water range exceeds 40 F, outside normal comfort and process tower practice.',
            float(range_f),
            40.0,
        )
    if not _finite(ton_rtol) or ton_rtol <= 0.0:
        return CheckResult(name, False, 'critical', 'ton_rtol must be positive and finite.', None, None)
    if claimed_tons is None:
        return CheckResult(
            name,
            True,
            'info',
            'Q from 500*gpm*range_F, tons = Q/12000.',
            tons,
            tons,
        )
    if not _finite(claimed_tons) or claimed_tons <= 0.0:
        measured = float(claimed_tons) if _finite(claimed_tons) else None
        return CheckResult(name, False, 'critical', 'Claimed tons must be a positive finite number.', measured, tons)
    if abs(claimed_tons - tons) / tons <= ton_rtol:
        return CheckResult(name, True, 'info', 'Claimed tons match 500*gpm*range_F/12000.', float(claimed_tons), tons)
    if abs(claimed_tons - q_btu_h) / q_btu_h <= ton_rtol:
        return CheckResult(
            name,
            False,
            'critical',
            'Claimed capacity is in Btu/h, not tons (missing /12000).',
            float(claimed_tons),
            tons,
        )
    return CheckResult(
        name,
        False,
        'major',
        'Claimed tons disagree with Q=500*gpm*range_F and tons=Q/12000.',
        float(claimed_tons),
        tons,
    )


def approach_f(leaving_water_f: float, wet_bulb_f: float) -> float:
    if not _finite(leaving_water_f) or not _finite(wet_bulb_f):
        raise ValueError('temperatures must be finite')
    return float(leaving_water_f) - float(wet_bulb_f)


def check_tower_approach(
    leaving_water_f: float,
    wet_bulb_f: float,
    min_approach_f: float = MIN_PRACTICAL_APPROACH_F,
) -> CheckResult:
    name = 'tower_approach'
    if not _finite(min_approach_f) or min_approach_f <= 0.0:
        return CheckResult(name, False, 'critical', 'min_approach_f must be positive and finite.', None, None)
    try:
        approach = approach_f(leaving_water_f, wet_bulb_f)
    except ValueError as exc:
        return CheckResult(name, False, 'critical', str(exc), None, min_approach_f)
    if approach <= 0.0:
        return CheckResult(
            name,
            False,
            'critical',
            'Approach <= 0 F: an open evaporative tower cannot cool to or below the entering wet bulb.',
            approach,
            float(min_approach_f),
        )
    if approach + 1e-9 < min_approach_f:
        return CheckResult(
            name,
            False,
            'major',
            'Approach is below the verifier selection minimum. Selections under 5 F are uncommon and costly.',
            approach,
            float(min_approach_f),
        )
    return CheckResult(
        name,
        True,
        'info',
        'Approach is thermodynamically feasible and meets the selection minimum.',
        approach,
        float(min_approach_f),
    )


def evaporation_gpm(flow_gpm: float, range_f: float) -> float:
    if not _finite(flow_gpm) or not _finite(range_f):
        raise ValueError('flow and range must be finite')
    if flow_gpm <= 0.0 or range_f <= 0.0:
        raise ValueError('flow_gpm and range_f must be positive')
    return EVAP_GPM_PER_GPM_F * float(flow_gpm) * float(range_f)


def blowdown_gpm(evaporation: float, cycles: float) -> float:
    if not _finite(evaporation) or not _finite(cycles):
        raise ValueError('evaporation and cycles must be finite')
    if evaporation < 0.0:
        raise ValueError('evaporation cannot be negative')
    if cycles <= 1.0:
        raise ValueError('cycles of concentration must be greater than 1')
    return float(evaporation) / (float(cycles) - 1.0)


def drift_gpm(flow_gpm: float, drift_fraction: float) -> float:
    if not _finite(flow_gpm) or not _finite(drift_fraction):
        raise ValueError('flow and drift fraction must be finite')
    if flow_gpm <= 0.0:
        raise ValueError('flow_gpm must be positive')
    if drift_fraction < 0.0 or drift_fraction > MAX_REASONABLE_DRIFT_FRACTION:
        raise ValueError('drift_fraction must be between 0 and 0.002 inclusive')
    return float(drift_fraction) * float(flow_gpm)


def makeup_gpm(
    flow_gpm: float,
    range_f: float,
    cycles: float,
    drift_fraction: float = 0.00005,
) -> float:
    evap = evaporation_gpm(flow_gpm, range_f)
    return evap + blowdown_gpm(evap, cycles) + drift_gpm(flow_gpm, drift_fraction)


def check_range_temperature_unit(range_value: float, unit: str) -> CheckResult:
    name = 'evaporation_range_unit'
    if not isinstance(unit, str):
        return CheckResult(name, False, 'critical', 'Temperature unit must be text.', None, None)
    normalized = ''.join(ch for ch in unit.strip().lower() if ch.isalpha())
    fahrenheit = {'f', 'degf', 'fahrenheit'}
    other = {'c', 'degc', 'celsius', 'k', 'kelvin'}
    if not _finite(range_value):
        return CheckResult(name, False, 'critical', 'Range is not finite.', None, None)
    if normalized in other:
        return CheckResult(
            name,
            False,
            'critical',
            'Evaporation coefficient 0.001 is per degree Fahrenheit, not Celsius or kelvin.',
            float(range_value),
            None,
        )
    if normalized not in fahrenheit:
        return CheckResult(name, False, 'major', f'Unrecognized temperature unit {unit!r}.', float(range_value), None)
    if range_value <= 0.0 or range_value > 40.0:
        return CheckResult(
            name,
            False,
            'major',
            'Fahrenheit range must be in (0, 40] for this condenser-water check.',
            float(range_value),
            10.0,
        )
    return CheckResult(name, True, 'info', 'Range unit is Fahrenheit and within bounds.', float(range_value), float(range_value))


def check_makeup_water_balance(
    flow_gpm: float,
    range_f: float,
    cycles: float,
    drift_fraction: float = 0.00005,
    claimed_makeup_gpm: float | None = None,
    claimed_rtol: float = 0.02,
) -> CheckResult:
    name = 'makeup_water_balance'
    try:
        evap = evaporation_gpm(flow_gpm, range_f)
        blowdown = blowdown_gpm(evap, cycles)
        drift = drift_gpm(flow_gpm, drift_fraction)
    except ValueError as exc:
        return CheckResult(name, False, 'critical', str(exc), None, None)
    if cycles > MAX_OPEN_TOWER_CYCLES:
        return CheckResult(
            name,
            False,
            'major',
            'Cycles of concentration exceed 12 for an open condenser-water tower without a demonstrated treatment program.',
            float(cycles),
            MAX_OPEN_TOWER_CYCLES,
        )
    makeup = evap + blowdown + drift
    if claimed_makeup_gpm is None:
        return CheckResult(name, True, 'info', 'Makeup equals evaporation + blowdown + drift.', makeup, makeup)
    if not _finite(claimed_makeup_gpm):
        return CheckResult(name, False, 'critical', 'Claimed makeup is not finite.', None, makeup)
    if abs(claimed_makeup_gpm - evap) <= max(1e-9, 0.02 * evap) and blowdown > 0.05 * evap:
        return CheckResult(
            name,
            False,
            'critical',
            'Claimed makeup matches evaporation only; blowdown was omitted.',
            float(claimed_makeup_gpm),
            makeup,
        )
    if abs(claimed_makeup_gpm - makeup) <= claimed_rtol * max(makeup, 1e-12):
        return CheckResult(name, True, 'info', 'Claimed makeup matches E + BD + drift.', float(claimed_makeup_gpm), makeup)
    return CheckResult(
        name,
        False,
        'major',
        'Claimed makeup disagrees with evaporation + blowdown + drift.',
        float(claimed_makeup_gpm),
        makeup,
    )


def upw_uniform(discount_rate: float, years: int) -> float:
    if not _finite(discount_rate) or discount_rate <= 0.0:
        raise ValueError('discount_rate must be a positive decimal')
    n = _require_year_count(years, 'years')
    growth = (1.0 + float(discount_rate)) ** n
    return (growth - 1.0) / (float(discount_rate) * growth)


def upv_escalating(discount_rate: float, escalation_rate: float, years: int) -> float:
    if not _finite(discount_rate) or not _finite(escalation_rate) or discount_rate <= 0.0:
        raise ValueError('discount_rate must be a positive finite decimal')
    if escalation_rate <= -1.0:
        raise ValueError('escalation_rate must be greater than -1')
    n = _require_year_count(years, 'years')
    d = float(discount_rate)
    e = float(escalation_rate)
    if abs(d - e) <= _RATE_ABS_EPS:
        return float(n) / (1.0 + d)
    ratio = (1.0 + e) / (1.0 + d)
    return (1.0 - ratio ** n) / (d - e)


def single_present_worth(future_amount: float, discount_rate: float, years: int) -> float:
    if not _finite(future_amount):
        raise ValueError('future_amount must be finite')
    if not _finite(discount_rate) or discount_rate <= 0.0:
        raise ValueError('discount_rate must be a positive decimal')
    if isinstance(years, bool) or not isinstance(years, int):
        raise ValueError('years must be an int')
    if years < 0:
        raise ValueError('years must be >= 0')
    if years == 0:
        return float(future_amount)
    return float(future_amount) / ((1.0 + float(discount_rate)) ** years)


def check_discount_rate_decimal(discount_rate: float) -> CheckResult:
    name = 'discount_rate_decimal'
    if not _finite(discount_rate):
        return CheckResult(name, False, 'critical', 'Discount rate is not finite.', None, None)
    if discount_rate >= 0.5:
        return CheckResult(
            name,
            False,
            'critical',
            'Discount rate looks like a percent entered as a whole number; use a decimal (0.03 for 3%).',
            float(discount_rate),
            0.03,
        )
    if discount_rate <= 0.0 or discount_rate > DISCOUNT_RATE_DECIMAL_MAX:
        return CheckResult(
            name,
            False,
            'critical',
            'Discount rate must be in (0, 0.20].',
            float(discount_rate),
            0.03,
        )
    return CheckResult(name, True, 'info', 'Discount rate is a plausible decimal.', float(discount_rate), float(discount_rate))


def check_discount_escalation_basis(
    discount_rate: float,
    energy_escalation: float,
    general_inflation: float,
    basis: str,
) -> CheckResult:
    name = 'discount_escalation_basis'
    if not isinstance(basis, str):
        return CheckResult(name, False, 'critical', 'basis must be real or nominal.', None, None)
    label = basis.strip().lower()
    if label not in {'real', 'nominal'}:
        return CheckResult(name, False, 'critical', 'basis must be real or nominal.', None, None)
    rate_check = check_discount_rate_decimal(discount_rate)
    if not rate_check.passed:
        return CheckResult(name, False, 'critical', rate_check.message, rate_check.measured, rate_check.expected)
    if not _finite(energy_escalation) or not _finite(general_inflation):
        return CheckResult(name, False, 'critical', 'Escalation and inflation must be finite.', None, None)
    if energy_escalation <= -1.0 or general_inflation <= -1.0:
        return CheckResult(name, False, 'critical', 'Escalation and inflation must exceed -1.', None, None)
    if label == 'real':
        if abs(general_inflation) > 0.005:
            return CheckResult(
                name,
                False,
                'critical',
                'Real-dollar analysis must not also inflate cash flows (general inflation must be about 0).',
                float(general_inflation),
                0.0,
            )
        return CheckResult(name, True, 'info', 'Real basis with uninflated cash flows.', float(discount_rate), float(discount_rate))
    if general_inflation <= 0.0:
        return CheckResult(
            name,
            False,
            'critical',
            'Nominal analysis requires a positive general inflation rate; otherwise use a real discount rate.',
            float(general_inflation),
            None,
        )
    if discount_rate <= general_inflation:
        return CheckResult(
            name,
            False,
            'major',
            'Nominal discount rate should exceed general inflation (positive real rate).',
            float(discount_rate),
            float(general_inflation),
        )
    return CheckResult(name, True, 'info', 'Nominal basis is internally consistent.', float(discount_rate), float(discount_rate))


def pump_input_kw(
    flow_gpm: float,
    head_ft: float,
    eta_pump: float,
    eta_motor: float,
    specific_gravity: float = 1.0,
) -> float:
    values = {
        'flow_gpm': flow_gpm,
        'head_ft': head_ft,
        'eta_pump': eta_pump,
        'eta_motor': eta_motor,
        'specific_gravity': specific_gravity,
    }
    for label, value in values.items():
        if not _finite(value):
            raise ValueError(f'{label} must be finite')
    if flow_gpm <= 0.0 or head_ft <= 0.0 or specific_gravity <= 0.0:
        raise ValueError('flow, head, and specific gravity must be positive')
    if eta_pump <= 0.0 or eta_pump > 1.0 or eta_motor <= 0.0 or eta_motor > 1.0:
        raise ValueError('pump and motor efficiencies must be in (0, 1]')
    return (float(flow_gpm) * float(head_ft) * float(specific_gravity) * KW_PER_HP) / (
        WATER_HP_DIVISOR * float(eta_pump) * float(eta_motor)
    )


def annual_energy_kwh(power_kw: float, equivalent_full_load_hours: float) -> float:
    if not _finite(power_kw) or not _finite(equivalent_full_load_hours):
        raise ValueError('power and hours must be finite')
    if power_kw < 0.0:
        raise ValueError('power_kw cannot be negative')
    if equivalent_full_load_hours < 0.0 or equivalent_full_load_hours > HOURS_PER_YEAR:
        raise ValueError('equivalent full-load hours must be in [0, 8760]')
    return float(power_kw) * float(equivalent_full_load_hours)


def check_pump_and_runtime(
    flow_gpm: float,
    head_ft: float,
    eta_pump: float,
    eta_motor: float,
    equivalent_full_load_hours: float,
    specific_gravity: float = 1.0,
) -> CheckResult:
    name = 'pump_power_and_runtime'
    try:
        kw = pump_input_kw(flow_gpm, head_ft, eta_pump, eta_motor, specific_gravity)
        kwh = annual_energy_kwh(kw, equivalent_full_load_hours)
    except ValueError as exc:
        return CheckResult(name, False, 'critical', str(exc), None, None)
    return CheckResult(name, True, 'info', 'Pump input and annual energy are within physical bounds.', kwh, kwh)


def life_cycle_cost(
    initial_cost: float,
    annual_energy_cost: float,
    annual_water_cost: float,
    annual_om_cost: float,
    discount_rate: float,
    energy_escalation: float,
    water_escalation: float,
    study_years: int,
    replacement_cost: float = 0.0,
    replacement_year: int | None = None,
    residual_value: float = 0.0,
) -> float:
    costs = (initial_cost, annual_energy_cost, annual_water_cost, annual_om_cost, replacement_cost, residual_value)
    if not all(_finite(value) for value in costs):
        raise ValueError('cost inputs must be finite')
    if initial_cost < 0.0 or annual_energy_cost < 0.0 or annual_water_cost < 0.0 or annual_om_cost < 0.0:
        raise ValueError('costs cannot be negative')
    if replacement_cost < 0.0 or residual_value < 0.0:
        raise ValueError('replacement and residual must be >= 0')
    n = _require_year_count(study_years, 'study_years')
    if n > STUDY_YEARS_MAX:
        raise ValueError('study_years must be in 1..40')
    rate_check = check_discount_rate_decimal(discount_rate)
    if not rate_check.passed:
        raise ValueError(rate_check.message)
    pw_energy = float(annual_energy_cost) * upv_escalating(discount_rate, energy_escalation, n)
    pw_water = float(annual_water_cost) * upv_escalating(discount_rate, water_escalation, n)
    pw_om = float(annual_om_cost) * upw_uniform(discount_rate, n)
    pw_repl = 0.0
    if replacement_cost > 0.0 or replacement_year is not None:
        if replacement_year is None:
            raise ValueError('replacement_year is required when replacement_cost > 0')
        ry = _require_year_count(replacement_year, 'replacement_year')
        if ry > n:
            raise ValueError('replacement_year must fall within 1..study_years')
        if replacement_cost > 0.0:
            pw_repl = single_present_worth(replacement_cost, discount_rate, ry)
    pw_residual = single_present_worth(residual_value, discount_rate, n)
    return float(initial_cost) + pw_repl + pw_energy + pw_water + pw_om - pw_residual


def check_life_cycle_cost(
    initial_cost: float,
    annual_energy_cost: float,
    annual_water_cost: float,
    annual_om_cost: float,
    discount_rate: float,
    energy_escalation: float,
    water_escalation: float,
    study_years: int,
    replacement_cost: float = 0.0,
    replacement_year: int | None = None,
    residual_value: float = 0.0,
    operating_hours: float | None = None,
    claimed_lcc_total: float | None = None,
) -> CheckResult:
    name = 'life_cycle_cost'
    if operating_hours is not None and (not _finite(operating_hours) or operating_hours < 0.0 or operating_hours > HOURS_PER_YEAR):
        return CheckResult(name, False, 'critical', 'operating_hours must be finite and in [0, 8760].', None, None)
    if claimed_lcc_total is not None and not _finite(claimed_lcc_total):
        return CheckResult(name, False, 'critical', 'claimed_lcc_total must be finite.', None, None)
    try:
        lcc = life_cycle_cost(
            initial_cost,
            annual_energy_cost,
            annual_water_cost,
            annual_om_cost,
            discount_rate,
            energy_escalation,
            water_escalation,
            study_years,
            replacement_cost,
            replacement_year,
            residual_value,
        )
    except ValueError as exc:
        return CheckResult(name, False, 'critical', str(exc), None, None)
    if operating_hours is not None and operating_hours > 100.0:
        if annual_energy_cost <= 0.0 and annual_water_cost <= 0.0 and annual_om_cost <= 0.0:
            return CheckResult(
                name,
                False,
                'critical',
                'Operating hours are material but energy, water, and O&M costs are all zero.',
                lcc,
                None,
            )
    if residual_value > 0.0:
        lcc_without = life_cycle_cost(
            initial_cost,
            annual_energy_cost,
            annual_water_cost,
            annual_om_cost,
            discount_rate,
            energy_escalation,
            water_escalation,
            study_years,
            replacement_cost,
            replacement_year,
            0.0,
        )
        if lcc > lcc_without + 1e-6:
            return CheckResult(
                name,
                False,
                'critical',
                'Residual value did not reduce LCC; salvage must be a present-worth credit.',
                lcc,
                lcc_without,
            )
        if claimed_lcc_total is not None:
            pw_residual = lcc_without - lcc
            added_residual_lcc = lcc_without + pw_residual
            if pw_residual > 0.01 * max(abs(lcc), 1.0) and abs(float(claimed_lcc_total) - added_residual_lcc) <= 0.02 * max(abs(added_residual_lcc), 1.0):
                return CheckResult(
                    name,
                    False,
                    'critical',
                    'Claimed LCC added residual value instead of subtracting its present-worth credit.',
                    float(claimed_lcc_total),
                    lcc,
                )
    return CheckResult(name, True, 'info', 'LCC present-worth total is internally consistent.', lcc, lcc)


def _resolve_deliverable(root: Path, deliverable: str) -> Path:
    raw = Path(deliverable)
    if raw.is_absolute():
        under_root = root / deliverable.lstrip('/')
        if under_root.exists() or not raw.exists():
            return under_root
        return raw
    return root / raw


def _opt_finite(payload: dict[str, Any], key: str) -> tuple[bool, float | None]:
    if key not in payload:
        return True, None
    val = _finite_number(payload[key])
    if val is None:
        return False, None
    return True, val


def _check_lcc_payload(payload: dict[str, Any]) -> list[CheckResult]:
    missing = [key for key in REQUIRED_LCC_KEYS if key not in payload]
    if missing:
        return [
            CheckResult(
                'lcc_summary_schema',
                False,
                'critical',
                'lcc_summary.json missing keys: ' + ', '.join(missing),
                None,
                None,
            )
        ]
    results = [
        CheckResult('lcc_summary_schema', True, 'info', 'lcc_summary.json has the required keys.', 1.0, 1.0)
    ]
    parsed: dict[str, float] = {}
    for key in REQUIRED_LCC_KEYS:
        val = _finite_number(payload[key])
        if val is None:
            results.append(
                CheckResult(
                    'lcc_summary_numbers',
                    False,
                    'critical',
                    f'LCC summary field {key} must be a finite number (not boolean).',
                    None,
                    None,
                )
            )
            return results
        parsed[key] = val
    initial = parsed['initial_cost']
    total = parsed['lcc_total']
    years = parsed['study_period_years']
    rate = parsed['discount_rate']
    tons = parsed['heat_rejection_tons']
    results.append(check_discount_rate_decimal(rate))
    years_ok = 1.0 <= years <= float(STUDY_YEARS_MAX) and abs(years - round(years)) < 1e-9
    results.append(
        CheckResult(
            'study_period',
            years_ok,
            'info' if years_ok else 'critical',
            'Study period is an integer year count in 1..40.' if years_ok else 'Study period must be an integer in 1..40.',
            years,
            20.0,
        )
    )
    tons_ok = tons > 0.0
    results.append(
        CheckResult(
            'heat_rejection_tons_reported',
            tons_ok,
            'info' if tons_ok else 'critical',
            'Reported heat rejection is positive tons.' if tons_ok else 'heat_rejection_tons must be positive.',
            tons,
            tons if tons_ok else None,
        )
    )
    cost_ok = initial >= 0.0 and total > 0.0 and total <= max(initial, 1.0) * 50.0
    results.append(
        CheckResult(
            'lcc_magnitude',
            cost_ok,
            'info' if cost_ok else 'critical',
            'LCC total is positive and within 50x initial cost.' if cost_ok else 'LCC total is outside physical bounds.',
            total,
            initial,
        )
    )
    if any(key in payload for key in BASIS_KEYS):
        basis = payload.get('dollar_basis')
        ok_inf, general_inf = _opt_finite(payload, 'general_inflation')
        ok_esc, energy_esc = _opt_finite(payload, 'energy_escalation')
        if not isinstance(basis, str) or not ok_inf or general_inf is None or not ok_esc:
            results.append(
                CheckResult(
                    'discount_escalation_basis',
                    False,
                    'critical',
                    'dollar_basis, general_inflation, and energy_escalation must be valid when basis is specified.',
                    None,
                    None,
                )
            )
        else:
            esc = general_inf if energy_esc is None else energy_esc
            results.append(check_discount_escalation_basis(rate, esc, general_inf, basis))

    ok_res, res_val = _opt_finite(payload, 'residual_value')
    if not ok_res or (res_val is not None and res_val < 0.0):
        results.append(CheckResult('life_cycle_cost', False, 'critical', 'residual_value must be finite and >= 0.', None, None))
        res_val = None

    present_annuals: dict[str, float] = {}
    if any(key in payload for key in ANNUAL_COST_KEYS):
        annual_invalid = False
        for key in ANNUAL_COST_KEYS:
            if key in payload:
                ok_a, val_a = _opt_finite(payload, key)
                if not ok_a or val_a is None or val_a < 0.0:
                    annual_invalid = True
                else:
                    present_annuals[key] = val_a
        if annual_invalid:
            results.append(
                CheckResult(
                    'lcc_operating_present_worth',
                    False,
                    'critical',
                    'Annual energy, water, and O&M costs must be finite and non-negative.',
                    None,
                    None,
                )
            )
        else:
            has_operating = any(v > 0.0 for v in present_annuals.values())
            exceeds_first_cost = (res_val is not None and res_val > 0.0) or initial <= 0.0 or total > initial
            operating_ok = has_operating and exceeds_first_cost
            results.append(
                CheckResult(
                    'lcc_operating_present_worth',
                    operating_ok,
                    'info' if operating_ok else 'critical',
                    'Energy, water, or O&M annual cost is present.' if operating_ok else 'LCC omits energy, water, and O&M (first cost only).',
                    sum(present_annuals.values()),
                    None,
                )
            )
    elif initial > 0.0 and (res_val is None or res_val == 0.0) and total <= initial:
        results.append(
            CheckResult(
                'lcc_operating_present_worth',
                False,
                'critical',
                'LCC omits energy, water, and O&M (first cost only).',
                total,
                initial,
            )
        )

    if 'flow_gpm' in payload and 'range_f' in payload:
        ok_flow, flow_gpm = _opt_finite(payload, 'flow_gpm')
        ok_range, range_f = _opt_finite(payload, 'range_f')
        if not ok_flow or not ok_range or flow_gpm is None or range_f is None:
            results.append(CheckResult('condenser_heat_rejection', False, 'critical', 'flow_gpm and range_f must be finite numbers.', None, None))
        else:
            results.append(check_condenser_heat_rejection(flow_gpm, range_f, claimed_tons=tons))

    if 'range_unit' in payload and ('range_f' in payload or 'range' in payload):
        rkey = 'range_f' if 'range_f' in payload else 'range'
        ok_r, rval = _opt_finite(payload, rkey)
        runit = payload.get('range_unit')
        if not ok_r or rval is None or not isinstance(runit, str):
            results.append(CheckResult('evaporation_range_unit', False, 'critical', 'Range and range_unit must be valid.', None, None))
        else:
            results.append(check_range_temperature_unit(rval, runit))

    if 'leaving_water_f' in payload and 'wet_bulb_f' in payload:
        ok_lw, lwf = _opt_finite(payload, 'leaving_water_f')
        ok_wb, wbf = _opt_finite(payload, 'wet_bulb_f')
        if not ok_lw or not ok_wb or lwf is None or wbf is None:
            results.append(CheckResult('tower_approach', False, 'critical', 'leaving_water_f and wet_bulb_f must be finite numbers.', None, None))
        else:
            results.append(check_tower_approach(lwf, wbf))

    if 'flow_gpm' in payload and 'range_f' in payload and 'cycles' in payload:
        ok_flow, flow_gpm = _opt_finite(payload, 'flow_gpm')
        ok_range, range_f = _opt_finite(payload, 'range_f')
        ok_cyc, cycles = _opt_finite(payload, 'cycles')
        ok_drift, drift = _opt_finite(payload, 'drift_fraction')
        mkey = 'claimed_makeup_gpm' if 'claimed_makeup_gpm' in payload else 'makeup_gpm'
        ok_mk, claimed_mk = _opt_finite(payload, mkey)
        if not ok_flow or not ok_range or not ok_cyc or not ok_drift or not ok_mk or flow_gpm is None or range_f is None or cycles is None:
            results.append(CheckResult('makeup_water_balance', False, 'critical', 'Makeup water balance inputs must be finite numbers.', None, None))
        else:
            results.append(
                check_makeup_water_balance(
                    flow_gpm,
                    range_f,
                    cycles,
                    drift_fraction=0.00005 if drift is None else drift,
                    claimed_makeup_gpm=claimed_mk,
                )
            )

    if all(k in payload for k in ('flow_gpm', 'head_ft', 'eta_pump', 'eta_motor', 'equivalent_full_load_hours')):
        ok_flow, flow_gpm = _opt_finite(payload, 'flow_gpm')
        ok_head, head_ft = _opt_finite(payload, 'head_ft')
        ok_ep, eta_p = _opt_finite(payload, 'eta_pump')
        ok_em, eta_m = _opt_finite(payload, 'eta_motor')
        ok_hr, eflh = _opt_finite(payload, 'equivalent_full_load_hours')
        ok_sg, sg = _opt_finite(payload, 'specific_gravity')
        if not all((ok_flow, ok_head, ok_ep, ok_em, ok_hr, ok_sg)) or None in (flow_gpm, head_ft, eta_p, eta_m, eflh):
            results.append(CheckResult('pump_power_and_runtime', False, 'critical', 'Pump and runtime inputs must be finite numbers.', None, None))
        else:
            results.append(
                check_pump_and_runtime(
                    flow_gpm,
                    head_ft,
                    eta_p,
                    eta_m,
                    eflh,
                    specific_gravity=1.0 if sg is None else sg,
                )
            )

    if len(present_annuals) == len(ANNUAL_COST_KEYS) and years_ok and rate > 0.0 and (
        'residual_value' in payload or 'replacement_cost' in payload or 'equivalent_full_load_hours' in payload or 'water_escalation' in payload
    ):
        ok_ee, ee = _opt_finite(payload, 'energy_escalation')
        ok_we, we = _opt_finite(payload, 'water_escalation')
        ok_rc, rc = _opt_finite(payload, 'replacement_cost')
        ok_ry, ry = _opt_finite(payload, 'replacement_year')
        ok_oh, oh = _opt_finite(payload, 'equivalent_full_load_hours')
        if not all((ok_ee, ok_we, ok_rc, ok_ry, ok_oh)):
            results.append(CheckResult('life_cycle_cost', False, 'critical', 'LCC component inputs must be finite numbers.', None, None))
        else:
            ry_int: int | None = None
            if ry is not None:
                if abs(ry - round(ry)) >= 1e-9:
                    results.append(CheckResult('life_cycle_cost', False, 'critical', 'replacement_year must be an integer.', ry, None))
                else:
                    ry_int = int(round(ry))
            if ry is None or ry_int is not None:
                results.append(
                    check_life_cycle_cost(
                        initial,
                        present_annuals['annual_energy_cost'],
                        present_annuals['annual_water_cost'],
                        present_annuals['annual_om_cost'],
                        rate,
                        0.0 if ee is None else ee,
                        0.0 if we is None else we,
                        int(round(years)),
                        replacement_cost=0.0 if rc is None else rc,
                        replacement_year=ry_int,
                        residual_value=0.0 if res_val is None else res_val,
                        operating_hours=oh,
                        claimed_lcc_total=total,
                    )
                )
    return results


def verify_deliverables(root_dir: str | Path, final_message: str = '') -> dict[str, Any]:
    root = Path(root_dir)
    checks: list[CheckResult] = []
    blocking: list[str] = []
    if final_message and 'placeholder' in final_message.lower():
        checks.append(CheckResult('final_message', False, 'major', 'final_message still contains a placeholder.', None, None))
    else:
        checks.append(CheckResult('final_message', True, 'info', 'No placeholder final_message.', 1.0, 1.0))
    if not root.exists() or not root.is_dir():
        message = 'root_dir is not an existing directory.'
        checks.append(CheckResult('root_dir', False, 'critical', message, None, None))
        blocking.append(message)
        return _package(checks, blocking)
    for deliverable in TASK_SPEC['deliverables']:
        path = _resolve_deliverable(root, str(deliverable))
        if not path.exists():
            message = f'Missing deliverable: {deliverable}'
            checks.append(CheckResult('deliverable_exists', False, 'critical', message, 0.0, 1.0))
            blocking.append(message)
            continue
        if path.stat().st_size <= 0:
            message = f'Deliverable is empty: {path.name}'
            checks.append(CheckResult('deliverable_nonempty', False, 'critical', message, 0.0, 1.0))
            blocking.append(message)
            continue
        checks.append(CheckResult('deliverable_exists', True, 'info', f'Found {path.name}.', float(path.stat().st_size), 1.0))
        try:
            with zipfile.ZipFile(path, 'r') as archive:
                bad_member = archive.testzip()
                names = [name for name in archive.namelist() if not name.endswith('/')]
                if bad_member is not None:
                    message = f'Corrupt member in archive: {bad_member}'
                    checks.append(CheckResult('zip_integrity', False, 'critical', message, None, None))
                    blocking.append(message)
                    continue
                if not names:
                    message = 'Archive contains no files.'
                    checks.append(CheckResult('zip_contents', False, 'critical', message, 0.0, 1.0))
                    blocking.append(message)
                    continue
                checks.append(CheckResult('zip_integrity', True, 'info', 'Archive integrity check passed.', float(len(names)), 1.0))
                summary_name = None
                for name in sorted(names):
                    if Path(name).name == 'lcc_summary.json':
                        summary_name = name
                        break
                if summary_name is None:
                    message = 'Archive is missing lcc_summary.json.'
                    checks.append(CheckResult('lcc_summary_present', False, 'critical', message, 0.0, 1.0))
                    blocking.append(message)
                    continue
                raw = archive.read(summary_name)
                if not raw.strip():
                    message = 'lcc_summary.json is empty.'
                    checks.append(CheckResult('lcc_summary_present', False, 'critical', message, 0.0, 1.0))
                    blocking.append(message)
                    continue
                try:
                    payload = json.loads(raw.decode('utf-8'))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    message = f'lcc_summary.json is not valid JSON: {exc}'
                    checks.append(CheckResult('lcc_summary_present', False, 'critical', message, None, None))
                    blocking.append(message)
                    continue
                if not isinstance(payload, dict):
                    message = 'lcc_summary.json must be a JSON object.'
                    checks.append(CheckResult('lcc_summary_present', False, 'critical', message, None, None))
                    blocking.append(message)
                    continue
                checks.append(CheckResult('lcc_summary_present', True, 'info', 'lcc_summary.json parsed.', 1.0, 1.0))
                checks.extend(_check_lcc_payload(payload))
        except zipfile.BadZipFile:
            message = f'Not a valid ZIP archive: {path.name}'
            checks.append(CheckResult('zip_integrity', False, 'critical', message, None, None))
            blocking.append(message)
    return _package(checks, blocking)


def _package(checks: list[CheckResult], blocking: list[str]) -> dict[str, Any]:
    for item in checks:
        if not item.passed and item.severity == 'critical' and item.message not in blocking:
            blocking.append(item.message)
    total = len(checks)
    passed_n = sum(1 for item in checks if item.passed)
    score = 100.0 * passed_n / total if total else 0.0
    return {
        'passed': all(item.passed for item in checks) and not blocking,
        'score_estimate': round(score, 4),
        'checks': [asdict(item) for item in checks],
        'blocking_errors': blocking,
    }
