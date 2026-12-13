# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

'''Deterministic PE checks for a data-hall device takeoff and priced BOM.

US customary units unless the name says otherwise: amperes, volts, feet,
circular mils, degrees C, and USD. Kilowatts are named with _kw.
Voltage drop uses NEC Chapter 9 Table 8 copper K at 75 C.
'''

from __future__ import annotations

import csv
import io
import json
import math
import zipfile
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any


TASK_SPEC: dict[str, Any] = {
    'id': 'data-hall-device-takeoff',
    'title': 'Device takeoff and priced bill of materials for a data hall',
    'domain': 'Electrical engineering',
    'grading': 'checks',
    'deliverables': [
        '/filesystem/final_batch4__electrical_task17_ec_0205_d100__blind/output/submission.zip',
    ],
    'final_message_required': False,
    'governing_standards': [
        'NFPA 70-2023 (NEC) Articles 110, 210, 215, 220, 240, 310, and 645',
        'NFPA 70E-2024 Standard for Electrical Safety in the Workplace',
        'NFPA 75-2024 Standard for the Fire Protection of Information Technology Equipment',
        'IEEE 1100-2005 Recommended Practice for Powering and Grounding Electronic Equipment (Emerald Book)',
        'ASHRAE 90.4-2022 Energy Standard for Data Centers',
        'TIA-942-B Telecommunications Infrastructure Standard for Data Centers',
        'BICSI 002-2019 Data Center Design and Implementation Best Practices',
        'UL 489 Molded-Case Circuit Breakers',
        'UL 62368-1 Audio/Video, Information and Communication Technology Equipment',
    ],
    'fatal_traps': [
        'Sizing IT branch breakers and conductors at 100 percent of nameplate instead of 125 percent of continuous load per NEC 210.19(A)(1), 210.20(A), 215.2, and 215.3.',
        'Using the single-phase 2*K*I*L voltage-drop formula on a 3-phase feeder, or dropping sqrt(3), which shifts the drop by about 13.4 percent.',
        'Feeding a meter length into the feet-based NEC K formula. K is 12.9 ohm-circular-mil per foot, so a meter value is not a foot value.',
        'Not counting the neutral as a current-carrying conductor on a 3-phase 4-wire circuit whose major load is nonlinear SMPS equipment, contrary to NEC 310.15(E)(3), and therefore skipping the 80 percent adjustment.',
        'Derating the 90 C column and then publishing that result without capping it at the 75 C termination ampacity and at NEC 240.4(D) (12 AWG copper 20 A, 10 AWG copper 30 A).',
        'Taking off one PDU and one whip per rack on a dual-cord 2N design, or sizing each cord for half the rack kilowatts so neither path can hold the IT load.',
        'Adding the tax rate to the subtotal (subtotal + 0.08) or treating 8 as the rate instead of multiplying by (1 + 0.08), or leaving an extended price that is not qty times unit price.',
        'Submitting an empty, corrupt, or column-stripped submission.zip, or double-counting redundant A and B kilowatts as the utility IT demand.',
    ],
}

# Ohm-circular-mil per foot. 12.9 * 1000 ft / 6530 cmil = 1.975 ohm, matching
# NEC Chapter 9 Table 8 uncoated copper 12 AWG at 75 C (1.98 ohm/kft).
K_COPPER_75C = 12.9

AWG_CU_CMIL = {
    14: 4110,
    12: 6530,
    10: 10380,
    8: 16510,
    6: 26240,
    4: 41740,
    3: 52620,
    2: 66360,
    1: 83690,
}

# NEC 240.4(D) copper maximum OCPD, amperes.
SMALL_CONDUCTOR_MAX_OCPD_CU = {14: 15, 12: 20, 10: 30}

# NEC Table 310.15(B)(1), 30 C base, 90 C insulation column: (low C, high C, factor).
_TEMP_90C = (
    (21, 25, 1.04),
    (26, 30, 1.00),
    (31, 35, 0.96),
    (36, 40, 0.91),
    (41, 45, 0.87),
    (46, 50, 0.82),
    (51, 55, 0.76),
    (56, 60, 0.71),
    (61, 70, 0.58),
    (71, 80, 0.41),
)


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: Any
    expected: Any

    def as_dict(self) -> dict[str, Any]:
        return {
            'name': self.name,
            'passed': self.passed,
            'severity': self.severity,
            'message': self.message,
            'measured': self.measured,
            'expected': self.expected,
        }


def _finite(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _strict_float(value: Any, label: str = 'value') -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f'{label} must be a finite number')
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f'{label} must be finite')
    return num


def _reject_nonfinite_json_constant(token: str) -> None:
    raise ValueError(f'non-finite JSON constant {token!r} is not allowed')


def bundle_adjustment_factor(current_carrying_conductors: int) -> float:
    '''NEC Table 310.15(C)(1) adjustment, dimensionless.'''
    if isinstance(current_carrying_conductors, bool) or current_carrying_conductors < 1:
        raise ValueError('CCC count must be >= 1')
    if current_carrying_conductors <= 3:
        return 1.0
    if current_carrying_conductors <= 6:
        return 0.80
    if current_carrying_conductors <= 9:
        return 0.70
    if current_carrying_conductors <= 20:
        return 0.50
    if current_carrying_conductors <= 30:
        return 0.40
    if current_carrying_conductors <= 40:
        return 0.35
    return 0.30


def ambient_correction_90c(ambient_c: float) -> float:
    '''Ambient correction for the 90 C column, or ValueError if off the table.'''
    if not _finite(ambient_c):
        raise ValueError('ambient temperature must be finite')
    for lo, hi, factor in _TEMP_90C:
        if lo <= ambient_c <= hi:
            return factor
    raise ValueError('ambient %s C is outside the 21-80 C correction table' % ambient_c)


def code_required_ccc(ungrounded_count: int, neutral_present: bool, major_nonlinear_load: bool) -> int:
    '''CCC count per NEC 310.15(E).

    A 2-wire circuit counts both conductors. On a multiwire circuit the neutral
    counts only when it carries the major portion as a nonlinear harmonic current.
    '''
    if isinstance(ungrounded_count, bool) or ungrounded_count < 1:
        raise ValueError('ungrounded_count must be >= 1')
    if not neutral_present:
        return ungrounded_count
    if ungrounded_count == 1:
        return 2
    if major_nonlinear_load:
        return ungrounded_count + 1
    return ungrounded_count


def three_phase_drop_volts(
    current_a: float,
    one_way_length_ft: float,
    circular_mils: float,
    k: float = K_COPPER_75C,
) -> float:
    '''Line-to-line drop in volts.

    VD = sqrt(3) * K * I * L / CM
    K is ohm-circular-mil per foot (12.9), I is amperes, L is one-way feet,
    CM is circular mils. Do not divide by 1000; the 12.9 already matches ohm/kft.
    '''
    if not all(_finite(v) for v in (current_a, one_way_length_ft, circular_mils, k)):
        raise ValueError('voltage-drop inputs must be finite')
    if circular_mils <= 0 or one_way_length_ft < 0 or current_a < 0 or k <= 0:
        raise ValueError('non-physical voltage-drop inputs')
    return (math.sqrt(3.0) * k * current_a * one_way_length_ft) / circular_mils


def whip_continuous_kw(voltage_ll: float, breaker_a: float, continuous_fraction: float = 0.8) -> float:
    '''Continuous 3-phase whip capacity in kilowatts.

    P_kW = sqrt(3) * V_ll * I_breaker * fraction / 1000.
    The default fraction 0.8 is the reciprocal of the 125 percent continuous rule.
    '''
    if not all(_finite(v) for v in (voltage_ll, breaker_a, continuous_fraction)):
        raise ValueError('whip inputs must be finite')
    if voltage_ll <= 0 or breaker_a <= 0 or not (0 < continuous_fraction <= 1):
        raise ValueError('non-physical whip inputs')
    return math.sqrt(3.0) * voltage_ll * breaker_a * continuous_fraction / 1000.0


def _money(value: Decimal | str | int | float) -> Decimal:
    if isinstance(value, bool):
        raise InvalidOperation('boolean cannot be money')
    if isinstance(value, float) and not math.isfinite(value):
        raise InvalidOperation('non-finite money')
    dec = Decimal(str(value))
    if not dec.is_finite():
        raise InvalidOperation('non-finite money')
    return dec.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)


def _rack_count(it_load_kw: float, kw_per_rack: float) -> int:
    if not _finite(it_load_kw) or not _finite(kw_per_rack) or kw_per_rack <= 0:
        raise ValueError('IT load and positive rack density must be finite')
    if it_load_kw <= 0:
        return 0
    ratio = it_load_kw / kw_per_rack
    nearest = round(ratio)
    if abs(ratio - nearest) <= 1e-9:
        return int(nearest)
    return math.ceil(ratio)


def _strict_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        raise ValueError('count must be an integer')
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError('fractional or non-finite count')
        return int(value)
    try:
        dec = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError('count must be an integer') from exc
    if not dec.is_finite() or dec != dec.to_integral_value():
        raise ValueError('fractional or non-finite count')
    return int(dec)


def _fail(name: str, message: str, measured: Any, expected: Any, severity: str = 'fatal') -> CheckResult:
    return CheckResult(name, False, severity, message, measured, expected)


def _ok(name: str, message: str, measured: Any, expected: Any) -> CheckResult:
    return CheckResult(name, True, 'info', message, measured, expected)


def check_continuous_load_sizing(
    continuous_load_a: float,
    ocpd_rating_a: float,
    conductor_ampacity_a: float,
    copper_awg: int | None = None,
) -> CheckResult:
    '''OCPD and conductor ampacity must be at least 125 percent of continuous amperes.

    When copper_awg is 14, 12, or 10, NEC 240.4(D) caps the OCPD.
    '''
    name = 'continuous_load_sizing'
    measured_in = {
        'continuous_load_a': continuous_load_a if _finite(continuous_load_a) else None,
        'ocpd_rating_a': ocpd_rating_a if _finite(ocpd_rating_a) else None,
        'conductor_ampacity_a': conductor_ampacity_a if _finite(conductor_ampacity_a) else None,
        'copper_awg': None if isinstance(copper_awg, bool) else copper_awg,
    }
    if not all(_finite(v) for v in (continuous_load_a, ocpd_rating_a, conductor_ampacity_a)):
        return _fail(name, 'Continuous load, OCPD, and ampacity must be finite.', measured_in, {'finite': True})
    if continuous_load_a < 0 or ocpd_rating_a <= 0 or conductor_ampacity_a <= 0:
        return _fail(name, 'Load, OCPD, and ampacity must be positive physical values.', measured_in, {
            'continuous_load_a': '>= 0',
            'ocpd_rating_a': '> 0',
            'conductor_ampacity_a': '> 0',
        })
    required = 1.25 * continuous_load_a
    problems: list[str] = []
    if ocpd_rating_a + 1e-9 < required:
        problems.append('OCPD below 125 percent of continuous load')
    if conductor_ampacity_a + 1e-9 < required:
        problems.append('conductor ampacity below 125 percent of continuous load')
    small_cap = None
    if copper_awg is not None and not isinstance(copper_awg, bool):
        small_cap = SMALL_CONDUCTOR_MAX_OCPD_CU.get(copper_awg)
        if small_cap is not None and ocpd_rating_a > small_cap + 1e-9:
            problems.append('NEC 240.4(D) limits %s AWG copper OCPD to %s A' % (copper_awg, small_cap))
    measured = {
        'continuous_load_a': continuous_load_a,
        'required_a': required,
        'ocpd_rating_a': ocpd_rating_a,
        'conductor_ampacity_a': conductor_ampacity_a,
        'small_conductor_max_ocpd_a': small_cap,
    }
    expected = {'min_ocpd_and_ampacity_a': required, 'ocpd_not_above_240_4_d': small_cap}
    if problems:
        return _fail(name, '; '.join(problems), measured, expected)
    return _ok(name, 'Continuous-load OCPD and conductor sizing satisfy NEC 125 percent and 240.4(D).', measured, expected)


def check_three_phase_voltage_drop(
    current_a: float,
    one_way_length: float,
    circular_mils: float,
    voltage_ll: float,
    max_drop_percent: float = 3.0,
    length_unit: str = 'ft',
    k: float = K_COPPER_75C,
    reported_drop_percent: float | None = None,
) -> CheckResult:
    '''Percent drop versus a branch limit of 3 or a combined limit of 5.

    length_unit must be feet. Meter inputs are rejected so they cannot be
    silently treated as feet.
    '''
    name = 'three_phase_voltage_drop'
    if not isinstance(length_unit, str):
        return _fail(name, 'Unsupported length unit. Use feet.', {'length_unit': None}, {'length_unit': 'ft'})
    unit = length_unit.strip().lower()
    if unit in {'m', 'meter', 'meters', 'metre', 'metres'}:
        return _fail(
            name,
            'Length unit is meters. The NEC K-factor formula uses one-way feet. Refusing to treat meters as feet.',
            {'length_unit': length_unit, 'one_way_length': one_way_length if _finite(one_way_length) else None},
            {'length_unit': 'ft'},
        )
    if unit not in {'ft', 'feet', 'foot'}:
        return _fail(name, 'Unsupported length unit. Use feet.', {'length_unit': length_unit}, {'length_unit': 'ft'})
    if not all(_finite(v) for v in (current_a, one_way_length, circular_mils, voltage_ll, max_drop_percent, k)):
        return _fail(name, 'K and voltage-drop inputs must be finite.', {'k': k if _finite(k) else None}, {'k': K_COPPER_75C})
    if voltage_ll <= 0 or max_drop_percent <= 0 or circular_mils <= 0 or k <= 0:
        return _fail(name, 'Voltage, drop limit, K, and circular mils must be positive.', {
            'voltage_ll': voltage_ll,
            'max_drop_percent': max_drop_percent,
            'circular_mils': circular_mils,
            'k': k,
        }, {'voltage_ll': '> 0', 'k': K_COPPER_75C})
    if current_a < 0 or one_way_length < 0:
        return _fail(name, 'Current and length cannot be negative.', {
            'current_a': current_a,
            'one_way_length_ft': one_way_length,
        }, {'current_a': '>= 0', 'one_way_length_ft': '>= 0'})
    drop_v = three_phase_drop_volts(current_a, one_way_length, circular_mils, k)
    drop_percent = (drop_v / voltage_ll) * 100.0
    if not _finite(drop_percent):
        return _fail(name, 'Computed voltage drop is not finite.', {}, {'max_drop_percent': max_drop_percent})
    measured = {
        'drop_v': drop_v,
        'drop_percent': drop_percent,
        'one_way_length_ft': one_way_length,
        'current_a': current_a,
        'voltage_ll': voltage_ll,
        'k_ohm_cmil_per_ft': k,
    }
    expected = {'max_drop_percent': max_drop_percent}
    if reported_drop_percent is not None:
        if not _finite(reported_drop_percent) or reported_drop_percent < 0:
            return _fail(name, 'Reported voltage drop percent must be finite and non-negative.', {'vd_percent': None}, expected)
        reported_f = float(reported_drop_percent)
        trap_percent = ((2.0 * k * current_a * one_way_length) / circular_mils) / voltage_ll * 100.0
        if (
            drop_percent > 0
            and abs(reported_f - trap_percent) / max(abs(trap_percent), 1e-9) < 0.03
            and abs(reported_f - drop_percent) / drop_percent > 0.08
        ):
            return _fail(
                name,
                'Reported drop matches single-phase 2*K*I*L instead of three-phase sqrt(3)*K*I*L.',
                {'vd_percent': reported_f, 'single_phase_pct': trap_percent},
                {'vd_percent': drop_percent},
            )
    if drop_percent > max_drop_percent + 1e-9:
        return _fail(
            name,
            'Voltage drop %.3f percent exceeds the %.1f percent limit.' % (drop_percent, max_drop_percent),
            measured,
            expected,
        )
    return _ok(
        name,
        'Voltage drop %.3f percent is within %.1f percent.' % (drop_percent, max_drop_percent),
        measured,
        expected,
    )


def check_ampacity_derating(
    base_ampacity_90c_a: float,
    ambient_c: float,
    ungrounded_count: int,
    neutral_present: bool,
    major_nonlinear_load: bool,
    termination_ampacity_75c_a: float,
    continuous_load_a: float,
    designer_allowable_a: float | None = None,
    designer_ccc_count: int | None = None,
) -> CheckResult:
    '''Derate the 90 C table value, count a harmonic neutral, and cap at 75 C.

    Required ampacity is 125 percent of the continuous load. Currents are amperes.
    '''
    name = 'ampacity_derating'
    try:
        temp_factor = ambient_correction_90c(ambient_c)
        ccc = code_required_ccc(ungrounded_count, neutral_present, major_nonlinear_load)
        bundle = bundle_adjustment_factor(ccc)
    except ValueError as exc:
        return _fail(name, str(exc), {
            'ambient_c': ambient_c if _finite(ambient_c) else None,
            'ungrounded_count': None if isinstance(ungrounded_count, bool) else ungrounded_count,
        }, {
            'ambient_c': '21-80 C table',
        })
    if not all(_finite(v) for v in (base_ampacity_90c_a, termination_ampacity_75c_a, continuous_load_a)):
        return _fail(name, 'Ampacity and load inputs must be finite.', {}, {'base_ampacity_90c_a': '> 0'})
    if base_ampacity_90c_a <= 0 or termination_ampacity_75c_a <= 0 or continuous_load_a < 0:
        return _fail(name, 'Base and termination ampacity must be positive and load cannot be negative.', {
            'base_ampacity_90c_a': base_ampacity_90c_a,
            'termination_ampacity_75c_a': termination_ampacity_75c_a,
            'continuous_load_a': continuous_load_a,
        }, {'base_ampacity_90c_a': '> 0'})
    if designer_allowable_a is not None and not _finite(designer_allowable_a):
        return _fail(name, 'Designer allowable ampacity must be finite.', {'designer_allowable_a': None}, {'finite': True})
    if designer_ccc_count is not None and isinstance(designer_ccc_count, bool):
        return _fail(name, 'Designer CCC count must be an integer.', {'designer_ccc_count': None}, {'ccc': ccc})
    derated = base_ampacity_90c_a * temp_factor * bundle
    allowable = min(derated, termination_ampacity_75c_a)
    required = 1.25 * continuous_load_a
    problems: list[str] = []
    if designer_ccc_count is not None and designer_ccc_count != ccc:
        problems.append('designer CCC count %s != code count %s (harmonic neutral rule)' % (designer_ccc_count, ccc))
    if designer_allowable_a is not None and designer_allowable_a > allowable + 0.05:
        problems.append('designer allowable ampacity exceeds the derated value capped at 75 C terminations')
    if allowable + 1e-6 < required:
        problems.append('capped ampacity is below 125 percent of continuous load')
    measured = {
        'ccc': ccc,
        'bundle_factor': bundle,
        'temp_factor': temp_factor,
        'derated_90c_a': derated,
        'adjusted_ampacity_a': allowable,
        'required_ampacity_a': required,
    }
    expected = {'required_ampacity_a': required, 'ccc': ccc, 'allowable_not_above_a': allowable}
    if problems:
        return _fail(name, '; '.join(problems), measured, expected)
    return _ok(name, 'Derated ampacity covers the continuous load and matches the CCC rules.', measured, expected)


def check_harmonic_neutral_ccc(
    ungrounded_count: int,
    neutral_present: bool,
    major_nonlinear_load: bool,
    designer_ccc_count: int,
) -> CheckResult:
    '''Data-hall nonlinear neutral must be counted as a CCC.'''
    name = 'harmonic_neutral_ccc'
    try:
        required = code_required_ccc(ungrounded_count, neutral_present, major_nonlinear_load)
    except ValueError as exc:
        return _fail(name, str(exc), {'ungrounded_count': None if isinstance(ungrounded_count, bool) else ungrounded_count}, {'ungrounded_count': '>= 1'})
    if isinstance(designer_ccc_count, bool):
        return _fail(name, 'Designer CCC count must be an integer.', {'designer_ccc_count': None}, {'ccc': required})
    measured = {'designer_ccc_count': designer_ccc_count}
    expected = {'ccc': required}
    if designer_ccc_count != required:
        return _fail(
            name,
            'CCC count %s does not match NEC 310.15(E) count %s.' % (designer_ccc_count, required),
            measured,
            expected,
        )
    return _ok(name, 'Designer CCC count matches NEC 310.15(E).', measured, expected)


def check_data_hall_device_takeoff(
    it_load_kw: float,
    kw_per_rack: float,
    pdus_per_rack: int,
    counted_pdu: int,
    counted_racks: int | None = None,
    whip_breaker_a: float | None = None,
    voltage_ll: float = 208.0,
) -> CheckResult:
    '''Rack and PDU quantities, plus optional whip capacity at voltage_ll.

    racks = ceil(it_load_kw / kw_per_rack). Expected PDUs = racks * pdus_per_rack.
    A whip, when given, must carry the full rack kilowatts continuously.
    '''
    name = 'data_hall_device_takeoff'
    if (
        not _finite(it_load_kw)
        or not _finite(kw_per_rack)
        or not _finite(voltage_ll)
        or isinstance(pdus_per_rack, bool)
        or isinstance(counted_pdu, bool)
        or kw_per_rack <= 0
        or pdus_per_rack < 1
        or it_load_kw < 0
        or voltage_ll <= 0
    ):
        return _fail(name, 'IT load must be >= 0, rack density, voltage, and PDUs per rack must be finite and positive.', {
            'it_load_kw': it_load_kw if _finite(it_load_kw) else None,
            'kw_per_rack': kw_per_rack if _finite(kw_per_rack) else None,
            'pdus_per_rack': None if isinstance(pdus_per_rack, bool) else pdus_per_rack,
        }, {'kw_per_rack': '> 0', 'pdus_per_rack': '>= 1', 'voltage_ll': '> 0'})
    racks = _rack_count(it_load_kw, kw_per_rack)
    expected_pdu = racks * pdus_per_rack
    problems: list[str] = []
    if counted_pdu != expected_pdu:
        problems.append('PDU quantity %s != racks %s x pdus_per_rack %s' % (counted_pdu, racks, pdus_per_rack))
    if counted_racks is not None and (isinstance(counted_racks, bool) or counted_racks != racks):
        problems.append('rack quantity %s != ceil(IT kW / kW per rack) = %s' % (counted_racks, racks))
    whip_kw = None
    if whip_breaker_a is not None:
        if not _finite(whip_breaker_a) or whip_breaker_a <= 0:
            problems.append('whip breaker amperes must be finite and positive')
        else:
            whip_kw = whip_continuous_kw(voltage_ll, whip_breaker_a)
            if racks > 0 and whip_kw + 1e-9 < kw_per_rack:
                problems.append('whip continuous capacity %.3f kW is below rack density %.3f kW' % (whip_kw, kw_per_rack))
    measured = {
        'racks': racks,
        'expected_pdu': expected_pdu,
        'counted_pdu': counted_pdu,
        'whip_continuous_kw': whip_kw,
    }
    expected = {
        'racks': racks,
        'pdu': expected_pdu,
        'whip_kw_each_at_least': kw_per_rack if whip_breaker_a is not None else None,
    }
    if problems:
        return _fail(name, '; '.join(problems), measured, expected)
    return _ok(name, 'Device quantities match rack count, redundancy, and whip capacity.', measured, expected)


def check_path_redundancy_capacity(it_load_kw: float, path_count: int, kw_per_path: float) -> CheckResult:
    '''Each 2N path must carry the full IT load, not the IT load divided by N.'''
    name = 'path_redundancy_capacity'
    measured = {
        'kw_per_path': kw_per_path if _finite(kw_per_path) else None,
        'it_load_kw': it_load_kw if _finite(it_load_kw) else None,
        'path_count': None if isinstance(path_count, bool) else path_count,
    }
    if (
        not _finite(it_load_kw)
        or not _finite(kw_per_path)
        or isinstance(path_count, bool)
        or it_load_kw < 0
        or path_count < 1
        or kw_per_path < 0
    ):
        return _fail(name, 'Non-physical or non-finite redundancy inputs.', measured, {'path_count': '>= 1', 'it_load_kw': '>= 0'})
    expected = {'kw_per_path_min': it_load_kw}
    if kw_per_path + 1e-9 < it_load_kw:
        return _fail(
            name,
            'Each redundant path must carry the full IT load. Half-sizing a 2N path is a fatal takeoff error.',
            measured,
            expected,
        )
    return _ok(name, 'Each path can carry the full IT load.', measured, expected)


def check_priced_bom(
    lines: list[dict[str, Any]],
    tax_rate: float,
    stated_total_usd: float,
    freight_usd: float = 0.0,
) -> CheckResult:
    '''total = subtotal * (1 + tax_rate) + freight, with extensions checked to the cent.

    tax_rate is a fraction: 0.08 means 8 percent. USD throughout.
    '''
    name = 'priced_bom'
    if not lines:
        return _fail(name, 'Priced BOM has no lines.', {'line_count': 0}, {'min_lines': 1})
    if not _finite(tax_rate) or tax_rate < 0 or tax_rate >= 1:
        return _fail(
            name,
            'tax_rate must be a finite fraction in [0, 1). A value such as 8 means the percent was not converted.',
            {'tax_rate': tax_rate if _finite(tax_rate) else None},
            {'tax_rate': '[0, 1)'},
        )
    if not _finite(freight_usd) or freight_usd < 0:
        return _fail(name, 'Freight must be finite and non-negative.', {'freight_usd': freight_usd if _finite(freight_usd) else None}, {'freight_usd': '>= 0'})
    if not _finite(stated_total_usd):
        return _fail(name, 'BOM total must be a finite USD amount.', {'stated_total_usd': None}, {'total_usd': 'finite'})
    problems: list[str] = []
    subtotal = Decimal('0.00')
    for idx, row in enumerate(lines):
        if not isinstance(row, dict):
            return _fail(name, 'line %s is not an object' % idx, {'line': idx}, {'type': 'dict'})
        try:
            if isinstance(row['qty'], bool):
                raise ValueError('boolean qty')
            qty = Decimal(str(row['qty']))
            if not qty.is_finite():
                raise InvalidOperation('non-finite qty')
            unit = _money(row['unit_price_usd'])
            extended = _money(row['extended_price_usd'])
        except (KeyError, TypeError, ValueError, ArithmeticError):
            return _fail(
                name,
                'line %s is missing finite numeric qty, unit_price_usd, or extended_price_usd' % idx,
                {'line': idx},
                {'keys': ['qty', 'unit_price_usd', 'extended_price_usd']},
            )
        if qty < 0 or unit < 0:
            problems.append('line %s has a negative qty or unit price' % idx)
        expect_ext = _money(qty * unit)
        if extended != expect_ext:
            problems.append('line %s extended %s != qty * unit %s' % (idx, extended, expect_ext))
        subtotal += expect_ext
    try:
        expected_total = _money(subtotal * (Decimal('1') + Decimal(str(tax_rate))) + _money(freight_usd))
        stated = _money(stated_total_usd)
    except (InvalidOperation, ValueError, ArithmeticError) as exc:
        return _fail(name, 'BOM total is not a finite USD amount: %s' % exc, {'stated_total_usd': None}, {'total_usd': 'finite'})
    if stated != expected_total:
        problems.append('stated total %s != subtotal*(1+tax)+freight %s' % (stated, expected_total))
    measured = {
        'subtotal_usd': float(subtotal),
        'stated_total_usd': float(stated),
        'line_count': len(lines),
    }
    expected = {'total_usd': float(expected_total), 'subtotal_usd': float(subtotal)}
    if problems:
        return _fail(name, '; '.join(problems), measured, expected)
    return _ok(name, 'BOM extensions and tax roll-up reconcile to the cent.', measured, expected)


def _resolve_deliverable(root: Path, spec: str) -> Path:
    spec_path = Path(spec)
    name = spec_path.name
    direct = root / 'output' / name
    if direct.is_file():
        return direct
    if not spec_path.is_absolute():
        cand = root / spec_path
        if cand.is_file():
            return cand
    matches = sorted(p for p in root.rglob(name) if p.is_file())
    if matches:
        return matches[0]
    if spec_path.is_file():
        return spec_path
    return direct


def _add(checks: list[CheckResult], blocking: list[str], result: CheckResult, force_blocking: bool = False) -> None:
    if force_blocking and not result.passed and result.severity != 'blocking':
        result = CheckResult(result.name, False, 'blocking', result.message, result.measured, result.expected)
    checks.append(result)
    if not result.passed and result.severity == 'blocking':
        blocking.append(result.message)


def _audit_bom_qty(
    checks: list[CheckResult],
    blocking: list[str],
    lines: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    if not lines:
        return
    try:
        pdu_count = _strict_int(summary['pdu_count'])
        racks = _strict_int(summary['rack_count'])
        per = _strict_int(summary['pdus_per_rack'])
    except (KeyError, TypeError, ValueError):
        return

    def _qty(needle: str) -> float:
        total = 0.0
        for row in lines:
            blob = ' '.join(str(v) for v in row.values()).lower()
            if needle in blob:
                total += _strict_float(row.get('qty'), 'qty')
        return total

    try:
        pdu_qty = _qty('pdu')
        whip_qty = _qty('whip')
    except (TypeError, ValueError):
        return
    if pdu_count > 0 and abs(pdu_qty - pdu_count) > 1e-6:
        _add(checks, blocking, _fail(
            'bom_pdu_parity', 'BOM PDU quantity does not match takeoff_summary pdu_count.',
            {'bom_qty': pdu_qty}, {'pdu_count': pdu_count}, 'blocking',
        ))
    expected_whips = racks * per
    if expected_whips > 0 and abs(whip_qty - expected_whips) > 1e-6:
        _add(checks, blocking, _fail(
            'bom_whip_parity', 'BOM whip quantity does not match racks times PDUs per rack.',
            {'bom_qty': whip_qty}, {'whip_count': expected_whips}, 'blocking',
        ))


def _audit_circuits(
    checks: list[CheckResult],
    blocking: list[str],
    summary: dict[str, Any],
) -> None:
    if 'circuits' not in summary:
        return
    it_raw = summary.get('it_load_kw')
    circuits = summary.get('circuits')
    loaded = _finite(it_raw) and float(it_raw) > 0
    if not isinstance(circuits, list):
        _add(checks, blocking, _fail(
            'electrical_register',
            'takeoff_summary.json circuits must be a list of circuit entries.',
            {'circuits': type(circuits).__name__}, {'type': 'list'}, 'blocking',
        ))
        return
    if loaded and len(circuits) == 0:
        _add(checks, blocking, _fail(
            'electrical_register',
            'Circuit register is empty.',
            {'circuits': 0}, {'min_circuits': 1}, 'blocking',
        ))
        return
    for idx, row in enumerate(circuits):
        if not isinstance(row, dict):
            _add(checks, blocking, _fail(
                'electrical_register',
                'Circuit %s is not an object.' % idx,
                {'index': idx}, {'type': 'object'}, 'blocking',
            ))
            continue
        try:
            cont_a = _strict_float(row['continuous_load_a'], 'continuous_load_a')
            ocpd_a = _strict_float(row['ocpd_rating_a'], 'ocpd_rating_a')
            amp_a = _strict_float(row['conductor_ampacity_a'], 'conductor_ampacity_a')
            awg = _strict_int(row['copper_awg']) if row.get('copper_awg') is not None else None
            sized = check_continuous_load_sizing(cont_a, ocpd_a, amp_a, copper_awg=awg)
            length_raw = row['one_way_length_ft'] if 'one_way_length_ft' in row else row['one_way_length']
            reported_raw = row.get('vd_percent', row.get('voltage_drop_percent'))
            reported_vd = _strict_float(reported_raw, 'vd_percent') if reported_raw is not None else None
            drop = check_three_phase_voltage_drop(
                _strict_float(row['current_a'], 'current_a'),
                _strict_float(length_raw, 'one_way_length_ft'),
                _strict_float(row['circular_mils'], 'circular_mils'),
                _strict_float(row['voltage_ll'], 'voltage_ll'),
                max_drop_percent=_strict_float(row.get('max_drop_percent', 3.0), 'max_drop_percent'),
                length_unit=str(row.get('length_unit', 'ft')),
                reported_drop_percent=reported_vd,
            )
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            _add(checks, blocking, _fail(
                'electrical_register',
                'Circuit %s is incomplete: %s' % (idx, exc),
                {'index': idx},
                {'fields': 'continuous_load_a, ocpd_rating_a, conductor_ampacity_a, current_a, one_way_length_ft, circular_mils, voltage_ll'},
                'blocking',
            ))
            continue
        _add(checks, blocking, sized, force_blocking=True)
        _add(checks, blocking, drop, force_blocking=True)
        if all(k in row for k in (
            'base_ampacity_90c_a', 'ambient_c', 'ungrounded_count',
            'neutral_present', 'major_nonlinear_load', 'termination_ampacity_75c_a',
        )):
            try:
                derate = check_ampacity_derating(
                    _strict_float(row['base_ampacity_90c_a'], 'base_ampacity_90c_a'),
                    _strict_float(row['ambient_c'], 'ambient_c'),
                    _strict_int(row['ungrounded_count']),
                    bool(row['neutral_present']),
                    bool(row['major_nonlinear_load']),
                    _strict_float(row['termination_ampacity_75c_a'], 'termination_ampacity_75c_a'),
                    cont_a,
                    designer_allowable_a=(
                        _strict_float(row['designer_allowable_a'], 'designer_allowable_a')
                        if row.get('designer_allowable_a') is not None else None
                    ),
                    designer_ccc_count=(
                        _strict_int(row['designer_ccc_count'])
                        if row.get('designer_ccc_count') is not None else None
                    ),
                )
            except (TypeError, ValueError, OverflowError) as exc:
                derate = _fail('ampacity_derating', 'Circuit %s derating fields invalid: %s' % (idx, exc), {'index': idx}, {'valid': True}, 'blocking')
            _add(checks, blocking, derate, force_blocking=True)
        elif all(k in row for k in ('ungrounded_count', 'neutral_present', 'major_nonlinear_load', 'designer_ccc_count')):
            try:
                ccc_res = check_harmonic_neutral_ccc(
                    _strict_int(row['ungrounded_count']),
                    bool(row['neutral_present']),
                    bool(row['major_nonlinear_load']),
                    _strict_int(row['designer_ccc_count']),
                )
            except (TypeError, ValueError, OverflowError) as exc:
                ccc_res = _fail('harmonic_neutral_ccc', 'Circuit %s CCC fields invalid: %s' % (idx, exc), {'index': idx}, {'valid': True}, 'blocking')
            _add(checks, blocking, ccc_res, force_blocking=True)


def _audit_utility_demand(
    checks: list[CheckResult],
    blocking: list[str],
    summary: dict[str, Any],
) -> None:
    raw = summary.get('utility_it_kw', summary.get('utility_demand_kw'))
    if raw is None:
        return
    if not _finite(raw) or float(raw) < 0:
        _add(checks, blocking, _fail(
            'utility_it_demand', 'Utility IT demand must be finite and non-negative.',
            {'utility_it_kw': None}, {'finite': True}, 'blocking',
        ))
        return
    if not _finite(summary.get('it_load_kw')):
        return
    it_load = float(summary['it_load_kw'])
    raw_f = float(raw)
    if it_load > 0 and abs(raw_f - 2.0 * it_load) / it_load < 0.02:
        _add(checks, blocking, _fail(
            'utility_it_demand',
            'Utility IT demand counts both redundant paths. Demand is the single-path IT load.',
            {'utility_it_kw': raw_f}, {'utility_it_kw': it_load}, 'blocking',
        ))


def _evaluate_archive(path: Path) -> tuple[list[CheckResult], list[str]]:
    checks: list[CheckResult] = []
    blocking: list[str] = []
    try:
        with zipfile.ZipFile(path, 'r') as zf:
            bad = zf.testzip()
            names = [n for n in zf.namelist() if not n.endswith('/')]
            if bad is not None:
                _add(checks, blocking, _fail('zip_integrity', 'Corrupt member %s' % bad, {'bad_member': bad}, {'bad_member': None}, 'blocking'))
                return checks, blocking
            if not names:
                _add(checks, blocking, _fail('zip_nonempty', 'Archive has no files.', {'members': []}, {'min_files': 1}, 'blocking'))
                return checks, blocking
            _add(checks, blocking, _ok('zip_integrity', 'ZIP CRC test passed.', {'members': names}, {'readable': True}))
            lower_map: dict[str, str] = {}
            for member in names:
                lower_map.setdefault(Path(member).name.lower(), member)
            if 'bom.csv' not in lower_map or 'takeoff_summary.json' not in lower_map:
                _add(checks, blocking, _fail(
                    'required_members',
                    'ZIP must contain bom.csv and takeoff_summary.json.',
                    {'members': names},
                    {'required': ['bom.csv', 'takeoff_summary.json']},
                    'blocking',
                ))
                return checks, blocking
            _add(checks, blocking, _ok('required_members', 'Required takeoff members are present.', {'members': names}, {
                'required': ['bom.csv', 'takeoff_summary.json'],
            }))
            bom_text = zf.read(lower_map['bom.csv']).decode('utf-8-sig')
            summary = json.loads(
                zf.read(lower_map['takeoff_summary.json']).decode('utf-8-sig'),
                parse_constant=_reject_nonfinite_json_constant,
            )
    except zipfile.BadZipFile:
        _add(checks, blocking, _fail('zip_integrity', 'File is not a readable ZIP archive.', {'path': str(path)}, {'zip': True}, 'blocking'))
        return checks, blocking
    except (UnicodeError, json.JSONDecodeError, KeyError, ValueError) as exc:
        _add(checks, blocking, _fail('zip_payload', 'Unreadable BOM or summary: %s' % exc, {'error': str(exc)}, {'parse': True}, 'blocking'))
        return checks, blocking

    if not isinstance(summary, dict):
        _add(checks, blocking, _fail('zip_payload', 'takeoff_summary.json must be an object.', {'type': type(summary).__name__}, {'type': 'dict'}, 'blocking'))
        return checks, blocking

    reader = csv.DictReader(io.StringIO(bom_text))
    fields = {(name or '').strip() for name in (reader.fieldnames or [])}
    needed = {'qty', 'unit_price_usd', 'extended_price_usd'}
    lines: list[dict[str, Any]] = []
    if not needed.issubset(fields):
        _add(checks, blocking, _fail('bom_schema', 'bom.csv is missing qty, unit_price_usd, or extended_price_usd.', {
            'fields': sorted(fields),
        }, {'fields': sorted(needed)}, 'blocking'))
    else:
        for raw in reader:
            lines.append({(k or '').strip(): (v.strip() if isinstance(v, str) else v) for k, v in raw.items()})
        _add(checks, blocking, _ok('bom_schema', 'BOM has pricing columns.', {'rows': len(lines)}, {'columns': sorted(needed)}))
        try:
            freight_raw = summary.get('freight_usd', 0)
            freight = _strict_float(0 if freight_raw is None else freight_raw, 'freight_usd')
            price = check_priced_bom(
                lines,
                _strict_float(summary['tax_rate'], 'tax_rate'),
                _strict_float(summary['total_usd'], 'total_usd'),
                freight,
            )
        except (KeyError, TypeError, ValueError, OverflowError, InvalidOperation, ArithmeticError) as exc:
            price = _fail('priced_bom', 'Summary price fields are incomplete: %s' % exc, {}, {'keys': ['tax_rate', 'total_usd']}, 'blocking')
        _add(checks, blocking, price, force_blocking=True)
        try:
            if not lines:
                raise ValueError('empty BOM')
            calc = Decimal('0.00')
            for row in lines:
                if isinstance(row['qty'], bool):
                    raise ValueError('boolean qty')
                qty_dec = Decimal(str(row['qty']))
                if not qty_dec.is_finite():
                    raise InvalidOperation('non-finite qty')
                calc += _money(qty_dec * _money(row['unit_price_usd']))
            stated_sub = _money(summary['subtotal_usd'])
            if stated_sub == calc:
                _add(checks, blocking, _ok('summary_subtotal', 'Summary subtotal matches BOM extensions.', {
                    'subtotal_usd': float(stated_sub),
                }, {'subtotal_usd': float(calc)}))
            else:
                _add(checks, blocking, _fail('summary_subtotal', 'Summary subtotal does not match BOM extensions.', {
                    'subtotal_usd': float(stated_sub),
                }, {'subtotal_usd': float(calc)}, 'blocking'))
        except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
            _add(checks, blocking, _fail('summary_subtotal', 'Subtotal could not be reconciled: %s' % exc, {}, {'subtotal_usd': 'present'}, 'blocking'))

    try:
        per_rack = _strict_int(summary['pdus_per_rack'])
        if per_rack < 2:
            _add(checks, blocking, _fail(
                'dual_cord_pdu',
                'Dual-cord 2N takeoff requires at least two PDUs per rack.',
                {'pdus_per_rack': per_rack}, {'pdus_per_rack': '>= 2'}, 'blocking',
            ))
        whip_val = summary.get('whip_breaker_a')
        has_whip_key = 'whip_breaker_a' in summary
        whip_arg = _strict_float(whip_val, 'whip_breaker_a') if (has_whip_key and whip_val is not None) else None
        voltage_raw = summary.get('voltage_ll', 208.0)
        voltage_arg = _strict_float(208.0 if voltage_raw is None else voltage_raw, 'voltage_ll')
        takeoff = check_data_hall_device_takeoff(
            _strict_float(summary['it_load_kw'], 'it_load_kw'),
            _strict_float(summary['kw_per_rack'], 'kw_per_rack'),
            per_rack,
            _strict_int(summary['pdu_count']),
            counted_racks=_strict_int(summary['rack_count']),
            whip_breaker_a=whip_arg,
            voltage_ll=voltage_arg,
        )
        if has_whip_key and whip_val is None:
            _add(checks, blocking, _fail(
                'whip_declared',
                'Whip breaker amperes cannot be null when declared.',
                {'whip_breaker_a': None}, {'whip_breaker_a': 'finite A'}, 'blocking',
            ))
    except (KeyError, TypeError, ValueError, OverflowError, InvalidOperation, ArithmeticError) as exc:
        takeoff = _fail('data_hall_device_takeoff', 'Summary takeoff fields are incomplete: %s' % exc, {}, {
            'keys': ['it_load_kw', 'kw_per_rack', 'pdus_per_rack', 'pdu_count', 'rack_count'],
        }, 'blocking')
    _add(checks, blocking, takeoff, force_blocking=True)
    if 'kw_per_path' in summary:
        try:
            redundancy = check_path_redundancy_capacity(
                _strict_float(summary['it_load_kw'], 'it_load_kw'),
                _strict_int(summary.get('path_count', 2)),
                _strict_float(summary['kw_per_path'], 'kw_per_path'),
            )
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            redundancy = _fail('path_redundancy_capacity', 'Redundancy path fields invalid: %s' % exc, {}, {'kw_per_path': 'finite'}, 'blocking')
        _add(checks, blocking, redundancy, force_blocking=True)
    _audit_bom_qty(checks, blocking, lines, summary)
    _audit_circuits(checks, blocking, summary)
    _audit_utility_demand(checks, blocking, summary)
    return checks, blocking


def verify_deliverables(root_dir: str | Path, final_message: str = '') -> dict[str, Any]:
    '''Verify the ZIP named by TASK_SPEC and the priced takeoff inside it.

    final_message is accepted for harness compatibility and is not graded.
    '''
    del final_message
    root = Path(root_dir)
    checks: list[CheckResult] = []
    blocking: list[str] = []
    for spec in TASK_SPEC['deliverables']:
        path = _resolve_deliverable(root, spec)
        if not path.is_file():
            _add(checks, blocking, _fail(
                'deliverable_exists',
                'Missing deliverable file: %s' % path,
                {'path': str(path)},
                {'exists': True},
                'blocking',
            ))
            continue
        _add(checks, blocking, _ok('deliverable_exists', 'Found %s.' % path.name, {'path': str(path)}, {'exists': True}))
        part_checks, part_blocking = _evaluate_archive(path)
        checks.extend(part_checks)
        blocking.extend(part_blocking)
    passed_n = sum(1 for item in checks if item.passed)
    total_n = len(checks)
    score = round(100.0 * passed_n / total_n, 2) if total_n else 0.0
    return {
        'passed': len(blocking) == 0 and total_n > 0,
        'score_estimate': score,
        'checks': [item.as_dict() for item in checks],
        'blocking_errors': blocking,
    }
