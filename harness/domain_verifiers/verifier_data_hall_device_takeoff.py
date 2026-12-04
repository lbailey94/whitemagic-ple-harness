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
from decimal import Decimal, ROUND_HALF_UP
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


def bundle_adjustment_factor(current_carrying_conductors: int) -> float:
    '''NEC Table 310.15(C)(1) adjustment, dimensionless.'''
    if current_carrying_conductors < 1:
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
    for lo, hi, factor in _TEMP_90C:
        if lo <= ambient_c <= hi:
            return factor
    raise ValueError('ambient %s C is outside the 21-80 C correction table' % ambient_c)


def code_required_ccc(ungrounded_count: int, neutral_present: bool, major_nonlinear_load: bool) -> int:
    '''CCC count per NEC 310.15(E).

    A 2-wire circuit counts both conductors. On a multiwire circuit the neutral
    counts only when it carries the major portion as a nonlinear harmonic current.
    '''
    if ungrounded_count < 1:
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
    if circular_mils <= 0 or one_way_length_ft < 0 or current_a < 0:
        raise ValueError('non-physical voltage-drop inputs')
    return (math.sqrt(3.0) * k * current_a * one_way_length_ft) / circular_mils


def whip_continuous_kw(voltage_ll: float, breaker_a: float, continuous_fraction: float = 0.8) -> float:
    '''Continuous 3-phase whip capacity in kilowatts.

    P_kW = sqrt(3) * V_ll * I_breaker * fraction / 1000.
    The default fraction 0.8 is the reciprocal of the 125 percent continuous rule.
    '''
    if voltage_ll <= 0 or breaker_a <= 0 or not (0 < continuous_fraction <= 1):
        raise ValueError('non-physical whip inputs')
    return math.sqrt(3.0) * voltage_ll * breaker_a * continuous_fraction / 1000.0


def _money(value: Decimal | str | int | float) -> Decimal:
    return Decimal(str(value)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)


def _rack_count(it_load_kw: float, kw_per_rack: float) -> int:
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
        if not value.is_integer():
            raise ValueError('fractional count')
        return int(value)
    dec = Decimal(str(value))
    if dec != dec.to_integral_value():
        raise ValueError('fractional count')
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
        'continuous_load_a': continuous_load_a,
        'ocpd_rating_a': ocpd_rating_a,
        'conductor_ampacity_a': conductor_ampacity_a,
        'copper_awg': copper_awg,
    }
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
    if copper_awg is not None:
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
) -> CheckResult:
    '''Percent drop versus a branch limit of 3 or a combined limit of 5.

    length_unit must be feet. Meter inputs are rejected so they cannot be
    silently treated as feet.
    '''
    name = 'three_phase_voltage_drop'
    unit = length_unit.strip().lower()
    if unit in {'m', 'meter', 'meters', 'metre', 'metres'}:
        return _fail(
            name,
            'Length unit is meters. The NEC K-factor formula uses one-way feet. Refusing to treat meters as feet.',
            {'length_unit': length_unit, 'one_way_length': one_way_length},
            {'length_unit': 'ft'},
        )
    if unit not in {'ft', 'feet', 'foot'}:
        return _fail(name, 'Unsupported length unit. Use feet.', {'length_unit': length_unit}, {'length_unit': 'ft'})
    if voltage_ll <= 0 or max_drop_percent <= 0 or circular_mils <= 0:
        return _fail(name, 'Voltage, drop limit, and circular mils must be positive.', {
            'voltage_ll': voltage_ll,
            'max_drop_percent': max_drop_percent,
            'circular_mils': circular_mils,
        }, {'voltage_ll': '> 0'})
    if current_a < 0 or one_way_length < 0:
        return _fail(name, 'Current and length cannot be negative.', {
            'current_a': current_a,
            'one_way_length_ft': one_way_length,
        }, {'current_a': '>= 0', 'one_way_length_ft': '>= 0'})
    drop_v = three_phase_drop_volts(current_a, one_way_length, circular_mils, k)
    drop_percent = (drop_v / voltage_ll) * 100.0
    measured = {
        'drop_v': drop_v,
        'drop_percent': drop_percent,
        'one_way_length_ft': one_way_length,
        'current_a': current_a,
        'voltage_ll': voltage_ll,
        'k_ohm_cmil_per_ft': k,
    }
    expected = {'max_drop_percent': max_drop_percent}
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
        return _fail(name, str(exc), {'ambient_c': ambient_c, 'ungrounded_count': ungrounded_count}, {
            'ambient_c': '21-80 C table',
        })
    if base_ampacity_90c_a <= 0 or termination_ampacity_75c_a <= 0 or continuous_load_a < 0:
        return _fail(name, 'Base and termination ampacity must be positive and load cannot be negative.', {
            'base_ampacity_90c_a': base_ampacity_90c_a,
            'termination_ampacity_75c_a': termination_ampacity_75c_a,
            'continuous_load_a': continuous_load_a,
        }, {'base_ampacity_90c_a': '> 0'})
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
    required = code_required_ccc(ungrounded_count, neutral_present, major_nonlinear_load)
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
    if kw_per_rack <= 0 or pdus_per_rack < 1 or it_load_kw < 0:
        return _fail(name, 'IT load must be >= 0, and rack density and PDUs per rack must be positive.', {
            'it_load_kw': it_load_kw,
            'kw_per_rack': kw_per_rack,
            'pdus_per_rack': pdus_per_rack,
        }, {'kw_per_rack': '> 0', 'pdus_per_rack': '>= 1'})
    racks = _rack_count(it_load_kw, kw_per_rack)
    expected_pdu = racks * pdus_per_rack
    problems: list[str] = []
    if counted_pdu != expected_pdu:
        problems.append('PDU quantity %s != racks %s x pdus_per_rack %s' % (counted_pdu, racks, pdus_per_rack))
    if counted_racks is not None and counted_racks != racks:
        problems.append('rack quantity %s != ceil(IT kW / kW per rack) = %s' % (counted_racks, racks))
    whip_kw = None
    if whip_breaker_a is not None:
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
    measured = {'kw_per_path': kw_per_path, 'it_load_kw': it_load_kw, 'path_count': path_count}
    if it_load_kw < 0 or path_count < 1 or kw_per_path < 0:
        return _fail(name, 'Non-physical redundancy inputs.', measured, {'path_count': '>= 1', 'it_load_kw': '>= 0'})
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
    if tax_rate < 0 or tax_rate >= 1:
        return _fail(
            name,
            'tax_rate must be a fraction in [0, 1). A value such as 8 means the percent was not converted.',
            {'tax_rate': tax_rate},
            {'tax_rate': '[0, 1)'},
        )
    if freight_usd < 0:
        return _fail(name, 'Freight cannot be negative.', {'freight_usd': freight_usd}, {'freight_usd': '>= 0'})
    problems: list[str] = []
    subtotal = Decimal('0.00')
    for idx, row in enumerate(lines):
        try:
            qty = Decimal(str(row['qty']))
            unit = _money(row['unit_price_usd'])
            extended = _money(row['extended_price_usd'])
        except (KeyError, TypeError, ValueError, ArithmeticError):
            return _fail(
                name,
                'line %s is missing numeric qty, unit_price_usd, or extended_price_usd' % idx,
                {'line': idx},
                {'keys': ['qty', 'unit_price_usd', 'extended_price_usd']},
            )
        if qty < 0 or unit < 0:
            problems.append('line %s has a negative qty or unit price' % idx)
        expect_ext = _money(qty * unit)
        if extended != expect_ext:
            problems.append('line %s extended %s != qty * unit %s' % (idx, extended, expect_ext))
        subtotal += expect_ext
    expected_total = _money(subtotal * (Decimal('1') + Decimal(str(tax_rate))) + _money(freight_usd))
    stated = _money(stated_total_usd)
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
    if spec_path.is_file():
        return spec_path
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
    return direct


def _add(checks: list[CheckResult], blocking: list[str], result: CheckResult, force_blocking: bool = False) -> None:
    if force_blocking and not result.passed and result.severity != 'blocking':
        result = CheckResult(result.name, False, 'blocking', result.message, result.measured, result.expected)
    checks.append(result)
    if not result.passed and result.severity == 'blocking':
        blocking.append(result.message)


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
            bom_text = zf.read(lower_map['bom.csv']).decode('utf-8')
            summary = json.loads(zf.read(lower_map['takeoff_summary.json']).decode('utf-8'))
    except zipfile.BadZipFile:
        _add(checks, blocking, _fail('zip_integrity', 'File is not a readable ZIP archive.', {'path': str(path)}, {'zip': True}, 'blocking'))
        return checks, blocking
    except (UnicodeError, json.JSONDecodeError, KeyError) as exc:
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
            freight = float(summary.get('freight_usd', 0) or 0)
            price = check_priced_bom(lines, float(summary['tax_rate']), float(summary['total_usd']), freight)
        except (KeyError, TypeError, ValueError) as exc:
            price = _fail('priced_bom', 'Summary price fields are incomplete: %s' % exc, {}, {'keys': ['tax_rate', 'total_usd']}, 'blocking')
        _add(checks, blocking, price, force_blocking=True)
        try:
            calc = Decimal('0.00')
            for row in lines:
                calc += _money(Decimal(str(row['qty'])) * _money(row['unit_price_usd']))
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
        takeoff = check_data_hall_device_takeoff(
            float(summary['it_load_kw']),
            float(summary['kw_per_rack']),
            _strict_int(summary['pdus_per_rack']),
            _strict_int(summary['pdu_count']),
            counted_racks=_strict_int(summary['rack_count']),
        )
    except (KeyError, TypeError, ValueError) as exc:
        takeoff = _fail('data_hall_device_takeoff', 'Summary takeoff fields are incomplete: %s' % exc, {}, {
            'keys': ['it_load_kw', 'kw_per_rack', 'pdus_per_rack', 'pdu_count', 'rack_count'],
        }, 'blocking')
    _add(checks, blocking, takeoff, force_blocking=True)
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
