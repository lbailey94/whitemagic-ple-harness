# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

'''Deterministic verifier for a pre-application feeder-capacity response.

Units are amperes, volts line-to-line, kilovolt-amperes, feet, ohms per 1000 feet,
circular mils, and degrees Celsius. Three-phase voltage drop is the lagging-load
magnitude method. Available fault current is the infinite-bus, transformer-limited
symmetrical value I_full_load / Z_pu.
'''
from __future__ import annotations

import json
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

SQRT3 = math.sqrt(3.0)
K_COPPER_75C = 12.9  # ohm-circular mil per foot, near 75 C
K_ALUMINUM_75C = 21.2  # ohm-circular mil per foot, near 75 C
CMIL_PER_MM2 = 1973.52524139  # 1 mm^2 in circular mils

TASK_SPEC = {
    'id': 'pre-application-capacity-response',
    'title': 'Response to a pre-application request for feeder capacity',
    'domain': 'Electrical engineering',
    'grading': 'rubric',
    'deliverables': [
        '/filesystem/',
        '/app/output/',
        '/app/tools/.apps_data/',
    ],
    'final_message': True,
    'governing_standards': [
        'NFPA 70-2023 National Electrical Code Articles 110, 215, 220, and 310',
        'ANSI C84.1-2020 Electric Power Systems and Equipment - Voltage Ratings (60 Hz)',
        'IEEE Std 141-1993 Recommended Practice for Electric Power Distribution for Industrial Plants (Red Book)',
        'IEEE Std 551-2006 Guide for Calculating AC Short-Circuit Currents in Industrial and Commercial Power Systems',
        'IEEE Std C57.12.00 Standard for General Requirements for Liquid-Immersed Distribution, Power, and Regulating Transformers',
        'UL 489 Standard for Molded-Case Circuit Breakers, Molded-Case Switches, and Circuit-Breaker Enclosures',
    ],
    'fatal_traps': [
        'Omitting sqrt(3) when converting three-phase kVA to line amperes (using I = S/V)',
        'Applying the single-phase 2*I*(R*cos phi + X*sin phi)*L voltage-drop multiplier to a three-phase feeder',
        'Sizing the feeder at 100 percent of continuous load instead of NEC 215.2(A)(1) (125 percent continuous plus 100 percent noncontinuous) before derating',
        'Using table ampacity without the ambient correction sqrt((Tc-Ta)/(Tc-30C)) and NEC Table 310.15(C)(1) bundling adjustment',
        'Treating a kcmil value as circular mils (missing the factor of 1000) or mixing mm2 with kcmil',
        'Granting new demand that exceeds feeder rating minus existing demand after the 125 percent continuous factor',
        'Accepting an equipment short-circuit current rating below the infinite-bus transformer fault current I_full_load/Z_pu',
        'Submitting an empty or corrupt deliverable ZIP, or a final message that states no numeric capacity',
    ],
}


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: float
    expected: float


def _result(
    name: str,
    passed: bool,
    severity: str,
    message: str,
    measured: float,
    expected: float,
) -> CheckResult:
    return CheckResult(name, passed, severity, message, float(measured), float(expected))


def three_phase_line_current_a(kva: float, v_ll: float) -> float:
    '''Balanced three-phase line current in amperes.

    I = (S_kVA * 1000) / (sqrt(3) * V_LL).
    '''
    if kva < 0:
        raise ValueError('kva must be >= 0')
    if v_ll <= 0:
        raise ValueError('v_ll must be > 0')
    return (kva * 1000.0) / (SQRT3 * v_ll)


def check_three_phase_line_current(
    kva: float,
    v_ll: float,
    claimed_amps: float,
    rel_tol: float = 0.01,
) -> CheckResult:
    '''Pass only a sqrt(3) line-current claim. Flag an S/V claim as fatal.'''
    expected = three_phase_line_current_a(kva, v_ll)
    omitted = (kva * 1000.0) / v_ll
    if expected == 0.0:
        passed = abs(claimed_amps) <= 1e-9
        return _result(
            'three_phase_line_current',
            passed,
            'info' if passed else 'fatal',
            'Zero kVA produces zero line current',
            claimed_amps,
            expected,
        )
    matches_omitted = math.isclose(claimed_amps, omitted, rel_tol=rel_tol)
    matches_expected = math.isclose(claimed_amps, expected, rel_tol=rel_tol)
    if matches_omitted and not matches_expected:
        return _result(
            'three_phase_line_current',
            False,
            'fatal',
            'Claimed current matches S/V and omits 1/sqrt(3) for a three-phase feeder',
            claimed_amps,
            expected,
        )
    return _result(
        'three_phase_line_current',
        matches_expected,
        'info' if matches_expected else 'major',
        'Three-phase line current I = S*1000/(sqrt(3)*V)',
        claimed_amps,
        expected,
    )


def nec_required_ampacity_before_derate(i_continuous_a: float, i_noncontinuous_a: float) -> float:
    '''NEC 215.2(A)(1) ampacity before adjustment, in amperes.'''
    if i_continuous_a < 0 or i_noncontinuous_a < 0:
        raise ValueError('loads must be >= 0')
    return 1.25 * i_continuous_a + i_noncontinuous_a


def load_to_be_served_a(i_continuous_a: float, i_noncontinuous_a: float) -> float:
    '''Continuous plus noncontinuous load to be served, in amperes.'''
    if i_continuous_a < 0 or i_noncontinuous_a < 0:
        raise ValueError('loads must be >= 0')
    return i_continuous_a + i_noncontinuous_a


def check_nec_215_2_feeder(
    table_ampacity_a: float,
    corrected_ampacity_a: float,
    i_continuous_a: float,
    i_noncontinuous_a: float,
) -> CheckResult:
    '''Both NEC 215.2(A)(1) legs.

    Before correction: table ampacity >= 125 percent continuous + noncontinuous.
    After correction: corrected ampacity >= continuous + noncontinuous.
    measured is the tighter margin in amperes. expected is 0.
    '''
    if table_ampacity_a < 0 or corrected_ampacity_a < 0:
        raise ValueError('ampacity must be >= 0')
    required_before = nec_required_ampacity_before_derate(i_continuous_a, i_noncontinuous_a)
    required_after = load_to_be_served_a(i_continuous_a, i_noncontinuous_a)
    margin_before = table_ampacity_a - required_before
    margin_after = corrected_ampacity_a - required_after
    passed = margin_before >= -1e-9 and margin_after >= -1e-9
    tighter = margin_before if margin_before < margin_after else margin_after
    return _result(
        'nec_215_2_feeder',
        passed,
        'info' if passed else 'fatal',
        'NEC 215.2(A)(1) before-derate and after-derate feeder ampacity',
        tighter,
        0.0,
    )


def adjustment_factor(n_ccc: int) -> float:
    '''NEC 2023 Table 310.15(C)(1) factor for current-carrying conductors.'''
    if n_ccc <= 0:
        raise ValueError('n_ccc must be >= 1')
    if n_ccc <= 3:
        return 1.0
    if n_ccc <= 6:
        return 0.80
    if n_ccc <= 9:
        return 0.70
    if n_ccc <= 20:
        return 0.50
    if n_ccc <= 30:
        return 0.45
    if n_ccc <= 40:
        return 0.40
    return 0.35


def temperature_correction_factor(tc_c: float, ta_c: float, tb_c: float = 30.0) -> float:
    '''NEC ambient factor sqrt((Tc - Ta) / (Tc - Tb)), temperatures in Celsius.

    Tb is 30 C for the standard ampacity tables.
    '''
    if tc_c <= tb_c:
        raise ValueError('conductor rating must exceed the table base ambient')
    if ta_c >= tc_c:
        raise ValueError('ambient must be below the conductor temperature rating')
    return math.sqrt((tc_c - ta_c) / (tc_c - tb_c))


def corrected_ampacity_a(
    table_ampacity_a: float,
    tc_c: float,
    ta_c: float,
    n_ccc: int,
) -> float:
    '''Table ampacity times temperature factor times bundling factor, amperes.'''
    if table_ampacity_a < 0:
        raise ValueError('table ampacity must be >= 0')
    return table_ampacity_a * temperature_correction_factor(tc_c, ta_c) * adjustment_factor(n_ccc)


def check_derated_ampacity(
    table_ampacity_a: float,
    tc_c: float,
    ta_c: float,
    n_ccc: int,
    required_a: float,
) -> CheckResult:
    '''Corrected ampacity must cover the required amperes.'''
    measured = corrected_ampacity_a(table_ampacity_a, tc_c, ta_c, n_ccc)
    passed = measured + 1e-9 >= required_a
    return _result(
        'derated_ampacity',
        passed,
        'info' if passed else 'major',
        'Table ampacity times temperature correction times bundling adjustment',
        measured,
        required_a,
    )


def _z_effective(r_ohm_per_1000ft: float, x_ohm_per_1000ft: float, power_factor: float) -> float:
    if r_ohm_per_1000ft < 0 or x_ohm_per_1000ft < 0:
        raise ValueError('R and X must be >= 0')
    if not 0.0 < power_factor <= 1.0:
        raise ValueError('power factor must be in (0, 1] for a lagging load')
    sin_phi = math.sin(math.acos(power_factor))
    return r_ohm_per_1000ft * power_factor + x_ohm_per_1000ft * sin_phi


def voltage_drop_volts(
    current_a: float,
    one_way_ft: float,
    r_ohm_per_1000ft: float,
    x_ohm_per_1000ft: float,
    power_factor: float,
    phases: int = 3,
) -> float:
    '''Effective voltage drop in volts for a lagging load.

    Three-phase: sqrt(3) * I * (R cos phi + X sin phi) * (L_ft / 1000).
    Single-phase: 2 * I * (R cos phi + X sin phi) * (L_ft / 1000).
    R and X are ohms per 1000 feet.
    '''
    if current_a < 0 or one_way_ft < 0:
        raise ValueError('current and length must be >= 0')
    if phases not in (1, 3):
        raise ValueError('phases must be 1 or 3')
    z_eff = _z_effective(r_ohm_per_1000ft, x_ohm_per_1000ft, power_factor)
    multiplier = SQRT3 if phases == 3 else 2.0
    return multiplier * current_a * z_eff * (one_way_ft / 1000.0)


def k_method_voltage_drop_volts(
    current_a: float,
    one_way_ft: float,
    circular_mils: float,
    phases: int = 3,
    conductor: str = 'Cu',
) -> float:
    '''Unity-power-factor K method, reactance neglected, drop in volts.

    VD = m * K * I * D_ft / circular_mils.
    m is sqrt(3) for three-phase and 2 for single-phase.
    K is 12.9 for copper and 21.2 for aluminum (ohm-circular mil per foot).
    '''
    if circular_mils <= 0:
        raise ValueError('circular_mils must be > 0')
    if current_a < 0 or one_way_ft < 0:
        raise ValueError('current and length must be >= 0')
    if phases not in (1, 3):
        raise ValueError('phases must be 1 or 3')
    key = conductor.strip().lower()
    if key in ('cu', 'copper'):
        k_value = K_COPPER_75C
    elif key in ('al', 'aluminum', 'aluminium'):
        k_value = K_ALUMINUM_75C
    else:
        raise ValueError('conductor must be Cu or Al')
    multiplier = SQRT3 if phases == 3 else 2.0
    return (multiplier * k_value * current_a * one_way_ft) / circular_mils


def check_feeder_voltage_drop(
    current_a: float,
    one_way_ft: float,
    r_ohm_per_1000ft: float,
    x_ohm_per_1000ft: float,
    power_factor: float,
    v_nominal: float,
    phases: int = 3,
    limit_percent: float = 3.0,
) -> CheckResult:
    '''Feeder drop versus the NEC 215.2 informational 3 percent limit.

    measured and the limit are percent of nominal line-to-line voltage.
    '''
    if v_nominal <= 0:
        raise ValueError('v_nominal must be > 0')
    if limit_percent <= 0:
        raise ValueError('limit_percent must be > 0')
    vd = voltage_drop_volts(
        current_a,
        one_way_ft,
        r_ohm_per_1000ft,
        x_ohm_per_1000ft,
        power_factor,
        phases,
    )
    pct = 100.0 * vd / v_nominal
    passed = pct <= limit_percent + 1e-6
    return _result(
        'feeder_voltage_drop',
        passed,
        'info' if passed else 'major',
        'Feeder voltage drop percent versus the 3 percent informational limit',
        pct,
        limit_percent,
    )


def check_voltage_drop_phase_multiplier(
    current_a: float,
    one_way_ft: float,
    r_ohm_per_1000ft: float,
    x_ohm_per_1000ft: float,
    power_factor: float,
    claimed_vd_volts: float,
    phases: int = 3,
) -> CheckResult:
    '''Fatal when a three-phase feeder is assigned the single-phase multiplier.'''
    correct = voltage_drop_volts(
        current_a,
        one_way_ft,
        r_ohm_per_1000ft,
        x_ohm_per_1000ft,
        power_factor,
        phases,
    )
    if phases == 3:
        single = voltage_drop_volts(
            current_a,
            one_way_ft,
            r_ohm_per_1000ft,
            x_ohm_per_1000ft,
            power_factor,
            1,
        )
        used_single = math.isclose(claimed_vd_volts, single, rel_tol=1e-6, abs_tol=1e-8)
        used_three = math.isclose(claimed_vd_volts, correct, rel_tol=1e-6, abs_tol=1e-8)
        if used_single and not used_three:
            return _result(
                'voltage_drop_phase_multiplier',
                False,
                'fatal',
                'Claimed drop uses the single-phase 2*I*Z*L multiplier on a three-phase feeder',
                claimed_vd_volts,
                correct,
            )
    passed = math.isclose(claimed_vd_volts, correct, rel_tol=1e-6, abs_tol=1e-8)
    return _result(
        'voltage_drop_phase_multiplier',
        passed,
        'info' if passed else 'major',
        'Voltage drop matched the phase-correct magnitude method',
        claimed_vd_volts,
        correct,
    )


def circular_mils_from_stated_area(area: float, unit: str) -> float:
    '''Convert kcmil, cmil, or mm2 to circular mils.'''
    if area < 0:
        raise ValueError('area must be >= 0')
    key = unit.strip().lower().replace(' ', '').rstrip('.')
    if key in ('kcmil', 'mcm'):
        return area * 1000.0
    if key in ('cmil', 'circularmils'):
        return area
    if key in ('mm2', 'mm^2', 'mm\u00b2'):
        return area * CMIL_PER_MM2
    raise ValueError('unit must be kcmil, cmil, or mm2')


def check_conductor_area_units(stated_area: float, unit: str, claimed_cmil: float) -> CheckResult:
    '''Fatal when kcmil is copied through as circular mils.'''
    expected = circular_mils_from_stated_area(stated_area, unit)
    key = unit.strip().lower().replace(' ', '').rstrip('.')
    if (
        key in ('kcmil', 'mcm')
        and stated_area != 0
        and math.isclose(claimed_cmil, stated_area, rel_tol=1e-6, abs_tol=1e-6)
        and not math.isclose(claimed_cmil, expected, rel_tol=1e-6, abs_tol=1e-6)
    ):
        return _result(
            'conductor_area_units',
            False,
            'fatal',
            'kcmil was not multiplied by 1000 to obtain circular mils',
            claimed_cmil,
            expected,
        )
    if expected == 0:
        passed = abs(claimed_cmil) <= 1e-6
    else:
        passed = math.isclose(claimed_cmil, expected, rel_tol=1e-4, abs_tol=0.5)
    return _result(
        'conductor_area_units',
        passed,
        'info' if passed else 'major',
        'Conductor area converted to circular mils',
        claimed_cmil,
        expected,
    )


def transformer_symmetrical_fault_amps(kva: float, v_ll: float, z_pu: float) -> float:
    '''Infinite-bus transformer-limited symmetrical fault current, amperes.

    Isc = I_full_load / Z_pu. Upstream source impedance is neglected, which
    overstates fault current and is conservative for an SCCR screen.
    '''
    if z_pu <= 0:
        raise ValueError('z_pu must be > 0')
    return three_phase_line_current_a(kva, v_ll) / z_pu


def check_equipment_sccr(
    kva: float,
    v_ll: float,
    z_pu: float,
    equipment_sccr_a: float,
) -> CheckResult:
    '''NEC 110.9 / 110.10: equipment SCCR must be at least available fault current.

    measured is available symmetrical amperes. expected is the equipment rating.
    '''
    if equipment_sccr_a < 0:
        raise ValueError('equipment_sccr_a must be >= 0')
    available = transformer_symmetrical_fault_amps(kva, v_ll, z_pu)
    passed = equipment_sccr_a + 1e-6 >= available
    return _result(
        'equipment_sccr',
        passed,
        'info' if passed else 'fatal',
        'Equipment SCCR must be at least the transformer-limited symmetrical fault current',
        available,
        equipment_sccr_a,
    )


def check_spare_feeder_capacity(
    feeder_rating_a: float,
    existing_demand_a: float,
    new_continuous_a: float,
    new_noncontinuous_a: float,
) -> CheckResult:
    '''Remaining amperes versus the NEC-sized new load.

    existing_demand_a is demand already charged to the feeder.
    New load uses 125 percent of continuous plus 100 percent of noncontinuous.
    measured is remaining amperes. expected is required new amperes.
    '''
    if feeder_rating_a < 0 or existing_demand_a < 0:
        raise ValueError('rating and existing demand must be >= 0')
    required_new = nec_required_ampacity_before_derate(new_continuous_a, new_noncontinuous_a)
    remaining = feeder_rating_a - existing_demand_a
    passed = remaining + 1e-9 >= required_new
    return _result(
        'spare_feeder_capacity',
        passed,
        'info' if passed else 'fatal',
        'Spare feeder amperes versus 125 percent of new continuous load plus new noncontinuous load',
        remaining,
        required_new,
    )


def check_ansi_c84_range_a(measured_v: float, nominal_v: float) -> CheckResult:
    '''Screen a reported voltage against +/- 5 percent of nominal.

    For 480 V this is the ANSI C84.1 Range A service window, 456 V to 504 V.
    measured is the reported volts. expected is nominal volts.
    '''
    if nominal_v <= 0:
        raise ValueError('nominal_v must be > 0')
    lo = nominal_v * 0.95
    hi = nominal_v * 1.05
    tol = max(1e-6, abs(nominal_v) * 1e-9)
    passed = (lo - tol) <= measured_v <= (hi + tol)
    return _result(
        'ansi_c84_range_a',
        passed,
        'info' if passed else 'major',
        'Reported voltage versus +/- 5 percent of nominal (ANSI C84.1 Range A service band)',
        measured_v,
        nominal_v,
    )


def _examine_zip(path: Path) -> tuple[bool, str]:
    if not zipfile.is_zipfile(path):
        return False, f'corrupt archive: {path.name}'
    try:
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
            if bad is not None:
                return False, f'corrupt member {bad} in {path.name}'
            if len(archive.namelist()) == 0:
                return False, f'empty archive: {path.name}'
    except zipfile.BadZipFile:
        return False, f'corrupt archive: {path.name}'
    return True, ''


def _dir_nonempty(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any(path.iterdir())


def _output_text(output_dir: Path) -> str:
    chunks: list[str] = []
    if not output_dir.is_dir():
        return ''
    allowed = {'.txt', '.md', '.json', '.csv'}
    for file_path in output_dir.rglob('*'):
        if file_path.is_file() and file_path.suffix.lower() in allowed:
            chunks.append(file_path.read_text(encoding='utf-8', errors='replace'))
    return '\n'.join(chunks)


_NONFINITE_TOKENS = frozenset({'inf', '+inf', '-inf', 'infinity', '+infinity', '-infinity', 'nan'})
_TEXT_NONFINITE_ASSIGN_RE = re.compile(
    r'(?i)(?:=|:)\s*[+-]?(?:inf(?:inity)?|nan)(?![A-Za-z0-9_])'
)
_FINAL_MSG_UNIT_RE = re.compile(
    r'(?i)(?:\b(?:amps?|amperes?|kva|kw|mw|volts?|kv)\b|\d\s*[av]\b)'
)


class _NonFiniteJsonError(ValueError):
    pass


def _reject_nonfinite_json_constant(token: str) -> None:
    raise _NonFiniteJsonError(f'non-finite JSON constant {token!r} is not allowed')


def _finite_number(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f'{label} must be numeric, not bool')
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{label} is not numeric') from exc
    if not math.isfinite(number):
        raise ValueError(f'{label} must be finite')
    return number


def _scan_json_nonfinite_values(obj: object, prefix: str = '$') -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for key, val in obj.items():
            hits.extend(_scan_json_nonfinite_values(val, f'{prefix}.{key}'))
            if len(hits) >= 5:
                return hits
    elif isinstance(obj, list):
        for idx, val in enumerate(obj):
            hits.extend(_scan_json_nonfinite_values(val, f'{prefix}[{idx}]'))
            if len(hits) >= 5:
                return hits
    elif isinstance(obj, float) and not math.isfinite(obj):
        hits.append(f'{prefix} is non-finite ({obj})')
    elif isinstance(obj, str) and obj.strip().lower() in _NONFINITE_TOKENS:
        hits.append(f'{prefix} has non-finite token {obj!r}')
    return hits


def _output_json_nonfinite_errors(output_dir: Path) -> list[str]:
    if not output_dir.is_dir():
        return []
    errors: list[str] = []
    for file_path in sorted(output_dir.rglob('*.json')):
        if not file_path.is_file():
            continue
        try:
            raw = file_path.read_text(encoding='utf-8', errors='replace')
            parsed = json.loads(raw, parse_constant=_reject_nonfinite_json_constant)
        except _NonFiniteJsonError as exc:
            errors.append(f'{file_path.name}: {exc}')
            continue
        except (OSError, json.JSONDecodeError):
            continue
        for hit in _scan_json_nonfinite_values(parsed, file_path.name):
            errors.append(hit)
    return errors


def _claims_check_results(output_dir: Path) -> tuple[bool, list[str]]:
    '''Code-basis gate when capacity_claims.json is present.'''
    path = output_dir / 'capacity_claims.json'
    if not path.is_file():
        return False, []
    try:
        payload = json.loads(
            path.read_text(encoding='utf-8'),
            parse_constant=_reject_nonfinite_json_constant,
        )
        if not isinstance(payload, dict):
            raise TypeError('capacity_claims.json root must be a JSON object')
        results: list[CheckResult] = [
            check_three_phase_line_current(
                _finite_number(payload['kva'], 'kva'),
                _finite_number(payload['v_ll'], 'v_ll'),
                _finite_number(payload['line_amps'], 'line_amps'),
            )
        ]
        vd = payload['vd']
        if not isinstance(vd, dict):
            raise TypeError('vd must be a JSON object')
        results.append(
            check_voltage_drop_phase_multiplier(
                _finite_number(vd['current_a'], 'vd.current_a'),
                _finite_number(vd['one_way_ft'], 'vd.one_way_ft'),
                _finite_number(vd['r_ohm_per_1000ft'], 'vd.r_ohm_per_1000ft'),
                _finite_number(vd['x_ohm_per_1000ft'], 'vd.x_ohm_per_1000ft'),
                _finite_number(vd['power_factor'], 'vd.power_factor'),
                _finite_number(vd['claimed_vd_volts'], 'vd.claimed_vd_volts'),
                3,
            )
        )
        if isinstance(payload.get('nec_215_2'), dict):
            nec = payload['nec_215_2']
            results.append(
                check_nec_215_2_feeder(
                    _finite_number(nec['table_ampacity_a'], 'nec_215_2.table_ampacity_a'),
                    _finite_number(nec['corrected_ampacity_a'], 'nec_215_2.corrected_ampacity_a'),
                    _finite_number(nec['i_continuous_a'], 'nec_215_2.i_continuous_a'),
                    _finite_number(nec['i_noncontinuous_a'], 'nec_215_2.i_noncontinuous_a'),
                )
            )
        if isinstance(payload.get('sccr'), dict):
            sccr = payload['sccr']
            results.append(
                check_equipment_sccr(
                    _finite_number(sccr.get('kva', payload['kva']), 'sccr.kva'),
                    _finite_number(sccr.get('v_ll', payload['v_ll']), 'sccr.v_ll'),
                    _finite_number(sccr['z_pu'], 'sccr.z_pu'),
                    _finite_number(sccr['equipment_sccr_a'], 'sccr.equipment_sccr_a'),
                )
            )
        if isinstance(payload.get('spare_capacity'), dict):
            spare = payload['spare_capacity']
            results.append(
                check_spare_feeder_capacity(
                    _finite_number(spare['feeder_rating_a'], 'spare_capacity.feeder_rating_a'),
                    _finite_number(spare['existing_demand_a'], 'spare_capacity.existing_demand_a'),
                    _finite_number(spare['new_continuous_a'], 'spare_capacity.new_continuous_a'),
                    _finite_number(spare['new_noncontinuous_a'], 'spare_capacity.new_noncontinuous_a'),
                )
            )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        return True, [f'capacity_claims.json rejected: {exc}']
    return True, [item.message for item in results if not item.passed]


def _output_is_substantive(text: str) -> bool:
    lowered = text.lower()
    has_topic = 'feeder' in lowered and 'capacity' in lowered
    has_number = any(ch.isdigit() for ch in text)
    has_unit = ('amp' in lowered) or ('kva' in lowered) or ('volt' in lowered)
    has_nonfinite = bool(_TEXT_NONFINITE_ASSIGN_RE.search(text))
    return bool(has_topic and has_number and has_unit and not has_nonfinite)


def verify_deliverables(root_dir: str | Path, final_message: str = '') -> dict:
    '''Verify deliverable directories, ZIP archives, capacity narrative, and final message.'''
    root = Path(root_dir)
    checks: list[dict] = []
    blocking: list[str] = []

    for spec in TASK_SPEC['deliverables']:
        rel = spec.strip('/')
        path = root / rel
        ok = _dir_nonempty(path)
        message = (
            f'{rel} exists and is non-empty'
            if ok
            else f'missing or empty deliverable directory: {rel}'
        )
        checks.append({
            'name': f'deliverable:{rel}',
            'passed': ok,
            'severity': 'info' if ok else 'fatal',
            'message': message,
            'measured': 1.0 if ok else 0.0,
            'expected': 1.0,
        })
        if not ok:
            blocking.append(message)

    archive_errors: list[str] = []
    archive_count = 0
    if root.exists():
        for file_path in root.rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() == '.zip':
                archive_count += 1
                ok_zip, err = _examine_zip(file_path)
                if not ok_zip:
                    archive_errors.append(err)
    archives_ok = len(archive_errors) == 0
    checks.append({
        'name': 'archives',
        'passed': archives_ok,
        'severity': 'info' if archives_ok else 'fatal',
        'message': 'archives valid' if archives_ok else '; '.join(archive_errors),
        'measured': float(archive_count if archives_ok else 0),
        'expected': float(archive_count),
    })
    blocking.extend(archive_errors)

    output_dir = root / 'app' / 'output'
    json_nonfinite_errors = _output_json_nonfinite_errors(output_dir)
    if json_nonfinite_errors:
        msg = '; '.join(json_nonfinite_errors[:5])
        checks.append({
            'name': 'output_json_finite',
            'passed': False,
            'severity': 'fatal',
            'message': msg,
            'measured': 0.0,
            'expected': 1.0,
        })
        blocking.append(msg)

    content_ok = _output_is_substantive(_output_text(output_dir))
    content_message = (
        'output states feeder capacity with a numeric ampere, kVA, or volt value'
        if content_ok
        else 'app/output lacks a feeder capacity narrative with units and a number (or contains non-finite values)'
    )
    checks.append({
        'name': 'capacity_response_content',
        'passed': content_ok,
        'severity': 'info' if content_ok else 'fatal',
        'message': content_message,
        'measured': 1.0 if content_ok else 0.0,
        'expected': 1.0,
    })
    if not content_ok:
        blocking.append(content_message)

    claims_present, claim_errors = _claims_check_results(output_dir)
    if claims_present:
        if not claim_errors:
            checks.append({
                'name': 'code_basis_claims',
                'passed': True,
                'severity': 'info',
                'message': 'capacity_claims.json passes sqrt(3) line-current and three-phase voltage-drop checks',
                'measured': 1.0,
                'expected': 1.0,
            })
        else:
            for claim_error in claim_errors:
                checks.append({
                    'name': 'code_basis_claims',
                    'passed': False,
                    'severity': 'fatal',
                    'message': claim_error,
                    'measured': 0.0,
                    'expected': 1.0,
                })
                blocking.append(claim_error)

    fm = final_message or ''
    fm_lower = fm.lower()
    fm_has_placeholder = any(flag in fm_lower for flag in ('todo', 'placeholder', 'not calculated'))
    fm_has_nonfinite = bool(_TEXT_NONFINITE_ASSIGN_RE.search(fm))
    fm_ok = (
        bool(fm.strip())
        and any(ch.isdigit() for ch in fm)
        and bool(_FINAL_MSG_UNIT_RE.search(fm))
        and not fm_has_placeholder
        and not fm_has_nonfinite
    )
    fm_message = (
        'final_message includes a numeric capacity conclusion with electrical units'
        if fm_ok
        else 'final_message is empty, lacks a numeric capacity with electrical units, or is incomplete'
    )
    checks.append({
        'name': 'final_message',
        'passed': fm_ok,
        'severity': 'info' if fm_ok else 'fatal',
        'message': fm_message,
        'measured': 1.0 if fm_ok else 0.0,
        'expected': 1.0,
    })
    if not fm_ok:
        blocking.append(fm_message)

    passed_n = sum(1 for item in checks if item['passed'])
    total = len(checks)
    score = round(100.0 * passed_n / total, 2) if total else 0.0
    return {
        'passed': len(blocking) == 0,
        'score_estimate': score,
        'checks': checks,
        'blocking_errors': blocking,
    }
