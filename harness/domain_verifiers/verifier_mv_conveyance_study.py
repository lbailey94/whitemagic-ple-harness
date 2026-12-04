# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic checks for a 13.8 kV site-distribution conveyance study.

Units are explicit on every public function. Electrical equations follow
three-phase line-to-line practice used with NFPA 70 and IEEE Std 141:

    I_A = S_kVA * 1000 / (sqrt(3) * V_LL_V)
    VD_V = sqrt(3) * I_A * (R_ohm_per_kft*pf + X_ohm_per_kft*sin(phi)) * L_kft
    VD_percent = 100 * VD_V / V_LL_V
    I_required_A = I_continuous_A * 1.25
    I_derated_A = I_table_A * f_temp * f_group

Standard cable classes used for the class check are 5, 8, 15, 25, 35, 46, and 69 kV.
A 13.8 kV system requires a class of at least 15 kV.
"""

from __future__ import annotations

import math
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

TASK_SPEC = {
    'id': 'mv-conveyance-study',
    'title': 'Conveyance study for a 13.8 kV site distribution',
    'domain': 'Electrical engineering',
    'grading': 'checks',
    'deliverables': [
        '/filesystem/final_batch4__electrical_task12_conveyance_study__blind/output/submission.zip'
    ],
    'governing_standards': [
        'NFPA 70 (NEC) 2023 Articles 215, 310, and 311',
        'IEEE Std 141 (Red Book) electric power distribution',
        'IEEE Std 242 (Buff Book) protection and coordination',
        'IEEE Std 525 guide for cable installation in substations and industrial facilities',
        'ICEA S-93-639 / AEIC CS8 shielded power cable 5–46 kV',
        'IEEE Std C2 (NESC) overhead supply-line clearances',
        'IEEE Std 80 substation grounding',
    ],
    'fatal_traps': [
        'Using single-phase I = S/V instead of three-phase I = S/(sqrt(3)*V_LL) for 13.8 kV site load',
        'Entering 13.8 as volts or 13800 as kilovolts so the voltage-drop denominator is off by 1000',
        'Applying 600 V NEC Table 310.16 ampacity to shielded 15 kV cable',
        'Specifying 5 kV or 8 kV insulation class on a 13.8 kV system',
        'Omitting the 125% continuous-load multiplier on feeder ampacity',
        'Passing ambient temperature in °C or a percent (80) as a per-unit derating factor',
        'Treating a volt drop as a percent drop, or dropping the sqrt(3) term in the three-phase voltage-drop equation',
        'Accepting a narrative final_message in place of a non-empty submission.zip that states 13.8 kV and the conveyance results',
    ],
}

_STANDARD_CABLE_CLASS_KV = (5.0, 8.0, 15.0, 25.0, 35.0, 46.0, 69.0)
_TEXT_SUFFIXES = {'.csv', '.json', '.md', '.txt', '.py'}


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: float | None
    expected: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def _fail(name: str, message: str, measured: float | None = None, expected: float | None = None) -> CheckResult:
    return CheckResult(name, False, 'critical', message, measured, expected)


def _ok(name: str, message: str, measured: float | None, expected: float | None) -> CheckResult:
    return CheckResult(name, True, 'info', message, measured, expected)


def three_phase_current_a(load_kva: float, v_ll_v: float) -> float:
    """Line current in amperes. load_kva is three-phase apparent power; v_ll_v is line-to-line volts."""
    if load_kva < 0 or v_ll_v <= 0:
        raise ValueError('load_kva must be >= 0 and v_ll_v must be > 0')
    return (load_kva * 1000.0) / (math.sqrt(3.0) * v_ll_v)


def check_three_phase_demand_current(
    load_kva: float,
    v_ll_v: float,
    stated_current_a: float,
    tol_fraction: float = 0.02,
) -> CheckResult:
    """Compare a stated feeder current with I = S/(sqrt(3)*V_LL).

    v_ll_v is line-to-line volts (13800 for this site, not 13.8).
    """
    name = 'three_phase_demand_current'
    if load_kva < 0 or stated_current_a < 0:
        raise ValueError('load and current must be non-negative')
    if v_ll_v <= 0:
        raise ValueError('v_ll_v must be > 0')
    if v_ll_v < 1000.0:
        return _fail(
            name,
            'v_ll_v is below 1000 V; a 13.8 kV system must be entered as about 13800 V, not 13.8 V',
            measured=v_ll_v,
            expected=13800.0,
        )
    expected = three_phase_current_a(load_kva, v_ll_v)
    if expected == 0.0:
        passed = stated_current_a == 0.0
        return CheckResult(
            name,
            passed,
            'info' if passed else 'critical',
            'zero load requires zero stated current',
            stated_current_a,
            expected,
        )
    if abs(stated_current_a - expected) / expected <= tol_fraction:
        return _ok(name, 'stated current matches three-phase demand within tolerance', stated_current_a, expected)
    single_phase = (load_kva * 1000.0) / v_ll_v
    hint = ''
    if abs(stated_current_a - single_phase) / expected <= 0.05:
        hint = ' stated value matches S/V (single-phase), not S/(sqrt(3)*V_LL)'
    return _fail(name, 'stated current disagrees with three-phase demand.' + hint, stated_current_a, expected)


def check_system_voltage_basis(v_value: float, unit: str, nominal_kv: float = 13.8) -> CheckResult:
    """Normalize a stated site voltage and reject kV/V mix-ups.

    nominal_kv is the design line-to-line voltage in kilovolts.
    """
    name = 'system_voltage_basis'
    unit_l = unit.strip().lower()
    if unit_l not in {'v', 'kv'}:
        return _fail(name, 'unit must be V or kV', measured=v_value, expected=nominal_kv * 1000.0)
    if unit_l == 'v' and v_value < 1000.0:
        return _fail(
            name,
            'value looks like kilovolts but unit is V',
            measured=v_value,
            expected=nominal_kv * 1000.0,
        )
    if unit_l == 'kv' and v_value > 100.0:
        return _fail(
            name,
            'value looks like volts but unit is kV',
            measured=v_value * 1000.0,
            expected=nominal_kv * 1000.0,
        )
    volts = v_value if unit_l == 'v' else v_value * 1000.0
    expected = nominal_kv * 1000.0
    if abs(volts - expected) <= 0.02 * expected:
        return _ok(name, 'site voltage matches the 13.8 kV nominal basis', volts, expected)
    return _fail(name, 'normalized voltage is outside 2% of nominal', volts, expected)


def feeder_voltage_drop_percent(
    current_a: float,
    v_ll_v: float,
    r_ohm_per_kft: float,
    x_ohm_per_kft: float,
    pf: float,
    length_kft: float,
) -> float:
    """Three-phase voltage drop in percent of line-to-line volts.

    R and X are ohms per 1000 feet. length_kft is feeder length in thousands of feet.
    pf is the load power factor from 0 to 1, lagging. sin(phi) = sqrt(1-pf^2).
    """
    if current_a < 0 or v_ll_v <= 0 or length_kft < 0:
        raise ValueError('current, voltage, and length must be non-negative and voltage > 0')
    if r_ohm_per_kft < 0 or x_ohm_per_kft < 0:
        raise ValueError('R and X must be >= 0')
    if not 0.0 <= pf <= 1.0:
        raise ValueError('pf must be between 0 and 1')
    sin_phi = math.sqrt(max(0.0, 1.0 - pf * pf))
    z_eff = r_ohm_per_kft * pf + x_ohm_per_kft * sin_phi
    vd_v = math.sqrt(3.0) * current_a * z_eff * length_kft
    return 100.0 * vd_v / v_ll_v


def check_feeder_voltage_drop_percent(
    current_a: float,
    v_ll_v: float,
    r_ohm_per_kft: float,
    x_ohm_per_kft: float,
    pf: float,
    length_kft: float,
    limit_percent: float = 3.0,
) -> CheckResult:
    """Hold feeder voltage drop to limit_percent (NEC informational practice: 3% feeder)."""
    name = 'feeder_voltage_drop_percent'
    if v_ll_v < 1000.0:
        return _fail(
            name,
            'v_ll_v must be line-to-line volts; 13.8 kV was likely passed without converting to 13800 V',
            measured=v_ll_v,
            expected=13800.0,
        )
    if limit_percent <= 0:
        raise ValueError('limit_percent must be > 0')
    measured = feeder_voltage_drop_percent(
        current_a, v_ll_v, r_ohm_per_kft, x_ohm_per_kft, pf, length_kft
    )
    if measured <= limit_percent + 1e-9:
        return _ok(name, 'feeder voltage drop is within the percent limit', measured, limit_percent)
    return _fail(name, 'feeder voltage drop exceeds the percent limit', measured, limit_percent)


def check_feeder_ampacity(
    continuous_load_a: float,
    table_ampacity_a: float,
    temp_correction: float,
    grouping_factor: float,
    continuous_factor: float = 1.25,
) -> CheckResult:
    """Compare derated table ampacity with continuous_factor * continuous load.

    temp_correction and grouping_factor are per-unit multipliers, not degrees or percents.
    table_ampacity_a must already be the medium-voltage cable rating, not a 600 V building-wire value
    borrowed without a documented MV basis. continuous_factor defaults to the NEC 125% continuous rule.
    """
    name = 'feeder_ampacity'
    if continuous_load_a < 0 or table_ampacity_a < 0:
        raise ValueError('load and table ampacity must be >= 0')
    if continuous_factor < 1.0:
        return _fail(
            name,
            'continuous factor below 1.0 drops the NEC 125% continuous-load rule',
            measured=continuous_factor,
            expected=1.25,
        )
    if temp_correction <= 0 or grouping_factor <= 0 or temp_correction > 1.5 or grouping_factor > 1.5:
        return _fail(
            name,
            'derating inputs must be per-unit factors in (0, 1.5]; a °C temperature or a percent will not pass',
            measured=temp_correction,
            expected=1.0,
        )
    derated = table_ampacity_a * temp_correction * grouping_factor
    required = continuous_load_a * continuous_factor
    if derated + 1e-9 >= required:
        return _ok(name, 'derated ampacity covers the continuous feeder load', derated, required)
    return _fail(name, 'derated ampacity is below the required continuous feeder capacity', derated, required)


def minimum_cable_class_kv(system_kv_ll: float) -> float:
    """Smallest standard class in kV whose rating is at least the system line-to-line voltage."""
    if system_kv_ll <= 0:
        raise ValueError('system_kv_ll must be > 0')
    for cls in _STANDARD_CABLE_CLASS_KV:
        if cls + 1e-9 >= system_kv_ll:
            return cls
    raise ValueError('system voltage exceeds the 69 kV class table in this module')


def check_cable_voltage_class(system_kv_ll: float, cable_class_kv: float) -> CheckResult:
    """Require a standard insulation class at or above the system line-to-line kilovolts."""
    name = 'cable_voltage_class'
    if system_kv_ll <= 0 or cable_class_kv <= 0:
        raise ValueError('voltages must be > 0')
    required = minimum_cable_class_kv(system_kv_ll)
    if cable_class_kv + 1e-9 >= required:
        return _ok(
            name,
            'cable class covers the system line-to-line voltage',
            cable_class_kv,
            required,
        )
    return _fail(
        name,
        'cable class is below the minimum standard class for this system voltage',
        cable_class_kv,
        required,
    )


def _candidate_zips(root: Path) -> list[Path]:
    spec = TASK_SPEC['deliverables'][0]
    tail = Path('output') / 'submission.zip'
    found: list[Path] = []
    direct = root / tail
    if direct.is_file():
        found.append(direct)
    marker = 'final_batch4__electrical_task12_conveyance_study__blind'
    if marker in spec:
        nested = root / marker / 'output' / 'submission.zip'
        if nested.is_file() and nested not in found:
            found.append(nested)
    return found


def verify_deliverables(root_dir: str | Path, final_message: str = '') -> dict:
    """Confirm submission.zip exists, opens, and contains a 13.8 kV conveyance study.

    final_message is never sufficient evidence. The archive must hold a text member
    (.csv, .json, .md, .txt, or .py) that mentions 13.8 and conveyance content
    (ampacity or voltage drop).
    """
    checks: list[dict] = []
    blocking: list[str] = []
    root = Path(root_dir)
    if final_message.strip() and 'submission.zip' not in final_message:
        checks.append(
            _ok(
                'final_message_not_a_deliverable',
                'narrative text is ignored as proof of packaging',
                None,
                None,
            ).to_dict()
        )
    zips = _candidate_zips(root)
    if not zips:
        blocking.append('missing output/submission.zip')
        checks.append(_fail('deliverable_exists', 'submission.zip was not found', 0.0, 1.0).to_dict())
        return {'passed': False, 'score_estimate': 0.0, 'checks': checks, 'blocking_errors': blocking}
    zp = zips[0]
    if zp.stat().st_size == 0:
        blocking.append('submission.zip is empty')
        checks.append(_fail('deliverable_nonempty', 'archive file is zero bytes', 0.0, 1.0).to_dict())
        return {'passed': False, 'score_estimate': 0.0, 'checks': checks, 'blocking_errors': blocking}
    try:
        with zipfile.ZipFile(zp) as archive:
            names = [n for n in archive.namelist() if not n.endswith('/')]
            if not names:
                blocking.append('submission.zip has no members')
                checks.append(_fail('deliverable_members', 'archive has no files', 0.0, 1.0).to_dict())
                return {'passed': False, 'score_estimate': 0.0, 'checks': checks, 'blocking_errors': blocking}
            blob = ''
            for info in archive.infolist():
                if info.is_dir():
                    continue
                if Path(info.filename).suffix.lower() not in _TEXT_SUFFIXES:
                    continue
                raw = archive.read(info)
                blob += raw.decode('utf-8', errors='replace') + '\n'
    except zipfile.BadZipFile:
        blocking.append('submission.zip is not a valid zip archive')
        checks.append(_fail('deliverable_zip', 'corrupt zip', 0.0, 1.0).to_dict())
        return {'passed': False, 'score_estimate': 0.0, 'checks': checks, 'blocking_errors': blocking}
    checks.append(_ok('deliverable_zip', 'archive opens and contains files', float(len(names)), 1.0).to_dict())
    lowered = blob.lower()
    has_voltage = '13.8' in blob
    has_study = ('voltage drop' in lowered) or ('voltage_drop' in lowered) or ('ampacity' in lowered)
    if not blob.strip():
        blocking.append('no text study member in submission.zip')
        checks.append(_fail('deliverable_study_text', 'no csv/json/md/txt/py study text', 0.0, 1.0).to_dict())
    elif not has_voltage or not has_study:
        blocking.append('study text is missing 13.8 kV or conveyance results')
        checks.append(
            _fail(
                'deliverable_study_content',
                'text must include 13.8 and ampacity or voltage drop',
                0.0,
                1.0,
            ).to_dict()
        )
    else:
        checks.append(_ok('deliverable_study_content', 'study text names 13.8 kV and conveyance results', 1.0, 1.0).to_dict())
    passed_n = sum(1 for c in checks if c['passed'])
    score = passed_n / len(checks) if checks else 0.0
    return {
        'passed': not blocking,
        'score_estimate': score,
        'checks': checks,
        'blocking_errors': blocking,
    }
