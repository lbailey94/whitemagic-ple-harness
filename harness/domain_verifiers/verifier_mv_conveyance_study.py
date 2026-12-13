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

import json
import math
import re
import zipfile
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from harness.xlsx_utils import extract_xlsx_sheets, is_nonfinite_cell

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
_COST_SANITY_BOUND = 1.0e9
_NONFINITE_TOKENS = frozenset({'inf', '+inf', '-inf', 'infinity', '+infinity', '-infinity', 'nan'})
_TEXT_NONFINITE_RE = re.compile(
    r'(?i)(?:[:=,|]\s*|^\s*)[+-]?(?:inf(?:inity)?|nan)(?=\s*(?:[,;|}\]\r\n]|$))',
    re.MULTILINE,
)
_KEY_VALUE_RE = re.compile(
    r"""(?i)(?<![a-z0-9_])["']?(?P<k>[a-z][a-z0-9_]{1,40})["']?\s*[:=,]\s*(?P<v>[-+]?(?:inf(?:inity)?|nan|\d+(?:\.\d*)?(?:[eE][-+]?\d+)?))(?![a-z0-9_.])"""
)
_VOLTS_13800_RE = re.compile(r'(?i)\b13,?800(?:\.0+)?\s*v(?:olts?)?\b')
_TABLE_310_16_RE = re.compile(r'(?i)\b(?:310\.16|thhn)\b')
_MV_BASIS_EXEMPT_RE = re.compile(
    r'(?i)(?:not\s+(?:table\s+)?310\.16|do\s+not\s+use\s+(?:table\s+)?310\.16|article\s+311|311\.60|mv-90|mv-105|icea)'
)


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
    if not math.isfinite(load_kva) or not math.isfinite(v_ll_v):
        raise ValueError('load_kva and v_ll_v must be finite')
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
    if not all(math.isfinite(x) for x in (load_kva, v_ll_v, stated_current_a, tol_fraction)):
        return _fail(name, 'demand-current inputs must be finite', None, 13800.0)
    if load_kva < 0 or stated_current_a < 0 or tol_fraction < 0:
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
    if abs(v_ll_v - 13800.0) > 0.02 * 13800.0:
        return _fail(
            name,
            'v_ll_v must be within 2% of 13800 V for this 13.8 kV site',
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
    if not math.isfinite(v_value) or not math.isfinite(nominal_kv) or nominal_kv <= 0:
        return _fail(name, 'voltage and nominal_kv must be finite and positive', None, None)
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
    if not all(math.isfinite(x) for x in (current_a, v_ll_v, r_ohm_per_kft, x_ohm_per_kft, pf, length_kft)):
        raise ValueError('voltage-drop inputs must be finite')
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
    if not all(math.isfinite(x) for x in (current_a, v_ll_v, r_ohm_per_kft, x_ohm_per_kft, pf, length_kft, limit_percent)):
        return _fail(name, 'voltage-drop inputs must be finite', None, None)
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
    if not all(
        math.isfinite(x)
        for x in (continuous_load_a, table_ampacity_a, temp_correction, grouping_factor, continuous_factor)
    ):
        return _fail(name, 'ampacity inputs must be finite', None, None)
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
    if not math.isfinite(system_kv_ll) or system_kv_ll <= 0:
        raise ValueError('system_kv_ll must be finite and > 0')
    for cls in _STANDARD_CABLE_CLASS_KV:
        if cls + 1e-9 >= system_kv_ll:
            return cls
    raise ValueError('system voltage exceeds the 69 kV class table in this module')


def check_cable_voltage_class(system_kv_ll: float, cable_class_kv: float) -> CheckResult:
    """Require a standard insulation class at or above the system line-to-line kilovolts."""
    name = 'cable_voltage_class'
    if not math.isfinite(system_kv_ll) or not math.isfinite(cable_class_kv):
        return _fail(name, 'cable class and system kV must be finite', None, 15.0)
    if system_kv_ll <= 0 or cable_class_kv <= 0:
        raise ValueError('voltages must be > 0')
    required = minimum_cable_class_kv(system_kv_ll)
    if not any(abs(cable_class_kv - cls) <= 1e-6 for cls in _STANDARD_CABLE_CLASS_KV):
        return _fail(
            name,
            'cable class must be a standard 5/8/15/25/35/46/69 kV class',
            cable_class_kv,
            required,
        )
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


class _NonFiniteJsonError(ValueError):
    pass


def _reject_nonfinite_json_constant(token: str) -> None:
    raise _NonFiniteJsonError(f'non-finite JSON constant {token!r} is not allowed')


def _inspect_json_payload(
    obj: Any,
    label: str,
    fields: dict[str, float],
    nonfinite_keys: set[str],
    issues: list[str],
) -> None:
    """Collect numeric study fields from JSON and flag non-finite or out-of-bounds values."""
    if isinstance(obj, dict):
        for raw_key, val in obj.items():
            key = str(raw_key).strip().lower()
            if isinstance(val, bool):
                continue
            if isinstance(val, (int, float)):
                fval = float(val)
                if not math.isfinite(fval):
                    nonfinite_keys.add(key)
                    issues.append(f'{label}: {key} is non-finite')
                else:
                    fields[key] = fval
                    if 'cost' in key and (fval < 0.0 or fval >= _COST_SANITY_BOUND):
                        issues.append(f'{label}: {key}={fval} out of cost bounds')
            elif isinstance(val, str):
                stripped = val.strip().lower()
                if stripped in _NONFINITE_TOKENS:
                    nonfinite_keys.add(key)
                    issues.append(f'{label}: {key} has non-finite token {val!r}')
            elif isinstance(val, (dict, list)):
                _inspect_json_payload(val, f'{label}.{key}', fields, nonfinite_keys, issues)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, float) and not math.isfinite(item):
                issues.append(f'{label}[{idx}] is non-finite')
            elif isinstance(item, str) and item.strip().lower() in _NONFINITE_TOKENS:
                issues.append(f'{label}[{idx}] has non-finite token {item!r}')
            elif isinstance(item, (dict, list)):
                _inspect_json_payload(item, f'{label}[{idx}]', fields, nonfinite_keys, issues)


def _inspect_xlsx_member(
    raw_bytes: bytes,
    label: str,
    fields: dict[str, float],
    nonfinite_keys: set[str],
    issues: list[str],
) -> str:
    """Extract text and validate numeric/cost bounds in an .xlsx archive member."""
    try:
        sheets, extract_issues = extract_xlsx_sheets(raw_bytes, label=label)
    except Exception as exc:
        issues.append(f'{label}: unreadable xlsx ({exc})')
        return ''
    issues.extend(extract_issues[:5])
    lines: list[str] = []
    for sname, rows in sheets.items():
        if not rows:
            continue
        headers = [str(h or '').strip().lower() for h in rows[0]]
        cost_cols = [i for i, h in enumerate(headers) if 'cost' in h]
        for r_idx, row in enumerate(rows, start=1):
            row_text = ','.join('' if cell is None else str(cell) for cell in row)
            if row_text.strip(','):
                lines.append(row_text)
            for c_idx, cell in enumerate(row):
                if is_nonfinite_cell(cell):
                    issues.append(f'{label}:{sname} R{r_idx}C{c_idx + 1} has non-finite value {cell!r}')
                    if c_idx < len(headers) and headers[c_idx]:
                        nonfinite_keys.add(headers[c_idx])
            if r_idx >= 2:
                for col in cost_cols:
                    if col >= len(row):
                        continue
                    cell = row[col]
                    if isinstance(cell, (int, float)) and not isinstance(cell, bool) and math.isfinite(float(cell)):
                        fval = float(cell)
                        if fval < 0.0 or fval >= _COST_SANITY_BOUND:
                            issues.append(f'{label}:{sname} R{r_idx} {headers[col]}={fval} out of cost bounds')
                if len(row) >= 2 and isinstance(row[0], str) and isinstance(row[1], (int, float)) and not isinstance(row[1], bool):
                    k = row[0].strip().lower()
                    fv = float(row[1])
                    if math.isfinite(fv):
                        fields[k] = fv
                    else:
                        nonfinite_keys.add(k)
    return '\n'.join(lines)


def _labeled_numbers(blob: str) -> tuple[dict[str, float], set[str]]:
    """Extract key/value numeric pairs from text/CSV and track non-finite keys."""
    found: dict[str, float] = {}
    nonfinite: set[str] = set()
    for match in _KEY_VALUE_RE.finditer(blob):
        key = match.group('k').lower()
        try:
            val = float(match.group('v'))
        except ValueError:
            continue
        if not math.isfinite(val):
            nonfinite.add(key)
        else:
            found[key] = val
    return found, nonfinite


def _finite_field(fields: dict[str, float], nonfinite: set[str], key: str) -> float | None:
    if key in nonfinite:
        return None
    val = fields.get(key)
    if val is None or not math.isfinite(val):
        return None
    return val


def verify_deliverables(root_dir: str | Path, final_message: str = '') -> dict:
    """Confirm submission.zip exists, opens, and contains a valid 13.8 kV conveyance study.

    final_message is never sufficient evidence. The archive must hold a study member
    (.csv, .json, .md, .txt, .py, or .xlsx) with finite values that names 13.8 kV / 13800 V
    and conveyance results; when engineering fields are present they are verified against
    three-phase demand, voltage drop, ampacity, and insulation-class rules.
    """
    checks: list[dict] = []
    blocking: list[str] = []

    def record(res: CheckResult) -> None:
        checks.append(res.to_dict())
        if not res.passed:
            blocking.append(res.message)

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

    fields: dict[str, float] = {}
    nonfinite_keys: set[str] = set()
    member_issues: list[str] = []
    blob = ''
    try:
        with zipfile.ZipFile(zp) as archive:
            names = [n for n in archive.namelist() if not n.endswith('/')]
            if not names:
                blocking.append('submission.zip has no members')
                checks.append(_fail('deliverable_members', 'archive has no files', 0.0, 1.0).to_dict())
                return {'passed': False, 'score_estimate': 0.0, 'checks': checks, 'blocking_errors': blocking}
            bad_member = archive.testzip()
            if bad_member is not None:
                blocking.append(f'submission.zip member {bad_member} failed CRC check')
                checks.append(_fail('deliverable_zip', f'corrupt zip member {bad_member}', 0.0, 1.0).to_dict())
                return {'passed': False, 'score_estimate': 0.0, 'checks': checks, 'blocking_errors': blocking}
            for info in archive.infolist():
                if info.is_dir():
                    continue
                suffix = Path(info.filename).suffix.lower()
                if suffix == '.xlsx':
                    xlsx_text = _inspect_xlsx_member(
                        archive.read(info), info.filename, fields, nonfinite_keys, member_issues
                    )
                    if xlsx_text:
                        blob += xlsx_text + '\n'
                    continue
                if suffix not in _TEXT_SUFFIXES:
                    continue
                raw = archive.read(info)
                if b'\x00' in raw:
                    member_issues.append(f'{info.filename}: contains binary null bytes')
                    continue
                text = raw.decode('utf-8', errors='replace')
                blob += text + '\n'
                if suffix == '.json':
                    try:
                        payload = json.loads(text, parse_constant=_reject_nonfinite_json_constant)
                        _inspect_json_payload(payload, info.filename, fields, nonfinite_keys, member_issues)
                    except (json.JSONDecodeError, _NonFiniteJsonError) as exc:
                        member_issues.append(f'{info.filename}: {exc}')
    except (zipfile.BadZipFile, OSError, zlib.error, RuntimeError):
        blocking.append('submission.zip is not a valid zip archive')
        checks.append(_fail('deliverable_zip', 'corrupt zip', 0.0, 1.0).to_dict())
        return {'passed': False, 'score_estimate': 0.0, 'checks': checks, 'blocking_errors': blocking}

    checks.append(_ok('deliverable_zip', 'archive opens and contains files', float(len(names)), 1.0).to_dict())

    if member_issues:
        record(_fail('deliverable_member_integrity', '; '.join(member_issues[:5]), 0.0, 1.0))

    text_fields, text_nonfinite = _labeled_numbers(blob)
    nonfinite_keys.update(text_nonfinite)
    for k, v in text_fields.items():
        if k not in nonfinite_keys and k not in fields:
            fields[k] = v

    if _TEXT_NONFINITE_RE.search(blob) or nonfinite_keys:
        record(_fail('deliverable_finite_values', 'submission contains non-finite (inf/nan) values', 0.0, 1.0))

    lowered = blob.lower()
    has_voltage = ('13.8' in blob) or (_VOLTS_13800_RE.search(blob) is not None)
    has_study = ('voltage drop' in lowered) or ('voltage_drop' in lowered) or ('ampacity' in lowered)
    if not blob.strip():
        record(_fail('deliverable_study_text', 'no study text member in submission.zip', 0.0, 1.0))
        passed_n = sum(1 for c in checks if c['passed'])
        return {
            'passed': not blocking,
            'score_estimate': passed_n / len(checks) if checks else 0.0,
            'checks': checks,
            'blocking_errors': blocking,
        }
    if not has_voltage or not has_study:
        record(
            _fail(
                'deliverable_study_content',
                'study text is missing 13.8 kV / 13800 V or conveyance results (ampacity or voltage drop)',
                0.0,
                1.0,
            )
        )
    else:
        checks.append(
            _ok('deliverable_study_content', 'study text names 13.8 kV and conveyance results', 1.0, 1.0).to_dict()
        )

    if _TABLE_310_16_RE.search(blob) and not _MV_BASIS_EXEMPT_RE.search(blob):
        record(_fail('mv_ampacity_basis', 'do not apply 600 V Table 310.16 / THHN ampacity to shielded 15 kV cable', 0.0, 1.0))

    for cost_key in ('installed_cost', 'total_cost'):
        if cost_key in fields or cost_key in nonfinite_keys:
            cost = _finite_field(fields, nonfinite_keys, cost_key)
            if cost is None or cost <= 0.0 or cost >= _COST_SANITY_BOUND:
                record(_fail('installed_cost_finite', f'{cost_key} must be a finite positive cost below 1e9', cost, 1.0))
            else:
                checks.append(_ok('installed_cost_finite', 'installed cost is finite and positive', cost, cost).to_dict())

    v_ll: float | None = None
    system_kv_val: float | None = None
    if 'v_ll_v' in fields or 'v_ll_v' in nonfinite_keys:
        v_raw = _finite_field(fields, nonfinite_keys, 'v_ll_v')
        if v_raw is None:
            record(_fail('system_voltage_basis', 'v_ll_v must be finite', None, 13800.0))
        else:
            v_ll = v_raw
            system_kv_val = v_raw / 1000.0
            record(check_system_voltage_basis(v_raw, 'V'))
    elif any(k in fields or k in nonfinite_keys for k in ('system_kv', 'system_kv_ll')):
        kv_key = 'system_kv' if ('system_kv' in fields or 'system_kv' in nonfinite_keys) else 'system_kv_ll'
        kv_raw = _finite_field(fields, nonfinite_keys, kv_key)
        if kv_raw is None:
            record(_fail('system_voltage_basis', f'{kv_key} must be finite', None, 13.8))
        else:
            system_kv_val = kv_raw
            v_ll = kv_raw * 1000.0
            record(check_system_voltage_basis(kv_raw, 'kV'))

    if any(k in fields or k in nonfinite_keys for k in ('load_kva', 'current_a')):
        load_kva = _finite_field(fields, nonfinite_keys, 'load_kva')
        current_a = _finite_field(fields, nonfinite_keys, 'current_a')
        if load_kva is None or current_a is None or v_ll is None:
            record(
                _fail(
                    'three_phase_demand_current',
                    'study must label finite load_kva, current_a, and line-to-line voltage on a 13.8 kV basis',
                    current_a,
                    None,
                )
            )
        else:
            try:
                record(check_three_phase_demand_current(load_kva, v_ll, current_a))
            except ValueError as exc:
                record(_fail('three_phase_demand_current', str(exc), current_a, None))

    if 'cable_class_kv' in fields or 'cable_class_kv' in nonfinite_keys:
        class_kv = _finite_field(fields, nonfinite_keys, 'cable_class_kv')
        if class_kv is None:
            record(_fail('cable_voltage_class', 'cable_class_kv must be finite', None, 15.0))
        else:
            try:
                record(check_cable_voltage_class(system_kv_val if system_kv_val and system_kv_val > 0 else 13.8, class_kv))
            except ValueError as exc:
                record(_fail('cable_voltage_class', str(exc), class_kv, 15.0))

    amp_keys = ('continuous_load_a', 'table_ampacity_a', 'temp_correction', 'grouping_factor')
    if any(k in fields or k in nonfinite_keys for k in amp_keys):
        amp_vals = [_finite_field(fields, nonfinite_keys, k) for k in amp_keys]
        cont_factor = _finite_field(fields, nonfinite_keys, 'continuous_factor') if ('continuous_factor' in fields or 'continuous_factor' in nonfinite_keys) else 1.25
        if any(v is None for v in amp_vals) or cont_factor is None:
            record(_fail('feeder_ampacity', 'ampacity inputs must all be finite when supplied', None, None))
        else:
            try:
                record(check_feeder_ampacity(*amp_vals, continuous_factor=cont_factor))  # type: ignore[arg-type]
            except ValueError as exc:
                record(_fail('feeder_ampacity', str(exc), None, None))
    elif 'ampacity_a' in fields or 'ampacity_a' in nonfinite_keys:
        amp_a = _finite_field(fields, nonfinite_keys, 'ampacity_a')
        if amp_a is None or amp_a <= 0.0:
            record(_fail('feeder_ampacity', 'ampacity_a must be finite and positive', amp_a, None))

    vd_formula_keys = ('r_ohm_per_kft', 'x_ohm_per_kft', 'pf', 'length_kft')
    if any(k in fields or k in nonfinite_keys for k in vd_formula_keys):
        vd_vals = [_finite_field(fields, nonfinite_keys, k) for k in vd_formula_keys]
        stated_pct = _finite_field(fields, nonfinite_keys, 'voltage_drop_percent')
        current_a = _finite_field(fields, nonfinite_keys, 'current_a')
        if current_a is None or v_ll is None or stated_pct is None or any(v is None for v in vd_vals):
            record(_fail('feeder_voltage_drop_percent', 'voltage-drop inputs must all be finite when supplied', stated_pct, 3.0))
        else:
            r_ohm, x_ohm, pf, length_kft = vd_vals  # type: ignore[misc]
            try:
                computed = feeder_voltage_drop_percent(current_a, v_ll, r_ohm, x_ohm, pf, length_kft)
            except ValueError as exc:
                record(_fail('feeder_voltage_drop_percent', str(exc), stated_pct, 3.0))
            else:
                without_sqrt3 = computed / math.sqrt(3.0)
                if (
                    abs(stated_pct - without_sqrt3) <= 0.02 * max(abs(without_sqrt3), 1e-9)
                    and abs(stated_pct - computed) > 0.02 * max(abs(computed), 1e-9)
                ):
                    record(
                        _fail(
                            'feeder_voltage_drop_percent',
                            'sqrt(3) omitted from three-phase voltage drop',
                            stated_pct,
                            computed,
                        )
                    )
                elif abs(stated_pct - computed) > 0.02 * max(abs(computed), 1e-9):
                    record(
                        _fail(
                            'feeder_voltage_drop_percent',
                            'stated voltage drop disagrees with the three-phase formula',
                            stated_pct,
                            computed,
                        )
                    )
                else:
                    record(check_feeder_voltage_drop_percent(current_a, v_ll, r_ohm, x_ohm, pf, length_kft))
    elif 'voltage_drop_percent' in fields or 'voltage_drop_percent' in nonfinite_keys:
        stated_pct = _finite_field(fields, nonfinite_keys, 'voltage_drop_percent')
        if stated_pct is None or stated_pct < 0.0 or stated_pct > 3.0 + 1e-9:
            record(_fail('feeder_voltage_drop_percent', 'voltage_drop_percent must be finite and within [0, 3.0]%', stated_pct, 3.0))

    passed_n = sum(1 for c in checks if c['passed'])
    score = passed_n / len(checks) if checks else 0.0
    return {
        'passed': not blocking,
        'score_estimate': score,
        'checks': checks,
        'blocking_errors': blocking,
    }
