# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

'''Disposition of a non-converging fire-simulation solve.

SI units throughout:
  heat-release rate Q in kW (numerically equal to kJ/s)
  specific heat cp in kJ/(kg*K)
  temperature in K
  density in kg/m^3
  length in m, time in s, velocity in m/s
  gravity in m/s^2

Characteristic fire diameter used by NIST FDS (McCaffrey plume scaling):
  D* = (Q / (rho_inf * cp * T_inf * sqrt(g))) ** (2/5)
  The group inside the parentheses has units m^(5/2); the 2/5 power returns metres.
  Q in kW with cp in kJ/(kg*K) is identical to Q in W with cp in J/(kg*K).

Mesh gate: NIST FDS guidance treats D*/dx near 4 as coarse and values toward
10 to 16 as better resolved. This module requires D*/dx >= 10 before a
life-safety conclusion and treats D*/dx < 4 as unresolved.
CFL = dt * u_max / dx must be at most 1.
Prescribed-fire closure |Q_realized - Q_specified| / |Q_specified| must be
at most 0.05 over the claimed window (engineering gate used with ASTM E1355).
A domain maximum temperature above 2600 K is above the hydrocarbon-air
adiabatic flame temperature (about 2200 K to 2300 K) by enough margin to
mark a non-physical divergence.
'''

from __future__ import annotations

import json
import math
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

RHO_INF_KG_M3 = 1.204
CP_KJ_KGK = 1.005
T_INF_K = 293.15
G_M_S2 = 9.80665

MESH_LIFE_SAFETY_MIN = 10.0
MESH_COARSE_FLOOR = 4.0
CFL_LIMIT = 1.0
HRR_REL_MAX = 0.05
VELOCITY_RESIDUAL_MAX = 1.0e-2
T_AMBIENT_MIN_K = 200.0
T_AMBIENT_MAX_K = 350.0
T_GAS_CEILING_K = 2600.0
RATIO_ATOL = 1.0e-6
REL_ATOL = 1.0e-9
POWER_BRIDGE_RTOL = 1.0e-6
DSTAR_REPORT_RTOL = 1.0e-3
Q_DOT_KW_MAX = 2.0e5

DISPOSITION_ACCEPT = 'ACCEPT_FOR_DESIGN'
DISPOSITION_LIMITED = 'LIMITED_USE_PRE_DIVERGENCE'
DISPOSITION_DISCARD = 'DISCARD_NOT_FOR_DESIGN'
DISPOSITIONS = (DISPOSITION_ACCEPT, DISPOSITION_LIMITED, DISPOSITION_DISCARD)

REQUIRED_FILES = (
    'filesystem/fds_stdout_tail.txt',
    'app/output/convergence_disposition.json',
    'app/tools/.apps_data/run_manifest.json',
)

JSON_NUMBER_KEYS = (
    'q_dot_kw',
    'dx_m',
    'd_star_over_dx',
    'max_cfl',
    'hrr_rel_error',
    't_diverge_s',
    't_required_s',
    'velocity_residual',
    't_max_k',
)

TASK_SPEC: dict[str, Any] = {
    'id': 'fire-solve-convergence',
    'title': 'Disposition of a non-converging fire-simulation solve',
    'domain': 'Mechanical engineering',
    'grading': 'rubric',
    'deliverables': ['/filesystem/', '/app/output/', '/app/tools/.apps_data/'],
    'governing_standards': [
        'NFPA 92-2021 Standard for Smoke Control Systems',
        'NFPA 101-2021 Life Safety Code, Chapter 5 performance-based option',
        'ASTM E1355-12 Standard Guide for Evaluating the Predictive Capability of Deterministic Fire Models',
        'ISO 16730-1:2015 Fire safety engineering - Procedures and requirements for verification and validation of calculation methods, Part 1',
        'NIST SP 1018 FDS Technical Reference Guide (characteristic fire diameter and mesh resolution)',
        'SFPE Handbook of Fire Protection Engineering, 5th Edition, plume and CFD modeling chapters',
        'ASME V&V 20-2009 Standard for Verification and Validation in Computational Fluid Dynamics and Heat Transfer',
        'IBC 2021 Section 909 Smoke Control Systems',
    ],
    'fatal_traps': [
        'Accepting a diverged fire CFD solve for smoke-control or tenability compliance because contour plots still look plausible.',
        'Evaluating D* with heat-release rate in watts while the implementation expects kilowatts, or the reverse, which scales D* by 1000**(2/5) approximately 15.85.',
        'Passing ambient temperature in degrees Celsius into the D* formula, which requires kelvin.',
        'Retaining a time interval already integrated with CFL greater than 1 because a later time step was reduced.',
        'Reporting temperature, visibility, or FED after the first non-finite residual or after gas temperature exceeds the physical ceiling.',
        'Declaring mesh adequacy at D*/dx below 10 for life-safety plume resolution, or below 4 on the coarse floor.',
        'Closing a required design-fire or smoke-control exposure with a solve that diverged earlier and extrapolating the last finite state.',
        'Shipping an empty or corrupt archive, or labeling the run ACCEPT_FOR_DESIGN while embedded CFL, HRR error, or D*/dx fail their gates.',
    ],
}


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: float | str | None
    expected: float | str | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fail(
    name: str,
    severity: str,
    message: str,
    measured: float | str | None,
    expected: float | str | None,
) -> CheckResult:
    return CheckResult(name, False, severity, message, measured, expected)


def _ok(
    name: str,
    message: str,
    measured: float | str | None,
    expected: float | str | None,
    severity: str = 'info',
) -> CheckResult:
    return CheckResult(name, True, severity, message, measured, expected)


def characteristic_fire_diameter_m(
    q_dot_kw: float,
    rho_inf: float = RHO_INF_KG_M3,
    cp_kj_per_kgk: float = CP_KJ_KGK,
    t_inf_k: float = T_INF_K,
    g: float = G_M_S2,
) -> float:
    '''Return D* in metres.

    D* = (Q / (rho * cp * T * sqrt(g))) ** (2/5)
    with Q in kW, cp in kJ/(kg*K), T in K, g in m/s^2, rho in kg/m^3.
    '''
    if q_dot_kw <= 0.0 or rho_inf <= 0.0 or cp_kj_per_kgk <= 0.0 or t_inf_k <= 0.0 or g <= 0.0:
        raise ValueError('D* inputs must be positive and T must be absolute temperature in kelvin')
    if not all(math.isfinite(v) for v in (q_dot_kw, rho_inf, cp_kj_per_kgk, t_inf_k, g)):
        raise ValueError('D* inputs must be finite')
    denom = rho_inf * cp_kj_per_kgk * t_inf_k * math.sqrt(g)
    return (q_dot_kw / denom) ** (2.0 / 5.0)


def check_mesh_resolution(
    q_dot_kw: float,
    dx_m: float,
    t_inf_k: float = T_INF_K,
    rho_inf: float = RHO_INF_KG_M3,
    cp_kj_per_kgk: float = CP_KJ_KGK,
    g: float = G_M_S2,
) -> CheckResult:
    '''Life-safety mesh gate on D*/dx. Ambient temperature must be kelvin.'''
    name = 'mesh_resolution_dstar_over_dx'
    if not math.isfinite(t_inf_k) or t_inf_k < T_AMBIENT_MIN_K or t_inf_k > T_AMBIENT_MAX_K:
        return _fail(
            name,
            'fatal',
            'Ambient temperature for D* must be absolute kelvin in a habitable band (200 K to 350 K). Degrees Celsius was likely supplied.',
            t_inf_k,
            '200 K <= T_inf <= 350 K',
        )
    if not math.isfinite(q_dot_kw) or q_dot_kw <= 0.0:
        return _fail(name, 'fatal', 'Heat-release rate must be a positive finite value in kW.', q_dot_kw, '> 0 kW')
    if not math.isfinite(dx_m) or dx_m <= 0.0:
        return _fail(name, 'fatal', 'Cell size dx must be a positive finite length in metres.', dx_m, '> 0 m')
    d_star = characteristic_fire_diameter_m(q_dot_kw, rho_inf, cp_kj_per_kgk, t_inf_k, g)
    ratio = d_star / dx_m
    if ratio + RATIO_ATOL < MESH_COARSE_FLOOR:
        return _fail(
            name,
            'fatal',
            'D*/dx is below the coarse-mesh floor of 4. Plume structure is unresolved.',
            ratio,
            '>= 10',
        )
    if ratio + RATIO_ATOL < MESH_LIFE_SAFETY_MIN:
        return _fail(
            name,
            'major',
            'D*/dx is only coarse. Life-safety plume resolution requires D*/dx >= 10.',
            ratio,
            '>= 10',
        )
    return _ok(
        name,
        'D*/dx meets the life-safety mesh floor of 10.',
        ratio,
        '>= 10',
    )


def check_cfl_stability(
    dt_s: float,
    dx_m: float,
    u_max_m_s: float,
    cfl_limit: float = CFL_LIMIT,
) -> CheckResult:
    '''CFL = dt * u_max / dx. A step already taken above the limit is unstable.'''
    name = 'cfl_stability'
    values = (dt_s, dx_m, u_max_m_s, cfl_limit)
    if (not all(math.isfinite(v) for v in values)) or dt_s <= 0.0 or dx_m <= 0.0 or u_max_m_s <= 0.0 or cfl_limit <= 0.0:
        return _fail(name, 'fatal', 'CFL inputs must be finite and positive (dt, dx, u_max, limit).', None, '0 < CFL <= limit')
    cfl = dt_s * u_max_m_s / dx_m
    if cfl <= cfl_limit + RATIO_ATOL:
        return _ok(name, 'CFL is within the stability limit.', cfl, '<= 1')
    return _fail(
        name,
        'fatal',
        'CFL exceeds 1. The integrated step is numerically unstable and cannot be repaired after the fact.',
        cfl,
        '<= 1',
    )


def check_hrr_energy_balance(
    q_specified_kw: float,
    q_realized_kw: float,
    rel_max: float = HRR_REL_MAX,
) -> CheckResult:
    '''Relative closure of a prescribed fire, both powers in kW.'''
    name = 'hrr_energy_balance'
    if (
        (not math.isfinite(q_specified_kw))
        or q_specified_kw == 0.0
        or (not math.isfinite(q_realized_kw))
        or (not math.isfinite(rel_max))
        or rel_max < 0.0
    ):
        return _fail(
            name,
            'fatal',
            'Specified HRR must be finite and non-zero; realized HRR must be finite.',
            q_realized_kw,
            'finite kW and relative error <= 0.05',
        )
    rel = abs(q_realized_kw - q_specified_kw) / abs(q_specified_kw)
    if rel <= rel_max + REL_ATOL:
        return _ok(name, 'HRR relative error is within 0.05.', rel, '<= 0.05')
    return _fail(
        name,
        'fatal',
        'HRR relative error exceeds 0.05. Energy release is not closed.',
        rel,
        '<= 0.05',
    )


def check_gas_temperature_ceiling(t_max_k: float, ceiling_k: float = T_GAS_CEILING_K) -> CheckResult:
    '''Reject non-finite temperatures and values above the 2600 K physical ceiling.'''
    name = 'gas_temperature_ceiling'
    if (not math.isfinite(t_max_k)) or (not math.isfinite(ceiling_k)):
        return _fail(name, 'fatal', 'Gas temperature is non-finite; the solve has diverged.', t_max_k, 'finite and <= 2600 K')
    if t_max_k <= T_AMBIENT_MIN_K:
        return _fail(
            name,
            'fatal',
            'Maximum gas temperature is at or below 200 K. Absolute kelvin was not used, or the field is not a fire solution.',
            t_max_k,
            '200 K < T_max <= 2600 K',
        )
    if t_max_k > ceiling_k:
        return _fail(
            name,
            'fatal',
            'T_max exceeds the 2600 K physical ceiling. Discard the solve.',
            t_max_k,
            '<= 2600 K',
        )
    return _ok(name, 'T_max is within the physical ceiling of 2600 K.', t_max_k, '<= 2600 K')


def check_velocity_residual(velocity_residual: float, limit: float = VELOCITY_RESIDUAL_MAX) -> CheckResult:
    '''Normalized velocity residual must be finite, non-negative, and at most 1e-2.'''
    name = 'velocity_residual'
    if (not math.isfinite(velocity_residual)) or velocity_residual < 0.0 or (not math.isfinite(limit)) or limit < 0.0:
        return _fail(name, 'fatal', 'Velocity residual must be a non-negative finite number.', velocity_residual, '0 <= residual <= 1e-2')
    if velocity_residual <= limit + REL_ATOL:
        return _ok(name, 'Velocity residual is within 1e-2.', velocity_residual, '<= 1e-2')
    return _fail(name, 'fatal', 'Velocity residual exceeds 1e-2. The solve is not converged.', velocity_residual, '<= 1e-2')


def check_exposure_window(t_diverge_s: float, t_required_s: float) -> CheckResult:
    '''First divergent time must be at or after the required design exposure.'''
    name = 'exposure_window'
    if (
        (not math.isfinite(t_diverge_s))
        or (not math.isfinite(t_required_s))
        or t_diverge_s <= 0.0
        or t_required_s <= 0.0
    ):
        return _fail(name, 'fatal', 'Divergence time and required exposure must be finite and positive seconds.', t_diverge_s, 't_diverge >= t_required > 0 s')
    if t_diverge_s + RATIO_ATOL < t_required_s:
        return _fail(
            name,
            'major',
            'Solve diverged before the required exposure. Do not extrapolate the last finite state.',
            t_diverge_s,
            't_diverge >= t_required',
        )
    return _ok(name, 'First divergence is at or after the required exposure.', t_diverge_s, 't_diverge >= t_required')


def check_power_unit_bridge(q_dot_kw: float, q_dot_w: float) -> CheckResult:
    '''q_dot_w must equal q_dot_kw * 1000. Detects an omitted or doubled conversion.'''
    name = 'power_unit_bridge'
    if (not math.isfinite(q_dot_kw)) or (not math.isfinite(q_dot_w)) or q_dot_kw == 0.0:
        return _fail(name, 'fatal', 'Power unit bridge requires finite values and non-zero kilowatts.', q_dot_w, 'W = kW * 1000')
    expected_w = q_dot_kw * 1000.0
    rel = abs(q_dot_w - expected_w) / abs(expected_w)
    if rel <= POWER_BRIDGE_RTOL:
        return _ok(name, 'Watt value matches the kilowatt value times 1000.', q_dot_w, expected_w)
    if abs(q_dot_w - q_dot_kw) / abs(q_dot_kw) <= POWER_BRIDGE_RTOL:
        return _fail(name, 'fatal', 'Watt and kilowatt entries are identical. The factor of 1000 was omitted.', q_dot_w, expected_w)
    double_expected = q_dot_kw * 1000000.0
    if abs(q_dot_w - double_expected) / abs(double_expected) <= POWER_BRIDGE_RTOL:
        return _fail(name, 'fatal', 'A factor of 1e6 was applied. Watts were converted twice.', q_dot_w, expected_w)
    return _fail(name, 'fatal', 'Watt value is not 1000 times the kilowatt value.', q_dot_w, expected_w)


def mandated_disposition(
    q_dot_kw: float,
    dx_m: float,
    dt_s: float,
    u_max_m_s: float,
    q_realized_kw: float,
    t_max_k: float,
    t_diverge_s: float,
    t_required_s: float,
    t_inf_k: float = T_INF_K,
    velocity_residual: float = 0.0,
) -> CheckResult:
    '''Professionally allowed disposition of this fire solve.

    ACCEPT_FOR_DESIGN only when every gate passes for the required exposure.
    LIMITED_USE_PRE_DIVERGENCE when the only failure is divergence before the
    required exposure: the prefix may be kept for diagnostics, not for a
    compliance demonstration.
    DISCARD_NOT_FOR_DESIGN when any physical or numerical gate fails.
    passed is True only for ACCEPT_FOR_DESIGN.
    '''
    name = 'solve_disposition'
    checks = (
        check_mesh_resolution(q_dot_kw, dx_m, t_inf_k=t_inf_k),
        check_cfl_stability(dt_s, dx_m, u_max_m_s),
        check_hrr_energy_balance(q_dot_kw, q_realized_kw),
        check_gas_temperature_ceiling(t_max_k),
        check_velocity_residual(velocity_residual),
        check_exposure_window(t_diverge_s, t_required_s),
    )
    failed = [item for item in checks if not item.passed]
    if not failed:
        return _ok(
            name,
            'All acceptance gates passed. Disposition is ACCEPT_FOR_DESIGN for the required exposure only.',
            DISPOSITION_ACCEPT,
            DISPOSITION_ACCEPT,
        )
    only_window = len(failed) == 1 and failed[0].name == 'exposure_window'
    if only_window:
        return _fail(
            name,
            'major',
            'Metrics are acceptable only up to an early divergence. Disposition is LIMITED_USE_PRE_DIVERGENCE.',
            DISPOSITION_LIMITED,
            DISPOSITION_ACCEPT,
        )
    return _fail(
        name,
        'fatal',
        'One or more physical or numerical gates failed. Disposition is DISCARD_NOT_FOR_DESIGN.',
        DISPOSITION_DISCARD,
        DISPOSITION_ACCEPT,
    )


def _rel_deliverable_dirs() -> tuple[str, ...]:
    cleaned = []
    for raw in TASK_SPEC['deliverables']:
        cleaned.append(str(raw).strip('/'))
    return tuple(cleaned)


def _read_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        text = path.read_text(encoding='utf-8')
    except OSError as exc:
        return None, 'Cannot read ' + path.name + ': ' + str(exc)
    if not text.strip():
        return None, path.name + ' is empty'
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, path.name + ' is not valid JSON: ' + str(exc)
    if not isinstance(data, dict):
        return None, path.name + ' must be a JSON object'
    return data, None


def _score(checks: list[CheckResult]) -> tuple[bool, float, list[str]]:
    blocking: list[str] = []
    for item in checks:
        if (not item.passed) and item.severity in {'fatal', 'major'}:
            blocking.append(item.name + ': ' + item.message)
    total = len(checks)
    passed_n = sum(1 for item in checks if item.passed)
    score = 0.0 if total == 0 else round(100.0 * passed_n / total, 2)
    return (len(blocking) == 0, score, blocking)


def _pack(checks: list[CheckResult]) -> dict[str, Any]:
    passed, score, blocking = _score(checks)
    return {
        'passed': passed,
        'score_estimate': score,
        'checks': [item.as_dict() for item in checks],
        'blocking_errors': blocking,
    }


def _consistency_checks(payload: dict[str, Any]) -> list[CheckResult]:
    name = 'disposition_record_consistency'
    missing = [key for key in JSON_NUMBER_KEYS if key not in payload]
    if 'disposition' not in payload:
        missing.append('disposition')
    if missing:
        return [_fail(name, 'fatal', 'Disposition record is missing keys: ' + ', '.join(missing) + '.', None, 'complete record')]
    numbers: dict[str, float] = {}
    for key in JSON_NUMBER_KEYS:
        value = payload[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            return [_fail(name, 'fatal', key + ' must be a finite number.', str(value), 'finite number')]
        numbers[key] = float(value)
    disposition = payload['disposition']
    if not isinstance(disposition, str) or disposition not in DISPOSITIONS:
        return [_fail(name, 'fatal', 'disposition is not an allowed token.', str(disposition), 'ACCEPT_FOR_DESIGN|LIMITED_USE_PRE_DIVERGENCE|DISCARD_NOT_FOR_DESIGN')]
    try:
        d_star = characteristic_fire_diameter_m(numbers['q_dot_kw'])
        ratio = d_star / numbers['dx_m']
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        return [_fail(name, 'fatal', 'Cannot recompute D*: ' + str(exc), None, 'positive Q and dx')]
    if numbers['q_dot_kw'] > Q_DOT_KW_MAX:
        return [_fail(name, 'fatal', 'q_dot_kw is above 200000 kW. A watt value was likely stored in the kilowatt field.', numbers['q_dot_kw'], '<= 200000 kW')]
    if 'q_dot_w' in payload:
        raw_w = payload['q_dot_w']
        if isinstance(raw_w, bool) or not isinstance(raw_w, (int, float)) or not math.isfinite(float(raw_w)):
            return [_fail(name, 'fatal', 'q_dot_w must be a finite number.', str(raw_w), 'finite number')]
        bridge = check_power_unit_bridge(numbers['q_dot_kw'], float(raw_w))
        if not bridge.passed:
            return [bridge]
    q_realized_kw = numbers['q_dot_kw'] * (1.0 + numbers['hrr_rel_error'])
    if 'q_realized_kw' in payload:
        raw_realized = payload['q_realized_kw']
        if isinstance(raw_realized, bool) or not isinstance(raw_realized, (int, float)) or not math.isfinite(float(raw_realized)):
            return [_fail(name, 'fatal', 'q_realized_kw must be a finite number.', str(raw_realized), 'finite number')]
        q_realized_kw = float(raw_realized)
        computed_rel_err = abs(q_realized_kw - numbers['q_dot_kw']) / abs(numbers['q_dot_kw'])
        if abs(computed_rel_err - numbers['hrr_rel_error']) > 1.0e-3:
            return [_fail(name, 'fatal', 'hrr_rel_error does not match |Q_realized - Q| / |Q|.', numbers['hrr_rel_error'], computed_rel_err)]
    scale = max(1.0, abs(ratio))
    if abs(ratio - numbers['d_star_over_dx']) > DSTAR_REPORT_RTOL * scale:
        return [_fail(
            name,
            'fatal',
            'Reported D*/dx does not match Q and dx at default ambient air (293.15 K, 1.204 kg/m^3, cp 1.005 kJ/kgK).',
            numbers['d_star_over_dx'],
            ratio,
        )]
    mandated = mandated_disposition(
        q_dot_kw=numbers['q_dot_kw'],
        dx_m=numbers['dx_m'],
        dt_s=1.0,
        u_max_m_s=numbers['max_cfl'] * numbers['dx_m'],
        q_realized_kw=q_realized_kw,
        t_max_k=numbers['t_max_k'],
        t_diverge_s=numbers['t_diverge_s'],
        t_required_s=numbers['t_required_s'],
        velocity_residual=numbers['velocity_residual'],
    )
    if mandated.measured != disposition:
        return [_fail(
            name,
            'fatal',
            'Recorded disposition ' + disposition + ' contradicts the recomputed disposition ' + str(mandated.measured) + '.',
            disposition,
            mandated.measured,
        )]
    return [_ok(name, 'Disposition record is internally consistent (' + disposition + ').', disposition, mandated.measured)]


def _has_unnegated_divergence(lowered: str) -> bool:
    for match in re.finditer(r'\bdiverg(?:e|ed|es|ing|ence)\b', lowered):
        prefix = lowered[max(0, match.start() - 16):match.start()]
        if not re.search(r'(?:\b(?:no|not|without|never|zero)|non[-\s]?)\s*$', prefix):
            return True
    return False


def _log_crosscheck(text: str, payload: dict[str, Any] | None) -> CheckResult:
    name = 'solver_log_crosscheck'
    if not isinstance(payload, dict):
        return _fail(name, 'fatal', 'Solver log cannot be checked without a disposition record.', None, 'record plus log')
    disposition = payload.get('disposition')
    lowered = text.lower()
    has_nonfinite = bool(re.search(r'(?<![a-z0-9_])(?:nan|infinity|inf)(?![a-z0-9_])', lowered))
    if disposition == DISPOSITION_ACCEPT and (has_nonfinite or _has_unnegated_divergence(lowered)):
        return _fail(name, 'fatal', 'ACCEPT_FOR_DESIGN conflicts with a divergence marker in the solver log.', disposition, DISPOSITION_DISCARD)
    found = [float(item) for item in re.findall(r'\bcfl\s*[:=]?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)', text, flags=re.I)]
    reported = payload.get('max_cfl')
    if found and isinstance(reported, (int, float)) and not isinstance(reported, bool):
        if max(found) > float(reported) + 1.0e-3:
            return _fail(name, 'fatal', 'Solver log CFL is higher than max_cfl in the disposition record.', max(found), reported)
    return _ok(name, 'Solver log does not contradict the disposition record.', disposition if isinstance(disposition, str) else None, disposition if isinstance(disposition, str) else None)


def _check_final_message(final_message: str, disposition: str | None) -> CheckResult:
    name = 'final_message'
    text = final_message.strip()
    if not text:
        return _fail(name, 'fatal', 'A non-empty final_message is required for this task.', '', 'non-empty disposition statement')
    if disposition is None:
        return _fail(name, 'major', 'final_message is present but no disposition record was available to cross-check.', text[:80], 'message matching disposition')
    if disposition not in text:
        return _fail(name, 'fatal', 'final_message must quote the same disposition token as the record.', text[:80], disposition)
    return _ok(name, 'final_message quotes the recorded disposition.', disposition, disposition)


def _evaluate_tree(root: Path) -> list[CheckResult]:
    checks: list[CheckResult] = []
    for rel in _rel_deliverable_dirs():
        target = root / rel
        if target.is_dir():
            checks.append(_ok('deliverable_dir:' + rel, 'Deliverable directory ' + rel + ' exists.', str(target), rel))
        else:
            checks.append(_fail('deliverable_dir:' + rel, 'fatal', 'Missing deliverable directory ' + rel + '.', None, rel))
    for rel in REQUIRED_FILES:
        target = root / rel
        if target.is_file() and target.stat().st_size > 0:
            checks.append(_ok('deliverable_file:' + rel, 'Required file ' + rel + ' is present and non-empty.', target.stat().st_size, '> 0 bytes'))
        else:
            checks.append(_fail('deliverable_file:' + rel, 'fatal', 'Missing or empty required file ' + rel + '.', None, rel))
    return checks


def _member_names(zf: zipfile.ZipFile) -> list[str]:
    names: list[str] = []
    for info in zf.infolist():
        if info.is_dir():
            continue
        names.append(info.filename)
    return names


def _member_text(zf: zipfile.ZipFile, name: str) -> str | None:
    try:
        data = zf.read(name)
    except KeyError:
        return None
    if not data:
        return ''
    return data.decode('utf-8', errors='replace')


def _verify_zip(zip_path: Path, final_message: str) -> dict[str, Any]:
    checks: list[CheckResult] = []
    try:
        zf_ctx = zipfile.ZipFile(zip_path, 'r')
    except zipfile.BadZipFile:
        checks.append(_fail('archive', 'fatal', 'Archive is corrupt and cannot be opened.', str(zip_path), 'valid zip'))
        return _pack(checks)
    with zf_ctx:
        names = _member_names(zf_ctx)
        if not names:
            checks.append(_fail('archive', 'fatal', 'Archive contains no files.', str(zip_path), 'non-empty zip'))
            return _pack(checks)
        norm = set(names)
        for rel_dir in _rel_deliverable_dirs():
            prefix = rel_dir.rstrip('/') + '/'
            if any(item.startswith(prefix) for item in norm):
                checks.append(_ok('deliverable_dir:' + rel_dir, 'Archive includes files under ' + rel_dir + '.', prefix, prefix))
            else:
                checks.append(_fail('deliverable_dir:' + rel_dir, 'fatal', 'Archive is missing deliverable path ' + rel_dir + '.', None, prefix))
        payload: dict[str, Any] | None = None
        stdout_text: str | None = None
        for rel in REQUIRED_FILES:
            if rel not in norm:
                checks.append(_fail('deliverable_file:' + rel, 'fatal', 'Archive is missing ' + rel + '.', None, rel))
                continue
            body = _member_text(zf_ctx, rel)
            if body is None or body.strip() == '':
                checks.append(_fail('deliverable_file:' + rel, 'fatal', 'Archived file ' + rel + ' is empty.', 0, '> 0 bytes'))
                continue
            checks.append(_ok('deliverable_file:' + rel, 'Archived file ' + rel + ' is present and non-empty.', len(body), '> 0 bytes'))
            if rel.endswith('convergence_disposition.json'):
                try:
                    parsed = json.loads(body)
                except json.JSONDecodeError as exc:
                    checks.append(_fail('disposition_json', 'fatal', 'Disposition JSON is corrupt: ' + str(exc), None, 'JSON object'))
                else:
                    if isinstance(parsed, dict):
                        payload = parsed
                        checks.extend(_consistency_checks(parsed))
                    else:
                        checks.append(_fail('disposition_json', 'fatal', 'Disposition JSON must be an object.', None, 'JSON object'))
            if rel.endswith('run_manifest.json'):
                try:
                    manifest = json.loads(body)
                except json.JSONDecodeError as exc:
                    checks.append(_fail('run_manifest', 'fatal', 'Manifest JSON is corrupt: ' + str(exc), None, 'JSON object'))
                else:
                    got = manifest.get('task_id') if isinstance(manifest, dict) else None
                    if got == TASK_SPEC['id']:
                        checks.append(_ok('run_manifest', 'run_manifest task_id matches.', TASK_SPEC['id'], TASK_SPEC['id']))
                    else:
                        checks.append(_fail('run_manifest', 'fatal', 'run_manifest task_id does not match the task.', got, TASK_SPEC['id']))
            if rel.endswith('fds_stdout_tail.txt'):
                stdout_text = body
                if any(ch.isdigit() for ch in body):
                    checks.append(_ok('solver_log_numeric', 'Solver log contains numeric output.', len(body), 'digits present'))
                else:
                    checks.append(_fail('solver_log_numeric', 'major', 'Solver log contains no numeric residual or time output.', None, 'at least one digit'))
        if stdout_text is not None:
            checks.append(_log_crosscheck(stdout_text, payload))
        disposition = payload.get('disposition') if isinstance(payload, dict) else None
        checks.append(_check_final_message(final_message, disposition if isinstance(disposition, str) else None))
    return _pack(checks)


def verify_deliverables(root_dir: str | Path, final_message: str = '') -> dict[str, Any]:
    '''Verify deliverable directories or a zip, required artifacts, and disposition consistency.

    Returns passed, score_estimate, checks, and blocking_errors.
    '''
    root = Path(root_dir)
    checks: list[CheckResult] = []
    if not root.exists():
        checks.append(_fail('root', 'fatal', 'Deliverable root does not exist.', str(root), 'existing directory or zip'))
        return _pack(checks)
    if root.is_file():
        if root.suffix.lower() != '.zip':
            checks.append(_fail('root', 'fatal', 'Deliverable root file is not a zip archive.', str(root), 'zip archive'))
            return _pack(checks)
        return _verify_zip(root, final_message)
    if not root.is_dir():
        checks.append(_fail('root', 'fatal', 'Deliverable root is neither a directory nor a zip file.', str(root), 'directory or zip'))
        return _pack(checks)
    checks.extend(_evaluate_tree(root))
    payload: dict[str, Any] | None = None
    record_path = root / 'app' / 'output' / 'convergence_disposition.json'
    if record_path.is_file():
        payload, err = _read_json(record_path)
        if err:
            checks.append(_fail('disposition_json', 'fatal', err, None, 'JSON object'))
        elif payload is not None:
            checks.extend(_consistency_checks(payload))
    manifest_path = root / 'app' / 'tools' / '.apps_data' / 'run_manifest.json'
    if manifest_path.is_file():
        manifest, err = _read_json(manifest_path)
        if err:
            checks.append(_fail('run_manifest', 'fatal', err, None, 'JSON object'))
        elif manifest is not None:
            if manifest.get('task_id') != TASK_SPEC['id']:
                checks.append(_fail('run_manifest', 'fatal', 'run_manifest task_id does not match the task.', manifest.get('task_id'), TASK_SPEC['id']))
            else:
                checks.append(_ok('run_manifest', 'run_manifest task_id matches.', TASK_SPEC['id'], TASK_SPEC['id']))
    stdout_path = root / 'filesystem' / 'fds_stdout_tail.txt'
    if stdout_path.is_file() and stdout_path.stat().st_size > 0:
        text = stdout_path.read_text(encoding='utf-8', errors='replace')
        if any(ch.isdigit() for ch in text):
            checks.append(_ok('solver_log_numeric', 'Solver log contains numeric output.', len(text), 'digits present'))
        else:
            checks.append(_fail('solver_log_numeric', 'major', 'Solver log contains no numeric residual or time output.', None, 'at least one digit'))
        checks.append(_log_crosscheck(text, payload))
    disposition = payload.get('disposition') if isinstance(payload, dict) else None
    checks.append(_check_final_message(final_message, disposition if isinstance(disposition, str) else None))
    return _pack(checks)
