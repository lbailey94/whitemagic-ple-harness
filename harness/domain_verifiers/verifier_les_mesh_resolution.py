# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

'''LES fire-mesh verification for a deterministic PLE harness.

Units are SI on every function. Characteristic fire diameter (McCaffrey / FDS):

    D* = (Q / (rho_inf * cp * T_inf * sqrt(g))) ** (2/5)

Q is in kW, rho_inf in kg/m^3, cp in kJ/(kg*K), T_inf in kelvin, g in m/s^2.
D* is then in metres. cp is about 1.0 in these units, not 1000.

Fire-region mesh rubric, taken from the NUREG-1824 validation range and NIST
FDS guidance: D*/dx below 4 is unresolved, 4 to 10 is marginal, 10 is the
engineering target, and 16 is preferred for near-field flame quantities.
dx is the fire-region cell size in metres.

Heskestad mean flame height:

    L = -1.02 * D + 0.235 * Q ** (2/5)

L and D are metres and Q is kW.

Advective CFL = u_max * dt / dx with u in m/s, dt in s, dx in m. The FDS
default CFL_MAX is 1. Cell aspect ratio uses a limit of 2. FFT Poisson cell
counts must be integers >= 4 whose prime factors lie in {2, 3, 5}.
'''

from __future__ import annotations

import json
import math
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


TASK_SPEC: dict[str, Any] = {
    'id': 'les-mesh-resolution',
    'title': 'Mesh-resolution basis for an LES fire case',
    'domain': 'Mechanical engineering',
    'grading': 'rubric',
    'deliverables': [
        '/filesystem/',
        '/app/output/',
        '/app/tools/.apps_data/',
    ],
    'governing_standards': [
        'ASTM E1355-12 Standard Guide for Evaluating the Predictive Capability of Deterministic Fire Models',
        'ISO 16730-1:2015 Fire safety engineering - Procedures and requirements for verification and validation of calculation methods - Part 1: General',
        'ASME V&V 20-2009 Standard for Verification and Validation in Computational Fluid Dynamics and Heat Transfer',
        'NFPA 92 Standard for Smoke Control Systems',
        'NUREG-1824 Verification and Validation of Selected Fire Models for Nuclear Power Plant Applications',
        'NIST SP 1018 Fire Dynamics Simulator Technical Reference Guide',
        'AIAA G-077-1998 Guide for the Verification and Validation of Computational Fluid Dynamics Simulations',
    ],
    'fatal_traps': [
        'Ambient temperature entered in Celsius (20) instead of kelvin (293.15) inside D*, which multiplies D* by about (293/20)**(2/5) and can falsely clear D*/dx.',
        'Specific heat entered as about 1000 J/(kg*K) while Q is in kW; the matching unit is about 1.0 kJ/(kg*K), and the 1000**(2/5) factor is about 15.8 on D*.',
        'Gravity entered as 32.2 ft/s^2 rather than 9.81 m/s^2 in the SI D* expression.',
        'Resolution judged on the geometric burner diameter D, or with the exponent flipped from 2/5 to 5/2, instead of the characteristic diameter D*.',
        'Fire-region D*/dx accepted below 4, the low end of the NUREG-1824 validation range (engineering target is at least 10; near-field flame quantities prefer at least 16).',
        'Fire-region cell size supplied in millimetres (for example 100) where metres are required.',
        'Cell aspect ratio above 2 in the fire region, so the LES filter width is anisotropic and plume entrainment is mesh-biased.',
        'Fixed time step with advective CFL = u*dt/dx above the FDS default limit of 1.',
        'Mesh divisions nx, ny, or nz that are not integers >= 4 with prime factors restricted to 2, 3, and 5 (default FDS FFT pressure solver).',
        'Vertical domain shorter than the Heskestad mean flame height L = -1.02*D + 0.235*Q**(2/5) (metres, Q in kW), so the flame intersects a boundary.',
        'Empty or corrupt deliverable archive, or app/output JSON whose D_star_m/dx_m does not match the reported D_star_over_dx.',
        'D*/dx computed from a coarse far-field cell instead of the fire-region cell that spans the plume.',
        'Non-finite mesh numbers, or q_unit other than kW, accepted as a fire-mesh basis.',
    ],
}


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: float | str | None
    expected: float | str | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _finite(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _fail(
    name: str,
    severity: str,
    message: str,
    measured: float | str | None,
    expected: float | str | None,
) -> CheckResult:
    return CheckResult(name, False, severity, message, measured, expected)


def _finish(checks: list[CheckResult]) -> dict[str, Any]:
    if checks:
        score = float(sum(1 for item in checks if item.passed)) / float(len(checks))
    else:
        score = 0.0
    blocking = [item.message for item in checks if not item.passed]
    return {
        'passed': bool(checks) and not blocking,
        'score_estimate': score,
        'checks': [item.as_dict() for item in checks],
        'blocking_errors': blocking,
    }


def check_characteristic_fire_diameter(
    Q_kW: float,
    rho_inf_kg_m3: float = 1.2,
    cp_kJ_kgK: float = 1.0,
    T_inf_K: float = 293.15,
    g_m_s2: float = 9.81,
) -> CheckResult:
    '''Return D* in metres, or a failed check when a unit trap is detected.

    D* = (Q_kW / (rho_inf_kg_m3 * cp_kJ_kgK * T_inf_K * sqrt(g_m_s2))) ** (2/5)
    '''
    name = 'characteristic_fire_diameter'
    heat = _finite(Q_kW)
    rho = _finite(rho_inf_kg_m3)
    cp = _finite(cp_kJ_kgK)
    temperature = _finite(T_inf_K)
    gravity = _finite(g_m_s2)
    if None in (heat, rho, cp, temperature, gravity):
        return _fail(name, 'FATAL', 'D* inputs must be finite numbers.', None, 'finite SI inputs')
    assert heat is not None
    assert rho is not None
    assert cp is not None
    assert temperature is not None
    assert gravity is not None
    if heat <= 0.0:
        return _fail(name, 'FATAL', 'Heat release rate Q must be positive and in kW.', heat, '> 0 kW')
    if heat > 1.0e7:
        return _fail(
            name,
            'FATAL',
            'Q exceeds 1e7 kW; watts may have been passed as kilowatts.',
            heat,
            'Q in kW',
        )
    if temperature < 220.0 or temperature > 400.0:
        return _fail(
            name,
            'FATAL',
            'Ambient temperature must be absolute kelvin, not Celsius (use about 293.15 K, not 20).',
            temperature,
            '220 K to 400 K ambient',
        )
    if cp < 0.7 or cp > 1.3:
        return _fail(
            name,
            'FATAL',
            'cp must be in kJ/(kg*K) (about 1.0 for air), not J/(kg*K).',
            cp,
            '0.7 to 1.3 kJ/(kg*K)',
        )
    if gravity < 9.4 or gravity > 10.1:
        return _fail(
            name,
            'FATAL',
            'g must be in m/s^2 (about 9.81), not ft/s^2.',
            gravity,
            '9.4 to 10.1 m/s^2',
        )
    if rho < 0.7 or rho > 1.6:
        return _fail(
            name,
            'FATAL',
            'Ambient density is outside the building-air band; check kg/m^3 versus g/cm^3.',
            rho,
            '0.7 to 1.6 kg/m^3',
        )
    denom = rho * cp * temperature * math.sqrt(gravity)
    if denom <= 0.0:
        return _fail(name, 'FATAL', 'D* denominator must be positive.', denom, '> 0')
    d_star = (heat / denom) ** (2.0 / 5.0)
    return CheckResult(
        name,
        True,
        'INFO',
        'D* computed in metres from Q in kW, cp in kJ/(kg*K), T in kelvin, g in m/s^2.',
        d_star,
        'D* = (Q/(rho*cp*T*sqrt(g)))**(2/5) metres',
    )


def check_mesh_resolution_ratio(D_star_m: float, dx_fire_m: float) -> CheckResult:
    '''Score fire-region D*/dx. dx >= 5 m is treated as millimetres passed as metres.'''
    name = 'mesh_resolution_ratio'
    d_star = _finite(D_star_m)
    dx = _finite(dx_fire_m)
    if d_star is None or dx is None:
        return _fail(name, 'FATAL', 'D* and fire-region dx must be finite numbers in metres.', None, 'finite metres')
    if d_star <= 0.0:
        return _fail(name, 'FATAL', 'D* must be positive metres.', d_star, '> 0 m')
    if dx <= 0.0:
        return _fail(name, 'FATAL', 'Fire-region dx must be positive metres.', dx, '> 0 m')
    if dx >= 5.0:
        return _fail(
            name,
            'FATAL',
            'Cell size appears to be in millimetres but metres are required (fire-region dx).',
            dx,
            'dx in metres, typically 0.05 m to 0.5 m',
        )
    if dx < 1.0e-4:
        return _fail(
            name,
            'FATAL',
            'Fire-region dx is smaller than 0.1 mm; a unit mismatch is likely.',
            dx,
            'dx in metres',
        )
    ratio = d_star / dx
    expected = '>= 4 floor, >= 10 engineering target, >= 16 near-field preference'
    if ratio < 4.0 - 1.0e-9:
        return _fail(
            name,
            'FATAL',
            'Fire-region D*/dx is below 4, the NUREG-1824/NIST plume-resolution floor. Use the fire-region cell, not a far-field cell.',
            ratio,
            expected,
        )
    if ratio < 10.0 - 1.0e-9:
        return CheckResult(
            name,
            True,
            'WARN',
            'Fire-region D*/dx meets the floor of 4 but is below the engineering target of 10.',
            ratio,
            '>= 10 engineering target',
        )
    if ratio < 16.0 - 1.0e-9:
        return CheckResult(
            name,
            True,
            'INFO',
            'Fire-region D*/dx meets the engineering target of 10.',
            ratio,
            '>= 10',
        )
    return CheckResult(
        name,
        True,
        'INFO',
        'Fire-region D*/dx meets the near-field preference of 16.',
        ratio,
        '>= 16',
    )


def check_cell_aspect_ratio(dx_m: float, dy_m: float, dz_m: float) -> CheckResult:
    '''Pass when max(dx, dy, dz) / min(dx, dy, dz) is at most 2.'''
    name = 'cell_aspect_ratio'
    edges: list[float] = []
    for raw in (dx_m, dy_m, dz_m):
        number = _finite(raw)
        if number is None or number <= 0.0:
            return _fail(name, 'ERROR', 'Cell edges must be positive metres.', None, '> 0 m')
        edges.append(number)
    ratio = max(edges) / min(edges)
    if ratio > 2.0 + 1.0e-12:
        return _fail(
            name,
            'ERROR',
            'Cell aspect ratio exceeds 2. Stretch the mesh away from the fire, not across it.',
            ratio,
            '<= 2',
        )
    return CheckResult(
        name,
        True,
        'INFO',
        'Cell aspect ratio is within the FDS limit of 2.',
        ratio,
        '<= 2',
    )


def check_advective_cfl(u_max_m_s: float, dt_s: float, dx_m: float) -> CheckResult:
    '''Pass when CFL = u_max_m_s * dt_s / dx_m is at most 1 (FDS CFL_MAX).'''
    name = 'advective_cfl'
    velocity = _finite(u_max_m_s)
    timestep = _finite(dt_s)
    spacing = _finite(dx_m)
    if velocity is None or timestep is None or spacing is None:
        return _fail(name, 'FATAL', 'CFL inputs must be finite numbers.', None, 'CFL <= 1')
    if velocity < 0.0 or timestep <= 0.0 or spacing <= 0.0:
        return _fail(
            name,
            'FATAL',
            'CFL requires u >= 0 m/s, dt > 0 s, and dx > 0 m.',
            None,
            'CFL <= 1',
        )
    courant = velocity * timestep / spacing
    if courant > 1.0 + 1.0e-12:
        return _fail(
            name,
            'FATAL',
            'Advective CFL exceeds the FDS default limit of 1.',
            courant,
            '<= 1',
        )
    return CheckResult(
        name,
        True,
        'INFO',
        'Advective CFL is within the FDS default limit of 1.',
        courant,
        '<= 1',
    )


def _factors_2_3_5(count: int) -> bool:
    if count < 1:
        return False
    reduced = count
    for prime in (2, 3, 5):
        while reduced % prime == 0:
            reduced //= prime
    return reduced == 1


def _as_cell_count(value: Any) -> int | None:
    number = _finite(value)
    if number is None:
        return None
    rounded = round(number)
    if abs(number - rounded) > 1.0e-9:
        return None
    if rounded > 1_000_000_000:
        return None
    return int(rounded)


def check_fft_poisson_cell_counts(nx: float, ny: float, nz: float) -> CheckResult:
    '''Require each mesh division to be an integer >= 4 factored only by 2, 3, and 5.'''
    name = 'fft_poisson_cell_counts'
    counts: list[int] = []
    expected = 'integer >= 4 with prime factors 2, 3, or 5'
    for label, raw in (('nx', nx), ('ny', ny), ('nz', nz)):
        count = _as_cell_count(raw)
        if count is None:
            return _fail(name, 'ERROR', 'Cell count ' + label + ' must be an integer.', None, expected)
        if count < 4 or not _factors_2_3_5(count):
            return _fail(
                name,
                'ERROR',
                'Cell count ' + label + ' is not FFT-friendly for the default FDS Poisson solver.',
                count,
                expected,
            )
        counts.append(count)
    summary = str(counts[0]) + 'x' + str(counts[1]) + 'x' + str(counts[2])
    return CheckResult(
        name,
        True,
        'INFO',
        'Mesh divisions are FFT-friendly products of 2, 3, and 5.',
        summary,
        'prime factors subset of 2, 3, 5',
    )


def check_heskestad_domain_height(
    Q_kW: float,
    D_burner_m: float,
    z_domain_m: float,
) -> CheckResult:
    '''Require z_domain >= Heskestad mean flame height.

    L = -1.02 * D_burner_m + 0.235 * Q_kW ** (2/5), with L and D in metres and Q in kW.
    '''
    name = 'heskestad_domain_height'
    heat = _finite(Q_kW)
    diameter = _finite(D_burner_m)
    height = _finite(z_domain_m)
    if heat is None or diameter is None or height is None:
        return _fail(name, 'FATAL', 'Heskestad inputs must be finite numbers.', None, 'z_domain >= L')
    if heat <= 0.0 or diameter <= 0.0 or height <= 0.0:
        return _fail(
            name,
            'FATAL',
            'Q (kW), burner diameter (m), and domain height (m) must be positive.',
            None,
            'positive Q, D, and z_domain',
        )
    flame = -1.02 * diameter + 0.235 * (heat ** (2.0 / 5.0))
    if flame <= 0.0:
        return _fail(
            name,
            'FATAL',
            'Heskestad flame height is not positive; Q in kW and D in metres are outside the buoyant-flame range.',
            flame,
            'L > 0 m',
        )
    if height + 1.0e-9 < flame:
        return _fail(
            name,
            'FATAL',
            'Vertical domain is shorter than the Heskestad mean flame height, so the flame intersects a boundary.',
            flame,
            'z_domain >= L',
        )
    return CheckResult(
        name,
        True,
        'INFO',
        'Vertical domain contains the Heskestad mean flame height.',
        flame,
        'z_domain >= L',
    )


def _norm_member(name: str) -> str:
    cleaned = name
    if cleaned.startswith('/'):
        cleaned = cleaned[1:]
    while cleaned.startswith('./'):
        cleaned = cleaned[2:]
    return cleaned


def _zip_has_payload(infos: list[zipfile.ZipInfo], prefix: str) -> bool:
    for info in infos:
        if info.file_size <= 0:
            continue
        member = _norm_member(info.filename)
        if member.endswith('/'):
            continue
        if member == prefix or member.startswith(prefix + '/'):
            return True
    return False


def _zip_has_any_payload(infos: list[zipfile.ZipInfo]) -> bool:
    for info in infos:
        if info.file_size <= 0:
            continue
        member = _norm_member(info.filename)
        if member.endswith('/'):
            continue
        return True
    return False


def _loose_has_payload(root: Path, prefix: str) -> bool:
    parts = [part for part in prefix.split('/') if part]
    folder = root.joinpath(*parts)
    if not folder.exists():
        return False
    if folder.is_file():
        return folder.stat().st_size > 0
    if not folder.is_dir():
        return False
    for child in folder.rglob('*'):
        if child.is_file() and child.stat().st_size > 0:
            return True
    return False


class _NonFiniteJsonError(ValueError):
    pass


def _reject_nonfinite_json_constant(token: str) -> None:
    raise _NonFiniteJsonError('Non-finite JSON constant ' + repr(token) + ' is not allowed.')


def _mesh_like(data: dict[str, Any]) -> bool:
    return any(
        key in data
        for key in ('Q_kW', 'q_unit', 'rho_kg_m3', 'cp_kJ_kgK', 'T_inf_K', 'g_m_s2', 'D_star_m', 'dx_m', 'D_star_over_dx')
    )


def _require_finite_field(data: dict[str, Any], key: str, name: str, *, positive: bool = True) -> tuple[float | None, CheckResult | None]:
    if key not in data:
        return None, _fail(name, 'FATAL', 'Mesh basis is missing key ' + key + '.', None, key)
    number = _finite(data[key])
    if number is None:
        return None, _fail(name, 'FATAL', 'Mesh basis key ' + key + ' must be a finite number.', None, key)
    if positive and number <= 0.0:
        return None, _fail(name, 'FATAL', 'Mesh basis key ' + key + ' must be positive.', number, '> 0')
    return number, None


def _evaluate_mesh_document(data: dict[str, Any]) -> CheckResult:
    name = 'mesh_resolution_numbers'
    keys = ('Q_kW', 'D_star_m', 'dx_m', 'D_star_over_dx')
    values: dict[str, float] = {}
    for key in keys:
        number, err = _require_finite_field(data, key, name, positive=True)
        if err is not None:
            return err
        assert number is not None
        values[key] = number

    if 'q_unit' in data:
        raw_unit = data['q_unit']
        q_unit = raw_unit.strip().lower().replace(' ', '') if isinstance(raw_unit, str) else ''
        if q_unit not in {'kw', 'kj/s'}:
            return _fail(name, 'FATAL', 'Heat-release unit must be kW.', str(raw_unit), 'kW')

    if values['Q_kW'] > 1.0e7:
        return _fail(
            name,
            'FATAL',
            'Q_kW exceeds 1e7 kW; watts may have been passed as kilowatts.',
            values['Q_kW'],
            'Q in kW',
        )

    si_keys = ('rho_kg_m3', 'cp_kJ_kgK', 'T_inf_K', 'g_m_s2')
    if any(k in data for k in si_keys):
        si_vals: dict[str, float] = {
            'rho_kg_m3': 1.2,
            'cp_kJ_kgK': 1.0,
            'T_inf_K': 293.15,
            'g_m_s2': 9.81,
        }
        for skey in si_keys:
            if skey in data:
                sval, err = _require_finite_field(data, skey, name, positive=True)
                if err is not None:
                    return err
                assert sval is not None
                si_vals[skey] = sval
        diameter = check_characteristic_fire_diameter(
            values['Q_kW'],
            si_vals['rho_kg_m3'],
            si_vals['cp_kJ_kgK'],
            si_vals['T_inf_K'],
            si_vals['g_m_s2'],
        )
        if not diameter.passed:
            return diameter
        calc_d = float(diameter.measured)
        if abs(values['D_star_m'] - calc_d) > max(1.0e-6, 1.0e-3 * abs(calc_d)):
            return _fail(
                name,
                'FATAL',
                'D_star_m does not match D* = (Q/(rho*cp*T*sqrt(g)))**(2/5) with the submitted SI inputs.',
                values['D_star_m'],
                calc_d,
            )
    else:
        d_min = (values['Q_kW'] / (1.6 * 1.3 * 400.0 * math.sqrt(10.1))) ** (2.0 / 5.0)
        d_max = (values['Q_kW'] / (0.7 * 0.7 * 220.0 * math.sqrt(9.4))) ** (2.0 / 5.0)
        if values['D_star_m'] < d_min * (1.0 - 1.0e-3) or values['D_star_m'] > d_max * (1.0 + 1.0e-3):
            return _fail(
                name,
                'FATAL',
                'D_star_m is outside the physical SI D* band for the stated Q_kW; check kelvin, kJ/(kg*K), kW, m/s^2, and 2/5 exponent.',
                values['D_star_m'],
                f'{d_min:.4g} to {d_max:.4g} m',
            )

    resolution = check_mesh_resolution_ratio(values['D_star_m'], values['dx_m'])
    if not resolution.passed:
        return resolution

    calc = values['D_star_m'] / values['dx_m']
    reported = values['D_star_over_dx']
    tolerance = max(1.0e-6, 1.0e-3 * abs(calc))
    if abs(reported - calc) > tolerance:
        return _fail(
            name,
            'FATAL',
            'Reported D_star_over_dx is not consistent with D_star_m/dx_m.',
            reported,
            calc,
        )

    if any(k in data for k in ('dy_m', 'dz_m')):
        dy_val, err = _require_finite_field(data, 'dy_m', name, positive=True)
        if err is not None:
            return err
        dz_val, err = _require_finite_field(data, 'dz_m', name, positive=True)
        if err is not None:
            return err
        assert dy_val is not None and dz_val is not None
        aspect = check_cell_aspect_ratio(values['dx_m'], dy_val, dz_val)
        if not aspect.passed:
            return aspect

    if any(k in data for k in ('u_max_m_s', 'dt_s')):
        u_val, err = _require_finite_field(data, 'u_max_m_s', name, positive=False)
        if err is not None:
            return err
        dt_val, err = _require_finite_field(data, 'dt_s', name, positive=True)
        if err is not None:
            return err
        assert u_val is not None and dt_val is not None
        if u_val < 0.0:
            return _fail(name, 'FATAL', 'u_max_m_s must be zero or positive.', u_val, '>= 0 m/s')
        cfl = check_advective_cfl(u_val, dt_val, values['dx_m'])
        if not cfl.passed:
            return cfl

    if any(k in data for k in ('nx', 'ny', 'nz')):
        n_vals: list[float] = []
        for nkey in ('nx', 'ny', 'nz'):
            n_val, err = _require_finite_field(data, nkey, name, positive=True)
            if err is not None:
                return err
            assert n_val is not None
            n_vals.append(n_val)
        fft = check_fft_poisson_cell_counts(n_vals[0], n_vals[1], n_vals[2])
        if not fft.passed:
            return fft

    if any(k in data for k in ('D_burner_m', 'z_domain_m')):
        d_b, err = _require_finite_field(data, 'D_burner_m', name, positive=True)
        if err is not None:
            return err
        z_dom, err = _require_finite_field(data, 'z_domain_m', name, positive=True)
        if err is not None:
            return err
        assert d_b is not None and z_dom is not None
        hesk = check_heskestad_domain_height(values['Q_kW'], d_b, z_dom)
        if not hesk.passed:
            return hesk

    return CheckResult(
        name,
        True,
        'INFO',
        'Mesh basis numbers are present and consistent with the SI LES checks.',
        reported,
        calc,
    )


def _mesh_numbers_check(
    root: Path,
    zip_reports: list[tuple[Path, list[zipfile.ZipInfo]]],
) -> CheckResult:
    name = 'mesh_resolution_numbers'
    blobs: list[tuple[str, str]] = []
    out = root / 'app' / 'output'
    if out.is_dir():
        for path in sorted(out.rglob('*.json')):
            if not path.is_file() or path.stat().st_size <= 0:
                continue
            try:
                blobs.append((str(path), path.read_text(encoding='utf-8')))
            except (OSError, UnicodeError):
                return _fail(name, 'FATAL', 'Unreadable JSON mesh basis in app/output.', str(path), 'UTF-8 JSON object')
    for zp, infos in zip_reports:
        try:
            with zipfile.ZipFile(zp) as archive:
                for info in infos:
                    member = _norm_member(info.filename)
                    if info.file_size <= 0 or member.endswith('/'):
                        continue
                    if member != 'app/output' and not member.startswith('app/output/'):
                        continue
                    if not member.endswith('.json'):
                        continue
                    try:
                        text = archive.read(info).decode('utf-8')
                    except UnicodeError:
                        return _fail(name, 'FATAL', 'Unreadable JSON mesh basis in app/output.', member, 'UTF-8 JSON object')
                    blobs.append((zp.name + ':' + member, text))
        except (zipfile.BadZipFile, OSError):
            return _fail(name, 'FATAL', 'Unreadable archive while checking app/output mesh JSON.', zp.name, 'readable zip')
    if not blobs:
        return _fail(
            name,
            'FATAL',
            'app/output is missing a JSON mesh basis with Q_kW, D_star_m, dx_m, and D_star_over_dx.',
            None,
            'consistent positive mesh numbers',
        )
    passed_docs: list[CheckResult] = []
    for label, text in blobs:
        try:
            data = json.loads(text, parse_constant=_reject_nonfinite_json_constant)
        except _NonFiniteJsonError:
            return _fail(name, 'FATAL', 'Non-finite JSON constant in app/output mesh basis.', label, 'finite JSON numbers')
        except json.JSONDecodeError:
            return _fail(name, 'FATAL', 'Corrupt JSON mesh basis in app/output.', label, 'JSON object')
        if not isinstance(data, dict):
            return _fail(name, 'FATAL', 'Corrupt JSON mesh basis in app/output.', label, 'JSON object')
        if not _mesh_like(data):
            continue
        evaluated = _evaluate_mesh_document(data)
        if not evaluated.passed:
            return evaluated
        passed_docs.append(evaluated)
    if not passed_docs:
        return _fail(
            name,
            'FATAL',
            'app/output is missing a JSON mesh basis with Q_kW, D_star_m, dx_m, and D_star_over_dx.',
            None,
            'consistent positive mesh numbers',
        )
    ratios = [float(item.measured) for item in passed_docs]
    if max(ratios) - min(ratios) > max(1.0e-6, 1.0e-3 * max(abs(item) for item in ratios)):
        return _fail(name, 'FATAL', 'app/output mesh JSON files disagree on D_star_over_dx.', max(ratios), min(ratios))
    return passed_docs[0]


def verify_deliverables(root_dir: str | Path, final_message: str = '') -> dict[str, Any]:
    '''Verify deliverable paths, archive integrity, mesh numbers, and final_message.

    Required relative deliverables are filesystem/, app/output/, and
    app/tools/.apps_data/. They may be loose directories or members of a
    zip archive. app/output must contain a JSON object with positive numeric
    keys Q_kW, D_star_m, dx_m, and D_star_over_dx, and the reported ratio must
    match D_star_m/dx_m. This task requires a non-empty quantitative final_message.
    '''
    checks: list[CheckResult] = []
    root = Path(root_dir)
    if not root.is_dir():
        checks.append(
            _fail(
                'deliverable_root',
                'FATAL',
                'Deliverable root directory does not exist.',
                str(root),
                'existing directory',
            )
        )
        return _finish(checks)

    zip_reports: list[tuple[Path, list[zipfile.ZipInfo]]] = []
    for zp in sorted(root.rglob('*.zip')):
        if not zp.is_file():
            continue
        try:
            with zipfile.ZipFile(zp) as archive:
                infos = archive.infolist()
        except (zipfile.BadZipFile, OSError):
            checks.append(
                _fail(
                    'archive_' + zp.name,
                    'FATAL',
                    'Corrupt archive ' + zp.name + ' cannot be read.',
                    zp.name,
                    'readable zip',
                )
            )
            continue
        if not _zip_has_any_payload(infos):
            checks.append(
                _fail(
                    'archive_' + zp.name,
                    'FATAL',
                    'Empty archive ' + zp.name + ' has no file payload.',
                    zp.name,
                    'non-empty zip',
                )
            )
            continue
        checks.append(
            CheckResult(
                'archive_' + zp.name,
                True,
                'INFO',
                'Archive is readable and non-empty.',
                zp.name,
                'non-empty zip',
            )
        )
        zip_reports.append((zp, infos))

    prefixes = (
        ('filesystem', 'deliverable_filesystem'),
        ('app/output', 'deliverable_app_output'),
        ('app/tools/.apps_data', 'deliverable_app_tools_apps_data'),
    )
    for prefix, check_name in prefixes:
        present = _loose_has_payload(root, prefix) or any(
            _zip_has_payload(infos, prefix) for _, infos in zip_reports
        )
        if present:
            checks.append(
                CheckResult(
                    check_name,
                    True,
                    'INFO',
                    'Deliverable ' + prefix + ' is present and non-empty.',
                    prefix,
                    'non-empty ' + prefix,
                )
            )
        else:
            checks.append(
                _fail(
                    check_name,
                    'FATAL',
                    'Deliverable ' + prefix + ' is missing or empty.',
                    prefix,
                    'non-empty ' + prefix,
                )
            )

    checks.append(_mesh_numbers_check(root, zip_reports))

    message = '' if final_message is None else str(final_message)
    mesh_check = checks[-1]
    digits_ok = message.strip() != '' and any(ch.isdigit() for ch in message)
    parity_ok = True
    if mesh_check.passed and isinstance(mesh_check.measured, (int, float)):
        parity_ok = _message_mentions_value(message, float(mesh_check.measured))
    if not digits_ok or not parity_ok:
        checks.append(
            _fail(
                'final_message',
                'FATAL',
                'final_message must include the reported D*/dx.' if digits_ok else 'final_message must include a quantitative mesh conclusion (a number).',
                message.strip(),
                'non-empty quantitative final_message matching reported D*/dx',
            )
        )
    else:
        checks.append(
            CheckResult(
                'final_message',
                True,
                'INFO',
                'final_message includes a quantitative mesh conclusion.',
                message.strip(),
                'non-empty quantitative final_message',
            )
        )
    return _finish(checks)


_NUMERIC_TOKEN_RE = re.compile(
    r'(?<![A-Za-z0-9_.+-])[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
)


def _message_mentions_value(message: str, target: float) -> bool:
    cleaned = re.sub(r'(?<=\d),(?=\d)', '', message)
    span = max(1.0e-6, 1.0e-3 * abs(target))
    for match in _NUMERIC_TOKEN_RE.finditer(cleaned):
        try:
            value = float(match.group(0))
        except ValueError:
            continue
        if math.isfinite(value) and abs(value - target) <= span:
            return True
    return False
