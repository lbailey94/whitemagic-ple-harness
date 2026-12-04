# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

'''Deterministic checks for roof diaphragm shears and shear-wall wind loads.

US Customary units unless a function name states otherwise.

ASCE 7-22 Eq. 26.10-1:
    qz (psf) = 0.00256 * Kz * Kzt * Kd * Ke * V**2
    with V in miles per hour.

Rectangular diaphragm, span L (ft) between two end shear walls, depth b (ft),
uniform line load w (lb/ft) along the span:
    end reaction R (lb) = w * L / 2
    unit shear v (lb/ft) = R / b = w * L / (2 * b)
    midspan moment M (lb*ft) = w * L**2 / 8
    chord force T (lb) = M / b = w * L**2 / (8 * b)

Centered shear wall of length Lw (ft):
    collector force on each side (lb) = v * (b - Lw) / 2
End-aligned shear wall:
    collector force (lb) = v * (b - Lw)

1 plf = (4.4482216152605 N) / (0.3048 m).
'''

from __future__ import annotations

import json
import math
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# International definitions: 1 ft = 0.3048 m exactly; 1 lbf = 4.4482216152605 N.
FOOT_TO_METRE = 0.3048
LBF_TO_NEWTON = 4.4482216152605
ASCE7_QZ_COEFF = 0.00256
ASCE7_MIN_BASIC_WIND_MPH = 85.0

_ASPECT_LIMITS = {
    'wsp_blocked': 4.0,
    'wsp_unblocked': 3.0,
    'single_straight_sheathing': 2.0,
    'single_diagonal_sheathing': 3.0,
    'double_diagonal_sheathing': 4.0,
}

_REQUIRED_RESULT_KEYS = (
    'line_load_plf',
    'span_ft',
    'depth_ft',
    'wall_length_ft',
    'unit_shear_plf',
    'chord_force_lb',
    'collector_force_lb',
    'shear_wall_reaction_lb',
    'governing_standard',
)

TASK_SPEC: dict[str, Any] = {
    'id': 'wind-diaphragm-shear',
    'title': 'Roof diaphragm shears and shear-wall loads for wind',
    'domain': 'Structural engineering',
    'grading': 'checks',
    'deliverables': [
        '/filesystem/final_batch4__structural_task5_wind_diaphragm_shear__blind/output/submission.zip'
    ],
    'governing_standards': [
        'ASCE/SEI 7-22 Minimum Design Loads and Associated Criteria for Buildings and Other Structures, Chapter 26 Eq. 26.10-1 velocity pressure and Chapters 27-28 MWFRS wind loads',
        'AWC SDPWS-2021 Special Design Provisions for Wind and Seismic, Section 4.2 diaphragms including Table 4.2.2 span-to-depth limits, chords, and collectors',
        'AWC NDS-2024 National Design Specification for Wood Construction for chord, collector, splice, and connection design',
        'ICC IBC 2024 International Building Code wind design and lateral-force-resisting system requirements',
        'SDI Diaphragm Design Manual for steel-deck roof diaphragm shear when the deck is not wood structural panel',
    ],
    'fatal_traps': [
        'Computing unit diaphragm shear as total wind divided by span instead of end reaction divided by depth, v = w*L/(2*b)',
        'Omitting the one-half factor and assigning the entire diaphragm wind force w*L to every shear wall',
        'Distributing wood-roof wind shears by relative shear-wall stiffness instead of flexible-diaphragm tributary width',
        'Inserting a wind speed in m/s or km/h into ASCE 7-22 Eq. 26.10-1, whose 0.00256 coefficient requires V in mph and returns q in psf',
        'Exceeding the SDPWS span-to-depth limit: 4:1 blocked wood structural panel, 3:1 unblocked, 2:1 single straight sheathing',
        'Providing no collector where the shear wall is shorter than the diaphragm depth, leaving shear outside the wall length without a load path',
        'Substituting the seismic diaphragm force Fpx for the wind MWFRS diaphragm shear',
        'Dividing diaphragm moment by the span L instead of the depth b when computing chord force T = M/b',
        'Mixing psf with metres, or reporting a plf magnitude as N/m (1 plf = 4.4482216152605/0.3048 N/m)',
        'Using the blocked-panel allowable shear or the 4:1 aspect-ratio limit for an unblocked panel diaphragm',
    ],
}

PE_CHECKLIST = [
    'Confirm Risk Category, basic wind speed V in mph, exposure, Kz, Kzt, Kd, and Ke, then compute qz with ASCE 7-22 Eq. 26.10-1',
    'Resolve MWFRS wall pressure to a roof-diaphragm line load with the physical tributary height: w (plf) = p (psf) * h (ft)',
    'Compute the two end reactions R = w*L/2 and the unit shear v = R/b, and compare v with the SDPWS wind allowable for the specified nailing and blocking',
    'Compute the chord force T = w*L^2/(8*b) and design the chord, splices, and connections for both tension and compression',
    'Compute collector force for each wall shorter than the diaphragm depth and verify a continuous drag path into the wall',
    'Check the diaphragm span-to-depth ratio against the SDPWS limit for the actual sheathing and blocking',
    'Treat the roof as flexible unless a rigidity check demonstrates otherwise; do not allocate wind by wall stiffness',
    'Confirm equilibrium: the shear-wall reactions sum to the total wind force on the diaphragm',
    'Keep US customary and SI quantities in one unit system, converting plf to N/m with the exact foot and pound-force definitions',
    'Package diaphragm_results.json inside the required submission.zip with shears, chord force, collector force, and reactions that match these equations',
]


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: float | None = None
    expected: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fail(
    name: str,
    severity: str,
    message: str,
    measured: float | None = None,
    expected: float | None = None,
) -> CheckResult:
    return CheckResult(name, False, severity, message, measured, expected)


def _ok(
    name: str,
    message: str,
    measured: float | None = None,
    expected: float | None = None,
) -> CheckResult:
    return CheckResult(name, True, 'info', message, measured, expected)


def _finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _finalize(checks: list[CheckResult]) -> dict[str, Any]:
    blocking: list[str] = []
    for item in checks:
        if not item.passed and item.message not in blocking:
            blocking.append(item.message)
    serialized = [item.to_dict() for item in checks]
    total = len(serialized)
    if total == 0:
        score = 0.0
    else:
        score = round(sum(1.0 for item in serialized if item['passed']) / total, 4)
    return {
        'passed': total > 0 and not blocking,
        'score_estimate': float(score),
        'checks': serialized,
        'blocking_errors': blocking,
    }


def velocity_pressure_psf(v_mph: float, kz: float, kzt: float, kd: float, ke: float) -> float:
    '''Return qz in psf from ASCE 7-22 Eq. 26.10-1. V must already be in mph.'''
    return ASCE7_QZ_COEFF * kz * kzt * kd * ke * (v_mph ** 2)


def diaphragm_unit_shear_plf(w_plf: float, span_ft: float, depth_ft: float) -> float:
    '''Maximum end unit shear v = w*L/(2*b) in lb/ft.'''
    if span_ft <= 0.0 or depth_ft <= 0.0:
        raise ValueError('span_ft and depth_ft must be positive')
    if w_plf < 0.0:
        raise ValueError('w_plf must be non-negative')
    return (w_plf * span_ft) / (2.0 * depth_ft)


def chord_force_lb(w_plf: float, span_ft: float, depth_ft: float) -> float:
    '''Chord axial force T = w*L**2/(8*b) in lb.'''
    if span_ft <= 0.0 or depth_ft <= 0.0:
        raise ValueError('span_ft and depth_ft must be positive')
    if w_plf < 0.0:
        raise ValueError('w_plf must be non-negative')
    return (w_plf * (span_ft ** 2) / 8.0) / depth_ft


def collector_force_lb(
    v_plf: float,
    depth_ft: float,
    wall_length_ft: float,
    position: str = 'centered',
) -> float:
    '''Collector force in lb for the diaphragm shear that misses the wall.'''
    if depth_ft <= 0.0 or wall_length_ft <= 0.0:
        raise ValueError('depth_ft and wall_length_ft must be positive')
    if wall_length_ft - depth_ft > 1e-9:
        raise ValueError('wall_length_ft cannot exceed diaphragm depth')
    if v_plf < 0.0:
        raise ValueError('v_plf must be non-negative')
    gap = depth_ft - wall_length_ft
    if position == 'centered':
        return v_plf * gap / 2.0
    if position == 'end':
        return v_plf * gap
    raise ValueError('position must be centered or end')


def plf_to_n_per_m(w_plf: float) -> float:
    '''Convert lb/ft to N/m using exact foot and defined pound-force.'''
    if w_plf < 0.0:
        raise ValueError('w_plf must be non-negative')
    return w_plf * LBF_TO_NEWTON / FOOT_TO_METRE


def check_velocity_pressure(
    v_wind: float,
    kz: float,
    kzt: float,
    kd: float,
    ke: float,
    reported_qz_psf: float,
    speed_unit: str = 'mph',
    tol_psf: float = 0.02,
) -> CheckResult:
    name = 'velocity_pressure_asce7'
    unit = speed_unit.strip().lower()
    if unit not in ('mph', 'mi/h', 'miles_per_hour'):
        return _fail(
            name,
            'blocking',
            'ASCE 7-22 Eq. 26.10-1 takes V in mph. The 0.00256 coefficient is refused for any other speed unit.',
            measured=reported_qz_psf,
            expected=None,
        )
    if v_wind <= 0.0 or min(kz, kzt, kd, ke) <= 0.0:
        return _fail(
            name,
            'blocking',
            'Wind speed and the exposure coefficients Kz, Kzt, Kd, and Ke must be positive.',
            measured=reported_qz_psf,
            expected=None,
        )
    if v_wind < ASCE7_MIN_BASIC_WIND_MPH:
        return _fail(
            name,
            'blocking',
            'Basic wind speed below 85 mph is outside the ASCE 7-22 map range and usually means m/s was entered as mph.',
            measured=v_wind,
            expected=ASCE7_MIN_BASIC_WIND_MPH,
        )
    expected = velocity_pressure_psf(v_wind, kz, kzt, kd, ke)
    if abs(reported_qz_psf - expected) > tol_psf:
        return _fail(
            name,
            'major',
            'Reported qz does not match qz = 0.00256*Kz*Kzt*Kd*Ke*V^2 with qz in psf and V in mph.',
            measured=reported_qz_psf,
            expected=expected,
        )
    return _ok(
        name,
        'Velocity pressure matches ASCE 7-22 Eq. 26.10-1.',
        measured=reported_qz_psf,
        expected=expected,
    )


def check_diaphragm_unit_shear(
    w_plf: float,
    span_ft: float,
    depth_ft: float,
    v_allow_plf: float,
    reported_v_plf: float | None = None,
    tol_plf: float = 0.05,
) -> CheckResult:
    name = 'diaphragm_unit_shear'
    if span_ft <= 0.0 or depth_ft <= 0.0 or w_plf < 0.0 or v_allow_plf < 0.0:
        return _fail(
            name,
            'blocking',
            'Span and depth must be positive, and line load and allowable shear must be non-negative.',
            measured=reported_v_plf,
            expected=None,
        )
    demand = diaphragm_unit_shear_plf(w_plf, span_ft, depth_ft)
    if reported_v_plf is not None and abs(reported_v_plf - demand) > tol_plf:
        return _fail(
            name,
            'blocking',
            'Reported unit shear does not match v = w*L/(2*b). Do not divide by the span, and do not omit the one-half factor.',
            measured=reported_v_plf,
            expected=demand,
        )
    if demand > v_allow_plf + tol_plf:
        return _fail(
            name,
            'major',
            'Diaphragm unit shear exceeds the allowable shear.',
            measured=demand,
            expected=v_allow_plf,
        )
    return _ok(
        name,
        'Diaphragm unit shear is within the allowable shear.',
        measured=demand,
        expected=v_allow_plf,
    )


def check_chord_force(
    w_plf: float,
    span_ft: float,
    depth_ft: float,
    chord_capacity_lb: float,
    reported_chord_lb: float | None = None,
    tol_lb: float = 0.5,
) -> CheckResult:
    name = 'chord_force'
    if span_ft <= 0.0 or depth_ft <= 0.0 or w_plf < 0.0 or chord_capacity_lb < 0.0:
        return _fail(
            name,
            'blocking',
            'Span and depth must be positive, and line load and chord capacity must be non-negative.',
            measured=reported_chord_lb,
            expected=None,
        )
    demand = chord_force_lb(w_plf, span_ft, depth_ft)
    if reported_chord_lb is not None and abs(reported_chord_lb - demand) > tol_lb:
        return _fail(
            name,
            'blocking',
            'Chord force does not match T = w*L^2/(8*b). Dividing the moment by the span L instead of the depth b is a fatal trap.',
            measured=reported_chord_lb,
            expected=demand,
        )
    if demand > chord_capacity_lb + tol_lb:
        return _fail(
            name,
            'major',
            'Chord tension and compression demand exceeds chord capacity.',
            measured=demand,
            expected=chord_capacity_lb,
        )
    return _ok(
        name,
        'Chord force is within capacity.',
        measured=demand,
        expected=chord_capacity_lb,
    )


def check_collector_force(
    v_plf: float,
    depth_ft: float,
    wall_length_ft: float,
    collector_capacity_lb: float,
    position: str = 'centered',
    reported_force_lb: float | None = None,
    tol_lb: float = 0.5,
) -> CheckResult:
    name = 'collector_force'
    if collector_capacity_lb < 0.0:
        return _fail(
            name,
            'blocking',
            'Collector capacity must be non-negative.',
            measured=reported_force_lb,
            expected=None,
        )
    try:
        demand = collector_force_lb(v_plf, depth_ft, wall_length_ft, position)
    except ValueError as exc:
        return _fail(name, 'blocking', str(exc), measured=reported_force_lb, expected=None)
    if reported_force_lb is not None and abs(reported_force_lb - demand) > tol_lb:
        return _fail(
            name,
            'blocking',
            'Collector force does not match the diaphragm length that is not directly seated on the shear wall.',
            measured=reported_force_lb,
            expected=demand,
        )
    if demand > collector_capacity_lb + tol_lb:
        return _fail(
            name,
            'major',
            'Collector demand exceeds collector capacity.',
            measured=demand,
            expected=collector_capacity_lb,
        )
    return _ok(
        name,
        'Collector force is within capacity.',
        measured=demand,
        expected=collector_capacity_lb,
    )


def check_diaphragm_aspect_ratio(
    span_ft: float,
    depth_ft: float,
    sheathing: str = 'wsp_blocked',
) -> CheckResult:
    name = 'diaphragm_aspect_ratio'
    if sheathing not in _ASPECT_LIMITS:
        return _fail(
            name,
            'blocking',
            'Unknown sheathing type for the SDPWS diaphragm aspect-ratio table.',
            measured=None,
            expected=None,
        )
    if span_ft <= 0.0 or depth_ft <= 0.0:
        return _fail(
            name,
            'blocking',
            'Span and depth must be positive before an aspect ratio can be checked.',
            measured=None,
            expected=_ASPECT_LIMITS[sheathing],
        )
    ratio = span_ft / depth_ft
    limit = _ASPECT_LIMITS[sheathing]
    if ratio > limit + 1e-9:
        return _fail(
            name,
            'blocking',
            'Span-to-depth ratio exceeds the SDPWS maximum for this sheathing and blocking.',
            measured=ratio,
            expected=limit,
        )
    return _ok(
        name,
        'Diaphragm span-to-depth ratio is within the SDPWS limit.',
        measured=ratio,
        expected=limit,
    )


def check_shear_wall_reaction(
    w_plf: float,
    span_ft: float,
    reported_reaction_lb: float,
    distribution: str = 'flexible_tributary',
    tol_lb: float = 0.5,
) -> CheckResult:
    name = 'shear_wall_reaction'
    if distribution != 'flexible_tributary':
        return _fail(
            name,
            'blocking',
            'A wood roof diaphragm is analyzed as flexible. Distribute wind by tributary width, not by relative wall stiffness.',
            measured=reported_reaction_lb,
            expected=None,
        )
    if w_plf < 0.0 or span_ft <= 0.0:
        return _fail(
            name,
            'blocking',
            'Line load must be non-negative and span must be positive.',
            measured=reported_reaction_lb,
            expected=None,
        )
    expected = w_plf * span_ft / 2.0
    if abs(reported_reaction_lb - expected) > tol_lb:
        return _fail(
            name,
            'major',
            'Each end shear wall receives R = w*L/2. The two reactions must sum to the total wind force w*L.',
            measured=reported_reaction_lb,
            expected=expected,
        )
    return _ok(
        name,
        'End shear-wall reaction matches tributary wind load.',
        measured=reported_reaction_lb,
        expected=expected,
    )


def check_tributary_line_load(
    pressure_psf: float,
    tributary_height_ft: float,
    reported_w_plf: float,
    tol_plf: float = 0.05,
) -> CheckResult:
    name = 'tributary_line_load'
    if pressure_psf < 0.0 or tributary_height_ft <= 0.0:
        return _fail(
            name,
            'blocking',
            'Pressure must be non-negative and tributary height must be positive.',
            measured=reported_w_plf,
            expected=None,
        )
    expected = pressure_psf * tributary_height_ft
    if abs(reported_w_plf - expected) > tol_plf:
        return _fail(
            name,
            'blocking',
            'Line load must be w (plf) = p (psf) * h_trib (ft). Do not divide the foot height by 12.',
            measured=reported_w_plf,
            expected=expected,
        )
    return _ok(
        name,
        'Tributary line load equals pressure times tributary height.',
        measured=reported_w_plf,
        expected=expected,
    )


def check_unit_consistency(w_unit: str, span_unit: str, depth_unit: str) -> CheckResult:
    name = 'unit_consistency'
    w_key = w_unit.strip()
    span_key = span_unit.strip().lower()
    depth_key = depth_unit.strip().lower()
    us = w_key in ('plf', 'lb/ft') and span_key in ('ft', 'feet') and depth_key in ('ft', 'feet')
    si = w_key in ('N/m', 'kN/m') and span_key in ('m', 'meter', 'meters') and depth_key in ('m', 'meter', 'meters')
    if us or si:
        return _ok(
            name,
            'Load and geometry units belong to one measurement system.',
            measured=1.0,
            expected=1.0,
        )
    return _fail(
        name,
        'blocking',
        'Mixed units: diaphragm shear requires plf with feet, or N/m or kN/m with metres.',
        measured=0.0,
        expected=1.0,
    )


def check_plf_to_n_per_m(
    w_plf: float,
    reported_n_per_m: float,
    tol_n_per_m: float = 0.05,
) -> CheckResult:
    name = 'plf_to_n_per_m'
    try:
        expected = plf_to_n_per_m(w_plf)
    except ValueError as exc:
        return _fail(name, 'blocking', str(exc), measured=reported_n_per_m, expected=None)
    if abs(reported_n_per_m - expected) > tol_n_per_m:
        return _fail(
            name,
            'blocking',
            'Unit trap: 1 plf = 4.4482216152605/0.3048 N/m. Do not report a plf magnitude as N/m.',
            measured=reported_n_per_m,
            expected=expected,
        )
    return _ok(
        name,
        'plf to N/m conversion matches the exact foot and pound-force definitions.',
        measured=reported_n_per_m,
        expected=expected,
    )


def check_standard_citation(text: str) -> CheckResult:
    name = 'governing_standard_citation'
    if not isinstance(text, str):
        return _fail(
            name,
            'blocking',
            'governing_standard must be a string citing ASCE 7.',
            measured=0.0,
            expected=1.0,
        )
    if 'ASCE' in text.upper() and '7' in text:
        return _ok(name, 'Submission cites ASCE 7.', measured=1.0, expected=1.0)
    return _fail(
        name,
        'blocking',
        'Wind diaphragm design must cite ASCE 7.',
        measured=0.0,
        expected=1.0,
    )


def _resolve_submission(root: Path) -> Path | None:
    relative = TASK_SPEC['deliverables'][0].lstrip('/')
    candidates = (
        root / relative,
        root / 'output' / 'submission.zip',
        root / 'submission.zip',
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def verify_deliverables(root_dir: str | Path, final_message: str = '') -> dict[str, Any]:
    '''Verify the task ZIP and the equilibrium of the diaphragm numbers inside it.

    final_message is accepted for harness compatibility and is not graded.
    '''
    if final_message:
        pass
    root = Path(root_dir)
    path = _resolve_submission(root)
    if path is None:
        return _finalize([
            _fail(
                'deliverable_exists',
                'blocking',
                'Required submission.zip was not found under the task deliverable path, output/submission.zip, or submission.zip.',
            )
        ])
    size = float(path.stat().st_size)
    checks: list[CheckResult] = [
        _ok(
            'deliverable_exists',
            'Found submission archive.',
            measured=size,
            expected=size,
        )
    ]
    if size <= 0.0 or not zipfile.is_zipfile(path):
        checks.append(
            _fail(
                'archive_readable',
                'blocking',
                'submission.zip is empty or is not a valid ZIP archive.',
                measured=size,
                expected=1.0,
            )
        )
        return _finalize(checks)
    try:
        with zipfile.ZipFile(path, 'r') as archive:
            names = archive.namelist()
            if 'diaphragm_results.json' not in names:
                checks.append(
                    _fail(
                        'archive_readable',
                        'blocking',
                        'ZIP is missing root member diaphragm_results.json.',
                        measured=float(len(names)),
                        expected=1.0,
                    )
                )
                return _finalize(checks)
            raw = archive.read('diaphragm_results.json')
    except (zipfile.BadZipFile, OSError) as exc:
        checks.append(
            _fail(
                'archive_readable',
                'blocking',
                'Could not read submission.zip: ' + str(exc),
                measured=0.0,
                expected=1.0,
            )
        )
        return _finalize(checks)
    checks.append(
        _ok(
            'archive_readable',
            'submission.zip contains diaphragm_results.json.',
            measured=1.0,
            expected=1.0,
        )
    )
    try:
        data = json.loads(raw.decode('utf-8'))
    except (UnicodeError, json.JSONDecodeError):
        checks.append(
            _fail(
                'results_schema',
                'blocking',
                'diaphragm_results.json is not valid UTF-8 JSON.',
                measured=0.0,
                expected=1.0,
            )
        )
        return _finalize(checks)
    if not isinstance(data, dict):
        checks.append(
            _fail(
                'results_schema',
                'blocking',
                'diaphragm_results.json must be a JSON object.',
                measured=0.0,
                expected=1.0,
            )
        )
        return _finalize(checks)
    missing = [key for key in _REQUIRED_RESULT_KEYS if key not in data]
    if missing:
        checks.append(
            _fail(
                'results_schema',
                'blocking',
                'diaphragm_results.json is missing keys: ' + ', '.join(missing),
                measured=float(len(missing)),
                expected=0.0,
            )
        )
        return _finalize(checks)
    numeric_keys = [key for key in _REQUIRED_RESULT_KEYS if key != 'governing_standard']
    if not all(_finite_number(data[key]) for key in numeric_keys):
        checks.append(
            _fail(
                'results_schema',
                'blocking',
                'Shear and geometry fields must be finite numbers.',
                measured=0.0,
                expected=1.0,
            )
        )
        return _finalize(checks)
    w_plf = float(data['line_load_plf'])
    span_ft = float(data['span_ft'])
    depth_ft = float(data['depth_ft'])
    wall_length_ft = float(data['wall_length_ft'])
    unit_shear = float(data['unit_shear_plf'])
    chord = float(data['chord_force_lb'])
    collector = float(data['collector_force_lb'])
    reaction = float(data['shear_wall_reaction_lb'])
    checks.append(
        check_diaphragm_unit_shear(
            w_plf,
            span_ft,
            depth_ft,
            max(unit_shear, 0.0),
            reported_v_plf=unit_shear,
        )
    )
    checks.append(
        check_chord_force(
            w_plf,
            span_ft,
            depth_ft,
            max(chord, 0.0),
            reported_chord_lb=chord,
        )
    )
    checks.append(
        check_collector_force(
            unit_shear,
            depth_ft,
            wall_length_ft,
            max(collector, 0.0),
            'centered',
            reported_force_lb=collector,
        )
    )
    checks.append(check_shear_wall_reaction(w_plf, span_ft, reaction, 'flexible_tributary'))
    checks.append(check_diaphragm_aspect_ratio(span_ft, depth_ft, 'wsp_blocked'))
    checks.append(check_standard_citation(data['governing_standard']))
    return _finalize(checks)
