# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# US customary unless a symbol says otherwise.
# Soil: 2.0 ft3 per ft2 of mature crown area, area = pi * (diameter_ft / 2)^2.
# SSD (ft): 1.47*V*t + V^2 / (30 * (a/g + G)), V mph, t s, a ft/s^2, g = 32.2 ft/s^2.
# ISD (ft): 1.47 * V_major * t_g. Passenger-car left turn from stop uses t_g = 7.5 s.
# PAR: 4.0 ft clear width and 80 in vertical clearance.
# Planting soil: 75-85% ASTM D698 and moisture within 3 points of optimum.
# Sidewalk subgrade: >=95% ASTM D1557.

MIN_PAR_CLEAR_FT = 4.0
MIN_HEADROOM_IN = 80.0
MAX_PLAUSIBLE_SIDEWALK_FT = 20.0
SOIL_FT3_PER_FT2 = 2.0
PLANTING_PROCTOR_MIN = 75.0
PLANTING_PROCTOR_MAX = 85.0
SUBGRADE_PROCTOR_MIN = 95.0
MOISTURE_WINDOW_POINTS = 3.0
MOISTURE_FRACTION_TRAP_MAX = 1.5
AASHTO_G_FT_S2 = 32.2
AASHTO_DECEL_FT_S2 = 11.2
AASHTO_T_PR_S = 2.5
AASHTO_TG_LEFT_S = 7.5
AASHTO_DECISION_SETBACK_FT = 14.5
ZONE_SUM_TOL_FT = 0.05
CY_MISLABEL_REL_TOL = 0.02

_M3_TO_FT3 = (1.0 / 0.3048) ** 3
_VOLUME_FACTORS = {
    'ft3': 1.0,
    'cuft': 1.0,
    'cubicfeet': 1.0,
    'cf': 1.0,
    'feet3': 1.0,
    'cy': 27.0,
    'yd3': 27.0,
    'cuyd': 27.0,
    'cubicyards': 27.0,
    'cubicyard': 27.0,
    'm3': _M3_TO_FT3,
    'cum': _M3_TO_FT3,
    'cubicmeters': _M3_TO_FT3,
    'cubicmeter': _M3_TO_FT3,
}
_FT3_UNITS = {'ft3', 'cuft', 'cubicfeet', 'cf', 'feet3'}

TASK_SPEC = {
    'id': 'landscape-sheet-revision',
    'title': 'Street-tree revision worked into a landscape resubmittal',
    'domain': 'Civil engineering',
    'grading': 'rubric',
    'deliverables': ['/app/files/'],
    'governing_standards': [
        'AASHTO A Policy on Geometric Design of Highways and Streets (Green Book), 7th Edition (2018): stopping sight distance and Case B1 intersection sight distance',
        'U.S. Access Board Public Right-of-Way Accessibility Guidelines (PROWAG): 48-inch minimum pedestrian access route clear width and 80-inch minimum vertical clearance',
        'ASTM D698 Standard Test Methods for Laboratory Compaction Characteristics of Soil Using Standard Effort (Standard Proctor)',
        'ASTM D1557 Standard Test Methods for Laboratory Compaction Characteristics of Soil Using Modified Effort (Modified Proctor)',
        'ANSI A300 Tree Care Standards (planting practice, root collar at grade, and soil management)',
        'ANSI Z60.1 American Standard for Nursery Stock (caliper, root-ball, and crown measurement conventions)',
    ],
    'fatal_traps': [
        'Soil volume entered in cubic yards or cubic meters but compared with the 2 ft3 per ft2 crown criterion without converting (1 cy = 27 ft3; 1 m3 = (1/0.3048)^3 ft3).',
        'Crown span treated as a radius when the sheet dimension is a diameter, or the reverse. Area is pi*(D/2)^2, so reading diameter as radius overstates area and required soil volume by 4x.',
        'Root-zone planting soil compacted to structural sidewalk density (>=95% ASTM D1557 modified Proctor) instead of the 75-85% ASTM D698 standard Proctor window.',
        'Planting moisture entered as a decimal fraction (0.18) rather than percent of dry weight (18), or placed outside plus or minus 3 percentage points of ASTM D698 optimum moisture.',
        'Revised street tree left inside the AASHTO Case B1 sight triangle, where a point (x, y) is inside when x/ISD + y/14.5 ft < 1 and ISD = 1.47*V*t_g.',
        'Tree pit, grate, or guard wider than the furnishing zone so the pedestrian access route drops below 48 inches, or branching left below 80 inches of headroom.',
        'Sidewalk width recorded in inches but labeled as feet (for example 60 instead of 5), which hides a PROWAG failure and breaks the zone sum.',
        'Shared structural-soil trench volume credited in full to every tree instead of divided by trees_sharing.',
        'Resubmittal ZIP empty or corrupt, landscape_revision.json missing soil volume, zone widths, sight coordinates, or Proctor values, or final_message lacking a quantitative conclusion.',
    ],
}

REQUIRED_TREE_KEYS = [
    'id',
    'species',
    'crown_diameter_ft',
    'soil_volume',
    'soil_volume_unit',
    'trees_sharing',
    'sidewalk_width_ft',
    'furnishing_zone_ft',
    'par_clear_width_ft',
    'frontage_zone_ft',
    'tree_pit_width_ft',
    'overhead_clearance_in',
    'major_street_speed_mph',
    'time_gap_s',
    'decision_setback_ft',
    'tree_x_ft',
    'tree_y_ft',
    'planting_soil_percent',
    'planting_soil_reference',
    'planting_moisture_percent',
    'planting_optimum_moisture_percent',
    'subgrade_percent',
    'subgrade_reference',
]

_FLOAT_KEYS = [
    'crown_diameter_ft',
    'soil_volume',
    'sidewalk_width_ft',
    'furnishing_zone_ft',
    'par_clear_width_ft',
    'frontage_zone_ft',
    'tree_pit_width_ft',
    'overhead_clearance_in',
    'major_street_speed_mph',
    'time_gap_s',
    'decision_setback_ft',
    'tree_x_ft',
    'tree_y_ft',
    'planting_soil_percent',
    'planting_moisture_percent',
    'planting_optimum_moisture_percent',
    'subgrade_percent',
]


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: Optional[float]
    expected: Optional[float]

    def as_dict(self) -> dict:
        return {
            'name': self.name,
            'passed': self.passed,
            'severity': self.severity,
            'message': self.message,
            'measured': self.measured,
            'expected': self.expected,
        }


def _result(name: str, passed: bool, message: str, measured: Optional[float], expected: Optional[float]) -> CheckResult:
    return CheckResult(
        name=name,
        passed=passed,
        severity='info' if passed else 'blocking',
        message=message,
        measured=measured,
        expected=expected,
    )


def _is_finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _norm_unit(unit: str) -> str:
    return unit.strip().lower().replace(' ', '').replace('_', '').replace('.', '').replace('^', '')


def _proctor_family(reference: str) -> str:
    if not isinstance(reference, str) or not reference.strip():
        return 'unknown'
    token = reference.upper().replace(' ', '').replace('_', '').replace('-', '')
    modified = ('D1557' in token) or ('MODIFIEDPROCTOR' in token)
    standard = ('D698' in token) or ('STANDARDPROCTOR' in token)
    if modified and standard:
        return 'ambiguous'
    if modified:
        return 'modified'
    if standard:
        return 'standard'
    return 'unknown'


def crown_area_ft2(span_ft: float, span_kind: str = 'diameter') -> float:
    """Crown projection area in ft2. span_kind is diameter (default) or radius, in feet."""
    if not _is_finite(span_ft) or span_ft <= 0:
        raise ValueError('crown span must be positive feet')
    if not isinstance(span_kind, str):
        raise ValueError('span_kind must be diameter or radius')
    kind = span_kind.strip().lower()
    if kind == 'diameter':
        radius = float(span_ft) / 2.0
    elif kind == 'radius':
        radius = float(span_ft)
    else:
        raise ValueError('span_kind must be diameter or radius')
    return math.pi * radius * radius


def required_soil_volume_ft3(crown_diameter_ft: float, factor_ft3_per_ft2: float = SOIL_FT3_PER_FT2) -> float:
    """Required rooting soil in ft3. crown_diameter_ft is a diameter, not a radius."""
    if not _is_finite(crown_diameter_ft) or crown_diameter_ft <= 0:
        raise ValueError('crown_diameter_ft must be a positive diameter in feet')
    if not _is_finite(factor_ft3_per_ft2) or factor_ft3_per_ft2 <= 0:
        raise ValueError('soil volume factor must be positive')
    return float(factor_ft3_per_ft2) * crown_area_ft2(crown_diameter_ft, 'diameter')


def convert_volume_to_ft3(value: float, unit: str) -> float:
    """Convert a soil volume to cubic feet. 1 cy = 27 ft3. 1 m3 = (1/0.3048)^3 ft3."""
    if not _is_finite(value):
        raise ValueError('soil volume must be finite numeric')
    if value < 0:
        raise ValueError('soil volume cannot be negative')
    if not isinstance(unit, str):
        raise ValueError('unsupported soil volume unit: ' + str(unit))
    key = _norm_unit(unit)
    if key not in _VOLUME_FACTORS:
        raise ValueError('unsupported soil volume unit: ' + str(unit))
    return float(value) * _VOLUME_FACTORS[key]


def check_soil_volume(
    crown_diameter_ft: float,
    reported_volume: float,
    unit: str = 'ft3',
    trees_sharing: int = 1,
    factor_ft3_per_ft2: float = SOIL_FT3_PER_FT2,
) -> CheckResult:
    """Per-tree soil must meet 2 ft3 per ft2 of crown area after unit conversion and sharing."""
    if isinstance(trees_sharing, bool) or not isinstance(trees_sharing, int) or trees_sharing < 1:
        raise ValueError('trees_sharing must be an integer >= 1')
    total_ft3 = convert_volume_to_ft3(reported_volume, unit)
    per_tree = total_ft3 / float(trees_sharing)
    required = required_soil_volume_ft3(crown_diameter_ft, factor_ft3_per_ft2)
    passed = per_tree + 1e-6 >= required
    message = (
        'Per-tree soil is %.3f ft3 and required soil is %.3f ft3 '
        'at %.1f ft3 per ft2 of crown area using diameter.'
        % (per_tree, required, factor_ft3_per_ft2)
    )
    four = 4.0 * required
    if four > 0.0 and abs(per_tree - four) / four <= CY_MISLABEL_REL_TOL:
        passed = False
        message = 'Soil volume matches crown area computed with diameter read as radius (4x).'
    return _result('urban_soil_volume', passed, message, per_tree, required)


def detect_cubic_yard_mislabel(
    crown_diameter_ft: float,
    reported_volume: float,
    unit: str = 'ft3',
    trees_sharing: int = 1,
) -> CheckResult:
    """Flag a ft3 label whose value matches the required volume only if read as cubic yards, or non-ft3 label carrying a ft3 value."""
    if isinstance(trees_sharing, bool) or not isinstance(trees_sharing, int) or trees_sharing < 1:
        raise ValueError('trees_sharing must be an integer >= 1')
    if not _is_finite(reported_volume):
        raise ValueError('soil volume must be finite numeric')
    if not isinstance(unit, str):
        raise ValueError('unsupported soil volume unit: ' + str(unit))
    key = _norm_unit(unit)
    if key not in _VOLUME_FACTORS:
        raise ValueError('unsupported soil volume unit: ' + str(unit))
    required_total = required_soil_volume_ft3(crown_diameter_ft) * float(trees_sharing)
    mislabel = False
    message = 'No cubic-yard-as-cubic-feet mislabel detected.'
    if key in _FT3_UNITS and reported_volume < required_total - 1e-6:
        as_cubic_yards = float(reported_volume) * 27.0
        as_cubic_meters = float(reported_volume) * _M3_TO_FT3
        if abs(as_cubic_yards - required_total) / required_total <= CY_MISLABEL_REL_TOL:
            mislabel = True
            message = 'Reported ft3 value matches the required soil volume only if it is actually cubic yards (x27).'
        elif abs(as_cubic_meters - required_total) / required_total <= CY_MISLABEL_REL_TOL:
            mislabel = True
            message = 'Reported ft3 value matches the required soil volume only if it is actually cubic meters.'
    elif key not in _FT3_UNITS and required_total > 0.0:
        if abs(float(reported_volume) - required_total) / required_total <= CY_MISLABEL_REL_TOL:
            mislabel = True
            message = 'Volume number matches required ft3 but the unit is not ft3.'
    return _result('cubic_yard_mislabel', not mislabel, message, float(reported_volume), required_total)


def check_sidewalk_dimension_units(sidewalk_width_ft: float) -> CheckResult:
    """Local streetscape sidewalks are at most 20 ft. Larger values are inches labeled as feet."""
    if not _is_finite(sidewalk_width_ft):
        return _result(
            'sidewalk_dimension_units',
            False,
            'Sidewalk width must be a finite number in feet.',
            None,
            MAX_PLAUSIBLE_SIDEWALK_FT,
        )
    if sidewalk_width_ft <= 0:
        return _result(
            'sidewalk_dimension_units',
            False,
            'Sidewalk width must be a positive width in feet.',
            float(sidewalk_width_ft),
            MAX_PLAUSIBLE_SIDEWALK_FT,
        )
    if sidewalk_width_ft > MAX_PLAUSIBLE_SIDEWALK_FT:
        return _result(
            'sidewalk_dimension_units',
            False,
            'Sidewalk width exceeds 20 ft. Inches were likely entered with a feet label.',
            float(sidewalk_width_ft),
            MAX_PLAUSIBLE_SIDEWALK_FT,
        )
    return _result(
        'sidewalk_dimension_units',
        True,
        'Sidewalk width is inside the plausible feet range.',
        float(sidewalk_width_ft),
        MAX_PLAUSIBLE_SIDEWALK_FT,
    )


def check_streetscape_section(
    sidewalk_width_ft: float,
    furnishing_zone_ft: float,
    par_clear_width_ft: float,
    frontage_zone_ft: float,
    tree_pit_width_ft: float,
    overhead_clearance_in: float,
) -> CheckResult:
    """Furnishing + PAR + frontage = sidewalk. Pit stays in the furnishing zone. PAR >= 4 ft. Headroom >= 80 in."""
    dims = (
        sidewalk_width_ft,
        furnishing_zone_ft,
        par_clear_width_ft,
        frontage_zone_ft,
        tree_pit_width_ft,
        overhead_clearance_in,
    )
    if not all(_is_finite(item) for item in dims):
        return _result(
            'streetscape_par_section',
            False,
            'Streetscape dimensions must be finite numbers.',
            None,
            MIN_PAR_CLEAR_FT,
        )
    if any(item < 0 for item in dims) or sidewalk_width_ft == 0:
        return _result(
            'streetscape_par_section',
            False,
            'Streetscape dimensions must be non-negative and sidewalk width must be positive.',
            float(par_clear_width_ft),
            MIN_PAR_CLEAR_FT,
        )
    zone_sum = furnishing_zone_ft + par_clear_width_ft + frontage_zone_ft
    if abs(zone_sum - sidewalk_width_ft) > ZONE_SUM_TOL_FT:
        return _result(
            'streetscape_par_section',
            False,
            'Furnishing zone, PAR, and frontage zone do not sum to the sidewalk width.',
            zone_sum,
            float(sidewalk_width_ft),
        )
    if tree_pit_width_ft - furnishing_zone_ft > 1e-9:
        return _result(
            'streetscape_par_section',
            False,
            'Tree pit is wider than the furnishing zone and encroaches on the pedestrian access route.',
            float(tree_pit_width_ft),
            float(furnishing_zone_ft),
        )
    if par_clear_width_ft + 1e-9 < MIN_PAR_CLEAR_FT:
        return _result(
            'streetscape_par_section',
            False,
            'Pedestrian access route is below the 4.0 ft (48 in) PROWAG minimum.',
            float(par_clear_width_ft),
            MIN_PAR_CLEAR_FT,
        )
    if overhead_clearance_in + 1e-9 < MIN_HEADROOM_IN:
        return _result(
            'streetscape_par_section',
            False,
            'Overhead clearance is below the 80 in PROWAG headroom minimum.',
            float(overhead_clearance_in),
            MIN_HEADROOM_IN,
        )
    return _result(
        'streetscape_par_section',
        True,
        'Streetscape section keeps a 4.0 ft PAR, 80 in headroom, and the pit in the furnishing zone.',
        float(par_clear_width_ft),
        MIN_PAR_CLEAR_FT,
    )


def stopping_sight_distance_ft(
    speed_mph: float,
    grade: float = 0.0,
    t_pr_s: float = AASHTO_T_PR_S,
    a_ft_s2: float = AASHTO_DECEL_FT_S2,
) -> float:
    """AASHTO stopping sight distance in feet. Upgrade grade is positive."""
    if not all(_is_finite(v) for v in (speed_mph, grade, t_pr_s, a_ft_s2)):
        raise ValueError('stopping sight distance inputs must be finite')
    if speed_mph <= 0 or t_pr_s <= 0 or a_ft_s2 <= 0:
        raise ValueError('speed, reaction time, and deceleration must be positive')
    coef = (float(a_ft_s2) / AASHTO_G_FT_S2) + float(grade)
    if coef <= 0:
        raise ValueError('downgrade is steeper than the braking term can overcome')
    return 1.47 * float(speed_mph) * float(t_pr_s) + (float(speed_mph) ** 2) / (30.0 * coef)


def intersection_sight_distance_ft(speed_mph: float, time_gap_s: float = AASHTO_TG_LEFT_S) -> float:
    """AASHTO Case B1 intersection sight distance in feet. ISD = 1.47 * V_mph * t_g."""
    if not _is_finite(speed_mph) or not _is_finite(time_gap_s):
        raise ValueError('major-street speed and time gap must be finite')
    if speed_mph <= 0 or time_gap_s <= 0:
        raise ValueError('major-street speed and time gap must be positive')
    return 1.47 * float(speed_mph) * float(time_gap_s)


def check_sight_triangle(
    speed_mph: float,
    tree_x_ft: float,
    tree_y_ft: float,
    time_gap_s: float = AASHTO_TG_LEFT_S,
    decision_setback_ft: float = AASHTO_DECISION_SETBACK_FT,
) -> CheckResult:
    """Pass when the trunk center is outside or on the sight-triangle hypotenuse.

    x_ft is distance from the minor-road edge, measured along the major road.
    y_ft is distance from the major-road edge, measured along the minor road.
    Inside when x/ISD + y/decision_setback < 1.
    """
    if not all(_is_finite(v) for v in (speed_mph, tree_x_ft, tree_y_ft, time_gap_s, decision_setback_ft)):
        return _result(
            'aashto_intersection_sight_triangle',
            False,
            'Sight triangle inputs must be finite numbers.',
            None,
            1.0,
        )
    if decision_setback_ft <= 0:
        raise ValueError('decision setback must be positive feet')
    if tree_x_ft < 0 or tree_y_ft < 0:
        raise ValueError('tree sight coordinates must be >= 0 ft')
    if abs(float(time_gap_s) - AASHTO_TG_LEFT_S) > 1e-6:
        return _result(
            'aashto_intersection_sight_triangle',
            False,
            'Case B1 left-turn time gap must be 7.5 s.',
            float(time_gap_s),
            AASHTO_TG_LEFT_S,
        )
    if abs(float(decision_setback_ft) - AASHTO_DECISION_SETBACK_FT) > 1e-6:
        return _result(
            'aashto_intersection_sight_triangle',
            False,
            'Case B1 decision setback must be 14.5 ft.',
            float(decision_setback_ft),
            AASHTO_DECISION_SETBACK_FT,
        )
    isd = intersection_sight_distance_ft(speed_mph, time_gap_s)
    ratio = float(tree_x_ft) / isd + float(tree_y_ft) / float(decision_setback_ft)
    passed = ratio + 1e-9 >= 1.0
    if passed:
        message = 'Tree center is outside or on the AASHTO Case B1 sight triangle.'
    else:
        message = 'Tree center is inside the AASHTO Case B1 sight triangle and must be relocated.'
    return _result('aashto_intersection_sight_triangle', passed, message, ratio, 1.0)


def check_planting_soil_compaction(percent: float, reference: str) -> CheckResult:
    """Root-zone acceptance is 75-85% of ASTM D698 standard Proctor, inclusive."""
    if not _is_finite(percent):
        return _result(
            'planting_soil_proctor_window',
            False,
            'Planting soil compaction percent must be a finite number.',
            None,
            80.0,
        )
    family = _proctor_family(reference)
    in_window = (percent + 1e-9 >= PLANTING_PROCTOR_MIN) and (percent - 1e-9 <= PLANTING_PROCTOR_MAX)
    passed = family == 'standard' and in_window
    if family != 'standard':
        message = 'Planting soil must reference ASTM D698 standard Proctor, not modified Proctor or an unknown test.'
    elif not in_window:
        message = 'Planting soil compaction is outside 75-85% of ASTM D698.'
    else:
        message = 'Planting soil compaction is inside 75-85% of ASTM D698.'
    return _result('planting_soil_proctor_window', passed, message, float(percent), 80.0)


def check_planting_moisture(
    moisture_percent: float,
    optimum_moisture_percent: float,
    window_percent: float = MOISTURE_WINDOW_POINTS,
) -> CheckResult:
    """Moisture is percent of dry weight and must sit within window_percent of optimum."""
    if not _is_finite(window_percent) or window_percent < 0:
        raise ValueError('moisture window cannot be negative')
    if not _is_finite(moisture_percent) or not _is_finite(optimum_moisture_percent):
        return _result(
            'planting_soil_moisture_window',
            False,
            'Moisture values must be finite numbers.',
            None,
            None,
        )
    fraction_trap = (
        moisture_percent <= MOISTURE_FRACTION_TRAP_MAX or optimum_moisture_percent <= MOISTURE_FRACTION_TRAP_MAX
    )
    if fraction_trap:
        return _result(
            'planting_soil_moisture_window',
            False,
            'Moisture looks like a decimal fraction. Use percent of dry weight, such as 18, not 0.18.',
            float(moisture_percent),
            float(optimum_moisture_percent),
        )
    low = optimum_moisture_percent - window_percent
    high = optimum_moisture_percent + window_percent
    passed = (moisture_percent + 1e-9 >= low) and (moisture_percent - 1e-9 <= high)
    if passed:
        message = 'Planting moisture is within the optimum moisture window.'
    else:
        message = 'Planting moisture is outside plus or minus 3 percentage points of optimum.'
    return _result('planting_soil_moisture_window', passed, message, float(moisture_percent), float(optimum_moisture_percent))


def check_sidewalk_subgrade(percent: float, reference: str) -> CheckResult:
    """Sidewalk subgrade must be at least 95% of ASTM D1557 modified Proctor."""
    if not _is_finite(percent):
        return _result(
            'sidewalk_subgrade_modified_proctor',
            False,
            'Sidewalk subgrade compaction percent must be a finite number.',
            None,
            SUBGRADE_PROCTOR_MIN,
        )
    family = _proctor_family(reference)
    passed = family == 'modified' and (percent + 1e-9 >= SUBGRADE_PROCTOR_MIN)
    if family != 'modified':
        message = 'Sidewalk subgrade must reference ASTM D1557 modified Proctor.'
    elif percent + 1e-9 < SUBGRADE_PROCTOR_MIN:
        message = 'Sidewalk subgrade is below 95% of ASTM D1557.'
    else:
        message = 'Sidewalk subgrade meets 95% of ASTM D1557.'
    return _result('sidewalk_subgrade_modified_proctor', passed, message, float(percent), SUBGRADE_PROCTOR_MIN)


def _as_float(value: object, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(key)
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        raise TypeError(key)
    return number


def _load_packets(root: Path) -> tuple[list[dict], list[str]]:
    packets: list[dict] = []
    errors: list[str] = []
    if not root.exists() or not root.is_dir():
        return [], ['deliverable directory does not exist']
    for json_path in sorted(root.rglob('*.json')):
        try:
            data = json.loads(json_path.read_text(encoding='utf-8'))
        except json.JSONDecodeError:
            errors.append('corrupt json: ' + json_path.name)
            continue
        except OSError:
            errors.append('corrupt json: ' + json_path.name)
            continue
        if isinstance(data, dict) and 'trees' in data:
            packets.append(data)
    for zip_path in sorted(root.rglob('*.zip')):
        try:
            with zipfile.ZipFile(zip_path, 'r') as archive:
                bad_member = archive.testzip()
                if bad_member is not None:
                    errors.append('corrupt archive member: ' + bad_member)
                    continue
                names = [name for name in archive.namelist() if name and not name.endswith('/')]
                if not names:
                    errors.append('empty archive: ' + zip_path.name)
                    continue
                found_packet = False
                for name in names:
                    if not name.lower().endswith('.json'):
                        continue
                    try:
                        payload = archive.read(name).decode('utf-8')
                        data = json.loads(payload)
                    except (json.JSONDecodeError, UnicodeDecodeError, KeyError):
                        errors.append('corrupt json: ' + name)
                        continue
                    if isinstance(data, dict) and 'trees' in data:
                        packets.append(data)
                        found_packet = True
                if not found_packet:
                    errors.append('archive missing landscape revision json: ' + zip_path.name)
        except zipfile.BadZipFile:
            errors.append('corrupt archive: ' + zip_path.name)
        except OSError:
            errors.append('corrupt archive: ' + zip_path.name)
    return packets, errors


def _evaluate_tree(tree: object, index: int, add) -> None:
    prefix = 'tree[%d] ' % index
    if not isinstance(tree, dict):
        add(_result('revision_schema', False, prefix + 'entry is not an object', None, None))
        return
    missing = [key for key in REQUIRED_TREE_KEYS if key not in tree]
    if missing:
        add(_result('revision_schema', False, prefix + 'missing required fields: ' + ', '.join(missing), None, None))
        return
    if not isinstance(tree['id'], str) or not tree['id'].strip():
        add(_result('revision_schema', False, prefix + 'id is empty', None, None))
        return
    if not isinstance(tree['species'], str) or not tree['species'].strip():
        add(_result('revision_schema', False, prefix + 'species is empty', None, None))
        return
    if not isinstance(tree['soil_volume_unit'], str):
        add(_result('revision_schema', False, prefix + 'soil_volume_unit is not text', None, None))
        return
    if not isinstance(tree['planting_soil_reference'], str) or not isinstance(tree['subgrade_reference'], str):
        add(_result('revision_schema', False, prefix + 'Proctor reference is not text', None, None))
        return
    sharing = tree['trees_sharing']
    if isinstance(sharing, bool) or not isinstance(sharing, int) or sharing < 1:
        add(_result('revision_schema', False, prefix + 'trees_sharing must be an integer >= 1', None, None))
        return
    try:
        nums = {key: _as_float(tree[key], key) for key in _FLOAT_KEYS}
    except TypeError as exc:
        add(_result('revision_schema', False, prefix + 'non-numeric field: ' + str(exc), None, None))
        return
    add(check_sidewalk_dimension_units(nums['sidewalk_width_ft']))
    try:
        soil_result = check_soil_volume(
            nums['crown_diameter_ft'],
            nums['soil_volume'],
            unit=tree['soil_volume_unit'],
            trees_sharing=sharing,
        )
        trap_result = detect_cubic_yard_mislabel(
            nums['crown_diameter_ft'],
            nums['soil_volume'],
            unit=tree['soil_volume_unit'],
            trees_sharing=sharing,
        )
    except ValueError as exc:
        add(_result('urban_soil_volume', False, prefix + str(exc), None, None))
    else:
        add(soil_result)
        add(trap_result)
    add(
        check_streetscape_section(
            nums['sidewalk_width_ft'],
            nums['furnishing_zone_ft'],
            nums['par_clear_width_ft'],
            nums['frontage_zone_ft'],
            nums['tree_pit_width_ft'],
            nums['overhead_clearance_in'],
        )
    )
    try:
        add(
            check_sight_triangle(
                nums['major_street_speed_mph'],
                nums['tree_x_ft'],
                nums['tree_y_ft'],
                time_gap_s=nums['time_gap_s'],
                decision_setback_ft=nums['decision_setback_ft'],
            )
        )
    except ValueError as exc:
        add(_result('aashto_intersection_sight_triangle', False, prefix + str(exc), None, None))
    add(check_planting_soil_compaction(nums['planting_soil_percent'], tree['planting_soil_reference']))
    try:
        add(check_planting_moisture(nums['planting_moisture_percent'], nums['planting_optimum_moisture_percent']))
    except ValueError as exc:
        add(_result('planting_soil_moisture_window', False, prefix + str(exc), None, None))
    add(check_sidewalk_subgrade(nums['subgrade_percent'], tree['subgrade_reference']))


def _evaluate_packet(packet: dict, add) -> None:
    trees = packet.get('trees')
    if not isinstance(trees, list):
        add(_result('revision_schema', False, 'revision packet missing trees list', None, None))
        return
    if len(trees) == 0:
        add(_result('revision_schema', False, 'trees array is empty', None, None))
        return
    for index, tree in enumerate(trees):
        _evaluate_tree(tree, index, add)


def verify_deliverables(root_dir: str | Path, final_message: str = '') -> dict:
    """Validate a landscape resubmittal directory or ZIP against TASK_SPEC deliverables."""
    checks: list[dict] = []
    blocking: list[str] = []

    def add(result: CheckResult) -> None:
        checks.append(result.as_dict())
        if not result.passed and result.severity == 'blocking':
            blocking.append(result.message)

    text = '' if final_message is None else str(final_message)
    if not text.strip():
        add(_result('final_message', False, 'final_message is empty; a quantitative resubmittal conclusion is required', None, None))
    elif not any(ch.isdigit() for ch in text):
        add(_result('final_message', False, 'final_message missing a quantitative value', None, None))
    else:
        add(_result('final_message', True, 'final_message includes a quantitative conclusion', None, None))

    packets, errors = _load_packets(Path(root_dir))
    for err in errors:
        add(_result('deliverable_package', False, err, None, None))
    if packets:
        for packet in packets:
            _evaluate_packet(packet, add)
    elif not errors:
        add(_result('deliverable_package', False, 'no landscape revision packet found', None, None))

    if checks and all(item['passed'] for item in checks):
        score = 100.0
    elif checks:
        score = 100.0 * float(sum(1 for item in checks if item['passed'])) / float(len(checks))
    else:
        score = 0.0
    passed = bool(checks) and all(item['passed'] for item in checks) and not blocking
    return {
        'passed': passed,
        'score_estimate': score,
        'checks': checks,
        'blocking_errors': blocking,
    }
