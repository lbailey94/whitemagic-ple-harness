# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

'''Verification of a revised shoring design ahead of an excavation.

US Customary (default): ft, psf, pcf, lb, kip, ksi, psi, in.
SI, only when unit_system is si: m, kPa, kN/m3, kN, MPa, mm2.

Cantilever embedment is a toe-moment balance for dry homogeneous cohesionless
soil: Ka*(H+D)**3 = (Kp/FS)*D**3. Active and passive resultants are triangular,
moments are taken about the toe, and gamma cancels. That mechanism is a
preliminary screen. It is not a seepage analysis and it does not model the
passive reaction below the true pivot.
'''

from __future__ import annotations

import json
import math
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


TASK_SPEC: dict[str, Any] = {
    'id': 'shoring-design-verification',
    'title': 'Verification of a revised shoring design ahead of an excavation',
    'domain': 'Civil engineering',
    'grading': 'rubric',
    'deliverables': ['/filesystem/', '/app/output/', '/app/tools/.apps_data/'],
    'governing_standards': [
        'OSHA 29 CFR 1926 Subpart P (1926.650-1926.652) Appendices A, B, and C',
        'USACE EM 1110-2-2504 Design of Sheet Pile Walls',
        'NAVFAC DM 7.02 Foundations and Earth Structures',
        'UFC 3-220-01 Geotechnical Engineering',
        'AISC 360-22 Specification for Structural Steel Buildings',
        'ASCE/SEI 7-22 Minimum Design Loads and Associated Criteria',
        'ASTM D2487-17 Classification of Soils for Engineering Purposes',
        'FHWA-IF-99-015 GEC No. 4 Ground Anchors and Anchored Systems',
        'EM 385-1-1 Section 25 Excavations',
        'AASHTO LRFD Bridge Design Specifications, 9th Edition, Section 11',
    ],
    'fatal_traps': [
        'Applying a triangular Rankine active diagram to a multi-level braced cut instead of a Peck 1969 apparent-earth-pressure diagram, which underloads the upper struts.',
        'Using the dry cohesionless cantilever embedment formula while groundwater remains above subgrade and the excavation is not dewatered.',
        'Mixing units by inserting undrained strength in ksf or kPa, or unit weight in kN/m3, into a psf/pcf equation, or the reverse.',
        'Computing basal heave from crust su, or from Nc*su/(gamma*H), while omitting the retained-side surcharge q.',
        'Using OSHA Appendix timber or aluminum hydraulic-shoring tables for an excavation deeper than 20 ft instead of a PE-engineered design.',
        'Checking timber lagging on center-to-center soldier-pile spacing rather than the clear span, or accepting a nominal 3 in thickness with no flexure check.',
        'Mobilizing full passive Kp with no factor of safety. Temporary shoring in this module requires passive_fs >= 1.50.',
        'Treating an excavation deeper than 5 ft as exempt from a protective system under 29 CFR 1926.652, or assigning a Type A slope to a Type C soil.',
    ],
}

PE_CHECKLIST: list[str] = [
    'Confirm phi, su, and gamma are taken from the geotechnical report for the stratum at and below subgrade, and that the numbers are in the stated unit system.',
    'Confirm the groundwater elevation. Use the dry cohesionless embedment formula only when the excavation is dewatered below subgrade.',
    'For a braced cut, compute strut loads from a Peck 1969 apparent-pressure diagram. A triangular Rankine diagram underloads the upper struts.',
    'Include construction surcharge in the apparent pressure and assign each strut its vertical tributary height.',
    'Screen stocky strut yield as 0.60*Fy*A and require a separate AISC 360 buckling check before the member is released.',
    'Compute basal heave as FS = 5.14*su_below_base/(gamma*H+q) and require FS >= 1.50 for this temporary excavation.',
    'Reject passive resistance mobilized at full Kp. This module requires passive_fs >= 1.50 inside the toe-moment embedment balance.',
    'Check timber lagging in flexure on the clear span between flanges, with S = 2*t^2 in^3 per foot of height, and keep thickness at least 2 in.',
    'Apply OSHA 1926.652: depth greater than 5 ft requires a protective system (sloping, shoring, or shield). Appendix B and Appendix C tables are limited to excavations 20 ft deep or less.',
    'Package a numeric shoring record (embedment or factor of safety) under each harness deliverable prefix and repeat a numeric result in the final message.',
]

MIN_BASAL_FS = 1.50
MIN_PASSIVE_FS = 1.50
OSHA_PROTECTIVE_SYSTEM_FT = 5.0
OSHA_APPENDIX_MAX_DEPTH_FT = 20.0
MIN_LAGGING_THICKNESS_IN = 2.0
# AISC 360 ASD yielding screen for a stocky strut. Buckling (KL/r) is separate.
ASD_AXIAL_FACTOR = 0.60
NC_PLANE_STRAIN = 5.14


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: float | str | None
    expected: float | str | None


def _fail(
    name: str,
    severity: str,
    message: str,
    measured: float | str | None = None,
    expected: float | str | None = None,
) -> CheckResult:
    return CheckResult(name, False, severity, message, measured, expected)


def _ok(
    name: str,
    message: str,
    measured: float | str | None = None,
    expected: float | str | None = None,
) -> CheckResult:
    return CheckResult(name, True, 'none', message, measured, expected)


def rankine_ka(phi_deg: float) -> float:
    '''Rankine active earth-pressure coefficient. phi_deg in degrees.'''
    if not (0.0 < phi_deg < 50.0):
        raise ValueError(
            f'phi_deg={phi_deg} outside allowable open interval (0, 50) degrees'
        )
    phi = math.radians(phi_deg)
    return math.tan(math.pi / 4.0 - phi / 2.0) ** 2


def rankine_kp(phi_deg: float) -> float:
    '''Rankine passive earth-pressure coefficient. phi_deg in degrees.'''
    if not (0.0 < phi_deg < 50.0):
        raise ValueError(
            f'phi_deg={phi_deg} outside allowable open interval (0, 50) degrees'
        )
    phi = math.radians(phi_deg)
    return math.tan(math.pi / 4.0 + phi / 2.0) ** 2


def _unit_weight_plausible(gamma: float, unit_system: str) -> bool:
    if unit_system == 'us':
        return 70.0 <= gamma <= 160.0
    if unit_system == 'si':
        return 10.0 <= gamma <= 25.0
    return False


def _su_plausible(su: float, unit_system: str) -> bool:
    if unit_system == 'us':
        return 100.0 <= su <= 8000.0
    if unit_system == 'si':
        return 5.0 <= su <= 400.0
    return False


def peck_apparent_pressure(
    *,
    soil_kind: str,
    gamma: float,
    height: float,
    phi_deg: float | None = None,
    su: float | None = None,
    surcharge: float = 0.0,
    unit_system: str = 'us',
) -> float:
    '''Peck 1969 apparent pressure for a braced excavation, plus surcharge.

    US: gamma in pcf, height in ft, su in psf, surcharge in psf, result in psf.
    SI: gamma in kN/m3, height in m, su in kPa, surcharge in kPa, result in kPa.

    sand / cohesionless: p = 0.65*Ka*gamma*H + Ka*q
    soft_clay (gamma*H/su > 4): p = gamma*H - 4*su + q
    stiff_clay (gamma*H/su <= 4): p = 0.40*gamma*H + q
        0.40*gamma*H is the upper ordinate of the Peck 0.2 to 0.4 band and is
        the verification demand used here.
    Clay surcharge is added in full (total-stress diagram). Sand surcharge is Ka*q.
    '''
    if unit_system not in {'us', 'si'}:
        raise ValueError('unit_system must be us or si')
    if height <= 0 or gamma <= 0:
        raise ValueError('height and gamma must be positive')
    if surcharge < 0:
        raise ValueError('surcharge must be >= 0')
    if not _unit_weight_plausible(gamma, unit_system):
        raise ValueError(
            f'gamma={gamma} inconsistent with unit_system={unit_system} '
            '(US expects pcf about 70-160; SI expects kN/m3 about 10-25)'
        )
    kind = soil_kind.lower().strip()
    if kind in {'sand', 'cohesionless'}:
        if phi_deg is None:
            raise ValueError('phi_deg required for cohesionless Peck diagram')
        ka = rankine_ka(phi_deg)
        return 0.65 * ka * gamma * height + ka * surcharge
    if su is None or su <= 0:
        raise ValueError('su must be positive for clay Peck diagrams')
    if not _su_plausible(su, unit_system):
        raise ValueError(
            f'su={su} inconsistent with unit_system={unit_system} '
            '(US expects psf about 100-8000; SI expects kPa about 5-400)'
        )
    n_stability = gamma * height / su
    if kind in {'soft_clay', 'soft', 'medium_clay'}:
        if n_stability <= 4.0:
            raise ValueError(
                f'stability number N=gamma*H/su={n_stability:.3f} <= 4; use stiff_clay diagram'
            )
        pressure = gamma * height - 4.0 * su + surcharge
        if pressure <= 0:
            raise ValueError('soft-clay apparent pressure computed <= 0; check su and H')
        return pressure
    if kind in {'stiff_clay', 'stiff'}:
        if n_stability > 4.0:
            raise ValueError(
                f'stability number N=gamma*H/su={n_stability:.3f} > 4; use soft_clay diagram'
            )
        return 0.40 * gamma * height + surcharge
    raise ValueError(f'unsupported soil_kind={soil_kind}')


def check_strut_apparent_pressure(
    *,
    soil_kind: str,
    gamma: float,
    height: float,
    spacing_h: float,
    trib_v: float,
    area: float,
    fy: float,
    phi_deg: float | None = None,
    su: float | None = None,
    surcharge: float = 0.0,
    unit_system: str = 'us',
) -> CheckResult:
    '''Tributary Peck strut force versus a stocky-member allowable.

    US: spacing_h and trib_v in ft, area in in2, Fy in ksi, forces in kip.
        P = p[psf] * spacing_h[ft] * trib_v[ft] / 1000
        P_allow = 0.60 * Fy[ksi] * A[in2]
    SI: spacing_h and trib_v in m, area in mm2, Fy in MPa, forces in kN.
        P = p[kPa] * spacing_h[m] * trib_v[m]
        P_allow = 0.60 * Fy[MPa] * A[mm2] / 1000
    trib_v is the vertical tributary height of that strut, not automatically H.
    '''
    name = 'strut_peck_apparent_pressure'
    try:
        pressure = peck_apparent_pressure(
            soil_kind=soil_kind,
            gamma=gamma,
            height=height,
            phi_deg=phi_deg,
            su=su,
            surcharge=surcharge,
            unit_system=unit_system,
        )
    except ValueError as exc:
        return _fail(
            name,
            'fatal',
            str(exc),
            measured=None,
            expected='consistent units and soil class',
        )
    if spacing_h <= 0 or trib_v <= 0 or area <= 0 or fy <= 0:
        return _fail(name, 'fatal', 'spacing, tributary height, area, and Fy must be positive')
    if unit_system == 'us':
        demand = pressure * spacing_h * trib_v / 1000.0
        allowable = ASD_AXIAL_FACTOR * fy * area
        unit = 'kip'
    else:
        demand = pressure * spacing_h * trib_v
        allowable = ASD_AXIAL_FACTOR * fy * area / 1000.0
        unit = 'kN'
    if demand <= allowable:
        return _ok(
            name,
            f'Strut force {demand:.3f} {unit} <= allowable {allowable:.3f} {unit} '
            f'(Peck p={pressure:.3f}; ASD 0.60*Fy*A stocky screen).',
            measured=demand,
            expected=allowable,
        )
    return _fail(
        name,
        'fatal',
        f'Strut force {demand:.3f} {unit} exceeds allowable {allowable:.3f} {unit}.',
        measured=demand,
        expected=allowable,
    )


def check_basal_heave(
    *,
    su_below_base: float,
    gamma: float,
    height: float,
    surcharge: float = 0.0,
    unit_system: str = 'us',
    nc: float = NC_PLANE_STRAIN,
    fs_min: float = MIN_BASAL_FS,
) -> CheckResult:
    '''Plane-strain basal heave for a long excavation in clay.

    FS = Nc * su_below_base / (gamma * H + q)
    Nc = 5.14 = pi + 2.
    US: su in psf, gamma in pcf, H in ft, q in psf, and gamma*H is in psf.
    SI: su in kPa, gamma in kN/m3, H in m, q in kPa.
    su_below_base is the undrained strength below the excavation base, not the crust.
    Temporary minimum FS in this module is 1.50.
    '''
    name = 'basal_heave_fs'
    if unit_system not in {'us', 'si'}:
        return _fail(name, 'fatal', 'unit_system must be us or si')
    if not _unit_weight_plausible(gamma, unit_system):
        return _fail(
            name,
            'fatal',
            f'gamma={gamma} inconsistent with unit_system={unit_system}',
            measured=gamma,
            expected='70-160 pcf' if unit_system == 'us' else '10-25 kN/m3',
        )
    if not _su_plausible(su_below_base, unit_system):
        return _fail(
            name,
            'fatal',
            f'su_below_base={su_below_base} inconsistent with unit_system={unit_system} '
            '(refusing a likely ksf/kPa mix-up)',
            measured=su_below_base,
            expected='100-8000 psf' if unit_system == 'us' else '5-400 kPa',
        )
    if height <= 0 or nc <= 0 or fs_min <= 0 or surcharge < 0:
        return _fail(name, 'fatal', 'height, Nc, and fs_min must be positive; surcharge >= 0')
    demand = gamma * height + surcharge
    if demand <= 0:
        return _fail(name, 'fatal', 'driving stress gamma*H+q must be positive', measured=demand)
    fs = nc * su_below_base / demand
    if fs + 1e-6 >= fs_min:
        return _ok(
            name,
            f'Basal heave FS={fs:.3f} >= {fs_min:.2f} (Nc={nc}, demand={demand:.3f}).',
            measured=fs,
            expected=fs_min,
        )
    return _fail(
        name,
        'fatal',
        f'Basal heave FS={fs:.3f} < {fs_min:.2f}.',
        measured=fs,
        expected=fs_min,
    )


def theoretical_cantilever_embedment(
    height: float,
    phi_deg: float,
    passive_fs: float = MIN_PASSIVE_FS,
) -> float:
    '''Dry homogeneous cohesionless embedment from toe-moment balance.

    Ka*(H+D)**3 = (Kp/FS)*D**3
    D = H / (((Kp/FS)/Ka)**(1/3) - 1)
    height and D share one length unit. Groundwater is not in this formula.
    '''
    if height <= 0:
        raise ValueError('height must be positive')
    if passive_fs < MIN_PASSIVE_FS - 1e-9:
        raise ValueError(
            'passive_fs must be >= 1.50; mobilizing full Kp without the temporary factor of safety is rejected'
        )
    ka = rankine_ka(phi_deg)
    kp = rankine_kp(phi_deg)
    kp_mob = kp / passive_fs
    if kp_mob <= ka:
        raise ValueError('mobilized Kp <= Ka; embedment undefined for these parameters')
    ratio = (kp_mob / ka) ** (1.0 / 3.0)
    return height / (ratio - 1.0)


def check_cantilever_embedment(
    *,
    height: float,
    embedment_provided: float,
    phi_deg: float,
    passive_fs: float = MIN_PASSIVE_FS,
    dewatered: bool = True,
    groundwater_above_subgrade: bool = False,
    depth_ft: float | None = None,
    engineered_design: bool = True,
) -> CheckResult:
    '''Provided embedment versus the dry cohesionless toe-moment requirement.

    If depth_ft is supplied, height and embedment_provided are in feet, because
    depth_ft is compared with the OSHA 20 ft appendix limit.
    '''
    name = 'cantilever_embedment_granular'
    if groundwater_above_subgrade and not dewatered:
        return _fail(
            name,
            'fatal',
            'Dry cohesionless embedment formula is invalid while groundwater remains above subgrade without dewatering.',
            measured=embedment_provided,
            expected='dewatered condition or an effective-stress seepage analysis',
        )
    if depth_ft is not None and depth_ft > OSHA_APPENDIX_MAX_DEPTH_FT and not engineered_design:
        return _fail(
            name,
            'fatal',
            f'Excavation depth {depth_ft:.2f} ft exceeds {OSHA_APPENDIX_MAX_DEPTH_FT:.0f} ft; '
            'OSHA Appendix timber/aluminum tables do not apply. A PE-engineered design is required.',
            measured=depth_ft,
            expected=f'<={OSHA_APPENDIX_MAX_DEPTH_FT:.0f} ft or engineered_design=True',
        )
    try:
        d_req = theoretical_cantilever_embedment(height, phi_deg, passive_fs)
    except ValueError as exc:
        return _fail(name, 'fatal', str(exc), measured=embedment_provided)
    if embedment_provided + 1e-9 >= d_req:
        return _ok(
            name,
            f'Provided embedment {embedment_provided:.3f} >= required {d_req:.3f} '
            f'(phi={phi_deg}, FS_passive={passive_fs}, dry cohesionless).',
            measured=embedment_provided,
            expected=d_req,
        )
    return _fail(
        name,
        'fatal',
        f'Provided embedment {embedment_provided:.3f} < required {d_req:.3f}.',
        measured=embedment_provided,
        expected=d_req,
    )


def check_lagging_flexure(
    *,
    pressure: float,
    clear_span: float,
    thickness_in: float,
    fb_allow_psi: float,
    unit_system: str = 'us',
) -> CheckResult:
    '''Simply supported timber lagging, 12 in vertical strip, uniform pressure.

    US only: pressure in psf, clear_span in ft, thickness in inches, Fb in psi.
    w[lb/ft] = pressure[psf] * 1 ft strip, so w is numerically equal to pressure.
    M[lb*in] = (w * L**2 / 8) * 12
    S[in3 per ft of height] = b*d**2/6 = 12*t**2/6 = 2*t**2
    sigma = M/S
    Arching between soldier piles is neglected (conservative for the board).
    clear_span is the clear distance between flanges, not the pile center-to-center spacing.
    '''
    name = 'lagging_flexure'
    if unit_system != 'us':
        return _fail(
            name,
            'fatal',
            'Lagging flexure check is implemented in US customary only (psf, ft, in, psi). '
            'Refusing SI inputs so kPa and metres are not applied to the inch-based section modulus.',
            measured=unit_system,
            expected='us',
        )
    if pressure <= 0 or clear_span <= 0 or thickness_in <= 0 or fb_allow_psi <= 0:
        return _fail(name, 'fatal', 'pressure, clear span, thickness, and Fb must be positive')
    if pressure < 20.0 or pressure > 10000.0:
        return _fail(
            name,
            'fatal',
            f'pressure={pressure} psf is outside a plausible apparent-pressure band (20-10000 psf); '
            'possible ksf/kPa/psi mix-up.',
            measured=pressure,
            expected='20-10000 psf',
        )
    if thickness_in + 1e-12 < MIN_LAGGING_THICKNESS_IN:
        return _fail(
            name,
            'major',
            f'Lagging thickness {thickness_in:.3f} in < minimum {MIN_LAGGING_THICKNESS_IN:.1f} in.',
            measured=thickness_in,
            expected=MIN_LAGGING_THICKNESS_IN,
        )
    moment_lb_in = (pressure * clear_span ** 2 / 8.0) * 12.0
    section_mod = 2.0 * thickness_in ** 2
    sigma = moment_lb_in / section_mod
    if sigma <= fb_allow_psi + 1e-6:
        return _ok(
            name,
            f'Lagging bending stress {sigma:.2f} psi <= Fb {fb_allow_psi:.2f} psi '
            f'(clear span {clear_span:.2f} ft, t={thickness_in:.2f} in).',
            measured=sigma,
            expected=fb_allow_psi,
        )
    return _fail(
        name,
        'fatal',
        f'Lagging bending stress {sigma:.2f} psi > Fb {fb_allow_psi:.2f} psi.',
        measured=sigma,
        expected=fb_allow_psi,
    )


def check_osha_protective_system(
    *,
    depth_ft: float,
    protective_system_provided: bool,
    soil_type: str,
    slope_horizontal_to_vertical: float | None = None,
) -> CheckResult:
    '''29 CFR 1926.652 trigger and Appendix B maximum slopes.

    A protective system is required when depth is greater than 5 ft.
    Appendix B maximum slopes for excavations 20 ft or less:
    Type A 0.75H:1V, Type B 1H:1V, Type C 1.5H:1V.
    Depth greater than 20 ft cannot be justified by those sloping tables.
    '''
    name = 'osha_protective_system'
    if depth_ft <= 0:
        return _fail(name, 'fatal', 'depth_ft must be positive', measured=depth_ft)
    soil = soil_type.strip().upper()
    max_slope = {'A': 0.75, 'B': 1.0, 'C': 1.5}.get(soil)
    if max_slope is None:
        return _fail(
            name,
            'fatal',
            f'soil_type={soil_type} must be A, B, or C',
            measured=soil_type,
            expected='A|B|C',
        )
    if (
        depth_ft > OSHA_PROTECTIVE_SYSTEM_FT
        and not protective_system_provided
        and slope_horizontal_to_vertical is None
    ):
        return _fail(
            name,
            'fatal',
            f'Depth {depth_ft:.2f} ft > {OSHA_PROTECTIVE_SYSTEM_FT:.0f} ft without a protective system or a stated slope.',
            measured=depth_ft,
            expected=f'protective system or slope for Type {soil}',
        )
    if (
        depth_ft > OSHA_APPENDIX_MAX_DEPTH_FT
        and slope_horizontal_to_vertical is not None
        and not protective_system_provided
    ):
        return _fail(
            name,
            'fatal',
            'OSHA Appendix B sloping tables stop at 20 ft. Engineered shoring is required.',
            measured=depth_ft,
            expected=f'<={OSHA_APPENDIX_MAX_DEPTH_FT:.0f} ft or engineered shoring',
        )
    if slope_horizontal_to_vertical is not None and depth_ft <= OSHA_APPENDIX_MAX_DEPTH_FT:
        if slope_horizontal_to_vertical + 1e-9 < max_slope:
            return _fail(
                name,
                'fatal',
                f'Slope {slope_horizontal_to_vertical:.2f}H:1V is steeper than Type {soil} maximum {max_slope:.2f}H:1V.',
                measured=slope_horizontal_to_vertical,
                expected=max_slope,
            )
    return _ok(
        name,
        f'OSHA Subpart P screen satisfied for depth {depth_ft:.2f} ft, Type {soil}.',
        measured=depth_ft,
        expected=OSHA_PROTECTIVE_SYSTEM_FT,
    )


def _serialize(result: CheckResult) -> dict[str, Any]:
    return asdict(result)


def _deliverable_rel_prefixes(deliverables: list[str]) -> list[str]:
    prefixes: list[str] = []
    for item in deliverables:
        rel = item.strip('/')
        if not rel.endswith('/'):
            rel = rel + '/'
        prefixes.append(rel)
    return prefixes


def _zip_members(path: Path) -> list[str] | None:
    '''Member names, an empty list if the archive has no members, or None if corrupt.'''
    try:
        with zipfile.ZipFile(path, 'r') as archive:
            bad = archive.testzip()
            if bad is not None:
                return None
            return list(archive.namelist())
    except (zipfile.BadZipFile, OSError, ValueError):
        return None


def _record_text_ok(name: str, text: str) -> bool:
    if name.lower().endswith('.json'):
        try:
            json.loads(text)
        except json.JSONDecodeError:
            return False
    lowered = text.lower()
    keywords = ('embedment', 'factor of safety', 'basal', 'shoring', 'strut')
    has_keyword = any(word in lowered for word in keywords)
    has_number = any(ch.isdigit() for ch in text)
    return has_keyword and has_number


def verify_deliverables(root_dir: str | Path, final_message: str = '') -> dict[str, Any]:
    '''Verify harness deliverable prefixes, ZIP integrity, and a numeric shoring record.

    Accepts extracted directories under root_dir or a .zip whose members include:
      filesystem/
      app/output/
      app/tools/.apps_data/
    '''
    root = Path(root_dir)
    checks: list[CheckResult] = []
    blocking: list[str] = []
    if not root.exists() or not root.is_dir():
        checks.append(_fail('root_exists', 'fatal', f'root_dir {root} is not a directory', measured=str(root)))
        blocking.append('root_dir missing')
        return {
            'passed': False,
            'score_estimate': 0.0,
            'checks': [_serialize(item) for item in checks],
            'blocking_errors': blocking,
        }
    prefixes = _deliverable_rel_prefixes(list(TASK_SPEC['deliverables']))
    zips = sorted(path for path in root.rglob('*.zip') if path.is_file())
    zip_members: list[str] = []
    archive_path: Path | None = None
    if zips:
        archive_path = zips[0]
        members = _zip_members(archive_path)
        if members is None:
            checks.append(_fail('zip_integrity', 'fatal', f'corrupt or unreadable zip: {archive_path.name}'))
            blocking.append('corrupt zip')
        elif len(members) == 0:
            checks.append(
                _fail(
                    'zip_integrity',
                    'fatal',
                    f'empty zip: {archive_path.name}',
                    measured=0,
                    expected='>0 members',
                )
            )
            blocking.append('empty zip')
        else:
            checks.append(
                _ok(
                    'zip_integrity',
                    f'{archive_path.name} readable with {len(members)} members',
                    measured=len(members),
                    expected='>0',
                )
            )
            zip_members = members
    else:
        checks.append(
            _ok('zip_integrity', 'no zip present; using extracted tree', measured=0, expected='extracted or zip')
        )
    slash = chr(92)
    for prefix in prefixes:
        in_tree = (root / prefix).is_dir()
        in_zip = False
        for member in zip_members:
            normalized = member.replace(slash, '/')
            if normalized.startswith(prefix) or normalized.startswith('/' + prefix):
                in_zip = True
                break
        if in_tree or in_zip:
            checks.append(_ok(f'deliverable:{prefix}', f'found {prefix}', measured=1, expected=1))
        else:
            message = f'missing deliverable prefix {prefix}'
            checks.append(_fail(f'deliverable:{prefix}', 'fatal', message, measured=0, expected=1))
            blocking.append(message)
    record_ok = False
    record_source = ''
    for path in root.rglob('*'):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {'.txt', '.json', '.md', '.csv'}:
            continue
        if path.stat().st_size <= 0:
            continue
        try:
            text = path.read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        if _record_text_ok(path.name, text):
            record_ok = True
            record_source = path.name
            break
    if not record_ok and archive_path is not None and zip_members:
        try:
            with zipfile.ZipFile(archive_path, 'r') as archive:
                for member in zip_members:
                    if member.endswith('/'):
                        continue
                    lower = member.lower()
                    if not lower.endswith(('.txt', '.json', '.md', '.csv')):
                        continue
                    try:
                        text = archive.read(member).decode('utf-8', errors='replace')
                    except OSError:
                        continue
                    leaf = member.replace(slash, '/').rsplit('/', 1)[-1]
                    if _record_text_ok(leaf, text):
                        record_ok = True
                        record_source = member
                        break
        except (zipfile.BadZipFile, OSError):
            record_ok = False
    if record_ok:
        checks.append(
            _ok(
                'design_record_numbers',
                f'numeric shoring record in {record_source}',
                measured=record_source,
                expected='embedment or factor of safety and a number',
            )
        )
    else:
        checks.append(
            _fail(
                'design_record_numbers',
                'fatal',
                'no design record containing a shoring keyword and a number',
                measured=None,
                expected='text, json, csv, or md with embedment or factor of safety and a number',
            )
        )
        blocking.append('missing numeric design record')
    message_text = (final_message or '').strip()
    lowered = message_text.lower()
    narrative_ok = any(word in lowered for word in ('shoring', 'embedment', 'heave', 'strut', 'excavation'))
    if message_text and any(ch.isdigit() for ch in message_text) and narrative_ok:
        checks.append(
            _ok(
                'final_message',
                'final message reports a shoring result with a number',
                measured=len(message_text),
                expected='non-empty narrative with a number',
            )
        )
    else:
        checks.append(
            _fail(
                'final_message',
                'major',
                'final_message must mention the shoring result (shoring, embedment, heave, strut, or excavation) and include a number',
                measured=message_text[:80],
                expected='non-empty narrative with a number',
            )
        )
        blocking.append('final_message missing required content')
    total = len(checks)
    passed_n = sum(1 for item in checks if item.passed)
    score = round(passed_n / total, 4) if total else 0.0
    fatal_fail = any((not item.passed) and item.severity == 'fatal' for item in checks)
    overall = (not fatal_fail) and (not blocking) and all(item.passed for item in checks)
    return {
        'passed': overall,
        'score_estimate': score,
        'checks': [_serialize(item) for item in checks],
        'blocking_errors': blocking,
    }


def run_nominal_suite() -> list[CheckResult]:
    '''Nominal revised-shoring screen: sand strut, heave, embedment, lagging, OSHA.'''
    return [
        check_strut_apparent_pressure(
            soil_kind='sand',
            gamma=120.0,
            height=20.0,
            phi_deg=30.0,
            spacing_h=8.0,
            trib_v=10.0,
            area=8.0,
            fy=36.0,
            surcharge=0.0,
            unit_system='us',
        ),
        check_basal_heave(
            su_below_base=1500.0,
            gamma=120.0,
            height=20.0,
            surcharge=140.0,
            unit_system='us',
        ),
        check_cantilever_embedment(
            height=15.0,
            embedment_provided=20.0,
            phi_deg=30.0,
            passive_fs=1.5,
            dewatered=True,
            groundwater_above_subgrade=False,
            depth_ft=15.0,
            engineered_design=True,
        ),
        check_lagging_flexure(
            pressure=300.0,
            clear_span=5.0,
            thickness_in=4.0,
            fb_allow_psi=1500.0,
        ),
        check_osha_protective_system(
            depth_ft=18.0,
            protective_system_provided=True,
            soil_type='C',
        ),
    ]
