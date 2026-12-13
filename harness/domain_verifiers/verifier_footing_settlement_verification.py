# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

'''Settlement verification of spread footings on clay.

SI units throughout:
  length in metres, settlement in millimetres,
  force in kilonewtons, stress and modulus in kilopascals,
  unit weight in kN/m3, time ratio dimensionless (years recommended).

Primary consolidation (ASTM D2435 coefficients):
  normally consolidated, or final stress on the virgin line:
    S = Cc * H / (1+e0) * log10((sigma0 + dsig) / sigma0)
  overconsolidated and sigma0 + dsig <= sigma_p:
    S = Cr * H / (1+e0) * log10((sigma0 + dsig) / sigma0)
  overconsolidated and sigma0 + dsig > sigma_p:
    S = Cr * H / (1+e0) * log10(sigma_p / sigma0)
      + Cc * H / (1+e0) * log10((sigma0 + dsig) / sigma_p)

Undrained bearing on saturated clay (phi_u = 0), Skempton (1951),
with the Prandtl strip factor written exactly as 2+pi (the familiar 5.14):
  Nc = (2+pi) * (1 + 0.2 * B/L) * (1 + 0.2 * min(Df/B, 2.5))
  q_net_ult = cu * Nc
  FS = q_net_ult / q_net
  q_net = P_service / (B*L)
P_service is the net service load (column load plus footing weight
minus weight of soil displaced). Minimum FS is 3.0.

Immediate settlement at the center of a flexible rectangle on a
half-space (corner influence integrated over four quadrants):
  I(m) = (1/pi) * [ln(m + sqrt(m*m+1)) + m*ln((1+sqrt(m*m+1))/m)]
  m = L/B >= 1
  S = 2 * q * B * (1-nu*nu) / Eu * I(m)
For saturated clay the immediate (undrained) check uses nu = 0.5.
Embedment reduction (Fox) is omitted, which is conservative.

Stress increase at depth z under the footing center, 2:1 method:
  dsig = Q / ((B+z)*(L+z))

Secondary compression:
  Ss = C_alpha * H / (1+e0) * log10(t2/t1)

Angular distortion limit for partitions and cladding: 1/500.
'''

from __future__ import annotations

import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

GAMMA_W_KN_M3 = 9.81
BEARING_FS_MIN = 3.0
ANGULAR_DISTORTION_LIMIT = 1.0 / 500.0
EU_OVER_CU_MIN = 40.0
EU_OVER_CU_MAX = 3000.0
SKEMPTON_DEPTH_RATIO_CAP = 2.5
NC_STRIP = 2.0 + math.pi

TASK_SPEC = {
    'id': 'footing-settlement-verification',
    'title': 'Settlement verification of a building block\'s spread footings on clay',
    'domain': 'Civil engineering',
    'grading': 'rubric',
    'deliverables': [
        '/filesystem/',
        '/app/output/',
        '/app/tools/.apps_data/',
    ],
    'governing_standards': [
        'IBC 2021 Chapter 18, Sections 1806 and 1808 (foundations; allowable bearing and settlement serviceability)',
        'ASCE/SEI 7-22 Chapters 2 and 4 (service-level gravity loads for settlement; strength combinations are not settlement loads)',
        'ASTM D2435/D2435M Standard Test Methods for One-Dimensional Consolidation Properties of Soils Using Incremental Loading',
        'ASTM D1586/D1586M Standard Test Method for Standard Penetration Test (SPT) and Split-Barrel Sampling',
        'NAVFAC DM 7.01 Soil Mechanics (shallow-foundation bearing capacity and settlement)',
        'FHWA NHI-16-072 Soils and Foundations, Volume I (spread footings on fine-grained soils)',
        'UFC 3-220-01 Geotechnical Engineering',
        'ACI 318-19 Chapter 13 (structural design of the concrete footing is a separate check from geotechnical settlement)',
    ],
    'fatal_traps': [
        'Using strength-level factored loads (1.2D+1.6L) instead of the sustained service load, which overstates delta-sigma-prime and settlement.',
        'Evaluating consolidation with the natural logarithm instead of log10 in S = [Cc H / (1+e0)] log10((sigma0+delta-sigma)/sigma0).',
        'Applying the virgin compression index Cc while sigma0+delta-sigma is still below the preconsolidation pressure; overconsolidated clay in that range must use the recompression index Cr.',
        'Inserting the gross contact pressure as the mid-layer delta-sigma, or using total stress instead of effective stress sigma-prime = sigma - u when the water table is high.',
        'Entering the undrained modulus in MPa into an equation that expects kPa, or mixing feet and metres in the 2:1 stress spread.',
        'Using a drained Poisson ratio near 0.3 for immediate settlement of saturated clay; the undrained check requires nu = 0.5 and Eu.',
        'Using the strip value Nc = 2+pi without Skempton shape and depth factors, or accepting a net undrained bearing factor of safety below 3.0.',
        'Accepting a footing because total settlement is under 25 mm while angular distortion delta/span exceeds 1/500, or reading the 2:1 method at z = 0 (that value is the contact pressure).',
    ],
    'final_message_required': True,
}


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: float | None
    expected: float | None


def _fail(name: str, severity: str, message: str, measured: float | None, expected: float | None) -> CheckResult:
    return CheckResult(name, False, severity, message, measured, expected)


def _ok(name: str, message: str, measured: float | None, expected: float | None) -> CheckResult:
    return CheckResult(name, True, 'info', message, measured, expected)


def required_relative_paths() -> list[str]:
    paths: list[str] = []
    for raw in TASK_SPEC['deliverables']:
        rel = str(raw).strip().strip('/')
        if rel:
            paths.append(rel)
    return paths


def skempton_nc(B_m: float, L_m: float, Df_m: float) -> float:
    '''Skempton undrained bearing factor. B and L may be passed in either order.'''
    if B_m <= 0.0 or L_m <= 0.0 or Df_m < 0.0:
        raise ValueError('footing dimensions must be positive and Df must be non-negative')
    breadth = min(B_m, L_m)
    length = max(B_m, L_m)
    shape = 1.0 + 0.2 * (breadth / length)
    depth_ratio = min(Df_m / breadth, SKEMPTON_DEPTH_RATIO_CAP)
    depth = 1.0 + 0.2 * depth_ratio
    return NC_STRIP * shape * depth


def undrained_net_bearing_fs(
    B_m: float,
    L_m: float,
    Df_m: float,
    cu_kpa: float,
    P_service_kN: float,
) -> float:
    '''Net factor of safety on cu*Nc. Stress in kPa, plan dimensions in m, load in kN.'''
    if cu_kpa <= 0.0:
        raise ValueError('undrained strength cu must be positive')
    if P_service_kN <= 0.0:
        raise ValueError('net service load must be positive')
    area = B_m * L_m
    if area <= 0.0:
        raise ValueError('footing area must be positive')
    q_net = P_service_kN / area
    return (cu_kpa * skempton_nc(B_m, L_m, Df_m)) / q_net


def check_undrained_bearing_capacity(
    B_m: float,
    L_m: float,
    Df_m: float,
    cu_kpa: float,
    P_service_kN: float,
    fs_required: float = BEARING_FS_MIN,
) -> CheckResult:
    name = 'undrained_bearing_capacity'
    if not math.isfinite(fs_required) or fs_required <= 0.0:
        return _fail(name, 'fatal', 'required factor of safety must be positive', None, fs_required)
    try:
        fs = undrained_net_bearing_fs(B_m, L_m, Df_m, cu_kpa, P_service_kN)
    except ValueError as exc:
        return _fail(name, 'fatal', str(exc), None, fs_required)
    if not math.isfinite(fs):
        return _fail(name, 'fatal', 'bearing factor of safety is not finite', None, fs_required)
    if fs + 1e-9 < fs_required:
        return _fail(
            name,
            'fatal',
            f'net undrained bearing FS {fs:.3f} is below the required {fs_required:.2f} (Skempton Nc, service net pressure)',
            fs,
            fs_required,
        )
    return _ok(
        name,
        f'net undrained bearing FS {fs:.3f} meets the required {fs_required:.2f}',
        fs,
        fs_required,
    )


def primary_consolidation_settlement_mm(
    H_m: float,
    e0: float,
    Cc: float,
    sigma0_kpa: float,
    delta_sigma_kpa: float,
    sigma_p_kpa: float | None = None,
    Cr: float | None = None,
) -> float:
    '''One-dimensional primary consolidation settlement in millimetres. Log base 10.'''
    if not all(math.isfinite(x) for x in (H_m, e0, Cc, sigma0_kpa, delta_sigma_kpa)):
        raise ValueError('consolidation parameters must be finite')
    if sigma_p_kpa is not None and not math.isfinite(sigma_p_kpa):
        raise ValueError('preconsolidation pressure must be finite when provided')
    if Cr is not None and not math.isfinite(Cr):
        raise ValueError('recompression index Cr must be finite when provided')
    if H_m <= 0.0:
        raise ValueError('compressible thickness H_m must be positive')
    if e0 <= -1.0:
        raise ValueError('void ratio must leave 1+e0 positive')
    if Cc < 0.0:
        raise ValueError('compression index Cc must be non-negative')
    if sigma0_kpa <= 0.0:
        raise ValueError('initial effective stress must be positive; do not pass a total stress of zero')
    if delta_sigma_kpa < 0.0:
        raise ValueError('negative stress increment is unloading; use the swelling index Cs')
    if sigma_p_kpa is not None and sigma_p_kpa <= 0.0:
        raise ValueError('preconsolidation pressure must be positive when provided')
    final = sigma0_kpa + delta_sigma_kpa
    denom = 1.0 + e0
    if sigma_p_kpa is None or sigma_p_kpa <= sigma0_kpa:
        strain = (Cc * H_m / denom) * math.log10(final / sigma0_kpa)
    else:
        if Cr is None:
            raise ValueError('recompression index Cr is required when sigma_p exceeds sigma0')
        if Cr < 0.0:
            raise ValueError('recompression index Cr must be non-negative')
        if final <= sigma_p_kpa:
            strain = (Cr * H_m / denom) * math.log10(final / sigma0_kpa)
        else:
            strain = (Cr * H_m / denom) * math.log10(sigma_p_kpa / sigma0_kpa)
            strain += (Cc * H_m / denom) * math.log10(final / sigma_p_kpa)
    return strain * 1000.0


def check_primary_consolidation_settlement(
    H_m: float,
    e0: float,
    Cc: float,
    sigma0_kpa: float,
    delta_sigma_kpa: float,
    s_allow_mm: float,
    sigma_p_kpa: float | None = None,
    Cr: float | None = None,
) -> CheckResult:
    name = 'primary_consolidation_settlement'
    if not math.isfinite(s_allow_mm) or s_allow_mm < 0.0:
        return _fail(name, 'fatal', 'allowable settlement cannot be negative', None, None)
    if (
        Cr is not None
        and sigma_p_kpa is not None
        and sigma_p_kpa > sigma0_kpa
        and Cr > Cc + 1e-12
    ):
        return _fail(
            name,
            'major',
            'Cr exceeds Cc; the recompression index cannot be steeper than the virgin line',
            Cr,
            Cc,
        )
    try:
        s_mm = primary_consolidation_settlement_mm(
            H_m, e0, Cc, sigma0_kpa, delta_sigma_kpa, sigma_p_kpa, Cr,
        )
    except ValueError as exc:
        return _fail(name, 'fatal', str(exc), None, s_allow_mm)
    if not math.isfinite(s_mm):
        return _fail(name, 'fatal', 'primary consolidation is not finite', None, s_allow_mm)
    if s_mm > s_allow_mm + 1e-6:
        return _fail(
            name,
            'fatal',
            f'primary consolidation {s_mm:.3f} mm exceeds allowable {s_allow_mm:.3f} mm',
            s_mm,
            s_allow_mm,
        )
    return _ok(
        name,
        f'primary consolidation {s_mm:.3f} mm is within allowable {s_allow_mm:.3f} mm',
        s_mm,
        s_allow_mm,
    )


def corner_influence_factor(m: float) -> float:
    '''Elastic influence factor at the corner of a flexible rectangle, m = L/B >= 1.'''
    if m < 1.0:
        raise ValueError('aspect ratio m = L/B must be at least 1')
    root = math.sqrt(m * m + 1.0)
    return (1.0 / math.pi) * (math.log(m + root) + m * math.log((1.0 + root) / m))


def flexible_center_immediate_settlement_mm(
    q_net_kpa: float,
    B_m: float,
    L_m: float,
    E_kpa: float,
    nu: float = 0.5,
) -> float:
    '''Center settlement of a flexible footing on an elastic half-space, in mm.'''
    if q_net_kpa <= 0.0:
        raise ValueError('net bearing pressure must be positive')
    if B_m <= 0.0 or L_m <= 0.0:
        raise ValueError('plan dimensions must be positive')
    if E_kpa <= 0.0:
        raise ValueError('modulus must be positive')
    if nu <= -1.0 or nu >= 0.5 + 1e-9:
        raise ValueError('Poisson ratio must be in (-1, 0.5]')
    breadth = min(B_m, L_m)
    length = max(B_m, L_m)
    influence = corner_influence_factor(length / breadth)
    s_m = 2.0 * q_net_kpa * breadth * (1.0 - nu * nu) / E_kpa * influence
    return s_m * 1000.0


def check_immediate_elastic_settlement(
    q_net_kpa: float,
    B_m: float,
    L_m: float,
    Eu_kpa: float,
    s_allow_mm: float,
    nu: float = 0.5,
    cu_kpa: float | None = None,
) -> CheckResult:
    name = 'immediate_elastic_settlement'
    if not math.isfinite(nu) or abs(nu - 0.5) > 0.02:
        return _fail(
            name,
            'major',
            'immediate settlement of saturated clay is undrained and requires Poisson ratio nu = 0.5',
            nu if math.isfinite(nu) else None,
            0.5,
        )
    if not math.isfinite(Eu_kpa) or Eu_kpa <= 0.0:
        return _fail(name, 'fatal', 'modulus must be finite and positive', None, s_allow_mm if math.isfinite(s_allow_mm) else None)
    if cu_kpa is not None:
        if not math.isfinite(cu_kpa) or cu_kpa <= 0.0:
            return _fail(name, 'fatal', 'cu must be positive when supplied', None, s_allow_mm if math.isfinite(s_allow_mm) else None)
        ratio = Eu_kpa / cu_kpa
        if ratio < EU_OVER_CU_MIN or ratio > EU_OVER_CU_MAX:
            return _fail(
                name,
                'major',
                f'Eu/cu = {ratio:.3f} is outside 40 to 3000; likely a modulus unit mismatch (MPa entered as kPa, or the reverse)',
                ratio,
                EU_OVER_CU_MIN,
            )
    if not math.isfinite(s_allow_mm) or s_allow_mm < 0.0:
        return _fail(name, 'fatal', 'allowable settlement cannot be negative', None, None)
    try:
        s_mm = flexible_center_immediate_settlement_mm(q_net_kpa, B_m, L_m, Eu_kpa, nu)
    except ValueError as exc:
        return _fail(name, 'fatal', str(exc), None, s_allow_mm)
    if not math.isfinite(s_mm):
        return _fail(name, 'fatal', 'immediate settlement is not finite', None, s_allow_mm)
    if s_mm > s_allow_mm + 1e-6:
        return _fail(
            name,
            'fatal',
            f'immediate settlement {s_mm:.3f} mm exceeds allowable {s_allow_mm:.3f} mm',
            s_mm,
            s_allow_mm,
        )
    return _ok(
        name,
        f'immediate settlement {s_mm:.3f} mm is within allowable {s_allow_mm:.3f} mm',
        s_mm,
        s_allow_mm,
    )


def stress_increase_2to1_kpa(Q_kN: float, B_m: float, L_m: float, z_m: float) -> float:
    '''2:1 vertical stress increase in kPa. Q in kN, B, L, z in metres.'''
    if Q_kN <= 0.0:
        raise ValueError('foundation load Q must be positive')
    if B_m <= 0.0 or L_m <= 0.0:
        raise ValueError('plan dimensions must be positive')
    if z_m < 0.0:
        raise ValueError('depth z cannot be negative')
    return Q_kN / ((B_m + z_m) * (L_m + z_m))


def check_stress_increase_2to1(
    Q_kN: float,
    B_m: float,
    L_m: float,
    z_m: float,
) -> CheckResult:
    name = 'stress_increase_2to1'
    if not math.isfinite(z_m) or z_m <= 0.0:
        return _fail(
            name,
            'major',
            'z = 0 returns the contact pressure Q/(B*L), not the stress increase at mid-layer',
            None,
            None,
        )
    try:
        contact = Q_kN / (B_m * L_m)
        dsig = stress_increase_2to1_kpa(Q_kN, B_m, L_m, z_m)
    except ValueError as exc:
        return _fail(name, 'fatal', str(exc), None, None)
    if not (math.isfinite(dsig) and math.isfinite(contact)):
        return _fail(name, 'fatal', '2:1 stress increase is not finite', None, None)
    if dsig <= 0.0 or dsig > contact + 1e-6:
        return _fail(
            name,
            'fatal',
            '2:1 stress increase is not between zero and the contact pressure',
            dsig,
            contact,
        )
    return _ok(
        name,
        f'mid-layer 2:1 increase is {dsig:.3f} kPa, below contact pressure {contact:.3f} kPa',
        dsig,
        contact,
    )


def angular_distortion(delta_mm: float, span_m: float) -> float:
    '''Dimensionless distortion |delta| / span. delta in mm, span in m.'''
    if span_m <= 0.0:
        raise ValueError('span must be positive')
    if delta_mm < 0.0:
        raise ValueError('use the positive differential settlement magnitude')
    return (delta_mm / 1000.0) / span_m


def check_angular_distortion(
    delta_mm: float,
    span_m: float,
    limit: float = ANGULAR_DISTORTION_LIMIT,
) -> CheckResult:
    name = 'angular_distortion'
    if not math.isfinite(limit) or limit <= 0.0:
        return _fail(name, 'fatal', 'distortion limit must be positive', None, None)
    try:
        beta = angular_distortion(delta_mm, span_m)
    except ValueError as exc:
        return _fail(name, 'fatal', str(exc), None, limit)
    if not math.isfinite(beta):
        return _fail(name, 'fatal', 'angular distortion is not finite', None, limit)
    if beta > limit + 1e-12:
        return _fail(
            name,
            'fatal',
            f'angular distortion {beta:.6f} exceeds 1/500 ({limit:.6f})',
            beta,
            limit,
        )
    return _ok(
        name,
        f'angular distortion {beta:.6f} is within 1/500 ({limit:.6f})',
        beta,
        limit,
    )


def secondary_compression_mm(
    C_alpha: float,
    H_m: float,
    e0: float,
    t1_yr: float,
    t2_yr: float,
) -> float:
    '''Secondary settlement in mm. Time arguments must share the same unit.'''
    if C_alpha < 0.0:
        raise ValueError('C_alpha must be non-negative')
    if H_m <= 0.0 or e0 <= -1.0:
        raise ValueError('thickness and void ratio are invalid')
    if t1_yr <= 0.0 or t2_yr <= t1_yr:
        raise ValueError('service time must be greater than the end-of-primary time')
    return C_alpha * H_m / (1.0 + e0) * math.log10(t2_yr / t1_yr) * 1000.0


def check_secondary_compression(
    C_alpha: float,
    H_m: float,
    e0: float,
    t1_yr: float,
    t2_yr: float,
    s_allow_mm: float,
) -> CheckResult:
    name = 'secondary_compression'
    if not math.isfinite(s_allow_mm) or s_allow_mm < 0.0:
        return _fail(name, 'fatal', 'allowable settlement cannot be negative', None, None)
    try:
        s_mm = secondary_compression_mm(C_alpha, H_m, e0, t1_yr, t2_yr)
    except ValueError as exc:
        return _fail(name, 'fatal', str(exc), None, s_allow_mm)
    if not math.isfinite(s_mm):
        return _fail(name, 'fatal', 'secondary compression is not finite', None, s_allow_mm)
    if s_mm > s_allow_mm + 1e-6:
        return _fail(
            name,
            'fatal',
            f'secondary compression {s_mm:.3f} mm exceeds allowable {s_allow_mm:.3f} mm',
            s_mm,
            s_allow_mm,
        )
    return _ok(
        name,
        f'secondary compression {s_mm:.3f} mm is within allowable {s_allow_mm:.3f} mm',
        s_mm,
        s_allow_mm,
    )


def midlayer_effective_stress_kpa(
    depth_m: float,
    water_table_depth_m: float,
    gamma_moist_kn_m3: float,
    gamma_sat_kn_m3: float,
    gamma_w_kn_m3: float = GAMMA_W_KN_M3,
) -> float:
    '''Effective vertical stress for a homogeneous profile. Depths from the ground surface.'''
    if depth_m < 0.0 or water_table_depth_m < 0.0:
        raise ValueError('depths cannot be negative')
    if gamma_moist_kn_m3 <= 0.0 or gamma_w_kn_m3 <= 0.0:
        raise ValueError('unit weights must be positive')
    if depth_m <= water_table_depth_m:
        return gamma_moist_kn_m3 * depth_m
    if gamma_sat_kn_m3 <= gamma_w_kn_m3:
        raise ValueError('gamma_sat must exceed gamma_w below the water table')
    submerged = depth_m - water_table_depth_m
    return gamma_moist_kn_m3 * water_table_depth_m + (gamma_sat_kn_m3 - gamma_w_kn_m3) * submerged


def _total_vertical_stress_kpa(
    depth_m: float,
    water_table_depth_m: float,
    gamma_moist_kn_m3: float,
    gamma_sat_kn_m3: float,
) -> float:
    if depth_m <= water_table_depth_m:
        return gamma_moist_kn_m3 * depth_m
    return (
        gamma_moist_kn_m3 * water_table_depth_m
        + gamma_sat_kn_m3 * (depth_m - water_table_depth_m)
    )


def check_effective_stress_used(
    depth_m: float,
    water_table_depth_m: float,
    gamma_moist_kn_m3: float,
    gamma_sat_kn_m3: float,
    claimed_sigma_kpa: float,
    gamma_w_kn_m3: float = GAMMA_W_KN_M3,
) -> CheckResult:
    name = 'effective_overburden_stress'
    if not math.isfinite(claimed_sigma_kpa):
        return _fail(name, 'fatal', 'claimed stress must be finite', None, None)
    try:
        sigma_eff = midlayer_effective_stress_kpa(
            depth_m,
            water_table_depth_m,
            gamma_moist_kn_m3,
            gamma_sat_kn_m3,
            gamma_w_kn_m3,
        )
        sigma_total = _total_vertical_stress_kpa(
            depth_m, water_table_depth_m, gamma_moist_kn_m3, gamma_sat_kn_m3,
        )
    except ValueError as exc:
        return _fail(name, 'fatal', str(exc), None, None)
    if not math.isfinite(sigma_eff) or sigma_eff <= 0.0:
        return _fail(
            name,
            'fatal',
            'effective overburden is not positive; check the water table and unit weights',
            sigma_eff if math.isfinite(sigma_eff) else None,
            None,
        )
    if abs(claimed_sigma_kpa - sigma_eff) <= 0.05:
        return _ok(
            name,
            f'claimed stress matches effective overburden {sigma_eff:.3f} kPa',
            claimed_sigma_kpa,
            sigma_eff,
        )
    if abs(sigma_total - sigma_eff) > 0.5 and abs(claimed_sigma_kpa - sigma_total) <= 0.05:
        return _fail(
            name,
            'fatal',
            'claimed stress equals total stress; consolidation must use effective stress below the water table',
            claimed_sigma_kpa,
            sigma_eff,
        )
    return _fail(
        name,
        'fatal',
        f'claimed stress {claimed_sigma_kpa:.3f} kPa does not match effective overburden {sigma_eff:.3f} kPa',
        claimed_sigma_kpa,
        sigma_eff,
    )


def _contains_number(text: str) -> bool:
    for token in text.replace(',', ' ').replace('=', ' ').split():
        cleaned = token.strip('.,;:()[]{}')
        if not cleaned:
            continue
        try:
            value = float(cleaned)
        except ValueError:
            continue
        else:
            if math.isfinite(value):
                return True
    return False


def _mentions_settlement_or_fs(text: str) -> bool:
    low = text.lower()
    if any(token in low for token in ('settlement', 'consolidation', 'factor of safety', 'factor_of_safety')):
        return True
    tokens = [tok.strip('.,;:()[]{}=') for tok in low.replace('=', ' ').split()]
    return 'fs' in tokens


def _output_text_ok(text: str) -> bool:
    low = text.lower()
    return ('settlement' in low or 'consolidation' in low) and _mentions_settlement_or_fs(text) and _contains_number(text)


def _check_final_message(final_message: str) -> tuple[bool, str]:
    text = final_message.strip()
    if not text:
        return False, 'final message is empty; a numeric settlement or bearing result is required'
    if not _contains_number(text):
        return False, 'final message does not contain a numeric settlement or factor of safety'
    if not _mentions_settlement_or_fs(text):
        return False, 'final message must mention settlement or factor of safety'
    return True, 'final message reports a numeric engineering result'


def _add(checks: list[dict], blocking: list[str], name: str, passed: bool, severity: str, message: str, measured: float | None, expected: float | None) -> None:
    checks.append({
        'name': name,
        'passed': passed,
        'severity': severity,
        'message': message,
        'measured': measured,
        'expected': expected,
    })
    if not passed:
        blocking.append(message)


def _pack(checks: list[dict], blocking: list[str]) -> dict:
    total = len(checks)
    passed_n = sum(1 for item in checks if item['passed'])
    score = (100.0 * passed_n / total) if total else 0.0
    return {
        'passed': total > 0 and passed_n == total and len(blocking) == 0,
        'score_estimate': score,
        'checks': checks,
        'blocking_errors': blocking,
    }


def _files_under_dir(path: Path) -> list[Path]:
    if not path.is_dir():
        return []
    return [item for item in path.rglob('*') if item.is_file() and item.stat().st_size > 0]


def _verify_tree_texts(texts_by_rel: dict[str, list[str]], final_message: str) -> dict:
    checks: list[dict] = []
    blocking: list[str] = []
    for rel in required_relative_paths():
        chunks = texts_by_rel.get(rel, [])
        present = len(chunks) > 0
        _add(
            checks,
            blocking,
            'deliverable:' + rel,
            present,
            'info' if present else 'fatal',
            f'deliverable {rel} contains a non-empty file' if present else f'missing or empty deliverable: {rel}',
            1.0 if present else 0.0,
            1.0,
        )
    output_chunks = texts_by_rel.get('app/output', [])
    register_data = _find_settlement_register(output_chunks)
    if register_data is not None:
        _apply_settlement_register(register_data, checks, blocking)
    output_ok = any(_output_text_ok(chunk) for chunk in output_chunks) or _output_text_ok('\n'.join(output_chunks))
    _add(
        checks,
        blocking,
        'output_numeric_settlement',
        output_ok,
        'info' if output_ok else 'fatal',
        'app/output states a numeric settlement and a factor of safety' if output_ok else 'app/output is missing a numeric settlement and factor of safety',
        1.0 if output_ok else 0.0,
        1.0,
    )
    msg_ok, msg = _check_final_message(final_message)
    _add(
        checks,
        blocking,
        'final_message',
        msg_ok,
        'info' if msg_ok else 'fatal',
        msg,
        1.0 if msg_ok else 0.0,
        1.0,
    )
    return _pack(checks, blocking)


def _num(payload: dict, key: str) -> float:
    raw = payload[key]
    if isinstance(raw, bool):
        raise ValueError(key)
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(key)
    return value


def _find_settlement_register(output_chunks: list[str]) -> dict | None:
    for chunk in output_chunks:
        stripped = chunk.lstrip()
        if not stripped.startswith('{'):
            continue
        try:
            data = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(data, dict)
            and isinstance(data.get('consolidation'), dict)
            and isinstance(data.get('bearing'), dict)
            and isinstance(data.get('angular'), dict)
        ):
            return data
    return None


def _apply_settlement_register(data: dict, checks: list[dict], blocking: list[str]) -> None:
    try:
        consolidation = data['consolidation']
        bearing = data['bearing']
        angular = data['angular']
        h_m = _num(consolidation, 'H_m')
        e0 = _num(consolidation, 'e0')
        cc = _num(consolidation, 'Cc')
        sigma0 = _num(consolidation, 'sigma0_kpa')
        dsig = _num(consolidation, 'delta_sigma_kpa')
        sigma_p = _num(consolidation, 'sigma_p_kpa') if consolidation.get('sigma_p_kpa') is not None else None
        cr = _num(consolidation, 'Cr') if consolidation.get('Cr') is not None else None
        s_allow_mm = _num(consolidation, 's_allow_mm') if consolidation.get('s_allow_mm') is not None else None
        reported_mm = _num(consolidation, 'reported_mm')
        b_m = _num(bearing, 'B_m')
        l_m = _num(bearing, 'L_m')
        df_m = _num(bearing, 'Df_m')
        cu_kpa = _num(bearing, 'cu_kpa')
        p_service = _num(bearing, 'P_service_kN')
        reported_fs = _num(bearing, 'reported_fs')
        delta_mm = _num(angular, 'delta_mm')
        span_m = _num(angular, 'span_m')
        s_mm = primary_consolidation_settlement_mm(h_m, e0, cc, sigma0, dsig, sigma_p, cr)
        fs = undrained_net_bearing_fs(b_m, l_m, df_m, cu_kpa, p_service)
    except (KeyError, TypeError, ValueError):
        _add(
            checks,
            blocking,
            'settlement_register',
            False,
            'fatal',
            'settlement register is incomplete or non-finite',
            0.0,
            1.0,
        )
        return
    combo = str(data.get('load_combination', '')).replace(' ', '')
    if '1.2' in combo and '1.6' in combo:
        _add(
            checks,
            blocking,
            'service_load',
            False,
            'fatal',
            'settlement load combination is strength-level, not sustained service',
            None,
            None,
        )
    else:
        _add(
            checks,
            blocking,
            'service_load',
            True,
            'info',
            'load combination is not a strength combination',
            1.0,
            1.0,
        )
    if s_allow_mm is not None:
        consol_check = check_primary_consolidation_settlement(
            h_m, e0, cc, sigma0, dsig, s_allow_mm, sigma_p, cr,
        )
        _add(
            checks,
            blocking,
            consol_check.name,
            consol_check.passed,
            consol_check.severity,
            consol_check.message,
            consol_check.measured,
            consol_check.expected,
        )
    elif cr is not None and sigma_p is not None and sigma_p > sigma0 and cr > cc + 1e-12:
        _add(
            checks,
            blocking,
            'primary_consolidation_settlement',
            False,
            'major',
            'Cr exceeds Cc; the recompression index cannot be steeper than the virgin line',
            cr,
            cc,
        )
    settlement_ok = abs(reported_mm - s_mm) <= max(0.5, 0.02 * abs(s_mm))
    _add(
        checks,
        blocking,
        'consolidation_log10',
        settlement_ok,
        'info' if settlement_ok else 'fatal',
        'reported primary settlement matches log10 consolidation'
        if settlement_ok
        else 'reported primary settlement does not match log10 consolidation',
        reported_mm,
        None,
    )
    bearing_check = check_undrained_bearing_capacity(b_m, l_m, df_m, cu_kpa, p_service)
    _add(
        checks,
        blocking,
        bearing_check.name,
        bearing_check.passed,
        bearing_check.severity,
        bearing_check.message,
        bearing_check.measured,
        bearing_check.expected,
    )
    fs_ok = abs(reported_fs - fs) <= 0.05
    _add(
        checks,
        blocking,
        'reported_fs',
        fs_ok,
        'info' if fs_ok else 'fatal',
        'reported bearing FS matches Skempton net FS'
        if fs_ok
        else 'reported bearing FS does not match Skempton net FS',
        reported_fs,
        None,
    )
    distort = check_angular_distortion(delta_mm, span_m)
    _add(
        checks,
        blocking,
        distort.name,
        distort.passed,
        distort.severity,
        distort.message,
        distort.measured,
        distort.expected,
    )


def _texts_from_directory(root: Path) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {rel: [] for rel in required_relative_paths()}
    for rel in found:
        for file_path in _files_under_dir(root / rel):
            found[rel].append(file_path.read_text(encoding='utf-8', errors='replace'))
    return found


def _texts_from_zip(path: Path) -> tuple[dict[str, list[str]] | None, str | None]:
    try:
        with zipfile.ZipFile(path, 'r') as archive:
            corrupt_member = archive.testzip()
            if corrupt_member is not None:
                return None, f'corrupt ZIP archive member: {corrupt_member}'
            found: dict[str, list[str]] = {rel: [] for rel in required_relative_paths()}
            file_count = 0
            for info in archive.infolist():
                if info.is_dir() or info.file_size <= 0:
                    continue
                file_count += 1
                name = info.filename.lstrip('/')
                for rel in found:
                    if name.startswith(rel + '/'):
                        raw = archive.read(info)
                        found[rel].append(raw.decode('utf-8', errors='replace'))
            if file_count == 0:
                return None, 'ZIP archive is empty'
            return found, None
    except (zipfile.BadZipFile, OSError):
        return None, 'corrupt or unreadable ZIP archive'


def verify_deliverables(root_dir: str | Path, final_message: str = '') -> dict:
    '''Verify TASK_SPEC deliverable paths, numeric output, and the final message.

    root_dir may be a directory containing filesystem/, app/output/, and
    app/tools/.apps_data/, a directory containing one submission ZIP, or a ZIP path.
    '''
    root = Path(root_dir)
    if not root.exists():
        return _pack(
            [{
                'name': 'root_exists',
                'passed': False,
                'severity': 'fatal',
                'message': f'root not found: {root}',
                'measured': 0.0,
                'expected': 1.0,
            }],
            [f'root not found: {root}'],
        )
    if root.is_file():
        texts, error = _texts_from_zip(root) if root.suffix.lower() == '.zip' else (None, 'root file is not a ZIP archive')
        if error is not None or texts is None:
            message = error or 'unreadable package'
            return _pack(
                [{
                    'name': 'archive',
                    'passed': False,
                    'severity': 'fatal',
                    'message': message,
                    'measured': 0.0,
                    'expected': 1.0,
                }],
                [message],
            )
        return _verify_tree_texts(texts, final_message)

    rels = required_relative_paths()
    if all((root / rel).is_dir() for rel in rels):
        return _verify_tree_texts(_texts_from_directory(root), final_message)

    zips = sorted(item for item in root.iterdir() if item.is_file() and item.suffix.lower() == '.zip')
    if zips:
        texts, error = _texts_from_zip(zips[0])
        if error is not None or texts is None:
            message = error or 'unreadable package'
            return _pack(
                [{
                    'name': 'archive',
                    'passed': False,
                    'severity': 'fatal',
                    'message': message,
                    'measured': 0.0,
                    'expected': 1.0,
                }],
                [message],
            )
        return _verify_tree_texts(texts, final_message)
    return _verify_tree_texts(_texts_from_directory(root), final_message)
