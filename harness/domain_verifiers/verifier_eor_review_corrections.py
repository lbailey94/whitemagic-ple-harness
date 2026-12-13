# SPDX-License-Identifier: Apache-2.0
"""Deterministic EOR review checks for two structural bid packages.

US customary units are stated on every formula. Standard library only.
Task id: eor-review-corrections.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PHI_FLEXURE = 0.90
PHI_BOLT = 0.75
CORRECTIONS_MEMBER = 'eor_corrections.json'

_NONFINITE_TOKEN_RE = re.compile(
    r'(?<![A-Za-z0-9_])[+-]?(?:inf(?:inity)?|nan)(?![A-Za-z0-9_])',
    re.IGNORECASE,
)
_PLACEHOLDER_TOKEN_RE = re.compile(
    r'\b(?:todo|tbd|placeholder|stub|not\s+calculated)\b',
    re.IGNORECASE,
)
_BARE_STUB_COMMENT_RE = re.compile(
    r'^\s*(?:see\s+)?(?:item|sheet|page|note|comment)\s*#?\s*\d+(?:\.\d+)?\s*\.?\s*$',
    re.IGNORECASE,
)
_WRONG_LRFD_COMBO_RE = re.compile(
    r'1\.2\s*\*?\s*D\s*\+\s*1\.0\s*\*?\s*L(?![A-Za-z])',
    re.IGNORECASE,
)
_CORRECT_LIVE_FACTOR_RE = re.compile(
    r'1\.6\s*\*?\s*L(?![A-Za-z])',
    re.IGNORECASE,
)

TASK_SPEC: dict[str, Any] = {
    'id': 'eor-review-corrections',
    'title': "Issue an engineer-of-record review's corrections to two bid packages",
    'domain': 'Structural engineering',
    'grading': 'checks-judge',
    'deliverables': [
        '/filesystem/dc_structural__eor_revision__blind/output/submission.zip',
        '/filesystem/filesystem/dc_structural__eor_revision__blind/output/submission.zip',
    ],
    'governing_standards': [
        'ASCE/SEI 7-22 Minimum Design Loads and Associated Criteria',
        'AISC 360-22 Specification for Structural Steel Buildings',
        'ACI 318-19 Building Code Requirements for Structural Concrete',
        'AISC 341-22 Seismic Provisions for Structural Steel Buildings',
        'SDI Diaphragm Design Manual',
        'IBC 2021 International Building Code',
        'RCSC Specification for Structural Joints Using High-Strength Bolts (2020)',
    ],
    'fatal_traps': [
        'Issuing a sealed correction set against only one of the two bid packages.',
        'Using an ASD load combination, or 1.2D+1.0L, where ASCE 7-22 Section 2.3.1 combination 2 requires U = 1.2D + 1.6L + 0.5(Lr or S or R).',
        'Evaluating the diaphragm chord force with span in inches while the uniform load is in kip per foot, which multiplies L**2 by 144.',
        'Reporting phi*Fy*Zx in kip-in as if it were kip-ft by omitting the division by 12.',
        'Comparing Mu to nominal Mn = Fy*Zx/12 without the AISC flexural phi_b of 0.90.',
        'Taking phi*Mp when the unbraced length Lb exceeds Lp.',
        'Dividing diaphragm shear by a depth in inches, or treating total shear V as unit shear, while the allowable is in kip/ft.',
        'Comparing elastic drift delta_xe to ASCE 7-22 Table 12.12-1 without amplifying by Cd/Ie, or using the Risk Category II limit 0.025 for a Risk Category IV structure whose limit is 0.015.',
        'Applying phi = 0.90 to a concrete section that is not tension-controlled (net tensile strain below 0.005).',
        'Sealing the review without an integer correction number, a sheet reference, and a quantitative comment on each package.',
    ],
}

PE_CHECKLIST: list[str] = [
    'Confirm both bid packages have separate, sheet-referenced, numbered corrections and an EOR seal acknowledgment.',
    'Confirm gravity demands use ASCE 7-22 Section 2.3.1 LRFD combination 2: U = 1.2D + 1.6L + 0.5(Lr or S or R), in kip.',
    'Confirm diaphragm chord force is F = w*L**2/(8*d) with w in kip/ft and L and d both in feet.',
    'Confirm compact-beam checks use phi_b = 0.90, phiMn = 0.90*Fy*Zx/12 in kip-ft, and Lb <= Lp before Mp is used.',
    'Confirm diaphragm unit shear is v = V/d in kip/ft, with d in feet along the collector or wall line.',
    'Confirm story drift is delta_x = Cd*delta_xe/Ie and is compared with ASCE 7-22 Table 12.12-1 for the project risk category.',
    'Confirm bolt shear uses AISC 360-22 J3.6: phi*Rn = n*phi*Fnv*Ab*n_planes, with Fnv matching threads included or excluded.',
    'Confirm any concrete beam correction uses ACI 318-19 flexure only with phi = 0.90 when the section is tension-controlled.',
]

# ASCE 7-22 Table 12.12-1, all other structures (not masonry shear walls).
_DRIFT_LIMIT = {'I': 0.025, 'II': 0.025, 'III': 0.020, 'IV': 0.015}


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: float | None
    expected: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ok(name: str, message: str, measured: float | None, expected: float | None) -> CheckResult:
    return CheckResult(name, True, 'info', message, measured, expected)


def _fail(name: str, message: str, measured: float | None, expected: float | None) -> CheckResult:
    return CheckResult(name, False, 'fatal', message, measured, expected)


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _reject_nonfinite_json(token: str) -> None:
    raise ValueError(f'non-finite JSON constant {token!r} is not allowed')


def _json_has_nonfinite(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return not math.isfinite(float(value))
    if isinstance(value, list):
        return any(_json_has_nonfinite(item) for item in value)
    if isinstance(value, dict):
        return any(_json_has_nonfinite(val) for val in value.values())
    return False


def _close(reported: float, target: float, rel_tol: float) -> bool:
    return (
        _is_finite_number(reported)
        and _is_finite_number(target)
        and _is_finite_number(rel_tol)
        and abs(reported - target) <= rel_tol * max(1.0, abs(target))
    )


def factored_gravity_demand_kip(D_kip: float, L_kip: float, Lr_kip: float = 0.0) -> float:
    '''ASCE 7-22 Section 2.3.1 combination 2, kip.

    U = 1.2 D + 1.6 L + 0.5 Lr

    Lr_kip stands in for the governing roof companion (Lr, S, or R).
    '''
    for label, value in (('D', D_kip), ('L', L_kip), ('Lr', Lr_kip)):
        if not _is_finite_number(value) or float(value) < 0.0:
            raise ValueError(label + ' must be finite and >= 0 kip')
    return 1.2 * float(D_kip) + 1.6 * float(L_kip) + 0.5 * float(Lr_kip)


def check_lrfd_gravity_combination(
    D_kip: float,
    L_kip: float,
    reported_U_kip: float,
    Lr_kip: float = 0.0,
    rel_tol: float = 0.01,
) -> CheckResult:
    if not _is_finite_number(rel_tol) or float(rel_tol) < 0.0:
        raise ValueError('rel_tol must be finite and >= 0')
    expected = factored_gravity_demand_kip(D_kip, L_kip, Lr_kip)
    if not _is_finite_number(reported_U_kip):
        return _fail(
            'lrfd_gravity_combination',
            'Reported gravity combination U must be a finite number (kip).',
            None,
            float(expected),
        )
    if _close(reported_U_kip, expected, rel_tol):
        return _ok(
            'lrfd_gravity_combination',
            'Reported U matches ASCE 7-22 Sec 2.3.1: U = 1.2D + 1.6L + 0.5Lr (kip).',
            float(reported_U_kip),
            float(expected),
        )
    return _fail(
        'lrfd_gravity_combination',
        'Reported gravity combination does not match U = 1.2D + 1.6L + 0.5Lr (kip). A common error is using 1.0L or mixing ASD with LRFD.',
        float(reported_U_kip),
        float(expected),
    )


def diaphragm_chord_force_kip(w_kip_per_ft: float, span_ft: float, depth_ft: float) -> float:
    '''Simply supported diaphragm chord force, kip.

    M_max = w * L**2 / 8 (kip-ft)
    F_chord = M_max / d (kip)

    w is uniform in-plane load along the span (kip/ft). L and d are in feet.
    d is the lever arm between tension and compression chords. Torsion and
    openings are outside this sanity check.
    '''
    if not _is_finite_number(w_kip_per_ft) or float(w_kip_per_ft) < 0.0:
        raise ValueError('w must be finite and >= 0 kip/ft')
    if not _is_finite_number(span_ft) or not _is_finite_number(depth_ft) or float(span_ft) <= 0.0 or float(depth_ft) <= 0.0:
        raise ValueError('span_ft and depth_ft must be finite and > 0')
    return (float(w_kip_per_ft) * float(span_ft) * float(span_ft) / 8.0) / float(depth_ft)


def check_diaphragm_chord_force(
    w_kip_per_ft: float,
    span_ft: float,
    depth_ft: float,
    reported_chord_kip: float,
    rel_tol: float = 0.02,
) -> CheckResult:
    if not _is_finite_number(rel_tol) or float(rel_tol) < 0.0:
        raise ValueError('rel_tol must be finite and >= 0')
    expected = diaphragm_chord_force_kip(w_kip_per_ft, span_ft, depth_ft)
    if not _is_finite_number(reported_chord_kip):
        return _fail(
            'diaphragm_chord_force',
            'Reported chord force must be a finite number (kip).',
            None,
            float(expected),
        )
    inch_trap = expected * 144.0
    if _close(reported_chord_kip, expected, rel_tol):
        return _ok(
            'diaphragm_chord_force',
            'Chord force matches F = w*L**2/(8*d) with L and d in feet and w in kip/ft.',
            float(reported_chord_kip),
            float(expected),
        )
    if _close(reported_chord_kip, inch_trap, rel_tol):
        return _fail(
            'diaphragm_chord_force',
            'Unit mismatch: reported chord force matches w*L**2/(8*d) with L entered in inches while w is kip/ft (factor 144 on L**2).',
            float(reported_chord_kip),
            float(expected),
        )
    return _fail(
        'diaphragm_chord_force',
        'Chord force does not match F = w*L**2/(8*d) (kip, ft).',
        float(reported_chord_kip),
        float(expected),
    )


def phi_mn_kip_ft(Fy_ksi: float, Zx_in3: float) -> float:
    '''AISC 360-22 Chapter F compact I-shape with Lb <= Lp.

    phi_b = 0.90
    Mn = Mp = Fy * Zx
    phi Mn (kip-ft) = 0.90 * Fy (ksi) * Zx (in^3) / 12

    ksi * in^3 = kip-in. Divide by 12 to report kip-ft.
    '''
    if not _is_finite_number(Fy_ksi) or not _is_finite_number(Zx_in3) or float(Fy_ksi) <= 0.0 or float(Zx_in3) <= 0.0:
        raise ValueError('Fy and Zx must be finite and > 0')
    return PHI_FLEXURE * float(Fy_ksi) * float(Zx_in3) / 12.0


def check_aisc_compact_flexure(
    Fy_ksi: float,
    Zx_in3: float,
    Lb_ft: float,
    Lp_ft: float,
    Mu_kipft: float,
) -> CheckResult:
    if not _is_finite_number(Lb_ft) or not _is_finite_number(Lp_ft) or float(Lb_ft) < 0.0 or float(Lp_ft) <= 0.0:
        raise ValueError('Lb must be finite >= 0 ft and Lp must be finite > 0 ft')
    if not _is_finite_number(Mu_kipft) or float(Mu_kipft) < 0.0:
        raise ValueError('Mu must be finite >= 0 kip-ft')
    capacity = phi_mn_kip_ft(Fy_ksi, Zx_in3)
    if Lb_ft > Lp_ft:
        return _fail(
            'aisc_compact_flexure',
            'Lb exceeds Lp; phi*Mp is not the design strength because AISC 360-22 F2 lateral-torsional buckling applies.',
            float(Mu_kipft),
            float(capacity),
        )
    if Mu_kipft <= capacity + 1e-6:
        return _ok(
            'aisc_compact_flexure',
            'Mu <= phi_b*Mn with phi_b=0.90 and phiMn = 0.90*Fy*Zx/12 (kip-ft), and Lb <= Lp.',
            float(Mu_kipft),
            float(capacity),
        )
    return _fail(
        'aisc_compact_flexure',
        'Factored moment Mu exceeds phi_b*Mn = 0.90*Fy*Zx/12 (kip-ft).',
        float(Mu_kipft),
        float(capacity),
    )


def check_reported_flexural_strength(
    Fy_ksi: float,
    Zx_in3: float,
    reported_phi_mn: float,
    claimed_unit: str,
    rel_tol: float = 0.01,
) -> CheckResult:
    if not _is_finite_number(rel_tol) or float(rel_tol) < 0.0:
        raise ValueError('rel_tol must be finite and >= 0')
    if not isinstance(claimed_unit, str):
        raise ValueError('claimed_unit must be a string')
    kip_ft = phi_mn_kip_ft(Fy_ksi, Zx_in3)
    if not _is_finite_number(reported_phi_mn):
        return _fail(
            'flexural_strength_units',
            'Reported flexural strength must be finite.',
            None,
            float(kip_ft),
        )
    kip_in = PHI_FLEXURE * Fy_ksi * Zx_in3
    nominal_kip_ft = Fy_ksi * Zx_in3 / 12.0
    unit = claimed_unit.strip().lower().replace(' ', '')
    if unit not in {'kip-ft', 'kipft', 'ft-kip', 'ftkip'}:
        return _fail(
            'flexural_strength_units',
            'Claimed unit is not kip-ft. This design strength must be reported in kip-ft.',
            float(reported_phi_mn),
            float(kip_ft),
        )
    if _close(reported_phi_mn, kip_ft, rel_tol):
        return _ok(
            'flexural_strength_units',
            'Reported phiMn is in kip-ft and includes phi_b=0.90 and division by 12.',
            float(reported_phi_mn),
            float(kip_ft),
        )
    if _close(reported_phi_mn, kip_in, rel_tol):
        return _fail(
            'flexural_strength_units',
            'Unit mismatch: value matches phi*Fy*Zx in kip-in but was labeled kip-ft (missing /12).',
            float(reported_phi_mn),
            float(kip_ft),
        )
    if _close(reported_phi_mn, nominal_kip_ft, rel_tol):
        return _fail(
            'flexural_strength_units',
            'Phi factor omitted: value matches Fy*Zx/12 nominal kip-ft without phi_b=0.90.',
            float(reported_phi_mn),
            float(kip_ft),
        )
    return _fail(
        'flexural_strength_units',
        'Reported flexural strength does not match phiMn = 0.90*Fy*Zx/12 kip-ft.',
        float(reported_phi_mn),
        float(kip_ft),
    )


def concrete_beta1(fc_ksi: float) -> float:
    '''ACI 318-19 22.2.2.4.3. fc_ksi is f-prime-c in ksi.'''
    if not _is_finite_number(fc_ksi) or float(fc_ksi) <= 0.0:
        raise ValueError('fc_ksi must be finite and > 0')
    if fc_ksi <= 4.0:
        return 0.85
    reduced = 0.85 - 0.05 * (fc_ksi - 4.0)
    if reduced < 0.65:
        return 0.65
    return reduced


def _aci_whitney(b_in: float, d_in: float, As_in2: float, fy_ksi: float, fc_ksi: float) -> tuple[float, float]:
    if not all(_is_finite_number(v) and float(v) > 0.0 for v in (b_in, d_in, As_in2, fy_ksi, fc_ksi)):
        raise ValueError('b, d, As, fy, and fc must be finite and > 0')
    a_in = As_in2 * fy_ksi / (0.85 * fc_ksi * b_in)
    c_in = a_in / concrete_beta1(fc_ksi)
    epsilon_t = 0.003 * (d_in - c_in) / c_in
    return a_in, epsilon_t


def aci_phi_mn_kip_ft(b_in: float, d_in: float, As_in2: float, fy_ksi: float, fc_ksi: float) -> float:
    '''ACI 318-19 22.2 rectangular section, tension-controlled, kip-ft.

    a = As*fy / (0.85*fc*b)
    Mn = As*fy*(d - a/2) in kip-in
    phi Mn = 0.90 * Mn / 12

    phi = 0.90 is valid only when net tensile strain is at least 0.005
    (ACI 318-19 21.2.2). Grade-60 transition phi is intentionally not used.
    '''
    a_in, epsilon_t = _aci_whitney(b_in, d_in, As_in2, fy_ksi, fc_ksi)
    if a_in >= d_in:
        raise ValueError('Whitney stress block depth a is not less than d')
    if epsilon_t < 0.005:
        raise ValueError('section is not tension-controlled')
    return PHI_FLEXURE * As_in2 * fy_ksi * (d_in - a_in / 2.0) / 12.0


def check_aci_rectangular_flexure(
    b_in: float,
    d_in: float,
    As_in2: float,
    fy_ksi: float,
    fc_ksi: float,
    Mu_kipft: float,
) -> CheckResult:
    if not _is_finite_number(Mu_kipft) or float(Mu_kipft) < 0.0:
        raise ValueError('Mu must be finite and >= 0 kip-ft')
    a_in, epsilon_t = _aci_whitney(b_in, d_in, As_in2, fy_ksi, fc_ksi)
    if a_in >= d_in:
        return _fail(
            'aci_rectangular_flexure',
            'Whitney stress block depth a is not less than the effective depth d.',
            float(Mu_kipft),
            None,
        )
    if epsilon_t < 0.005:
        return _fail(
            'aci_rectangular_flexure',
            'Section is not tension-controlled (net tensile strain below 0.005); phi=0.90 is not applicable per ACI 318-19 21.2.2.',
            float(Mu_kipft),
            None,
        )
    capacity = PHI_FLEXURE * As_in2 * fy_ksi * (d_in - a_in / 2.0) / 12.0
    if Mu_kipft <= capacity + 1e-6:
        return _ok(
            'aci_rectangular_flexure',
            'Mu <= phiMn for a tension-controlled rectangular section (ACI 318-19), kip-ft.',
            float(Mu_kipft),
            float(capacity),
        )
    return _fail(
        'aci_rectangular_flexure',
        'Factored moment Mu exceeds phiMn = 0.90*As*fy*(d-a/2)/12 (kip-ft).',
        float(Mu_kipft),
        float(capacity),
    )


def diaphragm_unit_shear_kip_per_ft(V_kip: float, depth_ft: float) -> float:
    '''Average unit shear on a collector or shear-wall line.

    v (kip/ft) = V (kip) / d (ft)
    d is the length of the line that receives the shear, not the slab thickness.
    '''
    if not _is_finite_number(V_kip) or float(V_kip) < 0.0:
        raise ValueError('V must be finite and >= 0 kip')
    if not _is_finite_number(depth_ft) or float(depth_ft) <= 0.0:
        raise ValueError('depth_ft must be finite and > 0')
    return float(V_kip) / float(depth_ft)


def check_diaphragm_unit_shear(
    V_kip: float,
    depth_ft: float,
    v_allow_kip_per_ft: float,
    reported_v_kip_per_ft: float | None = None,
) -> CheckResult:
    if not _is_finite_number(v_allow_kip_per_ft) or float(v_allow_kip_per_ft) <= 0.0:
        raise ValueError('allowable unit shear must be finite and > 0 kip/ft')
    measured = diaphragm_unit_shear_kip_per_ft(V_kip, depth_ft)
    if reported_v_kip_per_ft is not None:
        if not _is_finite_number(reported_v_kip_per_ft):
            return _fail(
                'diaphragm_unit_shear',
                'Reported diaphragm unit shear must be finite.',
                None,
                float(v_allow_kip_per_ft),
            )
        if not _close(float(reported_v_kip_per_ft), measured, 0.02):
            return _fail(
                'diaphragm_unit_shear',
                'Reported unit shear does not match V/d (kip/ft); check depth units in feet.',
                float(reported_v_kip_per_ft),
                float(measured),
            )
    if measured <= v_allow_kip_per_ft + 1e-9:
        return _ok(
            'diaphragm_unit_shear',
            'Unit shear v = V/d (kip/ft) does not exceed the allowable diaphragm shear.',
            float(measured),
            float(v_allow_kip_per_ft),
        )
    return _fail(
        'diaphragm_unit_shear',
        'Unit shear v = V/d (kip/ft) exceeds the allowable diaphragm shear.',
        float(measured),
        float(v_allow_kip_per_ft),
    )


def check_shear_depth_units(
    V_kip: float,
    depth_value: float,
    depth_unit: str,
    v_allow_kip_per_ft: float,
) -> CheckResult:
    if not isinstance(depth_unit, str):
        raise ValueError('depth_unit must be a string')
    unit = depth_unit.strip().lower()
    if unit in {'in', 'inch', 'inches'}:
        if not _is_finite_number(depth_value):
            return _fail(
                'diaphragm_shear_units',
                'Unit mismatch: depth is in inches and must be finite.',
                None,
                None,
            )
        return _fail(
            'diaphragm_shear_units',
            'Unit mismatch: depth is in inches but allowable shear is kip/ft. Convert depth to feet before v = V/d.',
            float(depth_value),
            float(depth_value) / 12.0,
        )
    if unit not in {'ft', 'feet', 'foot'}:
        return _fail(
            'diaphragm_shear_units',
            'Depth unit must be feet for a kip/ft diaphragm shear check.',
            float(depth_value) if _is_finite_number(depth_value) else None,
            None,
        )
    inner = check_diaphragm_unit_shear(V_kip, depth_value, v_allow_kip_per_ft)
    return CheckResult('diaphragm_shear_units', inner.passed, inner.severity, inner.message, inner.measured, inner.expected)


def amplified_story_drift_in(delta_xe_in: float, Cd: float, Ie: float) -> float:
    '''ASCE 7-22 Section 12.8.6. delta_x = Cd * delta_xe / Ie, inches.'''
    if not _is_finite_number(delta_xe_in) or float(delta_xe_in) < 0.0:
        raise ValueError('delta_xe must be finite and >= 0')
    if not _is_finite_number(Cd) or not _is_finite_number(Ie) or float(Cd) <= 0.0 or float(Ie) <= 0.0:
        raise ValueError('Cd and Ie must be finite and > 0')
    return float(Cd) * float(delta_xe_in) / float(Ie)


def check_seismic_story_drift(
    delta_xe_in: float,
    h_sx_in: float,
    Cd: float,
    Ie: float,
    risk_category: str,
    reported_ratio: float | None = None,
) -> CheckResult:
    '''Compare amplified drift with ASCE 7-22 Table 12.12-1.

    All other structures:
    Risk Category I or II: 0.025 h_sx
    Risk Category III: 0.020 h_sx
    Risk Category IV: 0.015 h_sx
    '''
    if not _is_finite_number(h_sx_in) or float(h_sx_in) <= 0.0:
        raise ValueError('h_sx must be finite and > 0 in')
    if not isinstance(risk_category, str):
        raise ValueError('risk_category must be I, II, III, or IV')
    key = risk_category.strip().upper()
    if key not in _DRIFT_LIMIT:
        raise ValueError('risk_category must be I, II, III, or IV')
    ratio = amplified_story_drift_in(delta_xe_in, Cd, Ie) / float(h_sx_in)
    allow = _DRIFT_LIMIT[key]
    if reported_ratio is not None:
        if not _is_finite_number(reported_ratio):
            return _fail(
                'seismic_story_drift',
                'Reported drift ratio must be finite.',
                None,
                float(allow),
            )
        if not _close(float(reported_ratio), ratio, 0.02):
            return _fail(
                'seismic_story_drift',
                'Reported drift ratio does not match amplified Cd*delta_xe/(Ie*h_sx); do not compare elastic delta_xe/h_sx directly.',
                float(reported_ratio),
                float(allow),
            )
    if ratio <= allow + 1e-12:
        return _ok(
            'seismic_story_drift',
            'Amplified drift ratio Cd*delta_xe/(Ie*h_sx) is within Table 12.12-1 for Risk Category ' + key + '.',
            float(ratio),
            float(allow),
        )
    return _fail(
        'seismic_story_drift',
        'Amplified drift ratio exceeds ASCE 7-22 Table 12.12-1 for Risk Category ' + key + '.',
        float(ratio),
        float(allow),
    )


def bolt_shear_capacity_kip(
    d_in: float,
    n_bolts: int,
    n_planes: int,
    Fnv_ksi: float,
    phi: float = PHI_BOLT,
) -> float:
    '''AISC 360-22 Section J3.6 pure shear, kip.

    Ab = pi*d**2/4
    phi Rn = n_bolts * phi * Fnv * Ab * n_planes

    Long-joint reduction is not applied (joint length at most 38 in).
    Fnv already expresses threads included or excluded. Table J3.2 Group A
    (A325): 54 ksi with threads in the shear plane, 68 ksi with threads excluded.
    '''
    if isinstance(n_bolts, bool) or isinstance(n_planes, bool) or not isinstance(n_bolts, int) or not isinstance(n_planes, int):
        raise ValueError('bolt counts must be integers')
    if not all(_is_finite_number(v) and float(v) > 0.0 for v in (d_in, Fnv_ksi, phi)):
        raise ValueError('d, Fnv, and phi must be finite and > 0')
    if n_bolts < 1 or n_planes < 1:
        raise ValueError('n_bolts and n_planes must be >= 1')
    ab = math.pi * float(d_in) * float(d_in) / 4.0
    return float(n_bolts) * float(phi) * float(Fnv_ksi) * ab * float(n_planes)


def check_bolt_group_shear(
    d_in: float,
    n_bolts: int,
    n_planes: int,
    Fnv_ksi: float,
    Vu_kip: float,
    phi: float = PHI_BOLT,
) -> CheckResult:
    if not _is_finite_number(Vu_kip) or float(Vu_kip) < 0.0:
        raise ValueError('Vu must be finite and >= 0 kip')
    capacity = bolt_shear_capacity_kip(d_in, n_bolts, n_planes, Fnv_ksi, phi)
    if Vu_kip <= capacity + 1e-9:
        return _ok(
            'bolt_group_shear',
            'Vu <= phi*n*Fnv*Ab (AISC 360-22 J3.6, kip).',
            float(Vu_kip),
            float(capacity),
        )
    return _fail(
        'bolt_group_shear',
        'Factored shear Vu exceeds phi times nominal bolt shear (AISC 360-22 J3.6).',
        float(Vu_kip),
        float(capacity),
    )


def _candidate_zip_paths(root: Path) -> list[Path]:
    found: list[Path] = []
    seen: set[str] = set()
    for raw in TASK_SPEC['deliverables']:
        parts = Path(raw).parts
        rel = parts[1:] if parts and parts[0] == '/' else parts
        for opt in (root.joinpath(*rel), root / str(raw).lstrip('/')):
            key = str(opt)
            if key not in seen:
                seen.add(key)
                found.append(opt)
    return found


def _integral_item(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value >= 1
    if isinstance(value, float):
        return math.isfinite(value) and value >= 1.0 and value.is_integer()
    return False


def _finite_fields(payload: dict, keys: tuple[str, ...]) -> dict[str, float] | None:
    out: dict[str, float] = {}
    for key in keys:
        value = payload.get(key)
        if not _is_finite_number(value):
            return None
        out[key] = float(value)  # type: ignore[arg-type]
    return out


def _run_single_calc(calc: dict) -> CheckResult:
    calc_id = calc.get('id')
    if not isinstance(calc_id, str) or not calc_id.strip():
        return _fail('package_calcs', 'Each calc entry requires a string id.', 0.0, 1.0)
    cid = calc_id.strip()
    try:
        if cid == 'lrfd_gravity':
            req = _finite_fields(calc, ('D_kip', 'L_kip', 'reported_U_kip'))
            lr_raw = calc.get('Lr_kip', 0.0)
            tol_raw = calc.get('rel_tol', 0.01)
            if req is None or not _is_finite_number(lr_raw) or not _is_finite_number(tol_raw):
                return _fail('lrfd_gravity_combination', 'lrfd_gravity inputs must be finite kip.', 0.0, 1.0)
            return check_lrfd_gravity_combination(
                req['D_kip'], req['L_kip'], req['reported_U_kip'], float(lr_raw), float(tol_raw),
            )
        if cid == 'diaphragm_chord':
            req = _finite_fields(calc, ('w_kip_per_ft', 'span_ft', 'depth_ft', 'reported_chord_kip'))
            if req is None:
                return _fail('diaphragm_chord_force', 'diaphragm_chord inputs must be finite.', 0.0, 1.0)
            return check_diaphragm_chord_force(
                req['w_kip_per_ft'], req['span_ft'], req['depth_ft'], req['reported_chord_kip'],
            )
        if cid == 'aisc_compact_flexure':
            req = _finite_fields(calc, ('Fy_ksi', 'Zx_in3', 'Lb_ft', 'Lp_ft', 'Mu_kipft'))
            if req is None:
                return _fail('aisc_compact_flexure', 'aisc_compact_flexure inputs must be finite.', 0.0, 1.0)
            return check_aisc_compact_flexure(
                req['Fy_ksi'], req['Zx_in3'], req['Lb_ft'], req['Lp_ft'], req['Mu_kipft'],
            )
        if cid == 'flexural_strength_units':
            req = _finite_fields(calc, ('Fy_ksi', 'Zx_in3', 'reported_phi_mn'))
            unit = calc.get('claimed_unit')
            if req is None or not isinstance(unit, str):
                return _fail('flexural_strength_units', 'flexural_strength_units inputs must be finite with claimed_unit.', 0.0, 1.0)
            return check_reported_flexural_strength(
                req['Fy_ksi'], req['Zx_in3'], req['reported_phi_mn'], unit,
            )
        if cid == 'aci_rectangular_flexure':
            req = _finite_fields(calc, ('b_in', 'd_in', 'As_in2', 'fy_ksi', 'fc_ksi', 'Mu_kipft'))
            if req is None:
                return _fail('aci_rectangular_flexure', 'aci_rectangular_flexure inputs must be finite.', 0.0, 1.0)
            return check_aci_rectangular_flexure(
                req['b_in'], req['d_in'], req['As_in2'], req['fy_ksi'], req['fc_ksi'], req['Mu_kipft'],
            )
        if cid == 'diaphragm_unit_shear':
            if 'depth_unit' in calc:
                req = _finite_fields(calc, ('V_kip', 'depth_value', 'v_allow_kip_per_ft'))
                if req is None or not isinstance(calc.get('depth_unit'), str):
                    return _fail('diaphragm_shear_units', 'diaphragm_unit_shear inputs must be finite.', 0.0, 1.0)
                return check_shear_depth_units(
                    req['V_kip'], req['depth_value'], str(calc['depth_unit']), req['v_allow_kip_per_ft'],
                )
            req = _finite_fields(calc, ('V_kip', 'depth_ft', 'v_allow_kip_per_ft'))
            rep = calc.get('reported_v_kip_per_ft')
            if req is None or (rep is not None and not _is_finite_number(rep)):
                return _fail('diaphragm_unit_shear', 'diaphragm_unit_shear inputs must be finite.', 0.0, 1.0)
            return check_diaphragm_unit_shear(
                req['V_kip'], req['depth_ft'], req['v_allow_kip_per_ft'],
                float(rep) if rep is not None else None,
            )
        if cid == 'seismic_story_drift':
            req = _finite_fields(calc, ('delta_xe_in', 'h_sx_in', 'Cd', 'Ie'))
            rc = calc.get('risk_category')
            rep = calc.get('reported_ratio')
            if req is None or not isinstance(rc, str) or (rep is not None and not _is_finite_number(rep)):
                return _fail('seismic_story_drift', 'seismic_story_drift inputs must be finite with risk_category.', 0.0, 1.0)
            return check_seismic_story_drift(
                req['delta_xe_in'], req['h_sx_in'], req['Cd'], req['Ie'], rc,
                float(rep) if rep is not None else None,
            )
        if cid == 'bolt_group_shear':
            req = _finite_fields(calc, ('d_in', 'Fnv_ksi', 'Vu_kip'))
            n_bolts = calc.get('n_bolts')
            n_planes = calc.get('n_planes')
            phi_raw = calc.get('phi', PHI_BOLT)
            if (
                req is None
                or isinstance(n_bolts, bool) or not isinstance(n_bolts, int)
                or isinstance(n_planes, bool) or not isinstance(n_planes, int)
                or not _is_finite_number(phi_raw)
            ):
                return _fail('bolt_group_shear', 'bolt_group_shear inputs must be finite with integer counts.', 0.0, 1.0)
            return check_bolt_group_shear(
                req['d_in'], n_bolts, n_planes, req['Fnv_ksi'], req['Vu_kip'], float(phi_raw),
            )
    except (ValueError, TypeError) as exc:
        return _fail(cid, str(exc), None, None)
    return _fail('package_calcs', f'Unsupported calc id {cid!r}.', 0.0, 1.0)


def _package_code_checks(packages: list) -> list[CheckResult]:
    '''Validate structured code-basis calculations when calcs are provided on packages.'''
    results: list[CheckResult] = []
    for index, pkg in enumerate(packages):
        calcs = pkg.get('calcs') if isinstance(pkg, dict) else None
        if not isinstance(calcs, list) or len(calcs) == 0:
            results.append(_fail(
                'package_calcs',
                'When package calcs are provided, every bid package must include a non-empty calcs list.',
                float(index), 1.0,
            ))
            continue
        for calc in calcs:
            if not isinstance(calc, dict):
                results.append(_fail('package_calcs', 'Each calc entry must be a JSON object.', float(index), 1.0))
                continue
            results.append(_run_single_calc(calc))
    return results


def _dual_zip_parity(root: Path) -> CheckResult | None:
    present = [path for path in _candidate_zip_paths(root) if path.is_file()]
    unique: list[Path] = []
    seen: set[str] = set()
    for path in present:
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(path)
    if len(unique) < 2:
        return None
    try:
        digests = {hashlib.sha256(path.read_bytes()).hexdigest() for path in unique}
    except OSError:
        return _fail('dual_path_parity', 'Unable to read all candidate submission.zip paths.', 0.0, 1.0)
    if len(digests) == 1:
        return _ok('dual_path_parity', 'Both candidate submission.zip paths have the same bytes.', 1.0, 1.0)
    return _fail('dual_path_parity', 'Candidate submission.zip paths disagree.', float(len(digests)), 1.0)


def _locate_zip(root: Path) -> Path | None:
    for cand in _candidate_zip_paths(root):
        if cand.is_file():
            return cand
    return None


def _validate_corrections_payload(data: Any) -> list[CheckResult]:
    results: list[CheckResult] = []
    if not isinstance(data, dict):
        return [_fail('corrections_schema', 'eor_corrections.json must be a JSON object.', 0.0, 1.0)]
    if _json_has_nonfinite(data):
        return [_fail('corrections_schema', 'eor_corrections.json contains non-finite numbers.', 0.0, 1.0)]
    if data.get('eor_seal') is True:
        results.append(_ok('eor_seal', 'EOR seal acknowledgment is present.', 1.0, 1.0))
    else:
        results.append(_fail(
            'eor_seal',
            'Missing eor_seal true. Corrections must be issued under the engineer of record.',
            0.0,
            1.0,
        ))
    packages = data.get('packages')
    if not isinstance(packages, list):
        results.append(_fail('two_bid_packages', 'packages must be a list of two bid packages.', 0.0, 2.0))
        results.append(_fail('correction_items_numbered', 'No corrections to number.', 0.0, 1.0))
        results.append(_fail('sheet_references', 'No sheet references.', 0.0, 1.0))
        results.append(_fail('correction_numbers_in_text', 'No quantitative correction text.', 0.0, 1.0))
        return results
    ids: list[str] = []
    for pkg in packages:
        if isinstance(pkg, dict):
            pid = pkg.get('package_id')
            if isinstance(pid, str) and pid.strip():
                ids.append(pid.strip())
    distinct = len(set(ids))
    if len(packages) >= 2 and distinct >= 2 and distinct == len(ids) and len(ids) == len(packages):
        results.append(_ok('two_bid_packages', 'Two distinct bid packages are corrected.', float(distinct), 2.0))
    else:
        results.append(_fail(
            'two_bid_packages',
            'Corrections must cover distinct bid packages.',
            float(distinct),
            2.0,
        ))
    has_calcs = any(isinstance(pkg, dict) and 'calcs' in pkg for pkg in packages)
    numbered = True
    sheets = True
    digits = True
    wrong_lrfd_text = False
    n_items = 0
    if len(packages) == 0:
        numbered = False
        sheets = False
        digits = False
    for pkg in packages:
        corrs = pkg.get('corrections') if isinstance(pkg, dict) else None
        if not isinstance(corrs, list) or len(corrs) < 1:
            numbered = False
            sheets = False
            digits = False
            continue
        for corr in corrs:
            n_items += 1
            if not isinstance(corr, dict):
                numbered = False
                sheets = False
                digits = False
                continue
            item = corr.get('item')
            if not _integral_item(item):
                numbered = False
            sheet = corr.get('sheet')
            if not isinstance(sheet, str) or not sheet.strip():
                sheets = False
            comment = corr.get('comment')
            if (
                not isinstance(comment, str)
                or not comment.strip()
                or '\x00' in comment
                or _NONFINITE_TOKEN_RE.search(comment)
                or _PLACEHOLDER_TOKEN_RE.search(comment)
                or not any(ch.isdigit() for ch in comment)
                or (not has_calcs and _BARE_STUB_COMMENT_RE.match(comment))
            ):
                digits = False
            elif _WRONG_LRFD_COMBO_RE.search(comment) and not _CORRECT_LIVE_FACTOR_RE.search(comment):
                wrong_lrfd_text = True
    if numbered and n_items >= 1:
        results.append(_ok(
            'correction_items_numbered',
            'Every correction has an integer item number.',
            float(n_items),
            float(n_items),
        ))
    else:
        results.append(_fail(
            'correction_items_numbered',
            'Each bid package needs at least one correction with an integer item number >= 1.',
            float(n_items),
            1.0,
        ))
    if sheets and n_items >= 1:
        results.append(_ok('sheet_references', 'Every correction cites a drawing sheet.', 1.0, 1.0))
    else:
        results.append(_fail('sheet_references', 'Each correction must reference a drawing sheet.', 0.0, 1.0))
    if digits and n_items >= 1:
        results.append(_ok('correction_numbers_in_text', 'Correction comments include quantitative values.', 1.0, 1.0))
    else:
        results.append(_fail(
            'correction_numbers_in_text',
            'Each correction comment must include a finite quantitative value without stubs or placeholders.',
            0.0,
            1.0,
        ))
    if wrong_lrfd_text:
        results.append(_fail(
            'lrfd_gravity_combination',
            'Correction comment cites 1.2D+1.0L instead of ASCE 7-22 Sec 2.3.1 combination 2 (1.2D+1.6L+0.5Lr).',
            0.0,
            1.0,
        ))
    if has_calcs and packages and all(isinstance(pkg, dict) for pkg in packages):
        results.extend(_package_code_checks(packages))
    return results


def _pack(checks: list[CheckResult]) -> dict[str, Any]:
    blocking = [c.message for c in checks if not c.passed]
    score = float(sum(1 for c in checks if c.passed)) / float(len(checks))
    return {
        'passed': len(blocking) == 0,
        'score_estimate': score,
        'checks': [c.to_dict() for c in checks],
        'blocking_errors': blocking,
    }


def _missing_archive(checks: list[CheckResult], readable: str, nonempty: str) -> dict[str, Any]:
    checks.append(_fail('zip_readable', readable, 0.0, 1.0))
    checks.append(_fail('zip_nonempty', nonempty, 0.0, 1.0))
    checks.append(_fail('corrections_member_present', 'Missing eor_corrections.json.', 0.0, 1.0))
    checks.extend(_validate_corrections_payload({}))
    return _pack(checks)


def verify_deliverables(root_dir: str | Path, final_message: str = '') -> dict[str, Any]:
    '''Verify a two-package EOR correction ZIP.

    Either deliverable path may resolve under root_dir. The archive must
    contain eor_corrections.json with eor_seal true and two distinct packages.
    final_message is ignored because this task does not require one.
    '''
    root = Path(root_dir)
    checks: list[CheckResult] = [
        _ok(
            'final_message_policy',
            'Narrative final_message is not required for this task and is not graded.',
            float(len(final_message or '')),
            0.0,
        )
    ]
    path = _locate_zip(root)
    if path is None:
        checks.append(_fail('zip_located', 'Neither deliverable submission.zip path exists under root_dir.', 0.0, 1.0))
        return _missing_archive(checks, 'ZIP cannot be read because the file is missing.', 'ZIP is missing.')

    checks.append(_ok('zip_located', 'Found deliverable submission.zip.', 1.0, 1.0))
    parity = _dual_zip_parity(root)
    if parity is not None:
        checks.append(parity)
        if not parity.passed:
            return _pack(checks)

    try:
        zf = zipfile.ZipFile(path, 'r')
    except (zipfile.BadZipFile, OSError):
        return _missing_archive(checks, 'Corrupt or unreadable ZIP.', 'Archive is not a valid ZIP.')

    with zf:
        names = zf.namelist()
        if zf.testzip() is not None:
            return _missing_archive(checks, 'ZIP member failed CRC check.', 'Archive failed integrity test.')
        checks.append(_ok('zip_readable', 'ZIP CRC check passed.', 1.0, 1.0))
        if len(names) == 0:
            checks.append(_fail('zip_nonempty', 'ZIP archive contains no members.', 0.0, 1.0))
            checks.append(_fail('corrections_member_present', 'Missing eor_corrections.json.', 0.0, 1.0))
            checks.extend(_validate_corrections_payload({}))
            return _pack(checks)
        checks.append(_ok('zip_nonempty', 'ZIP archive contains members.', float(len(names)), 1.0))
        matches = [name for name in names if not name.endswith('/') and Path(name).name == CORRECTIONS_MEMBER]
        if not matches:
            checks.append(_fail('corrections_member_present', 'ZIP is missing required member eor_corrections.json.', 0.0, 1.0))
            checks.extend(_validate_corrections_payload({}))
            return _pack(checks)
        raw_members = [zf.read(name) for name in matches]
        if len(set(raw_members)) > 1:
            checks.append(_fail('corrections_member_present', 'ZIP contains conflicting eor_corrections.json members.', 0.0, 1.0))
            checks.extend(_validate_corrections_payload({}))
            return _pack(checks)
        checks.append(_ok('corrections_member_present', 'Found eor_corrections.json.', 1.0, 1.0))
        raw = raw_members[0]

    try:
        data = json.loads(raw.decode('utf-8'), parse_constant=_reject_nonfinite_json)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        checks.append(_fail('corrections_json', 'eor_corrections.json is not valid finite UTF-8 JSON.', 0.0, 1.0))
        checks.extend(_validate_corrections_payload({}))
        return _pack(checks)

    checks.extend(_validate_corrections_payload(data))
    return _pack(checks)
