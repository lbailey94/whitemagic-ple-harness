# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Witness-test scope and schedule checks for municipal PV arrays.

SI units unless a docstring says otherwise: V, A, ohm, megohm, m, W, W/m^2, deg C.
Temperature coefficients are fractional per deg C (not percent).
"""

from __future__ import annotations

import csv
import json
import math
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable


TASK_SPEC: dict[str, Any] = {
    "id": "solar-witness-test-package",
    "title": "Witness-test scope and schedule for municipal solar arrays",
    "domain": "Electrical engineering",
    "grading": "rubric",
    "deliverables": [
        "/filesystem/",
        "/app/output/",
        "/app/tools/.apps_data/",
    ],
    "governing_standards": [
        "NFPA 70-2023 NEC Articles 690 and 705",
        "IEEE 1547-2018",
        "IEC 62446-1:2016",
        "IEC 61724-1:2021",
        "UL 1741",
        "ASTM E2848-13",
    ],
    "fatal_traps": [
        "Using STC open-circuit voltage with no NEC 690.7 cold-temperature correction, so string voltage exceeds the inverter maximum at the record-low ambient.",
        "Treating the crystalline-silicon Voc temperature coefficient as positive, which understates cold-weather string voltage.",
        "Sizing PV source-circuit conductors to Isc only and omitting the NEC 690.8(A) 125 percent maximum-current factor.",
        "Setting overcurrent-device rating below 125 percent of the NEC 690.8(A) maximum current.",
        "Computing DC voltage drop from one-way conductor resistance and omitting the out-and-back loop.",
        "Entering conductor length in feet while resistance is specified per meter.",
        "Comparing an ohm reading directly with the IEC 62446-1 megohm limit, or accepting insulation resistance below the system-voltage class minimum.",
        "Quoting performance ratio against nameplate STC watts with no plane-of-array irradiance or cell-temperature translation per IEC 61724-1.",
        "Scheduling category-2 I-V witness tests below 700 W/m^2 or sampling fewer than 10 percent of source circuits on arrays of 10 or more strings.",
        "Accepting a PCC voltage outside the IEEE 1547-2018 continuous region of 0.88 pu to 1.10 pu.",
    ],
}

IEEE1547_V_MIN_PU = 0.88
IEEE1547_V_MAX_PU = 1.10
BETA_VOC_MIN_MAGNITUDE = 0.001
INSULATION_MEGOHM_SANITY_MAX = 5000.0
_NONFINITE_STR_TOKENS = frozenset(
    {"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity", "nan"}
)
_TEXT_NONFINITE_ASSIGN_RE = re.compile(
    r"(?i)\b[A-Za-z][A-Za-z0-9_]{0,40}\s*[:=]\s*[+-]?(?:inf(?:inity)?|nan)\b"
)


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: float
    expected: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _all_finite(*values: Any) -> bool:
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if not math.isfinite(float(value)):
            return False
    return True


def check_nec6907_cold_voc(
    v_oc_stc_v: float,
    beta_voc_per_c: float,
    t_min_c: float,
    n_series: int,
    v_equipment_max_v: float,
) -> CheckResult:
    """NEC 690.7 maximum voltage of a series PV source circuit.

    V_oc_cold = V_oc_stc * (1 + beta_voc_per_c * (T_min_c - 25))
    V_string = n_series * V_oc_cold
    beta_voc_per_c is 1/deg C and is negative for crystalline silicon.
    T_min_c must lie in [-60, 25).
    Passes only when the coefficient is negative per-unit and V_string is at
    or below the equipment maximum voltage.
    """
    name = "nec6907_cold_voc"
    if not _all_finite(v_oc_stc_v, beta_voc_per_c, t_min_c, n_series, v_equipment_max_v):
        return CheckResult(
            name,
            False,
            "fatal",
            "Non-finite cold-Voc inputs.",
            -1.0,
            float(v_equipment_max_v) if _all_finite(v_equipment_max_v) else 0.0,
        )
    if n_series < 1 or int(n_series) != n_series or v_oc_stc_v <= 0.0 or v_equipment_max_v <= 0.0:
        return CheckResult(name, False, "fatal", "Non-physical Voc inputs.", -1.0, float(v_equipment_max_v))
    if beta_voc_per_c >= 0.0:
        return CheckResult(
            name,
            False,
            "fatal",
            "Voc temperature coefficient must be negative; a positive beta understates cold string voltage.",
            float(beta_voc_per_c),
            -0.002,
        )
    if abs(beta_voc_per_c) < BETA_VOC_MIN_MAGNITUDE or abs(beta_voc_per_c) > 0.02:
        return CheckResult(
            name,
            False,
            "fatal",
            "Voc beta must be per-unit per degree, magnitude 0.001 to 0.02.",
            float(beta_voc_per_c),
            -0.0029,
        )
    if t_min_c >= 25.0 or t_min_c < -60.0:
        return CheckResult(
            name,
            False,
            "fatal",
            "T_min must be in [-60, 25) C; 25 C omits the cold correction.",
            float(t_min_c),
            -15.0,
        )
    factor = 1.0 + beta_voc_per_c * (t_min_c - 25.0)
    if factor <= 0.0:
        return CheckResult(name, False, "fatal", "Temperature factor is non-physical.", factor, 1.0)
    v_string = float(n_series) * float(v_oc_stc_v) * factor
    passed = v_string <= v_equipment_max_v + 1e-6
    return CheckResult(
        name,
        passed,
        "info" if passed else "fatal",
        "Cold string Voc %.3f V versus equipment maximum %.3f V." % (v_string, v_equipment_max_v),
        v_string,
        float(v_equipment_max_v),
    )


def check_dc_loop_voltage_drop(
    i_mp_a: float,
    r_ohm_per_m: float,
    length_m: float,
    v_ref_v: float,
    limit_pct: float = 3.0,
    length_unit: str = "m",
) -> CheckResult:
    """Two-wire DC voltage drop.

    V_drop (V) = I_mp_a * (2 * r_ohm_per_m * length_m)
    drop_pct = 100 * V_drop / v_ref_v
    The default 3 percent limit follows common branch-circuit design practice
    cited in NEC informational notes. length_unit must be meters.
    """
    name = "dc_loop_voltage_drop"
    if not _all_finite(i_mp_a, r_ohm_per_m, length_m, v_ref_v, limit_pct):
        return CheckResult(
            name,
            False,
            "fatal",
            "Non-physical voltage-drop inputs.",
            -1.0,
            float(limit_pct) if _all_finite(limit_pct) else 3.0,
        )
    unit_n = length_unit.strip().lower() if isinstance(length_unit, str) else ""
    if unit_n not in ("m", "meter", "meters"):
        return CheckResult(
            name,
            False,
            "fatal",
            "Length unit %r is not meters; ohm/m cannot be applied to feet." % (length_unit,),
            -1.0,
            float(limit_pct),
        )
    if min(i_mp_a, r_ohm_per_m, length_m, v_ref_v, limit_pct) <= 0.0:
        return CheckResult(name, False, "fatal", "Non-physical voltage-drop inputs.", -1.0, float(limit_pct))
    if r_ohm_per_m > 0.05:
        return CheckResult(
            name,
            False,
            "fatal",
            "R exceeds 0.05 ohm/m; ohm/km or ohm/kft was likely entered as ohm/m.",
            float(r_ohm_per_m),
            0.05,
        )
    v_drop = i_mp_a * (2.0 * r_ohm_per_m * length_m)
    drop_pct = 100.0 * v_drop / v_ref_v
    passed = drop_pct <= limit_pct + 1e-9
    return CheckResult(
        name,
        passed,
        "info" if passed else "fatal",
        "Loop drop %.4f percent (%.4f V) versus limit %.2f percent." % (drop_pct, v_drop, limit_pct),
        drop_pct,
        float(limit_pct),
    )


def check_nec6908_current_and_ocpd(
    i_sc_stc_a: float,
    n_parallel: int,
    ampacity_corrected_a: float,
    ocpd_a: float,
) -> CheckResult:
    """NEC 690.8 maximum circuit current and continuous overcurrent device.

    I_max (A) = 1.25 * n_parallel * I_sc_stc
    Corrected ampacity must be >= I_max.
    OCPD rating (A) must be >= 1.25 * I_max.
    """
    name = "nec6908_current_and_ocpd"
    if not _all_finite(i_sc_stc_a, n_parallel, ampacity_corrected_a, ocpd_a):
        return CheckResult(name, False, "fatal", "Non-finite current inputs.", -1.0, 0.0)
    if (
        i_sc_stc_a <= 0.0
        or n_parallel < 1
        or int(n_parallel) != n_parallel
        or ampacity_corrected_a <= 0.0
        or ocpd_a <= 0.0
    ):
        return CheckResult(name, False, "fatal", "Non-physical current inputs.", -1.0, 0.0)
    i_max = 1.25 * float(n_parallel) * float(i_sc_stc_a)
    i_ocpd_min = 1.25 * i_max
    amp_ok = ampacity_corrected_a + 1e-9 >= i_max
    ocpd_ok = ocpd_a + 1e-9 >= i_ocpd_min
    passed = amp_ok and ocpd_ok
    if not amp_ok:
        measured, expected = float(ampacity_corrected_a), i_max
    else:
        measured, expected = float(ocpd_a), i_ocpd_min
    return CheckResult(
        name,
        passed,
        "info" if passed else "fatal",
        "I_max=%.4f A, ampacity=%.4f A, OCPD min=%.4f A, OCPD=%.4f A."
        % (i_max, ampacity_corrected_a, i_ocpd_min, ocpd_a),
        measured,
        expected,
    )


def iec62446_min_insulation_megohm(system_voltage_v: float) -> float:
    """IEC 62446-1 array insulation-resistance minimum.

    System voltage <= 120 V: 0.5 megohm. Above 120 V: 1.0 megohm.
    """
    if not _all_finite(system_voltage_v) or system_voltage_v <= 0.0:
        raise ValueError("system voltage must be finite and positive")
    if system_voltage_v <= 120.0:
        return 0.5
    return 1.0


def check_iec62446_insulation(
    system_voltage_v: float,
    resistance: float,
    unit: str = "megohm",
) -> CheckResult:
    """Compare insulation resistance with the IEC 62446-1 class limit.

    unit megohm (or MOhm/MΩ) is used directly. unit ohm (or Ω) is divided by 1e6.
    Any other unit is a mismatch and fails.
    """
    name = "iec62446_insulation"
    if not _all_finite(system_voltage_v, resistance):
        return CheckResult(name, False, "fatal", "Non-finite insulation inputs.", -1.0, 0.5)
    try:
        minimum = iec62446_min_insulation_megohm(system_voltage_v)
    except ValueError:
        return CheckResult(name, False, "fatal", "System voltage must be positive.", -1.0, 0.5)
    unit_n = unit.strip().lower() if isinstance(unit, str) else ""
    if unit_n in ("megohm", "megohms", "mohm", "mohms", "m\u03c9"):
        megohm = float(resistance)
        if megohm > INSULATION_MEGOHM_SANITY_MAX:
            return CheckResult(
                name,
                False,
                "fatal",
                "Megohm field is large enough to be an ohm reading.",
                megohm,
                minimum,
            )
    elif unit_n in ("ohm", "ohms", "\u03c9"):
        megohm = float(resistance) / 1_000_000.0
    else:
        return CheckResult(
            name,
            False,
            "fatal",
            "Unrecognized resistance unit %r." % (unit,),
            float(resistance),
            minimum,
        )
    if not math.isfinite(megohm) or megohm <= 0.0:
        return CheckResult(name, False, "fatal", "Insulation resistance must be positive.", megohm, minimum)
    passed = megohm + 1e-12 >= minimum
    return CheckResult(
        name,
        passed,
        "info" if passed else "fatal",
        "Insulation %.6f megohm versus minimum %.1f megohm at %.1f V."
        % (megohm, minimum, system_voltage_v),
        megohm,
        minimum,
    )


def check_iec61724_performance_ratio(
    p_stc_w: float,
    g_poa_w_m2: float,
    gamma_p_per_c: float,
    t_cell_c: float,
    p_meas_w: float,
    pr_min: float = 0.80,
    g_min_w_m2: float = 400.0,
) -> CheckResult:
    """Performance ratio at one witness weather point.

    P_expected (W) = P_stc * (G/1000) * (1 + gamma_p_per_c * (T_cell - 25))
    PR = P_meas / P_expected
    gamma_p_per_c must be <= 0 with |gamma| <= 0.02 (and strictly non-zero when
    T_cell != 25 C). Irradiance below g_min_w_m2 is not a valid municipal
    performance witness point. Acceptance floor defaults to 0.80.
    """
    name = "iec61724_performance_ratio"
    if not _all_finite(p_stc_w, g_poa_w_m2, gamma_p_per_c, t_cell_c, p_meas_w, pr_min, g_min_w_m2):
        return CheckResult(
            name,
            False,
            "fatal",
            "Non-finite performance inputs.",
            -1.0,
            float(pr_min) if _all_finite(pr_min) else 0.80,
        )
    if p_stc_w <= 0.0 or p_meas_w <= 0.0 or pr_min <= 0.0 or g_poa_w_m2 <= 0.0 or g_min_w_m2 <= 0.0:
        return CheckResult(name, False, "fatal", "Non-physical performance inputs.", -1.0, float(pr_min))
    if gamma_p_per_c > 0.0:
        return CheckResult(
            name,
            False,
            "fatal",
            "Power temperature coefficient must not be positive for crystalline silicon.",
            float(gamma_p_per_c),
            -0.003,
        )
    if abs(gamma_p_per_c) > 0.02:
        return CheckResult(
            name,
            False,
            "fatal",
            "Power temperature coefficient magnitude exceeds 0.02 per C; percent was supplied instead of per-unit.",
            float(gamma_p_per_c),
            -0.003,
        )
    if abs(t_cell_c - 25.0) > 1e-9 and abs(gamma_p_per_c) < BETA_VOC_MIN_MAGNITUDE:
        return CheckResult(
            name,
            False,
            "fatal",
            "Power temperature coefficient near zero omits cell-temperature translation.",
            float(gamma_p_per_c),
            -0.003,
        )
    if g_poa_w_m2 < g_min_w_m2:
        return CheckResult(
            name,
            False,
            "fatal",
            "POA irradiance %.2f W/m^2 is below the %.0f W/m^2 witness floor."
            % (g_poa_w_m2, g_min_w_m2),
            float(g_poa_w_m2),
            float(g_min_w_m2),
        )
    temp = 1.0 + gamma_p_per_c * (t_cell_c - 25.0)
    if temp <= 0.0:
        return CheckResult(name, False, "fatal", "Temperature factor is non-physical.", temp, 1.0)
    p_exp = p_stc_w * (g_poa_w_m2 / 1000.0) * temp
    pr = p_meas_w / p_exp
    if not math.isfinite(pr) or pr > 1.5:
        return CheckResult(
            name,
            False,
            "fatal",
            "Performance ratio %.4f exceeds 1.5 and is non-physical." % (pr if math.isfinite(pr) else -1.0),
            pr if math.isfinite(pr) else -1.0,
            float(pr_min),
        )
    passed = pr + 1e-12 >= pr_min
    return CheckResult(
        name,
        passed,
        "info" if passed else "fatal",
        "PR=%.6f (P_expected=%.3f W) versus minimum %.2f." % (pr, p_exp, pr_min),
        pr,
        float(pr_min),
    )


def check_witness_sample_and_irradiance(
    n_strings_total: int,
    n_strings_sampled: int,
    iv_irradiance_w_m2: float,
    cold_voc_scheduled: bool,
    min_fraction: float = 0.10,
    iv_g_min_w_m2: float = 700.0,
) -> CheckResult:
    """Sample size, I-V irradiance gate, and cold-Voc inclusion.

    Fewer than 10 strings: sample every string.
    10 or more: sample at least min_fraction, rounded up.
    Category-2 I-V practice gate is 700 W/m^2. Cold Voc must be on the schedule.
    measured is the scheduled sample fraction; expected is the required fraction.
    """
    name = "witness_sample_and_irradiance"
    if not _all_finite(n_strings_total, n_strings_sampled, iv_irradiance_w_m2, min_fraction, iv_g_min_w_m2):
        return CheckResult(name, False, "fatal", "Witness sample or irradiance input is non-finite.", -1.0, 700.0)
    if (
        n_strings_total < 1
        or int(n_strings_total) != n_strings_total
        or n_strings_sampled < 0
        or int(n_strings_sampled) != n_strings_sampled
        or min_fraction <= 0.0
        or min_fraction > 1.0
        or iv_g_min_w_m2 <= 0.0
        or iv_irradiance_w_m2 < 0.0
    ):
        return CheckResult(
            name,
            False,
            "fatal",
            "String counts or irradiance parameters are non-physical.",
            float(n_strings_sampled),
            float(max(n_strings_total, 1)),
        )
    if n_strings_total < 10:
        required_n = n_strings_total
    else:
        required_n = int(math.ceil(min_fraction * n_strings_total - 1e-12))
    required_fraction = required_n / float(n_strings_total)
    fraction = n_strings_sampled / float(n_strings_total)
    reasons: list[str] = []
    if n_strings_sampled > n_strings_total:
        reasons.append("sample exceeds the string population")
    if n_strings_sampled < required_n:
        reasons.append("sample count %d is below required %d" % (n_strings_sampled, required_n))
    if iv_irradiance_w_m2 < iv_g_min_w_m2:
        reasons.append("I-V irradiance %.2f W/m^2 is below %.0f W/m^2" % (iv_irradiance_w_m2, iv_g_min_w_m2))
    if not cold_voc_scheduled:
        reasons.append("cold Voc witness is not scheduled")
    passed = not reasons
    message = "Witness sample fraction %.4f versus required %.4f." % (fraction, required_fraction)
    if reasons:
        message = "; ".join(reasons)
    return CheckResult(
        name,
        passed,
        "info" if passed else "fatal",
        message,
        fraction,
        required_fraction,
    )


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _reject_json_constant(token: str) -> float:
    raise ValueError(f"non-finite JSON constant {token!r}")


def _has_nonfinite_json_value(obj: Any) -> bool:
    if isinstance(obj, bool):
        return False
    if isinstance(obj, (int, float)):
        return not math.isfinite(float(obj))
    if isinstance(obj, str):
        return obj.strip().lower() in _NONFINITE_STR_TOKENS
    if isinstance(obj, dict):
        return any(_has_nonfinite_json_value(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_nonfinite_json_value(v) for v in obj)
    return False


def _load_json_object(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict) or _has_nonfinite_json_value(data):
        return None
    return data


def _close(reported: float, expected: float, rtol: float = 0.002) -> bool:
    return (
        math.isfinite(reported)
        and math.isfinite(expected)
        and abs(reported - expected) <= max(rtol * abs(expected), 1e-6)
    )


def _check_extended_register(
    scope: dict[str, Any],
    results: dict[str, Any],
    manifest: dict[str, Any],
    n_sampled: int,
    iv_irradiances: list[float],
    cold_scheduled: bool,
) -> tuple[bool, str]:
    scope_keys = (
        "voc_stc_v",
        "beta_voc_per_c",
        "t_min_c",
        "n_series",
        "v_equipment_max_v",
        "pcc_voltage_pu",
    )
    missing_scope = [k for k in scope_keys if k not in scope]
    if missing_scope:
        return False, "witness_scope.json missing extended keys: " + ", ".join(missing_scope)
    if not all(_is_number(scope[k]) for k in scope_keys):
        return False, "witness_scope.json contains non-numeric or non-finite extended fields."
    n_series_f = float(scope["n_series"])
    if not n_series_f.is_integer() or int(n_series_f) < 1:
        return False, "witness_scope.json n_series must be a positive integer."
    n_series = int(n_series_f)

    voc_res = check_nec6907_cold_voc(
        float(scope["voc_stc_v"]),
        float(scope["beta_voc_per_c"]),
        float(scope["t_min_c"]),
        n_series,
        float(scope["v_equipment_max_v"]),
    )
    if not voc_res.passed:
        return False, f"nec6907_cold_voc: {voc_res.message}"
    if not _close(float(results["voc_string_cold_v"]), voc_res.measured):
        return False, "results.json voc_string_cold_v does not match NEC 690.7 cold Voc."

    pcc = float(scope["pcc_voltage_pu"])
    if not (IEEE1547_V_MIN_PU - 1e-9 <= pcc <= IEEE1547_V_MAX_PU + 1e-9):
        return False, f"pcc_voltage_pu {pcc:.4f} is outside IEEE 1547 [0.88, 1.10] pu."

    ins_res = check_iec62446_insulation(
        float(scope["system_voltage_v"]),
        float(results["insulation_megohm"]),
        "megohm",
    )
    if not ins_res.passed:
        return False, f"iec62446_insulation: {ins_res.message}"

    pr_keys = ("p_stc_w", "g_poa_w_m2", "gamma_p_per_c", "t_cell_c", "p_meas_w")
    missing_pr = [k for k in pr_keys if k not in results]
    if missing_pr:
        return False, "results.json missing IEC 61724 keys: " + ", ".join(missing_pr)
    if not all(_is_number(results[k]) for k in pr_keys):
        return False, "results.json contains non-numeric or non-finite IEC 61724 fields."
    gamma = float(results["gamma_p_per_c"])
    if gamma > -BETA_VOC_MIN_MAGNITUDE:
        return False, "gamma_p_per_c must be negative (<= -0.001 /C); omitted temperature translation rejected."
    pr_res = check_iec61724_performance_ratio(
        float(results["p_stc_w"]),
        float(results["g_poa_w_m2"]),
        gamma,
        float(results["t_cell_c"]),
        float(results["p_meas_w"]),
    )
    if not pr_res.passed:
        return False, f"iec61724_performance_ratio: {pr_res.message}"
    if not _close(float(results["performance_ratio"]), pr_res.measured):
        return False, "results.json performance_ratio does not match IEC 61724 calculation."

    ocpd_keys = ("i_sc_stc_a", "n_parallel", "ampacity_corrected_a", "ocpd_a")
    missing_ocpd = [k for k in ocpd_keys if k not in results]
    if missing_ocpd:
        return False, "results.json missing NEC 690.8 keys: " + ", ".join(missing_ocpd)
    if not all(_is_number(results[k]) for k in ocpd_keys):
        return False, "results.json contains non-numeric or non-finite NEC 690.8 fields."
    n_par_f = float(results["n_parallel"])
    if not n_par_f.is_integer() or int(n_par_f) < 1:
        return False, "results.json n_parallel must be a positive integer."
    ocpd_res = check_nec6908_current_and_ocpd(
        float(results["i_sc_stc_a"]),
        int(n_par_f),
        float(results["ampacity_corrected_a"]),
        float(results["ocpd_a"]),
    )
    if not ocpd_res.passed:
        return False, f"nec6908_current_and_ocpd: {ocpd_res.message}"

    vd_num_keys = ("i_mp_a", "r_ohm_per_m", "length_m", "v_ref_v", "reported_drop_pct")
    missing_vd = [k for k in (*vd_num_keys, "length_unit") if k not in results]
    if missing_vd:
        return False, "results.json missing DC voltage-drop keys: " + ", ".join(missing_vd)
    if not all(_is_number(results[k]) for k in vd_num_keys) or not isinstance(results["length_unit"], str):
        return False, "results.json DC voltage-drop fields are invalid or non-finite."
    vd_res = check_dc_loop_voltage_drop(
        float(results["i_mp_a"]),
        float(results["r_ohm_per_m"]),
        float(results["length_m"]),
        float(results["v_ref_v"]),
        length_unit=results["length_unit"],
    )
    if not vd_res.passed:
        return False, f"dc_loop_voltage_drop: {vd_res.message}"
    if not _close(float(results["reported_drop_pct"]), vd_res.measured):
        return False, "results.json reported_drop_pct does not match 2-wire DC loop drop."

    if not iv_irradiances:
        return False, "witness_schedule.csv contains no I-V curve witness rows."
    n_strings = int(float(scope["n_strings"]))
    sample_res = check_witness_sample_and_irradiance(
        n_strings,
        n_sampled,
        min(iv_irradiances),
        cold_scheduled,
    )
    if not sample_res.passed:
        return False, f"witness_sample_and_irradiance: {sample_res.message}"

    if manifest.get("array_id") != scope.get("array_id"):
        return False, "manifest.json array_id does not match witness_scope.json array_id."

    return True, "Extended engineering register passes NEC 690, IEC 62446, IEC 61724, IEEE 1547, and sample checks."


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict[str, Any]:
    """Check the municipal witness-package directory, archive, and numeric record.

    Required layout under root_dir:
    filesystem/witness_scope.json
    app/output/witness_schedule.csv
    app/output/results.json
    app/tools/.apps_data/manifest.json
    Any *.zip under the root must be a readable, non-empty archive.
    When extended engineering register keys are present in witness_scope.json
    or results.json, all NEC 690, IEC 62446, IEC 61724, IEEE 1547, and witness
    sampling rules are enforced.
    """
    root = Path(root_dir)
    checks: list[dict[str, Any]] = []
    blocking: list[str] = []

    def add(name: str, passed: bool, severity: str, message: str, measured: float = 0.0, expected: float = 1.0) -> None:
        checks.append(CheckResult(name, passed, severity, message, measured, expected).to_dict())
        if not passed and severity in ("fatal", "major"):
            blocking.append(message)

    msg_text = str(final_message or "").strip()
    msg_low = msg_text.lower()
    message_ok = (
        len(msg_text) >= 40
        and ("witness" in msg_low or "1547" in msg_low)
        and _TEXT_NONFINITE_ASSIGN_RE.search(msg_text) is None
    )
    add(
        "final_message",
        message_ok,
        "info" if message_ok else "fatal",
        "final_message present."
        if message_ok
        else "final_message must be at least 40 characters, finite, and reference witness or IEEE 1547.",
        1.0 if message_ok else 0.0,
        1.0,
    )

    for deliverable in TASK_SPEC["deliverables"]:
        rel = deliverable.strip("/")
        path = root.joinpath(*rel.split("/"))
        ok = path.is_dir()
        add(
            "dir:%s" % rel,
            ok,
            "fatal",
            "%s directory found." % rel if ok else "%s directory missing." % rel,
            1.0 if ok else 0.0,
            1.0,
        )

    scope_path = root / "filesystem" / "witness_scope.json"
    scope = _load_json_object(scope_path)
    scope_ok = False
    if scope is not None:
        n_str = scope.get("n_strings")
        scope_ok = (
            isinstance(scope.get("array_id"), str)
            and bool(scope.get("array_id").strip())
            and _is_number(scope.get("system_voltage_v"))
            and float(scope["system_voltage_v"]) > 0.0
            and _is_number(n_str)
            and float(n_str).is_integer()
            and float(n_str) >= 1.0
        )
    add(
        "witness_scope_json",
        scope_ok,
        "fatal",
        "witness_scope.json has array_id, positive system_voltage_v, and n_strings."
        if scope_ok
        else "witness_scope.json missing or missing array_id, system_voltage_v, or n_strings.",
        1.0 if scope_ok else 0.0,
        1.0,
    )

    schedule_path = root / "app" / "output" / "witness_schedule.csv"
    schedule_ok = False
    schedule_rows = 0
    iv_irradiances: list[float] = []
    cold_scheduled = False
    low_iv_detected = False
    try:
        with schedule_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = set(reader.fieldnames or [])
            needed = {"string_id", "irradiance_w_m2", "test_type"}
            if needed.issubset(fields):
                for row in reader:
                    if not str(row.get("string_id", "")).strip():
                        schedule_rows = 0
                        break
                    irr = float(row["irradiance_w_m2"])
                    if not math.isfinite(irr) or irr < 0.0:
                        schedule_rows = 0
                        break
                    kind = str(row.get("test_type", "")).strip()
                    if not kind:
                        schedule_rows = 0
                        break
                    kind_low = kind.lower()
                    if "iv" in kind_low:
                        iv_irradiances.append(irr)
                        if irr < 700.0:
                            low_iv_detected = True
                    if "cold" in kind_low:
                        cold_scheduled = True
                    schedule_rows += 1
                schedule_ok = schedule_rows >= 1 and not low_iv_detected
    except (OSError, UnicodeError, ValueError, csv.Error):
        schedule_ok = False
    add(
        "witness_schedule_csv",
        schedule_ok,
        "fatal",
        "witness_schedule.csv has %d data rows." % schedule_rows
        if schedule_ok
        else (
            "witness_schedule.csv schedules I-V test below 700 W/m^2."
            if low_iv_detected and schedule_rows >= 1
            else "witness_schedule.csv missing, empty, non-finite, or missing string_id, irradiance_w_m2, test_type."
        ),
        float(schedule_rows),
        1.0,
    )

    results_path = root / "app" / "output" / "results.json"
    results = _load_json_object(results_path)
    results_ok = False
    insulation_bad_msg: str | None = None
    if results is not None:
        voc = results.get("voc_string_cold_v")
        insulation = results.get("insulation_megohm")
        pr = results.get("performance_ratio")
        results_ok = (
            _is_number(voc)
            and float(voc) > 0.0
            and _is_number(insulation)
            and float(insulation) > 0.0
            and _is_number(pr)
            and 0.0 < float(pr) <= 1.5
        )
        if results_ok and scope_ok and scope is not None:
            ins_chk = check_iec62446_insulation(
                float(scope["system_voltage_v"]),
                float(insulation),
                "megohm",
            )
            if not ins_chk.passed:
                results_ok = False
                insulation_bad_msg = ins_chk.message
    add(
        "results_json",
        results_ok,
        "fatal",
        "results.json contains positive voc_string_cold_v, insulation_megohm, and performance_ratio."
        if results_ok
        else (
            insulation_bad_msg
            or "results.json missing required positive finite numeric witness results."
        ),
        1.0 if results_ok else 0.0,
        1.0,
    )

    manifest_path = root / "app" / "tools" / ".apps_data" / "manifest.json"
    manifest = _load_json_object(manifest_path)
    manifest_ok = False
    if manifest is not None:
        manifest_ok = (
            manifest.get("task_id") == TASK_SPEC["id"]
            and isinstance(manifest.get("package_id"), str)
            and bool(manifest.get("package_id").strip())
        )
        if (
            manifest_ok
            and scope is not None
            and "array_id" in manifest
            and manifest.get("array_id") != scope.get("array_id")
        ):
            manifest_ok = False
    add(
        "manifest_json",
        manifest_ok,
        "fatal",
        "manifest task_id matches the witness package."
        if manifest_ok
        else "manifest.json missing package_id, matching array_id, or solar-witness-test-package task_id.",
        1.0 if manifest_ok else 0.0,
        1.0,
    )

    extended_scope_keys = (
        "voc_stc_v",
        "beta_voc_per_c",
        "t_min_c",
        "n_series",
        "v_equipment_max_v",
        "pcc_voltage_pu",
    )
    extended_result_keys = (
        "p_stc_w",
        "g_poa_w_m2",
        "gamma_p_per_c",
        "t_cell_c",
        "p_meas_w",
        "i_sc_stc_a",
        "n_parallel",
        "ampacity_corrected_a",
        "ocpd_a",
        "i_mp_a",
        "r_ohm_per_m",
        "length_m",
        "v_ref_v",
        "length_unit",
        "reported_drop_pct",
    )
    has_extended = (
        (scope is not None and any(k in scope for k in extended_scope_keys))
        or (results is not None and any(k in results for k in extended_result_keys))
    )
    if has_extended:
        if scope_ok and schedule_ok and results_ok and manifest_ok and scope is not None and results is not None and manifest is not None:
            reg_ok, reg_msg = _check_extended_register(
                scope, results, manifest, schedule_rows, iv_irradiances, cold_scheduled
            )
        else:
            reg_ok, reg_msg = False, "engineering_register blocked by invalid scope, schedule, results, or manifest."
        add(
            "engineering_register",
            reg_ok,
            "fatal",
            reg_msg,
            1.0 if reg_ok else 0.0,
            1.0,
        )

    if root.is_dir():
        for jpath in sorted(root.rglob("*.json")):
            if jpath.resolve() in (scope_path.resolve(), results_path.resolve(), manifest_path.resolve()):
                continue
            try:
                raw_obj = json.loads(
                    jpath.read_text(encoding="utf-8"),
                    parse_constant=_reject_json_constant,
                )
            except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
                add(
                    "json:%s" % jpath.name,
                    False,
                    "fatal",
                    "%s: invalid or non-finite JSON (%s)." % (jpath.name, exc),
                    0.0,
                    1.0,
                )
            else:
                if _has_nonfinite_json_value(raw_obj):
                    add(
                        "json:%s" % jpath.name,
                        False,
                        "fatal",
                        "%s: contains non-finite scalar." % jpath.name,
                        0.0,
                        1.0,
                    )

        for zip_path in sorted(root.rglob("*.zip")):
            zip_ok = False
            detail = "not a zip archive"
            try:
                with zipfile.ZipFile(zip_path) as archive:
                    names = [info.filename for info in archive.infolist() if not info.is_dir()]
                    crc_bad = archive.testzip()
                    zip_ok = crc_bad is None and len(names) > 0
                    detail = "valid non-empty archive" if zip_ok else "empty archive or CRC failure"
            except (zipfile.BadZipFile, OSError):
                zip_ok = False
                detail = "not a zip archive"
            add(
                "zip:%s" % zip_path.name,
                zip_ok,
                "fatal",
                "%s: %s." % (zip_path.name, detail),
                1.0 if zip_ok else 0.0,
                1.0,
            )

    n_pass = sum(1 for item in checks if item["passed"])
    score = (n_pass / len(checks)) if checks else 0.0
    return {
        "passed": len(blocking) == 0,
        "score_estimate": score,
        "checks": checks,
        "blocking_errors": blocking,
    }


def _export_unused_alias() -> Callable[..., Any]:
    return check_nec6907_cold_voc
