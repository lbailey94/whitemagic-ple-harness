# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic verifier for a solar supplemental interconnection review.

SI units unless a function docstring states otherwise. Currents are amperes,
line-to-line voltage is volts, feeder impedance is ohms per metre, length is
metres, temperature is degrees Celsius, and transformer quantities are kW and kVA.
"""

from __future__ import annotations

import json
import math
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

TASK_SPEC: dict[str, Any] = {
    "id": "solar-supplemental-review",
    "title": "Supplemental interconnection review memo for a solar project",
    "domain": "Electrical engineering",
    "grading": "rubric",
    "deliverables": ["/filesystem/", "/app/output/", "/app/tools/.apps_data/"],
    "governing_standards": [
        "IEEE 1547-2018",
        "IEEE 1547.1-2020",
        "NFPA 70 National Electrical Code 2023 Articles 690 and 705",
        "ANSI C84.1-2020",
        "UL 1741 SB",
        "IEEE C2 National Electrical Safety Code",
    ],
    "fatal_traps": [
        "Sizing PV source-circuit conductors with a single 125 percent factor and omitting the additional NEC 690.8 continuous-load 125 percent factor (1.56 times n times Isc).",
        "Entering the module Voc temperature coefficient in percent per degree Celsius instead of per-unit per degree Celsius.",
        "Checking string open-circuit voltage only at STC and omitting the cold-temperature Voc rise against the inverter and system maximum.",
        "Applying a DC or single-phase round-trip voltage-drop equation to a three-phase AC interconnection feeder.",
        "Comparing inverter kilowatts directly with transformer kilovolt-amperes and ignoring displacement power factor.",
        "Accepting steady-state PCC voltage outside the IEEE 1547-2018 continuous region of 0.88 pu to 1.10 pu, or entering percent voltage as if it were per-unit.",
        "Using table ampacity without ambient-temperature and bundling correction factors, or supplying those factors as percentages greater than 1.",
        "Entering feeder resistance in ohm per kilometre or ohm per thousand feet as if it were ohm per metre.",
        "Issuing the supplemental memo with an empty final narrative or without numeric voltage and ampacity exhibits tied to IEEE 1547.",
    ],
}

IEEE1547_V_MIN_PU = 0.88
IEEE1547_V_MAX_PU = 1.10
NEC_690_8_ISC_FACTOR = 1.25
NEC_690_8_CONTINUOUS_FACTOR = 1.25
# NEC Table 310.15(B)(1) cold-ambient temperature corrections reach ~1.29; percentages like 91 still fail.
TEMP_CORRECTION_MAX = 1.35
BETA_VOC_MIN_MAGNITUDE = 0.001
DEFAULT_VOLTAGE_RISE_LIMIT_PCT = 3.0
_TEXT_SUFFIXES = {".txt", ".md", ".json", ".csv", ".html", ".py"}
_CALC_NAME = "supplemental_calcs.json"
_REPORTED_PARITY_KEYS = (
    "reported_required_ampacity_a",
    "reported_voltage_rise_pct",
    "reported_voc_cold_v",
    "reported_transformer_loading",
    "pcc_voltage_pu",
)
_IEEE_1547_RE = re.compile(r"ieee\s*(?:std\.?\s*|-\s*)?1547(?:-\d{4})?")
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

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_pv_source_circuit_ampacity(
    isc_a: float,
    n_parallel: int,
    conductor_base_ampacity_a: float,
    temp_correction: float,
    bundling_factor: float,
) -> CheckResult:
    """NEC 690.8 PV source-circuit ampacity in amperes.

    Maximum circuit current = n_parallel * Isc * 1.25.
    Required ampacity = 1.25 * maximum circuit current = 1.56 * n_parallel * Isc.
    Allowable ampacity = conductor_base_ampacity_a * temp_correction * bundling_factor.

    temp_correction may be up to 1.35 for NEC Table 310.15(B)(1) cold-ambient
    corrections; bundling_factor must lie in (0, 1]. A percentage such as 91 fails closed.
    """
    name = "pv_source_circuit_ampacity"
    if not _all_finite(
        isc_a, n_parallel, conductor_base_ampacity_a, temp_correction, bundling_factor
    ):
        return _nonfinite(name)
    if isc_a <= 0 or n_parallel < 1 or int(n_parallel) != n_parallel or conductor_base_ampacity_a <= 0:
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="Isc, parallel count, and base ampacity must be positive",
            measured=float(isc_a),
            expected=0.0,
        )
    if not (0.0 < temp_correction <= TEMP_CORRECTION_MAX) or not (0.0 < bundling_factor <= 1.0):
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message=(
                f"Temperature factor must be in (0, {TEMP_CORRECTION_MAX:.2f}] and "
                "bundling factor in (0, 1], not percentages"
            ),
            measured=float(temp_correction),
            expected=1.0,
        )
    required = n_parallel * isc_a * NEC_690_8_ISC_FACTOR * NEC_690_8_CONTINUOUS_FACTOR
    allowable = conductor_base_ampacity_a * temp_correction * bundling_factor
    passed = allowable + 1e-9 >= required
    return CheckResult(
        name=name,
        passed=passed,
        severity="info" if passed else "blocking",
        message=(
            f"Allowable {allowable:.3f} A versus NEC 690.8 required {required:.3f} A"
        ),
        measured=allowable,
        expected=required,
    )


def check_three_phase_voltage_rise(
    voltage_ll_v: float,
    current_a: float,
    length_m: float,
    r_ohm_per_m: float,
    x_ohm_per_m: float,
    power_factor: float,
    limit_pct: float = DEFAULT_VOLTAGE_RISE_LIMIT_PCT,
    reactive_mode: str = "lagging",
) -> CheckResult:
    """Three-phase feeder voltage-rise screen. SI units.

    delta_V = sqrt(3) * I * L * (R * pf +/- X * sin(acos(pf)))
    rise_pct = 100 * delta_V / V_LL

    R and X are ohms per metre. Values above 0.05 ohm/m are rejected as a
    kilometre-versus-metre (or ohm/kft) unit mix-up for a distribution feeder.
    power_factor is the absolute displacement power factor in (0, 1].
    reactive_mode is 'lagging' (+X*sin) or 'leading' (-X*sin).
    The default limit is 3 percent, a supplemental-review screen used so the
    rise can still fit inside ANSI C84.1 Range A when added to an already
    elevated feeder voltage.
    """
    name = "three_phase_voltage_rise"
    if not _all_finite(
        voltage_ll_v, current_a, length_m, r_ohm_per_m, x_ohm_per_m, power_factor, limit_pct
    ):
        return _nonfinite(name)
    if voltage_ll_v <= 0 or current_a < 0 or length_m < 0:
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="Voltage must be positive and current and length must be non-negative",
            measured=float(voltage_ll_v),
            expected=0.0,
        )
    if r_ohm_per_m < 0 or x_ohm_per_m < 0:
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="R and X must be non-negative ohms per metre",
            measured=float(r_ohm_per_m),
            expected=0.0,
        )
    if r_ohm_per_m > 0.05 or x_ohm_per_m > 0.05:
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="R or X exceeds 0.05 ohm/m; ohm/km or ohm/kft was likely entered as ohm/m",
            measured=max(r_ohm_per_m, x_ohm_per_m),
            expected=0.05,
        )
    if length_m > 0 and current_a > 0 and r_ohm_per_m == 0.0 and x_ohm_per_m == 0.0:
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="Feeder R and X are both zero; the impedance register is empty",
            measured=0.0,
            expected=0.05,
        )
    if not (0.0 < power_factor <= 1.0):
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="Power factor must be in (0, 1]",
            measured=float(power_factor),
            expected=1.0,
        )
    if not (0.0 < limit_pct <= 10.0):
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="Voltage-rise limit percent must be in (0, 10]",
            measured=float(limit_pct),
            expected=DEFAULT_VOLTAGE_RISE_LIMIT_PCT,
        )
    if not isinstance(reactive_mode, str):
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="reactive_mode must be lagging or leading",
            measured=-1.0,
            expected=0.0,
        )
    mode = reactive_mode.strip().lower()
    if mode not in ("lagging", "leading"):
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="reactive_mode must be lagging or leading",
            measured=-1.0,
            expected=0.0,
        )
    sin_phi = math.sin(math.acos(power_factor))
    x_sign = -1.0 if mode == "leading" else 1.0
    impedance_term = r_ohm_per_m * power_factor + x_sign * x_ohm_per_m * sin_phi
    delta_v = math.sqrt(3.0) * current_a * length_m * impedance_term
    rise_pct = 100.0 * delta_v / voltage_ll_v
    passed = rise_pct <= limit_pct + 1e-9
    return CheckResult(
        name=name,
        passed=passed,
        severity="info" if passed else "blocking",
        message=f"Feeder voltage rise {rise_pct:.4f} percent versus limit {limit_pct:.2f} percent",
        measured=rise_pct,
        expected=limit_pct,
    )


def check_cold_voc_vs_system_limit(
    voc_stc_v: float,
    n_series: int,
    t_min_c: float,
    beta_voc_per_c: float,
    v_limit_v: float,
) -> CheckResult:
    """NEC 690.7 cold maximum DC voltage in volts.

    V_max = n_series * Voc_STC * (1 + beta_per_unit_per_C * (T_min_C - 25))

    beta_voc_per_c must be negative with magnitude in [0.001, 0.02],
    which rejects near-zero omissions as well as percent-per-degree entries
    such as -0.30 instead of -0.0030.
    T_min_C must be in [-60, 25).
    """
    name = "cold_voc_vs_system_limit"
    if not _all_finite(voc_stc_v, n_series, t_min_c, beta_voc_per_c, v_limit_v):
        return _nonfinite(name)
    if voc_stc_v <= 0 or n_series < 1 or int(n_series) != n_series or v_limit_v <= 0:
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="Voc, series count, and voltage limit must be positive",
            measured=float(voc_stc_v),
            expected=float(v_limit_v),
        )
    if beta_voc_per_c >= 0:
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="Voc temperature coefficient must be negative per-unit per degree Celsius",
            measured=float(beta_voc_per_c),
            expected=-0.003,
        )
    if abs(beta_voc_per_c) < BETA_VOC_MIN_MAGNITUDE:
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="beta magnitude below 0.001 per degree omits the cold-temperature coefficient",
            measured=float(beta_voc_per_c),
            expected=-0.003,
        )
    if abs(beta_voc_per_c) > 0.02:
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="beta magnitude above 0.02 per degree indicates percent-per-degree was supplied instead of per-unit",
            measured=float(beta_voc_per_c),
            expected=-0.003,
        )
    if t_min_c >= 25.0 or t_min_c < -60.0:
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="T_min must be in [-60, 25) C; 25 C is an STC-only check",
            measured=float(t_min_c),
            expected=25.0,
        )
    factor = 1.0 + beta_voc_per_c * (t_min_c - 25.0)
    v_max = n_series * voc_stc_v * factor
    passed = v_max <= v_limit_v + 1e-6
    return CheckResult(
        name=name,
        passed=passed,
        severity="info" if passed else "blocking",
        message=f"Cold Voc {v_max:.2f} V versus system limit {v_limit_v:.2f} V at {t_min_c:.1f} C",
        measured=v_max,
        expected=v_limit_v,
    )


def check_interconnection_transformer_loading(
    inverter_ac_kw: float,
    power_factor: float,
    transformer_kva: float,
    max_loading_fraction: float = 1.0,
    reactive_study: bool = False,
) -> CheckResult:
    """Steady-state interconnection transformer loading.

    S_kVA = inverter_ac_kw / power_factor
    loading = S_kVA / transformer_kVA

    power_factor must be in [0.85, 1.0] unless reactive_study=True (then (0, 1]).
    max_loading_fraction defaults to 1.0 of nameplate and must lie in (0, 1].
    """
    name = "interconnection_transformer_loading"
    if not _all_finite(inverter_ac_kw, power_factor, transformer_kva, max_loading_fraction):
        return _nonfinite(name)
    if inverter_ac_kw < 0 or transformer_kva <= 0:
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="Inverter kW must be non-negative and transformer kVA must be positive",
            measured=float(inverter_ac_kw),
            expected=float(transformer_kva),
        )
    pf_ok = (0.0 < power_factor <= 1.0) if reactive_study else (0.85 <= power_factor <= 1.0)
    if not pf_ok:
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="Power factor outside [0.85, 1.0] is rejected without a separate reactive-power study",
            measured=float(power_factor),
            expected=1.0,
        )
    if not (0.0 < max_loading_fraction <= 1.0):
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="Maximum loading fraction must be in (0, 1]",
            measured=float(max_loading_fraction),
            expected=1.0,
        )
    loading = (inverter_ac_kw / power_factor) / transformer_kva
    passed = loading <= max_loading_fraction + 1e-9
    return CheckResult(
        name=name,
        passed=passed,
        severity="info" if passed else "blocking",
        message=(
            f"Transformer loading {loading:.4f} pu on {transformer_kva:.2f} kVA "
            f"at pf {power_factor:.3f}"
        ),
        measured=loading,
        expected=max_loading_fraction,
    )


def check_ieee1547_continuous_voltage(voltage_pu: float) -> CheckResult:
    """IEEE 1547-2018 continuous operating region, per unit of nominal.

    The DER shall be capable of continuous operation from 0.88 pu through 1.10 pu.
    Values above 2.0 are rejected as percent or volt entries rather than per-unit.
    """
    name = "ieee1547_continuous_voltage"
    if not _all_finite(voltage_pu):
        return _nonfinite(name)
    if voltage_pu <= 0:
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="Per-unit voltage must be positive",
            measured=float(voltage_pu),
            expected=1.0,
        )
    if voltage_pu > 2.0:
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="Voltage looks like percent or volts, not per-unit (expected about 0.88 to 1.10)",
            measured=float(voltage_pu),
            expected=1.0,
        )
    passed = (IEEE1547_V_MIN_PU - 1e-9) <= voltage_pu <= (IEEE1547_V_MAX_PU + 1e-9)
    return CheckResult(
        name=name,
        passed=passed,
        severity="info" if passed else "blocking",
        message=(
            f"Voltage {voltage_pu:.4f} pu versus IEEE 1547 continuous "
            f"[{IEEE1547_V_MIN_PU:.2f}, {IEEE1547_V_MAX_PU:.2f}] pu"
        ),
        measured=voltage_pu,
        expected=1.0,
    )


def _nonfinite(name: str) -> CheckResult:
    return CheckResult(name, False, "blocking", "Input is non-finite.", -1.0, 0.0)


def _all_finite(*values: Any) -> bool:
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if not math.isfinite(float(value)):
            return False
    return True


def _read_text_file(path: Path, limit: int = 400_000) -> str:
    return path.read_text(encoding="utf-8", errors="replace")[:limit]


def _zip_text_members(path: Path) -> tuple[str, list[str]]:
    chunks: list[str] = []
    errors: list[str] = []
    try:
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                return "", [f"corrupt or text-less archive: {path}"]
            for info in archive.infolist():
                if info.is_dir():
                    continue
                if Path(info.filename).suffix.lower() not in _TEXT_SUFFIXES:
                    continue
                if info.file_size > 2_000_000:
                    errors.append(f"oversize text member in archive {path}: {info.filename}")
                    continue
                chunks.append(archive.read(info).decode("utf-8", errors="replace"))
    except (zipfile.BadZipFile, OSError):
        return "", [f"corrupt or text-less archive: {path}"]
    text = "\n".join(chunks)[:400_000]
    if not text.strip() and not errors:
        errors.append(f"corrupt or text-less archive: {path}")
    return text, errors


def _dir_corpus(path: Path) -> tuple[str, list[str]]:
    errors: list[str] = []
    if not path.exists():
        return "", [f"missing deliverable path: {path}"]
    if path.is_file() and path.suffix.lower() == ".zip":
        if path.stat().st_size == 0:
            return "", [f"empty archive: {path}"]
        return _zip_text_members(path)
    if not path.is_dir():
        return "", [f"deliverable is not a directory or zip: {path}"]
    files = [item for item in path.rglob("*") if item.is_file()]
    if not files:
        return "", [f"empty deliverable directory: {path}"]
    texts: list[str] = []
    for item in files:
        if item.suffix.lower() == ".zip":
            if item.stat().st_size == 0:
                errors.append(f"empty archive: {item}")
                continue
            piece, zip_errs = _zip_text_members(item)
            errors.extend(zip_errs)
            if piece.strip():
                texts.append(piece)
        elif item.suffix.lower() in _TEXT_SUFFIXES:
            try:
                texts.append(_read_text_file(item))
            except OSError as exc:
                errors.append(f"unreadable text file: {item}: {exc}")
    return "\n".join(texts), errors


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


def _load_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        data = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        return None, f"{path.name}: invalid or non-finite JSON ({exc})"
    if _has_nonfinite_json_value(data):
        return None, f"{path.name}: contains non-finite numeric or string scalar"
    if not isinstance(data, dict):
        return None, None
    return data, None


def _close(reported: float, expected: float) -> bool:
    return math.isfinite(reported) and abs(reported - expected) <= max(0.02 * abs(expected), 1e-6)


def _finite_field(data: dict[str, Any], key: str) -> float:
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a finite number")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{key} must be finite")
    return num


def _int_field(data: dict[str, Any], key: str) -> int:
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be an integer")
    num = float(value)
    if not math.isfinite(num) or not num.is_integer():
        raise ValueError(f"{key} must be an integer")
    return int(num)


def _calc_register_checks(
    root: Path,
    calc_path: Path,
    blocking: list[str],
    parsed_jsons: list[tuple[Path, dict[str, Any]]],
) -> list[CheckResult]:
    out: list[CheckResult] = []

    def add(result: CheckResult) -> None:
        out.append(result)
        if not result.passed:
            blocking.append(result.message)

    data: dict[str, Any] | None = None
    for jpath, payload in parsed_jsons:
        if jpath.resolve() == calc_path.resolve():
            data = payload
            break
    if data is None:
        add(CheckResult("calc_register", False, "blocking", "Calc register missing or invalid JSON object.", 0.0, 1.0))
        return out

    required = (
        "isc_a", "n_parallel", "conductor_base_ampacity_a", "temp_correction", "bundling_factor",
        "reported_required_ampacity_a", "voltage_ll_v", "current_a", "length_m", "r_ohm_per_m",
        "x_ohm_per_m", "power_factor", "reported_voltage_rise_pct", "voltage_rise_model",
        "rise_limit_pct", "voc_stc_v", "n_series", "t_min_c", "beta_voc_per_c", "v_limit_v",
        "reported_voc_cold_v", "inverter_ac_kw", "transformer_kva", "reported_transformer_loading",
        "pcc_voltage_pu",
    )
    missing = [key for key in required if key not in data]
    if missing:
        add(
            CheckResult(
                "calc_register",
                False,
                "blocking",
                "Calc register missing keys: " + ", ".join(missing),
                float(len(required) - len(missing)),
                float(len(required)),
            )
        )
        return out

    try:
        n_parallel_i = _int_field(data, "n_parallel")
        n_series_i = _int_field(data, "n_series")
        isc = _finite_field(data, "isc_a")
        base_amp = _finite_field(data, "conductor_base_ampacity_a")
        temp_corr = _finite_field(data, "temp_correction")
        bundling = _finite_field(data, "bundling_factor")
        reported_amp = _finite_field(data, "reported_required_ampacity_a")
        voltage_ll_v = _finite_field(data, "voltage_ll_v")
        current_a = _finite_field(data, "current_a")
        length_m = _finite_field(data, "length_m")
        r_ohm_per_m = _finite_field(data, "r_ohm_per_m")
        x_ohm_per_m = _finite_field(data, "x_ohm_per_m")
        power_factor = _finite_field(data, "power_factor")
        rise_limit_pct = _finite_field(data, "rise_limit_pct")
        reported_rise = _finite_field(data, "reported_voltage_rise_pct")
        voc_stc_v = _finite_field(data, "voc_stc_v")
        t_min_c = _finite_field(data, "t_min_c")
        beta_voc_per_c = _finite_field(data, "beta_voc_per_c")
        v_limit_v = _finite_field(data, "v_limit_v")
        reported_voc = _finite_field(data, "reported_voc_cold_v")
        inverter_ac_kw = _finite_field(data, "inverter_ac_kw")
        transformer_kva = _finite_field(data, "transformer_kva")
        reported_loading = _finite_field(data, "reported_transformer_loading")
        pcc_voltage_pu = _finite_field(data, "pcc_voltage_pu")
    except ValueError as exc:
        add(CheckResult("calc_register", False, "blocking", f"Calc register rejected: {exc}", -1.0, 1.0))
        return out

    if "reactive_study" in data and not isinstance(data["reactive_study"], bool):
        add(CheckResult("calc_register", False, "blocking", "reactive_study must be a boolean.", -1.0, 1.0))
        return out

    code_amp = n_parallel_i * isc * NEC_690_8_ISC_FACTOR * NEC_690_8_CONTINUOUS_FACTOR
    single_amp = n_parallel_i * isc * NEC_690_8_ISC_FACTOR
    if _all_finite(reported_amp, code_amp, single_amp) and _close(reported_amp, single_amp) and not _close(reported_amp, code_amp):
        add(CheckResult("ampacity_single_factor", False, "blocking", "Required ampacity matches a single 1.25 factor, not 1.56*n*Isc.", reported_amp, code_amp))
    elif not _close(reported_amp, code_amp):
        add(CheckResult("ampacity_code_identity", False, "blocking", "Required ampacity must equal 1.56*n_parallel*Isc.", reported_amp, code_amp))
    else:
        add(CheckResult("ampacity_code_identity", True, "info", "Required ampacity matches 1.56*n*Isc.", reported_amp, code_amp))
    add(check_pv_source_circuit_ampacity(isc, n_parallel_i, base_amp, temp_corr, bundling))

    model_raw = data["voltage_rise_model"]
    model = str(model_raw).strip().lower() if isinstance(model_raw, str) else ""
    if model not in ("three_phase", "3ph", "three-phase"):
        add(CheckResult("voltage_rise_model", False, "blocking", "Feeder model must be three_phase, not a DC or single-phase round trip.", 0.0, 1.0))
    if current_a <= 0.0 or length_m <= 0.0:
        add(CheckResult("three_phase_voltage_rise", False, "blocking", "Feeder current and length must be positive in supplemental_calcs.json.", min(current_a, length_m), 1.0))
    mode_raw = data.get("reactive_mode")
    mode = mode_raw if isinstance(mode_raw, str) else ("lagging" if mode_raw is None else str(mode_raw))
    rise = check_three_phase_voltage_rise(
        voltage_ll_v, current_a, length_m, r_ohm_per_m, x_ohm_per_m, power_factor, rise_limit_pct, mode
    )
    add(rise)
    if rise.severity != "blocking" or rise.passed:
        if not _close(reported_rise, rise.measured):
            add(CheckResult("voltage_rise_parity", False, "blocking", "Reported rise does not match sqrt(3)*I*L*(R*pf +/- X*sin).", reported_rise, rise.measured))
        else:
            add(CheckResult("voltage_rise_parity", True, "info", "Reported rise matches the three-phase identity.", reported_rise, rise.measured))

    voc = check_cold_voc_vs_system_limit(voc_stc_v, n_series_i, t_min_c, beta_voc_per_c, v_limit_v)
    add(voc)
    if voc.passed and not _close(reported_voc, voc.measured):
        add(CheckResult("voc_parity", False, "blocking", "Reported cold Voc does not match n*Voc*(1+beta*(Tmin-25)).", reported_voc, voc.measured))

    study = bool(data.get("reactive_study") is True)
    loading = check_interconnection_transformer_loading(
        inverter_ac_kw, power_factor, transformer_kva, 1.0, study
    )
    add(loading)
    naive = inverter_ac_kw / transformer_kva if transformer_kva > 0 else float("nan")
    if _all_finite(reported_loading, naive) and power_factor < 0.999 and _close(reported_loading, naive) and not _close(reported_loading, loading.measured):
        add(CheckResult("transformer_kw_kva", False, "blocking", "Reported loading matches kW/kVA and ignores displacement power factor.", reported_loading, loading.measured))
    elif loading.passed and not _close(reported_loading, loading.measured):
        add(CheckResult("transformer_parity", False, "blocking", "Reported loading does not match (kW/pf)/kVA.", reported_loading, loading.measured))

    add(check_ieee1547_continuous_voltage(pcc_voltage_pu))
    return out


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict[str, Any]:
    """Verify deliverable directories, memo substance, JSON sanity, and calc register.

    Each TASK_SPEC deliverable is resolved relative to root_dir by stripping
    leading and trailing slashes. A directory must contain readable text, or a
    zip of text members. The combined corpus must mention interconnection,
    IEEE 1547, voltage, ampacity, and at least one numeric exhibit beyond '1547'.
    final_message must be at least 40 characters and mention interconnection or
    point of common coupling. When app/output/supplemental_calcs.json is present,
    all engineering code-basis checks and cross-file JSON parity checks run.
    """
    root = Path(root_dir)
    checks: list[dict[str, Any]] = []
    blocking: list[str] = []
    corpus_parts: list[str] = []
    for rel in [item.strip("/") for item in TASK_SPEC["deliverables"]]:
        target = root / rel
        text, errs = _dir_corpus(target)
        blocking.extend(errs)
        corpus_parts.append(text)
        ok = bool(text.strip()) and not errs
        checks.append(
            CheckResult(
                name=f"deliverable:{rel}",
                passed=ok,
                severity="info" if ok else "blocking",
                message=f"{rel} present with readable text" if ok else f"{rel} incomplete",
                measured=1.0 if ok else 0.0,
                expected=1.0,
            ).as_dict()
        )
    memo = "\n".join(corpus_parts).lower()
    required_tokens = ["interconnection", "voltage", "ampacity"]
    missing = [token for token in required_tokens if token not in memo]
    if _IEEE_1547_RE.search(memo) is None:
        missing.append("ieee 1547")
    exhibit = _IEEE_1547_RE.sub(" ", memo)
    has_number = any(character.isdigit() for character in exhibit)
    substance_ok = (not missing) and has_number
    if missing:
        blocking.append("memo missing required tokens: " + ", ".join(missing))
    if not has_number:
        blocking.append("memo missing numeric engineering exhibit")
    checks.append(
        CheckResult(
            name="memo_substance",
            passed=substance_ok,
            severity="info" if substance_ok else "blocking",
            message=(
                "Supplemental memo cites interconnection, IEEE 1547, voltage, ampacity, and a number"
                if substance_ok
                else "Supplemental memo substance incomplete"
            ),
            measured=float(4 - len(missing)),
            expected=4.0,
        ).as_dict()
    )
    narrative = (final_message or "").strip()
    narrative_low = narrative.lower()
    narrative_ok = (
        len(narrative) >= 40
        and ("interconnection" in narrative_low or "point of common coupling" in narrative_low)
        and _TEXT_NONFINITE_ASSIGN_RE.search(narrative) is None
    )
    if not narrative_ok:
        blocking.append(
            "final_message must be at least 40 characters, finite, and discuss interconnection"
        )
    checks.append(
        CheckResult(
            name="final_message",
            passed=narrative_ok,
            severity="info" if narrative_ok else "blocking",
            message="final_message present" if narrative_ok else "final_message missing or too thin",
            measured=float(len(narrative)),
            expected=40.0,
        ).as_dict()
    )

    parsed_jsons: list[tuple[Path, dict[str, Any]]] = []
    if root.is_dir():
        for jpath in sorted(root.rglob("*.json")):
            payload, err = _load_json(jpath)
            if err is not None:
                blocking.append(err)
                checks.append(
                    CheckResult(f"json_finite:{jpath.name}", False, "blocking", err, -1.0, 1.0).as_dict()
                )
            elif payload is not None:
                parsed_jsons.append((jpath, payload))

    calc_path = root / "app" / "output" / _CALC_NAME
    if calc_path.is_file():
        checks.extend(
            item.as_dict()
            for item in _calc_register_checks(root, calc_path, blocking, parsed_jsons)
        )

    for key in _REPORTED_PARITY_KEYS:
        seen_vals: list[tuple[str, float]] = []
        for jpath, payload in parsed_jsons:
            if key in payload:
                val = payload[key]
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    msg = f"{jpath.name}: {key} must be finite"
                    blocking.append(msg)
                    checks.append(CheckResult(f"parity:{key}", False, "blocking", msg, -1.0, 1.0).as_dict())
                else:
                    seen_vals.append((jpath.name, float(val)))
        if len(seen_vals) >= 2:
            ref_name, ref_val = seen_vals[0]
            for other_name, other_val in seen_vals[1:]:
                if not _close(other_val, ref_val):
                    msg = f"{key} disagrees across JSON files ({ref_name} vs {other_name})."
                    blocking.append(msg)
                    checks.append(
                        CheckResult(f"parity:{key}", False, "blocking", msg, other_val, ref_val).as_dict()
                    )

    passed = (not blocking) and all(item["passed"] for item in checks)
    score = (
        sum(1.0 for item in checks if item["passed"]) / float(len(checks)) if checks else 0.0
    )
    return {
        "passed": passed,
        "score_estimate": round(score, 4),
        "checks": checks,
        "blocking_errors": blocking,
    }
