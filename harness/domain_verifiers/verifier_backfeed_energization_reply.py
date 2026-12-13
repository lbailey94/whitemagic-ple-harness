# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic checks for a community-solar backfeed energization reply.

Units (explicit):
- Power in kW (three-phase) unless a unit string says otherwise. Convert with 1 kW = 1000 W.
- Reactive power in kvar. Convert with 1 kvar = 1000 var. Positive kvar is vars injected by the DER.
- Voltage in volts, line-to-line, unless a basis string says LN.
- Impedance in ohms (positive-sequence conductor R and X).
- Current in amperes.
- Dates are civil calendar dates. Intervals are integer calendar days.
- Voltage rise percent is 100 * ΔV_ll / V_ll.

Three-phase voltage rise (IEEE feeder approximation, unity or non-unity export):
    ΔV_ll (V) = (P_W * R_ohm + Q_var * X_ohm) / V_ll
which is the line-to-line form of √3 * I * (R cos φ + X sin φ) after substituting
I = P_W / (√3 * V_ll * pf) and Q = P * tan φ.

Backfeed current:
    I (A) = (export_kW * 1000) / (√3 * V_ll * pf)

Transformer reverse loading:
    S_kVA = export_kW / pf
    loading_pct = 100 * S_kVA / nameplate_kVA
"""

from __future__ import annotations

import json
import math
import re
import zipfile
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any


TASK_SPEC: dict[str, Any] = {
    "id": "backfeed-energization-reply",
    "title": "Reply on a community solar site's backfeed energization date",
    "domain": "Electrical engineering",
    "grading": "rubric",
    "deliverables": ["/filesystem/", "/app/output/", "/app/tools/.apps_data/"],
    "governing_standards": [
        "NFPA 70-2023 (NEC) Articles 310, 690, and 705",
        "IEEE 1547-2018",
        "IEEE 1547.1-2020",
        "ANSI C84.1-2020",
        "UL 1741 SA/SB",
        "IEEE C2-2023 (NESC) Section 14 (supply interconnection)",
    ],
    "fatal_traps": [
        "Treating export kilowatts as transformer kVA and ignoring power factor, which understates reverse loading",
        "Inserting line-to-neutral volts into the three-phase rise formula ΔV_ll=(P·R+Q·X)/V_ll, which inflates rise by about √3",
        "Scheduling backfeed on the relay-test day instead of at least two calendar days after a witnessed anti-islanding test",
        "Using 30 °C NEC ampacity with no ambient correction and no adjustment for more than three current-carrying conductors",
        "Energizing while the primary voltage already sits above the ANSI C84.1 Range A upper band of 1.05 pu after rise",
        "Labeling a line-to-neutral voltage as line-to-line when computing backfeed current",
        "Passing watts as kilowatts (or the reverse), moving current and voltage rise by 1000×",
        "Authorizing a weekend energization when the utility switching authority and witness are not available",
        "Allowing the energization date to precede substantial completion or to fall more than 90 days after the PTO application",
    ],
}

_REL_DIRS = (
    "filesystem",
    "app/output",
    "app/tools/.apps_data",
)

_CLAIM_SIGNAL_KEYS = frozenset({
    "pf",
    "voltage_v",
    "voltage_basis",
    "system_ll_v",
    "r_ohm",
    "x_ohm",
    "nameplate_kva",
    "base_ampacity_a",
    "ambient_c",
    "current_carrying_conductors",
    "energization",
    "relay_test",
    "substantial_completion",
    "pto_application",
})

_REQUIRED_CLAIM_KEYS = (
    "export_kw",
    "pf",
    "voltage_v",
    "voltage_basis",
    "system_ll_v",
    "r_ohm",
    "x_ohm",
    "nameplate_kva",
    "base_ampacity_a",
    "ambient_c",
    "current_carrying_conductors",
    "energization",
    "relay_test",
    "substantial_completion",
    "pto_application",
)

_POWER_UNIT_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:kw|kilowatts?|mw|megawatts?)\b",
    re.IGNORECASE,
)

_TEXT_NONFINITE_ASSIGN_RE = re.compile(
    r"(?i)\b(?:export|voltage|rise|current|loading|ampacity|kva|kw|pu|pf)\w*\s*[:=]\s*[+-]?(?:nan|inf(?:inity)?)\b"
)

_PLACEHOLDER_RE = re.compile(
    r"(?i)\b(?:todo|tbd|placeholder|not\s+calculated)\b"
)

_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")

_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_CIVIL_DMY_RE = re.compile(
    r"\b(\d{1,2})\s+([A-Za-z]{3,9})\s+(\d{4})\b"
)
_CIVIL_MDY_RE = re.compile(
    r"\b([A-Za-z]{3,9})\s+(\d{1,2}),?\s+(\d{4})\b"
)


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _reject_nonfinite_json(token: str) -> None:
    raise ValueError(f"non-finite JSON constant {token!r} is not allowed")


def _parse_finite_float(value: Any, label: str = "value") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{label} must be finite")
    return num


def _has_nonfinite_json_value(obj: Any) -> bool:
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, dict):
        return any(_has_nonfinite_json_value(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_nonfinite_json_value(v) for v in obj)
    return False


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: float | None
    expected: float | None


def nec_90c_ambient_factor(ambient_c: float) -> float:
    """NEC Table 310.15(B)(1) correction, 90 °C column, 30 °C base.

    Ambient at or below 30 °C returns 1.00 (26–30 °C row). Above 80 °C is outside the table.
    """
    if not _finite(ambient_c):
        raise ValueError("ambient_c must be finite")
    if ambient_c <= 30.0:
        return 1.00
    table = (
        (35.0, 0.96),
        (40.0, 0.91),
        (45.0, 0.87),
        (50.0, 0.82),
        (55.0, 0.76),
        (60.0, 0.71),
        (65.0, 0.65),
        (70.0, 0.58),
        (75.0, 0.50),
        (80.0, 0.41),
    )
    for upper, factor in table:
        if ambient_c <= upper:
            return factor
    raise ValueError("ambient_c above 80 C is outside the NEC 90 C ampacity table")


def nec_ccc_factor(current_carrying_conductors: int) -> float:
    """NEC Table 310.15(C)(1) adjustment for current-carrying conductors."""
    if isinstance(current_carrying_conductors, bool) or not isinstance(current_carrying_conductors, int) or current_carrying_conductors <= 0:
        raise ValueError("current_carrying_conductors must be a positive integer")
    ccc = current_carrying_conductors
    if ccc <= 3:
        return 1.00
    if ccc <= 6:
        return 0.80
    if ccc <= 9:
        return 0.70
    if ccc <= 20:
        return 0.50
    if ccc <= 30:
        return 0.45
    if ccc <= 40:
        return 0.40
    return 0.35


def line_current_a(export_kw: float, voltage_ll_v: float, pf: float) -> float:
    """Three-phase line current in amperes from kW, line-to-line volts, and pf."""
    if not _finite(export_kw) or not _finite(voltage_ll_v) or not _finite(pf):
        raise ValueError("export_kw, voltage_ll_v, and pf must be finite")
    if export_kw <= 0.0 or voltage_ll_v <= 0.0 or pf <= 0.0 or pf > 1.0:
        raise ValueError("export_kw and voltage_ll_v must be positive and pf must be in (0, 1]")
    return (export_kw * 1000.0) / (math.sqrt(3.0) * voltage_ll_v * pf)


def voltage_rise_percent(
    export_kw: float,
    voltage_ll_v: float,
    r_ohm: float,
    x_ohm: float,
    export_kvar: float = 0.0,
) -> float:
    """Percent line-to-line rise. See module docstring for the equation."""
    if not all(_finite(v) for v in (export_kw, voltage_ll_v, r_ohm, x_ohm, export_kvar)):
        raise ValueError("voltage rise inputs must be finite")
    if export_kw <= 0.0 or voltage_ll_v <= 0.0:
        raise ValueError("export_kw and voltage_ll_v must be positive")
    if r_ohm < 0.0 or x_ohm < 0.0:
        raise ValueError("r_ohm and x_ohm must be non-negative")
    p_w = export_kw * 1000.0
    q_var = export_kvar * 1000.0
    rise_v = (p_w * r_ohm + q_var * x_ohm) / voltage_ll_v
    return 100.0 * rise_v / voltage_ll_v


def check_feeder_voltage_rise(
    export_kw: float,
    voltage_ll_v: float,
    r_ohm: float,
    x_ohm: float,
    export_kvar: float = 0.0,
    limit_pct: float = 5.0,
) -> CheckResult:
    """Pass when feeder voltage rise stays at or below limit_pct (default ANSI 5%)."""
    if not _finite(limit_pct) or limit_pct <= 0.0:
        return CheckResult("feeder_voltage_rise", False, "fatal", "limit_pct must be finite and positive", None, None)
    try:
        rise = voltage_rise_percent(export_kw, voltage_ll_v, r_ohm, x_ohm, export_kvar)
    except ValueError as exc:
        return CheckResult("feeder_voltage_rise", False, "fatal", str(exc), None, limit_pct)
    passed = rise <= limit_pct
    return CheckResult(
        "feeder_voltage_rise",
        passed,
        "info" if passed else "fatal",
        f"voltage rise {rise:.4f}% versus limit {limit_pct:.4f}% of V_ll",
        rise,
        limit_pct,
    )


def check_ansi_c84_upper_band(
    rise_pct: float,
    nominal_pu: float = 1.0,
    upper_pu: float = 1.05,
    lower_pu: float = 0.95,
) -> CheckResult:
    """Service voltage after rise must remain inside ANSI C84.1 Range A (0.95–1.05 pu)."""
    if not all(_finite(v) for v in (rise_pct, nominal_pu, upper_pu, lower_pu)):
        return CheckResult(
            "ansi_c84_band",
            False,
            "fatal",
            "ANSI C84.1 inputs must be finite",
            None,
            upper_pu if _finite(upper_pu) else None,
        )
    v_pu = nominal_pu + rise_pct / 100.0
    passed = lower_pu <= v_pu <= upper_pu
    return CheckResult(
        "ansi_c84_band",
        passed,
        "info" if passed else "fatal",
        f"energized voltage {v_pu:.5f} pu versus Range A {lower_pu:.2f}–{upper_pu:.2f} pu",
        v_pu,
        upper_pu,
    )


def check_backfeed_ampacity(
    export_kw: float,
    voltage_ll_v: float,
    pf: float,
    base_ampacity_a: float,
    ambient_c: float,
    current_carrying_conductors: int,
) -> CheckResult:
    """Pass when backfeed current does not exceed NEC-derated ampacity.

    Derated ampacity = base_ampacity_a * ambient factor (90 °C column) * CCC factor.
    """
    try:
        current = line_current_a(export_kw, voltage_ll_v, pf)
        factor = nec_90c_ambient_factor(ambient_c) * nec_ccc_factor(current_carrying_conductors)
    except ValueError as exc:
        return CheckResult("backfeed_ampacity", False, "fatal", str(exc), None, None)
    if not _finite(base_ampacity_a) or base_ampacity_a <= 0.0:
        return CheckResult("backfeed_ampacity", False, "fatal", "base ampacity must be finite and positive", None, None)
    derated = base_ampacity_a * factor
    passed = current <= derated + 1e-9
    return CheckResult(
        "backfeed_ampacity",
        passed,
        "info" if passed else "fatal",
        f"backfeed {current:.3f} A versus derated ampacity {derated:.3f} A",
        current,
        derated,
    )


def check_transformer_reverse_loading(
    export_kw: float,
    pf: float,
    nameplate_kva: float,
    limit_pct: float = 100.0,
) -> CheckResult:
    """Pass when exported kVA = kW/pf stays within the nameplate reverse-power limit."""
    if not all(_finite(v) for v in (export_kw, pf, nameplate_kva, limit_pct)):
        return CheckResult(
            "transformer_reverse_loading",
            False,
            "fatal",
            "loading inputs must be finite",
            None,
            limit_pct if _finite(limit_pct) else None,
        )
    if export_kw <= 0.0 or pf <= 0.0 or pf > 1.0 or nameplate_kva <= 0.0 or limit_pct <= 0.0:
        return CheckResult(
            "transformer_reverse_loading",
            False,
            "fatal",
            "export_kw, nameplate_kva, and limit_pct must be positive and pf must be in (0, 1]",
            None,
            limit_pct,
        )
    loading = 100.0 * (export_kw / pf) / nameplate_kva
    passed = loading <= limit_pct
    return CheckResult(
        "transformer_reverse_loading",
        passed,
        "info" if passed else "fatal",
        f"reverse loading {loading:.3f}% of {nameplate_kva:.1f} kVA (pf={pf})",
        loading,
        limit_pct,
    )


def check_power_unit_magnitude(power_value: float, unit: str) -> CheckResult:
    """Flag watt/kilowatt mix-ups outside a 50 kW–20 MW community-solar band."""
    if not _finite(power_value) or not isinstance(unit, str):
        return CheckResult(
            "power_unit_magnitude",
            False,
            "fatal",
            "power_value must be finite and unit must be W or kW",
            None,
            None,
        )
    key = unit.strip().lower()
    if key not in {"w", "kw"}:
        return CheckResult("power_unit_magnitude", False, "fatal", "unit must be W or kW", None, None)
    kw = power_value / 1000.0 if key == "w" else power_value
    passed = 50.0 <= kw <= 20000.0
    return CheckResult(
        "power_unit_magnitude",
        passed,
        "info" if passed else "fatal",
        f"declared {power_value} {unit} interprets as {kw:.3f} kW; plausible band is 50–20000 kW",
        kw,
        20000.0,
    )


def check_phase_voltage_basis(voltage_v: float, declared_basis: str, system_ll_v: float) -> CheckResult:
    """Reject a line-to-neutral value that was declared line-to-line (and the reverse)."""
    if not isinstance(declared_basis, str) or not _finite(voltage_v) or not _finite(system_ll_v):
        return CheckResult(
            "phase_voltage_basis",
            False,
            "fatal",
            "basis must be LL or LN and voltages finite positive",
            None,
            system_ll_v if _finite(system_ll_v) else None,
        )
    basis = declared_basis.strip().upper()
    if basis not in {"LL", "LN"} or system_ll_v <= 0.0 or voltage_v <= 0.0:
        return CheckResult("phase_voltage_basis", False, "fatal", "basis must be LL or LN and voltages positive", None, system_ll_v)
    v_ln = system_ll_v / math.sqrt(3.0)
    target = system_ll_v if basis == "LL" else v_ln
    rel = abs(voltage_v - target) / system_ll_v
    passed = rel <= 0.02
    return CheckResult(
        "phase_voltage_basis",
        passed,
        "info" if passed else "fatal",
        f"declared {basis} voltage {voltage_v:.2f} V versus expected {target:.2f} V",
        voltage_v,
        target,
    )


def check_energization_schedule(
    energization: date,
    relay_test: date,
    substantial_completion: date,
    pto_application: date,
    min_days_after_relay: int = 2,
    max_days_after_pto: int = 90,
) -> CheckResult:
    """Weekday backfeed date after completion, witness hold, and PTO freshness window."""
    if not all(isinstance(d, date) for d in (energization, relay_test, substantial_completion, pto_application)):
        return CheckResult(
            "energization_schedule",
            False,
            "fatal",
            "schedule arguments must be calendar date objects",
            None,
            float(min_days_after_relay),
        )
    if (
        isinstance(min_days_after_relay, bool)
        or not isinstance(min_days_after_relay, int)
        or isinstance(max_days_after_pto, bool)
        or not isinstance(max_days_after_pto, int)
        or min_days_after_relay < 0
        or max_days_after_pto < 0
    ):
        return CheckResult(
            "energization_schedule",
            False,
            "fatal",
            "schedule day windows must be non-negative integers",
            None,
            None,
        )
    days_after_relay = (energization - relay_test).days
    days_after_completion = (energization - substantial_completion).days
    days_after_pto = (energization - pto_application).days
    weekday_ok = energization.weekday() <= 4
    passed = (
        days_after_relay >= min_days_after_relay
        and days_after_completion >= 0
        and 0 <= days_after_pto <= max_days_after_pto
        and weekday_ok
    )
    return CheckResult(
        "energization_schedule",
        passed,
        "info" if passed else "fatal",
        (
            f"days after relay={days_after_relay}, after completion={days_after_completion}, "
            f"after PTO application={days_after_pto}, weekday={energization.weekday()}"
        ),
        float(days_after_relay),
        float(min_days_after_relay),
    )


def _parse_calendar_date(text: str) -> date | None:
    """Parse an ISO YYYY-MM-DD or civil calendar date string into a date."""
    raw = text.strip()
    if not raw:
        return None
    m_iso = _ISO_DATE_RE.fullmatch(raw)
    if m_iso:
        try:
            return date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
        except ValueError:
            return None
    m_dmy = _CIVIL_DMY_RE.fullmatch(raw)
    if m_dmy:
        month = _MONTH_MAP.get(m_dmy.group(2).lower())
        if month is not None:
            try:
                return date(int(m_dmy.group(3)), month, int(m_dmy.group(1)))
            except ValueError:
                return None
    m_mdy = _CIVIL_MDY_RE.fullmatch(raw)
    if m_mdy:
        month = _MONTH_MAP.get(m_mdy.group(1).lower())
        if month is not None:
            try:
                return date(int(m_mdy.group(3)), month, int(m_mdy.group(2)))
            except ValueError:
                return None
    return None


def _extract_iso_date(text: str) -> str | None:
    """Return the first valid calendar date (ISO or civil) normalized to YYYY-MM-DD."""
    best: tuple[int, str] | None = None
    for match in _ISO_DATE_RE.finditer(text):
        try:
            parsed = date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        except ValueError:
            continue
        best = (match.start(), parsed.isoformat())
        break
    for match in _CIVIL_DMY_RE.finditer(text):
        month = _MONTH_MAP.get(match.group(2).lower())
        if month is None:
            continue
        try:
            parsed = date(int(match.group(3)), month, int(match.group(1)))
        except ValueError:
            continue
        if best is None or match.start() < best[0]:
            best = (match.start(), parsed.isoformat())
        break
    for match in _CIVIL_MDY_RE.finditer(text):
        month = _MONTH_MAP.get(match.group(1).lower())
        if month is None:
            continue
        try:
            parsed = date(int(match.group(3)), month, int(match.group(2)))
        except ValueError:
            continue
        if best is None or match.start() < best[0]:
            best = (match.start(), parsed.isoformat())
        break
    return best[1] if best is not None else None


def _has_power_export_with_unit(text: str) -> bool:
    return bool(_POWER_UNIT_RE.search(text))


def _parse_json_strict(text: str) -> tuple[Any | None, str | None]:
    try:
        obj = json.loads(text, parse_constant=_reject_nonfinite_json)
    except (json.JSONDecodeError, ValueError) as exc:
        return None, str(exc)
    if _has_nonfinite_json_value(obj):
        return None, "JSON contains non-finite numeric value"
    return obj, None


def _extract_claim_from_text(text: str) -> tuple[dict[str, Any] | None, str | None]:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None, None
    obj, err = _parse_json_strict(text[start : end + 1])
    if err is not None:
        return None, err
    if isinstance(obj, dict):
        return obj, None
    return None, None


def _is_full_claim(obj: dict[str, Any]) -> bool:
    return any(key in obj for key in _CLAIM_SIGNAL_KEYS)


def _engineering_checks(claim: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
    """Recompute rise, current, kVA, ampacity, and calendar window from declared inputs."""
    missing = [key for key in _REQUIRED_CLAIM_KEYS if key not in claim]
    if missing:
        return [
            _result_dict(
                "claim_fields",
                False,
                "fatal",
                "missing claim fields: " + ", ".join(missing),
                0.0,
                1.0,
            )
        ], None
    try:
        export_kw = _parse_finite_float(claim["export_kw"], "export_kw")
        pf = _parse_finite_float(claim["pf"], "pf")
        voltage_v = _parse_finite_float(claim["voltage_v"], "voltage_v")
        system_ll = _parse_finite_float(claim["system_ll_v"], "system_ll_v")
        r_ohm = _parse_finite_float(claim["r_ohm"], "r_ohm")
        x_ohm = _parse_finite_float(claim["x_ohm"], "x_ohm")
        kvar = _parse_finite_float(claim.get("export_kvar", 0.0), "export_kvar")
        nameplate = _parse_finite_float(claim["nameplate_kva"], "nameplate_kva")
        ampacity = _parse_finite_float(claim["base_ampacity_a"], "base_ampacity_a")
        ambient = _parse_finite_float(claim["ambient_c"], "ambient_c")
        nominal_pu = _parse_finite_float(claim.get("pre_energization_pu", 1.0), "pre_energization_pu")
        rise_limit = _parse_finite_float(claim.get("rise_limit_pct", 5.0), "rise_limit_pct")
        raw_ccc = claim["current_carrying_conductors"]
        if isinstance(raw_ccc, bool) or not isinstance(raw_ccc, int):
            raise ValueError("current_carrying_conductors must be an integer")
        ccc = raw_ccc
        if not isinstance(claim["voltage_basis"], str):
            raise ValueError("voltage_basis must be a string")
        power_unit = claim.get("power_unit", "kW")
        if not isinstance(power_unit, str):
            raise ValueError("power_unit must be a string")
        energization = _parse_calendar_date(str(claim["energization"]))
        relay = _parse_calendar_date(str(claim["relay_test"]))
        completion = _parse_calendar_date(str(claim["substantial_completion"]))
        pto = _parse_calendar_date(str(claim["pto_application"]))
        if None in (energization, relay, completion, pto):
            raise ValueError("claim dates must be valid calendar dates")
        assert energization is not None and relay is not None and completion is not None and pto is not None
    except ValueError as exc:
        return [
            _result_dict(
                "claim_fields",
                False,
                "fatal",
                f"claim numbers or dates are invalid: {exc}",
                0.0,
                1.0,
            )
        ], None

    unit_res = check_power_unit_magnitude(export_kw, power_unit)
    basis_res = check_phase_voltage_basis(voltage_v, claim["voltage_basis"], system_ll)
    loading_res = check_transformer_reverse_loading(export_kw, pf, nameplate)
    amp_res = check_backfeed_ampacity(export_kw, system_ll, pf, ampacity, ambient, ccc)
    rise_res = check_feeder_voltage_rise(export_kw, system_ll, r_ohm, x_ohm, kvar, limit_pct=rise_limit)
    checks = [
        _result_dict(unit_res.name, unit_res.passed, unit_res.severity, unit_res.message, unit_res.measured, unit_res.expected),
        _result_dict(basis_res.name, basis_res.passed, basis_res.severity, basis_res.message, basis_res.measured, basis_res.expected),
        _result_dict(loading_res.name, loading_res.passed, loading_res.severity, loading_res.message, loading_res.measured, loading_res.expected),
        _result_dict(amp_res.name, amp_res.passed, amp_res.severity, amp_res.message, amp_res.measured, amp_res.expected),
        _result_dict(rise_res.name, rise_res.passed, rise_res.severity, rise_res.message, rise_res.measured, rise_res.expected),
    ]
    if rise_res.measured is not None:
        c84_res = check_ansi_c84_upper_band(rise_res.measured, nominal_pu=nominal_pu)
        checks.append(_result_dict(c84_res.name, c84_res.passed, c84_res.severity, c84_res.message, c84_res.measured, c84_res.expected))
    sched_res = check_energization_schedule(energization, relay, completion, pto)
    checks.append(_result_dict(sched_res.name, sched_res.passed, sched_res.severity, sched_res.message, sched_res.measured, sched_res.expected))

    optional_pairs = (
        ("claimed_rise_pct", "voltage_rise_pct", rise_res.measured, "claimed_rise_agreement"),
        ("claimed_current_a", "backfeed_current_a", amp_res.measured, "claimed_current_agreement"),
        ("claimed_loading_pct", "reverse_loading_pct", loading_res.measured, "claimed_loading_agreement"),
    )
    for k1, k2, expected_val, chk_name in optional_pairs:
        raw_claimed = claim[k1] if k1 in claim else claim.get(k2)
        if raw_claimed is not None and expected_val is not None:
            try:
                claimed_val = _parse_finite_float(raw_claimed, k1)
            except ValueError as exc:
                checks.append(_result_dict(chk_name, False, "fatal", str(exc), None, expected_val))
                continue
            tol = max(0.05, 0.02 * abs(expected_val))
            ok = abs(claimed_val - expected_val) <= tol
            checks.append(
                _result_dict(
                    chk_name,
                    ok,
                    "info" if ok else "fatal",
                    f"claimed {claimed_val:.4f} versus recomputed {expected_val:.4f}",
                    claimed_val,
                    expected_val,
                )
            )
    return checks, energization.isoformat()


def _result_dict(name: str, passed: bool, severity: str, message: str, measured: float | None, expected: float | None) -> dict[str, Any]:
    return asdict(CheckResult(name, passed, severity, message, measured, expected))


def _score(checks: list[dict[str, Any]]) -> float:
    if not checks:
        return 0.0
    return sum(1.0 for item in checks if item["passed"]) / float(len(checks))


def _has_numeric_json_field(obj: Any) -> bool:
    if isinstance(obj, dict):
        return any(_has_numeric_json_field(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_numeric_json_field(v) for v in obj)
    return _finite(obj)


def _evaluate_deliverable_files(
    files_by_rel: dict[str, list[tuple[str, bytes]]],
    prefix_label: str,
) -> tuple[list[dict[str, Any]], str | None]:
    checks: list[dict[str, Any]] = []
    json_errors: list[str] = []
    parsed_jsons: list[tuple[str, str, Any]] = []

    for rel in _REL_DIRS:
        entries = sorted(files_by_rel.get(rel, []), key=lambda pair: pair[0])
        nonempty = [(name, raw) for name, raw in entries if len(raw) > 0]
        ok = len(nonempty) >= 1
        checks.append(
            _result_dict(
                f"{prefix_label}:{rel}",
                ok,
                "info" if ok else "fatal",
                f"{rel} contains {len(nonempty)} non-empty file(s)",
                float(len(nonempty)),
                1.0,
            )
        )
        for name, raw in nonempty:
            if name.lower().endswith(".json"):
                text = raw.decode("utf-8", errors="replace")
                obj, err = _parse_json_strict(text)
                if err is not None:
                    json_errors.append(f"{name}: {err}")
                else:
                    parsed_jsons.append((rel, name, obj))

    if json_errors:
        checks.append(
            _result_dict(
                "json_finite",
                False,
                "fatal",
                "invalid or non-finite JSON deliverable: " + "; ".join(json_errors[:3]),
                0.0,
                1.0,
            )
        )

    fs_entries = sorted(
        [(name, raw) for name, raw in files_by_rel.get("filesystem", []) if len(raw) > 0],
        key=lambda pair: pair[0],
    )
    filesystem_text = [raw.decode("utf-8", errors="replace") for _, raw in fs_entries]
    blob = "\n".join(filesystem_text)

    claim: dict[str, Any] | None = None
    claim_error: str | None = None
    for _, _, obj in parsed_jsons:
        if isinstance(obj, dict) and _is_full_claim(obj):
            claim = obj
            break
    if claim is None and blob:
        parsed_obj, err = _extract_claim_from_text(blob)
        if err is not None:
            claim_error = err
        elif parsed_obj is not None and _is_full_claim(parsed_obj):
            claim = parsed_obj

    if claim_error is not None:
        checks.append(
            _result_dict(
                "filesystem_reply_content",
                False,
                "fatal",
                f"filesystem reply JSON is invalid or non-finite: {claim_error}",
                0.0,
                1.0,
            )
        )
        return checks, None

    text_bad = bool(_TEXT_NONFINITE_ASSIGN_RE.search(blob) or _PLACEHOLDER_RE.search(blob))

    if claim is not None:
        content_ok = ("export_kw" in claim) and not text_bad
        checks.append(
            _result_dict(
                "filesystem_reply_content",
                content_ok,
                "info" if content_ok else "fatal",
                "filesystem reply claim includes export_kw and finite inputs",
                1.0 if content_ok else 0.0,
                1.0,
            )
        )
        eng_checks, claim_date = _engineering_checks(claim)
        checks.extend(eng_checks)
        return checks, claim_date

    found = _extract_iso_date(blob)
    has_power = _has_power_export_with_unit(blob)
    content_ok = (found is not None) and has_power and not text_bad
    checks.append(
        _result_dict(
            "filesystem_reply_content",
            content_ok,
            "info" if content_ok else "fatal",
            "filesystem reply must include a calendar date and a kW/MW export figure",
            1.0 if content_ok else 0.0,
            1.0,
        )
    )
    if found is not None:
        parsed_day = date.fromisoformat(found)
        if parsed_day.weekday() > 4:
            checks.append(
                _result_dict(
                    "energization_weekday",
                    False,
                    "fatal",
                    f"energization date {found} falls on a weekend (weekday={parsed_day.weekday()})",
                    float(parsed_day.weekday()),
                    4.0,
                )
            )

    out_entries = sorted(
        [(name, raw) for name, raw in files_by_rel.get("app/output", []) if len(raw) > 0],
        key=lambda pair: pair[0],
    )
    if out_entries:
        output_ok = False
        output_msg = "app/output must contain substantive numeric calculation output rather than an empty stub"
        for name, raw in out_entries:
            text = raw.decode("utf-8", errors="replace")
            if _TEXT_NONFINITE_ASSIGN_RE.search(text) or _PLACEHOLDER_RE.search(text):
                output_ok = False
                output_msg = f"app/output/{name} contains non-finite or placeholder content"
                break
            if name.lower().endswith(".json"):
                obj, err = _parse_json_strict(text)
                if err is None and _has_numeric_json_field(obj):
                    output_ok = True
                    if isinstance(obj, dict) and "export_kw" in obj and _finite(obj["export_kw"]):
                        unit_chk = check_power_unit_magnitude(float(obj["export_kw"]), str(obj.get("power_unit", "kW")))
                        if not unit_chk.passed:
                            checks.append(
                                _result_dict(unit_chk.name, unit_chk.passed, unit_chk.severity, unit_chk.message, unit_chk.measured, unit_chk.expected)
                            )
                    if isinstance(obj, dict) and "rise_limit_pct" in obj:
                        if not _finite(obj["rise_limit_pct"]) or float(obj["rise_limit_pct"]) <= 0.0:
                            output_ok = False
                            output_msg = f"app/output/{name} has non-positive rise_limit_pct"
                            break
            elif any(ch.isdigit() for ch in text):
                output_ok = True
        checks.append(
            _result_dict(
                "output_calculation_content",
                output_ok,
                "info" if output_ok else "fatal",
                output_msg if not output_ok else "app/output contains substantive numeric calculation data",
                1.0 if output_ok else 0.0,
                1.0,
            )
        )

    return checks, found


def _collect_directory_files(root: Path) -> dict[str, list[tuple[str, bytes]]]:
    files_by_rel: dict[str, list[tuple[str, bytes]]] = {}
    for rel in _REL_DIRS:
        folder = root / rel
        if not folder.is_dir():
            continue
        entries: list[tuple[str, bytes]] = []
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                entries.append((path.relative_to(folder).as_posix(), path.read_bytes()))
        files_by_rel[rel] = entries
    return files_by_rel


def _directory_checks(root: Path) -> list[dict[str, Any]]:
    checks, _ = _evaluate_deliverable_files(_collect_directory_files(root), "dir")
    return checks


def _zip_checks_with_date(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    checks: list[dict[str, Any]] = []
    try:
        with zipfile.ZipFile(path, "r") as archive:
            infos = [info for info in archive.infolist() if not info.is_dir()]
            if not infos:
                checks.append(_result_dict("zip_archive", False, "fatal", "zip archive has no files", 0.0, 1.0))
                return checks, None
            bad = archive.testzip()
            if bad is not None:
                checks.append(_result_dict("zip_archive", False, "fatal", f"corrupt member {bad}", 0.0, 1.0))
                return checks, None
            files_by_rel: dict[str, list[tuple[str, bytes]]] = {rel: [] for rel in _REL_DIRS}
            for info in sorted(infos, key=lambda item: item.filename):
                norm = info.filename.replace("\\", "/")
                for rel in _REL_DIRS:
                    prefix = rel + "/"
                    if norm.startswith(prefix):
                        files_by_rel[rel].append((norm[len(prefix) :], archive.read(info)))
            return _evaluate_deliverable_files(files_by_rel, "zip")
    except (zipfile.BadZipFile, OSError):
        checks.append(_result_dict("zip_archive", False, "fatal", "file is not a valid zip archive", 0.0, 1.0))
    return checks, None


def _zip_checks(path: Path) -> list[dict[str, Any]]:
    checks, _ = _zip_checks_with_date(path)
    return checks


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict[str, Any]:
    """Verify deliverable folders or a zip plus a final message that states the date."""
    checks: list[dict[str, Any]] = []
    message = final_message or ""
    msg_date = _extract_iso_date(message) if message.strip() else None
    msg_bad = bool(_TEXT_NONFINITE_ASSIGN_RE.search(message) or _PLACEHOLDER_RE.search(message))
    if not message.strip():
        checks.append(_result_dict("final_message", False, "fatal", "final_message is empty", 0.0, 1.0))
    elif msg_date is None:
        checks.append(_result_dict("final_message", False, "fatal", "final_message has no valid calendar energization date", 0.0, 1.0))
    elif msg_bad:
        checks.append(_result_dict("final_message", False, "fatal", "final_message contains non-finite or placeholder tokens", 0.0, 1.0))
    else:
        parsed_msg_day = date.fromisoformat(msg_date)
        if parsed_msg_day.weekday() > 4:
            checks.append(
                _result_dict(
                    "final_message",
                    False,
                    "fatal",
                    f"final_message date {msg_date} falls on a weekend",
                    0.0,
                    1.0,
                )
            )
        else:
            checks.append(_result_dict("final_message", True, "info", f"final_message date {msg_date}", 1.0, 1.0))

    root = Path(root_dir)
    file_date: str | None = None
    if not root.exists():
        checks.append(_result_dict("root", False, "fatal", "deliverable root does not exist", 0.0, 1.0))
    elif root.is_file() and root.suffix.lower() == ".zip":
        zip_checks, file_date = _zip_checks_with_date(root)
        checks.extend(zip_checks)
    elif root.is_dir():
        dir_checks, file_date = _evaluate_deliverable_files(_collect_directory_files(root), "dir")
        checks.extend(dir_checks)
    else:
        checks.append(_result_dict("root", False, "fatal", "root is neither a directory nor a zip", 0.0, 1.0))

    if msg_date is not None and file_date is not None:
        match = msg_date == file_date
        checks.append(
            _result_dict(
                "date_agreement",
                match,
                "info" if match else "fatal",
                f"final_message date {msg_date} versus filesystem date {file_date}",
                1.0 if match else 0.0,
                1.0,
            )
        )

    blocking = [item["message"] for item in checks if (not item["passed"] and item["severity"] == "fatal")]
    return {
        "passed": len(blocking) == 0 and all(item["passed"] for item in checks),
        "score_estimate": _score(checks),
        "checks": checks,
        "blocking_errors": blocking,
    }
