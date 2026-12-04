# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic verifier for a solar supplemental interconnection review.

SI units unless a function docstring states otherwise. Currents are amperes,
line-to-line voltage is volts, feeder impedance is ohms per metre, length is
metres, temperature is degrees Celsius, and transformer quantities are kW and kVA.
"""

from __future__ import annotations

import math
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
DEFAULT_VOLTAGE_RISE_LIMIT_PCT = 3.0
_TEXT_SUFFIXES = {".txt", ".md", ".json", ".csv", ".html", ".py"}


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

    temp_correction and bundling_factor are dimensionless and must lie in (0, 1].
    A value such as 91 (percent) fails closed.
    """
    name = "pv_source_circuit_ampacity"
    if isc_a <= 0 or n_parallel < 1 or conductor_base_ampacity_a <= 0:
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="Isc, parallel count, and base ampacity must be positive",
            measured=float(isc_a),
            expected=0.0,
        )
    if not (0.0 < temp_correction <= 1.0) or not (0.0 < bundling_factor <= 1.0):
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="Temperature and bundling factors must be dimensionless values in (0, 1], not percentages",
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
) -> CheckResult:
    """Three-phase feeder voltage-rise screen. SI units.

    delta_V = sqrt(3) * I * L * (R * pf + X * sin(acos(pf)))
    rise_pct = 100 * delta_V / V_LL

    R and X are ohms per metre. Values above 0.05 ohm/m are rejected as a
    kilometre-versus-metre (or ohm/kft) unit mix-up for a distribution feeder.
    power_factor is the absolute displacement power factor in (0, 1].
    The default limit is 3 percent, a supplemental-review screen used so the
    rise can still fit inside ANSI C84.1 Range A when added to an already
    elevated feeder voltage.
    """
    name = "three_phase_voltage_rise"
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
    sin_phi = math.sin(math.acos(power_factor))
    impedance_term = r_ohm_per_m * power_factor + x_ohm_per_m * sin_phi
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

    beta_voc_per_c must be negative and its magnitude must not exceed 0.02,
    which rejects a percent-per-degree entry such as -0.30 instead of -0.0030.
    T_min_C must be in [-60, 25].
    """
    name = "cold_voc_vs_system_limit"
    if voc_stc_v <= 0 or n_series < 1 or v_limit_v <= 0:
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
    if abs(beta_voc_per_c) > 0.02:
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="beta magnitude above 0.02 per degree indicates percent-per-degree was supplied instead of per-unit",
            measured=float(beta_voc_per_c),
            expected=-0.003,
        )
    if t_min_c > 25.0 or t_min_c < -60.0:
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="T_min must be in [-60, 25] C for a cold-Voc design check",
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
) -> CheckResult:
    """Steady-state interconnection transformer loading.

    S_kVA = inverter_ac_kw / power_factor
    loading = S_kVA / transformer_kVA

    power_factor must be in [0.85, 1.0]. max_loading_fraction defaults to 1.0
    of nameplate and must lie in (0, 1].
    """
    name = "interconnection_transformer_loading"
    if inverter_ac_kw < 0 or transformer_kva <= 0:
        return CheckResult(
            name=name,
            passed=False,
            severity="blocking",
            message="Inverter kW must be non-negative and transformer kVA must be positive",
            measured=float(inverter_ac_kw),
            expected=float(transformer_kva),
        )
    if not (0.85 <= power_factor <= 1.0):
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


def _read_text_file(path: Path, limit: int = 400_000) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[:limit]
    except OSError:
        return ""


def _zip_text_members(path: Path) -> str:
    chunks: list[str] = []
    try:
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                return ""
            for info in archive.infolist():
                if info.is_dir() or info.file_size > 2_000_000:
                    continue
                if Path(info.filename).suffix.lower() not in _TEXT_SUFFIXES:
                    continue
                chunks.append(archive.read(info).decode("utf-8", errors="replace"))
    except (zipfile.BadZipFile, OSError):
        return ""
    return "\n".join(chunks)[:400_000]


def _dir_corpus(path: Path) -> tuple[str, list[str]]:
    errors: list[str] = []
    if not path.exists():
        return "", [f"missing deliverable path: {path}"]
    if path.is_file() and path.suffix.lower() == ".zip":
        if path.stat().st_size == 0:
            return "", [f"empty archive: {path}"]
        text = _zip_text_members(path)
        if not text.strip():
            return "", [f"corrupt or text-less archive: {path}"]
        return text, errors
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
            piece = _zip_text_members(item)
            if not piece.strip():
                errors.append(f"corrupt or text-less archive: {item}")
            else:
                texts.append(piece)
        elif item.suffix.lower() in _TEXT_SUFFIXES:
            texts.append(_read_text_file(item))
    return "\n".join(texts), errors


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict[str, Any]:
    """Verify deliverable directories, memo substance, and the final narrative.

    Each TASK_SPEC deliverable is resolved relative to root_dir by stripping
    leading and trailing slashes. A directory must contain readable text, or a
    zip of text members. The combined corpus must mention interconnection,
    IEEE 1547, voltage, ampacity, and at least one digit. final_message must
    contain 'interconnection' and be at least 40 characters.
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
    required_tokens = ["interconnection", "ieee 1547", "voltage", "ampacity"]
    missing = [token for token in required_tokens if token not in memo]
    has_number = any(character.isdigit() for character in memo)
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
            measured=float(len(required_tokens) - len(missing)),
            expected=float(len(required_tokens)),
        ).as_dict()
    )
    narrative = (final_message or "").strip()
    narrative_ok = len(narrative) >= 40 and "interconnection" in narrative.lower()
    if not narrative_ok:
        blocking.append(
            "final_message must be at least 40 characters and discuss interconnection"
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
