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

import math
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
    if voltage_ll_v <= 0.0 or pf <= 0.0 or pf > 1.0:
        raise ValueError("voltage_ll_v must be positive and pf must be in (0, 1]")
    return (export_kw * 1000.0) / (math.sqrt(3.0) * voltage_ll_v * pf)


def voltage_rise_percent(
    export_kw: float,
    voltage_ll_v: float,
    r_ohm: float,
    x_ohm: float,
    export_kvar: float = 0.0,
) -> float:
    """Percent line-to-line rise. See module docstring for the equation."""
    if voltage_ll_v <= 0.0:
        raise ValueError("voltage_ll_v must be positive")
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
    if base_ampacity_a <= 0.0:
        return CheckResult("backfeed_ampacity", False, "fatal", "base ampacity must be positive", None, None)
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
    if pf <= 0.0 or pf > 1.0 or nameplate_kva <= 0.0:
        return CheckResult(
            "transformer_reverse_loading",
            False,
            "fatal",
            "pf must be in (0, 1] and nameplate_kva must be positive",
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


def _extract_iso_date(text: str) -> str | None:
    for i in range(0, max(0, len(text) - 9)):
        chunk = text[i : i + 10]
        if (
            len(chunk) == 10
            and chunk[4] == "-"
            and chunk[7] == "-"
            and chunk[0:4].isdigit()
            and chunk[5:7].isdigit()
            and chunk[8:10].isdigit()
        ):
            return chunk
    return None


def _result_dict(name: str, passed: bool, severity: str, message: str, measured: float | None, expected: float | None) -> dict[str, Any]:
    return asdict(CheckResult(name, passed, severity, message, measured, expected))


def _score(checks: list[dict[str, Any]]) -> float:
    if not checks:
        return 0.0
    return sum(1.0 for item in checks if item["passed"]) / float(len(checks))


def _directory_checks(root: Path) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    filesystem_text: list[str] = []
    for rel in _REL_DIRS:
        folder = root / rel
        if not folder.is_dir():
            checks.append(_result_dict(f"dir:{rel}", False, "fatal", f"missing directory {rel}", 0.0, 1.0))
            continue
        files = [p for p in folder.rglob("*") if p.is_file()]
        nonempty = [p for p in files if p.stat().st_size > 0]
        ok = len(nonempty) >= 1
        checks.append(
            _result_dict(
                f"dir:{rel}",
                ok,
                "info" if ok else "fatal",
                f"{rel} contains {len(nonempty)} non-empty file(s)",
                float(len(nonempty)),
                1.0,
            )
        )
        if rel == "filesystem":
            for path in nonempty:
                filesystem_text.append(path.read_text(encoding="utf-8", errors="replace"))
    blob = "\n".join(filesystem_text)
    found = _extract_iso_date(blob)
    has_kw = "kw" in blob.lower()
    content_ok = found is not None and has_kw
    checks.append(
        _result_dict(
            "filesystem_reply_content",
            content_ok,
            "info" if content_ok else "fatal",
            "filesystem reply must include an ISO date and a kW export figure",
            1.0 if content_ok else 0.0,
            1.0,
        )
    )
    return checks


def _zip_checks(path: Path) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    try:
        with zipfile.ZipFile(path, "r") as archive:
            infos = [info for info in archive.infolist() if not info.is_dir()]
            if not infos:
                checks.append(_result_dict("zip_archive", False, "fatal", "zip archive has no files", 0.0, 1.0))
                return checks
            bad = archive.testzip()
            if bad is not None:
                checks.append(_result_dict("zip_archive", False, "fatal", f"corrupt member {bad}", 0.0, 1.0))
                return checks
            names = [info.filename for info in infos]
            filesystem_blob: list[str] = []
            for rel in _REL_DIRS:
                prefix = rel + "/"
                members = [info for info in infos if info.filename.replace("\\", "/").startswith(prefix) and info.file_size > 0]
                ok = len(members) >= 1
                checks.append(
                    _result_dict(
                        f"zip:{rel}",
                        ok,
                        "info" if ok else "fatal",
                        f"zip prefix {prefix} has {len(members)} non-empty member(s)",
                        float(len(members)),
                        1.0,
                    )
                )
                if rel == "filesystem":
                    for info in members:
                        filesystem_blob.append(archive.read(info).decode("utf-8", errors="replace"))
            blob = "\n".join(filesystem_blob)
            found = _extract_iso_date(blob)
            content_ok = found is not None and "kw" in blob.lower()
            checks.append(
                _result_dict(
                    "filesystem_reply_content",
                    content_ok,
                    "info" if content_ok else "fatal",
                    "zip filesystem reply must include an ISO date and a kW export figure",
                    1.0 if content_ok else 0.0,
                    1.0,
                )
            )
            _ = names
    except zipfile.BadZipFile:
        checks.append(_result_dict("zip_archive", False, "fatal", "file is not a valid zip archive", 0.0, 1.0))
    return checks


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict[str, Any]:
    """Verify deliverable folders or a zip plus a final message that states the date."""
    checks: list[dict[str, Any]] = []
    message = final_message or ""
    msg_date = _extract_iso_date(message) if message.strip() else None
    if not message.strip():
        checks.append(_result_dict("final_message", False, "fatal", "final_message is empty", 0.0, 1.0))
    elif msg_date is None:
        checks.append(_result_dict("final_message", False, "fatal", "final_message has no ISO energization date", 0.0, 1.0))
    else:
        checks.append(_result_dict("final_message", True, "info", f"final_message date {msg_date}", 1.0, 1.0))

    root = Path(root_dir)
    file_date: str | None = None
    if not root.exists():
        checks.append(_result_dict("root", False, "fatal", "deliverable root does not exist", 0.0, 1.0))
    elif root.is_file() and root.suffix.lower() == ".zip":
        checks.extend(_zip_checks(root))
    elif root.is_dir():
        checks.extend(_directory_checks(root))
        blob_parts: list[str] = []
        fs = root / "filesystem"
        if fs.is_dir():
            for path in fs.rglob("*"):
                if path.is_file() and path.stat().st_size > 0:
                    blob_parts.append(path.read_text(encoding="utf-8", errors="replace"))
        file_date = _extract_iso_date("\n".join(blob_parts))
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
