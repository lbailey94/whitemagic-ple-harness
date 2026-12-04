# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic PE checks for an office-complex PV permission-to-operate memo.

Units are explicit on every quantitative check:
- voltage in volts
- current in amperes
- temperature in degrees Celsius
- length in feet for the copper voltage-drop equation
- circular mils for conductor area
- temperature and conduit factors are dimensionless
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re
import zipfile
from typing import Any


TASK_SPEC: dict[str, Any] = {
    "id": "permission-to-operate-memo",
    "title": "Permission-to-operate memo for an office complex's PV system",
    "domain": "Electrical engineering",
    "grading": "rubric",
    "deliverables": ["/filesystem/", "/app/output/", "/app/tools/.apps_data/"],
    "governing_standards": [
        "NFPA 70 (NEC) 2023 Articles 690 and 705",
        "IEEE 1547-2018",
        "IEEE 1547.1-2020",
        "UL 1741 SB",
        "ANSI C84.1-2020",
        "NFPA 70E-2021",
        "UL 61730",
    ],
    "fatal_traps": [
        "Using STC nameplate Voc with no NEC 690.7 cold-temperature correction, so a rooftop string exceeds the inverter maximum DC input at the record-low cell temperature.",
        "Sizing PV source conductors to Isc only and omitting the NEC 690.8 125% maximum-current factor and the additional 125% continuous-load factor (156% of Isc before adjustment).",
        "Applying NEC 705.12(B) as main breaker plus inverter nameplate current against 120% of busbar, without multiplying continuous inverter output current by 125%.",
        "Computing single-phase voltage drop with a one-way multiplier or feeding the Chapter 9 copper formula in metres instead of feet.",
        "Taking 90 C column ampacity credit and then skipping ambient-temperature and bundling adjustment factors required by NEC 310.15.",
        "Issuing a permission-to-operate memo while the measured utilization voltage sits outside ANSI C84.1 Range A, or without an IEEE 1547-2018 / UL 1741 SB anti-islanding statement.",
        "Sealing the memo against an empty /app/output package, a missing single-line, or a corrupt ZIP in the deliverable tree.",
        "Treating rapid shutdown and equipment grounding of an office rooftop array as optional rather than as NEC 690.12 / 690.43 conditions of interconnection.",
    ],
}

# Copper voltage-drop constant, approximate DC resistance basis used with
# circular mils and one-way length in feet. VD uses the round trip (factor 2).
K_COPPER_OHM_CMIL_PER_FT: float = 12.9
BRANCH_VD_LIMIT_PERCENT: float = 3.0
# ANSI C84.1 Range A for 240 V nominal utilization voltage.
ANSI_240_RANGE_A_MIN_V: float = 228.0
ANSI_240_RANGE_A_MAX_V: float = 252.0

_VOLTAGE_TOKEN = re.compile(r"\d+(?:\.\d+)?\s*v\b", re.IGNORECASE)


@dataclass(frozen=True)
class CheckResult:
    """One engineering or packaging check."""

    name: str
    passed: bool
    severity: str
    message: str
    measured: float
    expected: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_string_voc_cold(
    v_oc_stc_v: float,
    n_series: int,
    beta_voc_per_c: float,
    t_min_c: float,
    inverter_max_dc_v: float,
    t_stc_c: float = 25.0,
) -> CheckResult:
    """NEC 690.7 maximum PV source-circuit voltage at the lowest expected temperature.

    V_string = n_series * V_oc_STC * [1 + beta_Voc * (T_min - T_STC)]

    beta_Voc is in 1/°C and is negative for crystalline-silicon modules.
    The cold string voltage must be less than or equal to the inverter maximum
    DC input voltage. All voltages are in volts and temperatures are in °C.
    """
    if n_series < 1:
        raise ValueError("n_series must be >= 1")
    if v_oc_stc_v <= 0 or inverter_max_dc_v <= 0:
        raise ValueError("voltages must be positive")
    factor = 1.0 + beta_voc_per_c * (t_min_c - t_stc_c)
    if factor <= 0.0:
        raise ValueError("temperature coefficient produced a non-positive Voc")
    v_string = float(n_series) * v_oc_stc_v * factor
    passed = v_string <= inverter_max_dc_v + 1e-6
    return CheckResult(
        name="string_voc_cold",
        passed=passed,
        severity="info" if passed else "blocking",
        message=(
            "Cold-temperature string Voc is %.3f V at T_min=%.1f C versus "
            "inverter maximum DC input %.3f V (NEC 690.7)."
            % (v_string, t_min_c, inverter_max_dc_v)
        ),
        measured=v_string,
        expected=inverter_max_dc_v,
    )


def check_pv_source_circuit_ampacity(
    i_sc_a: float,
    n_parallel: int,
    base_ampacity_a: float,
    temp_correction: float,
    conduit_adjustment: float,
) -> CheckResult:
    """NEC 690.8 PV source-circuit conductor ampacity.

    I_max = 1.25 * n_parallel * I_sc
    Required ampacity before adjustment = 1.25 * I_max = 1.5625 * n_parallel * I_sc
    Ampacity after temperature and bundling factors must still be >= I_max.

    temp_correction and conduit_adjustment are dimensionless and must lie in (0, 1].
    Currents are in amperes. measured is the adjusted ampacity; expected is I_max.
    The check also fails when table ampacity is below 1.25 * I_max.
    """
    if i_sc_a <= 0 or n_parallel < 1 or base_ampacity_a <= 0:
        raise ValueError("current, parallel count, and base ampacity must be positive")
    if not (0.0 < temp_correction <= 1.0) or not (0.0 < conduit_adjustment <= 1.0):
        raise ValueError("adjustment factors must lie in (0, 1]")
    i_max = 1.25 * float(n_parallel) * i_sc_a
    i_req_before = 1.25 * i_max
    adjusted = base_ampacity_a * temp_correction * conduit_adjustment
    passed = (base_ampacity_a + 1e-9 >= i_req_before) and (adjusted + 1e-9 >= i_max)
    return CheckResult(
        name="pv_source_circuit_ampacity",
        passed=passed,
        severity="info" if passed else "blocking",
        message=(
            "I_max=%.4f A, required pre-adjustment ampacity=%.4f A, "
            "table ampacity=%.4f A, adjusted ampacity=%.4f A (NEC 690.8)."
            % (i_max, i_req_before, base_ampacity_a, adjusted)
        ),
        measured=adjusted,
        expected=i_max,
    )


def check_ac_voltage_drop_copper(
    current_a: float,
    length_ft: float,
    circular_mils: float,
    voltage_v: float,
    limit_percent: float = BRANCH_VD_LIMIT_PERCENT,
    length_unit: str = "ft",
) -> CheckResult:
    """Single-phase copper voltage drop with an explicit round trip.

    VD% = 100 * (2 * K * I * L_ft) / (CM * V)
    K = 12.9 ohm·circular-mil/foot.

    length_unit must be 'ft'. Any other unit is treated as a failed unit trap
    and does not silently convert. Current is amperes, length is feet when
    valid, area is circular mils, and voltage is volts. The default limit is
    the 3% branch-circuit value used for this PTO review.
    """
    if length_unit != "ft":
        return CheckResult(
            name="ac_voltage_drop_copper",
            passed=False,
            severity="blocking",
            message=(
                "Unit trap: length_unit=%r is not feet. The K=12.9 formula "
                "is defined for one-way length in feet and must not be fed metres."
                % (length_unit,)
            ),
            measured=-1.0,
            expected=limit_percent,
        )
    if min(current_a, length_ft, circular_mils, voltage_v, limit_percent) <= 0:
        raise ValueError("voltage-drop inputs must be positive")
    vd_percent = (
        100.0
        * (2.0 * K_COPPER_OHM_CMIL_PER_FT * current_a * length_ft)
        / (circular_mils * voltage_v)
    )
    passed = vd_percent <= limit_percent + 1e-9
    return CheckResult(
        name="ac_voltage_drop_copper",
        passed=passed,
        severity="info" if passed else "blocking",
        message=(
            "Single-phase copper voltage drop is %.4f%% over %.2f ft at %.2f A, "
            "%.0f cmil, %.1f V; PTO limit is %.2f%%."
            % (vd_percent, length_ft, current_a, circular_mils, voltage_v, limit_percent)
        ),
        measured=vd_percent,
        expected=limit_percent,
    )


def check_busbar_120_percent(
    bus_rating_a: float,
    main_ocpd_a: float,
    inverter_continuous_ac_a: float,
) -> CheckResult:
    """NEC 705.12(B) load-side 120% busbar rule.

    main OCPD + 1.25 * I_inverter_continuous <= 1.20 * busbar rating

    All values are amperes. measured is the occupied ampacity and expected is
    the 120% bus allowance. Equality is accepted.
    """
    if bus_rating_a <= 0 or main_ocpd_a <= 0 or inverter_continuous_ac_a < 0:
        raise ValueError("bus rating and main OCPD must be positive")
    allowance = 1.20 * bus_rating_a
    occupied = main_ocpd_a + 1.25 * inverter_continuous_ac_a
    passed = occupied <= allowance + 1e-6
    return CheckResult(
        name="busbar_120_percent",
        passed=passed,
        severity="info" if passed else "blocking",
        message=(
            "NEC 705.12(B) occupied %.4f A versus 120%% bus allowance %.4f A "
            "(main %.2f A + 125%% of %.4f A inverter continuous)."
            % (occupied, allowance, main_ocpd_a, inverter_continuous_ac_a)
        ),
        measured=occupied,
        expected=allowance,
    )


def check_service_voltage_range_a(
    measured_v: float,
    nominal_v: float = 240.0,
) -> CheckResult:
    """ANSI C84.1 Range A window for a 240 V nominal office utilization voltage.

    Range A is 228 V through 252 V inclusive. Other nominals are rejected so a
    208 V or 480 V reading cannot be compared with the 240 V window by mistake.
    """
    if nominal_v != 240.0:
        return CheckResult(
            name="service_voltage_range_a",
            passed=False,
            severity="blocking",
            message=(
                "Nominal %.1f V is outside the implemented 240 V Range A check."
                % (nominal_v,)
            ),
            measured=measured_v,
            expected=240.0,
        )
    if measured_v <= 0:
        raise ValueError("measured voltage must be positive")
    passed = ANSI_240_RANGE_A_MIN_V <= measured_v <= ANSI_240_RANGE_A_MAX_V
    return CheckResult(
        name="service_voltage_range_a",
        passed=passed,
        severity="info" if passed else "blocking",
        message=(
            "Measured utilization voltage %.2f V versus ANSI C84.1 Range A "
            "%.0f-%.0f V at %.0f V nominal."
            % (measured_v, ANSI_240_RANGE_A_MIN_V, ANSI_240_RANGE_A_MAX_V, nominal_v)
        ),
        measured=measured_v,
        expected=nominal_v,
    )


def _rel_deliverable(token: str) -> Path:
    cleaned = token.strip().strip("/\\").replace("\\", "/")
    return Path(cleaned)


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict[str, Any]:
    """Verify the PTO package layout, memo substance, and optional ZIP integrity.

    Deliverable tokens in TASK_SPEC are absolute-looking harness paths. They are
    resolved relative to root_dir. A passing package has:
    - filesystem/ as a non-empty directory
    - app/output/ containing a non-empty memo that states permission to operate,
      IEEE 1547, a single-line (or one-line), and at least one voltage in volts
    - app/tools/.apps_data/ as a directory
    - no unreadable or empty ZIP archives anywhere under root_dir
    - a non-empty final_message that states permission or PTO
    """
    root = Path(root_dir)
    checks: list[dict[str, Any]] = []
    blocking: list[str] = []

    def add(name: str, passed: bool, message: str, measured: float, expected: float) -> None:
        severity = "info" if passed else "blocking"
        result = CheckResult(name, passed, severity, message, measured, expected)
        checks.append(result.to_dict())
        if not passed:
            blocking.append(message)

    if not root.is_dir():
        add("root_exists", False, "Deliverable root %s is not a directory." % (root,), 0.0, 1.0)
        return {
            "passed": False,
            "score_estimate": 0.0,
            "checks": checks,
            "blocking_errors": blocking,
        }

    for token in TASK_SPEC["deliverables"]:
        rel = _rel_deliverable(token)
        path = root / rel
        add(
            "dir:%s" % (rel.as_posix(),),
            path.is_dir(),
            "Required directory %s %s." % (rel.as_posix(), "exists" if path.is_dir() else "is missing"),
            1.0 if path.is_dir() else 0.0,
            1.0,
        )

    filesystem = root / "filesystem"
    file_count = 0
    if filesystem.is_dir():
        file_count = sum(1 for item in filesystem.rglob("*") if item.is_file())
    add(
        "filesystem_nonempty",
        file_count >= 1,
        "filesystem/ contains %d file(s); a single-line or interconnection record is required." % (file_count,),
        float(file_count),
        1.0,
    )

    output = root / "app" / "output"
    memo_text = ""
    memo_bytes = 0
    if output.is_dir():
        for item in sorted(output.rglob("*")):
            if item.is_file() and item.suffix.lower() in {".md", ".txt", ".memo", ".rst"}:
                chunk = _read_text(item)
                memo_text += "\n" + chunk
                memo_bytes += item.stat().st_size
    lowered = memo_text.lower()
    has_permission = "permission to operate" in lowered
    has_1547 = "ieee 1547" in lowered
    has_oneline = ("single-line" in lowered) or ("one-line" in lowered) or ("oneline" in lowered)
    has_voltage = _VOLTAGE_TOKEN.search(memo_text) is not None
    memo_ok = memo_bytes > 0 and has_permission and has_1547 and has_oneline and has_voltage
    add(
        "pto_memo_substance",
        memo_ok,
        (
            "Memo bytes=%d, permission=%s, IEEE 1547=%s, single-line=%s, voltage token=%s."
            % (memo_bytes, has_permission, has_1547, has_oneline, has_voltage)
        ),
        float(memo_bytes),
        1.0,
    )

    zip_failures = 0
    zip_count = 0
    for archive in root.rglob("*.zip"):
        if not archive.is_file():
            continue
        zip_count += 1
        try:
            with zipfile.ZipFile(archive) as handle:
                names = handle.namelist()
                bad = handle.testzip()
                if bad is not None or len(names) == 0:
                    zip_failures += 1
        except zipfile.BadZipFile:
            zip_failures += 1
    add(
        "zip_integrity",
        zip_failures == 0,
        "Found %d ZIP archive(s) and %d corrupt or empty archive(s)." % (zip_count, zip_failures),
        float(zip_failures),
        0.0,
    )

    message = (final_message or "").strip()
    message_ok = len(message) >= 12 and (
        "permission" in message.lower() or "pto" in message.lower()
    )
    add(
        "final_message",
        message_ok,
        "Final message length %d; an explicit permission-to-operate statement is required." % (len(message),),
        float(len(message)),
        12.0,
    )

    passed_n = sum(1 for item in checks if item["passed"])
    score = 100.0 * passed_n / float(len(checks)) if checks else 0.0
    return {
        "passed": len(blocking) == 0,
        "score_estimate": round(score, 4),
        "checks": checks,
        "blocking_errors": blocking,
    }
