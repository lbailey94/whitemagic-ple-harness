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
import json
import math
from pathlib import Path
import re
import zipfile
import zlib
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
_LENGTH_UNITS = frozenset({"ft", "feet", "foot"})
_NONFINITE_TOKENS = frozenset({"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity", "nan"})
_TEXT_NONFINITE_RE = re.compile(
    r"(?i)(?:[:=,|]\s*|^\s*)[+-]?(?:inf(?:inity)?|nan)(?=\s*(?:[,;|}\]\r\n]|$))",
    re.MULTILINE,
)
_KEY_VALUE_RE = re.compile(
    r"""(?i)(?<![a-z0-9_])["']?(?P<k>[a-z][a-z0-9_]{1,40})["']?\s*[:=,]\s*(?P<v>[-+]?(?:inf(?:inity)?|nan|\d+(?:\.\d*)?(?:[eE][-+]?\d+)?))(?![a-z0-9_.])"""
)
_LENGTH_UNIT_RE = re.compile(r"""(?i)\blength_unit\s*[:=]\s*["']?([a-zA-Z.]+)["']?""")
_SERVICE_VOLTAGE_PROSE_RE = re.compile(
    r"(?i)(?:measured\s+(?:service|utilization)\s+voltage|service\s+voltage|utilization\s+voltage)\s*(?:is|of|=|:)?\s*([-+]?\d+(?:\.\d+)?)\s*v\b"
)
_MEMO_NEGATION_RE = re.compile(
    r"(?i)\b(?:not\s+a\s+permission\s+to\s+operate|permission\s+to\s+operate\s+(?:is\s+)?(?:denied|rejected|withheld)|do\s+not\s+(?:grant|issue)\s+permission\s+to\s+operate)\b"
)
_MSG_NEGATION_RE = re.compile(
    r"(?i)\b(?:permission\s+(?:is\s+)?(?:denied|rejected|withheld)|pto\s+(?:is\s+)?(?:denied|rejected|withheld)|not\s+a\s+permission\s+to\s+operate|not\s+granted)\b"
)
_PLACEHOLDER_RE = re.compile(r"(?i)\b(?:todo|placeholder|not\s+calculated|tbd)\b")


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
    if isinstance(n_series, bool) or n_series < 1:
        raise ValueError("n_series must be >= 1")
    if not all(
        math.isfinite(x)
        for x in (v_oc_stc_v, beta_voc_per_c, t_min_c, inverter_max_dc_v, t_stc_c)
    ):
        return CheckResult(
            "string_voc_cold",
            False,
            "blocking",
            "Voc inputs must be finite.",
            -1.0,
            inverter_max_dc_v if math.isfinite(inverter_max_dc_v) else 0.0,
        )
    if v_oc_stc_v <= 0 or inverter_max_dc_v <= 0:
        raise ValueError("voltages must be positive")
    if t_min_c >= t_stc_c:
        return CheckResult(
            "string_voc_cold",
            False,
            "blocking",
            "T_min must be below STC or the NEC 690.7 cold-temperature correction is skipped.",
            t_min_c,
            t_stc_c,
        )
    if not (-0.01 <= beta_voc_per_c <= -0.001):
        return CheckResult(
            "string_voc_cold",
            False,
            "blocking",
            "beta_Voc must be a negative per-°C coefficient in [-0.01, -0.001], not a positive sign or a percent.",
            beta_voc_per_c,
            -0.003,
        )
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
    if isinstance(n_parallel, bool) or n_parallel < 1:
        raise ValueError("current, parallel count, and base ampacity must be positive")
    if not all(math.isfinite(x) for x in (i_sc_a, base_ampacity_a, temp_correction, conduit_adjustment)):
        return CheckResult(
            "pv_source_circuit_ampacity",
            False,
            "blocking",
            "Ampacity inputs must be finite.",
            -1.0,
            1.0,
        )
    if i_sc_a <= 0 or base_ampacity_a <= 0:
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
    if length_unit.strip().lower().rstrip(".") not in _LENGTH_UNITS:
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
            expected=limit_percent if math.isfinite(limit_percent) else BRANCH_VD_LIMIT_PERCENT,
        )
    if not all(math.isfinite(x) for x in (current_a, length_ft, circular_mils, voltage_v, limit_percent)):
        return CheckResult(
            name="ac_voltage_drop_copper",
            passed=False,
            severity="blocking",
            message="Voltage-drop inputs must be finite.",
            measured=-1.0,
            expected=limit_percent if math.isfinite(limit_percent) else BRANCH_VD_LIMIT_PERCENT,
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
    if not all(math.isfinite(x) for x in (bus_rating_a, main_ocpd_a, inverter_continuous_ac_a)):
        return CheckResult(
            name="busbar_120_percent",
            passed=False,
            severity="blocking",
            message="Bus rating, main OCPD, and inverter continuous current must be finite.",
            measured=-1.0,
            expected=1.0,
        )
    if bus_rating_a <= 0 or main_ocpd_a <= 0:
        raise ValueError("bus rating and main OCPD must be positive")
    if inverter_continuous_ac_a <= 0:
        return CheckResult(
            name="busbar_120_percent",
            passed=False,
            severity="blocking",
            message="Inverter continuous AC current must be positive for a PV interconnection check.",
            measured=inverter_continuous_ac_a,
            expected=1.0,
        )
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
    if not math.isfinite(measured_v) or not math.isfinite(nominal_v):
        return CheckResult(
            name="service_voltage_range_a",
            passed=False,
            severity="blocking",
            message="Measured and nominal service voltages must be finite.",
            measured=-1.0,
            expected=240.0,
        )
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
    return path.read_text(encoding="utf-8", errors="replace")


class _NonFiniteJsonError(ValueError):
    pass


def _reject_nonfinite_json_constant(token: str) -> None:
    raise _NonFiniteJsonError("non-finite JSON constant %r is not allowed" % (token,))


def _inspect_json_tree(
    obj: Any,
    label: str,
    fields: dict[str, float],
    nonfinite_keys: set[str],
    string_fields: dict[str, str],
    issues: list[str],
    collect_fields: bool,
) -> None:
    if isinstance(obj, dict):
        for raw_key, val in obj.items():
            key = str(raw_key).strip().lower()
            if isinstance(val, bool):
                continue
            if isinstance(val, (int, float)):
                fval = float(val)
                if not math.isfinite(fval):
                    nonfinite_keys.add(key)
                    issues.append("%s: %s is non-finite" % (label, key))
                elif collect_fields:
                    fields[key] = fval
            elif isinstance(val, str):
                if val.strip().lower() in _NONFINITE_TOKENS:
                    nonfinite_keys.add(key)
                    issues.append("%s: %s has non-finite token %r" % (label, key, val))
                elif collect_fields:
                    string_fields[key] = val.strip()
            elif isinstance(val, (dict, list)):
                _inspect_json_tree(
                    val,
                    "%s.%s" % (label, key),
                    fields,
                    nonfinite_keys,
                    string_fields,
                    issues,
                    collect_fields,
                )
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, float) and not math.isfinite(item):
                issues.append("%s[%d] is non-finite" % (label, idx))
            elif isinstance(item, str) and item.strip().lower() in _NONFINITE_TOKENS:
                issues.append("%s[%d] has non-finite token %r" % (label, idx, item))
            elif isinstance(item, (dict, list)):
                _inspect_json_tree(
                    item,
                    "%s[%d]" % (label, idx),
                    fields,
                    nonfinite_keys,
                    string_fields,
                    issues,
                    collect_fields,
                )


def _finite_field(fields: dict[str, float], nonfinite: set[str], key: str) -> float | None:
    if key in nonfinite:
        return None
    val = fields.get(key)
    if val is None or not math.isfinite(val):
        return None
    return val


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict[str, Any]:
    """Verify the PTO package layout, memo substance, code-basis claims, and ZIP integrity.

    Deliverable tokens in TASK_SPEC are absolute-looking harness paths. They are
    resolved relative to root_dir. A passing package has:
    - filesystem/ as a non-empty directory
    - app/output/ containing a non-empty readable memo that states permission to operate,
      IEEE 1547, a single-line (or one-line), and at least one voltage in volts
    - app/tools/.apps_data/ as a directory
    - no unreadable, non-finite JSON, or empty/corrupt ZIP archives under root_dir
    - when quantitative PTO fields are labeled, all NEC 690/705 and ANSI Range A checks pass
    - a non-empty, non-negated final_message that states permission or PTO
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

    def add_result(res: CheckResult) -> None:
        checks.append(res.to_dict())
        if not res.passed:
            blocking.append(res.message)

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
    apps_data = root / "app" / "tools" / ".apps_data"
    memo_text = ""
    memo_bytes = 0
    unreadable_memos: list[str] = []
    binary_memos: list[str] = []
    labeled: dict[str, float] = {}
    nonfinite_keys: set[str] = set()
    string_fields: dict[str, str] = {}
    json_issues: list[str] = []

    if output.is_dir():
        for item in sorted(output.rglob("*")):
            if not item.is_file():
                continue
            suffix = item.suffix.lower()
            if suffix in {".md", ".txt", ".memo", ".rst"}:
                try:
                    chunk = _read_text(item)
                except OSError:
                    unreadable_memos.append(item.name)
                    continue
                if "\x00" in chunk:
                    binary_memos.append(item.name)
                    continue
                memo_text += "\n" + chunk
                memo_bytes += item.stat().st_size
            elif suffix == ".json":
                try:
                    raw_json = _read_text(item)
                    payload = json.loads(raw_json, parse_constant=_reject_nonfinite_json_constant)
                    _inspect_json_tree(
                        payload,
                        item.name,
                        labeled,
                        nonfinite_keys,
                        string_fields,
                        json_issues,
                        collect_fields=True,
                    )
                except (OSError, json.JSONDecodeError, _NonFiniteJsonError) as exc:
                    json_issues.append("%s: %s" % (item.name, exc))

    if apps_data.is_dir():
        for item in sorted(apps_data.rglob("*.json")):
            if not item.is_file():
                continue
            try:
                raw_json = _read_text(item)
                payload = json.loads(raw_json, parse_constant=_reject_nonfinite_json_constant)
                _inspect_json_tree(
                    payload,
                    item.name,
                    labeled,
                    nonfinite_keys,
                    string_fields,
                    json_issues,
                    collect_fields=False,
                )
            except (OSError, json.JSONDecodeError, _NonFiniteJsonError) as exc:
                json_issues.append("%s: %s" % (item.name, exc))

    if unreadable_memos:
        add(
            "memo_readable",
            False,
            "Memo file(s) unreadable: %s." % (", ".join(unreadable_memos),),
            0.0,
            1.0,
        )
    if binary_memos:
        add(
            "memo_readable",
            False,
            "Memo file(s) contain binary null bytes: %s." % (", ".join(binary_memos),),
            0.0,
            1.0,
        )
    if json_issues:
        add(
            "output_json_finite",
            False,
            "; ".join(json_issues[:5]),
            0.0,
            1.0,
        )

    for match in _KEY_VALUE_RE.finditer(memo_text):
        key = match.group("k").lower()
        try:
            val = float(match.group("v"))
        except ValueError:
            continue
        if not math.isfinite(val):
            nonfinite_keys.add(key)
        elif key not in nonfinite_keys:
            labeled[key] = val

    if _TEXT_NONFINITE_RE.search(memo_text) or nonfinite_keys:
        add(
            "memo_finite_values",
            False,
            "Memo contains non-finite (inf/nan) numeric values.",
            0.0,
            1.0,
        )

    lowered = memo_text.lower()
    has_permission = (
        re.search(r"\bpermission to operate\b", lowered) is not None
        and _MEMO_NEGATION_RE.search(lowered) is None
    )
    has_1547 = "ieee 1547" in lowered
    has_oneline = ("single-line" in lowered) or ("one-line" in lowered) or ("oneline" in lowered)
    has_voltage = (
        _VOLTAGE_TOKEN.search(memo_text) is not None
        or any(
            k in labeled
            for k in ("measured_v", "service_voltage_v", "utilization_voltage_v", "voltage_v")
        )
    )
    has_placeholder = _PLACEHOLDER_RE.search(lowered) is not None
    memo_ok = (
        memo_bytes > 0
        and has_permission
        and has_1547
        and has_oneline
        and has_voltage
        and not has_placeholder
    )
    add(
        "pto_memo_substance",
        memo_ok,
        (
            "Memo bytes=%d, permission=%s, IEEE 1547=%s, single-line=%s, voltage token=%s, placeholder=%s."
            % (memo_bytes, has_permission, has_1547, has_oneline, has_voltage, has_placeholder)
        ),
        float(memo_bytes),
        1.0,
    )

    unit_match = _LENGTH_UNIT_RE.search(memo_text)
    length_unit = string_fields.get("length_unit") or (unit_match.group(1) if unit_match else "ft")

    voc_keys = ("v_oc_stc_v", "n_series", "beta_voc_per_c", "t_min_c", "inverter_max_dc_v")
    if any(k in labeled or k in nonfinite_keys for k in voc_keys):
        vals = [_finite_field(labeled, nonfinite_keys, k) for k in voc_keys]
        t_stc = _finite_field(labeled, nonfinite_keys, "t_stc_c") if ("t_stc_c" in labeled or "t_stc_c" in nonfinite_keys) else 25.0
        if any(v is None for v in vals) or t_stc is None:
            add("string_voc_cold", False, "Memo is missing finite %s." % (", ".join(voc_keys),), 0.0, 1.0)
        else:
            n_ser_f = vals[1]
            if n_ser_f is None or n_ser_f < 1.0 or abs(n_ser_f - round(n_ser_f)) > 1e-9:
                add("string_voc_cold", False, "n_series must be an integer >= 1.", 0.0, 1.0)
            else:
                try:
                    add_result(check_string_voc_cold(vals[0], int(round(n_ser_f)), vals[2], vals[3], vals[4], t_stc_c=t_stc))  # type: ignore[arg-type]
                except ValueError as exc:
                    add("string_voc_cold", False, str(exc), -1.0, 1.0)

    amp_keys = ("i_sc_a", "n_parallel", "base_ampacity_a", "temp_correction", "conduit_adjustment")
    if any(k in labeled or k in nonfinite_keys for k in amp_keys):
        vals = [_finite_field(labeled, nonfinite_keys, k) for k in amp_keys]
        if any(v is None for v in vals):
            add("pv_source_circuit_ampacity", False, "Memo is missing finite %s." % (", ".join(amp_keys),), 0.0, 1.0)
        else:
            n_par_f = vals[1]
            if n_par_f is None or n_par_f < 1.0 or abs(n_par_f - round(n_par_f)) > 1e-9:
                add("pv_source_circuit_ampacity", False, "n_parallel must be an integer >= 1.", 0.0, 1.0)
            else:
                try:
                    add_result(check_pv_source_circuit_ampacity(vals[0], int(round(n_par_f)), vals[2], vals[3], vals[4]))  # type: ignore[arg-type]
                except ValueError as exc:
                    add("pv_source_circuit_ampacity", False, str(exc), -1.0, 1.0)

    bus_keys = ("bus_rating_a", "main_ocpd_a", "inverter_continuous_ac_a")
    if any(k in labeled or k in nonfinite_keys for k in bus_keys):
        vals = [_finite_field(labeled, nonfinite_keys, k) for k in bus_keys]
        if any(v is None for v in vals):
            add("busbar_120_percent", False, "Memo is missing finite %s." % (", ".join(bus_keys),), 0.0, 1.0)
        else:
            try:
                add_result(check_busbar_120_percent(*vals))  # type: ignore[arg-type]
            except ValueError as exc:
                add("busbar_120_percent", False, str(exc), -1.0, 1.0)

    vd_keys = ("current_a", "length_ft", "circular_mils", "voltage_v")
    if any(k in labeled or k in nonfinite_keys for k in vd_keys) or unit_match is not None or "length_unit" in string_fields:
        vals = [_finite_field(labeled, nonfinite_keys, k) for k in vd_keys]
        limit_pct = _finite_field(labeled, nonfinite_keys, "limit_percent") if ("limit_percent" in labeled or "limit_percent" in nonfinite_keys) else BRANCH_VD_LIMIT_PERCENT
        if any(v is None for v in vals) or limit_pct is None:
            add("ac_voltage_drop_copper", False, "Memo is missing finite %s." % (", ".join(vd_keys),), 0.0, 1.0)
        else:
            try:
                add_result(check_ac_voltage_drop_copper(*vals, limit_percent=limit_pct, length_unit=length_unit))  # type: ignore[arg-type]
            except ValueError as exc:
                add("ac_voltage_drop_copper", False, str(exc), -1.0, 1.0)

    if ("one-way" in lowered or "one way" in lowered) and not any(
        rt in lowered for rt in ("round trip", "round-trip", "factor 2", "factor of 2", "2 * k", "2*k")
    ):
        add(
            "voltage_drop_round_trip",
            False,
            "Chapter 9 copper drop must use the round trip (factor 2), not a one-way multiplier.",
            1.0,
            2.0,
        )

    measured_v_key = next((k for k in ("measured_v", "service_voltage_v", "utilization_voltage_v") if k in labeled or k in nonfinite_keys), None)
    if measured_v_key is not None:
        mv = _finite_field(labeled, nonfinite_keys, measured_v_key)
        if mv is None:
            add("service_voltage_range_a", False, "Measured service voltage must be finite.", -1.0, 240.0)
        else:
            try:
                add_result(check_service_voltage_range_a(mv))
            except ValueError as exc:
                add("service_voltage_range_a", False, str(exc), -1.0, 240.0)
    else:
        prose_v = _SERVICE_VOLTAGE_PROSE_RE.search(memo_text)
        if prose_v is not None:
            try:
                mv = float(prose_v.group(1))
                add_result(check_service_voltage_range_a(mv))
            except ValueError as exc:
                add("service_voltage_range_a", False, str(exc), -1.0, 240.0)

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
        except (zipfile.BadZipFile, OSError, zlib.error, RuntimeError):
            zip_failures += 1
    add(
        "zip_integrity",
        zip_failures == 0,
        "Found %d ZIP archive(s) and %d corrupt or empty archive(s)." % (zip_count, zip_failures),
        float(zip_failures),
        0.0,
    )

    message = (final_message or "").strip()
    message_l = message.lower()
    message_ok = (
        len(message) >= 12
        and re.search(r"\b(?:permission(?:\s+to\s+operate)?|pto)\b", message_l) is not None
        and _MSG_NEGATION_RE.search(message_l) is None
        and _PLACEHOLDER_RE.search(message_l) is None
        and _TEXT_NONFINITE_RE.search(message) is None
    )
    add(
        "final_message",
        message_ok,
        "Final message length %d; an explicit, non-negated permission-to-operate statement is required." % (len(message),),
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
