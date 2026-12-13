# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic checks for a low-voltage wire schedule.

US customary units throughout:
- current in amperes (A)
- one-way length in feet (ft)
- area in circular mils (cmil)
- voltage in volts (V)
- K in ohm-circular-mil per foot (ohm-cmil/ft)
- temperature in degrees Celsius
- soil thermal resistivity in kelvin-centimeter per watt (K·cm/W)

Voltage drop (unity power factor, Chapter 9 / IEEE 141 form):
    single-phase: VD = 2 * K * I * L / cmil
    three-phase:  VD = sqrt(3) * K * I * L / cmil
Percent drop uses the same voltage base the designer claimed.

Ampacity:
    I_adj = I_table * sqrt((Tc - Ta) / (Tc - 30)) * F_ccc * F_duct
F_ccc is NEC 2023 Table 310.15(C)(1).
F_duct = max(0.50, 1 - 0.05*(n_loaded_ducts-1)) * sqrt(90 / rho)
with rho referenced to the Annex B typical earth value of 90 K·cm/W.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

MM2_TO_CMIL = (1.0 / 25.4) ** 2 * (4.0e6 / math.pi)  # 1973.525... cmil per mm^2
K_COPPER_75C = 12.9
K_ALUMINUM_75C = 21.2
RHO_REF_K_CM_PER_W = 90.0

TASK_SPEC: dict[str, Any] = {
    "id": "lv-cable-sizing",
    "title": "Low-voltage wire schedule with voltage drop and duct-bank ampacity",
    "domain": "Electrical engineering",
    "grading": "checks-judge",
    "deliverables": [
        "/filesystem/electrical__lv_cable_sizing__blind/output/submission.zip",
        "/filesystem/filesystem/electrical__lv_cable_sizing__blind/output/submission.zip",
    ],
    "governing_standards": [
        "NFPA 70 (NEC) 2023 Article 210.19(A) Informational Note — branch-circuit voltage drop, 3% recommended",
        "NFPA 70 (NEC) 2023 Article 215.2(A)(1) Informational Note No. 2 — feeder voltage drop, 3% feeder / 5% total recommended",
        "NFPA 70 (NEC) 2023 Table 310.16 — allowable ampacities, 30 °C ambient, not more than three current-carrying conductors",
        "NFPA 70 (NEC) 2023 Table 310.15(B)(1) — ambient temperature correction, factor sqrt((Tc−Ta)/(Tc−30 °C))",
        "NFPA 70 (NEC) 2023 Table 310.15(C)(1) — adjustment factors for more than three current-carrying conductors",
        "NFPA 70 (NEC) 2023 Annex B and the Neher–McGrath method — underground duct-bank ampacity",
        "IEEE Std 141 (Red Book) — conductor voltage-drop practice, K in ohm-circular-mil per foot",
        "IEEE Std 835 / ICEA P-54-440 — power-cable ampacity in underground ducts",
        "NFPA 70 (NEC) 2023 Chapter 9 Table 8 — conductor dc resistance basis for K (Cu 12.9, Al 21.2 at 75 °C)",
        "UL 83 and UL 44 — thermoplastic and thermoset insulation temperature ratings",
    ],
    "fatal_traps": [
        "Applying the single-phase multiplier 2 instead of sqrt(3), or the reverse, on the K*I*L/cmil voltage-drop equation",
        "Stating percent voltage drop on the line-to-neutral base when the limit is defined on line-to-line voltage, or the reverse",
        "Using copper K=12.9 ohm-cmil/ft for aluminum, or the 20 °C copper K≈10.4 at a 75 °C conductor",
        "Entering one-way length in meters into a feet-based formula (scale 0.3048) or feeding round-trip length into a formula that already counts both directions",
        "Omitting NEC Table 310.15(C)(1) when more than three current-carrying conductors share the raceway or duct",
        "Using the 30 °C table ampacity with no ambient correction, or the 90 °C column when equipment terminals are rated 75 °C",
        "Using Table 310.16 raceway ampacity for a multi-duct concrete bank without mutual-heating and soil-resistivity adjustment about the 90 K·cm/W basis",
        "Treating mm² as circular mils (1 mm² = 1973.525 cmil) or shipping an empty/corrupt submission.zip whose schedule lacks numeric circuit fields",
    ],
}

# NEC 2023 Table 310.15(C)(1), inclusive ranges of current-carrying conductors.
CCC_ADJUSTMENT: tuple[tuple[int, int, float], ...] = (
    (1, 3, 1.00),
    (4, 6, 0.80),
    (7, 9, 0.70),
    (10, 20, 0.50),
    (21, 30, 0.45),
    (31, 40, 0.40),
    (41, 10**9, 0.35),
)

REQUIRED_SCHEDULE_FIELDS = (
    "circuit_id",
    "current_a",
    "length_ft",
    "circular_mils",
    "voltage_v",
    "ampacity_a",
    "phases",
)


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: float | str | None
    expected: float | str | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _all_finite(values: tuple[Any, ...]) -> bool:
    return all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        for value in values
    )


def _finite_field(row: dict[str, str], key: str) -> float:
    raw = row[key]
    if isinstance(raw, bool):
        raise ValueError(f"{key} must be numeric, not bool")
    number = float(raw)
    if not math.isfinite(number):
        raise ValueError(f"{key} is not finite")
    return number


class _NonFiniteJsonError(ValueError):
    pass


def _reject_nonfinite_json_constant(token: str) -> None:
    raise _NonFiniteJsonError(f"non-finite JSON constant {token!r} is not allowed")


def ccc_adjustment_factor(n_ccc: int) -> float:
    """NEC Table 310.15(C)(1) adjustment. n_ccc includes all current-carrying conductors."""
    if isinstance(n_ccc, bool) or not isinstance(n_ccc, int):
        raise ValueError("n_ccc must be an integer >= 1")
    if n_ccc < 1:
        raise ValueError("n_ccc must be >= 1")
    for lo, hi, factor in CCC_ADJUSTMENT:
        if lo <= n_ccc <= hi:
            return factor
    raise ValueError("n_ccc out of range")


def ambient_temp_correction(tc_c: float, ta_c: float, t_ref_c: float = 30.0) -> float:
    """NEC temperature correction sqrt((Tc - Ta) / (Tc - Tref)).

    Tc is the temperature limit used for the table column (terminations often force 75 °C).
    Ta is ambient. Tref is the table basis, 30 °C for Table 310.16.
    """
    if not _all_finite((tc_c, ta_c, t_ref_c)):
        raise ValueError("temperatures must be finite")
    if tc_c <= t_ref_c:
        raise ValueError("conductor temperature rating must exceed the table reference ambient")
    if ta_c >= tc_c:
        raise ValueError("ambient must be below the conductor temperature rating")
    return math.sqrt((tc_c - ta_c) / (tc_c - t_ref_c))


def duct_bank_mutual_factor(
    n_loaded_ducts: int,
    rho_k_cm_per_w: float = RHO_REF_K_CM_PER_W,
    rho_ref: float = RHO_REF_K_CM_PER_W,
) -> float:
    """Mutual heating and soil-resistivity factor for a loaded duct bank.

    Five percent mutual heating per loaded duct beyond the first, not below 0.50.
    Ampacity scales with sqrt(rho_ref / rho) because temperature rise is proportional
    to thermal resistivity and current to the inverse square root of thermal resistance.
    """
    if isinstance(n_loaded_ducts, bool) or not isinstance(n_loaded_ducts, int) or n_loaded_ducts < 1:
        raise ValueError("n_loaded_ducts must be >= 1")
    if not _all_finite((rho_k_cm_per_w, rho_ref)) or rho_k_cm_per_w <= 0.0 or rho_ref <= 0.0:
        raise ValueError("thermal resistivity must be finite and positive")
    mutual = max(0.50, 1.0 - 0.05 * (n_loaded_ducts - 1))
    soil = math.sqrt(rho_ref / rho_k_cm_per_w)
    return mutual * soil


def voltage_drop_volts(
    phases: int,
    current_a: float,
    one_way_length_ft: float,
    circular_mils: float,
    k_ohm_cmil_per_ft: float,
) -> float:
    """Unity-PF voltage drop in volts. L is one-way feet. K is ohm-cmil/ft."""
    if isinstance(phases, bool) or phases not in (1, 3):
        raise ValueError("phases must be 1 or 3")
    if not _all_finite((current_a, one_way_length_ft, circular_mils, k_ohm_cmil_per_ft)):
        raise ValueError("voltage-drop inputs must be finite")
    if current_a < 0.0 or one_way_length_ft < 0.0:
        raise ValueError("current and length must be non-negative")
    if circular_mils <= 0.0 or k_ohm_cmil_per_ft <= 0.0:
        raise ValueError("circular mils and K must be positive")
    multiplier = 2.0 if phases == 1 else math.sqrt(3.0)
    return multiplier * k_ohm_cmil_per_ft * current_a * one_way_length_ft / circular_mils


def voltage_drop_percent(vd_volts: float, base_voltage_v: float) -> float:
    if not _all_finite((vd_volts, base_voltage_v)):
        raise ValueError("voltage-drop percent inputs must be finite")
    if base_voltage_v <= 0.0:
        raise ValueError("base voltage must be positive")
    return 100.0 * vd_volts / base_voltage_v


def check_voltage_drop(
    phases: int,
    current_a: float,
    one_way_length_ft: float,
    circular_mils: float,
    base_voltage_v: float,
    limit_percent: float = 3.0,
    k_ohm_cmil_per_ft: float = K_COPPER_75C,
    conductor: str = "Cu",
) -> CheckResult:
    if (
        isinstance(phases, bool)
        or phases not in (1, 3)
        or not _all_finite(
            (current_a, one_way_length_ft, circular_mils, base_voltage_v, limit_percent, k_ohm_cmil_per_ft)
        )
        or current_a < 0.0
        or one_way_length_ft < 0.0
        or circular_mils <= 0.0
        or base_voltage_v <= 0.0
        or limit_percent <= 0.0
        or k_ohm_cmil_per_ft <= 0.0
    ):
        return CheckResult(
            name="voltage_drop",
            passed=False,
            severity="blocking",
            message="voltage-drop inputs must be finite, valid, and positive where required",
            measured=None,
            expected=limit_percent if _all_finite((limit_percent,)) else None,
        )
    vd = voltage_drop_volts(
        phases, current_a, one_way_length_ft, circular_mils, k_ohm_cmil_per_ft
    )
    pct = voltage_drop_percent(vd, base_voltage_v)
    if not math.isfinite(pct):
        return CheckResult(
            name="voltage_drop",
            passed=False,
            severity="blocking",
            message="computed voltage drop is not finite",
            measured=None,
            expected=limit_percent,
        )
    passed = pct <= limit_percent + 1e-9
    return CheckResult(
        name="voltage_drop",
        passed=passed,
        severity="info" if passed else "blocking",
        message=(
            f"{phases}-phase {conductor} drop {vd:.4f} V is {pct:.4f}% "
            f"on a {base_voltage_v:.1f} V base (limit {limit_percent:.2f}%). "
            f"K={k_ohm_cmil_per_ft} ohm-cmil/ft, L={one_way_length_ft} ft one-way, "
            f"cmil={circular_mils}."
        ),
        measured=pct,
        expected=limit_percent,
    )


def adjusted_ampacity_a(
    table_ampacity_a: float,
    tc_c: float,
    ta_c: float,
    n_ccc: int,
    n_loaded_ducts: int = 1,
    rho_k_cm_per_w: float = RHO_REF_K_CM_PER_W,
) -> float:
    """Table ampacity after ambient, bundling, and duct-bank factors. Units: amperes."""
    if not _all_finite((table_ampacity_a, tc_c, ta_c, rho_k_cm_per_w)) or table_ampacity_a <= 0.0:
        raise ValueError("table ampacity and thermal inputs must be finite and positive")
    return (
        table_ampacity_a
        * ambient_temp_correction(tc_c, ta_c)
        * ccc_adjustment_factor(n_ccc)
        * duct_bank_mutual_factor(n_loaded_ducts, rho_k_cm_per_w)
    )


def check_duct_bank_ampacity(
    load_a: float,
    table_ampacity_a: float,
    tc_c: float,
    ta_c: float,
    n_ccc: int,
    n_loaded_ducts: int = 1,
    rho_k_cm_per_w: float = RHO_REF_K_CM_PER_W,
) -> CheckResult:
    if (
        isinstance(n_ccc, bool)
        or isinstance(n_loaded_ducts, bool)
        or not isinstance(n_ccc, int)
        or not isinstance(n_loaded_ducts, int)
        or n_ccc < 1
        or n_loaded_ducts < 1
        or not _all_finite((load_a, table_ampacity_a, tc_c, ta_c, rho_k_cm_per_w))
        or load_a < 0.0
        or table_ampacity_a <= 0.0
        or rho_k_cm_per_w <= 0.0
        or tc_c <= 30.0
        or ta_c >= tc_c
    ):
        return CheckResult(
            name="duct_bank_ampacity",
            passed=False,
            severity="blocking",
            message="ampacity inputs must be finite and within valid thermal limits",
            measured=None,
            expected=None,
        )
    allow = adjusted_ampacity_a(
        table_ampacity_a, tc_c, ta_c, n_ccc, n_loaded_ducts, rho_k_cm_per_w
    )
    if not math.isfinite(allow):
        return CheckResult(
            name="duct_bank_ampacity",
            passed=False,
            severity="blocking",
            message="adjusted ampacity is not finite",
            measured=None,
            expected=None,
        )
    passed = load_a <= allow + 1e-9
    return CheckResult(
        name="duct_bank_ampacity",
        passed=passed,
        severity="info" if passed else "blocking",
        message=(
            f"Load {load_a:.3f} A compared with adjusted ampacity {allow:.3f} A "
            f"(table {table_ampacity_a:.1f} A, Tc={tc_c} C, Ta={ta_c} C, "
            f"CCC={n_ccc}, loaded ducts={n_loaded_ducts}, rho={rho_k_cm_per_w} K·cm/W)."
        ),
        measured=load_a,
        expected=allow,
    )


def required_circular_mils(
    phases: int,
    current_a: float,
    one_way_length_ft: float,
    vd_limit_volts: float,
    k_ohm_cmil_per_ft: float = K_COPPER_75C,
) -> float:
    """Minimum cmil so the unity-PF drop does not exceed vd_limit_volts."""
    if isinstance(phases, bool) or phases not in (1, 3):
        raise ValueError("phases must be 1 or 3")
    if not _all_finite((current_a, one_way_length_ft, vd_limit_volts, k_ohm_cmil_per_ft)):
        raise ValueError("inputs must be finite")
    if vd_limit_volts <= 0.0:
        raise ValueError("voltage-drop limit must be positive")
    if current_a < 0.0 or one_way_length_ft < 0.0 or k_ohm_cmil_per_ft <= 0.0:
        raise ValueError("current, length, and K must be valid")
    multiplier = 2.0 if phases == 1 else math.sqrt(3.0)
    return multiplier * k_ohm_cmil_per_ft * current_a * one_way_length_ft / vd_limit_volts


def check_conductor_area(
    selected_cmil: float,
    phases: int,
    current_a: float,
    one_way_length_ft: float,
    vd_limit_volts: float,
    k_ohm_cmil_per_ft: float = K_COPPER_75C,
) -> CheckResult:
    if (
        isinstance(phases, bool)
        or phases not in (1, 3)
        or not _all_finite((selected_cmil, current_a, one_way_length_ft, vd_limit_volts, k_ohm_cmil_per_ft))
        or selected_cmil <= 0.0
        or current_a < 0.0
        or one_way_length_ft < 0.0
        or vd_limit_volts <= 0.0
        or k_ohm_cmil_per_ft <= 0.0
    ):
        return CheckResult(
            name="conductor_area",
            passed=False,
            severity="blocking",
            message="conductor area inputs must be finite and valid",
            measured=None,
            expected=None,
        )
    need = required_circular_mils(
        phases, current_a, one_way_length_ft, vd_limit_volts, k_ohm_cmil_per_ft
    )
    passed = selected_cmil + 1e-6 >= need
    return CheckResult(
        name="conductor_area",
        passed=passed,
        severity="info" if passed else "blocking",
        message=(
            f"Selected {selected_cmil:.1f} cmil compared with {need:.1f} cmil "
            f"required to hold drop to {vd_limit_volts:.4f} V."
        ),
        measured=selected_cmil,
        expected=need,
    )


def check_length_unit_trap(
    length_unit: str,
    vd_reported_v: float,
    vd_model_ft_v: float,
) -> CheckResult:
    """Detect meters labeled as feet, and round-trip length double counting.

    vd_model_ft_v is the drop from voltage_drop_volts with the stated number
    interpreted as feet. A reported drop smaller by exactly 0.3048 means the
    number was meters. A reported drop twice the model means round-trip length
    was inserted into a formula that already uses one-way length.
    """
    if not _all_finite((vd_model_ft_v,)) or vd_model_ft_v <= 0.0:
        raise ValueError("model voltage drop must be finite and positive")
    if not _all_finite((vd_reported_v,)) or vd_reported_v < 0.0:
        return CheckResult(
            name="length_unit_trap",
            passed=False,
            severity="blocking",
            message="reported voltage drop must be finite and non-negative",
            measured=None,
            expected=1.0,
        )
    ratio = vd_reported_v / vd_model_ft_v
    unit = length_unit.strip().lower()
    trap: str | None = None
    if unit in {"ft", "feet", "foot"} and abs(ratio - 0.3048) < 0.02:
        trap = "length_meters_labeled_as_feet"
    elif abs(ratio - 2.0) < 0.02:
        trap = "round_trip_length_double_counted"
    elif unit in {"m", "meter", "meters", "metre", "metres"}:
        trap = "length_not_converted_to_feet"
    passed = trap is None
    return CheckResult(
        name="length_unit_trap",
        passed=passed,
        severity="info" if passed else "blocking",
        message="one-way foot model is consistent" if passed else f"trap detected: {trap}",
        measured=ratio,
        expected=1.0,
    )


def check_area_unit_trap(area_value: float, area_unit: str) -> CheckResult:
    """Reject square millimetres, and cmil values too small to be a power conductor."""
    if not _all_finite((area_value,)) or area_value <= 0.0:
        return CheckResult(
            name="area_unit_trap",
            passed=False,
            severity="blocking",
            message="conductor area must be a finite positive number",
            measured=None,
            expected=4110.0,
        )
    unit = area_unit.strip().lower().replace(" ", "")
    if unit in {"mm2", "mm^2", "sqmm"}:
        return CheckResult(
            name="area_unit_trap",
            passed=False,
            severity="blocking",
            message=(
                f"{area_value} mm^2 must be multiplied by {MM2_TO_CMIL:.6f} "
                "before it enters a circular-mil formula."
            ),
            measured=area_value,
            expected=area_value * MM2_TO_CMIL,
        )
    if unit in {"cmil", "circular_mils", "circularmil", "circularmils"} and area_value < 4110.0:
        return CheckResult(
            name="area_unit_trap",
            passed=False,
            severity="blocking",
            message="value is below 14 AWG (4110 cmil); mm^2 was likely left unconverted",
            measured=area_value,
            expected=4110.0,
        )
    return CheckResult(
        name="area_unit_trap",
        passed=True,
        severity="info",
        message="area accepted as circular mils",
        measured=area_value,
        expected=area_value,
    )


def _candidate_paths(root: Path) -> list[Path]:
    paths: list[Path] = []
    root_resolved = root.resolve()
    for raw in TASK_SPEC["deliverables"]:
        delivered = Path(raw)
        paths.append(root / delivered.name)
        if delivered.is_absolute():
            paths.append(root.joinpath(*delivered.parts[1:]))
        if "output" in delivered.parts:
            idx = list(delivered.parts).index("output")
            paths.append(root.joinpath(*delivered.parts[idx:]))
        paths.append(root / "electrical__lv_cable_sizing__blind" / "output" / delivered.name)
    unique: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        try:
            resolved = path.resolve()
            resolved.relative_to(root_resolved)
        except (OSError, ValueError):
            continue
        key = str(resolved)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def _extract_schedule_rows(zf: zipfile.ZipFile) -> tuple[list[dict[str, str]], list[str]]:
    rows: list[dict[str, str]] = []
    errors: list[str] = []
    schedule_keys = {"circuit_id", "current_a", "circular_mils", "voltage_v", "ampacity_a", "phases", "length_ft"}
    for name in zf.namelist():
        if name.endswith("/"):
            continue
        lower = name.lower()
        schedule_name = any(token in lower for token in ("schedule", "circuit", "wire", "cable", "feeder"))
        try:
            payload = zf.read(name)
        except (OSError, zipfile.BadZipFile) as exc:
            if schedule_name or lower.endswith(".csv"):
                errors.append(f"{name}: {exc}")
            continue
        if not payload:
            continue
        try:
            if lower.endswith(".json"):
                obj = json.loads(payload.decode("utf-8"), parse_constant=_reject_nonfinite_json_constant)
                if isinstance(obj, dict) and "circuits" in obj:
                    obj = obj["circuits"]
                elif isinstance(obj, dict) and any(k in obj for k in schedule_keys):
                    obj = [obj]
                if isinstance(obj, list):
                    for item in obj:
                        if isinstance(item, dict):
                            rows.append({str(k): ("" if v is None else str(v)) for k, v in item.items()})
            elif lower.endswith(".csv"):
                reader = csv.DictReader(io.StringIO(payload.decode("utf-8")))
                for item in reader:
                    if None in item:
                        errors.append(f"{name}: malformed CSV row with extra unheadered columns")
                        continue
                    rows.append({str(k): ("" if v is None else str(v)) for k, v in item.items() if k is not None})
        except _NonFiniteJsonError as exc:
            errors.append(f"{name}: {exc}")
        except (UnicodeDecodeError, json.JSONDecodeError, csv.Error) as exc:
            if schedule_name or lower.endswith(".csv"):
                errors.append(f"{name}: {exc}")
    return rows, errors


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict[str, Any]:
    """Confirm a submission.zip exists and that every circuit is numerically credible.

    The archive may sit on a relative TASK_SPEC deliverable path or under root_dir as
    submission.zip. Voltage drop inside the package is judged at the 5% combined
    feeder-plus-branch recommendation. Ampacity uses the schedule ampacity_a as the
    Table 310.16 value at 75 °C, defaulting to 30 °C ambient, three CCC, and a
    single duct at 90 K·cm/W unless those columns are provided.
    """
    del final_message  # narrative is optional for this checks-judge task
    root = Path(root_dir)
    checks: list[dict[str, Any]] = []
    blocking: list[str] = []

    existing = [path for path in _candidate_paths(root) if path.is_file()]
    if len(existing) >= 2:
        try:
            digests = {hashlib.sha256(path.read_bytes()).hexdigest() for path in existing}
        except OSError as exc:
            blocking.append(f"dual-path submission.zip unreadable: {exc}")
            checks.append(CheckResult("dual_path_parity", False, "blocking", blocking[-1], None, 1).as_dict())
            return {"passed": False, "score_estimate": 0.0, "checks": checks, "blocking_errors": blocking}
        if len(digests) != 1:
            blocking.append("dual-path submission.zip copies differ")
            checks.append(CheckResult("dual_path_parity", False, "blocking", blocking[-1], len(digests), 1).as_dict())
            return {"passed": False, "score_estimate": 0.0, "checks": checks, "blocking_errors": blocking}
    zip_path = existing[0] if existing else None
    if zip_path is None:
        blocking.append("submission.zip not found")
        checks.append(
            CheckResult(
                "deliverable_exists", False, "blocking", blocking[-1], None, "submission.zip"
            ).as_dict()
        )
        return {
            "passed": False,
            "score_estimate": 0.0,
            "checks": checks,
            "blocking_errors": blocking,
        }

    checks.append(
        CheckResult(
            "deliverable_exists", True, "info", f"found {zip_path}", str(zip_path), "submission.zip"
        ).as_dict()
    )

    if not zipfile.is_zipfile(zip_path):
        blocking.append("submission is not a zip archive")
        checks.append(
            CheckResult(
                "zip_integrity", False, "blocking", blocking[-1], None, "valid zip"
            ).as_dict()
        )
        return {
            "passed": False,
            "score_estimate": 0.1,
            "checks": checks,
            "blocking_errors": blocking,
        }

    rows: list[dict[str, str]] = []
    try:
        with zipfile.ZipFile(zip_path) as zf:
            members = [info for info in zf.infolist() if not info.is_dir()]
            if not members or all(info.file_size == 0 for info in members):
                blocking.append("zip is empty")
                checks.append(
                    CheckResult("zip_nonempty", False, "blocking", blocking[-1], 0, 1).as_dict()
                )
            else:
                checks.append(
                    CheckResult(
                        "zip_nonempty", True, "info", f"{len(members)} members", len(members), 1
                    ).as_dict()
                )
                rows, row_errors = _extract_schedule_rows(zf)
                for err in row_errors:
                    blocking.append(err)
                    checks.append(
                        CheckResult("schedule_parse", False, "blocking", err, None, "valid schedule").as_dict()
                    )
    except (zipfile.BadZipFile, UnicodeDecodeError, json.JSONDecodeError, csv.Error, OSError) as exc:
        blocking.append(f"unreadable zip: {exc}")
        checks.append(
            CheckResult("zip_integrity", False, "blocking", blocking[-1], None, "readable zip").as_dict()
        )
        return {
            "passed": False,
            "score_estimate": 0.1,
            "checks": checks,
            "blocking_errors": blocking,
        }

    if not rows:
        blocking.append("wire schedule missing or empty")
        checks.append(
            CheckResult("schedule_present", False, "blocking", blocking[-1], 0, 1).as_dict()
        )
    else:
        checks.append(
            CheckResult(
                "schedule_present", True, "info", f"{len(rows)} circuits", len(rows), 1
            ).as_dict()
        )
        for idx, row in enumerate(rows):
            cid = (row.get("circuit_id") or "").strip() or f"circuit_{idx + 1}"
            missing = [field for field in REQUIRED_SCHEDULE_FIELDS if row.get(field) in (None, "")]
            if missing:
                msg = f"{cid}: schedule missing fields: " + ",".join(missing)
                blocking.append(msg)
                checks.append(
                    CheckResult(
                        "schedule_fields",
                        False,
                        "blocking",
                        msg,
                        ",".join(missing),
                        ",".join(REQUIRED_SCHEDULE_FIELDS),
                    ).as_dict()
                )
                continue
            if idx == 0:
                checks.append(
                    CheckResult(
                        "schedule_fields",
                        True,
                        "info",
                        "required fields present",
                        len(REQUIRED_SCHEDULE_FIELDS),
                        len(REQUIRED_SCHEDULE_FIELDS),
                    ).as_dict()
                )
            try:
                current = _finite_field(row, "current_a")
                length = _finite_field(row, "length_ft")
                cmil = _finite_field(row, "circular_mils")
                volts = _finite_field(row, "voltage_v")
                amp = _finite_field(row, "ampacity_a")
                phases_f = _finite_field(row, "phases")
                if abs(phases_f - round(phases_f)) > 1e-9 or int(round(phases_f)) not in (1, 3):
                    raise ValueError(f"{cid}: phases must be exactly 1 or 3")
                phases = int(round(phases_f))
                if current <= 0.0 or length <= 0.0 or cmil <= 0.0 or volts <= 0.0 or amp <= 0.0:
                    raise ValueError(f"{cid}: current_a, length_ft, circular_mils, voltage_v, and ampacity_a must be positive")

                length_unit = (row.get("length_unit") or "ft").strip().lower()
                if length_unit not in {"ft", "feet", "foot"}:
                    msg = f"{cid}: length_unit {length_unit!r} is not one-way feet"
                    blocking.append(msg)
                    checks.append(CheckResult("length_unit", False, "blocking", msg, length_unit, "ft").as_dict())

                area_unit = row.get("area_unit") or "cmil"
                area_check = check_area_unit_trap(cmil, area_unit)
                checks.append(area_check.as_dict())
                if not area_check.passed:
                    blocking.append(f"{cid}: {area_check.message}")

                material = (row.get("conductor") or row.get("material") or "Cu").strip().lower()
                if material in {"cu", "copper"}:
                    k_const = K_COPPER_75C
                    conductor = "Cu"
                elif material in {"al", "aluminum", "aluminium"}:
                    k_const = K_ALUMINUM_75C
                    conductor = "Al"
                else:
                    msg = f"{cid}: unknown conductor material {material!r}"
                    blocking.append(msg)
                    checks.append(CheckResult("conductor_material", False, "blocking", msg, material, "Cu or Al").as_dict())
                    continue

                if row.get("n_ccc") not in (None, ""):
                    n_ccc_f = _finite_field(row, "n_ccc")
                    if abs(n_ccc_f - round(n_ccc_f)) > 1e-9 or int(round(n_ccc_f)) < 1:
                        raise ValueError(f"{cid}: n_ccc must be an integer >= 1")
                    n_ccc = int(round(n_ccc_f))
                else:
                    n_ccc = 3

                ta_key = "ambient_c" if row.get("ambient_c") not in (None, "") else "ta_c"
                ta = _finite_field(row, ta_key) if row.get(ta_key) not in (None, "") else 30.0

                if row.get("n_loaded_ducts") not in (None, ""):
                    n_ducts_f = _finite_field(row, "n_loaded_ducts")
                    if abs(n_ducts_f - round(n_ducts_f)) > 1e-9 or int(round(n_ducts_f)) < 1:
                        raise ValueError(f"{cid}: n_loaded_ducts must be an integer >= 1")
                    n_ducts = int(round(n_ducts_f))
                else:
                    n_ducts = 1

                rho_key = "rho_k_cm_per_w" if row.get("rho_k_cm_per_w") not in (None, "") else "rho"
                rho = _finite_field(row, rho_key) if row.get(rho_key) not in (None, "") else RHO_REF_K_CM_PER_W
                if rho <= 0.0:
                    raise ValueError(f"{cid}: rho_k_cm_per_w must be positive")

                if phases == 3 and any(abs(volts - base) / base <= 0.02 for base in (120.0, 277.0, 347.0)):
                    msg = f"{cid}: 3-phase percent drop uses an L-N voltage base ({volts} V)"
                    blocking.append(msg)
                    checks.append(CheckResult("voltage_base", False, "blocking", msg, volts, "L-L voltage").as_dict())

                vd_check = check_voltage_drop(phases, current, length, cmil, volts, 5.0, k_const, conductor)
                amp_check = check_duct_bank_ampacity(current, amp, 75.0, ta, n_ccc, n_ducts, rho)
                checks.append(vd_check.as_dict())
                checks.append(amp_check.as_dict())
                if not vd_check.passed:
                    blocking.append(f"{cid}: {vd_check.message}")
                if not amp_check.passed:
                    blocking.append(f"{cid}: {amp_check.message}")

                if "vd_pct" in row or "voltage_drop_pct" in row:
                    reported = row.get("vd_pct") if row.get("vd_pct") not in (None, "") else row.get("voltage_drop_pct")
                    if reported in (None, ""):
                        msg = f"{cid}: missing vd_pct"
                        blocking.append(msg)
                        checks.append(CheckResult("vd_pct", False, "blocking", msg, None, "code-basis percent").as_dict())
                    else:
                        reported_f = float(reported)
                        if not math.isfinite(reported_f):
                            msg = f"{cid}: vd_pct is non-finite"
                            blocking.append(msg)
                            checks.append(CheckResult("vd_pct", False, "blocking", msg, None, "finite percent").as_dict())
                        else:
                            predicted = float(vd_check.measured)
                            wrong_phases = 1 if phases == 3 else 3
                            wrong = voltage_drop_percent(
                                voltage_drop_volts(wrong_phases, current, length, cmil, k_const), volts
                            )
                            if abs(reported_f - predicted) > max(1e-6, 0.02 * max(abs(predicted), 1e-9)):
                                msg = (
                                    f"{cid}: vd_pct ({reported_f:.4f}%) does not match {conductor} K={k_const} "
                                    f"and {phases}-phase multiplier on {volts} V base ({predicted:.4f}%)"
                                )
                                blocking.append(msg)
                                checks.append(CheckResult("vd_pct", False, "blocking", msg, reported_f, predicted).as_dict())
                            elif abs(reported_f - wrong) <= max(1e-6, 0.03 * max(abs(wrong), 1e-9)):
                                msg = f"{cid}: vd_pct matches the wrong phase multiplier (2 vs sqrt(3))"
                                blocking.append(msg)
                                checks.append(CheckResult("vd_pct", False, "blocking", msg, reported_f, predicted).as_dict())

                if row.get("vd_v") not in (None, "") or row.get("voltage_drop_v") not in (None, ""):
                    vd_v_key = "vd_v" if row.get("vd_v") not in (None, "") else "voltage_drop_v"
                    vd_v_f = _finite_field(row, vd_v_key)
                    model_vd_v = voltage_drop_volts(phases, current, length, cmil, k_const)
                    len_trap = check_length_unit_trap(length_unit, vd_v_f, model_vd_v)
                    checks.append(len_trap.as_dict())
                    if not len_trap.passed:
                        blocking.append(f"{cid}: {len_trap.message}")
            except (TypeError, ValueError) as exc:
                blocking.append(f"non-numeric schedule: {exc}")
                checks.append(
                    CheckResult(
                        "schedule_numeric", False, "blocking", str(exc), None, "numeric"
                    ).as_dict()
                )

    passed_n = sum(1 for item in checks if item["passed"])
    score = passed_n / len(checks) if checks else 0.0
    return {
        "passed": not blocking and all(item["passed"] for item in checks),
        "score_estimate": score,
        "checks": checks,
        "blocking_errors": blocking,
    }
