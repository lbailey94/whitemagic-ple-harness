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


def ccc_adjustment_factor(n_ccc: int) -> float:
    """NEC Table 310.15(C)(1) adjustment. n_ccc includes all current-carrying conductors."""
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
    if n_loaded_ducts < 1:
        raise ValueError("n_loaded_ducts must be >= 1")
    if rho_k_cm_per_w <= 0.0 or rho_ref <= 0.0:
        raise ValueError("thermal resistivity must be positive")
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
    if phases not in (1, 3):
        raise ValueError("phases must be 1 or 3")
    if current_a < 0.0 or one_way_length_ft < 0.0:
        raise ValueError("current and length must be non-negative")
    if circular_mils <= 0.0 or k_ohm_cmil_per_ft <= 0.0:
        raise ValueError("circular mils and K must be positive")
    multiplier = 2.0 if phases == 1 else math.sqrt(3.0)
    return multiplier * k_ohm_cmil_per_ft * current_a * one_way_length_ft / circular_mils


def voltage_drop_percent(vd_volts: float, base_voltage_v: float) -> float:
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
    vd = voltage_drop_volts(
        phases, current_a, one_way_length_ft, circular_mils, k_ohm_cmil_per_ft
    )
    pct = voltage_drop_percent(vd, base_voltage_v)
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
    if table_ampacity_a <= 0.0:
        raise ValueError("table ampacity must be positive")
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
    allow = adjusted_ampacity_a(
        table_ampacity_a, tc_c, ta_c, n_ccc, n_loaded_ducts, rho_k_cm_per_w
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
    if phases not in (1, 3):
        raise ValueError("phases must be 1 or 3")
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
    if vd_model_ft_v <= 0.0:
        raise ValueError("model voltage drop must be positive")
    ratio = vd_reported_v / vd_model_ft_v
    unit = length_unit.strip().lower()
    trap: str | None = None
    if unit in {"ft", "feet", "foot"} and abs(ratio - 0.3048) < 0.02:
        trap = "length_meters_labeled_as_feet"
    elif abs(ratio - 2.0) < 0.02:
        trap = "round_trip_length_double_counted"
    elif unit in {"m", "meter", "meters"}:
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
    if unit in {"cmil", "circular_mils", "circularmil"} and area_value < 4110.0:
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
    for raw in TASK_SPEC["deliverables"]:
        delivered = Path(raw)
        paths.append(delivered)
        paths.append(root / delivered.name)
        if "output" in delivered.parts:
            idx = delivered.parts.index("output")
            paths.append(root.joinpath(*delivered.parts[idx:]))
        paths.append(root / "electrical__lv_cable_sizing__blind" / "output" / delivered.name)
    unique: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def _extract_schedule_rows(zf: zipfile.ZipFile) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for name in zf.namelist():
        if name.endswith("/"):
            continue
        lower = name.lower()
        payload = zf.read(name)
        if not payload:
            continue
        if lower.endswith(".json"):
            obj = json.loads(payload.decode("utf-8"))
            if isinstance(obj, dict) and "circuits" in obj:
                obj = obj["circuits"]
            if isinstance(obj, dict):
                obj = [obj]
            if isinstance(obj, list):
                for item in obj:
                    if isinstance(item, dict):
                        rows.append({str(k): str(v) for k, v in item.items()})
        elif lower.endswith(".csv"):
            reader = csv.DictReader(io.StringIO(payload.decode("utf-8")))
            for item in reader:
                rows.append({str(k): str(v) for k, v in item.items()})
    return rows


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict[str, Any]:
    """Confirm a submission.zip exists and that its first circuit is numerically credible.

    The archive may sit on a TASK_SPEC deliverable path or under root_dir as
    submission.zip. Voltage drop inside the package is judged at the 5% combined
    feeder-plus-branch recommendation. Ampacity uses the schedule ampacity_a as the
    Table 310.16 value at 75 °C, 30 °C ambient, three CCC, and a single duct at
    90 K·cm/W. final_message is accepted and does not change the score.
    """
    del final_message  # narrative is optional for this checks-judge task
    root = Path(root_dir)
    checks: list[dict[str, Any]] = []
    blocking: list[str] = []

    zip_path = next((path for path in _candidate_paths(root) if path.is_file()), None)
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

    try:
        with zipfile.ZipFile(zip_path) as zf:
            members = [info for info in zf.infolist() if not info.is_dir()]
            if not members or all(info.file_size == 0 for info in members):
                blocking.append("zip is empty")
                checks.append(
                    CheckResult("zip_nonempty", False, "blocking", blocking[-1], 0, 1).as_dict()
                )
                rows: list[dict[str, str]] = []
            else:
                checks.append(
                    CheckResult(
                        "zip_nonempty", True, "info", f"{len(members)} members", len(members), 1
                    ).as_dict()
                )
                rows = _extract_schedule_rows(zf)
    except (zipfile.BadZipFile, UnicodeDecodeError, json.JSONDecodeError) as exc:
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
        missing = [field for field in REQUIRED_SCHEDULE_FIELDS if field not in rows[0]]
        if missing:
            blocking.append("schedule missing fields: " + ",".join(missing))
            checks.append(
                CheckResult(
                    "schedule_fields",
                    False,
                    "blocking",
                    blocking[-1],
                    ",".join(missing),
                    ",".join(REQUIRED_SCHEDULE_FIELDS),
                ).as_dict()
            )
        else:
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
                current = float(rows[0]["current_a"])
                length = float(rows[0]["length_ft"])
                cmil = float(rows[0]["circular_mils"])
                volts = float(rows[0]["voltage_v"])
                amp = float(rows[0]["ampacity_a"])
                phases = int(float(rows[0]["phases"]))
                vd_check = check_voltage_drop(phases, current, length, cmil, volts, 5.0)
                amp_check = check_duct_bank_ampacity(current, amp, 75.0, 30.0, 3, 1, 90.0)
                checks.append(vd_check.as_dict())
                checks.append(amp_check.as_dict())
                if not vd_check.passed:
                    blocking.append(vd_check.message)
                if not amp_check.passed:
                    blocking.append(amp_check.message)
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
