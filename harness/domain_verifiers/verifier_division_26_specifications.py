# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Apache-2.0 deterministic checks for Army-facility Division 26 specifications.

Voltage drop uses the NEC Chapter 9 direct-current approximation, US customary units:
    VD_volts = phase_factor * K * I_amperes * L_feet / circular_mils
    phase_factor = 2 for single-phase (go and return) and sqrt(3) for three-phase.
    K_copper = 12.9 ohm*circular-mil/ft, K_aluminum = 21.2 ohm*circular-mil/ft.
Ampacity derates the 90 C copper column for bundling and ambient, then caps the
result at the 75 C termination column (NEC Table 310.16 and adjustment tables).
Continuous-load sizing uses required_A = 1.25 * I_continuous + I_noncontinuous.
"""

from __future__ import annotations

import json
import math
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

TASK_SPEC = {
    "id": "division-26-specifications",
    "title": "Division 26 project specifications for an Army facility",
    "domain": "Electrical engineering",
    "grading": "checks",
    "deliverables": [
        "/filesystem/final_batch4__electrical_task8_electrical_specs__blind/output/submission.zip"
    ],
    "governing_standards": [
        "NFPA 70 (NEC) 2023 Articles 210, 215, 240, and 310 and Chapter 9 Table 8",
        "UFC 3-501-01 Electrical Engineering",
        "UFC 3-520-01 Interior Electrical Systems",
        "UFC 3-550-01 Exterior Electrical Power Distribution",
        "UFGS 26 20 00 Interior Distribution System",
        "UFGS 26 32 13 Diesel-Generator Set",
        "NFPA 110 Standard for Emergency and Standby Power Systems",
        "IEEE 141 Recommended Practice for Electric Power Distribution",
        "IEEE 1584 Guide for Performing Arc-Flash Hazard Calculations",
        "ASHRAE 90.1 Energy Standard for Sites and Buildings",
    ],
    "fatal_traps": [
        "Applying the single-phase 2*K voltage-drop multiplier to a three-phase feeder, or the sqrt(3)*K multiplier to a 120 V branch, which errs by the factor 2/sqrt(3).",
        "Using the copper constant K=12.9 ohm-circular-mil/ft for aluminum conductors; the matching aluminum constant is 21.2.",
        "Inserting a one-way length in meters into the NEC Chapter 9 feet-based formula without multiplying by 3.280839895.",
        "Derating the 75 C termination ampacity for bundling instead of derating the 90 C column for conductor count and ambient and then capping at the 75 C termination rating.",
        "Sizing the overcurrent device at 100 percent of continuous load and omitting the NEC 210.20(A) / 215.3 factor of 125 percent.",
        "Treating the 5 percent combined feeder-plus-branch informational note as permission for a 5 percent branch-circuit drop; the branch target is 3 percent.",
        "Applying only the current-carrying-conductor adjustment and ignoring ambient correction above the 30 C table basis.",
        "Delivering an empty, corrupt, or section-less ZIP with no numeric voltage-drop, ampacity, and OCPD record.",
    ],
}

K_COPPER_OHM_CMIL_PER_FT = 12.9
K_ALUMINUM_OHM_CMIL_PER_FT = 21.2
METERS_TO_FEET = 3.280839895
CONTINUOUS_FACTOR = 1.25
BRANCH_VD_LIMIT_PERCENT = 3.0
TOTAL_VD_LIMIT_PERCENT = 5.0

# NEC Table 310.16 copper ampacities, amperes. Keys are AWG numbers.
AMPACITY_CU_75C = {14: 20, 12: 25, 10: 35, 8: 50, 6: 65, 4: 85, 3: 100, 2: 115, 1: 130}
AMPACITY_CU_90C = {14: 25, 12: 30, 10: 40, 8: 55, 6: 75, 4: 95, 3: 115, 2: 130, 1: 150}

STANDARD_OCPD_A = (
    15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100,
    110, 125, 150, 175, 200, 225, 250, 300, 350, 400, 450, 500, 600, 700, 800,
)

REQUIRED_ZIP_MEMBERS = (
    "specs/26_05_00_common_work_results.txt",
    "specs/26_20_00_interior_distribution.txt",
    "specs/26_32_13_diesel_generator.txt",
    "calcs/electrical_calcs.json",
)


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: float
    expected: float

    def to_dict(self) -> dict:
        return asdict(self)


def _ccc_adjustment(n_ccc: int) -> float:
    """NEC current-carrying conductor adjustment, fraction of table ampacity."""
    if n_ccc < 1:
        raise ValueError("n_ccc must be >= 1")
    if n_ccc <= 3:
        return 1.0
    if n_ccc <= 6:
        return 0.80
    if n_ccc <= 9:
        return 0.70
    if n_ccc <= 20:
        return 0.50
    if n_ccc <= 30:
        return 0.45
    if n_ccc <= 40:
        return 0.40
    return 0.35


def _ambient_factor_90c(ambient_c: float) -> float:
    """90 C insulation correction from a 30 C ambient basis, upper edge of each bin."""
    if ambient_c <= 30:
        return 1.00
    if ambient_c <= 35:
        return 0.96
    if ambient_c <= 40:
        return 0.91
    if ambient_c <= 45:
        return 0.87
    if ambient_c <= 50:
        return 0.82
    if ambient_c <= 55:
        return 0.76
    if ambient_c <= 60:
        return 0.71
    if ambient_c <= 70:
        return 0.58
    raise ValueError("ambient above 70 C is outside this correction table")


def voltage_drop_volts(
    current_a: float,
    one_way_length: float,
    circular_mils: float,
    phases: int = 1,
    material: str = "copper",
    length_unit: str = "ft",
) -> float:
    """Return voltage drop in volts.

    one_way_length is the one-way circuit length. length_unit 'ft' uses that
    number directly. length_unit 'm' converts with METERS_TO_FEET before the
    customary formula is applied.
    """
    if current_a < 0 or one_way_length < 0 or circular_mils <= 0:
        raise ValueError("current and length must be >= 0 and circular mils must be > 0")
    if phases not in (1, 3):
        raise ValueError("phases must be 1 or 3")
    mat = material.lower().strip()
    if mat == "copper":
        k_const = K_COPPER_OHM_CMIL_PER_FT
    elif mat == "aluminum":
        k_const = K_ALUMINUM_OHM_CMIL_PER_FT
    else:
        raise ValueError("material must be copper or aluminum")
    unit = length_unit.lower().strip()
    if unit == "ft":
        length_ft = float(one_way_length)
    elif unit == "m":
        length_ft = float(one_way_length) * METERS_TO_FEET
    else:
        raise ValueError("length_unit must be 'ft' or 'm'")
    phase_factor = 2.0 if phases == 1 else math.sqrt(3.0)
    return phase_factor * k_const * float(current_a) * length_ft / float(circular_mils)


def check_branch_voltage_drop(
    current_a: float,
    one_way_length: float,
    circular_mils: float,
    source_voltage_v: float,
    phases: int = 1,
    material: str = "copper",
    length_unit: str = "ft",
    limit_percent: float = BRANCH_VD_LIMIT_PERCENT,
) -> CheckResult:
    """Pass when percent voltage drop does not exceed the branch limit."""
    name = "branch_voltage_drop"
    try:
        drop_v = voltage_drop_volts(
            current_a, one_way_length, circular_mils, phases, material, length_unit
        )
    except ValueError as exc:
        return CheckResult(name, False, "fatal", str(exc), -1.0, float(limit_percent))
    if source_voltage_v <= 0:
        return CheckResult(name, False, "fatal", "source voltage must be positive", -1.0, float(limit_percent))
    percent = drop_v / float(source_voltage_v) * 100.0
    passed = percent <= float(limit_percent) + 1e-9
    message = (
        "VD=%.4f V (%.4f%%) versus limit %.2f%% on %.1f V, %d-phase %s, unit %s."
        % (drop_v, percent, limit_percent, source_voltage_v, phases, material, length_unit)
    )
    return CheckResult(name, passed, "info" if passed else "fatal", message, percent, float(limit_percent))


def allowable_ampacity_cu(awg: int, n_ccc: int, ambient_c: float) -> float:
    """Allowable copper ampacity after 90 C derating and the 75 C termination cap."""
    if awg not in AMPACITY_CU_90C or awg not in AMPACITY_CU_75C:
        raise ValueError("unsupported copper AWG")
    derated_90 = AMPACITY_CU_90C[awg] * _ccc_adjustment(n_ccc) * _ambient_factor_90c(ambient_c)
    return min(derated_90, float(AMPACITY_CU_75C[awg]))


def required_conductor_ampacity(continuous_a: float, noncontinuous_a: float = 0.0) -> float:
    """NEC continuous-load ampacity, amperes."""
    if continuous_a < 0 or noncontinuous_a < 0:
        raise ValueError("loads must be non-negative")
    return CONTINUOUS_FACTOR * float(continuous_a) + float(noncontinuous_a)


def check_ampacity(
    awg: int,
    n_ccc: int,
    ambient_c: float,
    continuous_a: float,
    noncontinuous_a: float = 0.0,
) -> CheckResult:
    """Pass when derated allowable ampacity covers the continuous-load requirement."""
    name = "conductor_ampacity"
    try:
        allowable = allowable_ampacity_cu(awg, n_ccc, ambient_c)
        required = required_conductor_ampacity(continuous_a, noncontinuous_a)
    except ValueError as exc:
        return CheckResult(name, False, "fatal", str(exc), -1.0, -1.0)
    passed = allowable + 1e-9 >= required
    message = (
        "allowable %.3f A versus required %.3f A for AWG %s, %s CCC, %.1f C ambient."
        % (allowable, required, awg, n_ccc, ambient_c)
    )
    return CheckResult(name, passed, "info" if passed else "fatal", message, allowable, required)


def check_ocpd(continuous_a: float, noncontinuous_a: float, ocpd_a: float) -> CheckResult:
    """Pass when ocpd_a is a standard rating at least equal to the 125 percent load."""
    name = "ocpd_continuous_load"
    try:
        required = required_conductor_ampacity(continuous_a, noncontinuous_a)
    except ValueError as exc:
        return CheckResult(name, False, "fatal", str(exc), -1.0, -1.0)
    is_standard = any(abs(float(ocpd_a) - float(rating)) < 1e-6 for rating in STANDARD_OCPD_A)
    passed = is_standard and (float(ocpd_a) + 1e-9 >= required)
    if not is_standard:
        message = "OCPD %.3f A is not a standard rating; minimum required is %.3f A." % (ocpd_a, required)
    elif not passed:
        message = "OCPD %.3f A is below 125 percent continuous plus noncontinuous (%.3f A)." % (ocpd_a, required)
    else:
        message = "OCPD %.3f A covers required %.3f A." % (ocpd_a, required)
    return CheckResult(name, passed, "info" if passed else "fatal", message, float(ocpd_a), required)


def _resolve_deliverable(root: Path, deliverable: str) -> Path:
    return root / deliverable.lstrip("/")


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict:
    """Check the Task 17 submission ZIP layout, integrity, citations, and calc record."""
    checks: list[dict] = []
    blocking: list[str] = []
    root = Path(root_dir)
    for deliverable in TASK_SPEC["deliverables"]:
        path = _resolve_deliverable(root, deliverable)
        if not path.is_file():
            blocking.append("missing deliverable: %s" % deliverable)
            checks.append(CheckResult("deliverable_exists", False, "fatal", "not found: %s" % path, 0.0, 1.0).to_dict())
            continue
        checks.append(CheckResult("deliverable_exists", True, "info", "found %s" % path.name, 1.0, 1.0).to_dict())
        if not zipfile.is_zipfile(path):
            blocking.append("deliverable is not a zip archive")
            checks.append(CheckResult("zip_integrity", False, "fatal", "not a zip", 0.0, 1.0).to_dict())
            continue
        try:
            with zipfile.ZipFile(path, "r") as archive:
                corrupt = archive.testzip()
                if corrupt is not None:
                    blocking.append("corrupt member: %s" % corrupt)
                    checks.append(CheckResult("zip_integrity", False, "fatal", "corrupt %s" % corrupt, 0.0, 1.0).to_dict())
                    continue
                names = set(archive.namelist())
                missing = [member for member in REQUIRED_ZIP_MEMBERS if member not in names]
                if missing:
                    blocking.append("missing zip members: %s" % ", ".join(missing))
                    checks.append(
                        CheckResult(
                            "zip_members",
                            False,
                            "fatal",
                            "missing %s" % ", ".join(missing),
                            float(len(REQUIRED_ZIP_MEMBERS) - len(missing)),
                            float(len(REQUIRED_ZIP_MEMBERS)),
                        ).to_dict()
                    )
                    continue
                checks.append(CheckResult("zip_integrity", True, "info", "zip test ok", 1.0, 1.0).to_dict())
                checks.append(
                    CheckResult(
                        "zip_members",
                        True,
                        "info",
                        "required members present",
                        float(len(REQUIRED_ZIP_MEMBERS)),
                        float(len(REQUIRED_ZIP_MEMBERS)),
                    ).to_dict()
                )
                interior = archive.read("specs/26_20_00_interior_distribution.txt").decode("utf-8")
                cites = ("NFPA 70" in interior) or ("NEC" in interior)
                checks.append(
                    CheckResult(
                        "spec_cites_nec",
                        cites,
                        "info" if cites else "fatal",
                        "interior spec cites NFPA 70 or NEC",
                        1.0 if cites else 0.0,
                        1.0,
                    ).to_dict()
                )
                if not cites:
                    blocking.append("26 20 00 does not cite NFPA 70 or NEC")
                raw = archive.read("calcs/electrical_calcs.json").decode("utf-8")
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    blocking.append("electrical_calcs.json is not valid JSON")
                    checks.append(CheckResult("calc_json", False, "fatal", "invalid json", 0.0, 1.0).to_dict())
                    continue
                if not isinstance(data, dict):
                    blocking.append("electrical_calcs.json must be an object")
                    checks.append(CheckResult("calc_json", False, "fatal", "json object required", 0.0, 1.0).to_dict())
                    continue
                for key in ("voltage_drop_percent", "allowable_ampacity_a", "ocpd_a"):
                    value = data.get(key)
                    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) > 0.0
                    checks.append(
                        CheckResult(
                            "calc_%s" % key,
                            ok,
                            "info" if ok else "fatal",
                            key,
                            float(value) if ok else 0.0,
                            1.0,
                        ).to_dict()
                    )
                    if not ok:
                        blocking.append("calc field missing or non-positive: %s" % key)
                for member in REQUIRED_ZIP_MEMBERS:
                    if not member.endswith(".txt"):
                        continue
                    text = archive.read(member).decode("utf-8").strip()
                    ok = len(text) >= 40
                    checks.append(
                        CheckResult(
                            "nonempty_%s" % Path(member).name,
                            ok,
                            "info" if ok else "fatal",
                            "section character count",
                            float(len(text)),
                            40.0,
                        ).to_dict()
                    )
                    if not ok:
                        blocking.append("section too short: %s" % member)
        except zipfile.BadZipFile:
            blocking.append("bad zip file")
            checks.append(CheckResult("zip_integrity", False, "fatal", "BadZipFile", 0.0, 1.0).to_dict())
    if final_message.strip():
        checks.append(
            CheckResult("final_message_unused", True, "info", "final_message is not graded", 0.0, 0.0).to_dict()
        )
    scored = [item for item in checks if item["name"] != "final_message_unused"]
    passed_n = sum(1 for item in scored if item["passed"])
    total = len(scored)
    score = 1.0 if total == 0 else passed_n / total
    overall = (len(blocking) == 0) and all(item["passed"] for item in scored) and total > 0
    return {"passed": overall, "score_estimate": score, "checks": checks, "blocking_errors": blocking}
