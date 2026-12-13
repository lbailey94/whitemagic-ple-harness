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
import re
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


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _reject_nonfinite_json_constant(token: str) -> None:
    raise ValueError("non-finite JSON constant %r is not allowed" % token)


_NEC_CITE = re.compile(r"\bNEC\b|\bNFPA\s*70\b|\bNational\s+Electrical\s+Code\b", re.IGNORECASE)
_CALC_BASIS_KEYS = (
    "phases",
    "material",
    "length_unit",
    "current_a",
    "one_way_length",
    "circular_mils",
    "source_voltage_v",
    "circuit_role",
    "awg",
    "n_ccc",
    "ambient_c",
    "continuous_a",
    "noncontinuous_a",
)


def _ccc_adjustment(n_ccc: int) -> float:
    """NEC current-carrying conductor adjustment, fraction of table ampacity."""
    if isinstance(n_ccc, bool) or not _finite_number(n_ccc) or not float(n_ccc).is_integer():
        raise ValueError("n_ccc must be an integer >= 1")
    n_val = int(n_ccc)
    if n_val < 1:
        raise ValueError("n_ccc must be >= 1")
    if n_val <= 3:
        return 1.0
    if n_val <= 6:
        return 0.80
    if n_val <= 9:
        return 0.70
    if n_val <= 20:
        return 0.50
    if n_val <= 30:
        return 0.45
    if n_val <= 40:
        return 0.40
    return 0.35


def _ambient_factor_90c(ambient_c: float) -> float:
    """90 C insulation correction from a 30 C ambient basis, upper edge of each bin."""
    if not _finite_number(ambient_c):
        raise ValueError("ambient_c must be a finite number")
    amb = float(ambient_c)
    if amb <= 30:
        return 1.00
    if amb <= 35:
        return 0.96
    if amb <= 40:
        return 0.91
    if amb <= 45:
        return 0.87
    if amb <= 50:
        return 0.82
    if amb <= 55:
        return 0.76
    if amb <= 60:
        return 0.71
    if amb <= 70:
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
    if not (_finite_number(current_a) and _finite_number(one_way_length) and _finite_number(circular_mils)):
        raise ValueError("current, length, and circular mils must be finite numbers")
    if current_a < 0 or one_way_length < 0 or circular_mils <= 0:
        raise ValueError("current and length must be >= 0 and circular mils must be > 0")
    if isinstance(phases, bool) or phases not in (1, 3):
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
    limit = float(limit_percent) if _finite_number(limit_percent) else BRANCH_VD_LIMIT_PERCENT
    if not _finite_number(limit_percent) or limit <= 0:
        return CheckResult(name, False, "fatal", "voltage drop limit must be finite and positive", -1.0, BRANCH_VD_LIMIT_PERCENT)
    try:
        drop_v = voltage_drop_volts(
            current_a, one_way_length, circular_mils, phases, material, length_unit
        )
    except ValueError as exc:
        return CheckResult(name, False, "fatal", str(exc), -1.0, limit)
    if not _finite_number(source_voltage_v) or float(source_voltage_v) <= 0:
        return CheckResult(name, False, "fatal", "source voltage must be finite and positive", -1.0, limit)
    percent = drop_v / float(source_voltage_v) * 100.0
    if not math.isfinite(percent):
        return CheckResult(name, False, "fatal", "computed voltage drop is not finite", -1.0, limit)
    passed = percent <= limit + 1e-9
    message = (
        "VD=%.4f V (%.4f%%) versus limit %.2f%% on %.1f V, %d-phase %s, unit %s."
        % (drop_v, percent, limit, float(source_voltage_v), phases, material, length_unit)
    )
    return CheckResult(name, passed, "info" if passed else "fatal", message, percent, limit)


def allowable_ampacity_cu(awg: int, n_ccc: int, ambient_c: float) -> float:
    """Allowable copper ampacity after 90 C derating and the 75 C termination cap."""
    if isinstance(awg, bool) or not _finite_number(awg) or not float(awg).is_integer():
        raise ValueError("unsupported copper AWG")
    awg_int = int(awg)
    if awg_int not in AMPACITY_CU_90C or awg_int not in AMPACITY_CU_75C:
        raise ValueError("unsupported copper AWG")
    derated_90 = AMPACITY_CU_90C[awg_int] * _ccc_adjustment(n_ccc) * _ambient_factor_90c(ambient_c)
    return min(derated_90, float(AMPACITY_CU_75C[awg_int]))


def required_conductor_ampacity(continuous_a: float, noncontinuous_a: float = 0.0) -> float:
    """NEC continuous-load ampacity, amperes."""
    if not (_finite_number(continuous_a) and _finite_number(noncontinuous_a)):
        raise ValueError("loads must be finite numbers")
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
        % (allowable, required, awg, n_ccc, float(ambient_c))
    )
    return CheckResult(name, passed, "info" if passed else "fatal", message, allowable, required)


def check_ocpd(continuous_a: float, noncontinuous_a: float, ocpd_a: float) -> CheckResult:
    """Pass when ocpd_a is a standard rating at least equal to the 125 percent load."""
    name = "ocpd_continuous_load"
    try:
        required = required_conductor_ampacity(continuous_a, noncontinuous_a)
    except ValueError as exc:
        return CheckResult(name, False, "fatal", str(exc), -1.0, -1.0)
    if not _finite_number(ocpd_a):
        return CheckResult(name, False, "fatal", "OCPD rating must be a finite number.", -1.0, required)
    ocpd_val = float(ocpd_a)
    is_standard = any(abs(ocpd_val - float(rating)) < 1e-6 for rating in STANDARD_OCPD_A)
    passed = is_standard and (ocpd_val + 1e-9 >= required)
    if not is_standard:
        message = "OCPD %.3f A is not a standard rating; minimum required is %.3f A." % (ocpd_val, required)
    elif not passed:
        message = "OCPD %.3f A is below 125 percent continuous plus noncontinuous (%.3f A)." % (ocpd_val, required)
    else:
        message = "OCPD %.3f A covers required %.3f A." % (ocpd_val, required)
    return CheckResult(name, passed, "info" if passed else "fatal", message, ocpd_val, required)


def _basis_number(data: dict, key: str) -> float:
    value = data.get(key)
    if not _finite_number(value):
        raise ValueError("calc basis field must be a finite number: %s" % key)
    return float(value)


def _basis_int(data: dict, key: str) -> int:
    num = _basis_number(data, key)
    if not num.is_integer():
        raise ValueError("calc basis field must be an integer: %s" % key)
    return int(num)


def check_calc_record(data: dict) -> list[CheckResult]:
    """Recompute VD, copper ampacity, and OCPD from the calc record when basis fields are present."""
    results: list[CheckResult] = []
    for key in ("voltage_drop_percent", "allowable_ampacity_a", "ocpd_a"):
        value = data.get(key)
        ok = _finite_number(value) and float(value) > 0.0
        results.append(
            CheckResult(
                "calc_%s" % key,
                ok,
                "info" if ok else "fatal",
                key,
                float(value) if ok else 0.0,
                1.0,
            )
        )
        if not ok:
            return results

    has_basis = any(key in data for key in _CALC_BASIS_KEYS)
    if not has_basis:
        reported_vd = float(data["voltage_drop_percent"])
        vd_limit_ok = reported_vd <= TOTAL_VD_LIMIT_PERCENT + 1e-9
        results.append(
            CheckResult(
                "calc_voltage_drop_limit",
                vd_limit_ok,
                "info" if vd_limit_ok else "fatal",
                "reported voltage drop must not exceed 5 percent total limit",
                reported_vd,
                TOTAL_VD_LIMIT_PERCENT,
            )
        )
        ocpd_val = float(data["ocpd_a"])
        is_standard = any(abs(ocpd_val - float(rating)) < 1e-6 for rating in STANDARD_OCPD_A)
        results.append(
            CheckResult(
                "calc_ocpd_standard",
                is_standard,
                "info" if is_standard else "fatal",
                "OCPD rating %.3f A must be a standard NEC 240.6(A) rating" % ocpd_val,
                ocpd_val,
                float(STANDARD_OCPD_A[0]),
            )
        )
        return results

    try:
        phases = _basis_int(data, "phases")
        material = str(data.get("material") or "").lower().strip()
        length_unit = str(data.get("length_unit") or "").lower().strip()
        role = str(data.get("circuit_role") or "").lower().strip()
        if role not in ("branch", "feeder"):
            raise ValueError("circuit_role must be branch or feeder")
        current_a = _basis_number(data, "current_a")
        one_way = _basis_number(data, "one_way_length")
        cmil = _basis_number(data, "circular_mils")
        volts = _basis_number(data, "source_voltage_v")
        continuous_a = _basis_number(data, "continuous_a")
        noncontinuous_a = _basis_number(data, "noncontinuous_a")
        if volts <= 0.0:
            raise ValueError("source voltage must be positive")
        drop_v = voltage_drop_volts(current_a, one_way, cmil, phases, material, length_unit)
        percent = drop_v / volts * 100.0
        required_a = required_conductor_ampacity(continuous_a, noncontinuous_a)
        if material == "copper":
            awg = _basis_int(data, "awg")
            n_ccc = _basis_int(data, "n_ccc")
            ambient_c = _basis_number(data, "ambient_c")
    except ValueError as exc:
        results.append(CheckResult("calc_basis", False, "fatal", str(exc), -1.0, 1.0))
        return results

    reported = float(data["voltage_drop_percent"])
    vd_match = math.isfinite(percent) and abs(reported - percent) <= max(0.02, 1e-3 * abs(percent))
    limit = BRANCH_VD_LIMIT_PERCENT if role == "branch" else TOTAL_VD_LIMIT_PERCENT
    vd_ok = vd_match and percent <= limit + 1e-9 and reported <= limit + 1e-9
    results.append(
        CheckResult(
            "calc_voltage_drop_formula",
            vd_ok,
            "info" if vd_ok else "fatal",
            "reported %%VD must match phase_factor*K*I*L/cmil on the stated base and stay within the %s limit" % role,
            reported,
            percent,
        )
    )

    allowable_reported = float(data["allowable_ampacity_a"])
    if material == "copper":
        try:
            allowable = allowable_ampacity_cu(awg, n_ccc, ambient_c)
        except ValueError as exc:
            results.append(CheckResult("calc_ampacity_formula", False, "fatal", str(exc), -1.0, required_a))
        else:
            amp_ok = abs(allowable_reported - allowable) <= 0.05 and allowable + 1e-9 >= required_a
            results.append(
                CheckResult(
                    "calc_ampacity_formula",
                    amp_ok,
                    "info" if amp_ok else "fatal",
                    "allowable ampacity must match the 90 C derate capped at the 75 C column",
                    allowable_reported,
                    allowable,
                )
            )
    else:
        amp_ok = allowable_reported + 1e-9 >= required_a
        results.append(
            CheckResult(
                "calc_ampacity_formula",
                amp_ok,
                "info" if amp_ok else "fatal",
                "aluminum allowable ampacity must cover 125 percent continuous plus noncontinuous",
                allowable_reported,
                required_a,
            )
        )

    results.append(check_ocpd(continuous_a, noncontinuous_a, float(data["ocpd_a"])))
    return results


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
                cites = _NEC_CITE.search(interior) is not None
                checks.append(
                    CheckResult(
                        "spec_cites_nec",
                        cites,
                        "info" if cites else "fatal",
                        "interior spec cites NFPA 70, NEC, or National Electrical Code",
                        1.0 if cites else 0.0,
                        1.0,
                    ).to_dict()
                )
                if not cites:
                    blocking.append("26 20 00 does not cite NFPA 70, NEC, or National Electrical Code")
                raw = archive.read("calcs/electrical_calcs.json").decode("utf-8")
                try:
                    data = json.loads(raw, parse_constant=_reject_nonfinite_json_constant)
                except (json.JSONDecodeError, ValueError):
                    blocking.append("electrical_calcs.json is not valid finite JSON")
                    checks.append(CheckResult("calc_json", False, "fatal", "invalid json", 0.0, 1.0).to_dict())
                    continue
                if not isinstance(data, dict):
                    blocking.append("electrical_calcs.json must be an object")
                    checks.append(CheckResult("calc_json", False, "fatal", "json object required", 0.0, 1.0).to_dict())
                    continue
                presence_names = {
                    "calc_voltage_drop_percent",
                    "calc_allowable_ampacity_a",
                    "calc_ocpd_a",
                }
                for item in check_calc_record(data):
                    checks.append(item.to_dict())
                    if not item.passed:
                        if item.name in presence_names:
                            blocking.append("calc field missing or non-finite or non-positive: %s" % item.message)
                        else:
                            blocking.append(item.message)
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
        except UnicodeDecodeError:
            blocking.append("zip member is not utf-8 text")
            checks.append(CheckResult("zip_text_encoding", False, "fatal", "utf-8 required", 0.0, 1.0).to_dict())
        except (zipfile.BadZipFile, OSError):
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
