# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Slab-on-grade fill compaction acceptance verifier.

Structural fill under a slab-on-grade is judged by dry-unit-weight relative
compaction against ASTM D1557 modified Proctor. Water content is a percent of
dry mass: 12.0 means 12 percent, and the decimal water content is 0.12.
US Customary unit weight is pounds per cubic foot, with water at 62.4 pcf.
SI unit weight is kilonewtons per cubic meter, with water at 9.81 kN/m^3.
ASTM D4718 corrects the finer-fraction Proctor for oversize particles and is
not treated as valid above 40 percent oversize.
"""

from __future__ import annotations

import json
import math
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

MINIMUM_RELATIVE_COMPACTION_PERCENT = 95.0
MOISTURE_WINDOW_PERCENT = 2.0
MAX_COMPACTED_LIFT_IN = 8.0
MAX_COMPACTED_LIFT_MM = 200.0
MAX_AREA_PER_TEST_FT2 = 2500.0
MAX_OVERSIZE_PERCENT_D4718 = 40.0
WATER_MG_M3 = 1.0
WATER_PCF = 62.4
WATER_KN_M3 = 9.81
REPORT_FILENAME = "compaction_acceptance.json"
PACKAGE_FILENAME = "compaction_package.zip"
MANIFEST_FILENAME = "manifest.json"

_GOVERNING_STANDARDS = [
    "ASTM D1557 Standard Test Methods for Laboratory Compaction Characteristics of Soil Using Modified Effort",
    "ASTM D698 Standard Test Methods for Laboratory Compaction Characteristics of Soil Using Standard Effort",
    "ASTM D6938 Standard Test Methods for In-Place Density and Water Content of Soil and Soil-Aggregate by Nuclear Methods",
    "ASTM D1556 Standard Test Method for Density and Unit Weight of Soil in Place by Sand-Cone Method",
    "ASTM D2216 Standard Test Methods for Laboratory Determination of Water (Moisture) Content of Soil and Rock by Mass",
    "ASTM D4718 Standard Practice for Correction of Unit Weight and Water Content for Soils Containing Oversize Particles",
    "ACI 302.1R Guide to Concrete Floor and Slab Construction",
    "ACI 360R Guide to Design of Slabs-on-Ground",
    "IBC 2021 Section 1804 Excavation, Grading, and Fill",
    "UFGS 31 00 00 Earthwork",
]

_FATAL_TRAPS = [
    "Accepting fill against ASTM D698 standard Proctor when the slab-on-grade specification requires ASTM D1557 modified Proctor.",
    "Computing relative compaction with wet unit weight instead of dry unit weight, which falsely inflates the percent compaction.",
    "Entering water content as a decimal fraction (0.12) where the moisture window and Proctor optimum are expressed in percent (12).",
    "Mixing unit systems in one ratio, such as field dry unit weight in kN/m^3 against a Proctor maximum in pcf.",
    "Accepting a field dry unit weight that plots above the zero-air-voids curve for the measured water content and specific gravity.",
    "Skipping the ASTM D4718 oversize correction when the coarse fraction exceeds the Proctor maximum particle size, or applying that correction above 40 percent oversize.",
    "Approving an entire lift because the average percent compaction passes while one or more individual tests are below the minimum.",
    "Accepting compacted lifts thicker than the specification maximum (commonly 8 inches or 200 mm), so the density test does not represent the full lift.",
    "Certifying the lift when the tested area per lift exceeds the required frequency, or when a square-foot frequency limit is applied to square-meter quantities.",
    "Approving density that meets the percent compaction while the in-place water content is outside the optimum moisture window, typically optimum plus or minus 2 percent.",
]

PE_CHECKLIST = [
    "Confirm the contract Proctor basis is ASTM D1557 modified effort for structural fill under the slab-on-grade.",
    "Reduce nuclear-gauge or sand-cone wet unit weight to dry unit weight with a percent water content before computing relative compaction.",
    "Require every individual compaction test, not the average, to meet the minimum relative compaction (typically 95 percent of D1557).",
    "Keep in-place water content inside the specified optimum window, typically optimum moisture plus or minus 2 percent.",
    "Apply ASTM D4718 when oversize particles are present and do not use the correction when oversize exceeds 40 percent.",
    "Reject any dry unit weight above the zero-air-voids density for the measured water content and specific gravity.",
    "Limit compacted lift thickness to the specification maximum, commonly 8 inches (200 mm), and match the test frequency to the same unit system.",
    "Package the acceptance record with the numeric test summary, a non-empty archive, and a manifest whose task id is fill-compaction-acceptance.",
]

TASK_SPEC = {
    "id": "fill-compaction-acceptance",
    "title": "Acceptance of slab-on-grade fill compaction testing",
    "domain": "Civil engineering",
    "grading": "rubric",
    "deliverables": [
        "/filesystem/",
        "/app/output/",
        "/app/tools/.apps_data/",
    ],
    "governing_standards": _GOVERNING_STANDARDS,
    "fatal_traps": _FATAL_TRAPS,
    "final_message_required": True,
}

_REQUIRED_REPORT_FIELDS = (
    "field_dry_unit_weight",
    "max_dry_unit_weight",
    "field_moisture_percent",
    "optimum_moisture_percent",
    "relative_compaction_percent",
    "proctor_method",
)
_NUMERIC_REPORT_FIELDS = (
    "field_dry_unit_weight",
    "max_dry_unit_weight",
    "field_moisture_percent",
    "optimum_moisture_percent",
    "relative_compaction_percent",
)


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: dict
    expected: dict

    def as_dict(self) -> dict:
        return asdict(self)


def _ok(name: str, message: str, measured: dict, expected: dict) -> CheckResult:
    return CheckResult(name, True, "info", message, measured, expected)


def _bad(name: str, severity: str, message: str, measured: dict, expected: dict) -> CheckResult:
    return CheckResult(name, False, severity, message, measured, expected)


def density_unit_band(unit_weight: float) -> str:
    """Return pcf, kN/m3, Mg/m3, or unknown from the magnitude of a unit weight."""
    if 80.0 <= unit_weight <= 165.0:
        return "pcf"
    if 12.0 <= unit_weight <= 26.0:
        return "kN/m3"
    if 1.20 <= unit_weight <= 2.70:
        return "Mg/m3"
    return "unknown"


def _same_density_units(*unit_weights: float) -> str | None:
    bands = [density_unit_band(value) for value in unit_weights]
    if any(band == "unknown" for band in bands):
        return None
    if len(set(bands)) != 1:
        return None
    return bands[0]


def _fractional_percent(values: list[float]) -> bool:
    return any(0.0 < value < 1.0 for value in values)


def _water_unit_system(water_unit_weight: float) -> str | None:
    if abs(water_unit_weight - WATER_PCF) <= 0.05:
        return "pcf"
    if abs(water_unit_weight - WATER_KN_M3) <= 0.02:
        return "kN/m3"
    if abs(water_unit_weight - WATER_MG_M3) <= 0.02:
        return "Mg/m3"
    return None


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def relative_compaction_percent(field_dry_unit_weight: float, max_dry_unit_weight: float) -> float:
    """Return 100 * gamma_d,field / gamma_d,max. Both densities share one unit."""
    return field_dry_unit_weight / max_dry_unit_weight * 100.0


def dry_unit_weight_from_wet(wet_unit_weight: float, moisture_percent: float) -> float:
    """Return gamma_d = gamma_wet / (1 + w), with w = moisture_percent / 100."""
    return wet_unit_weight / (1.0 + moisture_percent / 100.0)


def zero_air_voids_dry_unit_weight(
    moisture_percent: float,
    specific_gravity: float,
    water_unit_weight: float = WATER_PCF,
) -> float:
    """Return gamma_d,zav = Gs * gamma_w / (1 + w * Gs), with w as a decimal."""
    water_fraction = moisture_percent / 100.0
    return specific_gravity * water_unit_weight / (1.0 + water_fraction * specific_gravity)


def d4718_corrected_max_dry_unit_weight(
    lab_max_dry_unit_weight_finer: float,
    percent_finer: float,
    percent_oversize: float,
    bulk_specific_gravity_oversize: float,
    water_unit_weight: float = WATER_PCF,
) -> float:
    """Return the ASTM D4718 corrected maximum dry unit weight.

    gamma_corr = 100 / (P_f / gamma_f + P_c / (G_m * gamma_w)).
    P_f and P_c are percents. gamma_f and gamma_w are the same unit system.
    """
    rock_unit_weight = bulk_specific_gravity_oversize * water_unit_weight
    return 100.0 / (
        percent_finer / lab_max_dry_unit_weight_finer + percent_oversize / rock_unit_weight
    )


def d4718_corrected_optimum_moisture_percent(
    optimum_moisture_finer_percent: float,
    percent_finer: float,
    oversize_moisture_percent: float,
    percent_oversize: float,
) -> float:
    """Return w_corr = (w_f * P_f + w_c * P_c) / 100, with every term in percent."""
    return (
        optimum_moisture_finer_percent * percent_finer
        + oversize_moisture_percent * percent_oversize
    ) / 100.0


def check_relative_compaction(
    field_dry_unit_weight: float,
    max_dry_unit_weight: float,
    minimum_percent: float = MINIMUM_RELATIVE_COMPACTION_PERCENT,
) -> CheckResult:
    name = "relative_compaction"
    measured: dict = {
        "field_dry_unit_weight": field_dry_unit_weight,
        "max_dry_unit_weight": max_dry_unit_weight,
        "minimum_percent": minimum_percent,
    }
    expected = {
        "minimum_percent": minimum_percent,
        "unit_requirement": "both dry unit weights in one of pcf, kN/m3, or Mg/m3",
    }
    if _fractional_percent([minimum_percent]):
        return _bad(
            name,
            "critical",
            "minimum relative compaction looks like a decimal fraction, not a percent",
            measured,
            expected,
        )
    if field_dry_unit_weight <= 0.0 or max_dry_unit_weight <= 0.0:
        return _bad(name, "critical", "dry unit weights must be positive", measured, expected)
    band = _same_density_units(field_dry_unit_weight, max_dry_unit_weight)
    if band is None:
        return _bad(
            name,
            "critical",
            "field and maximum dry unit weights are not in the same recognized unit band",
            measured,
            expected,
        )
    rc = relative_compaction_percent(field_dry_unit_weight, max_dry_unit_weight)
    measured["relative_compaction_percent"] = rc
    measured["unit_band"] = band
    if rc + 1e-6 < minimum_percent:
        return _bad(
            name,
            "major",
            f"relative compaction {rc:.2f}% is below the minimum {minimum_percent:.2f}%",
            measured,
            expected,
        )
    if rc > 110.0:
        return _bad(
            name,
            "critical",
            f"relative compaction {rc:.2f}% exceeds 110%, which indicates a bad Proctor reference or a unit error",
            measured,
            expected,
        )
    return _ok(
        name,
        f"relative compaction {rc:.2f}% meets the {minimum_percent:.2f}% minimum in {band}",
        measured,
        expected,
    )


def check_moisture_window(
    field_moisture_percent: float,
    optimum_moisture_percent: float,
    tolerance_percent: float = MOISTURE_WINDOW_PERCENT,
) -> CheckResult:
    name = "moisture_window"
    low = optimum_moisture_percent - tolerance_percent
    high = optimum_moisture_percent + tolerance_percent
    measured = {
        "field_moisture_percent": field_moisture_percent,
        "optimum_moisture_percent": optimum_moisture_percent,
        "tolerance_percent": tolerance_percent,
        "low_percent": low,
        "high_percent": high,
    }
    expected = {"low_percent": low, "high_percent": high, "moisture_basis": "percent of dry mass"}
    if _fractional_percent([field_moisture_percent, optimum_moisture_percent, tolerance_percent]):
        return _bad(
            name,
            "critical",
            "water content looks like a decimal fraction; the acceptance window is in percent",
            measured,
            expected,
        )
    if field_moisture_percent <= 0.0 or optimum_moisture_percent <= 0.0:
        return _bad(name, "critical", "water content must be positive", measured, expected)
    if field_moisture_percent >= 40.0 or optimum_moisture_percent >= 40.0:
        return _bad(
            name,
            "critical",
            "water content is outside the 0 to 40 percent range used for compacted mineral fill",
            measured,
            expected,
        )
    if low - 1e-9 <= field_moisture_percent <= high + 1e-9:
        return _ok(
            name,
            f"field water content {field_moisture_percent:.2f}% is inside optimum plus or minus {tolerance_percent:.2f}%",
            measured,
            expected,
        )
    return _bad(
        name,
        "major",
        f"field water content {field_moisture_percent:.2f}% is outside {low:.2f}% to {high:.2f}%",
        measured,
        expected,
    )


def check_field_dry_unit_weight(
    wet_unit_weight: float,
    moisture_percent: float,
    reported_dry_unit_weight: float,
    tolerance_percent: float = 0.5,
) -> CheckResult:
    name = "field_dry_unit_weight"
    measured: dict = {
        "wet_unit_weight": wet_unit_weight,
        "moisture_percent": moisture_percent,
        "reported_dry_unit_weight": reported_dry_unit_weight,
        "tolerance_percent": tolerance_percent,
    }
    expected = {"formula": "gamma_d = gamma_wet / (1 + w)", "relative_tolerance_percent": tolerance_percent}
    if _fractional_percent([moisture_percent]):
        return _bad(
            name,
            "critical",
            "moisture_percent looks like a decimal fraction, so the dry-unit-weight conversion would be wrong",
            measured,
            expected,
        )
    if wet_unit_weight <= 0.0 or reported_dry_unit_weight <= 0.0 or moisture_percent <= 0.0:
        return _bad(name, "critical", "wet density, dry density, and water content must be positive", measured, expected)
    if _same_density_units(wet_unit_weight, reported_dry_unit_weight) is None:
        return _bad(
            name,
            "critical",
            "wet and reported dry unit weights are not in the same recognized unit band",
            measured,
            expected,
        )
    if reported_dry_unit_weight >= wet_unit_weight:
        return _bad(
            name,
            "critical",
            "reported dry unit weight is not below wet unit weight",
            measured,
            expected,
        )
    computed = dry_unit_weight_from_wet(wet_unit_weight, moisture_percent)
    relative_error = abs(computed - reported_dry_unit_weight) / computed * 100.0
    measured["computed_dry_unit_weight"] = computed
    measured["relative_error_percent"] = relative_error
    if relative_error > tolerance_percent:
        return _bad(
            name,
            "major",
            f"reported dry unit weight differs from gamma_wet / (1 + w) by {relative_error:.2f}%",
            measured,
            expected,
        )
    return _ok(name, "reported dry unit weight matches the wet unit weight and percent water content", measured, expected)


def check_zero_air_voids(
    dry_unit_weight: float,
    moisture_percent: float,
    specific_gravity: float,
    water_unit_weight: float = WATER_PCF,
) -> CheckResult:
    name = "zero_air_voids"
    measured: dict = {
        "dry_unit_weight": dry_unit_weight,
        "moisture_percent": moisture_percent,
        "specific_gravity": specific_gravity,
        "water_unit_weight": water_unit_weight,
    }
    expected = {"requirement": "field dry unit weight must be at or below the zero-air-voids unit weight"}
    if _fractional_percent([moisture_percent]):
        return _bad(
            name,
            "critical",
            "moisture_percent looks like a decimal fraction; zero-air-voids water content must be a percent",
            measured,
            expected,
        )
    if not 2.40 <= specific_gravity <= 2.90:
        return _bad(
            name,
            "critical",
            "specific gravity of soil solids is outside the 2.40 to 2.90 mineral-soil range",
            measured,
            expected,
        )
    water_system = _water_unit_system(water_unit_weight)
    density_system = density_unit_band(dry_unit_weight)
    if water_system is None or density_system != water_system:
        return _bad(
            name,
            "critical",
            "dry unit weight and water unit weight are not in the same unit system",
            measured,
            expected,
        )
    zav = zero_air_voids_dry_unit_weight(moisture_percent, specific_gravity, water_unit_weight)
    measured["zero_air_voids_unit_weight"] = zav
    void_ratio = specific_gravity * water_unit_weight / dry_unit_weight - 1.0
    measured["void_ratio"] = void_ratio
    if void_ratio > 0.0:
        measured["saturation_percent"] = (moisture_percent / 100.0) * specific_gravity / void_ratio * 100.0
    else:
        measured["saturation_percent"] = float("inf")
    if dry_unit_weight <= zav * (1.0 + 1.0e-4) + 1.0e-6:
        return _ok(
            name,
            "field dry unit weight is on or below the zero-air-voids curve",
            measured,
            expected,
        )
    return _bad(
        name,
        "critical",
        "field dry unit weight exceeds the zero-air-voids density and is physically impossible for this water content and specific gravity",
        measured,
        expected,
    )


def check_oversize_corrected_proctor(
    lab_max_dry_unit_weight_finer: float,
    percent_finer: float,
    percent_oversize: float,
    bulk_specific_gravity_oversize: float,
    water_unit_weight: float,
    reported_corrected_max_dry_unit_weight: float,
    lab_optimum_moisture_finer_percent: float,
    oversize_moisture_percent: float,
    reported_corrected_optimum_moisture_percent: float,
    density_tolerance: float = 0.05,
    moisture_tolerance: float = 0.05,
) -> CheckResult:
    name = "oversize_correction_d4718"
    measured: dict = {
        "percent_finer": percent_finer,
        "percent_oversize": percent_oversize,
        "reported_corrected_max_dry_unit_weight": reported_corrected_max_dry_unit_weight,
        "reported_corrected_optimum_moisture_percent": reported_corrected_optimum_moisture_percent,
    }
    expected = {
        "standard": "ASTM D4718",
        "max_oversize_percent": MAX_OVERSIZE_PERCENT_D4718,
        "density_tolerance": density_tolerance,
        "moisture_tolerance": moisture_tolerance,
    }
    percents = [percent_finer, percent_oversize, lab_optimum_moisture_finer_percent, oversize_moisture_percent]
    if _fractional_percent(percents):
        return _bad(
            name,
            "critical",
            "a percent argument looks like a decimal fraction",
            measured,
            expected,
        )
    if abs(percent_finer + percent_oversize - 100.0) > 0.11:
        return _bad(
            name,
            "critical",
            "percent finer and percent oversize must sum to 100",
            measured,
            expected,
        )
    if percent_oversize > MAX_OVERSIZE_PERCENT_D4718 + 1e-9:
        return _bad(
            name,
            "critical",
            "ASTM D4718 correction is not valid above 40 percent oversize",
            measured,
            expected,
        )
    if not 2.0 <= bulk_specific_gravity_oversize <= 3.2:
        return _bad(
            name,
            "critical",
            "bulk specific gravity of the oversize fraction is outside 2.0 to 3.2",
            measured,
            expected,
        )
    water_system = _water_unit_system(water_unit_weight)
    density_system = _same_density_units(lab_max_dry_unit_weight_finer, reported_corrected_max_dry_unit_weight)
    if water_system is None or density_system != water_system:
        return _bad(
            name,
            "critical",
            "Proctor unit weight and water unit weight are not in the same unit system",
            measured,
            expected,
        )
    corrected_density = d4718_corrected_max_dry_unit_weight(
        lab_max_dry_unit_weight_finer,
        percent_finer,
        percent_oversize,
        bulk_specific_gravity_oversize,
        water_unit_weight,
    )
    corrected_moisture = d4718_corrected_optimum_moisture_percent(
        lab_optimum_moisture_finer_percent,
        percent_finer,
        oversize_moisture_percent,
        percent_oversize,
    )
    measured["corrected_max_dry_unit_weight"] = corrected_density
    measured["corrected_optimum_moisture_percent"] = corrected_moisture
    density_error = abs(corrected_density - reported_corrected_max_dry_unit_weight)
    moisture_error = abs(corrected_moisture - reported_corrected_optimum_moisture_percent)
    if density_error > density_tolerance or moisture_error > moisture_tolerance:
        return _bad(
            name,
            "major",
            "reported corrected Proctor does not match ASTM D4718; the finer-fraction curve was likely used uncorrected",
            measured,
            expected,
        )
    return _ok(name, "reported Proctor matches the ASTM D4718 oversize correction", measured, expected)


def check_lift_thickness(
    compacted_thickness: float,
    maximum_thickness: float | None = None,
    unit: str = "in",
) -> CheckResult:
    name = "lift_thickness"
    token = unit.strip().lower()
    measured = {"compacted_thickness": compacted_thickness, "unit": unit, "maximum_thickness": maximum_thickness}
    if token in {"in", "inch", "inches"}:
        cap = MAX_COMPACTED_LIFT_IN if maximum_thickness is None else maximum_thickness
        if compacted_thickness > 48.0:
            return _bad(
                name,
                "critical",
                "thickness in inches is large enough to be a millimeter value entered in the wrong unit",
                measured,
                {"maximum_thickness_in": cap},
            )
        unit_name = "in"
    elif token in {"mm", "millimeter", "millimeters"}:
        cap = MAX_COMPACTED_LIFT_MM if maximum_thickness is None else maximum_thickness
        if 0.0 < compacted_thickness < 40.0:
            return _bad(
                name,
                "critical",
                "thickness in millimeters is small enough to be an inch value entered in the wrong unit",
                measured,
                {"maximum_thickness_mm": cap},
            )
        unit_name = "mm"
    else:
        return _bad(
            name,
            "critical",
            "lift thickness unit must be inches or millimeters",
            measured,
            {"allowed_units": "in or mm"},
        )
    expected = {"maximum_thickness": cap, "unit": unit_name}
    measured["maximum_thickness"] = cap
    if compacted_thickness <= 0.0:
        return _bad(name, "critical", "compacted lift thickness must be positive", measured, expected)
    if compacted_thickness <= cap + 1e-9:
        return _ok(name, f"compacted lift of {compacted_thickness:.2f} {unit_name} is within the {cap:.2f} {unit_name} maximum", measured, expected)
    return _bad(
        name,
        "major",
        f"compacted lift of {compacted_thickness:.2f} {unit_name} exceeds the {cap:.2f} {unit_name} maximum",
        measured,
        expected,
    )


def check_test_frequency(
    area_per_lift: float,
    number_of_tests: int,
    max_area_per_test: float = MAX_AREA_PER_TEST_FT2,
    unit: str = "ft2",
) -> CheckResult:
    name = "test_frequency"
    token = unit.strip().lower().replace("^", "").replace(" ", "")
    measured = {
        "area_per_lift": area_per_lift,
        "number_of_tests": number_of_tests,
        "max_area_per_test": max_area_per_test,
        "unit": unit,
    }
    if token in {"ft2", "sf", "sqft"}:
        system = "ft2"
        plausible = 500.0 <= max_area_per_test <= 20000.0
    elif token in {"m2", "sm", "sqm"}:
        system = "m2"
        plausible = 50.0 <= max_area_per_test <= 2000.0
    else:
        return _bad(name, "critical", "area unit must be ft2 or m2", measured, {"allowed_units": "ft2 or m2"})
    if not plausible:
        return _bad(
            name,
            "critical",
            f"maximum area per test is not a plausible {system} criterion and looks like the other unit system",
            measured,
            {"unit": system},
        )
    if isinstance(number_of_tests, bool) or not isinstance(number_of_tests, int) or number_of_tests < 1:
        return _bad(name, "critical", "each lift needs at least one in-place density test", measured, {"unit": system})
    if area_per_lift <= 0.0:
        return _bad(name, "critical", "lift area must be positive", measured, {"unit": system})
    coverage = area_per_lift / number_of_tests
    measured["area_per_test"] = coverage
    expected = {"max_area_per_test": max_area_per_test, "unit": system}
    if coverage <= max_area_per_test + 1e-6:
        return _ok(name, f"test frequency of {coverage:.2f} {system} per test meets the maximum", measured, expected)
    return _bad(
        name,
        "major",
        f"test frequency of {coverage:.2f} {system} per test exceeds the maximum of {max_area_per_test:.2f}",
        measured,
        expected,
    )


def check_wet_density_not_substituted(
    field_dry_unit_weight: float,
    field_wet_unit_weight: float,
    max_dry_unit_weight: float,
    minimum_percent: float = MINIMUM_RELATIVE_COMPACTION_PERCENT,
) -> CheckResult:
    name = "wet_density_substitution"
    measured: dict = {
        "field_dry_unit_weight": field_dry_unit_weight,
        "field_wet_unit_weight": field_wet_unit_weight,
        "max_dry_unit_weight": max_dry_unit_weight,
        "minimum_percent": minimum_percent,
    }
    expected = {
        "minimum_percent": minimum_percent,
        "requirement": "accept on dry unit weight, which must be below wet unit weight",
    }
    if min(field_dry_unit_weight, field_wet_unit_weight, max_dry_unit_weight) <= 0.0:
        return _bad(name, "critical", "dry, wet, and maximum unit weights must be positive", measured, expected)
    if _same_density_units(field_dry_unit_weight, field_wet_unit_weight, max_dry_unit_weight) is None:
        return _bad(
            name,
            "critical",
            "wet unit weight, dry unit weight, and Proctor maximum are not in the same unit band",
            measured,
            expected,
        )
    rc_dry = relative_compaction_percent(field_dry_unit_weight, max_dry_unit_weight)
    rc_wet = relative_compaction_percent(field_wet_unit_weight, max_dry_unit_weight)
    measured["relative_compaction_percent"] = rc_dry
    measured["misleading_wet_ratio_percent"] = rc_wet
    if rc_dry + 1e-6 < minimum_percent:
        return _bad(
            name,
            "major",
            f"dry-density relative compaction is {rc_dry:.2f}%, below {minimum_percent:.2f}%. The wet-density ratio of {rc_wet:.2f}% must not be used",
            measured,
            expected,
        )
    if field_dry_unit_weight >= field_wet_unit_weight:
        return _bad(
            name,
            "critical",
            "dry unit weight is not below wet unit weight, so the moisture content is zero or negative",
            measured,
            expected,
        )
    return _ok(name, "acceptance uses dry unit weight and does not substitute the wet-density ratio", measured, expected)


def check_individual_tests_not_averaged(
    relative_compaction_percents: list[float],
    minimum_percent: float = MINIMUM_RELATIVE_COMPACTION_PERCENT,
) -> CheckResult:
    name = "individual_tests_control"
    values = [float(value) for value in relative_compaction_percents]
    measured: dict = {"minimum_percent": minimum_percent, "count": len(values)}
    expected = {"minimum_percent": minimum_percent, "rule": "every test must pass; the average cannot waive a failure"}
    if len(values) == 0:
        return _bad(name, "critical", "a lift cannot be accepted without individual compaction tests", measured, expected)
    if _fractional_percent(values + [minimum_percent]):
        return _bad(
            name,
            "critical",
            "a relative compaction value looks like a decimal fraction, not a percent",
            measured,
            expected,
        )
    if any(value <= 0.0 or value > 120.0 for value in values):
        return _bad(name, "critical", "an individual relative compaction result is outside 0 to 120 percent", measured, expected)
    failing = [value for value in values if value + 1e-6 < minimum_percent]
    average = sum(values) / len(values)
    measured["average_percent"] = average
    measured["failing_count"] = len(failing)
    if failing:
        return _bad(
            name,
            "major",
            f"{len(failing)} individual test(s) are below {minimum_percent:.2f}% even though the average is {average:.2f}%",
            measured,
            expected,
        )
    return _ok(name, f"all {len(values)} tests meet {minimum_percent:.2f}% and the average is {average:.2f}%", measured, expected)


def _read_json(path: Path) -> tuple[dict | None, str]:
    if not path.is_file():
        return None, "missing"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None, "unreadable"
    if not isinstance(data, dict):
        return None, "not an object"
    return data, ""


def _check_final_message(final_message: str) -> CheckResult:
    name = "final_message"
    text = final_message.strip()
    lowered = text.lower()
    has_number = any(character.isdigit() for character in text)
    has_topic = (
        ("compact" in lowered)
        or ("proctor" in lowered)
        or bool(re.search(r"\baccept(?:ed|ance|s|ing)?\b", lowered))
    )
    measured = {"length": len(text), "has_number": has_number, "has_topic": has_topic}
    expected = {"required": True, "must_include": "a number and an acceptance, compaction, or Proctor conclusion"}
    if len(text) >= 12 and has_number and has_topic:
        return _ok(name, "final message states a numeric compaction acceptance conclusion", measured, expected)
    return _bad(
        name,
        "critical",
        "final message must state the acceptance conclusion and a compaction number",
        measured,
        expected,
    )


def _check_deliverable_dir(root: Path, spec: str) -> CheckResult:
    name = f"deliverable:{spec}"
    relative = spec.strip().strip("/")
    path = root / relative
    measured = {"path": relative, "exists": path.is_dir()}
    expected = {"exists": True, "nonempty": True}
    if not path.is_dir():
        return _bad(name, "critical", f"missing deliverable directory {spec}", measured, expected)
    nonempty = any(path.iterdir())
    measured["nonempty"] = nonempty
    if not nonempty:
        return _bad(name, "critical", f"deliverable directory {spec} is empty", measured, expected)
    return _ok(name, f"deliverable directory {spec} is present and not empty", measured, expected)


def _check_manifest(path: Path) -> CheckResult:
    name = "manifest"
    expected = {"task_id": TASK_SPEC["id"]}
    data, error = _read_json(path)
    if error:
        return _bad(name, "critical", f"manifest is {error}", {"path": path.name}, expected)
    task_id = data.get("task_id") if data is not None else None
    if task_id != TASK_SPEC["id"]:
        return _bad(name, "critical", "manifest task_id must be fill-compaction-acceptance", {"task_id": str(task_id)}, expected)
    return _ok(name, "manifest identifies fill-compaction-acceptance", {"task_id": task_id}, expected)


def _check_report(path: Path) -> CheckResult:
    name = "compaction_report"
    expected = {
        "proctor_method": "ASTM D1557",
        "minimum_percent": MINIMUM_RELATIVE_COMPACTION_PERCENT,
        "moisture_window_percent": MOISTURE_WINDOW_PERCENT,
    }
    data, error = _read_json(path)
    if error:
        return _bad(name, "critical", f"compaction report is {error}", {"path": path.name}, expected)
    assert data is not None
    missing = [key for key in _REQUIRED_REPORT_FIELDS if key not in data]
    if missing:
        return _bad(
            name,
            "critical",
            "compaction report is missing required numbers",
            {"missing": ",".join(missing)},
            expected,
        )
    numbers: dict = {}
    for key in _NUMERIC_REPORT_FIELDS:
        value = _finite_number(data[key])
        if value is None:
            return _bad(name, "critical", f"compaction report field {key} is not a finite number", {}, expected)
        numbers[key] = value
    method = data["proctor_method"]
    method_text = method.strip() if isinstance(method, str) else ""
    if (not re.match(r"^ASTM\s+D1557\b", method_text)) or bool(re.search(r"\bD\s*698\b", method_text, re.IGNORECASE)):
        found = method_text if isinstance(method, str) else type(method).__name__
        return _bad(
            name,
            "critical",
            f"structural slab fill requires ASTM D1557 modified Proctor, found {found}",
            {"proctor_method": found},
            expected,
        )
    field = numbers["field_dry_unit_weight"]
    maximum = numbers["max_dry_unit_weight"]
    field_moisture = numbers["field_moisture_percent"]
    optimum = numbers["optimum_moisture_percent"]
    reported = numbers["relative_compaction_percent"]
    if _fractional_percent([field_moisture, optimum, reported]):
        return _bad(
            name,
            "critical",
            "report water content or relative compaction uses a decimal fraction instead of percent",
            numbers,
            expected,
        )
    if _same_density_units(field, maximum) is None:
        return _bad(name, "critical", "report dry unit weights are not in the same recognized unit band", numbers, expected)
    if not 1.0 <= field_moisture <= 40.0 or not 1.0 <= optimum <= 40.0:
        return _bad(name, "critical", "report water content is outside the 1 to 40 percent soil range", numbers, expected)
    if abs(field_moisture - optimum) > MOISTURE_WINDOW_PERCENT + 1e-9:
        return _bad(name, "major", "field moisture is outside the optimum plus or minus 2 percent window", numbers, expected)
    recomputed = relative_compaction_percent(field, maximum)
    numbers["recomputed_percent"] = recomputed
    if abs(recomputed - reported) > 0.2:
        return _bad(
            name,
            "critical",
            "reported relative compaction does not match the dry-unit-weight ratio",
            numbers,
            expected,
        )
    if recomputed + 1e-6 < MINIMUM_RELATIVE_COMPACTION_PERCENT:
        return _bad(
            name,
            "major",
            f"relative compaction {recomputed:.2f}% is below the minimum {MINIMUM_RELATIVE_COMPACTION_PERCENT:.2f}% of ASTM D1557",
            numbers,
            expected,
        )
    if recomputed > 110.0:
        return _bad(
            name,
            "critical",
            "relative compaction exceeds 110%, which indicates a bad Proctor reference",
            numbers,
            expected,
        )
    if "field_wet_unit_weight" in data:
        wet = _finite_number(data.get("field_wet_unit_weight"))
        if wet is None:
            return _bad(name, "critical", "compaction report field field_wet_unit_weight is not a finite number", numbers, expected)
        numbers["field_wet_unit_weight"] = wet
        wet_gate = check_wet_density_not_substituted(field, wet, maximum)
        if not wet_gate.passed:
            return wet_gate
        dry_gate = check_field_dry_unit_weight(wet, field_moisture, field)
        if not dry_gate.passed:
            return dry_gate
    band_water_defaults = {"pcf": WATER_PCF, "kN/m3": WATER_KN_M3, "Mg/m3": WATER_MG_M3}
    field_band = density_unit_band(field)
    if "water_unit_weight" in data:
        water_unit_weight = _finite_number(data.get("water_unit_weight"))
        if water_unit_weight is None:
            return _bad(name, "critical", "compaction report field water_unit_weight is not a finite number", numbers, expected)
    else:
        water_unit_weight = band_water_defaults.get(field_band)
    if "specific_gravity" in data:
        specific_gravity = _finite_number(data.get("specific_gravity"))
        if specific_gravity is None or water_unit_weight is None:
            return _bad(name, "critical", "compaction report field specific_gravity is not a finite number", numbers, expected)
        zav_gate = check_zero_air_voids(field, field_moisture, specific_gravity, water_unit_weight)
        if not zav_gate.passed:
            return zav_gate
    elif water_unit_weight is not None:
        if _water_unit_system(water_unit_weight) != field_band:
            return _bad(name, "critical", "dry unit weight and water unit weight are not in the same unit system", numbers, expected)
        zav_upper = zero_air_voids_dry_unit_weight(field_moisture, 2.90, water_unit_weight)
        if field > zav_upper * (1.0 + 1.0e-4) + 1.0e-6:
            return _bad(
                name,
                "critical",
                "field dry unit weight exceeds the zero-air-voids density even at Gs=2.90 and is physically impossible",
                numbers,
                expected,
            )
    if "relative_compaction_tests" in data:
        tests = data.get("relative_compaction_tests")
        if not isinstance(tests, list) or len(tests) == 0:
            return _bad(name, "critical", "relative_compaction_tests must be a non-empty list of finite percents", numbers, expected)
        individuals: list[float] = []
        for item in tests:
            val = _finite_number(item)
            if val is None:
                return _bad(name, "critical", "relative_compaction_tests must contain only finite percents", numbers, expected)
            individuals.append(val)
        individual_gate = check_individual_tests_not_averaged(individuals)
        if not individual_gate.passed:
            return individual_gate
    return _ok(name, "compaction report meets ASTM D1557 percent and moisture limits", numbers, expected)


def _check_zip(path: Path) -> CheckResult:
    name = "package_archive"
    expected = {"nonempty": True, "readable": True}
    if not path.is_file():
        return _bad(name, "critical", "compaction archive is missing", {"path": path.name}, expected)
    try:
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            if not members:
                return _bad(name, "critical", "compaction archive is empty", {"members": 0}, expected)
            readable = 0
            for member in members:
                if member.file_size > 0:
                    archive.read(member.filename)
                    readable += 1
            if readable == 0:
                return _bad(name, "critical", "compaction archive is empty", {"members": len(members)}, expected)
    except zipfile.BadZipFile:
        return _bad(name, "critical", "compaction archive is corrupt", {"path": path.name}, expected)
    return _ok(name, "compaction archive opens and contains a non-empty member", {"path": path.name}, expected)


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict:
    """Verify the PLE deliverable tree, report numbers, and acceptance archive."""
    root = Path(root_dir)
    results = [
        _check_final_message(final_message),
        _check_deliverable_dir(root, "/filesystem/"),
        _check_deliverable_dir(root, "/app/output/"),
        _check_deliverable_dir(root, "/app/tools/.apps_data/"),
        _check_manifest(root / "app" / "tools" / ".apps_data" / MANIFEST_FILENAME),
        _check_report(root / "app" / "output" / REPORT_FILENAME),
        _check_zip(root / "app" / "output" / PACKAGE_FILENAME),
    ]
    checks = [result.as_dict() for result in results]
    blocking = [f"{result.name}: {result.message}" for result in results if not result.passed]
    passed_count = sum(1 for result in results if result.passed)
    score = 100.0 * passed_count / len(results)
    return {
        "passed": not blocking,
        "score_estimate": score,
        "checks": checks,
        "blocking_errors": blocking,
    }
