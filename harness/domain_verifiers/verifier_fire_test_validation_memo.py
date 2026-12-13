# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic checks for a fire-resistance simulation validation memo.

Furnace knots follow the canonical ASTM E119 / UL 263 control points in degrees
Fahrenheit. Unexposed-surface limits are the ASTM E119 temperature-transmission
criteria. Unprotected carbon-steel heating and critical temperature follow
EN 1993-1-2 in SI units.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import zipfile
from typing import Sequence

TASK_SPEC = {
    "id": "fire-test-validation-memo",
    "title": "Validation memo for a fire-resistance simulation against its test",
    "domain": "Mechanical engineering",
    "grading": "rubric",
    "deliverables": ["/app/files/"],
    "governing_standards": [
        "ASTM E119",
        "UL 263",
        "IBC 2021 Section 703",
        "NFPA 251",
        "ISO 834-1",
        "EN 1991-1-2",
        "EN 1993-1-2",
    ],
    "fatal_traps": [
        "Pasting the ISO 834 Celsius furnace expression 20+345*log10(8t+1) into a Fahrenheit report",
        "Applying the 250 F / 325 F unexposed-surface rise limits as if they were Celsius, or the reverse (139 C / 181 C used as Fahrenheit)",
        "Treating absolute thermocouple temperature as temperature rise above the initial unexposed temperature",
        "Using the EN 1993-1-2 uniform-temperature critical-steel formula outside 0.22 <= mu0 <= 0.80",
        "Holding the 10% furnace-area tolerance for tests longer than 60 min instead of 7.5% to 120 min and 5% beyond",
        "Advancing unprotected-steel heating with a time step greater than 5 s or a shadow factor k_sh greater than 1",
        "Mixing Celsius simulation output with Fahrenheit test traces before RMSE or peak-error acceptance",
        "Rounding a fire-resistance rating up to the next standard period (30/45/60/90/120/180/240/360/480 min) past the time criteria were actually maintained",
    ],
}

# Canonical textbook/SFPE control points of the ASTM E119 standard curve (deg F).
ASTM_E119_CURVE_F = (
    (0.0, 68.0),
    (5.0, 1000.0),
    (10.0, 1300.0),
    (30.0, 1550.0),
    (60.0, 1700.0),
    (120.0, 1850.0),
    (240.0, 2000.0),
    (480.0, 2300.0),
)

AVG_RISE_LIMIT_F = 250.0
MAX_RISE_LIMIT_F = 325.0
AVG_RISE_LIMIT_C = 139.0
MAX_RISE_LIMIT_C = 181.0

RHO_STEEL_KG_M3 = 7850.0
STEFAN_BOLTZMANN_W_M2_K4 = 5.670374419e-8
STANDARD_RATINGS_MIN = (30, 45, 60, 90, 120, 180, 240, 360, 480)
REQUIRED_MEMO_PHRASES = ("astm e119", "unexposed", "simulation", "rating")


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: float | None
    expected: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def _fail(name: str, message: str, measured: float | None, expected: float | None) -> CheckResult:
    return CheckResult(name, False, "blocking", message, measured, expected)


def _ok(name: str, message: str, measured: float | None, expected: float | None) -> CheckResult:
    return CheckResult(name, True, "info", message, measured, expected)


def astm_e119_furnace_temperature_f(t_min: float) -> float:
    """Piecewise-linear ASTM E119 furnace temperature in degrees Fahrenheit."""
    if not math.isfinite(t_min) or t_min < 0.0 or t_min > 480.0:
        raise ValueError("t_min outside tabulated ASTM E119 curve 0..480 min")
    points = ASTM_E119_CURVE_F
    for (t0, temp0), (t1, temp1) in zip(points, points[1:]):
        if t_min <= t1:
            span = t1 - t0
            frac = 0.0 if span == 0.0 else (t_min - t0) / span
            return temp0 + frac * (temp1 - temp0)
    return points[-1][1]


def astm_e119_furnace_temperature_c(t_min: float) -> float:
    """ASTM E119 furnace temperature converted to degrees Celsius."""
    return (astm_e119_furnace_temperature_f(t_min) - 32.0) * 5.0 / 9.0


def standard_furnace_area_f_min(t_end_min: float) -> float:
    """Trapezoidal area under the piecewise-linear ASTM E119 curve, deg F * min."""
    if not math.isfinite(t_end_min) or t_end_min <= 0.0 or t_end_min > 480.0:
        raise ValueError("duration outside (0, 480] min")
    knots = [0.0]
    for t_knot, _temp in ASTM_E119_CURVE_F[1:]:
        if t_knot < t_end_min:
            knots.append(t_knot)
        else:
            break
    if knots[-1] != t_end_min:
        knots.append(t_end_min)
    area = 0.0
    for left, right in zip(knots, knots[1:]):
        temp_left = astm_e119_furnace_temperature_f(left)
        temp_right = astm_e119_furnace_temperature_f(right)
        area += 0.5 * (temp_left + temp_right) * (right - left)
    return area


def furnace_area_tolerance(duration_min: float) -> float:
    """ASTM E119 furnace-control area tolerance as a fraction.

    10% for durations through 60 min, 7.5% through 120 min, 5% thereafter.
    """
    if not math.isfinite(duration_min) or duration_min <= 0.0:
        raise ValueError("duration must be positive")
    if duration_min <= 60.0:
        return 0.10
    if duration_min <= 120.0:
        return 0.075
    return 0.05


def check_furnace_area_compliance(duration_min: float, area_actual_f_min: float) -> CheckResult:
    """Relative area under the measured/controlled furnace curve versus ASTM E119."""
    name = "furnace_area_compliance"
    if not math.isfinite(area_actual_f_min):
        return _fail(name, "actual furnace area must be finite", None, None)
    try:
        standard = standard_furnace_area_f_min(duration_min)
        tolerance = furnace_area_tolerance(duration_min)
    except ValueError as exc:
        return _fail(name, str(exc), None, None)
    deviation = abs(area_actual_f_min - standard)
    allowed = tolerance * standard
    rel = deviation / standard
    passed = deviation <= allowed * (1.0 + 1e-9) + 1e-6
    message = (
        f"relative area deviation {rel:.6f} versus ASTM E119 tolerance {tolerance:.3f} "
        f"at {duration_min} min (areas in deg F * min)"
    )
    if passed:
        return _ok(name, message, rel, tolerance)
    return _fail(name, message, rel, tolerance)


def check_furnace_temperature_report(t_min: float, reported_f: float, abs_tol_f: float = 15.0) -> CheckResult:
    """Accept a reported furnace temperature only if it matches ASTM E119 in deg F.

    Flags the trap of reporting the ISO 834 Celsius value as if it were deg F.
    ISO 834-1: T_C = 20 + 345*log10(8*t_min + 1).
    """
    name = "furnace_temperature_report"
    if not math.isfinite(reported_f):
        return _fail(name, "reported furnace temperature must be finite", None, None)
    try:
        astm_f = astm_e119_furnace_temperature_f(t_min)
    except ValueError as exc:
        return _fail(name, str(exc), reported_f, None)
    iso_c_mislabeled = 20.0 + 345.0 * math.log10(8.0 * t_min + 1.0)
    if abs(reported_f - iso_c_mislabeled) <= abs_tol_f and abs(iso_c_mislabeled - astm_f) > 40.0:
        return _fail(
            name,
            "ISO 834 Celsius furnace value appears to have been reported as degrees Fahrenheit",
            reported_f,
            astm_f,
        )
    if abs(reported_f - astm_f) <= abs_tol_f:
        return _ok(name, f"reported furnace temperature matches ASTM E119 at {t_min} min", reported_f, astm_f)
    return _fail(name, f"reported furnace temperature is off the ASTM E119 curve at {t_min} min", reported_f, astm_f)


def check_unexposed_surface(initial: float, average: float, maximum: float, unit: str = "F") -> CheckResult:
    """ASTM E119 unexposed-surface temperature-rise criteria.

    Fahrenheit limits: average rise 250 F, single-point rise 325 F.
    Celsius limits stated by ASTM: average rise 139 C, single-point rise 181 C.
    Temperatures are absolute sensor readings; rises are computed here.
    """
    name = "unexposed_surface"
    if not (math.isfinite(initial) and math.isfinite(average) and math.isfinite(maximum)):
        return _fail(name, "unexposed surface temperatures must be finite", None, None)
    unit_n = unit.strip().upper().replace("°", "")
    if unit_n not in {"F", "C"}:
        return _fail(name, "unit must be F or C", None, None)
    rise_avg = average - initial
    rise_max = maximum - initial
    if rise_avg < -1e-9 or rise_max < -1e-9:
        return _fail(name, "unexposed temperature fell below the initial reading; check units or sensors", rise_avg, 0.0)
    if maximum + 1e-9 < average:
        return _fail(name, "maximum single-point temperature is below the reported average", maximum, average)
    if unit_n == "F":
        limit_avg, limit_max = AVG_RISE_LIMIT_F, MAX_RISE_LIMIT_F
    else:
        limit_avg, limit_max = AVG_RISE_LIMIT_C, MAX_RISE_LIMIT_C
    message = (
        f"rises average={rise_avg:.4f} max={rise_max:.4f} deg {unit_n}; "
        f"limits {limit_avg:.0f} and {limit_max:.0f}"
    )
    passed = rise_avg <= limit_avg + 1e-9 and rise_max <= limit_max + 1e-9
    if passed:
        return _ok(name, message, rise_max, limit_max)
    return _fail(name, message, rise_max, limit_max)


def check_reported_limit_units(reported_limit: float, unit: str, which: str = "average") -> CheckResult:
    """Reject a rise limit copied from the other temperature unit."""
    name = "reported_limit_units"
    if not math.isfinite(reported_limit):
        return _fail(name, "reported rise limit must be finite", None, None)
    unit_n = unit.strip().upper().replace("°", "")
    which_n = which.strip().lower()
    table = {
        ("average", "F"): (AVG_RISE_LIMIT_F, AVG_RISE_LIMIT_C),
        ("average", "C"): (AVG_RISE_LIMIT_C, AVG_RISE_LIMIT_F),
        ("maximum", "F"): (MAX_RISE_LIMIT_F, MAX_RISE_LIMIT_C),
        ("maximum", "C"): (MAX_RISE_LIMIT_C, MAX_RISE_LIMIT_F),
    }
    key = (which_n, unit_n)
    if key not in table:
        return _fail(name, "which must be average or maximum and unit must be F or C", reported_limit, None)
    correct, foreign = table[key]
    matches_correct = abs(reported_limit - correct) <= 0.5
    matches_foreign = abs(reported_limit - foreign) <= 0.5
    message = f"{which_n} rise limit {reported_limit} deg {unit_n}; code value is {correct}"
    if matches_correct and not matches_foreign:
        return _ok(name, message, reported_limit, correct)
    if matches_foreign:
        return _fail(name, "rise limit belongs to the other temperature unit: " + message, reported_limit, correct)
    return _fail(name, "rise limit is not the ASTM E119 value: " + message, reported_limit, correct)


def specific_heat_steel_j_per_kgk(theta_c: float) -> float:
    """EN 1993-1-2 specific heat of carbon steel for 20 C <= theta < 600 C, J/(kg*K)."""
    if not math.isfinite(theta_c) or theta_c < 20.0 or theta_c >= 600.0:
        raise ValueError("specific-heat branch implemented only for 20 <= theta_C < 600")
    return 425.0 + 0.773 * theta_c - 0.00169 * theta_c**2 + 0.00000222 * theta_c**3


def check_steel_temperature_increment(
    theta_c: float,
    section_factor_per_m: float,
    h_net_w_m2: float,
    dt_s: float,
    k_sh: float = 1.0,
) -> CheckResult:
    """One EN 1993-1-2 unprotected-steel temperature step, result in kelvin.

    delta_theta = k_sh * (Am/V) / (c_a * rho_a) * h_net * dt
    with rho_a = 7850 kg/m3, Am/V in 1/m, h_net in W/m2, dt in seconds.
    Unprotected members require dt <= 5 s and 0 < k_sh <= 1.
    """
    name = "steel_temperature_increment"
    if not (0.0 < k_sh <= 1.0):
        return _fail(name, "shadow factor k_sh must satisfy 0 < k_sh <= 1", k_sh, 1.0)
    if not math.isfinite(section_factor_per_m) or section_factor_per_m <= 0.0:
        return _fail(name, "section factor Am/V must be finite and positive, 1/m", None, None)
    if not (0.0 < dt_s <= 5.0):
        return _fail(name, "unprotected-steel time step must be in (0, 5] seconds", None, 5.0)
    if not math.isfinite(h_net_w_m2) or h_net_w_m2 < 0.0:
        return _fail(name, "net heat flux must be finite and >= 0 W/m2", None, 0.0)
    try:
        specific_heat = specific_heat_steel_j_per_kgk(theta_c)
    except ValueError as exc:
        return _fail(name, str(exc), theta_c, None)
    delta = k_sh / (specific_heat * RHO_STEEL_KG_M3) * section_factor_per_m * h_net_w_m2 * dt_s
    if not math.isfinite(delta):
        return _fail(name, "steel temperature increment is not finite", None, None)
    message = (
        f"delta T = {delta:.6f} K at theta={theta_c} C, Am/V={section_factor_per_m} 1/m, "
        f"h_net={h_net_w_m2} W/m2, dt={dt_s} s, k_sh={k_sh}"
    )
    return _ok(name, message, delta, delta)


def critical_steel_temperature_c(mu0: float) -> float:
    """EN 1993-1-2 uniform-temperature critical steel temperature, degrees Celsius.

    theta_cr = 39.19 * ln(1 / (0.9674 * mu0**3.833) - 1) + 482
    Applicable for utilization 0.22 <= mu0 <= 0.80.
    """
    if not (0.22 <= mu0 <= 0.80):
        raise ValueError("critical-temperature formula applicable only for 0.22 <= mu0 <= 0.80")
    inner = 1.0 / (0.9674 * mu0**3.833) - 1.0
    if inner <= 0.0:
        raise ValueError("logarithm argument is non-positive")
    return 39.19 * math.log(inner) + 482.0


def check_critical_steel_temperature(mu0: float, reported_c: float | None = None, abs_tol_c: float = 1.0) -> CheckResult:
    name = "critical_steel_temperature"
    try:
        expected = critical_steel_temperature_c(mu0)
    except ValueError as exc:
        return _fail(name, str(exc), mu0, None)
    if reported_c is None:
        return _ok(name, f"critical temperature {expected:.4f} C at mu0={mu0}", expected, expected)
    if not math.isfinite(reported_c):
        return _fail(name, "reported critical temperature must be finite", None, expected)
    passed = abs(reported_c - expected) <= abs_tol_c
    message = f"reported {reported_c:.4f} C versus EN 1993-1-2 {expected:.4f} C at mu0={mu0}"
    if passed:
        return _ok(name, message, reported_c, expected)
    return _fail(name, message, reported_c, expected)


def check_sim_vs_test(
    sim_c: Sequence[float],
    test_c: Sequence[float],
    max_abs_limit_k: float = 50.0,
    rmse_limit_k: float = 30.0,
) -> CheckResult:
    """Validation gate: both series in degrees Celsius.

    Pass when max |T_sim - T_test| <= 50 K and RMSE <= 30 K.
    A large offset with one series in a typical Fahrenheit range is a unit trap.
    """
    name = "sim_vs_test"
    if len(sim_c) == 0 or len(sim_c) != len(test_c):
        return _fail(name, "simulation and test temperature series must be non-empty and the same length", None, None)
    try:
        sim_vals = [float(v) for v in sim_c]
        test_vals = [float(v) for v in test_c]
    except (TypeError, ValueError):
        return _fail(name, "temperature series must contain numbers", None, None)
    if not all(math.isfinite(v) for v in (*sim_vals, *test_vals)):
        return _fail(name, "temperature series must be finite", None, None)
    errors = [a - b for a, b in zip(sim_vals, test_vals)]
    max_abs = max(abs(err) for err in errors)
    rmse = math.sqrt(sum(err * err for err in errors) / len(errors))
    sim_mean = sum(sim_vals) / len(sim_vals)
    test_mean = sum(test_vals) / len(test_vals)
    if abs(sim_mean - test_mean) > 200.0 and min(sim_mean, test_mean) < 200.0 and max(sim_mean, test_mean) > 400.0:
        return _fail(
            name,
            "temperature series look like mixed Fahrenheit and Celsius; RMSE is not meaningful",
            rmse,
            rmse_limit_k,
        )
    message = f"max |error|={max_abs:.4f} K, RMSE={rmse:.4f} K; limits {max_abs_limit_k} K and {rmse_limit_k} K"
    passed = max_abs <= max_abs_limit_k + 1e-9 and rmse <= rmse_limit_k + 1e-9
    if passed:
        return _ok(name, message, rmse, rmse_limit_k)
    return _fail(name, message, rmse, rmse_limit_k)


def nominal_rating_min(minutes_sustained: float) -> float:
    """Greatest standard fire-resistance period not exceeding demonstrated endurance."""
    if not math.isfinite(minutes_sustained) or minutes_sustained < 0.0:
        raise ValueError("endurance must be finite and non-negative")
    earned = 0.0
    for period in STANDARD_RATINGS_MIN:
        if minutes_sustained + 1e-9 >= period:
            earned = float(period)
    return earned


def check_rating_claim(minutes_sustained: float, claimed_rating_min: float) -> CheckResult:
    name = "rating_claim"
    if not math.isfinite(claimed_rating_min):
        return _fail(name, "claimed rating must be finite", None, None)
    try:
        expected = nominal_rating_min(minutes_sustained)
    except ValueError as exc:
        return _fail(name, str(exc), claimed_rating_min, None)
    message = f"claimed {claimed_rating_min} min from {minutes_sustained} min sustained; highest standard period is {expected} min"
    if abs(claimed_rating_min - expected) <= 1e-6:
        return _ok(name, message, claimed_rating_min, expected)
    return _fail(name, message, claimed_rating_min, expected)


def radiative_heat_flux_w_m2(gas_c: float, surface_c: float, emissivity: float) -> float:
    """Gray-body net radiation q = epsilon * sigma * (T_g^4 - T_s^4), W/m2, temperatures Celsius."""
    if not (0.0 < emissivity <= 1.0):
        raise ValueError("emissivity must satisfy 0 < epsilon <= 1")
    if not (math.isfinite(gas_c) and math.isfinite(surface_c)):
        raise ValueError("temperatures must be finite")
    gas_k = gas_c + 273.15
    surface_k = surface_c + 273.15
    if gas_k < 0.0 or surface_k < 0.0:
        raise ValueError("absolute temperature cannot be negative")
    return emissivity * STEFAN_BOLTZMANN_W_M2_K4 * (gas_k**4 - surface_k**4)


def check_radiative_flux(gas_c: float, surface_c: float, emissivity: float, reported_w_m2: float) -> CheckResult:
    name = "radiative_flux"
    if not math.isfinite(reported_w_m2):
        return _fail(name, "reported radiative flux must be finite", None, None)
    try:
        expected = radiative_heat_flux_w_m2(gas_c, surface_c, emissivity)
    except ValueError as exc:
        return _fail(name, str(exc), reported_w_m2, None)
    tolerance = max(1.0, 0.01 * abs(expected))
    message = f"reported {reported_w_m2:.3f} W/m2 versus sigma*epsilon*(Tg^4-Ts^4) = {expected:.3f} W/m2"
    if abs(reported_w_m2 - expected) <= tolerance:
        return _ok(name, message, reported_w_m2, expected)
    return _fail(name, message, reported_w_m2, expected)


def _has_digit(text: str) -> bool:
    return any(ch.isdigit() for ch in text)


def _count_numbers(text: str) -> int:
    count = 0
    for token in text.replace(",", " ").split():
        cleaned = token.strip("()[]{}:;%°")
        if not cleaned:
            continue
        try:
            value = float(cleaned)
        except ValueError:
            continue
        if math.isfinite(value):
            count += 1
    return count


def _memo_problems(text: str) -> list[str]:
    lowered = text.lower()
    missing = [phrase for phrase in REQUIRED_MEMO_PHRASES if phrase not in lowered]
    if _count_numbers(text) < 3:
        missing.append("at least three quantitative values")
    return missing


def _inspect_zip(path: Path, blocking: list[str]) -> None:
    if path.suffix.lower() != ".zip" and not zipfile.is_zipfile(path):
        return
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            bad = archive.testzip()
            if bad is not None or len(names) == 0:
                blocking.append(f"empty or corrupt archive member in {path.name}")
    except (zipfile.BadZipFile, OSError):
        blocking.append(f"corrupt zip archive: {path.name}")


def _finite_number(value: object) -> float:
    if isinstance(value, bool):
        raise TypeError("boolean metric")
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number):
        raise ValueError("non-finite metric")
    return number


def _metric_checks(data: dict) -> list[CheckResult]:
    required = (
        "duration_min",
        "furnace_area_actual_F_min",
        "initial_unexposed_F",
        "average_unexposed_F",
        "max_unexposed_F",
        "sim_temps_C",
        "test_temps_C",
    )
    missing = [key for key in required if key not in data]
    if missing:
        return [_fail("validation_metrics", "missing keys: " + ", ".join(missing), None, None)]
    sim_raw = data["sim_temps_C"]
    test_raw = data["test_temps_C"]
    if (
        not isinstance(sim_raw, Sequence)
        or isinstance(sim_raw, (str, bytes))
        or not isinstance(test_raw, Sequence)
        or isinstance(test_raw, (str, bytes))
    ):
        return [_fail("validation_metrics", "temperature series must be JSON arrays", None, None)]
    try:
        duration = _finite_number(data["duration_min"])
        area = _finite_number(data["furnace_area_actual_F_min"])
        initial = _finite_number(data["initial_unexposed_F"])
        average = _finite_number(data["average_unexposed_F"])
        maximum = _finite_number(data["max_unexposed_F"])
        sim = [_finite_number(v) for v in sim_raw]
        test = [_finite_number(v) for v in test_raw]
        t_report = _finite_number(data["furnace_report_t_min"]) if "furnace_report_t_min" in data else None
        furnace_f = _finite_number(data["furnace_report_F"]) if "furnace_report_F" in data else None
        avg_limit = _finite_number(data["average_rise_limit_F"]) if "average_rise_limit_F" in data else None
        max_limit = _finite_number(data["max_rise_limit_F"]) if "max_rise_limit_F" in data else None
        sustained = _finite_number(data["minutes_sustained"]) if "minutes_sustained" in data else None
        claimed = _finite_number(data["claimed_rating_min"]) if "claimed_rating_min" in data else None
    except (TypeError, ValueError):
        return [_fail("validation_metrics", "metrics must be finite numbers", None, None)]
    results = [
        check_furnace_area_compliance(duration, area),
        check_unexposed_surface(initial, average, maximum, "F"),
        check_sim_vs_test(sim, test),
    ]
    if t_report is not None and furnace_f is not None:
        results.append(check_furnace_temperature_report(t_report, furnace_f))
    if avg_limit is not None:
        results.append(check_reported_limit_units(avg_limit, "F", "average"))
    if max_limit is not None:
        results.append(check_reported_limit_units(max_limit, "F", "maximum"))
    if sustained is not None and claimed is not None:
        results.append(check_rating_claim(sustained, claimed))
    return results


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict:
    """Verify /app/files/ under root_dir, including memo content and optional metrics JSON."""
    root = Path(root_dir)
    blocking: list[str] = []
    checks: list[CheckResult] = []
    target = root / "app" / "files"
    if not target.is_dir():
        blocking.append("missing deliverable directory /app/files/")
        return {
            "passed": False,
            "score_estimate": 0.0,
            "checks": [item.to_dict() for item in checks],
            "blocking_errors": blocking,
        }
    files = [path for path in target.rglob("*") if path.is_file()]
    if not files:
        blocking.append("deliverable directory /app/files/ is empty")
    for path in files:
        _inspect_zip(path, blocking)
    memos = [path for path in files if path.suffix.lower() in {".md", ".txt"} and "memo" in path.name.lower()]
    if not memos:
        blocking.append("validation memo (.md or .txt with 'memo' in the file name) is missing")
    else:
        text = memos[0].read_text(encoding="utf-8", errors="replace")
        if not text.strip():
            blocking.append("validation memo is empty")
        elif "\x00" in text:
            blocking.append("validation memo contains null bytes")
        else:
            problems = _memo_problems(text)
            if problems:
                blocking.append("validation memo missing " + "; ".join(problems))
            else:
                checks.append(_ok("validation_memo", "memo contains required fire-test sections and numbers", float(_count_numbers(text)), 3.0))
    metrics_path = target / "validation_metrics.json"
    if metrics_path.is_file():
        try:
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            blocking.append("validation_metrics.json is not valid JSON")
            payload = None
        if isinstance(payload, dict):
            for result in _metric_checks(payload):
                checks.append(result)
                if not result.passed:
                    blocking.append(result.name + ": " + result.message)
        elif payload is not None:
            blocking.append("validation_metrics.json must be an object")
    if not str(final_message).strip():
        blocking.append("final_message is empty")
    elif not _has_digit(str(final_message)):
        blocking.append("final_message lacks a quantitative conclusion")
    else:
        checks.append(_ok("final_message", "final message includes a numeric conclusion", 1.0, 1.0))
    passed = len(blocking) == 0
    score = 100.0 if passed else max(0.0, 100.0 - 20.0 * len(blocking))
    return {
        "passed": passed,
        "score_estimate": score,
        "checks": [item.to_dict() for item in checks],
        "blocking_errors": blocking,
    }
