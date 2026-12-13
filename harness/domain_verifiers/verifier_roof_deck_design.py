# Copyright 2026 WhiteMagic Contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic roof-deck verification for gravity and lateral loads.

US customary units throughout, on a 1-ft-wide deck strip unless noted:
  area load: psf (lb/ft^2); 1 ksf = 1000 psf
  span for flexure: feet
  moment: lb-in per foot of width
  deflection: inches, with w in lb/in, L in inches, E in psi, I in in^4 per foot
  diaphragm shear: lb/ft (plf); chord force: lb

Flexure ASD uses AISI S100 Omega_b = 1.67 for yielding.
Simply supported uniform load: M = w L^2 / 8.
Live-load deflection: delta = 5 w L^4 / (384 E I), limit L/240 (IBC Table 1604.3).
Diaphragm modeled as a uniformly loaded simple deep beam:
  unit shear v = V_reaction / depth
  M_max = V_reaction * span / 4
  chord force T = M_max / depth = V_reaction * span / (4 * depth)
Net uplift (ASD-style): demand = max(0, uplift_06W - 0.6 * dead).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import io
import json

from harness.xlsx_utils import extract_xlsx_sheets as _shared_extract_xlsx_sheets
import math
import posixpath
import re
import zipfile
from pathlib import Path
from typing import Any, Optional

TASK_SPEC = {
    "id": "roof-deck-design",
    "title": "Roof deck design for gravity and lateral loads",
    "domain": "Structural engineering",
    "grading": "checks",
    "deliverables": [
        "/filesystem/final_batch4__structural_task7_roof_deck_design__blind/output/submission.zip"
    ],
    "governing_standards": [
        "ASCE/SEI 7-22 Minimum Design Loads and Associated Criteria",
        "IBC 2021 Table 1604.3 deflection limits",
        "AISI S100-16 (2020) w/S2 North American Specification for the Design of Cold-Formed Steel Structural Members",
        "SDI Roof Deck Design Manual (RDDM)",
        "SDI Diaphragm Design Manual (DDM04)",
        "ASTM A653/A653M steel sheet, zinc-coated (galvanized)",
    ],
    "fatal_traps": [
        "Comparing an LRFD factored moment or an AISI phi of 0.90 against an ASD allowable, or using phi as if it were the ASD safety factor Omega_b = 1.67",
        "Entering a span in inches into the feet-based wL^2/8 moment equation, or a span in feet into the inch-pound deflection equation 5wL^4/384EI",
        "Treating ksf or psi as psf, so a 35 ksf entry is read as a roof pressure two orders of magnitude too large, or a diaphragm plf shear is mixed with gravity psf",
        "Using a single-rib moment of inertia or section modulus instead of the published per-foot-of-width bare-deck property",
        "Computing the chord force as T = V, or using the building length in place of the chord-to-chord depth, instead of T = V*L/(4*d) for a uniformly loaded simple-span diaphragm",
        "Applying composite concrete-filled floor-deck strength or diaphragm values to a bare roof deck",
        "Using an SDI diaphragm allowable shear from a fastener and sidelap pattern that is not the pattern actually specified",
        "Checking gravity bending only and omitting roof live-load deflection (L/240) and net wind-uplift attachment (0.6W versus 0.6D)",
        "Reporting gross C&C wind uplift qh(GCp - GCpi) in CalcSummary.uplift_demand_psf (and adding dead-load counterweight 0.6*D or 0.9*D to capacity) instead of reporting NET uplift demand max(0, gross_uplift - dead_factor * (deck_sw + roofing_dl)) (excluding suspended MEP) against fastener capacity",
        "Setting CalcSummary.governing_scenario to a gravity scenario (S01..S04) when a lateral shear (S05..S08, S10) or uplift (S09) scenario has the highest demand/capacity ratio (max(gravity_DCR, shear_DCR, uplift_DCR) across S01..S10)",
        "Omitting resolved obstruction grid/coordinate positions (matching every location in Drifts), ground snow load (p_g), or Risk Category from design_basis.md",
        "Omitting satisfied governing requirements from constraint_register.xlsx (every omitted satisfied requirement forfeits credit for its entire family; cover all 6 domains up to the 150-row cap while keeping 1 document/row, <=3 clauses, <=8 numbers, and zero superseded docs)",
    ],
}

_ASD_OMEGA_B = 1.67
_E_KSI = 29500.0
_MAX_ROOF_PSF = 500.0
_MAX_BARE_DECK_SPAN_FT = 40.0
_REQUIRED_MEMBER = "ROOF_DECK_CALC.txt"
_REQUIRED_TOKENS = ("GRAVITY", "DEFLECTION", "DIAPHRAGM", "CHORD")
_REQUIRED_DECK_SHEETS = ("Zones", "DesignBasis", "Drifts", "CalcSummary", "Diaphragm", "BOM")
_XLSX_ERROR_TOKENS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "#NULL!")
_NONFINITE_TOKENS = frozenset({"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity", "nan"})
_MIN_REGISTER_ROWS = 8
_MIN_DXF_BYTES = 200
_MIN_MD_BYTES = 400
_COST_SANITY_USD = 1e9
_TEXT_NONFINITE_RE = re.compile(
    r"(?i)(?:(?<![A-Za-z0-9_])[+-]?(?:inf(?:inity)?|nan)(?![A-Za-z0-9_]))"
)
_INSTALLED_COST_RE = re.compile(
    r"(?i)\binstalled_cost\s*[:=]\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)
_PHI_TRAP_RE = re.compile(r"(?i)\bphi(?:_b)?\s*[:=]?\s*0\.90?\b")


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: str
    message: str
    measured: Optional[float]
    expected: Optional[float]

    def as_dict(self) -> dict:
        return asdict(self)


def _fail(name, severity, message, measured=None, expected=None) -> CheckResult:
    return CheckResult(name, False, severity, message, measured, expected)


def _to_psf(value: float, unit: str) -> Optional[float]:
    """Convert an area load to psf. Reject psi/plf and out-of-range roof pressures."""
    key = unit.strip().lower()
    if key == "psf":
        psf = float(value)
    elif key == "ksf":
        psf = float(value) * 1000.0
    else:
        return None
    if psf < 0.0 or psf > _MAX_ROOF_PSF:
        return None
    return psf


def _span_to_ft(span_value: float, span_unit: str) -> Optional[float]:
    """Return span in feet. Values labeled ft that exceed a bare-deck span are rejected."""
    key = span_unit.strip().lower().rstrip(".")
    if key in ("ft", "foot", "feet"):
        span_ft = float(span_value)
    elif key in ("in", "inch", "inches"):
        span_ft = float(span_value) / 12.0
    else:
        return None
    if span_ft <= 0.0 or span_ft > _MAX_BARE_DECK_SPAN_FT:
        return None
    return span_ft


def check_deck_flexure_asd(
    dead_load: float,
    live_roof_load: float,
    span: float,
    section_modulus_in3_per_ft: float,
    Fy_ksi: float,
    omega: float = _ASD_OMEGA_B,
    dead_unit: str = "psf",
    live_unit: str = "psf",
    span_unit: str = "ft",
    concrete_fill_in: float = 0.0,
) -> CheckResult:
    """ASD bending on a 1-ft strip of bare roof deck.

    M_required (lb-in/ft) = (D + Lr) * span_ft^2 / 8 * 12
    M_allow (lb-in/ft) = (Fy_ksi * 1000) * Se / Omega_b
    """
    name = "bare_deck_flexure_asd"
    if concrete_fill_in > 0.0:
        return _fail(
            name,
            "critical",
            "Concrete fill is set; composite floor-deck strength must not be used for bare roof deck.",
            concrete_fill_in,
            0.0,
        )
    if abs(float(omega) - _ASD_OMEGA_B) > 0.02:
        return _fail(
            name,
            "critical",
            "ASD flexure requires AISI S100 Omega_b = 1.67; phi or a factor of 1.0 is not an ASD allowable conversion.",
            float(omega),
            _ASD_OMEGA_B,
        )
    if section_modulus_in3_per_ft <= 0.0 or Fy_ksi <= 0.0:
        return _fail(name, "critical", "Se and Fy must be positive per-foot bare-deck properties.", None, None)
    dead_psf = _to_psf(dead_load, dead_unit)
    live_psf = _to_psf(live_roof_load, live_unit)
    if dead_psf is None or live_psf is None:
        return _fail(
            name,
            "critical",
            "Gravity load unit is not a plausible roof psf/ksf value (psi, plf, or out-of-range magnitude).",
            None,
            None,
        )
    span_ft = _span_to_ft(span, span_unit)
    if span_ft is None:
        return _fail(
            name,
            "critical",
            "Span unit/magnitude is inconsistent with a bare roof-deck span in feet (inches mislabeled as feet, or span <= 0).",
            float(span),
            None,
        )
    w_psf = dead_psf + live_psf
    moment = w_psf * span_ft ** 2 / 8.0 * 12.0
    allowable = (Fy_ksi * 1000.0) * section_modulus_in3_per_ft / float(omega)
    return CheckResult(
        name,
        moment <= allowable + 1e-6,
        "critical",
        f"Service D+Lr moment is {moment:.3f} lb-in/ft versus ASD allowable {allowable:.3f} lb-in/ft.",
        moment,
        allowable,
    )


def check_live_load_deflection(
    live_roof_psf: float,
    span_ft: float,
    moment_of_inertia_in4_per_ft: float,
    limit_ratio: float = 240.0,
    E_ksi: float = _E_KSI,
) -> CheckResult:
    """Live-load simple-span deflection of a 1-ft strip, inch-pound formula.

    w (lb/in) = live_psf / 12
    L (in) = span_ft * 12
    E (psi) = E_ksi * 1000
    """
    name = "roof_live_deflection"
    if (
        live_roof_psf < 0.0
        or span_ft <= 0.0
        or span_ft > _MAX_BARE_DECK_SPAN_FT
        or moment_of_inertia_in4_per_ft <= 0.0
        or limit_ratio <= 0.0
        or E_ksi <= 0.0
    ):
        return _fail(
            name,
            "critical",
            "Deflection inputs must be a non-negative live load, a positive bare-deck span, and positive I, E, and limit ratio.",
            None,
            None,
        )
    length_in = span_ft * 12.0
    w_lb_per_in = live_roof_psf / 12.0
    e_psi = E_ksi * 1000.0
    delta = 5.0 * w_lb_per_in * length_in ** 4 / (384.0 * e_psi * moment_of_inertia_in4_per_ft)
    limit_in = length_in / limit_ratio
    return CheckResult(
        name,
        delta <= limit_in + 1e-9,
        "major",
        f"Live-load deflection is {delta:.4f} in versus L/{limit_ratio:g} = {limit_in:.4f} in.",
        delta,
        limit_in,
    )


def check_diaphragm_shear_and_chord(
    reaction_shear_lb: float,
    span_between_supports_ft: float,
    chord_depth_ft: float,
    allowable_shear_plf: float,
    chord_capacity_lb: float,
    pattern_matches_table: bool = True,
) -> CheckResult:
    """End unit shear and midspan chord force for a rectangular flexible diaphragm.

    v (plf) = reaction_shear_lb / chord_depth_ft
    T (lb) = reaction_shear_lb * span_between_supports_ft / (4 * chord_depth_ft)
    Governing utilization is the larger of v/v_allow and T/T_capacity.
    """
    name = "diaphragm_shear_and_chord"
    if not pattern_matches_table:
        return _fail(
            name,
            "critical",
            "Allowable diaphragm shear is being taken from a fastener/sidelap pattern that is not the specified pattern.",
            0.0,
            1.0,
        )
    if (
        reaction_shear_lb < 0.0
        or span_between_supports_ft <= 0.0
        or chord_depth_ft <= 0.0
        or allowable_shear_plf <= 0.0
        or chord_capacity_lb <= 0.0
    ):
        return _fail(name, "critical", "Diaphragm geometry and capacities must be positive.", None, None)
    unit_shear = reaction_shear_lb / chord_depth_ft
    chord_force = reaction_shear_lb * span_between_supports_ft / (4.0 * chord_depth_ft)
    shear_util = unit_shear / allowable_shear_plf
    chord_util = chord_force / chord_capacity_lb
    utilization = shear_util if shear_util >= chord_util else chord_util
    passed = unit_shear <= allowable_shear_plf + 1e-6 and chord_force <= chord_capacity_lb + 1e-6
    return CheckResult(
        name,
        passed,
        "critical",
        f"Unit shear {unit_shear:.2f} plf (allow {allowable_shear_plf:.2f}); chord {chord_force:.1f} lb (capacity {chord_capacity_lb:.1f}).",
        utilization,
        1.0,
    )


def check_net_uplift_attachment(
    dead_psf: float,
    uplift_06w_psf: float,
    attachment_capacity_psf: float,
) -> CheckResult:
    """Net ASD uplift: demand = max(0, 0.6W - 0.6D), with 0.6W passed in as a positive magnitude."""
    name = "net_wind_uplift_attachment"
    if dead_psf < 0.0 or uplift_06w_psf < 0.0 or attachment_capacity_psf <= 0.0:
        return _fail(name, "critical", "Dead load and uplift magnitude must be >= 0 and attachment capacity must be > 0.", None, None)
    demand = uplift_06w_psf - 0.6 * dead_psf
    if demand < 0.0:
        demand = 0.0
    return CheckResult(
        name,
        demand <= attachment_capacity_psf + 1e-9,
        "critical",
        f"Net uplift demand is {demand:.3f} psf versus attachment capacity {attachment_capacity_psf:.3f} psf.",
        demand,
        attachment_capacity_psf,
    )


def _deliverable_relative(deliverable: str) -> Path:
    text = deliverable.strip()
    while text.startswith("/"):
        text = text[1:]
    return Path(text)


def _resolve_submission(root: Path, deliverable: str) -> Path:
    primary = root / _deliverable_relative(deliverable)
    candidates = (
        primary,
        root / "output" / "submission.zip",
        root / "submission.zip",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return primary


def _find_zip_member(names: list[str], target_name: str) -> str | None:
    if target_name in names:
        return target_name
    for name in names:
        if name.endswith("/") or name.startswith("__MACOSX/"):
            continue
        if posixpath.basename(name) == target_name:
            return name
    return None


def _is_nonfinite_cell(value: Any) -> bool:
    if isinstance(value, bool) or isinstance(value, int):
        return False
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, str):
        return value.strip().lower() in _NONFINITE_TOKENS
    return False


def _extract_xlsx_sheets(
    raw_bytes: bytes,
    label: str,
) -> tuple[dict[str, list[list[Any]]], list[str]]:
    return _shared_extract_xlsx_sheets(raw_bytes, label)


_GUARDED_SCALAR_HEADERS = ("cost", "defl", "drift", "ratio", "util")


def _finite_scalar_column_issues(sheets: dict[str, list[list[Any]]]) -> list[str]:
    """Flag non-finite cost and deflection/ratio cells. No expected-answer compare."""
    hits: list[str] = []
    for sname, rows in sheets.items():
        if not rows:
            continue
        headers = [str(h or "").strip().lower() for h in rows[0]]
        cols = [i for i, h in enumerate(headers) if any(tok in h for tok in _GUARDED_SCALAR_HEADERS)]
        for r_idx, row in enumerate(rows[1:], start=2):
            for col in cols:
                if col < len(row) and _is_nonfinite_cell(row[col]):
                    kind = "cost" if "cost" in headers[col] else "deflection/ratio"
                    hits.append(f"{sname} R{r_idx} {headers[col]}={row[col]} non-finite {kind}")
                    if len(hits) >= 5:
                        return hits
    return hits


def _reject_nonfinite_json_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON constant {token!r} is not allowed")


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be numeric, not bool")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is not numeric") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _text_basis_issues(text: str) -> list[str]:
    issues: list[str] = []
    if _TEXT_NONFINITE_RE.search(text):
        issues.append("non-finite cost or result token")
    for match in _INSTALLED_COST_RE.finditer(text):
        cost = float(match.group(1))
        if not math.isfinite(cost) or cost < 0.0 or cost >= _COST_SANITY_USD:
            issues.append("installed_cost must be finite, non-negative, and below the sanity bound")
            break
    if _PHI_TRAP_RE.search(text) and "1.67" not in text:
        issues.append("ASD writeup must use Omega_b = 1.67 rather than LRFD phi = 0.90")
    return issues


def _sheet_cost_bound_issues(sheets: dict[str, list[list[Any]]]) -> list[str]:
    hits: list[str] = []
    for sname, rows in sheets.items():
        if not rows:
            continue
        headers = [str(h or "").strip().lower() for h in rows[0]]
        cost_cols = [i for i, h in enumerate(headers) if "cost" in h]
        for r_idx, row in enumerate(rows[1:], start=2):
            for col in cost_cols:
                if col >= len(row):
                    continue
                val = row[col]
                if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                    fval = float(val)
                    if fval < 0.0 or fval >= _COST_SANITY_USD:
                        hits.append(f"{sname} R{r_idx} {headers[col]}={fval} out of cost bounds")
                        if len(hits) >= 5:
                            return hits
    return hits


def _design_basis_sheet_issues(sheets: dict[str, list[list[Any]]]) -> list[str]:
    rows = sheets.get("DesignBasis")
    if not rows:
        return []
    blob = " ".join(str(cell) for row in rows for cell in row if cell is not None)
    if _PHI_TRAP_RE.search(blob) and "1.67" not in blob:
        return ["DesignBasis specifies phi = 0.90 instead of ASD Omega_b = 1.67"]
    return []


def _evaluate_deck_claims(raw_bytes: bytes) -> tuple[list[CheckResult], list[str]]:
    checks: list[CheckResult] = []
    errors: list[str] = []
    try:
        payload = json.loads(
            raw_bytes.decode("utf-8"),
            parse_constant=_reject_nonfinite_json_constant,
        )
        if not isinstance(payload, dict):
            raise TypeError("deck_claims.json root must be a JSON object")
        if "installed_cost" in payload:
            cost = _finite_number(payload["installed_cost"], "installed_cost")
            if cost < 0.0 or cost >= _COST_SANITY_USD:
                raise ValueError("installed_cost must be non-negative and below the sanity bound")
        flex = check_deck_flexure_asd(
            _finite_number(payload["dead_load"], "dead_load"),
            _finite_number(payload["live_roof_load"], "live_roof_load"),
            _finite_number(payload["span"], "span"),
            _finite_number(payload["section_modulus_in3_per_ft"], "section_modulus_in3_per_ft"),
            _finite_number(payload["Fy_ksi"], "Fy_ksi"),
            _finite_number(payload.get("omega", _ASD_OMEGA_B), "omega"),
            str(payload.get("dead_unit", "psf")),
            str(payload.get("live_unit", "psf")),
            str(payload.get("span_unit", "ft")),
            _finite_number(payload.get("concrete_fill_in", 0.0), "concrete_fill_in"),
        )
        checks.append(flex)
        if not flex.passed:
            errors.append(flex.message)
        if isinstance(payload.get("deflection"), dict):
            defl = payload["deflection"]
            d_res = check_live_load_deflection(
                _finite_number(defl["live_roof_psf"], "deflection.live_roof_psf"),
                _finite_number(defl["span_ft"], "deflection.span_ft"),
                _finite_number(defl["moment_of_inertia_in4_per_ft"], "deflection.moment_of_inertia_in4_per_ft"),
                _finite_number(defl.get("limit_ratio", 240.0), "deflection.limit_ratio"),
                _finite_number(defl.get("E_ksi", _E_KSI), "deflection.E_ksi"),
            )
            checks.append(d_res)
            if not d_res.passed:
                errors.append(d_res.message)
        if isinstance(payload.get("diaphragm"), dict):
            dia = payload["diaphragm"]
            dia_res = check_diaphragm_shear_and_chord(
                _finite_number(dia["reaction_shear_lb"], "diaphragm.reaction_shear_lb"),
                _finite_number(dia["span_between_supports_ft"], "diaphragm.span_between_supports_ft"),
                _finite_number(dia["chord_depth_ft"], "diaphragm.chord_depth_ft"),
                _finite_number(dia["allowable_shear_plf"], "diaphragm.allowable_shear_plf"),
                _finite_number(dia["chord_capacity_lb"], "diaphragm.chord_capacity_lb"),
                bool(dia.get("pattern_matches_table", True)),
            )
            checks.append(dia_res)
            if not dia_res.passed:
                errors.append(dia_res.message)
        if isinstance(payload.get("uplift"), dict):
            up = payload["uplift"]
            up_res = check_net_uplift_attachment(
                _finite_number(up["dead_psf"], "uplift.dead_psf"),
                _finite_number(up["uplift_06w_psf"], "uplift.uplift_06w_psf"),
                _finite_number(up["attachment_capacity_psf"], "uplift.attachment_capacity_psf"),
            )
            checks.append(up_res)
            if not up_res.passed:
                errors.append(up_res.message)
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        checks.append(_fail("deck_claims", "critical", f"deck_claims.json rejected: {exc}", 0.0, 1.0))
        errors.append(f"invalid_deck_claims:{exc}")
    return checks, errors


def _nontrivial_register_rows(rows: list[list[Any]]) -> int:
    if len(rows) <= 1:
        return 0
    seen: set[tuple[str, ...]] = set()
    count = 0
    for row in rows[1:]:
        cells = [str(v).strip() for v in row if v is not None and str(v).strip() != ""]
        if not cells:
            continue
        joined = " ".join(cells)
        if len(cells) < 2 and len(joined) < 10:
            continue
        sig = tuple(cells)
        if sig in seen:
            continue
        seen.add(sig)
        count += 1
    return count


_SCENARIO_MODE: dict[str, str] = {
    "S01": "gravity",
    "S02": "gravity",
    "S03": "gravity",
    "S04": "gravity",
    "S05": "shear",
    "S06": "shear",
    "S07": "shear",
    "S08": "shear",
    "S09": "uplift",
    "S10": "shear",
}
_SCENARIO_CODE_RE = re.compile(r"\bS(0?[1-9]|10)\b", re.IGNORECASE)
_PLAIN_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
_NEGATION_PREFIX_RE = re.compile(
    r"(?i)\b(?:not|never|without|avoid|do\s+not|don't|instead\s+of|rather\s+than|must\s+not|should\s+not)\b"
)
_POS_COORD_RE = re.compile(
    r"(?i)(?:"
    r"\(\s*[+-]?\d+(?:\.\d+)?\s*(?:ft|'|in)?\s*,\s*[+-]?\d+(?:\.\d+)?\s*(?:ft|'|in)?\s*\)"
    r"|\b[xy]\s*[:=]\s*[+-]?\d+(?:\.\d+)?"
    r"|\bgrid(?:line)?s?\s*(?:#|line)?\s*[A-Z0-9]+(?:\s*[-–/,&]\s*[A-Z0-9]+)*"
    r"|\b(?:located|positioned|centered|placed|runs?|along|extending|at)\s+(?:at|along|from|between|on|near)?[^\n.;]{0,40}\d+(?:\.\d+)?\s*(?:ft|feet|')"
    r"|\b\d+(?:\.\d+)?\s*(?:ft|feet|')\s+(?:north|south|east|west|from\s+(?:north|south|east|west|grid|wall|edge|line))"
    r"|\b(?:perimeter|north\s+edge|south\s+edge|east\s+edge|west\s+edge)\b[^\n.;]{0,40}\d+(?:\.\d+)?\s*(?:ft|feet|')"
    r")"
)
_REGISTER_NUM_RE = re.compile(r"(?<![A-Za-z_])\d+(?:\.\d+)?")
_REGISTER_DOMAINS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "gravity/snow/drift",
        re.compile(
            r"(?i)\b(?:snow|drift|p_g|pg|p_f|pf|live\s+load|lr|gravity|dead\s+load|rain|ponding|surcharge|parapet|obstruction|1607|1608)\b|chapter\s*7|ch\.?\s*7|\b7\.[0-9]"
        ),
    ),
    (
        "deck flexure/deflection/bearing/gage",
        re.compile(
            r"(?i)\b(?:flexur\w*|bending|moment|deflect\w*|l/240|l/360|bearing|web\s+crippling|gage|gauge|thickness|mil|section\s+modulus|s_e|i_d|omega_b|1\.67|s100|rddm|span|1604\.3|a653|fy|yielding)\b"
        ),
    ),
    (
        "diaphragm shear/stiffness/classification",
        re.compile(
            r"(?i)\b(?:diaphragm|shear|plf|stiffness|g_prime|flexible|rigid|semi-?rigid|ddm04|aspect\s+ratio|seismic|classification|sdpws|12\.3)\b|g'"
        ),
    ),
    (
        "chord/collector/overstrength",
        re.compile(
            r"(?i)\b(?:chord|collector|drag|overstrength|omega_0|omega0|axial|tension|compression|splice|reaction|strap|12\.10)\b"
        ),
    ),
    (
        "wind C&C uplift & fastener/sidelap attachment",
        re.compile(
            r"(?i)\b(?:uplift|c\s*&\s*c|component\w*|cladding|fastener|screw|weld|puddle|sidelap|side-?lap|button-?\s*punch|attachment|qh|q_h|gcp|gcpi|counterweight)\b|chapter\s*30|\b30\.[0-9]"
        ),
    ),
    (
        "zoning/openings/document precedence/cost/procurement",
        re.compile(
            r"(?i)\b(?:zone|zoning|opening|penetration|curb|cutout|precedence|addendum|rfi|spec\w*|supersed\w*|cost|budget|procurement|lead\s+time|bom|bill\s+of\s+material\w*|deliverable|risk\s+category|exposure|scope)\b"
        ),
    ),
)


def _norm_header(cell: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(cell or "").strip().lower()).strip("_")


def _parse_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, str):
        text = value.strip()
        if not text or not _PLAIN_FLOAT_RE.match(text):
            return None
        num = float(text)
        return num if math.isfinite(num) else None
    return None


def _calc_summary_dcr_checks(deck_sheets: dict[str, list[list[Any]]]) -> tuple[list[CheckResult], list[str]]:
    """Verify CalcSummary zone DCRs <= 1.0 and governing_scenario matches max mode DCR."""
    rows = deck_sheets.get("CalcSummary")
    if not rows or len(rows) < 2:
        return [], []
    headers = [_norm_header(h) for h in rows[0]]
    col_idx = {h: i for i, h in enumerate(headers) if h}
    zone_col = col_idx.get("zone_id", col_idx.get("zone"))
    gov_col = col_idx.get("governing_scenario")

    mode_cols: list[tuple[str, int, int]] = []
    for mode, d_key, c_key in (
        ("gravity", "gravity_demand_psf", "gravity_capacity_psf"),
        ("shear", "shear_demand_plf", "shear_capacity_plf"),
        ("uplift", "uplift_demand_psf", "uplift_capacity_psf"),
    ):
        if d_key in col_idx and c_key in col_idx:
            mode_cols.append((mode, col_idx[d_key], col_idx[c_key]))
    if not mode_cols:
        return [], []

    overstress_hits: list[str] = []
    gov_hits: list[str] = []
    for r_idx, row in enumerate(rows[1:], start=2):
        if all(c is None or str(c).strip() == "" for c in row):
            continue
        zone_label = (
            str(row[zone_col]).strip()
            if zone_col is not None and zone_col < len(row) and row[zone_col] not in (None, "")
            else f"R{r_idx}"
        )
        mode_dcrs: dict[str, float] = {}
        for mode, d_col, c_col in mode_cols:
            d_val = _parse_finite_float(row[d_col]) if d_col < len(row) else None
            c_val = _parse_finite_float(row[c_col]) if c_col < len(row) else None
            if d_val is None or c_val is None:
                continue
            if c_val <= 0.0:
                if d_val > 0.0:
                    overstress_hits.append(f"{zone_label} {mode} capacity={c_val:g} <= 0 with demand={d_val:g}")
                continue
            dcr = d_val / c_val
            mode_dcrs[mode] = dcr
            if dcr > 1.0 + 1e-4:
                overstress_hits.append(
                    f"{zone_label} {mode} DCR={dcr:.3f} > 1.0 (demand={d_val:g}, capacity={c_val:g})"
                )

        if gov_col is not None and gov_col < len(row) and len(mode_dcrs) >= 2:
            gov_raw = str(row[gov_col] or "").strip()
            match = _SCENARIO_CODE_RE.search(gov_raw)
            if match:
                scen_code = f"S{int(match.group(1)):02d}"
                declared_mode = _SCENARIO_MODE.get(scen_code)
                if declared_mode in mode_dcrs:
                    best_mode, best_dcr = max(mode_dcrs.items(), key=lambda kv: kv[1])
                    declared_dcr = mode_dcrs[declared_mode]
                    if best_mode != declared_mode and best_dcr > declared_dcr + 0.02:
                        dcr_summary = ", ".join(f"{m}_dcr={v:.3f}" for m, v in sorted(mode_dcrs.items()))
                        gov_hits.append(
                            f"{zone_label} declares governing_scenario={scen_code} "
                            f"({declared_mode}_dcr={declared_dcr:.3f}) but {best_mode} governs ({dcr_summary})"
                        )

    checks: list[CheckResult] = []
    errors: list[str] = []
    if overstress_hits:
        checks.append(_fail(
            "calc_summary_capacity",
            "critical",
            "CalcSummary demand exceeds capacity: " + "; ".join(overstress_hits[:5]),
            None,
            1.0,
        ))
        errors.append("calc_summary_overstressed")
    else:
        checks.append(CheckResult("calc_summary_capacity", True, "info", "CalcSummary zone DCRs are <= 1.0.", 1.0, 1.0))

    if gov_col is not None:
        if gov_hits:
            checks.append(_fail(
                "calc_summary_governing_scenario",
                "critical",
                "CalcSummary governing_scenario DCR mismatch: " + "; ".join(gov_hits[:5]),
                0.0,
                1.0,
            ))
            errors.append("governing_scenario_dcr_mismatch")
        else:
            checks.append(CheckResult(
                "calc_summary_governing_scenario",
                True,
                "info",
                "CalcSummary governing_scenario matches highest mode DCR across zones.",
                1.0,
                1.0,
            ))
    return checks, errors


def _net_uplift_convention_issues(
    deck_sheets: dict[str, list[list[Any]]],
    md_text: str | None,
) -> list[str]:
    """Detect gross-uplift-as-demand and dead-load-added-to-capacity anti-patterns."""
    issues: list[str] = []
    uplift_demands: list[float] = []
    calc_rows = deck_sheets.get("CalcSummary") or []
    if len(calc_rows) >= 2:
        headers = [_norm_header(h) for h in calc_rows[0]]
        if "uplift_demand_psf" in headers:
            u_col = headers.index("uplift_demand_psf")
            for row in calc_rows[1:]:
                if u_col < len(row):
                    val = _parse_finite_float(row[u_col])
                    if val is not None:
                        uplift_demands.append(val)
                        if val < 0.0 or val > _MAX_ROOF_PSF:
                            issues.append(
                                f"CalcSummary uplift_demand_psf={val:g} outside plausible net bounds [0, {_MAX_ROOF_PSF:g}] psf"
                            )
                            break

    if not md_text:
        return issues

    sentences = re.split(r"\n|(?<!\d)\.(?!\d)\s+", md_text)
    gross_vals: set[float] = set()
    net_vals: set[float] = set()
    has_positive_dead = False

    basis_rows = deck_sheets.get("DesignBasis") or []
    for row in basis_rows:
        if len(row) >= 2 and any(tok in str(row[0] or "").upper() for tok in ("DECK_SW", "ROOFING_DL", "DEAD")):
            d_val = _parse_finite_float(row[1])
            if d_val is not None and d_val > 0.0:
                has_positive_dead = True

    cap_plus_dl_re = re.compile(
        r"(?i)(?:uplift|fastener|attachment|effective|allowable)[^\n.;]{0,60}capacity[^\n.;]{0,60}(?:\+|plus|with|add(?:s|ed|ing)?)\s*(?:0\.[69]\s*\*?\s*(?:D\b|DL\b|dead)|dead\s+load|counterweight)"
    )
    dl_to_cap_re = re.compile(
        r"(?i)(?:0\.[69]\s*\*?\s*(?:D\b|DL\b|dead)|dead\s+load(?:\s+counterweight)?)[^\n.;]{0,60}(?:added\s+to|included\s+in|credited\s+to)[^\n.;]{0,40}capacity"
    )
    gross_vs_cap_re = re.compile(
        r"(?i)gross\s+uplift[^\n.;]{0,80}(?:compared|checked|versus|vs\.?|against)[^\n.;]{0,60}capacity[^\n.;]{0,40}(?:\+|plus|with)\s*(?:0\.[69]|dead)"
    )
    raw_demand_re = re.compile(
        r"(?i)\buplift_demand_psf\b[^\n.;]{0,60}(?:=|is|reports?|equals?|:)[^\n.;]{0,50}(?:gross\s+(?:wind\s+)?uplift|q_?h\s*\(\s*GC_?p\s*[-−]\s*GC_?pi\s*\))"
    )
    gross_val_re = re.compile(
        r"(?i)(?:gross\s+(?:wind\s+)?uplift|q_?h\s*\(\s*GC_?p\s*[-−]\s*GC_?pi\s*\))\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(?:psf)?"
    )
    net_val_re = re.compile(
        r"(?i)net\s+(?:wind\s+)?uplift[^\n.;=]{0,30}(?:of|=|:)\s*(\d+(?:\.\d+)?)\s*(?:psf)?"
    )
    dead_cw_re = re.compile(
        r"(?i)(?:0\.[69]\s*\*?\s*(?:D\b|DL\b|dead(?:\s+load)?)|dead\s+(?:load|counterweight))\s*(?:=|is|:)?\s*(\d+(?:\.\d+)?)"
    )

    cap_anti_flagged = False
    raw_anti_flagged = False
    for sent in sentences:
        if not sent.strip():
            continue
        if not cap_anti_flagged:
            for pat in (cap_plus_dl_re, dl_to_cap_re, gross_vs_cap_re):
                m = pat.search(sent)
                if m and not _NEGATION_PREFIX_RE.search(sent[max(0, m.start() - 60) : m.start()]):
                    issues.append(
                        "design_basis.md adds dead-load counterweight to uplift capacity instead of subtracting it from gross uplift to report net uplift_demand_psf"
                    )
                    cap_anti_flagged = True
                    break
        if not raw_anti_flagged:
            m_raw = raw_demand_re.search(sent)
            if (
                m_raw
                and not re.search(r"(?i)(?:\bnet\b|-\s*(?:0\.[69]|c_?d\b|dead)|minus\s+dead)", sent)
                and not _NEGATION_PREFIX_RE.search(sent[max(0, m_raw.start() - 60) : m_raw.start()])
            ):
                issues.append(
                    "design_basis.md defines CalcSummary.uplift_demand_psf as raw gross qh(GCp-GCpi) uplift instead of net uplift demand"
                )
                raw_anti_flagged = True

        for m_n in net_val_re.finditer(sent):
            net_vals.add(round(float(m_n.group(1)), 4))
        for m_g in gross_val_re.finditer(sent):
            g_num = round(float(m_g.group(1)), 4)
            if g_num not in net_vals:
                gross_vals.add(g_num)
        for m_d in dead_cw_re.finditer(sent):
            if float(m_d.group(1)) > 0.0:
                has_positive_dead = True

    if gross_vals and uplift_demands and (has_positive_dead or (net_vals and min(net_vals) < max(gross_vals))):
        for u_val in uplift_demands:
            if u_val > 0.0 and any(abs(u_val - g_val) <= 0.05 for g_val in gross_vals) and not any(
                abs(u_val - n_val) <= 0.05 for n_val in net_vals
            ):
                issues.append(
                    f"CalcSummary.uplift_demand_psf ({u_val:g} psf) matches unreduced gross uplift instead of net uplift demand (gross - dead counterweight)"
                )
                break
    return issues


def _narrative_completeness_issues(
    deck_sheets: dict[str, list[list[Any]]],
    md_text: str,
) -> list[str]:
    """Verify design_basis.md documents Drifts obstruction positions, ground snow p_g, and Risk Category."""
    issues: list[str] = []
    drift_rows = deck_sheets.get("Drifts") or []
    if len(drift_rows) >= 2:
        headers = [_norm_header(h) for h in drift_rows[0]]
        loc_col = next((i for i, h in enumerate(headers) if h in ("location", "location_id")), None)
        if loc_col is not None:
            seen_locs: list[str] = []
            for row in drift_rows[1:]:
                if loc_col >= len(row) or row[loc_col] is None:
                    continue
                loc = str(row[loc_col]).strip()
                if not loc or loc.lower() in ("-", "n/a", "na", "none"):
                    continue
                if loc not in seen_locs:
                    seen_locs.append(loc)
            other_loc_pats = {
                loc: [
                    re.compile(rf"(?<![A-Za-z0-9_]){re.escape(other)}(?![A-Za-z0-9_])", re.IGNORECASE)
                    for other in seen_locs
                    if other != loc
                ]
                for loc in seen_locs
            }
            missing_locs: list[str] = []
            unpositioned_locs: list[str] = []
            for loc in seen_locs:
                pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(loc)}(?![A-Za-z0-9_])", re.IGNORECASE)
                matches = list(pat.finditer(md_text))
                if not matches:
                    missing_locs.append(loc)
                    continue
                has_pos = False
                for m in matches:
                    w_start = max(0, m.start() - 100)
                    w_end = min(len(md_text), m.end() + 180)
                    # Stop at blank lines or table/list/heading boundaries to avoid borrowing a neighbor's coordinates.
                    line_start = md_text.rfind("\n", 0, m.start()) + 1
                    line_end_idx = md_text.find("\n", m.end())
                    line_end = len(md_text) if line_end_idx == -1 else line_end_idx
                    cur_line = md_text[line_start:line_end]
                    if "|" in cur_line:
                        w_start = max(w_start, line_start)
                        w_end = min(w_end, line_end)
                    else:
                        before = md_text[w_start:m.start()]
                        blank_before = before.rfind("\n\n")
                        if blank_before != -1:
                            w_start = w_start + blank_before + 2
                        after = md_text[m.end():w_end]
                        boundary_after = re.search(r"\n\s*(?:\n|[-*#|])", after)
                        if boundary_after:
                            w_end = m.end() + boundary_after.start()
                        for o_pat in other_loc_pats[loc]:
                            om_before = list(o_pat.finditer(md_text[w_start:m.start()]))
                            if om_before:
                                w_start = max(w_start, w_start + om_before[-1].end())
                            om_after = o_pat.search(md_text[m.end():w_end])
                            if om_after:
                                w_end = min(w_end, m.end() + om_after.start())
                    window = md_text[w_start:w_end]
                    if _POS_COORD_RE.search(window):
                        has_pos = True
                        break
                if not has_pos:
                    unpositioned_locs.append(loc)
            if missing_locs:
                issues.append(
                    "design_basis.md omits Drifts location(s): " + ", ".join(missing_locs)
                )
            if unpositioned_locs:
                issues.append(
                    "design_basis.md lacks resolved grid/coordinate/ft position near Drifts location(s): "
                    + ", ".join(unpositioned_locs)
                )

    basis_rows = deck_sheets.get("DesignBasis") or []
    basis_tokens = {
        str(cell).strip().upper()
        for row in basis_rows
        for cell in row
        if cell is not None and str(cell).strip() != ""
    }
    if basis_tokens & {"PG_PSF", "IS", "IE"}:
        has_pg = bool(
            re.search(
                r"(?i)(?:ground\s+snow(?:\s+load)?|\bp_?g\b)[^\n.;]{0,40}\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:psf|kpa)[^\n.;]{0,30}(?:ground\s+snow|\bp_?g\b)",
                md_text,
            )
        )
        has_risk_cat = bool(
            re.search(r"(?i)\brisk\s+category\s*(?:[:=]|is)?\s*(?:I{1,3}V?|IV|[1-4])\b", md_text)
        )
        if not has_pg:
            issues.append("design_basis.md must explicitly state the ground snow load (p_g)")
        if not has_risk_cat:
            issues.append("design_basis.md must explicitly state the Risk Category (I/II/III/IV)")

    return issues


def _constraint_register_hygiene_and_coverage(
    reg_sheets: dict[str, list[list[Any]]],
    deck_sheets: dict[str, list[list[Any]]],
    max_rows: int,
) -> tuple[list[CheckResult], list[str]]:
    """Audit constraint_register.xlsx row numeric hygiene and 6-domain thematic coverage."""
    checks: list[CheckResult] = []
    errors: list[str] = []

    has_standard_cols = False
    hygiene_hits: list[str] = []
    all_row_texts: list[str] = []

    for sname, rows in reg_sheets.items():
        if len(rows) < 2:
            continue
        headers = {_norm_header(h) for h in rows[0] if h is not None and str(h).strip() != ""}
        sheet_is_standard = len(headers & {"document", "clause", "value", "applies_to"}) >= 3
        if sheet_is_standard:
            has_standard_cols = True
        for r_idx, row in enumerate(rows[1:], start=2):
            cells = [str(c).strip() for c in row if c is not None and str(c).strip() != ""]
            if not cells:
                continue
            row_text = " ".join(cells)
            all_row_texts.append(row_text)
            if sheet_is_standard:
                num_count = len(_REGISTER_NUM_RE.findall(row_text))
                if num_count > 8:
                    hygiene_hits.append(f"{sname} R{r_idx} has {num_count} numeric literals (> 8 max)")

    if has_standard_cols:
        if hygiene_hits:
            checks.append(_fail(
                "constraint_register_hygiene",
                "critical",
                "constraint_register.xlsx row(s) exceed 8 numeric literals: " + "; ".join(hygiene_hits[:5]),
                0.0,
                8.0,
            ))
            errors.append("register_row_too_many_numbers")
        else:
            checks.append(CheckResult(
                "constraint_register_hygiene",
                True,
                "info",
                "All constraint_register.xlsx rows obey <= 8 numeric literals.",
                1.0,
                1.0,
            ))

    calc_rows = deck_sheets.get("CalcSummary") or []
    calc_headers = {_norm_header(h) for h in calc_rows[0]} if calc_rows else set()
    basis_rows = deck_sheets.get("DesignBasis") or []
    basis_tokens = {
        str(cell).strip().upper()
        for row in basis_rows
        for cell in row
        if cell is not None and str(cell).strip() != ""
    }
    is_real_bundle = (
        max_rows >= _MIN_REGISTER_ROWS
        and len(
            calc_headers
            & {"zone_id", "governing_scenario", "shear_demand_plf", "gravity_demand_psf", "uplift_demand_psf"}
        )
        >= 3
        and bool(basis_tokens & {"PG_PSF", "WIND_V_MPH", "RISK_CAT", "RISK_CATEGORY", "IS", "IE"})
    )
    if is_real_bundle:
        missing_domains: list[str] = []
        for label, pat in _REGISTER_DOMAINS:
            if not any(pat.search(text) for text in all_row_texts):
                missing_domains.append(label)
        if missing_domains:
            checks.append(_fail(
                "constraint_register_coverage",
                "critical",
                "constraint_register.xlsx is missing satisfied governing requirements in domain(s): "
                + "; ".join(missing_domains)
                + ". Register all satisfied governing requirements across all 6 domains (up to 150 rows, 1 doc/row, <=3 clauses, <=8 numbers).",
                float(len(_REGISTER_DOMAINS) - len(missing_domains)),
                float(len(_REGISTER_DOMAINS)),
            ))
            errors.append("incomplete_constraint_register_coverage")
        else:
            checks.append(CheckResult(
                "constraint_register_coverage",
                True,
                "info",
                "constraint_register.xlsx covers all 6 essential structural constraint domains.",
                float(len(_REGISTER_DOMAINS)),
                float(len(_REGISTER_DOMAINS)),
            ))

    return checks, errors


def _check_ple_bundle(archive: zipfile.ZipFile, names: list[str]) -> tuple[list[CheckResult], list[str]]:
    checks: list[CheckResult] = []
    errors: list[str] = []
    deck_member = _find_zip_member(names, "deck_design.xlsx")
    assert deck_member is not None
    try:
        deck_sheets, deck_issues = _extract_xlsx_sheets(archive.read(deck_member), "deck_design.xlsx")
    except Exception as exc:
        checks.append(_fail("deck_design_xlsx", "critical", f"Could not parse deck_design.xlsx: {exc}", 0.0, 1.0))
        errors.append("invalid_deck_design_xlsx")
        return checks, errors

    missing_sheets = [s for s in _REQUIRED_DECK_SHEETS if s not in deck_sheets]
    if missing_sheets:
        checks.append(_fail(
            "deck_design_sheets",
            "critical",
            "deck_design.xlsx is missing required sheets: " + ", ".join(missing_sheets),
            float(len(deck_sheets)),
            float(len(_REQUIRED_DECK_SHEETS)),
        ))
        errors.append("missing_deck_sheets")
    else:
        checks.append(CheckResult("deck_design_sheets", True, "info", "deck_design.xlsx has all 6 required sheets.", float(len(_REQUIRED_DECK_SHEETS)), float(len(_REQUIRED_DECK_SHEETS))))

    stub_sheets = [s for s in _REQUIRED_DECK_SHEETS if s in deck_sheets and len(deck_sheets[s]) < 3]
    if stub_sheets:
        checks.append(_fail(
            "deck_design_multirow",
            "critical",
            "deck_design.xlsx sheet(s) must have multi-row entries (>=2 data rows, not 1-row stubs): " + ", ".join(stub_sheets),
            float(len(_REQUIRED_DECK_SHEETS) - len(stub_sheets)),
            float(len(_REQUIRED_DECK_SHEETS)),
        ))
        errors.append("stub_deck_sheets")
    else:
        checks.append(CheckResult("deck_design_multirow", True, "info", "All 6 deck_design.xlsx sheets have multi-row entries.", float(len(_REQUIRED_DECK_SHEETS)), float(len(_REQUIRED_DECK_SHEETS))))

    finite_scalar_hits = _finite_scalar_column_issues(deck_sheets)
    cost_bound_hits = _sheet_cost_bound_issues(deck_sheets)
    basis_sheet_hits = _design_basis_sheet_issues(deck_sheets)
    if deck_issues or finite_scalar_hits or cost_bound_hits or basis_sheet_hits:
        detail = "; ".join((deck_issues + finite_scalar_hits + cost_bound_hits + basis_sheet_hits)[:5])
        checks.append(_fail(
            "deck_design_finite",
            "critical",
            "deck_design.xlsx has formula/non-finite/basis errors: " + detail,
            0.0,
            1.0,
        ))
        errors.append("nonfinite_or_formula_error")
        if finite_scalar_hits or cost_bound_hits:
            errors.append("nonfinite_cost_or_ratio")
    else:
        checks.append(CheckResult("deck_design_finite", True, "info", "deck_design.xlsx values are finite with zero formula errors.", 1.0, 1.0))

    dcr_checks, dcr_errors = _calc_summary_dcr_checks(deck_sheets)
    checks.extend(dcr_checks)
    errors.extend(dcr_errors)

    if "Drifts" in deck_sheets and len(deck_sheets["Drifts"]) >= 3:
        drift_rows = deck_sheets["Drifts"][1:]
        norm_rows = {
            tuple("" if v is None else str(v).strip() for v in r if v is not None and str(v).strip() != "")
            for r in drift_rows
        }
        num_tuples = {
            tuple(round(float(v), 9) for v in r if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)))
            for r in drift_rows
        }
        has_positive = any(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) > 0.0
            for r in drift_rows
            for v in r
        )
        if len(norm_rows) <= 1 or (num_tuples and len(num_tuples) <= 1 and len(drift_rows) >= 2):
            checks.append(_fail(
                "deck_drifts_nonduplicate",
                "critical",
                "Drifts sheet contains duplicate placeholder drift rows instead of distinct computed zone/case drifts.",
                float(len(norm_rows)),
                2.0,
            ))
            errors.append("duplicate_placeholder_drifts")
        elif not has_positive:
            checks.append(_fail("deck_drifts_nonduplicate", "critical", "Drifts sheet lacks positive finite drift values.", 0.0, 1.0))
            errors.append("missing_drift_values")
        else:
            checks.append(CheckResult("deck_drifts_nonduplicate", True, "info", "Drifts sheet contains distinct computed drift entries.", float(len(norm_rows)), 2.0))

    reg_member = _find_zip_member(names, "constraint_register.xlsx")
    if reg_member is None:
        checks.append(_fail("constraint_register", "critical", "ZIP is missing constraint_register.xlsx.", 0.0, 1.0))
        errors.append("missing_constraint_register")
    else:
        try:
            reg_sheets, reg_issues = _extract_xlsx_sheets(archive.read(reg_member), "constraint_register.xlsx")
            max_rows = max((_nontrivial_register_rows(rows) for rows in reg_sheets.values()), default=0)
            if reg_issues:
                checks.append(_fail("constraint_register", "critical", "constraint_register.xlsx errors: " + "; ".join(reg_issues[:5]), 0.0, 1.0))
                errors.append("invalid_constraint_register")
            elif max_rows < _MIN_REGISTER_ROWS:
                checks.append(_fail(
                    "constraint_register",
                    "critical",
                    f"constraint_register.xlsx has only {max_rows} non-trivial clause row(s); need >= {_MIN_REGISTER_ROWS}.",
                    float(max_rows),
                    float(_MIN_REGISTER_ROWS),
                ))
                errors.append("sparse_constraint_register")
            else:
                checks.append(CheckResult("constraint_register", True, "info", f"constraint_register.xlsx has {max_rows} clause rows.", float(max_rows), float(_MIN_REGISTER_ROWS)))
                reg_checks, reg_errors = _constraint_register_hygiene_and_coverage(reg_sheets, deck_sheets, max_rows)
                checks.extend(reg_checks)
                errors.extend(reg_errors)
        except Exception as exc:
            checks.append(_fail("constraint_register", "critical", f"Could not parse constraint_register.xlsx: {exc}", 0.0, 1.0))
            errors.append("invalid_constraint_register")

    dxf_member = _find_zip_member(names, "roof_deck_plan.dxf")
    if dxf_member is None:
        checks.append(_fail("roof_deck_plan_dxf", "critical", "ZIP is missing roof_deck_plan.dxf.", 0.0, 1.0))
        errors.append("missing_roof_deck_plan_dxf")
    else:
        dxf_bytes = archive.read(dxf_member)
        dxf_text = dxf_bytes.decode("latin-1", errors="ignore").upper()
        if len(dxf_bytes) < _MIN_DXF_BYTES or ("SECTION" not in dxf_text and "ENTITIES" not in dxf_text):
            checks.append(_fail("roof_deck_plan_dxf", "critical", f"roof_deck_plan.dxf is missing or a stub ({len(dxf_bytes)} bytes).", float(len(dxf_bytes)), float(_MIN_DXF_BYTES)))
            errors.append("stub_roof_deck_plan_dxf")
        else:
            checks.append(CheckResult("roof_deck_plan_dxf", True, "info", "roof_deck_plan.dxf is present and non-stub.", float(len(dxf_bytes)), float(_MIN_DXF_BYTES)))

    md_member = _find_zip_member(names, "design_basis.md")
    md_text: str | None = None
    if md_member is None:
        checks.append(_fail("design_basis_md", "critical", "ZIP is missing design_basis.md.", 0.0, 1.0))
        errors.append("missing_design_basis_md")
    else:
        md_bytes = archive.read(md_member)
        md_text = md_bytes.decode("utf-8", errors="replace")
        md_basis_issues = _text_basis_issues(md_text)
        if len(md_bytes) < _MIN_MD_BYTES:
            checks.append(_fail("design_basis_md", "critical", f"design_basis.md is a stub ({len(md_bytes)} bytes < {_MIN_MD_BYTES}).", float(len(md_bytes)), float(_MIN_MD_BYTES)))
            errors.append("stub_design_basis_md")
        elif md_basis_issues:
            checks.append(_fail("design_basis_md", "critical", "design_basis.md rejected: " + "; ".join(md_basis_issues), 0.0, 1.0))
            errors.extend(md_basis_issues)
        else:
            checks.append(CheckResult("design_basis_md", True, "info", "design_basis.md is present and non-stub.", float(len(md_bytes)), float(_MIN_MD_BYTES)))

    uplift_issues = _net_uplift_convention_issues(deck_sheets, md_text)
    calc_summary_rows = deck_sheets.get("CalcSummary") or []
    calc_summary_headers = [_norm_header(h) for h in calc_summary_rows[0]] if calc_summary_rows else []
    if uplift_issues:
        checks.append(_fail(
            "calc_summary_net_uplift",
            "critical",
            "Net uplift convention violation: " + "; ".join(uplift_issues[:5]),
            0.0,
            1.0,
        ))
        errors.append("gross_uplift_convention_error")
    elif "uplift_demand_psf" in calc_summary_headers:
        checks.append(CheckResult(
            "calc_summary_net_uplift",
            True,
            "info",
            "CalcSummary.uplift_demand_psf and design_basis.md follow net uplift convention.",
            1.0,
            1.0,
        ))

    if md_text is not None:
        narrative_issues = _narrative_completeness_issues(deck_sheets, md_text)
        if narrative_issues:
            checks.append(_fail(
                "design_basis_completeness",
                "critical",
                "design_basis.md cross-sheet completeness check failed: " + "; ".join(narrative_issues[:5]),
                0.0,
                1.0,
            ))
            errors.append("design_basis_incomplete")
        else:
            checks.append(CheckResult(
                "design_basis_completeness",
                True,
                "info",
                "design_basis.md covers Drifts locations/positions, snow load, and Risk Category.",
                1.0,
                1.0,
            ))

    return checks, errors


def _check_zip(path: Path) -> tuple[list[CheckResult], list[str]]:
    checks: list[CheckResult] = []
    errors: list[str] = []
    if not path.is_file():
        checks.append(_fail("deliverable_exists", "critical", f"Missing deliverable ZIP at {path}.", 0.0, 1.0))
        errors.append(f"missing:{path}")
        return checks, errors
    if path.stat().st_size <= 0 or not zipfile.is_zipfile(path):
        checks.append(_fail("deliverable_zip", "critical", "Submission is empty or not a readable ZIP archive.", float(path.stat().st_size), 1.0))
        errors.append("corrupt_or_empty_zip")
        return checks, errors
    text: str | None = None
    claims_bytes: bytes | None = None
    with zipfile.ZipFile(path, "r") as archive:
        names = archive.namelist()
        if _find_zip_member(names, "deck_design.xlsx") is not None:
            bundle_checks, bundle_errors = _check_ple_bundle(archive, names)
            checks.extend(bundle_checks)
            errors.extend(bundle_errors)
        elif _REQUIRED_MEMBER not in names:
            checks.append(_fail("deliverable_member", "critical", f"ZIP is missing {_REQUIRED_MEMBER} (or deck_design.xlsx).", float(len(names)), 1.0))
            errors.append("missing_member")
            return checks, errors
        if _REQUIRED_MEMBER in names:
            text = archive.read(_REQUIRED_MEMBER).decode("utf-8", errors="replace")
        claims_member = _find_zip_member(names, "deck_claims.json")
        if claims_member is not None:
            claims_bytes = archive.read(claims_member)

    if text is not None:
        missing = [token for token in _REQUIRED_TOKENS if token not in text.upper()]
        number_count = len(re.findall(r"\d+(?:\.\d+)?", text))
        content_ok = not missing and number_count >= 3
        checks.append(
            CheckResult(
                "deliverable_content",
                content_ok,
                "critical",
                "Calculation writeup must include GRAVITY, DEFLECTION, DIAPHRAGM, and CHORD plus at least three numeric results.",
                float(number_count),
                3.0,
            )
        )
        if missing:
            errors.append("missing_tokens:" + ",".join(missing))
        if number_count < 3:
            errors.append("insufficient_numeric_results")
        basis_issues = _text_basis_issues(text)
        if basis_issues:
            checks.append(
                _fail(
                    "deliverable_basis",
                    "critical",
                    f"{_REQUIRED_MEMBER} rejected: " + "; ".join(basis_issues),
                    0.0,
                    1.0,
                )
            )
            errors.extend(basis_issues)

    if claims_bytes is not None:
        claim_checks, claim_errors = _evaluate_deck_claims(claims_bytes)
        checks.extend(claim_checks)
        errors.extend(claim_errors)
    return checks, errors


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict:
    """Verify the task ZIP exists under root_dir and carries a numeric deck-design writeup."""
    root = Path(root_dir)
    checks: list[CheckResult] = []
    errors: list[str] = []
    for deliverable in TASK_SPEC["deliverables"]:
        target = _resolve_submission(root, deliverable)
        file_checks, file_errors = _check_zip(target)
        checks.extend(file_checks)
        errors.extend(file_errors)
    message = final_message or ""
    if message.strip() and (
        any(flag in message.lower() for flag in ("todo", "placeholder", "not calculated"))
        or _TEXT_NONFINITE_RE.search(message)
    ):
        checks.append(_fail("final_message", "major", "Final message is incomplete or reports non-finite results.", 0.0, 1.0))
        errors.append("incomplete_final_message")
    if not checks:
        checks.append(_fail("deliverable_exists", "critical", "No deliverables were declared.", 0.0, 1.0))
        errors.append("no_deliverables")
    passed_count = sum(1 for item in checks if item.passed)
    score = passed_count / float(len(checks))
    return {
        "passed": not errors and all(item.passed for item in checks),
        "score_estimate": score,
        "checks": [item.as_dict() for item in checks],
        "blocking_errors": errors,
    }
