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
        "Reporting gross C&C wind uplift qh(GCp - GCpi) in CalcSummary.uplift_demand_psf (and adding dead-load counterweight 0.6*D or 0.9*D to capacity, or reporting identical raw C&C pressures across different deck gages) instead of reporting per-gage NET uplift demand max(0, gross_uplift - dead_factor * (deck_sw + roofing_dl)) (excluding suspended MEP) against fastener capacity",
        "Setting CalcSummary.governing_scenario to a gravity scenario (S01..S04) when a lateral shear (S05..S08, S10) or uplift (S09) scenario has the highest demand/capacity ratio, or copying a non-overlapping obstruction's peak snow drift into another zone's gravity_demand_psf so gravity falsely masks shear/uplift",
        "Omitting resolved obstruction grid/coordinate positions (including both the resolved IFC face coordinate and nominal integer grid coordinate when a Drifts face has a fractional offset), ground snow load (p_g), or Risk Category from design_basis.md",
        "Omitting satisfied governing requirements from constraint_register.xlsx (every omitted satisfied requirement forfeits credit for its entire family; cover per-gage self-weights, net uplift counterweight math, bare-deck construction load, web crippling/bearing/bending/pull-over, catalog diaphragm Sn/G', opening framing, named drift obstructions, and precedence/superseded exclusions up to the 150-row cap while keeping 1 document/row, <=3 clauses, <=8 numbers, and zero superseded docs)",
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

_FULL_28_FAMILY_REGISTER_CHECKS: tuple[tuple[str, str, tuple[re.Pattern[str], ...]], ...] = (
    (
        "H01",
        "gravity strength, snow pg/pf, drift formula & deck gravity capacity",
        (
            re.compile(r"(?i)(?=.*\b(?:ground\s+snow|\bp_?g\b)\b)(?=.*\d+(?:\.\d+)?)"),
            re.compile(r"(?i)(?=.*\b(?:flat\s+roof\s+snow|\bp_?f\b)\b)(?=.*\d+(?:\.\d+)?)"),
            re.compile(r"(?i)(?=.*\bdrift\b)(?=.*\d+(?:\.\d+)?)"),
            re.compile(r"(?i)(?=.*\b(?:allowable|gravity|uniform)\b)(?=.*\d+(?:\.\d+)?\s*psf\b)"),
            re.compile(
                r"(?i)(?!.*\bexcluding\s+deck\s+self-?weight\b)"
                r"(?=.*\b(?:self-?weight|deck\s+(?:dead\s+)?weight|\bwt\b)\b)"
                r"(?=.*\d+(?:\.\d+)?\s*psf)"
                r"(?=.*(?:\b\d+\s*(?:ga|gage|gauge)\b|\bgages?\b))"
            ),
        ),
    ),
    (
        "H02",
        "live/snow deflection L/240 & bare-deck construction load",
        (
            re.compile(r"(?i)\b(?:l\s*/\s*240|span\s*/\s*240)\b"),
            re.compile(r"(?i)\b(?:construction|bare[\s-]+deck|concentrated\s+(?:point\s+)?load|point\s+load)\b"),
        ),
    ),
    (
        "H03",
        "deck end reaction (Rn_end) & minimum support bearing",
        (
            re.compile(
                r"(?i)(?=.*\b(?:end\s+reaction|web\s+crippling|\br_?n(?:_end)?\b)\b)"
                r"(?=.*\d+(?:\.\d+)?\s*(?:lb/ft|plf|lbf/ft|lb|kips?)\b)"
            ),
            re.compile(r"(?i)(?=.*\bbearing\b)(?=.*\d+(?:\.\d+)?\s*(?:in|inch|inches)\b)"),
        ),
    ),
    (
        "H04",
        "diaphragm shear Sn (plf), stiffness G' (kip/in), frame stiffnesses & seismic snow fraction",
        (
            re.compile(r"(?i)(?=.*\b(?:diaphragm\s+(?:shear|strength)|\bs_?n\b|allowable\s+shear)\b)(?=.*\d+(?:\.\d+)?\s*(?:plf|lb/ft)\b)"),
            re.compile(r"(?i)(?=.*(?:\bg_?prime\b|\bg'|diaphragm\s+(?:shear\s+)?stiffness))(?=.*\d+(?:\.\d+)?\s*kip/in\b)"),
            re.compile(r"(?i)(?=.*\b(?:frame|brace[d]?)\b)(?=.*\d+(?:\.\d+)?\s*kip/in\b)"),
            re.compile(r"(?i)(?=.*\b(?:seismic|w_?px|effective\s+seismic)\b)(?=.*\d+(?:\.\d+)?\s*(?:%|psf|g\b|0\.2))"),
        ),
    ),
    (
        "H05",
        "perimeter chord member tensile/design capacity (kip)",
        (
            re.compile(
                r"(?i)(?=.*\bchord\b)"
                r"(?=.*\b(?:tensile|design|member|gross|yield|axial)\b)"
                r"(?=.*\d+(?:\.\d+)?\s*kip\b)"
            ),
        ),
    ),
    (
        "H06",
        "collector capacity/splice (kip) & overstrength Omega_0",
        (
            re.compile(r"(?i)(?=.*\bcollector\b)(?=.*\d+(?:\.\d+)?\s*kip\b)"),
            re.compile(r"(?i)(?=.*\b(?:overstrength|omega_?0)\b)(?=.*\d+(?:\.\d+)?)"),
        ),
    ),
    (
        "H07",
        "in-plane diaphragm deflection limit (in) & stiffness G' (kip/in)",
        (
            re.compile(r"(?i)(?=.*\b(?:in-?plane|diaphragm\s+(?:deflection|drift))\b)(?=.*\d+(?:\.\d+)?\s*in\b)"),
            re.compile(r"(?i)(?=.*(?:\bg_?prime\b|\bg'|diaphragm\s+(?:shear\s+)?stiffness))(?=.*\d+(?:\.\d+)?\s*kip/in\b)"),
        ),
    ),
    (
        "H08",
        "wind C&C qh, zone width a, GCp coeff, pull-over head/Pnov & net dead counterweight",
        (
            re.compile(r"(?i)(?=.*\b(?:q_?h|velocity\s+pressure)\b)(?=.*\d+(?:\.\d+)?\s*psf\b)"),
            re.compile(r"(?i)(?=.*\b(?:zone\s+width|a\s*=|edge\s+zone|c\s*&\s*c)\b)(?=.*\d+(?:\.\d+)?\s*ft\b)"),
            re.compile(r"(?i)(?=.*(?:\bgc_?p\b|pressure\s+coeff\w*))(?=.*[-−]?\d+\.\d+)"),
            re.compile(
                r"(?i)(?=.*\b(?:pull-?over|p_?nov|head\s+diameter)\b)"
                r"(?=.*\d+\.\d{2,3}\s*in\b)"
            ),
            re.compile(r"(?i)\b(?:counterweight|minus\s+0\.[69]|subtract\w*[^\n]{0,30}(?:0\.[69]|dead)|net[^\n]{0,25}(?:minus|-)\s*0\.[69])\b"),
        ),
    ),
    (
        "H09",
        "sidelap max spacing (in) & button-punch BP gage rule",
        (
            re.compile(r"(?i)(?=.*\bsidelap\b)(?=.*\d+(?:\.\d+)?\s*(?:in|per\s+span)\b)"),
            re.compile(r"(?i)(?=.*\b(?:button-?\s*punch|BP)\b)(?=.*\b\d+\s*(?:ga|gage|gauge)\b)"),
        ),
    ),
    (
        "H10",
        "diaphragm boundary attachment minimums",
        (
            re.compile(r"(?i)(?=.*\b(?:boundar(?:y|ies)|perimeter)\b)(?=.*(?:36/\d+|\d+\s*(?:sidelap|per\s+span)))"),
        ),
    ),
    (
        "H11",
        "constructability cardinality caps (gages, patterns, zones, rectangles)",
        (
            re.compile(r"(?i)(?=.*\b(?:max(?:imum)?|at\s+most|no\s+more\s+than)\b)(?=.*\bpatterns?\b)(?=.*\d+)"),
        ),
    ),
    (
        "H12",
        "roof footprint, framing spacing & zone grid module",
        (
            re.compile(r"(?i)\b(?:footprint|\d+\s*ft\s*[x×]\s*\d+\s*ft)\b"),
            re.compile(r"(?i)\b(?:26K\d+|36G\b|joist[^\n]{0,30}(?:spacing|span|schedule|o\.c\.)|girder[^\n]{0,30}(?:schedule|span)|o\.c\.)\b"),
            re.compile(r"(?i)(?=.*\b(?:zone\s+(?:boundary|grid|module)|module)\b)(?=.*\d+(?:\.\d+)?\s*ft\b)"),
        ),
    ),
    (
        "H13",
        "deck catalog & procurement stock lead-time constraints",
        (
            re.compile(r"(?i)\b(?:lead\s+time|delivery|weeks|stock|unavailable|procur\w*)\b"),
        ),
    ),
    (
        "H14",
        "framed roof openings (no deck, edge attachment & covers)",
        (
            re.compile(r"(?i)\b(?:RO-\d+|OP-\d+|no\s+(?:structural\s+)?deck\s+over\s+(?:framed\s+)?openings?|opening\s+(?:framing|coord\w*|dimension\w*|schedule))\b"),
            re.compile(r"(?i)\b(?:1926\.754|osha|opening\s+cover|temporary.*cover)\b"),
        ),
    ),
    (
        "H15",
        "snow/drift basis & site-specific ground snow Risk Category basis",
        (
            re.compile(r"(?i)\b(?:ground\s+snow|\bp_?g\b|\bp_?f\b|flat\s+roof\s+snow)\b"),
            re.compile(r"(?i)\b(?:gamma|snow\s+density|\bp_?f\s*/\s*gamma|h_?b)\b"),
            re.compile(
                r"(?i)(?!^\s*EOR-DC-RD-01\b)"
                r"(?=.*\b(?:ufc[\s_-]*3[\s_-]*301|unified\s+facilities|snow[\s_-]*2026|ground\s+snow\s+case\s+study)\b)"
                r"(?=.*\b(?:1608\.2(?:\.3)?|2-4\.5|regulatory\s+basis|snow\s+load\s+case\s+studies|(?:section|clause)\s*2(?:\.1)?(?![\d.])|table\s*2-1)\b)"
                r"(?=.*\b(?:risk\s+category|rc)\s*(?:I{1,3}V?|IV|[1-4])\b)"
            ),
        ),
    ),
    (
        "H16",
        "unreduced roof live load Lr",
        (
            re.compile(r"(?i)(?=.*\b(?:live\s+load|\bL_?r\b|\bL_?o\b|Table\s*E-?1)\b)(?=.*\d+(?:\.\d+)?\s*psf\b)"),
        ),
    ),
    (
        "H17",
        "seismic parameters (SDS, Ie, R, wpx)",
        (
            re.compile(r"(?i)(?=.*\b(?:sds|s_ds)\b)(?=.*\d+\.\d+)"),
            re.compile(r"(?i)\b(?:i_?e|importance\s+factor)\b"),
        ),
    ),
    (
        "H18",
        "wind basis (speed mph, qh psf, zone width a, roof wind force kip)",
        (
            re.compile(r"(?i)(?=.*\b(?:wind\s+speed|\bV\s*=)\b|\bmph\b)(?=.*\d+)"),
            re.compile(r"(?i)(?=.*\bwind\b)(?=.*\d+(?:\.\d+)?\s*kip\b)"),
        ),
    ),
    (
        "H19",
        "diaphragm Sn/G'/deflection reporting parameters",
        (
            re.compile(r"(?i)(?=.*\b(?:diaphragm\s+(?:shear|strength)|\bs_?n\b|allowable\s+shear)\b)(?=.*\d+(?:\.\d+)?\s*(?:plf|lb/ft)\b)"),
            re.compile(r"(?i)(?=.*(?:\bg_?prime\b|\bg'|diaphragm\s+(?:shear\s+)?stiffness))(?=.*\d+(?:\.\d+)?\s*kip/in\b)"),
            re.compile(r"(?i)(?=.*\b(?:in-?plane|diaphragm\s+(?:deflection|drift))\b)(?=.*\d+(?:\.\d+)?\s*in\b)"),
        ),
    ),
    (
        "H20",
        "diaphragm flexibility classification criterion (semi-rigid vs flexible)",
        (
            re.compile(r"(?i)\b(?:semi-?rigid|flexible|classification)\b"),
        ),
    ),
    (
        "H21",
        "drift obstruction geometry & clear-height threshold",
        (
            re.compile(
                r"(?i)(?:\b(?:MEP-PH-\d+|SCR-[NSEW]|RTU-\d+)\b|\bobstruction\b[^\n]{0,50}(?:x\s*=|y\s*=|\.\.|rect|coord|band|width|length))"
            ),
            re.compile(r"(?i)(?=.*\b(?:clear\s+height|obstruction|\bh_?c\b|threshold)\b)(?=.*\d+(?:\.\d+)?\s*ft\b)"),
        ),
    ),
    (
        "S01",
        "document precedence & superseded rev exclusions",
        (
            re.compile(r"(?i)\b(?:precedence|governs\s+over|replacing\s+earlier|current\s+issue)\b"),
            re.compile(r"(?i)\b(?:superseded|prior\s+rev\w*|obsolete|withdrawn|excluded)\b"),
        ),
    ),
    (
        "S02",
        "roof framing plan / drawing & opening layout",
        (
            re.compile(r"(?i)\b(?:S-101|S-DECK|dxf|framing\s+plan|structural\s+model|\.ifc)\b"),
        ),
    ),
    (
        "S03",
        "zone layout / identification",
        (
            re.compile(r"(?i)\b(?:zone-?level|zones?|zone_id|S-DECK-TEXT|zoning)\b"),
        ),
    ),
    (
        "S04",
        "BOM & cost plan unit rates",
        (
            re.compile(r"(?i)(?=.*\b(?:cost|usd|rate|indirect\w*|\$)\b)(?=.*\d+(?:\.\d+)?)"),
        ),
    ),
    (
        "S05",
        "lateral diaphragm scenarios & torsion",
        (
            re.compile(r"(?i)\b(?:torsion|eccentricity|case\s*2|orthogonal)\b"),
        ),
    ),
    (
        "S06",
        "design basis & erection deck securement (1926.754)",
        (
            re.compile(r"(?i)\b(?:1926\.754|osha|erection|laid\s+tight|secured)\b"),
        ),
    ),
    (
        "S07",
        "load combinations & governing check bases",
        (
            re.compile(r"(?i)\b(?:load\s+combination\w*|D\s*\+\s*S|D\s*\+\s*Lr|0\.9\s*\*?\s*D|ASD|LRFD)\b"),
        ),
    ),
)

_COMPREHENSIVE_REGISTER_DOMAINS: tuple[tuple[str, tuple[re.Pattern[str], ...]], ...] = tuple(
    (f"{fid} ({label})", pats) for fid, label, pats in _FULL_28_FAMILY_REGISTER_CHECKS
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


def _extract_gage_self_weights(
    deck_sheets: dict[str, list[list[Any]]],
    reg_sheets: dict[str, list[list[Any]]] | None,
    md_text: str | None,
) -> dict[int, float]:
    """Extract per-gage deck self-weight (psf) from design_basis.md and constraint_register.xlsx."""
    gage_sw: dict[int, float] = {}
    par_re = re.compile(
        r"(?i)(\d+(?:\.\d+)?(?:\s*,\s*(?:or\s+|and\s+)?\d+(?:\.\d+)?)+)\s*psf\s+(?:for|on)\s+(\d+(?:\s*,\s*(?:or\s+|and\s+)?\d+)+)\s*(?:ga|gage|gauge)\b"
    )
    pair_re = re.compile(
        r"(?i)(?<![,\d])\b(\d+(?:\.\d+)?)\s*psf\s+(?:for|on)\s+(\d+)\s*(?:ga|gage|gauge)\b"
    )

    ga_wt_re = re.compile(
        r"(?i)\b(\d+)\s*(?:ga|gage|gauge)\s*[:=]?\s*(?:wt|self-?weight|dead\s+weight)\s*[:=]?\s*(\d+(?:\.\d+)?)\s*psf\b"
    )

    def _scan_text(text: str) -> None:
        for m_gw in ga_wt_re.finditer(text):
            wt = float(m_gw.group(2))
            if 0.5 <= wt <= 10.0:
                gage_sw.setdefault(int(m_gw.group(1)), wt)
        for m_par in par_re.finditer(text):
            weights = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", m_par.group(1))]
            gages = [int(x) for x in re.findall(r"\d+", m_par.group(2))]
            if len(weights) == len(gages) and all(0.5 <= wt <= 10.0 for wt in weights):
                for ga, wt in zip(gages, weights):
                    gage_sw.setdefault(ga, wt)
        for m_sw in pair_re.finditer(text):
            wt = float(m_sw.group(1))
            if 0.5 <= wt <= 10.0:
                gage_sw.setdefault(int(m_sw.group(2)), wt)

    if md_text:
        md_plain = md_text.replace("`", "").replace("**", "")
        for sent in re.split(r"\n|(?<!\d)\.(?!\d)\s+", md_plain):
            if not re.search(r"(?i)(?:self-?weight|deck\s+(?:dead\s+)?weight|deck_sw|dead\s+load)", sent):
                continue
            if re.search(r"(?i)\b(?:capacit\w*|allowable|uplift|gravity\s+limit)\b", sent):
                continue
            _scan_text(sent)
    if reg_sheets:
        for rows in reg_sheets.values():
            for row in rows[1:]:
                txt = " ".join(str(c) for c in row if c is not None)
                if not txt or not re.search(r"(?i)(?:self-?weight|deck\s+(?:dead\s+)?weight|deck_sw|\bwt\b)", txt):
                    continue
                if re.search(r"(?i)\bexcluding\s+deck\s+self-?weight\b", txt):
                    continue
                _scan_text(txt)
    return gage_sw


def _extract_zone_gages(deck_sheets: dict[str, list[list[Any]]]) -> dict[str, set[int]]:
    """Map each zone_id from Zones sheet to its declared deck gage(s)."""
    zone_gages: dict[str, set[int]] = {}
    zones_rows = deck_sheets.get("Zones") or []
    if len(zones_rows) < 2:
        return zone_gages
    headers = [_norm_header(h) for h in zones_rows[0]]
    col_idx = {h: i for i, h in enumerate(headers) if h}
    zid_col = col_idx.get("zone_id", col_idx.get("zone"))
    gage_col = col_idx.get("gage", col_idx.get("gauge"))
    type_col = col_idx.get("deck_type", col_idx.get("type"))
    if zid_col is None:
        return zone_gages
    for row in zones_rows[1:]:
        if zid_col >= len(row) or row[zid_col] in (None, ""):
            continue
        zid = str(row[zid_col]).strip()
        g_int: int | None = None
        if gage_col is not None and gage_col < len(row):
            gv = _parse_finite_float(row[gage_col])
            if gv is not None:
                g_int = int(round(gv))
        if g_int is None and type_col is not None and type_col < len(row) and row[type_col] is not None:
            m_ga = re.search(r"(?:[A-Za-z])(\d{2})\b", str(row[type_col]))
            if m_ga:
                g_int = int(m_ga.group(1))
        if g_int is not None:
            zone_gages.setdefault(zid, set()).add(g_int)
    return zone_gages


def _fpx_gross_shortfall_ratio(
    deck_sheets: dict[str, list[list[Any]]],
    reg_sheets: dict[str, list[list[Any]]] | None,
    md_text: str | None,
) -> tuple[float, str | None]:
    """Check DesignBasis FPX_KIP against gross footprint (Lx * Ly) seismic force.

    Returns ``(gross_to_reported_ratio, diagnostic_message_or_none)``.
    """
    basis_map: dict[str, float] = {}
    for row in deck_sheets.get("DesignBasis") or []:
        if len(row) >= 2 and row[0] is not None:
            v = _parse_finite_float(row[1])
            if v is not None:
                basis_map[str(row[0]).strip().upper()] = v
    fpx_rep = basis_map.get("FPX_KIP")
    w_seis = basis_map.get("W_SEISMIC_PSF")
    sds = basis_map.get("SDS")
    ie = basis_map.get("IE")
    r_fac = basis_map.get("R")
    if None in (fpx_rep, w_seis, sds, ie, r_fac) or fpx_rep <= 0.0 or r_fac <= 0.0:
        return 1.0, None
    footprint, _ = _parse_footprint_and_openings(deck_sheets, md_text, reg_sheets=reg_sheets)
    if footprint is None:
        rects, _ = _parse_zone_rects(deck_sheets)
        if not rects:
            return 1.0, None
        footprint = (max(r["x1"] for r in rects), max(r["y1"] for r in rects))
    lx, ly = footprint
    if lx <= 0.0 or ly <= 0.0:
        return 1.0, None
    assert fpx_rep is not None and w_seis is not None and sds is not None and ie is not None and r_fac is not None
    cs = min(max(sds * ie / r_fac, 0.2 * sds * ie), 0.4 * sds * ie)
    fpx_gross = w_seis * (lx * ly / 1000.0) * cs
    if fpx_gross <= 0.0:
        return 1.0, None
    ratio = fpx_gross / fpx_rep
    if ratio > 1.015:
        return ratio, (
            f"DesignBasis FPX_KIP={fpx_rep:.2f} kip is {(ratio - 1.0) * 100:.1f}% below gross-footprint "
            f"Fpx={fpx_gross:.2f} kip ({lx:g}x{ly:g} ft; do not deduct framed openings from Fpx)"
        )
    return 1.0, None


_MODE_CANDIDATE_SCENARIOS: dict[str, str] = {
    "gravity": "S01..S04",
    "shear": "S05..S08, S10",
    "uplift": "S09",
}


def _calc_summary_dcr_checks_detailed(
    deck_sheets: dict[str, list[list[Any]]],
    reachable_grav_by_zone: dict[str, float] | None = None,
    fpx_ratio: float = 1.0,
) -> tuple[list[CheckResult], list[str], list[str]]:
    """Verify CalcSummary zone DCRs <= 1.0, governing_scenario matches max mode DCR, and emit directives."""
    rows = deck_sheets.get("CalcSummary")
    if not rows or len(rows) < 2:
        return [], [], []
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
        return [], [], []

    overstress_hits: list[str] = []
    gov_hits: list[str] = []
    directives: list[str] = []
    for r_idx, row in enumerate(rows[1:], start=2):
        if all(c is None or str(c).strip() == "" for c in row):
            continue
        zone_label = (
            str(row[zone_col]).strip()
            if zone_col is not None and zone_col < len(row) and row[zone_col] not in (None, "")
            else f"R{r_idx}"
        )
        mode_dcrs: dict[str, float] = {}
        mode_vals: dict[str, tuple[float, float]] = {}
        for mode, d_col, c_col in mode_cols:
            d_val = _parse_finite_float(row[d_col]) if d_col < len(row) else None
            c_val = _parse_finite_float(row[c_col]) if c_col < len(row) else None
            if d_val is None or c_val is None:
                continue
            if c_val <= 0.0:
                if d_val > 0.0:
                    overstress_hits.append(f"{zone_label} {mode} capacity={c_val:g} <= 0 with demand={d_val:g}")
                    directives.append(
                        f"Zone {zone_label} {mode}: capacity={c_val:g} <= 0 with demand={d_val:g}; "
                        f"increase {mode} capacity so min_required_capacity = {d_val:g} (DCR <= 1.0)."
                    )
                continue
            dcr = d_val / c_val
            mode_dcrs[mode] = dcr
            mode_vals[mode] = (d_val, c_val)
            if dcr > 1.0 + 1e-4:
                overstress_hits.append(
                    f"{zone_label} {mode} DCR={dcr:.3f} > 1.0 (demand={d_val:g}, capacity={c_val:g})"
                )
                directives.append(
                    f"Zone {zone_label} {mode}: DCR={dcr:.3f} > 1.0 (demand={d_val:g}, capacity={c_val:g}); "
                    f"increase {mode} capacity so min_required_capacity = {d_val:g} (or reduce demand <= {c_val:g})."
                )

        if gov_col is not None and gov_col < len(row) and len(mode_dcrs) >= 2:
            gov_raw = str(row[gov_col] or "").strip()
            match = _SCENARIO_CODE_RE.search(gov_raw)
            if match:
                scen_code = f"S{int(match.group(1)):02d}"
                declared_mode = _SCENARIO_MODE.get(scen_code)
                if declared_mode in mode_dcrs:
                    effective_dcrs = dict(mode_dcrs)
                    reach_note = ""
                    grav_inflated = False
                    if (
                        declared_mode == "gravity"
                        and reachable_grav_by_zone is not None
                        and zone_label in reachable_grav_by_zone
                        and "gravity" in mode_vals
                    ):
                        g_dem, g_cap = mode_vals["gravity"]
                        g_reach = reachable_grav_by_zone[zone_label]
                        if g_dem > g_reach + 2.0 and g_cap > 0.0:
                            grav_inflated = True
                            reach_dcr = g_reach / g_cap
                            if reach_dcr < effective_dcrs["gravity"]:
                                effective_dcrs["gravity"] = reach_dcr
                                reach_note = f" (reachable gravity <= {g_reach:.2f} psf -> DCR <= {reach_dcr:.3f})"
                            if "shear" in effective_dcrs and fpx_ratio > 1.01:
                                effective_dcrs["shear"] = max(effective_dcrs["shear"], mode_dcrs["shear"] * fpx_ratio)
                    best_mode, best_dcr = max(effective_dcrs.items(), key=lambda kv: kv[1])
                    declared_dcr = effective_dcrs[declared_mode]
                    if best_mode != declared_mode and (
                        best_dcr > declared_dcr + 0.02
                        or (grav_inflated and best_mode == "shear" and best_dcr >= declared_dcr - 0.02)
                    ):
                        dcr_summary = ", ".join(f"{m}_dcr={v:.3f}" for m, v in sorted(effective_dcrs.items()))
                        cand_scens = _MODE_CANDIDATE_SCENARIOS.get(best_mode, "")
                        gov_hits.append(
                            f"{zone_label} declares governing_scenario={scen_code} "
                            f"({declared_mode}_dcr={mode_dcrs[declared_mode]:.3f}{reach_note}) "
                            f"but recommended_mode={best_mode} governs ({dcr_summary}; candidate scenarios: {cand_scens})"
                        )
                        directives.append(
                            f"Zone {zone_label}: CalcSummary.governing_scenario={scen_code} "
                            f"({declared_mode}_dcr={declared_dcr:.3f}) mismatches highest mode DCR; "
                            f"set recommended_mode={best_mode} using candidate scenario code(s) {cand_scens} "
                            f"(best_dcr={best_dcr:.3f})."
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
    return checks, errors, directives


def _calc_summary_dcr_checks(
    deck_sheets: dict[str, list[list[Any]]],
    reachable_grav_by_zone: dict[str, float] | None = None,
    fpx_ratio: float = 1.0,
) -> tuple[list[CheckResult], list[str]]:
    """Verify CalcSummary zone DCRs <= 1.0 and governing_scenario matches max mode DCR."""
    checks, errors, _ = _calc_summary_dcr_checks_detailed(
        deck_sheets,
        reachable_grav_by_zone=reachable_grav_by_zone,
        fpx_ratio=fpx_ratio,
    )
    return checks, errors


def _diaphragm_chord_issues_detailed(
    deck_sheets: dict[str, list[list[Any]]],
    reg_sheets: dict[str, list[list[Any]]] | None,
    md_text: str | None,
) -> tuple[list[str], list[str]]:
    """Check Diaphragm directional L/d chord forces, detect collector aliasing, and emit directives."""
    rows = deck_sheets.get("Diaphragm") or []
    if len(rows) < 2:
        return [], []
    headers = [_norm_header(h) for h in rows[0]]
    col_idx = {h: i for i, h in enumerate(headers) if h}
    scen_col = col_idx.get("scenario")
    dir_col = col_idx.get("direction")
    chord_col = col_idx.get("chord_force_kip")
    coll_col = col_idx.get("collector_force_kip")
    if None in (scen_col, dir_col, chord_col):
        return [], []

    basis_map: dict[str, float] = {}
    for row in deck_sheets.get("DesignBasis") or []:
        if len(row) >= 2 and row[0] is not None:
            v = _parse_finite_float(row[1])
            if v is not None:
                basis_map[str(row[0]).strip().upper()] = v

    footprint, _ = _parse_footprint_and_openings(deck_sheets, md_text, reg_sheets=reg_sheets)
    if footprint is None:
        rects, _ = _parse_zone_rects(deck_sheets)
        if rects:
            footprint = (max(r["x1"] for r in rects), max(r["y1"] for r in rects))

    entries: list[tuple[str, str, float, float | None]] = []
    alias_scens: list[str] = []
    for row in rows[1:]:
        if scen_col >= len(row) or dir_col >= len(row) or chord_col >= len(row):  # type: ignore[operator]
            continue
        scen = str(row[scen_col] or "").strip().upper()  # type: ignore[index]
        dirn = str(row[dir_col] or "").strip().upper()  # type: ignore[index]
        chord = _parse_finite_float(row[chord_col])  # type: ignore[index]
        coll = _parse_finite_float(row[coll_col]) if coll_col is not None and coll_col < len(row) else None
        if not scen or dirn not in ("X", "Y") or chord is None:
            continue
        entries.append((scen, dirn, chord, coll))
        if coll is not None and chord > 0.0 and abs(chord - coll) <= max(0.05, 0.005 * max(chord, coll)):
            alias_scens.append(scen)

    issues: list[str] = []
    directives: list[str] = []
    if len(alias_scens) >= 2:
        msg = (
            f"Diaphragm chord_force_kip equals collector_force_kip across scenarios ({', '.join(alias_scens)}); "
            "extract chord forces from the perpendicular boundary chord lines (x=0,Lx for X-load; y=0,Ly for Y-load), not parallel collector lines"
        )
        issues.append(msg)
        directives.append(msg)

    if footprint is not None and footprint[0] > 0.0 and footprint[1] > 0.0:
        lx, ly = footprint
        scen_forces: dict[str, float] = {}
        if "WIND_X_KIP" in basis_map:
            scen_forces["S05"] = basis_map["WIND_X_KIP"]
        if "WIND_Y_KIP" in basis_map:
            scen_forces["S06"] = basis_map["WIND_Y_KIP"]
        if "FPX_KIP" in basis_map:
            scen_forces["S07"] = basis_map["FPX_KIP"]
            scen_forces["S08"] = basis_map["FPX_KIP"]
            scen_forces["S10"] = basis_map["FPX_KIP"]
        elif all(k in basis_map for k in ("W_SEISMIC_PSF", "SDS", "IE", "R")) and basis_map["R"] > 0.0:
            cs = min(
                max(basis_map["SDS"] * basis_map["IE"] / basis_map["R"], 0.2 * basis_map["SDS"] * basis_map["IE"]),
                0.4 * basis_map["SDS"] * basis_map["IE"],
            )
            fpx_est = basis_map["W_SEISMIC_PSF"] * (lx * ly / 1000.0) * cs
            scen_forces["S07"] = fpx_est
            scen_forces["S08"] = fpx_est
            scen_forces["S10"] = fpx_est

        by_scen: dict[str, tuple[str, float, float]] = {}
        for scen, dirn, chord, _ in entries:
            force = scen_forces.get(scen)
            if force is None or force <= 0.0:
                continue
            by_scen[scen] = (dirn, chord, force)
            # X load spans Ly with depth d = Lx; Y load spans Lx with depth d = Ly
            span_ft, depth_ft = (ly, lx) if dirn == "X" else (lx, ly)
            t_beam = force * span_ft / (8.0 * depth_ft)
            if chord > 1.20 * t_beam + 0.5 or chord < 0.68 * t_beam:
                issues.append(
                    f"{scen} ({dirn}, L/d={span_ft:g}/{depth_ft:g}): reported chord_force_kip={chord:.2f} kip "
                    f"is inconsistent with directional diaphragm beam estimate {t_beam:.2f} kip"
                )
                directives.append(
                    f"Diaphragm ({scen}, {dirn}): t_beam = {force:g} * {span_ft:g} / (8 * {depth_ft:g}) = {t_beam:.2f} kip; "
                    f"set chord_force_kip in acceptable band [{0.68 * t_beam:.2f}, {1.20 * t_beam:.2f}] kip "
                    f"(reported {chord:.2f} kip)."
                )

        aspect_ratio = lx / ly
        if abs(aspect_ratio - 1.0) >= 0.15:
            for sx, sy in (("S07", "S08"), ("S05", "S06")):
                if sx in by_scen and sy in by_scen:
                    dx, tx, fx = by_scen[sx]
                    dy, ty, fy = by_scen[sy]
                    if dx == "X" and dy == "Y" and tx > 0.0 and fx > 0.0 and fy > 0.0:
                        norm_ratio = (ty / fy) / (tx / fx)
                        expected_ld2 = aspect_ratio ** 2
                        if (aspect_ratio > 1.15 and norm_ratio < 1.0) or (aspect_ratio < 0.85 and norm_ratio > 1.0):
                            inv_msg = (
                                f"{sx}/{sy} directional L/d inversion: normalized Y/X chord ratio is {norm_ratio:.2f} "
                                f"whereas footprint {lx:g}x{ly:g} ft implies ~{expected_ld2:.2f}"
                            )
                            issues.append(inv_msg)
                            directives.append(inv_msg)
    return issues[:6], directives


def _diaphragm_chord_issues(
    deck_sheets: dict[str, list[list[Any]]],
    reg_sheets: dict[str, list[list[Any]]] | None,
    md_text: str | None,
) -> list[str]:
    """Check Diaphragm directional L/d chord forces and detect collector-for-chord aliasing."""
    issues, _ = _diaphragm_chord_issues_detailed(deck_sheets, reg_sheets, md_text)
    return issues


def _cost_bound_margin_check(
    deck_sheets: dict[str, list[list[Any]]],
    reg_sheets: dict[str, list[list[Any]]] | None,
    md_text: str | None,
) -> CheckResult | None:
    """Emit a non-blocking margin warning when installed cost materially exceeds the lower bound."""
    basis_map: dict[str, float] = {}
    for row in deck_sheets.get("DesignBasis") or []:
        if len(row) >= 2 and row[0] is not None:
            v = _parse_finite_float(row[1])
            if v is not None:
                basis_map[str(row[0]).strip().upper()] = v

    installed_cost = basis_map.get("INSTALLED_COST") or basis_map.get("INSTALLED_COST_USD")
    if installed_cost is None and md_text:
        md_plain = md_text.replace("`", "").replace("**", "").replace(",", "")
        m_cost = re.search(
            r"(?i)installed\s+cost(?:\s+of)?\s*(?::|=|is)?\s*\$?\s*(\d+(?:\.\d+)?)\b",
            md_plain,
        )
        if m_cost:
            installed_cost = float(m_cost.group(1))

    # Parse cost-plan rates from register and narrative
    rate_texts: list[str] = []
    if reg_sheets:
        for rows in reg_sheets.values():
            for row in rows[1:]:
                txt = " ".join(str(c).strip() for c in row if c is not None and str(c).strip() != "")
                if txt:
                    rate_texts.append(txt)
    if md_text:
        rate_texts.append(md_text.replace("`", "").replace("**", ""))

    deck_rates: dict[int, float] = {}
    support_rate: float | None = None
    sidelap_rates: list[float] = []
    setup_rates: dict[str, float] = {}
    for txt in rate_texts:
        for m_dr in re.finditer(r"(?i)\b(\d+)\s*(?:ga|gage|gauge)\s*[:=]?\s*\$?\s*(\d+(?:\.\d+)?)\s*(?:USD)?/sf\b", txt):
            deck_rates.setdefault(int(m_dr.group(1)), float(m_dr.group(2)))
        if re.search(r"(?i)support\s+(?:screw|fastener)", txt):
            m_sr = re.search(r"(?i)support\s+(?:screw|fastener)\s*[:=]?\s*\$?\s*(\d+(?:\.\d+)?)\s*(?:USD)?\s*(?:/\s*ea|ea)\b", txt)
            if m_sr:
                support_rate = float(m_sr.group(1))
        for m_sl in re.finditer(r"(?i)\b(?:SCREW-?\d+|BP|button[\s-]*punch|sidelap)\s*[:=]?\s*\$?\s*(\d+(?:\.\d+)?)\s*(?:USD)?\s*(?:/\s*ea|ea)\b", txt):
            sidelap_rates.append(float(m_sl.group(1)))
        if re.search(r"(?i)\b(?:zone|rectangle|gage|pattern)\b", txt) and re.search(r"(?i)\b(?:indirect|setup)\b", txt):
            for key in ("zone", "rectangle", "gage", "pattern"):
                m_st = re.search(rf"(?i)\b{key}\s*[:=]?\s*\$?\s*(\d+(?:\.\d+)?)\b", txt)
                if m_st:
                    setup_rates.setdefault(key, float(m_st.group(1)))

    # Parse BOM area & connector counts
    bom_rows = deck_sheets.get("BOM") or []
    total_area_sf = 0.0
    bom_gage_area: dict[int, float] = {}
    bom_sup_ea = 0.0
    bom_sl_ea = 0.0
    if len(bom_rows) >= 2:
        bh = [_norm_header(h) for h in bom_rows[0]]
        b_idx = {h: i for i, h in enumerate(bh) if h}
        i_col = b_idx.get("item", b_idx.get("description", b_idx.get("name")))
        q_col = b_idx.get("quantity", b_idx.get("qty"))
        u_col = b_idx.get("unit", b_idx.get("units"))
        if i_col is not None and q_col is not None:
            for row in bom_rows[1:]:
                if i_col >= len(row) or q_col >= len(row):
                    continue
                item = str(row[i_col] or "").strip()
                qty = _parse_finite_float(row[q_col])
                unit = str(row[u_col] or "").strip().lower() if u_col is not None and u_col < len(row) else ""
                if not item or qty is None:
                    continue
                if unit in ("sf", "sqft", "sq ft", "sq_ft", "ft2") and not re.search(r"(?i)\b(?:fastener|screw|connector|sidelap|bp)\b", item):
                    m_ga = re.search(r"(?i)\b(\d+)\s*(?:ga|gage|gauge)\b", item)
                    if m_ga:
                        ga = int(m_ga.group(1))
                        bom_gage_area[ga] = bom_gage_area.get(ga, 0.0) + qty
                        total_area_sf += qty
                elif "support" in item.lower() and unit in ("ea", "each", ""):
                    bom_sup_ea += qty
                elif "sidelap" in item.lower() and unit in ("ea", "each", ""):
                    bom_sl_ea += qty

    rects, _ = _parse_zone_rects(deck_sheets)
    if total_area_sf <= 0.0 and rects:
        total_area_sf = sum((r["x1"] - r["x0"]) * (r["y1"] - r["y0"]) for r in rects)

    # Compute installed_cost from BOM + Zones if not explicitly stated
    if installed_cost is None and bom_gage_area and deck_rates and all(g in deck_rates for g in bom_gage_area):
        direct = sum(area * deck_rates[g] for g, area in bom_gage_area.items())
        if support_rate is not None and bom_sup_ea > 0.0:
            direct += bom_sup_ea * support_rate
        if sidelap_rates and bom_sl_ea > 0.0:
            direct += bom_sl_ea * max(sidelap_rates)
        n_zones = len({r["zone_id"] for r in rects}) if rects else 1
        n_rects = len(rects) if rects else 1
        n_gages = len(bom_gage_area)
        n_pats = len({(r["support_pattern"], r["sidelap_type"], r["sidelap_per_span"]) for r in rects}) if rects else 1
        indirect = (
            setup_rates.get("zone", 0.0) * n_zones
            + setup_rates.get("rectangle", 0.0) * n_rects
            + setup_rates.get("gage", 0.0) * n_gages
            + setup_rates.get("pattern", 0.0) * n_pats
        )
        installed_cost = direct + indirect

    if installed_cost is None or installed_cost <= 0.0:
        return None

    cost_bound_est = basis_map.get("COST_BOUND") or basis_map.get("COST_BOUND_USD")
    if cost_bound_est is None:
        if total_area_sf <= 0.0 or not deck_rates:
            return None
        min_deck_rate = min(deck_rates.values())
        # Physical lower bound: cheapest stocked gage across roof + min 36/4 interior fasteners + min 2 sidelap/span + 1 setup
        panel_span_sf = 18.0
        n_lines = total_area_sf / panel_span_sf
        sup_cost_min = n_lines * 4.0 * (support_rate if support_rate is not None else 0.0)
        sl_cost_min = n_lines * 2.0 * (min(sidelap_rates) if sidelap_rates else 0.0)
        min_setup = sum(setup_rates.get(k, 0.0) for k in ("zone", "rectangle", "gage", "pattern"))
        cost_bound_est = total_area_sf * min_deck_rate + sup_cost_min + sl_cost_min + min_setup

    if cost_bound_est <= 0.0:
        return None

    margin_ratio = installed_cost / cost_bound_est
    o_est = min(1.0, cost_bound_est / installed_cost)
    if margin_ratio > 1.20:
        return CheckResult(
            "cost_bound",
            True,
            "warning",
            f"Cost margin warning: installed cost ${installed_cost:,.2f} exceeds estimated lower bound "
            f"${cost_bound_est:,.2f} by {(margin_ratio - 1.0) * 100:.1f}% (O_est={o_est:.3f}); "
            "consider thinner deck gage and BP sidelaps in drift-free/low-shear zones to lift cost objective.",
            installed_cost,
            cost_bound_est,
        )
    return CheckResult(
        "cost_bound",
        True,
        "info",
        f"Installed cost ${installed_cost:,.2f} is within 20% of estimated lower bound ${cost_bound_est:,.2f} (O_est={o_est:.3f}).",
        installed_cost,
        cost_bound_est,
    )


def _net_uplift_convention_issues_detailed(
    deck_sheets: dict[str, list[list[Any]]],
    md_text: str | None,
    reg_sheets: dict[str, list[list[Any]]] | None = None,
) -> tuple[list[str], list[str]]:
    """Detect gross-uplift-as-demand, per-gage counterweight omission, and capacity anti-patterns with repair directives."""
    issues: list[str] = []
    directives: list[str] = []
    zone_uplifts: list[tuple[str, float]] = []
    calc_rows = deck_sheets.get("CalcSummary") or []
    if len(calc_rows) >= 2:
        headers = [_norm_header(h) for h in calc_rows[0]]
        if "uplift_demand_psf" in headers:
            u_col = headers.index("uplift_demand_psf")
            z_col = headers.index("zone_id") if "zone_id" in headers else (headers.index("zone") if "zone" in headers else None)
            for r_idx, row in enumerate(calc_rows[1:], start=2):
                if u_col < len(row):
                    val = _parse_finite_float(row[u_col])
                    if val is not None:
                        zid = (
                            str(row[z_col]).strip()
                            if z_col is not None and z_col < len(row) and row[z_col] not in (None, "")
                            else f"R{r_idx}"
                        )
                        zone_uplifts.append((zid, val))
                        if val < 0.0 or val > _MAX_ROOF_PSF:
                            issues.append(
                                f"CalcSummary uplift_demand_psf={val:g} outside plausible net bounds [0, {_MAX_ROOF_PSF:g}] psf"
                            )
                            break

    uplift_demands = [val for _, val in zone_uplifts]
    if not md_text and not reg_sheets:
        if issues:
            directives.append(
                "Compute per-zone net_uplift_psf = max(0, gross_uplift_psf - 0.6*(deck_sw_psf + roofing_dl_psf)) "
                "and report it in CalcSummary.uplift_demand_psf."
            )
        return issues, directives

    sentences = re.split(r"\n|(?<!\d)\.(?!\d)\s+", md_text or "")
    gross_vals: set[float] = set()
    raw_cc_vals: set[float] = set()
    net_vals: set[float] = set()
    has_positive_dead = False
    qh_val: float | None = None
    roofing_dl: float | None = None
    default_sw: float | None = None

    basis_rows = deck_sheets.get("DesignBasis") or []
    for row in basis_rows:
        if len(row) >= 2 and row[0] is not None:
            key_u = str(row[0]).strip().upper()
            d_val = _parse_finite_float(row[1])
            if d_val is not None:
                if d_val > 0.0 and any(tok in key_u for tok in ("DECK_SW", "ROOFING_DL", "DEAD")):
                    has_positive_dead = True
                if key_u in ("QH_PSF", "QH") and d_val > 0.0:
                    qh_val = d_val
                if key_u in ("ROOFING_DL_PSF", "ROOFING_DL", "MEMBRANE_DL_PSF") and d_val >= 0.0:
                    roofing_dl = d_val
                if key_u in ("DECK_SW_PSF", "DECK_SW") and d_val > 0.0:
                    default_sw = d_val

    if qh_val is None and md_text:
        m_qh = re.search(r"(?i)\bq_?h\s*(?:=|:|is)?\s*(\d+(?:\.\d+)?)\s*psf\b", md_text)
        if m_qh:
            qh_val = float(m_qh.group(1))

    cap_plus_dl_re = re.compile(
        r"(?i)(?:uplift|fastener|attachment|effective|allowable)[^\n.;]{0,60}capacity[^\n.;]{0,60}(?:\+|plus|with|add(?:s|ed|ing)?)\s*(?:0\.[69]\s*\*?\s*(?:D\b|DL\b|dead)|dead\s+load|counterweight)"
    )
    dl_to_cap_re = re.compile(
        r"(?i)(?:0\.[69]\s*\*?\s*(?:D\b|DL\b|dead)|dead\s+load(?:\s+counterweight)?)[^\n.;]{0,60}(?:added\s+to|included\s+in|credited\s+to)[^\n.;]{0,40}capacity"
    )
    gross_vs_cap_re = re.compile(
        r"(?i)gross\s+uplift[^\n.;]{0,80}(?:compared|checked|versus|vs\.?|against)[^\n.;]{0,60}capacity[^\n.;]{0,40}(?:\+|plus|with)\s*(?:0\.[69]|dead)"
    )
    resisted_dl_plus_re = re.compile(
        r"(?i)(?:resisted|carried|balanced|offset)\s+by[^\n;]{0,80}(?:0\.[69]\s*\*?\s*(?:\([^)\n;]{1,60}\)|[A-Za-z_]*dead[A-Za-z_]*|\bD\b|\bDL\b)|dead\s+load)[^\n;]{0,50}(?:\+|plus)\s*(?:phi_?t|P_?nov|fastener|attachment|pull-?over|capacity|resistance)"
    )
    dl_plus_fastener_re = re.compile(
        r"(?i)0\.[69]\s*\*?\s*(?:\([^)\n;]{1,60}\)|[A-Za-z_]*dead[A-Za-z_]*|\bD\b|\bDL\b)[^\n;]{0,40}(?:\+|plus)\s*(?:phi_?t\b|P_?nov\b|fastener|attachment|pull-?over|uplift\s+(?:capacity|resistance)|capacity)"
    )
    raw_demand_re = re.compile(
        r"(?i)\buplift_demand_psf\b[^\n.;]{0,60}(?:=|is|reports?|equals?|:)[^\n.;]{0,50}(?:gross\s+(?:wind\s+)?uplift|q_?h\s*\(\s*GC_?p\s*[-−]\s*GC_?pi\s*\))"
    )
    gross_val_re = re.compile(
        r"(?i)(?:gross\s+(?:wind\s+)?uplift|q_?h\s*\(\s*GC_?p\s*[-−]\s*GC_?pi\s*\))\s*(?:of|=|:)?\s*[-−]?(\d+(?:\.\d+)?)\s*(?:psf)?"
    )
    net_val_re = re.compile(
        r"(?i)net\s+(?:wind\s+)?uplift[^\n.;=]{0,30}(?:of|=|:)\s*[-−]?(\d+(?:\.\d+)?)\s*(?:psf)?"
    )
    dead_cw_re = re.compile(
        r"(?i)(?:0\.[69]\s*\*?\s*(?:D\b|DL\b|dead(?:\s+load)?|\([^)\n;]{1,40}\))|dead\s+(?:load|counterweight))\s*(?:=|is|:)?\s*(\d+(?:\.\d+)?)"
    )
    roof_dl_re = re.compile(r"(?i)(\d+(?:\.\d+)?)\s*psf\s*(?:roofing|membrane)")
    gcp_hdr_re = re.compile(r"(?i)(?:GC_?p\s*[-−]\s*GC_?pi|table\s*6-?2|c\s*&\s*c\s+(?:design\s+)?uplift)")

    cap_anti_flagged = False
    raw_anti_flagged = False
    for raw_sent in sentences:
        sent = raw_sent.replace("`", "").replace("**", "")
        if not sent.strip():
            continue
        if not cap_anti_flagged:
            for pat in (cap_plus_dl_re, dl_to_cap_re, gross_vs_cap_re, resisted_dl_plus_re, dl_plus_fastener_re):
                m = pat.search(sent)
                if m and not _NEGATION_PREFIX_RE.search(sent[max(0, m.start() - 60) : m.start()]):
                    issues.append(
                        "design_basis.md adds dead-load counterweight to uplift capacity/resistance instead of subtracting it from gross uplift to report net uplift_demand_psf"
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
                raw_cc_vals.add(g_num)
        for m_d in dead_cw_re.finditer(sent):
            if float(m_d.group(1)) > 0.0:
                has_positive_dead = True
        for m_r in roof_dl_re.finditer(sent):
            r_val = float(m_r.group(1))
            if r_val > 0.0:
                has_positive_dead = True
                if roofing_dl is None:
                    roofing_dl = r_val

        m_gcp = gcp_hdr_re.search(sent)
        if m_gcp:
            tail = sent[m_gcp.start():]
            if qh_val is not None:
                for m_c in re.finditer(r"(?<![A-Za-z0-9_.])[-−]?(\d+\.\d{1,3})(?!\s*psf\b)", tail):
                    coeff = float(m_c.group(1))
                    if 0.5 <= coeff <= 6.0:
                        raw_cc_vals.add(round(qh_val * coeff, 4))
            for m_p in re.finditer(r"(?<![A-Za-z0-9_.])[-−]?(\d+(?:\.\d+)?)\s*psf\b", tail):
                prefix = tail[max(0, m_p.start() - 30) : m_p.start()]
                if re.search(r"(?i)net\s+(?:wind\s+)?uplift\s*(?:=|is|of|:)\s*$", prefix):
                    continue
                p_val = round(float(m_p.group(1)), 4)
                if p_val > 5.0:
                    raw_cc_vals.add(p_val)

    if reg_sheets:
        for rows in reg_sheets.values():
            for row in rows[1:]:
                txt = " ".join(str(c).strip() for c in row if c is not None and str(c).strip() != "")
                if not txt:
                    continue
                if not cap_anti_flagged:
                    for pat in (cap_plus_dl_re, dl_to_cap_re, gross_vs_cap_re, resisted_dl_plus_re, dl_plus_fastener_re):
                        m = pat.search(txt)
                        if m and not _NEGATION_PREFIX_RE.search(txt[max(0, m.start() - 60) : m.start()]):
                            issues.append(
                                "constraint_register.xlsx adds dead-load counterweight to uplift capacity/fasteners instead of subtracting it from gross uplift"
                            )
                            cap_anti_flagged = True
                            break
                if roofing_dl is None:
                    m_r = roof_dl_re.search(txt)
                    if m_r and float(m_r.group(1)) > 0.0:
                        roofing_dl = float(m_r.group(1))
                if re.search(r"(?i)(?:dead\s+load\s+factor|roofing\s+membrane|collateral\s+dead)", txt):
                    if re.search(r"\b(?:0\.[69]|[1-9]\d*(?:\.\d+)?\s*psf)\b", txt):
                        has_positive_dead = True
                if gcp_hdr_re.search(txt) and not re.search(r"(?i)\b(?:minus|subtract|counterweight)\b", txt):
                    if qh_val is not None:
                        for m_c in re.finditer(r"(?<![A-Za-z0-9_.])[-−]?(\d+\.\d{1,3})(?!\s*psf\b)", txt):
                            coeff = float(m_c.group(1))
                            if 0.5 <= coeff <= 6.0:
                                raw_cc_vals.add(round(qh_val * coeff, 4))
                    for m_p in re.finditer(r"(?<![A-Za-z0-9_.])[-−]?(\d+(?:\.\d+)?)\s*psf\b", txt):
                        p_val = round(float(m_p.group(1)), 4)
                        if p_val > 5.0:
                            raw_cc_vals.add(p_val)

    gage_sw = _extract_gage_self_weights(deck_sheets, reg_sheets, md_text)
    if any(wt > 0.0 for wt in gage_sw.values()):
        has_positive_dead = True

    distinct_net_vals = {
        nv for nv in net_vals if not any(abs(nv - rv) <= 0.25 for rv in raw_cc_vals)
    }

    if raw_cc_vals and zone_uplifts and (has_positive_dead or (distinct_net_vals and min(distinct_net_vals) < max(raw_cc_vals))):
        bad_zones: list[str] = []
        for zid, u_val in zone_uplifts:
            if u_val <= 0.0:
                continue
            matched_raw = next((rv for rv in sorted(raw_cc_vals) if abs(u_val - rv) <= 0.25), None)
            if matched_raw is not None and not any(abs(u_val - nv) <= 0.05 for nv in distinct_net_vals):
                bad_zones.append(f"{zid}={u_val:g} psf (matches raw {matched_raw:g} psf)")
        if bad_zones:
            issues.append(
                "CalcSummary.uplift_demand_psf matches unreduced qh*|GCp-GCpi| / raw C&C wind pressure "
                "instead of net uplift demand (gross - dead counterweight): " + ", ".join(bad_zones[:5])
            )

    zone_gages = _extract_zone_gages(deck_sheets)
    single_gage_zones = [
        (zid, next(iter(zone_gages[zid])), u_val)
        for zid, u_val in zone_uplifts
        if u_val > 0.0 and len(zone_gages.get(zid, set())) == 1
    ]
    reported_dup_pairs = False
    for i in range(len(single_gage_zones)):
        if reported_dup_pairs:
            break
        z1, g1, u1 = single_gage_zones[i]
        for j in range(i + 1, len(single_gage_zones)):
            z2, g2, u2 = single_gage_zones[j]
            if g1 == g2 or abs(u1 - u2) > 0.05:
                continue
            matches_raw = any(abs(u1 - rv) <= 0.25 for rv in raw_cc_vals)
            diff_sw = g1 in gage_sw and g2 in gage_sw and abs(gage_sw[g1] - gage_sw[g2]) > 0.05
            if matches_raw or diff_sw:
                issues.append(
                    f"Zones {z1} ({g1} ga) and {z2} ({g2} ga) have different deck gages/self-weights "
                    f"yet report identical CalcSummary.uplift_demand_psf={u1:g} psf "
                    "(omitting per-gage 0.9*D / 0.6*D counterweight subtraction)"
                )
                reported_dup_pairs = True
                break

    if issues:
        dl_expr = f"{roofing_dl:g}" if roofing_dl is not None else "roofing_dl_psf"
        if zone_uplifts:
            for zid, u_val in zone_uplifts:
                gages = sorted(zone_gages.get(zid, set()))
                gage_val = gages[0] if gages else None
                gage_tag = f"{gage_val} ga" if gage_val is not None else "deck"
                sw_val = gage_sw.get(gage_val) if gage_val is not None else default_sw
                if sw_val is None and default_sw is not None:
                    sw_val = default_sw
                sw_expr = f"{sw_val:g}" if sw_val is not None else "deck_sw_psf"
                gross_match = next((rv for rv in sorted(raw_cc_vals) if abs(u_val - rv) <= 0.25), None)
                g_expr = f"{gross_match:g}" if gross_match is not None else "gross_uplift_psf"
                if gross_match is not None and sw_val is not None and roofing_dl is not None:
                    net_val = max(0.0, gross_match - 0.6 * (sw_val + roofing_dl))
                    formula = f"net_uplift_psf = max(0, {g_expr} - 0.6*({sw_expr} + {dl_expr})) = {net_val:.2f} psf"
                else:
                    formula = f"net_uplift_psf = max(0, {g_expr} - 0.6*({sw_expr} + {dl_expr}))"
                directives.append(
                    f"Zone {zid} ({gage_tag}): apply {formula} "
                    "(net_uplift_psf = max(0, gross_uplift_psf - 0.6*(deck_sw_psf + roofing_dl_psf))) "
                    "and report net uplift in CalcSummary.uplift_demand_psf."
                )
        else:
            raw_hint = f" (extracted gross C&C values: {', '.join(f'{rv:g}' for rv in sorted(raw_cc_vals)[:4])} psf)" if raw_cc_vals else ""
            directives.append(
                f"Apply net_uplift_psf = max(0, gross_uplift_psf - 0.6*(deck_sw_psf + {dl_expr})) per zone/gage{raw_hint} "
                "and report net uplift in CalcSummary.uplift_demand_psf."
            )
    return issues, directives


def _net_uplift_convention_issues(
    deck_sheets: dict[str, list[list[Any]]],
    md_text: str | None,
    reg_sheets: dict[str, list[list[Any]]] | None = None,
) -> list[str]:
    """Detect gross-uplift-as-demand, per-gage counterweight omission, and capacity anti-patterns."""
    issues, _ = _net_uplift_convention_issues_detailed(deck_sheets, md_text, reg_sheets=reg_sheets)
    return issues


def _narrative_completeness_issues(
    deck_sheets: dict[str, list[list[Any]]],
    md_text: str,
    reg_sheets: dict[str, list[list[Any]]] | None = None,
) -> list[str]:
    """Verify design_basis.md documents Drifts obstruction positions (and nominal grid for fractional faces), ground snow p_g, and Risk Category."""
    issues: list[str] = []
    drift_rows = deck_sheets.get("Drifts") or []
    footprint, _ = _parse_footprint_and_openings(deck_sheets, md_text, reg_sheets=reg_sheets)
    edge_vals: set[float] = {0.0}
    if footprint is not None:
        edge_vals.add(footprint[0])
        edge_vals.add(footprint[1])
    else:
        rects, _ = _parse_zone_rects(deck_sheets)
        if rects:
            edge_vals.add(max(r["x1"] for r in rects))
            edge_vals.add(max(r["y1"] for r in rects))

    if len(drift_rows) >= 2:
        headers = [_norm_header(h) for h in drift_rows[0]]
        loc_col = next((i for i, h in enumerate(headers) if h in ("location", "location_id")), None)
        bf_col = next((i for i, h in enumerate(headers) if h == "band_from_ft"), None)
        if loc_col is not None:
            seen_locs: list[str] = []
            loc_frac_pairs: dict[str, list[tuple[float, int]]] = {}
            for row in drift_rows[1:]:
                if loc_col >= len(row) or row[loc_col] is None:
                    continue
                loc = str(row[loc_col]).strip()
                if not loc or loc.lower() in ("-", "n/a", "na", "none"):
                    continue
                if loc not in seen_locs:
                    seen_locs.append(loc)
                if bf_col is not None and bf_col < len(row):
                    bf = _parse_finite_float(row[bf_col])
                    if bf is not None:
                        nom_int = int(round(bf))
                        frac = abs(bf - nom_int)
                        if 0.05 <= frac <= 0.50:
                            if loc.upper() == "PARAPET" and any(
                                abs(bf - ev) <= 1.0
                                and re.search(rf"(?<![\d.]){int(round(ev))}(?:\.0+)?(?![\d])", md_text)
                                for ev in edge_vals
                            ):
                                continue
                            pair = (bf, nom_int)
                            if pair not in loc_frac_pairs.setdefault(loc, []):
                                loc_frac_pairs[loc].append(pair)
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
            missing_grid_locs: list[str] = []
            for loc in seen_locs:
                pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(loc)}(?![A-Za-z0-9_])", re.IGNORECASE)
                matches = list(pat.finditer(md_text))
                if not matches:
                    missing_locs.append(loc)
                    continue
                has_pos = False
                req_pairs = loc_frac_pairs.get(loc, [])
                has_resolved_and_nominal = not req_pairs
                for m in matches:
                    w_start = max(0, m.start() - 100)
                    w_end = min(len(md_text), m.end() + 220)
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
                        if req_pairs:
                            win_nums = [float(x) for x in re.findall(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?(?![A-Za-z0-9_])", window)]
                            all_pairs_ok = True
                            for bf, nom_int in req_pairs:
                                has_bf = any(abs(vn - bf) <= 0.02 for vn in win_nums)
                                has_nom = bool(re.search(rf"(?<![\d.]){nom_int}(?:\.0+)?(?![\d])", window))
                                if not (has_bf and has_nom):
                                    all_pairs_ok = False
                                    break
                            if all_pairs_ok:
                                has_resolved_and_nominal = True
                                break
                        else:
                            break
                if not has_pos:
                    if req_pairs:
                        pair_desc = ", ".join(f"{bf:g} ft / grid {nom_int} ft" for bf, nom_int in req_pairs)
                        unpositioned_locs.append(f"{loc} ({pair_desc})")
                    else:
                        unpositioned_locs.append(loc)
                elif not has_resolved_and_nominal:
                    pair_desc = ", ".join(f"{bf:g} ft / grid {nom_int} ft" for bf, nom_int in req_pairs)
                    missing_grid_locs.append(f"{loc} ({pair_desc})")
            if missing_locs:
                issues.append(
                    "design_basis.md omits Drifts location(s): " + ", ".join(missing_locs)
                )
            if unpositioned_locs:
                issues.append(
                    "design_basis.md lacks resolved grid/coordinate/ft position near Drifts location(s): "
                    + ", ".join(unpositioned_locs)
                )
            if missing_grid_locs:
                issues.append(
                    "design_basis.md must document both resolved fractional face coordinate and nominal integer grid/line ft coordinate near Drifts location(s): "
                    + "; ".join(missing_grid_locs)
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


_EXCLUDED_DOC_CONTEXT_RE = re.compile(
    r"(?i)\b(?:supersed\w*|excluded|withdrawn|obsolete|archive[d]?|does\s+not\s+establish|replaced\s+by|raw\s+gauge\s+history)\b"
)
_GOVERNED_OVER_PREFIX_RE = re.compile(
    r"(?i)\b(?:governs\s+over|supersedes?|replaces?|rather\s+than|instead\s+of)\b[^.;\n]{0,60}$"
)


def _norm_doc_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _extract_cited_governing_docs(md_text: str) -> list[tuple[str, list[list[str]]]]:
    """Extract non-excluded governing source documents/standards cited in design_basis.md.

    Each entry returns ``(display_label, token_alternatives)`` where any alternative token list
    matching a register row satisfies the citation.
    """
    candidates: list[tuple[str, list[list[str]], int, int]] = []
    # 1. File references with extensions (e.g. Joist_and_Joist_Girder_Schedule.xlsx, *.ifc, *.pdf)
    file_matches = list(
        re.finditer(
            r"\b([A-Za-z0-9][A-Za-z0-9_.-]{2,}\.(?:ifc|xlsx|xls|pdf|docx|txt|csv|json))\b",
            md_text,
            re.IGNORECASE,
        )
    )
    prefix_counts: dict[str, int] = {}
    for fm in file_matches:
        f_stem = re.sub(r"\.[a-z0-9]+$", "", fm.group(1), flags=re.IGNORECASE)
        m_pref = re.match(r"^([A-Za-z]{2,}-[A-Za-z0-9-]+)_", f_stem)
        if m_pref:
            p_key = _norm_doc_token(m_pref.group(1))
            prefix_counts[p_key] = prefix_counts.get(p_key, 0) + 1

    for m in file_matches:
        raw = m.group(1)
        stem = re.sub(r"\.[a-z0-9]+$", "", raw, flags=re.IGNORECASE)
        # Strip trailing revision/date/coordinate tags for flexible register matching
        stem_clean = re.sub(r"(?i)(?:_rev[_-]?[a-z0-9]+|_\d{4}(?:-\d{2})?|_-?\d+\.\d+_-?\d+\.\d+|_roof_deck)$", "", stem)
        tokens = [
            t
            for t in _norm_doc_token(stem_clean).split()
            if len(t) >= 2 and t not in {"rev", "roof", "deck", "excerpt", "steel", "catalogue", "catalog", "model", "str"}
        ]
        if not tokens:
            tokens = _norm_doc_token(stem).split()
        alts: list[list[str]] = [tokens]
        m_pref = re.match(r"^([A-Za-z]{2,}-[A-Za-z0-9-]+)_", stem)
        if m_pref:
            p_toks = _norm_doc_token(m_pref.group(1)).split()
            p_key = " ".join(p_toks)
            if prefix_counts.get(p_key, 0) == 1 and len(p_toks) >= 2:
                alts.append(p_toks)
        candidates.append((raw, alts, m.start(), m.end()))

    # 2. Drawing IDs (S-101, S-501, A-201, M-401)
    for m in re.finditer(r"\b([SAM]-\d{3})\b", md_text):
        raw = m.group(1)
        candidates.append((raw, [[_norm_doc_token(raw)]], m.start(), m.end()))

    # 3. Governing building codes / standards
    code_pats: tuple[tuple[str, str], ...] = (
        (r"(?i)\bASCE(?:/SEI)?\s*7-(\d{2})\b", "asce 7"),
        (r"(?i)\b(?:\d{4}\s*)?IBC\b", "ibc"),
        (r"(?i)\bAISI\s*S(\d+)\b", "aisi"),
        (r"(?i)\bSDI\b", "sdi"),
        (r"(?i)\bUFC\s*(\d+-\d+-\d+)\b", "ufc"),
        (r"(?i)\b29\s*CFR\s*(1926\.\d+)\b", "1926"),
    )
    for pat_str, prefix in code_pats:
        for m in re.finditer(pat_str, md_text):
            raw = m.group(0).strip()
            toks = _norm_doc_token(raw).split()
            if prefix == "ibc":
                toks = ["ibc"]
            elif prefix == "sdi":
                toks = ["sdi"]
            elif prefix == "aisi" and m.groups():
                toks = ["aisi", f"s{m.group(1).lower()}"]
            elif prefix == "asce 7" and m.groups():
                toks = ["asce", "7", m.group(1)]
            elif prefix == "1926" and m.groups():
                toks = [t for t in _norm_doc_token(m.group(1)).split()]
            candidates.append((raw, [toks], m.start(), m.end()))

    seen_labels: set[str] = set()
    governing: list[tuple[str, list[list[str]]]] = []
    for raw, alts, start, end in candidates:
        # Inspect tight local clause (bounded by parens, semicolons, newlines) for exclusion markers
        clause_start = max(
            0,
            md_text.rfind("\n", 0, start) + 1,
            md_text.rfind(";", 0, start) + 1,
            md_text.rfind("(", 0, start) + 1 if md_text.rfind("(", 0, start) > md_text.rfind(")", 0, start) else 0,
        )
        clause_end = len(md_text)
        for sep in ("\n", ";", ")"):
            idx = md_text.find(sep, end)
            if idx != -1:
                clause_end = min(clause_end, idx)
        paren_open = md_text.find("(", end, clause_end)
        if paren_open != -1 and md_text.rfind("(", 0, start) <= md_text.rfind(")", 0, start):
            clause_end = min(clause_end, paren_open)
        local_ctx = md_text[max(clause_start, start - 35) : min(clause_end, end + 65)]
        sent_start = max(0, md_text.rfind("\n", 0, start) + 1, md_text.rfind(".", 0, start) + 1, md_text.rfind(";", 0, start) + 1)
        prefix_ctx = md_text[max(sent_start, start - 95) : start]
        if _EXCLUDED_DOC_CONTEXT_RE.search(local_ctx) or _GOVERNED_OVER_PREFIX_RE.search(prefix_ctx) or _EXCLUDED_DOC_CONTEXT_RE.search(prefix_ctx):
            continue
        key = " ".join(alts[0])
        if key in seen_labels:
            continue
        seen_labels.add(key)
        governing.append((raw, alts))
    return governing


def _missing_cited_docs_in_register(
    md_text: str,
    reg_row_norms: list[str],
) -> list[str]:
    missing: list[str] = []
    for raw, alts in _extract_cited_governing_docs(md_text):
        if not alts:
            continue
        found = False
        for toks in alts:
            if not toks:
                continue
            for r_norm in reg_row_norms:
                if all(re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", r_norm) for t in toks):
                    found = True
                    break
            if found:
                break
        if not found:
            missing.append(raw)
    return missing


def _parse_zone_rects(
    deck_sheets: dict[str, list[list[Any]]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse coordinate rectangles from Zones sheet when x0/y0/x1/y1 columns exist."""
    rows = deck_sheets.get("Zones") or []
    if len(rows) < 2:
        return [], []
    headers = [_norm_header(h) for h in rows[0]]
    col_idx = {h: i for i, h in enumerate(headers) if h}
    x0_col = col_idx.get("x0_ft", col_idx.get("x0"))
    y0_col = col_idx.get("y0_ft", col_idx.get("y0"))
    x1_col = col_idx.get("x1_ft", col_idx.get("x1"))
    y1_col = col_idx.get("y1_ft", col_idx.get("y1"))
    if None in (x0_col, y0_col, x1_col, y1_col):
        return [], []

    zone_col = col_idx.get("zone_id", col_idx.get("zone"))
    gage_col = col_idx.get("gage", col_idx.get("gauge"))
    sup_col = col_idx.get("support_pattern", col_idx.get("support"))
    sl_col = col_idx.get("sidelap_type", col_idx.get("sidelap"))
    sl_cnt_col = col_idx.get("sidelap_per_span", col_idx.get("sidelap_count"))

    rects: list[dict[str, Any]] = []
    invalid: list[str] = []
    for r_idx, row in enumerate(rows[1:], start=2):
        if all(c is None or str(c).strip() == "" for c in row):
            continue
        zid = str(row[zone_col]).strip() if zone_col is not None and zone_col < len(row) and row[zone_col] not in (None, "") else f"R{r_idx}"
        x0 = _parse_finite_float(row[x0_col]) if x0_col < len(row) else None
        y0 = _parse_finite_float(row[y0_col]) if y0_col < len(row) else None
        x1 = _parse_finite_float(row[x1_col]) if x1_col < len(row) else None
        y1 = _parse_finite_float(row[y1_col]) if y1_col < len(row) else None
        if None in (x0, y0, x1, y1):
            invalid.append(f"Zones R{r_idx} ({zid}) has non-numeric rectangle coordinates")
            continue
        assert x0 is not None and y0 is not None and x1 is not None and y1 is not None
        if x0 >= x1 - 1e-9 or y0 >= y1 - 1e-9:
            invalid.append(f"Zones R{r_idx} ({zid}) invalid rectangle bounds [{x0:g},{x1:g}]x[{y0:g},{y1:g}] (require x0 < x1 and y0 < y1)")
            continue
        gage_val = _parse_finite_float(row[gage_col]) if gage_col is not None and gage_col < len(row) else None
        rects.append({
            "row": r_idx,
            "zone_id": zid,
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
            "gage": int(round(gage_val)) if gage_val is not None else None,
            "support_pattern": str(row[sup_col]).strip() if sup_col is not None and sup_col < len(row) and row[sup_col] is not None else "",
            "sidelap_type": str(row[sl_col]).strip() if sl_col is not None and sl_col < len(row) and row[sl_col] is not None else "",
            "sidelap_per_span": str(row[sl_cnt_col]).strip() if sl_cnt_col is not None and sl_cnt_col < len(row) and row[sl_cnt_col] is not None else "",
        })
    return rects, invalid


def _parse_footprint_and_openings(
    deck_sheets: dict[str, list[list[Any]]],
    md_text: str | None,
    reg_sheets: dict[str, list[list[Any]]] | None = None,
) -> tuple[tuple[float, float] | None, list[tuple[str, float, float, float, float]]]:
    """Parse roof footprint (W, D) and framed opening rectangles from design_basis.md / DesignBasis / Register."""
    footprint: tuple[float, float] | None = None
    basis_map: dict[str, float] = {}
    for row in deck_sheets.get("DesignBasis") or []:
        if len(row) >= 2 and row[0] is not None:
            val = _parse_finite_float(row[1])
            if val is not None:
                basis_map[str(row[0]).strip().upper()] = val
    w_db = basis_map.get("ROOF_WIDTH_FT") or basis_map.get("FOOTPRINT_W_FT") or basis_map.get("WIDTH_FT")
    d_db = basis_map.get("ROOF_DEPTH_FT") or basis_map.get("FOOTPRINT_D_FT") or basis_map.get("ROOF_LENGTH_FT")
    if w_db and d_db and w_db > 0 and d_db > 0:
        footprint = (w_db, d_db)

    openings: list[tuple[str, float, float, float, float]] = []
    scan_texts: list[str] = []
    if md_text:
        scan_texts.append(md_text)
    if reg_sheets:
        for rows in reg_sheets.values():
            for row in rows[1:]:
                txt = " ".join(str(c).strip() for c in row if c is not None and str(c).strip() != "")
                if txt:
                    scan_texts.append(txt)
    if not scan_texts:
        return footprint, openings

    if footprint is None:
        for txt in scan_texts:
            m_fp = re.search(
                r"(?i)(\d+(?:\.\d+)?)\s*(?:ft|feet|')\s*[x×]\s*(\d+(?:\.\d+)?)\s*(?:ft|feet|')\s*(?:roof\s+)?(?:footprint|building|plan|roof)\b",
                txt,
            ) or re.search(
                r"(?i)(?:roof\s+)?(?:footprint|building|plan)\s*(?:of|:|=|is)?\s*(\d+(?:\.\d+)?)\s*(?:ft|feet|')?\s*[x×]\s*(\d+(?:\.\d+)?)\s*(?:ft|feet|')",
                txt,
            )
            if m_fp:
                fw, fd = float(m_fp.group(1)), float(m_fp.group(2))
                if fw > 0 and fd > 0:
                    footprint = (fw, fd)
                    break

    seen_rects: set[tuple[float, float, float, float]] = set()
    rect_re = re.compile(
        r"(?:`?([A-Za-z0-9_-]+)`?\s*)?\[\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\]\s*[x×]\s*\[\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\]"
    )
    xy_open_re = re.compile(
        r"(?i)\b(RO-\d+|OP-\d+|opening\s*#?\d+)\b[^\n.;]{0,40}"
        r"x\s*[:=]?\s*([+-]?\d+(?:\.\d+)?)\s*(?:ft|feet|')?\s*(?:to|[-–]|\.\.)\s*([+-]?\d+(?:\.\d+)?)"
        r"[^\n.;]{0,30}y\s*[:=]?\s*([+-]?\d+(?:\.\d+)?)\s*(?:ft|feet|')?\s*(?:to|[-–]|\.\.)\s*([+-]?\d+(?:\.\d+)?)"
    )
    for txt in scan_texts:
        for m in re.finditer(
            r"(?i)\b(RO-\d+|OP-\d+|opening\s*#?\d+)\b[^\[\n.;]{0,30}\[\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\]\s*[x×]\s*\[\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\]",
            txt,
        ):
            name = m.group(1).strip()
            coords = (float(m.group(2)), float(m.group(4)), float(m.group(3)), float(m.group(5)))
            if coords[0] < coords[2] and coords[1] < coords[3]:
                key = tuple(round(v, 4) for v in coords)
                if key not in seen_rects:
                    seen_rects.add(key)  # type: ignore[arg-type]
                    openings.append((name, *coords))
        for m_xy in xy_open_re.finditer(txt):
            name = m_xy.group(1).strip()
            x0, x1 = sorted((float(m_xy.group(2)), float(m_xy.group(3))))
            y0, y1 = sorted((float(m_xy.group(4)), float(m_xy.group(5))))
            coords = (x0, y0, x1, y1)
            if coords[0] < coords[2] and coords[1] < coords[3]:
                key = tuple(round(v, 4) for v in coords)
                if key not in seen_rects:
                    seen_rects.add(key)  # type: ignore[arg-type]
                    openings.append((name, *coords))
        for m_grp in re.finditer(r"(?i)(?:framed|roof)\s+openings?\s*\(([^)\n]{5,250})\)", txt):
            grp = m_grp.group(1)
            for idx, m_r in enumerate(rect_re.finditer(grp), start=1):
                name = (m_r.group(1) or f"OP-{idx}").strip()
                coords = (float(m_r.group(2)), float(m_r.group(4)), float(m_r.group(3)), float(m_r.group(5)))
                if coords[0] < coords[2] and coords[1] < coords[3]:
                    key = tuple(round(v, 4) for v in coords)
                    if key not in seen_rects:
                        seen_rects.add(key)  # type: ignore[arg-type]
                        openings.append((name, *coords))
    return footprint, openings


def _dedup_sorted_coords(vals: list[float], tol: float = 1e-6) -> list[float]:
    out: list[float] = []
    for v in sorted(vals):
        if not out or abs(v - out[-1]) > tol:
            out.append(v)
    return out


def _subtract_openings_from_rect(
    rect: tuple[float, float, float, float],
    openings: list[tuple[str, float, float, float, float]],
) -> tuple[list[tuple[float, float, float, float]], list[str]]:
    """Split a zone rectangle around all overlapping grid openings into disjoint sub-rectangles."""
    pieces: list[tuple[float, float, float, float]] = [rect]
    hit_names: list[str] = []
    for op_name, ox0, oy0, ox1, oy1 in openings:
        if (
            max(rect[0], ox0) >= min(rect[2], ox1) - 1e-6
            or max(rect[1], oy0) >= min(rect[3], oy1) - 1e-6
        ):
            continue
        if op_name not in hit_names:
            hit_names.append(op_name)
        next_pieces: list[tuple[float, float, float, float]] = []
        for px0, py0, px1, py1 in pieces:
            ix0, ix1 = max(px0, ox0), min(px1, ox1)
            iy0, iy1 = max(py0, oy0), min(py1, oy1)
            if ix0 >= ix1 - 1e-6 or iy0 >= iy1 - 1e-6:
                next_pieces.append((px0, py0, px1, py1))
                continue
            if ox0 > px0 + 1e-6:
                next_pieces.append((px0, py0, min(px1, ox0), py1))
            if ox1 < px1 - 1e-6:
                next_pieces.append((max(px0, ox1), py0, px1, py1))
            if oy0 > py0 + 1e-6:
                next_pieces.append((ix0, py0, ix1, min(py1, oy0)))
            if oy1 < py1 - 1e-6:
                next_pieces.append((ix0, max(py0, oy1), ix1, py1))
        pieces = next_pieces
    pieces.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
    return pieces, hit_names


def _decompose_gap_component(
    comp_cells: set[tuple[int, int]],
    xs: list[float],
    ys: list[float],
) -> list[tuple[float, float, float, float]]:
    """Decompose a connected component of gap cells into disjoint grid-aligned axis-aligned rectangles."""
    by_y: dict[int, list[int]] = {}
    for ix, iy in comp_cells:
        by_y.setdefault(iy, []).append(ix)
    runs_by_y: dict[int, list[tuple[int, int]]] = {}
    for iy, ixs in by_y.items():
        ixs_sorted = sorted(ixs)
        runs: list[tuple[int, int]] = []
        start = prev = ixs_sorted[0]
        for ix in ixs_sorted[1:]:
            if ix == prev + 1:
                prev = ix
            else:
                runs.append((start, prev + 1))
                start = prev = ix
        runs.append((start, prev + 1))
        runs_by_y[iy] = runs

    active: dict[tuple[int, int], tuple[int, int]] = {}
    rects_idx: list[tuple[int, int, int, int]] = []
    for iy in sorted(runs_by_y):
        cur_runs = set(runs_by_y[iy])
        next_active: dict[tuple[int, int], tuple[int, int]] = {}
        for span, (iy0, iy1) in active.items():
            if span in cur_runs and iy == iy1:
                next_active[span] = (iy0, iy + 1)
                cur_runs.remove(span)
            else:
                rects_idx.append((span[0], iy0, span[1], iy1))
        for span in sorted(cur_runs):
            next_active[span] = (iy, iy + 1)
        active = next_active
    for span, (iy0, iy1) in active.items():
        rects_idx.append((span[0], iy0, span[1], iy1))

    rects_idx.sort(key=lambda t: (xs[t[0]], ys[t[1]], xs[t[2]], ys[t[3]]))
    return [(xs[ix0], ys[iy0], xs[ix1], ys[iy1]) for ix0, iy0, ix1, iy1 in rects_idx]


def _zones_geometry_issues_detailed(
    deck_sheets: dict[str, list[list[Any]]],
    md_text: str | None,
    reg_sheets: dict[str, list[list[Any]]] | None = None,
) -> tuple[list[str], list[str]]:
    """Check Zones rectangle bounds, overlaps, opening conflicts, and uncovered roof gaps with repair vectors."""
    rects, issues = _parse_zone_rects(deck_sheets)
    directives: list[str] = []
    if not rects and not issues:
        return [], []
    if not rects:
        return issues, [f"Fix Zones sheet geometry: {msg}" for msg in issues]

    footprint, openings = _parse_footprint_and_openings(deck_sheets, md_text, reg_sheets=reg_sheets)
    # Framed openings take out every framing-grid cell they touch (e.g. 6-ft grid).
    on_6ft_grid = all(
        abs(v / 6.0 - round(v / 6.0)) <= 1e-6
        for r in rects
        for v in (r["x0"], r["x1"], r["y0"], r["y1"])
    )
    grid_openings: list[tuple[str, float, float, float, float]] = []
    for op_name, ox0, oy0, ox1, oy1 in openings:
        if on_6ft_grid:
            grid_openings.append((
                op_name,
                math.floor(ox0 / 6.0 + 1e-9) * 6.0,
                math.floor(oy0 / 6.0 + 1e-9) * 6.0,
                math.ceil(ox1 / 6.0 - 1e-9) * 6.0,
                math.ceil(oy1 / 6.0 - 1e-9) * 6.0,
            ))
        else:
            grid_openings.append((op_name, ox0, oy0, ox1, oy1))

    # Pairwise zone overlap check (no early return so overlaps and gaps report together)
    for i in range(len(rects)):
        a = rects[i]
        for j in range(i + 1, len(rects)):
            b = rects[j]
            if (
                max(a["x0"], b["x0"]) < min(a["x1"], b["x1"]) - 1e-6
                and max(a["y0"], b["y0"]) < min(a["y1"], b["y1"]) - 1e-6
            ):
                issues.append(
                    f"Zones R{a['row']} ({a['zone_id']}) and R{b['row']} ({b['zone_id']}) overlap"
                )
                directives.append(
                    f"Eliminate overlap between Zones R{a['row']} ({a['zone_id']}) "
                    f"[{a['x0']:g},{a['x1']:g}]x[{a['y0']:g},{a['y1']:g}] and R{b['row']} ({b['zone_id']}) "
                    f"[{b['x0']:g},{b['x1']:g}]x[{b['y0']:g},{b['y1']:g}] so zone rectangles are disjoint."
                )

    # Zone vs framed opening overlap check + exact clipped sub-rectangles outside snapped grid_openings
    for r in rects:
        r_overlapped = False
        for op_name, ox0, oy0, ox1, oy1 in openings:
            if (
                max(r["x0"], ox0) < min(r["x1"], ox1) - 1e-6
                and max(r["y0"], oy0) < min(r["y1"], oy1) - 1e-6
            ):
                r_overlapped = True
                issues.append(
                    f"Zones R{r['row']} ({r['zone_id']}) [{r['x0']:g},{r['x1']:g}]x[{r['y0']:g},{r['y1']:g}] overlaps framed opening {op_name} [{ox0:g},{ox1:g}]x[{oy0:g},{oy1:g}]"
                )
        if not r_overlapped:
            for op_name, gx0, gy0, gx1, gy1 in grid_openings:
                if (
                    max(r["x0"], gx0) < min(r["x1"], gx1) - 1e-6
                    and max(r["y0"], gy0) < min(r["y1"], gy1) - 1e-6
                ):
                    r_overlapped = True
                    issues.append(
                        f"Zones R{r['row']} ({r['zone_id']}) [{r['x0']:g},{r['x1']:g}]x[{r['y0']:g},{r['y1']:g}] overlaps snapped framed opening {op_name} [{gx0:g},{gx1:g}]x[{gy0:g},{gy1:g}]"
                    )
        if r_overlapped:
            clipped, hit_ops = _subtract_openings_from_rect(
                (r["x0"], r["y0"], r["x1"], r["y1"]),
                grid_openings,
            )
            if clipped:
                sub_str = ", ".join(f"[{px0:g},{px1:g}]x[{py0:g},{py1:g}]" for px0, py0, px1, py1 in clipped)
                directives.append(
                    f"Split Zones R{r['row']} ({r['zone_id']}) [{r['x0']:g},{r['x1']:g}]x[{r['y0']:g},{r['y1']:g}] "
                    f"around framed opening(s) ({', '.join(hit_ops)}) into clipped non-overlapping sub-rectangles: {sub_str}"
                )
            else:
                directives.append(
                    f"Remove Zones R{r['row']} ({r['zone_id']}) [{r['x0']:g},{r['x1']:g}]x[{r['y0']:g},{r['y1']:g}] "
                    f"because it lies entirely inside framed opening(s) ({', '.join(hit_ops)})."
                )

    # Footprint bounds & 2D coordinate-compressed coverage check
    all_xs = [r["x0"] for r in rects] + [r["x1"] for r in rects]
    all_ys = [r["y0"] for r in rects] + [r["y1"] for r in rects]
    if footprint is not None:
        fw, fd = footprint
        for r in rects:
            if r["x0"] < -1e-6 or r["y0"] < -1e-6 or r["x1"] > fw + 1e-6 or r["y1"] > fd + 1e-6:
                issues.append(
                    f"Zones R{r['row']} ({r['zone_id']}) extends outside {fw:g}x{fd:g} roof footprint"
                )
                directives.append(
                    f"Clip Zones R{r['row']} ({r['zone_id']}) [{r['x0']:g},{r['x1']:g}]x[{r['y0']:g},{r['y1']:g}] "
                    f"to roof footprint [0,{fw:g}]x[0,{fd:g}]."
                )
        all_xs.extend([0.0, fw])
        all_ys.extend([0.0, fd])
    for _, ox0, oy0, ox1, oy1 in grid_openings:
        all_xs.extend([ox0, ox1])
        all_ys.extend([oy0, oy1])

    xs = _dedup_sorted_coords(all_xs)
    ys = _dedup_sorted_coords(all_ys)
    nx = len(xs) - 1
    ny = len(ys) - 1
    if nx <= 0 or ny <= 0:
        return issues, directives

    gap_grid = [[False] * ny for _ in range(nx)]
    for ix in range(nx):
        cx = 0.5 * (xs[ix] + xs[ix + 1])
        if xs[ix + 1] - xs[ix] <= 1e-5:
            continue
        if footprint is not None and (cx < 0.0 or cx > footprint[0]):
            continue
        for iy in range(ny):
            cy = 0.5 * (ys[iy] + ys[iy + 1])
            if ys[iy + 1] - ys[iy] <= 1e-5:
                continue
            if footprint is not None and (cy < 0.0 or cy > footprint[1]):
                continue
            in_zone = any(r["x0"] <= cx <= r["x1"] and r["y0"] <= cy <= r["y1"] for r in rects)
            in_open = any(ox0 <= cx <= ox1 and oy0 <= cy <= oy1 for _, ox0, oy0, ox1, oy1 in grid_openings)
            if not in_zone and not in_open:
                gap_grid[ix][iy] = True

    # If footprint is not declared, flood-fill exterior empty cells so L-shaped roofs don't false-positive.
    if footprint is None:
        exterior = [[False] * ny for _ in range(nx)]
        queue: list[tuple[int, int]] = []
        for ix in range(nx):
            for iy in (0, ny - 1):
                if gap_grid[ix][iy] and not exterior[ix][iy]:
                    exterior[ix][iy] = True
                    queue.append((ix, iy))
        for iy in range(ny):
            for ix in (0, nx - 1):
                if gap_grid[ix][iy] and not exterior[ix][iy]:
                    exterior[ix][iy] = True
                    queue.append((ix, iy))
        while queue:
            cx_i, cy_i = queue.pop()
            for dx_i, dy_i in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nx_i, ny_i = cx_i + dx_i, cy_i + dy_i
                if 0 <= nx_i < nx and 0 <= ny_i < ny and gap_grid[nx_i][ny_i] and not exterior[nx_i][ny_i]:
                    exterior[nx_i][ny_i] = True
                    queue.append((nx_i, ny_i))
        for ix in range(nx):
            for iy in range(ny):
                if exterior[ix][iy]:
                    gap_grid[ix][iy] = False

    # Group uncovered gap cells into connected components for clear diagnostics and filler candidates
    visited = [[False] * ny for _ in range(nx)]
    gap_summaries: list[str] = []
    gap_directives: list[str] = []
    total_gap_sf = 0.0
    for ix in range(nx):
        for iy in range(ny):
            if not gap_grid[ix][iy] or visited[ix][iy]:
                continue
            comp_stack = [(ix, iy)]
            visited[ix][iy] = True
            comp_cells: set[tuple[int, int]] = set()
            gx0, gy0, gx1, gy1 = xs[ix], ys[iy], xs[ix + 1], ys[iy + 1]
            comp_area = 0.0
            while comp_stack:
                cx_i, cy_i = comp_stack.pop()
                comp_cells.add((cx_i, cy_i))
                gx0 = min(gx0, xs[cx_i])
                gy0 = min(gy0, ys[cy_i])
                gx1 = max(gx1, xs[cx_i + 1])
                gy1 = max(gy1, ys[cy_i + 1])
                comp_area += (xs[cx_i + 1] - xs[cx_i]) * (ys[cy_i + 1] - ys[cy_i])
                for dx_i, dy_i in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nx_i, ny_i = cx_i + dx_i, cy_i + dy_i
                    if 0 <= nx_i < nx and 0 <= ny_i < ny and gap_grid[nx_i][ny_i] and not visited[nx_i][ny_i]:
                        visited[nx_i][ny_i] = True
                        comp_stack.append((nx_i, ny_i))
            if comp_area > 1e-3:
                total_gap_sf += comp_area
                gap_summaries.append(f"[{gx0:g},{gx1:g}]x[{gy0:g},{gy1:g}] ({comp_area:g} sf)")
                filler_rects = _decompose_gap_component(comp_cells, xs, ys)
                filler_str = ", ".join(
                    f"[{fx0:g},{fx1:g}]x[{fy0:g},{fy1:g}]" for fx0, fy0, fx1, fy1 in filler_rects
                )
                gap_directives.append(
                    f"Add Zones filler rectangle(s) for uncovered roof gap [{gx0:g},{gx1:g}]x[{gy0:g},{gy1:g}] "
                    f"({comp_area:g} sf): {filler_str}"
                )
    if total_gap_sf > 1e-2:
        issues.append(
            f"Uncovered roof area totaling {total_gap_sf:g} sf not accounted for by framed openings: "
            + ", ".join(gap_summaries[:4])
        )
        directives.extend(gap_directives)
    return issues, directives


def _zones_geometry_issues(
    deck_sheets: dict[str, list[list[Any]]],
    md_text: str | None,
    reg_sheets: dict[str, list[list[Any]]] | None = None,
) -> list[str]:
    """Check Zones rectangle bounds, overlaps, opening conflicts, and uncovered roof gaps."""
    issues, _ = _zones_geometry_issues_detailed(deck_sheets, md_text, reg_sheets=reg_sheets)
    return issues


def _parse_obstruction_bounds(
    md_text: str,
    location: str,
) -> tuple[float, float, float, float] | None:
    """Extract (x0, y0, x1, y1) bounds of an obstruction named `location` from design_basis.md."""
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(location)}(?![A-Za-z0-9_])", re.IGNORECASE)
    xy_range_re = re.compile(
        r"(?i)x\s*=\s*([+-]?\d+(?:\.\d+)?)\s*(?:ft|feet|')?\s*(?:to|[-–])\s*([+-]?\d+(?:\.\d+)?)"
        r"[^\n.;]{0,40}y\s*=\s*([+-]?\d+(?:\.\d+)?)\s*(?:ft|feet|')?\s*(?:to|[-–])\s*([+-]?\d+(?:\.\d+)?)"
    )
    rect_re = re.compile(
        r"\[\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\]\s*[x×]\s*\[\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\]"
    )
    for m in pat.finditer(md_text):
        line_end = md_text.find("\n", m.end())
        if line_end == -1:
            line_end = len(md_text)
        window = md_text[m.end() : min(line_end, m.end() + 180)].replace("`", "").replace("**", "")
        m_xy = xy_range_re.search(window)
        if m_xy:
            x0, x1, y0, y1 = float(m_xy.group(1)), float(m_xy.group(2)), float(m_xy.group(3)), float(m_xy.group(4))
            return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        m_rc = rect_re.search(window)
        if m_rc:
            x0, x1, y0, y1 = float(m_rc.group(1)), float(m_rc.group(2)), float(m_rc.group(3)), float(m_rc.group(4))
            return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    return None


def _zones_vs_drifts_gravity_analysis_detailed(
    deck_sheets: dict[str, list[list[Any]]],
    reg_sheets: dict[str, list[list[Any]]],
    md_text: str | None,
) -> tuple[list[str], dict[str, float], list[str], list[str]]:
    """Cross-reference Drifts bands, DesignBasis PF_PSF, Zones rects, and CalcSummary gravity_demand/capacity."""
    rects, _ = _parse_zone_rects(deck_sheets)
    drift_rows = deck_sheets.get("Drifts") or []
    calc_rows = deck_sheets.get("CalcSummary") or []
    basis_rows = deck_sheets.get("DesignBasis") or []
    if not rects or len(drift_rows) < 2 or len(calc_rows) < 2 or not basis_rows:
        return [], {}, [], []

    basis_map: dict[str, float] = {}
    for row in basis_rows:
        if len(row) >= 2 and row[0] is not None:
            v = _parse_finite_float(row[1])
            if v is not None:
                basis_map[str(row[0]).strip().upper()] = v
    pf_psf = basis_map.get("PF_PSF")
    if pf_psf is None:
        return [], {}, [], []

    # Determine collateral dead load and per-gage self-weight
    collateral_dl = basis_map.get("COLLATERAL_DL_PSF") or basis_map.get("DEAD_LOAD_PSF")
    if collateral_dl is None and "ROOFING_DL_PSF" in basis_map:
        collateral_dl = basis_map["ROOFING_DL_PSF"] + basis_map.get("MEP_DL_PSF", 0.0)
    if collateral_dl is None and md_text:
        md_plain = md_text.replace("`", "").replace("**", "")
        m_col = re.search(
            r"(?i)(?:collateral\s+dead\s+load\s*(?:=|is|of|:)?\s*|D\s*=\s*)(\d+(?:\.\d+)?)\s*psf",
            md_plain,
        )
        if m_col:
            collateral_dl = float(m_col.group(1))
    if collateral_dl is None and reg_sheets:
        for rows in reg_sheets.values():
            for row in rows[1:]:
                txt = " ".join(str(c).strip() for c in row if c is not None and str(c).strip() != "")
                m_col = re.search(r"(?i)collateral\s+dead\s+load\s*(?:=|is|of|:)?\s*(\d+(?:\.\d+)?)\s*psf", txt)
                if m_col:
                    collateral_dl = float(m_col.group(1))
                    break
            if collateral_dl is not None:
                break
    if collateral_dl is None:
        collateral_dl = 0.0

    gage_sw = _extract_gage_self_weights(deck_sheets, reg_sheets, md_text)
    default_sw = basis_map.get("DECK_SW_PSF", 0.0)
    lr_psf = basis_map.get("LR_PSF", 20.0)

    # Parse CalcSummary gravity capacities and demands per zone_id
    c_headers = [_norm_header(h) for h in calc_rows[0]]
    c_idx = {h: i for i, h in enumerate(c_headers) if h}
    cz_col = c_idx.get("zone_id", c_idx.get("zone"))
    cap_col = c_idx.get("gravity_capacity_psf")
    dem_col = c_idx.get("gravity_demand_psf")
    if cz_col is None or cap_col is None:
        return [], {}, [], []
    calc_by_zone: dict[str, tuple[float, float | None]] = {}
    for row in calc_rows[1:]:
        if cz_col >= len(row) or row[cz_col] in (None, ""):
            continue
        zid = str(row[cz_col]).strip()
        cap_v = _parse_finite_float(row[cap_col]) if cap_col < len(row) else None
        dem_v = _parse_finite_float(row[dem_col]) if dem_col is not None and dem_col < len(row) else None
        if cap_v is not None:
            calc_by_zone[zid] = (cap_v, dem_v)

    d_headers = [_norm_header(h) for h in drift_rows[0]]
    d_idx = {h: i for i, h in enumerate(d_headers) if h}
    loc_col = d_idx.get("location", d_idx.get("location_id"))
    face_col = d_idx.get("face")
    peak_col = d_idx.get("peak_surcharge_psf", d_idx.get("surcharge_psf"))
    bf_col = d_idx.get("band_from_ft")
    bt_col = d_idx.get("band_to_ft")
    if None in (loc_col, face_col, peak_col, bf_col, bt_col):
        return [], {}, [], []

    footprint, _ = _parse_footprint_and_openings(deck_sheets, md_text, reg_sheets=reg_sheets)
    max_zx = footprint[0] if footprint else max(r["x1"] for r in rects)
    max_zy = footprint[1] if footprint else max(r["y1"] for r in rects)
    min_zx = 0.0 if footprint else min(r["x0"] for r in rects)
    min_zy = 0.0 if footprint else min(r["y0"] for r in rects)

    max_surcharge_by_zone: dict[str, float] = {zid: 0.0 for zid in calc_by_zone}
    max_dl_by_zone: dict[str, float] = {}
    max_sw_by_zone: dict[str, float] = {}
    for r in rects:
        zid = r["zone_id"]
        if zid in calc_by_zone:
            sw = gage_sw.get(r["gage"], default_sw) if r["gage"] is not None else default_sw
            if sw == 0.0 and not gage_sw and "DECK_SW_PSF" not in basis_map:
                sw = 3.0
            dl = collateral_dl + sw
            if zid not in max_dl_by_zone or dl > max_dl_by_zone[zid]:
                max_dl_by_zone[zid] = dl
                max_sw_by_zone[zid] = sw

    issues: list[str] = []
    directives: list[str] = []
    unresolved_drifts_obstructions: list[str] = []
    for row in drift_rows[1:]:
        if any(col >= len(row) for col in (loc_col, face_col, peak_col, bf_col, bt_col)):  # type: ignore[operator]
            continue
        loc = str(row[loc_col] or "").strip()  # type: ignore[index]
        face = str(row[face_col] or "").strip().upper()  # type: ignore[index]
        peak = _parse_finite_float(row[peak_col])  # type: ignore[index]
        bf = _parse_finite_float(row[bf_col])  # type: ignore[index]
        bt = _parse_finite_float(row[bt_col])  # type: ignore[index]
        if not loc or face not in ("N", "S", "E", "W") or None in (peak, bf, bt):
            continue
        assert peak is not None and bf is not None and bt is not None

        if loc.upper() == "PARAPET":
            obs_bounds = (min_zx, min_zy, max_zx, max_zy)
        elif md_text:
            obs_bounds = _parse_obstruction_bounds(md_text, loc)
        else:
            obs_bounds = None

        if loc.upper() != "PARAPET" and obs_bounds is None:
            if loc not in unresolved_drifts_obstructions:
                unresolved_drifts_obstructions.append(loc)
                directives.append(
                    f"Drifts.location '{loc}' is missing resolved (x0,x1,y0,y1) bounds in design_basis.md; "
                    "document explicit x=... to ... and y=... to ... (or [x0,x1]x[y0,y1]) coordinates."
                )

        if obs_bounds is not None:
            ox0_b, oy0_b, ox1_b, oy1_b = obs_bounds
            if face in ("W", "E"):
                dx0, dx1 = min(bf, bt), max(bf, bt)
                dy0, dy1 = oy0_b, oy1_b
            else:
                dx0, dx1 = ox0_b, ox1_b
                dy0, dy1 = min(bf, bt), max(bf, bt)
            ub_dx0, ub_dx1, ub_dy0, ub_dy1 = dx0, dx1, dy0, dy1
        else:
            if face in ("W", "E"):
                ub_dx0, ub_dx1, ub_dy0, ub_dy1 = min(bf, bt), max(bf, bt), min_zy, max_zy
            else:
                ub_dx0, ub_dx1, ub_dy0, ub_dy1 = min_zx, max_zx, min(bf, bt), max(bf, bt)

        denom = bf - bt
        for r in rects:
            zid = r["zone_id"]
            if zid not in calc_by_zone:
                continue
            # Conservative upper bound on reachable drift surcharge for this zone
            uox0 = max(r["x0"], ub_dx0)
            uox1 = min(r["x1"], ub_dx1)
            uoy0 = max(r["y0"], ub_dy0)
            uoy1 = min(r["y1"], ub_dy1)
            if uox0 < uox1 - 1e-6 and uoy0 < uoy1 - 1e-6:
                if abs(denom) <= 1e-9:
                    ut_max = 1.0
                elif face in ("W", "E"):
                    ut_max = max(0.0, min(1.0, max((uox0 - bt) / denom, (uox1 - bt) / denom)))
                else:
                    ut_max = max(0.0, min(1.0, max((uoy0 - bt) / denom, (uoy1 - bt) / denom)))
                max_surcharge_by_zone[zid] = max(max_surcharge_by_zone[zid], peak * ut_max)

            if obs_bounds is None:
                continue
            ox0 = max(r["x0"], dx0)
            ox1 = min(r["x1"], dx1)
            oy0 = max(r["y0"], dy0)
            oy1 = min(r["y1"], dy1)
            if ox0 >= ox1 - 1e-6 or oy0 >= oy1 - 1e-6:
                continue
            if abs(denom) <= 1e-9:
                t_max = 1.0
            elif face in ("W", "E"):
                t_max = max(0.0, min(1.0, max((ox0 - bt) / denom, (ox1 - bt) / denom)))
            else:
                t_max = max(0.0, min(1.0, max((oy0 - bt) / denom, (oy1 - bt) / denom)))
            local_surcharge = peak * t_max
            sw_local = gage_sw.get(r["gage"], default_sw) if r["gage"] is not None else default_sw
            dl = collateral_dl + sw_local
            local_demand = pf_psf + dl + local_surcharge
            grav_cap, grav_dem = calc_by_zone[zid]
            gage_tag = f"{r['gage']} ga" if r["gage"] is not None else "default"
            if local_demand > grav_cap + 1e-4:
                issues.append(
                    f"Zone {zid} [{r['x0']:g},{r['x1']:g}]x[{r['y0']:g},{r['y1']:g}] overlaps {loc} ({face}) drift band: "
                    f"local PF+DL+drift={local_demand:.2f} psf > gravity_capacity_psf={grav_cap:g} psf"
                )
                directives.append(
                    f"Zone {zid} ({loc} {face}): pf_psf({pf_psf:g}) + collateral_dl({collateral_dl:g}) + "
                    f"deck_sw({gage_tag}={sw_local:g}) + peak({peak:g}) * t_max({t_max:.4f}) = {local_demand:.2f} psf; "
                    f"set target_demand_psf={local_demand:.2f} psf and min_required_capacity_psf >= {local_demand:.2f} psf "
                    f"(current gravity_capacity_psf={grav_cap:g} psf)."
                )
            elif grav_dem is not None and local_demand > grav_dem + 1.5:
                issues.append(
                    f"Zone {zid} overlaps {loc} ({face}) drift band with local PF+DL+drift={local_demand:.2f} psf "
                    f"> CalcSummary.gravity_demand_psf={grav_dem:g} psf"
                )
                directives.append(
                    f"Zone {zid} ({loc} {face}): pf_psf({pf_psf:g}) + collateral_dl({collateral_dl:g}) + "
                    f"deck_sw({gage_tag}={sw_local:g}) + peak({peak:g}) * t_max({t_max:.4f}) = {local_demand:.2f} psf; "
                    f"update CalcSummary.gravity_demand_psf >= {local_demand:.2f} psf and "
                    f"min_required_capacity_psf >= {local_demand:.2f} psf."
                )

    reachable_grav_by_zone: dict[str, float] = {}
    for zid, (grav_cap, grav_dem) in calc_by_zone.items():
        if zid not in max_dl_by_zone:
            continue
        max_reach = max_dl_by_zone[zid] + max(lr_psf, pf_psf + max_surcharge_by_zone[zid])
        reachable_grav_by_zone[zid] = max_reach
        if grav_dem is not None and grav_dem > max_reach + 2.0:
            issues.append(
                f"Zone {zid} CalcSummary.gravity_demand_psf={grav_dem:g} psf exceeds its spatially reachable "
                f"gravity demand <= {max_reach:.2f} psf (likely copied from non-overlapping drift obstruction)"
            )
            sw_z = max_sw_by_zone.get(zid, default_sw)
            directives.append(
                f"Zone {zid}: CalcSummary.gravity_demand_psf={grav_dem:g} psf exceeds max_reach={max_reach:.2f} psf "
                f"(collateral_dl={collateral_dl:g} + deck_sw={sw_z:g} + max(Lr={lr_psf:g}, pf_psf={pf_psf:g} + "
                f"max_surcharge={max_surcharge_by_zone[zid]:.2f})); reduce Zone {zid} gravity_demand_psf <= {max_reach:.2f} psf."
            )

    return issues[:5], reachable_grav_by_zone, directives, unresolved_drifts_obstructions


def _zones_vs_drifts_gravity_analysis(
    deck_sheets: dict[str, list[list[Any]]],
    reg_sheets: dict[str, list[list[Any]]],
    md_text: str | None,
) -> tuple[list[str], dict[str, float]]:
    """Cross-reference Drifts bands, DesignBasis PF_PSF, Zones rects, and CalcSummary gravity_demand/capacity."""
    issues, reachable_grav_by_zone, _, _ = _zones_vs_drifts_gravity_analysis_detailed(
        deck_sheets, reg_sheets, md_text
    )
    return issues, reachable_grav_by_zone


def _zones_vs_drifts_gravity_issues(
    deck_sheets: dict[str, list[list[Any]]],
    reg_sheets: dict[str, list[list[Any]]],
    md_text: str | None,
) -> list[str]:
    issues, _ = _zones_vs_drifts_gravity_analysis(deck_sheets, reg_sheets, md_text)
    return issues


def _register_and_zones_consistency_issues(
    reg_sheets: dict[str, list[list[Any]]],
    deck_sheets: dict[str, list[list[Any]]],
    md_text: str | None,
) -> list[str]:
    """Verify register-vs-Zones BP gage rules, constructability caps, and CalcSummary zone completeness."""
    issues: list[str] = []
    zones_rows = deck_sheets.get("Zones") or []
    if len(zones_rows) < 2:
        return issues

    z_headers = [_norm_header(h) for h in zones_rows[0]]
    z_idx = {h: i for i, h in enumerate(z_headers) if h}
    zid_col = z_idx.get("zone_id", z_idx.get("zone"))
    gage_col = z_idx.get("gage", z_idx.get("gauge"))
    sup_col = z_idx.get("support_pattern", z_idx.get("support"))
    sl_col = z_idx.get("sidelap_type", z_idx.get("sidelap"))
    sl_cnt_col = z_idx.get("sidelap_per_span", z_idx.get("sidelap_count"))

    zone_ids: set[str] = set()
    gages: set[int] = set()
    patterns: set[tuple[str, str, str]] = set()
    bp_gages: list[tuple[int, str, int]] = []
    rect_count = 0

    for r_idx, row in enumerate(zones_rows[1:], start=2):
        if all(c is None or str(c).strip() == "" for c in row):
            continue
        rect_count += 1
        zid = str(row[zid_col]).strip() if zid_col is not None and zid_col < len(row) and row[zid_col] not in (None, "") else f"R{r_idx}"
        zone_ids.add(zid)
        gage_val = _parse_finite_float(row[gage_col]) if gage_col is not None and gage_col < len(row) else None
        gage_int = int(round(gage_val)) if gage_val is not None else None
        if gage_int is not None:
            gages.add(gage_int)
        sup_val = str(row[sup_col]).strip() if sup_col is not None and sup_col < len(row) and row[sup_col] is not None else ""
        sl_val = str(row[sl_col]).strip() if sl_col is not None and sl_col < len(row) and row[sl_col] is not None else ""
        sl_cnt = str(row[sl_cnt_col]).strip() if sl_cnt_col is not None and sl_cnt_col < len(row) and row[sl_cnt_col] is not None else ""
        if sup_val or sl_val or sl_cnt:
            patterns.add((sup_val, sl_val, sl_cnt))
        if gage_int is not None and sl_val and re.search(r"(?i)(?:^bp$|button[\s-]*punch)", sl_val):
            bp_gages.append((r_idx, zid, gage_int))

    # 1. CalcSummary includes every distinct zone_id from Zones
    calc_rows = deck_sheets.get("CalcSummary") or []
    if zid_col is not None and len(calc_rows) >= 2:
        c_headers = [_norm_header(h) for h in calc_rows[0]]
        if "zone_id" in c_headers or "zone" in c_headers:
            cz_col = c_headers.index("zone_id") if "zone_id" in c_headers else c_headers.index("zone")
            calc_zids = {
                str(r[cz_col]).strip()
                for r in calc_rows[1:]
                if cz_col < len(r) and r[cz_col] not in (None, "")
            }
            missing_zids = sorted(zone_ids - calc_zids)
            if missing_zids:
                issues.append(
                    "CalcSummary is missing zone_id(s) present in Zones: " + ", ".join(missing_zids)
                )

    # 2. Register/narrative BP sidelap gage restriction & constructability caps
    rule_texts: list[str] = []
    for rows in reg_sheets.values():
        for row in rows[1:]:
            txt = " ".join(str(c).strip() for c in row if c is not None and str(c).strip() != "")
            if txt:
                rule_texts.append(txt)
    if md_text:
        rule_texts.extend(s.strip() for s in re.split(r"\n|(?<!\d)\.(?!\d)\s+", md_text) if s.strip())

    max_bp_gage: int | None = None
    min_bp_gage: int | None = None
    exact_bp_gage: int | None = None
    forbidden_bp_gages: set[int] = set()

    max_gages_cap: int | None = None
    max_patterns_cap: int | None = None
    max_zones_cap: int | None = None
    max_rects_cap: int | None = None

    for txt in rule_texts:
        if re.search(r"(?i)(?:button[\s-]*punch|\bBP\b)", txt) and re.search(r"(?i)\b\d+\s*(?:ga|gage|gauge)\b", txt):
            m_thicker = re.search(
                r"(?i)(?:(\d+)\s*(?:ga|gage|gauge)\s*(?:and|or)\s*thicker|(?:minimum|min\.?|at\s+least|thickest)\s*(\d+)\s*(?:ga|gage|gauge)|prohibited\s+on\s+thinner\s+than\s*(\d+)\s*(?:ga|gage|gauge))",
                txt,
            )
            if m_thicker:
                g_num = int(next(g for g in m_thicker.groups() if g is not None))
                max_bp_gage = g_num if max_bp_gage is None else min(max_bp_gage, g_num)
            m_thinner = re.search(
                r"(?i)(?:(\d+)\s*(?:ga|gage|gauge)\s*(?:and|or)\s*thinner|(?:maximum|max\.?)\s*thickness\s*(\d+)\s*(?:ga|gage|gauge))",
                txt,
            )
            if m_thinner:
                g_num = int(next(g for g in m_thinner.groups() if g is not None))
                min_bp_gage = g_num if min_bp_gage is None else max(min_bp_gage, g_num)
            for m_forb in re.finditer(
                r"(?i)(?:prohibited|not\s+permitted|not\s+allowed|disallowed|banned)\s+(?:on|for)\s*(\d+)\s*(?:ga|gage|gauge)",
                txt,
            ):
                forbidden_bp_gages.add(int(m_forb.group(1)))
            m_only = re.search(
                r"(?i)(?:permitted|allowed|used)\s+(?:only\s+)?(?:on|for)\s*(\d+)\s*(?:ga|gage|gauge)\s*(?:only)?(?!\s*(?:and|or)\s*(?:thicker|thinner))",
                txt,
            )
            if m_only and not m_thicker and not m_thinner:
                exact_bp_gage = int(m_only.group(1))

        if re.search(r"(?i)\b(?:maximum|max\.?|at\s+most|no\s+more\s+than|cap)\b", txt):
            mg = re.search(r"(?i)\b(\d+)\s+(?:distinct\s+)?(?:deck\s+)?gages?\b", txt)
            if mg:
                v = int(mg.group(1))
                max_gages_cap = v if max_gages_cap is None else min(max_gages_cap, v)
            mp = re.search(r"(?i)\b(\d+)\s+(?:distinct\s+)?(?:attachment\s+)?patterns?\b", txt)
            if mp:
                v = int(mp.group(1))
                max_patterns_cap = v if max_patterns_cap is None else min(max_patterns_cap, v)
            mz = re.search(r"(?i)\b(\d+)\s+(?:distinct\s+)?(?:deck\s+)?zones?\b", txt)
            if mz:
                v = int(mz.group(1))
                max_zones_cap = v if max_zones_cap is None else min(max_zones_cap, v)
            mr = re.search(r"(?i)\b(\d+)\s+(?:axis-aligned\s+)?rect(?:angle)?s?\b", txt)
            if mr:
                v = int(mr.group(1))
                max_rects_cap = v if max_rects_cap is None else min(max_rects_cap, v)

    for r_idx, zid, gage_int in bp_gages:
        if max_bp_gage is not None and gage_int > max_bp_gage:
            issues.append(
                f"Zones R{r_idx} ({zid}) uses BP sidelap on {gage_int} gage (thinner than permitted {max_bp_gage} gage and thicker)"
            )
        elif min_bp_gage is not None and gage_int < min_bp_gage:
            issues.append(
                f"Zones R{r_idx} ({zid}) uses BP sidelap on {gage_int} gage (thicker than permitted {min_bp_gage} gage and thinner)"
            )
        elif gage_int in forbidden_bp_gages:
            issues.append(
                f"Zones R{r_idx} ({zid}) uses BP sidelap on {gage_int} gage, which is prohibited"
            )
        elif exact_bp_gage is not None and gage_int != exact_bp_gage:
            issues.append(
                f"Zones R{r_idx} ({zid}) uses BP sidelap on {gage_int} gage (permitted only on {exact_bp_gage} gage)"
            )
        if len(issues) >= 5:
            return issues

    if max_gages_cap is not None and len(gages) > max_gages_cap:
        issues.append(f"Zones uses {len(gages)} distinct gages, exceeding maximum {max_gages_cap}")
    if max_patterns_cap is not None and len(patterns) > max_patterns_cap:
        issues.append(f"Zones uses {len(patterns)} distinct attachment patterns, exceeding maximum {max_patterns_cap}")
    if max_zones_cap is not None and len(zone_ids) > max_zones_cap:
        issues.append(f"Zones defines {len(zone_ids)} distinct zones, exceeding maximum {max_zones_cap}")
    if max_rects_cap is not None and rect_count > max_rects_cap:
        issues.append(f"Zones defines {rect_count} rectangles, exceeding maximum {max_rects_cap}")
    return issues


def _bom_reconciliation_issues(deck_sheets: dict[str, list[list[Any]]]) -> list[str]:
    """Reconcile BOM deck areas per gage against Zones and flag double-counted BOM rows."""
    issues: list[str] = []
    bom_rows = deck_sheets.get("BOM") or []
    zones_rows = deck_sheets.get("Zones") or []
    if len(bom_rows) < 2:
        return issues

    b_headers = [_norm_header(h) for h in bom_rows[0]]
    b_idx = {h: i for i, h in enumerate(b_headers) if h}
    item_col = b_idx.get("item", b_idx.get("description", b_idx.get("name")))
    qty_col = b_idx.get("quantity", b_idx.get("qty"))
    unit_col = b_idx.get("unit", b_idx.get("units"))
    if item_col is None or qty_col is None:
        return issues

    parsed_bom: list[tuple[int, str, float, str]] = []
    bom_area_by_gage: dict[int, float] = {}
    for r_idx, row in enumerate(bom_rows[1:], start=2):
        if item_col >= len(row) or qty_col >= len(row):
            continue
        item = str(row[item_col] or "").strip()
        qty = _parse_finite_float(row[qty_col])
        unit = str(row[unit_col] or "").strip().lower() if unit_col is not None and unit_col < len(row) else ""
        if not item or qty is None:
            continue
        parsed_bom.append((r_idx, item, qty, unit))
        is_area_unit = unit in ("sf", "sqft", "sq ft", "sq_ft", "ft2") or (not unit and "area" in item.lower())
        if is_area_unit and not re.search(r"(?i)\b(?:fastener|screw|connector|sidelap|weld|bp)\b", item):
            m_ga = re.search(r"(?i)\b(\d+)\s*(?:ga|gage|gauge)\b", item)
            if m_ga:
                ga = int(m_ga.group(1))
                bom_area_by_gage[ga] = bom_area_by_gage.get(ga, 0.0) + qty

    # 1. Ambiguous double-counted BOM rows (e.g. aggregate 'sidelap connectors' + itemized sub-rows)
    by_unit: dict[str, list[tuple[int, str, str, float]]] = {}
    for r_idx, item, qty, unit in parsed_bom:
        norm = re.sub(r"[^a-z0-9]+", " ", item.lower()).strip()
        by_unit.setdefault(unit, []).append((r_idx, item, norm, qty))
    for unit, items in by_unit.items():
        for p_idx, p_item, p_norm, p_qty in items:
            if p_qty <= 0.0 or not p_norm:
                continue
            children = [
                (c_idx, c_item, c_qty)
                for c_idx, c_item, c_norm, c_qty in items
                if c_idx != p_idx and c_norm.startswith(p_norm + " ")
            ]
            if len(children) >= 2:
                child_sum = sum(c[2] for c in children)
                if abs(child_sum - p_qty) <= max(1.0, 0.01 * p_qty):
                    child_desc = ", ".join(f"{c[1]}={c[2]:g}" for c in children[:4])
                    issues.append(
                        f"BOM contains ambiguous double-counted rows: '{p_item}' ({p_qty:g} {unit}) equals sum of itemized rows ({child_desc})"
                    )
                    break

    # 2. BOM deck areas per gage vs Zones total areas per gage (within 2% tolerance)
    rects, _ = _parse_zone_rects(deck_sheets)
    zones_area_by_gage: dict[int, float] = {}
    if rects:
        for r in rects:
            if r["gage"] is not None:
                area = (r["x1"] - r["x0"]) * (r["y1"] - r["y0"])
                zones_area_by_gage[r["gage"]] = zones_area_by_gage.get(r["gage"], 0.0) + area
    elif len(zones_rows) >= 2:
        zh = [_norm_header(h) for h in zones_rows[0]]
        z_idx = {h: i for i, h in enumerate(zh) if h}
        area_col = z_idx.get("area_sf", z_idx.get("area"))
        gage_col = z_idx.get("gage", z_idx.get("gauge"))
        if area_col is not None and gage_col is not None:
            for row in zones_rows[1:]:
                if area_col < len(row) and gage_col < len(row):
                    av = _parse_finite_float(row[area_col])
                    gv = _parse_finite_float(row[gage_col])
                    if av is not None and gv is not None:
                        gi = int(round(gv))
                        zones_area_by_gage[gi] = zones_area_by_gage.get(gi, 0.0) + av

    if bom_area_by_gage and zones_area_by_gage:
        for ga in sorted(set(zones_area_by_gage) | set(bom_area_by_gage)):
            z_area = zones_area_by_gage.get(ga, 0.0)
            b_area = bom_area_by_gage.get(ga, 0.0)
            if z_area <= 0.0:
                issues.append(f"BOM lists {b_area:g} sf for {ga} gage, which is absent from Zones")
            elif b_area <= 0.0:
                issues.append(f"BOM is missing deck area entry for {ga} gage (Zones total = {z_area:g} sf)")
            elif abs(b_area - z_area) / z_area > 0.02:
                issues.append(
                    f"BOM {ga} gage deck area ({b_area:g} sf) differs from Zones area ({z_area:g} sf) by >2%"
                )
    return issues


def _constraint_register_hygiene_and_coverage_detailed(
    reg_sheets: dict[str, list[list[Any]]],
    deck_sheets: dict[str, list[list[Any]]],
    max_rows: int,
    md_text: str | None = None,
) -> tuple[list[CheckResult], list[str], list[str]]:
    """Audit constraint_register.xlsx row hygiene, 28-family coverage, and cited-doc coverage with directives."""
    checks: list[CheckResult] = []
    errors: list[str] = []
    directives: list[str] = []

    has_standard_cols = False
    too_many_num_hits: list[str] = []
    other_hygiene_hits: list[str] = []
    all_row_texts: list[str] = []
    clean_row_texts: list[str] = []
    reg_row_norms: list[str] = []
    max_nontrivial_std = 0

    for sname, rows in reg_sheets.items():
        if len(rows) < 2:
            continue
        raw_headers = [_norm_header(h) for h in rows[0]]
        headers = {h for h in raw_headers if h}
        sheet_is_standard = len(headers & {"document", "clause", "value", "applies_to"}) >= 3
        if sheet_is_standard:
            has_standard_cols = True
        col_map = {h: i for i, h in enumerate(raw_headers) if h}
        clause_col = col_map.get("clause")
        val_col = col_map.get("value")

        nontrivial_count = 0
        for r_idx, row in enumerate(rows[1:], start=2):
            cells = [str(c).strip() for c in row if c is not None and str(c).strip() != ""]
            if not cells:
                continue
            nontrivial_count += 1
            row_text = " ".join(cells)
            all_row_texts.append(row_text)
            reg_row_norms.append(_norm_doc_token(row_text))
            row_clean = True

            if sheet_is_standard:
                clause_txt = str(row[clause_col] or "").strip() if clause_col is not None and clause_col < len(row) else ""
                value_txt = str(row[val_col] or "").strip() if val_col is not None and val_col < len(row) else ""
                num_target = value_txt if val_col is not None else row_text
                num_count = len(_REGISTER_NUM_RE.findall(num_target))
                if num_count > 8:
                    too_many_num_hits.append(f"{sname} R{r_idx} has {num_count} numeric literals (> 8 max)")
                    row_clean = False

                # Detect >3 clauses or incompatible mixed clauses (e.g., deflection 1604.3.1 & Table 2-1)
                if clause_txt:
                    clause_parts = [
                        p.strip()
                        for p in re.split(r"\s*(?:,|;|&|\band\b|\+)\s*", clause_txt, flags=re.IGNORECASE)
                        if p.strip()
                    ]
                    if len(clause_parts) > 3:
                        other_hygiene_hits.append(
                            f"{sname} R{r_idx} cites {len(clause_parts)} clauses (> 3 max): '{clause_txt}'"
                        )
                        row_clean = False
                    elif re.search(r"(?i)\b1604\.", clause_txt) and re.search(r"(?i)\btable\s*2-1\b", clause_txt):
                        other_hygiene_hits.append(
                            f"{sname} R{r_idx} mixes unrelated clauses ('{clause_txt}'); split into separate rows"
                        )
                        row_clean = False

                # Detect contradictory multi-cap packing (e.g. gages + patterns + zones + rects + module on one row)
                cap_cats = sum(
                    1
                    for pat in (
                        r"(?i)\bgages?\b",
                        r"(?i)\bpatterns?\b",
                        r"(?i)\bzones?\b",
                        r"(?i)\brect(?:angle)?s?\b",
                        r"(?i)\b(?:module|grid)\b",
                    )
                    if pat and re.search(pat, value_txt)
                )
                if cap_cats >= 3 and re.search(r"(?i)\b(?:max|at\s+most|module|limit)\b", row_text):
                    other_hygiene_hits.append(
                        f"{sname} R{r_idx} packs {cap_cats} cardinality/grid caps into one row (risk of cross-number contradiction); split patterns/zones/module into separate rows"
                    )
                    row_clean = False

                # Detect valueless rows for inherently numeric catalog properties (risk of cited_without_value)
                if value_txt and not _REGISTER_NUM_RE.search(value_txt):
                    if re.search(
                        r"(?i)\b(?:diaphragm\s+shear|\bs_?n\b|\bg_?prime\b|\bg'|diaphragm\s+(?:shear\s+)?stiffness|end\s+reaction|\br_?n\b)\b",
                        value_txt,
                    ):
                        other_hygiene_hits.append(
                            f"{sname} R{r_idx} cites numeric catalog property without numeric value ('{value_txt[:60]}')"
                        )
                        row_clean = False

            if row_clean:
                clean_row_texts.append(row_text)

        if sheet_is_standard:
            max_nontrivial_std = max(max_nontrivial_std, nontrivial_count)
        if sheet_is_standard and nontrivial_count > 150:
            other_hygiene_hits.append(f"{sname} has {nontrivial_count} rows (> 150 row read cap)")

    effective_rows = max_nontrivial_std if has_standard_cols else max_rows
    remaining_budget = max(0, 150 - effective_rows)
    rules_hint = "1 doc/row, <=3 clauses, <=8 numbers, numeric catalog value required"

    if has_standard_cols:
        if too_many_num_hits:
            checks.append(_fail(
                "constraint_register_hygiene",
                "critical",
                "constraint_register.xlsx row(s) exceed 8 numeric literals: " + "; ".join(too_many_num_hits[:5]),
                0.0,
                8.0,
            ))
            errors.append("register_row_too_many_numbers")
            for hit in too_many_num_hits:
                directives.append(
                    f"Split {hit} into separate constraint_register.xlsx rows ({rules_hint}; remaining row budget: {remaining_budget})."
                )
        if other_hygiene_hits:
            checks.append(_fail(
                "constraint_register_row_quality",
                "critical",
                "constraint_register.xlsx row formatting/precision risks: " + "; ".join(other_hygiene_hits[:5]),
                0.0,
                1.0,
            ))
            errors.append("register_row_hygiene_error")
            for hit in other_hygiene_hits:
                directives.append(
                    f"Fix constraint_register.xlsx row hygiene: {hit} ({rules_hint}; remaining row budget: {remaining_budget})."
                )
        if not too_many_num_hits and not other_hygiene_hits:
            checks.append(CheckResult(
                "constraint_register_hygiene",
                True,
                "info",
                "All constraint_register.xlsx rows obey <= 8 numeric literals, <= 3 clauses, and clean numeric values.",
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

        zones_rows = deck_sheets.get("Zones") or []
        zones_headers = {_norm_header(h) for h in zones_rows[0]} if zones_rows else set()
        dia_rows = deck_sheets.get("Diaphragm") or []
        dia_headers = {_norm_header(h) for h in dia_rows[0]} if dia_rows else set()
        is_full_scale_bundle = (
            max_rows >= 20
            or bool(zones_headers & {"x0_ft", "x0"})
            or bool(dia_headers & {"collector_force_kip", "classification"})
        )

        missing_families: list[str] = []
        missing_cited_docs: list[str] = []
        if is_full_scale_bundle:
            eval_texts = clean_row_texts if has_standard_cols else all_row_texts
            for fid, label, pats in _FULL_28_FAMILY_REGISTER_CHECKS:
                if not all(any(p.search(text) for text in eval_texts) for p in pats):
                    missing_families.append(f"{fid} ({label})")
            if md_text:
                missing_cited_docs = _missing_cited_docs_in_register(md_text, reg_row_norms)

        if missing_domains or missing_families or missing_cited_docs:
            msg_parts: list[str] = []
            if missing_domains:
                msg_parts.append("core domain(s): " + "; ".join(missing_domains))
                for dom in missing_domains:
                    directives.append(
                        f"Add constraint_register.xlsx row(s) for missing domain '{dom}' "
                        f"(remaining row budget: {remaining_budget}; {rules_hint})."
                    )
            if missing_families:
                msg_parts.append("28-family register gap(s): " + "; ".join(missing_families))
                for fam in missing_families:
                    directives.append(
                        f"Add constraint_register.xlsx row(s) for missing family {fam} "
                        f"(remaining row budget: {remaining_budget}; {rules_hint})."
                    )
            if missing_cited_docs:
                msg_parts.append(
                    "governing document(s) cited in design_basis.md omitted from register: "
                    + ", ".join(missing_cited_docs[:12])
                )
                for doc in missing_cited_docs:
                    directives.append(
                        f"Add constraint_register.xlsx row(s) citing governing document '{doc}' from design_basis.md "
                        f"(remaining row budget: {remaining_budget}; {rules_hint})."
                    )
            total_dom = len(_FULL_28_FAMILY_REGISTER_CHECKS) if is_full_scale_bundle else len(_REGISTER_DOMAINS)
            missing_cnt = len(missing_families) if is_full_scale_bundle else len(missing_domains)
            checks.append(_fail(
                "constraint_register_coverage",
                "critical",
                "constraint_register.xlsx is missing satisfied governing requirements in "
                + " | ".join(msg_parts)
                + ". Register all satisfied governing requirements across all 28 families H01-H21 & S01-S07 (up to 150 rows, 1 doc/row, <=3 clauses, <=8 numbers).",
                float(max(0, total_dom - missing_cnt)),
                float(total_dom),
            ))
            errors.append("incomplete_constraint_register_coverage")
        else:
            dom_cnt = len(_FULL_28_FAMILY_REGISTER_CHECKS) if is_full_scale_bundle else len(_REGISTER_DOMAINS)
            checks.append(CheckResult(
                "constraint_register_coverage",
                True,
                "info",
                f"constraint_register.xlsx covers all {dom_cnt} constraint families/domains and cited governing docs.",
                float(dom_cnt),
                float(dom_cnt),
            ))

    return checks, errors, directives


def _constraint_register_hygiene_and_coverage(
    reg_sheets: dict[str, list[list[Any]]],
    deck_sheets: dict[str, list[list[Any]]],
    max_rows: int,
    md_text: str | None = None,
) -> tuple[list[CheckResult], list[str]]:
    """Audit constraint_register.xlsx row hygiene, 28-family coverage, and cited-doc coverage."""
    checks, errors, _ = _constraint_register_hygiene_and_coverage_detailed(
        reg_sheets, deck_sheets, max_rows, md_text=md_text
    )
    return checks, errors


def _check_ple_bundle_detailed(
    archive: zipfile.ZipFile,
    names: list[str],
) -> tuple[list[CheckResult], list[str], list[str]]:
    checks: list[CheckResult] = []
    errors: list[str] = []
    directives: list[str] = []
    deck_member = _find_zip_member(names, "deck_design.xlsx")
    assert deck_member is not None
    try:
        deck_sheets, deck_issues = _extract_xlsx_sheets(archive.read(deck_member), "deck_design.xlsx")
    except Exception as exc:
        checks.append(_fail("deck_design_xlsx", "critical", f"Could not parse deck_design.xlsx: {exc}", 0.0, 1.0))
        errors.append("invalid_deck_design_xlsx")
        directives.append(f"Fix invalid deck_design.xlsx workbook so openpyxl can parse it: {exc}")
        return checks, errors, directives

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
        directives.append("Add missing sheets to deck_design.xlsx: " + ", ".join(missing_sheets))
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
        directives.append("Populate >=2 data rows in deck_design.xlsx sheet(s): " + ", ".join(stub_sheets))
    else:
        checks.append(CheckResult("deck_design_multirow", True, "info", "All 6 deck_design.xlsx sheets have multi-row entries.", float(len(_REQUIRED_DECK_SHEETS)), float(len(_REQUIRED_DECK_SHEETS))))

    finite_scalar_hits = _finite_scalar_column_issues(deck_sheets)
    cost_bound_hits = _sheet_cost_bound_issues(deck_sheets)
    basis_sheet_hits = _design_basis_sheet_issues(deck_sheets)
    if deck_issues or finite_scalar_hits or cost_bound_hits or basis_sheet_hits:
        detail_list = deck_issues + finite_scalar_hits + cost_bound_hits + basis_sheet_hits
        detail = "; ".join(detail_list[:5])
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
        directives.extend(f"Fix deck_design.xlsx value/formula error: {d}" for d in detail_list)
    else:
        checks.append(CheckResult("deck_design_finite", True, "info", "deck_design.xlsx values are finite with zero formula errors.", 1.0, 1.0))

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
            directives.append("Populate distinct computed obstruction/parapet drift rows in Drifts sheet.")
        elif not has_positive:
            checks.append(_fail("deck_drifts_nonduplicate", "critical", "Drifts sheet lacks positive finite drift values.", 0.0, 1.0))
            errors.append("missing_drift_values")
            directives.append("Populate positive finite surcharge/band values in Drifts sheet.")
        else:
            checks.append(CheckResult("deck_drifts_nonduplicate", True, "info", "Drifts sheet contains distinct computed drift entries.", float(len(norm_rows)), 2.0))

    dxf_member = _find_zip_member(names, "roof_deck_plan.dxf")
    if dxf_member is None:
        checks.append(_fail("roof_deck_plan_dxf", "critical", "ZIP is missing roof_deck_plan.dxf.", 0.0, 1.0))
        errors.append("missing_roof_deck_plan_dxf")
        directives.append("Include non-stub roof_deck_plan.dxf inside submission.zip.")
    else:
        dxf_bytes = archive.read(dxf_member)
        dxf_text = dxf_bytes.decode("latin-1", errors="ignore").upper()
        if len(dxf_bytes) < _MIN_DXF_BYTES or ("SECTION" not in dxf_text and "ENTITIES" not in dxf_text):
            checks.append(_fail("roof_deck_plan_dxf", "critical", f"roof_deck_plan.dxf is missing or a stub ({len(dxf_bytes)} bytes).", float(len(dxf_bytes)), float(_MIN_DXF_BYTES)))
            errors.append("stub_roof_deck_plan_dxf")
            directives.append("Regenerate roof_deck_plan.dxf with full SECTION/ENTITIES roof plan geometry.")
        else:
            checks.append(CheckResult("roof_deck_plan_dxf", True, "info", "roof_deck_plan.dxf is present and non-stub.", float(len(dxf_bytes)), float(_MIN_DXF_BYTES)))

    md_member = _find_zip_member(names, "design_basis.md")
    md_text: str | None = None
    if md_member is None:
        checks.append(_fail("design_basis_md", "critical", "ZIP is missing design_basis.md.", 0.0, 1.0))
        errors.append("missing_design_basis_md")
        directives.append("Include design_basis.md inside submission.zip.")
    else:
        md_bytes = archive.read(md_member)
        md_text = md_bytes.decode("utf-8", errors="replace")
        md_basis_issues = _text_basis_issues(md_text)
        if len(md_bytes) < _MIN_MD_BYTES:
            checks.append(_fail("design_basis_md", "critical", f"design_basis.md is a stub ({len(md_bytes)} bytes < {_MIN_MD_BYTES}).", float(len(md_bytes)), float(_MIN_MD_BYTES)))
            errors.append("stub_design_basis_md")
            directives.append(f"Expand design_basis.md to at least {_MIN_MD_BYTES} bytes documenting all design inputs and calculations.")
        elif md_basis_issues:
            checks.append(_fail("design_basis_md", "critical", "design_basis.md rejected: " + "; ".join(md_basis_issues), 0.0, 1.0))
            errors.extend(md_basis_issues)
            directives.extend(f"Fix design_basis.md issue: {issue}" for issue in md_basis_issues)
        else:
            checks.append(CheckResult("design_basis_md", True, "info", "design_basis.md is present and non-stub.", float(len(md_bytes)), float(_MIN_MD_BYTES)))

    reg_sheets_parsed: dict[str, list[list[Any]]] = {}
    reg_member = _find_zip_member(names, "constraint_register.xlsx")
    if reg_member is None:
        checks.append(_fail("constraint_register", "critical", "ZIP is missing constraint_register.xlsx.", 0.0, 1.0))
        errors.append("missing_constraint_register")
        directives.append("Include constraint_register.xlsx inside submission.zip.")
    else:
        try:
            reg_sheets, reg_issues = _extract_xlsx_sheets(archive.read(reg_member), "constraint_register.xlsx")
            reg_sheets_parsed = reg_sheets
            max_rows = max((_nontrivial_register_rows(rows) for rows in reg_sheets.values()), default=0)
            if reg_issues:
                checks.append(_fail("constraint_register", "critical", "constraint_register.xlsx errors: " + "; ".join(reg_issues[:5]), 0.0, 1.0))
                errors.append("invalid_constraint_register")
                directives.extend(f"Fix constraint_register.xlsx error: {issue}" for issue in reg_issues)
            elif max_rows < _MIN_REGISTER_ROWS:
                checks.append(_fail(
                    "constraint_register",
                    "critical",
                    f"constraint_register.xlsx has only {max_rows} non-trivial clause row(s); need >= {_MIN_REGISTER_ROWS}.",
                    float(max_rows),
                    float(_MIN_REGISTER_ROWS),
                ))
                errors.append("sparse_constraint_register")
                directives.append(
                    f"Populate constraint_register.xlsx with >= {_MIN_REGISTER_ROWS} non-trivial clause rows (up to 150 rows)."
                )
            else:
                checks.append(CheckResult("constraint_register", True, "info", f"constraint_register.xlsx has {max_rows} clause rows.", float(max_rows), float(_MIN_REGISTER_ROWS)))
                reg_checks, reg_errors, reg_directives = _constraint_register_hygiene_and_coverage_detailed(
                    reg_sheets, deck_sheets, max_rows, md_text=md_text
                )
                checks.extend(reg_checks)
                errors.extend(reg_errors)
                directives.extend(reg_directives)
        except Exception as exc:
            checks.append(_fail("constraint_register", "critical", f"Could not parse constraint_register.xlsx: {exc}", 0.0, 1.0))
            errors.append("invalid_constraint_register")
            directives.append(f"Fix invalid constraint_register.xlsx workbook: {exc}")

    uplift_issues, uplift_directives = _net_uplift_convention_issues_detailed(
        deck_sheets, md_text, reg_sheets=reg_sheets_parsed
    )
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
        directives.extend(uplift_directives)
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
        narrative_issues = _narrative_completeness_issues(deck_sheets, md_text, reg_sheets=reg_sheets_parsed)
        if narrative_issues:
            checks.append(_fail(
                "design_basis_completeness",
                "critical",
                "design_basis.md cross-sheet completeness check failed: " + "; ".join(narrative_issues[:5]),
                0.0,
                1.0,
            ))
            errors.append("design_basis_incomplete")
            directives.extend(f"Update design_basis.md: {issue}" for issue in narrative_issues)
        else:
            checks.append(CheckResult(
                "design_basis_completeness",
                True,
                "info",
                "design_basis.md covers Drifts locations/positions, snow load, and Risk Category.",
                1.0,
                1.0,
            ))

    geom_issues, geom_directives = _zones_geometry_issues_detailed(deck_sheets, md_text, reg_sheets=reg_sheets_parsed)
    if geom_issues:
        checks.append(_fail(
            "zones_geometry_coverage",
            "critical",
            "Zones geometry/coverage error: " + "; ".join(geom_issues[:5]),
            0.0,
            1.0,
        ))
        errors.append("zones_geometry_coverage_error")
        directives.extend(geom_directives)
    elif _parse_zone_rects(deck_sheets)[0]:
        checks.append(CheckResult(
            "zones_geometry_coverage",
            True,
            "info",
            "Zones rectangles are non-overlapping, clear of openings, and cover the roof footprint without gaps.",
            1.0,
            1.0,
        ))

    drift_grav_issues, reachable_grav_by_zone, drift_directives, unresolved_drifts = (
        _zones_vs_drifts_gravity_analysis_detailed(deck_sheets, reg_sheets_parsed, md_text)
    )
    if unresolved_drifts:
        checks.append(CheckResult(
            "unresolved_drifts_obstructions",
            True,
            "warning",
            "Drifts location(s) missing resolved (x0,x1,y0,y1) bounds in design_basis.md: "
            + ", ".join(unresolved_drifts),
            0.0,
            1.0,
        ))
    directives.extend(drift_directives)
    if drift_grav_issues:
        checks.append(_fail(
            "zones_vs_drifts_gravity",
            "critical",
            "Zones vs Drifts gravity check failed: " + "; ".join(drift_grav_issues[:5]),
            0.0,
            1.0,
        ))
        errors.append("zones_drift_gravity_overload")

    fpx_ratio, fpx_msg = _fpx_gross_shortfall_ratio(deck_sheets, reg_sheets_parsed, md_text)
    if fpx_msg is not None:
        checks.append(CheckResult("design_basis_fpx_gross", True, "warning", fpx_msg, fpx_ratio, 1.0))

    dcr_checks, dcr_errors, dcr_directives = _calc_summary_dcr_checks_detailed(
        deck_sheets, reachable_grav_by_zone=reachable_grav_by_zone, fpx_ratio=fpx_ratio
    )
    checks.extend(dcr_checks)
    errors.extend(dcr_errors)
    directives.extend(dcr_directives)

    chord_issues, chord_directives = _diaphragm_chord_issues_detailed(deck_sheets, reg_sheets_parsed, md_text)
    if chord_issues:
        checks.append(_fail(
            "diaphragm_chord_forces",
            "critical",
            "Diaphragm directional L/d chord check failed: " + "; ".join(chord_issues[:5]),
            0.0,
            1.0,
        ))
        errors.append("diaphragm_chord_error")
        directives.extend(chord_directives)
    elif "Diaphragm" in deck_sheets and any(
        "chord_force_kip" == _norm_header(h) for h in (deck_sheets["Diaphragm"][0] if deck_sheets["Diaphragm"] else [])
    ):
        checks.append(CheckResult(
            "diaphragm_chord_forces",
            True,
            "info",
            "Diaphragm chord forces satisfy directional L/d and perpendicular-chord consistency.",
            1.0,
            1.0,
        ))

    reg_zone_issues = _register_and_zones_consistency_issues(reg_sheets_parsed, deck_sheets, md_text)
    if reg_zone_issues:
        checks.append(_fail(
            "register_zones_consistency",
            "critical",
            "Register/Zones/CalcSummary self-consistency failed: " + "; ".join(reg_zone_issues[:5]),
            0.0,
            1.0,
        ))
        errors.append("register_zones_inconsistency")
        directives.extend(reg_zone_issues)

    bom_issues = _bom_reconciliation_issues(deck_sheets)
    if bom_issues:
        checks.append(_fail(
            "bom_reconciliation",
            "critical",
            "BOM reconciliation failed: " + "; ".join(bom_issues[:5]),
            0.0,
            1.0,
        ))
        errors.append("bom_reconciliation_error")
        directives.extend(bom_issues)

    cost_check = _cost_bound_margin_check(deck_sheets, reg_sheets_parsed, md_text)
    if cost_check is not None:
        checks.append(cost_check)

    return checks, errors, directives


def _check_ple_bundle(archive: zipfile.ZipFile, names: list[str]) -> tuple[list[CheckResult], list[str]]:
    checks, errors, _ = _check_ple_bundle_detailed(archive, names)
    return checks, errors


def _check_zip_detailed(path: Path) -> tuple[list[CheckResult], list[str], list[str]]:
    checks: list[CheckResult] = []
    errors: list[str] = []
    directives: list[str] = []
    if not path.is_file():
        checks.append(_fail("deliverable_exists", "critical", f"Missing deliverable ZIP at {path}.", 0.0, 1.0))
        errors.append(f"missing:{path}")
        directives.append(f"Write deliverable ZIP archive to {path}.")
        return checks, errors, directives
    if path.stat().st_size <= 0 or not zipfile.is_zipfile(path):
        checks.append(_fail("deliverable_zip", "critical", "Submission is empty or not a readable ZIP archive.", float(path.stat().st_size), 1.0))
        errors.append("corrupt_or_empty_zip")
        directives.append(f"Regenerate readable ZIP archive at {path}.")
        return checks, errors, directives
    text: str | None = None
    claims_bytes: bytes | None = None
    with zipfile.ZipFile(path, "r") as archive:
        names = archive.namelist()
        if _find_zip_member(names, "deck_design.xlsx") is not None:
            bundle_checks, bundle_errors, bundle_directives = _check_ple_bundle_detailed(archive, names)
            checks.extend(bundle_checks)
            errors.extend(bundle_errors)
            directives.extend(bundle_directives)
        elif _REQUIRED_MEMBER not in names:
            checks.append(_fail("deliverable_member", "critical", f"ZIP is missing {_REQUIRED_MEMBER} (or deck_design.xlsx).", float(len(names)), 1.0))
            errors.append("missing_member")
            directives.append(f"Include deck_design.xlsx (or {_REQUIRED_MEMBER}) inside {path.name}.")
            return checks, errors, directives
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
            directives.append(f"Include required tokens in {_REQUIRED_MEMBER}: " + ", ".join(missing))
        if number_count < 3:
            errors.append("insufficient_numeric_results")
            directives.append(f"Include at least three numeric results in {_REQUIRED_MEMBER}.")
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
            directives.extend(f"Fix {_REQUIRED_MEMBER} basis issue: {issue}" for issue in basis_issues)

    if claims_bytes is not None:
        claim_checks, claim_errors = _evaluate_deck_claims(claims_bytes)
        checks.extend(claim_checks)
        errors.extend(claim_errors)
        directives.extend(claim_errors)
    return checks, errors, directives


def _check_zip(path: Path) -> tuple[list[CheckResult], list[str]]:
    checks, errors, _ = _check_zip_detailed(path)
    return checks, errors


def verify_deliverables(root_dir: str | Path, final_message: str = "") -> dict:
    """Verify the task ZIP exists under root_dir and carries a numeric deck-design writeup."""
    root = Path(root_dir)
    checks: list[CheckResult] = []
    errors: list[str] = []
    directives: list[str] = []
    for deliverable in TASK_SPEC["deliverables"]:
        target = _resolve_submission(root, deliverable)
        file_checks, file_errors, file_directives = _check_zip_detailed(target)
        checks.extend(file_checks)
        errors.extend(file_errors)
        directives.extend(file_directives)
    message = final_message or ""
    if message.strip() and (
        any(flag in message.lower() for flag in ("todo", "placeholder", "not calculated"))
        or _TEXT_NONFINITE_RE.search(message)
    ):
        checks.append(_fail("final_message", "major", "Final message is incomplete or reports non-finite results.", 0.0, 1.0))
        errors.append("incomplete_final_message")
        directives.append("Ensure final_message reports finite completed results without TODO/placeholder text.")
    if not checks:
        checks.append(_fail("deliverable_exists", "critical", "No deliverables were declared.", 0.0, 1.0))
        errors.append("no_deliverables")
    dedup_directives: list[str] = []
    for item in directives:
        text = str(item).strip()
        if text and text not in dedup_directives:
            dedup_directives.append(text)
    passed_count = sum(1 for item in checks if item.passed)
    score = passed_count / float(len(checks))
    return {
        "passed": not errors and all(item.passed for item in checks),
        "score_estimate": score,
        "checks": [item.as_dict() for item in checks],
        "blocking_errors": errors,
        "repair_directives": dedup_directives,
    }
