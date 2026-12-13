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
