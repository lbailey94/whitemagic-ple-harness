"""Deterministic SI/Imperial dimensional verifier, equation checker, and blind Skeptic clause audit."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import math
import operator
import re
import shutil
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

from harness.context_waterfall import Pin
from harness.domain_verifiers import (
    get_domain_verifier,
    match_domain_verifiers,
    normalize_domain_result,
)
from harness.xlsx_utils import extract_xlsx_sheets

VerdictType = Literal["SURVIVED", "WEAKENED", "FALSIFIED"]
ConstraintOp = Literal["<=", "<", ">=", ">", "==", "!="]

# Base dimensions: (Mass kg, Length m, Time s, Current A)
Dimension = tuple[int, int, int, int]


class UnitDimensionError(ValueError):
    """Raised when units are unknown or dimensionally incompatible."""


_ATOM_UNITS: dict[str, tuple[float, Dimension]] = {
    # Dimensionless
    "": (1.0, (0, 0, 0, 0)),
    "-": (1.0, (0, 0, 0, 0)),
    "1": (1.0, (0, 0, 0, 0)),
    "ratio": (1.0, (0, 0, 0, 0)),
    "%": (0.01, (0, 0, 0, 0)),
    # Length
    "mm": (1e-3, (0, 1, 0, 0)),
    "cm": (1e-2, (0, 1, 0, 0)),
    "m": (1.0, (0, 1, 0, 0)),
    "km": (1e3, (0, 1, 0, 0)),
    "in": (0.0254, (0, 1, 0, 0)),
    "ft": (0.3048, (0, 1, 0, 0)),
    # Area aliases
    "mm2": (1e-6, (0, 2, 0, 0)),
    "cm2": (1e-4, (0, 2, 0, 0)),
    "m2": (1.0, (0, 2, 0, 0)),
    "in2": (0.0254**2, (0, 2, 0, 0)),
    "ft2": (0.3048**2, (0, 2, 0, 0)),
    # Volume aliases
    "mm3": (1e-9, (0, 3, 0, 0)),
    "cm3": (1e-6, (0, 3, 0, 0)),
    "m3": (1.0, (0, 3, 0, 0)),
    "in3": (0.0254**3, (0, 3, 0, 0)),
    "ft3": (0.3048**3, (0, 3, 0, 0)),
    # Second moment of area
    "mm4": (1e-12, (0, 4, 0, 0)),
    "m4": (1.0, (0, 4, 0, 0)),
    "in4": (0.0254**4, (0, 4, 0, 0)),
    # Mass
    "g": (1e-3, (1, 0, 0, 0)),
    "kg": (1.0, (1, 0, 0, 0)),
    "lb": (0.45359237, (1, 0, 0, 0)),
    "lbm": (0.45359237, (1, 0, 0, 0)),
    # Time
    "s": (1.0, (0, 0, 1, 0)),
    "min": (60.0, (0, 0, 1, 0)),
    "hr": (3600.0, (0, 0, 1, 0)),
    # Force
    "N": (1.0, (1, 1, -2, 0)),
    "kN": (1e3, (1, 1, -2, 0)),
    "MN": (1e6, (1, 1, -2, 0)),
    "lbf": (4.4482216152605, (1, 1, -2, 0)),
    "kip": (4448.2216152605, (1, 1, -2, 0)),
    # Stress / Pressure
    "Pa": (1.0, (1, -1, -2, 0)),
    "kPa": (1e3, (1, -1, -2, 0)),
    "MPa": (1e6, (1, -1, -2, 0)),
    "GPa": (1e9, (1, -1, -2, 0)),
    "psi": (6894.757293168, (1, -1, -2, 0)),
    "ksi": (6894757.293168, (1, -1, -2, 0)),
    "psf": (47.8802589803, (1, -1, -2, 0)),
    "ksf": (47880.2589803, (1, -1, -2, 0)),
    # Energy / Moment
    "J": (1.0, (1, 2, -2, 0)),
    "kJ": (1e3, (1, 2, -2, 0)),
    "MJ": (1e6, (1, 2, -2, 0)),
    # Power
    "W": (1.0, (1, 2, -3, 0)),
    "kW": (1e3, (1, 2, -3, 0)),
    "MW": (1e6, (1, 2, -3, 0)),
    # Electrical
    "A": (1.0, (0, 0, 0, 1)),
    "mA": (1e-3, (0, 0, 0, 1)),
    "kA": (1e3, (0, 0, 0, 1)),
    "V": (1.0, (1, 2, -3, -1)),
    "mV": (1e-3, (1, 2, -3, -1)),
    "kV": (1e3, (1, 2, -3, -1)),
    "Ohm": (1.0, (1, 2, -3, -2)),
    "ohm": (1.0, (1, 2, -3, -2)),
    "kOhm": (1e3, (1, 2, -3, -2)),
    "MOhm": (1e6, (1, 2, -3, -2)),
    # Unit weight / density shorthands
    "pcf": (157.087463846, (1, -2, -2, 0)),
    "kcf": (157087.463846, (1, -2, -2, 0)),
}

_UNIT_ALIASES: dict[str, str] = {
    "N-m": "N*m",
    "kN-m": "kN*m",
    "MN-m": "MN*m",
    "kip-ft": "kip*ft",
    "kip-in": "kip*in",
    "lbf-ft": "lbf*ft",
    "lbf-in": "lbf*in",
    "ft-kip": "kip*ft",
    "kips": "kip",
    "ohms": "Ohm",
    "Ω": "Ohm",
}


def _dim_add(a: Dimension, b: Dimension, sign: int = 1) -> Dimension:
    return (a[0] + sign * b[0], a[1] + sign * b[1], a[2] + sign * b[2], a[3] + sign * b[3])


def _dim_scale(a: Dimension, exp: int) -> Dimension:
    return (a[0] * exp, a[1] * exp, a[2] * exp, a[3] * exp)


def parse_unit(unit_str: str) -> tuple[float, Dimension]:
    """Parse a simple or compound engineering unit into (si_scale, (M, L, T, I))."""
    raw = (unit_str or "").strip()
    if raw in _UNIT_ALIASES:
        raw = _UNIT_ALIASES[raw]
    if raw in _ATOM_UNITS:
        return _ATOM_UNITS[raw]

    norm = raw.replace("·", "*").replace(" ", "")
    if norm in _UNIT_ALIASES:
        norm = _UNIT_ALIASES[norm]
    if norm in _ATOM_UNITS:
        return _ATOM_UNITS[norm]

    parts = norm.split("/")
    if len(parts) > 2:
        raise UnitDimensionError(f"Unsupported multi-slash unit expression: '{unit_str}'")

    def eval_product(expr: str) -> tuple[float, Dimension]:
        if not expr or expr == "1":
            return 1.0, (0, 0, 0, 0)
        scale = 1.0
        dim: Dimension = (0, 0, 0, 0)
        for token in expr.split("*"):
            if not token:
                raise UnitDimensionError(f"Empty token in unit expression '{unit_str}'")
            m = re.fullmatch(r"([A-Za-z%]+)(?:\^(-?\d+))?", token)
            if not m:
                raise UnitDimensionError(f"Unrecognized unit token '{token}' in '{unit_str}'")
            atom, exp_str = m.group(1), m.group(2)
            if atom not in _ATOM_UNITS:
                raise UnitDimensionError(f"Unknown unit atom '{atom}' in '{unit_str}'")
            atom_scale, atom_dim = _ATOM_UNITS[atom]
            exp = int(exp_str) if exp_str is not None else 1
            scale *= atom_scale**exp
            dim = _dim_add(dim, _dim_scale(atom_dim, exp), sign=1)
        return scale, dim

    num_scale, num_dim = eval_product(parts[0])
    if len(parts) == 1:
        return num_scale, num_dim
    den_scale, den_dim = eval_product(parts[1])
    return num_scale / den_scale, _dim_add(num_dim, den_dim, sign=-1)


def convert_value(value: float, from_unit: str, to_unit: str) -> float:
    """Convert a scalar quantity between dimensionally compatible SI/Imperial units."""
    s1, d1 = parse_unit(from_unit)
    s2, d2 = parse_unit(to_unit)
    if d1 != d2:
        raise UnitDimensionError(
            f"Incompatible dimensions: '{from_unit}' {d1} cannot convert to '{to_unit}' {d2}."
        )
    return float(value) * (s1 / s2)


_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_SAFE_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
}
_SAFE_CONSTS = {"pi": math.pi, "e": math.e}


def safe_eval_expr(expr: str, variables: dict[str, float]) -> float:
    """Evaluate a pure arithmetic engineering expression using an AST whitelist."""
    tree = ast.parse(expr, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in variables:
                return float(variables[node.id])
            if node.id in _SAFE_CONSTS:
                return _SAFE_CONSTS[node.id]
            raise ValueError(f"Unknown variable '{node.id}' in expression '{expr}'")
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            return float(_SAFE_BINOPS[type(node.op)](_eval(node.left), _eval(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY:
            return float(_SAFE_UNARY[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            if fname in _SAFE_FUNCS and not node.keywords:
                args = [_eval(a) for a in node.args]
                return float(_SAFE_FUNCS[fname](*args))
        raise ValueError(f"Unsupported AST node {type(node).__name__} in expression '{expr}'")

    return _eval(tree)


@dataclass(frozen=True)
class VerificationFinding:
    """Single deterministic check result."""

    check_id: str
    category: str
    passed: bool
    severity: Literal["info", "warning", "error"]
    message: str
    repair_directive: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AdversarialClaimVerdict:
    """Blind Skeptic verdict on a single engineering claim/clause."""

    claim_id: str
    clause: str
    verdict: VerdictType
    confidence: float
    skeptic_critique: str
    repair_directive: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AdversarialReport:
    """Aggregate Skeptic vs Solver adversarial verification result."""

    overall_verdict: VerdictType
    confidence: float
    claim_verdicts: list[AdversarialClaimVerdict] = field(default_factory=list)
    repair_directives: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_verdict": self.overall_verdict,
            "confidence": self.confidence,
            "claim_verdicts": [c.to_dict() for c in self.claim_verdicts],
            "repair_directives": list(self.repair_directives),
        }


@dataclass(frozen=True)
class HardConstraint:
    """Single engineering constraint evaluated by the Hard-Constraint Gate."""

    constraint_id: str
    metric_key: str
    op: ConstraintOp
    limit: float
    unit: str = ""
    hard: bool = True
    description: str = ""
    source_clause: str = ""
    tol: float = 1e-9

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScoreBreakdown:
    """Exact PLE scoring dynamics: s = 0.4 * p + 0.6 * G * O'."""

    p: float
    G: int
    O: float
    O_naive: float
    O_prime: float
    s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_ple_score(
    p: float,
    G: int | bool,
    O: float,
    O_naive: float = 0.0,
) -> ScoreBreakdown:
    """Compute s = 0.4 * p + 0.6 * G * O' with O' = clip((O - O_naive)/(1 - O_naive), 0, 1)."""
    p_clamped = round(min(1.0, max(0.0, float(p))), 6)
    g_int = 1 if int(bool(G)) == 1 else 0
    o_val = float(O)
    o_base = float(O_naive)
    if o_base >= 1.0:
        o_prime = 1.0 if o_val >= 1.0 else 0.0
    else:
        raw_o_prime = (o_val - o_base) / (1.0 - o_base)
        o_prime = min(1.0, max(0.0, raw_o_prime))
    o_prime = round(o_prime, 6)
    s_val = round(0.4 * p_clamped + 0.6 * g_int * o_prime, 6)
    return ScoreBreakdown(
        p=p_clamped,
        G=g_int,
        O=round(o_val, 6),
        O_naive=round(o_base, 6),
        O_prime=o_prime,
        s=s_val,
    )


@dataclass(frozen=True)
class HardConstraintGateResult:
    """Outcome of evaluating hard & soft constraints (G=1 iff all hard constraints hold)."""

    g_feasible: bool
    G: int
    p: float
    total_constraints: int
    met_constraints: int
    failed_hard: list[VerificationFinding] = field(default_factory=list)
    failed_soft: list[VerificationFinding] = field(default_factory=list)
    findings: list[VerificationFinding] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "g_feasible": self.g_feasible,
            "G": self.G,
            "p": self.p,
            "total_constraints": self.total_constraints,
            "met_constraints": self.met_constraints,
            "failed_hard": [f.to_dict() for f in self.failed_hard],
            "failed_soft": [f.to_dict() for f in self.failed_soft],
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True)
class VerificationResult:
    """Combined deterministic + adversarial verification verdict."""

    passed: bool
    overall_verdict: VerdictType
    confidence: float
    reward_score: float
    findings: list[VerificationFinding]
    adversarial: AdversarialReport
    repair_directives: list[str]
    score_breakdown: ScoreBreakdown = field(
        default_factory=lambda: compute_ple_score(p=0.0, G=0, O=0.0, O_naive=0.0)
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "overall_verdict": self.overall_verdict,
            "confidence": self.confidence,
            "reward_score": self.reward_score,
            "findings": [f.to_dict() for f in self.findings],
            "adversarial": self.adversarial.to_dict(),
            "repair_directives": list(self.repair_directives),
            "score_breakdown": self.score_breakdown.to_dict(),
        }


class EarlyWriteCheckpoint:
    """Persists and restores verified G=1 compliant deliverables before optimization/timeout."""

    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)

    def _task_dir(self, task_id: str) -> Path:
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id)
        return self.checkpoint_dir / safe_id

    def persist_g1(
        self,
        task_id: str,
        deliverable: dict[str, Any],
        score: ScoreBreakdown,
        verification: VerificationResult,
        workspace_dir: Path | None = None,
        tracked_files: list[str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Path:
        """Persist a verified G=1 deliverable snapshot and tracked workspace files."""
        if score.G != 1:
            raise ValueError(f"Refusing early-write G=1 checkpoint when G={score.G} (hard gate failed).")

        tdir = self._task_dir(task_id)
        files_dir = tdir / "files"
        if files_dir.exists():
            shutil.rmtree(files_dir)
        files_dir.mkdir(parents=True, exist_ok=True)

        copied: list[str] = []
        if workspace_dir is not None and tracked_files:
            ws_root = Path(workspace_dir).resolve()
            for rel in tracked_files:
                src = (ws_root / rel).resolve()
                if not str(src).startswith(str(ws_root)) or not src.is_file():
                    continue
                dst = files_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied.append(rel)

        payload = {
            "task_id": task_id,
            "G": score.G,
            "p": score.p,
            "O": score.O,
            "O_naive": score.O_naive,
            "O_prime": score.O_prime,
            "s": score.s,
            "params": params or {},
            "deliverable": deliverable,
            "verification": verification.to_dict(),
            "tracked_files": copied,
            "deliverable_sha256": hashlib.sha256(
                json.dumps(deliverable, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
        }
        ckpt_file = tdir / "g1_checkpoint.json"
        ckpt_file.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return ckpt_file

    def load_g1(self, task_id: str) -> dict[str, Any] | None:
        """Load the latest verified G=1 checkpoint for `task_id`, if any."""
        ckpt_file = self._task_dir(task_id) / "g1_checkpoint.json"
        if not ckpt_file.is_file():
            return None
        data = json.loads(ckpt_file.read_text(encoding="utf-8"))
        if int(data.get("G", 0)) != 1:
            return None
        return data

    def restore_g1(self, task_id: str, workspace_dir: Path | None = None) -> dict[str, Any] | None:
        """Load the G=1 checkpoint and restore any snapshotted deliverable files into `workspace_dir`."""
        data = self.load_g1(task_id)
        if data is None:
            return None
        if workspace_dir is not None:
            ws_root = Path(workspace_dir).resolve()
            files_dir = self._task_dir(task_id) / "files"
            for rel in data.get("tracked_files", []):
                src = (files_dir / rel).resolve()
                dst = (ws_root / rel).resolve()
                if src.is_file() and str(dst).startswith(str(ws_root)):
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
        return data


SkepticHook = Callable[[dict[str, Any]], AdversarialReport]


class EngineeringVerifier:
    """Deterministic unit/equation/schema verifier + blind Skeptic adversarial auditor."""

    def check_unit_consistency(
        self,
        check_id: str,
        value: float,
        actual_unit: str,
        expected_unit: str,
        expected_value: float | None = None,
        rel_tol: float = 1e-2,
    ) -> VerificationFinding:
        """Verify dimensional compatibility and optional value match after conversion."""
        try:
            converted = convert_value(value, actual_unit, expected_unit)
        except UnitDimensionError as exc:
            return VerificationFinding(
                check_id=check_id,
                category="unit_dimension",
                passed=False,
                severity="error",
                message=str(exc),
                repair_directive=f"Convert '{check_id}' from '{actual_unit}' to dimensionally compatible '{expected_unit}'.",
            )

        if expected_value is not None:
            denom = max(abs(expected_value), 1e-12)
            rel_err = abs(converted - expected_value) / denom
            if rel_err > rel_tol:
                return VerificationFinding(
                    check_id=check_id,
                    category="unit_value",
                    passed=False,
                    severity="error",
                    message=(
                        f"{check_id}: {value} {actual_unit} (= {converted:.6g} {expected_unit}) "
                        f"deviates from expected {expected_value:.6g} {expected_unit} (rel_err={rel_err:.4%})."
                    ),
                    repair_directive=f"Recompute '{check_id}' in '{expected_unit}' to satisfy expected value {expected_value} +/- {rel_tol:.2%}.",
                )

        return VerificationFinding(
            check_id=check_id,
            category="unit_dimension",
            passed=True,
            severity="info",
            message=f"{check_id}: {value} {actual_unit} -> {converted:.6g} {expected_unit} OK.",
        )

    def check_equations(
        self, equations: list[dict[str, Any]], variables: dict[str, float]
    ) -> list[VerificationFinding]:
        """Verify numerical equation balance (`lhs == rhs` within tolerance)."""
        findings: list[VerificationFinding] = []
        for idx, eq in enumerate(equations):
            eq_id = str(eq.get("id", f"eq_{idx + 1}"))
            lhs_expr = str(eq["lhs"])
            rhs_expr = str(eq["rhs"])
            rel_tol = float(eq.get("rel_tol", 1e-3))
            abs_tol = float(eq.get("abs_tol", 1e-6))
            try:
                lhs_val = safe_eval_expr(lhs_expr, variables)
                rhs_val = safe_eval_expr(rhs_expr, variables)
                diff = abs(lhs_val - rhs_val)
                scale = max(abs(lhs_val), abs(rhs_val), 1.0)
                ok = diff <= max(abs_tol, rel_tol * scale)
                findings.append(
                    VerificationFinding(
                        check_id=eq_id,
                        category="equation_balance",
                        passed=ok,
                        severity="info" if ok else "error",
                        message=(
                            f"Equation '{eq_id}': lhs({lhs_expr})={lhs_val:.6g}, "
                            f"rhs({rhs_expr})={rhs_val:.6g}, diff={diff:.6g}"
                        ),
                        repair_directive="" if ok else f"Balance equation '{eq_id}' ({lhs_expr} = {rhs_expr}).",
                    )
                )
            except Exception as exc:
                findings.append(
                    VerificationFinding(
                        check_id=eq_id,
                        category="equation_balance",
                        passed=False,
                        severity="error",
                        message=f"Equation '{eq_id}' evaluation failed: {exc}",
                        repair_directive=f"Provide missing variables or fix syntax for equation '{eq_id}'.",
                    )
                )
        return findings

    def check_deliverables(
        self,
        deliverable: dict[str, Any],
        required_fields: list[str],
        workspace_dir: Path | None = None,
        required_files: list[str] | None = None,
    ) -> list[VerificationFinding]:
        """Verify required deliverable keys and non-empty generated files."""
        findings: list[VerificationFinding] = []
        for req_key in required_fields:
            present = req_key in deliverable and deliverable[req_key] is not None and deliverable[req_key] != ""
            findings.append(
                VerificationFinding(
                    check_id=f"field:{req_key}",
                    category="deliverable_schema",
                    passed=present,
                    severity="info" if present else "error",
                    message=f"Required field '{req_key}' {'present' if present else 'missing or empty'}.",
                    repair_directive="" if present else f"Populate deliverable field '{req_key}'.",
                )
            )

        if required_files:
            for rel in required_files:
                exists = workspace_dir is not None and (workspace_dir / rel).is_file() and (workspace_dir / rel).stat().st_size > 0
                findings.append(
                    VerificationFinding(
                        check_id=f"file:{rel}",
                        category="deliverable_file",
                        passed=exists,
                        severity="info" if exists else "error",
                        message=f"Required file '{rel}' {'exists and non-empty' if exists else 'missing or empty'}.",
                        repair_directive="" if exists else f"Write non-empty required output file '{rel}'.",
                    )
                )
        return findings

    def _default_blind_skeptic(self, blind_payload: dict[str, Any]) -> AdversarialReport:
        """Deterministic blind Skeptic cross-checking solver claims against pinned clauses & limits."""
        pins: dict[str, dict[str, Any]] = blind_payload.get("pins", {})
        claims: list[dict[str, Any]] = blind_payload.get("claims", [])
        quantities: dict[str, dict[str, Any]] = blind_payload.get("quantities", {})

        claim_verdicts: list[AdversarialClaimVerdict] = []
        directives: list[str] = []

        if not claims:
            directive = "Provide explicit engineering claims referencing pinned code clauses."
            claim_verdicts.append(
                AdversarialClaimVerdict(
                    claim_id="C0",
                    clause="general",
                    verdict="WEAKENED",
                    confidence=0.45,
                    skeptic_critique="No structured engineering claims were submitted for clause audit.",
                    repair_directive=directive,
                )
            )
            directives.append(directive)
        else:
            for idx, claim in enumerate(claims):
                cid = str(claim.get("id", f"C{idx + 1}"))
                clause = str(claim.get("clause", ""))
                metric_key = str(claim.get("metric_key", ""))
                claimed_val = claim.get("value")
                claimed_unit = str(claim.get("unit", ""))

                verdict: VerdictType = "SURVIVED"
                conf = 0.92
                critique = "Claim consistent with pinned invariants."
                directive = ""

                # Cross-check clause citation against pinned clauses if any pin mentions it
                pinned_clauses = {
                    p.get("source_clause", "") for p in pins.values() if p.get("source_clause")
                }
                if pinned_clauses and not clause:
                    verdict = "WEAKENED"
                    conf = 0.62
                    critique = "Claim omits governing code clause citation."
                    directive = f"Cite governing clause for {cid} (expected one of {sorted(pinned_clauses)})."
                elif metric_key and metric_key in pins:
                    pin_info = pins[metric_key]
                    pin_unit = str(pin_info.get("unit", ""))
                    if pin_unit and claimed_unit:
                        try:
                            conv = convert_value(float(claimed_val), claimed_unit, pin_unit)
                            if isinstance(pin_info.get("value"), (int, float)) and abs(pin_info["value"]) > 0:
                                min_req = pin_info.get("min_value")
                                if min_req is not None and conv < float(min_req):
                                    verdict = "FALSIFIED"
                                    conf = 0.95
                                    critique = f"{cid} value {conv:.4g} {pin_unit} violates minimum pin {min_req} {pin_unit}."
                                    directive = f"Increase {metric_key} in {cid} to >= {min_req} {pin_unit}."
                        except (UnitDimensionError, TypeError, ValueError) as exc:
                            verdict = "FALSIFIED"
                            conf = 0.96
                            critique = f"{cid} unit/value mismatch against pin '{metric_key}': {exc}"
                            directive = f"Fix unit/value of '{metric_key}' in {cid} to match '{pin_unit}'."

                # Check safety factor / utilization ratio if present in quantities
                if verdict == "SURVIVED" and "utilization_ratio" in quantities:
                    util = quantities["utilization_ratio"].get("value")
                    if isinstance(util, (int, float)) and util > 1.0:
                        verdict = "FALSIFIED"
                        conf = 0.97
                        critique = f"Utilization ratio {util:.3f} exceeds unity (1.0)."
                        directive = "Redesign section/component so utilization_ratio <= 1.0."

                if directive:
                    directives.append(directive)
                claim_verdicts.append(
                    AdversarialClaimVerdict(
                        claim_id=cid,
                        clause=clause or "unspecified",
                        verdict=verdict,
                        confidence=conf,
                        skeptic_critique=critique,
                        repair_directive=directive,
                    )
                )

        if any(c.verdict == "FALSIFIED" for c in claim_verdicts):
            overall: VerdictType = "FALSIFIED"
        elif any(c.verdict == "WEAKENED" for c in claim_verdicts):
            overall = "WEAKENED"
        else:
            overall = "SURVIVED"

        avg_conf = round(
            sum(c.confidence for c in claim_verdicts) / max(1, len(claim_verdicts)),
            4,
        )
        return AdversarialReport(
            overall_verdict=overall,
            confidence=avg_conf,
            claim_verdicts=claim_verdicts,
            repair_directives=directives,
        )

    def evaluate_constraints(
        self,
        constraints: list[HardConstraint | dict[str, Any]],
        quantities: dict[str, dict[str, Any]],
        variables: dict[str, float] | None = None,
    ) -> HardConstraintGateResult:
        """Evaluate hard and soft engineering constraints with unit conversion (G=1 gate)."""
        vars_map = dict(variables or {})
        findings: list[VerificationFinding] = []
        failed_hard: list[VerificationFinding] = []
        failed_soft: list[VerificationFinding] = []
        met_count = 0

        op_map: dict[str, Callable[[float, float, float], bool]] = {
            "<=": lambda v, lim, tol: v <= lim + tol,
            "<": lambda v, lim, tol: v < lim,
            ">=": lambda v, lim, tol: v >= lim - tol,
            ">": lambda v, lim, tol: v > lim,
            "==": lambda v, lim, tol: abs(v - lim) <= tol,
            "!=": lambda v, lim, tol: abs(v - lim) > tol,
        }

        for idx, raw_c in enumerate(constraints):
            c = (
                raw_c
                if isinstance(raw_c, HardConstraint)
                else HardConstraint(
                    constraint_id=str(raw_c.get("constraint_id") or raw_c.get("id") or f"constraint_{idx + 1}"),
                    metric_key=str(raw_c["metric_key"]),
                    op=str(raw_c["op"]),  # type: ignore[arg-type]
                    limit=float(raw_c["limit"]),
                    unit=str(raw_c.get("unit", "")),
                    hard=bool(raw_c.get("hard", True)),
                    description=str(raw_c.get("description", "")),
                    source_clause=str(raw_c.get("source_clause", "")),
                    tol=float(raw_c.get("tol", 1e-9)),
                )
            )
            q_entry = quantities.get(c.metric_key)
            val: float | None = None
            actual_unit = ""
            if isinstance(q_entry, dict) and isinstance(q_entry.get("value"), (int, float)):
                val = float(q_entry["value"])
                actual_unit = str(q_entry.get("unit", ""))
            elif c.metric_key in vars_map:
                val = float(vars_map[c.metric_key])
                actual_unit = c.unit

            if val is None or math.isnan(val) or math.isinf(val):
                f = VerificationFinding(
                    check_id=f"constraint:{c.constraint_id}",
                    category="hard_constraint" if c.hard else "soft_constraint",
                    passed=False,
                    severity="error" if c.hard else "warning",
                    message=f"Constraint '{c.constraint_id}' metric '{c.metric_key}' is missing or non-finite.",
                    repair_directive=f"Compute finite '{c.metric_key}' satisfying {c.metric_key} {c.op} {c.limit} {c.unit}.",
                )
                findings.append(f)
                (failed_hard if c.hard else failed_soft).append(f)
                continue

            if c.unit and actual_unit and actual_unit != c.unit:
                try:
                    val = convert_value(val, actual_unit, c.unit)
                except UnitDimensionError as exc:
                    f = VerificationFinding(
                        check_id=f"constraint:{c.constraint_id}",
                        category="hard_constraint" if c.hard else "soft_constraint",
                        passed=False,
                        severity="error" if c.hard else "warning",
                        message=f"Constraint '{c.constraint_id}' unit mismatch: {exc}",
                        repair_directive=f"Express '{c.metric_key}' in '{c.unit}'.",
                    )
                    findings.append(f)
                    (failed_hard if c.hard else failed_soft).append(f)
                    continue

            fn = op_map.get(c.op)
            ok = bool(fn(val, c.limit, c.tol)) if fn is not None else False
            if ok:
                met_count += 1
            f = VerificationFinding(
                check_id=f"constraint:{c.constraint_id}",
                category="hard_constraint" if c.hard else "soft_constraint",
                passed=ok,
                severity="info" if ok else ("error" if c.hard else "warning"),
                message=(
                    f"{'HARD' if c.hard else 'SOFT'} {c.constraint_id}: "
                    f"{c.metric_key}={val:.6g} {c.unit} {c.op} {c.limit:.6g} {c.unit} -> {'PASS' if ok else 'FAIL'}"
                ),
                repair_directive="" if ok else (
                    f"Adjust design so {c.metric_key} {c.op} {c.limit} {c.unit}"
                    + (f" ({c.source_clause})" if c.source_clause else "")
                ),
            )
            findings.append(f)
            if not ok:
                (failed_hard if c.hard else failed_soft).append(f)

        total = len(constraints)
        p_frac = (met_count / total) if total > 0 else 1.0
        g_ok = len(failed_hard) == 0
        return HardConstraintGateResult(
            g_feasible=g_ok,
            G=1 if g_ok else 0,
            p=round(p_frac, 6),
            total_constraints=total,
            met_constraints=met_count,
            failed_hard=failed_hard,
            failed_soft=failed_soft,
            findings=findings,
        )

    def verify(
        self,
        task_spec: dict[str, Any],
        deliverable: dict[str, Any],
        pins: list[Pin],
        workspace_dir: Path | None = None,
        skeptic_fn: SkepticHook | None = None,
    ) -> VerificationResult:
        """Run full deterministic checks, hard-constraint gate (G=1), and blind Skeptic verification."""
        findings: list[VerificationFinding] = []

        # 1. Deliverable schema & required files
        findings.extend(
            self.check_deliverables(
                deliverable=deliverable,
                required_fields=list(task_spec.get("required_fields", ["summary", "quantities", "claims"])),
                workspace_dir=workspace_dir,
                required_files=list(task_spec.get("required_files", [])),
            )
        )

        # 2. Unit & tolerance checks on declared quantities vs expected_outputs
        quantities: dict[str, dict[str, Any]] = dict(deliverable.get("quantities", {}) or {})
        expected_outputs: dict[str, dict[str, Any]] = dict(task_spec.get("expected_outputs", {}) or {})
        variables: dict[str, float] = {}

        for qname, qinfo in quantities.items():
            if isinstance(qinfo, dict) and isinstance(qinfo.get("value"), (int, float)):
                variables[qname] = float(qinfo["value"])

        for out_name, spec in expected_outputs.items():
            if out_name not in quantities:
                findings.append(
                    VerificationFinding(
                        check_id=f"qty:{out_name}",
                        category="unit_dimension",
                        passed=False,
                        severity="error",
                        message=f"Missing expected output quantity '{out_name}'.",
                        repair_directive=f"Compute and report quantity '{out_name}' in '{spec.get('unit', '')}'.",
                    )
                )
                continue
            q = quantities[out_name]
            findings.append(
                self.check_unit_consistency(
                    check_id=f"qty:{out_name}",
                    value=float(q["value"]),
                    actual_unit=str(q.get("unit", "")),
                    expected_unit=str(spec.get("unit", "")),
                    expected_value=spec.get("expected_value"),
                    rel_tol=float(spec.get("rel_tol", 1e-2)),
                )
            )
            # Store SI-converted or expected-unit value for equation checking
            try:
                variables[out_name] = convert_value(
                    float(q["value"]), str(q.get("unit", "")), str(spec.get("unit", ""))
                )
            except UnitDimensionError:
                pass

        # 3. Deterministic equation checks
        for pin in pins:
            if isinstance(pin.value, (int, float)) and pin.key not in variables:
                variables[pin.key] = float(pin.value)
        equations = list(task_spec.get("equations", []))
        if equations:
            findings.extend(self.check_equations(equations, variables))

        # 4. Hard-Constraint Gate evaluation (G=1 first)
        constraints = list(task_spec.get("constraints", []))
        gate_res: HardConstraintGateResult | None = None
        if constraints:
            gate_res = self.evaluate_constraints(constraints, quantities, variables)
            findings.extend(gate_res.findings)

        # 5. Blind Skeptic adversarial verification (receives zero solver scratchpad)
        blind_payload = {
            "task_id": task_spec.get("task_id", ""),
            "discipline": task_spec.get("discipline", ""),
            "pins": {
                p.key: {
                    "value": p.value,
                    "unit": p.unit,
                    "source_clause": p.source_clause,
                }
                for p in pins
            },
            "quantities": quantities,
            "claims": deliverable.get("claims", []),
            "summary": deliverable.get("summary", ""),
        }
        adv = skeptic_fn(blind_payload) if skeptic_fn else self._default_blind_skeptic(blind_payload)

        det_errors = [f for f in findings if not f.passed and f.severity == "error"]
        repair_directives = [f.repair_directive for f in findings if not f.passed and f.repair_directive]
        for d in adv.repair_directives:
            if d and d not in repair_directives:
                repair_directives.append(d)

        if det_errors:
            overall: VerdictType = "FALSIFIED"
        else:
            overall = adv.overall_verdict

        total_checks = max(1, len(findings) + len(adv.claim_verdicts))
        passed_checks = sum(1 for f in findings if f.passed) + sum(
            1 for c in adv.claim_verdicts if c.verdict == "SURVIVED"
        )
        raw_ratio = passed_checks / total_checks
        if overall == "SURVIVED" and not det_errors:
            passed = True
        else:
            passed = False

        # Compute exact s = 0.4 * p + 0.6 * G * O' breakdown
        g_val = 1 if (passed and (gate_res is None or gate_res.G == 1)) else 0
        if gate_res is not None and gate_res.total_constraints > 0:
            p_val = gate_res.p
        else:
            p_val = raw_ratio

        obj_spec = task_spec.get("objective") or {}
        o_naive = float(obj_spec.get("o_naive", 0.0))
        if isinstance(deliverable.get("objective_value"), (int, float)):
            o_val = float(deliverable["objective_value"])
        elif "objective_key" in obj_spec and obj_spec["objective_key"] in variables:
            raw_obj = float(variables[obj_spec["objective_key"]])
            bound = float(obj_spec.get("bound", 1.0))
            direction = str(obj_spec.get("direction", "minimize"))
            if direction == "minimize":
                o_val = (bound / raw_obj) if raw_obj > 0 else 0.0
            else:
                o_val = (raw_obj / bound) if bound > 0 else 0.0
        else:
            o_val = 1.0 if g_val == 1 else 0.0

        score_bd = compute_ple_score(p=p_val, G=g_val, O=o_val, O_naive=o_naive)

        if constraints or obj_spec:
            reward = round(score_bd.s, 4)
        elif overall == "SURVIVED" and not det_errors:
            reward = round(min(1.0, 0.75 + 0.25 * raw_ratio), 4)
        elif overall == "WEAKENED" and not det_errors:
            reward = round(0.45 * raw_ratio, 4)
        else:
            reward = round(0.25 * raw_ratio, 4)

        confidence = adv.confidence if not det_errors else min(adv.confidence, 0.35)
        return VerificationResult(
            passed=passed,
            overall_verdict=overall,
            confidence=round(confidence, 4),
            reward_score=reward,
            findings=findings,
            adversarial=adv,
            repair_directives=repair_directives,
            score_breakdown=score_bd,
        )

    def check_register_completeness(
        self,
        domain_result: dict[str, Any],
        root_dir: Path | None = None,
        *,
        min_rows: int = 8,
        min_precision: float = 0.6,
    ) -> tuple[bool, list[str], list[str]]:
        """Enforce P0-3 constraint register completeness floor (rows, unregistered families, precision)."""
        blocking: list[str] = []
        directives: list[str] = []

        reg = (
            domain_result.get("register")
            if isinstance(domain_result.get("register"), Mapping)
            else domain_result.get("register_metrics")
            if isinstance(domain_result.get("register_metrics"), Mapping)
            else domain_result.get("metrics")
            if isinstance(domain_result.get("metrics"), Mapping)
            else {}
        )

        rows_filed: int | None = None
        for src in (domain_result, reg):
            if "rows_filed" in src and src["rows_filed"] is not None:
                try:
                    rows_filed = int(src["rows_filed"])
                    break
                except (TypeError, ValueError):
                    pass

        unregistered: list[str] = []
        for src in (domain_result, reg):
            raw_unreg = src.get("unregistered") if "unregistered" in src else src.get("unregistered_families")
            if isinstance(raw_unreg, (list, tuple, set)):
                unregistered = [str(x) for x in raw_unreg if str(x).strip()]
                break
            if isinstance(raw_unreg, (int, float)) and not isinstance(raw_unreg, bool) and int(raw_unreg) > 0:
                unregistered = [f"{int(raw_unreg)} unregistered family/families"]
                break

        precision: float | None = None
        for src in (domain_result, reg):
            for pk in ("precision", "register_precision"):
                if pk in src and src[pk] is not None:
                    try:
                        precision = float(src[pk])
                        break
                    except (TypeError, ValueError):
                        pass
            if precision is not None:
                break

        # Inspect constraint_register member in root_dir/submission.zip if rows_filed wasn't explicitly supplied
        if rows_filed is None and root_dir is not None and root_dir.is_dir():
            zips = [
                root_dir / "output" / "submission.zip",
                root_dir / "submission.zip",
                root_dir / "dc_structural__foundation_strategy__blind" / "output" / "submission.zip",
                root_dir / "filesystem" / "dc_structural__foundation_strategy__blind" / "output" / "submission.zip",
                root_dir / "field_eng__constructability_4d__blind" / "output" / "submission.zip",
                root_dir / "filesystem" / "field_eng__constructability_4d__blind" / "output" / "submission.zip",
                root_dir / "dc_structural__eor_revision__blind" / "output" / "submission.zip",
                root_dir / "filesystem" / "dc_structural__eor_revision__blind" / "output" / "submission.zip",
                root_dir / "electrical__lv_cable_sizing__blind" / "output" / "submission.zip",
                root_dir / "filesystem" / "electrical__lv_cable_sizing__blind" / "output" / "submission.zip",
            ]
            zpath = next((z for z in zips if z.is_file()), None)
            if zpath is not None and zipfile.is_zipfile(zpath):
                try:
                    with zipfile.ZipFile(zpath, "r") as zf:
                        for mname in zf.namelist():
                            low = mname.lower()
                            if "constraint_register" in low and low.endswith(".xlsx"):
                                reg_sheets, _ = extract_xlsx_sheets(zf.read(mname), mname)
                                best_rows = 0
                                for rows in reg_sheets.values():
                                    cnt = 0
                                    for row in rows[1:]:
                                        if sum(1 for c in row if c is not None and str(c).strip() != "") >= 2:
                                            cnt += 1
                                    best_rows = max(best_rows, cnt)
                                rows_filed = best_rows
                                break
                            if "constraint_register" in low and low.endswith(".json"):
                                obj = json.loads(zf.read(mname).decode("utf-8", "replace"))
                                if isinstance(obj, list):
                                    rows_filed = len(obj)
                                elif isinstance(obj, dict):
                                    items = obj.get("rows") or obj.get("constraints") or obj.get("items")
                                    if isinstance(items, list):
                                        rows_filed = len(items)
                                break
                except Exception:
                    pass

        for chk in domain_result.get("checks") or []:
            if isinstance(chk, Mapping) and "register" in str(chk.get("name", "")).lower():
                if not chk.get("passed", True):
                    msg = str(chk.get("message") or chk.get("detail") or "constraint register check failed")
                    if msg not in blocking:
                        blocking.append(msg)
                    directives.append(
                        f"Populate constraint register with >= {min_rows} non-trivial clause rows and matching check IDs."
                    )

        if rows_filed is not None and rows_filed < min_rows:
            msg = f"Constraint register incomplete: rows_filed={rows_filed} < min_rows={min_rows}."
            blocking.append(msg)
            directives.append(
                f"Populate constraint register with at least {min_rows} non-trivial clause rows (currently {rows_filed})."
            )
        if unregistered:
            msg = f"Unregistered failing constraint families in constraint register: {unregistered}."
            blocking.append(msg)
            directives.append(
                f"Register every active/failing constraint family in the constraint register: {', '.join(unregistered[:10])}."
            )
        if precision is not None and (math.isnan(precision) or precision < min_precision):
            msg = f"Constraint register precision {precision:.3f} below floor {min_precision:.2f}."
            blocking.append(msg)
            directives.append(
                f"Align constraint register clause/check IDs with verified checks so precision >= {min_precision:.2f}."
            )

        return (len(blocking) == 0), blocking, directives

    def check_checks_judge_deliverable(
        self,
        task_id: str,
        root_dir: Path,
        *,
        deliverable: dict[str, Any] | None = None,
    ) -> tuple[list[VerificationFinding], list[str], list[str]]:
        """P1-2 automatic unit-consistency & multi-package manifest checks for `checks-judge` tasks."""
        findings: list[VerificationFinding] = []
        blocking: list[str] = []
        directives: list[str] = []

        # 1. Run check_unit_consistency on any unit-tagged deliverable quantities / claims
        if isinstance(deliverable, Mapping):
            quantities = deliverable.get("quantities") or {}
            if isinstance(quantities, Mapping):
                for qk, qv in quantities.items():
                    if not isinstance(qv, Mapping):
                        continue
                    val = qv.get("value")
                    unit = str(qv.get("unit") or "").strip()
                    exp_unit = str(qv.get("expected_unit") or qv.get("target_unit") or "").strip()
                    if isinstance(val, (int, float)) and not isinstance(val, bool) and unit and exp_unit:
                        f = self.check_unit_consistency(
                            check_id=f"judge_qty:{qk}",
                            value=float(val),
                            actual_unit=unit,
                            expected_unit=exp_unit,
                            expected_value=qv.get("expected_value"),
                        )
                        findings.append(f)
                        if not f.passed:
                            blocking.append(f.message)
                            if f.repair_directive:
                                directives.append(f.repair_directive)

            for idx, cl in enumerate(deliverable.get("claims") or []):
                if not isinstance(cl, Mapping):
                    continue
                val = cl.get("value")
                unit = str(cl.get("unit") or "").strip()
                exp_unit = str(cl.get("expected_unit") or cl.get("target_unit") or "").strip()
                if isinstance(val, (int, float)) and not isinstance(val, bool) and unit and exp_unit:
                    cid = str(cl.get("id") or f"claim_{idx + 1}")
                    f = self.check_unit_consistency(
                        check_id=f"judge_claim:{cid}",
                        value=float(val),
                        actual_unit=unit,
                        expected_unit=exp_unit,
                        expected_value=cl.get("expected_value"),
                    )
                    findings.append(f)
                    if not f.passed:
                        blocking.append(f.message)
                        if f.repair_directive:
                            directives.append(f.repair_directive)

        # Locate submission.zip under root_dir
        zpath: Path | None = None
        for cand in (root_dir / "output" / "submission.zip", root_dir / "submission.zip"):
            if cand.is_file():
                zpath = cand
                break
        if zpath is None and root_dir.is_dir():
            hits = sorted(root_dir.rglob("submission.zip"))
            if hits:
                zpath = hits[0]
        if zpath is None or not zipfile.is_zipfile(zpath):
            return findings, blocking, directives

        try:
            with zipfile.ZipFile(zpath, "r") as zf:
                names = [n for n in zf.namelist() if not n.endswith("/")]
                if task_id == "eor-review-corrections":
                    member = next((n for n in names if n.endswith("eor_corrections.json")), None)
                    if member:
                        obj = json.loads(zf.read(member).decode("utf-8", "replace"))
                        pkgs = obj.get("packages") if isinstance(obj, dict) else None
                        pkg_ids = [
                            str(p.get("package_id") or "").strip()
                            for p in (pkgs or [])
                            if isinstance(p, dict) and str(p.get("package_id") or "").strip()
                        ]
                        if not isinstance(pkgs, list) or len(set(pkg_ids)) < 2:
                            msg = (
                                f"Multi-package completeness failed: eor_corrections.json has {len(set(pkg_ids))} "
                                f"distinct bid package(s); expected >= 2."
                            )
                            blocking.append(msg)
                            directives.append("Include corrections for both distinct bid packages in eor_corrections.json.")

                elif task_id == "foundation-strategy":
                    member = next((n for n in names if n.endswith("foundation_strategy.json")), None)
                    if member:
                        obj = json.loads(zf.read(member).decode("utf-8", "replace"))
                        pads = obj.get("pads") if isinstance(obj, dict) else None
                        if not isinstance(pads, list) or len(pads) != 6:
                            msg = f"Multi-package manifest incomplete: expected 6 building pads, found {len(pads) if isinstance(pads, list) else 0}."
                            blocking.append(msg)
                            directives.append("Populate all 6 building pads in foundation_strategy.json.")
                        else:
                            for i, pad in enumerate(pads):
                                if not isinstance(pad, dict):
                                    continue
                                pid = str(pad.get("id") or f"pad_{i + 1}")
                                for pkey in ("q_allow_ksf", "q_service_ksf"):
                                    raw_p = pad.get(pkey)
                                    if isinstance(raw_p, (int, float)) and not isinstance(raw_p, bool):
                                        if not math.isfinite(float(raw_p)):
                                            msg = f"Non-finite bearing pressure on {pid}.{pkey}={raw_p}."
                                            blocking.append(msg)
                                            directives.append(f"Provide a finite positive ksf value for {pid}.{pkey}.")
                                            continue
                                        punit = str(pad.get("pressure_unit") or "ksf")
                                        f_u = self.check_unit_consistency(
                                            check_id=f"{pid}:{pkey}",
                                            value=float(raw_p),
                                            actual_unit=punit,
                                            expected_unit="ksf",
                                        )
                                        findings.append(f_u)
                                        if not f_u.passed:
                                            blocking.append(f_u.message)
                                            if f_u.repair_directive:
                                                directives.append(f_u.repair_directive)
                                        elif punit.strip().lower() == "ksf" and float(raw_p) > 200.0:
                                            msg = (
                                                f"Unit/scale trap on {pid}.{pkey}={raw_p} ksf "
                                                f"(likely psf entered without /1000 conversion to ksf)."
                                            )
                                            blocking.append(msg)
                                            directives.append(
                                                f"Convert {pid}.{pkey} from psf to ksf (divide by 1000) so bearing pressure is in ksf."
                                            )
                                fs_val = pad.get("bearing_fs") if "bearing_fs" in pad else pad.get("fs")
                                if isinstance(fs_val, (int, float)) and not isinstance(fs_val, bool):
                                    fs_f = float(fs_val)
                                    if not math.isfinite(fs_f) or fs_f < 3.0:
                                        msg = f"Foundation pad {pid} static bearing FS={fs_val} < 3.0."
                                        blocking.append(msg)
                                        directives.append(f"Resize {pid} footing/piers so static bearing FS >= 3.0.")

                elif task_id == "lv-cable-sizing":
                    import csv as _csv
                    rows: list[dict[str, Any]] = []
                    for nm in names:
                        low = nm.lower()
                        if low.endswith(".json"):
                            obj = json.loads(zf.read(nm).decode("utf-8", "replace"))
                            if isinstance(obj, dict) and isinstance(obj.get("circuits"), list):
                                rows.extend(r for r in obj["circuits"] if isinstance(r, dict))
                            elif isinstance(obj, list):
                                rows.extend(r for r in obj if isinstance(r, dict))
                        elif low.endswith(".csv"):
                            for r in _csv.DictReader(io.StringIO(zf.read(nm).decode("utf-8", "replace"))):
                                rows.append(dict(r))
                    if rows:
                        req = ("current_a", "length_ft", "circular_mils", "voltage_v", "ampacity_a", "phases")
                        for idx, r in enumerate(rows):
                            cid = str(r.get("circuit_id") or r.get("id") or f"circuit_{idx + 1}")
                            missing_f = [k for k in req if r.get(k) in (None, "")]
                            if missing_f:
                                blocking.append(f"Circuit {cid} missing required schedule field(s): {missing_f}.")
                                directives.append(f"Populate {missing_f} for circuit {cid} in LV schedule.")
                                continue
                            v_unit = str(r.get("voltage_unit") or "V")
                            l_unit = str(r.get("length_unit") or "ft")
                            c_unit = str(r.get("current_unit") or "A")
                            for fid, rval, u_act, u_exp in (
                                (f"{cid}:voltage", r.get("voltage_v"), v_unit, "V"),
                                (f"{cid}:length", r.get("length_ft"), l_unit, "ft"),
                                (f"{cid}:current", r.get("current_a"), c_unit, "A"),
                            ):
                                try:
                                    fv = float(rval)
                                except (TypeError, ValueError):
                                    continue
                                fu = self.check_unit_consistency(fid, fv, u_act, u_exp)
                                findings.append(fu)
                                if not fu.passed:
                                    blocking.append(fu.message)
                                    if fu.repair_directive:
                                        directives.append(fu.repair_directive)
                            # Check voltage drop multiplier trap (2 vs sqrt(3)) if vd_pct reported
                            try:
                                phases = int(float(r["phases"]))
                                cur_a = float(r["current_a"])
                                len_ft = float(r["length_ft"])
                                cmil = float(r["circular_mils"])
                                volts = float(r["voltage_v"])
                            except (TypeError, ValueError) as exc:
                                blocking.append(f"Circuit {cid} has non-numeric voltage-drop schedule field(s): {exc}.")
                                directives.append(f"Provide finite numeric schedule fields for circuit {cid}.")
                                continue
                            if (
                                not all(math.isfinite(v) for v in (cur_a, len_ft, cmil, volts))
                                or phases not in (1, 3)
                                or cmil <= 0
                                or volts <= 0
                            ):
                                blocking.append(f"Circuit {cid} has non-finite or invalid voltage-drop inputs.")
                                directives.append(f"Provide finite positive inputs and phases in {{1, 3}} for circuit {cid}.")
                                continue
                            rep_vd = r.get("vd_pct") if r.get("vd_pct") not in (None, "") else r.get("voltage_drop_pct")
                            if rep_vd not in (None, ""):
                                try:
                                    rep_f = float(rep_vd)
                                except (TypeError, ValueError):
                                    blocking.append(f"Voltage-drop claim on {cid} is non-numeric: {rep_vd!r}.")
                                    directives.append(f"Provide a finite numeric vd_pct for {cid}.")
                                else:
                                    if not math.isfinite(rep_f):
                                        blocking.append(f"Voltage-drop claim on {cid} is non-finite: {rep_vd!r}.")
                                        directives.append(f"Provide a finite numeric vd_pct for {cid}.")
                                    else:
                                        mat = str(r.get("conductor") or r.get("material") or "Cu").strip().lower()
                                        k_const = 21.2 if mat in ("al", "aluminum", "aluminium") else 12.9
                                        exp_mult = math.sqrt(3.0) if phases == 3 else 2.0
                                        trap_mult = 2.0 if phases == 3 else math.sqrt(3.0)
                                        exp_pct = (exp_mult * k_const * cur_a * len_ft / cmil) / volts * 100.0
                                        trap_pct = (trap_mult * k_const * cur_a * len_ft / cmil) / volts * 100.0
                                        if exp_pct > 0 and abs(rep_f - trap_pct) / max(trap_pct, 1e-9) < 0.03 and abs(rep_f - exp_pct) / exp_pct > 0.08:
                                            if phases == 3:
                                                msg = (
                                                    f"3-phase voltage drop factor trap on {cid}: reported vd_pct={rep_f:.3f}% "
                                                    f"matches single-phase 2*K*I*L ({trap_pct:.3f}%) instead of 3-phase sqrt(3)*K*I*L ({exp_pct:.3f}%)."
                                                )
                                                directives.append(
                                                    f"Use 3-phase sqrt(3)*K*I*L and L-L voltage base for {cid} %VD instead of single-phase factor 2."
                                                )
                                            else:
                                                msg = (
                                                    f"1-phase voltage drop factor trap on {cid}: reported vd_pct={rep_f:.3f}% "
                                                    f"matches 3-phase sqrt(3)*K*I*L ({trap_pct:.3f}%) instead of 1-phase 2*K*I*L ({exp_pct:.3f}%)."
                                                )
                                                directives.append(
                                                    f"Use 1-phase 2*K*I*L for {cid} %VD instead of 3-phase factor sqrt(3)."
                                                )
                                            blocking.append(msg)
        except Exception as exc:
            blocking.append(f"checks-judge manifest check failed closed: {exc}")
            directives.append("Ensure submission.zip contains valid UTF-8 JSON/CSV deliverables matching the task schema.")

        return findings, blocking, directives

    def verify_domain(
        self,
        root_dir: Path | str,
        final_message: str = "",
        task_id: str | None = None,
        instruction: str = "",
        deliverable_paths: Sequence[str] | None = None,
        deliverable: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run the matched domain verifier, or return a clean unmatched payload."""
        entry = get_domain_verifier(task_id) if task_id else None
        if entry is None:
            matched = match_domain_verifiers(
                instruction=instruction,
                deliverable_paths=deliverable_paths or (),
                task_id=task_id,
                max_matches=1,
            )
            entry = matched[0] if matched else None
        if entry is None:
            return {
                "matched": False,
                "task_id": str(task_id or ""),
                "domain": "",
                "passed": False,
                "score_estimate": 0.0,
                "checks": [],
                "blocking_errors": [],
                "repair_directives": [],
                "governing_standards": [],
            }
        root_path = Path(root_dir)
        raw = entry.module.verify_deliverables(root_path, final_message=final_message)
        payload: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
        res = normalize_domain_result(payload, task_id=entry.task_id, entry=entry)
        repair_directives: list[str] = []
        for d in res.get("repair_directives") or []:
            text = str(d).strip()
            if text and text not in repair_directives:
                repair_directives.append(text)

        # P0-3: Constraint register completeness floor
        reg_ok, reg_errors, reg_dirs = self.check_register_completeness(res, root_dir=root_path)
        if not reg_ok:
            res["passed"] = False
            for err in reg_errors:
                if err not in res["blocking_errors"]:
                    res["blocking_errors"].append(err)
            for d in reg_dirs:
                text = str(d).strip()
                if text and text not in repair_directives:
                    repair_directives.append(text)

        # P1-2: checks-judge automatic unit consistency & multi-package manifest checks
        if entry.grading == "checks-judge" or entry.task_id in (
            "eor-review-corrections",
            "foundation-strategy",
            "lv-cable-sizing",
        ):
            judge_findings, judge_errors, judge_dirs = self.check_checks_judge_deliverable(
                entry.task_id,
                root_path,
                deliverable=deliverable,
            )
            if judge_findings:
                res["unit_consistency_checks"] = [f.to_dict() for f in judge_findings]
            if judge_errors:
                res["passed"] = False
                for err in judge_errors:
                    if err not in res["blocking_errors"]:
                        res["blocking_errors"].append(err)
                for d in judge_dirs:
                    text = str(d).strip()
                    if text and text not in repair_directives:
                        repair_directives.append(text)

        if repair_directives:
            res["repair_directives"] = repair_directives
        return res
