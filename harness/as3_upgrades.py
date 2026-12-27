"""AS-III Domain-General Verification & Control-Loop Upgrades (v214).

Five modular, 100% domain-general upgrades across all 85 PLE tasks:
1. SPEC_LEDGER: Typed bitemporal requirement/amendment ledger with explicit
   `supersedes`/`revokes` provenance links.
2. Phase I Elastic IIS / UNSAT-Core Diagnostics: Minimal conflicting constraint
   set extractor (QuickXplain MUS + Phase I elastic slack) over numeric,
   inequality, and schema constraints.
3. Parametric SSOT Consistency Guard: Single-source-of-truth parameter manifest
   verifying cross-file numeric/unit consistency across XLSX/CSV/JSON/IFC/DXF/TXT.
4. Measure-Then-Claim (blind-first verifier) + ReLoop L2: Independently measures
   persisted artifacts on disk before accepting agent claims, emitting
   structured repair deltas on mismatch.
5. Monotonic CEGIS Rollback: Tracks verified (G, p, O) feasibility checkpoints
   and triggers automatic rollback on G (1 -> 0) or p regression.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

from harness.verifier import UnitDimensionError, convert_value
from harness.xlsx_utils import extract_xlsx_sheets

# ---------------------------------------------------------------------------
# 1. SPEC_LEDGER: Typed Bitemporal Requirement/Amendment Ledger
# ---------------------------------------------------------------------------

SpecStatus = Literal["active", "superseded", "revoked"]


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


@dataclass
class SpecEntry:
    """Single bitemporal requirement or amendment entry in SPEC_LEDGER."""

    req_id: str
    text: str
    source_doc: str
    valid_from: str
    recorded_at: str
    status: SpecStatus = "active"
    supersedes: list[str] = field(default_factory=list)
    revokes: list[str] = field(default_factory=list)
    superseded_by: str | None = None
    revoked_by: str | None = None
    constraints: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpecEntry":
        return cls(
            req_id=str(data["req_id"]),
            text=str(data.get("text", "")),
            source_doc=str(data.get("source_doc", "")),
            valid_from=str(data.get("valid_from", "")),
            recorded_at=str(data.get("recorded_at", "")),
            status=data.get("status", "active"),  # type: ignore[arg-type]
            supersedes=list(data.get("supersedes") or []),
            revokes=list(data.get("revokes") or []),
            superseded_by=data.get("superseded_by"),
            revoked_by=data.get("revoked_by"),
            constraints=dict(data.get("constraints") or {}),
            tags=list(data.get("tags") or []),
        )


class SpecLedger:
    """Typed bitemporal requirement/amendment ledger with provenance links."""

    def __init__(self) -> None:
        self.entries: dict[str, SpecEntry] = {}
        self.dangling_links: list[dict[str, str]] = []

    def add_requirement(
        self,
        req_id: str,
        text: str,
        source_doc: str,
        *,
        valid_from: str | None = None,
        recorded_at: str | None = None,
        constraints: dict[str, Any] | None = None,
        tags: Iterable[str] = (),
    ) -> SpecEntry:
        """Add an initial requirement to the ledger."""
        if req_id in self.entries:
            raise ValueError(f"Duplicate req_id in SPEC_LEDGER: {req_id!r}")
        now = _utc_now_iso()
        entry = SpecEntry(
            req_id=req_id,
            text=text,
            source_doc=source_doc,
            valid_from=valid_from or now,
            recorded_at=recorded_at or now,
            status="active",
            constraints=dict(constraints or {}),
            tags=list(tags),
        )
        self.entries[req_id] = entry
        return entry

    def apply_amendment(
        self,
        req_id: str,
        text: str,
        source_doc: str,
        *,
        supersedes: Iterable[str] = (),
        revokes: Iterable[str] = (),
        valid_from: str | None = None,
        recorded_at: str | None = None,
        constraints: dict[str, Any] | None = None,
        tags: Iterable[str] = (),
        strict: bool = False,
    ) -> SpecEntry:
        """Record an amendment (e.g. addendum/EML) that supersedes or revokes prior entries."""
        if req_id in self.entries:
            raise ValueError(f"Duplicate req_id in SPEC_LEDGER: {req_id!r}")
        sup_list = [str(s) for s in supersedes]
        rev_list = [str(r) for r in revokes]
        if req_id in sup_list or req_id in rev_list:
            raise ValueError(f"Self-referential provenance link on {req_id!r}")

        now = _utc_now_iso()
        entry = SpecEntry(
            req_id=req_id,
            text=text,
            source_doc=source_doc,
            valid_from=valid_from or now,
            recorded_at=recorded_at or now,
            status="active",
            supersedes=sup_list,
            revokes=rev_list,
            constraints=dict(constraints or {}),
            tags=list(tags),
        )

        for target_id in sup_list:
            target = self.entries.get(target_id)
            if target is None:
                if strict:
                    raise KeyError(f"Cannot supersede unknown req_id: {target_id!r}")
                self.dangling_links.append(
                    {"source": req_id, "target": target_id, "relation": "supersedes"}
                )
                continue
            target.status = "superseded"
            target.superseded_by = req_id

        for target_id in rev_list:
            target = self.entries.get(target_id)
            if target is None:
                if strict:
                    raise KeyError(f"Cannot revoke unknown req_id: {target_id!r}")
                self.dangling_links.append(
                    {"source": req_id, "target": target_id, "relation": "revokes"}
                )
                continue
            target.status = "revoked"
            target.revoked_by = req_id

        self.entries[req_id] = entry
        return entry

    def active_requirements(self) -> list[SpecEntry]:
        """Return only currently active (non-superseded, non-revoked) requirements."""
        return [e for e in self.entries.values() if e.status == "active"]

    def inactive_requirements(self) -> list[SpecEntry]:
        """Return superseded or revoked requirements."""
        return [e for e in self.entries.values() if e.status != "active"]

    def resolve_provenance(self, req_id: str) -> list[str]:
        """Follow supersession/revocation chain starting from req_id."""
        chain: list[str] = []
        seen: set[str] = set()
        cur: str | None = req_id
        while cur and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            entry = self.entries.get(cur)
            if entry is None:
                break
            cur = entry.superseded_by or entry.revoked_by
        return chain

    def audit_claimed_requirements(
        self, claimed_req_ids: Iterable[str]
    ) -> dict[str, Any]:
        """Verify agent claims against active ledger entries, flagging stale overrides."""
        claimed = [str(r) for r in claimed_req_ids]
        claimed_set = set(claimed)
        stale_claims: list[dict[str, Any]] = []
        for cid in claimed:
            entry = self.entries.get(cid)
            if entry is not None and entry.status != "active":
                stale_claims.append(
                    {
                        "req_id": cid,
                        "status": entry.status,
                        "superseded_by": entry.superseded_by,
                        "revoked_by": entry.revoked_by,
                        "provenance_chain": self.resolve_provenance(cid),
                    }
                )
        active_ids = {e.req_id for e in self.active_requirements()}
        missing_active = sorted(active_ids - claimed_set)
        ok = (len(stale_claims) == 0) and (len(missing_active) == 0)
        return {
            "ok": ok,
            "stale_claims": stale_claims,
            "missing_active_reqs": missing_active,
            "active_count": len(active_ids),
            "inactive_count": len(self.entries) - len(active_ids),
            "dangling_links": list(self.dangling_links),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "spec_ledger/v1",
            "entries": {k: v.to_dict() for k, v in self.entries.items()},
            "dangling_links": list(self.dangling_links),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SpecLedger":
        ledger = cls()
        raw_entries = data.get("entries") or {}
        if isinstance(raw_entries, list):
            for item in raw_entries:
                entry = SpecEntry.from_dict(item)
                ledger.entries[entry.req_id] = entry
        elif isinstance(raw_entries, dict):
            for k, item in raw_entries.items():
                entry = SpecEntry.from_dict(item)
                ledger.entries[str(k)] = entry
        ledger.dangling_links = list(data.get("dangling_links") or [])
        return ledger

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "SpecLedger":
        p = Path(path)
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# 2. Phase I Elastic IIS / UNSAT-Core Diagnostics
# ---------------------------------------------------------------------------

ConstraintOp = Literal["<=", ">=", "<", ">", "==", "!=", "in", "not_in", "required"]


@dataclass(frozen=True)
class ConstraintSpec:
    """Domain-general constraint specification for IIS / UNSAT-core analysis."""

    constraint_id: str
    var: str
    op: ConstraintOp
    value: Any = None
    unit: str = ""
    hard: bool = True
    source: str = ""
    tol: float = 1e-9
    weight: float = 1.0


@dataclass(frozen=True)
class ElasticViolation:
    """Single constraint violation with Phase I elastic slack."""

    constraint_id: str
    var: str
    op: str
    expected: Any
    actual: Any
    elastic_slack: float
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class IISReport:
    """Minimal conflicting constraint set (IIS / UNSAT-core) diagnostic report."""

    feasible: bool
    iis_constraints: list[str]
    total_elastic_slack: float
    violations: list[ElasticViolation]
    conflict_groups: list[dict[str, Any]]
    repair_directives: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "iis_constraints": list(self.iis_constraints),
            "total_elastic_slack": self.total_elastic_slack,
            "violations": [v.to_dict() for v in self.violations],
            "conflict_groups": list(self.conflict_groups),
            "repair_directives": list(self.repair_directives),
        }


def _coerce_constraint(item: ConstraintSpec | dict[str, Any] | Any) -> ConstraintSpec:
    if isinstance(item, ConstraintSpec):
        return item
    if isinstance(item, dict):
        return ConstraintSpec(
            constraint_id=str(item.get("constraint_id") or item.get("id") or item.get("name") or "c"),
            var=str(item.get("var") or item.get("metric_key") or item.get("field") or ""),
            op=item.get("op", "<="),  # type: ignore[arg-type]
            value=item.get("value", item.get("limit")),
            unit=str(item.get("unit") or ""),
            hard=bool(item.get("hard", True)),
            source=str(item.get("source") or item.get("source_clause") or ""),
            tol=float(item.get("tol", 1e-9)),
            weight=float(item.get("weight", 1.0)),
        )
    # Support HardConstraint duck-typing
    return ConstraintSpec(
        constraint_id=str(getattr(item, "constraint_id", "c")),
        var=str(getattr(item, "metric_key", getattr(item, "var", ""))),
        op=getattr(item, "op", "<="),
        value=getattr(item, "limit", getattr(item, "value", None)),
        unit=str(getattr(item, "unit", "")),
        hard=bool(getattr(item, "hard", True)),
        source=str(getattr(item, "source_clause", getattr(item, "source", ""))),
        tol=float(getattr(item, "tol", 1e-9)),
    )


def _is_subset_satisfiable(constraints: list[ConstraintSpec]) -> bool:
    """Check whether a constraint subset has a non-empty feasible region."""
    # Track per-variable numeric bounds and discrete/schema constraints
    bounds: dict[str, list[Any]] = {}  # var -> [lo, lo_strict, hi, hi_strict, base_unit]
    eq_vals: dict[str, Any] = {}
    neq_vals: dict[str, list[Any]] = {}
    allowed_sets: dict[str, set[Any]] = {}
    forbidden_sets: dict[str, set[Any]] = {}
    required_vars: set[str] = set()

    for c in constraints:
        v = c.var
        if c.op == "required":
            required_vars.add(v)
            continue

        if c.op in ("<=", ">=", "<", ">"):
            try:
                val = float(c.value)
            except (TypeError, ValueError):
                return False
            if math.isnan(val) or math.isinf(val):
                return False
            if v not in bounds:
                bounds[v] = [-math.inf, False, math.inf, False, c.unit]
            b = bounds[v]
            base_unit = b[4]
            if c.unit and base_unit and c.unit != base_unit:
                try:
                    val = convert_value(val, c.unit, base_unit)
                except UnitDimensionError:
                    return False
            elif c.unit and not base_unit:
                b[4] = c.unit

            if c.op == ">=":
                if val > b[0]:
                    b[0], b[1] = val, False
            elif c.op == ">":
                if val > b[0] or (val == b[0] and not b[1]):
                    b[0], b[1] = val, True
            elif c.op == "<=":
                if val < b[2]:
                    b[2], b[3] = val, False
            elif c.op == "<":
                if val < b[2] or (val == b[2] and not b[3]):
                    b[2], b[3] = val, True

            lo, lo_s, hi, hi_s, _ = b
            if lo > hi + c.tol:
                return False
            if abs(lo - hi) <= c.tol and (lo_s or hi_s):
                return False

        elif c.op == "==":
            val = c.value
            if v in eq_vals:
                prev = eq_vals[v]
                if isinstance(val, (int, float)) and isinstance(prev, (int, float)):
                    if abs(float(val) - float(prev)) > c.tol:
                        return False
                elif val != prev:
                    return False
            else:
                eq_vals[v] = val

        elif c.op == "!=":
            neq_vals.setdefault(v, []).append(c.value)

        elif c.op == "in":
            s = set(c.value) if isinstance(c.value, (list, tuple, set)) else {c.value}
            if v in allowed_sets:
                allowed_sets[v] &= s
            else:
                allowed_sets[v] = s
            if not allowed_sets[v]:
                return False

        elif c.op == "not_in":
            s = set(c.value) if isinstance(c.value, (list, tuple, set)) else {c.value}
            forbidden_sets.setdefault(v, set()).update(s)

    # Cross-check equality vs bounds, neq, allowed, forbidden
    all_vars = set(bounds) | set(eq_vals) | set(neq_vals) | set(allowed_sets) | set(forbidden_sets)
    for v in all_vars:
        if v in eq_vals:
            ev = eq_vals[v]
            if v in neq_vals and ev in neq_vals[v]:
                return False
            if v in forbidden_sets and ev in forbidden_sets[v]:
                return False
            if v in allowed_sets and ev not in allowed_sets[v]:
                return False
            if v in bounds and isinstance(ev, (int, float)):
                lo, lo_s, hi, hi_s, _ = bounds[v]
                fev = float(ev)
                if fev < lo - 1e-9 or (lo_s and fev <= lo + 1e-9):
                    return False
                if fev > hi + 1e-9 or (hi_s and fev >= hi - 1e-9):
                    return False
        if v in allowed_sets and v in forbidden_sets:
            if not (allowed_sets[v] - forbidden_sets[v]):
                return False
        if v in allowed_sets and v in neq_vals:
            if not (allowed_sets[v] - set(neq_vals[v])):
                return False
    return True


def _quickxplain(
    constraints: list[ConstraintSpec],
    is_sat: Callable[[list[ConstraintSpec]], bool],
) -> list[ConstraintSpec]:
    """Deletion-based minimal unsatisfiable subset (IIS) extractor."""
    if is_sat(constraints):
        return []
    core = list(constraints)
    idx = 0
    while idx < len(core):
        candidate = core[:idx] + core[idx + 1 :]
        if candidate and not is_sat(candidate):
            core = candidate
        else:
            idx += 1
    return core


def extract_iis_unsat_core(
    constraints: Iterable[ConstraintSpec | dict[str, Any] | Any],
    variables: dict[str, Any] | None = None,
) -> IISReport:
    """Extract minimal conflicting constraint core (IIS) and Phase I elastic slacks."""
    specs = [_coerce_constraint(c) for c in constraints]
    violations: list[ElasticViolation] = []
    total_slack = 0.0

    # 1. Structural mutual-infeasibility check (QuickXplain MUS)
    mus = _quickxplain(specs, _is_subset_satisfiable)
    iis_ids = [c.constraint_id for c in mus]
    conflict_groups: list[dict[str, Any]] = []
    repair_directives: list[str] = []

    if mus:
        by_var: dict[str, list[ConstraintSpec]] = {}
        for c in mus:
            by_var.setdefault(c.var, []).append(c)
        for var_name, group in by_var.items():
            desc = "; ".join(f"{c.constraint_id}: {c.var} {c.op} {c.value}" for c in group)
            conflict_groups.append(
                {
                    "var": var_name,
                    "constraints": [c.constraint_id for c in group],
                    "summary": desc,
                }
            )
            repair_directives.append(
                f"[IIS-CONFLICT] Variable '{var_name}' has mutually infeasible constraints ({desc}). "
                "Reconcile or amend superseding requirement."
            )

    # 2. Assignment-level Phase I elastic slack evaluation
    if variables is not None:
        for c in specs:
            present = c.var in variables and variables[c.var] is not None
            if not present:
                slack = 1.0 * c.weight
                total_slack += slack
                violations.append(
                    ElasticViolation(
                        constraint_id=c.constraint_id,
                        var=c.var,
                        op=c.op,
                        expected=c.value,
                        actual=None,
                        elastic_slack=slack,
                        explanation=f"Missing required variable '{c.var}' for {c.constraint_id}.",
                    )
                )
                repair_directives.append(f"Provide '{c.var}' satisfying {c.op} {c.value}.")
                continue

            actual = variables[c.var]
            if c.op == "required":
                if str(actual).strip() == "":
                    slack = 1.0 * c.weight
                    total_slack += slack
                    violations.append(
                        ElasticViolation(
                            constraint_id=c.constraint_id,
                            var=c.var,
                            op=c.op,
                            expected="non-empty",
                            actual=actual,
                            elastic_slack=slack,
                            explanation=f"'{c.var}' is empty.",
                        )
                    )
                    repair_directives.append(f"Populate non-empty value for '{c.var}'.")
                continue

            if c.op in ("<=", ">=", "<", ">"):
                try:
                    f_act = float(actual)
                    f_lim = float(c.value)
                except (TypeError, ValueError):
                    slack = 1.0 * c.weight
                    total_slack += slack
                    violations.append(
                        ElasticViolation(
                            constraint_id=c.constraint_id,
                            var=c.var,
                            op=c.op,
                            expected=c.value,
                            actual=actual,
                            elastic_slack=slack,
                            explanation=f"Non-numeric '{c.var}'={actual!r} for {c.op} {c.value}.",
                        )
                    )
                    repair_directives.append(f"Set numeric '{c.var}' {c.op} {c.value}.")
                    continue

                slack = 0.0
                if c.op == "<=" and f_act > f_lim + c.tol:
                    slack = f_act - f_lim
                elif c.op == "<" and f_act >= f_lim - c.tol:
                    slack = (f_act - f_lim) + max(c.tol, 1e-6)
                elif c.op == ">=" and f_act < f_lim - c.tol:
                    slack = f_lim - f_act
                elif c.op == ">" and f_act <= f_lim + c.tol:
                    slack = (f_lim - f_act) + max(c.tol, 1e-6)

                if slack > 0.0:
                    w_slack = slack * c.weight
                    total_slack += w_slack
                    violations.append(
                        ElasticViolation(
                            constraint_id=c.constraint_id,
                            var=c.var,
                            op=c.op,
                            expected=c.value,
                            actual=f_act,
                            elastic_slack=w_slack,
                            explanation=(
                                f"{c.constraint_id}: {c.var}={f_act} violates {c.op} {f_lim} "
                                f"(elastic_slack={w_slack:.4g})."
                            ),
                        )
                    )
                    repair_directives.append(
                        f"Adjust '{c.var}' from {f_act} to satisfy {c.op} {f_lim} (delta={slack:.4g})."
                    )
            elif c.op == "==":
                mismatch = False
                if isinstance(c.value, (int, float)) and isinstance(actual, (int, float)):
                    mismatch = abs(float(actual) - float(c.value)) > c.tol
                    slack = abs(float(actual) - float(c.value)) if mismatch else 0.0
                else:
                    mismatch = actual != c.value
                    slack = 1.0 if mismatch else 0.0
                if mismatch:
                    total_slack += slack * c.weight
                    violations.append(
                        ElasticViolation(
                            constraint_id=c.constraint_id,
                            var=c.var,
                            op=c.op,
                            expected=c.value,
                            actual=actual,
                            elastic_slack=slack * c.weight,
                            explanation=f"{c.constraint_id}: {c.var}={actual!r} != {c.value!r}.",
                        )
                    )
                    repair_directives.append(f"Set '{c.var}' == {c.value!r}.")
            elif c.op == "!=" and actual == c.value:
                total_slack += 1.0 * c.weight
                violations.append(
                    ElasticViolation(
                        constraint_id=c.constraint_id,
                        var=c.var,
                        op=c.op,
                        expected=f"!= {c.value!r}",
                        actual=actual,
                        elastic_slack=1.0 * c.weight,
                        explanation=f"{c.constraint_id}: {c.var} must not equal {c.value!r}.",
                    )
                )
                repair_directives.append(f"Change '{c.var}' away from {c.value!r}.")
            elif c.op == "in":
                allowed = set(c.value) if isinstance(c.value, (list, tuple, set)) else {c.value}
                if actual not in allowed:
                    total_slack += 1.0 * c.weight
                    violations.append(
                        ElasticViolation(
                            constraint_id=c.constraint_id,
                            var=c.var,
                            op=c.op,
                            expected=sorted(map(str, allowed)),
                            actual=actual,
                            elastic_slack=1.0 * c.weight,
                            explanation=f"{c.constraint_id}: {c.var}={actual!r} not in {sorted(map(str, allowed))}.",
                        )
                    )
                    repair_directives.append(f"Set '{c.var}' to one of {sorted(map(str, allowed))}.")
            elif c.op == "not_in":
                forbidden = set(c.value) if isinstance(c.value, (list, tuple, set)) else {c.value}
                if actual in forbidden:
                    total_slack += 1.0 * c.weight
                    violations.append(
                        ElasticViolation(
                            constraint_id=c.constraint_id,
                            var=c.var,
                            op=c.op,
                            expected=f"not in {sorted(map(str, forbidden))}",
                            actual=actual,
                            elastic_slack=1.0 * c.weight,
                            explanation=f"{c.constraint_id}: {c.var}={actual!r} is forbidden.",
                        )
                    )
                    repair_directives.append(f"Avoid forbidden value {actual!r} for '{c.var}'.")

    # If no structural IIS but assignment failed, report minimal failing constraint IDs
    if not iis_ids and violations:
        iis_ids = [v.constraint_id for v in sorted(violations, key=lambda x: -x.elastic_slack)]

    feasible = (len(mus) == 0) and (len(violations) == 0)
    return IISReport(
        feasible=feasible,
        iis_constraints=iis_ids,
        total_elastic_slack=round(total_slack, 9),
        violations=violations,
        conflict_groups=conflict_groups,
        repair_directives=repair_directives,
    )


# ---------------------------------------------------------------------------
# 3. Parametric SSOT Consistency Guard & Artifact Extraction
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SSOTParam:
    """Canonical single-source-of-truth parameter entry."""

    name: str
    value: float
    unit: str = ""
    tol_rel: float = 1e-3
    tol_abs: float = 1e-6
    aliases: tuple[str, ...] = ()
    source: str = ""


@dataclass(frozen=True)
class SSOTMismatch:
    """Cross-file numeric or unit discrepancy against the SSOT manifest."""

    param: str
    file_path: str
    expected_value: float
    expected_unit: str
    observed_value: Any
    observed_unit: str
    rel_error: float | None
    abs_error: float | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SSOTReport:
    """Result of cross-file Parametric SSOT consistency verification."""

    ok: bool
    checked_files: list[str]
    matched_params: dict[str, list[dict[str, Any]]]
    mismatches: list[SSOTMismatch]
    missing_params: list[str]
    repair_directives: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checked_files": list(self.checked_files),
            "matched_params": dict(self.matched_params),
            "mismatches": [m.to_dict() for m in self.mismatches],
            "missing_params": list(self.missing_params),
            "repair_directives": list(self.repair_directives),
        }


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")


def _extract_metrics_from_json_obj(
    obj: Any, out: dict[str, tuple[Any, str]]
) -> None:
    if isinstance(obj, dict):
        # Support {"value": 10.0, "unit": "m"} pattern at parent level
        for k, v in obj.items():
            nk = _norm_key(str(k))
            if isinstance(v, dict) and "value" in v:
                out[nk] = (v["value"], str(v.get("unit") or ""))
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                unit = str(obj.get(f"{k}_unit") or obj.get("unit") or "")
                out[nk] = (float(v), unit)
            elif isinstance(v, str):
                m = re.match(r"^\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*([A-Za-z/%^0-9_-]*)\s*$", v)
                if m:
                    out[nk] = (float(m.group(1)), m.group(2).strip())
                else:
                    out[nk] = (v, "")
            elif isinstance(v, (dict, list)):
                _extract_metrics_from_json_obj(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _extract_metrics_from_json_obj(item, out)


def _extract_metrics_from_table_rows(
    rows: list[list[Any]], out: dict[str, tuple[Any, str]]
) -> None:
    if not rows:
        return
    # Check key-value style rows (2-3 cols: key, value[, unit])
    for row in rows:
        if len(row) >= 2 and row[0] is not None and row[1] is not None:
            k_str = str(row[0]).strip()
            if k_str and not re.match(r"^[-+]?\d+(?:\.\d+)?$", k_str):
                val = row[1]
                unit = str(row[2]).strip() if len(row) >= 3 and row[2] is not None else ""
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    out[_norm_key(k_str)] = (float(val), unit)
                elif isinstance(val, str):
                    m = re.match(r"^\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*([A-Za-z/%^0-9_-]*)\s*$", val)
                    if m:
                        out[_norm_key(k_str)] = (float(m.group(1)), m.group(2).strip() or unit)
    # Also check header + single/last data row style
    if len(rows) >= 2 and all(isinstance(h, str) and h.strip() for h in rows[0] if h is not None):
        headers = [str(h or "") for h in rows[0]]
        for r in rows[1:]:
            for idx, h in enumerate(headers):
                if idx < len(r) and h.strip() and r[idx] is not None:
                    val = r[idx]
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        out[_norm_key(h)] = (float(val), "")


_TEXT_KV_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9_ .-]{1,48}?)\s*(?:=|:)\s*"
    r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*([A-Za-z/%^0-9_-]{0,12})"
)


def extract_artifact_metrics(path: str | Path) -> dict[str, tuple[Any, str]]:
    """Independently extract (value, unit) metrics from a persisted artifact on disk."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return {}
    suffix = p.suffix.lower()
    out: dict[str, tuple[Any, str]] = {}

    if suffix == ".json":
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            _extract_metrics_from_json_obj(data, out)
        except (OSError, json.JSONDecodeError):
            return {}
        return out

    if suffix in (".csv", ".tsv"):
        delim = "\t" if suffix == ".tsv" else ","
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
            rows = list(csv.reader(io.StringIO(text), delimiter=delim))
            parsed_rows: list[list[Any]] = []
            for r in rows:
                pr: list[Any] = []
                for cell in r:
                    try:
                        pr.append(float(cell))
                    except ValueError:
                        pr.append(cell)
                parsed_rows.append(pr)
            _extract_metrics_from_table_rows(parsed_rows, out)
        except OSError:
            return {}
        return out

    if suffix in (".xlsx", ".xlsm"):
        try:
            sheets, _issues = extract_xlsx_sheets(p.read_bytes(), label=p.name)
            for _sheet_name, rows in sheets.items():
                _extract_metrics_from_table_rows(rows, out)
        except Exception:
            return {}
        return out

    # Text-based engineering formats (.ifc, .dxf, .md, .txt, .yaml, .yml)
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    for m in _TEXT_KV_RE.finditer(text):
        key = _norm_key(m.group(1))
        if key:
            out[key] = (float(m.group(2)), m.group(3).strip())
    return out


def _coerce_ssot_manifest(
    manifest: dict[str, SSOTParam | dict[str, Any]] | Iterable[SSOTParam | dict[str, Any]],
) -> list[SSOTParam]:
    params: list[SSOTParam] = []
    if isinstance(manifest, dict):
        for k, v in manifest.items():
            if isinstance(v, SSOTParam):
                params.append(v)
            elif isinstance(v, dict):
                params.append(
                    SSOTParam(
                        name=str(v.get("name") or k),
                        value=float(v["value"]),
                        unit=str(v.get("unit") or ""),
                        tol_rel=float(v.get("tol_rel", 1e-3)),
                        tol_abs=float(v.get("tol_abs", 1e-6)),
                        aliases=tuple(str(a) for a in (v.get("aliases") or ())),
                        source=str(v.get("source") or ""),
                    )
                )
            else:
                params.append(SSOTParam(name=str(k), value=float(v)))
    else:
        for item in manifest:
            if isinstance(item, SSOTParam):
                params.append(item)
            elif isinstance(item, dict):
                params.append(
                    SSOTParam(
                        name=str(item["name"]),
                        value=float(item["value"]),
                        unit=str(item.get("unit") or ""),
                        tol_rel=float(item.get("tol_rel", 1e-3)),
                        tol_abs=float(item.get("tol_abs", 1e-6)),
                        aliases=tuple(str(a) for a in (item.get("aliases") or ())),
                        source=str(item.get("source") or ""),
                    )
                )
    return params


def check_parametric_ssot(
    manifest: dict[str, SSOTParam | dict[str, Any]] | Iterable[SSOTParam | dict[str, Any]],
    artifact_paths: Iterable[str | Path],
    *,
    require_all_present: bool = False,
) -> SSOTReport:
    """Verify cross-file numeric/unit consistency against a single SSOT manifest."""
    params = _coerce_ssot_manifest(manifest)
    checked_files: list[str] = []
    file_metrics: dict[str, dict[str, tuple[Any, str]]] = {}

    for ap in artifact_paths:
        p = Path(ap)
        if p.exists() and p.is_file():
            checked_files.append(str(p))
            file_metrics[str(p)] = extract_artifact_metrics(p)

    matched_params: dict[str, list[dict[str, Any]]] = {}
    mismatches: list[SSOTMismatch] = []
    missing_params: list[str] = []
    repair_directives: list[str] = []

    for param in params:
        candidate_keys = [_norm_key(param.name)] + [_norm_key(a) for a in param.aliases]
        found_anywhere = False
        for fpath, metrics in file_metrics.items():
            hit_val: Any = None
            hit_unit = ""
            for ck in candidate_keys:
                if ck in metrics:
                    hit_val, hit_unit = metrics[ck]
                    found_anywhere = True
                    break
            if hit_val is None:
                continue

            try:
                obs_num = float(hit_val)
            except (TypeError, ValueError):
                mismatches.append(
                    SSOTMismatch(
                        param=param.name,
                        file_path=fpath,
                        expected_value=param.value,
                        expected_unit=param.unit,
                        observed_value=hit_val,
                        observed_unit=hit_unit,
                        rel_error=None,
                        abs_error=None,
                        reason="non_numeric_value",
                    )
                )
                repair_directives.append(
                    f"[SSOT] {fpath}: '{param.name}' is non-numeric ({hit_val!r}); expected {param.value} {param.unit}."
                )
                continue

            obs_converted = obs_num
            if param.unit and hit_unit and param.unit != hit_unit:
                try:
                    obs_converted = convert_value(obs_num, hit_unit, param.unit)
                except UnitDimensionError as exc:
                    mismatches.append(
                        SSOTMismatch(
                            param=param.name,
                            file_path=fpath,
                            expected_value=param.value,
                            expected_unit=param.unit,
                            observed_value=obs_num,
                            observed_unit=hit_unit,
                            rel_error=None,
                            abs_error=None,
                            reason=f"unit_mismatch: {exc}",
                        )
                    )
                    repair_directives.append(
                        f"[SSOT] {fpath}: '{param.name}' unit '{hit_unit}' incompatible with SSOT unit '{param.unit}'."
                    )
                    continue

            abs_err = abs(obs_converted - param.value)
            rel_err = abs_err / max(abs(param.value), 1e-12)
            tol = max(param.tol_abs, param.tol_rel * abs(param.value))
            if abs_err > tol:
                mismatches.append(
                    SSOTMismatch(
                        param=param.name,
                        file_path=fpath,
                        expected_value=param.value,
                        expected_unit=param.unit,
                        observed_value=obs_num,
                        observed_unit=hit_unit,
                        rel_error=round(rel_err, 6),
                        abs_error=round(abs_err, 6),
                        reason="value_drift",
                    )
                )
                repair_directives.append(
                    f"[SSOT] {fpath}: '{param.name}'={obs_num} {hit_unit} drifts from SSOT {param.value} {param.unit}."
                )
            else:
                matched_params.setdefault(param.name, []).append(
                    {"file": fpath, "value": obs_num, "unit": hit_unit}
                )

        if not found_anywhere and require_all_present:
            missing_params.append(param.name)
            repair_directives.append(
                f"[SSOT] Missing parameter '{param.name}' ({param.value} {param.unit}) across artifacts."
            )

    ok = (len(mismatches) == 0) and (len(missing_params) == 0)
    return SSOTReport(
        ok=ok,
        checked_files=checked_files,
        matched_params=matched_params,
        mismatches=mismatches,
        missing_params=missing_params,
        repair_directives=repair_directives,
    )


# ---------------------------------------------------------------------------
# 4. Measure-Then-Claim (blind-first verifier) + ReLoop L2
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ReLoopDelta:
    """Structured repair delta emitted when disk measurement disagrees with claim."""

    metric: str
    claimed_value: Any
    measured_value: Any
    source_file: str
    delta: float | None
    severity: Literal["critical", "warning"]
    repair_action: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MeasureThenClaimReport:
    """Blind-first verification verdict comparing disk measurements vs agent claims."""

    passed: bool
    blind_measured: dict[str, Any]
    claimed: dict[str, Any]
    mismatches: list[ReLoopDelta]
    unverified_claims: list[str]
    repair_directives: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "blind_measured": dict(self.blind_measured),
            "claimed": dict(self.claimed),
            "mismatches": [m.to_dict() for m in self.mismatches],
            "unverified_claims": list(self.unverified_claims),
            "repair_directives": list(self.repair_directives),
        }


class BlindFirstVerifier:
    """Independently measures persisted artifacts on disk before accepting claims."""

    def measure_artifacts(
        self,
        artifact_paths: Iterable[str | Path],
        target_metrics: Iterable[str] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Read persisted files on disk blindly and extract measured metrics."""
        targets = {_norm_key(m) for m in target_metrics} if target_metrics is not None else None
        measured: dict[str, dict[str, Any]] = {}
        for ap in artifact_paths:
            p = Path(ap)
            if not p.exists() or not p.is_file():
                continue
            raw = extract_artifact_metrics(p)
            for k, (val, unit) in raw.items():
                if targets is not None and k not in targets:
                    continue
                if k not in measured:
                    measured[k] = {"value": val, "unit": unit, "source_file": str(p)}
        return measured

    def verify_claims(
        self,
        claimed_metrics: dict[str, Any],
        artifact_paths: Iterable[str | Path],
        *,
        tol_rel: float = 1e-3,
        tol_abs: float = 1e-6,
        require_disk_evidence: bool = True,
    ) -> MeasureThenClaimReport:
        """Measure artifacts first, then compare against agent's claimed metrics."""
        blind = self.measure_artifacts(artifact_paths)
        mismatches: list[ReLoopDelta] = []
        unverified: list[str] = []
        repair_directives: list[str] = []

        for raw_key, claimed_val in claimed_metrics.items():
            if isinstance(claimed_val, dict) and "value" in claimed_val:
                claimed_val = claimed_val["value"]
            nk = _norm_key(raw_key)
            if nk not in blind:
                unverified.append(raw_key)
                if require_disk_evidence:
                    delta = ReLoopDelta(
                        metric=raw_key,
                        claimed_value=claimed_val,
                        measured_value=None,
                        source_file="",
                        delta=None,
                        severity="critical",
                        repair_action=f"Persist '{raw_key}'={claimed_val!r} to an artifact on disk before claiming.",
                    )
                    mismatches.append(delta)
                    repair_directives.append(delta.repair_action)
                continue

            entry = blind[nk]
            meas_val = entry["value"]
            src_file = entry["source_file"]

            if isinstance(claimed_val, (int, float)) and not isinstance(claimed_val, bool):
                try:
                    f_claim = float(claimed_val)
                    f_meas = float(meas_val)
                except (TypeError, ValueError):
                    delta = ReLoopDelta(
                        metric=raw_key,
                        claimed_value=claimed_val,
                        measured_value=meas_val,
                        source_file=src_file,
                        delta=None,
                        severity="critical",
                        repair_action=f"Reconcile non-numeric disk value {meas_val!r} in {src_file} with claim {claimed_val!r}.",
                    )
                    mismatches.append(delta)
                    repair_directives.append(delta.repair_action)
                    continue

                diff = f_meas - f_claim
                tol = max(tol_abs, tol_rel * max(abs(f_meas), abs(f_claim), 1.0))
                if abs(diff) > tol:
                    delta = ReLoopDelta(
                        metric=raw_key,
                        claimed_value=f_claim,
                        measured_value=f_meas,
                        source_file=src_file,
                        delta=round(diff, 6),
                        severity="critical",
                        repair_action=(
                            f"ReLoop L2: '{raw_key}' claimed {f_claim} != disk-measured {f_meas} "
                            f"in {src_file} (delta={diff:+.4g}). Update claim or regenerate artifact."
                        ),
                    )
                    mismatches.append(delta)
                    repair_directives.append(delta.repair_action)
            else:
                if str(claimed_val).strip() != str(meas_val).strip():
                    delta = ReLoopDelta(
                        metric=raw_key,
                        claimed_value=claimed_val,
                        measured_value=meas_val,
                        source_file=src_file,
                        delta=None,
                        severity="critical",
                        repair_action=(
                            f"ReLoop L2: '{raw_key}' claimed {claimed_val!r} != disk-measured {meas_val!r} in {src_file}."
                        ),
                    )
                    mismatches.append(delta)
                    repair_directives.append(delta.repair_action)

        passed = len(mismatches) == 0
        return MeasureThenClaimReport(
            passed=passed,
            blind_measured=blind,
            claimed=dict(claimed_metrics),
            mismatches=mismatches,
            unverified_claims=unverified,
            repair_directives=repair_directives,
        )


# ---------------------------------------------------------------------------
# 5. Monotonic CEGIS Rollback
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CEGISCheckpoint:
    """Verified (G, p, O) feasibility checkpoint for monotonic CEGIS rollback."""

    step_id: int
    G: int
    p: float
    O: float
    O_prime: float
    score_s: float
    params: dict[str, float] = field(default_factory=dict)
    deliverable: dict[str, Any] = field(default_factory=dict)
    file_snapshots: dict[str, bytes] = field(default_factory=dict)


@dataclass(frozen=True)
class CEGISDecision:
    """Decision returned by MonotonicCEGISGuard on each candidate step."""

    accepted: bool
    rolled_back: bool
    reason: str
    current_tuple: tuple[int, float, float]
    best_tuple: tuple[int, float, float]


class MonotonicCEGISGuard:
    """Tracks (G, p, O) checkpoints and triggers automatic rollback on G or p regression."""

    def __init__(self, *, tol: float = 1e-9) -> None:
        self.tol = tol
        self.best: CEGISCheckpoint | None = None
        self.history: list[CEGISDecision] = []
        self.rollbacks_count: int = 0

    @staticmethod
    def snapshot_files(paths: Iterable[str | Path]) -> dict[str, bytes]:
        snaps: dict[str, bytes] = {}
        for p_item in paths:
            p = Path(p_item)
            if p.exists() and p.is_file():
                snaps[str(p)] = p.read_bytes()
        return snaps

    @staticmethod
    def restore_files(snapshots: dict[str, bytes]) -> list[str]:
        restored: list[str] = []
        for fpath, data in snapshots.items():
            p = Path(fpath)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            restored.append(fpath)
        return restored

    def initialize(
        self,
        *,
        G: int,
        p: float,
        O: float,
        O_prime: float,
        score_s: float,
        params: dict[str, float] | None = None,
        deliverable: dict[str, Any] | None = None,
        tracked_paths: Iterable[str | Path] = (),
    ) -> CEGISCheckpoint:
        ckpt = CEGISCheckpoint(
            step_id=0,
            G=int(G),
            p=float(p),
            O=float(O),
            O_prime=float(O_prime),
            score_s=float(score_s),
            params=dict(params or {}),
            deliverable=dict(deliverable or {}),
            file_snapshots=self.snapshot_files(tracked_paths),
        )
        self.best = ckpt
        return ckpt

    def evaluate_step(
        self,
        *,
        step_id: int,
        G: int,
        p: float,
        O: float,
        O_prime: float,
        score_s: float,
        params: dict[str, float] | None = None,
        deliverable: dict[str, Any] | None = None,
        tracked_paths: Iterable[str | Path] = (),
    ) -> CEGISDecision:
        """Evaluate candidate (G, p, O) against best checkpoint; rollback on G or p regression."""
        cur_tuple = (int(G), float(p), float(O))
        if self.best is None:
            self.initialize(
                G=G,
                p=p,
                O=O,
                O_prime=O_prime,
                score_s=score_s,
                params=params,
                deliverable=deliverable,
                tracked_paths=tracked_paths,
            )
            dec = CEGISDecision(
                accepted=True,
                rolled_back=False,
                reason="initial_checkpoint_recorded",
                current_tuple=cur_tuple,
                best_tuple=cur_tuple,
            )
            self.history.append(dec)
            return dec

        best_tuple = (self.best.G, self.best.p, self.best.O)

        # Rule 1: G=1 -> G=0 regression triggers immediate rollback
        if self.best.G == 1 and int(G) == 0:
            if self.best.file_snapshots:
                self.restore_files(self.best.file_snapshots)
            self.rollbacks_count += 1
            dec = CEGISDecision(
                accepted=False,
                rolled_back=True,
                reason="cegis_g_regression_1_to_0",
                current_tuple=cur_tuple,
                best_tuple=best_tuple,
            )
            self.history.append(dec)
            return dec

        # Rule 2: p regression (reduced satisfied constraints) triggers immediate rollback
        if int(G) == self.best.G and float(p) < self.best.p - self.tol:
            if self.best.file_snapshots:
                self.restore_files(self.best.file_snapshots)
            self.rollbacks_count += 1
            dec = CEGISDecision(
                accepted=False,
                rolled_back=True,
                reason="cegis_p_regression_rolled_back",
                current_tuple=cur_tuple,
                best_tuple=best_tuple,
            )
            self.history.append(dec)
            return dec

        # Rule 3: Monotonic improvement check (G=0->1, higher p, or higher O'/s at same G,p)
        improved = (
            (int(G) > self.best.G)
            or (int(G) == self.best.G and float(p) > self.best.p + self.tol)
            or (
                int(G) == self.best.G
                and abs(float(p) - self.best.p) <= self.tol
                and (
                    float(score_s) > self.best.score_s + self.tol
                    or (
                        abs(float(score_s) - self.best.score_s) <= self.tol
                        and float(O_prime) > self.best.O_prime + self.tol
                    )
                )
            )
        )
        if not improved:
            if self.best.file_snapshots:
                self.restore_files(self.best.file_snapshots)
            dec = CEGISDecision(
                accepted=False,
                rolled_back=False,
                reason="no_monotonic_improvement",
                current_tuple=cur_tuple,
                best_tuple=best_tuple,
            )
            self.history.append(dec)
            return dec

        self.best = CEGISCheckpoint(
            step_id=step_id,
            G=int(G),
            p=float(p),
            O=float(O),
            O_prime=float(O_prime),
            score_s=float(score_s),
            params=dict(params or {}),
            deliverable=dict(deliverable or {}),
            file_snapshots=self.snapshot_files(tracked_paths),
        )
        dec = CEGISDecision(
            accepted=True,
            rolled_back=False,
            reason="monotonic_cegis_checkpoint_updated",
            current_tuple=cur_tuple,
            best_tuple=cur_tuple,
        )
        self.history.append(dec)
        return dec
