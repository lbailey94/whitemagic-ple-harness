"""Iterative Objective Optimizer (O' -> 1) with strict G=1 re-verification and automatic rollback."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from harness.context_waterfall import Pin
from harness.verifier import (
    EarlyWriteCheckpoint,
    EngineeringVerifier,
    ScoreBreakdown,
    VerificationResult,
    compute_ple_score,
)


@dataclass(frozen=True)
class ParamBound:
    """Bounded parametric design variable for O' optimization."""

    name: str
    low: float
    high: float
    initial: float
    step: float | None = None
    integer: bool = False

    def clamp(self, val: float) -> float:
        clamped = min(self.high, max(self.low, float(val)))
        if self.integer:
            clamped = float(round(clamped))
            clamped = min(self.high, max(self.low, clamped))
        return clamped


@dataclass(frozen=True)
class OptimizationStep:
    """Audit record for a single objective optimization evaluation."""

    iteration: int
    method: str
    params: dict[str, float]
    objective_O: float
    O_prime: float
    G: int
    p: float
    score_s: float
    accepted: bool
    rolled_back: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OptimizationResult:
    """Outcome of iterative O' optimization guarded by G=1 verification checkpoints."""

    task_id: str
    baseline_g_feasible: bool
    initial_score: ScoreBreakdown
    best_score: ScoreBreakdown
    best_params: dict[str, float]
    best_deliverable: dict[str, Any]
    best_verification: VerificationResult
    checkpoint_path: str | None
    steps: list[OptimizationStep] = field(default_factory=list)
    rollbacks_count: int = 0
    used_scipy: bool = False
    lexicographic_phase: str = "optimize"
    lock_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "baseline_g_feasible": self.baseline_g_feasible,
            "initial_score": self.initial_score.to_dict(),
            "best_score": self.best_score.to_dict(),
            "best_params": dict(self.best_params),
            "best_deliverable": self.best_deliverable,
            "best_verification": self.best_verification.to_dict(),
            "checkpoint_path": self.checkpoint_path,
            "steps": [s.to_dict() for s in self.steps],
            "rollbacks_count": self.rollbacks_count,
            "used_scipy": self.used_scipy,
            "lexicographic_phase": self.lexicographic_phase,
            "lock_reason": self.lock_reason,
        }


DeliverableBuilder = Callable[[dict[str, float]], dict[str, Any]]


class ObjectiveOptimizer:
    """Optimizes O' -> 1 while enforcing G=1 on every step via EarlyWriteCheckpoint rollback."""

    def __init__(
        self,
        verifier: EngineeringVerifier,
        checkpoint: EarlyWriteCheckpoint,
    ) -> None:
        self.verifier = verifier
        self.checkpoint = checkpoint

    def _evaluate(
        self,
        task_spec: dict[str, Any],
        deliverable: dict[str, Any],
        pins: list[Pin],
        workspace_dir: Path | None,
    ) -> VerificationResult:
        return self.verifier.verify(
            task_spec=task_spec,
            deliverable=deliverable,
            pins=pins,
            workspace_dir=workspace_dir,
        )

    def _step_and_guard(
        self,
        *,
        iteration: int,
        method: str,
        task_id: str,
        task_spec: dict[str, Any],
        pins: list[Pin],
        workspace_dir: Path | None,
        tracked_files: list[str] | None,
        candidate_params: dict[str, float],
        candidate_deliverable: dict[str, Any],
        best_score: ScoreBreakdown,
        best_params: dict[str, float],
        best_deliverable: dict[str, Any],
        best_ver: VerificationResult,
        checkpoint_path: str | None,
    ) -> tuple[OptimizationStep, ScoreBreakdown, dict[str, float], dict[str, Any], VerificationResult, str | None]:
        ver = self._evaluate(task_spec, candidate_deliverable, pins, workspace_dir)
        sc = ver.score_breakdown

        # Strict monotonic CEGIS gate: any G (1 -> 0) or p regression triggers immediate rollback
        if sc.G != 1:
            self.checkpoint.restore_g1(task_id, workspace_dir=workspace_dir)
            step = OptimizationStep(
                iteration=iteration,
                method=method,
                params=dict(candidate_params),
                objective_O=sc.O,
                O_prime=sc.O_prime,
                G=sc.G,
                p=sc.p,
                score_s=sc.s,
                accepted=False,
                rolled_back=True,
                reason="hard_constraint_regression_G0_rolled_back",
            )
            return step, best_score, best_params, best_deliverable, best_ver, checkpoint_path

        if sc.p < best_score.p - 1e-9:
            self.checkpoint.restore_g1(task_id, workspace_dir=workspace_dir)
            step = OptimizationStep(
                iteration=iteration,
                method=method,
                params=dict(candidate_params),
                objective_O=sc.O,
                O_prime=sc.O_prime,
                G=sc.G,
                p=sc.p,
                score_s=sc.s,
                accepted=False,
                rolled_back=True,
                reason="cegis_p_regression_rolled_back",
            )
            return step, best_score, best_params, best_deliverable, best_ver, checkpoint_path

        improved = (sc.s > best_score.s + 1e-9) or (
            abs(sc.s - best_score.s) <= 1e-9 and sc.O_prime > best_score.O_prime + 1e-9
        )
        if not improved:
            self.checkpoint.restore_g1(task_id, workspace_dir=workspace_dir)
            step = OptimizationStep(
                iteration=iteration,
                method=method,
                params=dict(candidate_params),
                objective_O=sc.O,
                O_prime=sc.O_prime,
                G=sc.G,
                p=sc.p,
                score_s=sc.s,
                accepted=False,
                rolled_back=False,
                reason="no_score_improvement",
            )
            return step, best_score, best_params, best_deliverable, best_ver, checkpoint_path

        ckpt = self.checkpoint.persist_g1(
            task_id=task_id,
            deliverable=candidate_deliverable,
            score=sc,
            verification=ver,
            workspace_dir=workspace_dir,
            tracked_files=tracked_files,
            params=candidate_params,
        )
        step = OptimizationStep(
            iteration=iteration,
            method=method,
            params=dict(candidate_params),
            objective_O=sc.O,
            O_prime=sc.O_prime,
            G=sc.G,
            p=sc.p,
            score_s=sc.s,
            accepted=True,
            rolled_back=False,
            reason="improved_G1_checkpoint_updated",
        )
        return step, sc, dict(candidate_params), candidate_deliverable, ver, str(ckpt)

    def optimize_candidates(
        self,
        *,
        task_spec: dict[str, Any],
        baseline_deliverable: dict[str, Any],
        candidates: Iterable[dict[str, Any]],
        pins: list[Pin],
        workspace_dir: Path | None = None,
        tracked_files: list[str] | None = None,
    ) -> OptimizationResult:
        """Evaluate candidate deliverables sequentially, keeping G=1 and rolling back any G=0."""
        task_id = str(task_spec["task_id"])
        tracked = tracked_files if tracked_files is not None else list(task_spec.get("required_files", []))
        base_ver = self._evaluate(task_spec, baseline_deliverable, pins, workspace_dir)
        base_sc = base_ver.score_breakdown
        if base_sc.G != 1:
            return OptimizationResult(
                task_id=task_id,
                baseline_g_feasible=False,
                initial_score=base_sc,
                best_score=base_sc,
                best_params={},
                best_deliverable=baseline_deliverable,
                best_verification=base_ver,
                checkpoint_path=None,
                steps=[],
                rollbacks_count=0,
                lexicographic_phase="feasibility_locked",
                lock_reason="Two-phase lexicographic lock: satisfy G=1 hard feasibility before optimizing O'.",
            )

        ckpt = str(
            self.checkpoint.persist_g1(
                task_id=task_id,
                deliverable=baseline_deliverable,
                score=base_sc,
                verification=base_ver,
                workspace_dir=workspace_dir,
                tracked_files=tracked,
                params={},
            )
        )
        best_sc, best_deliv, best_ver = base_sc, baseline_deliverable, base_ver
        best_params: dict[str, float] = {}
        steps: list[OptimizationStep] = []
        rollbacks = 0

        for idx, cand in enumerate(candidates, start=1):
            step, best_sc, best_params, best_deliv, best_ver, ckpt = self._step_and_guard(
                iteration=idx,
                method="candidate",
                task_id=task_id,
                task_spec=task_spec,
                pins=pins,
                workspace_dir=workspace_dir,
                tracked_files=tracked,
                candidate_params={},
                candidate_deliverable=cand,
                best_score=best_sc,
                best_params=best_params,
                best_deliverable=best_deliv,
                best_ver=best_ver,
                checkpoint_path=ckpt,
            )
            steps.append(step)
            if step.rolled_back:
                rollbacks += 1

        return OptimizationResult(
            task_id=task_id,
            baseline_g_feasible=True,
            initial_score=base_sc,
            best_score=best_sc,
            best_params=best_params,
            best_deliverable=best_deliv,
            best_verification=best_ver,
            checkpoint_path=ckpt,
            steps=steps,
            rollbacks_count=rollbacks,
        )

    def optimize_parametric(
        self,
        *,
        task_spec: dict[str, Any],
        bounds: list[ParamBound],
        builder: DeliverableBuilder,
        pins: list[Pin],
        workspace_dir: Path | None = None,
        tracked_files: list[str] | None = None,
        max_iters: int = 24,
        time_budget_sec: float = 30.0,
        use_scipy: bool = True,
    ) -> OptimizationResult:
        """Optimize parametric design variables toward O' -> 1 while preserving G=1."""
        task_id = str(task_spec["task_id"])
        tracked = tracked_files if tracked_files is not None else list(task_spec.get("required_files", []))
        init_params = {b.name: b.clamp(b.initial) for b in bounds}
        base_deliv = builder(dict(init_params))
        base_ver = self._evaluate(task_spec, base_deliv, pins, workspace_dir)
        base_sc = base_ver.score_breakdown

        if base_sc.G != 1:
            return OptimizationResult(
                task_id=task_id,
                baseline_g_feasible=False,
                initial_score=base_sc,
                best_score=base_sc,
                best_params=init_params,
                best_deliverable=base_deliv,
                best_verification=base_ver,
                checkpoint_path=None,
                steps=[],
                rollbacks_count=0,
                lexicographic_phase="feasibility_locked",
                lock_reason="Two-phase lexicographic lock: satisfy G=1 hard feasibility before optimizing O'.",
            )

        ckpt: str | None = str(
            self.checkpoint.persist_g1(
                task_id=task_id,
                deliverable=base_deliv,
                score=base_sc,
                verification=base_ver,
                workspace_dir=workspace_dir,
                tracked_files=tracked,
                params=init_params,
            )
        )

        best_sc = base_sc
        best_params = dict(init_params)
        best_deliv = base_deliv
        best_ver = base_ver
        steps: list[OptimizationStep] = []
        rollbacks = 0
        used_scipy = False
        deadline = time.monotonic() + max(0.1, time_budget_sec)
        iter_counter = 0

        # 1. Optional SciPy Powell/Nelder-Mead exploration on continuous params (with G=1 guard)
        continuous_bounds = [b for b in bounds if not b.integer]
        if use_scipy and continuous_bounds and max_iters >= 4:
            try:
                from scipy.optimize import minimize  # type: ignore[import-not-found]

                used_scipy = True
                x0 = [best_params[b.name] for b in continuous_bounds]

                def scipy_obj(vec: Any) -> float:
                    nonlocal iter_counter, best_sc, best_params, best_deliv, best_ver, ckpt, rollbacks
                    if iter_counter >= max_iters or time.monotonic() >= deadline:
                        return -best_sc.s
                    iter_counter += 1
                    cand_params = dict(best_params)
                    for idx_b, b in enumerate(continuous_bounds):
                        cand_params[b.name] = b.clamp(float(vec[idx_b]))
                    cand_deliv = builder(dict(cand_params))
                    step, best_sc, best_params, best_deliv, best_ver, ckpt = self._step_and_guard(
                        iteration=iter_counter,
                        method="scipy_powell",
                        task_id=task_id,
                        task_spec=task_spec,
                        pins=pins,
                        workspace_dir=workspace_dir,
                        tracked_files=tracked,
                        candidate_params=cand_params,
                        candidate_deliverable=cand_deliv,
                        best_score=best_sc,
                        best_params=best_params,
                        best_deliverable=best_deliv,
                        best_ver=best_ver,
                        checkpoint_path=ckpt,
                    )
                    steps.append(step)
                    if step.rolled_back:
                        rollbacks += 1
                    # Penalty when G=0 keeps optimizer away from infeasible regions
                    return (-step.score_s) if step.G == 1 else (10.0 - step.p)

                minimize(
                    scipy_obj,
                    x0,
                    method="Powell",
                    options={"maxfev": max(4, max_iters // 2), "xtol": 1e-3, "ftol": 1e-4},
                )
            except ImportError:
                used_scipy = False

        # 2. Coordinate pattern-search refinement (deterministic stdlib fallback & polish)
        step_sizes: dict[str, float] = {}
        for b in bounds:
            if b.step is not None and b.step > 0:
                step_sizes[b.name] = float(b.step)
            elif b.integer:
                step_sizes[b.name] = max(1.0, round((b.high - b.low) / 8.0))
            else:
                step_sizes[b.name] = max(1e-6, (b.high - b.low) / 8.0)

        while iter_counter < max_iters and time.monotonic() < deadline:
            improved_any = False
            for b in bounds:
                h = step_sizes[b.name]
                for sign in (-1.0, 1.0):
                    if iter_counter >= max_iters or time.monotonic() >= deadline:
                        break
                    cand_val = b.clamp(best_params[b.name] + sign * h)
                    if abs(cand_val - best_params[b.name]) <= 1e-12:
                        continue
                    iter_counter += 1
                    cand_params = dict(best_params)
                    cand_params[b.name] = cand_val
                    cand_deliv = builder(dict(cand_params))
                    step, best_sc, best_params, best_deliv, best_ver, ckpt = self._step_and_guard(
                        iteration=iter_counter,
                        method="coordinate",
                        task_id=task_id,
                        task_spec=task_spec,
                        pins=pins,
                        workspace_dir=workspace_dir,
                        tracked_files=tracked,
                        candidate_params=cand_params,
                        candidate_deliverable=cand_deliv,
                        best_score=best_sc,
                        best_params=best_params,
                        best_deliverable=best_deliv,
                        best_ver=best_ver,
                        checkpoint_path=ckpt,
                    )
                    steps.append(step)
                    if step.rolled_back:
                        rollbacks += 1
                    if step.accepted:
                        improved_any = True
                        break
            if not improved_any:
                # Shrink step sizes for finer local search
                shrunk = False
                for b in bounds:
                    if b.integer:
                        if step_sizes[b.name] > 1.0:
                            step_sizes[b.name] = max(1.0, float(int(step_sizes[b.name] // 2)))
                            shrunk = True
                    else:
                        if step_sizes[b.name] > (b.high - b.low) * 1e-4:
                            step_sizes[b.name] *= 0.5
                            shrunk = True
                if not shrunk:
                    break

        return OptimizationResult(
            task_id=task_id,
            baseline_g_feasible=True,
            initial_score=base_sc,
            best_score=best_sc,
            best_params=best_params,
            best_deliverable=best_deliv,
            best_verification=best_ver,
            checkpoint_path=ckpt,
            steps=steps,
            rollbacks_count=rollbacks,
            used_scipy=used_scipy,
        )
