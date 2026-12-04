"""ComputeWise + Delegent Pareto router with hard USD and token budget enforcement."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any

from harness.config import HarnessConfig, ModelEndpoint

VALID_PHASES = ("index", "extract", "unit_check", "core_calc", "adversarial_verify")

_PLAIN_CODE_RE = re.compile(
    r"\b(?:parse|parser|parsing|py_compile|pytest|unittest|smoke[- ]?check|checksum|"
    r"sha256|hash|regex|ast|csv|xlsx|dxf|pdf|zip|json|yaml|manifest|index_workspace|"
    r"schema[- ]?check|integrity[- ]?check|unit[- ]?conversion|evaluate[- ]?equation|"
    r"run[- ]?script|deterministic|verify[- ]?file|count[- ]?rows|ifc[- ]?check)\b",
    re.I,
)
_FRONTIER_RE = re.compile(
    r"\b(?:architect(?:ure)?|synthesi[sz]e|synthesis|physics|novel|adversarial|"
    r"trade[- ]?off|reconcile|conflict|root[- ]?cause|diagnos(?:e|is)|"
    r"first[- ]?principles|multi[- ]?constraint|design[- ]?strategy|routing[- ]?plan|"
    r"creative|theorem|proof|optimize[- ]?objective)\b",
    re.I,
)
_DELEGENT_SMALL_RE = re.compile(
    r"\b(?:summari[sz]e|summary|format(?:ting)?|markdown|template|boilerplate|"
    r"unit[- ]?check|extract[- ]?(?:fields|table|values|metadata)|classif(?:y|ication)|"
    r"label|docstring|rewrite|clean[- ]?up|normali[sz]e|scoped|scaffold)\b",
    re.I,
)


def classify_step_mode(
    step_desc: str,
    has_deterministic_script: bool = False,
    estimated_tokens: int = 0,
) -> dict[str, Any]:
    """Classify a workflow step into ComputeWise / Delegent / Frontier Pareto routing mode.

    Modes:
    - ``plain_code_exec`` (ComputeWise ``arXiv:2611.31027``): deterministic local Python,
      parsing, or verification offload -> ``$0`` model tokens and ``>80%`` waste cut.
    - ``delegent_small`` (Delegent ``arXiv:2611.33098``): scoped extraction, formatting,
      or unit-check offload to a fast/small model -> ``1/3–1/2`` frontier cost.
    - ``frontier_judgment``: architecture, physics synthesis, novel reasoning, or
      adversarial verification requiring frontier capacity.
    """
    desc = (step_desc or "").strip()
    est_tok = max(0, int(estimated_tokens))
    has_frontier_cue = bool(_FRONTIER_RE.search(desc))
    has_code_cue = bool(_PLAIN_CODE_RE.search(desc))
    has_delegent_cue = bool(_DELEGENT_SMALL_RE.search(desc))

    if has_deterministic_script or (has_code_cue and not has_frontier_cue):
        return {
            "mode": "plain_code_exec",
            "paper_basis": "ComputeWise (arXiv:2611.31027)",
            "recommended_tier": "local_exec",
            "phase": "index",
            "estimated_model_tokens": 0,
            "relative_cost_multiplier": 0.0,
            "estimated_waste_reduction_pct": 85.0,
            "offload_to_local_code": True,
            "confidence": 0.95 if has_deterministic_script else 0.88,
            "rationale": (
                "Deterministic script available: offload execution/verification locally at $0 model tokens."
                if has_deterministic_script
                else "Deterministic parsing/verification task: offload to local Python instead of LLM tokens."
            ),
        }

    if has_frontier_cue:
        phase = "adversarial_verify" if "adversarial" in desc.lower() or "verify" in desc.lower() else "core_calc"
        return {
            "mode": "frontier_judgment",
            "paper_basis": "Frontier Judgment",
            "recommended_tier": "frontier",
            "phase": phase,
            "estimated_model_tokens": est_tok,
            "relative_cost_multiplier": 1.0,
            "estimated_waste_reduction_pct": 0.0,
            "offload_to_local_code": False,
            "confidence": 0.90,
            "rationale": "Requires architecture, physics synthesis, conflict reconciliation, or novel reasoning.",
        }

    if has_delegent_cue or (0 < est_tok <= 8_000):
        phase = "unit_check" if "unit" in desc.lower() or "check" in desc.lower() else "extract"
        return {
            "mode": "delegent_small",
            "paper_basis": "Delegent (arXiv:2611.33098)",
            "recommended_tier": "fast",
            "phase": phase,
            "estimated_model_tokens": est_tok,
            "relative_cost_multiplier": 0.38,
            "estimated_waste_reduction_pct": 62.0,
            "offload_to_local_code": False,
            "confidence": 0.84 if has_delegent_cue else 0.75,
            "rationale": "Scoped extraction/formatting/unit-check offloaded to fast model (1/3-1/2 frontier cost).",
        }

    return {
        "mode": "frontier_judgment",
        "paper_basis": "Frontier Judgment",
        "recommended_tier": "frontier",
        "phase": "core_calc",
        "estimated_model_tokens": est_tok,
        "relative_cost_multiplier": 1.0,
        "estimated_waste_reduction_pct": 0.0,
        "offload_to_local_code": False,
        "confidence": 0.70,
        "rationale": "Unclassified or large-context reasoning step conservatively routed to frontier tier.",
    }


class BudgetExceededError(RuntimeError):
    """Raised when a task or run exceeds configured USD or token limits."""


@dataclass(frozen=True)
class RoutingDecision:
    """Recorded routing choice for a single task phase."""

    phase: str
    endpoint_name: str
    tier: str
    reason: str
    escalated: bool
    estimated_cost_usd: float
    remaining_task_budget_usd: float
    remaining_total_budget_usd: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ParetoRouter:
    """Routes mechanical phases to fast endpoints and core reasoning/escalations to frontier."""

    def __init__(self, config: HarnessConfig) -> None:
        config.validate()
        if not config.endpoints:
            raise ValueError("HarnessConfig.endpoints must contain at least one ModelEndpoint.")
        self.config = config
        self.task_spend_usd: dict[str, float] = {}
        self.task_tokens: dict[str, int] = {}
        self.total_spend_usd: float = 0.0
        self.total_tokens: int = 0
        self.decisions: list[dict[str, Any]] = []

    def _endpoints_by_tier(self, tier: str) -> list[ModelEndpoint]:
        matches = [ep for ep in self.config.endpoints.values() if ep.tier == tier]
        matches.sort(key=lambda e: (e.input_cost_per_1m + e.output_cost_per_1m, e.name))
        return matches

    def _cheapest_endpoint(self) -> ModelEndpoint:
        ordered = sorted(
            self.config.endpoints.values(),
            key=lambda e: (e.input_cost_per_1m + e.output_cost_per_1m, e.name),
        )
        return ordered[0]

    def _frontier_endpoint(self) -> ModelEndpoint:
        frontier = self._endpoints_by_tier("frontier")
        if frontier:
            return frontier[-1]
        ordered = sorted(
            self.config.endpoints.values(),
            key=lambda e: (e.input_cost_per_1m + e.output_cost_per_1m, e.name),
        )
        return ordered[-1]

    def remaining_task_usd(self, task_id: str) -> float:
        return round(self.config.max_usd_per_task - self.task_spend_usd.get(task_id, 0.0), 8)

    def remaining_total_usd(self) -> float:
        return round(self.config.max_usd_total - self.total_spend_usd, 8)

    def select_endpoint(
        self,
        task_id: str,
        phase: str,
        verifier_confidence: float | None = None,
        preferred_model: str | None = None,
        est_input_tokens: int = 2000,
        est_output_tokens: int = 800,
        pareto_enabled: bool = True,
    ) -> RoutingDecision:
        """Choose endpoint for phase while enforcing hard USD & token caps."""
        if phase not in VALID_PHASES:
            raise ValueError(f"Unknown phase '{phase}'. Valid: {VALID_PHASES}")

        task_spent = self.task_spend_usd.get(task_id, 0.0)
        task_toks = self.task_tokens.get(task_id, 0)
        if task_spent >= self.config.max_usd_per_task or self.total_spend_usd >= self.config.max_usd_total:
            raise BudgetExceededError(
                f"USD budget exhausted before '{phase}' on task '{task_id}' "
                f"(task={task_spent:.6f}/{self.config.max_usd_per_task:.6f}, "
                f"total={self.total_spend_usd:.6f}/{self.config.max_usd_total:.6f})."
            )
        if task_toks >= self.config.max_tokens_per_task or self.total_tokens >= self.config.max_tokens_total:
            raise BudgetExceededError(
                f"Token budget exhausted before '{phase}' on task '{task_id}'."
            )

        escalated = False
        if preferred_model is not None:
            if preferred_model not in self.config.endpoints:
                raise KeyError(f"Preferred model '{preferred_model}' is not registered in config.endpoints.")
            chosen = self.config.endpoints[preferred_model]
            reason = f"pinned_model:{preferred_model}"
        elif not pareto_enabled:
            chosen = self._frontier_endpoint()
            reason = "pareto_disabled_frontier_default"
        else:
            threshold = self.config.pareto.escalation_confidence_threshold
            if verifier_confidence is not None and verifier_confidence < threshold:
                chosen = self._frontier_endpoint()
                escalated = True
                reason = f"escalated_low_confidence:{verifier_confidence:.2f}<{threshold:.2f}"
            elif phase in self.config.pareto.cheap_phases and self.config.pareto.prefer_cheap_first:
                fast = self._endpoints_by_tier("fast")
                chosen = fast[0] if fast else self._cheapest_endpoint()
                reason = f"cheap_phase:{phase}"
            else:
                chosen = self._frontier_endpoint()
                reason = f"frontier_phase:{phase}"

        est_cost = chosen.estimate_cost_usd(est_input_tokens, est_output_tokens)
        est_tokens = max(0, est_input_tokens) + max(0, est_output_tokens)

        if (task_spent + est_cost) > self.config.max_usd_per_task or (
            self.total_spend_usd + est_cost
        ) > self.config.max_usd_total:
            raise BudgetExceededError(
                f"Projected cost ${est_cost:.6f} on '{chosen.name}' for '{phase}' exceeds USD budget "
                f"(task_rem={self.remaining_task_usd(task_id):.6f}, total_rem={self.remaining_total_usd():.6f})."
            )
        if (task_toks + est_tokens) > self.config.max_tokens_per_task or (
            self.total_tokens + est_tokens
        ) > self.config.max_tokens_total:
            raise BudgetExceededError(
                f"Projected tokens ({est_tokens}) for '{phase}' exceeds token budget."
            )

        decision = RoutingDecision(
            phase=phase,
            endpoint_name=chosen.name,
            tier=chosen.tier,
            reason=reason,
            escalated=escalated,
            estimated_cost_usd=est_cost,
            remaining_task_budget_usd=self.remaining_task_usd(task_id),
            remaining_total_budget_usd=self.remaining_total_usd(),
        )
        self.decisions.append({"task_id": task_id, **decision.to_dict()})
        return decision

    def record_usage(self, task_id: str, endpoint_name: str, input_tokens: int, output_tokens: int) -> float:
        """Record actual token consumption and enforce hard caps post-call."""
        ep = self.config.endpoints[endpoint_name]
        cost = ep.estimate_cost_usd(input_tokens, output_tokens)
        toks = max(0, input_tokens) + max(0, output_tokens)

        self.task_spend_usd[task_id] = round(self.task_spend_usd.get(task_id, 0.0) + cost, 8)
        self.total_spend_usd = round(self.total_spend_usd + cost, 8)
        self.task_tokens[task_id] = self.task_tokens.get(task_id, 0) + toks
        self.total_tokens += toks

        if self.task_spend_usd[task_id] > self.config.max_usd_per_task:
            raise BudgetExceededError(
                f"Task '{task_id}' exceeded max_usd_per_task ({self.task_spend_usd[task_id]:.6f})."
            )
        if self.total_spend_usd > self.config.max_usd_total:
            raise BudgetExceededError(
                f"Run exceeded max_usd_total ({self.total_spend_usd:.6f})."
            )
        return cost

    def route_step(
        self,
        task_id: str,
        step_desc: str,
        has_deterministic_script: bool = False,
        estimated_tokens: int = 0,
        verifier_confidence: float | None = None,
    ) -> dict[str, Any]:
        """Classify step via ComputeWise/Delegent and return endpoint or $0 local_exec decision."""
        classification = classify_step_mode(
            step_desc=step_desc,
            has_deterministic_script=has_deterministic_script,
            estimated_tokens=estimated_tokens,
        )
        if classification["mode"] == "plain_code_exec":
            return {
                **classification,
                "task_id": task_id,
                "endpoint_name": "local-python-exec",
                "tier": "local_exec",
                "estimated_cost_usd": 0.0,
            }
        in_tok = max(500, estimated_tokens or 2000)
        out_tok = max(200, min(1200, in_tok // 3))
        decision = self.select_endpoint(
            task_id=task_id,
            phase=classification["phase"],
            verifier_confidence=verifier_confidence,
            est_input_tokens=in_tok,
            est_output_tokens=out_tok,
        )
        return {
            **classification,
            "task_id": task_id,
            **decision.to_dict(),
        }

    def summary(self) -> dict[str, Any]:
        return {
            "total_spend_usd": round(self.total_spend_usd, 8),
            "total_tokens": self.total_tokens,
            "tasks_tracked": len(self.task_spend_usd),
            "task_spend_usd": dict(self.task_spend_usd),
            "task_tokens": dict(self.task_tokens),
            "decision_count": len(self.decisions),
        }
