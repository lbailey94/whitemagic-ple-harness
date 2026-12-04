"""WhiteMagic Physical-Engineering's Last Exam (PLE) core harness runtime."""

from harness.code_mode import CodeRunResult, CodeSandbox
from harness.config import HarnessConfig, ModelEndpoint, ParetoConfig, ZDRViolationError
from harness.context_waterfall import CrystalWaterfall, Lesson, Pin, PinImmutabilityError, Span
from harness.optimizer import ObjectiveOptimizer, OptimizationResult, OptimizationStep, ParamBound
from harness.planner import (
    DAGNode,
    EngineeringPlanner,
    ExecutionDAG,
    FileIndexEntry,
    WorkspaceIndex,
    WorkspaceIndexer,
)
from harness.receipts import ExecutionReceipt, build_receipt, write_receipt
from harness.router import BudgetExceededError, ParetoRouter, RoutingDecision
from harness.runner import HarnessRunner, HttpZdrModelAdapter, MockModelAdapter, ModelAdapter, ModelResponse, TaskResult
from harness.domain_verifiers import (
    DomainVerifierEntry,
    format_domain_guard_brief,
    get_domain_verifier,
    list_domain_verifiers,
    match_domain_verifiers,
)
from harness.verifier import (
    AdversarialClaimVerdict,
    AdversarialReport,
    EarlyWriteCheckpoint,
    EngineeringVerifier,
    HardConstraint,
    HardConstraintGateResult,
    ScoreBreakdown,
    UnitDimensionError,
    VerificationFinding,
    VerificationResult,
    compute_ple_score,
    convert_value,
    parse_unit,
)

__all__ = [
    "AdversarialClaimVerdict",
    "AdversarialReport",
    "BudgetExceededError",
    "CodeRunResult",
    "CodeSandbox",
    "CrystalWaterfall",
    "DAGNode",
    "DomainVerifierEntry",
    "EarlyWriteCheckpoint",
    "EngineeringPlanner",
    "EngineeringVerifier",
    "ExecutionDAG",
    "ExecutionReceipt",
    "FileIndexEntry",
    "HardConstraint",
    "HardConstraintGateResult",
    "HarnessConfig",
    "HarnessRunner",
    "HttpZdrModelAdapter",
    "Lesson",
    "MockModelAdapter",
    "ModelAdapter",
    "ModelEndpoint",
    "ModelResponse",
    "ObjectiveOptimizer",
    "OptimizationResult",
    "OptimizationStep",
    "ParamBound",
    "ParetoConfig",
    "ParetoRouter",
    "Pin",
    "PinImmutabilityError",
    "RoutingDecision",
    "ScoreBreakdown",
    "Span",
    "TaskResult",
    "UnitDimensionError",
    "VerificationFinding",
    "VerificationResult",
    "WorkspaceIndex",
    "WorkspaceIndexer",
    "ZDRViolationError",
    "build_receipt",
    "canonical_json",
    "compute_ple_score",
    "convert_value",
    "format_domain_guard_brief",
    "get_domain_verifier",
    "list_domain_verifiers",
    "match_domain_verifiers",
    "parse_unit",
    "sha256_canonical",
]
