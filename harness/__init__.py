"""WhiteMagic Physical-Engineering's Last Exam (PLE) core harness runtime."""

from harness.code_mode import CodeRunResult, CodeSandbox
from harness.config import HarnessConfig, ModelEndpoint, ParetoConfig, ZDRViolationError
from harness.context_waterfall import CrystalWaterfall, Lesson, Pin, PinImmutabilityError, Span
from harness.receipts import ExecutionReceipt, build_receipt, canonical_json, sha256_canonical
from harness.router import BudgetExceededError, ParetoRouter, RoutingDecision
from harness.runner import HarnessRunner, HttpZdrModelAdapter, MockModelAdapter, ModelAdapter, ModelResponse, TaskResult
from harness.verifier import (
    AdversarialClaimVerdict,
    AdversarialReport,
    EngineeringVerifier,
    UnitDimensionError,
    VerificationFinding,
    VerificationResult,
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
    "EngineeringVerifier",
    "ExecutionReceipt",
    "HarnessConfig",
    "HarnessRunner",
    "HttpZdrModelAdapter",
    "Lesson",
    "MockModelAdapter",
    "ModelAdapter",
    "ModelEndpoint",
    "ModelResponse",
    "ParetoConfig",
    "ParetoRouter",
    "Pin",
    "PinImmutabilityError",
    "RoutingDecision",
    "Span",
    "TaskResult",
    "UnitDimensionError",
    "VerificationFinding",
    "VerificationResult",
    "ZDRViolationError",
    "build_receipt",
    "canonical_json",
    "convert_value",
    "parse_unit",
    "sha256_canonical",
]
