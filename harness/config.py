"""Configuration, ZDR endpoint guards, and budget limits for the PLE harness."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlparse

ModelTier = Literal["fast", "frontier"]

_DISALLOWED_ZDR_PATTERNS = (
    ":free",
    "/free",
    "free-tier",
    "free_tier",
    "makersuite",
    "training=true",
    "allow_training",
    "data_retention=true",
)

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class ZDRViolationError(ValueError):
    """Raised when a model endpoint violates zero-data-retention (ZDR) policy."""


@dataclass(frozen=True)
class ModelEndpoint:
    """Configuration for a single LLM inference endpoint."""

    name: str
    provider: str
    base_url: str
    model_id: str
    tier: ModelTier = "fast"
    input_cost_per_1m: float = 0.15
    output_cost_per_1m: float = 0.60
    max_context_tokens: int = 128_000
    zdr_verified: bool = True
    is_local: bool = False
    api_key_env: str = ""
    headers: dict[str, str] = field(default_factory=dict)

    def estimate_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        """Compute USD cost for token usage on this endpoint."""
        in_cost = (max(0, input_tokens) / 1_000_000.0) * self.input_cost_per_1m
        out_cost = (max(0, output_tokens) / 1_000_000.0) * self.output_cost_per_1m
        return round(in_cost + out_cost, 8)

    def validate_zdr(self, enforce_zdr: bool = True) -> None:
        """Verify that endpoint complies with ZDR policy when enforcement is enabled."""
        if not enforce_zdr:
            return
        if self.is_local:
            return
        if self.provider == "mock":
            return

        if not self.zdr_verified:
            raise ZDRViolationError(
                f"Endpoint '{self.name}' is not marked zdr_verified=True (and is_local=False)."
            )

        haystack = " ".join((self.name, self.provider, self.base_url, self.model_id)).lower()
        for pattern in _DISALLOWED_ZDR_PATTERNS:
            if pattern in haystack:
                raise ZDRViolationError(
                    f"Endpoint '{self.name}' matched blocked free/training pattern '{pattern}'."
                )

        parsed = urlparse(self.base_url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme != "https" and host not in _LOCAL_HOSTS:
            raise ZDRViolationError(
                f"Remote endpoint '{self.name}' must use HTTPS unless is_local=True."
            )


@dataclass(frozen=True)
class ParetoConfig:
    """Routing and escalation thresholds for ComputeWise + Delegent Pareto control."""

    cheap_phases: tuple[str, ...] = ("index", "extract", "unit_check")
    frontier_phases: tuple[str, ...] = ("core_calc", "adversarial_verify")
    escalation_confidence_threshold: float = 0.72
    max_repair_iterations: int = 3
    prefer_cheap_first: bool = True


@dataclass
class HarnessConfig:
    """Top-level configuration for harness execution, ZDR guard, and cost caps."""

    enforce_zdr: bool = True
    max_usd_per_task: float = 1.50
    max_usd_total: float = 40.00
    max_tokens_per_task: int = 250_000
    max_tokens_total: int = 6_000_000
    max_context_tokens: int = 32_000
    code_timeout_seconds: float = 15.0
    code_inline_max_bytes: int = 8192
    pareto: ParetoConfig = field(default_factory=ParetoConfig)
    endpoints: dict[str, ModelEndpoint] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate all numeric budgets and ZDR endpoint policies."""
        if self.max_usd_per_task <= 0 or self.max_usd_total <= 0:
            raise ValueError("USD caps must be strictly positive.")
        if self.max_tokens_per_task <= 0 or self.max_tokens_total <= 0:
            raise ValueError("Token caps must be strictly positive.")
        if self.max_context_tokens < 512:
            raise ValueError("max_context_tokens must be >= 512.")
        if self.code_timeout_seconds <= 0:
            raise ValueError("code_timeout_seconds must be > 0.")
        if self.code_inline_max_bytes < 256:
            raise ValueError("code_inline_max_bytes must be >= 256.")
        for ep in self.endpoints.values():
            ep.validate_zdr(self.enforce_zdr)

    @classmethod
    def default_mock_config(cls) -> "HarnessConfig":
        """Return a deterministic offline configuration with dual mock endpoints."""
        cfg = cls(
            enforce_zdr=True,
            endpoints={
                "fast-mock": ModelEndpoint(
                    name="fast-mock",
                    provider="mock",
                    base_url="mock://fast",
                    model_id="mock-fast-v1",
                    tier="fast",
                    input_cost_per_1m=0.10,
                    output_cost_per_1m=0.40,
                    zdr_verified=True,
                ),
                "frontier-mock": ModelEndpoint(
                    name="frontier-mock",
                    provider="mock",
                    base_url="mock://frontier",
                    model_id="mock-frontier-v1",
                    tier="frontier",
                    input_cost_per_1m=1.25,
                    output_cost_per_1m=5.00,
                    zdr_verified=True,
                ),
            },
        )
        cfg.validate()
        return cfg
