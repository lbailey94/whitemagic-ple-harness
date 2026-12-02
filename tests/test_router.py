"""Unit tests for ZDR endpoint validation, ComputeWise/Delegent routing, and budget caps."""

from __future__ import annotations

import pytest

from harness.config import HarnessConfig, ModelEndpoint, ZDRViolationError
from harness.router import BudgetExceededError, ParetoRouter


def test_zdr_guard_blocks_free_and_unverified_endpoints() -> None:
    free_ep = ModelEndpoint(
        name="free-bad",
        provider="openai_compatible",
        base_url="https://openrouter.ai/api/v1",
        model_id="google/gemini-2.0-flash:free",
        zdr_verified=True,
    )
    with pytest.raises(ZDRViolationError):
        free_ep.validate_zdr(enforce_zdr=True)

    unverified_ep = ModelEndpoint(
        name="unverified",
        provider="openai_compatible",
        base_url="https://api.example.com/v1",
        model_id="model-x",
        zdr_verified=False,
    )
    with pytest.raises(ZDRViolationError):
        unverified_ep.validate_zdr(enforce_zdr=True)

    http_remote = ModelEndpoint(
        name="insecure-http",
        provider="openai_compatible",
        base_url="http://api.example.com/v1",
        model_id="model-x",
        zdr_verified=True,
    )
    with pytest.raises(ZDRViolationError):
        http_remote.validate_zdr(enforce_zdr=True)

    local_ep = ModelEndpoint(
        name="local-vllm",
        provider="openai_compatible",
        base_url="http://127.0.0.1:8000/v1",
        model_id="qwen2.5-coder:free",
        zdr_verified=False,
        is_local=True,
    )
    local_ep.validate_zdr(enforce_zdr=True)


def test_pareto_routing_and_confidence_escalation() -> None:
    cfg = HarnessConfig.default_mock_config()
    router = ParetoRouter(cfg)

    d_idx = router.select_endpoint("t1", "index")
    d_ext = router.select_endpoint("t1", "extract")
    d_unit = router.select_endpoint("t1", "unit_check", verifier_confidence=0.90)
    d_core = router.select_endpoint("t1", "core_calc")
    d_adv = router.select_endpoint("t1", "adversarial_verify")

    assert d_idx.endpoint_name == "fast-mock"
    assert d_ext.endpoint_name == "fast-mock"
    assert d_unit.endpoint_name == "fast-mock"
    assert d_core.endpoint_name == "frontier-mock"
    assert d_adv.endpoint_name == "frontier-mock"
    assert d_unit.escalated is False

    # Low verifier confidence escalates mechanical phase to frontier
    d_esc = router.select_endpoint("t1", "unit_check", verifier_confidence=0.45)
    assert d_esc.endpoint_name == "frontier-mock"
    assert d_esc.escalated is True


def test_budget_caps_enforce_hard_limits() -> None:
    cfg = HarnessConfig.default_mock_config()
    cfg.max_usd_per_task = 0.005
    cfg.max_usd_total = 0.008
    router = ParetoRouter(cfg)

    # First call succeeds
    router.select_endpoint("t1", "core_calc", est_input_tokens=1000, est_output_tokens=200)
    router.record_usage("t1", "frontier-mock", input_tokens=2000, output_tokens=500)  # $0.005 exactly
    assert router.task_spend_usd["t1"] == pytest.approx(0.005)

    # Next call on t1 must raise BudgetExceededError
    with pytest.raises(BudgetExceededError):
        router.select_endpoint("t1", "unit_check")

    # Task t2 can spend up to remaining $0.003 total, then exceeding total raises BudgetExceededError
    router.select_endpoint("t2", "index", est_input_tokens=1000, est_output_tokens=200)
    with pytest.raises(BudgetExceededError):
        router.record_usage("t2", "frontier-mock", input_tokens=2000, output_tokens=500)
