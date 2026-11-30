"""
slice_5/tests/test_decision.py
Unit and integration tests for LayaDecisionEngine and policy routing logic.
"""

from unittest.mock import MagicMock
import pytest

from src.schemas.decision import (
    DecisionResult,
    RiskCategory,
    RoutingAction,
)
from src.schemas.state import (
    BehaviorStateSummary,
    LayaStatePayload,
    TopologyStateSummary,
)

from src.decision.engine import (
    LayaDecisionEngine,
    resolve_policy_action,
)
from src.decision.questions import TRIAGE_QUESTIONS


# =========================================================================
# 1. Tests for Policy Routing Rules
# =========================================================================

def test_resolve_policy_action_critical_threshold():
    """Validates that P(Critical) >= 0.70 triggers INSTANT_PROVISIONAL_FREEZE."""
    probs = {"Low": 0.05, "Medium": 0.10, "High": 0.15, "Critical": 0.70}
    action = resolve_policy_action(RiskCategory.Critical, probs, freeze_account=False)
    assert action == RoutingAction.INSTANT_PROVISIONAL_FREEZE


def test_resolve_policy_action_freeze_flag():
    """Validates that freeze_account=True triggers INSTANT_PROVISIONAL_FREEZE regardless of prob."""
    probs = {"Low": 0.30, "Medium": 0.40, "High": 0.20, "Critical": 0.10}
    action = resolve_policy_action(RiskCategory.Medium, probs, freeze_account=True)
    assert action == RoutingAction.INSTANT_PROVISIONAL_FREEZE


def test_resolve_policy_action_high_threshold():
    """Validates that P(High) >= 0.60 triggers PRIORITY_ANALYST_QUEUE."""
    probs = {"Low": 0.10, "Medium": 0.25, "High": 0.65, "Critical": 0.00}
    action = resolve_policy_action(RiskCategory.High, probs, freeze_account=False)
    assert action == RoutingAction.PRIORITY_ANALYST_QUEUE


def test_resolve_policy_action_medium_threshold():
    """Validates that P(Medium) >= 0.50 triggers STEP_UP_2FA."""
    probs = {"Low": 0.20, "Medium": 0.55, "High": 0.20, "Critical": 0.05}
    action = resolve_policy_action(RiskCategory.Medium, probs, freeze_account=False)
    assert action == RoutingAction.STEP_UP_2FA


def test_resolve_policy_action_low_auto_approve():
    """Validates that P(Low) >= 0.90 triggers AUTO_APPROVE."""
    probs = {"Low": 0.92, "Medium": 0.05, "High": 0.02, "Critical": 0.01}
    action = resolve_policy_action(RiskCategory.Low, probs, freeze_account=False)
    assert action == RoutingAction.AUTO_APPROVE


def test_resolve_policy_action_fallback():
    """Validates fallback routing when no single probability meets the strict thresholds."""
    # Split distribution without any threshold met
    probs = {"Low": 0.35, "Medium": 0.35, "High": 0.20, "Critical": 0.10}
    action = resolve_policy_action(RiskCategory.High, probs, freeze_account=False)
    assert action == RoutingAction.PRIORITY_ANALYST_QUEUE

    action_med = resolve_policy_action(RiskCategory.Medium, probs, freeze_account=False)
    assert action_med == RoutingAction.STEP_UP_2FA

    action_low = resolve_policy_action(RiskCategory.Low, probs, freeze_account=False)
    assert action_low == RoutingAction.AUTO_APPROVE


# =========================================================================
# 2. Tests for LayaDecisionEngine State Preparation
# =========================================================================

def test_prepare_state_input_string():
    """Tests normalisation of string state input."""
    engine = LayaDecisionEngine()
    result = engine._prepare_state_input("account: ACC-101 | velocity: high")
    assert result == "account: ACC-101 | velocity: high"


def test_prepare_state_input_dict():
    """Tests normalisation of dictionary state input to deterministic compact JSON."""
    engine = LayaDecisionEngine()
    data = {"b": 2, "a": 1}
    result = engine._prepare_state_input(data)
    assert result == '{"a":1,"b":2}'


def test_prepare_state_input_pydantic_payload():
    """Tests normalisation of LayaStatePayload model."""
    engine = LayaDecisionEngine()
    payload = LayaStatePayload(
        account="ACC-9999",
        topology=TopologyStateSummary(
            pagerank=0.15,
            community_id=3,
            community_risk_density=0.05,
            cycles_detected=0,
            shared_device_count=1,
        ),
        behavior=BehaviorStateSummary(velocity_spike_multiplier=1.2),
    )
    result = engine._prepare_state_input(payload)
    assert "ACC-9999" in result
    assert "community_id" in result
    assert engine._prepare_state_input(payload) == payload.to_compact_json()


def test_prepare_state_input_invalid_type():
    """Tests TypeError when passing an unsupported object."""
    engine = LayaDecisionEngine()
    with pytest.raises(TypeError, match="Unsupported state input type"):
        engine._prepare_state_input(12345)  # type: ignore


# =========================================================================
# 3. Tests for Output Parsing & Decision Assembly
# =========================================================================

def test_parse_laya_output_legitimate_account():
    """Tests parsing raw Laya response for a legitimate retail account."""
    engine = LayaDecisionEngine()
    raw_laya_response = {
        "model": "laya-rl-agent",
        "answers": {
            "triage_category": {
                "type": "choice",
                "choice": "Low",
                "probabilities": {"Low": 0.95, "Medium": 0.04, "High": 0.01, "Critical": 0.00},
                "confidence": 0.96,
                "answer_confidence": 0.96,
            },
            "urgency_score": {
                "type": "score",
                "score": 0.15,  # 0-indexed scale (routine)
                "probabilities": {"0": 0.88, "1": 0.10, "2": 0.02, "3": 0.00, "4": 0.00},
            },
            "freeze_account": {
                "type": "noul",
                "noul": 0.02,  # P(freeze)
            },
        },
    }

    decision = engine._parse_laya_output(
        raw_output=raw_laya_response,
        account_id="ACC-CLEAN-01",
        inference_latency_ms=14.5,
    )

    assert isinstance(decision, DecisionResult)
    assert decision.account_id == "ACC-CLEAN-01"
    assert decision.risk_category == RiskCategory.Low
    assert decision.urgency_score == pytest.approx(1.15, abs=0.01)
    assert decision.freeze_account is False
    assert decision.routing_action == RoutingAction.AUTO_APPROVE
    assert decision.latency_breakdown_ms["laya_inference_ms"] == 14.5


def test_parse_laya_output_fraud_ring_account():
    """Tests parsing raw Laya response for a circular laundering fraud mule."""
    engine = LayaDecisionEngine()
    raw_laya_response = {
        "model": "laya-rl-agent",
        "answers": {
            "triage_category": {
                "type": "choice",
                "choice": "Critical",
                "probabilities": {"Low": 0.01, "Medium": 0.04, "High": 0.10, "Critical": 0.85},
                "confidence": 0.89,
                "answer_confidence": 0.89,
            },
            "urgency_score": {
                "type": "score",
                "score": 3.75,  # Highly urgent
                "probabilities": {"0": 0.01, "1": 0.02, "2": 0.07, "3": 0.15, "4": 0.75},
            },
            "freeze_account": {
                "type": "noul",
                "noul": 0.91,
            },
        },
    }

    decision = engine._parse_laya_output(
        raw_output=raw_laya_response,
        account_id="ACC-FRAUD-RING-77",
        inference_latency_ms=18.2,
    )

    assert decision.account_id == "ACC-FRAUD-RING-77"
    assert decision.risk_category == RiskCategory.Critical
    assert decision.urgency_score == pytest.approx(4.75, abs=0.01)
    assert decision.freeze_account is True
    assert decision.routing_action == RoutingAction.INSTANT_PROVISIONAL_FREEZE
    assert decision.latency_breakdown_ms["laya_inference_ms"] == 18.2


def test_parse_laya_output_resilient_defaults():
    """Tests graceful fallback when raw Laya response has missing keys."""
    engine = LayaDecisionEngine()
    empty_response = {"answers": {}}

    decision = engine._parse_laya_output(
        raw_output=empty_response,
        account_id="ACC-UNKNOWN",
        inference_latency_ms=5.0,
    )

    assert decision.account_id == "ACC-UNKNOWN"
    assert decision.risk_category == RiskCategory.Low
    assert decision.urgency_score == 1.0
    assert decision.freeze_account is False
    assert decision.routing_action == RoutingAction.AUTO_APPROVE


# =========================================================================
# 4. Tests for Evaluation Pipeline with Router / Agent Injections
# =========================================================================

def test_evaluate_with_mock_router():
    """Verifies that evaluate() correctly invokes router.predict and returns DecisionResult."""
    mock_router = MagicMock()
    mock_router.predict.return_value = {
        "answers": {
            "triage_category": {
                "choice": "High",
                "probabilities": {"Low": 0.05, "Medium": 0.15, "High": 0.75, "Critical": 0.05},
            },
            "urgency_score": {"score": 2.5},
            "freeze_account": {"noul": 0.35},
        }
    }

    engine = LayaDecisionEngine(router=mock_router, model_name="typed-decisions")
    decision = engine.evaluate(
        state="account: ACC-BRIDGE-1",
        account_id="ACC-BRIDGE-1",
    )

    mock_router.predict.assert_called_once()
    assert decision.account_id == "ACC-BRIDGE-1"
    assert decision.risk_category == RiskCategory.High
    assert decision.routing_action == RoutingAction.PRIORITY_ANALYST_QUEUE
    assert decision.urgency_score == pytest.approx(3.5, abs=0.01)
    assert decision.freeze_account is False


def test_evaluate_batch_with_mock_router():
    """Verifies that evaluate_batch() collates requests and sorts by length."""
    mock_router = MagicMock()
    mock_router.predict_batch.return_value = [
        {
            "answers": {
                "triage_category": {"choice": "Low", "probabilities": {"Low": 0.95}},
                "urgency_score": {"score": 0.0},
                "freeze_account": {"noul": 0.01},
            }
        },
        {
            "answers": {
                "triage_category": {"choice": "Critical", "probabilities": {"Critical": 0.88}},
                "urgency_score": {"score": 3.9},
                "freeze_account": {"noul": 0.95},
            }
        },
    ]

    engine = LayaDecisionEngine(router=mock_router)
    results = engine.evaluate_batch(
        states=["state_one", "state_two"],
        account_ids=["ACC-1", "ACC-2"],
        sort_by_length=True,
    )

    mock_router.predict_batch.assert_called_once()
    assert len(results) == 2
    assert results[0].account_id == "ACC-1"
    assert results[0].routing_action == RoutingAction.AUTO_APPROVE
    assert results[1].account_id == "ACC-2"
    assert results[1].routing_action == RoutingAction.INSTANT_PROVISIONAL_FREEZE


def test_evaluate_batch_mismatched_lengths():
    """Validates ValueError when states and account_ids lengths mismatch."""
    engine = LayaDecisionEngine()
    with pytest.raises(ValueError, match="Mismatch between number of states"):
        engine.evaluate_batch(states=["s1"], account_ids=["ACC-1", "ACC-2"])


def test_evaluate_batch_empty():
    """Validates that empty lists return empty result without error."""
    engine = LayaDecisionEngine()
    results = engine.evaluate_batch(states=[], account_ids=[])
    assert results == []
