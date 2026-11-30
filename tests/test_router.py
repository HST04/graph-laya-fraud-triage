r"""
slice_6/tests/test_router.py
Unit and Integration Tests for Slice 6B: Deterministic Policy Router.

Tests:
    1. Operational action mapping for each fixed rule:
       - AUTO_APPROVE on P(Low) >= 0.90
       - STEP_UP_2FA on P(Medium) >= 0.50
       - PRIORITY_ANALYST_QUEUE on P(High) >= 0.60
       - INSTANT_PROVISIONAL_FREEZE on P(Critical) >= 0.70 or freeze_account == True
    2. Strict rule precedence order (safety override > critical > high > medium > low).
    3. Conservative boundary fallbacks when no primary threshold is cleared (never auto-approve).
    4. Input normalization (handling case variations, Enums, missing keys).
    5. Integration with DecisionResult Pydantic schema model.
    6. Performance latency benchmark (< 0.5ms SLA verification).
"""

from datetime import datetime, timezone
import pytest

from src.schemas.decision import (
    DecisionResult,
    RiskCategory,
    RoutingAction,
)
from src.routing.router import (
    FIXED_THRESHOLDS,
    PolicyRouter,
    PolicyRoutingDecision,
)


@pytest.fixture
def router() -> PolicyRouter:
    """Fixture providing a standard PolicyRouter initialized with fixed thresholds."""
    return PolicyRouter()


# ============================================================================
# 1. Primary Rule Threshold Tests
# ============================================================================

class TestPrimaryRoutingRules:
    """Tests each individual policy rule and resulting operational action."""

    def test_auto_approve_when_p_low_exceeds_threshold(self, router: PolicyRouter):
        """Verifies P(Low) >= 0.90 triggers AUTO_APPROVE without SAR flagging."""
        probs = {"Low": 0.94, "Medium": 0.04, "High": 0.01, "Critical": 0.01}
        decision = router.route(probabilities=probs, freeze_account=False)

        assert decision.routing_action == RoutingAction.AUTO_APPROVE
        assert decision.matched_rule == "RULE_LOW_PROB_THRESHOLD"
        assert decision.should_flag_sar is False
        assert "Zero-friction auto-approval" in decision.reason

    def test_step_up_2fa_when_p_medium_exceeds_threshold(self, router: PolicyRouter):
        """Verifies P(Medium) >= 0.50 triggers STEP_UP_2FA challenge."""
        probs = {"Low": 0.35, "Medium": 0.55, "High": 0.08, "Critical": 0.02}
        decision = router.route(probabilities=probs, freeze_account=False)

        assert decision.routing_action == RoutingAction.STEP_UP_2FA
        assert decision.matched_rule == "RULE_MEDIUM_PROB_THRESHOLD"
        assert decision.should_flag_sar is False
        assert "Step-up 2FA challenge" in decision.reason

    def test_priority_analyst_queue_when_p_high_exceeds_threshold(self, router: PolicyRouter):
        """Verifies P(High) >= 0.60 routes to human fraud analyst queue."""
        probs = {"Low": 0.10, "Medium": 0.20, "High": 0.65, "Critical": 0.05}
        decision = router.route(probabilities=probs, freeze_account=False)

        assert decision.routing_action == RoutingAction.PRIORITY_ANALYST_QUEUE
        assert decision.matched_rule == "RULE_HIGH_PROB_THRESHOLD"
        assert "Enqueued for priority analyst review" in decision.reason

    def test_priority_analyst_queue_sar_flagging_on_high_urgency(self, router: PolicyRouter):
        """Verifies high risk with elevated urgency (>= 3.5) flags SAR."""
        probs = {"Low": 0.10, "Medium": 0.20, "High": 0.65, "Critical": 0.05}
        decision = router.route(
            probabilities=probs,
            freeze_account=False,
            urgency_score=4.0,
        )

        assert decision.routing_action == RoutingAction.PRIORITY_ANALYST_QUEUE
        assert decision.should_flag_sar is True

    def test_instant_provisional_freeze_when_p_critical_exceeds_threshold(self, router: PolicyRouter):
        """Verifies P(Critical) >= 0.70 triggers INSTANT_PROVISIONAL_FREEZE and SAR."""
        probs = {"Low": 0.02, "Medium": 0.08, "High": 0.15, "Critical": 0.75}
        decision = router.route(probabilities=probs, freeze_account=False)

        assert decision.routing_action == RoutingAction.INSTANT_PROVISIONAL_FREEZE
        assert decision.matched_rule == "RULE_CRITICAL_PROB_THRESHOLD"
        assert decision.should_flag_sar is True
        assert "Instant provisional freeze triggered" in decision.reason

    def test_instant_provisional_freeze_on_explicit_freeze_head(self, router: PolicyRouter):
        """Verifies freeze_account == True immediately overrides all probabilities."""
        # Even if P(Low) is high, explicit freeze flag takes absolute precedence
        probs = {"Low": 0.95, "Medium": 0.03, "High": 0.01, "Critical": 0.01}
        decision = router.route(probabilities=probs, freeze_account=True)

        assert decision.routing_action == RoutingAction.INSTANT_PROVISIONAL_FREEZE
        assert decision.matched_rule == "RULE_EXPLICIT_FREEZE_HEAD"
        assert decision.should_flag_sar is True
        assert "affirmative Laya noul decision head" in decision.reason


# ============================================================================
# 2. Strict Precedence Order Tests
# ============================================================================

class TestRulePrecedence:
    """Verifies that higher priority rules take precedence over lower ones."""

    def test_freeze_overrides_high_and_medium(self, router: PolicyRouter):
        """Explicit freeze must override high risk probability."""
        probs = {"Low": 0.05, "Medium": 0.20, "High": 0.70, "Critical": 0.05}
        decision = router.route(probabilities=probs, freeze_account=True)

        assert decision.routing_action == RoutingAction.INSTANT_PROVISIONAL_FREEZE
        assert decision.matched_rule == "RULE_EXPLICIT_FREEZE_HEAD"

    def test_critical_threshold_overrides_high_threshold(self, router: PolicyRouter):
        """Critical probability (>= 0.70) must take precedence over High."""
        probs = {"Low": 0.0, "Medium": 0.0, "High": 0.25, "Critical": 0.75}
        decision = router.route(probabilities=probs, freeze_account=False)

        assert decision.routing_action == RoutingAction.INSTANT_PROVISIONAL_FREEZE
        assert decision.matched_rule == "RULE_CRITICAL_PROB_THRESHOLD"


# ============================================================================
# 3. Boundary & Conservative Fallback Tests
# ============================================================================

class TestBoundaryConditions:
    """Tests behavior when no category exceeds its primary threshold."""

    def test_low_risk_below_90_percent_steps_up(self, router: PolicyRouter):
        """P(Low) = 0.85 is NOT enough for auto-approval; must step up with 2FA."""
        probs = {"Low": 0.85, "Medium": 0.10, "High": 0.03, "Critical": 0.02}
        decision = router.route(probabilities=probs, freeze_account=False)

        assert decision.routing_action == RoutingAction.STEP_UP_2FA
        assert decision.matched_rule == "RULE_BOUNDARY_STEP_UP_FALLBACK"
        assert decision.should_flag_sar is False

    def test_predominant_critical_below_threshold_routes_to_queue(self, router: PolicyRouter):
        """P(Critical) = 0.55 (< 0.70) is predominant; escalates to analyst queue."""
        probs = {"Low": 0.15, "Medium": 0.10, "High": 0.20, "Critical": 0.55}
        decision = router.route(probabilities=probs, freeze_account=False)

        assert decision.routing_action == RoutingAction.PRIORITY_ANALYST_QUEUE
        assert decision.matched_rule == "RULE_BOUNDARY_CRITICAL_FALLBACK"
        assert decision.should_flag_sar is True

    def test_predominant_high_below_threshold_routes_to_queue(self, router: PolicyRouter):
        """P(High) = 0.45 (< 0.60) is predominant; routes to analyst queue."""
        probs = {"Low": 0.25, "Medium": 0.20, "High": 0.45, "Critical": 0.10}
        decision = router.route(probabilities=probs, freeze_account=False)

        assert decision.routing_action == RoutingAction.PRIORITY_ANALYST_QUEUE
        assert decision.matched_rule == "RULE_BOUNDARY_HIGH_FALLBACK"


# ============================================================================
# 4. Input Normalization & Schema Compatibility Tests
# ============================================================================

class TestInputNormalization:
    """Tests probability key case insensitivity, Enum handling, and Pydantic models."""

    def test_lowercase_and_uppercase_keys(self, router: PolicyRouter):
        """Verifies case-insensitive probability keys."""
        # Lowercase
        probs_lower = {"low": 0.95, "medium": 0.03, "high": 0.01, "critical": 0.01}
        d1 = router.route(probabilities=probs_lower)
        assert d1.routing_action == RoutingAction.AUTO_APPROVE

        # Uppercase
        probs_upper = {"LOW": 0.95, "MEDIUM": 0.03, "HIGH": 0.01, "CRITICAL": 0.01}
        d2 = router.route(probabilities=probs_upper)
        assert d2.routing_action == RoutingAction.AUTO_APPROVE

    def test_enum_keys(self, router: PolicyRouter):
        """Verifies RiskCategory Enum keys work directly."""
        probs_enum = {
            RiskCategory.Low: 0.95,
            RiskCategory.Medium: 0.03,
            RiskCategory.High: 0.01,
            RiskCategory.Critical: 0.01,
        }
        decision = router.route(probabilities=probs_enum)
        assert decision.routing_action == RoutingAction.AUTO_APPROVE

    def test_route_from_decision_result_schema(self, router: PolicyRouter):
        """Verifies direct routing from DecisionResult model instance."""
        decision_result = DecisionResult(
            account_id="ACC_SCHEMATEST_99",
            risk_category=RiskCategory.Critical,
            urgency_score=4.9,
            freeze_account=True,
            probabilities={"Low": 0.02, "Medium": 0.05, "High": 0.13, "Critical": 0.80},
            routing_action=RoutingAction.INSTANT_PROVISIONAL_FREEZE,
            latency_breakdown_ms={"graph_ms": 6.5, "laya_ms": 14.2, "total_ms": 21.0},
        )

        policy_decision = router.route_decision_result(decision_result)
        assert policy_decision.routing_action == RoutingAction.INSTANT_PROVISIONAL_FREEZE
        assert policy_decision.matched_rule == "RULE_EXPLICIT_FREEZE_HEAD"
        assert policy_decision.should_flag_sar is True


# ============================================================================
# 5. Latency SLA Benchmark Test (< 0.5ms)
# ============================================================================

class TestLatencySLA:
    """Verifies that policy routing meets the < 0.5ms strict SLA."""

    def test_sub_half_millisecond_latency(self, router: PolicyRouter):
        """Verifies individual and amortized routing latency is well under 0.5ms."""
        probs = {"Low": 0.92, "Medium": 0.04, "High": 0.02, "Critical": 0.02}

        # Single evaluation latency check
        decision = router.route(probabilities=probs)
        assert decision.execution_latency_ms < 0.5, (
            f"Routing latency {decision.execution_latency_ms}ms violated < 0.5ms SLA"
        )

        # Batch evaluation to measure average latency over 1,000 iterations
        import time
        t_start = time.perf_counter()
        iterations = 1000
        for _ in range(iterations):
            router.route(probabilities=probs)
        total_time_ms = (time.perf_counter() - t_start) * 1000.0
        avg_latency_ms = total_time_ms / iterations

        # In pure Python, average should be < 0.05ms
        assert avg_latency_ms < 0.1, (
            f"Average routing latency {avg_latency_ms:.4f}ms exceeded 0.1ms budget"
        )
