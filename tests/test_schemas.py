"""
tests/test_schemas.py
Comprehensive Unit Test Suite for Slice 1 Schemas and Data Contracts.

Validates:
    1. Streaming Event Schemas (TransactionEvent, DeviceLoginEvent, PaymentRail)
    2. Heterogeneous Graph Ontology (NodeType, EdgeType, GraphTopologyMetrics)
    3. Synthesized Laya Context State (LayaStatePayload, token limits, determinism)
    4. Decision & Compliance Contracts (RiskCategory, RoutingAction, DecisionResult, AuditRecord)
    5. Native Laya Question Schema Compilation (laya.structured.questions_from_pydantic)
"""

import json
from datetime import datetime, timezone
import pytest
from pydantic import ValidationError

from src.schemas.events import PaymentRail, TransactionEvent, DeviceLoginEvent
from src.schemas.graph import NodeType, EdgeType, GraphTopologyMetrics
from src.schemas.state import (
    TopologyStateSummary,
    BehaviorStateSummary,
    LayaStatePayload,
)
from src.schemas.decision import (
    RiskCategory,
    RoutingAction,
    LayaTriageDecision,
    DecisionResult,
    AuditRecord,
)

try:
    from laya.structured import questions_from_pydantic
    HAS_LAYA = True
except ImportError:
    HAS_LAYA = False


# ============================================================================
# 1. Event Schemas & Validators Tests
# ============================================================================

class TestEventSchemas:
    """Tests for streaming event models and type normalization."""

    def test_payment_rail_enum_members(self):
        """Verifies all supported payment rails are defined."""
        assert PaymentRail.UPI.value == "UPI"
        assert PaymentRail.IMPS.value == "IMPS"
        assert PaymentRail.NEFT.value == "NEFT"
        assert PaymentRail.RTGS.value == "RTGS"
        assert PaymentRail.CARD.value == "CARD"
        assert PaymentRail.WIRE.value == "WIRE"
        assert PaymentRail.ACH.value == "ACH"
        assert PaymentRail.WALLET.value == "WALLET"
        assert PaymentRail.CRYPTO.value == "CRYPTO"

    def test_transaction_event_valid_instantiation(self):
        """Verifies standard valid transaction creation with defaults."""
        now = datetime.now(timezone.utc)
        evt = TransactionEvent(
            event_id="evt_001",
            timestamp=now,
            source_account="acc_alice@okaxis",
            target_account="acc_bob@icici",
            amount=45000.0,
            currency="inr",  # Should be normalized to upper case
            payment_rail="upi",  # Should be normalized to enum
            device_id="dev_alice_phone",
            ip_address="103.21.54.11",
        )
        assert evt.event_id == "evt_001"
        assert evt.currency == "INR"
        assert evt.payment_rail == PaymentRail.UPI
        assert evt.amount == 45000.0
        assert evt.channel == "MOBILE_APP"
        assert evt.metadata == {}

    def test_transaction_event_iso_timestamp_parsing(self):
        """Verifies ISO 8601 string timestamps are automatically parsed into datetime."""
        evt = TransactionEvent(
            event_id="evt_002",
            timestamp="2026-09-29T13:14:00.124Z",
            source_account="acc_alice",
            target_account="acc_bob",
            amount=150.0,
        )
        assert isinstance(evt.timestamp, datetime)
        assert evt.timestamp.year == 2026
        assert evt.timestamp.month == 9

    def test_transaction_event_invalid_amount(self):
        """Monetary transaction amount must be strictly positive (amount > 0)."""
        with pytest.raises(ValidationError) as exc_info:
            TransactionEvent(
                event_id="evt_003",
                source_account="acc_alice",
                target_account="acc_bob",
                amount=0.0,  # Zero should be rejected
            )
        assert "greater than 0" in str(exc_info.value)

        with pytest.raises(ValidationError) as exc_info_neg:
            TransactionEvent(
                event_id="evt_004",
                source_account="acc_alice",
                target_account="acc_bob",
                amount=-500.0,  # Negative should be rejected
            )
        assert "greater than 0" in str(exc_info_neg.value)

    def test_transaction_event_empty_accounts(self):
        """Source and target accounts cannot be empty strings."""
        with pytest.raises(ValidationError):
            TransactionEvent(
                event_id="evt_005",
                source_account="",
                target_account="acc_bob",
                amount=100.0,
            )

        with pytest.raises(ValidationError):
            TransactionEvent(
                event_id="evt_006",
                source_account="acc_alice",
                target_account="",
                amount=100.0,
            )

    def test_device_login_event_valid(self):
        """Verifies DeviceLoginEvent construction and field validations."""
        login = DeviceLoginEvent(
            event_id="log_001",
            account_id="acc_alice",
            device_id="dev_hardware_99",
            ip_address="192.168.1.1",
            os_version="Android 14",
            connection_type="5G",
        )
        assert login.event_id == "log_001"
        assert login.account_id == "acc_alice"
        assert login.device_id == "dev_hardware_99"
        assert login.connection_type == "5G"
        assert isinstance(login.timestamp, datetime)


# ============================================================================
# 2. Graph Ontology & Topological Feature Metrics Tests
# ============================================================================

class TestGraphSchemas:
    """Tests for node types, edge types, and topology feature vectors."""

    def test_node_types_and_edge_types(self):
        """Verifies ontology consistency with heterogeneous graph specification."""
        assert NodeType.User == "User"
        assert NodeType.Account == "Account"
        assert NodeType.Device == "Device"
        assert NodeType.Merchant == "Merchant"
        assert NodeType.IPAddress == "IPAddress"

        assert EdgeType.TRANSACTED_TO == "TRANSACTED_TO"
        assert EdgeType.LOGGED_IN_FROM == "LOGGED_IN_FROM"
        assert EdgeType.ASSOCIATED_IP == "ASSOCIATED_IP"
        assert EdgeType.OWNS_ACCOUNT == "OWNS_ACCOUNT"

    def test_graph_topology_metrics_defaults(self):
        """Verifies GraphTopologyMetrics defaults produce safe initial states."""
        metrics = GraphTopologyMetrics(account_id="acc_001")
        assert metrics.account_id == "acc_001"
        assert metrics.in_degree_1h == 0
        assert metrics.out_degree_1h == 0
        assert metrics.pagerank_score == 0.0
        assert metrics.community_size == 1
        assert metrics.cyclic_motifs_detected == 0
        assert metrics.cycle_shortest_length is None
        assert metrics.is_supernode is False

    def test_graph_topology_metrics_full_values(self):
        """Verifies instantiation with comprehensive topological values."""
        metrics = GraphTopologyMetrics(
            account_id="acc_992144",
            in_degree_1h=14,
            out_degree_1h=2,
            in_out_ratio=7.0,
            pagerank_score=0.8941,
            betweenness_centrality=0.0412,
            community_id=42,
            community_size=18,
            community_risk_density=0.778,
            cyclic_motifs_detected=2,
            cycle_shortest_length=3,
            shared_device_accounts=7,
            is_supernode=False,
        )
        assert metrics.account_id == "acc_992144"
        assert metrics.pagerank_score == 0.8941
        assert metrics.cycle_shortest_length == 3
        assert metrics.shared_device_accounts == 7

    def test_graph_topology_metrics_bounds_validation(self):
        """Verifies boundary constraints on probabilities and centrality scores."""
        # PageRank > 1.0 should fail
        with pytest.raises(ValidationError):
            GraphTopologyMetrics(account_id="acc_001", pagerank_score=1.5)

        # Betweenness < 0.0 should fail
        with pytest.raises(ValidationError):
            GraphTopologyMetrics(account_id="acc_001", betweenness_centrality=-0.1)

        # Community risk density > 1.0 should fail
        with pytest.raises(ValidationError):
            GraphTopologyMetrics(account_id="acc_001", community_risk_density=1.2)

        # Negative degrees should fail
        with pytest.raises(ValidationError):
            GraphTopologyMetrics(account_id="acc_001", in_degree_1h=-1)

        # Cycle shortest length must be within [2, 4]
        with pytest.raises(ValidationError):
            GraphTopologyMetrics(account_id="acc_001", cycle_shortest_length=1)

        with pytest.raises(ValidationError):
            GraphTopologyMetrics(account_id="acc_001", cycle_shortest_length=5)


# ============================================================================
# 3. Laya State Synthesizer Schemas Tests
# ============================================================================

class TestStateSchemas:
    """Tests for synthesized state payload, serialization, and token budgets."""

    def test_laya_state_payload_compact_json(self):
        """Verifies deterministic compact JSON generation without unnecessary whitespace."""
        payload = LayaStatePayload(
            account="acc_992144",
            topology=TopologyStateSummary(
                pagerank=0.894,
                community_id=42,
                community_risk_density=0.78,
                cycles_detected=2,
                cycle_pattern="acc_992144 -> acc_11201 -> acc_44019 -> acc_992144",
                shared_device_count=7,
            ),
            behavior=BehaviorStateSummary(
                velocity_spike_multiplier=5.2,
                in_out_flow_asymmetry=7.0,
                avg_hop_latency_sec=42.0,
            ),
            alert="High velocity burst with potential circular flow",
        )

        compact_json = payload.to_compact_json()

        # Must not contain whitespace indentation
        assert "\n" not in compact_json
        assert ": " not in compact_json  # Should use ':' without space
        assert ", " not in compact_json  # Should use ',' without space

        # Must parse cleanly back to identical JSON dict
        parsed = json.loads(compact_json)
        assert parsed["account"] == "acc_992144"
        assert parsed["topology"]["pagerank"] == 0.894
        assert parsed["topology"]["community_id"] == 42
        assert parsed["behavior"]["velocity_spike_multiplier"] == 5.2

    def test_laya_state_payload_token_limit_invariant(self):
        """Verifies state serialization remains strictly within the <= 350 token budget."""
        payload = LayaStatePayload(
            account="acc_992144@okaxis",
            topology=TopologyStateSummary(
                pagerank=0.8941,
                community_id=42,
                community_risk_density=0.778,
                cycles_detected=3,
                cycle_pattern="acc_992144 -> acc_11201 -> acc_44019 -> acc_992144",
                shared_device_count=7,
            ),
            behavior=BehaviorStateSummary(
                velocity_spike_multiplier=5.2,
                in_out_flow_asymmetry=7.0,
                avg_hop_latency_sec=42.5,
            ),
            alert="Active member of circular money laundering ring or massive shared device cluster.",
        )

        token_estimate = payload.estimate_token_count()
        # Strictly enforce <= 350 tokens budget
        assert token_estimate <= 350, f"Token estimate {token_estimate} exceeded 350 token SLA limit"
        assert token_estimate < 150, f"Expected concise payload (<150 tokens), got {token_estimate} tokens"

    def test_laya_state_payload_determinism(self):
        """Verifies identical inputs serialize to byte-for-byte identical strings."""
        payload1 = LayaStatePayload(
            account="acc_test",
            topology=TopologyStateSummary(
                pagerank=0.5,
                community_id=1,
                community_risk_density=0.2,
            ),
        )
        payload2 = LayaStatePayload(
            account="acc_test",
            topology=TopologyStateSummary(
                pagerank=0.5,
                community_id=1,
                community_risk_density=0.2,
            ),
        )
        assert payload1.to_compact_json() == payload2.to_compact_json()


# ============================================================================
# 4. Decision & Audit Trail Schemas Tests
# ============================================================================

class TestDecisionSchemas:
    """Tests for decision heads, routing enums, and audit record models."""

    def test_risk_category_and_routing_action_enums(self):
        """Verifies all risk tiers and operational routing actions."""
        assert RiskCategory.Low.value == "Low"
        assert RiskCategory.Medium.value == "Medium"
        assert RiskCategory.High.value == "High"
        assert RiskCategory.Critical.value == "Critical"

        assert RoutingAction.AUTO_APPROVE.value == "AUTO_APPROVE"
        assert RoutingAction.STEP_UP_2FA.value == "STEP_UP_2FA"
        assert RoutingAction.PRIORITY_ANALYST_QUEUE.value == "PRIORITY_ANALYST_QUEUE"
        assert RoutingAction.INSTANT_PROVISIONAL_FREEZE.value == "INSTANT_PROVISIONAL_FREEZE"

    def test_decision_result_model(self):
        """Verifies DecisionResult instantiation and serialization."""
        res = DecisionResult(
            account_id="acc_992144",
            risk_category=RiskCategory.Critical,
            urgency_score=4.8,
            freeze_account=True,
            probabilities={"Low": 0.01, "Medium": 0.04, "High": 0.15, "Critical": 0.80},
            routing_action=RoutingAction.INSTANT_PROVISIONAL_FREEZE,
            latency_breakdown_ms={"graph_ms": 11.2, "laya_ms": 18.5, "total_ms": 30.1},
        )
        assert res.risk_category == RiskCategory.Critical
        assert res.freeze_account is True
        assert res.urgency_score == 4.8
        assert res.routing_action == RoutingAction.INSTANT_PROVISIONAL_FREEZE
        assert res.latency_breakdown_ms["total_ms"] == 30.1

    def test_audit_record_model(self):
        """Verifies immutable AuditRecord creation with auto-generated UUID and UTC timestamp."""
        rec = AuditRecord(
            account_id="acc_992144",
            event_id="evt_001",
            decision=RiskCategory.Critical,
            urgency_score=4.8,
            probabilities={"Low": 0.01, "Critical": 0.80},
            routing_action=RoutingAction.INSTANT_PROVISIONAL_FREEZE,
            freeze_account=True,
            latency_ms=29.8,
            flagged_for_sar=True,
        )
        assert rec.record_id is not None
        assert len(rec.record_id) > 10
        assert rec.flagged_for_sar is True
        assert rec.freeze_account is True
        assert isinstance(rec.created_at, datetime)

    @pytest.mark.skipif(not HAS_LAYA, reason="Laya SDK not installed in environment")
    def test_laya_structured_questions_compilation(self):
        """
        Direct SDK Verification:
        Verifies LayaTriageDecision compiles directly into Laya's native
        non-autoregressive typed heads (choice, score, noul) via laya.structured.
        """
        questions = questions_from_pydantic(LayaTriageDecision)
        assert "fraud_risk_triage" in questions
        assert questions["fraud_risk_triage"]["type"] == "choice"
        assert set(questions["fraud_risk_triage"]["criteria"].keys()) == {"Low", "Medium", "High", "Critical"}

        assert "manual_review_urgency" in questions
        assert questions["manual_review_urgency"]["type"] == "score"
        assert questions["manual_review_urgency"]["criteria"] == ["1", "2", "3", "4", "5"]

        assert "freeze_account" in questions
        assert questions["freeze_account"]["type"] == "noul"
