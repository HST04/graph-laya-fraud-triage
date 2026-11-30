r"""
tests/test_pipeline_e2e.py
End-to-End Integration Test Suite for Slice 7: Compiled Triage Pipeline & Telemetry.

Operational Purpose:
    Validates the end-to-end orchestration across Slices 1 through 6:
      1. Streaming ingestion into DynamicGraphEngine.
      2. 2-hop topological feature extraction, temporal cycle mining, and centrality (<15ms SLA).
      3. Topological state synthesis (<= 350 tokens).
      4. Laya Decision Engine evaluation (ModernBERT non-autoregressive heads).
      5. Calibrated policy routing (AUTO_APPROVE, STEP_UP_2FA, PRIORITY_QUEUE, INSTANT_FREEZE).
      6. Immutable SQLite audit trail persistence and regulatory SAR filing.
      7. Millisecond telemetry decomposition:
         $$t_{\text{total}} = t_{\text{graph}} + t_{\text{synth}} + t_{\text{laya}} + t_{\text{routing}} + t_{\text{audit}}$$
"""

from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock
import pytest

from src.schemas.events import PaymentRail, TransactionEvent
from src.schemas.graph import GraphTopologyMetrics, NodeType
from src.schemas.decision import (
    AuditRecord,
    DecisionResult,
    RiskCategory,
    RoutingAction,
)
from src.graph.engine import DynamicGraphEngine
from src.features.extractor import FeatureExtractor
from src.features.synthesizer import StateSynthesizer
from src.decision.engine import LayaDecisionEngine
from src.routing.router import PolicyRouter, FIXED_THRESHOLDS
from src.storage.audit_db import AuditDatabase, SARSeverity, SARStatus
from src.pipeline import (
    GraphLayaTriagePipeline,
    PipelineBatchResult,
    PipelineTelemetry,
    PipelineTriageResult,
)


@pytest.fixture
def base_pipeline() -> GraphLayaTriagePipeline:
    """Provides a cleanly initialized pipeline with in-memory SQLite store."""
    return GraphLayaTriagePipeline(
        in_memory_db=True,
        graph_sla_target_ms=15.0,
        e2e_sla_target_ms=40.0,
    )


@pytest.fixture
def mock_laya_router() -> MagicMock:
    """Provides a controllable mock router for simulating deterministic Laya responses."""
    mock = MagicMock()
    return mock


# =============================================================================
# 1. Pipeline Initialization Tests
# =============================================================================

class TestPipelineInitialization:
    """Verifies pipeline instantiation, component assembly, and SLA defaults."""

    def test_default_initialization(self, base_pipeline: GraphLayaTriagePipeline):
        """Verifies pipeline constructs all required modular components."""
        assert isinstance(base_pipeline.graph_engine, DynamicGraphEngine)
        assert isinstance(base_pipeline.feature_extractor, FeatureExtractor)
        assert isinstance(base_pipeline.state_synthesizer, StateSynthesizer)
        assert isinstance(base_pipeline.decision_engine, LayaDecisionEngine)
        assert isinstance(base_pipeline.policy_router, PolicyRouter)
        assert isinstance(base_pipeline.audit_db, AuditDatabase)
        assert base_pipeline.graph_sla_target_ms == 15.0
        assert base_pipeline.e2e_sla_target_ms == 40.0

    def test_custom_components_injection(self):
        """Verifies dependency injection of pre-configured components."""
        engine = DynamicGraphEngine(default_ttl_seconds=7200.0)
        router = PolicyRouter()
        db = AuditDatabase(in_memory=True)

        pipeline = GraphLayaTriagePipeline(
            graph_engine=engine,
            policy_router=router,
            audit_db=db,
            graph_sla_target_ms=20.0,
            e2e_sla_target_ms=50.0,
        )

        assert pipeline.graph_engine is engine
        assert pipeline.policy_router is router
        assert pipeline.audit_db is db
        assert pipeline.graph_sla_target_ms == 20.0
        assert pipeline.e2e_sla_target_ms == 50.0


# =============================================================================
# 2. Ingestion Integration Tests
# =============================================================================

class TestStreamingIngestion:
    """Verifies ingestion of transactions into the internal dynamic graph."""

    def test_ingest_typed_transaction(self, base_pipeline: GraphLayaTriagePipeline):
        """Tests ingestion of strongly-typed TransactionEvent."""
        now = datetime.now(timezone.utc)
        evt = TransactionEvent(
            event_id="evt_001",
            source_account="ACC_SRC_1",
            target_account="ACC_DST_1",
            amount=5000.0,
            payment_rail=PaymentRail.UPI,
            device_id="DEV_PHONE_1",
            timestamp=now,
        )

        base_pipeline.ingest_transaction(evt)

        # Verify nodes and edges created in graph engine
        graph = base_pipeline.graph_engine.graph
        assert "ACC_SRC_1" in graph
        assert "ACC_DST_1" in graph
        assert "DEV_PHONE_1" in graph
        assert graph.has_edge("ACC_SRC_1", "ACC_DST_1")
        assert graph.has_edge("ACC_SRC_1", "DEV_PHONE_1")

    def test_ingest_dictionary_event(self, base_pipeline: GraphLayaTriagePipeline):
        """Tests ingestion of raw JSON-compatible dictionary."""
        evt_dict = {
            "event_id": "evt_002",
            "source_account": "ACC_ALPHA",
            "target_account": "ACC_BETA",
            "amount": 12500.50,
            "payment_rail": "IMPS",
            "device_id": "DEV_LAPTOP_9",
            "timestamp": "2026-10-10T08:00:00Z",
        }

        base_pipeline.ingest_transaction(evt_dict)
        graph = base_pipeline.graph_engine.graph
        assert "ACC_ALPHA" in graph
        assert "ACC_BETA" in graph
        assert graph.has_edge("ACC_ALPHA", "ACC_BETA")

    def test_ingest_batch(self, base_pipeline: GraphLayaTriagePipeline):
        """Tests batch ingestion of multiple events."""
        events = [
            {
                "event_id": f"evt_{i}",
                "source_account": f"ACC_{i}",
                "target_account": f"ACC_{i+1}",
                "amount": float(100 * i),
                "device_id": f"DEV_{i}",
                "timestamp": "2026-10-10T08:15:00Z",
            }
            for i in range(1, 6)
        ]

        count = base_pipeline.ingest_batch(events)
        assert count == 5
        assert base_pipeline.graph_engine.graph.number_of_nodes() >= 10


# =============================================================================
# 3. End-to-End Triage & Policy Routing Scenarios
# =============================================================================

class TestEndToEndTriage:
    """Validates complete triage flow across legitimate, ambiguous, and fraud ring profiles."""

    def test_triage_cold_start_account(self, base_pipeline: GraphLayaTriagePipeline, mock_laya_router: MagicMock):
        """Verifies cold-start account with zero graph history is handled without errors."""
        mock_laya_router.predict.return_value = {
            "answers": {
                "triage_category": {
                    "choice": "Low",
                    "probabilities": {"Low": 0.95, "Medium": 0.03, "High": 0.01, "Critical": 0.01},
                },
                "urgency_score": {"score": 0.1},
                "freeze_account": {"noul": 0.01},
            }
        }
        base_pipeline.decision_engine = LayaDecisionEngine(router=mock_laya_router)

        result = base_pipeline.triage_account("ACC_COLD_START_999")

        assert isinstance(result, PipelineTriageResult)
        assert result.account_id == "ACC_COLD_START_999"
        assert result.decision == RiskCategory.Low
        assert result.routing_action == RoutingAction.AUTO_APPROVE
        assert result.freeze_account is False
        assert result.graph_metrics.cyclic_motifs_detected == 0
        assert result.sar_filing_id is None
        assert result.record_id is not None

    def test_triage_circular_fraud_ring_critical(self, base_pipeline: GraphLayaTriagePipeline, mock_laya_router: MagicMock):
        """
        Validates detection of a 3-hop circular ring: A -> B -> C -> A on a shared emulator.
        Mandates INSTANT_PROVISIONAL_FREEZE and regulatory SAR filing.
        """
        now = datetime.now(timezone.utc)
        shared_dev = "DEV_EMULATOR_RING"

        # Ingest circular flow
        for src, dst in [("ACC_MULE_1", "ACC_MULE_2"), ("ACC_MULE_2", "ACC_MULE_3"), ("ACC_MULE_3", "ACC_MULE_1")]:
            base_pipeline.ingest_transaction({
                "event_id": f"evt_{src}_{dst}",
                "source_account": src,
                "target_account": dst,
                "amount": 49000.0,
                "device_id": shared_dev,
                "timestamp": now.isoformat(),
            })

        # Inject mock router returning Critical decision
        mock_laya_router.predict.return_value = {
            "answers": {
                "triage_category": {
                    "choice": "Critical",
                    "probabilities": {"Low": 0.01, "Medium": 0.02, "High": 0.12, "Critical": 0.85},
                },
                "urgency_score": {"score": 3.8},  # 4.8 / 5.0
                "freeze_account": {"noul": 0.92},
            }
        }
        base_pipeline.decision_engine = LayaDecisionEngine(router=mock_laya_router)

        result = base_pipeline.triage_account(
            account_id="ACC_MULE_1",
            event_id="evt_ACC_MULE_3_ACC_MULE_1",
            save_audit=True,
        )

        assert result.decision == RiskCategory.Critical
        assert result.routing_action == RoutingAction.INSTANT_PROVISIONAL_FREEZE
        assert result.freeze_account is True
        assert result.matched_rule in ("RULE_EXPLICIT_FREEZE_HEAD", "RULE_CRITICAL_PROB_THRESHOLD")
        assert result.graph_metrics.cyclic_motifs_detected >= 1

        # Must have created and persisted a SAR filing in SQLite
        assert result.sar_filing_id is not None
        sar = base_pipeline.audit_db.get_sar_filing(result.sar_filing_id)
        assert sar is not None
        assert sar.account_id == "ACC_MULE_1"
        assert sar.severity == SARSeverity.CRITICAL
        assert sar.status == SARStatus.PENDING_REVIEW

    def test_triage_step_up_2fa_for_medium_risk(self, base_pipeline: GraphLayaTriagePipeline, mock_laya_router: MagicMock):
        """Validates that P(Medium) >= 0.50 triggers STEP_UP_2FA without flagging SAR."""
        mock_laya_router.predict.return_value = {
            "answers": {
                "triage_category": {
                    "choice": "Medium",
                    "probabilities": {"Low": 0.20, "Medium": 0.65, "High": 0.10, "Critical": 0.05},
                },
                "urgency_score": {"score": 1.2},
                "freeze_account": {"noul": 0.08},
            }
        }
        base_pipeline.decision_engine = LayaDecisionEngine(router=mock_laya_router)

        result = base_pipeline.triage_account("ACC_SUSPICIOUS_LOGIN")

        assert result.decision == RiskCategory.Medium
        assert result.routing_action == RoutingAction.STEP_UP_2FA
        assert result.matched_rule == "RULE_MEDIUM_PROB_THRESHOLD"
        assert result.sar_filing_id is None

    def test_triage_priority_analyst_queue_for_high_risk(self, base_pipeline: GraphLayaTriagePipeline, mock_laya_router: MagicMock):
        """Validates that P(High) >= 0.60 triggers PRIORITY_ANALYST_QUEUE."""
        mock_laya_router.predict.return_value = {
            "answers": {
                "triage_category": {
                    "choice": "High",
                    "probabilities": {"Low": 0.05, "Medium": 0.15, "High": 0.75, "Critical": 0.05},
                },
                "urgency_score": {"score": 2.2},
                "freeze_account": {"noul": 0.15},
            }
        }
        base_pipeline.decision_engine = LayaDecisionEngine(router=mock_laya_router)

        result = base_pipeline.triage_account("ACC_HIGH_RISK_MULE")

        assert result.decision == RiskCategory.High
        assert result.routing_action == RoutingAction.PRIORITY_ANALYST_QUEUE
        assert result.matched_rule == "RULE_HIGH_PROB_THRESHOLD"


# =============================================================================
# 4. Telemetry Decomposition & SLA Tests
# =============================================================================

class TestTelemetryDecomposition:
    """Validates mathematical latency decomposition and SLA compliance tracking."""

    def test_telemetry_fields_and_invariant(self, base_pipeline: GraphLayaTriagePipeline, mock_laya_router: MagicMock):
        """
        Validates:
            t_total = t_graph + t_synth + t_laya + t_routing + t_audit (approximately, plus overhead)
        """
        mock_laya_router.predict.return_value = {
            "answers": {
                "triage_category": {
                    "choice": "Low",
                    "probabilities": {"Low": 0.95, "Medium": 0.03, "High": 0.01, "Critical": 0.01},
                },
                "urgency_score": {"score": 0.0},
                "freeze_account": {"noul": 0.0},
            }
        }
        base_pipeline.decision_engine = LayaDecisionEngine(router=mock_laya_router)

        result = base_pipeline.triage_account("ACC_TELEMETRY_CHECK")
        tel = result.telemetry

        assert isinstance(tel, PipelineTelemetry)
        assert tel.graph_extraction_ms >= 0.0
        assert tel.state_synthesis_ms >= 0.0
        assert tel.laya_decision_ms >= 0.0
        assert tel.policy_routing_ms >= 0.0
        assert tel.audit_storage_ms >= 0.0
        assert tel.total_e2e_ms >= 0.0

        # Total latency must encompass the sum of the major stages
        sum_components = (
            tel.graph_extraction_ms
            + tel.state_synthesis_ms
            + tel.laya_decision_ms
            + tel.policy_routing_ms
            + tel.audit_storage_ms
        )
        assert tel.total_e2e_ms >= (sum_components * 0.9)

    def test_telemetry_summary_aggregation(self, base_pipeline: GraphLayaTriagePipeline, mock_laya_router: MagicMock):
        """Verifies get_telemetry_summary computes percentiles and component breakdowns."""
        mock_laya_router.predict.return_value = {
            "answers": {
                "triage_category": {
                    "choice": "Low",
                    "probabilities": {"Low": 0.95, "Medium": 0.03, "High": 0.01, "Critical": 0.01},
                },
                "urgency_score": {"score": 0.0},
                "freeze_account": {"noul": 0.0},
            }
        }
        base_pipeline.decision_engine = LayaDecisionEngine(router=mock_laya_router)

        # Execute 5 triage runs
        for i in range(5):
            base_pipeline.triage_account(f"ACC_BENCH_{i}")

        summary = base_pipeline.get_telemetry_summary()
        assert summary["total_triage_count"] == 5
        assert "e2e_percentiles_ms" in summary
        assert "p50" in summary["e2e_percentiles_ms"]
        assert "p95" in summary["e2e_percentiles_ms"]
        assert "mean_components_ms" in summary
        assert "graph_extraction" in summary["mean_components_ms"]


# =============================================================================
# 5. Audit Persistence Tests
# =============================================================================

class TestAuditPersistence:
    """Validates immutable SQLite persistence and optional audit suppression."""

    def test_audit_persisted_in_sqlite(self, base_pipeline: GraphLayaTriagePipeline, mock_laya_router: MagicMock):
        """Verifies audit record and full prompt trace are safely persisted."""
        mock_laya_router.predict.return_value = {
            "answers": {
                "triage_category": {
                    "choice": "Low",
                    "probabilities": {"Low": 0.92, "Medium": 0.05, "High": 0.02, "Critical": 0.01},
                },
                "urgency_score": {"score": 0.2},
                "freeze_account": {"noul": 0.03},
            }
        }
        base_pipeline.decision_engine = LayaDecisionEngine(router=mock_laya_router)

        res = base_pipeline.triage_account("ACC_AUDIT_VERIFY", event_id="evt_audit_100")

        assert res.record_id is not None
        record = base_pipeline.audit_db.get_audit_record(res.record_id)
        assert record is not None
        assert record.account_id == "ACC_AUDIT_VERIFY"
        assert record.event_id == "evt_audit_100"
        assert record.decision == RiskCategory.Low

        # Full audit lookup with prompt
        full_rec = base_pipeline.audit_db.get_audit_record_full(res.record_id)
        assert full_rec is not None
        assert full_rec["state_prompt"] is not None
        assert "ACC_AUDIT_VERIFY" in full_rec["state_prompt"]

    def test_triage_without_audit(self, base_pipeline: GraphLayaTriagePipeline, mock_laya_router: MagicMock):
        """Verifies save_audit=False suppresses database write for ephemeral checks."""
        mock_laya_router.predict.return_value = {
            "answers": {
                "triage_category": {
                    "choice": "Low",
                    "probabilities": {"Low": 0.95, "Medium": 0.03, "High": 0.01, "Critical": 0.01},
                },
                "urgency_score": {"score": 0.0},
                "freeze_account": {"noul": 0.0},
            }
        }
        base_pipeline.decision_engine = LayaDecisionEngine(router=mock_laya_router)

        initial_count = base_pipeline.audit_db.count_records()
        res = base_pipeline.triage_account("ACC_EPHEMERAL", save_audit=False)

        assert res.record_id is None
        assert res.sar_filing_id is None
        assert base_pipeline.audit_db.count_records() == initial_count


# =============================================================================
# 6. Batch Triage & Subgraph Tests
# =============================================================================

class TestBatchAndSubgraph:
    """Validates batch triage routines and subgraph visualization endpoints."""

    def test_batch_triage_flow(self, base_pipeline: GraphLayaTriagePipeline, mock_laya_router: MagicMock):
        """Verifies batch evaluation across multiple accounts with summary metrics."""
        mock_laya_router.predict.return_value = {
            "answers": {
                "triage_category": {
                    "choice": "Low",
                    "probabilities": {"Low": 0.94, "Medium": 0.04, "High": 0.01, "Critical": 0.01},
                },
                "urgency_score": {"score": 0.1},
                "freeze_account": {"noul": 0.01},
            }
        }
        base_pipeline.decision_engine = LayaDecisionEngine(router=mock_laya_router)

        account_ids = [f"ACC_BATCH_{i}" for i in range(4)]
        batch_res: PipelineBatchResult = base_pipeline.triage_batch(account_ids=account_ids)

        assert len(batch_res.results) == 4
        assert [r.account_id for r in batch_res.results] == account_ids
        assert batch_res.total_batch_ms >= 0.0
        assert batch_res.avg_latency_ms >= 0.0

    def test_get_subgraph_visualization_data(self, base_pipeline: GraphLayaTriagePipeline):
        """Verifies 2-hop ego subgraph extraction for visualization and UI."""
        base_pipeline.ingest_transaction({
            "event_id": "evt_vis_1",
            "source_account": "ACC_CENTER",
            "target_account": "ACC_NEIGHBOR_1",
            "amount": 2500.0,
            "device_id": "DEV_CENTER",
            "timestamp": "2026-10-10T08:30:00Z",
        })

        subgraph_data = base_pipeline.get_subgraph_visualization_data("ACC_CENTER", radius=2)
        assert subgraph_data["account_id"] == "ACC_CENTER"
        assert subgraph_data["node_count"] >= 3
        assert subgraph_data["edge_count"] >= 2

        # Check focal node marking
        focal_nodes = [n for n in subgraph_data["nodes"] if n["is_focal"]]
        assert len(focal_nodes) == 1
        assert focal_nodes[0]["id"] == "ACC_CENTER"
