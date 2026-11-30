r"""
tests/test_dashboard.py
Unit & Integration Test Suite for Slice 9: Interactive Streamlit Dashboard.

Operational Purpose:
    Validates all modular components of the fraud triage dashboard:
      1. Configuration tokens, color schemes, and SLA thresholds (`src/dashboard/config.py`).
      2. PyVis interactive ego-graph visualizer, Louvain community coloring, and cycle edge highlighting (`src/dashboard/visualizer.py`).
      3. Dashboard data service layer, triage execution, and SAR disposition management (`src/dashboard/service.py`).
      4. Ground-truth active learning resolution workflow.
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock
import networkx as nx
import pytest

from src.dashboard.config import (
    COMMUNITY_PALETTE,
    CYCLE_EDGE_COLOR,
    E2E_SLA_TARGET_MS,
    FOCAL_NODE_COLOR,
    GRAPH_SLA_TARGET_MS,
    NODE_COLOR_MAP,
    RISK_COLOR_MAP,
    ROUTING_ACTION_COLOR_MAP,
)
from src.dashboard.service import DashboardService
from src.dashboard.visualizer import EgoGraphVisualizer
from src.graph.engine import DynamicGraphEngine
from src.pipeline import GraphLayaTriagePipeline, PipelineTelemetry, PipelineTriageResult
from src.schemas.decision import RiskCategory, RoutingAction
from src.schemas.events import PaymentRail, TransactionEvent
from src.schemas.graph import GraphTopologyMetrics, NodeType
from src.storage.audit_db import AuditDatabase, SARSeverity, SARStatus


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def sample_ego_digraph() -> nx.DiGraph:
    r"""
    Creates a small 2-hop directed graph with a laundering cycle A -> B -> C -> A.
    """
    g = nx.DiGraph()
    # Add accounts
    g.add_node("ACC_A", node_type="Account", is_prior_flagged=False)
    g.add_node("ACC_B", node_type="Account", is_prior_flagged=False)
    g.add_node("ACC_C", node_type="Account", is_prior_flagged=True)
    g.add_node("DEV_1", node_type="Device")

    # Add cycle edges: A -> B -> C -> A
    g.add_edge("ACC_A", "ACC_B", edge_type="TRANSACTED_TO", amount=50000.0, timestamp=datetime.now(timezone.utc).isoformat())
    g.add_edge("ACC_B", "ACC_C", edge_type="TRANSACTED_TO", amount=49500.0, timestamp=datetime.now(timezone.utc).isoformat())
    g.add_edge("ACC_C", "ACC_A", edge_type="TRANSACTED_TO", amount=49000.0, timestamp=datetime.now(timezone.utc).isoformat())

    # Add device association
    g.add_edge("ACC_A", "DEV_1", edge_type="LOGGED_IN_FROM", timestamp=datetime.now(timezone.utc).isoformat())

    return g


@pytest.fixture
def test_dashboard_service(tmp_path) -> DashboardService:
    r"""
    Initializes DashboardService with an isolated temporary SQLite DB and seeded graph.
    """
    db_file = str(tmp_path / "test_audit.db")
    engine = DynamicGraphEngine()
    audit_db = AuditDatabase(db_path=db_file)

    pipeline = GraphLayaTriagePipeline(
        graph_engine=engine,
        audit_db=audit_db,
        in_memory_db=False,
        db_path=db_file,
    )
    mock_router = MagicMock()
    mock_router.predict.return_value = {
        "answers": {
            "triage_category": {
                "choice": "Medium",
                "probabilities": {"Low": 0.20, "Medium": 0.65, "High": 0.10, "Critical": 0.05},
            },
            "urgency_score": {"score": 2.5},
            "freeze_account": {"noul": 0.15},
        }
    }
    from src.decision.engine import LayaDecisionEngine
    pipeline.decision_engine = LayaDecisionEngine(router=mock_router)

    # Ingest a small transaction
    event = TransactionEvent(
        event_id="evt_test_100",
        source_account="ACC_ALPHA",
        target_account="ACC_BETA",
        amount=12000.0,
        currency="INR",
        payment_rail=PaymentRail.UPI,
        timestamp=datetime.now(timezone.utc),
        device_id="DEV_X99",
    )
    pipeline.ingest_transaction(event)

    return DashboardService(
        pipeline=pipeline,
        db_path=db_file,
        auto_seed_sample_data=False,
    )


# =============================================================================
# 1. Dashboard Configuration Tests
# =============================================================================

class TestDashboardConfig:
    r"""Verifies visual design tokens, palettes, and SLA constants."""

    def test_sla_targets(self):
        assert GRAPH_SLA_TARGET_MS == 15.0
        assert E2E_SLA_TARGET_MS == 40.0

    def test_color_palettes_completeness(self):
        for risk in [RiskCategory.Low, RiskCategory.Medium, RiskCategory.High, RiskCategory.Critical]:
            assert risk.value in RISK_COLOR_MAP

        for action in RoutingAction:
            assert action.value in ROUTING_ACTION_COLOR_MAP

        for n_type in [NodeType.Account, NodeType.Device, NodeType.Merchant, NodeType.IPAddress, NodeType.User]:
            assert n_type.value in NODE_COLOR_MAP

        assert len(COMMUNITY_PALETTE) >= 10


# =============================================================================
# 2. PyVis Visualizer Tests
# =============================================================================

class TestEgoGraphVisualizer:
    r"""Verifies PyVis graph construction, tooltips, and cycle highlighting."""

    def test_visualizer_initialization(self):
        viz = EgoGraphVisualizer(height_px=600, bgcolor="#000000")
        assert viz.height_px == 600
        assert viz.bgcolor == "#000000"

    def test_extract_cycle_edges(self, sample_ego_digraph: nx.DiGraph):
        viz = EgoGraphVisualizer()
        cycle_edges = viz._extract_cycle_edges(sample_ego_digraph, "ACC_A")

        assert ("ACC_A", "ACC_B") in cycle_edges
        assert ("ACC_B", "ACC_C") in cycle_edges
        assert ("ACC_C", "ACC_A") in cycle_edges
        assert ("ACC_A", "DEV_1") not in cycle_edges

    def test_build_pyvis_network(self, sample_ego_digraph: nx.DiGraph):
        viz = EgoGraphVisualizer()
        net = viz.build_pyvis_network(
            subgraph=sample_ego_digraph,
            focal_account_id="ACC_A",
            color_by="community",
        )

        assert net is not None
        node_ids = [n["id"] for n in net.nodes]
        assert "ACC_A" in node_ids
        assert "ACC_B" in node_ids
        assert "DEV_1" in node_ids

        # Focal node has distinct color
        focal_node = next(n for n in net.nodes if n["id"] == "ACC_A")
        assert focal_node["color"]["background"] == FOCAL_NODE_COLOR

        # Check edge count
        assert len(net.edges) == 4

        # Cycle edges should have crimson color
        cycle_edge = next(e for e in net.edges if e["from"] == "ACC_A" and e["to"] == "ACC_B")
        assert cycle_edge["color"]["color"] == CYCLE_EDGE_COLOR

    def test_generate_html_str(self, sample_ego_digraph: nx.DiGraph):
        viz = EgoGraphVisualizer()
        html_str = viz.generate_html_str(
            subgraph=sample_ego_digraph,
            focal_account_id="ACC_A",
        )

        assert isinstance(html_str, str)
        assert len(html_str) > 0
        assert "ACC_A" in html_str
        assert "vis-network" in html_str or "network" in html_str.lower()


# =============================================================================
# 3. Dashboard Service Layer Tests
# =============================================================================

class TestDashboardService:
    r"""Verifies data provider operations, triage execution, and SAR updates."""

    def test_get_available_accounts(self, test_dashboard_service: DashboardService):
        accounts = test_dashboard_service.get_available_accounts()
        assert "ACC_ALPHA" in accounts
        assert "ACC_BETA" in accounts

    def test_get_ego_subgraph(self, test_dashboard_service: DashboardService):
        ego_g = test_dashboard_service.get_ego_subgraph("ACC_ALPHA", radius=2)
        assert isinstance(ego_g, nx.DiGraph)
        assert ego_g.has_node("ACC_ALPHA")
        assert ego_g.has_node("ACC_BETA")
        assert ego_g.has_node("DEV_X99")

    def test_triage_account(self, test_dashboard_service: DashboardService):
        result = test_dashboard_service.triage_account("ACC_ALPHA", save_audit=True)
        assert isinstance(result, PipelineTriageResult)
        assert result.account_id == "ACC_ALPHA"
        assert result.decision in RiskCategory
        assert result.routing_action in RoutingAction
        assert result.record_id is not None
        assert result.telemetry.total_e2e_ms >= 0.0

    def test_sar_queue_and_human_disposition(self, test_dashboard_service: DashboardService):
        # 1. Execute triage to generate an audit record
        triage_res = test_dashboard_service.triage_account("ACC_ALPHA", save_audit=True)
        rec_id = triage_res.record_id
        assert rec_id is not None

        # 2. Flag a SAR filing for this audit record
        sar = test_dashboard_service.audit_db.flag_sar(
            record_id=rec_id,
            reason="Suspected circular layering syndicate",
            severity=SARSeverity.CRITICAL,
        )

        # 2. Query SAR queue
        filings = test_dashboard_service.get_sar_filings(status=SARStatus.PENDING_REVIEW)
        assert any(f.filing_id == sar.filing_id for f in filings)

        # 3. Record investigator ground truth (Confirm Fraud -> FILED)
        success = test_dashboard_service.update_sar_disposition(
            filing_id=sar.filing_id,
            status=SARStatus.FILED,
            investigator_notes="Confirmed multi-hop circular laundering ring by compliance officer #42",
        )
        assert success is True

        # 4. Verify updated state
        updated_sar = test_dashboard_service.audit_db.get_sar_filing(sar.filing_id)
        assert updated_sar is not None
        assert updated_sar.status == SARStatus.FILED
        assert "compliance officer #42" in updated_sar.investigator_notes

    def test_get_system_telemetry(self, test_dashboard_service: DashboardService):
        telemetry = test_dashboard_service.get_system_telemetry()
        assert telemetry["graph_nodes"] >= 2
        assert telemetry["graph_edges"] >= 1
        assert telemetry["graph_sla_target_ms"] == 15.0
        assert telemetry["e2e_sla_target_ms"] == 40.0
