r"""
slice3/test_features.py
Unit Test Suite for Slice 3: Topological Feature Extractor & Cycle Mining.

Operational Purpose:
    Validates mathematical correctness, boundary behavior, and SLA telemetry for:
      1. Depth-bounded temporal cycle mining (k in {2, 3, 4}) over directed transactions.
      2. Directed PageRank, Betweenness centrality, and Louvain modularity clustering.
      3. Community risk density calculations.
      4. Unified FeatureExtractor coordination with DynamicGraphEngine.
"""

from datetime import datetime, timezone, timedelta
import pytest
import networkx as nx

from src.schemas.graph import NodeType, EdgeType, GraphTopologyMetrics
from src.schemas.events import TransactionEvent, PaymentRail
from src.graph.engine import DynamicGraphEngine

from src.features.cycles import (
    DetectedCycle,
    CycleMiningResult,
    find_temporal_cycles,
)
from src.features.centrality import (
    CentralityMetrics,
    compute_pagerank,
    compute_betweenness,
    compute_louvain_communities,
    compute_community_risk_density,
    compute_centrality_and_community,
)
from src.features.extractor import (
    FeatureExtractor,
    FeatureExtractionTelemetry,
    FeatureExtractionResult,
)


# =============================================================================
# 1. Temporal Cycle Mining Unit Tests
# =============================================================================

class TestCycleMining:
    r"""Validates depth-bounded temporal DFS cycle detection algorithms."""

    def test_2_hop_reciprocal_cycle(self) -> None:
        """Tests detection of 2-hop reciprocal transfer cycle (A <-> B)."""
        G = nx.DiGraph()
        t0 = datetime(2026, 9, 29, 10, 0, 0, tzinfo=timezone.utc)
        G.add_edge("A", "B", edge_type=EdgeType.TRANSACTED_TO.value, timestamp=t0, amount=5000.0)
        G.add_edge("B", "A", edge_type=EdgeType.TRANSACTED_TO.value, timestamp=t0 + timedelta(minutes=5), amount=4900.0)

        result = find_temporal_cycles(G, target_account="A", min_depth=2, max_depth=4)
        assert result.cycle_count == 1
        assert result.shortest_length == 2
        cycle = result.cycles[0]
        assert cycle.nodes == ["A", "B", "A"]
        assert cycle.length == 2
        assert cycle.duration_seconds == 300.0
        assert cycle.total_amount == 9900.0
        assert "A -> B -> A (within 5m)" in cycle.pattern_description

    def test_3_hop_circular_laundering_ring(self) -> None:
        """Tests 3-hop circular ring (A -> B -> C -> A) within 18 minutes."""
        G = nx.DiGraph()
        t0 = datetime(2026, 9, 29, 12, 0, 0, tzinfo=timezone.utc)
        G.add_edge("A", "B", edge_type=EdgeType.TRANSACTED_TO.value, timestamp=t0, amount=10000.0)
        G.add_edge("B", "C", edge_type=EdgeType.TRANSACTED_TO.value, timestamp=t0 + timedelta(minutes=7), amount=9800.0)
        G.add_edge("C", "A", edge_type=EdgeType.TRANSACTED_TO.value, timestamp=t0 + timedelta(minutes=18), amount=9500.0)

        result = find_temporal_cycles(G, target_account="A")
        assert result.cycle_count == 1
        assert result.shortest_length == 3
        cycle = result.cycles[0]
        assert cycle.nodes == ["A", "B", "C", "A"]
        assert cycle.duration_seconds == 1080.0
        assert cycle.total_amount == 29300.0
        assert cycle.pattern_description == "A -> B -> C -> A (within 18m)"

    def test_4_hop_circular_laundering_ring(self) -> None:
        """Tests 4-hop circular ring (A -> B -> C -> D -> A)."""
        G = nx.DiGraph()
        t0 = datetime(2026, 9, 29, 12, 0, 0, tzinfo=timezone.utc)
        G.add_edge("A", "B", edge_type=EdgeType.TRANSACTED_TO.value, timestamp=t0)
        G.add_edge("B", "C", edge_type=EdgeType.TRANSACTED_TO.value, timestamp=t0 + timedelta(minutes=5))
        G.add_edge("C", "D", edge_type=EdgeType.TRANSACTED_TO.value, timestamp=t0 + timedelta(minutes=10))
        G.add_edge("D", "A", edge_type=EdgeType.TRANSACTED_TO.value, timestamp=t0 + timedelta(minutes=15))

        result = find_temporal_cycles(G, target_account="A", max_depth=4)
        assert result.cycle_count == 1
        assert result.shortest_length == 4
        assert result.cycles[0].nodes == ["A", "B", "C", "D", "A"]

    def test_5_hop_cycle_exceeds_depth_bound(self) -> None:
        """Tests that 5-hop ring (k=5) is ignored when max_depth=4."""
        G = nx.DiGraph()
        t0 = datetime(2026, 9, 29, 12, 0, 0, tzinfo=timezone.utc)
        nodes = ["A", "B", "C", "D", "E"]
        for i in range(len(nodes)):
            src = nodes[i]
            tgt = nodes[(i + 1) % len(nodes)]
            G.add_edge(src, tgt, edge_type=EdgeType.TRANSACTED_TO.value, timestamp=t0 + timedelta(minutes=i))

        result = find_temporal_cycles(G, target_account="A", max_depth=4)
        assert result.cycle_count == 0
        assert result.shortest_length is None

    def test_non_monotonic_timestamps_rejected(self) -> None:
        """Tests that out-of-order transactions (t3 < t2) are rejected."""
        G = nx.DiGraph()
        t0 = datetime(2026, 9, 29, 12, 0, 0, tzinfo=timezone.utc)
        G.add_edge("A", "B", edge_type=EdgeType.TRANSACTED_TO.value, timestamp=t0)
        G.add_edge("B", "C", edge_type=EdgeType.TRANSACTED_TO.value, timestamp=t0 + timedelta(minutes=10))
        # C -> A happened before B -> C
        G.add_edge("C", "A", edge_type=EdgeType.TRANSACTED_TO.value, timestamp=t0 + timedelta(minutes=5))

        result = find_temporal_cycles(G, target_account="A")
        assert result.cycle_count == 0

    def test_time_window_expiration_rejected(self) -> None:
        """Tests that cycles spanning longer than the allowed time window are rejected."""
        G = nx.DiGraph()
        t0 = datetime(2026, 9, 29, 12, 0, 0, tzinfo=timezone.utc)
        G.add_edge("A", "B", edge_type=EdgeType.TRANSACTED_TO.value, timestamp=t0)
        G.add_edge("B", "C", edge_type=EdgeType.TRANSACTED_TO.value, timestamp=t0 + timedelta(minutes=10))
        # Final transfer takes 2 hours (> 3600s default window)
        G.add_edge("C", "A", edge_type=EdgeType.TRANSACTED_TO.value, timestamp=t0 + timedelta(hours=2))

        result = find_temporal_cycles(G, target_account="A", time_window_seconds=3600.0)
        assert result.cycle_count == 0

    def test_edge_type_filter_prunes_non_transacted_edges(self) -> None:
        """Tests that non-transaction edges (e.g. LOGGED_IN_FROM) do not form valid cycles."""
        G = nx.DiGraph()
        t0 = datetime(2026, 9, 29, 12, 0, 0, tzinfo=timezone.utc)
        G.add_edge("A", "B", edge_type=EdgeType.TRANSACTED_TO.value, timestamp=t0)
        G.add_edge("B", "DEV_1", edge_type=EdgeType.LOGGED_IN_FROM.value, timestamp=t0 + timedelta(minutes=5))
        G.add_edge("DEV_1", "A", edge_type=EdgeType.TRANSACTED_TO.value, timestamp=t0 + timedelta(minutes=10))

        result = find_temporal_cycles(G, target_account="A")
        assert result.cycle_count == 0

    def test_acyclic_and_absent_nodes(self) -> None:
        """Tests behavior on acyclic DAG and nonexistent accounts."""
        G = nx.DiGraph()
        G.add_edge("A", "B", edge_type=EdgeType.TRANSACTED_TO.value)
        G.add_edge("B", "C", edge_type=EdgeType.TRANSACTED_TO.value)

        res_dag = find_temporal_cycles(G, target_account="A")
        assert res_dag.cycle_count == 0
        assert res_dag.shortest_length is None

        res_absent = find_temporal_cycles(G, target_account="NON_EXISTENT")
        assert res_absent.cycle_count == 0
        assert res_absent.cycles == []


# =============================================================================
# 2. Centrality & Community Clustering Unit Tests
# =============================================================================

class TestCentralityAndCommunity:
    r"""Validates PageRank, Betweenness centrality, and Louvain modularity calculations."""

    def test_directed_pagerank_collector_mule(self) -> None:
        """Tests that a collector mule node with multiple incoming transfers has higher PageRank."""
        G = nx.DiGraph()
        mule = "MULE_ACCOUNT"
        feeders = [f"FEEDER_{i}" for i in range(5)]
        for f in feeders:
            G.add_edge(f, mule, weight=5000.0)

        pr_scores = compute_pagerank(G, alpha=0.85)
        assert mule in pr_scores
        for f in feeders:
            assert pr_scores[mule] > pr_scores[f]
            assert 0.0 <= pr_scores[f] <= 1.0
        assert 0.0 <= pr_scores[mule] <= 1.0

    def test_pagerank_boundary_conditions(self) -> None:
        """Tests PageRank on empty graph and 1-node graph."""
        empty_g = nx.DiGraph()
        assert compute_pagerank(empty_g) == {}

        single_g = nx.DiGraph()
        single_g.add_node("ACC_SOLO")
        pr = compute_pagerank(single_g)
        assert pr == {"ACC_SOLO": 1.0}

    def test_betweenness_centrality_bridge_node(self) -> None:
        """Tests that a bridge node between two disconnected cliques has high betweenness."""
        G = nx.DiGraph()
        # Clique 1
        G.add_edge("A1", "A2")
        G.add_edge("A2", "A1")
        # Bridge
        G.add_edge("A1", "BRIDGE")
        G.add_edge("BRIDGE", "B1")
        # Clique 2
        G.add_edge("B1", "B2")
        G.add_edge("B2", "B1")

        betweenness = compute_betweenness(G)
        assert betweenness["BRIDGE"] > betweenness["A2"]
        assert betweenness["BRIDGE"] > betweenness["B2"]

    def test_louvain_modularity_communities(self) -> None:
        """Tests that Louvain identifies distinct dense clusters deterministically."""
        G = nx.DiGraph()
        # Cluster 1: C1_A, C1_B, C1_C
        for u in ["C1_A", "C1_B", "C1_C"]:
            for v in ["C1_A", "C1_B", "C1_C"]:
                if u != v:
                    G.add_edge(u, v, weight=10.0)

        # Cluster 2: C2_X, C2_Y, C2_Z
        for u in ["C2_X", "C2_Y", "C2_Z"]:
            for v in ["C2_X", "C2_Y", "C2_Z"]:
                if u != v:
                    G.add_edge(u, v, weight=10.0)

        comms_1 = compute_louvain_communities(G, seed=42)
        comms_2 = compute_louvain_communities(G, seed=42)
        assert len(comms_1) == 2
        assert comms_1 == comms_2  # Determinism guarantee

    def test_community_risk_density(self) -> None:
        """Tests mathematical calculation of community risk density rho(C)."""
        G = nx.DiGraph()
        G.add_node("U1", is_prior_flagged=True)
        G.add_node("U2", is_prior_flagged=False)
        G.add_node("U3", is_prior_flagged=True)
        G.add_node("U4", is_prior_flagged=False)

        density_half = compute_community_risk_density(G, {"U1", "U2", "U3", "U4"})
        assert density_half == 0.50

        density_zero = compute_community_risk_density(G, {"U2", "U4"})
        assert density_zero == 0.0

        density_full = compute_community_risk_density(G, {"U1", "U3"})
        assert density_full == 1.0


# =============================================================================
# 3. Unified FeatureExtractor Integration & Telemetry Tests
# =============================================================================

class TestFeatureExtractorIntegration:
    r"""Validates end-to-end extraction, schema compliance, and telemetry tracking."""

    @pytest.fixture
    def populated_engine(self) -> DynamicGraphEngine:
        """Sets up a populated DynamicGraphEngine with transactions, devices, and a laundering ring."""
        engine = DynamicGraphEngine(default_ttl_seconds=86400.0)
        base_time = datetime(2026, 9, 29, 14, 0, 0, tzinfo=timezone.utc)

        # Ring: ACC_RING_A -> ACC_RING_B -> ACC_RING_C -> ACC_RING_A (within 15m)
        ev1 = TransactionEvent(
            event_id="EVT_001",
            timestamp=base_time,
            source_account="ACC_RING_A",
            target_account="ACC_RING_B",
            amount=25000.0,
            currency="INR",
            payment_rail=PaymentRail.UPI,
            device_id="DEV_MULE_1",
        )
        ev2 = TransactionEvent(
            event_id="EVT_002",
            timestamp=base_time + timedelta(minutes=5),
            source_account="ACC_RING_B",
            target_account="ACC_RING_C",
            amount=24500.0,
            currency="INR",
            payment_rail=PaymentRail.UPI,
            device_id="DEV_MULE_2",
        )
        ev3 = TransactionEvent(
            event_id="EVT_003",
            timestamp=base_time + timedelta(minutes=15),
            source_account="ACC_RING_C",
            target_account="ACC_RING_A",
            amount=24000.0,
            currency="INR",
            payment_rail=PaymentRail.UPI,
            device_id="DEV_MULE_3",
        )

        # Flag ACC_RING_B as prior fraud
        engine.ingest_transaction(ev1)
        engine.ingest_transaction(ev2)
        engine.ingest_transaction(ev3)
        engine.add_account("ACC_RING_B", is_prior_flagged=True)

        # Add shared device to ACC_RING_A
        engine.add_device("DEV_SHARED_X")
        engine.add_edge("ACC_RING_A", "DEV_SHARED_X", edge_type=EdgeType.LOGGED_IN_FROM)
        engine.add_account("ACC_SYNDICATE_2")
        engine.add_edge("ACC_SYNDICATE_2", "DEV_SHARED_X", edge_type=EdgeType.LOGGED_IN_FROM)

        return engine

    def test_extract_features_contract_compliance(self, populated_engine: DynamicGraphEngine) -> None:
        """Tests that extract_features returns a valid GraphTopologyMetrics instance matching schema."""
        extractor = FeatureExtractor(engine=populated_engine)
        metrics = extractor.extract_features(
            account_id="ACC_RING_A",
            current_time=datetime(2026, 9, 29, 14, 20, 0, tzinfo=timezone.utc),
        )

        assert isinstance(metrics, GraphTopologyMetrics)
        assert metrics.account_id == "ACC_RING_A"
        assert metrics.cyclic_motifs_detected == 1
        assert metrics.cycle_shortest_length == 3
        assert metrics.in_degree_1h == 1
        assert metrics.out_degree_1h == 1
        assert metrics.in_out_ratio == 1.0
        assert metrics.shared_device_accounts == 1
        assert 0.0 <= metrics.pagerank_score <= 1.0
        assert 0.0 <= metrics.community_risk_density <= 1.0
        assert metrics.is_supernode is False

    def test_extract_features_telemetry_and_sla(self, populated_engine: DynamicGraphEngine) -> None:
        """Tests that extract_features_with_telemetry records latency and SLA verification."""
        extractor = FeatureExtractor(engine=populated_engine, sla_target_ms=50.0)

        # Warm up JIT/imports
        extractor.extract_features_with_telemetry("ACC_RING_A")

        result = extractor.extract_features_with_telemetry("ACC_RING_A")
        assert isinstance(result, FeatureExtractionResult)
        assert isinstance(result.telemetry, FeatureExtractionTelemetry)

        # Telemetry fields
        assert result.telemetry.total_latency_ms >= 0.0
        assert result.telemetry.ego_extraction_ms >= 0.0
        assert result.telemetry.cycle_mining_ms >= 0.0
        assert result.telemetry.centrality_clustering_ms >= 0.0
        assert result.telemetry.sla_target_ms == 50.0
        assert result.telemetry.sla_breached is False
        assert result.telemetry.ego_node_count > 0
        assert result.telemetry.ego_edge_count > 0

        # Pattern string
        assert result.primary_cycle_pattern is not None
        assert "ACC_RING_A -> ACC_RING_B -> ACC_RING_C -> ACC_RING_A" in result.primary_cycle_pattern

    def test_extract_features_missing_account_resilience(self, populated_engine: DynamicGraphEngine) -> None:
        """Tests that querying an absent account does not crash and returns safe defaults."""
        extractor = FeatureExtractor(engine=populated_engine)
        result = extractor.extract_features_with_telemetry("ACC_NON_EXISTENT")

        assert result.metrics.account_id == "ACC_NON_EXISTENT"
        assert result.metrics.cyclic_motifs_detected == 0
        assert result.metrics.cycle_shortest_length is None
        assert result.metrics.pagerank_score == 0.0
        assert result.metrics.shared_device_accounts == 0
        assert result.telemetry.sla_breached is False
        assert result.detected_cycles == []
        assert result.primary_cycle_pattern is None

    def test_supernode_designation(self, populated_engine: DynamicGraphEngine) -> None:
        """Tests that high degree or merchant accounts trigger is_supernode flag."""
        extractor = FeatureExtractor(engine=populated_engine, supernode_threshold=5)

        # Add an account with 6 incoming edges
        populated_engine.add_account("ACC_HIGH_VOLUME")
        for i in range(6):
            populated_engine.add_account(f"CLIENT_{i}")
            populated_engine.add_edge(f"CLIENT_{i}", "ACC_HIGH_VOLUME", edge_type=EdgeType.TRANSACTED_TO)

        metrics = extractor.extract_features("ACC_HIGH_VOLUME")
        assert metrics.is_supernode is True
