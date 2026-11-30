r"""
tests/test_graph_engine.py
Comprehensive Unit Test Suite for Slice 2: Dynamic In-Memory Graph Engine.

Tests:
    1. Node entity insertion, typing, and attribute accumulation.
    2. Directed edge insertion, multi-transaction event tracking, and weight aggregation.
    3. Streaming transaction and device login ingestion contracts.
    4. Sliding-window TTL edge eviction (pruning expired edges while retaining nodes).
    5. Local 2-hop ego-network subgraph extraction (directed and undirected).
    6. Domain helpers: shared device clusters and 1-hour transaction velocity degrees.
"""

from datetime import datetime, timezone, timedelta
import pytest
import networkx as nx

from src.graph.engine import DynamicGraphEngine
from src.schemas.graph import NodeType, EdgeType
from src.schemas.events import TransactionEvent, DeviceLoginEvent, PaymentRail


class TestNodeOperations:
    """Test suite for node insertion, typing, and attribute retention."""

    def test_add_heterogeneous_nodes(self):
        """Verifies adding distinct entity types and retrieving their types."""
        engine = DynamicGraphEngine()

        engine.add_account("ACC_001", kyc_tier="TIER_2")
        engine.add_device("DEV_001", hardware_fingerprint="HW_FPRINT_99")
        engine.add_user("USR_001", is_prior_flagged=True)
        engine.add_merchant("MERCHANT_AMZN", mcc="5399", risk_tier="LOW")
        engine.add_ip("192.168.1.1", is_vpn=True)

        assert engine.node_count == 5
        assert engine.get_node_type("ACC_001") == NodeType.Account
        assert engine.get_node_type("DEV_001") == NodeType.Device
        assert engine.get_node_type("USR_001") == NodeType.User
        assert engine.get_node_type("MERCHANT_AMZN") == NodeType.Merchant
        assert engine.get_node_type("192.168.1.1") == NodeType.IPAddress

        accounts = engine.get_nodes_by_type(NodeType.Account)
        assert accounts == ["ACC_001"]

    def test_node_attribute_preservation_and_flag_accumulation(self):
        """Verifies that re-adding a node updates attributes and accumulates prior flags."""
        engine = DynamicGraphEngine()

        engine.add_account("ACC_002", is_prior_flagged=False, score=10)
        assert engine.graph.nodes["ACC_002"]["is_prior_flagged"] is False

        # Update node with flagged status
        engine.add_account("ACC_002", is_prior_flagged=True, score=25)
        assert engine.graph.nodes["ACC_002"]["is_prior_flagged"] is True
        assert engine.graph.nodes["ACC_002"]["score"] == 25

        # Re-adding with False does not reset prior flagged status
        engine.add_account("ACC_002", is_prior_flagged=False)
        assert engine.graph.nodes["ACC_002"]["is_prior_flagged"] is True

    def test_nonexistent_node_type_lookup(self):
        """Verifies querying a non-existent node returns None."""
        engine = DynamicGraphEngine()
        assert engine.get_node_type("UNKNOWN_NODE") is None


class TestEdgeOperations:
    """Test suite for edge creation, multi-event aggregation, and metadata."""

    def test_add_directed_edge_basic(self):
        """Verifies direct edge creation between two entities."""
        engine = DynamicGraphEngine()
        engine.add_account("ACC_SRC")
        engine.add_account("ACC_DST")

        now = datetime.now(timezone.utc)
        engine.add_edge(
            source_id="ACC_SRC",
            target_id="ACC_DST",
            edge_type=EdgeType.TRANSACTED_TO,
            timestamp=now,
            amount=5000.0,
            channel="UPI_APP",
        )

        assert engine.edge_count == 1
        edge_data = engine.graph["ACC_SRC"]["ACC_DST"]
        assert edge_data["edge_type"] == EdgeType.TRANSACTED_TO.value
        assert edge_data["amount"] == 5000.0
        assert edge_data["total_amount"] == 5000.0
        assert edge_data["channel"] == "UPI_APP"
        assert len(edge_data["events"]) == 1

    def test_multi_event_aggregation_on_same_edge(self):
        """Verifies multiple transactions between the same pair aggregate amounts and event logs."""
        engine = DynamicGraphEngine()
        engine.add_account("ACC_SRC")
        engine.add_account("ACC_DST")

        t1 = datetime(2026, 10, 7, 10, 0, tzinfo=timezone.utc)
        t2 = datetime(2026, 10, 7, 10, 5, tzinfo=timezone.utc)

        engine.add_edge("ACC_SRC", "ACC_DST", EdgeType.TRANSACTED_TO, timestamp=t1, amount=1000.0)
        engine.add_edge("ACC_SRC", "ACC_DST", EdgeType.TRANSACTED_TO, timestamp=t2, amount=2500.0)

        # Still exactly 1 directed edge in DiGraph
        assert engine.edge_count == 1
        edge_data = engine.graph["ACC_SRC"]["ACC_DST"]
        assert edge_data["total_amount"] == 3500.0
        assert edge_data["latest_amount"] == 2500.0
        assert edge_data["weight"] == 3500.0
        assert edge_data["timestamp"] == t2
        assert len(edge_data["events"]) == 2


class TestStreamIngestion:
    """Test suite for streaming event ingestion contracts."""

    def test_ingest_transaction_contract(self):
        """Verifies complete ingestion of a TransactionEvent with Device and IP binding."""
        engine = DynamicGraphEngine()
        event = TransactionEvent(
            event_id="evt_test_01",
            timestamp=datetime(2026, 10, 7, 12, 0, tzinfo=timezone.utc),
            source_account="ACC_ALICE",
            target_account="ACC_BOB",
            amount=15000.0,
            currency="INR",
            payment_rail=PaymentRail.UPI,
            device_id="DEV_PHONE_01",
            ip_address="49.205.12.8",
            channel="MOBILE_APP",
        )

        engine.ingest_transaction(event)

        assert engine.graph.has_node("ACC_ALICE")
        assert engine.graph.has_node("ACC_BOB")
        assert engine.graph.has_node("DEV_PHONE_01")
        assert engine.graph.has_node("49.205.12.8")

        # Check edge: ACC_ALICE -> ACC_BOB
        assert engine.graph.has_edge("ACC_ALICE", "ACC_BOB")
        tx_edge = engine.graph["ACC_ALICE"]["ACC_BOB"]
        assert tx_edge["edge_type"] == EdgeType.TRANSACTED_TO.value
        assert tx_edge["amount"] == 15000.0

        # Check edge: ACC_ALICE -> DEV_PHONE_01
        assert engine.graph.has_edge("ACC_ALICE", "DEV_PHONE_01")
        login_edge = engine.graph["ACC_ALICE"]["DEV_PHONE_01"]
        assert login_edge["edge_type"] == EdgeType.LOGGED_IN_FROM.value

        # Check edge: DEV_PHONE_01 -> 49.205.12.8
        assert engine.graph.has_edge("DEV_PHONE_01", "49.205.12.8")
        ip_edge = engine.graph["DEV_PHONE_01"]["49.205.12.8"]
        assert ip_edge["edge_type"] == EdgeType.ASSOCIATED_IP.value

        assert engine.total_ingested_events == 1

    def test_ingest_transaction_from_dict(self):
        """Verifies transaction ingestion from a raw dictionary with Merchant target."""
        engine = DynamicGraphEngine()
        raw_event = {
            "event_id": "evt_test_02",
            "timestamp": "2026-10-07T12:30:00Z",
            "source_account": "ACC_CHARLIE",
            "target_account": "MERCHANT_FLIPKART",
            "amount": 2999.0,
            "currency": "INR",
            "payment_rail": "IMPS",
            "metadata": {"mcc": "5311"},
        }

        engine.ingest_transaction(raw_event)
        assert engine.graph.has_node("ACC_CHARLIE")
        assert engine.get_node_type("MERCHANT_FLIPKART") == NodeType.Merchant

    def test_ingest_device_login_contract(self):
        """Verifies DeviceLoginEvent ingestion connecting Account, Device, and IP."""
        engine = DynamicGraphEngine()
        login_event = DeviceLoginEvent(
            event_id="login_evt_01",
            timestamp=datetime(2026, 10, 7, 8, 0, tzinfo=timezone.utc),
            account_id="ACC_DAVE",
            device_id="DEV_TABLET_02",
            ip_address="103.11.22.33",
            os_version="Android 14",
        )

        engine.ingest_device_login(login_event)

        assert engine.graph.has_edge("ACC_DAVE", "DEV_TABLET_02")
        assert engine.graph.has_edge("DEV_TABLET_02", "103.11.22.33")
        assert engine.get_node_type("DEV_TABLET_02") == NodeType.Device
        assert engine.get_node_type("103.11.22.33") == NodeType.IPAddress


class TestSlidingWindowTTLEviction:
    """Test suite for sliding-window TTL edge eviction."""

    def test_ttl_eviction_prunes_expired_edges_and_preserves_nodes(self):
        """
        Verifies that edges older than cutoff are pruned, active edges remain,
        and all node metadata is preserved.
        """
        engine = DynamicGraphEngine(default_ttl_seconds=3600.0)  # 1 hour TTL
        now = datetime(2026, 10, 7, 12, 0, tzinfo=timezone.utc)

        # Old transaction: 2 hours ago (outside 1h window)
        engine.add_account("ACC_OLD_SRC", is_prior_flagged=True)
        engine.add_account("ACC_OLD_DST")
        engine.add_edge(
            "ACC_OLD_SRC",
            "ACC_OLD_DST",
            EdgeType.TRANSACTED_TO,
            timestamp=now - timedelta(hours=2),
            amount=100.0,
        )

        # Fresh transaction: 15 minutes ago (inside 1h window)
        engine.add_account("ACC_FRESH_SRC")
        engine.add_account("ACC_FRESH_DST")
        engine.add_edge(
            "ACC_FRESH_SRC",
            "ACC_FRESH_DST",
            EdgeType.TRANSACTED_TO,
            timestamp=now - timedelta(minutes=15),
            amount=500.0,
        )

        assert engine.edge_count == 2
        assert engine.node_count == 4

        # Run eviction evaluated at 'now'
        evicted = engine.evict_expired_edges(current_time=now, ttl_seconds=3600.0)

        assert evicted == 1
        assert engine.edge_count == 1
        # Expired edge removed
        assert not engine.graph.has_edge("ACC_OLD_SRC", "ACC_OLD_DST")
        # Fresh edge preserved
        assert engine.graph.has_edge("ACC_FRESH_SRC", "ACC_FRESH_DST")

        # Crucial check: All 4 nodes are preserved!
        assert engine.node_count == 4
        # Historical node metadata preserved
        assert engine.graph.nodes["ACC_OLD_SRC"]["is_prior_flagged"] is True

    def test_ttl_eviction_with_multi_event_edges(self):
        """
        Verifies that for an edge with both expired and fresh events,
        only the expired events are removed and the edge remains active.
        """
        engine = DynamicGraphEngine(default_ttl_seconds=3600.0)
        now = datetime(2026, 10, 7, 15, 0, tzinfo=timezone.utc)

        engine.add_account("ACC_MULTI_A")
        engine.add_account("ACC_MULTI_B")

        # Event 1: 90 minutes ago (expired)
        engine.add_edge(
            "ACC_MULTI_A",
            "ACC_MULTI_B",
            EdgeType.TRANSACTED_TO,
            timestamp=now - timedelta(minutes=90),
            amount=200.0,
        )
        # Event 2: 10 minutes ago (active)
        engine.add_edge(
            "ACC_MULTI_A",
            "ACC_MULTI_B",
            EdgeType.TRANSACTED_TO,
            timestamp=now - timedelta(minutes=10),
            amount=800.0,
        )

        assert len(engine.graph["ACC_MULTI_A"]["ACC_MULTI_B"]["events"]) == 2
        assert engine.graph["ACC_MULTI_A"]["ACC_MULTI_B"]["total_amount"] == 1000.0

        # Run eviction
        evicted = engine.evict_expired_edges(current_time=now, ttl_seconds=3600.0)

        # The edge itself was NOT evicted, only internal event filtered
        assert evicted == 0
        assert engine.graph.has_edge("ACC_MULTI_A", "ACC_MULTI_B")
        edge_data = engine.graph["ACC_MULTI_A"]["ACC_MULTI_B"]
        assert len(edge_data["events"]) == 1
        assert edge_data["events"][0]["amount"] == 800.0
        assert edge_data["total_amount"] == 800.0


class TestEgoSubgraphExtraction:
    """Test suite for local 2-hop ego-network extraction."""

    def test_ego_subgraph_directed_and_undirected(self):
        """
        Builds a linear chain: A -> B -> C -> D
        Ego graph at B with radius=1:
          - directed: includes B and C (out-neighbors)
          - undirected: includes A, B, and C (both in and out neighbors)
        """
        engine = DynamicGraphEngine()
        for node in ["A", "B", "C", "D"]:
            engine.add_account(node)

        engine.add_edge("A", "B", EdgeType.TRANSACTED_TO)
        engine.add_edge("B", "C", EdgeType.TRANSACTED_TO)
        engine.add_edge("C", "D", EdgeType.TRANSACTED_TO)

        # Directed ego at B, radius 1
        directed_ego = engine.get_ego_subgraph("B", radius=1, undirected=False)
        assert set(directed_ego.nodes()) == {"B", "C"}
        assert directed_ego.has_edge("B", "C")

        # Undirected ego at B, radius 1
        undirected_ego = engine.get_ego_subgraph("B", radius=1, undirected=True)
        assert set(undirected_ego.nodes()) == {"A", "B", "C"}
        assert undirected_ego.has_edge("A", "B")
        assert undirected_ego.has_edge("B", "C")

        # 2-hop ego at B (undirected)
        ego_2hop = engine.get_ego_subgraph("B", radius=2, undirected=True)
        assert set(ego_2hop.nodes()) == {"A", "B", "C", "D"}

    def test_ego_subgraph_nonexistent_node(self):
        """Verifies querying non-existent node returns an empty DiGraph."""
        engine = DynamicGraphEngine()
        sub_g = engine.get_ego_subgraph("DOES_NOT_EXIST")
        assert isinstance(sub_g, nx.DiGraph)
        assert len(sub_g) == 0

    def test_ego_subgraph_is_independent_copy(self):
        """Verifies mutations on extracted ego graph do not affect the main graph."""
        engine = DynamicGraphEngine()
        engine.add_account("X")
        engine.add_account("Y")
        engine.add_edge("X", "Y", EdgeType.TRANSACTED_TO)

        ego = engine.get_ego_subgraph("X", radius=1)
        ego.remove_node("Y")

        assert engine.graph.has_node("Y")


class TestDomainHelpers:
    """Test suite for domain helpers: shared devices and 1-hour velocity."""

    def test_shared_devices_and_accounts(self):
        """
        Verifies detecting shared hardware devices across multiple accounts:
        ACC_1 -> DEV_SHARED <- ACC_2
        """
        engine = DynamicGraphEngine()
        now = datetime.now(timezone.utc)

        engine.ingest_device_login(
            DeviceLoginEvent(
                event_id="log_1",
                timestamp=now,
                account_id="ACC_1",
                device_id="DEV_SHARED",
            )
        )
        engine.ingest_device_login(
            DeviceLoginEvent(
                event_id="log_2",
                timestamp=now,
                account_id="ACC_2",
                device_id="DEV_SHARED",
            )
        )
        # ACC_3 has distinct device
        engine.ingest_device_login(
            DeviceLoginEvent(
                event_id="log_3",
                timestamp=now,
                account_id="ACC_3",
                device_id="DEV_SOLO",
            )
        )

        assert engine.get_shared_devices("ACC_1") == {"DEV_SHARED"}
        assert engine.get_shared_device_accounts("ACC_1") == {"ACC_2"}
        assert engine.get_shared_device_accounts("ACC_2") == {"ACC_1"}
        assert engine.get_shared_device_accounts("ACC_3") == set()

    def test_get_1h_degrees(self):
        """
        Verifies transaction degree velocity calculation within 1 hour:
        Ignores transactions older than 60 minutes.
        """
        engine = DynamicGraphEngine()
        now = datetime(2026, 10, 7, 18, 0, tzinfo=timezone.utc)

        # Inbound transactions to TARGET
        # Inbound 1: 15 mins ago (within 1h)
        engine.add_account("IN_1")
        engine.add_account("TARGET")
        engine.add_edge(
            "IN_1",
            "TARGET",
            EdgeType.TRANSACTED_TO,
            timestamp=now - timedelta(minutes=15),
            amount=100.0,
        )

        # Inbound 2: 75 mins ago (older than 1h, should be ignored)
        engine.add_account("IN_2")
        engine.add_edge(
            "IN_2",
            "TARGET",
            EdgeType.TRANSACTED_TO,
            timestamp=now - timedelta(minutes=75),
            amount=200.0,
        )

        # Outbound transactions from TARGET
        # Outbound 1: 5 mins ago (within 1h)
        engine.add_account("OUT_1")
        engine.add_edge(
            "TARGET",
            "OUT_1",
            EdgeType.TRANSACTED_TO,
            timestamp=now - timedelta(minutes=5),
            amount=300.0,
        )

        in_deg, out_deg = engine.get_1h_degrees("TARGET", current_time=now)
        assert in_deg == 1
        assert out_deg == 1
