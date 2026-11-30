r"""
tests/test_api.py
Comprehensive FastAPI TestClient Suite for Slice 8 REST Microservice.

Operational Purpose:
    Validates end-to-end HTTP behavior for the fraud triage gateway:
      1. Health and running telemetry SLA summaries (`GET /health`, `GET /telemetry/summary`).
      2. Streaming single and batch transaction ingestion (`POST /events/transaction`, `POST /events/batch`).
      3. Real-time triage evaluation with SLA response headers (`POST /triage/{account_id}`, `POST /triage/batch`).
      4. 2-hop ego-neighborhood extraction for visualization (`GET /subgraph/{account_id}`).
      5. Compliance audit log querying and SAR queue management (`GET /audit/records`, `GET /audit/sar`, `PATCH /audit/sar/{id}`).
      6. Error handling, input validation (Pydantic 422), and 404 responses for nonexistent entities.

Theoretical & Invariant Verifications:
    - SLA Headers: Confirms `X-Latency-Total-Ms`, `X-Latency-Graph-Ms`, `X-Latency-Laya-Ms`,
      `X-SLA-Graph-Breached`, `X-SLA-E2E-Breached`, `X-Risk-Decision`, and `X-Routing-Action`
      are populated on every triage response.
    - Idempotency & Persistence: Verifies audit records written during triage are queryable
      via `GET /audit/records` and SAR queue entries via `GET /audit/sar`.
"""

from datetime import datetime, timezone
import uuid
import pytest
from unittest.mock import MagicMock
from fastapi.testclient import TestClient

from src.api.server import create_app, PipelineHolder
from src.decision.engine import LayaDecisionEngine
from src.pipeline import GraphLayaTriagePipeline
from src.schemas.events import PaymentRail
from src.schemas.decision import RiskCategory, RoutingAction


@pytest.fixture
def mock_laya_router() -> MagicMock:
    """Provides a deterministic mock Laya router for sub-millisecond test execution."""
    mock = MagicMock()
    mock.predict.return_value = {
        "answers": {
            "triage_category": {
                "choice": "Low",
                "probabilities": {"Low": 0.95, "Medium": 0.03, "High": 0.01, "Critical": 0.01},
            },
            "urgency_score": {"score": 0.1},
            "freeze_account": {"noul": 0.01},
        }
    }
    return mock


@pytest.fixture
def test_pipeline(mock_laya_router: MagicMock) -> GraphLayaTriagePipeline:
    """Creates an isolated pipeline instance with in-memory SQLite store and mock router."""
    pipe = GraphLayaTriagePipeline(
        in_memory_db=True,
        graph_sla_target_ms=15.0,
        e2e_sla_target_ms=40.0,
    )
    pipe.decision_engine = LayaDecisionEngine(router=mock_laya_router)
    return pipe


@pytest.fixture
def client(test_pipeline: GraphLayaTriagePipeline) -> TestClient:
    """Creates a FastAPI TestClient bound to the isolated pipeline fixture."""
    app = create_app(pipeline=test_pipeline)
    with TestClient(app) as test_client:
        yield test_client


# =============================================================================
# 1. System Health & Telemetry Benchmarks
# =============================================================================

class TestSystemEndpoints:
    """Verifies service liveness, metadata, and running SLA telemetry summaries."""

    def test_health_check_endpoint(self, client: TestClient):
        """Verifies GET /health returns service status and graph metrics."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()

        assert data["status"] == "healthy"
        assert "version" in data
        assert "timestamp" in data
        assert "graph_engine" in data
        assert data["graph_engine"]["node_count"] == 0
        assert data["graph_engine"]["edge_count"] == 0
        assert "telemetry_summary" in data

    def test_telemetry_summary_endpoint(self, client: TestClient):
        """Verifies GET /telemetry/summary returns aggregated SLA benchmarks."""
        response = client.get("/telemetry/summary")
        assert response.status_code == 200
        data = response.json()

        assert "total_triage_count" in data
        assert data["total_triage_count"] == 0
        assert "graph_sla_breach_rate" in data
        assert "e2e_sla_breach_rate" in data


# =============================================================================
# 2. Transaction Event Ingestion
# =============================================================================

class TestTransactionIngestion:
    """Verifies single and batch streaming ingestion into the graph."""

    def test_ingest_single_transaction_valid(self, client: TestClient):
        """Verifies successful ingestion of a valid payment transaction."""
        payload = {
            "event_id": "evt_test_001",
            "source_account": "acc_alice",
            "target_account": "acc_bob",
            "amount": 2500.0,
            "currency": "INR",
            "payment_rail": "UPI",
            "device_id": "dev_phone_123",
            "ip_address": "192.168.1.10",
        }

        response = client.post("/events/transaction", json=payload)
        assert response.status_code == 201
        data = response.json()

        assert data["status"] == "accepted"
        assert data["event_id"] == "evt_test_001"
        assert data["source_account"] == "acc_alice"
        assert data["target_account"] == "acc_bob"
        assert data["amount"] == 2500.0
        assert data["payment_rail"] == "UPI"
        assert data["graph_node_count"] >= 2
        assert data["graph_edge_count"] >= 1

    def test_ingest_single_transaction_invalid_amount(self, client: TestClient):
        """Verifies validation failure on negative transaction amount."""
        payload = {
            "event_id": "evt_invalid_001",
            "source_account": "acc_alice",
            "target_account": "acc_bob",
            "amount": -50.0,  # Negative amount rejected by schema
            "payment_rail": "UPI",
        }

        response = client.post("/events/transaction", json=payload)
        assert response.status_code == 422  # Unprocessable Entity

    def test_ingest_single_transaction_missing_fields(self, client: TestClient):
        """Verifies validation failure on missing required fields."""
        payload = {
            "amount": 100.0,
            "payment_rail": "UPI",
        }

        response = client.post("/events/transaction", json=payload)
        assert response.status_code == 422

    def test_ingest_batch_transactions(self, client: TestClient):
        """Verifies batch streaming ingestion of multiple payment events."""
        payload = {
            "events": [
                {
                    "event_id": f"evt_batch_{i}",
                    "source_account": f"acc_src_{i}",
                    "target_account": f"acc_dst_{i}",
                    "amount": 1000.0 + i * 50,
                    "payment_rail": "IMPS",
                }
                for i in range(5)
            ]
        }

        response = client.post("/events/batch", json=payload)
        assert response.status_code == 201
        data = response.json()

        assert data["status"] == "accepted"
        assert data["ingested_count"] == 5
        assert data["graph_node_count"] >= 10
        assert data["graph_edge_count"] >= 5
        assert data["duration_ms"] >= 0.0


# =============================================================================
# 3. Real-Time Fraud Triage & SLA Header Verification
# =============================================================================

class TestFraudTriageEndpoints:
    """Verifies real-time triage decisioning, SLA headers, and batch evaluation."""

    def test_triage_account_with_sla_headers(self, client: TestClient):
        """Verifies triage outcome and validates presence of all required SLA headers."""
        # 1. Ingest transactions to build minimal graph state
        client.post("/events/transaction", json={
            "event_id": "evt_triage_init_1",
            "source_account": "acc_customer_a",
            "target_account": "acc_merchant_x",
            "amount": 150.0,
            "payment_rail": "UPI",
        })

        # 2. Triage the account
        response = client.post("/triage/acc_customer_a", json={
            "save_audit": True,
        })
        assert response.status_code == 200

        # Validate SLA Telemetry HTTP Headers
        headers = response.headers
        assert "X-Latency-Total-Ms" in headers
        assert "X-Latency-Graph-Ms" in headers
        assert "X-Latency-Laya-Ms" in headers
        assert "X-Latency-Routing-Ms" in headers
        assert "X-Latency-Audit-Ms" in headers
        assert "X-SLA-Graph-Breached" in headers
        assert "X-SLA-E2E-Breached" in headers
        assert "X-Risk-Decision" in headers
        assert "X-Routing-Action" in headers

        # Ensure headers have valid numerical/boolean values
        total_latency = float(headers["X-Latency-Total-Ms"])
        assert total_latency >= 0.0
        assert headers["X-SLA-Graph-Breached"] in ["true", "false"]
        assert headers["X-SLA-E2E-Breached"] in ["true", "false"]

        # Validate Response Body Contract
        data = response.json()
        assert data["account_id"] == "acc_customer_a"
        assert data["decision"] in ["Low", "Medium", "High", "Critical"]
        assert data["routing_action"] in [
            "AUTO_APPROVE", "STEP_UP_2FA", "PRIORITY_ANALYST_QUEUE", "INSTANT_PROVISIONAL_FREEZE"
        ]
        assert 1.0 <= data["urgency_score"] <= 5.0
        assert isinstance(data["freeze_account"], bool)
        assert isinstance(data["probabilities"], dict)
        assert data["record_id"] is not None
        assert "telemetry" in data
        assert data["telemetry"]["total_e2e_ms"] >= 0.0

    def test_triage_account_without_audit_save(self, client: TestClient):
        """Verifies triage with save_audit=False omits SQLite record persistence."""
        response = client.post("/triage/acc_transient", json={
            "save_audit": False,
        })
        assert response.status_code == 200
        data = response.json()
        assert data["record_id"] is None
        assert data["sar_filing_id"] is None

    def test_triage_batch_accounts(self, client: TestClient):
        """Verifies burst batch triage evaluation."""
        accounts = ["acc_batch_1", "acc_batch_2", "acc_batch_3"]
        response = client.post("/triage/batch", json={
            "account_ids": accounts,
            "save_audit": True,
        })
        assert response.status_code == 200
        data = response.json()

        assert len(data["results"]) == 3
        assert data["total_batch_ms"] >= 0.0
        assert data["avg_latency_ms"] >= 0.0
        assert data["sla_breach_count"] >= 0


# =============================================================================
# 4. Subgraph Visualization Endpoint
# =============================================================================

class TestSubgraphVisualization:
    """Verifies 2-hop neighborhood extraction for D3.js and PyVis."""

    def test_get_subgraph_existing_account(self, client: TestClient):
        """Verifies 200 OK and valid node/link graph topology for registered account."""
        # Setup 2-hop topology: M -> N -> P
        client.post("/events/transaction", json={
            "event_id": "evt_sub_1",
            "source_account": "acc_m",
            "target_account": "acc_n",
            "amount": 500.0,
            "payment_rail": "UPI",
        })
        client.post("/events/transaction", json={
            "event_id": "evt_sub_2",
            "source_account": "acc_n",
            "target_account": "acc_p",
            "amount": 480.0,
            "payment_rail": "UPI",
        })

        response = client.get("/subgraph/acc_m?radius=2")
        assert response.status_code == 200
        data = response.json()

        assert data["account_id"] == "acc_m"
        assert data["radius"] == 2
        assert data["node_count"] >= 3
        assert data["edge_count"] >= 2

        # Check node structure
        focal_nodes = [n for n in data["nodes"] if n["is_focal"]]
        assert len(focal_nodes) == 1
        assert focal_nodes[0]["id"] == "acc_m"

        # Check edge structure
        links = data["links"]
        assert any(l["source"] == "acc_m" and l["target"] == "acc_n" for l in links)

    def test_get_subgraph_nonexistent_account_returns_404(self, client: TestClient):
        """Verifies 404 response when querying subgraph for an unregistered account."""
        response = client.get("/subgraph/acc_nonexistent_999")
        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()


# =============================================================================
# 5. Compliance Audit Ledger & SAR Queue Endpoints
# =============================================================================

class TestAuditAndSARWorkflows:
    """Verifies audit ledger queries and SAR queue investigation operations."""

    def test_query_audit_records_and_filters(self, client: TestClient):
        """Verifies audit record persistence and multi-attribute querying."""
        # 1. Trigger two triage actions
        client.post("/triage/acc_audit_user_1", json={"save_audit": True})
        client.post("/triage/acc_audit_user_2", json={"save_audit": True})

        # 2. Query all records
        response = client.get("/audit/records?limit=10")
        assert response.status_code == 200
        data = response.json()

        assert data["total_count"] >= 2
        assert len(data["records"]) >= 2

        # 3. Filter by specific account
        resp_acc = client.get("/audit/records?account_id=acc_audit_user_1")
        assert resp_acc.status_code == 200
        acc_data = resp_acc.json()
        assert acc_data["total_count"] >= 1
        assert all(r["account_id"] == "acc_audit_user_1" for r in acc_data["records"])

    def test_sar_queue_and_status_update_workflow(self, client: TestClient):
        """Verifies SAR queue retrieval, detail lookup, and PATCH status updates."""
        # 1. Force a SAR filing via triage override
        triage_resp = client.post("/triage/acc_mule_target", json={
            "save_audit": True,
            "flag_sar_override": True,
        })
        assert triage_resp.status_code == 200
        triage_data = triage_resp.json()
        sar_id = triage_data.get("sar_filing_id")
        assert sar_id is not None

        # 2. Query SAR queue
        queue_resp = client.get("/audit/sar?limit=50")
        assert queue_resp.status_code == 200
        queue_data = queue_resp.json()
        assert queue_data["total_count"] >= 1
        filing_ids = [f["filing_id"] for f in queue_data["filings"]]
        assert sar_id in filing_ids

        # 3. Get single SAR filing detail
        detail_resp = client.get(f"/audit/sar/{sar_id}")
        assert detail_resp.status_code == 200
        detail_data = detail_resp.json()
        assert detail_data["filing_id"] == sar_id
        assert detail_data["status"] == "PENDING_REVIEW"

        # 4. PATCH update status to UNDER_INVESTIGATION
        patch_resp = client.patch(f"/audit/sar/{sar_id}", json={
            "status": "UNDER_INVESTIGATION",
            "investigator_id": "investigator_007",
            "notes": "Reviewing high-velocity structuring across accounts.",
        })
        assert patch_resp.status_code == 200
        patch_data = patch_resp.json()
        assert patch_data["status"] == "UNDER_INVESTIGATION"
        assert patch_data["investigator_id"] == "investigator_007"
        assert "structuring" in patch_data["notes"]

        # 5. Invalid status returns 400
        invalid_resp = client.patch(f"/audit/sar/{sar_id}", json={
            "status": "NONEXISTENT_STATUS",
        })
        assert invalid_resp.status_code == 400

        # 6. Nonexistent filing ID returns 404
        nonexistent_id = str(uuid.uuid4())
        not_found_resp = client.get(f"/audit/sar/{nonexistent_id}")
        assert not_found_resp.status_code == 404
