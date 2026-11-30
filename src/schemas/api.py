r"""
src/schemas/api.py
FastAPI REST API Contracts, DTOs, and Telemetry Wire Schemas (Slice 8).

Operational Purpose:
    Defines strongly-typed request and response contracts for the real-time
    microservice gateway:
      1. Streaming transaction event ingestion (`POST /events/transaction`).
      2. Real-time sub-40ms fraud triage with SLA telemetry (`POST /triage/{account_id}`).
      3. 2-hop ego-neighborhood visualization for D3.js and PyVis (`GET /subgraph/{account_id}`).
      4. Compliance audit ledger and SAR queue querying (`GET /audit/records`, `GET /audit/sar`).
      5. Microservice health, graph size, and SLA benchmark telemetry (`GET /health`).

Theoretical & Mathematical Foundations:
    1. Latency Invariant Wire Contract:
       Telemetry headers and payload mirror:
       $$t_{\text{total}} = t_{\text{graph}} + t_{\text{synth}} + t_{\text{laya}} + t_{\text{routing}} + t_{\text{audit}}$$
       Target SLAs:
         - Feature Extraction SLA: $t_{\text{graph}} < 15.0\,\text{ms}$
         - End-to-End Triage SLA: $t_{\text{total}} < 40.0\,\text{ms}$

    2. Asymmetric Risk Threshold Mapping:
       - $P(\text{Critical}) \ge 0.70 \lor \text{freeze} = \text{true} \implies \text{INSTANT\_PROVISIONAL\_FREEZE}$
       - $P(\text{High}) \ge 0.60 \implies \text{PRIORITY\_ANALYST\_QUEUE}$
       - $P(\text{Medium}) \ge 0.50 \implies \text{STEP\_UP\_2FA}$
       - $P(\text{Low}) \ge 0.90 \implies \text{AUTO\_APPROVE}$

Complexity Analysis:
    - Serialization / Deserialization: $O(1)$ amortized per transaction event.
    - Subgraph Serialization: $O(|V_{\text{ego}}| + |E_{\text{ego}}|)$ proportional to 2-hop neighborhood size.
    - Space Complexity: $O(1)$ per request/response payload (< 10 KB).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.schemas.events import PaymentRail, TransactionEvent
from src.schemas.graph import GraphTopologyMetrics
from src.schemas.decision import (
    AuditRecord,
    RiskCategory,
    RoutingAction,
)


# =============================================================================
# 1. Ingestion Request & Response Schemas
# =============================================================================

class TransactionIngestResponse(BaseModel):
    r"""
    Response contract for real-time transaction event ingestion.

    Operational Context:
        Returned immediately after registering nodes and edges into the
        in-memory DynamicGraphEngine backend.
    """
    status: str = Field(
        default="accepted",
        description="Ingestion status indicator (e.g. 'accepted').",
    )
    event_id: str = Field(
        ...,
        description="Unique identifier of the ingested transaction event.",
    )
    timestamp: datetime = Field(
        ...,
        description="Timestamp of event ingestion in UTC.",
    )
    source_account: str = Field(
        ...,
        description="Originating sender account identifier.",
    )
    target_account: str = Field(
        ...,
        description="Beneficiary destination account identifier.",
    )
    amount: float = Field(
        ...,
        gt=0.0,
        description="Monetary transaction amount.",
    )
    currency: str = Field(
        default="INR",
        description="ISO-4217 3-letter currency code.",
    )
    payment_rail: PaymentRail = Field(
        ...,
        description="Settlement rail (e.g. UPI, IMPS, CARD).",
    )
    graph_node_count: int = Field(
        ...,
        ge=0,
        description="Total active nodes in the graph following ingestion.",
    )
    graph_edge_count: int = Field(
        ...,
        ge=0,
        description="Total active directed edges in the graph following ingestion.",
    )


class BatchIngestRequest(BaseModel):
    r"""
    Batch ingestion payload containing multiple streaming transaction events.
    """
    events: List[TransactionEvent] = Field(
        ...,
        min_length=1,
        description="List of transaction events to ingest into the graph.",
    )


class BatchIngestResponse(BaseModel):
    r"""
    Aggregated response contract for batch event ingestion.
    """
    status: str = Field(
        default="accepted",
        description="Batch ingestion status.",
    )
    ingested_count: int = Field(
        ...,
        ge=0,
        description="Total count of successfully ingested events.",
    )
    duration_ms: float = Field(
        ...,
        ge=0.0,
        description="Total time taken for batch ingestion in milliseconds.",
    )
    graph_node_count: int = Field(
        ...,
        ge=0,
        description="Active node count in the graph.",
    )
    graph_edge_count: int = Field(
        ...,
        ge=0,
        description="Active edge count in the graph.",
    )


# =============================================================================
# 2. Triage Request & Response Schemas
# =============================================================================

class TriageRequest(BaseModel):
    r"""
    Optional payload for single-account real-time triage requests.

    Operational Context:
        Allows callers to link a specific triggering event ID, toggle audit
        logging, or override regulatory SAR filing triggers.
    """
    event_id: Optional[str] = Field(
        default=None,
        description="Optional triggering transaction event ID.",
    )
    save_audit: bool = Field(
        default=True,
        description="Whether to persist the decision into the SQLite audit ledger.",
    )
    flag_sar_override: Optional[bool] = Field(
        default=None,
        description="Explicit override for regulatory SAR filing (True/False/None for policy default).",
    )
    current_time: Optional[datetime] = Field(
        default=None,
        description="Optional evaluation reference timestamp for temporal window calculations.",
    )


class TriageTelemetryDTO(BaseModel):
    r"""
    Granular millisecond latency decomposition and SLA compliance wire model.

    Mathematical Invariant:
        $$t_{\text{total}} = t_{\text{graph}} + t_{\text{synth}} + t_{\text{laya}} + t_{\text{routing}} + t_{\text{audit}}$$
    """
    account_id: str = Field(
        ...,
        description="Focal account identifier evaluated.",
    )
    graph_extraction_ms: float = Field(
        ...,
        ge=0.0,
        description="2-hop graph extraction, cycle mining, and centrality latency in ms.",
    )
    state_synthesis_ms: float = Field(
        ...,
        ge=0.0,
        description="Context serialization and token budgeting latency in ms.",
    )
    laya_decision_ms: float = Field(
        ...,
        ge=0.0,
        description="Laya ModernBERT forward pass latency in ms.",
    )
    policy_routing_ms: float = Field(
        ...,
        ge=0.0,
        description="Policy router threshold evaluation latency in ms.",
    )
    audit_storage_ms: float = Field(
        ...,
        ge=0.0,
        description="SQLite audit persistence latency in ms.",
    )
    total_e2e_ms: float = Field(
        ...,
        ge=0.0,
        description="End-to-end total triage latency in ms.",
    )
    graph_sla_target_ms: float = Field(
        default=15.0,
        description="Target SLA for graph feature extraction (15.0ms).",
    )
    e2e_sla_target_ms: float = Field(
        default=40.0,
        description="Target SLA for total end-to-end triage (40.0ms).",
    )
    graph_sla_breached: bool = Field(
        default=False,
        description="Flag indicating if graph feature extraction breached the 15ms SLA.",
    )
    e2e_sla_breached: bool = Field(
        default=False,
        description="Flag indicating if total triage breached the 40ms SLA.",
    )


class TriageResponse(BaseModel):
    r"""
    Comprehensive triage outcome returned by POST /triage/{account_id}.

    Operational Context:
        Combines Laya's ModernBERT decision head predictions, deterministic
        policy routing actions, audit identifiers, and granular telemetry.
    """
    account_id: str = Field(
        ...,
        description="Evaluated account identifier.",
    )
    event_id: Optional[str] = Field(
        default=None,
        description="Triggering event ID if provided.",
    )
    decision: RiskCategory = Field(
        ...,
        description="Evaluated primary fraud risk category from Laya choice head.",
    )
    routing_action: RoutingAction = Field(
        ...,
        description="Mandated operational fintech routing action.",
    )
    urgency_score: float = Field(
        ...,
        ge=1.0,
        le=5.0,
        description="Manual investigation urgency rating on [1.0, 5.0].",
    )
    freeze_account: bool = Field(
        ...,
        description="Provisional outgoing transfer freeze recommendation.",
    )
    probabilities: Dict[str, float] = Field(
        default_factory=dict,
        description="Posterior probability distribution across RiskCategory classes.",
    )
    matched_rule: str = Field(
        ...,
        description="Identifier of the policy routing rule applied.",
    )
    policy_reason: str = Field(
        ...,
        description="Regulatory justification for the prescribed action.",
    )
    record_id: Optional[str] = Field(
        default=None,
        description="UUID of persisted audit record in SQLite ledger.",
    )
    sar_filing_id: Optional[str] = Field(
        default=None,
        description="UUID of associated Suspicious Activity Report (SAR) filing.",
    )
    graph_metrics: Optional[GraphTopologyMetrics] = Field(
        default=None,
        description="Topological indicators extracted for the 2-hop neighborhood.",
    )
    telemetry: TriageTelemetryDTO = Field(
        ...,
        description="Full millisecond latency breakdown and SLA compliance.",
    )


class BatchTriageRequest(BaseModel):
    r"""
    Batch triage request for evaluating multiple accounts concurrently.
    """
    account_ids: List[str] = Field(
        ...,
        min_length=1,
        description="List of target account IDs to evaluate.",
    )
    event_ids: Optional[List[str]] = Field(
        default=None,
        description="Optional list of parallel event IDs.",
    )
    save_audit: bool = Field(
        default=True,
        description="Whether to persist decisions to the SQLite ledger.",
    )


class BatchTriageResponse(BaseModel):
    r"""
    Aggregated response contract for batch account triage.
    """
    results: List[TriageResponse] = Field(
        default_factory=list,
        description="Ordered list of triage responses.",
    )
    total_batch_ms: float = Field(
        ...,
        ge=0.0,
        description="Total wall-clock duration for batch processing in ms.",
    )
    avg_latency_ms: float = Field(
        ...,
        ge=0.0,
        description="Mean latency per evaluated account in ms.",
    )
    p95_latency_ms: float = Field(
        ...,
        ge=0.0,
        description="95th percentile latency across accounts in ms.",
    )
    sla_breach_count: int = Field(
        default=0,
        ge=0,
        description="Count of accounts exceeding the 40ms end-to-end SLA.",
    )


# =============================================================================
# 3. Subgraph Visualization Schemas
# =============================================================================

class SubgraphNodeDTO(BaseModel):
    r"""
    Node representation in the 2-hop visualization neighborhood.
    """
    id: str = Field(
        ...,
        description="Entity identifier (Account ID, Device ID, IP address, Merchant ID).",
    )
    node_type: str = Field(
        ...,
        description="Categorical entity type (e.g. 'Account', 'Device', 'IP', 'Merchant').",
    )
    is_focal: bool = Field(
        default=False,
        description="True if this node is the center of the ego query.",
    )
    community_id: int = Field(
        default=0,
        description="Louvain modularity community partition identifier.",
    )
    is_supernode: bool = Field(
        default=False,
        description="Flag indicating if the node is a high-degree entity / merchant hub.",
    )


class SubgraphLinkDTO(BaseModel):
    r"""
    Directed edge representation in the 2-hop visualization neighborhood.
    """
    source: str = Field(
        ...,
        description="Origin node identifier.",
    )
    target: str = Field(
        ...,
        description="Destination node identifier.",
    )
    edge_type: str = Field(
        default="TRANSACTED_TO",
        description="Relationship type (e.g. 'TRANSACTED_TO', 'LOGGED_IN_FROM').",
    )
    amount: float = Field(
        default=0.0,
        description="Transaction amount if edge represents financial flow.",
    )
    timestamp: str = Field(
        default="",
        description="ISO-8601 string timestamp of the interaction.",
    )


class SubgraphVisualizationResponse(BaseModel):
    r"""
    Complete JSON schema for GET /subgraph/{account_id}.

    Operational Context:
        Directly powers frontend D3.js force-directed graphs and PyVis interactive
        widgets inside the Streamlit dashboard.
    """
    account_id: str = Field(
        ...,
        description="Focal account identifier queried.",
    )
    radius: int = Field(
        default=2,
        ge=1,
        le=3,
        description="Ego-network expansion radius in hops.",
    )
    nodes: List[SubgraphNodeDTO] = Field(
        default_factory=list,
        description="All entities discovered within the ego-neighborhood.",
    )
    links: List[SubgraphLinkDTO] = Field(
        default_factory=list,
        description="All directed relationships within the ego-neighborhood.",
    )
    node_count: int = Field(
        ...,
        ge=0,
        description="Total node count in the extracted subgraph.",
    )
    edge_count: int = Field(
        ...,
        ge=0,
        description="Total edge count in the extracted subgraph.",
    )


# =============================================================================
# 4. Audit & SAR Query Schemas
# =============================================================================

class AuditQueryResponse(BaseModel):
    r"""
    Paginated response schema for GET /audit/records.
    """
    total_count: int = Field(
        ...,
        ge=0,
        description="Total records matching query filters.",
    )
    limit: int = Field(
        ...,
        ge=1,
        description="Pagination page size limit.",
    )
    offset: int = Field(
        ...,
        ge=0,
        description="Pagination offset index.",
    )
    records: List[AuditRecord] = Field(
        default_factory=list,
        description="Retrieved audit records matching criteria.",
    )


class SARFilingDTO(BaseModel):
    r"""
    Wire representation of a Suspicious Activity Report (SAR) filing.
    """
    filing_id: str = Field(
        ...,
        description="Unique SAR filing UUID.",
    )
    record_id: str = Field(
        ...,
        description="Foreign key to originating audit record.",
    )
    account_id: Optional[str] = Field(
        default=None,
        description="Account identifier under scrutiny.",
    )
    status: str = Field(
        ...,
        description="Current workflow status (PENDING_REVIEW, UNDER_INVESTIGATION, FILED, DISMISSED).",
    )
    severity: str = Field(
        ...,
        description="Categorical severity (LOW, MEDIUM, HIGH, CRITICAL).",
    )
    reason: str = Field(
        ...,
        description="Detailed legal/regulatory reason for filing.",
    )
    notes: Optional[str] = Field(
        default=None,
        description="Analyst annotations or case notes.",
    )
    investigator_id: Optional[str] = Field(
        default=None,
        description="Identifier of assigned human compliance officer.",
    )
    created_at: datetime = Field(
        ...,
        description="Creation timestamp in UTC.",
    )
    updated_at: Optional[datetime] = Field(
        default=None,
        description="Last update timestamp in UTC.",
    )


class SARQueueResponse(BaseModel):
    r"""
    Paginated response schema for GET /audit/sar.
    """
    total_count: int = Field(
        ...,
        ge=0,
        description="Total SAR filings matching query filters.",
    )
    limit: int = Field(
        ...,
        ge=1,
        description="Pagination limit.",
    )
    offset: int = Field(
        ...,
        ge=0,
        description="Pagination offset.",
    )
    filings: List[SARFilingDTO] = Field(
        default_factory=list,
        description="List of retrieved SAR filings.",
    )


class SARStatusUpdateRequest(BaseModel):
    r"""
    Payload for updating SAR status (PATCH /audit/sar/{filing_id}).
    """
    status: str = Field(
        ...,
        description="New SAR status ('PENDING_REVIEW', 'UNDER_INVESTIGATION', 'FILED', 'DISMISSED').",
    )
    investigator_id: Optional[str] = Field(
        default=None,
        description="Investigator ID taking action.",
    )
    notes: Optional[str] = Field(
        default=None,
        description="Investigator case notes.",
    )


# =============================================================================
# 5. Health & Telemetry Summary Schemas
# =============================================================================

class HealthCheckResponse(BaseModel):
    r"""
    System health, active entity counts, and benchmark SLA statistics.
    """
    status: str = Field(
        default="healthy",
        description="Service health indicator.",
    )
    version: str = Field(
        default="0.1.0",
        description="Microservice API version.",
    )
    timestamp: datetime = Field(
        ...,
        description="Health check timestamp in UTC.",
    )
    graph_engine: Dict[str, Any] = Field(
        default_factory=dict,
        description="Graph state metrics (node_count, edge_count, default_ttl).",
    )
    telemetry_summary: Dict[str, Any] = Field(
        default_factory=dict,
        description="Running latency benchmarks and SLA compliance rates.",
    )
