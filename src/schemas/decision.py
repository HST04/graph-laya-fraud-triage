r"""
src/schemas/decision.py
Laya Typed Decision Contracts, Routing Actions, and Audit Trail Schemas.

Operational Purpose:
    Defines the strongly-typed contracts for Laya's non-autoregressive decision heads
    (choice, score, noul), downstream operational policy routing actions, and
    immutable audit records for SAR (Suspicious Activity Report) compliance.

Mathematical & Theoretical Foundations:
    1. ModernBERT Non-Autoregressive Typed Heads:
       Instead of open-ended generative token sampling, Laya evaluates decisions
       via specialized classification and regression heads atop ModernBERT pooled embeddings $h_{[CLS]}$:
         - Choice Head (Risk Category):
           $$P(y = c_k \\mid X, Q) = \\frac{\\exp(z_k / T)}{\\sum_{j=1}^K \\exp(z_j / T)}, \\quad c_k \\in \\{\\text{Low}, \\text{Medium}, \\text{High}, \\text{Critical}\\}$$
         - Score Head (Urgency):
           $$\\mathbb{E}[S] = \\sum_{s=1}^S s \\cdot p_s, \\quad s \\in \\{1, 2, 3, 4, 5\\}$$
         - Noul Head (Account Freeze):
           $$P(\\text{freeze} = \\text{true}) = \\sigma(z_{\\text{noul}} / T)$$

    2. Temperature Calibration & Expected Calibration Error (ECE):
       Post-hoc temperature parameter $T^*$ minimizes negative log-likelihood on validation data:
       $$T^* = \\arg\\min_T - \\sum_{i=1}^{N_{\\text{val}}} \\log P(y_i \\mid X_i, Q; T)$$
       Ensuring well-calibrated posterior probabilities with $\\text{ECE} < 0.03$.

    3. Policy Routing Thresholds (Fixed Policy):
       - $P(\\text{Low}) \\ge 0.90 \\implies$ AUTO_APPROVE (0ms friction)
       - $P(\\text{Medium}) \\ge 0.50 \\implies$ STEP_UP_2FA (Step-up auth)
       - $P(\\text{High}) \\ge 0.60 \\implies$ PRIORITY_ANALYST_QUEUE (Analyst queue)
       - $P(\\text{Critical}) \\ge 0.70$ OR $\\text{freeze} = \\text{true} \\implies$ INSTANT_PROVISIONAL_FREEZE
"""

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Dict, Optional
from pydantic import BaseModel, Field


class RiskCategory(str, Enum):
    """
    Categorical fraud risk classification produced by Laya's choice head.

    Operational Context:
        - Low: Legitimate transaction pattern, normal graph topology, no cycles.
        - Medium: Elevated velocity or novel device association, but no circular rings.
        - High: Connected to suspected mule cluster or bridge node with high betweenness.
        - Critical: Active participant in temporal circular laundering ring or device farm.
    """
    Low = "Low"
    Medium = "Medium"
    High = "High"
    Critical = "Critical"


class RoutingAction(str, Enum):
    """
    Deterministic operational routing decisions derived from calibrated probabilities.

    Operational Context:
        Directs downstream fintech systems to take immediate mechanical actions
        without manual intervention bottlenecks.
    """
    AUTO_APPROVE = "AUTO_APPROVE"                          # Zero-delay automatic clearance
    STEP_UP_2FA = "STEP_UP_2FA"                            # Trigger biometric / OTP challenge
    PRIORITY_ANALYST_QUEUE = "PRIORITY_ANALYST_QUEUE"      # Enqueue for human fraud analyst review
    INSTANT_PROVISIONAL_FREEZE = "INSTANT_PROVISIONAL_FREEZE"  # Immediate provisional hold on debit transfers


class LayaTriageDecision(BaseModel):
    """
    Native Laya Schema Model for Single-Pass Structured Evaluation.

    Operational Purpose:
        Directly compatible with Laya SDK (`laya.decide(runner, state, schema=LayaTriageDecision)`
        and `laya.structured.questions_from_pydantic`). When passed to Laya, its fields
        are automatically translated into native `choice`, `score`, and `noul` heads.

    Fields:
        fraud_risk_triage: Categorical risk level ('Low', 'Medium', 'High', 'Critical').
        manual_review_urgency: Integer urgency score bounded between 1 (routine) and 5 (immediate).
        freeze_account: Boolean indicating whether account transfers should be frozen immediately.
    """
    fraud_risk_triage: RiskCategory = Field(
        ...,
        description="What is the fraud risk triage category for this account based on its graph topology and velocity?"
    )
    manual_review_urgency: int = Field(
        ...,
        ge=1,
        le=5,
        description="What is the operational urgency for manual investigation from 1 to 5?"
    )
    freeze_account: bool = Field(
        ...,
        description="Should outgoing transfers from this account be provisionally frozen?"
    )


class DecisionResult(BaseModel):
    """
    Compiled Real-Time Triage Decision Result Contract.

    Operational Purpose:
        Aggregates Laya's multi-head outputs, calibrated probability distributions,
        derived policy routing actions, and latency telemetry into a complete response.

    Complexity:
        - Time: O(1) assembly.
        - Space: O(1) memory footprint (< 1KB).

    Attributes:
        account_id: Unique account identifier under evaluation.
        risk_category: Assigned categorical risk classification.
        urgency_score: Calculated expected urgency score (1.0 to 5.0).
        freeze_account: Flag indicating whether provisional account freeze was triggered.
        probabilities: Calibrated posterior probabilities across risk categories.
        routing_action: Deterministic policy routing action taken.
        latency_breakdown_ms: Granular phase latencies (graph, synth, laya, total).
        timestamp: Timestamp of decision evaluation in UTC.
    """
    account_id: str = Field(
        ...,
        min_length=1,
        description="Target account identifier."
    )
    risk_category: RiskCategory = Field(
        ...,
        description="Evaluated primary fraud risk category."
    )
    urgency_score: float = Field(
        ...,
        ge=1.0,
        le=5.0,
        description="Continuous expected urgency score on scale [1.0, 5.0]."
    )
    freeze_account: bool = Field(
        ...,
        description="Whether an immediate provisional freeze is recommended."
    )
    probabilities: Dict[str, float] = Field(
        default_factory=dict,
        description="Posterior probability distribution across RiskCategory classes."
    )
    routing_action: RoutingAction = Field(
        ...,
        description="Derived operational routing policy action."
    )
    latency_breakdown_ms: Dict[str, float] = Field(
        default_factory=dict,
        description="Granular stage latencies in milliseconds (e.g. {'graph_ms': 8.2, 'laya_ms': 18.4})."
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Decision execution timestamp in UTC."
    )


class AuditRecord(BaseModel):
    """
    Immutable Compliance & SAR Audit Trail Record.

    Operational Purpose:
        Represents an immutable ledger record stored in SQLite for regulatory audit,
        model monitoring, and Suspicious Activity Report (SAR) filing.

    Complexity:
        - Validation: O(1).
        - Persistence: O(1) row insert in SQLite store.

    Attributes:
        record_id: Unique audit record UUID.
        account_id: Account identifier evaluated.
        event_id: Originating transaction or ingestion event ID (if applicable).
        decision: Evaluated risk category.
        urgency_score: Expected urgency score.
        probabilities: Calibrated probability dictionary.
        routing_action: Prescribed operational action.
        freeze_account: Whether transfer freeze was enacted.
        latency_ms: Total end-to-end evaluation latency in milliseconds.
        created_at: Ledger write timestamp in UTC.
        flagged_for_sar: Whether this record has been flagged for regulatory SAR filing.
    """
    record_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique immutable audit record UUID."
    )
    account_id: str = Field(
        ...,
        min_length=1,
        description="Target account identifier."
    )
    event_id: Optional[str] = Field(
        default=None,
        description="Originating transaction event identifier."
    )
    decision: RiskCategory = Field(
        ...,
        description="Evaluated fraud risk classification."
    )
    urgency_score: float = Field(
        ...,
        ge=1.0,
        le=5.0,
        description="Continuous expected urgency score on scale [1.0, 5.0]."
    )
    probabilities: Dict[str, float] = Field(
        default_factory=dict,
        description="Posterior probability dictionary across risk categories."
    )
    routing_action: RoutingAction = Field(
        ...,
        description="Applied operational routing policy action."
    )
    freeze_account: bool = Field(
        ...,
        description="Whether provisional freeze was initiated."
    )
    latency_ms: float = Field(
        ...,
        ge=0.0,
        description="End-to-end processing latency in milliseconds."
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Audit record creation timestamp in UTC."
    )
    flagged_for_sar: bool = Field(
        default=False,
        description="Whether this transaction/account is flagged for formal SAR filing."
    )
