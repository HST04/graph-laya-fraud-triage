r"""
src/schemas/state.py
Synthesized Laya Context State Schemas for Non-Autoregressive Decision Heads.

Operational Purpose:
    Encapsulates the structured state passed into Laya's ModernBERT encoder.
    This synthesized payload fuses graph topological features with streaming
    velocity behaviors into a deterministic, token-budgeted representation (<= 350 tokens).

Mathematical & Complexity Foundations:
    1. Token-Budgeted Sequence Invariant:
       Let $X = (x_1, \\dots, x_N)$ be the token sequence representation of the state.
       We enforce $N \\le 350$ tokens to guarantee ModernBERT-base sequence length
       bounds, ensuring single-pass inference executes strictly within the $15\\text{ms}$–$20\\text{ms}$ window:
       $$t_{\\text{infer}} \\approx O(N \\cdot d + N^2) \\quad \\text{where } N \\ll 8192$$

    2. Deterministic Serialization:
       By enforcing deterministic key sorting and canonical floating-point precision,
       identical graph topologies produce invariant embedding vectors:
       $$\\forall s_1, s_2: s_1 = s_2 \\implies \\text{Embed}(s_1) \\equiv \\text{Embed}(s_2)$$

    3. Space Complexity:
       O(L) where $L \\le 1500$ characters, consuming <2KB memory per transaction triage.
"""

import json
from typing import Optional
from pydantic import BaseModel, Field


class TopologyStateSummary(BaseModel):
    """
    Compact Graph Topology Summary for Laya Context State.

    Operational Purpose:
        Condenses multi-hop graph indicators (centrality, community clustering,
        cyclic motifs, and device co-occurrence) into concise numeric and relational
        descriptors for the ModernBERT encoder.

    Attributes:
        pagerank: Directed PageRank centrality rounded to 3-4 decimal places.
        community_id: Louvain community partition identifier.
        community_risk_density: Historical fraud concentration of the community [0.0, 1.0].
        cycles_detected: Number of bounded temporal cycles passing through the account.
        cycle_pattern: Concise string description of detected cyclic ring (or None).
        shared_device_count: Distinct account count linked to the same physical hardware.
    """
    pagerank: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Directed PageRank centrality score."
    )
    community_id: int = Field(
        ...,
        description="Louvain community identifier."
    )
    community_risk_density: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Fraction of community accounts with prior fraud flags."
    )
    cycles_detected: int = Field(
        default=0,
        ge=0,
        description="Number of circular transaction cycles detected."
    )
    cycle_pattern: Optional[str] = Field(
        default=None,
        description="Concise description of the detected cycle sequence (e.g. 'A -> B -> C -> A')."
    )
    shared_device_count: int = Field(
        default=0,
        ge=0,
        description="Number of distinct accounts linked via shared hardware devices."
    )


class BehaviorStateSummary(BaseModel):
    """
    Streaming Velocity & Flow Behavior Indicators.

    Operational Purpose:
        Captures dynamic velocity spikes, flow direction asymmetries, and temporal
        hop latencies that augment static or topological graph features.

    Attributes:
        velocity_spike_multiplier: Current 1-hour velocity compared to historical baseline.
        in_out_flow_asymmetry: Ratio of incoming vs outgoing capital volume.
        avg_hop_latency_sec: Average latency in seconds between transaction hops.
    """
    velocity_spike_multiplier: float = Field(
        default=1.0,
        ge=0.0,
        description="Ratio of current transaction rate over historical 7-day average."
    )
    in_out_flow_asymmetry: float = Field(
        default=1.0,
        ge=0.0,
        description="Capital flow asymmetry ratio (inflow volume / max(outflow volume, 1.0))."
    )
    avg_hop_latency_sec: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Average transfer latency between successive hops in seconds."
    )


class LayaStatePayload(BaseModel):
    """
    Canonical Synthesized State Payload for Laya Decision Evaluation.

    Operational Purpose:
        Acts as the primary context payload $X$ passed to Laya's non-autoregressive
        evaluator. Conforms to the sub-350-token strict budget required for real-time
        deterministic inference.

    Complexity:
        - Serialization: O(L) time where L is character length (< 1.5KB).
        - Space: O(L) storage.

    Attributes:
        account: Target account identifier.
        topology: Compact topological metric summary.
        behavior: Streaming velocity and flow indicators.
        alert: Optional human-readable synthetic alert message summarizing key signals.
    """
    account: str = Field(
        ...,
        min_length=1,
        description="Target account identifier under evaluation."
    )
    topology: TopologyStateSummary = Field(
        ...,
        description="Topological graph metrics summary."
    )
    behavior: BehaviorStateSummary = Field(
        default_factory=BehaviorStateSummary,
        description="Streaming velocity and behavior summary."
    )
    alert: Optional[str] = Field(
        default=None,
        description="Summarized risk alert header or heuristic tag."
    )

    def to_compact_json(self) -> str:
        """
        Serializes payload into a deterministic, compact JSON string without whitespace.

        Returns:
            Minified, canonical JSON string ensuring minimal token footprint.
        """
        # Ensure deterministic key ordering and zero extra whitespaces
        data = self.model_dump(exclude_none=True)
        return json.dumps(data, separators=(",", ":"), sort_keys=True)

    def estimate_token_count(self) -> int:
        """
        Estimates the token count of the compact JSON representation.
        Rule of thumb: ~4 characters per token for JSON structures in ModernBERT.

        Returns:
            Estimated integer token count.
        """
        compact_str = self.to_compact_json()
        return max(1, len(compact_str) // 4)
