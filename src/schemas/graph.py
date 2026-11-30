r"""
src/schemas/graph.py
Heterogeneous Graph Entity Types and Topological Feature Vector Schemas.

Operational Purpose:
    Defines the structural ontology of the dynamic in-memory graph (nodes and edges)
    and the topological metrics contract extracted from local ego-networks.
    These metrics capture money laundering motifs, mule hubs, bridge accounts,
    and device-sharing fraud rings in real time.

Mathematical & Theoretical Foundations:
    1. Heterogeneous Graph Schema:
       Let $G = (V, E, \\phi, \\psi)$ be a typed directed multi-relational graph where:
         - $\\phi: V \\to \\mathcal{T}_V$ with $\\mathcal{T}_V = \\{\\text{User}, \\text{Account}, \\text{Device}, \\text{Merchant}, \\text{IPAddress}\\}$.
         - $\\psi: E \\to \\mathcal{T}_E$ with $\\mathcal{T}_E = \\{\\text{TRANSACTED\\_TO}, \\text{LOGGED\\_IN\\_FROM}, \\text{ASSOCIATED\\_IP}, \\text{OWNS\\_ACCOUNT}\\}$.

    2. Louvain Modularity Optimization:
       Partitions the graph into densely connected communities maximizing modularity:
       $$\\Delta Q = \\left[ \\frac{k_{i,\\text{in}} + 2k_i^{\\text{in}}}{2m} - \\left( \\frac{k_{i,\\text{tot}} + k_i}{2m} \\right)^2 \\right] - \\left[ \\frac{k_{i,\\text{in}}}{2m} - \\left( \\frac{k_{i,\\text{tot}}}{2m} \\right)^2 - \\left( \\frac{k_i}{2m} \\right)^2 \\right]$$

    3. Community Risk Density Metric:
       Quantifies the risk concentration of the community $C$ surrounding node $u$:
       $$\\rho(C) = \\frac{\\sum_{v \\in C} \\mathbf{1}_{\\text{prior\\_flagged}}(v)}{|C|}, \\quad \\rho(C) \\in [0, 1]$$

    4. Directed PageRank Centrality:
       Quantifies capital convergence into collector mule accounts with damping factor $d = 0.85$:
       $$PR(u) = \\frac{1 - d}{|V|} + d \\sum_{v \\in \\mathcal{N}_{\\text{in}}(u)} \\frac{PR(v)}{\\text{out-degree}(v)}$$

    5. Shortest-Path Betweenness Centrality:
       Measures bridging behavior across disparate financial clusters:
       $$C_B(u) = \\sum_{s \\ne u \\ne t} \\frac{\\sigma_{st}(u)}{\\sigma_{st}}$$

    6. Temporal Cyclic Motif Mining:
       Detects circular transaction rings $u_1 \\to u_2 \\to \\dots \\to u_k \\to u_1$ of length $k \\in \\{2, 3, 4\\}$
       satisfying timestamp monotonicity $t(e_1) \\le t(e_2) \\le \\dots \\le t(e_k)$ within sliding window $\\Delta T$.
"""

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class NodeType(str, Enum):
    """
    Heterogeneous node entity types in the financial risk graph.

    Operational Context:
        Distinguishes financial actors (Accounts, Merchants, Users) from physical
        and digital infrastructure entities (Devices, IPAddresses).
    """
    User = "User"              # Individual KYC identity
    Account = "Account"        # Bank account, UPI handle, or digital wallet
    Device = "Device"          # Client hardware fingerprint, IMEI, browser canvas
    Merchant = "Merchant"      # Commercial payment receiver / merchant entity
    IPAddress = "IPAddress"    # Network IP routing address / subnet


class EdgeType(str, Enum):
    """
    Directed relational edge types connecting entities in the graph.

    Operational Context:
        Enables multi-relational traversal. A cycle is strictly defined over
        TRANSACTED_TO edges, whereas device clustering traverses LOGGED_IN_FROM.
    """
    TRANSACTED_TO = "TRANSACTED_TO"    # Directed fund transfer (AID -> AID or AID -> MID)
    LOGGED_IN_FROM = "LOGGED_IN_FROM"  # Device login association (AID -> DID)
    ASSOCIATED_IP = "ASSOCIATED_IP"    # IP network association (DID -> IP)
    OWNS_ACCOUNT = "OWNS_ACCOUNT"      # Legal identity ownership (UID -> AID)


class GraphTopologyMetrics(BaseModel):
    """
    Topological Feature Vector Extracted from 2-Hop Ego-Networks.

    Operational Purpose:
        Aggregates local graph topology around a target account under triage into
        a standardized feature vector consumed by the state synthesizer and Laya.

    Complexity:
        - Feature Vector Validation: O(1) time and space.
        - Subgraph Extraction & Metric Computation:
          - PageRank: O(|V_{ego}| + |E_{ego}|) via power iteration.
          - Louvain: O(|E_{ego}|) locally.
          - Bounded Cycle DFS: O(d_{avg}^k) for k in {2, 3, 4}.
          - Overall space complexity bounded to O(|V_{ego}| + |E_{ego}|).

    Attributes:
        account_id: Unique account identifier under evaluation.
        in_degree_1h: Incoming transaction edge count within the 1-hour window.
        out_degree_1h: Outgoing transaction edge count within the 1-hour window.
        in_out_ratio: Ratio of in-degree to out-degree ($k_{in} / \\max(k_{out}, 1)$).
        pagerank_score: Directed PageRank score within the 2-hop ego-graph ($PR \\in [0, 1]$).
        betweenness_centrality: Local shortest-path betweenness centrality ($C_B \\in [0, 1]$).
        community_id: Assigned Louvain modularity community cluster identifier.
        community_size: Number of nodes within the account's Louvain community.
        community_risk_density: Ratio of flagged fraudulent accounts in the community ($\\rho(C) \\in [0, 1]$).
        cyclic_motifs_detected: Count of temporal cycles of length 2..4 passing through this account.
        cycle_shortest_length: Length of shortest cycle found ($k \\in \\{2, 3, 4\\}$), or None if acyclic.
        shared_device_accounts: Count of other distinct accounts sharing hardware devices with this account.
        is_supernode: Boolean flag indicating if node degree exceeds supernode threshold (e.g. utility merchant).
    """
    account_id: str = Field(
        ...,
        min_length=1,
        description="Target account identifier under risk evaluation."
    )
    in_degree_1h: int = Field(
        default=0,
        ge=0,
        description="Incoming transaction edge count within the 1-hour sliding window."
    )
    out_degree_1h: int = Field(
        default=0,
        ge=0,
        description="Outgoing transaction edge count within the 1-hour sliding window."
    )
    in_out_ratio: float = Field(
        default=0.0,
        ge=0.0,
        description="Flow asymmetry ratio (in-degree / max(out-degree, 1))."
    )
    pagerank_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Directed PageRank centrality score within the local ego-graph."
    )
    betweenness_centrality: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Local betweenness centrality indicating bridge/layering account status."
    )
    community_id: int = Field(
        default=0,
        description="Assigned Louvain modularity community cluster identifier."
    )
    community_size: int = Field(
        default=1,
        ge=1,
        description="Total node count in the account's assigned Louvain community."
    )
    community_risk_density: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Proportion of accounts in the community with confirmed prior fraud flags."
    )
    cyclic_motifs_detected: int = Field(
        default=0,
        ge=0,
        description="Number of temporal directed cycles (length 2..4) traversing this account."
    )
    cycle_shortest_length: Optional[int] = Field(
        default=None,
        ge=2,
        le=4,
        description="Shortest cycle path length ($k \\in \\{2, 3, 4\\}$) or None if acyclic."
    )
    shared_device_accounts: int = Field(
        default=0,
        ge=0,
        description="Number of distinct accounts sharing hardware devices with this account."
    )
    is_supernode: bool = Field(
        default=False,
        description="Indicates whether this account is a high-degree legitimate supernode (e.g. utility merchant)."
    )
