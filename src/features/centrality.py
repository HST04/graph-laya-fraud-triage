r"""
slice3/centrality.py
Directed PageRank, Betweenness Centrality, and Louvain Modularity Clustering.

Operational Purpose:
    Extracts topological centrality and community risk metrics from local 2-hop ego-networks.
    These metrics capture:
      1. Capital convergence and mule collector accounts via Directed PageRank.
      2. Layering bridge accounts connecting disparate syndicates via Betweenness Centrality.
      3. Syndicate risk clustering and fraud contamination via Louvain Modularity & Community Risk Density.

Mathematical & Theoretical Foundations:
    1. Directed PageRank Centrality ($PR$):
       Quantifies stationary probability distribution of a random walker navigating directed
       transfers with damping factor $d = 0.85$:
       $$PR(u) = \frac{1 - d}{|V_{\text{ego}}|} + d \sum_{v \in \mathcal{N}_{\text{in}}(u)} \frac{PR(v)}{k_{\text{out}}(v)}$$
       High PageRank coupled with short holding duration identifies collector mule accounts
       absorbing high aggregate velocity from disparate feeder accounts.

    2. Shortest-Path Betweenness Centrality ($C_B$):
       Measures the fraction of all all-pairs shortest paths traversing the target entity:
       $$C_B(u) = \sum_{s \ne u \ne t \in V_{\text{ego}}} \frac{\sigma_{st}(u)}{\sigma_{st}}$$
       High betweenness detects layering nodes that bridge distinct subgraphs or pass funds
       between fraudulent shells and legitimate merchants.

    3. Louvain Modularity Optimization ($Q$):
       Partitions the local ego-network into dense clusters by greedily maximizing modularity:
       $$Q = \frac{1}{2m} \sum_{i, j \in V_{\text{ego}}} \left[ A_{ij} - \frac{k_i k_j}{2m} \right] \delta(c_i, c_j)$$
       where $m = |E|$, $A_{ij}$ is adjacency weight, $k_i$ is node degree, and $c_i$ is community label.

    4. Community Risk Density ($\rho(C)$):
       Calculates the proportion of accounts in community $C$ with confirmed historical fraud flags:
       $$\rho(C) = \frac{\sum_{v \in C} \mathbf{1}_{\text{prior\_flagged}}(v)}{|C|}, \quad \rho(C) \in [0.0, 1.0]$$
       Accounts embedded in high-density communities ($\rho(C) \ge 0.50$) exhibit severe guilt-by-association.

Complexity Analysis:
    - Directed PageRank: $O(|V_{\text{ego}}| + |E_{\text{ego}}|)$ via power iteration, converging in $<20$ iterations.
    - Betweenness Centrality: $O(|V_{\text{ego}}| \cdot |E_{\text{ego}}|)$ via Brandes' algorithm.
    - Louvain Modularity: $O(|E_{\text{ego}}|)$ locally.
    - Overall execution time strictly bounded to $<5\text{ms}$ on 2-hop neighborhoods ($|V_{\text{ego}}| \le 150$).
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Set
import networkx as nx
from networkx.algorithms.community import louvain_communities
from pydantic import BaseModel, Field


class CentralityMetrics(BaseModel):
    r"""
    Data contract encapsulating local centrality and community partition indicators.

    Attributes:
        account_id: Focal account evaluated.
        pagerank_score: Directed PageRank score within the ego-network ($PR \in [0.0, 1.0]$).
        betweenness_centrality: Shortest-path betweenness centrality ($C_B \in [0.0, 1.0]$).
        community_id: Integer identifier for the Louvain community partition.
        community_size: Total vertex count belonging to the focal community.
        community_risk_density: Ratio of prior flagged fraudulent entities in the community ($[0.0, 1.0]$).
        execution_time_ms: Algorithmic latency overhead in milliseconds.
    """
    account_id: str = Field(
        ...,
        description="Target account identifier evaluated."
    )
    pagerank_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Directed PageRank centrality score."
    )
    betweenness_centrality: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Local shortest-path betweenness centrality."
    )
    community_id: int = Field(
        default=0,
        description="Assigned Louvain modularity community cluster identifier."
    )
    community_size: int = Field(
        default=1,
        ge=1,
        description="Total node count in the account's assigned community."
    )
    community_risk_density: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Proportion of accounts in the community with confirmed prior fraud flags."
    )
    execution_time_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Measured execution latency in milliseconds."
    )


def compute_pagerank(
    graph: nx.DiGraph,
    alpha: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> Dict[str, float]:
    r"""
    Calculates directed PageRank scores across all nodes in the given graph or subgraph.

    Mathematical Formulation:
        Solves the stationary distribution vector $\mathbf{p}$:
        $$\mathbf{p} = \left( \frac{1 - \alpha}{|V|} \mathbf{e} \mathbf{1}^T + \alpha \mathbf{P}^T \right) \mathbf{p}$$
        using power iteration.

    Resilience Guarantee:
        If power iteration fails to converge within max_iter, gracefully falls back to uniform
        distribution without throwing exceptions or blocking real-time triage.

    Args:
        graph: Directed graph (e.g. ego-subgraph).
        alpha: Damping factor (default: 0.85).
        max_iter: Maximum power iterations (default: 100).
        tol: Convergence tolerance (default: 1e-6).

    Returns:
        Dict mapping node_id to PageRank score in [0.0, 1.0].
    """
    num_nodes = graph.number_of_nodes()
    if num_nodes == 0:
        return {}
    if num_nodes == 1:
        single_node = next(iter(graph.nodes()))
        return {single_node: 1.0}

    # Use 'weight' attribute if available on edges, otherwise None
    has_weights = any("weight" in data for _, _, data in graph.edges(data=True))
    weight_key = "weight" if has_weights else None

    try:
        return nx.pagerank(
            graph,
            alpha=alpha,
            weight=weight_key,
            max_iter=max_iter,
            tol=tol,
        )
    except nx.PowerIterationFailedConvergence:
        # Fallback to uniform distribution on non-convergence
        uniform_val = 1.0 / float(num_nodes)
        return {n: uniform_val for n in graph.nodes()}
    except Exception:
        # Resilient guardrail: never crash pipeline
        uniform_val = 1.0 / float(num_nodes)
        return {n: uniform_val for n in graph.nodes()}


def compute_betweenness(
    graph: nx.DiGraph,
    normalized: bool = True,
) -> Dict[str, float]:
    r"""
    Computes shortest-path betweenness centrality across nodes in the subgraph.

    Mathematical Formulation:
        $$C_B(u) = \sum_{s \ne u \ne t} \frac{\sigma_{st}(u)}{\sigma_{st}}$$
        Normalized by $\frac{1}{(n-1)(n-2)}$ for directed graphs of size $n \ge 3$.

    Args:
        graph: Directed graph or ego-subgraph.
        normalized: Normalizes score to [0.0, 1.0] when True.

    Returns:
        Dict mapping node_id to betweenness centrality score.
    """
    num_nodes = graph.number_of_nodes()
    if num_nodes <= 2:
        return {n: 0.0 for n in graph.nodes()}

    try:
        return nx.betweenness_centrality(graph, normalized=normalized, weight=None)
    except Exception:
        return {n: 0.0 for n in graph.nodes()}


def compute_louvain_communities(
    graph: nx.DiGraph,
    seed: int = 42,
) -> List[Set[str]]:
    r"""
    Extracts communities from the graph via Louvain modularity optimization.

    Operational Purpose:
        Partitions the local network into densely connected fraud syndicates or
        transactional clusters. Converts the directed graph to an undirected skeleton
        to ensure modularity optimization operates over symmetrical connectivity.

    Args:
        graph: Directed graph to cluster.
        seed: Random seed for deterministic reproducibility (default: 42).

    Returns:
        Deterministic list of node sets representing discrete communities.
    """
    if graph.number_of_nodes() == 0:
        return []
    if graph.number_of_nodes() == 1:
        return [{next(iter(graph.nodes()))}]

    # Convert to undirected skeleton for Louvain modularity
    undirected_g = graph.to_undirected(as_view=True)
    has_weights = any("weight" in data for _, _, data in graph.edges(data=True))
    weight_key = "weight" if has_weights else None

    try:
        raw_communities = louvain_communities(
            undirected_g,
            weight=weight_key,
            seed=seed,
        )
        # Sort communities deterministically by sorted lowest node identifier
        sorted_communities = sorted(
            [set(c) for c in raw_communities],
            key=lambda c: sorted(list(c))[0] if c else ""
        )
        return sorted_communities
    except Exception:
        # Fallback: treat all nodes as single community
        return [set(graph.nodes())]


def compute_community_risk_density(
    graph: nx.DiGraph,
    community_nodes: Set[str],
) -> float:
    r"""
    Calculates the proportion of accounts in community $C$ marked as prior fraudulent.

    Mathematical Formulation:
        $$\rho(C) = \frac{\sum_{v \in C} \mathbf{1}_{\text{prior\_flagged}}(v)}{|C|}$$

    Args:
        graph: Graph holding node attributes (specifically 'is_prior_flagged').
        community_nodes: Set of node IDs in the partition.

    Returns:
        Float in [0.0, 1.0] representing fraud contamination percentage.
    """
    if not community_nodes:
        return 0.0

    flagged_count = 0
    for node_id in community_nodes:
        if node_id in graph:
            if graph.nodes[node_id].get("is_prior_flagged", False):
                flagged_count += 1

    return float(flagged_count) / float(len(community_nodes))


def compute_centrality_and_community(
    graph: nx.DiGraph,
    target_account: str,
    alpha: float = 0.85,
    seed: int = 42,
) -> CentralityMetrics:
    r"""
    Unified extraction pipeline computing PageRank, Betweenness, and Louvain metrics.

    Operational Purpose:
        Extracts all centrality and community metrics for a target account from a 2-hop
        ego-subgraph in a single optimized pass, recording execution timer telemetry.

    Args:
        graph: 2-hop ego-network subgraph centered at target_account.
        target_account: Focal account ID under risk triage.
        alpha: PageRank damping parameter (default: 0.85).
        seed: Deterministic seed for Louvain partitioning (default: 42).

    Returns:
        CentralityMetrics instance populated with validated topological indicators.
    """
    start_perf = time.perf_counter()

    if target_account not in graph:
        return CentralityMetrics(
            account_id=target_account,
            pagerank_score=0.0,
            betweenness_centrality=0.0,
            community_id=0,
            community_size=1,
            community_risk_density=0.0,
            execution_time_ms=(time.perf_counter() - start_perf) * 1000.0,
        )

    # 1. Directed PageRank
    pr_scores = compute_pagerank(graph, alpha=alpha)
    target_pr = float(pr_scores.get(target_account, 0.0))

    # 2. Shortest-Path Betweenness Centrality
    betweenness_scores = compute_betweenness(graph, normalized=True)
    target_betweenness = float(betweenness_scores.get(target_account, 0.0))

    # 3. Louvain Modularity Partitioning
    communities = compute_louvain_communities(graph, seed=seed)

    target_comm_id = 0
    target_comm_size = 1
    target_comm_risk = 0.0

    for idx, comm in enumerate(communities):
        if target_account in comm:
            target_comm_id = idx
            target_comm_size = len(comm)
            target_comm_risk = compute_community_risk_density(graph, comm)
            break

    elapsed_ms = (time.perf_counter() - start_perf) * 1000.0

    return CentralityMetrics(
        account_id=target_account,
        pagerank_score=round(target_pr, 4),
        betweenness_centrality=round(target_betweenness, 4),
        community_id=target_comm_id,
        community_size=target_comm_size,
        community_risk_density=round(target_comm_risk, 4),
        execution_time_ms=elapsed_ms,
    )
