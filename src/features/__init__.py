r"""
src/features/__init__.py
Topological Feature Extraction & State Synthesis Package.

Operational Purpose:
    Exposes graph feature extraction and topological state synthesis routines:
      - Temporal cycle mining (k in {2, 3, 4})
      - Directed PageRank, betweenness centrality, and Louvain modularity clustering
      - Unified FeatureExtractor with resilient latency telemetry (<15ms SLA target)
      - Deterministic StateSynthesizer guaranteeing <= 350 tokens context representation
"""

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
from src.features.synthesizer import (
    StateSynthesizer,
    estimate_tokens,
    format_cycle_pattern,
    generate_deterministic_alert,
)

__all__ = [
    # Cycles
    "DetectedCycle",
    "CycleMiningResult",
    "find_temporal_cycles",
    # Centrality & Clustering
    "CentralityMetrics",
    "compute_pagerank",
    "compute_betweenness",
    "compute_louvain_communities",
    "compute_community_risk_density",
    "compute_centrality_and_community",
    # Extractor & Telemetry
    "FeatureExtractor",
    "FeatureExtractionTelemetry",
    "FeatureExtractionResult",
    # State Synthesizer
    "StateSynthesizer",
    "estimate_tokens",
    "format_cycle_pattern",
    "generate_deterministic_alert",
]
