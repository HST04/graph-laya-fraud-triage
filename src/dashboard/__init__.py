r"""
src/dashboard/__init__.py
Interactive Streamlit Fraud Triage Dashboard and Human-in-the-Loop Workbench (Slice 9).

Modules:
    - config: Visual aesthetics, color schemes, SLA thresholds, and layout configuration.
    - visualizer: PyVis interactive ego-network graph builder with Louvain & cycle highlighting.
    - components: Modular Streamlit UI widgets (telemetry bars, decision heads, SAR forms).
    - service: Business logic and data access layer wrapping the triage pipeline and audit DB.
    - app: Main Streamlit application entry point.
"""

from src.dashboard.config import (
    COMMUNITY_PALETTE,
    DEFAULT_GRAPH_PHYSICS,
    E2E_SLA_TARGET_MS,
    GRAPH_SLA_TARGET_MS,
    NODE_COLOR_MAP,
    RISK_COLOR_MAP,
)

__all__ = [
    "COMMUNITY_PALETTE",
    "DEFAULT_GRAPH_PHYSICS",
    "E2E_SLA_TARGET_MS",
    "GRAPH_SLA_TARGET_MS",
    "NODE_COLOR_MAP",
    "RISK_COLOR_MAP",
]
