r"""
src/dashboard/config.py
Visual Design Tokens, Color Palettes, SLA Thresholds, and PyVis Graph Configurations (Slice 9).

Operational Purpose:
    Centralizes design tokens, graph physics layouts, categorical color palettes,
    and SLA performance targets for the Streamlit fraud investigator dashboard.
    Ensures visual consistency across Louvain community clustering, entity categorization,
    circular money laundering motif highlighting, and ModernBERT decision head telemetry.

Theoretical & Visual Foundations:
    1. Louvain Modularity Color Partitioning:
       Entities belonging to distinct modularity communities $C_i \in \mathcal{C}$ are
       mapped to high-contrast categorical pigments using a 12-class perceptual palette.
       $$f_{\text{color}}(c) = \text{COMMUNITY\_PALETTE}[c \pmod{|\text{COMMUNITY\_PALETTE}|}]$$

    2. Cycle Laundering Motif Highlighting:
       Directed edges $(u, v)$ identified within bounded temporal cycles ($k \in \{2, 3, 4\}$)
       are rendered with an eye-catching crimson stroke ($w = 3.5\text{px}$) and pulsing arrows
       to immediately direct investigator attention to circular money routing.

    3. Performance SLA Thresholds:
       - Feature Extraction SLA: $t_{\text{graph}} < 15.0\,\text{ms}$
       - End-to-End Triage SLA: $t_{\text{total}} < 40.0\,\text{ms}$

Complexity:
    - Time Complexity: $O(1)$ constant time dictionary/list lookup for all design tokens.
    - Space Complexity: $O(1)$ memory allocation for configuration constants.
"""

from __future__ import annotations

from typing import Any, Dict, List
from pydantic import BaseModel, Field

from src.schemas.decision import RiskCategory, RoutingAction
from src.schemas.graph import NodeType


# =============================================================================
# 1. Performance SLAs & Thresholds
# =============================================================================

GRAPH_SLA_TARGET_MS: float = 15.0
E2E_SLA_TARGET_MS: float = 40.0


# =============================================================================
# 2. Risk & Routing Color Tokens
# =============================================================================

RISK_COLOR_MAP: Dict[str, str] = {
    RiskCategory.Low.value: "#10B981",       # Emerald green
    RiskCategory.Medium.value: "#F59E0B",    # Amber
    RiskCategory.High.value: "#F97316",      # Bright Orange
    RiskCategory.Critical.value: "#EF4444",  # Crimson Red
}

ROUTING_ACTION_COLOR_MAP: Dict[str, str] = {
    RoutingAction.AUTO_APPROVE.value: "#10B981",             # Emerald
    RoutingAction.STEP_UP_2FA.value: "#F59E0B",              # Amber
    RoutingAction.PRIORITY_ANALYST_QUEUE.value: "#F97316",   # Orange
    RoutingAction.INSTANT_PROVISIONAL_FREEZE.value: "#EF4444",# Crimson
}

ROUTING_ACTION_ICONS: Dict[str, str] = {
    RoutingAction.AUTO_APPROVE.value: "✅",
    RoutingAction.STEP_UP_2FA.value: "📱",
    RoutingAction.PRIORITY_ANALYST_QUEUE.value: "🔍",
    RoutingAction.INSTANT_PROVISIONAL_FREEZE.value: "🚨",
}


# =============================================================================
# 3. Entity Node Styling
# =============================================================================

NODE_COLOR_MAP: Dict[str, str] = {
    NodeType.Account.value: "#3B82F6",    # Blue
    NodeType.Device.value: "#10B981",     # Emerald
    NodeType.Merchant.value: "#8B5CF6",   # Violet
    NodeType.IPAddress.value: "#6B7280",  # Slate Gray
    NodeType.User.value: "#06B6D4",       # Cyan
}

NODE_SHAPE_MAP: Dict[str, str] = {
    NodeType.Account.value: "dot",
    NodeType.Device.value: "square",
    NodeType.Merchant.value: "triangle",
    NodeType.IPAddress.value: "diamond",
    NodeType.User.value: "icon",
}

FOCAL_NODE_COLOR: str = "#F59E0B"        # Amber Gold for investigated entity
FOCAL_NODE_BORDER_COLOR: str = "#DC2626" # Crimson border highlight
FOCAL_NODE_SIZE: int = 32
DEFAULT_NODE_SIZE: int = 20


# =============================================================================
# 4. Modularity Community Color Palette (Louvain Partitioning)
# =============================================================================

COMMUNITY_PALETTE: List[str] = [
    "#3B82F6",  # Blue
    "#10B981",  # Emerald
    "#F59E0B",  # Amber
    "#EC4899",  # Pink
    "#8B5CF6",  # Violet
    "#06B6D4",  # Cyan
    "#F97316",  # Orange
    "#84CC16",  # Lime
    "#6366F1",  # Indigo
    "#14B8A6",  # Teal
    "#D946EF",  # Fuchsia
    "#E11D48",  # Rose
]


# =============================================================================
# 5. Relational Edge Styling & Highlighting
# =============================================================================

EDGE_STYLE_MAP: Dict[str, Dict[str, Any]] = {
    "TRANSACTED_TO": {
        "color": "#94A3B8",
        "highlight_color": "#3B82F6",
        "width": 1.5,
        "dashes": False,
    },
    "LOGGED_IN_FROM": {
        "color": "#34D399",
        "highlight_color": "#10B981",
        "width": 1.2,
        "dashes": True,
    },
    "ASSOCIATED_IP": {
        "color": "#9CA3AF",
        "highlight_color": "#6B7280",
        "width": 1.0,
        "dashes": True,
    },
}

CYCLE_EDGE_COLOR: str = "#EF4444"          # Bright crimson for money laundering cycles
CYCLE_EDGE_WIDTH: float = 3.5              # Prominent edge thickness


# =============================================================================
# 6. Urgency Score Criteria Levels
# =============================================================================

URGENCY_LEVEL_DESCRIPTIONS: Dict[int, str] = {
    1: "Routine periodic review",
    2: "Standard queue (within 24 hours)",
    3: "Elevated queue (within 4 hours)",
    4: "High-priority queue (within 30 minutes)",
    5: "Emergency immediate intervention (within 5 minutes)",
}


# =============================================================================
# 7. PyVis Interactive Physics Configuration
# =============================================================================

DEFAULT_GRAPH_PHYSICS: Dict[str, Any] = {
    "physics": {
        "solver": "forceAtlas2Based",
        "forceAtlas2Based": {
            "gravitationalConstant": -50,
            "centralGravity": 0.01,
            "springLength": 100,
            "springConstant": 0.08,
            "damping": 0.4,
            "avoidOverlap": 0.5,
        },
        "maxVelocity": 50,
        "minVelocity": 0.1,
        "timestep": 0.5,
        "stabilization": {
            "enabled": True,
            "iterations": 150,
            "updateInterval": 25,
        },
    },
    "interaction": {
        "hover": True,
        "tooltipDelay": 200,
        "hideEdgesOnDrag": False,
        "zoomView": True,
        "navigationButtons": True,
    },
}


class DashboardSettings(BaseModel):
    r"""
    Strongly-typed runtime configuration settings for the triage dashboard.
    """
    refresh_rate_sec: int = Field(
        default=5,
        ge=1,
        le=60,
        description="Auto-refresh interval for the live triage queue.",
    )
    ego_radius: int = Field(
        default=2,
        ge=1,
        le=3,
        description="Ego network expansion radius in hops.",
    )
    enable_physics: bool = Field(
        default=True,
        description="Whether to enable force-directed physics animation in PyVis.",
    )
    max_audit_records: int = Field(
        default=50,
        ge=10,
        le=500,
        description="Maximum audit log records to display per page.",
    )
    graph_height_px: int = Field(
        default=580,
        ge=400,
        le=1200,
        description="Height of the PyVis interactive canvas in pixels.",
    )
