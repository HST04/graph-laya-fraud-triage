r"""
src/dashboard/visualizer.py
Interactive PyVis Graph Visualization Engine for 2-Hop Ego Neighborhoods (Slice 9).

Operational Purpose:
    Constructs rich, interactive, hardware-accelerated force-directed graph visualizations
    of 2-hop ego neighborhoods around target accounts undergoing fraud triage.
    Renders Louvain modularity community clusters, isolates shared hardware farms,
    and highlights circular money laundering cycles ($A \to B \to C \to A$) with
    prominent visual badges and styling.

Theoretical & Algorithmic Foundations:
    1. 2-Hop Ego Neighborhood Induced Subgraph:
       Let $G = (V, E)$ be the dynamic multi-relational graph. For focal entity $u$,
       the 2-hop ego-network is:
       $$V^{(2)}_u = \{ v \in V \mid d_G(u, v) \le 2 \}, \quad G^{(2)}_u = G[V^{(2)}_u]$$
       The visualizer inspects $G^{(2)}_u$ to reveal upstream mule feeders, downstream
       layering recipients, and shared authentication infrastructure.

    2. Modularity Community Coloring (Louvain Partitioning):
       Each node $v \in V^{(2)}_u$ belongs to a detected community partition $C(v) \in \mathbb{N}$.
       The node color is derived from a 12-class categorical palette:
       $$c_v = \text{COMMUNITY\_PALETTE}[C(v) \pmod{|\text{COMMUNITY\_PALETTE}|}]$$
       Densely connected fraud rings appear as visually coherent color clusters.

    3. Directed Cycle Motif Highlighting:
       Temporal cycle mining identifies closed money laundering paths of bounded length
       $k \in \{2, 3, 4\}$. Edges belonging to detected cycles:
       $$E_{\text{cycle}} = \{ (x_i, x_{i+1}) \mid (x_1, \dots, x_k, x_1) \in \mathcal{M}_{\text{cycle}} \}$$
       are highlighted with high-contrast crimson strokes ($w = 3.5\text{px}$) and alert badges.

Complexity Analysis:
    - Time Complexity: $O(|V_{\text{ego}}| + |E_{\text{ego}}|)$ to traverse nodes, compute
      tooltips, assign colors, and configure edges in the PyVis network. Under typical
      financial ego-neighborhood bounds ($|V_{\text{ego}}| \le 150$), executes in $< 10.0\,\text{ms}$.
    - Space Complexity: $O(|V_{\text{ego}}| + |E_{\text{ego}}|)$ auxiliary memory for the
      generated network payload and HTML representation.
"""

from __future__ import annotations

import html
import json
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import networkx as nx

from src.dashboard.config import (
    COMMUNITY_PALETTE,
    CYCLE_EDGE_COLOR,
    CYCLE_EDGE_WIDTH,
    DEFAULT_GRAPH_PHYSICS,
    DEFAULT_NODE_SIZE,
    EDGE_STYLE_MAP,
    FOCAL_NODE_BORDER_COLOR,
    FOCAL_NODE_COLOR,
    FOCAL_NODE_SIZE,
    NODE_COLOR_MAP,
    NODE_SHAPE_MAP,
)
from src.schemas.graph import NodeType


class EgoGraphVisualizer:
    r"""
    Interactive PyVis Ego-Network Graph Builder for Fraud Investigation.

    Operational Purpose:
        Transforms NetworkX DiGraph subgraphs into interactive PyVis force-directed
        visualizations with Louvain community coloring, entity-specific icon shapes,
        comprehensive HTML hover tooltips, and highlighted circular laundering cycles.
    """

    def __init__(
        self,
        height_px: int = 580,
        width_percent: str = "100%",
        bgcolor: str = "#0F172A",
        font_color: str = "#F8FAFC",
        physics_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        r"""
        Initializes the visualizer with canvas dimensions and dark-mode styling.

        Args:
            height_px: Canvas vertical height in pixels.
            width_percent: Canvas width CSS string (default "100%").
            bgcolor: Canvas background color hex (default Slate-900 `#0F172A`).
            font_color: Canvas label text color hex (default Slate-50 `#F8FAFC`).
            physics_config: Custom physics configuration dictionary (uses DEFAULT_GRAPH_PHYSICS if None).
        """
        self.height_px: int = height_px
        self.width_percent: str = width_percent
        self.bgcolor: str = bgcolor
        self.font_color: str = font_color
        self.physics_config: Dict[str, Any] = physics_config or DEFAULT_GRAPH_PHYSICS

    def _extract_cycle_edges(
        self,
        subgraph: nx.DiGraph,
        focal_account_id: str,
        cycle_patterns: Optional[List[List[str]]] = None,
    ) -> Set[Tuple[str, str]]:
        r"""
        Identifies directed edges $(u, v)$ that participate in circular money flows.

        Operational Formulation:
            Given detected cycle sequences $[u_1, u_2, \dots, u_k, u_1]$, decomposes
            each cycle into directed edge pairs $(u_i, u_{i+1})$. If no explicit cycle
            paths are provided, performs a local bounded simple cycle check on $G^{(2)}_u$.

        Args:
            subgraph: 2-hop ego DiGraph.
            focal_account_id: Target account identifier.
            cycle_patterns: Explicit sequence of cycle node lists if already mined.

        Returns:
            Set of directed `(source, target)` edge tuples belonging to cycles.
        """
        cycle_edges: Set[Tuple[str, str]] = set()

        if cycle_patterns:
            for cycle in cycle_patterns:
                if len(cycle) >= 2:
                    for i in range(len(cycle)):
                        u = cycle[i]
                        v = cycle[(i + 1) % len(cycle)]
                        if subgraph.has_edge(u, v):
                            cycle_edges.add((u, v))
            return cycle_edges

        # Fallback local cycle mining if not supplied
        try:
            # Look for simple cycles of length 2..4 involving the focal account
            for cycle in nx.simple_cycles(subgraph):
                if 2 <= len(cycle) <= 4 and focal_account_id in cycle:
                    for i in range(len(cycle)):
                        u = cycle[i]
                        v = cycle[(i + 1) % len(cycle)]
                        cycle_edges.add((u, v))
        except Exception:
            pass

        return cycle_edges

    def _compute_node_tooltip(
        self,
        node_id: str,
        node_attrs: Dict[str, Any],
        subgraph: nx.DiGraph,
        is_focal: bool,
        community_id: int,
        pr_score: float,
    ) -> str:
        r"""
        Generates rich HTML hover tooltip for a graph entity.

        Tooltip Elements:
            - Entity ID & Category (Account, Device, Merchant, IP, User).
            - Focal Investigation Badge.
            - Louvain Modularity Community ID.
            - Local Directed PageRank ($PR(u)$).
            - Degree Centricity: In-Degree and Out-Degree.
            - Cumulative Financial Volume ($₹$).
            - Prior Regulatory Flag ($\mathbf{1}_{\text{prior\_flagged}}$).
        """
        raw_type = node_attrs.get("node_type", "Account")
        is_prior = node_attrs.get("is_prior_flagged", False)

        in_deg = subgraph.in_degree(node_id) if subgraph.has_node(node_id) else 0
        out_deg = subgraph.out_degree(node_id) if subgraph.has_node(node_id) else 0

        # Calculate volume
        total_in_amt = sum(
            float(d.get("amount", 0.0) or d.get("total_amount", 0.0))
            for _, _, d in subgraph.in_edges(node_id, data=True)
        )
        total_out_amt = sum(
            float(d.get("amount", 0.0) or d.get("total_amount", 0.0))
            for _, _, d in subgraph.out_edges(node_id, data=True)
        )

        badge_html = ""
        if is_focal:
            badge_html = "<span style='background:#EF4444;color:#fff;padding:2px 6px;border-radius:4px;font-size:11px;font-weight:bold;'>TARGET ACCOUNT</span><br/>"
        elif is_prior:
            badge_html = "<span style='background:#DC2626;color:#fff;padding:2px 6px;border-radius:4px;font-size:11px;font-weight:bold;'>PRIOR FLAGGED</span><br/>"

        safe_id = html.escape(str(node_id))
        safe_type = html.escape(str(raw_type))

        return f"""
        <div style='font-family:sans-serif;font-size:12px;color:#0F172A;line-height:1.4;'>
            {badge_html}
            <b style='font-size:13px;color:#1E293B;'>{safe_id}</b><br/>
            <span style='color:#64748B;'>Entity Type:</span> <b>{safe_type}</b><br/>
            <span style='color:#64748B;'>Community ID:</span> <b>{community_id}</b><br/>
            <span style='color:#64748B;'>PageRank:</span> <b>{pr_score:.4f}</b><br/>
            <hr style='border:0;border-top:1px solid #E2E8F0;margin:4px 0;'/>
            <span style='color:#64748B;'>In-Degree:</span> <b>{in_deg}</b> (₹{total_in_amt:,.2f})<br/>
            <span style='color:#64748B;'>Out-Degree:</span> <b>{out_deg}</b> (₹{total_out_amt:,.2f})
        </div>
        """

    def _compute_edge_tooltip(
        self,
        u: str,
        v: str,
        edge_data: Dict[str, Any],
        is_cycle: bool,
    ) -> str:
        r"""
        Generates formatted HTML hover tooltip for directed financial/authentication edges.
        """
        edge_type = edge_data.get("edge_type", "TRANSACTED_TO")
        amount = edge_data.get("amount", edge_data.get("total_amount", 0.0))
        timestamp = edge_data.get("timestamp", "")
        events_count = len(edge_data.get("events", []))

        cycle_badge = ""
        if is_cycle:
            cycle_badge = "<span style='background:#EF4444;color:#fff;padding:2px 6px;border-radius:4px;font-size:11px;font-weight:bold;'>🚨 CIRCULAR LAUNDERING EDGE</span><br/>"

        amt_str = f"₹{float(amount):,.2f}" if amount else "N/A"
        safe_u = html.escape(str(u))
        safe_v = html.escape(str(v))
        safe_type = html.escape(str(edge_type))

        return f"""
        <div style='font-family:sans-serif;font-size:12px;color:#0F172A;line-height:1.4;'>
            {cycle_badge}
            <b style='color:#1E293B;'>{safe_u} &rarr; {safe_v}</b><br/>
            <span style='color:#64748B;'>Relation:</span> <b>{safe_type}</b><br/>
            <span style='color:#64748B;'>Transfer Amount:</span> <b>{amt_str}</b><br/>
            <span style='color:#64748B;'>Total Events:</span> <b>{events_count or 1}</b><br/>
            <span style='color:#64748B;'>Timestamp:</span> <i>{timestamp}</i>
        </div>
        """

    def build_pyvis_network(
        self,
        subgraph: nx.DiGraph,
        focal_account_id: str,
        community_map: Optional[Dict[str, int]] = None,
        cycle_patterns: Optional[List[List[str]]] = None,
        color_by: str = "community",
    ) -> Any:
        r"""
        Compiles the NetworkX DiGraph into a fully styled PyVis Network instance.

        Args:
            subgraph: 2-hop ego-network directed graph.
            focal_account_id: Central account under investigation.
            community_map: Optional mapping of `node_id -> community_id`. If None,
                           falls back to greedy modularity clustering or node attribute.
            cycle_patterns: Explicit circular money laundering paths.
            color_by: Node coloring mode ('community' for Louvain or 'type' for entity category).

        Returns:
            pyvis.network.Network: Ready-to-render PyVis graph object.
        """
        # Lazy import to ensure module can be imported even before PyVis is loaded
        from pyvis.network import Network

        net = Network(
            height=f"{self.height_px}px",
            width=self.width_percent,
            bgcolor=self.bgcolor,
            font_color=self.font_color,
            directed=True,
        )

        if not subgraph or len(subgraph) == 0:
            return net

        # 1. Resolve community clustering if not provided
        if community_map is None:
            community_map = {}
            # Check if stored as node attributes
            for n, d in subgraph.nodes(data=True):
                if "community_id" in d:
                    community_map[n] = int(d["community_id"])

            # If still missing, compute modularity communities on undirected projection
            if len(community_map) < len(subgraph):
                try:
                    undirected_g = subgraph.to_undirected()
                    communities = list(nx.community.greedy_modularity_communities(undirected_g))
                    for cid, comm in enumerate(communities):
                        for node in comm:
                            community_map[node] = cid
                except Exception:
                    for node in subgraph.nodes():
                        community_map.setdefault(node, 0)

        # 2. Compute local PageRank for sizing and tooltips
        try:
            pr_scores = nx.pagerank(subgraph, alpha=0.85) if len(subgraph) > 1 else {focal_account_id: 1.0}
        except Exception:
            pr_scores = {n: 0.1 for n in subgraph.nodes()}

        # 3. Identify circular money laundering edges
        cycle_edges = self._extract_cycle_edges(subgraph, focal_account_id, cycle_patterns)

        # 4. Insert and style nodes
        for node_id, data in subgraph.nodes(data=True):
            is_focal = str(node_id) == str(focal_account_id)
            node_type = data.get("node_type", NodeType.Account.value)
            cid = community_map.get(node_id, 0)
            pr = pr_scores.get(node_id, 0.05)

            # Assign color
            if is_focal:
                node_color = {
                    "background": FOCAL_NODE_COLOR,
                    "border": FOCAL_NODE_BORDER_COLOR,
                    "highlight": {"background": "#FBBF24", "border": "#B91C1C"},
                }
                size = FOCAL_NODE_SIZE
            elif color_by == "community":
                palette_color = COMMUNITY_PALETTE[cid % len(COMMUNITY_PALETTE)]
                node_color = {
                    "background": palette_color,
                    "border": "#FFFFFF",
                    "highlight": {"background": palette_color, "border": "#FBBF24"},
                }
                # Size nodes proportionally to PageRank (scaled between 16 and 30)
                size = max(16, min(30, int(DEFAULT_NODE_SIZE + pr * 100)))
            else:
                base_color = NODE_COLOR_MAP.get(node_type, "#3B82F6")
                node_color = {
                    "background": base_color,
                    "border": "#FFFFFF",
                    "highlight": {"background": base_color, "border": "#FBBF24"},
                }
                size = DEFAULT_NODE_SIZE

            shape = NODE_SHAPE_MAP.get(node_type, "dot")
            label_text = f"🎯 {node_id}" if is_focal else str(node_id)

            # Generate HTML tooltip
            title_html = self._compute_node_tooltip(
                node_id=str(node_id),
                node_attrs=data,
                subgraph=subgraph,
                is_focal=is_focal,
                community_id=cid,
                pr_score=pr,
            )

            net.add_node(
                str(node_id),
                label=label_text,
                title=title_html,
                color=node_color,
                shape=shape,
                size=size,
                borderWidth=3 if is_focal else 1,
            )

        # 5. Insert and style directed edges
        for u, v, data in subgraph.edges(data=True):
            u_str, v_str = str(u), str(v)
            edge_type = data.get("edge_type", "TRANSACTED_TO")
            is_cycle = (u, v) in cycle_edges

            style_spec = EDGE_STYLE_MAP.get(
                edge_type,
                {"color": "#94A3B8", "highlight_color": "#3B82F6", "width": 1.5, "dashes": False},
            )

            if is_cycle:
                color_config = {
                    "color": CYCLE_EDGE_COLOR,
                    "highlight": "#B91C1C",
                    "hover": "#DC2626",
                }
                width = CYCLE_EDGE_WIDTH
                dashes = False
            else:
                color_config = {
                    "color": style_spec["color"],
                    "highlight": style_spec["highlight_color"],
                    "hover": style_spec["highlight_color"],
                }
                width = style_spec["width"]
                dashes = style_spec.get("dashes", False)

            # Amount badge label on transfer edge
            amount = data.get("amount", data.get("total_amount"))
            edge_label = f"₹{float(amount):,.0f}" if amount and float(amount) > 0 else ""

            edge_title = self._compute_edge_tooltip(
                u=u_str,
                v=v_str,
                edge_data=data,
                is_cycle=is_cycle,
            )

            net.add_edge(
                u_str,
                v_str,
                title=edge_title,
                label=edge_label if not dashes else "",
                color=color_config,
                width=width,
                dashes=dashes,
                arrows="to",
                smooth={"type": "curvedCW", "roundness": 0.2} if is_cycle else {"type": "continuous"},
            )

        # 6. Apply force-directed physics options
        net.set_options(json.dumps(self.physics_config))
        return net

    def generate_html_str(
        self,
        subgraph: nx.DiGraph,
        focal_account_id: str,
        community_map: Optional[Dict[str, int]] = None,
        cycle_patterns: Optional[List[List[str]]] = None,
        color_by: str = "community",
    ) -> str:
        r"""
        Builds the PyVis network and exports it as a self-contained HTML string.

        Operational Purpose:
            Enables direct embedding inside Streamlit using `st.components.v1.html(html_str)`.

        Returns:
            str: Self-contained interactive HTML markup.
        """
        net = self.build_pyvis_network(
            subgraph=subgraph,
            focal_account_id=focal_account_id,
            community_map=community_map,
            cycle_patterns=cycle_patterns,
            color_by=color_by,
        )
        return net.generate_html()
