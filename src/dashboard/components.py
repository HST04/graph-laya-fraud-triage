r"""
src/dashboard/components.py
Modular Streamlit UI Widgets and Human-in-the-Loop Triage Panels (Slice 9).

Operational Purpose:
    Encapsulates reusable presentation components for the fraud triage portal:
      1. SLA Telemetry breakdown ($t_{\text{graph}} < 15\text{ms}, t_{\text{total}} < 40\text{ms}$).
      2. ModernBERT decision head breakdown (choice probabilities, urgency meter, noul freeze).
      3. Asymmetric risk routing action cards with policy explanations.
      4. Graph topological feature indicators (cycles, PageRank, Louvain community risk).
      5. Human-in-the-loop SAR resolution panel for active learning and ground-truth capture.

Theoretical & Compliance Foundations:
    1. Calibrated Probability Representation:
       Laya's RLCD calibrated posteriors $P(y = c_k \mid X, Q)$ are rendered as exact
       percentage distributions, ensuring human analysts can evaluate boundary cases
       (e.g., $P(\text{High}) = 0.62$ vs. $P(\text{Critical}) = 0.68$).

    2. Asymmetric Utility & Operational Routing:
       Visual cards clearly indicate which hard policy rule was applied:
         - $P(\text{Critical}) \ge 0.70 \lor \text{freeze} = \text{true} \implies \text{INSTANT\_PROVISIONAL\_FREEZE}$
         - $P(\text{High}) \ge 0.60 \implies \text{PRIORITY\_ANALYST\_QUEUE}$
         - $P(\text{Medium}) \ge 0.50 \implies \text{STEP\_UP\_2FA}$
         - $P(\text{Low}) \ge 0.90 \implies \text{AUTO\_APPROVE}$

Complexity:
    - Rendering Time: $O(1)$ constant time UI widget compilation.
    - Space Complexity: $O(1)$ memory allocation per rendered view.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional
import streamlit as st

from src.dashboard.config import (
    E2E_SLA_TARGET_MS,
    GRAPH_SLA_TARGET_MS,
    RISK_COLOR_MAP,
    ROUTING_ACTION_COLOR_MAP,
    ROUTING_ACTION_ICONS,
    URGENCY_LEVEL_DESCRIPTIONS,
)
from src.schemas.decision import RiskCategory, RoutingAction
from src.schemas.graph import GraphTopologyMetrics
from src.storage.audit_db import SARFiling, SARSeverity, SARStatus


def render_header() -> None:
    r"""
    Renders the primary header banner and architectural capability tags.
    """
    st.markdown(
        """
        <div style="background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
                    padding: 24px; border-radius: 12px; margin-bottom: 24px;
                    border: 1px solid #334155; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.2);">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
                <div>
                    <h1 style="color: #F8FAFC; margin: 0; font-size: 26px; font-weight: 700;">
                        🛡️ Graph-Augmented Real-Time Fraud Triage
                    </h1>
                    <p style="color: #94A3B8; margin: 6px 0 0 0; font-size: 14px;">
                        Non-Autoregressive ModernBERT Decision Heads with 2-Hop Ego Graph Topology
                    </p>
                </div>
                <div style="display: flex; gap: 8px; margin-top: 8px;">
                    <span style="background: #0284C7; color: #fff; padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 600;">
                        Laya v0.3.29 RLCD
                    </span>
                    <span style="background: #10B981; color: #fff; padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 600;">
                        SLA &lt; 40ms Target
                    </span>
                    <span style="background: #6366F1; color: #fff; padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 600;">
                        SQLite WAL Audit
                    </span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_telemetry_bar(telemetry: Any) -> None:
    r"""
    Renders granular millisecond latency decomposition with SLA pass/fail badges.

    Mathematical Invariant:
        $$t_{\text{total}} = t_{\text{graph}} + t_{\text{synth}} + t_{\text{laya}} + t_{\text{routing}} + t_{\text{audit}}$$
    """
    t_graph = getattr(telemetry, "graph_extraction_ms", 0.0)
    t_synth = getattr(telemetry, "state_synthesis_ms", 0.0)
    t_laya = getattr(telemetry, "laya_decision_ms", 0.0)
    t_routing = getattr(telemetry, "policy_routing_ms", 0.0)
    t_audit = getattr(telemetry, "audit_storage_ms", 0.0)
    t_total = getattr(telemetry, "total_e2e_ms", 0.0)

    # SLA evaluation
    graph_breach = t_graph > GRAPH_SLA_TARGET_MS
    e2e_breach = t_total > E2E_SLA_TARGET_MS

    graph_badge = "🚨 BREACH" if graph_breach else "⚡ PASS"
    graph_badge_color = "#EF4444" if graph_breach else "#10B981"

    e2e_badge = "🚨 BREACH" if e2e_breach else "🚀 PASS"
    e2e_badge_color = "#EF4444" if e2e_breach else "#10B981"

    st.markdown("### ⏱️ Latency Telemetry & SLA Tracking")

    col1, col2, col3, col4, col5, col6 = st.columns(6)

    with col1:
        st.metric(
            label="Graph Extraction",
            value=f"{t_graph:.2f} ms",
            help="2-hop ego extraction, cycle mining (k=2..4), and PageRank",
        )
        st.markdown(
            f"<div style='color:{graph_badge_color}; font-size:12px; font-weight:bold;'>{graph_badge} (&lt;{GRAPH_SLA_TARGET_MS}ms)</div>",
            unsafe_allow_html=True,
        )

    with col2:
        st.metric(
            label="State Synthesis",
            value=f"{t_synth:.2f} ms",
            help="Serialization and token budget allocation (<=350 tokens)",
        )
        st.caption("&lt; 1.0 ms")

    with col3:
        st.metric(
            label="Laya Decision",
            value=f"{t_laya:.2f} ms",
            help="ModernBERT non-autoregressive forward pass",
        )
        st.caption("&lt; 25.0 ms")

    with col4:
        st.metric(
            label="Policy Routing",
            value=f"{t_routing:.2f} ms",
            help="Deterministic cost-utility threshold evaluations",
        )
        st.caption("&lt; 0.5 ms")

    with col5:
        st.metric(
            label="Audit Ledger",
            value=f"{t_audit:.2f} ms",
            help="SQLite WAL write and SAR persistence",
        )
        st.caption("&lt; 1.0 ms")

    with col6:
        st.metric(
            label="Total End-to-End",
            value=f"{t_total:.2f} ms",
            help="Total transaction triage wall-clock latency",
        )
        st.markdown(
            f"<div style='color:{e2e_badge_color}; font-size:12px; font-weight:bold;'>{e2e_badge} (&lt;{E2E_SLA_TARGET_MS}ms)</div>",
            unsafe_allow_html=True,
        )

    st.divider()


def render_decision_breakdown(
    decision: RiskCategory,
    routing_action: RoutingAction,
    probabilities: Dict[str, float],
    urgency_score: float,
    freeze_account: bool,
    matched_rule: str,
    policy_reason: str,
    record_id: Optional[str] = None,
    sar_filing_id: Optional[str] = None,
) -> None:
    r"""
    Renders comprehensive ModernBERT decision head outcomes and policy routing actions.
    """
    st.markdown("### 🧠 Laya ModernBERT Decision Head Outputs")

    col_choice, col_score, col_noul = st.columns([1.5, 1.2, 1.3])

    # -------------------------------------------------------------------------
    # 1. Choice Head: Risk Category & Calibrated Probabilities
    # -------------------------------------------------------------------------
    with col_choice:
        dec_val = decision.value if hasattr(decision, "value") else str(decision)
        color = RISK_COLOR_MAP.get(dec_val, "#3B82F6")

        st.markdown(
            f"""
            <div style="background:#1E293B; border-left: 5px solid {color}; padding:14px; border-radius:8px; margin-bottom:12px;">
                <span style="color:#94A3B8; font-size:12px; font-weight:600; text-transform:uppercase;">Choice Head: Triage Category</span>
                <h2 style="color:{color}; margin:4px 0 0 0; font-size:24px;">{dec_val} Risk</h2>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption("Calibrated Posterior Distribution P(y = c):")
        for cat in [RiskCategory.Low.value, RiskCategory.Medium.value, RiskCategory.High.value, RiskCategory.Critical.value]:
            prob = probabilities.get(cat, 0.0)
            bar_color = RISK_COLOR_MAP.get(cat, "#3B82F6")
            pct = prob * 100.0

            st.markdown(
                f"""
                <div style="margin-bottom:6px;">
                    <div style="display:flex; justify-content:space-between; font-size:12px; color:#E2E8F0; margin-bottom:2px;">
                        <span>{cat}</span>
                        <b>{pct:.1f}%</b>
                    </div>
                    <div style="background:#334155; border-radius:4px; height:8px; width:100%; overflow:hidden;">
                        <div style="background:{bar_color}; width:{pct}%; height:100%;"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # -------------------------------------------------------------------------
    # 2. Score Head: Operational Urgency Meter (1.0 to 5.0)
    # -------------------------------------------------------------------------
    with col_score:
        urg_rounded = max(1, min(5, round(urgency_score)))
        urg_desc = URGENCY_LEVEL_DESCRIPTIONS.get(urg_rounded, "Standard review")
        urg_pct = ((urgency_score - 1.0) / 4.0) * 100.0 if urgency_score > 1.0 else 5.0

        meter_color = "#10B981" if urgency_score < 2.5 else "#F59E0B" if urgency_score < 3.8 else "#EF4444"

        st.markdown(
            f"""
            <div style="background:#1E293B; border-left: 5px solid {meter_color}; padding:14px; border-radius:8px; margin-bottom:12px;">
                <span style="color:#94A3B8; font-size:12px; font-weight:600; text-transform:uppercase;">Score Head: Investigation Urgency</span>
                <h2 style="color:{meter_color}; margin:4px 0 0 0; font-size:24px;">{urgency_score:.2f} <span style="font-size:16px; color:#94A3B8;">/ 5.0</span></h2>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(f"Priority Level: **{urg_desc}**")
        st.progress(min(1.0, max(0.0, urg_pct / 100.0)))

        if record_id:
            st.caption(f"Audit UUID: `{record_id[:13]}...`")

    # -------------------------------------------------------------------------
    # 3. Noul Head & Policy Routing Action
    # -------------------------------------------------------------------------
    with col_noul:
        act_val = routing_action.value if hasattr(routing_action, "value") else str(routing_action)
        act_color = ROUTING_ACTION_COLOR_MAP.get(act_val, "#3B82F6")
        act_icon = ROUTING_ACTION_ICONS.get(act_val, "⚙️")

        freeze_badge = (
            "<span style='background:#EF4444; color:#fff; padding:3px 8px; border-radius:4px; font-size:12px; font-weight:bold;'>PROVISIONAL FREEZE: YES</span>"
            if freeze_account
            else "<span style='background:#10B981; color:#fff; padding:3px 8px; border-radius:4px; font-size:12px; font-weight:bold;'>PROVISIONAL FREEZE: NO</span>"
        )

        st.markdown(
            f"""
            <div style="background:#1E293B; border-left: 5px solid {act_color}; padding:14px; border-radius:8px; margin-bottom:12px;">
                <span style="color:#94A3B8; font-size:12px; font-weight:600; text-transform:uppercase;">Policy Routing Action</span>
                <h3 style="color:{act_color}; margin:4px 0 0 0; font-size:18px;">{act_icon} {act_val}</h3>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(f"<div style='margin-bottom:8px;'>Noul Head: {freeze_badge}</div>", unsafe_allow_html=True)
        st.markdown(f"**Applied Rule:** `{matched_rule}`")
        st.info(f"📋 **Compliance Justification:** {policy_reason}")

        if sar_filing_id:
            st.warning(f"🚨 **SAR Flagged:** Filing ID `{sar_filing_id[:13]}...`")


def render_graph_indicators(metrics: GraphTopologyMetrics) -> None:
    r"""
    Renders topological feature metrics extracted from the 2-hop ego neighborhood.
    """
    st.markdown("### 🕸️ Graph Topological Feature Extraction")

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        cycles = metrics.cyclic_motifs_detected
        cycle_color = "normal" if cycles == 0 else "off"
        st.metric(
            label="Circular Cycles (k=2..4)",
            value=cycles,
            delta=f"{cycles} Laundering Rings" if cycles > 0 else "0 Cycles (Clean)",
            delta_color=cycle_color,
            help="Closed directed monetary flows satisfying temporal ordering",
        )

    with col2:
        st.metric(
            label="Directed PageRank",
            value=f"{metrics.pagerank_score:.4f}",
            help="Flow centrality on 2-hop ego neighborhood",
        )

    with col3:
        st.metric(
            label="Shared Devices",
            value=metrics.shared_device_accounts,
            delta=f"{metrics.shared_device_accounts} Accounts" if metrics.shared_device_accounts > 1 else None,
            delta_color="off" if metrics.shared_device_accounts > 1 else "normal",
            help="Hardware fingerprints bound to multiple accounts",
        )

    with col4:
        st.metric(
            label="Louvain Community ID",
            value=f"Cluster #{metrics.community_id}",
            help="Modularity community partition identifier",
        )

    with col5:
        risk_pct = metrics.community_risk_density * 100.0
        st.metric(
            label="Community Risk Density",
            value=f"{risk_pct:.1f}%",
            delta="High Mule Density" if metrics.community_risk_density > 0.65 else None,
            delta_color="off",
            help="Proportion of cluster members previously flagged for financial crime",
        )

    st.divider()


def render_sar_resolution_panel(
    filing: SARFiling,
    on_resolve: Callable[[str, str, str], None],
) -> None:
    r"""
    Renders interactive decision controls allowing investigators to record ground truth.

    Operational Purpose:
        Captures human investigator determinations:
          - 'FILED': Confirmed syndicate fraud.
          - 'DISMISSED': False positive cleared.
    """
    with st.expander(
        f"🚨 SAR Filing: {filing.account_id} | Severity: {filing.severity.value} | Status: {filing.status.value}",
        expanded=(filing.status == SARStatus.PENDING_REVIEW),
    ):
        st.markdown(f"**Trigger Reason:** {filing.reason}")
        st.caption(f"Flagged At: {filing.flagged_at.isoformat()} | Filing ID: `{filing.filing_id}`")

        if filing.investigator_notes:
            st.markdown(f"**Existing Notes:**\n> {filing.investigator_notes}")

        if filing.status in (SARStatus.FILED, SARStatus.DISMISSED):
            st.success(f"Case Resolved: **{filing.status.value}** at {filing.resolved_at}")
        else:
            notes_input = st.text_area(
                "Investigator Resolution Notes / Justification:",
                key=f"notes_{filing.filing_id}",
                placeholder="Enter regulatory justification, KYC findings, or reason for clearance...",
            )

            btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 2])

            with btn_col1:
                if st.button("Confirm Fraud (File SAR)", key=f"file_{filing.filing_id}", type="primary"):
                    on_resolve(filing.filing_id, SARStatus.FILED.value, notes_input)
                    st.rerun()

            with btn_col2:
                if st.button("Clear False Positive (Dismiss)", key=f"dismiss_{filing.filing_id}"):
                    on_resolve(filing.filing_id, SARStatus.DISMISSED.value, notes_input)
                    st.rerun()
