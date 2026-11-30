r"""
src/dashboard/service.py
Service Layer & State Manager for Streamlit Fraud Triage Dashboard (Slice 9).

Operational Purpose:
    Bridges the interactive human-in-the-loop dashboard with the core backend engines:
      1. Coordinates with `GraphLayaTriagePipeline` to trigger sub-40ms real-time triage.
      2. Queries and mutates immutable audit ledgers and Suspicious Activity Reports (SAR)
         via `AuditDatabase`.
      3. Extracts 2-hop ego-neighborhood subgraphs from `DynamicGraphEngine`.
      4. Aggregates system health, SLA performance compliance, and entity scale metrics.

Theoretical Foundations:
    1. Active Learning & Ground-Truth Ingestion:
       When a human compliance officer evaluates an alert and clicks `Confirm Fraud`
       or `Clear False Positive`, the service updates the SAR status in the ACID-compliant
       audit database with timestamped investigator annotations, closing the feedback loop:
       $$\mathcal{Y}_{\text{human}} \in \{\text{FILED}, \text{DISMISSED}\}$$

    2. Separation of Concerns:
       Streamlit UI components never execute raw SQL or mutate graphs directly. All queries
       flow through `DashboardService`, guaranteeing thread-safety and consistent error handling.

Complexity:
    - Ego Extraction: $O(|V_{\text{ego}}| + |E_{\text{ego}}|)$ via breadth-first search (< 1.5ms).
    - Triage Evaluation: $O(|V_{\text{ego}}| + |E_{\text{ego}}| + N \cdot d)$ (< 40ms end-to-end).
    - Audit & SAR Lookups: $O(\log N + K)$ via SQLite B-Tree indices (< 1.0ms).
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import networkx as nx
import pandas as pd

from src.graph.engine import DynamicGraphEngine
from src.pipeline import GraphLayaTriagePipeline, PipelineTriageResult
from src.schemas.decision import AuditRecord, RiskCategory, RoutingAction
from src.schemas.events import PaymentRail, TransactionEvent
from src.schemas.graph import NodeType
from src.storage.audit_db import AuditDatabase, SARFiling, SARSeverity, SARStatus


class DashboardService:
    r"""
    Unified Data & Execution Service for the Fraud Investigation Portal.
    """

    def __init__(
        self,
        pipeline: Optional[GraphLayaTriagePipeline] = None,
        db_path: str = "data/audit_trail.db",
        auto_seed_sample_data: bool = True,
        sample_data_path: str = "data/synthetic_upi_transactions.csv",
    ) -> None:
        r"""
        Initializes the dashboard service with a pipeline and SQLite audit database.

        Args:
            pipeline: Existing GraphLayaTriagePipeline instance. If None, initializes one.
            db_path: File path to SQLite audit ledger.
            auto_seed_sample_data: If True and graph is empty, automatically loads transactions from CSV.
            sample_data_path: Path to CSV dataset for seeding.
        """
        if pipeline is not None:
            self.pipeline: GraphLayaTriagePipeline = pipeline
        else:
            # Ensure parent data directory exists
            os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
            self.pipeline = GraphLayaTriagePipeline(
                in_memory_db=False,
                db_path=db_path,
                graph_sla_target_ms=15.0,
                e2e_sla_target_ms=40.0,
            )

        self.db_path: str = db_path
        self.sample_data_path: str = sample_data_path

        if auto_seed_sample_data and self.pipeline.graph_engine.graph.number_of_nodes() == 0:
            self.seed_from_csv(self.sample_data_path)

    @property
    def audit_db(self) -> AuditDatabase:
        """Returns the pipeline's active AuditDatabase instance."""
        return self.pipeline.audit_db

    @property
    def graph_engine(self) -> DynamicGraphEngine:
        """Returns the pipeline's DynamicGraphEngine instance."""
        return self.pipeline.graph_engine

    def seed_from_csv(self, csv_path: str, max_transactions: int = 500) -> int:
        r"""
        Seeds the in-memory graph from a transactions CSV file.

        Operational Purpose:
            Ensures investigators have realistic transaction networks and circular
            laundering rings to inspect immediately upon launching the workbench.

        Args:
            csv_path: Path to CSV dataset file.
            max_transactions: Cap on transactions ingested to prevent startup delay.

        Returns:
            int: Total transactions successfully ingested into the graph.
        """
        if not os.path.exists(csv_path):
            return 0

        try:
            df = pd.read_csv(csv_path)
            ingested = 0
            for _, row in df.head(max_transactions).iterrows():
                try:
                    event = TransactionEvent(
                        event_id=str(row.get("event_id") or f"seed_{ingested}"),
                        source_account=str(row["source_account"]),
                        target_account=str(row["target_account"]),
                        amount=float(row.get("amount", 1000.0)),
                        currency=str(row.get("currency", "INR")),
                        payment_rail=PaymentRail(str(row.get("payment_rail", "UPI"))),
                        timestamp=(
                            datetime.fromisoformat(str(row["timestamp"]))
                            if "timestamp" in row and pd.notna(row["timestamp"])
                            else datetime.now(timezone.utc)
                        ),
                        device_id=str(row["device_id"]) if "device_id" in row and pd.notna(row["device_id"]) else None,
                        ip_address=str(row["ip_address"]) if "ip_address" in row and pd.notna(row["ip_address"]) else None,
                    )
                    self.pipeline.ingest_transaction(event)
                    ingested += 1
                except Exception:
                    continue
            return ingested
        except Exception:
            return 0

    def get_available_accounts(self) -> List[str]:
        r"""
        Retrieves all Account entity identifiers currently registered in the graph.

        Returns:
            Alphabetically sorted list of Account IDs.
        """
        g = self.pipeline.graph_engine.graph
        accounts: List[str] = []
        for n, d in g.nodes(data=True):
            if d.get("node_type") == NodeType.Account.value or str(n).startswith("ACC_"):
                accounts.append(str(n))
        return sorted(accounts)

    def triage_account(
        self,
        account_id: str,
        save_audit: bool = True,
    ) -> PipelineTriageResult:
        r"""
        Triggers real-time end-to-end triage evaluation for a selected account.

        Args:
            account_id: Target account identifier.
            save_audit: Whether to persist the record in SQLite.

        Returns:
            PipelineTriageResult containing decision, routing action, and telemetry.
        """
        return self.pipeline.triage_account(
            account_id=account_id,
            save_audit=save_audit,
        )

    def get_ego_subgraph(
        self,
        account_id: str,
        radius: int = 2,
    ) -> nx.DiGraph:
        r"""
        Extracts the 2-hop ego-neighborhood directed graph around an account.

        Args:
            account_id: Focal entity identifier.
            radius: Hop expansion radius (default 2).

        Returns:
            nx.DiGraph: Induced ego-neighborhood subgraph.
        """
        return self.pipeline.graph_engine.get_ego_subgraph(
            node_id=account_id,
            radius=radius,
            undirected=True,
        )

    def get_sar_filings(
        self,
        status: Optional[Union[SARStatus, str]] = None,
        severity: Optional[Union[SARSeverity, str]] = None,
        limit: int = 50,
    ) -> List[SARFiling]:
        r"""
        Queries Suspicious Activity Reports (SAR) pending investigator triage.

        Args:
            status: Optional lifecycle filter (e.g. PENDING_REVIEW).
            severity: Optional severity filter (e.g. CRITICAL, HIGH).
            limit: Maximum filings to retrieve.

        Returns:
            List of SARFiling models sorted newest to oldest.
        """
        return self.audit_db.get_sar_filings(
            status=status,
            severity=severity,
            limit=limit,
        )

    def update_sar_disposition(
        self,
        filing_id: str,
        status: Union[SARStatus, str],
        investigator_notes: Optional[str] = None,
    ) -> bool:
        r"""
        Records human compliance investigator determination on an alert.

        Operational Context:
            - status = 'FILED': Confirmed Fraud syndication; submitted to regulators.
            - status = 'DISMISSED': False positive; cleared with documented justification.

        Args:
            filing_id: Unique SAR filing UUID.
            status: New disposition status.
            investigator_notes: Qualitative explanation and ground-truth rationale.

        Returns:
            True if filing status updated successfully, False otherwise.
        """
        return self.audit_db.update_sar_status(
            filing_id=filing_id,
            status=status,
            notes=investigator_notes,
        )

    def get_audit_records(
        self,
        account_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[AuditRecord]:
        r"""
        Retrieves historical audit trail records.

        Args:
            account_id: Optional account filter.
            limit: Maximum records to return.

        Returns:
            List of AuditRecord instances.
        """
        if account_id:
            return self.audit_db.get_records_by_account(account_id, limit=limit)
        return self.audit_db.query_records(limit=limit)

    def get_system_telemetry(self) -> Dict[str, Any]:
        r"""
        Aggregates system scale, active entities, and SLA performance statistics.

        Returns:
            Dictionary containing node/edge counts, audit ledger depth, and SLA targets.
        """
        g = self.pipeline.graph_engine.graph
        total_nodes = g.number_of_nodes()
        total_edges = g.number_of_edges()
        total_audit = self.audit_db.count_records()
        total_sar_pending = len(self.audit_db.get_sar_filings(status=SARStatus.PENDING_REVIEW))

        return {
            "graph_nodes": total_nodes,
            "graph_edges": total_edges,
            "total_audit_records": total_audit,
            "pending_sar_filings": total_sar_pending,
            "graph_sla_target_ms": self.pipeline.graph_sla_target_ms,
            "e2e_sla_target_ms": self.pipeline.e2e_sla_target_ms,
        }
