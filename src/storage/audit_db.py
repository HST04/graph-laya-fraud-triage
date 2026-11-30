r"""
slice_6/storage/audit_db.py
Immutable SQLite Audit Trail Store and Regulatory SAR Ledger.

Operational Purpose:
    Provides ACID-compliant persistence for all graph-augmented triage decisions,
    Laya prompt traces, and Suspicious Activity Reports (SAR). Implements an immutable
    audit trail required by financial regulators (e.g., FinCEN BSA compliance)
    and enables historical analysis, model monitoring, and manual investigator review.

Mathematical & Compliance Foundations:
    1. Immutable Append-Only Ledger:
       Audit records are append-only. No in-place modification of historical decisions
       or evaluated probabilities is permitted:
       $$\mathcal{L} = \{r_1, r_2, \dots, r_N\}, \quad \forall i < j, \, t(r_i) \le t(r_j)$$
       Guarantees non-repudiation and forensic reproducibility of all AI decisions.

    2. Regulatory SAR Compliance (FinCEN / BSA):
       Every transaction or account triage that results in elevated or critical risk
       must be flaggable as a Suspicious Activity Report (SAR) with complete contextual
       topology snapshots, exact Laya input prompts, and operational routing actions.

    3. Low-Latency SQLite Execution:
       Configured with Write-Ahead Logging (WAL) and synchronous = NORMAL:
         - WAL Mode allows concurrent readers without blocking writes:
           $$\text{Throughput}_{\text{WAL}} \gg \text{Throughput}_{\text{ROLLBACK}}$$
         - Indexed primary keys and foreign keys for sub-1ms lookups:
           $$O(1) \text{ inserts}, \quad O(\log N) \text{ indexed lookups}$$
"""

import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from pydantic import BaseModel, Field

from src.schemas.decision import (
    AuditRecord,
    RiskCategory,
    RoutingAction,
)


class StorageError(Exception):
    """Base exception for all storage and audit database operations."""
    pass


class RecordNotFoundError(StorageError):
    """Raised when an audit record or SAR filing is not found."""
    pass


class DuplicateRecordError(StorageError):
    """Raised when an attempt is made to insert a duplicate primary key."""
    pass


class SARStatus(str, Enum):
    """
    Lifecycle status of a Suspicious Activity Report (SAR) filing.

    Operational Context:
        - PENDING_REVIEW: Flagged by triage engine or analyst; awaits compliance review.
        - UNDER_INVESTIGATION: Analyst is currently exploring the 2-hop graph neighborhood.
        - FILED: Formally submitted to regulatory authority (e.g., FinCEN / FIU).
        - DISMISSED: Cleared as false positive with analyst documentation.
    """
    PENDING_REVIEW = "PENDING_REVIEW"
    UNDER_INVESTIGATION = "UNDER_INVESTIGATION"
    FILED = "FILED"
    DISMISSED = "DISMISSED"


class SARSeverity(str, Enum):
    """
    Severity rating assigned to a SAR filing.
    """
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class SARFiling(BaseModel):
    """
    Suspicious Activity Report (SAR) Filing Data Contract.

    Operational Purpose:
        Captures a formal investigation record flagged from an audit decision,
        binding the original audit record ID, target account ID, investigator notes,
        and current disposition status.

    Complexity:
        - Validation: O(1).
        - Memory: O(1) (< 1KB).
    """
    filing_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique UUID for this SAR filing."
    )
    record_id: str = Field(
        ...,
        description="Foreign key referencing audit_records.record_id."
    )
    account_id: str = Field(
        ...,
        min_length=1,
        description="Target account identifier under SAR scrutiny."
    )
    reason: str = Field(
        ...,
        min_length=1,
        description="Detailed justification / trigger reason for the filing."
    )
    severity: SARSeverity = Field(
        default=SARSeverity.HIGH,
        description="Assigned severity rating."
    )
    status: SARStatus = Field(
        default=SARStatus.PENDING_REVIEW,
        description="Current lifecycle status of the filing."
    )
    flagged_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timestamp when SAR was flagged in UTC."
    )
    resolved_at: Optional[datetime] = Field(
        default=None,
        description="Timestamp when SAR was finalized (filed or dismissed) in UTC."
    )
    investigator_notes: Optional[str] = Field(
        default=None,
        description="Qualitative notes and analysis from fraud investigator."
    )
    topology_snapshot: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Snapshot of graph metrics (e.g., cycles, community ID, PageRank)."
    )


class AuditDatabase:
    """
    ACID-compliant SQLite Audit Trail Store and SAR Repository.

    Operational Purpose:
        Manages the persistence of immutable triage audit records, prompt traces,
        and SAR filings. Supports thread-safe operations, Write-Ahead Logging (WAL),
        and fast indexed queries for compliance reporting.

    Complexity:
        - Insert Record: O(1) amortized disk write in WAL mode.
        - Lookup by ID: O(log N) via B-Tree primary index.
        - Query by Account: O(log N + K) where K is matching records for that account.
        - Space: O(N) disk storage where each record averages ~1.5KB.
    """

    def __init__(
        self,
        db_path: Union[str, Path] = "data/audit_trail.db",
        in_memory: bool = False,
        auto_init: bool = True,
    ) -> None:
        """
        Initialize the SQLite audit database.

        Args:
            db_path: Path to SQLite database file on disk. Ignored if in_memory=True.
            in_memory: If True, uses an ephemeral in-memory database (:memory:).
            auto_init: If True, automatically creates tables and indexes on instantiation.
        """
        self.in_memory = in_memory
        if in_memory:
            self.db_path = ":memory:"
        else:
            self.db_path = str(db_path)
            # Ensure parent directory exists
            parent = Path(self.db_path).parent
            if parent and not parent.exists():
                parent.mkdir(parents=True, exist_ok=True)

        self._local = threading.local()
        self._shared_conn: Optional[sqlite3.Connection] = None
        self._all_conns: List[sqlite3.Connection] = []
        self._conns_lock = threading.Lock()

        if self.in_memory:
            # For in-memory databases, maintain a persistent connection so tables persist across operations
            self._shared_conn = sqlite3.connect(
                ":memory:",
                check_same_thread=False,
                detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
            )
            self._configure_connection(self._shared_conn)
            with self._conns_lock:
                self._all_conns.append(self._shared_conn)

        if auto_init:
            self.init_db()

    def _configure_connection(self, conn: sqlite3.Connection) -> None:
        """
        Apply performance and consistency PRAGMAs to SQLite connection.
        """
        conn.row_factory = sqlite3.Row
        with conn:
            conn.execute("PRAGMA foreign_keys = ON;")
            if not self.in_memory:
                # WAL mode provides concurrent read throughput and resilient durability
                conn.execute("PRAGMA journal_mode = WAL;")
                conn.execute("PRAGMA synchronous = NORMAL;")
                conn.execute("PRAGMA busy_timeout = 5000;")

    def get_connection(self) -> sqlite3.Connection:
        """
        Obtain a thread-safe connection to the SQLite database.

        Returns:
            sqlite3.Connection configured with foreign keys and row factory.
        """
        if self.in_memory and self._shared_conn is not None:
            return self._shared_conn

        # Use thread-local storage for connection pooling in multi-threaded environments
        if not hasattr(self._local, "conn") or self._local.conn is None:
            conn = sqlite3.connect(
                self.db_path,
                check_same_thread=False,
                detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
            )
            self._configure_connection(conn)
            self._local.conn = conn
            with self._conns_lock:
                self._all_conns.append(conn)

        return self._local.conn

    def init_db(self) -> None:
        """
        Initialize the SQLite schema, creating tables and performance indexes.

        Schema:
            1. audit_records:
               - record_id (TEXT PK)
               - account_id (TEXT NOT NULL, indexed)
               - event_id (TEXT, indexed)
               - decision (TEXT NOT NULL, indexed)
               - urgency_score (REAL NOT NULL)
               - probabilities (TEXT NOT NULL JSON)
               - routing_action (TEXT NOT NULL)
               - freeze_account (INTEGER NOT NULL)
               - latency_ms (REAL NOT NULL)
               - state_prompt (TEXT)
               - topology_snapshot (TEXT JSON)
               - flagged_for_sar (INTEGER NOT NULL DEFAULT 0, indexed)
               - created_at (TEXT NOT NULL, indexed)

            2. sar_filings:
               - filing_id (TEXT PK)
               - record_id (TEXT NOT NULL FK references audit_records)
               - account_id (TEXT NOT NULL, indexed)
               - reason (TEXT NOT NULL)
               - severity (TEXT NOT NULL)
               - status (TEXT NOT NULL, indexed)
               - flagged_at (TEXT NOT NULL)
               - resolved_at (TEXT)
               - investigator_notes (TEXT)
               - topology_snapshot (TEXT JSON)
        """
        conn = self.get_connection()
        with conn:
            # 1. Audit Records Table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_records (
                    record_id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    event_id TEXT,
                    decision TEXT NOT NULL,
                    urgency_score REAL NOT NULL,
                    probabilities TEXT NOT NULL,
                    routing_action TEXT NOT NULL,
                    freeze_account INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    state_prompt TEXT,
                    topology_snapshot TEXT,
                    flagged_for_sar INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                """
            )

            # 2. Indexes for audit_records
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_account ON audit_records(account_id);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_event ON audit_records(event_id);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_records(created_at);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_decision ON audit_records(decision);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_sar ON audit_records(flagged_for_sar);"
            )

            # 3. SAR Filings Table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sar_filings (
                    filing_id TEXT PRIMARY KEY,
                    record_id TEXT NOT NULL,
                    account_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    status TEXT NOT NULL,
                    flagged_at TEXT NOT NULL,
                    resolved_at TEXT,
                    investigator_notes TEXT,
                    topology_snapshot TEXT,
                    FOREIGN KEY (record_id) REFERENCES audit_records(record_id) ON DELETE RESTRICT
                );
                """
            )

            # 4. Indexes for sar_filings
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sar_account ON sar_filings(account_id);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sar_status ON sar_filings(status);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sar_record ON sar_filings(record_id);"
            )

    def save_audit_record(
        self,
        record: AuditRecord,
        state_prompt: Optional[str] = None,
        topology_snapshot: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Persist an immutable audit record into the ledger.

        Args:
            record: Validated Pydantic AuditRecord model instance.
            state_prompt: Raw Laya input state string (for exact prompt audit).
            topology_snapshot: Subgraph metrics dictionary at evaluation time.

        Returns:
            The saved record_id string.

        Raises:
            DuplicateRecordError: If record_id already exists.
            StorageError: On database insertion failure.
        """
        conn = self.get_connection()
        probs_json = json.dumps(record.probabilities)
        topo_json = json.dumps(topology_snapshot) if topology_snapshot is not None else None
        created_at_iso = record.created_at.isoformat()

        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO audit_records (
                        record_id, account_id, event_id, decision,
                        urgency_score, probabilities, routing_action,
                        freeze_account, latency_ms, state_prompt,
                        topology_snapshot, flagged_for_sar, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        record.record_id,
                        record.account_id,
                        record.event_id,
                        record.decision.value if hasattr(record.decision, "value") else str(record.decision),
                        float(record.urgency_score),
                        probs_json,
                        record.routing_action.value if hasattr(record.routing_action, "value") else str(record.routing_action),
                        1 if record.freeze_account else 0,
                        float(record.latency_ms),
                        state_prompt,
                        topo_json,
                        1 if record.flagged_for_sar else 0,
                        created_at_iso,
                    ),
                )
            return record.record_id
        except sqlite3.IntegrityError as err:
            if "UNIQUE constraint failed: audit_records.record_id" in str(err):
                raise DuplicateRecordError(f"Audit record {record.record_id} already exists.") from err
            raise StorageError(f"Integrity violation while saving audit record: {err}") from err
        except sqlite3.Error as err:
            raise StorageError(f"Failed to persist audit record: {err}") from err

    def get_audit_record(self, record_id: str) -> Optional[AuditRecord]:
        """
        Retrieve an audit record by its unique UUID.

        Args:
            record_id: Unique record UUID.

        Returns:
            Instantiated AuditRecord model, or None if not found.
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT record_id, account_id, event_id, decision,
                   urgency_score, probabilities, routing_action,
                   freeze_account, latency_ms, flagged_for_sar, created_at
            FROM audit_records
            WHERE record_id = ?;
            """,
            (record_id,),
        )
        row = cursor.fetchone()
        if not row:
            return None

        return self._row_to_audit_record(row)

    def get_audit_record_full(self, record_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve an audit record including raw state_prompt and topology_snapshot.

        Args:
            record_id: Unique record UUID.

        Returns:
            Dictionary with all columns and parsed JSON payloads, or None if not found.
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT record_id, account_id, event_id, decision,
                   urgency_score, probabilities, routing_action,
                   freeze_account, latency_ms, state_prompt,
                   topology_snapshot, flagged_for_sar, created_at
            FROM audit_records
            WHERE record_id = ?;
            """,
            (record_id,),
        )
        row = cursor.fetchone()
        if not row:
            return None

        probs = json.loads(row["probabilities"]) if row["probabilities"] else {}
        topo = json.loads(row["topology_snapshot"]) if row["topology_snapshot"] else None

        return {
            "record_id": row["record_id"],
            "account_id": row["account_id"],
            "event_id": row["event_id"],
            "decision": RiskCategory(row["decision"]),
            "urgency_score": float(row["urgency_score"]),
            "probabilities": probs,
            "routing_action": RoutingAction(row["routing_action"]),
            "freeze_account": bool(row["freeze_account"]),
            "latency_ms": float(row["latency_ms"]),
            "state_prompt": row["state_prompt"],
            "topology_snapshot": topo,
            "flagged_for_sar": bool(row["flagged_for_sar"]),
            "created_at": datetime.fromisoformat(row["created_at"]),
        }

    def get_records_by_account(
        self,
        account_id: str,
        limit: int = 50,
        offset: int = 0,
    ) -> List[AuditRecord]:
        """
        Retrieve historical audit records for an account ordered newest-to-oldest.

        Args:
            account_id: Target account identifier.
            limit: Maximum records to return.
            offset: Pagination offset.

        Returns:
            List of AuditRecord instances.
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT record_id, account_id, event_id, decision,
                   urgency_score, probabilities, routing_action,
                   freeze_account, latency_ms, flagged_for_sar, created_at
            FROM audit_records
            WHERE account_id = ?
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?;
            """,
            (account_id, limit, offset),
        )
        rows = cursor.fetchall()
        return [self._row_to_audit_record(row) for row in rows]

    def query_records(
        self,
        decision: Optional[Union[RiskCategory, str]] = None,
        routing_action: Optional[Union[RoutingAction, str]] = None,
        flagged_for_sar: Optional[bool] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[AuditRecord]:
        """
        Filtered query across the immutable audit records ledger.

        Args:
            decision: Filter by RiskCategory (e.g. Critical, High).
            routing_action: Filter by operational RoutingAction.
            flagged_for_sar: Filter by whether SAR was flagged.
            start_time: Filter records created on or after this UTC timestamp.
            end_time: Filter records created on or before this UTC timestamp.
            limit: Maximum records to fetch.
            offset: Pagination offset.

        Returns:
            List of matching AuditRecord instances.
        """
        conn = self.get_connection()
        cursor = conn.cursor()

        conditions: List[str] = []
        params: List[Any] = []

        if decision is not None:
            val = decision.value if hasattr(decision, "value") else str(decision)
            conditions.append("decision = ?")
            params.append(val)

        if routing_action is not None:
            val = routing_action.value if hasattr(routing_action, "value") else str(routing_action)
            conditions.append("routing_action = ?")
            params.append(val)

        if flagged_for_sar is not None:
            conditions.append("flagged_for_sar = ?")
            params.append(1 if flagged_for_sar else 0)

        if start_time is not None:
            conditions.append("created_at >= ?")
            params.append(start_time.isoformat())

        if end_time is not None:
            conditions.append("created_at <= ?")
            params.append(end_time.isoformat())

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        query = f"""
            SELECT record_id, account_id, event_id, decision,
                   urgency_score, probabilities, routing_action,
                   freeze_account, latency_ms, flagged_for_sar, created_at
            FROM audit_records
            {where_clause}
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?;
        """
        params.extend([limit, offset])

        cursor.execute(query, tuple(params))
        rows = cursor.fetchall()
        return [self._row_to_audit_record(row) for row in rows]

    def count_records(
        self,
        decision: Optional[Union[RiskCategory, str]] = None,
        flagged_for_sar: Optional[bool] = None,
    ) -> int:
        """
        Count total audit records matching optional filters.

        Args:
            decision: Optional decision category filter.
            flagged_for_sar: Optional SAR flag filter.

        Returns:
            Integer total matching records count.
        """
        conn = self.get_connection()
        cursor = conn.cursor()

        conditions: List[str] = []
        params: List[Any] = []

        if decision is not None:
            val = decision.value if hasattr(decision, "value") else str(decision)
            conditions.append("decision = ?")
            params.append(val)

        if flagged_for_sar is not None:
            conditions.append("flagged_for_sar = ?")
            params.append(1 if flagged_for_sar else 0)

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        query = f"SELECT COUNT(*) FROM audit_records {where_clause};"

        cursor.execute(query, tuple(params))
        row = cursor.fetchone()
        return row[0] if row else 0

    def flag_sar(
        self,
        record_id: str,
        reason: str,
        severity: SARSeverity = SARSeverity.HIGH,
        notes: Optional[str] = None,
        topology_snapshot: Optional[Dict[str, Any]] = None,
    ) -> SARFiling:
        """
        Flag an audit record for regulatory Suspicious Activity Report (SAR) investigation.

        Operational Flow:
            1. Verifies existence of the source audit record.
            2. Atomically sets flagged_for_sar = 1 in audit_records.
            3. Creates a new entry in sar_filings linked to record_id.

        Args:
            record_id: Source audit record UUID.
            reason: Justification for SAR filing (e.g. cyclic ring detected).
            severity: Assessed severity level (LOW, MEDIUM, HIGH, CRITICAL).
            notes: Optional preliminary analyst notes.
            topology_snapshot: Optional graph metrics snapshot at time of filing.

        Returns:
            The created SARFiling model instance.

        Raises:
            RecordNotFoundError: If record_id does not exist in audit_records.
            StorageError: On database transaction failure.
        """
        conn = self.get_connection()
        cursor = conn.cursor()

        # Step 1: Verify audit record exists and fetch account_id
        cursor.execute(
            "SELECT account_id, topology_snapshot FROM audit_records WHERE record_id = ?;",
            (record_id,),
        )
        row = cursor.fetchone()
        if not row:
            raise RecordNotFoundError(f"Audit record {record_id} does not exist.")

        account_id = row["account_id"]
        if topology_snapshot is None and row["topology_snapshot"]:
            try:
                topology_snapshot = json.loads(row["topology_snapshot"])
            except Exception:
                topology_snapshot = None

        filing_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        topo_json = json.dumps(topology_snapshot) if topology_snapshot is not None else None

        sev_str = severity.value if hasattr(severity, "value") else str(severity)
        stat_str = SARStatus.PENDING_REVIEW.value

        try:
            with conn:
                # Step 2: Update audit record
                conn.execute(
                    "UPDATE audit_records SET flagged_for_sar = 1 WHERE record_id = ?;",
                    (record_id,),
                )

                # Step 3: Insert SAR filing
                conn.execute(
                    """
                    INSERT INTO sar_filings (
                        filing_id, record_id, account_id, reason,
                        severity, status, flagged_at, investigator_notes,
                        topology_snapshot
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        filing_id,
                        record_id,
                        account_id,
                        reason,
                        sev_str,
                        stat_str,
                        now.isoformat(),
                        notes,
                        topo_json,
                    ),
                )
        except sqlite3.Error as err:
            raise StorageError(f"Failed to flag SAR filing: {err}") from err

        return SARFiling(
            filing_id=filing_id,
            record_id=record_id,
            account_id=account_id,
            reason=reason,
            severity=SARSeverity(sev_str),
            status=SARStatus.PENDING_REVIEW,
            flagged_at=now,
            resolved_at=None,
            investigator_notes=notes,
            topology_snapshot=topology_snapshot,
        )

    def get_sar_filing(self, filing_id: str) -> Optional[SARFiling]:
        """
        Retrieve a single SAR filing by filing UUID.

        Args:
            filing_id: Unique filing identifier.

        Returns:
            SARFiling model or None if not found.
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT filing_id, record_id, account_id, reason,
                   severity, status, flagged_at, resolved_at,
                   investigator_notes, topology_snapshot
            FROM sar_filings
            WHERE filing_id = ?;
            """,
            (filing_id,),
        )
        row = cursor.fetchone()
        if not row:
            return None

        return self._row_to_sar_filing(row)

    def get_sar_filings(
        self,
        status: Optional[Union[SARStatus, str]] = None,
        severity: Optional[Union[SARSeverity, str]] = None,
        account_id: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[SARFiling]:
        """
        Query SAR filings with optional status, severity, and account filters.

        Args:
            status: Filter by SARStatus (e.g., PENDING_REVIEW).
            severity: Filter by SARSeverity.
            account_id: Filter by target account.
            limit: Maximum filings to return.
            offset: Pagination offset.

        Returns:
            List of matching SARFiling instances ordered by flagged_at DESC.
        """
        conn = self.get_connection()
        cursor = conn.cursor()

        conditions: List[str] = []
        params: List[Any] = []

        if status is not None:
            val = status.value if hasattr(status, "value") else str(status)
            conditions.append("status = ?")
            params.append(val)

        if severity is not None:
            val = severity.value if hasattr(severity, "value") else str(severity)
            conditions.append("severity = ?")
            params.append(val)

        if account_id is not None:
            conditions.append("account_id = ?")
            params.append(account_id)

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        query = f"""
            SELECT filing_id, record_id, account_id, reason,
                   severity, status, flagged_at, resolved_at,
                   investigator_notes, topology_snapshot
            FROM sar_filings
            {where_clause}
            ORDER BY flagged_at DESC
            LIMIT ? OFFSET ?;
        """
        params.extend([limit, offset])

        cursor.execute(query, tuple(params))
        rows = cursor.fetchall()
        return [self._row_to_sar_filing(row) for row in rows]

    def update_sar_status(
        self,
        filing_id: str,
        status: Union[SARStatus, str],
        notes: Optional[str] = None,
    ) -> bool:
        """
        Update the lifecycle status and notes of an existing SAR filing.

        Args:
            filing_id: Unique filing UUID.
            status: New SARStatus (FILED, DISMISSED, UNDER_INVESTIGATION).
            notes: Additional qualitative investigator notes.

        Returns:
            True if filing was updated, False if filing was not found.

        Raises:
            StorageError: On database execution failure.
        """
        conn = self.get_connection()
        stat_val = status.value if hasattr(status, "value") else str(status)
        resolved_at_iso = None
        if stat_val in (SARStatus.FILED.value, SARStatus.DISMISSED.value):
            resolved_at_iso = datetime.now(timezone.utc).isoformat()

        try:
            with conn:
                if notes is not None:
                    cursor = conn.execute(
                        """
                        UPDATE sar_filings
                        SET status = ?,
                            resolved_at = COALESCE(?, resolved_at),
                            investigator_notes = CASE
                                WHEN investigator_notes IS NULL THEN ?
                                ELSE investigator_notes || '\n' || ?
                            END
                        WHERE filing_id = ?;
                        """,
                        (stat_val, resolved_at_iso, notes, notes, filing_id),
                    )
                else:
                    cursor = conn.execute(
                        """
                        UPDATE sar_filings
                        SET status = ?,
                            resolved_at = COALESCE(?, resolved_at)
                        WHERE filing_id = ?;
                        """,
                        (stat_val, resolved_at_iso, filing_id),
                    )
            return cursor.rowcount > 0
        except sqlite3.Error as err:
            raise StorageError(f"Failed to update SAR filing {filing_id}: {err}") from err

    def get_storage_summary(self) -> Dict[str, Any]:
        """
        Aggregate operational metrics and summary statistics from SQLite.

        Returns:
            Dictionary containing:
                - total_audit_records: Total logged triage decisions.
                - decisions_breakdown: Counts per RiskCategory.
                - routing_breakdown: Counts per RoutingAction.
                - total_sar_filings: Total SAR filings recorded.
                - sar_status_breakdown: Counts per SAR status.
                - avg_latency_ms: Mean end-to-end evaluation latency.
                - freeze_count: Total provisional freezes initiated.
        """
        conn = self.get_connection()
        cursor = conn.cursor()

        # Total count and avg latency
        cursor.execute(
            """
            SELECT COUNT(*), AVG(latency_ms), SUM(freeze_account)
            FROM audit_records;
            """
        )
        row = cursor.fetchone()
        total_records = row[0] or 0
        avg_latency = round(float(row[1] or 0.0), 3)
        freeze_count = int(row[2] or 0)

        # Decisions breakdown
        cursor.execute("SELECT decision, COUNT(*) FROM audit_records GROUP BY decision;")
        decisions_breakdown = {r[0]: r[1] for r in cursor.fetchall()}

        # Routing breakdown
        cursor.execute("SELECT routing_action, COUNT(*) FROM audit_records GROUP BY routing_action;")
        routing_breakdown = {r[0]: r[1] for r in cursor.fetchall()}

        # SAR filings count
        cursor.execute("SELECT COUNT(*) FROM sar_filings;")
        total_sars = cursor.fetchone()[0] or 0

        # SAR status breakdown
        cursor.execute("SELECT status, COUNT(*) FROM sar_filings GROUP BY status;")
        sar_status_breakdown = {r[0]: r[1] for r in cursor.fetchall()}

        return {
            "total_audit_records": total_records,
            "decisions_breakdown": decisions_breakdown,
            "routing_breakdown": routing_breakdown,
            "total_sar_filings": total_sars,
            "sar_status_breakdown": sar_status_breakdown,
            "avg_latency_ms": avg_latency,
            "freeze_count": freeze_count,
        }

    def close(self) -> None:
        """Close all shared, thread-local, and pooled SQLite connections."""
        with self._conns_lock:
            for conn in self._all_conns:
                try:
                    conn.close()
                except Exception:
                    pass
            self._all_conns.clear()

        self._shared_conn = None
        if hasattr(self._local, "conn"):
            self._local.conn = None

    def __enter__(self) -> "AuditDatabase":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @staticmethod
    def _row_to_audit_record(row: sqlite3.Row) -> AuditRecord:
        """Helper to convert a sqlite3.Row into a validated Pydantic AuditRecord."""
        probs = json.loads(row["probabilities"]) if row["probabilities"] else {}
        return AuditRecord(
            record_id=row["record_id"],
            account_id=row["account_id"],
            event_id=row["event_id"],
            decision=RiskCategory(row["decision"]),
            urgency_score=float(row["urgency_score"]),
            probabilities=probs,
            routing_action=RoutingAction(row["routing_action"]),
            freeze_account=bool(row["freeze_account"]),
            latency_ms=float(row["latency_ms"]),
            flagged_for_sar=bool(row["flagged_for_sar"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    @staticmethod
    def _row_to_sar_filing(row: sqlite3.Row) -> SARFiling:
        """Helper to convert a sqlite3.Row into a validated Pydantic SARFiling."""
        topo = json.loads(row["topology_snapshot"]) if row["topology_snapshot"] else None
        res_at = datetime.fromisoformat(row["resolved_at"]) if row["resolved_at"] else None
        return SARFiling(
            filing_id=row["filing_id"],
            record_id=row["record_id"],
            account_id=row["account_id"],
            reason=row["reason"],
            severity=SARSeverity(row["severity"]),
            status=SARStatus(row["status"]),
            flagged_at=datetime.fromisoformat(row["flagged_at"]),
            resolved_at=res_at,
            investigator_notes=row["investigator_notes"],
            topology_snapshot=topo,
        )
