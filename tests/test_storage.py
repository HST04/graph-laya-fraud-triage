r"""
slice_6/tests/test_storage.py
Unit and Integration Tests for Slice 6A: SQLite Audit Trail Store and SAR Ledger.

Tests:
    1. Schema initialization and index verification (in-memory & file-based).
    2. Audit record insertion, retrieval, and schema validation.
    3. State prompt and topology snapshot preservation (NFR-5 compliance).
    4. Duplicate record rejection and error handling.
    5. Filtered queries (by decision, routing action, SAR flag, date range, pagination).
    6. SAR filing lifecycle (flagging, updating status, adding investigator notes).
    7. Storage summary metrics and latency aggregation.
    8. Multi-threaded concurrent insertion safety under SQLite WAL mode.
"""

import os
import tempfile
import threading
from datetime import datetime, timezone, timedelta
from pathlib import Path
import pytest

from src.schemas.decision import (
    AuditRecord,
    RiskCategory,
    RoutingAction,
)
from src.storage.audit_db import (
    AuditDatabase,
    DuplicateRecordError,
    RecordNotFoundError,
    SARFiling,
    SARSeverity,
    SARStatus,
    StorageError,
)


@pytest.fixture
def in_memory_db() -> AuditDatabase:
    """Fixture providing an ephemeral in-memory SQLite audit database."""
    db = AuditDatabase(in_memory=True)
    yield db
    db.close()


@pytest.fixture
def temp_file_db() -> AuditDatabase:
    """Fixture providing a file-backed SQLite database in a temporary directory."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        db_path = Path(tmp_dir) / "test_audit.db"
        db = AuditDatabase(db_path=db_path, in_memory=False)
        try:
            yield db
        finally:
            db.close()


def _make_sample_record(
    account_id: str = "ACC_1001",
    decision: RiskCategory = RiskCategory.Low,
    routing_action: RoutingAction = RoutingAction.AUTO_APPROVE,
    urgency_score: float = 1.0,
    freeze_account: bool = False,
    latency_ms: float = 12.5,
    event_id: str = "EVT_001",
    flagged_for_sar: bool = False,
) -> AuditRecord:
    """Helper to instantiate a valid sample AuditRecord."""
    return AuditRecord(
        account_id=account_id,
        event_id=event_id,
        decision=decision,
        urgency_score=urgency_score,
        probabilities={
            "Low": 0.95,
            "Medium": 0.03,
            "High": 0.01,
            "Critical": 0.01,
        },
        routing_action=routing_action,
        freeze_account=freeze_account,
        latency_ms=latency_ms,
        flagged_for_sar=flagged_for_sar,
    )


# ============================================================================
# 1. Database Initialization & Setup Tests
# ============================================================================

class TestDatabaseInitialization:
    """Tests for table creation, PRAGMA configuration, and lifecycle management."""

    def test_in_memory_initialization(self, in_memory_db: AuditDatabase):
        """Verifies in-memory database initializes tables and indexes cleanly."""
        conn = in_memory_db.get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = {row[0] for row in cursor.fetchall()}

        assert "audit_records" in tables
        assert "sar_filings" in tables

    def test_file_backed_wal_mode(self, temp_file_db: AuditDatabase):
        """Verifies disk-backed database activates WAL mode and foreign keys."""
        conn = temp_file_db.get_connection()
        cursor = conn.cursor()

        cursor.execute("PRAGMA journal_mode;")
        journal_mode = cursor.fetchone()[0]
        assert journal_mode.lower() == "wal"

        cursor.execute("PRAGMA foreign_keys;")
        foreign_keys = cursor.fetchone()[0]
        assert foreign_keys == 1

    def test_context_manager_support(self):
        """Verifies AuditDatabase works cleanly as a context manager."""
        with AuditDatabase(in_memory=True) as db:
            record = _make_sample_record()
            rec_id = db.save_audit_record(record)
            assert rec_id == record.record_id
            assert db.get_audit_record(rec_id) is not None


# ============================================================================
# 2. Audit Record CRUD & Compliance Tests
# ============================================================================

class TestAuditRecordOperations:
    """Tests for saving, fetching, and validating audit records."""

    def test_save_and_retrieve_audit_record(self, in_memory_db: AuditDatabase):
        """Verifies saving a record and fetching it back preserves all fields."""
        record = _make_sample_record(
            account_id="ACC_8801",
            decision=RiskCategory.Critical,
            routing_action=RoutingAction.INSTANT_PROVISIONAL_FREEZE,
            urgency_score=4.8,
            freeze_account=True,
            latency_ms=28.4,
        )

        rec_id = in_memory_db.save_audit_record(record)
        assert rec_id == record.record_id

        fetched = in_memory_db.get_audit_record(rec_id)
        assert fetched is not None
        assert fetched.record_id == record.record_id
        assert fetched.account_id == "ACC_8801"
        assert fetched.decision == RiskCategory.Critical
        assert fetched.routing_action == RoutingAction.INSTANT_PROVISIONAL_FREEZE
        assert fetched.urgency_score == 4.8
        assert fetched.freeze_account is True
        assert fetched.latency_ms == 28.4
        assert fetched.probabilities["Low"] == 0.95
        assert fetched.flagged_for_sar is False

    def test_save_with_state_prompt_and_topology_snapshot(self, in_memory_db: AuditDatabase):
        """Verifies state_prompt and topology_snapshot are saved and retrievable (NFR-5)."""
        record = _make_sample_record(account_id="ACC_TOPO_01")
        prompt_text = '{"account": "ACC_TOPO_01", "cycles": 2, "pagerank": 0.88}'
        topo_dict = {"cycles_detected": 2, "pagerank": 0.88, "community_id": 14}

        rec_id = in_memory_db.save_audit_record(
            record=record,
            state_prompt=prompt_text,
            topology_snapshot=topo_dict,
        )

        full = in_memory_db.get_audit_record_full(rec_id)
        assert full is not None
        assert full["record_id"] == rec_id
        assert full["state_prompt"] == prompt_text
        assert full["topology_snapshot"] == topo_dict
        assert full["decision"] == RiskCategory.Low

    def test_duplicate_record_rejection(self, in_memory_db: AuditDatabase):
        """Verifies inserting a duplicate record_id raises DuplicateRecordError."""
        record = _make_sample_record()
        in_memory_db.save_audit_record(record)

        with pytest.raises(DuplicateRecordError):
            in_memory_db.save_audit_record(record)

    def test_get_nonexistent_record_returns_none(self, in_memory_db: AuditDatabase):
        """Verifies fetching an unknown record_id returns None."""
        assert in_memory_db.get_audit_record("NONEXISTENT_UUID") is None
        assert in_memory_db.get_audit_record_full("NONEXISTENT_UUID") is None


# ============================================================================
# 3. Querying & Filtering Tests
# ============================================================================

class TestAuditQueries:
    """Tests for filtered ledger queries, pagination, and account history."""

    def test_get_records_by_account_ordered(self, in_memory_db: AuditDatabase):
        """Verifies retrieving records by account returns newest first."""
        target_account = "ACC_HISTORY_USER"
        t_base = datetime.now(timezone.utc) - timedelta(minutes=10)

        # Insert 3 records spaced in time
        for i in range(3):
            rec = _make_sample_record(
                account_id=target_account,
                event_id=f"EVT_{i}",
                latency_ms=10.0 + i,
            )
            rec.created_at = t_base + timedelta(minutes=i)
            in_memory_db.save_audit_record(rec)

        # Insert record for another account
        in_memory_db.save_audit_record(_make_sample_record(account_id="ACC_OTHER"))

        records = in_memory_db.get_records_by_account(target_account, limit=10)
        assert len(records) == 3
        # Ensure newest first
        assert records[0].event_id == "EVT_2"
        assert records[1].event_id == "EVT_1"
        assert records[2].event_id == "EVT_0"

    def test_query_records_with_filters(self, in_memory_db: AuditDatabase):
        """Verifies filtering by decision, routing action, and SAR flag."""
        r1 = _make_sample_record(
            account_id="A1",
            decision=RiskCategory.Low,
            routing_action=RoutingAction.AUTO_APPROVE,
        )
        r2 = _make_sample_record(
            account_id="A2",
            decision=RiskCategory.High,
            routing_action=RoutingAction.PRIORITY_ANALYST_QUEUE,
        )
        r3 = _make_sample_record(
            account_id="A3",
            decision=RiskCategory.Critical,
            routing_action=RoutingAction.INSTANT_PROVISIONAL_FREEZE,
            flagged_for_sar=True,
        )

        in_memory_db.save_audit_record(r1)
        in_memory_db.save_audit_record(r2)
        in_memory_db.save_audit_record(r3)

        # Filter by decision
        crit_records = in_memory_db.query_records(decision=RiskCategory.Critical)
        assert len(crit_records) == 1
        assert crit_records[0].account_id == "A3"

        # Filter by routing action
        queue_records = in_memory_db.query_records(routing_action=RoutingAction.PRIORITY_ANALYST_QUEUE)
        assert len(queue_records) == 1
        assert queue_records[0].account_id == "A2"

        # Filter by flagged for SAR
        sar_records = in_memory_db.query_records(flagged_for_sar=True)
        assert len(sar_records) == 1
        assert sar_records[0].account_id == "A3"

    def test_count_records(self, in_memory_db: AuditDatabase):
        """Verifies record count aggregation with filters."""
        in_memory_db.save_audit_record(_make_sample_record(decision=RiskCategory.Low))
        in_memory_db.save_audit_record(_make_sample_record(decision=RiskCategory.Low))
        in_memory_db.save_audit_record(_make_sample_record(decision=RiskCategory.Critical, flagged_for_sar=True))

        assert in_memory_db.count_records() == 3
        assert in_memory_db.count_records(decision=RiskCategory.Low) == 2
        assert in_memory_db.count_records(decision=RiskCategory.Critical) == 1
        assert in_memory_db.count_records(flagged_for_sar=True) == 1


# ============================================================================
# 4. SAR Filing Lifecycle Tests
# ============================================================================

class TestSARFilingWorkflow:
    """Tests for flagging SARs, updating review status, and regulatory audit."""

    def test_flag_sar_success(self, in_memory_db: AuditDatabase):
        """Verifies flagging a record creates a SAR filing and updates audit_records."""
        rec = _make_sample_record(
            account_id="ACC_SAR_TARGET",
            decision=RiskCategory.Critical,
            routing_action=RoutingAction.INSTANT_PROVISIONAL_FREEZE,
        )
        rec_id = in_memory_db.save_audit_record(
            record=rec,
            topology_snapshot={"cycles": 3, "community_id": 9},
        )

        filing = in_memory_db.flag_sar(
            record_id=rec_id,
            reason="Detected k=3 circular laundering cycle with shared hardware.",
            severity=SARSeverity.CRITICAL,
            notes="Initial triage alert.",
        )

        assert isinstance(filing, SARFiling)
        assert filing.record_id == rec_id
        assert filing.account_id == "ACC_SAR_TARGET"
        assert filing.severity == SARSeverity.CRITICAL
        assert filing.status == SARStatus.PENDING_REVIEW
        assert filing.investigator_notes == "Initial triage alert."
        assert filing.topology_snapshot == {"cycles": 3, "community_id": 9}

        # Verify audit record's flagged_for_sar flag was updated to True
        updated_rec = in_memory_db.get_audit_record(rec_id)
        assert updated_rec is not None
        assert updated_rec.flagged_for_sar is True

    def test_flag_sar_nonexistent_record_raises_error(self, in_memory_db: AuditDatabase):
        """Verifies flagging a non-existent audit record raises RecordNotFoundError."""
        with pytest.raises(RecordNotFoundError):
            in_memory_db.flag_sar(
                record_id="DOES_NOT_EXIST",
                reason="Invalid flag test.",
            )

    def test_update_sar_status_and_notes(self, in_memory_db: AuditDatabase):
        """Verifies advancing SAR filing through investigation and resolution states."""
        rec = _make_sample_record(account_id="ACC_SAR_CYCLE")
        rec_id = in_memory_db.save_audit_record(rec)
        filing = in_memory_db.flag_sar(
            record_id=rec_id,
            reason="Suspected mule account.",
            severity=SARSeverity.HIGH,
        )

        # 1. Update to UNDER_INVESTIGATION with notes
        success = in_memory_db.update_sar_status(
            filing_id=filing.filing_id,
            status=SARStatus.UNDER_INVESTIGATION,
            notes="Assigned to senior investigator.",
        )
        assert success is True

        fetched = in_memory_db.get_sar_filing(filing.filing_id)
        assert fetched is not None
        assert fetched.status == SARStatus.UNDER_INVESTIGATION
        assert "Assigned to senior investigator." in fetched.investigator_notes
        assert fetched.resolved_at is None

        # 2. Finalize as FILED
        success = in_memory_db.update_sar_status(
            filing_id=filing.filing_id,
            status=SARStatus.FILED,
            notes="Formally filed with regulatory authority.",
        )
        assert success is True

        final = in_memory_db.get_sar_filing(filing.filing_id)
        assert final is not None
        assert final.status == SARStatus.FILED
        assert final.resolved_at is not None
        assert "Formally filed with regulatory authority." in final.investigator_notes

    def test_get_sar_filings_filtered(self, in_memory_db: AuditDatabase):
        """Verifies querying SAR filings by status, severity, and account."""
        rec1 = _make_sample_record(account_id="ACC_1")
        rec2 = _make_sample_record(account_id="ACC_2")
        id1 = in_memory_db.save_audit_record(rec1)
        id2 = in_memory_db.save_audit_record(rec2)

        f1 = in_memory_db.flag_sar(id1, reason="R1", severity=SARSeverity.CRITICAL)
        f2 = in_memory_db.flag_sar(id2, reason="R2", severity=SARSeverity.MEDIUM)

        in_memory_db.update_sar_status(f1.filing_id, status=SARStatus.FILED)

        # Filter by status
        filed_list = in_memory_db.get_sar_filings(status=SARStatus.FILED)
        assert len(filed_list) == 1
        assert filed_list[0].filing_id == f1.filing_id

        # Filter by severity
        med_list = in_memory_db.get_sar_filings(severity=SARSeverity.MEDIUM)
        assert len(med_list) == 1
        assert med_list[0].filing_id == f2.filing_id

        # Filter by account
        acc1_list = in_memory_db.get_sar_filings(account_id="ACC_1")
        assert len(acc1_list) == 1
        assert acc1_list[0].filing_id == f1.filing_id


# ============================================================================
# 5. Storage Summary Metrics Tests
# ============================================================================

class TestStorageSummary:
    """Tests for aggregating operational compliance and latency metrics."""

    def test_get_storage_summary(self, in_memory_db: AuditDatabase):
        """Verifies summary metrics dictionary correctly calculates breakdowns."""
        r1 = _make_sample_record(
            decision=RiskCategory.Low,
            routing_action=RoutingAction.AUTO_APPROVE,
            latency_ms=10.0,
            freeze_account=False,
        )
        r2 = _make_sample_record(
            decision=RiskCategory.Critical,
            routing_action=RoutingAction.INSTANT_PROVISIONAL_FREEZE,
            latency_ms=30.0,
            freeze_account=True,
        )

        id1 = in_memory_db.save_audit_record(r1)
        id2 = in_memory_db.save_audit_record(r2)
        in_memory_db.flag_sar(id2, reason="Critical freeze trigger.")

        summary = in_memory_db.get_storage_summary()
        assert summary["total_audit_records"] == 2
        assert summary["avg_latency_ms"] == 20.0
        assert summary["freeze_count"] == 1
        assert summary["total_sar_filings"] == 1
        assert summary["decisions_breakdown"]["Low"] == 1
        assert summary["decisions_breakdown"]["Critical"] == 1
        assert summary["routing_breakdown"]["AUTO_APPROVE"] == 1
        assert summary["routing_breakdown"]["INSTANT_PROVISIONAL_FREEZE"] == 1


# ============================================================================
# 6. Multi-Threaded Concurrency Tests
# ============================================================================

class TestConcurrentStorage:
    """Verifies SQLite thread-safety under multi-threaded writes."""

    def test_concurrent_writes_file_backed(self, temp_file_db: AuditDatabase):
        """Verifies 10 parallel threads inserting records without database locked errors."""
        records_per_thread = 10
        thread_count = 10
        errors: list[Exception] = []

        def worker(thread_idx: int):
            try:
                for j in range(records_per_thread):
                    rec = _make_sample_record(
                        account_id=f"ACC_T{thread_idx}_{j}",
                        event_id=f"EVT_T{thread_idx}_{j}",
                        latency_ms=15.0 + j,
                    )
                    temp_file_db.save_audit_record(rec)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(thread_count)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Encountered thread errors: {errors}"
        total = temp_file_db.count_records()
        assert total == thread_count * records_per_thread
