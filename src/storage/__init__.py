r"""
src/storage/__init__.py
Immutable SQLite Audit Trail Store & SAR Repository Package.

Operational Purpose:
    Provides ACID-compliant persistence for all graph-augmented triage decisions,
    Laya prompt traces, and Suspicious Activity Reports (SAR). Implements an immutable
    audit trail required by financial regulators (e.g., FinCEN BSA compliance).
"""

from src.storage.audit_db import (
    AuditDatabase,
    DuplicateRecordError,
    RecordNotFoundError,
    SARFiling,
    SARSeverity,
    SARStatus,
    StorageError,
)

__all__ = [
    "AuditDatabase",
    "DuplicateRecordError",
    "RecordNotFoundError",
    "SARFiling",
    "SARSeverity",
    "SARStatus",
    "StorageError",
]
