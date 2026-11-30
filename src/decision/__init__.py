r"""
src/decision/__init__.py
Direct Laya Decision Layer Package.

Operational Purpose:
    Provides direct integration with the official Laya Decision Engine (v0.3.29+)
    for real-time, non-autoregressive fraud triage evaluation.
    Encapsulates typed question schemas, ModernBERT multi-head inference,
    RLCD calibrated probability parsing, and policy routing.
"""

from src.decision.questions import (
    TRIAGE_QUESTIONS,
    TRIAGE_CATEGORY_CRITERIA,
    URGENCY_SCORE_CRITERIA,
    FREEZE_ACCOUNT_INSTRUCTION,
    build_fraud_triage_questions,
    validate_laya_questions,
)
from src.decision.engine import (
    LayaDecisionEngine,
    resolve_policy_action,
)

__all__ = [
    "TRIAGE_QUESTIONS",
    "TRIAGE_CATEGORY_CRITERIA",
    "URGENCY_SCORE_CRITERIA",
    "FREEZE_ACCOUNT_INSTRUCTION",
    "build_fraud_triage_questions",
    "validate_laya_questions",
    "LayaDecisionEngine",
    "resolve_policy_action",
]
