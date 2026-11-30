r"""
src/routing/__init__.py
Deterministic Policy Decision Router Package.

Operational Purpose:
    Translates calibrated posterior probabilities and decision flags produced by
    Laya's non-autoregressive ModernBERT heads into deterministic, production-grade
    operational actions (AUTO_APPROVE, STEP_UP_2FA, PRIORITY_ANALYST_QUEUE,
    INSTANT_PROVISIONAL_FREEZE). Guarantees sub-0.5ms routing SLA with zero hallucination.
"""

from src.routing.router import (
    FIXED_THRESHOLDS,
    PolicyRouter,
    PolicyRoutingDecision,
)

__all__ = [
    "FIXED_THRESHOLDS",
    "PolicyRouter",
    "PolicyRoutingDecision",
]
