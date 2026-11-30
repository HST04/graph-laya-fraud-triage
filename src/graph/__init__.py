r"""
src/graph/__init__.py
In-Memory Heterogeneous Graph Package for Real-Time Fraud Triage.

Exports the core dynamic graph engine managing nodes, edges, sliding-window
TTL eviction, and ego-network extractions for downstream topological mining.
"""

from src.graph.engine import DynamicGraphEngine

__all__ = ["DynamicGraphEngine"]
