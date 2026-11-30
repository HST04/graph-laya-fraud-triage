r"""
slice3/cycles.py
Depth-Bounded Temporal Directed Cycle Mining for Fraud Ring Detection.

Operational Purpose:
    Discovers circular money laundering motifs (layering loops) of lengths k in {2, 3, 4}
    passing through a target financial account within a bounded sliding time window (e.g. 1 hour).
    Such cycles (e.g. A -> B -> C -> A) represent classic "round-tripping" or layering topologies
    in fintech, where funds circulate to obfuscate origin and destination.

Mathematical & Theoretical Foundations:
    1. Directed Simple Cycle Definition:
       Let $G_T = (V, E_T)$ be a directed transaction multigraph where each edge
       $e = (u, v) \in E_T$ corresponds to a monetary transfer with timestamp $t(e) \in \mathbb{R}^+$
       and amount $a(e) \in \mathbb{R}^+$.
       A directed simple cycle $C$ of length $k$ rooted at target account $u_0$ is a sequence of
       vertices $(u_0, u_1, \dots, u_{k-1}, u_k)$ such that:
         - $u_0 = u_k = \text{target\_account}$
         - $u_i \ne u_j$ for all $0 \le i < j \le k-1$ (all intermediate accounts are distinct)
         - $(u_i, u_{i+1}) \in E_T$ for all $0 \le i < k$.

    2. Temporal Monotonicity & Window Validity:
       A cycle is temporally valid if there exists an edge event assignment
       $(e_1, e_2, \dots, e_k)$ with respective timestamps $t_1, t_2, \dots, t_k$ satisfying:
         $$t_1 \le t_2 \le \dots \le t_k$$
         $$t_k - t_1 \le \Delta T_{\text{window}}$$
       where $\Delta T_{\text{window}}$ is the sliding temporal evaluation horizon (default: 3600s).

    3. Algorithmic Complexity:
       - Time Complexity: $O(d_{\text{out}}^k)$ where $d_{\text{out}}$ is the average out-degree
         and $k \le 4$. In local 2-hop ego-neighborhoods, $d_{\text{out}} \le 10$, bounding total
         path evaluations to $\le 10^3 = 1000$ operations, guaranteeing sub-millisecond execution ($<1\text{ms}$).
       - Space Complexity: $O(k)$ recursion depth and path tracking stack, bounded to $O(1)$ memory.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple
import networkx as nx
from pydantic import BaseModel, Field

try:
    from src.schemas.graph import EdgeType
    TRANSACTED_TO_VAL = EdgeType.TRANSACTED_TO.value
except ImportError:
    TRANSACTED_TO_VAL = "TRANSACTED_TO"


class DetectedCycle(BaseModel):
    r"""
    Data contract encapsulating an individual detected circular transaction motif.

    Attributes:
        nodes: Sequence of account IDs starting and terminating at the target account.
        length: Hop count $k \in \{2, 3, 4\}$.
        duration_seconds: Total elapsed time between first and final transfer in the cycle.
        total_amount: Cumulative sum of monetary transfers across the cycle edges.
        pattern_description: Concise string description (e.g. 'A -> B -> C -> A (within 18m)').
    """
    nodes: List[str] = Field(
        ...,
        description="Directed vertex sequence forming the cycle [u_0, u_1, ..., u_0]."
    )
    length: int = Field(
        ...,
        ge=2,
        le=4,
        description="Cycle hop length k in {2, 3, 4}."
    )
    duration_seconds: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Temporal span (seconds) between initial and closing transactions."
    )
    total_amount: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Sum of transaction amounts participating in the cycle."
    )
    pattern_description: str = Field(
        ...,
        description="Human-readable and synthesizer-ready formatted cycle pattern."
    )


class CycleMiningResult(BaseModel):
    r"""
    Summary payload of temporal cycle mining for a focal account.

    Attributes:
        target_account: Identifier of the account evaluated.
        cycles: List of distinct detected simple cycles passing through the account.
        cycle_count: Total count of detected circular motifs.
        shortest_length: Hop length of the shortest detected cycle, or None if acyclic.
        execution_time_ms: Measured algorithmic execution latency in milliseconds.
    """
    target_account: str = Field(
        ...,
        description="Focal account under evaluation."
    )
    cycles: List[DetectedCycle] = Field(
        default_factory=list,
        description="Collection of unique detected simple cycles."
    )
    cycle_count: int = Field(
        default=0,
        ge=0,
        description="Total number of distinct circular motifs detected."
    )
    shortest_length: Optional[int] = Field(
        default=None,
        ge=2,
        le=4,
        description="Shortest cycle path length ($k \\in \\{2, 3, 4\\}$) or None if acyclic."
    )
    execution_time_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Latency overhead in milliseconds."
    )


def _format_cycle_pattern(nodes: List[str], duration_seconds: Optional[float]) -> str:
    r"""
    Formats the node cycle sequence and optional temporal duration into a standard pattern string.

    Examples:
        - "ACC_1 -> ACC_2 -> ACC_3 -> ACC_1 (within 18m)"
        - "ACC_1 -> ACC_2 -> ACC_1 (within 45s)"
        - "ACC_1 -> ACC_2 -> ACC_1" (if duration is None)
    """
    path_str = " -> ".join(nodes)
    if duration_seconds is None:
        return path_str

    if duration_seconds < 60.0:
        time_str = f"{int(round(duration_seconds))}s"
    elif duration_seconds < 3600.0:
        time_str = f"{int(round(duration_seconds / 60.0))}m"
    else:
        hours = duration_seconds / 3600.0
        time_str = f"{hours:.1f}h"

    return f"{path_str} (within {time_str})"


def _extract_edge_events(
    edge_data: Dict[str, Any]
) -> List[Tuple[Optional[datetime], Optional[float]]]:
    r"""
    Extracts and standardizes transaction events from edge attribute dictionaries.

    Returns:
        List of (timestamp_utc, amount) tuples sorted chronologically by timestamp.
    """
    events = edge_data.get("events")
    results: List[Tuple[Optional[datetime], Optional[float]]] = []

    if events and isinstance(events, list):
        for ev in events:
            if isinstance(ev, dict):
                raw_ts = ev.get("timestamp")
                amt = ev.get("amount")
                amt_flt = float(amt) if amt is not None else None
                if raw_ts is not None and isinstance(raw_ts, datetime):
                    ts_utc = raw_ts.replace(tzinfo=timezone.utc) if raw_ts.tzinfo is None else raw_ts
                    results.append((ts_utc, amt_flt))
                else:
                    results.append((None, amt_flt))
    else:
        raw_ts = edge_data.get("timestamp")
        amt = edge_data.get("amount") or edge_data.get("latest_amount")
        amt_flt = float(amt) if amt is not None else None
        if raw_ts is not None and isinstance(raw_ts, datetime):
            ts_utc = raw_ts.replace(tzinfo=timezone.utc) if raw_ts.tzinfo is None else raw_ts
            results.append((ts_utc, amt_flt))
        else:
            results.append((None, amt_flt))

    # Sort events by timestamp where available
    results.sort(key=lambda x: (x[0] is None, x[0]))
    return results


def find_temporal_cycles(
    graph: nx.DiGraph,
    target_account: str,
    min_depth: int = 2,
    max_depth: int = 4,
    time_window_seconds: float = 3600.0,
    edge_type_filter: Optional[str] = TRANSACTED_TO_VAL,
) -> CycleMiningResult:
    r"""
    Executes depth-bounded temporal DFS to detect simple directed cycles containing target_account.

    Operational Purpose:
        Searches all simple directed paths $u_0 \to u_1 \to \dots \to u_{k-1} \to u_k$
        where $u_0 = u_k = \text{target\_account}$, $2 \le k \le 4$, subject to:
          - $u_1, \dots, u_{k-1}$ are distinct nodes $\ne u_0$.
          - Each edge $(u_i, u_{i+1})$ matches `edge_type_filter` (default: TRANSACTED_TO).
          - Temporal monotonicity: exists valid sequence of timestamps $t_1 \le t_2 \le \dots \le t_k$.
          - Sliding window constraint: $t_k - t_1 \le \text{time\_window\_seconds}$.

    Mathematical Formulation:
        Let $G = (V, E)$. Paths are explored via backtracking DFS up to depth $k \le 4$.
        For edges with timestamps, a transition from edge $i$ at time $t_i$ to edge $i+1$
        requires selecting an event with timestamp $t_{i+1} \ge t_i$ such that
        $t_{i+1} - t_1 \le \Delta T_{\text{window}}$.
        If graph edges do not carry timestamps, cycles are verified by topological structure alone.

    Args:
        graph: In-memory directed graph (or extracted ego-subgraph).
        target_account: Target account ID acting as the focal cycle root.
        min_depth: Minimum cycle length (default: 2, e.g. A <-> B reciprocal transfer).
        max_depth: Maximum cycle length (default: 4, e.g. A -> B -> C -> D -> A).
        time_window_seconds: Maximum allowed time window between initial and closing hop (default: 3600s).
        edge_type_filter: Restricts traversal to specific edge types (default: TRANSACTED_TO).

    Returns:
        CycleMiningResult containing detected cycles, shortest length, and telemetry.

    Complexity:
        - Time: $O(d_{\text{out}}^k)$ with $k \le 4$, typically $<1\text{ms}$ on ego-graphs.
        - Space: $O(k)$ stack depth.
    """
    start_time_perf = time.perf_counter()

    if target_account not in graph:
        return CycleMiningResult(
            target_account=target_account,
            cycles=[],
            cycle_count=0,
            shortest_length=None,
            execution_time_ms=(time.perf_counter() - start_time_perf) * 1000.0,
        )

    found_cycles_map: Dict[Tuple[str, ...], DetectedCycle] = {}

    def _dfs_search(
        current_node: str,
        current_depth: int,
        path: List[str],
        visited: Set[str],
        chain_events: List[Tuple[Optional[datetime], Optional[float]]],
    ) -> None:
        if current_depth > max_depth:
            return

        for successor in graph.successors(current_node):
            edge_data = graph[current_node][successor]

            # Enforce edge type filtering if specified
            if edge_type_filter is not None:
                etype = edge_data.get("edge_type")
                if etype is not None and etype != edge_type_filter:
                    continue

            edge_events = _extract_edge_events(edge_data)
            if not edge_events:
                # If no events at all, represent with empty event
                edge_events = [(None, None)]

            # Check if cycle closed back to target_account
            if successor == target_account:
                hop_count = current_depth
                if min_depth <= hop_count <= max_depth:
                    # Validate temporal consistency
                    valid_match = _check_temporal_match(
                        chain_events, edge_events, time_window_seconds
                    )
                    if valid_match is not None:
                        duration_sec, total_amt = valid_match
                        full_path = path + [target_account]
                        cycle_key = tuple(full_path)

                        pattern_desc = _format_cycle_pattern(full_path, duration_sec)
                        detected = DetectedCycle(
                            nodes=full_path,
                            length=hop_count,
                            duration_seconds=duration_sec,
                            total_amount=total_amt,
                            pattern_description=pattern_desc,
                        )
                        # Keep or update if shorter duration
                        if cycle_key not in found_cycles_map:
                            found_cycles_map[cycle_key] = detected
                        else:
                            existing = found_cycles_map[cycle_key]
                            if (
                                detected.duration_seconds is not None
                                and existing.duration_seconds is not None
                                and detected.duration_seconds < existing.duration_seconds
                            ):
                                found_cycles_map[cycle_key] = detected
                # Do not recurse past target_account
                continue

            # Intermediate node exploration
            if successor not in visited and current_depth < max_depth:
                # Find compatible forward events
                last_ts = chain_events[-1][0] if chain_events else None
                first_ts = chain_events[0][0] if chain_events else None

                for ev_ts, ev_amt in edge_events:
                    # Temporal check: ev_ts >= last_ts and ev_ts - first_ts <= window
                    is_valid = True
                    if ev_ts is not None and last_ts is not None:
                        if ev_ts < last_ts:
                            is_valid = False
                    if ev_ts is not None and first_ts is not None:
                        if (ev_ts - first_ts).total_seconds() > time_window_seconds:
                            is_valid = False

                    if is_valid:
                        visited.add(successor)
                        path.append(successor)
                        chain_events.append((ev_ts, ev_amt))

                        _dfs_search(
                            current_node=successor,
                            current_depth=current_depth + 1,
                            path=path,
                            visited=visited,
                            chain_events=chain_events,
                        )

                        chain_events.pop()
                        path.pop()
                        visited.remove(successor)

                        # To keep DFS fast and avoid branch explosion on multi-event edges,
                        # explore the earliest valid event
                        break

    # Begin DFS from target_account
    for first_hop in graph.successors(target_account):
        edge_data = graph[target_account][first_hop]
        if edge_type_filter is not None:
            etype = edge_data.get("edge_type")
            if etype is not None and etype != edge_type_filter:
                continue

        first_events = _extract_edge_events(edge_data)
        if not first_events:
            first_events = [(None, None)]

        for ev_ts, ev_amt in first_events:
            if first_hop == target_account:
                # Self-loop: ignore or handle if min_depth allows (here min_depth >= 2)
                continue

            path = [target_account, first_hop]
            visited = {target_account, first_hop}
            chain_events = [(ev_ts, ev_amt)]

            _dfs_search(
                current_node=first_hop,
                current_depth=2,
                path=path,
                visited=visited,
                chain_events=chain_events,
            )

    cycles_list = list(found_cycles_map.values())
    # Sort cycles by length ascending, then duration ascending
    cycles_list.sort(key=lambda c: (c.length, c.duration_seconds or 0.0))

    shortest = min((c.length for c in cycles_list), default=None)
    elapsed_ms = (time.perf_counter() - start_time_perf) * 1000.0

    return CycleMiningResult(
        target_account=target_account,
        cycles=cycles_list,
        cycle_count=len(cycles_list),
        shortest_length=shortest,
        execution_time_ms=elapsed_ms,
    )


def _check_temporal_match(
    chain_events: List[Tuple[Optional[datetime], Optional[float]]],
    closing_events: List[Tuple[Optional[datetime], Optional[float]]],
    time_window_seconds: float,
) -> Optional[Tuple[Optional[float], Optional[float]]]:
    r"""
    Checks if there is a valid closing event that satisfies temporal ordering and window bounds.

    Returns:
        Optional[Tuple[Optional[float], Optional[float]]]:
            (duration_seconds, total_amount) if valid, or None if temporal condition fails.
    """
    first_ts = chain_events[0][0] if chain_events else None
    last_ts = chain_events[-1][0] if chain_events else None

    # Calculate preliminary sum of amounts in chain
    chain_amt_sum = sum(amt for _, amt in chain_events if amt is not None)
    has_any_amount = any(amt is not None for _, amt in chain_events)

    for close_ts, close_amt in closing_events:
        is_valid = True
        if close_ts is not None and last_ts is not None:
            if close_ts < last_ts:
                is_valid = False
        if close_ts is not None and first_ts is not None:
            diff = (close_ts - first_ts).total_seconds()
            if diff > time_window_seconds or diff < 0:
                is_valid = False

        if is_valid:
            duration = None
            if first_ts is not None and close_ts is not None:
                duration = max(0.0, (close_ts - first_ts).total_seconds())

            tot_amt = None
            if has_any_amount or close_amt is not None:
                tot_amt = chain_amt_sum + (close_amt if close_amt is not None else 0.0)

            return duration, tot_amt

    # If events are non-temporal (None timestamps), structural cycle is valid
    if all(ts is None for ts, _ in chain_events) and all(ts is None for ts, _ in closing_events):
        tot_amt = chain_amt_sum + sum(amt for _, amt in closing_events if amt is not None)
        return None, (tot_amt if has_any_amount else None)

    return None
