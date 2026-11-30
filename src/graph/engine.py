r"""
src/graph/engine.py
Dynamic Heterogeneous In-Memory Graph Engine with Sliding-Window TTL Eviction.

Operational Purpose:
    Provides high-throughput, low-latency graph ingestion, edge-history tracking,
    2-hop ego-network subgraph extraction, and sliding-window TTL eviction over
    heterogeneous financial entities (Users, Accounts, Devices, Merchants, IPs).
    Directly powers real-time topological feature extraction (PageRank, Louvain,
    cyclic motif detection) for non-autoregressive triage via Laya.

Mathematical & Theoretical Foundations:
    1. Heterogeneous Directed Attributed Graph:
       Let $G = (V, E, \phi, \psi, \omega)$ where:
         - $V$ is the set of entity vertices.
         - $E \subseteq V \times V$ is the set of directed relational edges.
         - $\phi: V \to \mathcal{T}_V$ maps vertices to categorical entity types:
           $$\mathcal{T}_V = \{\text{User}, \text{Account}, \text{Device}, \text{Merchant}, \text{IPAddress}\}$$
         - $\psi: E \to \mathcal{T}_E$ maps edges to relational interaction types:
           $$\mathcal{T}_E = \{\text{TRANSACTED\_TO}, \text{LOGGED\_IN\_FROM}, \text{ASSOCIATED\_IP}, \text{USED\_IP}, \text{OWNS\_ACCOUNT}\}$$
         - $\omega: E \to \mathcal{A}$ assigns dynamic temporal and financial attributes
           (amount $a \in \mathbb{R}^+$, event timestamp $t \in \mathbb{R}^+$, payment rail, currency).

    2. Sliding-Window TTL Edge Eviction:
       Given a current reference timestamp $t_{\text{ref}}$ and a time-to-live duration $\Delta T_{\text{TTL}}$,
       an edge $e = (u, v)$ with transaction event sequence $\mathcal{S}_e = \{(t_1, a_1), \dots, (t_m, a_m)\}$
       is pruned if its most recent event falls outside the active sliding window:
       $$\text{Keep}(e) \iff \max_{(t_k, a_k) \in \mathcal{S}_e} t_k \ge t_{\text{ref}} - \Delta T_{\text{TTL}}$$
       Nodes $V$ are preserved independently of edge pruning to retain historical cumulative risk
       indicators and identity metadata (e.g. prior fraud tags $\mathbf{1}_{\text{prior\_flagged}}$).

    3. Local 2-Hop Ego-Network Subgraph Extraction:
       For any target node $u \in V$, the $k$-hop ego-network is the vertex-induced subgraph
       $G^{(k)}_u = G[V^{(k)}_u]$ where:
       $$V^{(k)}_u = \{ v \in V \mid d_G(u, v) \le k \}$$
       with distance metric $d_G(u, v)$ computed either over directed outgoing paths or the
       weakly-connected undirected skeleton to discover upstream mule feeders and shared devices.

Complexity Analysis:
    - Node Addition: $O(1)$ time, $O(1)$ amortized memory.
    - Edge Ingestion & Event Appending: $O(1)$ amortized time, $O(1)$ space per event.
    - Sliding-Window TTL Eviction: $O(|E|)$ scan where $|E|$ is bounded to active window events
      $O(\lambda \cdot \Delta T_{\text{TTL}})$ for transaction arrival rate $\lambda$.
    - 2-Hop Ego-Network Extraction: $O(|V_{\text{ego}}| + |E_{\text{ego}}|)$ via breadth-first search.
      Under typical degree bounds $d_{\text{avg}} \le 10$, $|V_{\text{ego}}| \le 100$, yielding $<1\text{ms}$ execution.
"""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import networkx as nx

from src.schemas.graph import NodeType, EdgeType
from src.schemas.events import TransactionEvent, DeviceLoginEvent, PaymentRail


class DynamicGraphEngine:
    r"""
    High-Throughput In-Memory Dynamic Heterogeneous Graph Engine.

    Operational Purpose:
        Maintains an in-memory directed multi-relational graph of financial entities,
        streaming transaction edges, authentication bindings, and network telemetry.
        Provides sliding-window TTL eviction to bound memory utilization while
        retaining historical node metadata for long-term behavioral profiling.

    Attributes:
        graph (nx.DiGraph): Core in-memory directed graph holding entities and edges.
        default_ttl (timedelta): Default time-to-live window for transaction edge persistence.
        total_ingested_events (int): Monotonically increasing counter of processed events.
        total_evicted_edges (int): Monotonically increasing counter of pruned expired edges.
    """

    def __init__(self, default_ttl_seconds: float = 86400.0) -> None:
        r"""
        Initializes the dynamic graph engine with a configurable sliding-window TTL.

        Args:
            default_ttl_seconds: Default edge lifespan in seconds (default: 86400.0s = 24 hours).
        """
        self.graph: nx.DiGraph = nx.DiGraph()
        self.default_ttl: timedelta = timedelta(seconds=default_ttl_seconds)
        self.total_ingested_events: int = 0
        self.total_evicted_edges: int = 0

    # -------------------------------------------------------------------------
    # Node Addition & Entity Typing
    # -------------------------------------------------------------------------

    def add_node(
        self,
        node_id: str,
        node_type: Union[NodeType, str],
        is_prior_flagged: bool = False,
        **attributes: Any,
    ) -> None:
        r"""
        Inserts or updates a heterogeneous entity node with typed attributes.

        Operational Context:
            Preserves historical metadata if the node already exists in the graph.
            Cumulative properties (e.g. `is_prior_flagged`) are logically aggregated.

        Mathematical Formulation:
            Let $v \in V$, with mapping $\phi(v) = \text{node\_type}$.
            If $v \in V$, update $\mathbf{1}_{\text{prior\_flagged}}(v) \leftarrow \mathbf{1}_{\text{prior\_flagged}}(v) \lor \text{flag}$.

        Args:
            node_id: Unique identifier for the entity (e.g., 'ACC_992144', 'DEV_A109').
            node_type: Categorical NodeType enum or corresponding string representation.
            is_prior_flagged: Boolean indicator of confirmed prior fraudulent activity.
            **attributes: Arbitrary additional entity properties (KYC tier, MCC, age, etc.).

        Complexity:
            - Time: $O(1)$ hash table insertion.
            - Space: $O(1)$ node attribute dictionary allocation.
        """
        normalized_type = (
            node_type.value if isinstance(node_type, NodeType) else str(node_type)
        )

        if node_id in self.graph:
            existing_attrs = self.graph.nodes[node_id]
            # Accumulate prior flagged status
            prior_flag = existing_attrs.get("is_prior_flagged", False) or is_prior_flagged
            existing_attrs.update(attributes)
            existing_attrs["is_prior_flagged"] = prior_flag
            # Retain or upgrade node_type
            if "node_type" not in existing_attrs:
                existing_attrs["node_type"] = normalized_type
        else:
            self.graph.add_node(
                node_id,
                node_type=normalized_type,
                is_prior_flagged=is_prior_flagged,
                created_at=datetime.now(timezone.utc),
                **attributes,
            )

    def add_account(
        self,
        account_id: str,
        is_prior_flagged: bool = False,
        kyc_tier: str = "TIER_1",
        **attributes: Any,
    ) -> None:
        r"""Convenience helper to insert an Account entity node."""
        self.add_node(
            node_id=account_id,
            node_type=NodeType.Account,
            is_prior_flagged=is_prior_flagged,
            kyc_tier=kyc_tier,
            **attributes,
        )

    def add_device(
        self,
        device_id: str,
        hardware_fingerprint: Optional[str] = None,
        **attributes: Any,
    ) -> None:
        r"""Convenience helper to insert a Device entity node."""
        self.add_node(
            node_id=device_id,
            node_type=NodeType.Device,
            hardware_fingerprint=hardware_fingerprint or device_id,
            **attributes,
        )

    def add_user(
        self,
        user_id: str,
        is_prior_flagged: bool = False,
        risk_score: float = 0.0,
        **attributes: Any,
    ) -> None:
        r"""Convenience helper to insert a User identity entity node."""
        self.add_node(
            node_id=user_id,
            node_type=NodeType.User,
            is_prior_flagged=is_prior_flagged,
            risk_score=risk_score,
            **attributes,
        )

    def add_merchant(
        self,
        merchant_id: str,
        mcc: Optional[str] = None,
        risk_tier: str = "LOW",
        **attributes: Any,
    ) -> None:
        r"""Convenience helper to insert a Merchant entity node."""
        self.add_node(
            node_id=merchant_id,
            node_type=NodeType.Merchant,
            mcc=mcc,
            risk_tier=risk_tier,
            **attributes,
        )

    def add_ip(
        self,
        ip_address: str,
        is_vpn: bool = False,
        asn: Optional[str] = None,
        **attributes: Any,
    ) -> None:
        r"""Convenience helper to insert an IPAddress entity node."""
        self.add_node(
            node_id=ip_address,
            node_type=NodeType.IPAddress,
            is_vpn=is_vpn,
            asn=asn,
            **attributes,
        )

    # -------------------------------------------------------------------------
    # Edge Addition & Stream Ingestion
    # -------------------------------------------------------------------------

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        edge_type: Union[EdgeType, str],
        timestamp: Optional[datetime] = None,
        amount: Optional[float] = None,
        **attributes: Any,
    ) -> None:
        r"""
        Inserts or aggregates a directed relational edge between two entities.

        Operational Context:
            In pure directed graphs ($nx.DiGraph$), multiple successive events between
            the same source and target pair (e.g. repeated UPI transfers) are tracked
            via an internal `events` timeline list on the edge. This preserves full
            temporal auditability and event-level TTL pruning while retaining $O(1)$
            direct edge lookup.

        Mathematical Formulation:
            Let $e = (u, v) \in E$.
            Edge weight for graph spectral routines:
            $$w(e) = \sum_{(t_k, a_k) \in \mathcal{S}_e} a_k$$

        Args:
            source_id: Originating entity identifier $u$.
            target_id: Destination entity identifier $v$.
            edge_type: Relational type $\psi(e)$ (e.g., TRANSACTED_TO, LOGGED_IN_FROM).
            timestamp: Event occurrence timestamp in UTC.
            amount: Monetary transfer amount (if applicable).
            **attributes: Supplemental edge metadata (channel, currency, session, etc.).

        Complexity:
            - Time: $O(1)$ edge dictionary lookup and event append.
            - Space: $O(1)$ memory allocation per event.
        """
        normalized_type = (
            edge_type.value if isinstance(edge_type, EdgeType) else str(edge_type)
        )
        event_time = timestamp or datetime.now(timezone.utc)
        if event_time.tzinfo is None:
            event_time = event_time.replace(tzinfo=timezone.utc)

        event_record = {
            "timestamp": event_time,
            "amount": amount,
            **attributes,
        }

        if self.graph.has_edge(source_id, target_id):
            edge_data = self.graph[source_id][target_id]
            # Append to multi-event history
            events_list: List[Dict[str, Any]] = edge_data.setdefault("events", [])
            events_list.append(event_record)

            # Update latest attributes
            edge_data["timestamp"] = event_time
            edge_data["edge_type"] = normalized_type

            if amount is not None:
                current_total = edge_data.get("total_amount", 0.0)
                edge_data["total_amount"] = current_total + float(amount)
                edge_data["latest_amount"] = float(amount)
                # Primary weight used by centrality algorithms
                edge_data["weight"] = edge_data["total_amount"]

            # Merge arbitrary attributes
            for k, v in attributes.items():
                edge_data[k] = v
        else:
            total_amt = float(amount) if amount is not None else 0.0
            initial_data: Dict[str, Any] = {
                "edge_type": normalized_type,
                "timestamp": event_time,
                "amount": float(amount) if amount is not None else None,
                "latest_amount": float(amount) if amount is not None else None,
                "total_amount": total_amt,
                "weight": total_amt if amount is not None else 1.0,
                "events": [event_record],
            }
            initial_data.update(attributes)
            self.graph.add_edge(source_id, target_id, **initial_data)

    def ingest_transaction(
        self,
        event: Union[TransactionEvent, Dict[str, Any]],
    ) -> None:
        r"""
        Ingests a streaming monetary transaction into the heterogeneous graph.

        Operational Purpose:
            Parses and validates a TransactionEvent contract, registers participant
            Account/Merchant entities, binds client hardware (Device) and IPAddress nodes,
            and creates the directed TRANSACTED_TO transfer edge.

        Graph Ingestion Topology:
            - Nodes: $u \in \text{Account}, v \in \text{Account/Merchant}, d \in \text{Device}, ip \in \text{IPAddress}$
            - Directed Edges:
              1. $u \xrightarrow{\text{TRANSACTED\_TO}} v$ (weighted by transaction amount)
              2. $u \xrightarrow{\text{LOGGED\_IN\_FROM}} d$ (if device_id present)
              3. $d \xrightarrow{\text{ASSOCIATED\_IP}} ip$ (if device_id and ip_address present)

        Args:
            event: Pydantic TransactionEvent instance or equivalent deserialized dictionary.

        Complexity:
            - Time: $O(1)$ bounded constant operations for schema validation & node/edge insertion.
            - Space: $O(1)$ memory growth per transaction.
        """
        if isinstance(event, dict):
            event_obj = TransactionEvent.model_validate(event)
        else:
            event_obj = event

        ts = event_obj.timestamp
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)

        # 1. Register Source Account
        self.add_node(
            node_id=event_obj.source_account,
            node_type=NodeType.Account,
        )

        # 2. Register Target Destination (Merchant or Account)
        target_id = event_obj.target_account
        if target_id.startswith("MERCHANT_") or "mcc" in event_obj.metadata:
            self.add_node(
                node_id=target_id,
                node_type=NodeType.Merchant,
                mcc=event_obj.metadata.get("mcc"),
            )
        else:
            self.add_node(
                node_id=target_id,
                node_type=NodeType.Account,
            )

        # 3. Add Directed Transaction Edge (Source -> Target)
        self.add_edge(
            source_id=event_obj.source_account,
            target_id=event_obj.target_account,
            edge_type=EdgeType.TRANSACTED_TO,
            timestamp=ts,
            amount=event_obj.amount,
            currency=event_obj.currency,
            payment_rail=(
                event_obj.payment_rail.value
                if isinstance(event_obj.payment_rail, PaymentRail)
                else str(event_obj.payment_rail)
            ),
            channel=event_obj.channel,
            event_id=event_obj.event_id,
            metadata=event_obj.metadata,
        )

        # 4. Bind Device Association if available
        if event_obj.device_id:
            dev_id = event_obj.device_id
            self.add_node(node_id=dev_id, node_type=NodeType.Device)
            self.add_edge(
                source_id=event_obj.source_account,
                target_id=dev_id,
                edge_type=EdgeType.LOGGED_IN_FROM,
                timestamp=ts,
                event_id=event_obj.event_id,
            )

            # 5. Bind Device -> IP Association if available
            if event_obj.ip_address:
                ip_id = event_obj.ip_address
                self.add_node(node_id=ip_id, node_type=NodeType.IPAddress)
                self.add_edge(
                    source_id=dev_id,
                    target_id=ip_id,
                    edge_type=EdgeType.ASSOCIATED_IP,
                    timestamp=ts,
                    event_id=event_obj.event_id,
                )

        self.total_ingested_events += 1

    def ingest_device_login(
        self,
        event: Union[DeviceLoginEvent, Dict[str, Any]],
    ) -> None:
        r"""
        Ingests a client hardware authentication & session establishment event.

        Operational Purpose:
            Maps bipartite connections between Account and Device entities to detect
            shared hardware farms, credential stuffing rings, and unauthorized session hijacking.

        Graph Ingestion Topology:
            - Nodes: $u \in \text{Account}, d \in \text{Device}, ip \in \text{IPAddress}$
            - Directed Edges:
              1. $u \xrightarrow{\text{LOGGED\_IN\_FROM}} d$
              2. $d \xrightarrow{\text{ASSOCIATED\_IP}} ip$ (if ip_address present)

        Args:
            event: Pydantic DeviceLoginEvent instance or deserialized dictionary.

        Complexity:
            - Time: $O(1)$ constant operations.
            - Space: $O(1)$ graph additions.
        """
        if isinstance(event, dict):
            event_obj = DeviceLoginEvent.model_validate(event)
        else:
            event_obj = event

        ts = event_obj.timestamp
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)

        # 1. Register Account and Device nodes
        self.add_node(node_id=event_obj.account_id, node_type=NodeType.Account)
        self.add_node(node_id=event_obj.device_id, node_type=NodeType.Device)

        # 2. Add Login Association Edge (Account -> Device)
        self.add_edge(
            source_id=event_obj.account_id,
            target_id=event_obj.device_id,
            edge_type=EdgeType.LOGGED_IN_FROM,
            timestamp=ts,
            event_id=event_obj.event_id,
            session_id=event_obj.session_id,
            os_version=event_obj.os_version,
            connection_type=event_obj.connection_type,
            metadata=event_obj.metadata,
        )

        # 3. Add Device -> IP Association Edge if IP is present
        if event_obj.ip_address:
            self.add_node(node_id=event_obj.ip_address, node_type=NodeType.IPAddress)
            self.add_edge(
                source_id=event_obj.device_id,
                target_id=event_obj.ip_address,
                edge_type=EdgeType.ASSOCIATED_IP,
                timestamp=ts,
                event_id=event_obj.event_id,
            )

        self.total_ingested_events += 1

    # -------------------------------------------------------------------------
    # Sliding-Window TTL Edge Eviction
    # -------------------------------------------------------------------------

    def evict_expired_edges(
        self,
        current_time: Optional[datetime] = None,
        ttl_seconds: Optional[float] = None,
    ) -> int:
        r"""
        Prunes transaction and interaction edges strictly older than the active sliding window.

        Operational Purpose:
            Enforces memory-bounded real-time operation (FR-1.3). Prunes edges whose
            latest event timestamps fall outside the lookback window while preserving
            all nodes and their cumulative attributes (historical risk, flags, KYC data).

        Mathematical Formulation:
            Let $t_{\text{ref}}$ be the evaluation timestamp and $\Delta T_{\text{TTL}}$ the window duration.
            The cutoff boundary is:
            $$t_{\text{cutoff}} = t_{\text{ref}} - \Delta T_{\text{TTL}}$$
            For each edge $e = (u, v) \in E$:
            1. If $e$ contains event history $\mathcal{S}_e$, retain events $\mathcal{S}'_e = \{(t_k, a_k) \in \mathcal{S}_e \mid t_k \ge t_{\text{cutoff}}\}$.
            2. If $\mathcal{S}'_e = \emptyset$ (or scalar timestamp $t_e < t_{\text{cutoff}}$), prune edge:
               $$E \leftarrow E \setminus \{e\}$$
            3. Vertices $V$ remain unchanged: $V \leftarrow V$.

        Args:
            current_time: Evaluation reference time in UTC. If None, uses the maximum
                          observed timestamp in the graph or `datetime.now(timezone.utc)`.
            ttl_seconds: Custom TTL duration in seconds. If None, uses `self.default_ttl`.

        Returns:
            int: Total count of pruned directed edges.

        Complexity:
            - Time: $O(|E|)$ scan across all existing edges.
            - Space: $O(|E_{\text{evicted}}|)$ auxiliary memory to stage edges for removal.
        """
        ttl_delta = (
            timedelta(seconds=ttl_seconds)
            if ttl_seconds is not None
            else self.default_ttl
        )

        # Determine reference time
        if current_time is None:
            max_ts: Optional[datetime] = None
            for _, _, data in self.graph.edges(data=True):
                edge_ts = data.get("timestamp")
                if edge_ts and (max_ts is None or edge_ts > max_ts):
                    max_ts = edge_ts
            ref_time = max_ts or datetime.now(timezone.utc)
        else:
            ref_time = current_time

        if ref_time.tzinfo is None:
            ref_time = ref_time.replace(tzinfo=timezone.utc)

        cutoff_time = ref_time - ttl_delta
        edges_to_remove: List[Tuple[str, str]] = []

        for u, v, data in self.graph.edges(data=True):
            events = data.get("events")
            if events:
                # Filter valid events within window
                valid_events = [
                    ev for ev in events
                    if (
                        ev["timestamp"].replace(tzinfo=timezone.utc)
                        if ev["timestamp"].tzinfo is None
                        else ev["timestamp"]
                    ) >= cutoff_time
                ]

                if not valid_events:
                    edges_to_remove.append((u, v))
                else:
                    # Update edge metrics to match remaining active events
                    data["events"] = valid_events
                    latest_ev = valid_events[-1]
                    data["timestamp"] = latest_ev["timestamp"]
                    data["latest_amount"] = latest_ev.get("amount")
                    if any(ev.get("amount") is not None for ev in valid_events):
                        data["total_amount"] = sum(
                            float(ev["amount"]) for ev in valid_events if ev.get("amount") is not None
                        )
                        data["weight"] = data["total_amount"]
            else:
                edge_ts = data.get("timestamp")
                if edge_ts:
                    if edge_ts.tzinfo is None:
                        edge_ts = edge_ts.replace(tzinfo=timezone.utc)
                    if edge_ts < cutoff_time:
                        edges_to_remove.append((u, v))

        for u, v in edges_to_remove:
            self.graph.remove_edge(u, v)

        evicted_count = len(edges_to_remove)
        self.total_evicted_edges += evicted_count
        return evicted_count

    # -------------------------------------------------------------------------
    # Ego-Network Subgraph Extraction
    # -------------------------------------------------------------------------

    def get_ego_subgraph(
        self,
        node_id: str,
        radius: int = 2,
        undirected: bool = False,
    ) -> nx.DiGraph:
        r"""
        Extracts the $k$-hop ego-network subgraph centered at the target entity.

        Operational Purpose:
            Limits downstream compute (PageRank, Louvain modularity, cycle mining)
            strictly to the local neighborhood under investigation, guaranteeing
            sub-15ms feature extraction SLAs without acquiring global graph locks.

        Mathematical Formulation:
            For target entity $u$, the vertex set of the $k$-hop ego-subgraph is:
            $$V^{(k)}_u = \{ v \in V \mid d(u, v) \le k \}$$
            The induced subgraph is $G[V^{(k)}_u] = (V^{(k)}_u, E \cap (V^{(k)}_u \times V^{(k)}_u))$.
            - If `undirected=False`: Distance $d(u, v)$ follows directed outgoing paths.
            - If `undirected=True`: Distance $d(u, v)$ considers the underlying undirected skeleton,
              capturing both inbound funders (upstream mules) and outbound receivers.

        Args:
            node_id: Central focal entity node identifier $u$.
            radius: Neighborhood hop depth $k$ (default: 2).
            undirected: When True, traverses edges in both directions while preserving
                        directed edge orientations in the extracted subgraph.

        Returns:
            nx.DiGraph: A deep-copy or induced subgraph representing $G[V^{(k)}_u]$.
                        Returns an empty DiGraph if `node_id` is absent.

        Complexity:
            - Time: $O(|V_{\text{ego}}| + |E_{\text{ego}}|)$ via breadth-first search.
            - Space: $O(|V_{\text{ego}}| + |E_{\text{ego}}|)$ for subgraph copying.
        """
        if node_id not in self.graph:
            return nx.DiGraph()

        ego_g = nx.ego_graph(
            self.graph,
            n=node_id,
            radius=radius,
            undirected=undirected,
        )
        return ego_g.copy()

    # -------------------------------------------------------------------------
    # Domain-Specific Topological Queries & Helpers
    # -------------------------------------------------------------------------

    def get_node_type(self, node_id: str) -> Optional[NodeType]:
        r"""
        Retrieves the categorical NodeType for a given entity, or None if absent.
        """
        if node_id not in self.graph:
            return None
        raw_type = self.graph.nodes[node_id].get("node_type")
        if not raw_type:
            return None
        try:
            return NodeType(raw_type)
        except ValueError:
            return None

    def get_shared_devices(self, account_id: str) -> Set[str]:
        r"""
        Identifies all Device hardware fingerprints associated with a given Account.

        Formulation:
            $$\mathcal{D}(u) = \{ d \in V \mid \phi(d) = \text{Device} \land (u, d) \in E \land \psi(u, d) = \text{LOGGED\_IN\_FROM} \}$$

        Complexity:
            $O(d_{\text{out}}(u))$ out-degree traversal.
        """
        if account_id not in self.graph:
            return set()

        devices: Set[str] = set()
        for successor in self.graph.successors(account_id):
            node_attrs = self.graph.nodes[successor]
            if node_attrs.get("node_type") == NodeType.Device.value:
                devices.add(successor)
        return devices

    def get_shared_device_accounts(self, account_id: str) -> Set[str]:
        r"""
        Finds all distinct accounts sharing one or more hardware devices with the target account.

        Operational Context:
            Primary signal for syndicates operating multiple accounts on emulator farms
            or single physical smartphones.

        Formulation:
            $$\mathcal{S}_{\text{acc}}(u) = \bigcup_{d \in \mathcal{D}(u)} \{ v \in V \mid \phi(v) = \text{Account} \land v \ne u \land (v, d) \in E \}$$

        Complexity:
            $O(|\mathcal{D}(u)| \cdot \bar{d}_{\text{in}}(Device))$ bounded traversal.
        """
        shared_devices = self.get_shared_devices(account_id)
        other_accounts: Set[str] = set()

        for dev in shared_devices:
            for pred in self.graph.predecessors(dev):
                if pred != account_id:
                    node_attrs = self.graph.nodes[pred]
                    if node_attrs.get("node_type") == NodeType.Account.value:
                        other_accounts.add(pred)

        return other_accounts

    def get_1h_degrees(
        self,
        account_id: str,
        current_time: Optional[datetime] = None,
    ) -> Tuple[int, int]:
        r"""
        Computes incoming and outgoing transaction counts strictly within a 1-hour window.

        Operational Context:
            Captures sudden velocity spikes (e.g. rapid fan-in of small deposits
            followed by immediate aggregate fan-out).

        Mathematical Formulation:
            Let $\Delta T = 3600\text{s}$ and $t_{\text{ref}}$ be the current time.
            $$k_{\text{in}}^{1h}(u) = \sum_{v \in \mathcal{N}_{\text{in}}(u)} \sum_{(t_k, a_k) \in \mathcal{S}_{(v, u)}} \mathbf{1}_{[t_{\text{ref}} - \Delta T, t_{\text{ref}}]}(t_k)$$
            $$k_{\text{out}}^{1h}(u) = \sum_{w \in \mathcal{N}_{\text{out}}(u)} \sum_{(t_k, a_k) \in \mathcal{S}_{(u, w)}} \mathbf{1}_{[t_{\text{ref}} - \Delta T, t_{\text{ref}}]}(t_k)$$

        Returns:
            Tuple[int, int]: (in_degree_1h, out_degree_1h).
        """
        if account_id not in self.graph:
            return 0, 0

        ref_time = current_time or datetime.now(timezone.utc)
        if ref_time.tzinfo is None:
            ref_time = ref_time.replace(tzinfo=timezone.utc)
        cutoff_1h = ref_time - timedelta(hours=1)

        # In-degree calculation (incoming transactions)
        in_count = 0
        for pred in self.graph.predecessors(account_id):
            edge_data = self.graph[pred][account_id]
            if edge_data.get("edge_type") == EdgeType.TRANSACTED_TO.value:
                events = edge_data.get("events", [])
                if events:
                    for ev in events:
                        ev_ts = ev["timestamp"]
                        if ev_ts.tzinfo is None:
                            ev_ts = ev_ts.replace(tzinfo=timezone.utc)
                        if ev_ts >= cutoff_1h:
                            in_count += 1
                else:
                    ts = edge_data.get("timestamp")
                    if ts and (ts.tzinfo is None or ts.replace(tzinfo=timezone.utc)) >= cutoff_1h:
                        in_count += 1

        # Out-degree calculation (outgoing transactions)
        out_count = 0
        for succ in self.graph.successors(account_id):
            edge_data = self.graph[account_id][succ]
            if edge_data.get("edge_type") == EdgeType.TRANSACTED_TO.value:
                events = edge_data.get("events", [])
                if events:
                    for ev in events:
                        ev_ts = ev["timestamp"]
                        if ev_ts.tzinfo is None:
                            ev_ts = ev_ts.replace(tzinfo=timezone.utc)
                        if ev_ts >= cutoff_1h:
                            out_count += 1
                else:
                    ts = edge_data.get("timestamp")
                    if ts and (ts.tzinfo is None or ts.replace(tzinfo=timezone.utc)) >= cutoff_1h:
                        out_count += 1

        return in_count, out_count

    # -------------------------------------------------------------------------
    # Properties & Graph Health Metrics
    # -------------------------------------------------------------------------

    @property
    def node_count(self) -> int:
        r"""Total count of vertices currently resident in the in-memory graph."""
        return self.graph.number_of_nodes()

    @property
    def edge_count(self) -> int:
        r"""Total count of directed relational edges currently active in the graph."""
        return self.graph.number_of_edges()

    def get_nodes_by_type(self, node_type: Union[NodeType, str]) -> List[str]:
        r"""
        Filters and returns all node identifiers matching the specified NodeType.
        """
        normalized = (
            node_type.value if isinstance(node_type, NodeType) else str(node_type)
        )
        return [
            node_id
            for node_id, data in self.graph.nodes(data=True)
            if data.get("node_type") == normalized
        ]
