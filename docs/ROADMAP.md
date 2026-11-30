# Implementation Roadmap & Engineering Architecture Blueprint

## Project: Graph-Augmented Real-Time Fraud Triage with Laya
**Document Status:** Approved & Active Architecture Guide  
**Integration Runtimes:** Python 3.10+, Laya SDK (v0.4.0+), NetworkX 3.2+, Pydantic v2, FastAPI, SQLite, Streamlit  

---

## 1. Architectural Philosophy & Pair Programming Protocol

1. **Slice-by-Slice Collaborative Pair Programming**:
   - Every module is engineered incrementally: **small stuff first, then compile altogether**.
   - No monolithic autonomous code dumps. Each slice is written, tested with unit tests, verified, and reviewed.
2. **Descriptive Comments & Type Annotation Standard**:
   - Every data structure, class, function, parameter, and return type must include rich, descriptive docstrings and comments.
   - Explicitly detail:
     - Operational purpose and business logic.
     - Algorithmic time and space complexity ($O(\cdot)$).
     - Theoretical / mathematical foundations (graph topology, PageRank, Louvain modularity, RLCD decision calibration).
     - Explicit Python typing via Pydantic v2 and `typing`.
3. **Direct Laya Engine Integration**:
   - Uses the official `laya` package (v0.4.0+) directly (`from laya import Router, Agent`).
   - Uses `Router(preload=True)` for production sub-35ms routing with automatic hardware device selection ($\text{CUDA} \to \text{MPS} \to \text{XPU} \to \text{CPU}$).
   - Leverages native non-autoregressive typed heads (`choice`, `score`, `noul`) with built-in RLCD calibration and strict `instructions`-based question contracts.
   - No mock emulators or fallback layers.
4. **Resilient Telemetry over Hard Failure**:
   - The sub-15ms feature extraction and sub-40ms end-to-end latency targets are tracked via detailed millisecond telemetry.
   - The system must remain resilient and never collapse if latency targets are exceeded on complex graph structures.
5. **Data Consultation Protocol**:
   - Never generate or fabricate synthetic/benchmark test data autonomously.
   - Consult with the user on the exact dataset strategy when testing and benchmarking phases are reached.
6. **Project Context via Graphify**:
   - Graphify (`graphify-out/graph.json`) maintains persistent knowledge graph indexing of repository relationships.
   - Run `graphify update .` after code modifications to keep AST and semantic graphs up to date.

---

## 2. Target Modular Project Architecture

```
e:\Graph Theory_Fintech\
├── .agents/                      # Workspace agent rules & workflows
│   ├── rules/
│   │   ├── pair_programming.md  # Slice-by-slice development & docstring rules
│   │   └── graphify.md          # Knowledge graph context rules
│   └── workflows/
│       └── graphify.md
├── GEMINI.md                     # Project-level agent rules loaded in every convo
├── graphify-out/                 # Graphify knowledge graph (AST, Semantic, HTML)
├── data/                         # Datasets (Strategy consulted with user)
├── docs/                         # PRD, Requirements, Technical Breakdown, Roadmap
│   ├── PRD.md
│   ├── REQUIREMENTS.md
│   ├── TECHNICAL_BREAKDOWN.md
│   ├── DATASETS.md
│   ├── ROADMAP.md                # This document
│   └── ...
├── src/
│   ├── __init__.py
│   ├── schemas/                  # [Slice 1] Type contracts & Pydantic v2 models
│   │   ├── __init__.py
│   │   ├── events.py             # Ingestion events (transactions, device logins)
│   │   ├── graph.py              # Node/edge types & topology metrics
│   │   ├── state.py              # Synthesized Laya context state
│   │   └── decision.py           # Typed choices, scores, probabilities, audit
│   ├── graph/                    # [Slice 2] In-memory graph storage
│   │   ├── __init__.py
│   │   └── engine.py             # Heterogeneous DiGraph & sliding-window TTL
│   ├── features/                 # [Slice 3 & 4] Graph algorithms & synthesis
│   │   ├── __init__.py
│   │   ├── cycles.py             # Bounded temporal cycle DFS (k=2..4)
│   │   ├── centrality.py         # Local ego-graph PageRank & Louvain
│   │   ├── extractor.py          # Unified feature extractor with resilient telemetry
│   │   └── synthesizer.py        # Token-capped (<=350 tokens) Laya state serializer
│   ├── decision/                 # [Slice 5] Direct Laya Decision Layer
│   │   ├── __init__.py
│   │   └── engine.py             # Native Laya Router/Agent execution & schema mapping
│   ├── storage/                  # [Slice 6A] Immutable audit trail store
│   │   ├── __init__.py
│   │   └── audit_db.py           # SQLite repository for decisions & SAR logs
│   ├── routing/                  # [Slice 6B] Policy decision routing
│   │   ├── __init__.py
│   │   └── router.py             # Fixed threshold policy router
│   ├── pipeline.py               # [Slice 7] Compiled orchestrator pipeline
│   ├── api/                      # [Slice 8] High-throughput FastAPI microservice
│   │   ├── __init__.py
│   │   └── server.py             # Ingestion, triage, audit, & subgraph endpoints
│   └── dashboard/                # [Slice 9] Interactive human-in-the-loop UI
│       └── app.py                # Streamlit graph investigator & triage workbench
├── tests/                        # Granular unit & integration test suites
│   ├── conftest.py
│   ├── test_schemas.py
│   ├── test_graph_engine.py
│   ├── test_features.py
│   ├── test_synthesizer.py
│   ├── test_decision.py
│   ├── test_storage.py
│   ├── test_router.py
│   ├── test_pipeline_e2e.py
│   └── test_api.py
└── requirements.txt
```

---

## 3. The 10 Implementation Slices

```mermaid
flowchart TD
    S1[Slice 1: Schemas & Contracts] --> S2[Slice 2: In-Memory Graph Engine]
    S2 --> S3[Slice 3: Graph Feature Extractor]
    S3 --> S4[Slice 4: State Synthesizer]
    S4 --> S5[Slice 5: Direct Laya Decision Layer]
    S5 --> S6[Slice 6: Storage & Policy Router]
    S6 --> S7[Slice 7: Pipeline Integration & Telemetry]
    S7 --> S8[Slice 8: FastAPI Microservice]
    S8 --> S9[Slice 9: Streamlit Dashboard]
    S9 --> S10[Slice 10: Graphify Sync & Verification]

    style S1 fill:#1e293b,stroke:#3b82f6,stroke-width:2px,color:#fff
    style S2 fill:#1e293b,stroke:#10b981,stroke-width:2px,color:#fff
    style S3 fill:#1e293b,stroke:#10b981,stroke-width:2px,color:#fff
    style S4 fill:#1e293b,stroke:#8b5cf6,stroke-width:2px,color:#fff
    style S5 fill:#1e293b,stroke:#f59e0b,stroke-width:2px,color:#fff
    style S6 fill:#1e293b,stroke:#ec4899,stroke-width:2px,color:#fff
    style S7 fill:#1e293b,stroke:#06b6d4,stroke-width:2px,color:#fff
    style S8 fill:#1e293b,stroke:#3b82f6,stroke-width:2px,color:#fff
    style S9 fill:#1e293b,stroke:#84cc16,stroke-width:2px,color:#fff
    style S10 fill:#1e293b,stroke:#e11d48,stroke-width:2px,color:#fff
```

### 🔹 Slice 1: Core Schemas, Data Structures & Type Definitions
- **Deliverables**:
  - `src/schemas/events.py`: `PaymentRail` enum, `TransactionEvent`, `DeviceLoginEvent` models with timestamp parsing and amount validators.
  - `src/schemas/graph.py`: `NodeType`, `EdgeType`, `GraphTopologyMetrics` (in-degree, out-degree, PageRank, cyclic motifs, shared devices, Louvain community ID, community risk density).
  - `src/schemas/state.py`: `LayaStatePayload` representing the synthesized prompt representation.
  - `src/schemas/decision.py`: `RiskCategory` (`Low`, `Medium`, `High`, `Critical`), `RoutingAction`, `DecisionResult`, `AuditRecord`.
  - `tests/test_schemas.py`: Validation tests for serialization, defaults, and boundary conditions.
- **Verification**: `pytest tests/test_schemas.py` passes cleanly.

### 🔹 Slice 2: Dynamic In-Memory Graph Engine
- **Deliverables**:
  - `src/graph/engine.py`: `DynamicGraphEngine` wrapping pure `nx.DiGraph`.
  - Dynamic node additions (`User`, `Account`, `Device`, `Merchant`, `IPAddress`) and typed directed edges (`TRANSACTED_TO`, `LOGGED_IN_FROM`, `USED_IP`).
  - Sliding-window TTL edge eviction routine: filters or purges edges older than configurable duration (default 24h) while retaining historical node metadata.
  - 2-hop ego-network subgraph extraction helper.
  - `tests/test_graph_engine.py`: Tests for edge insertion, node typing, ego subgraph extraction, and TTL eviction.
- **Verification**: `pytest tests/test_graph_engine.py` passes.

### 🔹 Slice 3: Topological Feature Extractor & Cycle Mining
- **Deliverables**:
  - `src/features/cycles.py`: Depth-bounded directed cycle mining ($k \in \{2, 3, 4\}$) via DFS with cycle de-duplication.
  - `src/features/centrality.py`: Directed PageRank ($\alpha=0.85$) and Louvain modularity clustering calculated on the 2-hop local ego-subgraph.
  - `src/features/extractor.py`: `FeatureExtractor` coordinating cycle detection, centrality, hardware sharing, and execution timer telemetry (resilient tracking, non-blocking).
  - `tests/test_features.py`: Unit tests verifying cycle detection on circular rings ($A \to B \to C \to A$), PageRank bounds, and Louvain modularity scoring.
- **Verification**: `pytest tests/test_features.py` passes.

### 🔹 Slice 4: Topological State Synthesizer
- **Deliverables**:
  - `src/features/synthesizer.py`: Transforms raw tabular properties and topological metrics into a concise natural language and structured JSON summary ($\le 350$ tokens).
  - Deterministic string formulation ensuring zero variance for identical inputs.
  - `tests/test_synthesizer.py`: Validates token count limits, schema conformance, and determinism.
- **Verification**: `pytest tests/test_synthesizer.py` passes.

### 🔹 Slice 5: Direct Laya Decision Layer
- **Deliverables**:
  - `src/decision/engine.py`: Direct integration with installed `laya.Router` (`Router(preload=True)`) or `laya.Agent`.
  - Typed questions specification matching official Laya schema:
    - Choice head: `triage_category` with `type: "choice"`, `instructions: "..."`, and `criteria: {"Low": "...", "Medium": "...", "High": "...", "Critical": "..."}`
    - Score head: `urgency_score` with `type: "score"`, `instructions: "..."`, and ordered list `criteria: ["routine", "standard", "elevated", "high priority", "immediate emergency"]`
    - Noul head: `freeze_account` with `type: "noul"`, `instructions: "..."` (evaluates binary proposition)
  - Leverages native Laya RLCD calibration and `answers` output format directly (`choice`, `probabilities`, `score`, `noul`, `confidence`).
  - Supports model selection (`model="typed-decisions"`, `model="multilingual"`, or auto-routed) and batch acceleration via `sort_by_length=True`.
  - `tests/test_decision.py`: Tests validating question formatting and decision evaluation via Laya.
- **Verification**: `pytest tests/test_decision.py` passes.

### 🔹 Slice 6: Policy Router & SQLite Audit Trail Store
- **Deliverables**:
  - `src/storage/audit_db.py`: Lightweight SQLite store (`sqlite3`) managing tables:
    - `audit_records`: `account_id`, `event_id`, `decision`, `urgency_score`, `probabilities`, `latency_ms`, `created_at`.
    - `sar_filings`: Suspicious Activity Reports flagged for manual investigation.
  - `src/routing/router.py`: Fixed policy router mapping decisions to operational actions:
    - $P(\text{Low}) \ge 0.90 \implies$ `AUTO_APPROVE`
    - $P(\text{Med}) \ge 0.50 \implies$ `STEP_UP_2FA`
    - $P(\text{High}) \ge 0.60 \implies$ `PRIORITY_ANALYST_QUEUE`
    - $P(\text{Critical}) \ge 0.70$ or `freeze == True` $\implies$ `INSTANT_PROVISIONAL_FREEZE`
    - *Documentation Note*: Explicitly highlights that changing risk thresholds requires redeployment in this fixed version, but can be externalized to dynamic configurations for production.
  - `tests/test_storage.py` and `tests/test_router.py`: Verification of policy routing and database CRUD.
- **Verification**: `pytest tests/test_storage.py tests/test_router.py` passes.

### 🔹 Slice 7: End-to-End Orchestrator Pipeline & Telemetry Benchmarks
- **Deliverables**:
  - `src/pipeline.py`: Re-compiled, high-performance `GraphLayaTriagePipeline` orchestrating Slices 1 through 6.
  - Millisecond telemetry recording:
    $$t_{\text{total}} = t_{\text{graph}} + t_{\text{synth}} + t_{\text{laya}} + t_{\text{routing}} + t_{\text{audit}}$$
  - `tests/test_pipeline_e2e.py`: End-to-end integration test.
- **Verification**: `pytest tests/test_pipeline_e2e.py` passes.

### 🔹 Slice 8: FastAPI Microservice
- **Deliverables**:
  - `src/api/server.py`: High-throughput asynchronous REST gateway:
    - `POST /events/transaction`: Ingest real-time transaction event.
    - `POST /triage/{account_id}`: Real-time triage evaluation with SLA header telemetry.
    - `GET /subgraph/{account_id}`: 2-hop neighborhood JSON for visualization.
    - `GET /audit/records`: Query historical audit logs and SAR queue.
  - `tests/test_api.py`: FastAPI `TestClient` suite.
- **Verification**: `pytest tests/test_api.py` passes.

### 🔹 Slice 9: Interactive Streamlit Dashboard
- **Deliverables**:
  - `src/dashboard/app.py`: Streamlit-based investigator portal:
    - Account lookup with interactive 2-hop PyVis graph visualization.
    - Louvain community coloring and circular laundering edge highlighting.
    - ModernBERT decision head breakdown (choice probabilities, urgency meter).
    - Human-in-the-loop SAR resolution button (`Confirm Fraud`, `Clear False Positive`).
- **Verification**: Launch and visual confirmation via `streamlit run src/dashboard/app.py`.

### 🔹 Slice 10: Knowledge Graph Refresh & Verification
- **Deliverables**:
  - Run `graphify update .` to index all newly created modules and schemas into the persistent knowledge graph.
  - Verify node relationships and update `graph.html`.

---

## 4. Key Architectural Alignment Decisions Log

| Decision Area | Chosen Strategy | Rationale |
| :--- | :--- | :--- |
| **Code Structure** | Decoupled Modular Architecture (`src/schemas`, `src/graph`, `src/features`, `src/decision`, `src/storage`, `src/routing`, `src/api`, `src/dashboard`) | Clean separation of concerns, high testability, aligned with slice-by-slice development. |
| **Schema Validation** | Pydantic v2 (`BaseModel`) | Fast C-core serialization, strict field validation, native compatibility with FastAPI and Laya's `decide(schema=...)`. |
| **Graph Backend** | In-Memory `networkx.DiGraph` with inline filtering | High flexibility, straightforward sliding-window TTL pruning, avoids premature indexing complexity. |
| **Centrality & Clustering** | Local Ego-Graph Louvain & Directed PageRank | Evaluated strictly on the 2-hop ego-neighborhood to maintain sub-15ms execution without global graph locks. |
| **Decision Model** | Direct official `laya` package (v0.4.0+) | Native typed heads (`choice`, `score`, `noul`), `Router(preload=True)`, RLCD calibrated probabilities, zero hallucination, sub-35ms execution. |
| **Fallback/Emulator** | **None** | Direct execution on genuine Laya engine; no mock or emulator layer needed. |
| **Latency SLA** | Resilient Telemetry Target | Measured and tracked continuously, but does not abort transactions if an edge case runs longer. |
| **Policy Routing** | Hardcoded Calibrated Router | Documented that threshold changes require application redeployment (can be externalized in future production iterations). |
| **Audit Persistence** | Lightweight SQLite Store | File-based ACID storage for compliance, triage history, and SAR investigations. |
| **External Interfaces** | FastAPI microservice followed by Streamlit Dashboard | Provides high-throughput streaming ingestion followed by human-in-the-loop visual triage. |
| **Data Strategy** | Consultation before generation | Test and benchmark datasets will be aligned with the user prior to creation. |
