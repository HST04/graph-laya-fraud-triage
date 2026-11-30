# System & Engineering Requirements

## Project Title: Graph-Augmented Real-Time Fraud Triage with Laya
**Document Version:** 1.0.0  
**Target System:** High-Throughput Real-Time Fraud Triage Pipeline  
**Status:** Approved for Implementation  

---

## 1. Functional Requirements (FR)

### FR-1: Streaming Ingestion & Dynamic Graph Construction
- **FR-1.1:** The system shall ingest incoming financial events (transfers, deposits, logins, device bindings) via a streaming interface (Kafka/JSON-RPC/REST).
- **FR-1.2:** The system shall model incoming events into an in-memory heterogeneous graph:
  - **Node Types:** `User`, `Account`, `Merchant`, `Device`, `IPAddress`.
  - **Edge Types:** `TRANSACTED_TO` (directed, weighted by amount and timestamp), `LOGGED_IN_FROM` (Account $\to$ Device), `USED_IP` (Device $\to$ IPAddress).
- **FR-1.3:** The graph shall support dynamic sliding-window pruning, automatically evicting edges older than a configurable TTL (default: 24 hours) while preserving aggregated historical node metrics.

### FR-2: Real-Time Graph Feature Extraction
- **FR-2.1:** For any target entity undergoing triage, the graph engine shall extract subgraphs up to 2-hops and compute:
  - **Degree Centrality:** In-degree, out-degree, and transaction volume ratios (e.g., rapid fan-out vs. fan-in).
  - **PageRank Centrality:** Directed PageRank score reflecting the entity's prestige and reachability within money flows.
  - **Betweenness Centrality:** Identification of high-traffic bridge nodes routing transactions between disparate user clusters.
  - **Community Detection:** Dynamic Louvain / Leiden modularity clustering to identify dense, isolated clusters (syndicate fraud rings).
  - **Temporal Cycle Mining:** Depth-limited directed cycle detection (finding cycles of length $k \in \{2, 3, 4\}$, e.g., $A \to B \to C \to A$) within a 60-minute lookback window.
- **FR-2.2:** Graph feature extraction for a single account must complete in $\le 15\text{ms}$ under standard load.

### FR-3: Account-Centric State Synthesizer
- **FR-3.1:** The system shall convert tabular account features and graph-topological metrics into a standardized, structured JSON/Text state representation suitable for Laya.
- **FR-3.2:** The synthesized state must serialize:
  - Account identification and behavioral metadata (tenure, velocity).
  - Explicit graph statistics (PageRank, community ID, community risk density).
  - Structural anomalies (detected cycles, shared hardware count, betweenness score).
- **FR-3.3:** The state document length shall not exceed 350 tokens, ensuring ultra-fast encoding by ModernBERT.

### FR-4: Laya Non-Autoregressive Decision Evaluation
- **FR-4.1:** The decision layer shall utilize the **Laya** decision engine via `laya.Router` (`from laya import Router`), supporting the checkpoint family:
  - `convaiinnovations/laya-typed-decisions` (ModernBERT-large, 421M params, 1024 context tokens) for specialized decision tasks.
  - `convaiinnovations/laya` (ModernBERT-large, 421M params, 512 context tokens) for general English text.
  - `convaiinnovations/laya-multilingual` (mmBERT-base, 322M params, 1024–8192 context tokens) for 100+ languages with 2x faster forward passes.
- **FR-4.2:** The model shall evaluate typed questions in a single forward pass without autoregressive generation, following the official `instructions`-keyed schema:
  - **Question 1 (`choice`):** `instructions`: `"What is the fraud risk triage category for this account based on its graph topology and velocity?"`  
    *Criteria Mapping:* `{"Low": "...", "Medium": "...", "High": "...", "Critical": "..."}`. Output: predicted label, confidence, and calibrated softmax probabilities.
  - **Question 2 (`score`):** `instructions`: `"What is the operational urgency for manual investigation?"`  
    *Criteria List:* Ordered levels `["Routine periodic review", "Standard queue (within 24 hours)", "Elevated queue (within 4 hours)", "High-priority queue (within 30 minutes)", "Emergency immediate intervention (within 5 minutes)"]`. Output: expected ordinal value $\mathbb{E}[S] \in [1.0, 5.0]$.
  - **Question 3 (`noul`):** `instructions`: `"Should outgoing transfers from this account be provisionally frozen?"`  
    *Output:* Calibrated probability $P(\text{true}) \in [0.0, 1.0]$.
- **FR-4.3:** Laya inference shall execute in $\le 20\text{ms}$ on an NVIDIA T4 GPU and $\le 45\text{ms}$ on an 8-core CPU via ONNX Runtime (with optional INT8 dynamic quantization for ~2x CPU acceleration). Production servers shall use `Router(preload=True)` to guarantee zero cold-start delay.

### FR-5: Calibrated Probability & Threshold Routing Head
- **FR-5.1:** Laya must output a softmax probability distribution over all choice options that strictly sums to 1.0.
- **FR-5.2:** The system shall apply learned temperature scaling calibration to guarantee that predicted probabilities reflect true empirical risk.
- **FR-5.3:** The automated router shall enforce policy-driven routing rules:
  - If $P(\text{Low}) \ge 0.90 \implies$ **Auto-Approve** (0 latency delay).
  - If $P(\text{Medium}) \ge 0.50 \implies$ **Friction Step-Up** (Trigger biometric / SMS OTP verification).
  - If $P(\text{High}) \ge 0.60 \implies$ **Priority Analyst Queue** (Route to human investigator with graph visual).
  - If $P(\text{Critical}) \ge 0.70 \implies$ **Instant Automated Freeze** (Provisional 15-minute hold on outgoing transfers).

### FR-6: Triage Dashboard & Human-in-the-Loop Explainability
- **FR-6.1:** A lightweight visual dashboard (Streamlit / FastHTML / React) shall display:
  - An interactive subgraph showing the flagged account and its 2-hop neighborhood.
  - Node color coding by Louvain community and risk score.
  - Highlighted directed paths demonstrating cyclic laundering patterns.
  - Laya's predicted choice, ordinal urgency score, and confidence distribution.
- **FR-6.2:** The dashboard shall allow fraud investigators to record ground-truth determinations (`Confirmed Fraud`, `False Positive`, `Suspicious`) to fuel continuous active learning.

---

## 2. Non-Functional Requirements (NFR)

### NFR-1: Performance & Latency SLAs
```
┌───────────────────────────────────────────────┬────────────┬────────────┐
│ Pipeline Stage                                │ P50 SLA    │ P95 SLA    │
├───────────────────────────────────────────────┼────────────┼────────────┤
│ Graph Edge Insertion & Neighbor Lookup        │ < 3.0 ms   │ < 6.0 ms   │
│ Topological Feature Extraction (Louvain/PR)   │ < 8.0 ms   │ < 15.0 ms  │
│ State Serialization                           │ < 0.5 ms   │ < 1.0 ms   │
│ Laya Model Forward Pass (GPU T4)              │ < 12.0 ms  │ < 18.0 ms  │
│ Routing Logic & Payload Assembly              │ < 0.5 ms   │ < 1.0 ms   │
├───────────────────────────────────────────────┼────────────┼────────────┤
│ TOTAL END-TO-END PIPELINE LATENCY             │ < 24.0 ms  │ < 39.0 ms  │
└───────────────────────────────────────────────┴────────────┴────────────┘
```

### NFR-2: Throughput & Scalability
- The system shall sustain a minimum throughput of **500 triage evaluations per second per GPU worker (NVIDIA T4)**.
- For horizontal scaling, the graph partitioner shall distribute subgraphs by community clusters or account hashing across stateless Laya inference workers.

### NFR-3: Determinism & Zero Hallucination Guarantee
- **Zero Generative Text:** Under no circumstances shall the production decision layer invoke an autoregressive text generator for real-time routing. All outputs must be constrained to predefined typed heads.
- **Reproducibility:** Given the identical serialized state JSON, Laya must produce bitwise identical probability distributions on the same hardware runtime.

### NFR-4: Probability Calibration & Reliability
- **Expected Calibration Error (ECE):** The model must achieve $ECE \le 0.03$ on the validation set.
- **Brier Score:** The multi-class Brier score for the 4-way triage choice must be $\le 0.12$.
- **Graceful Fallback:** If the graph service fails or encounters a timeout (>20ms), the system shall automatically fallback to a baseline tabular Laya evaluation, emitting a `DEGRADED_TOPOLOGY` telemetry flag.

### NFR-5: Auditability & Compliance
- Every triage decision must be logged with an immutable audit trail containing:
  - Account ID & Transaction ID
  - Graph Topology Snapshot (Node count, Edge count, Community ID, Detected Cycles)
  - Exact Laya State Prompt string
  - Full output probability distribution
  - Policy routing rule triggered
  - Timestamp (UTC ISO 8601 with millisecond precision).

### NFR-6: Security & Privacy
- All personally identifiable information (PII) such as Account Numbers, Device IDs, and IP addresses must be hashed using a salted SHA-256 hash before insertion into the graph and state synthesizer.

---

## 3. Environment & Hardware Specifications

### 3.1 Inference Infrastructure
- **Primary Target (Cloud/Server):** NVIDIA T4 (16GB VRAM) or NVIDIA L4 (24GB VRAM) running Ubuntu 22.04 LTS / Windows Server.
- **Local / Edge Target (Apple Silicon):** M1/M2/M3/M4 Max using `laya-mlx` for ultra-low power local triage.
- **CPU Fallback Target:** x86_64 CPU (8+ cores, AVX-512) running ONNX Runtime with INT8 / FP16 quantization.

### 3.2 Software Stack & Versions
- **Runtime:** Python 3.10 or 3.11
- **Deep Learning Framework:** PyTorch $\ge 2.2.0$, Transformers $\ge 4.40.0$
- **Decision Engine:** `laya` ($\ge 0.1.0$), `convaiinnovations/laya-typed-decisions`
- **Base Encoder:** `answerdotai/ModernBERT-base` (FlashAttention-2 compatible)
- **Graph Analytics:** `networkx` ($\ge 3.2$), with optional GPU acceleration via `cuGraph` / `RAPIDS`
- **API Framework:** `FastAPI` ($\ge 0.110.0$), `uvicorn` ($\ge 0.28.0$), `pydantic` ($\ge 2.6.0$)
- **Visualization:** `matplotlib`, `pyvis` or `Streamlit`
