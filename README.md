# Graph-Augmented Real-Time Fraud Triage with Laya
> **A Two-Stage Relational Intelligence & Discriminative Decision System for Sub-40ms Financial Crime Triage**

[![ModernBERT](https://img.shields.io/badge/Encoder-ModernBERT%20%7C%20mmBERT-blue.svg)](https://huggingface.co/convaiinnovations/laya)
[![Laya Decision Engine](https://img.shields.io/badge/Decision%20Engine-Laya%20(v0.3.29+)-orange.svg)](https://github.com/NandhaKishorM/laya)
[![Graph Theory](https://img.shields.io/badge/Graph-NetworkX%20%7C%20cuGraph-green.svg)](https://networkx.org/)
[![Inference SLA](https://img.shields.io/badge/Inference-P95%20%3C%2040ms-brightgreen.svg)](#-architecture-at-a-glance)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

---

## 📌 Executive Summary

Financial fraud is rarely an isolated event; it is organized across mule networks, synthetic identities, and shared hardware fingerprints. While traditional fraud detection stacks rely on tabular gradient boosting (e.g., XGBoost, LightGBM) over isolated transaction records, they cannot capture multi-hop relational topologies. Conversely, deploying Generative Large Language Models (LLMs) on real-time payment rails introduces prohibitive latency (800ms–3000ms), non-deterministic token generation, and poor probability calibration.

**Graph-Augmented Real-Time Fraud Triage with Laya** addresses multi-hop latency and hallucination constraints by coupling two components:
1. **Dynamic Heterogeneous Graph Analysis**: Continuous in-memory graph construction with real-time extraction of topological features (Louvain community detection for fraud rings, PageRank & Betweenness centrality for hub/mule identification, and directed cycle motif detection for circular laundering).
2. **Discriminative Decision Intelligence via Laya**: A non-autoregressive decision model based on ModernBERT with typed decision heads (`choice`, `score`, `noul`). Laya evaluates graph-topological state summaries in a single forward pass without autoregressive generation, achieving sub-40ms P95 latency on commodity GPUs (NVIDIA T4), strictly bounded outputs, elimination of generative hallucination, and calibrated decision confidence (Expected Calibration Error < 0.03).

---

## 📂 Project Specification Index

Project specifications, architectural blueprints, datasets, and outreach materials are documented below:

| Document | Description | Key Focus Areas |
| :--- | :--- | :--- |
| **[ROADMAP.md](docs/ROADMAP.md)** | Implementation Roadmap & Architecture Blueprint | 10 modular slices, pair programming protocol, Laya integration, SLA telemetry |
| **[PRD.md](docs/PRD.md)** | Product Requirements Document | User personas, business objectives, success metrics, user stories, guardrails |
| **[REQUIREMENTS.md](docs/REQUIREMENTS.md)** | Functional & Non-Functional Specs | FRs (Graph, Ingestion, Decision, Triage), NFRs (Latency SLA, ECE, Auditability), Environment Matrix |
| **[TECHNICAL_BREAKDOWN.md](docs/TECHNICAL_BREAKDOWN.md)** | Engineering Deep-Dive | Architecture diagrams, JSON schemas, graph algorithms, Laya SDK integration, benchmark baselines |
| **[DATASETS.md](docs/DATASETS.md)** | Datasets & Preprocessing | Elliptic Bitcoin, PaySim, IEEE-CIS, Synthetic UPI Graph Generator, Hugging Face `typed-decisions` |
| **[WHY_THIS_PROJECT_MATTERS.md](docs/WHY_THIS_PROJECT_MATTERS.md)** | Industry Impact & Career Narrative | Real-time payment mandates (UPI/FedNow/Pix), Generative vs. Discriminative trade-offs, recruiter positioning |
| **[YOUTUBE_VIDEO_SCRIPT.md](docs/YOUTUBE_VIDEO_SCRIPT.md)** | Technical Video Script (2-Minute Walkthrough) | Second-by-second storyboard, visual cues, OBS/screen setup, retention hooks, thumbnail & SEO |
| **[LINKEDIN_POST_GUIDE.md](docs/LINKEDIN_POST_GUIDE.md)** | Industry & Recruiter Outreach | Post outlines, technical metric callouts, and presentation notes |

---

## ⚡ Architecture at a Glance

```
                         REAL-TIME TRANSACTION STREAM
                                      │
                                      ▼
             ┌──────────────────────────────────────────────────┐
             │       Phase 1: Dynamic Graph Layer               │
             │  • Heterogeneous Graph (Users, Merchants, Devs)  │
             │  • Louvain Community Detection (Fraud Rings)     │
             │  • PageRank & Centrality (Hubs / Mules)          │
             │  • Temporal Cycle Mining (A → B → C → A)         │
             └────────────────────────┬─────────────────────────┘
                                      │  Account-Centric
                                      │  Topological Vector
                                      ▼
             ┌──────────────────────────────────────────────────┐
             │       Phase 2: Topological State Synthesizer     │
             │  Compiles graph context + tabular signals        │
             │  into structured natural-language state summary  │
             └────────────────────────┬─────────────────────────┘
                                      │
                                      ▼
             ┌──────────────────────────────────────────────────┐
             │       Phase 3: Laya Decision Engine              │
             │  • Base: ModernBERT Encoder (Non-Autoregressive) │
             │  • Typed Head: Choice ["Low","Med","High","Crit"]│
             │  • Typed Head: Urgency Score (1..5)              │
             │  • Single Forward Pass: Sub-40ms on T4 GPU       │
             │  • Expected Calibration Error (ECE) < 0.03       │
             └────────────────────────┬─────────────────────────┘
                                      │
                                      ▼
             ┌──────────────────────────────────────────────────┐
             │       Phase 4: Real-Time Triage Routing          │
             │  • Auto-Approve (Low Risk, High Confidence)      │
             │  • Step-Up Auth / Friction (Medium Risk)         │
             │  • High-Priority Analyst Queue (High / Critical) │
             │  • Instant Account Suspension / Mule Freeze      │
             └──────────────────────────────────────────────────┘
```

---

## 🛠️ Quick Start Reference

### 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/HST04/graph-laya-fraud-triage.git
cd graph-laya-fraud-triage

# Install dependencies
pip install -r requirements.txt
```

### 2. End-to-End Pipeline Triage (`GraphLayaTriagePipeline`)

The compiled pipeline integrates dynamic graph ingestion, 2-hop topological extraction, state synthesis, Laya decision inference, deterministic policy action routing, and SQLite WAL audit logging:

```python
from src.pipeline import GraphLayaTriagePipeline
from src.schemas.events import TransactionEvent, PaymentRail

# Initialize pipeline with persistent audit storage
pipeline = GraphLayaTriagePipeline(sqlite_db_path="audit.db")

# Ingest streaming transaction events
event = TransactionEvent(
    transaction_id="TX_1001",
    sender_id="ACC_99214_IN",
    receiver_id="ACC_88123_IN",
    amount=45000.0,
    payment_rail=PaymentRail.UPI,
)
pipeline.ingest_transaction(event)

# Real-time triage evaluation (<40ms SLA)
result = pipeline.triage_account("ACC_99214_IN", event_id="TX_1001")

print(f"Decision: {result.decision.value}")
print(f"Routing Action: {result.routing_action.value}")
print(f"Urgency Score: {result.urgency_score}/5")
print(f"Telemetry: {result.telemetry.total_e2e_ms:.2f}ms (SLA Breached: {result.telemetry.e2e_sla_breached})")
```

### 3. Single-Case Evaluation with Laya SDK Directly

```python
from laya import Router
from src.decision.questions import TRIAGE_QUESTIONS

# Preload checkpoints into memory to minimize initial forward-pass overhead (<40ms P95)
# Automatic device selection: CUDA -> MPS -> XPU -> CPU
router = Router(preload=True)

# Structured State from Graph Layer
state = {
    "account_id": "ACC_99214_IN",
    "pagerank_score": 0.942,
    "community_id": 14,
    "community_risk_density": 0.88,
    "cyclic_motifs_1h": 3,
    "fan_out_velocity_ratio": 8.4,
    "device_shared_count": 6
}

# Single forward-pass discriminative inference (<40ms)
result = router.predict(state, TRIAGE_QUESTIONS)

print("Decision:", result["answers"]["triage_category"]["choice"])
print("Calibrated Probabilities:", result["answers"]["triage_category"]["probabilities"])
print("Urgency Level:", result["answers"]["urgency_score"]["score"])
print("Freeze P(true):", result["answers"]["freeze_account"]["noul"])
print("Routed Model:", result["routing"]["model"])
```

### 4. Running the High-Throughput FastAPI REST Microservice

```bash
# Start FastAPI server on port 8000
python -m uvicorn src.api.server:app --host 0.0.0.0 --port 8000 --reload
```

Endpoints provided:
* `POST /events/transaction`: Ingest real-time transaction event.
* `POST /triage/{account_id}`: Real-time triage evaluation with SLA telemetry response headers (`X-Latency-E2E-Ms`, `X-SLA-Breached`).
* `GET /subgraph/{account_id}`: 2-hop ego-neighborhood JSON for graph visualization.
* `GET /audit/records`: Query historical audit logs and SAR queue.

### 5. Launching the Streamlit Human-in-the-Loop Workbench

```bash
streamlit run src/dashboard/app.py
```

Features included in the workbench:
* **Interactive 2-Hop PyVis Visualizer**: Dynamic node physics, community coloring, and laundering cycle edge highlights.
* **ModernBERT Decision Breakdown**: Calibrated class probabilities, urgency gauge, and rationale display.
* **SAR Disposition Management**: One-click investigation review, analyst sign-off, and status tracking.

---

## 🧪 Testing & Validation

Run the full verification suite (181 unit, integration, and property tests):

```bash
# Run all tests
python -m pytest tests/ -v

# Run with test coverage report
python -m pytest tests/ --cov=src --cov-report=term-missing
```

---

## ⚙️ Configuration & Environment Matrix

| Parameter / Variable | Default | Description |
| :--- | :--- | :--- |
| `SQLITE_DB_PATH` | `audit.db` | Path to persistent SQLite audit and SAR database |
| `GRAPH_TTL_SECONDS` | `86400` (24h) | Sliding-window TTL for transient edge eviction |
| `MAX_CYCLE_DEPTH` | `4` | Maximum depth bound ($k \in \{2, 3, 4\}$) for directed cycle DFS |
| `DECISION_MODEL` | `typed-decisions` | Laya model checkpoint (`typed-decisions` or `multilingual`) |
| `TELEMETRY_GRAPH_SLA_MS` | `15.0` | Target SLA limit for 2-hop topological extraction |
| `TELEMETRY_E2E_SLA_MS` | `40.0` | Target SLA limit for end-to-end triage evaluation |

---

## 🤝 Contributing & License

* **Contributing**: Review [CONTRIBUTING.md](CONTRIBUTING.md) for code style, type annotations, and PR guidelines.
* **License**: Distributed under the Apache-2.0 License. See [LICENSE](LICENSE) for details.
