# Graph-Augmented Real-Time Fraud Triage with Laya
> **A Two-Stage Relational Intelligence & Discriminative Decision System for Sub-40ms Financial Crime Triage**

[![ModernBERT](https://img.shields.io/badge/Encoder-ModernBERT-blue.svg)](https://huggingface.co/answerdotai/ModernBERT-base)
[![Laya Decision Model](https://img.shields.io/badge/Decision%20Engine-Laya%20(Apache%202.0)-orange.svg)](https://github.com/nandhakishorm/laya)
[![Graph Theory](https://img.shields.io/badge/Graph-NetworkX%20%7C%20cuGraph-green.svg)](https://networkx.org/)
[![Inference SLA](https://img.shields.io/badge/Inference-P95%20%3C%2040ms-brightgreen.svg)](#)

---

## 📌 Executive Summary

Modern financial crime is rarely an isolated act; it is coordinated, syndicated, and distributed across mule accounts, synthetic identities, and shared hardware fingerprints. While traditional fraud detection stacks rely on tabular gradient boosting (e.g., XGBoost, LightGBM) on isolated transaction rows, they are inherently blind to multi-hop relational topologies. Conversely, naive attempts to inject Generative Large Language Models (LLMs) into real-time payment rails suffer from unacceptable latency (800ms–3000ms), non-deterministic outputs, hallucinated reasoning, and catastrophic miscalibration.

**Graph-Augmented Real-Time Fraud Triage with Laya** bridges this critical industry gap. It combines:
1. **Dynamic Heterogeneous Graph Analysis**: Continuous graph construction with real-time extraction of topological features (Louvain community detection for fraud rings, PageRank & Betweenness centrality for hub/mule identification, and directed cycle motif detection for circular laundering).
2. **Discriminative Decision Intelligence via Laya**: A non-autoregressive decision model based on ModernBERT with typed decision heads (`choice`, `score`, `noul`). Laya evaluates graph-topological state summaries in a single forward pass without autoregressive token generation, guaranteeing sub-40ms P95 latency on commodity GPUs (T4), strict output boundedness, zero hallucination, and post-hoc probability calibration (Expected Calibration Error < 0.03).

---

## 📂 Project Specification Index

All comprehensive specifications, architectural blueprints, datasets, and viral content strategies have been structured into the following dedicated documents:

| Document | Description | Key Focus Areas |
| :--- | :--- | :--- |
| **[PRD.md](file:///e:/Graph%20Theory_Fintech/docs/PRD.md)** | Product Requirements Document | User personas, business objectives, success metrics, user stories, guardrails |
| **[REQUIREMENTS.md](file:///e:/Graph%20Theory_Fintech/docs/REQUIREMENTS.md)** | Functional & Non-Functional Specs | FRs (Graph, Ingestion, Decision, Triage), NFRs (Latency SLA, ECE, Auditability), Environment Matrix |
| **[TECHNICAL_BREAKDOWN.md](file:///e:/Graph%20Theory_Fintech/docs/TECHNICAL_BREAKDOWN.md)** | Engineering Deep-Dive | Architecture diagrams, JSON schemas, graph algorithms, Laya SDK integration, benchmark baselines |
| **[DATASETS.md](file:///e:/Graph%20Theory_Fintech/docs/DATASETS.md)** | Datasets & Preprocessing | Elliptic Bitcoin, PaySim, IEEE-CIS, Synthetic UPI Graph Generator, Hugging Face `typed-decisions` |
| **[WHY_THIS_PROJECT_MATTERS.md](file:///e:/Graph%20Theory_Fintech/docs/WHY_THIS_PROJECT_MATTERS.md)** | Industry Impact & Career Narrative | Real-time payment mandates (UPI/FedNow/Pix), Generative vs. Discriminative trade-offs, recruiter positioning |
| **[YOUTUBE_VIDEO_SCRIPT.md](file:///e:/Graph%20Theory_Fintech/docs/YOUTUBE_VIDEO_SCRIPT.md)** | 2-Minute High-Retention Script | Second-by-second storyboard, visual cues, OBS/screen setup, retention hooks, thumbnail & SEO |
| **[LINKEDIN_POST_GUIDE.md](file:///e:/Graph%20Theory_Fintech/docs/LINKEDIN_POST_GUIDE.md)** | Viral Recruiter Engagement Strategy | 3 high-converting post templates, hook formulas, technical metric callouts, recruiter DM playbook |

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
             │  • PageRank & Betweenness (Hubs / Mules)         │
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
git clone https://github.com/your-username/graph-laya-fraud-triage.git
cd graph-laya-fraud-triage

# Install dependencies
pip install networkx torch transformers laya
```

### 2. Run Single-Case Evaluation with Laya
```python
import laya

# Load fine-tuned Laya decision model
agent = laya.Agent("convaiinnovations/laya-typed-decisions", device="cuda")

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

# Typed Decision Definition
questions = {
    "fraud_triage": {
        "question": "What is the fraud risk triage category for this account?",
        "type": "choice",
        "criteria": {
            "Low": "Legitimate user behavior; normal graph topology.",
            "Medium": "Mild anomalies; standard verification required.",
            "High": "Connected to suspected mule cluster; manual triage required.",
            "Critical": "Active member of circular fraud ring; immediate intervention."
        }
    }
}

# Single forward pass inference (< 40ms)
result = agent.predict(state, questions)
print("Decision:", result["answers"]["fraud_triage"]["choice"])
print("Calibrated Probabilities:", result["answers"]["fraud_triage"]["probabilities"])
```
