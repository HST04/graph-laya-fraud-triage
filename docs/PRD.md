# Product Requirements Document (PRD)

## Project Title: Graph-Augmented Real-Time Fraud Triage with Laya
**Document Version:** 1.0.0  
**Target Domain:** Fintech, Real-Time Payment Rails (UPI, FedNow, Pix, Faster Payments), Neo-banking  
**Target Architecture:** Heterogeneous Graph Analytics + Non-Autoregressive Laya Decision Engine  
**Status:** Approved for Implementation  

---

## 1. Executive Summary & Problem Space

### 1.1 The Operational Crisis in Real-Time Payments
Modern instant payment infrastructures (UPI in India, Pix in Brazil, FedNow in the US, SEPA Instant in Europe) settle funds within 2 to 15 seconds. This irreversibility has catalyzed a surge in sophisticated financial crime:
- **Organized Mule Rings:** Distributed mule accounts layered across banks to siphon funds before freeze notices can be transmitted.
- **Circular Laundering & Smurfing:** Rapid sequences of sub-threshold transactions routed $A \to B \to C \to A$ to obscure money origin.
- **Device & Credential Hopping:** Fraud syndicates operating dozens of user accounts across shared hardware emulators, device fingerprints, and rotating proxy IPs.

### 1.2 The Relational Blindspot of Existing Systems
Traditional Machine Learning models in production fraud stacks (predominantly XGBoost, LightGBM, and CatBoost) evaluate transactions as **isolated tabular events**. They capture immediate signals (transaction amount, hour of day, user tenure), but remain structurally blind to multi-hop entity relationships and collective graph dynamics.

### 1.3 The Generative AI Anti-Pattern
While teams have attempted to leverage Generative Large Language Models (LLMs) to reason over fraud context, generative architectures fail catastrophically in production payment systems:
1. **Unacceptable Latency:** Autoregressive token-by-token generation incurs 800ms–3,500ms response times, far exceeding the strict 50ms gateway SLA.
2. **Hallucination Risk:** Generative LLMs can fabricate accounts, misquote transaction limits, or generate conflicting justifications.
3. **Severe Miscalibration:** Standard LLMs exhibit high Expected Calibration Error (ECE > 0.18), producing overconfident or erratic probabilities that render automated routing thresholds unusable.

### 1.4 The Solution
**Graph-Augmented Real-Time Fraud Triage with Laya** introduces a high-throughput, two-stage triage pipeline:
1. **Stage 1 (Graph Layer):** Ingests streaming transaction events into a dynamic heterogeneous graph, computing graph topological features (Louvain community detection, PageRank, betweenness centrality, and temporal cycle motifs) in real time.
2. **Stage 2 (Laya Decision Layer):** Translates graph topology into a compact natural-language state representation and feeds it into **Laya**—an open-source (Apache 2.0) non-autoregressive decision model built on ModernBERT-large and mmBERT-base encoders with typed decision heads (`choice`, `score`, `noul`). Using `laya.Router(preload=True)`, Laya resolves typed triage questions in a single forward pass (< 40ms on a T4 GPU, ~33ms) with strictly bounded outputs and mathematically calibrated probabilities ($ECE < 0.03$).

---

## 2. Target Personas

### 2.1 Fraud Operations Lead (Risk & Triage)
- **Pain Point:** Alert fatigue caused by high false-positive rates (often > 85%) from legacy rule engines and isolated tabular models. Every false positive costs \$15–\$45 in manual analyst investigation and damages customer trust through unnecessary transaction holds.
- **Need:** Highly calibrated triage categories (`Low`, `Medium`, `High`, `Critical`) and urgency scores (`1..5`) that route only genuinely coordinated, high-risk cases to human analysts.

### 2.2 Senior ML / Production Systems Engineer
- **Pain Point:** Meeting strict p95 latency budgets (< 50ms) while incorporating multi-hop relational data. Generative LLMs are too slow, brittle, and expensive ($0.01 per call) to run on 20,000 TPS payment streams.
- **Need:** A deterministically bounded, non-autoregressive model that operates locally via ONNX or PyTorch on standard GPUs/CPUs at sub-40ms latency with minimal compute cost ($0.0001 per call).

### 2.3 Chief Compliance & Anti-Money Laundering (AML) Officer
- **Pain Point:** Regulatory penalties (FinCEN, RBI, FATF) for failing to detect money laundering rings and suspicious activity reports (SARs), combined with legal liabilities if automated systems produce unexplainable, hallucinated black-box decisions.
- **Need:** Strict auditability, zero hallucination guarantees, reproducible decision heads, and interpretable graph metrics (e.g., circular paths and shared hardware clusters).

---

## 3. Product Goals & Business Objectives

```
┌────────────────────────────────────────────────────────────────────────┐
│                        PRIMARY PRODUCT OBJECTIVES                      │
├────────────────────────────────┬───────────────────────────────────────┤
│ Metric                         │ Target Milestone                      │
├────────────────────────────────┼───────────────────────────────────────┤
│ P95 End-to-End Latency         │ < 40 ms (Graph extraction + Laya)     │
│ False Positive Rate Reduction  │ > 35% reduction vs Tabular XGBoost    │
│ Expected Calibration Error(ECE)│ < 0.03 (Post-hoc calibrated)          │
│ System Output Determinism      │ 100% typed output (Zero hallucination)│
│ Operational Cost per 100k evals│ < $1.50 (Deployable on commodity T4)  │
│ Fraud Ring Detection Recall    │ > 92% on coordinated mule networks    │
└────────────────────────────────┴───────────────────────────────────────┘
```

---

## 4. User Stories & Acceptance Criteria

### Epic 1: Dynamic Graph Modeling & Feature Extraction
- **User Story 1.1:** As an ML Engineer, I want transaction events to dynamically update an in-memory heterogeneous graph (Accounts, Merchants, Devices, IPs) so that multi-hop structural relationships are available for real-time analysis.
  - *Acceptance Criteria:* Dynamic edge addition takes $< 2.5\text{ms}$; in-memory graph maintains a sliding 24-hour temporal window.
- **User Story 1.2:** As a Fraud Analyst, I want the system to detect cyclical payment motifs ($A \to B \to C \to A$) and mule hub centrality in real time so that money laundering loops are immediately flagged.
  - *Acceptance Criteria:* Directed cycle mining and PageRank updates execute within $< 15\text{ms}$ for subgraphs up to 3-hops from the target entity.

### Epic 2: Structured Topological State Synthesis
- **User Story 2.1:** As a Systems Engineer, I want graph metrics and entity risk profiles to be serialized into a concise, semantic state document so that Laya can evaluate the account context without tabular feature bloat.
  - *Acceptance Criteria:* State serialization produces a structured JSON string under 250 tokens in $< 1\text{ms}$.

### Epic 3: Laya Non-Autoregressive Decision Evaluation
- **User Story 3.1:** As a Risk Engine, I want Laya (`Router(preload=True)`) to evaluate typed questions (`choice`, `score`, `noul`) using the official `instructions`-keyed schema in a single forward pass so that the transaction can be triaged in sub-40ms without generative token lag.
  - *Acceptance Criteria:* P95 inference latency on an NVIDIA T4 GPU is $< 35\text{ms}$; output probabilities sum strictly to 1.0; no free-form text tokens are generated.
- **User Story 3.2:** As a Fraud Operations Lead, I want Laya's predicted confidence probabilities to be calibrated to an ECE $< 0.03$ so that routing thresholds (e.g., auto-freeze if $P(\text{Critical}) > 0.85$) are reliable and statistically valid.
  - *Acceptance Criteria:* Brier score $\le 0.12$ and ECE $\le 0.03$ across held-out test splits.

### Epic 4: Real-Time Operational Triage & Explainability
- **User Story 4.1:** As a Tier-1 Fraud Analyst, I want to view a visual graph dashboard showing the flagged account's community ring, centrality score, and Laya's decision probabilities so that I can make a triage determination in under 30 seconds.
  - *Acceptance Criteria:* Dashboard renders interactive subgraphs with color-coded Louvain communities and provides an instant breakdown of the Laya criteria score.

---

## 5. Scope & Non-Goals

### In Scope
1. **Heterogeneous Graph Construction:** Modeling User, Account, Device, Merchant, and IP entities with directed Transaction and Login edges.
2. **Graph Metric Pipeline:** In-memory Louvain community clustering, PageRank, betweenness centrality, and directed cycle detection.
3. **Laya Decision Model Integration:** Deploying Laya Router/Agent (ModernBERT-large / mmBERT-base backbones + typed classification/score heads) on fraud scenarios with preloaded in-memory execution.
4. **Calibrated Triage Routing:** Automated rule router mapping Laya decisions to actionable steps: Auto-Approve, Friction Step-Up, Manual Analyst Queue, or Account Freeze.
5. **Benchmarking & Visualization:** Head-to-head empirical comparison against XGBoost and baseline GNNs; interactive graph visualization dashboard.

### Out of Scope (Non-Goals)
- **Autonomous Irreversible Fund Confiscation:** The system acts as a **triage and routing engine**. It does not permanently freeze or seize funds without human-in-the-loop review or formal banking authorization.
- **Unbounded Conversational Chatbot:** The system explicitly avoids conversational generative LLMs (e.g., ChatGPT-style dialog). It provides typed, deterministic decisions only.
- **Core Ledger Replacement:** The system reads from payment queues (Kafka/RabbitMQ) and writes triage signals to risk decision buses. It does not replace the primary transactional database or core banking ledger.

---

## 6. Risk Analysis & Mitigations

| Risk | Impact | Likelihood | Mitigation Strategy |
| :--- | :--- | :--- | :--- |
| **Graph Explosion / Memory Bloat** | High | Medium | Implement sliding temporal windows (e.g., 24-hour active transaction cache) with prune-on-eviction. High-degree hubs (e.g., Amazon, Walmart) are tagged as supernodes and pruned from cyclic motif searches. |
| **Adversarial Evasion (Smurfing)** | High | High | Use multi-resolution graph metrics: local clustering coefficient + global PageRank + directed cycle detection to detect multi-hop routing even when individual transaction amounts are tiny. |
| **Model Calibration Drift** | Medium | Medium | Implement weekly automated ECE tracking against ground-truth chargeback data; re-fit temperature scaling parameters when ECE exceeds $0.05$. |
| **Cold-Start Entities (New Accounts)** | Medium | High | For accounts with 0 graph edges, state synthesizer gracefully flags "Cold-Start Account" and relies on device/IP-sharing topology and baseline tabular KYC metadata. |
