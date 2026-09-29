# Contributing to Graph-Augmented Real-Time Fraud Triage with Laya

Thank you for your interest in contributing! This project bridges relational graph analytics (NetworkX, cuGraph) with discriminative System 1 decision models (Laya, ModernBERT) for sub-40ms fraud triage in real-time payments.

---

## 🛠️ Development Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<owner>/graph-laya-fraud-triage.git
   cd graph-laya-fraud-triage
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On Linux/macOS:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🧪 Running Tests & Benchmarks

- **Run Synthetic Data Generation:**
  ```bash
  python src/generate_data.py
  ```

- **Run End-to-End Triage Simulation:**
  ```bash
  python src/demo_triage.py
  ```

- **Run Code Quality Checks:**
  ```bash
  ruff check src/
  ```

---

## 📐 Architecture & Contribution Guidelines

1. **Preserve Sub-40ms P95 SLA:** All new graph topological algorithms or state transformations must benchmark at $< 15\text{ms}$ on typical 2-hop neighborhoods. Avoid unbounded exhaustive cycle search; use bounded DFS ($k \le 4$).
2. **Strictly Non-Autoregressive:** Do not introduce autoregressive token-generation dependencies for real-time routing. All decisions must evaluate through typed heads (`choice`, `score`, `noul`).
3. **Probability Calibration:** If submitting model fine-tuning weights or heads, verify that Expected Calibration Error satisfies $ECE \le 0.03$ on held-out splits.
4. **Data Privacy:** Never commit proprietary or unmasked financial PII. All account handles, device fingerprints, and IPs in test vectors must be synthetic or salted hashes.

---

## 📄 Pull Request Process

1. Fork the repo and create a feature branch (`git checkout -b feature/fast-louvain-kernel`).
2. Commit your changes with conventional commit messages (`feat: add fast modularity pruning`).
3. Push to your branch and open a Pull Request with latency and metric benchmarks.
4. Ensure all CI checks and linting pass.
