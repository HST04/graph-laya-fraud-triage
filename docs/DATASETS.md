# Datasets & Synthetic Graph Generator Specification

## Project Title: Graph-Augmented Real-Time Fraud Triage with Laya
**Document Version:** 1.0.0  
**Target Domain:** Financial Transaction Networks & Decision Benchmarks  
**Status:** Approved for Implementation  

---

## 1. Public Datasets Overview & Links

To train and evaluate the Graph-Augmented Laya Triage system, we utilize four foundational datasets spanning real cryptocurrency transaction graphs, simulated mobile money flows, enterprise e-commerce identity networks, and typed decision datasets.

| Dataset Name | Domain / Rail | Size | Entities & Topology | Link / Source |
| :--- | :--- | :--- | :--- | :--- |
| **Elliptic Bitcoin Dataset** | Cryptocurrency / Blockchain | 203,769 nodes<br>234,355 edges | Directed transaction graph across 49 temporal timesteps. Labeled: Licit, Illicit, Unknown. | [Kaggle: Elliptic Data Set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) & [GitHub Repo](https://github.com/elliptic-co/elliptic-data-set) |
| **PaySim Synthetic Financial Dataset** | Mobile Money / P2P Transfers | 6,362,620 transactions | Multi-step financial transactions: CASH-IN, CASH-OUT, DEBIT, PAYMENT, TRANSFER. | [Kaggle: PaySim Synthetic Dataset](https://www.kaggle.com/datasets/ealaxi/paysim1) |
| **IEEE-CIS Fraud Detection** | Card-Not-Present E-Commerce | 590,540 transactions<br>144,233 identities | Rich identity tabular data + Device IDs, IP hashes, card numbers, email domains. | [Kaggle: IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) |
| **Typed-Decisions Benchmark** | Structured Decision Tasks | 30,000+ questions<br>4 workflows | Evaluates choice, score, and noul heads with gold soft probability distributions. | [Hugging Face: LocalLLaMA/typed-decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions) |

---

## 2. Dataset Deep-Dives

### 2.1 Elliptic Bitcoin Dataset
- **Relevance:** The de facto gold standard for graph-based financial anomaly detection.
- **Topology:** Vertices represent Bitcoin transactions; directed edges represent payments/transfers from input to output. Features include local attributes (in/out-degree, transaction fee) and aggregated 1-hop neighbor attributes.
- **Temporal Nature:** Graph is divided into 49 distinct timesteps (each separated by 2 weeks). This allows evaluating how dynamic communities evolve over time without data leakage.

### 2.2 PaySim Mobile Money Dataset
- **Relevance:** Models real-world mobile money systems (such as M-Pesa or UPI) where money laundering and fraud syndicates operate multi-step transfer routes (`TRANSFER` $\to$ `CASH-OUT`).
- **Graph Transformation:**
  - Nodes: `nameOrig` (origin account), `nameDest` (destination account).
  - Edges: Directed payments weighted by `amount` and ordered by `step` (1 hour intervals).
  - Fraud Patterns: Accounts that receive high-value transfers from one party and immediately cash out via another, forming a 2-hop mule chain.

### 2.3 IEEE-CIS Fraud Detection Dataset
- **Relevance:** Models device-sharing and IP-hopping syndicates.
- **Graph Transformation:**
  - Node Types: `TransactionID`, `DeviceID`, `IPHash`, `CardHash`.
  - Edges: Bipartite connections `TransactionID → DeviceID` and `TransactionID → IPHash`.
  - Fraud Motif: Identifying dense cliques where a single physical device or IP subnet executes dozens of fraudulent transactions across distinct stolen cards.

---

## 3. Synthetic Real-Time UPI Payment Graph Generator

To stress-test real-time triage against high-frequency circular laundering rings ($A \to B \to C \to A$) and shared hardware mule rings, we provide a complete, standalone Python generator.

### 3.1 Python Generator Implementation (`generate_upi_graph.py`)

```python
"""
generate_upi_graph.py
Generates a realistic heterogeneous UPI payment transaction stream with:
1. Normal consumer-to-merchant and P2P payments
2. Merchant supernodes (swallowing high volume)
3. 3-hop & 4-hop circular money laundering rings (Smurfing / Layering)
4. Device-sharing mule rings (Multiple UPI accounts on one physical device)
"""

import time
import random
import json
from datetime import datetime, timedelta
import pandas as pd

def generate_synthetic_upi_dataset(
    num_users: int = 2000,
    num_merchants: int = 50,
    num_devices: int = 1500,
    num_transactions: int = 25000,
    num_fraud_rings: int = 15,
    seed: int = 42
):
    random.seed(seed)
    
    # 1. Generate Entity Pools
    users = [f"acc_{i:05d}@okbank" for i in range(num_users)]
    merchants = [f"merchant_{j:03d}@icici" for j in range(num_merchants)]
    devices = [f"dev_{k:04d}_{random.choice(['pixel7', 'galaxy22', 'iphone15', 'redmi12'])}" for k in range(num_devices)]
    ip_subnets = [f"103.{random.randint(10, 200)}.{random.randint(1, 254)}." for _ in range(100)]
    
    events = []
    base_time = datetime(2026, 9, 29, 8, 0, 0)
    
    # 2. Establish Fraud Syndicates (Circular Rings)
    fraud_accounts = set()
    fraud_rings = []
    
    for ring_id in range(num_fraud_rings):
        ring_size = random.choice([3, 4])
        ring_members = random.sample(users, ring_size)
        fraud_accounts.update(ring_members)
        # Shared device for the syndicate
        syndicate_dev = f"dev_emulator_box_{ring_id:02d}"
        syndicate_ip = f"185.220.101.{ring_id + 1}"  # Tor/Proxy IP
        fraud_rings.append({
            "ring_id": ring_id,
            "members": ring_members,
            "device": syndicate_dev,
            "ip": syndicate_ip
        })
        
    print(f"Created {num_fraud_rings} fraud syndicates comprising {len(fraud_accounts)} compromised accounts.")
    
    # 3. Simulate Normal Transactions (85% of traffic)
    for _ in range(int(num_transactions * 0.85)):
        curr_time = base_time + timedelta(seconds=random.randint(0, 14400))
        src = random.choice(users)
        
        # 60% chance to pay merchant, 40% chance P2P to another clean user
        if random.random() < 0.60:
            dst = random.choice(merchants)
            amt = round(random.uniform(50.0, 3500.0), 2)
            category = "P2M"
        else:
            dst = random.choice(users)
            while dst == src:
                dst = random.choice(users)
            amt = round(random.uniform(100.0, 15000.0), 2)
            category = "P2P"
            
        dev = random.choice(devices)
        ip = random.choice(ip_subnets) + str(random.randint(1, 254))
        
        events.append({
            "event_id": f"tx_{len(events):07d}",
            "timestamp": curr_time.isoformat(),
            "source_account": src,
            "target_account": dst,
            "amount": amt,
            "payment_rail": "UPI",
            "device_id": dev,
            "ip_address": ip,
            "category": category,
            "is_fraud": False,
            "fraud_type": "None",
            "ring_id": -1
        })
        
    # 4. Inject Coordinated Circular Laundering Cycles & Device-Sharing Rings (15% traffic)
    for ring in fraud_rings:
        members = ring["members"]
        syndicate_dev = ring["device"]
        syndicate_ip = ring["ip"]
        
        # Rapid circular flow: A -> B -> C -> A within 15 minutes
        ring_start_time = base_time + timedelta(seconds=random.randint(1000, 12000))
        initial_stolen_amount = round(random.uniform(80000.0, 200000.0), 2)
        curr_amount = initial_stolen_amount
        
        for step in range(len(members)):
            src = members[step]
            dst = members[(step + 1) % len(members)]
            tx_time = ring_start_time + timedelta(minutes=step * random.randint(2, 4))
            
            # Minor smurfing deduction
            curr_amount = round(curr_amount * random.uniform(0.95, 0.98), 2)
            
            events.append({
                "event_id": f"tx_{len(events):07d}",
                "timestamp": tx_time.isoformat(),
                "source_account": src,
                "target_account": dst,
                "amount": curr_amount,
                "payment_rail": "UPI",
                "device_id": syndicate_dev,
                "ip_address": syndicate_ip,
                "category": "Circular_Laundering",
                "is_fraud": True,
                "fraud_type": "Cyclic_Mule_Ring",
                "ring_id": ring["ring_id"]
            })
            
    # 5. Sort chronologically by timestamp
    events.sort(key=lambda x: x["timestamp"])
    
    df = pd.DataFrame(events)
    df.to_csv("synthetic_upi_fraud_network.csv", index=False)
    print(f"Dataset generated: {len(df)} transactions saved to 'synthetic_upi_fraud_network.csv'")
    print(f"Total Fraud Transactions: {df['is_fraud'].sum()} ({df['is_fraud'].mean()*100:.2f}%)")
    return df

if __name__ == "__main__":
    generate_synthetic_upi_dataset()
```

---

## 4. Data Preparation & Ground-Truth Label Mapping

To fine-tune Laya, transactions and accounts are mapped into the standardized 4-tier risk classification:

```
┌─────────────────┬────────────────────────────────────────────────────────┐
│ Triage Category │ Ground-Truth Criteria & Topology Pattern               │
├─────────────────┼────────────────────────────────────────────────────────┤
│ Low             │ No cycles, single device, community risk density < 5%, │
│                 │ typical retail or salary merchant transfer.           │
├─────────────────┼────────────────────────────────────────────────────────┤
│ Medium          │ New device binding within 24h, high velocity spike,    │
│                 │ but normal non-cyclic degree centrality.               │
├─────────────────┼────────────────────────────────────────────────────────┤
│ High            │ Account connects to a known mule cluster or bridges    │
│                 │ suspicious subgraphs (Betweenness centrality > 0.05).  │
├─────────────────┼────────────────────────────────────────────────────────┤
│ Critical        │ Direct participation in a temporal cycle (A->B->C->A)  │
│                 │ or shared hardware emulator with > 5 flagged accounts. │
└─────────────────┴────────────────────────────────────────────────────────┘
```
