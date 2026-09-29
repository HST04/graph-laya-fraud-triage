"""
src/generate_data.py
Synthetic Real-Time UPI Payment Graph Generator (Realistic Device & Topology Distribution)
"""

import os
import random
from datetime import datetime, timedelta
import pandas as pd

def generate_synthetic_upi_dataset(
    output_path: str = "data/synthetic_upi_transactions.csv",
    num_users: int = 1500,
    num_merchants: int = 50,
    num_transactions: int = 12000,
    num_fraud_rings: int = 8,
    seed: int = 42
):
    random.seed(seed)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    users = [f"acc_{i:04d}@okaxis" for i in range(num_users)]
    merchants = [f"merchant_{j:03d}@icici" for j in range(num_merchants)]
    
    # Clean devices: 1 primary device per user with 5% chance of shared household device
    user_devices = {}
    for i, u in enumerate(users):
        if i > 0 and random.random() < 0.05:
            # Share with previous household user
            user_devices[u] = user_devices[users[i-1]]
        else:
            user_devices[u] = f"dev_clean_{i:04d}"
            
    ip_subnets = [f"103.{random.randint(10, 200)}.{random.randint(1, 254)}." for _ in range(80)]
    
    events = []
    base_time = datetime(2026, 9, 29, 9, 0, 0)
    
    # Create Fraud Syndicates (Circular Rings)
    fraud_accounts = set()
    fraud_rings = []
    
    for ring_id in range(num_fraud_rings):
        ring_size = random.choice([3, 4])
        ring_members = random.sample(users, ring_size)
        fraud_accounts.update(ring_members)
        syndicate_dev = f"dev_emulator_box_{ring_id:02d}"
        syndicate_ip = f"185.220.101.{ring_id + 1}"
        fraud_rings.append({
            "ring_id": ring_id,
            "members": ring_members,
            "device": syndicate_dev,
            "ip": syndicate_ip
        })
        
    print(f"[*] Initialized {num_fraud_rings} fraud syndicates across {len(fraud_accounts)} accounts.")
    
    # 1. Normal Transactions
    for _ in range(int(num_transactions * 0.88)):
        curr_time = base_time + timedelta(seconds=random.randint(0, 14400))
        src = random.choice(users)
        
        # Avoid clean users executing if in fraud ring during this generation
        if src in fraud_accounts and random.random() < 0.8:
            continue
            
        if random.random() < 0.70:
            dst = random.choice(merchants)
            amt = round(random.uniform(50.0, 3500.0), 2)
            category = "P2M"
        else:
            dst = random.choice(users)
            while dst == src:
                dst = random.choice(users)
            amt = round(random.uniform(100.0, 10000.0), 2)
            category = "P2P"
            
        dev = user_devices.get(src, f"dev_usr_{src}")
        ip = random.choice(ip_subnets) + str(random.randint(1, 254))
        
        events.append({
            "event_id": f"tx_{len(events):06d}",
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
        
    # 2. Inject Coordinated Circular Laundering (A -> B -> C -> A)
    for ring in fraud_rings:
        members = ring["members"]
        syndicate_dev = ring["device"]
        syndicate_ip = ring["ip"]
        
        ring_start_time = base_time + timedelta(seconds=random.randint(500, 10000))
        curr_amount = round(random.uniform(75000.0, 200000.0), 2)
        
        # Repeat cycle twice to simulate multiple laundering passes
        for pass_idx in range(2):
            for step in range(len(members)):
                src = members[step]
                dst = members[(step + 1) % len(members)]
                tx_time = ring_start_time + timedelta(minutes=(pass_idx * 15) + (step * 3))
                curr_amount = round(curr_amount * random.uniform(0.97, 0.99), 2)
                
                events.append({
                    "event_id": f"tx_{len(events):06d}",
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
            
    events.sort(key=lambda x: x["timestamp"])
    df = pd.DataFrame(events)
    df.to_csv(output_path, index=False)
    print(f"[+] Successfully saved {len(df)} transactions to '{output_path}'.")
    print(f"[+] Injected fraud transactions: {df['is_fraud'].sum()} ({df['is_fraud'].mean()*100:.2f}%)")
    return df

if __name__ == "__main__":
    generate_synthetic_upi_dataset()
