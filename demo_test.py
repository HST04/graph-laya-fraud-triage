"""
demo_test.py
Interactive exploration script for testing Graph-Augmented Real-Time Fraud Triage with Laya.
"""

from datetime import datetime, timezone
from src.pipeline import GraphLayaTriagePipeline
from src.schemas.events import TransactionEvent, PaymentRail

def print_banner(title: str):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)

def main():
    print_banner("1. INITIALIZING PIPELINE (WITH PERSISTENT SQLITE AUDIT STORE)")
    # Initialize pipeline with persistent database storage
    pipeline = GraphLayaTriagePipeline(
        in_memory_db=False,
        db_path="audit.db",
        preload_models=False,
    )
    print("Pipeline ready! Graph engine, state synthesizer, Laya engine, & policy router initialized.")

    # ---------------------------------------------------------
    # Scenario A: Benign everyday transaction
    # ---------------------------------------------------------
    print_banner("SCENARIO A: Low-Risk Normal P2P Transfer")
    tx_benign = TransactionEvent(
        event_id="TX_BENIGN_001",
        source_account="ACC_ALICE",
        target_account="ACC_BOB",
        amount=250.0,
        currency="INR",
        payment_rail=PaymentRail.UPI,
        timestamp=datetime.now(timezone.utc),
    )
    print(f"Ingesting: {tx_benign.source_account} -> {tx_benign.target_account} ({tx_benign.amount} {tx_benign.currency})")
    pipeline.ingest_transaction(tx_benign)

    res_a = pipeline.triage_account("ACC_ALICE", event_id="TX_BENIGN_001")
    print("\n[Triage Result - Alice]:")
    print(f"  • Decision Category : {res_a.decision.value}")
    print(f"  • Action Enforced   : {res_a.routing_action.value}")
    print(f"  • Urgency Score     : {res_a.urgency_score:.1f}/5.0")
    print(f"  • Freeze Account?   : {res_a.freeze_account}")
    print(f"  • Matched Rule      : {res_a.matched_rule}")
    print(f"  • Policy Reason     : {res_a.policy_reason}")
    print(f"  • Probabilities     : {res_a.probabilities}")
    print(f"  • Latency Breakdown : Total={res_a.telemetry.total_e2e_ms:.2f}ms | Graph={res_a.telemetry.graph_extraction_ms:.2f}ms | Laya={res_a.telemetry.laya_decision_ms:.2f}ms | Audit={res_a.telemetry.audit_storage_ms:.2f}ms")
    print(f"  • SLA Breached?     : {res_a.telemetry.e2e_sla_breached}")

    # ---------------------------------------------------------
    # Scenario B: High-Risk Circular Laundering Ring (A -> B -> C -> A)
    # ---------------------------------------------------------
    print_banner("SCENARIO B: Cyclic Smurfing / Laundering Ring (Mule Network)")
    print("Building rapid multi-hop ring: MULE_A -> MULE_B -> MULE_C -> MULE_A")
    ring_txs = [
        TransactionEvent(event_id="TX_RING_01", source_account="MULE_A", target_account="MULE_B", amount=49999.0, payment_rail=PaymentRail.IMPS),
        TransactionEvent(event_id="TX_RING_02", source_account="MULE_B", target_account="MULE_C", amount=49500.0, payment_rail=PaymentRail.IMPS),
        TransactionEvent(event_id="TX_RING_03", source_account="MULE_C", target_account="MULE_A", amount=49000.0, payment_rail=PaymentRail.IMPS),
    ]
    for tx in ring_txs:
        pipeline.ingest_transaction(tx)

    res_b = pipeline.triage_account("MULE_A", event_id="TX_RING_03")
    print("\n[Triage Result - MULE_A]:")
    print(f"  • Decision Category : {res_b.decision.value}")
    print(f"  • Action Enforced   : {res_b.routing_action.value}")
    print(f"  • Urgency Score     : {res_b.urgency_score:.1f}/5.0")
    print(f"  • Freeze Account?   : {res_b.freeze_account}")
    print(f"  • Matched Rule      : {res_b.matched_rule}")
    print(f"  • Policy Reason     : {res_b.policy_reason}")
    print(f"  • Probabilities     : {res_b.probabilities}")
    print(f"  • Latency Breakdown : Total={res_b.telemetry.total_e2e_ms:.2f}ms | Graph={res_b.telemetry.graph_extraction_ms:.2f}ms | Laya={res_b.telemetry.laya_decision_ms:.2f}ms | Audit={res_b.telemetry.audit_storage_ms:.2f}ms")
    print(f"  • SLA Breached?     : {res_b.telemetry.e2e_sla_breached}")

    # ---------------------------------------------------------
    # Scenario C: Inspecting Audit Trail & SAR filing
    # ---------------------------------------------------------
    print_banner("SCENARIO C: SQLite Regulatory Audit Trail & Storage Summary")
    records = pipeline.audit_db.query_records(limit=5)
    print(f"Audit records logged in database: {len(records)}")
    for r in records:
        print(f"  [Record #{r.record_id[:8]}] Account: {r.account_id} | Action: {r.routing_action.value} | Category: {r.decision.value} | Latency: {r.latency_ms:.2f}ms")

    summary = pipeline.audit_db.get_storage_summary()
    print("\nAudit Storage Summary:")
    print(f"  • Total Audit Records : {summary['total_audit_records']}")
    print(f"  • Average Latency     : {summary['avg_latency_ms']:.2f} ms")
    print(f"  • Total SAR Filings   : {summary['total_sar_filings']}")
    print(f"  • Decisions Breakdown : {summary['decisions_breakdown']}")
    print(f"  • Actions Breakdown   : {summary['routing_breakdown']}")

    print_banner("TEST COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
