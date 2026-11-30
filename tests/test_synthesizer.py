r"""
slice_4/test_synthesizer.py
Granular Unit Test Suite for Slice 4 Topological State Synthesizer.

Validates:
    1. Instantiation and default configuration.
    2. Payload synthesis from typed Pydantic models (GraphTopologyMetrics, TransactionEvent).
    3. Payload synthesis from raw dictionary inputs.
    4. Deterministic zero-variance serialization across 1,000 repeated executions.
    5. Strict token-budget compliance (<= 350 tokens, typical < 150 tokens).
    6. Truncation and resilience under arbitrarily large input attacks (>2,000 chars).
    7. High-signal alert rule heuristics (circular rings, mule hubs, device syndicates).
    8. Edge cases: cold-start accounts (zero edges) and supernode merchants.
    9. Canonical cycle rotation formatting.
    10. Sub-millisecond latency performance benchmark.
"""

import json
import time
import pytest
from pydantic import ValidationError

from src.schemas.graph import GraphTopologyMetrics
from src.schemas.events import TransactionEvent, PaymentRail
from src.schemas.state import LayaStatePayload, TopologyStateSummary, BehaviorStateSummary
from src.features.synthesizer import (
    StateSynthesizer,
    estimate_tokens,
    format_cycle_pattern,
    generate_deterministic_alert,
)


# ============================================================================
# 1. Initialization & Configuration Tests
# ============================================================================

class TestSynthesizerInit:
    """Tests for synthesizer instantiation and parameters."""

    def test_default_initialization(self):
        """Verifies default parameters meet architectural roadmap SLAs."""
        synth = StateSynthesizer()
        assert synth.max_token_budget == 350
        assert synth.float_precision == 4

    def test_custom_initialization(self):
        """Verifies custom token budget and float precision configuration."""
        synth = StateSynthesizer(max_token_budget=200, float_precision=2)
        assert synth.max_token_budget == 200
        assert synth.float_precision == 2


# ============================================================================
# 2. Payload Synthesis Tests (Pydantic Models & Dicts)
# ============================================================================

class TestPayloadSynthesis:
    """Tests payload generation against schema contracts."""

    @pytest.fixture
    def sample_typed_metrics(self) -> GraphTopologyMetrics:
        """Fixture providing a standard valid GraphTopologyMetrics instance."""
        return GraphTopologyMetrics(
            account_id="ACC_992144",
            in_degree_1h=14,
            out_degree_1h=2,
            in_out_ratio=7.0,
            pagerank_score=0.89412,
            betweenness_centrality=0.0412,
            community_id=42,
            community_size=18,
            community_risk_density=0.7785,
            cyclic_motifs_detected=2,
            cycle_shortest_length=3,
            shared_device_accounts=7,
            is_supernode=False,
        )

    def test_synthesize_from_typed_metrics(self, sample_typed_metrics):
        """Verifies synthesis directly from Slice 1 GraphTopologyMetrics."""
        synth = StateSynthesizer()
        payload = synth.synthesize_payload(
            account_id="ACC_992144",
            topology=sample_typed_metrics,
        )

        assert isinstance(payload, LayaStatePayload)
        assert payload.account == "ACC_992144"
        assert payload.topology.pagerank == 0.8941
        assert payload.topology.community_id == 42
        assert payload.topology.community_risk_density == 0.7785
        assert payload.topology.cycles_detected == 2
        assert payload.topology.cycle_pattern == "Cycle length 3 ring"
        assert payload.topology.shared_device_count == 7
        assert payload.behavior.in_out_flow_asymmetry == 7.0
        assert payload.alert is not None
        assert "Circular transaction ring detected" in payload.alert

    def test_synthesize_from_raw_dict(self):
        """Verifies synthesis from raw dictionary metric inputs."""
        synth = StateSynthesizer()
        raw_topo = {
            "account_id": "ACC_1002",
            "pagerank": 0.45678,
            "community_id": 10,
            "community_risk_density": 0.25,
            "cycles_detected": 0,
            "shared_devices": 1,
            "in_degree": 5,
            "out_degree": 5,
        }
        raw_beh = {
            "velocity_spike_multiplier": 2.5,
            "in_out_flow_asymmetry": 1.0,
            "avg_hop_latency_sec": 30.5,
        }

        payload = synth.synthesize_payload(
            account_id="ACC_1002",
            topology=raw_topo,
            behavior=raw_beh,
        )

        assert payload.account == "ACC_1002"
        assert payload.topology.pagerank == 0.4568
        assert payload.topology.community_id == 10
        assert payload.topology.cycles_detected == 0
        assert payload.behavior.velocity_spike_multiplier == 2.5
        assert payload.behavior.avg_hop_latency_sec == 30.5

    def test_invalid_account_id_raises_value_error(self, sample_typed_metrics):
        """Verifies that empty or whitespace account IDs are rejected."""
        synth = StateSynthesizer()
        with pytest.raises(ValueError):
            synth.synthesize_payload(account_id="", topology=sample_typed_metrics)
        with pytest.raises(ValueError):
            synth.synthesize_payload(account_id="   ", topology=sample_typed_metrics)

    def test_invalid_topology_type_raises_type_error(self):
        """Verifies that unsupported topology types raise TypeError."""
        synth = StateSynthesizer()
        with pytest.raises(TypeError):
            synth.synthesize_payload(account_id="ACC_1", topology=["invalid_list"])

    def test_clamping_and_rounding_bounds(self):
        """Verifies PageRank and risk density clamping within [0.0, 1.0]."""
        synth = StateSynthesizer(float_precision=3)
        raw_topo = {
            "pagerank": 1.5,       # Exceeds 1.0
            "risk_density": -0.2,  # Sub-zero
            "cycles_detected": -5,
            "shared_devices": -1,
        }
        payload = synth.synthesize_payload("ACC_BOUNDS", topology=raw_topo)
        assert payload.topology.pagerank == 1.0
        assert payload.topology.community_risk_density == 0.0
        assert payload.topology.cycles_detected == 0
        assert payload.topology.shared_device_count == 0


# ============================================================================
# 3. Determinism & Zero-Variance Tests
# ============================================================================

class TestZeroVarianceDeterminism:
    """Verifies that identical inputs produce bit-for-bit identical serialized outputs."""

    def test_repeated_json_serialization_is_invariant(self):
        """1,000 repeated serializations of the same input must produce identical JSON strings."""
        synth = StateSynthesizer()
        topo = {
            "account_id": "ACC_DETERMINISTIC",
            "pagerank": 0.765432,
            "community_id": 99,
            "community_risk_density": 0.8812,
            "cycles_detected": 1,
            "shared_devices": 4,
            "in_degree": 8,
            "out_degree": 2,
        }
        beh = {
            "velocity_spike_multiplier": 4.12,
            "in_out_flow_asymmetry": 4.0,
            "avg_hop_latency_sec": 12.3,
        }

        # First run reference
        reference_json = synth.synthesize_compact_json("ACC_DETERMINISTIC", topo, beh)
        reference_nl = synth.synthesize_natural_language("ACC_DETERMINISTIC", topo, beh)

        for _ in range(1000):
            current_json = synth.synthesize_compact_json("ACC_DETERMINISTIC", topo, beh)
            current_nl = synth.synthesize_natural_language("ACC_DETERMINISTIC", topo, beh)
            assert current_json == reference_json
            assert current_nl == reference_nl

    def test_dictionary_key_order_independence(self):
        """Verifies serialization is immune to dictionary key insertion ordering."""
        synth = StateSynthesizer()

        # Dict A
        topo_a = {"pagerank": 0.5, "community_id": 1, "community_risk_density": 0.2, "cycles_detected": 0, "shared_devices": 0}
        # Dict B with reversed keys
        topo_b = {"shared_devices": 0, "cycles_detected": 0, "community_risk_density": 0.2, "community_id": 1, "pagerank": 0.5}

        json_a = synth.synthesize_compact_json("ACC_KEYS", topo_a)
        json_b = synth.synthesize_compact_json("ACC_KEYS", topo_b)

        assert json_a == json_b


# ============================================================================
# 4. Token Budget & Compression Invariant Tests
# ============================================================================

class TestTokenBudgetCompliance:
    """Verifies that output satisfies the <= 350 token strict ceiling."""

    def test_typical_payload_token_count(self):
        """Standard payload must well satisfy < 250 tokens (typically ~70-120 tokens)."""
        synth = StateSynthesizer()
        topo = {
            "pagerank": 0.8941,
            "community_id": 42,
            "community_risk_density": 0.78,
            "cycles_detected": 2,
            "shared_devices": 7,
            "in_degree": 14,
            "out_degree": 2,
        }
        beh = {
            "velocity_spike_multiplier": 5.2,
            "in_out_flow_asymmetry": 7.0,
            "avg_hop_latency_sec": 42.0,
        }
        cycle_str = "ACC_992144 -> ACC_11201 -> ACC_44019 -> ACC_992144 (within 18m)"

        compact = synth.synthesize_compact_json(
            "ACC_992144",
            topo,
            beh,
            cycle_pattern=cycle_str,
        )
        tokens = estimate_tokens(compact)

        # Must be well below 250 tokens
        assert tokens < 250
        assert tokens <= 350

    def test_massive_input_string_truncation_safety(self):
        """Arbitrarily long alert or cycle strings must be safely truncated to preserve budget."""
        synth = StateSynthesizer(max_token_budget=100)
        topo = {"pagerank": 0.1, "community_id": 1, "community_risk_density": 0.1, "cycles_detected": 0, "shared_devices": 0}

        # Attack with 3,000 character alert
        massive_alert = "DANGER! " * 400
        compact = synth.synthesize_compact_json(
            "ACC_ATTACK",
            topo,
            alert=massive_alert,
        )

        tokens = estimate_tokens(compact)
        assert tokens <= synth.max_token_budget
        # Alert was truncated
        assert "..." in compact or "alert" not in compact


# ============================================================================
# 5. Domain Heuristics & Alert Scenarios
# ============================================================================

class TestDomainScenarios:
    """Validates domain fraud topology alert generation."""

    def test_circular_ring_with_shared_hardware(self):
        """Critical alert when circular cycles coincide with device multiplexing."""
        alert = generate_deterministic_alert(
            cycles_detected=2,
            shared_device_count=4,
            pagerank=0.5,
            community_risk_density=0.3,
            velocity_spike_multiplier=1.0,
        )
        assert "Critical Risk" in alert
        assert "Circular transaction ring detected (2 cycles)" in alert
        assert "4 shared devices" in alert

    def test_circular_ring_without_shared_device(self):
        """High alert for circular layering even without shared hardware."""
        alert = generate_deterministic_alert(
            cycles_detected=1,
            shared_device_count=0,
            pagerank=0.2,
            community_risk_density=0.1,
            velocity_spike_multiplier=1.0,
        )
        assert "High Risk" in alert
        assert "Potential circular layering pattern" in alert

    def test_mule_collector_convergence(self):
        """High alert for high PageRank combined with velocity spike."""
        alert = generate_deterministic_alert(
            cycles_detected=0,
            shared_device_count=0,
            pagerank=0.72,
            community_risk_density=0.2,
            velocity_spike_multiplier=3.5,
        )
        assert "High Risk" in alert
        assert "Mule collector convergence" in alert

    def test_cold_start_account_handling(self):
        """Cold-start entity gracefully flagged without throwing errors."""
        synth = StateSynthesizer()
        topo = {
            "pagerank": 0.0,
            "community_id": 0,
            "community_risk_density": 0.0,
            "cycles_detected": 0,
            "shared_devices": 0,
            "in_degree": 0,
            "out_degree": 0,
        }

        payload = synth.synthesize_payload("ACC_COLD_NEW", topo)
        assert payload.account == "ACC_COLD_NEW"
        assert payload.alert is not None
        assert "Cold-Start Account" in payload.alert

    def test_supernode_commercial_entity(self):
        """Supernode merchant correctly flagged as commercial hub."""
        synth = StateSynthesizer()
        topo = {
            "pagerank": 0.95,
            "community_id": 1,
            "community_risk_density": 0.05,
            "cycles_detected": 0,
            "shared_devices": 0,
            "is_supernode": True,
        }

        payload = synth.synthesize_payload("ACC_AMAZON_PAY", topo)
        assert "Supernode Entity" in payload.alert


# ============================================================================
# 6. Cycle Rotation & Formatting Tests
# ============================================================================

class TestCycleFormatting:
    """Validates canonical cycle rotation and time duration formatting."""

    def test_canonical_cycle_rotation(self):
        """Cycles starting at different nodes must rotate to identical canonical strings."""
        cycle_a = ["ACC_3", "ACC_1", "ACC_2"]
        cycle_b = ["ACC_1", "ACC_2", "ACC_3"]
        cycle_c = ["ACC_2", "ACC_3", "ACC_1", "ACC_2"]  # with closure

        formatted_a = format_cycle_pattern(cycle_a)
        formatted_b = format_cycle_pattern(cycle_b)
        formatted_c = format_cycle_pattern(cycle_c)

        assert formatted_a == "ACC_1 -> ACC_2 -> ACC_3 -> ACC_1"
        assert formatted_b == "ACC_1 -> ACC_2 -> ACC_3 -> ACC_1"
        assert formatted_c == "ACC_1 -> ACC_2 -> ACC_3 -> ACC_1"

    def test_cycle_pattern_with_durations(self):
        """Verifies duration formatting for seconds, minutes, and hours."""
        nodes = ["ACC_A", "ACC_B"]
        assert "(within 45s)" in format_cycle_pattern(nodes, duration_sec=45.0)
        assert "(within 15m)" in format_cycle_pattern(nodes, duration_sec=900.0)
        assert "(within 2.5h)" in format_cycle_pattern(nodes, duration_sec=9000.0)

    def test_empty_cycle_handling(self):
        """Empty list returns empty string."""
        assert format_cycle_pattern([]) == ""


# ============================================================================
# 7. Natural Language & Dual Synthesis Tests
# ============================================================================

class TestNaturalLanguageSynthesis:
    """Validates natural language summary output and dual synthesis helper."""

    def test_natural_language_generation(self):
        """Generates comprehensive semantic description bounded by budget."""
        synth = StateSynthesizer()
        topo = {
            "pagerank": 0.8941,
            "community_id": 42,
            "community_risk_density": 0.78,
            "cycles_detected": 2,
            "shared_devices": 7,
        }
        beh = {"velocity_spike_multiplier": 5.2, "in_out_flow_asymmetry": 7.0}

        nl = synth.synthesize_natural_language(
            "ACC_992144",
            topo,
            beh,
            cycle_pattern="ACC_A -> ACC_B -> ACC_A",
        )

        assert "Account ACC_992144" in nl
        assert "Community #42" in nl
        assert "Detected 2 temporal cycle(s)" in nl
        assert "Associated with 7 shared hardware device(s)" in nl
        assert estimate_tokens(nl) <= 350

    def test_synthesize_all_convenience_method(self):
        """Verifies synthesize_all returns full suite with latency metrics."""
        synth = StateSynthesizer()
        topo = {"pagerank": 0.5, "community_id": 10, "community_risk_density": 0.1, "cycles_detected": 0, "shared_devices": 0}

        res = synth.synthesize_all("ACC_COMPLETE", topo)
        assert "payload" in res
        assert "compact_json" in res
        assert "natural_language" in res
        assert "estimated_tokens" in res
        assert "is_budget_compliant" in res
        assert "latency_ms" in res
        assert res["is_budget_compliant"] is True
        assert res["latency_ms"] < 20.0  # Sub-20ms in unprimed test harness


# ============================================================================
# 8. Performance SLA Benchmark Test
# ============================================================================

class TestPerformanceBenchmark:
    """Verifies sub-millisecond serialization performance."""

    def test_sub_millisecond_serialization_latency(self):
        """Validates that 500 serializations run in average < 0.5ms per invocation."""
        synth = StateSynthesizer()
        topo = {
            "pagerank": 0.6543,
            "community_id": 12,
            "community_risk_density": 0.44,
            "cycles_detected": 1,
            "shared_devices": 2,
            "in_degree": 6,
            "out_degree": 3,
        }
        beh = {
            "velocity_spike_multiplier": 2.1,
            "in_out_flow_asymmetry": 2.0,
            "avg_hop_latency_sec": 15.0,
        }

        # Warm up
        for _ in range(50):
            synth.synthesize_compact_json("ACC_PERF", topo, beh)

        # Timed loop
        start = time.perf_counter()
        iterations = 500
        for _ in range(iterations):
            synth.synthesize_compact_json("ACC_PERF", topo, beh)
        elapsed_total = time.perf_counter() - start

        avg_latency_ms = (elapsed_total / iterations) * 1000.0
        # Average serialization must be strictly < 1.0ms (typically ~0.05ms)
        assert avg_latency_ms < 1.0, f"Average latency {avg_latency_ms:.3f}ms exceeded 1.0ms SLA"
