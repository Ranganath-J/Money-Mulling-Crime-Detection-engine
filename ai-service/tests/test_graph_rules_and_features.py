import json
from pathlib import Path

from app.features.graph_features import (
    ACCOUNT_GRAPH_FEATURE_NAMES,
    EDGE_GRAPH_FEATURE_NAMES,
    DynamicHeteroGraphBuilder,
    compute_subgraph_feature_bundle,
)
from app.rules.graph_rules import GraphRuleEngine, RuleConfig, analyze_graph_transactions


FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "rule_parity_cases.json"
V2_DIR = Path(__file__).resolve().parents[1] / "data" / "v2"


def test_rule_engine_four_node_cycle_and_overlapping_dfs_bug_fixed():
    # Two overlapping cycles sharing nodes B and C plus a 4-node cycle A->B->C->D->A
    txs = [
        {"id": "E1", "senderAccountId": "A", "receiverAccountId": "B", "amount": 1000.0, "timestamp": "2026-06-01T01:00:00Z"},
        {"id": "E2", "senderAccountId": "B", "receiverAccountId": "C", "amount": 980.0, "timestamp": "2026-06-01T02:00:00Z"},
        {"id": "E3", "senderAccountId": "C", "receiverAccountId": "D", "amount": 960.0, "timestamp": "2026-06-01T03:00:00Z"},
        {"id": "E4", "senderAccountId": "D", "receiverAccountId": "A", "amount": 950.0, "timestamp": "2026-06-01T04:00:00Z"},
        # Extra chord C->A creates a second overlapping 3-node cycle A->B->C->A
        {"id": "E5", "senderAccountId": "C", "receiverAccountId": "A", "amount": 940.0, "timestamp": "2026-06-01T05:00:00Z"},
    ]
    res = analyze_graph_transactions(txs)
    cycles = [f for f in res.findings if f.pattern == "cycle"]
    cycle_tuples = {tuple(c.account_ids) for c in cycles}
    assert ("A", "B", "C", "D") in cycle_tuples
    assert ("A", "B", "C") in cycle_tuples
    assert res.account_stats["A"].cycle_count >= 2
    assert res.edge_stats["E1"].in_cycle == 1


def test_rule_engine_five_hop_layered_chain_and_pass_through_amount_time_guards():
    chain_5 = [
        {"id": f"H{i}", "senderAccountId": f"ACC_{i}", "receiverAccountId": f"ACC_{i+1}", "amount": 5000.0 - i * 100.0, "timestamp": f"2026-06-02T0{i}:00:00Z"}
        for i in range(5)
    ]
    res = analyze_graph_transactions(chain_5)
    assert "rapid-pass-through" in res.detected_topologies
    assert "layered-chain" in res.detected_topologies
    chains = [f for f in res.findings if f.pattern == "layered-chain"]
    assert any(f.evidence.get("hopCount") == 5 for f in chains)
    assert res.account_stats["ACC_2"].max_chain_length == 5
    assert res.account_stats["ACC_2"].pass_through_ratio > 0.0

    # Time delay > 24h and amount mismatch > 20% must NOT trigger rapid-pass-through or layered-chain
    non_pass = [
        {"id": "NP1", "senderAccountId": "P0", "receiverAccountId": "P1", "amount": 1000.0, "timestamp": "2026-06-02T00:00:00Z"},
        {"id": "NP2", "senderAccountId": "P1", "receiverAccountId": "P2", "amount": 990.0, "timestamp": "2026-06-03T06:00:00Z"},  # 30h later
        {"id": "NP3", "senderAccountId": "P1", "receiverAccountId": "P3", "amount": 100.0, "timestamp": "2026-06-02T01:00:00Z"},  # 90% drop
    ]
    res_np = analyze_graph_transactions(non_pass)
    assert "rapid-pass-through" not in res_np.detected_topologies
    assert "layered-chain" not in res_np.detected_topologies


def test_rule_engine_time_windowed_fan_in_fan_out_and_high_velocity():
    # Fan-in: 10 distinct senders inside 72h -> triggers; outside 72h -> ignored
    fan_in_txs = [
        {"id": f"FI_{i}", "senderAccountId": f"S_{i}", "receiverAccountId": "HUB_IN", "amount": 400.0, "timestamp": f"2026-06-05T{i:02d}:00:00Z"}
        for i in range(10)
    ]
    res_in = analyze_graph_transactions(fan_in_txs)
    assert "fan-in" in res_in.detected_topologies
    assert res_in.account_stats["HUB_IN"].fan_in_score == 1.0

    # Stale transfers + duplicate sender inside window must NOT fire fan-in
    stale_and_dup = [
        {"id": f"OLD_{i}", "senderAccountId": f"OLD_{i}", "receiverAccountId": "HUB_SAFE", "amount": 400.0, "timestamp": f"2026-05-01T{i:02d}:00:00Z"}
        for i in range(9)
    ] + [
        {"id": "NEW_1", "senderAccountId": "SAME", "receiverAccountId": "HUB_SAFE", "amount": 400.0, "timestamp": "2026-06-05T01:00:00Z"},
        {"id": "NEW_2", "senderAccountId": "SAME", "receiverAccountId": "HUB_SAFE", "amount": 410.0, "timestamp": "2026-06-05T02:00:00Z"},
    ]
    assert "fan-in" not in analyze_graph_transactions(stale_and_dup).detected_topologies

    # High velocity: 20 rapid transfers within 1 hour
    hv_txs = [
        {"id": f"HV_{i}", "senderAccountId": "BURST", "receiverAccountId": f"R_{i}", "amount": 25.0, "timestamp": f"2026-06-06T12:{i:02d}:00Z"}
        for i in range(20)
    ]
    res_hv = analyze_graph_transactions(hv_txs)
    assert "high-velocity" in res_hv.detected_topologies
    assert res_hv.account_stats["BURST"].high_velocity_flag == 1


def test_rules_analyze_api_and_shared_parity_fixture(client):
    cases = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))["cases"]
    for case in cases:
        edges_payload = [
            {
                "id": t["id"],
                "transactionId": t["id"],
                "source": t["senderAccountId"],
                "target": t["receiverAccountId"],
                "amount": t["amount"],
                "timestamp": t["timestamp"],
            }
            for t in case["transactions"]
        ]
        response = client.post("/rules/analyze", json={"edges": edges_payload})
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "available"
        assert sorted(body["detected_topologies"]) == sorted(case["expectedPatterns"]), case["name"]


def test_dynamic_hetero_graph_incremental_k3_extraction_and_leakage_free_features():
    builder = DynamicHeteroGraphBuilder(rule_config=RuleConfig(fan_counterparty_threshold=10))
    # Build a 5-hop chain ACC_0 -> ACC_1 -> ACC_2 -> ACC_3 -> ACC_4 -> ACC_5 with hetero metadata
    for idx in range(5):
        builder.add_transaction(
            {
                "id": f"TX_CHAIN_{idx}",
                "senderAccountId": f"ACC_{idx}",
                "receiverAccountId": f"ACC_{idx + 1}",
                "amount": 2000.0 - idx * 50.0,
                "timestamp": f"2026-06-10T0{idx}:15:00Z",
                "channel": "mobile" if idx % 2 == 0 else "wire",
                "customer_id": f"CUST_{idx}",
                "device_id": "DEV_SHARED" if idx in (1, 2) else f"DEV_{idx}",
                "merchant_id": "MER_01" if idx == 4 else None,
            }
        )

    # Incremental duplicate must be ignored cleanly
    assert builder.add_transaction(
        {
            "id": "TX_CHAIN_0",
            "senderAccountId": "ACC_0",
            "receiverAccountId": "ACC_1",
            "amount": 2000.0,
            "timestamp": "2026-06-10T00:15:00Z",
        }
    ) == []

    # 1-hop vs 3-hop extraction seeded from ACC_0:
    sub_1 = builder.extract_k_hop_subgraph(["ACC_0"], k=1, time_window_hours=None)
    sub_3 = builder.extract_k_hop_subgraph(["ACC_0"], k=3, time_window_hours=None)
    assert len(sub_1.transfer_edges) == 1
    assert set(sub_3.account_nodes) == {"ACC_0", "ACC_1", "ACC_2", "ACC_3"}
    assert len(sub_3.transfer_edges) == 3
    assert "DEV_SHARED" in sub_3.device_nodes
    assert "CUST_0" in sub_3.customer_nodes

    # Truncation cap triggers cleanly when bounded
    sub_capped = builder.extract_k_hop_subgraph(["ACC_0"], k=3, max_edges=2, time_window_hours=None)
    assert sub_capped.truncated is True
    assert len(sub_capped.transfer_edges) <= 2

    # Full 3-hop bundle from both endpoints of middle hop (ACC_2 -> ACC_3) recovers whole 5-hop chain
    sub_mid = builder.extract_k_hop_subgraph(["ACC_2", "ACC_3"], k=3, time_window_hours=None)
    assert set(sub_mid.account_nodes) == {f"ACC_{i}" for i in range(6)}

    bundle = compute_subgraph_feature_bundle(
        nodes=[{"id": aid} for aid in sub_mid.account_nodes],
        edges=sub_mid.transfer_edges,
        owns_edges=sub_mid.owns_edges,
        uses_edges=sub_mid.uses_edges,
        pays_edges=sub_mid.pays_edges,
    )
    nf = bundle["node_features"]
    ef = bundle["edge_features"]
    assert nf.shape == (6, len(ACCOUNT_GRAPH_FEATURE_NAMES))
    assert ef.shape == (5, len(EDGE_GRAPH_FEATURE_NAMES))
    # Distinct in_degree vs out_degree at source ACC_0 (0 vs 1) and sink ACC_5 (1 vs 0)
    idx_0 = bundle["node_index_map"]["ACC_0"]
    idx_5 = bundle["node_index_map"]["ACC_5"]
    idx_1 = bundle["node_index_map"]["ACC_1"]
    assert nf[idx_0, 2] == 0.0 and nf[idx_0, 3] == 1.0  # in_degree, out_degree
    assert nf[idx_5, 2] == 1.0 and nf[idx_5, 3] == 0.0
    # Shared device count detected for ACC_1 (shares DEV_SHARED with ACC_2)
    assert nf[idx_1, 8] >= 1.0
    # Layered chain feature populated and real edge hour (not constant 12.0)
    assert nf[idx_1, 12] == 5.0  # max_chain_length
    assert ef[0, 1] == 0.0 and ef[4, 1] == 4.0  # real hours 00 and 04, not 12.0


def test_dynamic_hetero_graph_builder_ingests_v2_val_split():
    if not (V2_DIR / "val_transactions.csv").exists():
        return
    builder = DynamicHeteroGraphBuilder.from_v2_split(V2_DIR, split="val")
    assert len(builder.accounts) >= 700
    assert builder.transfer_graph.number_of_edges() == 7500
    assert len(builder.owns_edges) > 0
    assert len(builder.uses_edges) > 0
    assert len(builder.pays_edges) > 0
    # Sample 3-hop neighborhood from an arbitrary validation account
    sample_acc = sorted(builder.accounts.keys())[0]
    sub = builder.extract_k_hop_subgraph([sample_acc], k=3, max_nodes=200, max_edges=500, time_window_hours=None)
    assert sample_acc in sub.account_nodes
    assert len(sub.account_nodes) <= 200
    assert len(sub.transfer_edges) <= 500
