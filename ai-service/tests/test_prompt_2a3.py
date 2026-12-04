import pytest
from app.services.model_registry import registry
from app.models.gnn_detector import GNNModelWrapper


def test_gnn_normal_graph_inference(client):
    registry.load_models_if_present()
    payload = {
        "targetTransactionId": "TX_GNN_NORM_1",
        "nodes": [
            {"id": "ACC_A", "label": "Account A", "inflow_sum": 500.0, "outflow_sum": 450.0, "degree": 2},
            {"id": "ACC_B", "label": "Account B", "inflow_sum": 300.0, "outflow_sum": 200.0, "degree": 1},
            {"id": "ACC_C", "label": "Account C", "inflow_sum": 200.0, "outflow_sum": 350.0, "degree": 1},
        ],
        "edges": [
            {"id": "E_1", "transactionId": "TX_GNN_NORM_1", "source": "ACC_A", "target": "ACC_B", "amount": 150.0, "timestamp": "2026-10-09T10:00:00Z"},
            {"id": "E_2", "transactionId": "TX_GNN_NORM_2", "source": "ACC_B", "target": "ACC_C", "amount": 80.0, "timestamp": "2026-10-09T11:00:00Z"},
        ]
    }
    response = client.post("/predict/gnn", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "available"
    assert data["model_name"] == "PyTorchGeometricGNN"
    assert data["transaction_id"] == "TX_GNN_NORM_1"
    assert data["score"] is not None
    assert 0.0 <= data["score"] <= 100.0
    assert len(data["edge_scores"]) == 2
    # Check transaction_id mapping is strictly preserved
    assert data["edge_scores"][0]["transaction_id"] == "TX_GNN_NORM_1"


def test_gnn_cycle_topology_detection(client):
    registry.load_models_if_present()
    # Cycle: A -> B -> C -> A
    payload = {
        "targetTransactionId": "TX_CYC_1",
        "nodes": [
            {"id": "ACC_CYC_A", "inflow_sum": 8000.0, "outflow_sum": 8000.0, "degree": 2},
            {"id": "ACC_CYC_B", "inflow_sum": 8000.0, "outflow_sum": 8000.0, "degree": 2},
            {"id": "ACC_CYC_C", "inflow_sum": 8000.0, "outflow_sum": 8000.0, "degree": 2},
        ],
        "edges": [
            {"id": "E_C1", "transactionId": "TX_CYC_1", "source": "ACC_CYC_A", "target": "ACC_CYC_B", "amount": 8000.0, "timestamp": "2026-10-09T02:00:00Z"},
            {"id": "E_C2", "transactionId": "TX_CYC_2", "source": "ACC_CYC_B", "target": "ACC_CYC_C", "amount": 8000.0, "timestamp": "2026-10-09T02:10:00Z"},
            {"id": "E_C3", "transactionId": "TX_CYC_3", "source": "ACC_CYC_C", "target": "ACC_CYC_A", "amount": 8000.0, "timestamp": "2026-10-09T02:20:00Z"},
        ]
    }
    response = client.post("/predict/gnn", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "available"
    assert "cycle" in data["detected_topologies"]


def test_gnn_fan_in_topology_detection(client):
    registry.load_models_if_present()
    # Fan-in: 10 distinct smurf accounts transfer to Aggregator within 72h (unified rule threshold)
    nodes = [{"id": f"ACC_SMURF_{idx}"} for idx in range(1, 11)] + [{"id": "ACC_AGGREGATOR"}]
    edges = [
        {
            "transactionId": f"TX_FAN_IN_{idx}",
            "source": f"ACC_SMURF_{idx}",
            "target": "ACC_AGGREGATOR",
            "amount": 9200.0 + idx * 50.0,
            "timestamp": f"2026-10-09T03:{idx:02d}:00Z",
        }
        for idx in range(1, 11)
    ]
    payload = {
        "targetTransactionId": "TX_FAN_IN_1",
        "nodes": nodes,
        "edges": edges,
    }
    response = client.post("/predict/gnn", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "available"
    assert "fan-in" in data["detected_topologies"]


def test_gnn_empty_edge_set_handling(client):
    registry.load_models_if_present()
    payload = {
        "targetTransactionId": None,
        "nodes": [{"id": "ACC_SOLO_1"}, {"id": "ACC_SOLO_2"}],
        "edges": []
    }
    response = client.post("/predict/gnn", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "available"
    assert data["score"] == 0.0
    assert data["subgraph_edges_count"] == 0


def test_gnn_missing_checkpoint_returns_unavailable(client):
    original_instance = registry.models["gnn_detector"]["instance"]
    original_status = registry.models["gnn_detector"]["status"]
    try:
        registry.models["gnn_detector"]["status"] = "unavailable"
        registry.models["gnn_detector"]["instance"] = None

        payload = {
            "targetTransactionId": "TX_FAIL",
            "nodes": [{"id": "ACC_1"}, {"id": "ACC_2"}],
            "edges": [{"source": "ACC_1", "target": "ACC_2", "amount": 500.0, "timestamp": "2026-10-09T10:00:00Z"}]
        }
        response = client.post("/predict/gnn", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "unavailable"
        assert data["score"] is None  # CRITICAL: must NOT be 0
    finally:
        registry.models["gnn_detector"]["instance"] = original_instance
        registry.models["gnn_detector"]["status"] = original_status


def test_gnn_checkpoint_has_three_plus_layers_and_l1_l2_l3_heads(client):
    import json
    import torch
    from app.config import settings

    registry.load_models_if_present()
    ckpt = torch.load(settings.gnn_model_path, map_location="cpu", weights_only=False)
    state_keys = list(ckpt["state_dict"].keys())
    conv_layers = sorted({k.split(".")[1] for k in state_keys if k.startswith("convs.")})
    assert len(conv_layers) >= 3
    assert any(k.startswith("node_head.") for k in state_keys)
    assert any(k.startswith("edge_head.") for k in state_keys)
    assert any(k.startswith("subgraph_head.") for k in state_keys)
    assert any(k.startswith("fusion_head.") for k in state_keys)

    payload = {
        "targetTransactionId": "TX_LEVELS_1",
        "nodes": [{"id": "A"}, {"id": "B"}, {"id": "C"}],
        "edges": [
            {"transactionId": "TX_LEVELS_1", "source": "A", "target": "B", "amount": 1800.0, "timestamp": "2026-10-12T04:00:00Z"},
            {"transactionId": "TX_LEVELS_2", "source": "B", "target": "C", "amount": 1750.0, "timestamp": "2026-10-12T04:15:00Z"},
        ],
    }
    data = client.post("/predict/gnn", json=payload).json()
    assert data["model_version"] == "2.0.0"
    assert data["score_type"] == "calibrated_probability"
    assert 0.0 <= data["l1_node_risk"] <= 100.0
    assert 0.0 <= data["l2_edge_risk"] <= 100.0
    assert 0.0 <= data["l3_subgraph_risk"] <= 100.0
    assert set(data["level_scores"].keys()) == {"l1_node", "l2_edge", "l3_subgraph", "final_gnn"}
    assert set(data["node_scores"].keys()) == {"A", "B", "C"}


def test_gnn_context_sensitivity_changes_same_transaction_score(client):
    registry.load_models_if_present()
    target_edge = {
        "transactionId": "TX_SAME_TARGET",
        "source": "ACC_X",
        "target": "ACC_Y",
        "amount": 2400.0,
        "timestamp": "2026-10-15T02:30:00Z",
        "channel": "online",
    }

    benign_payload = {
        "targetTransactionId": "TX_SAME_TARGET",
        "nodes": [{"id": "ACC_X"}, {"id": "ACC_Y"}],
        "edges": [target_edge],
    }

    mule_cycle_payload = {
        "targetTransactionId": "TX_SAME_TARGET",
        "nodes": [{"id": "ACC_X"}, {"id": "ACC_Y"}, {"id": "ACC_Z"}, {"id": "ACC_W"}],
        "edges": [
            {"transactionId": "TX_PRE_1", "source": "ACC_W", "target": "ACC_X", "amount": 2450.0, "timestamp": "2026-10-15T02:05:00Z", "channel": "wire"},
            target_edge,
            {"transactionId": "TX_POST_1", "source": "ACC_Y", "target": "ACC_Z", "amount": 2350.0, "timestamp": "2026-10-15T02:45:00Z", "channel": "wire"},
            {"transactionId": "TX_POST_2", "source": "ACC_Z", "target": "ACC_W", "amount": 2300.0, "timestamp": "2026-10-15T03:00:00Z", "channel": "wire"},
        ],
    }

    benign = client.post("/predict/gnn", json=benign_payload).json()
    mule_ctx = client.post("/predict/gnn", json=mule_cycle_payload).json()
    assert benign["score"] != mule_ctx["score"]
    assert mule_ctx["l3_subgraph_risk"] != benign["l3_subgraph_risk"]
    assert mule_ctx["score"] > benign["score"]


def test_gnn_extremes_anti_saturation_and_continuous_distribution(client):
    import json
    from pathlib import Path

    registry.load_models_if_present()
    amounts = [50.0, 500.0, 5000.0, 50000.0, 500000.0]
    scores = []
    for idx, amt in enumerate(amounts):
        resp = client.post(
            "/predict/gnn",
            json={
                "targetTransactionId": f"TX_EXT_{idx}",
                "nodes": [{"id": "ACC_S"}, {"id": "ACC_R"}],
                "edges": [
                    {
                        "transactionId": f"TX_EXT_{idx}",
                        "source": "ACC_S",
                        "target": "ACC_R",
                        "amount": amt,
                        "timestamp": "2026-10-15T14:00:00Z",
                    }
                ],
            },
        )
        assert resp.status_code == 200
        scores.append(resp.json()["score"])

    # Scores must not saturate exclusively at {0.0, 100.0}
    assert any(0.0 < s < 100.0 for s in scores), f"Saturated extremes: {scores}"
    assert len(set(scores)) >= 3, f"Collapsed scores across extremes: {scores}"

    metrics_file = Path(__file__).resolve().parents[1] / "app" / "evaluation" / "evaluation_metrics_2a3.json"
    if metrics_file.exists():
        report = json.loads(metrics_file.read_text(encoding="utf-8"))
        dist = report["score_distribution"]
        assert dist["unique_presentation_scores"] >= 100
        assert report["gnn_metrics"]["roc_auc"] <= 0.97
        assert report["calibration"]["brier_score"] < 0.15
