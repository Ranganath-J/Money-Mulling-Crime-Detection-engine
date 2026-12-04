import json
from pathlib import Path
import numpy as np

from app.models.risk_fusion import (
    DEFAULT_DOCUMENTED_WEIGHTS,
    RiskFusionEngine,
    build_signal_driven_explanation,
    score_to_band_and_category,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = REPO_ROOT / "reports"


def test_risk_fusion_bands_reweighting_and_learned_stacker():
    assert score_to_band_and_category(15.0) == ("LOW", "Monitor")
    assert score_to_band_and_category(55.0) == ("MEDIUM", "Review")
    assert score_to_band_and_category(82.0) == ("HIGH", "Investigation Alert")
    assert score_to_band_and_category(None) == (None, None)

    p_tx = np.array([0.8, 0.2, 0.7, 0.1], dtype=np.float64)
    p_anom = np.array([0.6, 0.9, 0.0, 0.2], dtype=np.float64)
    mask = np.array([True, False, False, True], dtype=bool)
    p_gnn = np.array([0.7, 0.4, 0.9, 0.1], dtype=np.float64)
    p_rules = np.array([0.5, 0.0, 0.8, 0.0], dtype=np.float64)

    doc = RiskFusionEngine.combine_weighted(p_tx, p_anom, mask, p_gnn, weights=DEFAULT_DOCUMENTED_WEIGHTS)
    # Row 0: 0.4*0.8 + 0.2*0.6 + 0.4*0.7 = 0.72
    assert np.isclose(doc[0], 0.72, atol=1e-6)
    # Row 1 (cold start anomaly masked): (0.4*0.2 + 0.4*0.4)/0.8 = 0.30
    assert np.isclose(doc[1], 0.30, atol=1e-6)

    # Validation-learned stacker
    rng = np.random.default_rng(42)
    n_val = 200
    v_tx = rng.uniform(0.0, 1.0, n_val)
    v_gnn = rng.uniform(0.0, 1.0, n_val)
    v_anom = rng.uniform(0.0, 1.0, n_val)
    v_mask = rng.random(n_val) > 0.2
    v_rules = rng.uniform(0.0, 1.0, n_val)
    v_y = ((0.45 * v_tx + 0.45 * v_gnn + 0.10 * v_rules) > 0.55).astype(int)

    engine = RiskFusionEngine()
    meta = engine.fit_learned_stacker(v_y, v_tx, v_anom, v_mask, v_gnn, p_rules_val=v_rules)
    assert "coefficients" in meta
    learned = engine.predict_learned_proba(p_tx, p_anom, mask, p_gnn, p_rules=p_rules)
    assert learned.shape == (4,)
    assert np.all((learned >= 0.0) & (learned <= 1.0))


def test_signal_driven_explanation_reflects_exact_signals():
    exp = build_signal_driven_explanation(
        final_score=78.4,
        tx_score=84.2,
        anom_score=None,
        gnn_score=72.6,
        rule_score=45.0,
        gnn_levels={"l1_node": 68.0, "l2_edge": 74.5, "l3_subgraph": 81.2},
        top_tx_features=["amount", "amount_zscore"],
        detected_topologies=["cycle", "rapid-pass-through"],
        anom_status="insufficient_history",
    )
    assert exp["risk_band"] == "HIGH"
    assert exp["risk_category"] == "Investigation Alert"
    joined = " ".join(exp["reasons"])
    assert "Transaction ML" in joined and "amount" in joined
    assert "insufficient_history" in joined
    assert "L1_node=68.0" in joined and "L3_subgraph=81.2" in joined
    assert "cycle" in joined and "rapid-pass-through" in joined


def test_evaluate_endpoint_and_reports_have_real_non_stubbed_metrics(client):
    resp = client.post("/evaluate", json={"dataset_seed": 42, "split": "test"})
    assert resp.status_code == 200
    body = resp.json()
    models = body["models_evaluated"]
    for key in (
        "rules_only",
        "transaction_classifier",
        "ml_plus_graph_features",
        "gnn_detector",
        "combined_fusion_model",
    ):
        assert key in models
        m = models[key]
        assert m["status"] == "evaluated"
        # Ensure zero hardcoded 1.0 stubbed scores
        assert not (m["precision"] == 1.0 and m["recall"] == 1.0 and m["f1"] == 1.0)
        assert m["latency_p50_ms"] is not None

    eval_cfg = body["comparison_summary"]["evaluation_configuration"]
    assert eval_cfg["explanation_coverage"] == 1.0
    assert len(eval_cfg["gnn_depth_ablation"]) == 4
    assert len(eval_cfg["gnn_level_ablation"]) == 3
    assert "cycle" in eval_cfg["per_pattern_recall"]["full_system_documented"]

    expected_files = [
        "metrics.json",
        "confusion_matrices.json",
        "pr_roc_curves.json",
        "reliability_curves.json",
        "score_histograms.json",
        "gnn_depth_ablation.json",
        "gnn_level_ablation.json",
        "per_pattern_recall.json",
        "weight_sensitivity.json",
        "pr_curves.svg",
        "roc_curves.svg",
        "reliability_curves.svg",
        "score_histograms.svg",
        "gnn_depth_ablation.svg",
    ]
    for fname in expected_files:
        fpath = REPORTS_DIR / fname
        assert fpath.exists(), f"Missing report artifact: {fpath}"
    metrics_doc = json.loads((REPORTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics_doc["seed"] == 42
    assert metrics_doc["dataset_version"] == "v2-seed42-scale1.0"
