"""Runtime & API evaluation pipeline backing ``POST /evaluate``.

Reports strictly measured metrics from loaded artifacts and reproducible
``/reports`` artifacts produced by ``scripts/evaluate_all.py``. Never fabricates
stubbed metrics or synthetic latency multipliers.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, Optional
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ..schemas.evaluation import EvaluationMetrics
from ..services.model_registry import registry


REPORTS_DIR = Path(__file__).resolve().parents[3] / "reports"
FULL_REPORT_PATH = Path(__file__).resolve().parent / "evaluation_report_full.json"


def _load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def run_comprehensive_evaluation(seed: int = 42, split: str = "test") -> Dict[str, Any]:
    """Assemble comparative evaluation metrics without fabricated constants or latency multipliers."""
    if any(m.get("instance") is None for m in registry.models.values()):
        registry.load_models_if_present()
    results: Dict[str, EvaluationMetrics] = {}

    tx_wrapper = registry.models["transaction_classifier"]["instance"]
    anom_wrapper = registry.models["anomaly_detector"]["instance"]
    gnn_wrapper = registry.models["gnn_detector"]["instance"]

    suffix = "_val" if split == "val" else ""
    reports_metrics = _load_json_if_exists(REPORTS_DIR / f"metrics{suffix}.json")
    depth_ablation = (_load_json_if_exists(REPORTS_DIR / f"gnn_depth_ablation{suffix}.json") or {}).get("depth_ablation", [])
    level_ablation = (_load_json_if_exists(REPORTS_DIR / f"gnn_level_ablation{suffix}.json") or {}).get("level_ablation", [])
    per_pattern_recall = (_load_json_if_exists(REPORTS_DIR / f"per_pattern_recall{suffix}.json") or {}).get("per_pattern_recall", {})
    weight_sensitivity = (_load_json_if_exists(REPORTS_DIR / f"weight_sensitivity{suffix}.json") or {}).get("weight_sensitivity", [])

    report_matches_request = (
        isinstance(reports_metrics, dict)
        and reports_metrics.get("seed") == seed
        and reports_metrics.get("split") == split
    )
    saved_models: Dict[str, Any] = reports_metrics.get("models", {}) if report_matches_request else {}

    # 1. Transaction Classifier
    if "transaction_classifier" in saved_models:
        tx_metrics = EvaluationMetrics(**saved_models["transaction_classifier"])
    elif tx_wrapper:
        tx_metrics = tx_wrapper.evaluate(split=split, seed=seed)
    else:
        tx_metrics = EvaluationMetrics(
            model_name="TransactionClassifier",
            model_version="2.0.0",
            status="unavailable",
            notes="Artifact missing or test cache not initialized",
        )
    results["transaction_classifier"] = tx_metrics
    results["transaction_classifier_only"] = tx_metrics

    # 2. Behavioural Anomaly Detector
    if "anomaly_detector" in saved_models:
        anom_metrics = EvaluationMetrics(**saved_models["anomaly_detector"])
    elif anom_wrapper:
        anom_metrics = anom_wrapper.evaluate(split=split, seed=seed)
    else:
        anom_metrics = EvaluationMetrics(
            model_name="BehaviouralAnomalyDetector",
            model_version="2.0.0",
            status="unavailable",
            notes="Artifact missing or test cache not initialized",
        )
    results["anomaly_detector"] = anom_metrics
    results["anomaly_detector_only"] = anom_metrics

    # 3. Transaction ML + Anomaly
    if "transaction_ml_plus_anomaly" in saved_models:
        results["transaction_ml_plus_anomaly"] = EvaluationMetrics(**saved_models["transaction_ml_plus_anomaly"])
    elif (
        tx_wrapper
        and getattr(tx_wrapper, "test_data_cache", None)
        and anom_wrapper
        and getattr(anom_wrapper, "test_data_cache", None)
    ):
        X_test_tx = tx_wrapper.test_data_cache["X_test"]
        y_test = tx_wrapper.test_data_cache["y_test"]
        anom_cache = anom_wrapper.test_data_cache

        t0 = time.perf_counter()
        prob_tx = tx_wrapper.predict_proba_positive(X_test_tx)
        if "non_cold_mask" in anom_cache and "X_test_all" in anom_cache and len(anom_cache["non_cold_mask"]) == len(y_test):
            mask = anom_cache["non_cold_mask"]
            combined_prob = prob_tx.copy()
            if np.any(mask):
                prob_anom = anom_wrapper.score_batch_probs(anom_cache["X_test_all"][mask])
                combined_prob[mask] = (0.65 * prob_tx[mask]) + (0.35 * prob_anom)
        else:
            combined_prob = prob_tx
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        avg_lat = round(elapsed_ms / max(1, len(y_test)), 3)

        y_pred = (combined_prob >= 0.5).astype(int)
        tn, fp, _, _ = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

        results["transaction_ml_plus_anomaly"] = EvaluationMetrics(
            model_name="TransactionML_Plus_Anomaly",
            model_version="2.0.0",
            status="evaluated",
            sample_count=len(y_test),
            positive_count=int(np.sum(y_test)),
            negative_count=int(len(y_test) - np.sum(y_test)),
            precision=round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            recall=round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            f1=round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            roc_auc=round(float(roc_auc_score(y_test, combined_prob)), 4),
            pr_auc=round(float(average_precision_score(y_test, combined_prob)), 4),
            false_positive_rate=round(fpr, 4),
            latency_p50_ms=avg_lat,
            latency_p95_ms=None,
            notes="Weighted ensemble: 65% calibrated Transaction ML + 35% calibrated Anomaly Isolation Forest (reweighted on cold-start)",
        )
    else:
        results["transaction_ml_plus_anomaly"] = EvaluationMetrics(
            model_name="TransactionML_Plus_Anomaly",
            model_version="2.0.0",
            status="unavailable",
            notes="Requires both transaction ML and anomaly detector artifacts",
        )

    # 4. Rules Only & ML + Graph Features (from saved /reports benchmark when matching seed/split)
    for key, fallback_name in (
        ("rules_only", "DeterministicGraphRulesOnly"),
        ("ml_plus_graph_features", "TransactionML_Plus_GraphFeatures"),
    ):
        if key in saved_models:
            results[key] = EvaluationMetrics(**saved_models[key])
        else:
            results[key] = EvaluationMetrics(
                model_name=fallback_name,
                model_version="2.0.0",
                status="unavailable",
                notes="Run `python scripts/evaluate_all.py` to generate causal graph & rule benchmark metrics",
            )

    # 5. GNN Only
    if "gnn_detector" in saved_models:
        gnn_metrics = EvaluationMetrics(**saved_models["gnn_detector"])
    elif gnn_wrapper:
        gnn_metrics = gnn_wrapper.evaluate(split=split, seed=seed)
    else:
        gnn_metrics = EvaluationMetrics(
            model_name="PyTorchGeometricGNN",
            model_version="2.0.0",
            status="unavailable",
            notes="Artifact missing or test cache not initialized",
        )
    results["gnn_detector"] = gnn_metrics
    results["gnn_only"] = gnn_metrics

    # 6. Full Fusion Engines (Documented 40/20/40 + Validation Learned Stacker — NEVER stubbed)
    if "combined_fusion_model" in saved_models:
        results["combined_fusion_model"] = EvaluationMetrics(**saved_models["combined_fusion_model"])
    else:
        results["combined_fusion_model"] = EvaluationMetrics(
            model_name="FullRiskFusionEngine",
            model_version="2.0.0",
            status="unavailable",
            notes="Run `python scripts/evaluate_all.py` to evaluate full fusion on aligned split",
        )

    if "full_system_learned_fusion" in saved_models:
        results["full_system_learned_fusion"] = EvaluationMetrics(**saved_models["full_system_learned_fusion"])

    report: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": "2.0.0",
        "feature_schema_version": "2.0.0",
        "dataset_seed": seed,
        "split": split,
        "dataset_version": reports_metrics.get("dataset_version") if reports_metrics else "v2-seed42-scale1.0",
        "git_commit": reports_metrics.get("git_commit") if reports_metrics else "unknown",
        "evaluation_configuration": {
            "transaction_model": "XGBoost Classifier (Platt calibrated, v2.0.0)",
            "anomaly_model": "Isolation Forest on chronological rolling features (Platt calibrated, v2.0.0)",
            "gnn_model": "MultiLevelPyGGNN (3 bidirectional TransformerConv layers, L1/L2/L3 + fusion)",
            "rule_engine": "NetworkX GraphRuleEngine (cycles, fan-in/out, rapid pass-through, layered chains, high velocity)",
            "leakage_mitigation": "Entity/ring-disjoint & non-overlapping temporal splits, causal k=3 subgraphs",
            "explanation_coverage": reports_metrics.get("explanation_coverage") if report_matches_request else None,
            "per_pattern_recall": per_pattern_recall if report_matches_request else {},
            "gnn_depth_ablation": depth_ablation if report_matches_request else [],
            "gnn_level_ablation": level_ablation if report_matches_request else [],
            "weight_sensitivity": weight_sensitivity if report_matches_request else [],
        },
        "models": {k: v.model_dump() for k, v in results.items()},
    }

    FULL_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    FULL_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
