"""Train and calibrate tabular TransactionClassifier (LR, RF, XGBoost) and BehaviouralAnomalyDetector (Isolation Forest).

Uses versioned entity/time-split datasets from app/data/generator.py (default: data/v2).
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.config import settings
from app.data.generator import generate_dataset
from app.features.anomaly_features import AnomalyFeatureExtractor
from app.features.feature_extractor import TransactionFeatureExtractor
from app.models.anomaly_detector import BehaviouralAnomalyDetectorModel
from app.models.calibration import compute_calibration_metrics, summarize_score_distribution
from app.models.transaction_classifier import TransactionClassifierModel
from app.services.model_registry import registry


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(BASE_DIR.parent), text=True)
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def _df_to_tx_features(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    rows: List[Dict[str, Any]] = df.to_dict("records")
    for r in rows:
        r["context"] = {
            "recent_velocity": r["recent_velocity"],
            "historical_avg_amount": r["historical_avg_amount"],
            "historical_std_amount": r["historical_std_amount"],
            "inflow_outflow_ratio": r["inflow_outflow_ratio"],
            "account_age_days": r["account_age_days"],
        }
    X = TransactionFeatureExtractor.extract_dataframe(rows).values.astype(np.float32)
    y = df["label"].astype(int).values
    return X, y


def run_training_pipeline(
    data_dir: Path | None = None,
    seed: int = 42,
    scale: float = 1.0,
) -> Dict[str, Any]:
    data_dir = Path(data_dir) if data_dir is not None else (BASE_DIR / "data" / "v2")
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        print(f"Dataset manifest not found at {manifest_path}; generating dataset (seed={seed}, scale={scale})...")
        generate_dataset(output_dir=data_dir, seed=seed, scale=scale)

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    dataset_version = manifest["dataset_version"]
    git_commit = _get_git_commit()
    print(f"=== [Step 2] Training Calibrated Tabular & Anomaly Models ===")
    print(f"Dataset: {dataset_version} | Commit: {git_commit} | Seed: {seed}")

    train_df = pd.read_csv(data_dir / "train_transactions.csv", keep_default_na=False)
    val_df = pd.read_csv(data_dir / "val_transactions.csv", keep_default_na=False)
    test_df = pd.read_csv(data_dir / "test_transactions.csv", keep_default_na=False)

    X_train, y_train = _df_to_tx_features(train_df)
    X_val, y_val = _df_to_tx_features(val_df)
    X_test, y_test = _df_to_tx_features(test_df)

    print(
        f"Split sizes: Train={len(X_train)} (pos={int(y_train.sum())}), "
        f"Val={len(X_val)} (pos={int(y_val.sum())}), Test={len(X_test)} (pos={int(y_test.sum())})"
    )

    # 1. Train & compare Logistic Regression, Random Forest, and XGBoost; select by validation PR-AUC
    candidates: Dict[str, TransactionClassifierModel] = {}
    val_comparison: Dict[str, Dict[str, Any]] = {}

    for model_type in ("logistic_regression", "random_forest", "xgboost"):
        print(f"\n--- Training TransactionClassifier ({model_type}) ---")
        clf_model = TransactionClassifierModel(model_type=model_type, random_state=seed)
        clf_model.fit(X_train, y_train, X_val=X_val, y_val=y_val)

        val_probs = clf_model.predict_proba_positive(X_val)
        val_pred = (val_probs >= 0.5).astype(int)
        val_pr_auc = float(average_precision_score(y_val, val_probs))
        val_roc_auc = float(roc_auc_score(y_val, val_probs))
        val_f1 = float(f1_score(y_val, val_pred, zero_division=0))
        val_brier = compute_calibration_metrics(y_val, val_probs)["brier_score"]

        val_comparison[model_type] = {
            "val_pr_auc": round(val_pr_auc, 4),
            "val_roc_auc": round(val_roc_auc, 4),
            "val_f1": round(val_f1, 4),
            "val_precision": round(float(precision_score(y_val, val_pred, zero_division=0)), 4),
            "val_recall": round(float(recall_score(y_val, val_pred, zero_division=0)), 4),
            "val_brier_score": val_brier,
            "calibration_method": clf_model.calibration_method,
        }
        candidates[model_type] = clf_model
        print(f"  Val summary: {val_comparison[model_type]}")

    best_type = max(val_comparison.keys(), key=lambda k: val_comparison[k]["val_pr_auc"])
    selected_tx_model = candidates[best_type]
    print(f"\nSelected TransactionClassifier by Validation PR-AUC: {best_type} ({val_comparison[best_type]['val_pr_auc']})")

    # Evaluate selected model once on held-out test set
    selected_tx_model.test_data_cache = {"X_test": X_test, "y_test": y_test}
    tx_test_metrics = selected_tx_model.evaluate(split="test", seed=seed)
    tx_test_probs = selected_tx_model.predict_proba_positive(X_test)
    tx_test_cal = compute_calibration_metrics(y_test, tx_test_probs)
    tx_test_dist = summarize_score_distribution(tx_test_probs)

    selected_tx_model.training_metadata = {
        "model_name": selected_tx_model.name,
        "model_type": selected_tx_model.model_type,
        "version": selected_tx_model.version,
        "dataset_version": dataset_version,
        "git_commit": git_commit,
        "seed": seed,
        "val_comparison": val_comparison,
        "calibration_report": selected_tx_model.calibration_report,
        "test_calibration": tx_test_cal,
        "test_score_distribution": tx_test_dist,
        "test_metrics": tx_test_metrics.model_dump(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    print("Selected TransactionClassifier Held-out Test Metrics:")
    print(json.dumps(tx_test_metrics.model_dump(), indent=2))
    print("TransactionClassifier Test Calibration & Distribution:")
    print(json.dumps({"brier_score": tx_test_cal["brier_score"], "ece": tx_test_cal["ece"], **tx_test_dist}, indent=2))

    # 2. Train BehaviouralAnomalyDetector (Isolation Forest) via real chronological AnomalyFeatureExtractor
    print("\n--- Extracting Chronological Rolling Features for Isolation Forest ---")
    anom_X_train_all, anom_y_train_all, mask_train = AnomalyFeatureExtractor.extract_chronological_dataset(
        train_df.to_dict("records"), min_history_required=3
    )
    anom_X_val_all, anom_y_val_all, mask_val = AnomalyFeatureExtractor.extract_chronological_dataset(
        val_df.to_dict("records"), min_history_required=3
    )
    anom_X_test_all, anom_y_test_all, mask_test = AnomalyFeatureExtractor.extract_chronological_dataset(
        test_df.to_dict("records"), min_history_required=3
    )

    X_anom_train_normal = anom_X_train_all[(mask_train) & (anom_y_train_all == 0)]
    X_anom_val = anom_X_val_all[mask_val]
    y_anom_val = anom_y_val_all[mask_val]
    X_anom_test = anom_X_test_all[mask_test]
    y_anom_test = anom_y_test_all[mask_test]

    print(
        f"Non-cold-start rolling rows: Train(normal)={len(X_anom_train_normal)}/{len(train_df)}, "
        f"Val={len(X_anom_val)}/{len(val_df)} (pos={int(y_anom_val.sum())}), "
        f"Test={len(X_anom_test)}/{len(test_df)} (pos={int(y_anom_test.sum())})"
    )

    anom_model = BehaviouralAnomalyDetectorModel(contamination=0.08, random_state=seed)
    anom_model.fit(X_anom_train_normal, X_val=X_anom_val, y_val=y_anom_val)
    anom_model.test_data_cache = {
        "X_test": X_anom_test,
        "y_test": y_anom_test,
        "non_cold_mask": mask_test,
        "X_test_all": anom_X_test_all,
    }

    anom_test_metrics = anom_model.evaluate(split="test", seed=seed)
    anom_test_probs = anom_model.score_batch_probs(X_anom_test)
    anom_test_cal = compute_calibration_metrics(y_anom_test, anom_test_probs)
    anom_test_dist = summarize_score_distribution(anom_test_probs)

    anom_model.training_metadata = {
        "model_name": anom_model.name,
        "version": anom_model.version,
        "dataset_version": dataset_version,
        "git_commit": git_commit,
        "seed": seed,
        "cold_start_policy": "status=insufficient_history, score=None (<3 prior events)",
        "non_cold_start_counts": {
            "train_normal": int(len(X_anom_train_normal)),
            "val": int(len(X_anom_val)),
            "test": int(len(X_anom_test)),
        },
        "calibration_report": anom_model.calibration_report,
        "test_calibration": anom_test_cal,
        "test_score_distribution": anom_test_dist,
        "test_metrics": anom_test_metrics.model_dump(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    print("BehaviouralAnomalyDetector Held-out Test Metrics (non-cold-start):")
    print(json.dumps(anom_test_metrics.model_dump(), indent=2))
    print("BehaviouralAnomalyDetector Test Calibration & Distribution:")
    print(json.dumps({"brier_score": anom_test_cal["brier_score"], "ece": anom_test_cal["ece"], **anom_test_dist}, indent=2))

    # 3. Persist artifacts & register in model registry
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_tx_model, settings.transaction_model_path)
    joblib.dump(anom_model, settings.anomaly_model_path)

    registry.register_model(
        model_key="transaction_classifier",
        name=selected_tx_model.name,
        version=selected_tx_model.version,
        artifact_path=settings.transaction_model_path,
        dataset_version=dataset_version,
        git_commit=git_commit,
        seed=seed,
        metrics=tx_test_metrics.model_dump(),
        extra={
            "model_type": selected_tx_model.model_type,
            "calibration": tx_test_cal,
            "score_distribution": tx_test_dist,
            "val_comparison": val_comparison,
        },
    )
    registry.register_model(
        model_key="anomaly_detector",
        name=anom_model.name,
        version=anom_model.version,
        artifact_path=settings.anomaly_model_path,
        dataset_version=dataset_version,
        git_commit=git_commit,
        seed=seed,
        metrics=anom_test_metrics.model_dump(),
        extra={
            "calibration": anom_test_cal,
            "score_distribution": anom_test_dist,
            "cold_start_policy": anom_model.training_metadata["cold_start_policy"],
        },
    )

    # 4. Save evaluation artifact for Step 2
    eval_artifact = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset_version,
        "git_commit": git_commit,
        "seed": seed,
        "split": "test",
        "selected_transaction_classifier": best_type,
        "validation_model_comparison": val_comparison,
        "transaction_classifier": {
            "metrics": tx_test_metrics.model_dump(),
            "calibration": tx_test_cal,
            "score_distribution": tx_test_dist,
        },
        "behavioural_anomaly_isolation_forest": {
            "metrics": anom_test_metrics.model_dump(),
            "calibration": anom_test_cal,
            "score_distribution": anom_test_dist,
        },
    }
    eval_file = BASE_DIR / "app" / "evaluation" / "evaluation_metrics_2a2.json"
    eval_file.parent.mkdir(parents=True, exist_ok=True)
    with eval_file.open("w", encoding="utf-8") as f:
        json.dump(eval_artifact, f, indent=2)

    print(f"\nSaved artifacts to {settings.model_dir} and metrics to {eval_file}")
    return eval_artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Train calibrated tabular ML and Isolation Forest models on data/v2.")
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "data" / "v2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scale", type=float, default=1.0)
    args = parser.parse_args()
    run_training_pipeline(data_dir=args.data_dir, seed=args.seed, scale=args.scale)


if __name__ == "__main__":
    main()
