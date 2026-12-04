import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from app.data.generator import generate_dataset
from app.features.anomaly_features import AnomalyFeatureExtractor
from app.features.feature_extractor import TransactionFeatureExtractor
from app.models.calibration import compute_calibration_metrics, summarize_score_distribution
from app.models.transaction_classifier import TransactionClassifierModel
from app.services.model_registry import registry


def test_transaction_normal_prediction(client):
    registry.load_models_if_present()
    payload = {
        "id": "TX_NORM_101",
        "senderAccountId": "ACC_0012",
        "receiverAccountId": "ACC_0045",
        "amount": 75.50,
        "timestamp": "2026-10-09T14:30:00Z",
        "channel": "online",
        "context": {
            "recent_velocity": 1.0,
            "historical_avg_amount": 80.0,
            "historical_std_amount": 20.0,
            "inflow_outflow_ratio": 1.05,
            "account_age_days": 180,
        },
    }
    response = client.post("/predict/transaction", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "available"
    assert data["transaction_id"] == "TX_NORM_101"
    assert data["score"] is not None
    assert 0.0 <= data["score"] <= 100.0
    assert data["risk_category"] in ("Monitor", "Review", "Investigation Alert")
    assert data["explanation"]["score_type"] == "calibrated_probability"
    assert data["confidence"] is not None
    assert "evidence" in data
    assert len(data["reasons"]) > 0


def test_transaction_suspicious_prediction(client):
    registry.load_models_if_present()
    # High-amount, high-velocity mule pattern
    payload = {
        "id": "TX_SUSP_909",
        "senderAccountId": "ACC_MULE_1",
        "receiverAccountId": "ACC_DEST_2",
        "amount": 9850.0,
        "timestamp": "2026-10-09T03:15:00Z",
        "channel": "wire",
        "context": {
            "recent_velocity": 14.0,
            "historical_avg_amount": 85.0,
            "historical_std_amount": 25.0,
            "inflow_outflow_ratio": 1.0,
            "account_age_days": 8,
        },
    }
    response = client.post("/predict/transaction", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "available"
    assert data["score"] is not None
    assert data["score"] >= 40.0
    assert data["risk_category"] in ("Review", "Investigation Alert")


def test_anomaly_cold_start_policy(client):
    registry.load_models_if_present()
    # 0 historical transactions -> documented insufficient_history policy (no invented 25.0 fallback)
    payload = {
        "senderAccountId": "ACC_NEWBIE_01",
        "current_amount": 500.0,
        "timestamp": "2026-10-09T12:00:00Z",
        "history": [],
    }
    response = client.post("/predict/anomaly", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["is_cold_start"] is True
    assert data["status"] == "insufficient_history"
    assert data["score"] is None
    assert "cold_start_policy_applied" in data
    assert data["cold_start_policy_applied"] is not None


def test_anomaly_established_account_deviation(client):
    registry.load_models_if_present()
    # Established account history with average around $50, but current tx is $15,000
    payload = {
        "senderAccountId": "ACC_ESTABLISHED",
        "current_amount": 15000.0,
        "timestamp": "2026-10-09T18:00:00Z",
        "history": [
            {"amount": 45.0, "timestamp": "2026-10-07T10:00:00Z", "direction": "outbound"},
            {"amount": 55.0, "timestamp": "2026-10-08T11:00:00Z", "direction": "outbound"},
            {"amount": 40.0, "timestamp": "2026-10-09T09:00:00Z", "direction": "outbound"},
            {"amount": 60.0, "timestamp": "2026-10-09T12:00:00Z", "direction": "outbound"},
        ],
    }
    response = client.post("/predict/anomaly", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["is_cold_start"] is False
    assert data["status"] == "available"
    assert data["score"] is not None
    assert data["score"] > 50.0
    assert data["raw_anomaly_score"] is not None
    assert data["explanation"]["score_type"] == "calibrated_probability"


def test_missing_model_artifact_returns_unavailable(monkeypatch, client):
    original_model = registry.models["transaction_classifier"]["instance"]
    original_status = registry.models["transaction_classifier"]["status"]
    try:
        registry.models["transaction_classifier"]["status"] = "unavailable"
        registry.models["transaction_classifier"]["instance"] = None

        payload = {
            "id": "TX_TEST_UNAVAIL",
            "senderAccountId": "ACC_A",
            "receiverAccountId": "ACC_B",
            "amount": 100.0,
            "timestamp": "2026-10-09T12:00:00Z",
        }
        response = client.post("/predict/transaction", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "unavailable"
        assert data["score"] is None  # CRITICAL: score must NOT be 0
        assert "error" in data
    finally:
        registry.models["transaction_classifier"]["instance"] = original_model
        registry.models["transaction_classifier"]["status"] = original_status


def test_deterministic_repeatability(tmp_path: Path):
    m1 = generate_dataset(output_dir=tmp_path / "a", seed=123, scale=0.05)
    m2 = generate_dataset(output_dir=tmp_path / "b", seed=123, scale=0.05)
    assert m1["file_hashes"] == m2["file_hashes"]


def test_class_imbalance_handling():
    model = TransactionClassifierModel(model_type="logistic_regression", random_state=42)
    clf = model.pipeline.named_steps["classifier"]
    assert clf.class_weight == "balanced"


def test_account_age_zero_default_not_30():
    feats = TransactionFeatureExtractor.extract_dict({
        "amount": 125.0,
        "timestamp": "2026-10-09T12:00:00Z",
        "channel": "online",
    })
    assert feats["account_age_days"] == 0.0
    assert feats["amount_zscore"] == 0.0


def test_tabular_models_continuous_calibrated_and_non_trivial():
    registry.load_models_if_present()
    tx_model = registry.models["transaction_classifier"]["instance"]
    anom_model = registry.models["anomaly_detector"]["instance"]
    assert tx_model is not None and tx_model.calibrator is not None
    assert anom_model is not None and anom_model.calibrator is not None

    test_csv = Path(__file__).resolve().parent.parent / "data" / "v2" / "test_transactions.csv"
    if not test_csv.exists():
        pytest.skip("data/v2/test_transactions.csv not present")

    df = pd.read_csv(test_csv, keep_default_na=False)
    rows = df.to_dict("records")
    for r in rows:
        r["context"] = {
            "recent_velocity": r["recent_velocity"],
            "historical_avg_amount": r["historical_avg_amount"],
            "historical_std_amount": r["historical_std_amount"],
            "inflow_outflow_ratio": r["inflow_outflow_ratio"],
            "account_age_days": r["account_age_days"],
        }
    X_test = TransactionFeatureExtractor.extract_dataframe(rows).values.astype(np.float32)
    y_test = df["label"].astype(int).values

    probs = tx_model.predict_proba_positive(X_test)
    dist = summarize_score_distribution(probs)
    cal = compute_calibration_metrics(y_test, probs)
    assert dist["unique_presentation_scores"] >= 100
    assert cal["brier_score"] < 0.20

    metrics = tx_model.evaluate(split="test", seed=42, X_eval=X_test, y_eval=y_test)
    for m in (metrics.precision, metrics.recall, metrics.f1, metrics.roc_auc, metrics.pr_auc):
        assert m is not None and m <= 0.97

    # Also verify anomaly detector continuous calibrated spread on rolling non-cold-start rows
    anom_X, anom_y, mask = AnomalyFeatureExtractor.extract_chronological_dataset(df.to_dict("records"), min_history_required=3)
    anom_probs = anom_model.score_batch_probs(anom_X[mask])
    anom_dist = summarize_score_distribution(anom_probs)
    anom_cal = compute_calibration_metrics(anom_y[mask], anom_probs)
    assert anom_dist["unique_presentation_scores"] >= 50
    assert anom_cal["brier_score"] < 0.25


def test_model_registry_entries_persisted():
    registry_file = Path(__file__).resolve().parent.parent / "app" / "models" / "artifacts" / "registry.json"
    assert registry_file.exists()
    with registry_file.open(encoding="utf-8") as f:
        data = json.load(f)
    models = data.get("models", {})
    for key in ("transaction_classifier", "anomaly_detector"):
        assert key in models
        assert "dataset_version" in models[key]
        assert "git_commit" in models[key]
        assert "seed" in models[key]
        assert "metrics" in models[key]
        assert "timestamp" in models[key]
