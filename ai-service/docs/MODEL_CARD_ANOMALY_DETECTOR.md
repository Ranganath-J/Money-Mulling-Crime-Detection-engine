# Model Card: Behavioural Anomaly Detector (`BehaviouralAnomalyDetector`, v2.0.0)

## 1. Overview & Intended Use
- **Model Type:** Unsupervised `IsolationForest` fitted on legitimate baseline rolling histories (`StandardScaler` + validation-fitted **Platt Scaling**).
- **Artifact:** `ai-service/app/models/artifacts/anomaly_detector.joblib`
- **Role:** Detects acute deviations from an established account's own historical behaviour (magnitude z-ratio, 24h velocity, recency, outbound mix).

## 2. Rolling Pipeline & Cold-Start Policy
- **Training Source:** Strictly chronological `AnomalyFeatureExtractor.extract_chronological_dataset(...)` over normal `train` transactions (`23,520` non-cold-start normal events out of `35,000` train rows).
- **Features (6):** `current_amount`, `hist_mean_amount`, `amount_deviation_ratio`, `recent_24h_frequency`, `hours_since_last_tx`, `outbound_ratio`.
- **Cold-Start Policy (`< 3` prior events):** Never fabricates scores (`25.0` removed); returns `status="insufficient_history"`, `score=None`, allowing downstream risk fusion to rebalance weights dynamically over available models.

## 3. Held-Out Test Metrics (`reports/metrics.json`)
- **Non-Cold-Start Test Subset (`n=6,226`, `pos=1,249`, `neg=4,977`):**
  - Precision: `0.6199` | Recall: `0.2650` | F1: `0.3713`
  - ROC-AUC: `0.7974` | PR-AUC: `0.5201` | FPR: `0.0408`
  - Confusion Matrix: `TN=4774, FP=203, FN=918, TP=331`
  - Calibration: `Brier=0.1293`, `ECE=0.0293` (`716` unique presentation scores)
  - Latency: `p50=10.699 ms`, `p95=13.752 ms` (`evaluate_all.py` per-sample probe)

## 4. Limitations & Failure Modes
- As an unsupervised normality detector rather than a supervised fraud classifier, standalone recall (`0.2650`) is intentionally modest: newly spun-up mule accounts with `< 3` events enter `insufficient_history`, and established accounts executing typical-magnitude laundering stay within baseline. Serves as a high-precision complementary signal alongside ML and GNN.
