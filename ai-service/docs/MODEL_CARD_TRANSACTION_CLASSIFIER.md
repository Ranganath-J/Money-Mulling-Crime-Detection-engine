# Model Card: Transaction Classifier (`TransactionClassifier`, v2.0.0)

## 1. Overview & Intended Use
- **Model Type:** `XGBClassifier` (selected over Logistic Regression and Random Forest by validation PR-AUC) wrapped with `StandardScaler` and validation-set **Platt Scaling** (`ProbabilityCalibrator`).
- **Artifact:** `ai-service/app/models/artifacts/transaction_classifier.joblib`
- **Registry Entry:** `transaction_classifier` in `ai-service/app/models/artifacts/registry.json`
- **Role:** Estimates transaction-level probability (`0..1`, displayed `0..100`) of suspicious transfer behaviour using immediate transaction attributes and strictly prior sender account context.
- **Safety Boundary:** Academic prototype on synthetic/anonymized data only; outputs are investigative signals for analyst triage (`LOW`/`MEDIUM`/`HIGH`), not standalone proof or payment blocks.

## 2. Training Data & Leakage Controls
- **Dataset:** `v2-seed42-scale1.0` (`seed=42`, `commit=8580594`)
- **Splits:** `train=35,000` (`pos=6,271`), `val=7,500` (`pos=1,378`), `test=7,500` (`pos=1,340`) — disjoint accounts/rings and non-overlapping timestamps.
- **Features (10 causal features):** `amount`, `log_amount`, `hour_of_day`, `day_of_week`, `is_weekend`, `channel_code`, `recent_velocity`, `amount_zscore`, `inflow_outflow_ratio`, `account_age_days`. Empty-history `account_age_days` defaults cleanly to `0`.
- **Class Imbalance:** Handled via `scale_pos_weight = neg / pos`.

## 3. Validation Selection & Held-Out Test Metrics
- **Validation PR-AUC Selection:**
  - `logistic_regression`: PR-AUC `0.5763`, ROC-AUC `0.8586`, Brier `0.1088`
  - `random_forest`: PR-AUC `0.8836`, ROC-AUC `0.9650`, Brier `0.0549`
  - `xgboost` *(selected)*: PR-AUC `0.9057`, ROC-AUC `0.9738`, Brier `0.0481`
- **Held-Out Test (`n=7,500`, `reports/metrics.json` & `reports/confusion_matrices.json`):**
  - Precision: `0.8594` | Recall: `0.7433` | F1: `0.7971`
  - ROC-AUC: `0.9672` | PR-AUC: `0.8935` | FPR: `0.0265`
  - Confusion Matrix: `TN=5997, FP=163, FN=344, TP=996`
  - Calibration: `Brier=0.0505`, `ECE=0.0126` (`score_type="calibrated_probability"`)
  - Distribution: `839` unique presentation scores (`min=0.0, max=0.9999, mean=0.166, std=0.3079`)
  - Latency: `p50=0.765 ms`, `p95=2.095 ms` (`evaluate_all.py` per-sample probe)

## 4. Limitations & Failure Modes
- Single-transaction classifier cannot directly observe multi-hop graph rings (`cycle`, `layered_chain`) beyond immediate sender context; must be paired with `MultiLevelPyGGNN` and `GraphRuleEngine`.
- Recall on obfuscated stealth transfers can drop when single transactions mimic normal P2P/salary amounts.
