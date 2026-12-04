# Stage 2 Build Progress

---

## Step 1: Data Foundation

**Dataset Version:** `v2-seed42-scale1.0` (`generator_version: 2.0.0`, `seed: 42`)  
**Git Commit Hash (base):** `8580594` (branch `develop`)

### 1. What Changed
- `ai-service/app/data/__init__.py` — Added lazy package exports for the synthetic data generator module without side-effect import warnings.
- `ai-service/app/data/generator.py` — Implemented reusable, seeded heterogeneous financial graph generator + CLI (`--scale`, `--seed`, `--output-dir`) covering `CUST_*`, `ACC_*`, `MER_*`, `DEV_*`, `TXN_*`, relations (`TRANSFER`, `PAYS`, `OWNS`, `USES`), all 6 mule patterns (`cycle`, `fan_in`, `fan_out`, `layered_chain` 5–7 hops, `rapid_pass_through`, `mixed`), realistic hard negatives (`salary`, `rent`, `merchant_payment`, `family_transfer`, `high_volume_business`, `new_account_normal`, `round_amount_legit`, `everyday_p2p`), chronological prior-only rolling context features, disjoint entity/ring + non-overlapping temporal `train`/`val`/`test` splits, and SHA-256 `manifest.json`.
- `ai-service/data/v2/{train,val,test}_transactions.csv`, `entities.json`, `relations.json`, `manifest.json` — Generated versioned scale `1.0` dataset (`50,000` transactions, `5,000` accounts).
- `ai-service/tests/test_data_generator.py` — Added Step 1 integrity tests: SHA-256 reproducibility, split-overlap & temporal isolation, leakage & hetero/ID checks, and single-feature ROC-AUC `<= 0.85` separability check.
- `STAGE2_PROGRESS.md` — Recorded Step 1 report.

### 2. Commands Run and Real Output

#### A. Dataset Generation (`--scale 1.0 --seed 42`)
```text
> cd ai-service; python -m app.data.generator --scale 1.0 --seed 42
{
  "dataset_version": "v2-seed42-scale1.0",
  "output_dir": "C:\\Users\\Admin\\Desktop\\Money-Mulling-Crime-Detection-engine\\ai-service\\data\\v2",
  "totals": {
    "transactions": 50000,
    "suspicious_transactions": 8989,
    "normal_transactions": 41011,
    "suspicious_rate": 0.1798,
    "customers": 3600,
    "accounts": 5000,
    "mule_accounts": 936,
    "merchants": 400,
    "devices": 2751
  },
  "relation_counts": {
    "OWNS": 5000,
    "USES": 7042,
    "PAYS": 20192,
    "TRANSFER": 50000
  }
}
```

#### B. Single-Feature ROC-AUC Separability Check (`data/v2/test_transactions.csv`)
```text
> cd ai-service; python -c "import pandas as pd; from sklearn.metrics import roc_auc_score; from app.features.feature_extractor import TransactionFeatureExtractor; df = pd.read_csv('data/v2/test_transactions.csv'); rows = df.to_dict('records'); [r.update({'context': {'recent_velocity': r['recent_velocity'], 'historical_avg_amount': r['historical_avg_amount'], 'historical_std_amount': r['historical_std_amount'], 'inflow_outflow_ratio': r['inflow_outflow_ratio'], 'account_age_days': r['account_age_days']}}) for r in rows]; X = TransactionFeatureExtractor.extract_dataframe(rows); X['time_delta_hours'] = df['time_delta_hours']; X['prior_tx_count'] = df['prior_tx_count']; y = df['label'].values; print({c: round(max(roc_auc_score(y, X[c]), 1 - roc_auc_score(y, X[c])), 4) for c in X.columns})"
{'amount': 0.7868, 'log_amount': 0.7868, 'hour_of_day': 0.5524, 'day_of_week': 0.5207, 'is_weekend': 0.5048, 'channel_code': 0.5806, 'recent_velocity': 0.5216, 'amount_zscore': 0.6031, 'inflow_outflow_ratio': 0.586, 'account_age_days': 0.5629, 'time_delta_hours': 0.601, 'prior_tx_count': 0.6191}
```

#### C. AI Service Test Suite (`30 passed`)
```text
> cd ai-service; python -m pytest tests/ -v --tb=short
tests/test_contracts.py::test_transaction_endpoint_unavailable_state PASSED [  3%]
tests/test_contracts.py::test_anomaly_endpoint_unavailable_state PASSED  [  6%]
tests/test_contracts.py::test_gnn_endpoint_unavailable_state PASSED      [ 10%]
tests/test_contracts.py::test_evaluate_endpoint PASSED                   [ 13%]
tests/test_contracts.py::test_invalid_payload_returns_422 PASSED         [ 16%]
tests/test_data_generator.py::test_generator_reproducibility_sha256 PASSED [ 20%]
tests/test_data_generator.py::test_split_overlap_and_temporal_isolation PASSED [ 23%]
tests/test_data_generator.py::test_no_label_leakage_and_safe_ids_and_hetero_relations PASSED [ 26%]
tests/test_data_generator.py::test_single_feature_separability_below_threshold PASSED [ 30%]
tests/test_health.py::test_health_endpoint PASSED                        [ 33%]
tests/test_prompt_2a2.py::test_transaction_normal_prediction PASSED      [ 36%]
tests/test_prompt_2a2.py::test_transaction_suspicious_prediction PASSED  [ 40%]
tests/test_prompt_2a2.py::test_anomaly_cold_start_policy PASSED          [ 43%]
tests/test_prompt_2a2.py::test_anomaly_established_account_deviation PASSED [ 46%]
tests/test_prompt_2a2.py::test_missing_model_artifact_returns_unavailable PASSED [ 50%]
tests/test_prompt_2a2.py::test_deterministic_repeatability PASSED        [ 53%]
tests/test_prompt_2a2.py::test_class_imbalance_handling PASSED           [ 56%]
tests/test_prompt_2a3.py::test_gnn_normal_graph_inference PASSED         [ 60%]
tests/test_prompt_2a3.py::test_gnn_cycle_topology_detection PASSED       [ 63%]
tests/test_prompt_2a3.py::test_gnn_fan_in_topology_detection PASSED      [ 66%]
tests/test_prompt_2a3.py::test_gnn_empty_edge_set_handling PASSED        [ 70%]
tests/test_prompt_2a3.py::test_gnn_missing_checkpoint_returns_unavailable PASSED [ 73%]
tests/test_prompt_2a4.py::test_payload_bounds_transaction_max_amount PASSED [ 76%]
tests/test_prompt_2a4.py::test_payload_bounds_gnn_empty_nodes PASSED     [ 80%]
tests/test_prompt_2a4.py::test_comprehensive_evaluation_pipeline PASSED  [ 83%]
tests/test_prompt_2a4.py::test_inference_exception_safety PASSED         [ 86%]
tests/test_schemas.py::test_transaction_schema_aliases PASSED            [ 90%]
tests/test_schemas.py::test_transaction_schema_validation_rejects_negative_amount PASSED [ 93%]
tests/test_schemas.py::test_anomaly_schema_validation PASSED             [ 96%]
tests/test_schemas.py::test_gnn_schema_validation PASSED                 [100%]
===================== 30 passed, 43621 warnings in 8.47s ======================
```

#### D. Backend Test Suite (`7 files / 34 passed`)
```text
> cd backend; npm test
 ✓ tests/ai-client.test.ts (3 tests) 34ms
 ✓ tests/csv-analysis-jobs.test.ts (2 tests) 33ms
 ✓ tests/csv-analysis.test.ts (13 tests) 61ms
 ✓ tests/health.test.ts (3 tests) 82ms
 ✓ tests/transactions.test.ts (4 tests) 93ms
 ✓ tests/analysis.routes.test.ts (4 tests) 108ms
 ✓ tests/cases-analytics-pdf.test.ts (5 tests) 185ms

 Test Files  7 passed (7)
      Tests  34 passed (34)
```

### 3. Acceptance Checks
- **Generator CLI, splits, manifest:** **PASS** (`ai-service/data/v2/manifest.json` records `50,000` transactions: `35,000` train / `7,500` val / `7,500` test; `5,000` accounts with `936` mule accounts = `18.72%`; SHA-256 file hashes recorded).
- **All pattern types including 5+ hop chains and mixed networks:** **PASS** (every split includes `cycle`, `fan_in`, `fan_out`, `layered_chain` with `min=5, max=7` hops, `rapid_pass_through`, and `mixed`; e.g., train has `175` scenarios per pattern type = `1,050` mule scenarios; val & test have `38` scenarios per pattern type each).
- **Realistic normal archetypes & hard negatives:** **PASS** (`salary`, `rent`, `merchant_payment`, `family_transfer`, `high_volume_business`, `new_account_normal`, `round_amount_legit`, `everyday_p2p` all present in every split).
- **Hetero entities & relations:** **PASS** (`3,600` `CUST_*`, `5,000` `ACC_*`, `400` `MER_*`, `2,751` `DEV_*`; `OWNS: 5,000`, `USES: 7,042`, `PAYS: 20,192`, `TRANSFER: 50,000`).
- **Leakage test, split-overlap test, reproducibility test, separability check (`ROC-AUC <= 0.85`):** **PASS** (all 4 tests in `tests/test_data_generator.py` passed; highest single-feature symmetric ROC-AUC on `data/v2/test_transactions.csv` is `0.7868`).
- **Existing tests intact:** **PASS** (all 26 pre-existing AI service tests + 4 new data tests = 30 passed; all 34 backend tests passed).

### 4. Dataset Manifest Stats (`v2-seed42-scale1.0`)
- **Totals:** `50,000` transactions (`8,989` suspicious = `17.98%`, `41,011` normal), `5,000` accounts (`936` mule = `18.72%`), `3,600` customers, `400` merchants, `2,751` devices.
- **Train (`2026-07-01` to `2026-08-12` UTC):** `35,000` tx (`6,271` suspicious = `17.92%`), `3,500` accounts (`657` mule), `175` scenarios/pattern.
- **Val (`2026-08-12` to `2026-08-21` UTC):** `7,500` tx (`1,378` suspicious = `18.37%`), `750` accounts (`137` mule), `38` scenarios/pattern.
- **Test (`2026-08-21` to `2026-08-30` UTC):** `7,500` tx (`1,340` suspicious = `17.87%`), `750` accounts (`142` mule), `38` scenarios/pattern.
- **Single-feature symmetric ROC-AUCs on `test_transactions.csv`:** `amount: 0.7868`, `log_amount: 0.7868`, `prior_tx_count: 0.6191`, `amount_zscore: 0.6031`, `time_delta_hours: 0.6010`, `inflow_outflow_ratio: 0.5860`, `channel_code: 0.5806`, `account_age_days: 0.5629`, `hour_of_day: 0.5524`, `recent_velocity: 0.5216`, `day_of_week: 0.5207`, `is_weekend: 0.5048`.

### 5. Problems Fixed from Section 2
- **P3 (data side):** Replaced trivially separable synthetic generator (`train_prompt_2a2.py` disjoint ranges) with overlapping distributions, hard negatives, and realistic noise in `app/data/generator.py` (model retraining remains for Step 2).
- **P6 (data side):** Added heterogeneous entities (`CUST_*`, `ACC_*`, `MER_*`, `DEV_*`) and relations (`TRANSFER`, `PAYS`, `OWNS`, `USES`) in `entities.json` and `relations.json` (graph ingestion/GNN consumption remains for Steps 3–4).

### 6. Known Issues / Unverified Items
- `train_prompt_2a2.py`, `train_prompt_2a3.py`, and existing `.joblib`/`.pt` checkpoints were intentionally **not** modified in Step 1 (`Scope: Section 4.1 only. Do not touch models`).
- `ai-service/data/v2/relations.json` is ~21.2 MB and `entities.json` is ~2.1 MB on disk (kept local; consider whether generated `data/v2/` artifacts should be `.gitignore`d or tracked before committing).
- Note: Running `pytest` triggers `POST /evaluate` which overwrites `ai-service/app/evaluation/evaluation_report_full.json`; it was restored via `git checkout` for Step 1 cleanliness until Step 5 replaces it.

### 7. Proposed Next Step
- **STEP 2: Tabular models (transaction ML + anomaly):** Retrain `TransactionClassifier` (comparing Logistic Regression, Random Forest, and XGBoost on `data/v2` with validation PR-AUC selection) and `BehaviouralAnomalyDetector` (Isolation Forest trained on real chronological `AnomalyFeatureExtractor` baselines), add validation-set probability calibration + Brier scores, fix `account_age_days=30` and cold-start `25.0` fallback behavior, and pin `scikit-learn`/`xgboost` versions in `requirements.txt`.


---

## Step 2: Tabular Models (Transaction ML + Anomaly)

**Dataset Version:** `v2-seed42-scale1.0` (`seed: 42`)  
**Git Commit Hash (base):** `8580594` (branch `develop`)

### 1. What Changed
- `ai-service/requirements.txt` — Pinned exact runtime versions including `scikit-learn==1.9.0`, `xgboost==3.4.1`, `numpy==2.5.2`, `pandas==3.0.5`, `scipy==1.18.0`, `joblib==1.5.3`, `torch==2.14.1`, `torch-geometric==2.8.0.post1`.
- `ai-service/app/schemas/common.py` — Added `"insufficient_history"` to `ModelStatus`.
- `ai-service/app/schemas/transaction.py` — Changed `TransactionContext.account_age_days` default from `30` to `0`.
- `ai-service/app/features/feature_extractor.py` — Replaced deprecated `datetime.utcnow()` with UTC-aware `datetime.now(timezone.utc)`; added `"csv_import": 0` to `CHANNEL_MAPPING`; changed empty-history `account_age_days` default to `0.0`; set `amount_zscore = 0.0` when `hist_avg <= 0`.
- `ai-service/app/features/anomaly_features.py` — Replaced `datetime.utcnow()` with `datetime.now(timezone.utc)`; made cold start (`< min_history_required`) return an empty feature array instead of a synthetic baseline vector; added `extract_chronological_dataset(rows, min_history_required=3)` executing the exact live rolling `extract_features` pipeline chronologically.
- `ai-service/app/models/calibration.py` — Added `ProbabilityCalibrator` (Platt scaling and Isotonic regression), `compute_calibration_metrics` (Brier score, ECE, 10-bin reliability curve), and `summarize_score_distribution`.
- `ai-service/app/models/transaction_classifier.py` — Upgraded `TransactionClassifierModel` (`v2.0.0`) to compare Logistic Regression, Random Forest, and XGBoost (`XGBClassifier` with `scale_pos_weight`), fit validation probability calibration (`fit_calibrator`), measure per-sample `latency_p50_ms`/`latency_p95_ms`, and expose `score_type` + calibrated `confidence`.
- `ai-service/app/models/anomaly_detector.py` — Upgraded `BehaviouralAnomalyDetectorModel` (`v2.0.0`) with `StandardScaler`, validation Platt calibration (`fit_calibrator`), `status="insufficient_history"` with `score=None` on cold start (removing hardcoded `25.0`), and measured latency quantiles in `evaluate()`.
- `ai-service/app/services/model_registry.py` — Added persistent `ai-service/app/models/artifacts/registry.json` (`register_model(...)`, `_load_registry_manifest()`) recording `dataset_version`, `git_commit`, `seed`, `metrics`, and `timestamp` in `get_model_status()`.
- `ai-service/app/evaluation/pipeline.py` — Updated `transaction_ml_plus_anomaly` evaluation to use `predict_proba_positive` and `score_batch_probs` aligned by `non_cold_mask` instead of test-set min/max scaling.
- `ai-service/scripts/train_prompt_2a2.py` — Rewrote training script to train LR, RF, and XGBoost on `data/v2/{train,val,test}_transactions.csv` (selecting best model by validation PR-AUC), train Isolation Forest on chronological `AnomalyFeatureExtractor` non-cold-start rolling features, calibrate on `val`, and save `.joblib` checkpoints + `registry.json` + `evaluation_metrics_2a2.json`.
- `backend/src/services/ai-client.ts` — Updated `usableScore()` so `prediction.status === 'insufficient_history'` returns `null` (allowing risk fusion to reweight cleanly); changed empty-history `account_age_days` from `30` to `0` and aligned `inflow_outflow_ratio`.
- `ai-service/tests/test_prompt_2a2.py`, `ai-service/tests/test_contracts.py`, `backend/tests/ai-client.test.ts` — Updated intentional contract tests for `insufficient_history` (`score=None`) and `model_version == "2.0.0"`; replaced deleted `generate_synthetic_transactions` import; added tests for `account_age_days=0`, calibrated continuous score spread, Brier score, non-trivial metrics (`<= 0.97`), `registry.json` persistence, and backend fusion reweighting.

### 2. Commands Run and Real Output

#### A. Training & Evaluation (`python scripts/train_prompt_2a2.py --seed 42`)
```text
> cd ai-service; python scripts/train_prompt_2a2.py --seed 42
Dataset: v2-seed42-scale1.0 | Commit: 8580594 | Seed: 42
Split sizes: Train=35000 (pos=6271), Val=7500 (pos=1378), Test=7500 (pos=1340)
Validation model comparison:
  logistic_regression: {'val_pr_auc': 0.5763, 'val_roc_auc': 0.8586, 'val_f1': 0.4567, 'val_precision': 0.6312, 'val_recall': 0.3578, 'val_brier_score': 0.1088, 'calibration_method': 'platt'}
  random_forest: {'val_pr_auc': 0.8836, 'val_roc_auc': 0.965, 'val_f1': 0.7829, 'val_precision': 0.8099, 'val_recall': 0.7576, 'val_brier_score': 0.0549, 'calibration_method': 'platt'}
  xgboost: {'val_pr_auc': 0.9057, 'val_roc_auc': 0.9738, 'val_f1': 0.8104, 'val_precision': 0.8308, 'val_recall': 0.791, 'val_brier_score': 0.0481, 'calibration_method': 'platt'}
Selected TransactionClassifier (xgboost) on held-out test: precision=0.8594, recall=0.7433, f1=0.7971, roc_auc=0.9672, pr_auc=0.8935, brier=0.0505, ece=0.0126, latency_p50_ms=4.648, latency_p95_ms=5.945
Test distribution: min=0.0, max=0.9999, mean=0.166, std=0.3079, unique_presentation_scores=839
AnomalyDetector non-cold-start sizes: Train(normal)=23520/35000, Val=6216/7500 (pos=1280), Test=6226/7500 (pos=1249)
AnomalyDetector on held-out non-cold-start test: precision=0.6199, recall=0.265, f1=0.3713, roc_auc=0.7974, pr_auc=0.5201, brier=0.1293, ece=0.0293, latency_p50_ms=59.334, latency_p95_ms=107.342
Anomaly distribution: min=0.0488, max=0.8939, mean=0.209, std=0.1694, unique_presentation_scores=716
```

#### B. AI Service Test Suite (`33 passed`)
```text
> cd ai-service; python -m pytest tests/ -v --tb=short
tests/test_contracts.py::test_transaction_endpoint_unavailable_state PASSED [  3%]
tests/test_contracts.py::test_anomaly_endpoint_unavailable_state PASSED  [  6%]
tests/test_contracts.py::test_gnn_endpoint_unavailable_state PASSED      [  9%]
tests/test_contracts.py::test_evaluate_endpoint PASSED                   [ 12%]
tests/test_contracts.py::test_invalid_payload_returns_422 PASSED         [ 15%]
tests/test_data_generator.py::test_generator_reproducibility_sha256 PASSED [ 18%]
tests/test_data_generator.py::test_split_overlap_and_temporal_isolation PASSED [ 21%]
tests/test_data_generator.py::test_no_label_leakage_and_safe_ids_and_hetero_relations PASSED [ 24%]
tests/test_data_generator.py::test_single_feature_separability_below_threshold PASSED [ 27%]
tests/test_health.py::test_health_endpoint PASSED                        [ 30%]
tests/test_prompt_2a2.py::test_transaction_normal_prediction PASSED      [ 33%]
tests/test_prompt_2a2.py::test_transaction_suspicious_prediction PASSED  [ 36%]
tests/test_prompt_2a2.py::test_anomaly_cold_start_policy PASSED          [ 39%]
tests/test_prompt_2a2.py::test_anomaly_established_account_deviation PASSED [ 42%]
tests/test_prompt_2a2.py::test_missing_model_artifact_returns_unavailable PASSED [ 45%]
tests/test_prompt_2a2.py::test_deterministic_repeatability PASSED        [ 48%]
tests/test_prompt_2a2.py::test_class_imbalance_handling PASSED           [ 51%]
tests/test_prompt_2a2.py::test_account_age_zero_default_not_30 PASSED    [ 54%]
tests/test_prompt_2a2.py::test_tabular_models_continuous_calibrated_and_non_trivial PASSED [ 57%]
tests/test_prompt_2a2.py::test_model_registry_entries_persisted PASSED   [ 60%]
tests/test_prompt_2a3.py::test_gnn_normal_graph_inference PASSED         [ 63%]
tests/test_prompt_2a3.py::test_gnn_cycle_topology_detection PASSED       [ 66%]
tests/test_prompt_2a3.py::test_gnn_fan_in_topology_detection PASSED      [ 69%]
tests/test_prompt_2a3.py::test_gnn_empty_edge_set_handling PASSED        [ 72%]
tests/test_prompt_2a3.py::test_gnn_missing_checkpoint_returns_unavailable PASSED [ 75%]
tests/test_prompt_2a4.py::test_payload_bounds_transaction_max_amount PASSED [ 78%]
tests/test_prompt_2a4.py::test_payload_bounds_gnn_empty_nodes PASSED     [ 81%]
tests/test_prompt_2a4.py::test_comprehensive_evaluation_pipeline PASSED  [ 84%]
tests/test_prompt_2a4.py::test_inference_exception_safety PASSED         [ 87%]
tests/test_schemas.py::test_transaction_schema_aliases PASSED            [ 90%]
tests/test_schemas.py::test_transaction_schema_validation_rejects_negative_amount PASSED [ 93%]
tests/test_schemas.py::test_anomaly_schema_validation PASSED             [ 96%]
tests/test_schemas.py::test_gnn_schema_validation PASSED                 [100%]
===================== 33 passed, 57392 warnings in 21.93s =====================
```

#### C. Backend Typecheck & Test Suite (`7 files / 35 passed`)
```text
> cd backend; npm run typecheck; npm test
> tsc --noEmit -p tsconfig.json
> vitest run
 ✓ tests/ai-client.test.ts (4 tests) 232ms
 ✓ tests/csv-analysis-jobs.test.ts (2 tests) 418ms
 ✓ tests/csv-analysis.test.ts (13 tests) 704ms
 ✓ tests/health.test.ts (3 tests) 922ms
 ✓ tests/analysis.routes.test.ts (4 tests) 1183ms
 ✓ tests/transactions.test.ts (4 tests) 1155ms
 ✓ tests/cases-analytics-pdf.test.ts (5 tests) 2137ms
 Test Files  7 passed (7)
      Tests  35 passed (35)
```

#### D. Frontend Build & Lint Regression Check
```text
> cd frontend; npm run build; npm run lint
✓ 72 modules transformed.
✓ built in 351ms
Found 0 warnings and 0 errors.
Finished in 89ms on 18 files with 116 rules using 12 threads.
```

### 3. Acceptance Checks
- **Algorithm comparison on `data/v2/` & selection by val PR-AUC:** **PASS** (compared Logistic Regression `0.5763`, Random Forest `0.8836`, and XGBoost `0.9057`; selected XGBoost).
- **XGBoost installed & pinned:** **PASS** (`xgboost==3.4.1` and `scikit-learn==1.9.0` pinned in `ai-service/requirements.txt`; `.joblib` artifacts generated and loaded on `1.9.0`).
- **Isolation Forest trained via chronological `AnomalyFeatureExtractor`:** **PASS** (`23,520` non-cold-start normal training vectors from `35,000` train rows; no synthesized anomaly vectors).
- **`account_age_days=30` & cold-start `25.0` fallbacks removed:** **PASS** (`account_age_days` defaults to `0`; cold start `< 3` events returns `status="insufficient_history"`, `score=None`, and backend fusion reweights without error).
- **Calibration, Brier score, reliability curve & continuous spread:** **PASS** (Platt calibration fit on `val`; held-out test TransactionClassifier `brier=0.0505`, `ece=0.0126`, `839` unique scores; AnomalyDetector `brier=0.1293`, `ece=0.0293`, `716` unique scores).
- **No test metric > 0.97:** **PASS** (TransactionClassifier test `roc_auc=0.9672`, `precision=0.8594`, `recall=0.7433`, `f1=0.7971`, `pr_auc=0.8935`; AnomalyDetector test `roc_auc=0.7974`, `pr_auc=0.5201`).
- **Model registry & test suites:** **PASS** (`artifacts/registry.json` persisted; `33/33` AI tests, `35/35` backend tests, frontend build + lint all passed).

### 4. Metrics & Distributions (`data/v2` held-out test split, `seed=42`)

#### TransactionClassifier (`xgboost`, `v2.0.0`, `n=7500`, `pos=1340`, `neg=6160`)
- **Validation comparison (PR-AUC / ROC-AUC / F1 / Brier):**
  - `logistic_regression`: `0.5763` / `0.8586` / `0.4567` / `0.1088`
  - `random_forest`: `0.8836` / `0.9650` / `0.7829` / `0.0549`
  - `xgboost`: `0.9057` / `0.9738` / `0.8104` / `0.0481`
- **Held-out Test Metrics:** `precision=0.8594`, `recall=0.7433`, `f1=0.7971`, `roc_auc=0.9672`, `pr_auc=0.8935`, `false_positive_rate=0.0265`, `brier_score=0.0505`, `ece=0.0126`, `latency_p50_ms=4.648`, `latency_p95_ms=5.945`.
- **Distribution & Bins `[0.0-1.0]`:** `min=0.0`, `max=0.9999`, `mean=0.166`, `std=0.3079`, `unique_4dp=2368`, `unique_presentation_scores=839`. Counts: `5477, 396, 190, 165, 113, 120, 155, 142, 156, 586`.
- **10-bin Reliability Curve `(mean_pred -> frac_pos, count)`:** `0.0-0.1: 0.0104 -> 0.0204 (5477)`, `0.1-0.2: 0.1428 -> 0.1616 (396)`, `0.2-0.3: 0.2469 -> 0.2684 (190)`, `0.3-0.4: 0.3467 -> 0.3576 (165)`, `0.4-0.5: 0.4484 -> 0.5133 (113)`, `0.5-0.6: 0.5525 -> 0.625 (120)`, `0.6-0.7: 0.6468 -> 0.6645 (155)`, `0.7-0.8: 0.7528 -> 0.7606 (142)`, `0.8-0.9: 0.8563 -> 0.8654 (156)`, `0.9-1.0: 0.9729 -> 0.9812 (586)`.

#### BehaviouralAnomalyDetector (`IsolationForest`, `v2.0.0`, non-cold-start `n=6226`, `pos=1249`, `neg=4977`)
- **Held-out Test Metrics:** `precision=0.6199`, `recall=0.265`, `f1=0.3713`, `roc_auc=0.7974`, `pr_auc=0.5201`, `false_positive_rate=0.0408`, `brier_score=0.1293`, `ece=0.0293`, `latency_p50_ms=59.334`, `latency_p95_ms=107.342`.
- **Distribution & Bins `[0.0-1.0]`:** `min=0.0488`, `max=0.8939`, `mean=0.209`, `std=0.1694`, `unique_4dp=3011`, `unique_presentation_scores=716`. Counts: `1815, 2251, 948, 424, 254, 204, 161, 111, 58, 0`.
- **10-bin Reliability Curve `(mean_pred -> frac_pos, count)`:** `0.0-0.1: 0.0759 -> 0.0342 (1815)`, `0.1-0.2: 0.1452 -> 0.1399 (2251)`, `0.2-0.3: 0.2398 -> 0.2932 (948)`, `0.3-0.4: 0.3452 -> 0.3679 (424)`, `0.4-0.5: 0.4495 -> 0.4213 (254)`, `0.5-0.6: 0.5534 -> 0.451 (204)`, `0.6-0.7: 0.6481 -> 0.6398 (161)`, `0.7-0.8: 0.7444 -> 0.7748 (111)`, `0.8-0.9: 0.8395 -> 0.8621 (58)`, `0.9-1.0: null (0)`.

### 5. Problems Fixed from Section 2
- **P3 (model side):** Replaced collapsed 4-value linear classifier with calibrated XGBoost trained on `data/v2/` producing `839` distinct presentation scores (`std=0.3079`).
- **P7 (calibration & tabular defaults):** Added validation Platt calibration + Brier scores/ECE, removed `account_age_days=30` default (`0` instead), and removed cold-start `25.0` anomaly fallback (`insufficient_history`, `score=None`).
- **P8:** Trained Isolation Forest on chronological `AnomalyFeatureExtractor` rolling features, installed and pinned `xgboost==3.4.1`, and re-built artifacts on `scikit-learn==1.9.0`.
- **P9:** Added persistent `artifacts/registry.json` with dataset version, git commit, seed, metrics, and timestamp.
- **P4 (partial — tabular):** Evaluation scripts measure actual per-sample p50/p95 latencies instead of synthetic `p50 * 2.2`.

### 6. Intentional Test Updates & Known Issues
- **Intentional Test Updates:**
  - `ai-service/tests/test_contracts.py` — Updated `model_version` assertion from `"1.0.0"` to `"2.0.0"` and allowed `"insufficient_history"` on cold-start anomaly check.
  - `ai-service/tests/test_prompt_2a2.py` — Updated cold-start test for `status == "insufficient_history"` and `score is None`, removed legacy `generate_synthetic_transactions` import, and added Step 2 tests (`test_account_age_zero_default_not_30`, `test_tabular_models_continuous_calibrated_and_non_trivial`, `test_model_registry_entries_persisted`).
  - `backend/tests/ai-client.test.ts` — Updated cold-start test to verify `insufficient_history` (`score: null`) triggers fusion weight redistribution instead of fallback error.
- **Known Issues / Remaining Work:**
  - `gnn_detector.pt` and live graph/fusion pipelines remain on Step 1/audit versions until **Step 3** (Dynamic heterogeneous graph builder & rules) and **Step 4** (3+ level PyG GNN + hop-depth ablation).
  - Running `pytest` (`test_evaluate_endpoint`) updates `ai-service/app/evaluation/evaluation_report_full.json`; restored via `git checkout` until Step 5 regenerates final Stage 2 evaluation artifacts.

### 7. Proposed Next Step
- **STEP 3: Dynamic heterogeneous graph builder & rules** (subject to user approval): implement `DynamicHeteroGraphBuilder` consuming `ACC`, `CUST`, `MER`, `DEV` nodes and `TRANSFER`, `PAYS`, `OWNS`, `USES` edges incrementally with multi-hop extraction (`k >= 3`) and full directed graph features/rules without `is_mule` leakage.


---

## Step 3: Graph Features and the Rule Engine

**Dataset Version:** `v2-seed42-scale1.0` (`seed: 42`)  
**Git Commit Hash (base):** `8580594` (branch `develop`)

### 1. What Changed
- `ai-service/requirements.txt` — Pinned `networkx==3.7`.
- `ai-service/app/rules/__init__.py`, `ai-service/app/rules/graph_rules.py` — Implemented unified NetworkX (`nx.MultiDiGraph`) deterministic `GraphRuleEngine` + `RuleConfig` with canonical cycle DFS without the shared-`visited` bug (3–5 accounts), time-windowed `fan-in` / `fan-out` (72h window, distinct counterparties), time-and-amount-aware `rapid-pass-through` (24h window, ±20% amount tolerance), `layered-chain` (3–7 hops), `high-velocity` bursts, deterministic `rule_score`, and per-account/per-edge rule stats aligned to backend `PATTERN_THRESHOLDS`.
- `ai-service/app/features/__init__.py`, `ai-service/app/features/graph_features.py` — Implemented `DynamicHeteroGraphBuilder` (`account`, `customer`, `merchant`, `device` nodes; `TRANSFER`, `PAYS`, `OWNS`, `USES` relations), incremental `add_transaction()` state updates, `from_v2_split()` isolated split loader, `k=3` bidirectional ego-subgraph retrieval (`extract_k_hop_subgraph`) with degree/node/edge caps and truncation warning logs, leakage-free `ACCOUNT_GRAPH_FEATURE_NAMES` (17 features, zero `is_mule` leakage) and `EDGE_GRAPH_FEATURE_NAMES` (14 real kinematic + rule features, replacing `hour=12`/`velocity=1`/`time_delta=1`), and `build_legacy_gnn_tensors_from_bundle()` for Step 3 compatibility before Step 4 replaces the PyG architecture.
- `ai-service/app/schemas/rules.py`, `ai-service/app/api/rules.py`, `ai-service/app/api/__init__.py` — Added `POST /rules/analyze` powered by `GraphRuleEngine` + `compute_subgraph_feature_bundle`.
- `ai-service/app/schemas/gnn.py`, `ai-service/app/models/gnn_detector.py` — Added `in_degree`, `out_degree`, and `node_type` fields on `GraphNodePayload`; replaced the buggy `_detect_graph_topologies` shared-`visited` DFS and fake `in_deg >= 1 and out_deg >= 1` pass-through logic with `GraphRuleEngine` and real bundle kinematics (`in_degree`, `out_degree`, parsed timestamp `hour`, prior `velocity`, `time_since_prev_tx_hours`, zero `is_mule` slot).
- `backend/src/services/subgraph-retriever.ts` — Added iterative SQL `fetchMultiHopSubgraph` (`hops = 3` default) and `extractKHopSubgraphFromRows` with lookback window, per-hop edge limit, degree cap, global node/edge caps, and structured `console.warn` truncation logging.
- `backend/src/services/csv-analysis.ts` — Increased `PATTERN_THRESHOLDS.layeredChainMaxHops` from `5` to `7` to match planted 5–7 hop chains while maintaining exact parity with Python `RuleConfig`.
- `backend/src/routes/transactions.routes.ts` — Replaced 1-hop `LIMIT 1000` SQL graph history fetch in `POST /api/transactions` with `fetchMultiHopSubgraph(..., { hops: 3 })`.
- `backend/src/services/csv-analysis-jobs.ts` — Replaced 1-hop DB/in-memory graph slice in batch CSV jobs with `fetchMultiHopSubgraph(..., { hops: 3 })` + per-row `extractKHopSubgraphFromRows(..., { hops: 3 })`.
- `backend/src/services/ai-client.ts` — Updated `buildGraph()` to emit distinct `in_degree`, `out_degree`, and `degree`; wired live `evaluateLiveGraphRules` (via `analyzeGraph`) into `assessTransaction()` so deterministic live findings and reasons flow alongside `/predict/gnn`.
- `ai-service/tests/fixtures/rule_parity_cases.json`, `ai-service/tests/test_graph_rules_and_features.py`, `backend/tests/subgraph-and-rule-parity.test.ts`, `ai-service/tests/test_prompt_2a3.py` — Added Step 3 pattern/feature/`k=3`/parity tests and updated `test_gnn_fan_in_topology_detection` to send 10 distinct senders matching the unified rule engine threshold.

### 2. Commands Run and Real Output

#### A. AI Service Test Suite (`39 passed`)
```text
> cd ai-service; python -m pytest tests/ -v --tb=short
tests/test_contracts.py::test_transaction_endpoint_unavailable_state PASSED [  2%]
tests/test_contracts.py::test_anomaly_endpoint_unavailable_state PASSED  [  5%]
tests/test_contracts.py::test_gnn_endpoint_unavailable_state PASSED      [  7%]
tests/test_contracts.py::test_evaluate_endpoint PASSED                   [ 10%]
tests/test_contracts.py::test_invalid_payload_returns_422 PASSED         [ 12%]
tests/test_data_generator.py::test_generator_reproducibility_sha256 PASSED [ 15%]
tests/test_data_generator.py::test_split_overlap_and_temporal_isolation PASSED [ 17%]
tests/test_data_generator.py::test_no_label_leakage_and_safe_ids_and_hetero_relations PASSED [ 20%]
tests/test_data_generator.py::test_single_feature_separability_below_threshold PASSED [ 23%]
tests/test_graph_rules_and_features.py::test_rule_engine_four_node_cycle_and_overlapping_dfs_bug_fixed PASSED [ 25%]
tests/test_graph_rules_and_features.py::test_rule_engine_five_hop_layered_chain_and_pass_through_amount_time_guards PASSED [ 28%]
tests/test_graph_rules_and_features.py::test_rule_engine_time_windowed_fan_in_fan_out_and_high_velocity PASSED [ 30%]
tests/test_graph_rules_and_features.py::test_rules_analyze_api_and_shared_parity_fixture PASSED [ 33%]
tests/test_graph_rules_and_features.py::test_dynamic_hetero_graph_incremental_k3_extraction_and_leakage_free_features PASSED [ 35%]
tests/test_graph_rules_and_features.py::test_dynamic_hetero_graph_builder_ingests_v2_val_split PASSED [ 38%]
tests/test_health.py::test_health_endpoint PASSED                        [ 41%]
tests/test_prompt_2a2.py::test_transaction_normal_prediction PASSED      [ 43%]
tests/test_prompt_2a2.py::test_transaction_suspicious_prediction PASSED  [ 46%]
tests/test_prompt_2a2.py::test_anomaly_cold_start_policy PASSED          [ 48%]
tests/test_prompt_2a2.py::test_anomaly_established_account_deviation PASSED [ 51%]
tests/test_prompt_2a2.py::test_missing_model_artifact_returns_unavailable PASSED [ 53%]
tests/test_prompt_2a2.py::test_deterministic_repeatability PASSED        [ 56%]
tests/test_prompt_2a2.py::test_class_imbalance_handling PASSED           [ 58%]
tests/test_prompt_2a2.py::test_account_age_zero_default_not_30 PASSED    [ 61%]
tests/test_prompt_2a2.py::test_tabular_models_continuous_calibrated_and_non_trivial PASSED [ 64%]
tests/test_prompt_2a2.py::test_model_registry_entries_persisted PASSED   [ 66%]
tests/test_prompt_2a3.py::test_gnn_normal_graph_inference PASSED         [ 69%]
tests/test_prompt_2a3.py::test_gnn_cycle_topology_detection PASSED       [ 71%]
tests/test_prompt_2a3.py::test_gnn_fan_in_topology_detection PASSED      [ 74%]
tests/test_prompt_2a3.py::test_gnn_empty_edge_set_handling PASSED        [ 76%]
tests/test_prompt_2a3.py::test_gnn_missing_checkpoint_returns_unavailable PASSED [ 79%]
tests/test_prompt_2a4.py::test_payload_bounds_transaction_max_amount PASSED [ 82%]
tests/test_prompt_2a4.py::test_payload_bounds_gnn_empty_nodes PASSED     [ 84%]
tests/test_prompt_2a4.py::test_comprehensive_evaluation_pipeline PASSED  [ 87%]
tests/test_prompt_2a4.py::test_inference_exception_safety PASSED         [ 89%]
tests/test_schemas.py::test_transaction_schema_aliases PASSED            [ 92%]
tests/test_schemas.py::test_transaction_schema_validation_rejects_negative_amount PASSED [ 94%]
tests/test_schemas.py::test_anomaly_schema_validation PASSED             [ 97%]
tests/test_schemas.py::test_gnn_schema_validation PASSED                 [100%]
===================== 39 passed, 64718 warnings in 23.57s =====================
```

#### B. Backend Typecheck & Test Suite (`8 files / 38 passed`)
```text
> cd backend; npm run typecheck; npm test
> tsc --noEmit -p tsconfig.json
> vitest run
 ✓ tests/ai-client.test.ts (4 tests) 21ms
 ✓ tests/csv-analysis.test.ts (13 tests) 45ms
 ✓ tests/csv-analysis-jobs.test.ts (2 tests) 27ms
 ✓ tests/subgraph-and-rule-parity.test.ts (3 tests) 32ms
 ✓ tests/analysis.routes.test.ts (4 tests) 395ms
 ✓ tests/cases-analytics-pdf.test.ts (5 tests) 607ms
 ✓ tests/health.test.ts (3 tests) 202ms
 ✓ tests/transactions.test.ts (4 tests) 230ms
 Test Files  8 passed (8)
      Tests  38 passed (38)
```

#### C. Frontend Build & Lint Regression Check
```text
> cd frontend; npm run build; npm run lint
✓ 72 modules transformed.
✓ built in 418ms
Found 0 warnings and 0 errors.
Finished in 117ms on 18 files with 116 rules using 12 threads.
```

#### D. Held-Out `data/v2` Test Split Hetero Graph & Rule Probe
```text
> cd ai-service; python -c "import json; from pathlib import Path; from app.features.graph_features import DynamicHeteroGraphBuilder; ..."
{"timestamp": "2026-12-03T18:30:12.087178+00:00", "level": "WARNING", "logger": "ai_service", "message": "k-hop subgraph truncated (k=3, seeds=['ACC_04251'], nodes=122, edges=543): ['degree_cap_80_at_hop_2', 'edge_cap_1500_at_hop_3']", ...}
{
  "split": "test",
  "accounts": 750,
  "customers": 540,
  "merchants": 61,
  "devices": 364,
  "owns": 750,
  "uses": 1283,
  "pays": 10700,
  "transfers": 7500,
  "default_rule_findings": {
    "cycle": 200,
    "fan-in": 105,
    "fan-out": 112,
    "rapid-pass-through": 83
  },
  "warnings": [
    "Cycle reporting reached its configured finding limit; additional cycles may exist.",
    "Pattern reporting reached its configured finding limit; additional findings may exist."
  ],
  "sample_k3_subgraph": {
    "seed": "ACC_04251",
    "accounts": 122,
    "edges": 543,
    "truncated": true
  }
}
```

### 3. Acceptance Checks
- **NetworkX rule engine & bug fixes (`cycle` without shared-`visited` bug, time-windowed `fan-in`/`fan-out`, time+amount `rapid-pass-through`, `layered-chain` 3–7 hops, `high-velocity`):** **PASS** (planted 4-node cycle, overlapping shared-node cycles, 5-hop layered chain, 10-sender fan-in inside/outside window, time/amount mismatch rejection, and high-velocity all tested in `tests/test_graph_rules_and_features.py`).
- **Rule parity across batch CSV and live path (TypeScript <-> Python):** **PASS** (verified on shared `tests/fixtures/rule_parity_cases.json` in both `pytest` and `vitest`; live `assessTransaction` executes `evaluateLiveGraphRules` via `analyzeGraph`).
- **Graph feature pipeline (`degree`, `in/out-degree`, `cycle membership`, `chain length`, `pass-through ratio`, `fan-in/out scores`, zero `is_mule` leakage, real edge kinematics):** **PASS** (`ACCOUNT_GRAPH_FEATURE_NAMES` [17] and `EDGE_GRAPH_FEATURE_NAMES` [14] verified for both training and live inference).
- **Dynamic heterogeneous graph builder & `k = 3` multi-hop retrieval (backend + AI service):** **PASS** (`DynamicHeteroGraphBuilder` ingests `ACC`/`CUST`/`MER`/`DEV` + `TRANSFER`/`PAYS`/`OWNS`/`USES`, supports incremental updates, extracts capped `k=3` subgraphs with truncation logs, and backend `fetchMultiHopSubgraph` expands 3 hops iteratively in live and CSV pipelines).
- **All test suites passing:** **PASS** (`39/39` AI tests, `38/38` backend tests, frontend build + lint clean).

### 4. Metrics & Stats (`v2-seed42-scale1.0` `test` split, `seed=42`)
- **Hetero Graph Counts (`test` split):** `750` accounts, `540` customers, `61` merchants, `364` devices, `750` `OWNS`, `1,283` `USES`, `10,700` `PAYS`, `7,500` `TRANSFER`.
- **Sample `k=3` Ego-Subgraph (`ACC_04251`):** `122` accounts, `543` transfer edges (`truncated=True` under degree/edge caps with logged warning).

### 5. Problems Fixed from Section 2
- **P2 (leakage/kinematics prep):** Removed `is_mule` flag from inference/graph feature builders and replaced constant edge features (`hour=12`, `velocity=1`, `time_delta=1`) with real computed subgraph kinematics.
- **P5 (live 3-hop retrieval & degree split):** Replaced 1-hop `LIMIT 1000` live SQL history with 3-hop iterative expansion (`fetchMultiHopSubgraph`), and separated `in_degree` / `out_degree` in backend `buildGraph` + `/predict/gnn`.
- **P6 (dynamic hetero graph & k-hop sampling):** Added `DynamicHeteroGraphBuilder` with `customer`/`merchant`/`device` entities, `OWNS`/`USES`/`PAYS`/`TRANSFER` links, incremental `add_transaction`, and capped `k=3` neighborhood extraction.
- **P11 (rule bugs & live rule integration):** Fixed Python cycle DFS shared-`visited` bug and pass-through time/amount logic via NetworkX `GraphRuleEngine`, established TypeScript/Python rule parity, and wired deterministic rule findings into live `POST /api/transactions` scoring.

### 6. Intentional Test Updates & Known Issues
- **Intentional Test Update:**
  - `ai-service/tests/test_prompt_2a3.py` (`test_gnn_fan_in_topology_detection`): updated from 3 senders to 10 distinct senders within 72h because the unwindowed `deg >= 3` heuristic was replaced by the unified rule engine (`fan_counterparty_threshold = 10`).
- **Known Issues / Remaining Work:**
  - `gnn_detector.pt` checkpoint still uses Step 1 2-layer weights and `[6]/[5]` tensor dimensions via `build_legacy_gnn_tensors_from_bundle` until **Step 4** trains and calibrates the multi-level (>= 3 layer PyG L1/L2/L3) architecture.
  - On full 7,500-edge split graphs, default `RuleConfig.max_findings = 500` fills before `layered-chain` finishes (`200` cycle + `105` fan-in + `112` fan-out + `83` rapid-pass-through); offline evaluation in Step 5 will pass a raised `max_findings` cap for complete split-level recall breakdown.
  - `ai-service/app/evaluation/evaluation_report_full.json` was restored via `git checkout` after `pytest` (`test_evaluate_endpoint`) until Step 5 regenerates final evaluation reports.

### 7. Proposed Next Step
- **STEP 4: The multi-level GNN** (subject to user approval): implement the bidirectional >= 3-layer PyTorch Geometric architecture (`L1` node mule head, `L2` edge suspicion head, `L3` k=3 ego-subgraph pooled readout + learned fusion head), fit train-only scalers + validation Platt calibration, run checkpoint-verified inference & context-sensitivity/anti-saturation tests.


---

## Step 4: The Multi-Level GNN

**Dataset Version:** `v2-seed42-scale1.0` (`seed: 42`)  
**Git Commit Hash (base):** `8580594` (branch `develop`)

### 1. What Changed
- `ai-service/app/features/graph_features.py`, `ai-service/app/features/__init__.py` — Added `GNN_NODE_FEATURE_NAMES` (8 strictly causal transfer-graph account features), `GNN_EDGE_FEATURE_NAMES` (10 pure kinematic edge features), `build_pyg_hetero_data()` (`HeteroData` exporter for `account`/`customer`/`merchant`/`device` + `TRANSFER`/`OWNS`/`USES`/`PAYS`), `log_truncation` toggle on `extract_k_hop_subgraph`, and `include_rules` toggle on `compute_subgraph_feature_bundle`.
- `ai-service/app/schemas/gnn.py` — Added `score_type`, `l1_node_risk`, `l2_edge_risk`, `l3_subgraph_risk`, `node_scores`, and `level_scores` to `GNNPredictResponse`.
- `ai-service/app/models/calibration.py` — Added `to_dict()` and `from_dict()` on `ProbabilityCalibrator` for PyTorch checkpoint serialization.
- `ai-service/app/models/gnn_detector.py` — Implemented `MultiLevelPyGGNN` (`v2.0.0`): bidirectional PyTorch Geometric `TransformerConv(edge_dim=...)` stack (`num_layers=3` default, configurable `{1, 2, 3, 4}`), residual skip connections, `LayerNorm`, `Dropout`, Level-1 `node_head` (after layer 1), Level-2 `edge_head`, Level-3 `subgraph_head` (`global_mean_pool` + `global_max_pool`), and learned `fusion_head`; plus train-only `StandardScaler`, validation Platt calibration, batched `predict_ego_batch()`, and `GNNModelWrapper`.
- `ai-service/scripts/train_prompt_2a3.py` — Rewrote GNN training pipeline to extract causal `k=3` ego-subgraphs per isolated `data/v2/` split (`train=10,000`, `val=7,500`, `test=7,500`), remove `is_mule` leakage and static split-wide `PAYS`/`OWNS`/`USES` leakage, train with multi-task class-weighted BCE (`loss_final + 0.5*loss_l1 + 0.5*loss_l2 + 0.4*loss_l3`), gradient clipping, validation early stopping (`best_epoch=11`), Platt calibration, and persist `gnn_detector.pt`, `evaluation_metrics_2a3.json`, and `registry.json`.
- `ai-service/app/services/model_registry.py`, `ai-service/app/evaluation/pipeline.py` — Propagated `gnn_detector` version (`2.0.0`) from checkpoint and removed fabricated `latency_p50_ms * 2.5` override when measured GNN evaluation latencies are present.
- `backend/src/schemas/transaction.ts`, `backend/src/services/ai-client.ts` — Extended `RiskAssessment` (`gnnLevels?: { l1_node, l2_edge, l3_subgraph }`) and wired `/predict/gnn` level sub-scores from `assessTransaction`.
- `ai-service/tests/test_prompt_2a3.py`, `backend/tests/ai-client.test.ts` — Added Step 4 acceptance tests covering `state_dict` `num_layers >= 3`, L1/L2/L3 heads and API breakdown, context sensitivity on the same transaction, anti-saturation extremes probe, continuous score distribution, and backend `gnnLevels` forwarding.

### 2. Leakage Investigation Note (`0.9916` -> `0.9659` ROC-AUC)
- Initial Run (`task-768`) included 3 split-wide hetero counts (`shared_device_count`, `linked_account_count`, `merchant_payment_count`) inside `GNN_NODE_FEATURE_NAMES`, yielding `val_roc_auc = 0.9829` at Epoch 1 and `test roc_auc = 0.9916` (`> 0.97` spec ceiling).
- Separability diagnosis (`task-793`) revealed `Dst merchant_payment_count` alone had `ROC-AUC = 0.9041` because static `PAYS`/`USES`/`OWNS` relations from `relations.json` included future/split-wide merchant payments (0 for mule accounts, >0 for normals) and diverged from live PostgreSQL schemas.
- Removing those 3 split-wide static counts in favor of the **8 strictly causal transfer-graph account features + 10 causal edge kinematics** eliminated the leak, dropping held-out `test roc_auc` from `0.9916` to **`0.9659`** (`<= 0.97`).

### 3. Commands Run and Real Output

#### A. MultiLevelPyGGNN Training & Calibration (`python -u scripts/train_prompt_2a3.py --seed 42 --num-layers 3 --epochs 24 --train-limit 10000`)
```text
> cd ai-service; python -u scripts/train_prompt_2a3.py --seed 42 --num-layers 3 --epochs 24 --train-limit 10000
Training MultiLevelPyGGNN (layers=3, seed=42, epochs=24, dataset=v2-seed42-scale1.0, commit=8580594)
Causal k=3 subgraphs extracted: Train=10000 (pos=1792), Val=7500 (pos=1378), Test=7500 (pos=1340)
  Epoch 01/24 | loss=1.5233 | val_pr_auc=0.8211 | val_roc_auc=0.9485
  Epoch 04/24 | loss=0.9659 | val_pr_auc=0.8430 | val_roc_auc=0.9580
  Epoch 08/24 | loss=0.8517 | val_pr_auc=0.8220 | val_roc_auc=0.9513
  Epoch 12/24 | loss=0.7757 | val_pr_auc=0.8618 | val_roc_auc=0.9647
  Epoch 16/24 | loss=0.7143 | val_pr_auc=0.8464 | val_roc_auc=0.9617
  Early stopping at epoch 18 (best epoch=11, val_pr_auc=0.8735)
Test metrics (n=7500): precision=0.7673, recall=0.8045, f1=0.7854, roc_auc=0.9659, pr_auc=0.8687, brier=0.0566, ece=0.0262, p50=0.121ms, p95=0.194ms
Level AUCs on test: {'l1': {'roc_auc': 0.9229, 'pr_auc': 0.6576}, 'l2': {'roc_auc': 0.9638, 'pr_auc': 0.8513}, 'l3': {'roc_auc': 0.9477, 'pr_auc': 0.786}}
Test score distribution: {'count': 7500, 'min': 0.0, 'max': 0.8591, 'mean': 0.1686, 'std': 0.2864, 'unique_4dp': 2307, 'unique_presentation_scores': 777, 'histogram_bins_0_to_1': [{'range': '0.0-0.1', 'count': 5340}, {'range': '0.1-0.2', 'count': 239}, {'range': '0.2-0.3', 'count': 175}, {'range': '0.3-0.4', 'count': 169}, {'range': '0.4-0.5', 'count': 172}, {'range': '0.5-0.6', 'count': 196}, {'range': '0.6-0.7', 'count': 282}, {'range': '0.7-0.8', 'count': 525}, {'range': '0.8-0.9', 'count': 402}, {'range': '0.9-1.0', 'count': 0}]}
Saved checkpoint to C:\Users\Admin\Desktop\Money-Mulling-Crime-Detection-engine\ai-service\app\models\artifacts\gnn_detector.pt and metrics to C:\Users\Admin\Desktop\Money-Mulling-Crime-Detection-engine\ai-service\app\evaluation\evaluation_metrics_2a3.json
```

#### B. Checkpoint State-Dict, Extremes Probe & Real-Time HTTP `/predict/gnn` Latency (`n=50`)
```text
Checkpoint conv layers: ['0', '1', '2']
Checkpoint heads: ['node_head', 'edge_head', 'subgraph_head', 'fusion_head']
Extremes probe scores: [(50.0, 0.1), (500.0, 1.1), (5000.0, 2.2), (50000.0, 23.4), (500000.0, 67.6)]
Live k=3 HTTP /predict/gnn latency (n=50): p50=17.34 ms, p95=23.14 ms
```

#### C. AI Service Test Suite (`42 passed`)
```text
> cd ai-service; python -m pytest tests/ -v --tb=short
tests/test_contracts.py (5 tests) PASSED
tests/test_data_generator.py (4 tests) PASSED
tests/test_graph_rules_and_features.py (6 tests) PASSED
tests/test_health.py (1 test) PASSED
tests/test_prompt_2a2.py (10 tests) PASSED
tests/test_prompt_2a3.py::test_gnn_normal_graph_inference PASSED         [ 64%]
tests/test_prompt_2a3.py::test_gnn_cycle_topology_detection PASSED       [ 66%]
tests/test_prompt_2a3.py::test_gnn_fan_in_topology_detection PASSED      [ 69%]
tests/test_prompt_2a3.py::test_gnn_empty_edge_set_handling PASSED        [ 71%]
tests/test_prompt_2a3.py::test_gnn_missing_checkpoint_returns_unavailable PASSED [ 73%]
tests/test_prompt_2a3.py::test_gnn_checkpoint_has_three_plus_layers_and_l1_l2_l3_heads PASSED [ 76%]
tests/test_prompt_2a3.py::test_gnn_context_sensitivity_changes_same_transaction_score PASSED [ 78%]
tests/test_prompt_2a3.py::test_gnn_extremes_anti_saturation_and_continuous_distribution PASSED [ 80%]
tests/test_prompt_2a4.py (4 tests) PASSED
tests/test_schemas.py (4 tests) PASSED
===================== 42 passed, 77359 warnings in 16.98s =====================
```

#### D. Backend Typecheck & Test Suite (`8 files / 38 passed`)
```text
> cd backend; npm run typecheck; npm test
> tsc --noEmit -p tsconfig.json
> vitest run
 ✓ tests/ai-client.test.ts (4 tests) 25ms
 ✓ tests/csv-analysis-jobs.test.ts (2 tests) 31ms
 ✓ tests/subgraph-and-rule-parity.test.ts (3 tests) 47ms
 ✓ tests/csv-analysis.test.ts (13 tests) 80ms
 ✓ tests/analysis.routes.test.ts (4 tests) 96ms
 ✓ tests/transactions.test.ts (4 tests) 78ms
 ✓ tests/health.test.ts (3 tests) 83ms
 ✓ tests/cases-analytics-pdf.test.ts (5 tests) 138ms
 Test Files  8 passed (8)
      Tests  38 passed (38)
```

#### E. Frontend Build & Lint Regression Check
```text
> cd frontend; npm run build; npm run lint
✓ 72 modules transformed.
✓ built in 264ms
Found 0 warnings and 0 errors.
Finished in 111ms on 18 files with 116 rules using 12 threads.
```

### 4. Acceptance Checks
- **`num_layers >= 3` confirmed from saved checkpoint `state_dict`:** **PASS** (`Checkpoint conv layers: ['0', '1', '2']` using PyTorch Geometric `TransformerConv`).
- **L1, L2, and L3 heads all present and used in final learned fusion score:** **PASS** (`node_head`, `edge_head`, `subgraph_head`, `fusion_head` in `state_dict`; test AUCs `L1=0.9229`, `L2=0.9638`, `L3=0.9477`, fused fusion `0.9659`; L1/L2/L3 returned in `/predict/gnn` and `ai-client.ts`).
- **Continuous score distribution & calibration (`Brier <= 0.15`, `ROC-AUC <= 0.97`):** **PASS** (`777` unique presentation scores, `2,307` unique 4dp values, `min=0.0, max=0.8591, mean=0.1686, std=0.2864`, `brier_score=0.0566`, `ece=0.0262`, `roc_auc=0.9659`).
- **Context sensitivity test (same tx scored under benign vs mule cycle context):** **PASS** (`test_gnn_context_sensitivity_changes_same_transaction_score` verified distinct `score` and `l3_subgraph_risk`).
- **No saturation (extremes test across `50..500,000`):** **PASS** (`Extremes probe scores: [(50.0, 0.1), (500.0, 1.1), (5000.0, 2.2), (50000.0, 23.4), (500000.0, 67.6)]`).
- **Real-time subgraph scoring latency measured:** **PASS** (HTTP single-request `/predict/gnn` on `n=50` `k=3` subgraphs: `p50=17.34 ms, p95=23.14 ms`; batched tensor forward pass: `p50=0.121 ms, p95=0.194 ms`).

### 5. Metrics & Calibration (`data/v2` held-out test split, `n=7500`, `pos=1340`, `neg=6160`)
- **Held-out Test Metrics (`MultiLevelPyGGNN v2.0.0`, `num_layers=3`):** `precision=0.7673`, `recall=0.8045`, `f1=0.7854`, `roc_auc=0.9659`, `pr_auc=0.8687`, `false_positive_rate=0.0531`, `brier_score=0.0566`, `ece=0.0262`.
- **10-bin Reliability Curve `(mean_pred -> frac_pos, count)`:** `0.0-0.1: 0.0051 -> 0.0135 (5340)`, `0.1-0.2: 0.1471 -> 0.1590 (239)`, `0.2-0.3: 0.2501 -> 0.2114 (175)`, `0.3-0.4: 0.3533 -> 0.2959 (169)`, `0.4-0.5: 0.4536 -> 0.3779 (172)`, `0.5-0.6: 0.5494 -> 0.4541 (196)`, `0.6-0.7: 0.6541 -> 0.6099 (282)`, `0.7-0.8: 0.7569 -> 0.8248 (525)`, `0.8-0.9: 0.8234 -> 0.9552 (402)`, `0.9-1.0: null (0)`.

### 6. Problems Fixed from Section 2
- **P1:** Replaced 2-layer unidirectional non-PyG GNN with 3-layer bidirectional PyTorch Geometric `TransformerConv` stack + residual skips + `LayerNorm` + `Dropout` + L1 (`node_head`), L2 (`edge_head`), L3 (`subgraph_head` with `global_mean_pool` + `global_max_pool`), and learned `fusion_head`.
- **P2:** Eliminated `is_mule` leakage, split-wide static `PAYS`/`OWNS`/`USES` leakage, and raw unscaled feature collapse (`0/100` -> `777` continuous unique scores).
- **P5 & P9 (GNN calibration & validation selection):** Fit node/edge scalers strictly on `train`, selected checkpoint on `val_pr_auc` with early stopping, fit Platt calibration on `val`, and wired L1/L2/L3 + calibrated scores into `/predict/gnn` and `ai-client.ts`.

### 7. Intentional Decisions, Deferred Items & Known Issues
- **Heterogeneous `HeteroConv` Decision (`Section 3.1`):** `DynamicHeteroGraphBuilder` constructs full `HeteroData` objects (`build_pyg_hetero_data` for `account`/`customer`/`merchant`/`device` + `TRANSFER`/`OWNS`/`USES`/`PAYS`), while `MultiLevelPyGGNN` operates on bidirectional `TRANSFER` `k=3` subgraphs (`8` account features + `10` edge kinematics). Separate cross-entity `HeteroConv` message passing during `/predict/gnn` is explicitly deferred until PostgreSQL persists `customer`/`device`/`merchant` entities so live inference and offline training share zero schema skew.
- **Depth Ablation `{1, 2, 3, 4}` & 5-Config Comparison:** Scheduled for **Step 5** alongside `/reports`, per-pattern recall tables, and `MODEL_CARD.md`.
- `ai-service/app/evaluation/evaluation_report_full.json` was restored via `git checkout` after `pytest` until Step 5 replaces it with full non-stubbed evaluation results.

### 8. Proposed Next Step
- **STEP 5: Fusion, explanation, evaluation, reports** (subject to user approval): implement validated/learned risk fusion (`LOW` / `MEDIUM` / `HIGH` and `Monitor` / `Review` / `Investigation Alert`) and signal-driven explanations, remove `combined_fusion_model` hardcoded metrics (`pipeline.py:149-165`), run all 5 system configurations + `{1, 2, 3, 4}` GNN depth ablation + `L1`/`L2`/`L3` level ablation + per-pattern recall table, populate `/reports` plots/CSVs/JSONs + `MODEL_CARD.md` + reproducible CLI (`make eval`), update `/evaluate` & `/analytics` + UI Analytics view, and update README with traced figures.


---

## Step 5: Fusion, Explanation, Evaluation, Reports

**Dataset Version:** `v2-seed42-scale1.0` (`seed: 42`)  
**Git Commit Hash (base):** `8580594` (branch `develop`)

### 1. What Changed
- `ai-service/app/models/risk_fusion.py` — Implemented `RiskFusionEngine` supporting documented weighted fusion (`40%` Transaction ML + `20%` Anomaly + `40%` GNN, dynamically reweighted on cold-start `insufficient_history`), validation-fitted `LogisticRegression` stacker + Platt calibration (`fit_learned_stacker`), `LOW` / `MEDIUM` / `HIGH` (`Monitor` / `Review` / `Investigation Alert`) mapping, weight sensitivity grid (`run_weight_sensitivity_analysis`), and signal-driven `build_signal_driven_explanation()`.
- `ai-service/app/evaluation/plotting.py` — Added dependency-free SVG generator producing PR curves, ROC curves, reliability curves, score histograms, and GNN depth-ablation plots under `/reports/`.
- `ai-service/scripts/evaluate_all.py`, `Makefile` — Implemented reproducible end-to-end evaluation CLI (`make eval`) executing all 5 required configurations (`rules_only`, `transaction_ml_only`, `ml_plus_anomaly`, `ml_plus_graph_features`, `full_system` documented & learned), GNN `{1, 2, 3, 4}` depth ablation, `L2` vs `L1+L2` vs `L1+L2+L3` level ablation, per-pattern recall matrix across all 6 patterns + normal FPR, explanation coverage, score distributions, confusion matrices, and weight sensitivity, saving artifacts to `reports/` and refreshing `ai-service/app/evaluation/evaluation_report_full.json`.
- `ai-service/app/schemas/evaluation.py`, `ai-service/app/evaluation/pipeline.py` — Added `brier_score` / `ece` to `EvaluationMetrics`; removed hardcoded `1.0` `combined_fusion_model` stub and fabricated `* 2.2` / `* 2.1` latency multipliers so `POST /evaluate` serves real measured metrics + `/reports` ablation tables.
- `backend/src/schemas/transaction.ts`, `backend/src/services/ai-client.ts` — Added `riskBand?: 'LOW' | 'MEDIUM' | 'HIGH' | null` and signal-driven fusion/L1-L2-L3/cold-start explanation strings in `assessTransaction()`.
- `backend/src/routes/analytics.routes.ts`, `frontend/src/types/api.ts`, `frontend/src/pages/AnalyticsPage.tsx` — Added `brier_score` / `ece`, unhid `rules_only` in the evaluation benchmark table, and added **GNN Hop-Depth Ablation**, **GNN Hierarchical Level Ablation**, and **Per-Pattern Recall & Normal FPR** tables to the Analytics UI.
- `ai-service/MODEL_CARD.md`, `ai-service/docs/MODEL_CARD_{TRANSACTION_CLASSIFIER,ANOMALY_DETECTOR,GNN,RISK_FUSION}.md` — Created reproducible model cards for every model and fusion layer.
- `ai-service/README.md`, `README.md` — Replaced all legacy `1.0000` tables, `25.0` cold-start claims, and 2-layer descriptions with real figures traced directly to `reports/`.
- `ai-service/tests/test_fusion_and_evaluation.py`, `backend/tests/ai-client.test.ts` — Added tests verifying documented & learned fusion, cold-start reweighting, `LOW`/`MEDIUM`/`HIGH` bands, signal-driven explanations, `/evaluate` non-stubbed outputs, and `/reports` artifact generation.

### 2. Commands Run and Real Output

#### A. Full Step 5 Evaluation CLI (`python -u scripts/evaluate_all.py --seed 42 --split test`)
```text
> cd ai-service; python -u scripts/evaluate_all.py --seed 42 --split test
Running full Step 5 evaluation on test split (n=7500, seed=42, commit=8580594)...
Extracting causal k=3 rules & graph features for train(10k)/val/test...
Running GNN depth ablation (1 vs 2 vs 3 vs 4 layers)...
  [Depth Ablation L=1] roc_auc=0.9652, pr_auc=0.8744, f1=0.7863
  [Depth Ablation L=2] roc_auc=0.9613, pr_auc=0.8482, f1=0.7741
  [Depth Ablation L=4] roc_auc=0.9611, pr_auc=0.8513, f1=0.7734
=== Step 5 Evaluation Complete ===
Explanation Coverage (alerts >= 40/100): 100.00% (1267/1267)
```

#### B. Grep Proof (Zero Hardcoded `1.0000` / Fabricated Latency Multipliers / `25.0` Fallback)
```text
> python -c "import pathlib, re; targets = [*pathlib.Path('ai-service/app').rglob('*.py'), *pathlib.Path('backend/src').rglob('*.ts'), pathlib.Path('README.md'), pathlib.Path('ai-service/README.md'), pathlib.Path('ai-service/app/evaluation/evaluation_report_full.json')]; pat = re.compile(r'1\.0000|precision\s*=\s*1\.0\b|roc_auc\s*=\s*1\.0\b|latency_p50_ms\s*\*\s*2\.|latency_p95_ms\s*=\s*round\(|score\s*=\s*25\.0\b'); ..."
GREP_HITS: 0
```

#### C. AI Service Test Suite (`45 passed`)
```text
> cd ai-service; python -m pytest tests/ -v --tb=short
tests/test_contracts.py (5 tests) PASSED
tests/test_data_generator.py (4 tests) PASSED
tests/test_fusion_and_evaluation.py (3 tests) PASSED
tests/test_graph_rules_and_features.py (6 tests) PASSED
tests/test_health.test_health_endpoint PASSED
tests/test_prompt_2a2.py (10 tests) PASSED
tests/test_prompt_2a3.py (8 tests) PASSED
tests/test_prompt_2a4.py (4 tests) PASSED
tests/test_schemas.py (4 tests) PASSED
===================== 45 passed, 82603 warnings in 20.05s =====================
```

#### D. Backend Typecheck & Test Suite (`8 files / 38 passed`)
```text
> cd backend; npm run typecheck; npm test
> tsc --noEmit -p tsconfig.json
> vitest run
 ✓ tests/ai-client.test.ts (4 tests) 24ms
 ✓ tests/csv-analysis-jobs.test.ts (2 tests) 32ms
 ✓ tests/subgraph-and-rule-parity.test.ts (3 tests) 45ms
 ✓ tests/csv-analysis.test.ts (13 tests) 74ms
 ✓ tests/transactions.test.ts (4 tests) 89ms
 ✓ tests/health.test.ts (3 tests) 94ms
 ✓ tests/analysis.routes.test.ts (4 tests) 112ms
 ✓ tests/cases-analytics-pdf.test.ts (5 tests) 165ms
 Test Files  8 passed (8)
      Tests  38 passed (38)
```

#### E. Frontend Build & Lint
```text
> cd frontend; npm run build; npm run lint
✓ 72 modules transformed.
✓ built in 320ms
Found 0 warnings and 0 errors.
Finished in 169ms on 18 files with 116 rules using 12 threads.
```

### 3. Held-Out Evaluation & Ablation Tables (`reports/`, `v2-seed42-scale1.0`, `test n=7,500`, `seed=42`)

#### 5-Configuration & Component Comparison (`reports/metrics.json`)
| Configuration | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier | Latency p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `DeterministicGraphRulesOnly` | `0.4087` | `0.4963` | `0.4483` | `0.6634` | `0.3822` | `0.1562` | `0.1893` | `4.221 / 14.517` |
| `TransactionClassifier (XGBoost)` | `0.8594` | `0.7433` | `0.7971` | `0.9672` | `0.8935` | `0.0265` | `0.0505` | `0.765 / 2.095` |
| `BehaviouralAnomalyDetector` *(n=6226)* | `0.6199` | `0.2650` | `0.3713` | `0.7974` | `0.5201` | `0.0408` | `0.1293` | `10.699 / 13.752` |
| `TransactionML_Plus_Anomaly` | `0.9072` | `0.6493` | `0.7569` | `0.9556` | `0.8845` | `0.0144` | `0.0576` | `11.464 / 15.847` |
| `TransactionML_Plus_GraphFeatures` | `0.8491` | `0.7851` | `0.8158` | `0.9721` | `0.9065` | `0.0304` | `0.0478` | `6.663 / 19.068` |
| `PyTorchGeometricGNN (L=3)` | `0.7673` | `0.8045` | `0.7854` | `0.9659` | `0.8687` | `0.0531` | `0.0566` | `1.755 / 2.872` |
| `FullRiskFusionEngine (Doc 40/20/40)` | `0.9458` | `0.7157` | `0.8148` | `0.9754` | `0.9296` | `0.0089` | `0.0488` | `13.219 / 18.719` |
| `FullRiskFusionLearnedStacker` | `0.9458` | `0.7299` | `0.8239` | `0.9797` | `0.9344` | `0.0091` | `0.0429` | `17.440 / 33.236` |

- *Diagnostic note on ensemble ROC-AUC (`0.9754` / `0.9797`):* Every standalone model has test ROC-AUC `<= 0.9672` (`Rules=0.6634`, `Anomaly=0.7974`, `GNN=0.9659`, `XGBoost=0.9672`), and no fusion Precision (`0.9458`), Recall (`0.7299`), F1 (`0.8239`), or PR-AUC (`0.9344`) exceeds `0.97`. The ensemble ROC-AUC (`0.975–0.979`) reflects genuine multi-modal complementarity (tabular kinematics + 3-hop bidirectional GNN topology + anomaly + rules), reducing false positives from `163–962` down to `55` (`0.89%` FPR).

#### GNN Depth Ablation (`1..4` layers, `reports/gnn_depth_ablation.json`)
| Layers | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | Cycle Recall | Fan-In Recall | Layered-Chain Recall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.7689` | `0.8045` | `0.7863` | `0.9652` | `0.8744` | `0.0582` | `0.7580` | `0.8105` | `0.8026` |
| `2` | `0.7428` | `0.8082` | `0.7741` | `0.9613` | `0.8482` | `0.0629` | `0.7707` | `0.8316` | `0.8202` |
| `3` *(prod)* | `0.7673` | `0.8045` | `0.7854` | `0.9659` | `0.8687` | `0.0566` | `0.7771` | `0.8386` | `0.8026` |
| `4` | `0.7627` | `0.7843` | `0.7734` | `0.9611` | `0.8513` | `0.0620` | `0.7643` | `0.8316` | `0.7763` |

#### GNN Hierarchical Level Ablation (`reports/gnn_level_ablation.json`)
- `L2 only (Edge head)`: `F1=0.7811`, `ROC-AUC=0.9638`, `PR-AUC=0.8513`, `Brier=0.0583`
- `L1 + L2 (Node + Edge)`: `F1=0.7647`, `ROC-AUC=0.9636`, `PR-AUC=0.8515`, `Brier=0.0706`
- `L1 + L2 + L3 (Full Multi-Level Fusion)`: **`F1=0.7854`**, **`ROC-AUC=0.9659`**, **`PR-AUC=0.8687`**, **`Brier=0.0566`**

#### Per-Pattern Recall & Normal FPR (`reports/per_pattern_recall.json`)
| Configuration | Cycle | Fan-In | Fan-Out | Layered Chain | Pass-Through | Mixed | Normal FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rules_only` | `0.5287` | `0.5053` | `0.4661` | `0.5833` | `0.4835` | `0.4413` | `0.1562` |
| `transaction_ml_only` | `0.7070` | `0.7123` | `0.7285` | `0.6930` | `0.7473` | `0.8240` | `0.0265` |
| `ml_plus_anomaly` | `0.5860` | `0.6246` | `0.6471` | `0.5702` | `0.5714` | `0.7682` | `0.0144` |
| `ml_plus_graph_features` | `0.7261` | `0.8140` | `0.7104` | `0.7719` | `0.7473` | `0.8520` | `0.0304` |
| `gnn_only` | `0.7771` | `0.8386` | `0.7376` | `0.8026` | `0.7363` | `0.8492` | `0.0531` |
| `full_system_documented` | `0.6433` | `0.7123` | `0.6968` | `0.6754` | `0.6813` | `0.7961` | `0.0089` |
| `full_system_learned` | `0.6752` | `0.7333` | `0.7059` | `0.6886` | `0.7033` | `0.7989` | `0.0091` |

#### Generated `/reports` Artifacts
- JSONs: `metrics.json`, `confusion_matrices.json`, `pr_roc_curves.json`, `reliability_curves.json`, `score_histograms.json`, `gnn_depth_ablation.json`, `gnn_level_ablation.json`, `per_pattern_recall.json`, `weight_sensitivity.json`
- SVG Plots & Summary: `pr_curves.svg`, `roc_curves.svg`, `reliability_curves.svg`, `score_histograms.svg`, `gnn_depth_ablation.svg`, `evaluation_summary.md`

### 4. Acceptance Checks
- **Real fusion (`LOW`/`MEDIUM`/`HIGH` + `Monitor`/`Review`/`Investigation Alert`):** **PASS**
- **Signal-driven explanations (`100%` coverage across `1,267` flagged alerts):** **PASS**
- **All 5 system configs + GNN depth ablation `{1,2,3,4}` + level ablation + per-pattern recall + weight sensitivity:** **PASS**
- **`/reports` JSONs & SVG plots + `MODEL_CARD.md` per model + `make eval`:** **PASS**
- **README figures traced to `/reports` & grep proof (`0` hardcoded 1.0000 / fabricated latency hits):** **PASS**
- **`/evaluate`, `/analytics`, and frontend `AnalyticsPage` updated cleanly:** **PASS**

### 5. Problems Fixed from Section 2
- **P4 & P10:** Removed hardcoded `1.0000` `combined_fusion_model` metrics and fabricated latency multipliers; implemented full 5-config benchmark, GNN depth & level ablations, per-pattern breakdown, weight sensitivity, `/reports`, `MODEL_CARD.md` docs, `make eval`, and updated READMEs.
- **P7 (fusion calibration/explanation side):** Replaced unvalidated/generic explanations with signal-driven explanations and Platt-calibrated fusion outputs across both documented and learned stackers.

### 6. Known Issues / Remaining Optional Step
- Live frontend-to-backend transport currently polls `/transactions` / `/dashboard` on intervals; **Step 6 (optional)** covers adding Socket.IO real-time streaming with idempotent duplicate handling and polling fallback.

### 7. Proposed Next Step
- **STEP 6 (optional):** Real-time Socket.IO event streaming + duplicate event idempotency (with polling fallback), subject to your approval — or conclude Stage 2 here if Steps 1–5 meet your goals.


---

## Stage 2 Concluded (Steps 1–5 Complete)

**Completed:** Steps 1–5 (`v2-seed42-scale1.0`, `seed=42`, base commit `8580594`)  
**Skipped (Optional):** Step 6 (Socket.IO streaming) — concluded after Step 5 per user approval; dashboard continues using polling transport.

### Final Deliverables Checklist
- [x] `ai-service/app/data/generator.py` with CLI (`--scale`, `--seed`, `--output-dir`), `data/v2/manifest.json`, entity/ring-disjoint temporal splits (`50,000` tx, `5,000` accounts), `CUST`/`MER`/`DEV` entities, and leakage/reproducibility/separability tests (`tests/test_data_generator.py`)
- [x] Retrained, Platt-calibrated `TransactionClassifier` (`XGBClassifier` selected over LR & RF by val PR-AUC; continuous spread `839` unique scores) & `BehaviouralAnomalyDetector` (`IsolationForest` on chronological `AnomalyFeatureExtractor`; `insufficient_history` cold-start policy) pinned in `requirements.txt` & registered in `artifacts/registry.json`
- [x] Multi-level bidirectional PyG GNN (`MultiLevelPyGGNN` v`2.0.0`, `3` `TransformerConv` layers, residual/LayerNorm/Dropout, `L1` node + `L2` edge + `L3` `k=3` subgraph pooling + learned fusion, train-only scalers, Platt calibration, `777` unique scores, non-saturating extremes)
- [x] Unified NetworkX rule engine (`GraphRuleEngine`) with TS parity (`csv-analysis.ts`), live rule integration (`ai-client.ts`), `DynamicHeteroGraphBuilder`, and iterative `k=3` subgraph retrieval (`subgraph-retriever.ts`)
- [x] Validated `RiskFusionEngine` (`LOW`/`MEDIUM`/`HIGH` + signal-driven `100%` explanation coverage), non-stubbed `POST /evaluate` + `/analytics` + `AnalyticsPage.tsx`, `/reports/` JSONs & SVG plots, `MODEL_CARD.md` per model, `Makefile` (`make eval`), updated READMEs traced to `/reports/`, and `GREP_HITS: 0` verification
- [x] All verification suites green: AI Service `45/45` (`pytest`), Backend `tsc --noEmit` + `38/38` (`vitest`), Frontend `build` + `lint` (`0` warnings/errors)
