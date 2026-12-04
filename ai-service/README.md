# AI Service: Financial Crime & Money Muling Detection Engine

Multi-model ML, Behavioural Anomaly, NetworkX Rule Engine, and Multi-Level PyTorch Geometric GNN service powering real-time and batch CSV financial-crime investigation.

All benchmark claims in this document trace directly to reproducible artifacts under `../reports/` (`dataset=v2-seed42-scale1.0`, `seed=42`, `commit=8580594`).

---

## 1. System Architecture & Models

```
┌───────────────────────────────────────────────────────────────────────────────────┐
│                                 FASTAPI AI SERVICE                                │
│                                                                                   │
│  [GET /health]             [POST /predict/transaction]  [POST /rules/analyze]     │
│  Model registry & meta     Calibrated XGBoost ML        NetworkX MultiDiGraph     │
│                                                                                   │
│  [POST /predict/anomaly]   [POST /predict/gnn]          [POST /evaluate]          │
│  Isolation Forest          3-Layer Bidirectional PyG    Comparative Benchmarks    │
│  (rolling history;         TransformerConv (L1/L2/L3    & Ablation Telemetry      │
│   insufficient_history)     + learned fusion)                                     │
└───────────────────────────────────────────────────────────────────────────────────┘
```

### Models & Rule Engine Implemented
1. **Transaction Classifier (`TransactionClassifier`, `v2.0.0`):**
   - Compares Logistic Regression, Random Forest, and **XGBoost** (`XGBClassifier` with `scale_pos_weight`) on `data/v2/`; selected **XGBoost** by validation PR-AUC (`0.9057`).
   - Validation-set Platt calibration (`ProbabilityCalibrator`, `brier_score=0.0505`).
   - Empty-history `account_age_days` defaults to `0` (never `30`).
   - See [Model Card](docs/MODEL_CARD_TRANSACTION_CLASSIFIER.md).

2. **Behavioural Anomaly Detector (`BehaviouralAnomalyDetector`, `v2.0.0`):**
   - Unsupervised **Isolation Forest** fitted on strictly chronological non-cold-start normal rolling features from `AnomalyFeatureExtractor` + validation Platt calibration (`brier_score=0.1293`).
   - **Cold-Start Policy (`< 3` prior events):** Never fabricates scores; returns `status="insufficient_history"`, `score=None`, letting fusion rebalance weights cleanly.
   - See [Model Card](docs/MODEL_CARD_ANOMALY_DETECTOR.md).

3. **Multi-Level PyG GNN (`MultiLevelPyGGNN`, `v2.0.0`):**
   - Built with **PyTorch Geometric** (`3` bidirectional `TransformerConv(edge_dim=...)` layers with residual skips, `LayerNorm`, `Dropout(0.15)`).
   - Supervises and returns all three hierarchical levels plus learned fusion (`L1` 1-hop node mule head, `L2` edge suspicion head, `L3` `k=3` subgraph pooled readout via `global_mean_pool` + `global_max_pool`), scaled on `train` only and Platt calibrated on `val`.
   - Consumes causal `k=3` neighborhoods without `is_mule` leakage or constant edge placeholders.
   - See [Model Card](docs/MODEL_CARD_GNN.md).

4. **NetworkX Rule Engine & Risk Fusion (`GraphRuleEngine` + `FullRiskFusionEngine`, `v2.0.0`):**
   - `GraphRuleEngine` detects simple cycles (`3..5` accounts without shared-`visited` bugs), time-windowed `fan-in` / `fan-out`, time+amount `rapid-pass-through`, `layered-chain` (`3..7` hops), and `high-velocity` bursts with TypeScript parity (`backend/src/services/csv-analysis.ts`).
   - Fusion outputs `LOW` / `MEDIUM` / `HIGH` bands (`Monitor` / `Review` / `Investigation Alert`) with signal-driven explanations (`100%` explanation coverage on flagged test alerts).
   - See [Model Card](docs/MODEL_CARD_RISK_FUSION.md).

---

## 2. Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | System health check, model registry versions, dataset & seed metadata |
| `POST` | `/predict/transaction` | Calibrated XGBoost transaction risk scoring + feature attribution |
| `POST` | `/predict/anomaly` | Chronological rolling Isolation Forest (`insufficient_history` if `<3` events) |
| `POST` | `/predict/gnn` | Multi-level `L1`/`L2`/`L3` bidirectional PyG GNN scoring on `k=3` subgraphs |
| `POST` | `/rules/analyze` | Deterministic NetworkX graph rule analysis + structural features |
| `POST` | `/evaluate` | Comparative benchmark metrics, depth/level ablations, and per-pattern recall |

---

## 3. Measured Held-Out Evaluation Metrics

Executed by `python -u scripts/evaluate_all.py --seed 42 --split test` (`data/v2/test_transactions.csv`, `n=7,500`, `pos=1,340`, `neg=6,160`; Anomaly evaluated on `6,226` non-cold-start rows). Source files: [`reports/metrics.json`](../reports/metrics.json), [`reports/gnn_depth_ablation.json`](../reports/gnn_depth_ablation.json), [`reports/gnn_level_ablation.json`](../reports/gnn_level_ablation.json).

| Configuration | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier | Latency p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Rules Only (NetworkX, thr=10)** | 0.4087 | 0.4963 | 0.4483 | 0.6634 | 0.3822 | 0.1562 | 0.1893 | 4.221 / 14.517 |
| **Transaction ML (XGBoost)** | 0.8594 | 0.7433 | 0.7971 | 0.9672 | 0.8935 | 0.0265 | 0.0505 | 0.765 / 2.095 |
| **Isolation Forest (non-cold-start)** | 0.6199 | 0.2650 | 0.3713 | 0.7974 | 0.5201 | 0.0408 | 0.1293 | 10.699 / 13.752 |
| **Transaction ML + Anomaly** | 0.9072 | 0.6493 | 0.7569 | 0.9556 | 0.8845 | 0.0144 | 0.0576 | 11.464 / 15.847 |
| **Transaction ML + Graph Features** | 0.8491 | 0.7851 | 0.8158 | 0.9721 | 0.9065 | 0.0304 | 0.0478 | 6.663 / 19.068 |
| **Multi-Level PyG GNN (L=3)** | 0.7673 | 0.8045 | 0.7854 | 0.9659 | 0.8687 | 0.0531 | 0.0566 | 1.755 / 2.872 |
| **Full Risk Fusion (Doc 40/20/40)** | 0.9458 | 0.7157 | 0.8148 | 0.9754 | 0.9296 | 0.0089 | 0.0488 | 13.219 / 18.719 |
| **Full Risk Fusion (Learned Stacker)** | 0.9458 | 0.7299 | 0.8239 | 0.9797 | 0.9344 | 0.0091 | 0.0429 | 17.440 / 33.236 |

### GNN Depth Ablation (`reports/gnn_depth_ablation.json`)
| Layers (hops) | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | Cycle Recall | Fan-In Recall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | 0.7689 | 0.8045 | 0.7863 | 0.9652 | 0.8744 | 0.0582 | 0.7580 | 0.8105 |
| `2` | 0.7428 | 0.8082 | 0.7741 | 0.9613 | 0.8482 | 0.0629 | 0.7707 | 0.8316 |
| `3` *(default)* | 0.7673 | 0.8045 | 0.7854 | 0.9659 | 0.8687 | 0.0566 | 0.7771 | 0.8386 |
| `4` | 0.7627 | 0.7843 | 0.7734 | 0.9611 | 0.8513 | 0.0620 | 0.7643 | 0.8316 |

---

## 4. Setup & Reproducible Training / Evaluation

```bash
cd ai-service
python -m pip install -r requirements.txt

# 1. Generate versioned synthetic graph dataset (50,000 tx, 5,000 accounts)
python -m app.data.generator --scale 1.0 --seed 42

# 2. Train & calibrate Tabular + Anomaly models
python scripts/train_prompt_2a2.py --seed 42

# 3. Train & calibrate 3-layer MultiLevelPyGGNN
python -u scripts/train_prompt_2a3.py --seed 42 --num-layers 3

# 4. Run full 5-config benchmark, ablations, & generate /reports
python -u scripts/evaluate_all.py --seed 42 --split test

# 5. Launch AI Service & run tests
python -m pytest tests/ -v --tb=short
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```
