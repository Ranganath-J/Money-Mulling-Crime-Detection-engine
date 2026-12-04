# Stage 1 Audit Report — Money Muling Crime Detection Engine

**Audit Date:** 2026-12-03  
**Audited Commit:** `8580594` (branch `develop`)  
**Scope:** Read-only code & artifact audit across `backend/`, `ai-service/`, and `frontend/`.  
**Verification Commands Run:**
- `cd ai-service; python -m pytest tests/ -v` → **26 passed** (with 39,557 warnings, including `sklearn` `InconsistentVersionWarning`: artifacts pickled on `1.9.1`, runtime is `1.9.0`).
- `python -W ignore .../scratch/inspect_models.py` → Loaded `transaction_classifier.joblib`, `anomaly_detector.joblib`, and `gnn_detector.pt` directly from `ai-service/app/models/artifacts/` and evaluated score distributions and probe inputs.
- Note: `backend` live HTTP API routes were not modified or re-tested in Stage 1; `backend` TypeScript unit/route tests passed on commit `8580594` (`7 files / 34 tests` in prior verification, not re-run during Stage 1).

---

## A. Phase Completion Matrix

| Phase | Planned Scope | Status | Evidence (File Paths) | Findings & What Is Left |
| :--- | :--- | :--- | :--- | :--- |
| **1. Synthetic data generator + PostgreSQL** | Realistic synthetic generator (ground-truth mule patterns, hard negatives, noise, manifest) + PostgreSQL ledger | **PARTIAL** | [docker-compose.yml](docker-compose.yml), [database.ts](backend/src/config/database.ts#L8-L77), [train_prompt_2a2.py](ai-service/scripts/train_prompt_2a2.py#L22-L98), [train_prompt_2a3.py](ai-service/scripts/train_prompt_2a3.py#L19-L145) | PostgreSQL schema (`transactions`, `transaction_analyses`, `transaction_analysis_rows`, `investigation_cases`, `investigation_case_notes`) is **DONE**. However, the synthetic generators live only inside training scripts: `train_prompt_2a2.py` creates flat independent rows with zero class overlap (`account_age_days` `[5,44]` vs `[60,1199]`), no hard negatives (salaries/merchants/high-volume normals), and no graph structure; `train_prompt_2a3.py` generates 120 tiny (8–25 node) disconnected graphs, lacks mixed networks and depth 5+ chains (`chain_len = min(5, num_nodes)` = max 4 edges/hops), leaks labels into `is_mule` node feature (`train_prompt_2a3.py:125`), and writes no dataset files or manifest. |
| **2. Ingestion + real-time stream** | Transaction & CSV ingestion/validation + Socket.IO real-time stream | **PARTIAL** | [transactions.routes.ts](backend/src/routes/transactions.routes.ts), [analysis.routes.ts](backend/src/routes/analysis.routes.ts), [csv-analysis.ts](backend/src/services/csv-analysis.ts#L99-L248), [csv-analysis-jobs.ts](backend/src/services/csv-analysis-jobs.ts), [DashboardPage.tsx](frontend/src/pages/DashboardPage.tsx#L28) | REST (`POST /api/transactions` with Zod) and multipart CSV batch ingestion/validation/background job processing are **DONE**. **Socket.IO is MISSING**: neither `socket.io` nor `socket.io-client` appears in `backend/package.json` or `frontend/package.json`. Despite `ai-service/README.md:135` claiming *"emits Socket.IO updates to the React dashboard"*, the UI relies on 10-second `setInterval` polling (`DashboardPage.tsx:28`, `AppShell.tsx:86`) and `setTimeout` polling (`NetworkExplorerPage.tsx:104-120`). |
| **3. Behavior feature pipeline** | Leakage-free rolling account behavioral features | **PARTIAL** | [feature_extractor.py](ai-service/app/features/feature_extractor.py), [anomaly_features.py](ai-service/app/features/anomaly_features.py), [ai-client.ts](backend/src/services/ai-client.ts#L131-L157) | `AnomalyFeatureExtractor` enforces `item_dt <= curr_dt` and `backend/src/services/ai-client.ts:131-157` computes sender rolling velocity, mean/std, inflow/outflow ratio, and account age from prior DB transactions (`occurred_at < $2`). **Left:** (1) `train_prompt_2a2.py:164-171` bypasses `AnomalyFeatureExtractor` and fabricates baseline features during training; (2) `ai-client.ts:156` defaults `account_age_days` to `30` when history is empty, pushing new accounts into the synthetic mule age band (`5–44`); (3) `feature_extractor.py:45` falls back to naive `datetime.utcnow()`, risking naive-vs-aware subtraction bugs; (4) `transactions.routes.ts:56` only queries `senderAccountId` history for behavioral context, not `receiverAccountId`. |
| **4. Rule-based mule detector** | Deterministic cycles, fan-in/out, layered chains, rapid pass-through | **PARTIAL** | [csv-analysis.ts](backend/src/services/csv-analysis.ts#L250-L654), [gnn_detector.py](ai-service/app/models/gnn_detector.py#L142-L193) | `analyzeGraph` in `csv-analysis.ts` implements real deterministic detection for 3–5 account cycles, fan-in/out (72h window, `>=10` counterparties), rapid pass-through (24h, `±20%`), 3–5 hop layered chains, and high-velocity bursts. **Left:** (1) `analyzeGraph` only runs on CSV uploads, **not** on live single transactions (`POST /api/transactions`); (2) Python's `_detect_graph_topologies` (`gnn_detector.py:142-193`) duplicates a simplified heuristic (`fan-in`/`fan-out` >=3 with no time window, `rapid-pass-through` for any `in>=1 && out>=1` with no time/amount check, no `layered-chain` detector, and a shared `visited` set bug in cycle DFS); (3) `NetworkX` is not installed or used. |
| **5. Transaction ML + anomaly detector** | Trained LR/RF/XGBoost + Isolation Forest on behavior baselines | **PARTIAL** | [transaction_classifier.py](ai-service/app/models/transaction_classifier.py), [anomaly_detector.py](ai-service/app/models/anomaly_detector.py), [train_prompt_2a2.py](ai-service/scripts/train_prompt_2a2.py) | Real fitted `RandomForestClassifier` and `IsolationForest` `.joblib` artifacts exist and load at startup. **Critical issues:** (1) `TransactionClassifier` collapses to **4 unique test probabilities** (`[0.0, 0.03, 0.06, 1.0]`) because synthetic classes are disjoint; (2) `XGBoost` is not installed/used; (3) zero probability calibration despite schema doc claiming *"if calibrated"* (`transaction.py:69`); (4) `BehaviouralAnomalyDetector` was trained on synthetic approximations rather than rolling `AnomalyFeatureExtractor` baselines, and returns a hardcoded `25.0` cold-start fallback for `<3` prior events (`anomaly_detector.py:72-84`). `evaluate()` hardcodes `latency_p50_ms` and `latency_p95_ms`. |
| **6. Dynamic graph + graph features** | Heterogeneous dynamic graph (account/customer/merchant/device; TRANSFER/PAYS/OWNS/USES) + incremental updates | **PARTIAL** | [ai-client.ts](backend/src/services/ai-client.ts#L49-L82), [gnn.py](ai-service/app/schemas/gnn.py#L7-L36), [gnn_detector.py](ai-service/app/models/gnn_detector.py#L221-L270) | `buildGraph` in `ai-client.ts` builds a per-request homogeneous account-only graph from up to 1,000 SQL rows. **Left:** (1) No `customer`, `merchant`, or `device` nodes and no `PAYS`/`OWNS`/`USES` edges (`merchant_id` and `device_id` in `TransactionPredictRequest` are ignored); (2) no persistent/incremental dynamic graph state or affected-node re-scoring; (3) `gnn_detector.py:228-229` sets both `in_deg` and `out_deg` equal to `n.degree`; (4) `gnn_detector.py:260-264` hardcodes `velocity=1.0`, `time_delta=1.0`, and `hour=12.0` (because Pydantic coerces `timestamp` to `str`, failing `hasattr(e.timestamp, "hour")`). |
| **7. GNN model and score** | Multi-level PyTorch Geometric GNN (>=3 layers, node+edge+subgraph readout, k-hop real-time scoring) | **PARTIAL** | [gnn_detector.py](ai-service/app/models/gnn_detector.py#L20-L140), [train_prompt_2a3.py](ai-service/scripts/train_prompt_2a3.py), [gnn_detector.pt](ai-service/app/models/artifacts/gnn_detector.pt) | `gnn_detector.pt` loads real trained PyTorch weights and executes tensor inference. **Critical issues:** (1) `torch_geometric` is in `requirements.txt` but **never imported**; (2) only **2** message-passing layers (2-hop receptive field, not `>=3`), unidirectional (`src -> dst` only), no residual connections, no Level 3 ego-subgraph pooling, no node-level mule classification head; (3) **completely saturated binary outputs**: all 353 test edges output only **`0.0` (293) or `1.0` (60)** due to unscaled raw amounts + label leakage in node feature `is_mule` during training (`train_prompt_2a3.py:125`); (4) `evaluate()` returns `cached_metrics` from disk when `test_data_cache is None`. |
| **8. Risk fusion + explainability** | Weighted/learned risk fusion + human-readable reasons | **PARTIAL** (Runtime **DONE** / Eval **STUB-OR-FAKE**) | [ai-client.ts](backend/src/services/ai-client.ts#L39-L43), [ai-client.ts](backend/src/services/ai-client.ts#L203-L234), [pipeline.py](ai-service/app/evaluation/pipeline.py#L141-L157) | Runtime fusion in `ai-client.ts` genuinely combines `0.40 * tx + 0.20 * anomaly + 0.40 * gnn` (reweighting when components are `null`) and returns component scores and template reasons (`Monitor`/`Review`/`Investigation Alert` instead of `LOW`/`MEDIUM`/`HIGH`). **STUB-OR-FAKE:** Offline evaluation of `combined_fusion_model` in `pipeline.py:141-157` **hardcodes `precision=1.0, recall=1.0, f1=1.0, roc_auc=1.0, pr_auc=1.0, false_positive_rate=0.0, latency_p50_ms=4.9, latency_p95_ms=9.8`** without running fusion. Rule findings from `csv-analysis.ts` are not fused or validated into weights. |
| **9. Investigation dashboard + cases** | React + D3 dashboard, transaction view, network explorer, cases, PDF export | **DONE** | [App.tsx](frontend/src/App.tsx), [DashboardPage.tsx](frontend/src/pages/DashboardPage.tsx), [TransactionsPage.tsx](frontend/src/pages/TransactionsPage.tsx), [NetworkExplorerPage.tsx](frontend/src/pages/NetworkExplorerPage.tsx), [CasesPage.tsx](frontend/src/pages/CasesPage.tsx), [NetworkGraph.tsx](frontend/src/components/NetworkGraph.tsx), [cases.routes.ts](backend/src/routes/cases.routes.ts), [pdf-report.ts](backend/src/services/pdf-report.ts) | All 5 primary views (Dashboard, Live Transactions, Network Explorer with `d3-force`, Investigation Cases CRUD + notes + verdict + PDF dossier, Analytics) are implemented and PostgreSQL-backed. Minor divergence from planned design: uses HTTP polling instead of Socket.IO and visualizes homogeneous accounts only (capped at 300 nodes / 1,000 edges). |
| **10. Evaluation + comparison + documentation** | Reproducible CLI/API evaluation across 5 configs, depth ablation, pattern breakdown, calibration, `/reports`, model cards | **PARTIAL** (contains **STUB-OR-FAKE**) | [pipeline.py](ai-service/app/evaluation/pipeline.py), [evaluate.py](ai-service/app/api/evaluate.py), [AnalyticsPage.tsx](frontend/src/pages/AnalyticsPage.tsx), [analytics.routes.ts](backend/src/routes/analytics.routes.ts), [ai-service/README.md](ai-service/README.md#L68-L80) | `POST /evaluate` and `/analytics` exist, **but:** (1) `combined_fusion_model` is hardcoded to `1.0` (`STUB-OR-FAKE`); (2) `pipeline.py` omits `rules-only` and `ML + graph features` configs and hardcodes/synthesizes latencies (`p95 = p50 * 2.2`, or `0.0` for cached GNN); (3) `transaction_ml_plus_anomaly` uses batch min-max over `X_test` (test leakage) and `0.65/0.35` weights mismatched from production; (4) no GNN depth ablation, no per-pattern recall table, no calibration/Brier score, no `/reports` plots/confusion matrices, no `MODEL_CARD.md`, and `ai-service/README.md:72-80` reports inflated `1.0000` metrics. |

---

## B. GNN Depth and Level Audit

### 1. GNN Class Used and Exact `forward()` Implementation
- **Class:** Custom `MessagePassingGNN(nn.Module)` in [ai-service/app/models/gnn_detector.py:40-102](ai-service/app/models/gnn_detector.py#L40-L102), paired with `EdgeScoringHead(nn.Module)` at [gnn_detector.py:20-37](ai-service/app/models/gnn_detector.py#L20-L37).
- **Important Note:** Despite `torch-geometric>=2.5.0` appearing in [ai-service/requirements.txt:11](ai-service/requirements.txt#L11), `name = "PyTorchGeometricGNN"` at [gnn_detector.py:109](ai-service/app/models/gnn_detector.py#L109), and docstrings/README claiming *"PyTorch Geometric (PyG)"*, **no `torch_geometric` classes (`GCNConv`, `SAGEConv`, `GATConv`, `TransformerConv`, `Data`, `NeighborLoader`, `k_hop_subgraph`, etc.) are imported or used anywhere in the repository**.
- **Exact `forward()` code** ([ai-service/app/models/gnn_detector.py:70-102](ai-service/app/models/gnn_detector.py#L70-L102)):
```python
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.relu(self.node_encoder(x))
        if edge_index.shape[1] == 0:
            return h, torch.empty((0,), dtype=torch.float32, device=x.device)

        e_emb = F.relu(self.edge_encoder(edge_attr))
        src, dst = edge_index[0], edge_index[1]

        for layer in self.layers:
            msg = h[src] + e_emb
            agg = torch.zeros_like(h)
            agg.index_add_(0, dst, msg)
            update_in = torch.cat([h, agg], dim=-1)
            h = layer(update_in)

        h_src = h[src]
        h_dst = h[dst]
        edge_logits = self.edge_scoring_head(h_src, h_dst, edge_attr)

        return h, edge_logits
```

### 2. Message-Passing Layer Count and Effective Receptive Field
- **Message-passing layer count:** **`2` layers** (`num_layers: int = 2` default at [gnn_detector.py:48](ai-service/app/models/gnn_detector.py#L48); instantiated as `MessagePassingGNN()` with default arguments at [gnn_detector.py:112](ai-service/app/models/gnn_detector.py#L112)). Confirmed in saved checkpoint `gnn_detector.pt` `state_dict`: only `layers.0.*` and `layers.1.*` exist.
- Each layer is `nn.Sequential(Linear(64, 32), ReLU(), LayerNorm(32))` ([gnn_detector.py:55-62](ai-service/app/models/gnn_detector.py#L55-L62)) — there are no residual connections, no attention weights, and aggregation is unidirectional (`src -> dst` via `agg.index_add_(0, dst, msg)` at line 94; destination nodes never send messages back to source nodes).
- **Effective receptive field:** **2 incoming directed hops** (`h_dst` sees 2-hop upstream ancestors along `src -> dst` paths; `h_src` sees 2-hop upstream of `src`; neither sees downstream `dst -> ...` neighbors). It **cannot** observe 3-hop+ cycles (`A->B->C->A` from a single node's 2-hop upstream view) or 5-hop layered chains (`A->B->C->D->E`).

### 3. Verification of the Three Required Analysis Levels
| Level | Required Scope | Status | Evidence & Mechanism | Used in Final Score? |
| :--- | :--- | :--- | :--- | :--- |
| **LEVEL 1: Node / Local (1-hop)** | Account behavior & immediate counterparties | **PARTIAL** | `node_encoder` (`gnn_detector.py:51,84`) encodes 6 node features and `layers[0]` aggregates 1-hop incoming messages (`src -> dst` only). However, there is **no node-level mule classification head/loss**, and at inference `in_deg` and `out_deg` are both overwritten by total `degree`, while `is_new` (`is_mule` in training) is disconnected (`gnn_detector.py:228-230`). | Indirectly only (via `h` passed into layer 2 and `EdgeScoringHead`, not as a node score). |
| **LEVEL 2: Edge / Path (2-hop)** | Transaction relationships, pass-through, short chains | **PARTIAL** | `layers[1]` extends incoming receptive field to 2 hops, and `EdgeScoringHead` (`gnn_detector.py:20-37,100`) concatenates `[h_src, h_dst, edge_attr]` (`32 + 32 + 5 = 69` dims) to output `edge_logits`. However, raw unscaled `edge_attr` (`amount` in dollars) dominates the linear input over the normalized 32-dim `LayerNorm` node embeddings, and at inference `velocity=1.0`, `time_delta=1.0`, `hour=12.0` are hardcoded (`gnn_detector.py:260-264`). | **Yes** — `sigmoid(edge_logits) * 100` for `target_transaction_id` becomes `gnn_detector` score (40% fusion weight in `ai-client.ts:42`). |
| **LEVEL 3: Subgraph / Network (3+ hops)** | Rings, fan-in/out clusters, depth 5+ chains, connected mule communities | **MISSING (Neural) / HEURISTIC ONLY** | There is **no** 3rd+ message-passing layer, **no** subgraph/ego-network pooling readout (`global_mean_pool`/`global_max_pool`/attention pooling), and **no** community embedding. The only 3+ hop awareness in `predict_subgraph` comes from the rule-based `_detect_graph_topologies()` (`gnn_detector.py:142-193`) which populates `detected_topologies` metadata (using oversimplified `in>=3`, `out>=3`, `in>=1 and out>=1` pass-through, and buggy shared-`visited` cycle DFS), **not** the GNN logits. | **No** — `detected_topologies` are attached as string metadata (`ai-client.ts:219`) and **never enter** `finalScore` (`ai-client.ts:203-217`). |

### 4. Hop-Depth Ablation (1 vs 2 vs 3 vs 4 layers)
- **MISSING (`UNVERIFIED` because no ablation script or experiment exists).** Searching the entire repository confirms `num_layers` is never varied or evaluated across `{1, 2, 3, 4}`; only `num_layers=2` was trained in `train_prompt_2a3.py:175`.

### 5. Neighbor Sampling / k-Hop Subgraph Extraction for Real-Time Scoring
- **NOT IMPLEMENTED in PyTorch/AI service; crude SQL truncation in backend.**
  - Inside `ai-service`, `predict_subgraph` runs full-tensor forward pass over whatever `nodes` and `edges` arrive in the HTTP request ([gnn_detector.py:283-288](ai-service/app/models/gnn_detector.py#L283-L288)) — no `NeighborLoader`, no `k_hop_subgraph`, no fanout sampling.
  - Upstream in the backend, `transactions.routes.ts:62-70` and `ai-client.ts:49-82` query SQL `WHERE (sender_account_id = ANY($1) OR receiver_account_id = ANY($1)) AND occurred_at < $2 LIMIT 1000` — which retrieves only **1-hop** incident edges of `(senderAccountId, receiverAccountId)`, NOT a k-hop (2-hop or 3-hop) ego-subgraph! Thus, during live transaction scoring (`POST /api/transactions`), **multi-hop cycles (`A->B->C->A`) and 3+ hop chains cannot even reach the AI service**, because edges between `B->C` are never queried from PostgreSQL!

### 6. Dynamic Heterogeneous Graph vs. Toy Homogeneous Graph
- **Toy homogeneous account-only graph.**
  - Backend `buildGraph` ([ai-client.ts:23-82](backend/src/services/ai-client.ts#L23-L82)) constructs nodes with only `{id, inflow_sum, outflow_sum, degree}` and edges `{transactionId, source, target, amount, timestamp, channel}`.
  - There are **no** `customer`, `merchant`, or `device` nodes and **no** `PAYS`, `OWNS`, or `USES` relations (`merchant_id` and `device_id` on `TransactionPredictRequest` are ignored in both `TransactionFeatureExtractor` and `GNNPredictRequest`).
  - Furthermore, `gnn_detector.py:258-265` drops `channel` completely from `edge_attr`, hardcodes `velocity=1.0`, `time_delta=1.0`, and fails to parse ISO string timestamps (`hour=12.0`).

### 7. Are Learned GNN Embeddings & Scores Actually Fed into Risk Fusion?
- **Scores: YES (with severe distortion). Embeddings: NO.**
  - `ai-client.ts:182-186` calls `POST /predict/gnn`, and `ai-client.ts:206-216` feeds the returned scalar `score` (`0..100`) into `finalScore` with weight `0.4`.
  - Learned node/edge/subgraph embeddings are **not** returned by `POST /predict/gnn` (`GNNPredictResponse` only returns scalar `score`, `edge_scores`, and `detected_topologies`), and the backend fusion is a static fixed-weight formula (`0.4 / 0.2 / 0.4`), not a learned fusion over embeddings.

---

## C. Model Integrity Audit

### 1. Summary Table of Saved Artifacts & Training Reality

| Model | Artifact Path & Presence | Loaded at Inference? | Estimator Class & Params | Calibration Status |
| :--- | :--- | :--- | :--- | :--- |
| **Transaction Classifier** | `ai-service/app/models/artifacts/transaction_classifier.joblib` (189,229 bytes, **Present**) | **Yes** (`model_registry.py:52-58`) | `Pipeline([('scaler', StandardScaler()), ('classifier', RandomForestClassifier(n_estimators=100, max_depth=6, class_weight='balanced', random_state=42))])` (picked over `LogisticRegression` in `train_prompt_2a2.py:155`). Pickled on sklearn `1.9.1`, loaded on `1.9.0`. | **Uncalibrated.** No `CalibratedClassifierCV`, Platt scaling, or isotonic regression; Brier score never computed. Yet `schemas/transaction.py:69` labels `confidence` as `"Model raw probability [0, 1] if calibrated"`. |
| **Behavioral Anomaly Detector** | `ai-service/app/models/artifacts/anomaly_detector.joblib` (1,583,245 bytes, **Present**) | **Yes** (`model_registry.py:66-72`) | `IsolationForest(n_estimators=100, contamination=0.08, random_state=42)`. Pickled on sklearn `1.9.1`, loaded on `1.9.0`. | **Uncalibrated.** Maps `decision_function` linearly via hardcoded constants `clip(((0.30 - raw)/0.50)*100, 0, 100)` (`anomaly_detector.py:45`). Cold-start (`<3` txs) returns hardcoded `25.0` (`anomaly_detector.py:77`). |
| **PyTorch Geometric GNN** | `ai-service/app/models/artifacts/gnn_detector.pt` (37,477 bytes, **Present**) | **Yes** (`model_registry.py:80-87`) | `MessagePassingGNN` (2 custom MLP+LayerNorm layers, `hidden_dim=32`, `EdgeScoringHead`). Weights are trained (not random): e.g. `edge_scoring_head.net.0.weight` shape `(32, 69)`, `std=0.5891`. | **Uncalibrated & Saturated.** Raw logits span `[-255.87, +10997.56]`, forcing `sigmoid(logits)` to saturate completely at `0.0` or `1.0`. |

### 2. Training Data, Splits, Leakage, Labels & Imbalance Audit

1. **Training Data Source & Size:**
   - **Tabular models (`train_prompt_2a2.py:22-98, 105`):** 6,000 synthetic transactions generated in-memory (`seed=42`, 200 accounts, 50 merchants), ~15% suspicious rate (`128 / 900 = 14.2%` positive in test split). No public dataset used; no dataset manifest saved.
   - **Anomaly detector (`train_prompt_2a2.py:160-185`):** Trained on `X_norm_train` (`y_train == 0`) with **synthesized/approximated** baseline columns (`hist_mean = amount * uniform(0.9, 1.1)`, `hours_since = clip(24 / (freq + 0.1), 0.1, 72.0)`), **not** computed via `AnomalyFeatureExtractor` from actual chronological account histories!
   - **GNN (`train_prompt_2a3.py:19-145, 168-170`):** 120 small synthetic graph scenarios (`84` train, `18` val, `18` test), totaling 2,119 edges (`353` suspicious = `16.7%`, `1,766` normal). Test split has `353` edges (`60` positive = `17.0%`, `293` negative).

2. **Train / Val / Test Split & Leakage Findings:**
   - **Tabular (`train_prompt_2a2.py:116-122`):** Temporal 70/15/15 slice (`4200 / 900 / 900`) — **BUT** `accounts = [ACC_0000..ACC_0199]` are shared randomly across all splits (`random.choice(accounts)` at lines 40–41), so it is **not** entity-partitioned, and **val split (`X_val, y_val`) is never used** (no early stopping, hyperparameter selection, or calibration).
   - **Trivial Separability:** Normal rows have `account_age` in `[60, 1199]`, `hist_avg` in `[0.8*amt, 1.2*amt]`, `amount ~ exp(75)+10`; suspicious rows have `account_age` in `[5, 44]`, `hist_avg` in `[50, 200]`, `amount` in `[500, 9950]`. Zero overlap produces `1.0` precision/recall/ROC-AUC on test!
   - **GNN (`train_prompt_2a3.py:156-163`):** Graph-partitioned by scenario (`120` disjoint graphs -> `84 / 18 / 18`), so test edges/nodes do not appear in training. **HOWEVER:**
     - **Severe Label Leakage in Training Features (`train_prompt_2a3.py:125`):** Node feature #5 is computed directly from the ground-truth scenario label:
       `is_mule = 1.0 if (pattern_type != "normal" and (in_deg[i] > 2 or out_deg[i] > 2)) else 0.0`
       Meanwhile, during real-time inference (`gnn_detector.py:230`), `is_new` checks `account_type == "mule_candidate"`, which defaults to `"individual"` (`0.0`).
     - **Val Split Unused (`train_prompt_2a3.py:161`):** `val_graphs` is created and **never referenced** in the training loop (`train_prompt_2a3.py:180-193`); no early stopping or checkpoint selection exists.
     - **Evaluation Batch Leakage (`pipeline.py:83`):** `norm_anom = ((-raw_anom) - np.min(-raw_anom)) / (np.ptp(-raw_anom) + 1e-6)` normalizes using test-set min/max!

3. **Label Source & Circularity:**
   - Generator assigns ground-truth scenario labels (`normal`, `structuring`/`burst_velocity`/`unusual_timing`/`pass_through` in `2a2`; `normal`, `fan_in`, `fan_out`, `cycle`, `layered_chain` in `2a3`). Models are **not** trained on the rule detector's outputs directly, though `train_prompt_2a3.py:125` leaks the scenario label into node features.

4. **Class Imbalance Handling:**
   - `TransactionClassifier`: `class_weight="balanced"` (`transaction_classifier.py:27, 33`).
   - `MessagePassingGNN`: `F.binary_cross_entropy_with_logits(..., pos_weight=pos_weight)` (`train_prompt_2a3.py:167, 187`, `pos_weight=5.002`).
   - `IsolationForest`: `contamination=0.08` trained only on `y_train == 0` (`train_prompt_2a2.py:160, 173`).

### 3. Executed Score Distributions (Why Outputs Look Narrow / Specific / Collapsed)

Executed against the saved checkpoints via `inspect_models.py`:

1. **`TransactionClassifier` (`transaction_classifier.joblib`, cached `X_test`, `n=900`):**
   - `min = 0.0000`, `max = 1.0000`, `mean = 0.1423`, `std = 0.3492`
   - **Unique values = ONLY `4`**: `[0.0, 0.03, 0.06, 1.0]` (`0.0–0.1`: 772 samples; `0.9–1.0`: 128 samples; **0 samples** in `[0.1, 0.9)`).
   - Unseen `seed=99` (`n=2000`): **ONLY `8` unique values**: `[0.0, 0.01, 0.05, 0.06, 0.15, 0.81, 0.82, 1.0]`.
   - *Cause:* Disjoint synthetic feature ranges (`account_age_days < 52`, etc.) let Random Forest trees isolate positives with 100% purity (`1.0` or `0.0`). On live backend transactions with no prior history, `backend/src/services/ai-client.ts:156` defaults `account_age_days=30` and `inflow_outflow_ratio=1.0`, forcing the classifier to score ordinary new-account transfers near `96.0`!

2. **`BehaviouralAnomalyDetector` (`anomaly_detector.joblib`, cached `X_test`, `n=900`):**
   - Raw `decision_function`: `min = -0.1896`, `max = 0.1585`, `mean = 0.0450`, `std = 0.1008`.
   - Scaled presentation score (`score / 100`): `min = 0.283`, `max = 0.979`, `mean = 0.510`, `std = 0.202`, **`342` unique values** (`[0.2,0.3):23`, `[0.3,0.4):300`, `[0.4,0.5):276`, `[0.5,0.6):114`, `[0.6,0.7):38`, `[0.7,0.8):15`, `[0.8,0.9):31`, `[0.9,1.0]:103`).
   - *Why it looks narrow in live UI:* For any account with `<3` prior DB transactions, `anomaly_detector.py:72-84` bypasses the model completely and returns exact constant **`25.0`**.

3. **`PyTorchGeometricGNN` (`gnn_detector.pt`, `seed=42` test graphs, `n=353` edges):**
   - Pre-sigmoid logits: `min = -255.8685`, `max = 10997.5586`, `mean = 1368.0502`, `std = 3604.9005`.
   - Post-sigmoid probabilities: `min = 0.0000`, `max = 1.0000`, `mean = 0.1700`, `std = 0.3756`.
   - **Unique values = ONLY `2`**: **`[0.0, 1.0]`** (`[0.0, 0.1]: 293` edges, `[0.9, 1.0]: 60` edges; **0 edges** anywhere in `(0.0, 1.0)`).
   - Single-edge 2-node probes (`predict_subgraph`): `amount=50 -> 0.0`, `amount=500 -> 0.0`, `amount=5000 -> 100.0`, `amount=50000 -> 100.0`, `amount=500000 -> 100.0`.
   - *Cause:* Unnormalized raw `amount` (`0..10000+`) and `inflow_sum`/`outflow_sum` enter linear layers (`node_encoder`, `edge_encoder`, `EdgeScoringHead`), combined with label leakage in `is_mule` and no logit clamping/calibration, producing logits in the thousands that completely saturate `sigmoid` into a step function (`0.0` or `100.0`).

### 4. Hardcoded, Mocked, or Fabricated Values Found in Repository

| Location | Literal / Pattern | Issue |
| :--- | :--- | :--- |
| [pipeline.py:141-157](ai-service/app/evaluation/pipeline.py#L141-L157) | `precision=1.0, recall=1.0, f1=1.0, roc_auc=1.0, pr_auc=1.0, false_positive_rate=0.0, latency_p50_ms=4.9, latency_p95_ms=9.8` | **`STUB-OR-FAKE`**: `combined_fusion_model` (`FullRiskFusionEngine`) metrics are completely fabricated constants; fusion is never executed in evaluation. |
| [pipeline.py:104-105](ai-service/app/evaluation/pipeline.py#L104-L105), [transaction_classifier.py:174-175](ai-service/app/models/transaction_classifier.py#L174-L175), [anomaly_detector.py:163-164](ai-service/app/models/anomaly_detector.py#L163-L164), [gnn_detector.py:404-405](ai-service/app/models/gnn_detector.py#L404-L405) | `latency_p50_ms` / `latency_p95_ms` (`2.1/4.8`, `1.2/3.5`, `0.9/2.1`, `2.8/6.1`) & `pipeline.py:39-40,59-60,122-123` (`p95 = p50 * 2.2 / 2.1 / 2.5`) | Hardcoded or fabricated latency multipliers rather than measured per-request quantiles (`0.0` in `evaluation_report_full.json:112-113` when returning cached GNN metrics). |
| [evaluation_report_full.json](ai-service/app/evaluation/evaluation_report_full.json) & [ai-service/README.md:72-80](ai-service/README.md#L72-L80) | `1.0000` precision/recall/F1/ROC-AUC/PR-AUC across 5 of 6 rows | Misleading artifacts generated from trivial synthetic separation, GNN feature leakage, and hardcoded fusion results. |
| [anomaly_detector.py:77](ai-service/app/models/anomaly_detector.py#L77) | `score=25.0` | Cold-start fallback constant averaged into production `finalScore` with 20% weight (`ai-client.ts:197-206`). |
| [gnn_detector.py:260-264](ai-service/app/models/gnn_detector.py#L260-L264) | `hour = 12.0`, `velocity = 1.0`, `time_delta = 1.0` | Constant edge features at GNN inference time. |
| [ai-client.ts:155-156](backend/src/services/ai-client.ts#L155-L156) | `inflow_outflow_ratio: 1`, `account_age_days: 30` | Default context values when history is empty inadvertently match the suspicious distribution of `train_prompt_2a2.py`. |
| [ai-client.ts:39-43](backend/src/services/ai-client.ts#L39-L43) | `{ transaction_classifier: 0.4, anomaly_detector: 0.2, gnn_detector: 0.4 }` | Unvalidated static fusion weights. |

---

## D. Gap List & Completion Derivation

### Prioritized Gap Table

| Priority | Gap | Severity | Effort | Phase |
| :---: | :--- | :---: | :---: | :---: |
| 1 | **GNN architecture is shallow (2 layers, non-PyG, no L3 pooling, no node head) & outputs collapse to `{0, 100}`** due to unscaled features + `is_mule` label leakage + missing `torch_geometric` layers & residual/norm anti-oversmoothing | **BLOCKER** | **L** | 7 |
| 2 | **Offline `combined_fusion_model` evaluation is `STUB-OR-FAKE` (`1.0` hardcoded)** and evaluation lacks `rules-only`, `ML+graph`, depth ablation `{1..4}`, per-pattern recall, real p50/p95 latencies, calibration/Brier, plots, and `/reports` | **BLOCKER** | **L** | 8, 10 |
| 3 | **Synthetic data generators are trivially separable (`TransactionClassifier` collapses to 4 values)** and miss hard negatives, noise/overlap, depth 5+ layered chains, mixed scenarios, rapid pass-through timestamps, entity-aware splits, and data manifests | **BLOCKER** | **M** | 1, 5 |
| 4 | **Real-time GNN scoring fetches only 1-hop SQL history (`LIMIT 1000`) & corrupts edge/node features** (`in_deg=out_deg=degree`, `hour=12`, `velocity=1`, `time_delta=1`), preventing 3+ hop cycle/chain detection at inference | **HIGH** | **M** | 6, 7 |
| 5 | **No probability calibration** (Platt/isotonic on val set + Brier/reliability check) while schema labels uncalibrated scores as probabilities; `account_age_days=30` & cold-start `25.0` skew live scores | **HIGH** | **M** | 3, 5, 8 |
| 6 | **Heterogeneous dynamic graph & incremental graph updates missing** (no customer/merchant/device nodes, no `PAYS`/`OWNS`/`USES` edges, no incremental re-scoring) | **HIGH** | **L** | 6 |
| 7 | **`BehaviouralAnomalyDetector` trained on fabricated vectors** rather than rolling `AnomalyFeatureExtractor` histories; `XGBoost` missing; `sklearn` version mismatch (`1.9.1` vs `1.9.0`) | **MED** | **M** | 3, 5 |
| 8 | **Real-time Socket.IO streaming missing** (frontend uses 10s HTTP polling) & live single-tx ingestion skips deterministic graph rules (`analyzeGraph`), while Python `_detect_graph_topologies` has a buggy `visited` cycle DFS | **MED** | **M** | 2, 4 |
| 9 | **Missing `MODEL_CARD.md` files, reproducible `make eval` / CLI evaluation command, and updated README instructions** | **LOW** | **S** | 10 |

### Phase Completion Percentages & Formula

**Formula:** Each phase is decomposed into its planned sub-deliverables from the design spec. Each sub-deliverable is scored:
- `1.0` = Implemented, verified, and non-stub
- `0.5` = Partially implemented or contains major integrity/architectural flaws
- `0.0` = Missing or `STUB-OR-FAKE`

$$\text{Phase \%} = \frac{\sum \text{sub-deliverable scores}}{\text{number of sub-deliverables}} \times 100\%, \quad \text{Overall \%} = \frac{1}{10}\sum_{p=1}^{10} \text{Phase \%}_p$$

| Phase | Sub-deliverable Breakdown (Score) | Phase % |
| :--- | :--- | :---: |
| **1. Synthetic data + PostgreSQL** | PostgreSQL schema (`1.0`), Tabular generator (`0.5` — disjoint/no hard negatives), Graph generator (`0.5` — tiny/no 5+ hop/leaks label), Manifest & versioned datasets (`0.0`) → `2.0 / 4` | **50%** |
| **2. Ingestion + real-time stream** | Live TX validation & persistence (`1.0`), Batch CSV ingestion & job pipeline (`1.0`), Socket.IO real-time stream (`0.0`) → `2.0 / 3` | **67%** |
| **3. Behavior feature pipeline** | `TransactionFeatureExtractor` (`0.5` — naive utcnow/default age), `AnomalyFeatureExtractor` (`1.0`), Backend rolling SQL history (`0.5` — sender-only & age=30 default), Training uses rolling pipeline (`0.0`) → `2.0 / 4` | **50%** |
| **4. Rule-based mule detector** | Batch CSV cycle/fan-in/fan-out/pass-through/chain/velocity (`1.0`), Live single-TX rule integration (`0.0`), Python `_detect_graph_topologies` (`0.5` — no time/amount pass-through, shared `visited` bug) → `1.5 / 3` | **50%** |
| **5. Transaction ML + anomaly detector** | Trained LR/RF checkpoints (`0.5` — collapsed to 4 values), XGBoost (`0.0`), Isolation Forest (`0.5` — trained on approximations + 25.0 fallback), Calibration (`0.0`) → `1.0 / 4` | **25%** |
| **6. Dynamic graph + graph features** | Per-request homogeneous SQL graph (`0.5` — 1-hop only, `in=out=deg`, `vel=1`), Heterogeneous entities/edges (`0.0`), k-hop neighbor sampling (`0.0`), Dynamic incremental updates (`0.0`) → `0.5 / 4` | **13%** |
| **7. GNN model and score** | Checkpoint persistence & inference (`0.5` — saturated 0/100), >=3 message-passing layers & PyG (`0.0`), L1+L2+L3 multi-level readout (`0.5` — L2 edge head only, no L3 pooling/node head), Leakage-free features (`0.0`) → `1.0 / 4` | **25%** |
| **8. Risk fusion + explainability** | Runtime weighted fusion & missing-model reweighting (`1.0`), Explainability reasons & attributions (`0.5` — template/generic GNN), Rule-score integration & validated/calibrated fusion (`0.0`), Offline fusion evaluation (`0.0` — `STUB-OR-FAKE`) → `1.5 / 4` | **38%** |
| **9. Investigation dashboard + cases** | Dashboard & Live TX (`1.0`), Network Explorer + D3 + PDF (`1.0`), Investigation Cases + Notes + Verdict (`1.0`), Analytics view (`1.0`) → `4.0 / 4` | **100%** |
| **10. Evaluation + comparison + docs** | Evaluation API endpoint (`0.5` — stubbed fusion & synthetic latencies), 5-config comparison + depth ablation + per-pattern breakdown (`0.0`), `/reports` plots & metrics (`0.0`), `MODEL_CARD.md` & reproducible CLI (`0.0`) → `0.5 / 4` | **13%** |
| **Overall Project Completion** | Mean of 10 phase scores: `(50 + 67 + 50 + 50 + 25 + 13 + 25 + 38 + 100 + 13) / 10 = 431 / 10` | **43%** |

---

*End of Stage 1 Audit. No source, config, or model files were modified. Awaiting user approval before beginning Stage 2.*
