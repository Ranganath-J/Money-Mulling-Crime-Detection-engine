# Model Card: Multi-Level PyTorch Geometric GNN (`MultiLevelPyGGNN`, v2.0.0)

## 1. Architecture & Multi-Level Design
- **Class:** `MultiLevelPyGGNN` (`ai-service/app/models/gnn_detector.py`)
- **Artifact:** `ai-service/app/models/artifacts/gnn_detector.pt`
- **Message Passing:** `3` bidirectional PyTorch Geometric `TransformerConv(edge_dim=...)` layers (`convs.0..2` verified in `state_dict`) with forward (`+1.0`) and reverse (`-1.0`) edges, residual skip connections, `LayerNorm`, and `Dropout(0.15)`.
- **Three Supervised Analysis Levels + Learned Fusion:**
  - **Level 1 (`node_head`):** 1-hop account mule classifier over Layer-1 embeddings -> `l1_node_risk` (`node_scores`).
  - **Level 2 (`edge_head`):** Path transfer head over `[h_src, h_dst, h_src - h_dst, edge_emb]` -> `l2_edge_risk`.
  - **Level 3 (`subgraph_head`):** 3-hop `k=3` ego-subgraph pooled readout (`global_mean_pool || global_max_pool`) -> `l3_subgraph_risk`.
  - **Learned Fusion (`fusion_head`):** Combines `[L1_src, L1_dst, L2_edge, L3_subgraph]` -> final logit calibrated via validation **Platt Scaling**.

## 2. Inputs, Leakage Controls & Real-Time Subgraph Scoring
- **Causal Inputs:** `8` transfer-graph account features (`log1p_inflow_sum`, `log1p_outflow_sum`, `in_degree`, `out_degree`, `unique_in_counterparties`, `unique_out_counterparties`, `turnover_ratio`, `net_flow_ratio`) + `10` kinematic edge features (`log1p_amount`, `hour_of_day`, `hour_sin`, `hour_cos`, `day_of_week`, `is_weekend`, `sender_recent_velocity_1h`, `time_since_prev_tx_hours`, `amount_to_sender_avg_ratio`, `channel_code`).
- **Leakage Controls:** Zero `is_mule` flags, zero rule booleans (avoids circularity), and static split-wide `PAYS`/`OWNS`/`USES` counts excluded from `/predict/gnn` so training and live PostgreSQL `k=3` scoring match identically. `StandardScaler` fitted on `train` only.

## 3. Held-Out Evaluation & Ablations (`data/v2/test`, `n=7,500`, `reports/`)
- **Overall Test (`reports/metrics.json`):** `Precision=0.7673`, `Recall=0.8045`, `F1=0.7854`, `ROC-AUC=0.9659`, `PR-AUC=0.8687`, `FPR=0.0531`, `Brier=0.0566`, `ECE=0.0262`, `TN=5833, FP=327, FN=262, TP=1078`.
- **Distribution:** `777` unique presentation scores (`min=0.0, max=0.8591, std=0.2864`); single-edge extremes probe (`50..500k`) varies smoothly `(0.1, 1.1, 2.2, 23.4, 67.6)` without saturation.
- **Level Ablation (`reports/gnn_level_ablation.json`):**
  - `L2 only`: F1 `0.7811`, ROC-AUC `0.9638`, PR-AUC `0.8513`, Brier `0.0583`
  - `L1 + L2`: F1 `0.7647`, ROC-AUC `0.9636`, PR-AUC `0.8515`, Brier `0.0706`
  - `L1 + L2 + L3`: F1 `0.7854`, ROC-AUC `0.9659`, PR-AUC `0.8687`, Brier `0.0566`
- **Depth Ablation (`reports/gnn_depth_ablation.json`):** `L=3` achieves peak ROC-AUC (`0.9659`), lowest Brier (`0.0566`), and highest multi-hop `cycle` recall (`0.7771` vs `0.7580` at `L=1`) and `fan_in` recall (`0.8386` vs `0.8105` at `L=1`).
- **Latency:** Single-subgraph forward `p50=1.755 ms, p95=2.872 ms`; HTTP `/predict/gnn` `p50=17.34 ms, p95=23.14 ms`.

## 4. Limitations
- Separate cross-entity `HeteroConv` message passing across `customer`/`merchant`/`device` nodes in live scoring is deferred until PostgreSQL persists non-account entity tables.
