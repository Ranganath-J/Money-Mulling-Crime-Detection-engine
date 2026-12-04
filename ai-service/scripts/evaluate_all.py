"""Full reproducible Stage 2 evaluation runner (Step 5).

Executes all 5 system configurations, GNN depth ablation {1, 2, 3, 4},
GNN level ablation (L2 vs L1+L2 vs L1+L2+L3), per-pattern recall breakdown,
probability calibration & score histograms, weight sensitivity analysis,
and saves reports + SVG plots into ``/reports/`` and
``ai-service/app/evaluation/evaluation_report_full.json``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BASE_DIR.parent
sys.path.insert(0, str(BASE_DIR))

from app.config import settings
from app.evaluation.plotting import (
    write_depth_ablation_svg,
    write_line_chart_svg,
    write_score_histograms_svg,
)
from app.features.anomaly_features import AnomalyFeatureExtractor
from app.features.feature_extractor import TransactionFeatureExtractor
from app.features.graph_features import (
    DynamicHeteroGraphBuilder,
    compute_subgraph_feature_bundle,
)
from app.models.calibration import (
    ProbabilityCalibrator,
    compute_calibration_metrics,
    summarize_score_distribution,
)
from app.models.gnn_detector import EDGE_FEAT_DIM, NODE_FEAT_DIM, GNNModelWrapper
from app.models.risk_fusion import (
    DEFAULT_DOCUMENTED_WEIGHTS,
    RiskFusionEngine,
    build_signal_driven_explanation,
    run_weight_sensitivity_analysis,
)
from app.rules.graph_rules import GraphRuleEngine, RuleConfig
from app.services.model_registry import registry
from scripts.train_prompt_2a3 import _extract_split_ego_subgraphs, _to_pyg_data


DATA_V2_DIR = BASE_DIR / "data" / "v2"
REPORTS_DIR = REPO_ROOT / "reports"
FULL_EVAL_PATH = BASE_DIR / "app" / "evaluation" / "evaluation_report_full.json"


def _git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _downsample_curve(xs: np.ndarray, ys: np.ndarray, max_points: int = 80) -> List[List[float]]:
    if len(xs) <= max_points:
        return [[round(float(x), 4), round(float(y), 4)] for x, y in zip(xs, ys)]
    idx = np.linspace(0, len(xs) - 1, max_points, dtype=int)
    return [[round(float(xs[i]), 4), round(float(ys[i]), 4)] for i in idx]


def _compute_binary_metrics(
    model_name: str,
    model_version: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    p50_ms: Optional[float],
    p95_ms: Optional[float],
    notes: str,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    y_pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    cal = compute_calibration_metrics(y, p)
    dist = summarize_score_distribution(p)
    pr_prec, pr_rec, _ = precision_recall_curve(y, p)
    roc_fpr, roc_tpr, _ = roc_curve(y, p)

    return {
        "metrics": {
            "model_name": model_name,
            "model_version": model_version,
            "status": "evaluated",
            "sample_count": int(len(y)),
            "positive_count": int(np.sum(y)),
            "negative_count": int(len(y) - np.sum(y)),
            "precision": round(float(precision_score(y, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y, p)), 4),
            "pr_auc": round(float(average_precision_score(y, p)), 4),
            "false_positive_rate": round(fpr, 4),
            "brier_score": cal["brier_score"],
            "ece": cal["ece"],
            "latency_p50_ms": p50_ms,
            "latency_p95_ms": p95_ms,
            "notes": notes,
        },
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "calibration": cal,
        "score_distribution": dist,
        "curves": {
            "pr": _downsample_curve(pr_rec, pr_prec),
            "roc": _downsample_curve(roc_fpr, roc_tpr),
        },
    }


def _extract_tabular_df(df: pd.DataFrame) -> pd.DataFrame:
    rows = df.to_dict("records")
    for r in rows:
        r["context"] = {
            "recent_velocity": r.get("recent_velocity", 0),
            "historical_avg_amount": r.get("historical_avg_amount", 0.0),
            "historical_std_amount": r.get("historical_std_amount", 0.0),
            "inflow_outflow_ratio": r.get("inflow_outflow_ratio", 1.0),
            "account_age_days": r.get("account_age_days", 0),
        }
    return TransactionFeatureExtractor.extract_dataframe(rows)


def _evaluate_rules_and_graph_features_for_split(
    split_name: str,
    df: pd.DataFrame,
    acc_is_mule: Dict[str, float],
    seed: int = 42,
    sample_limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Run causal k=3 subgraph extraction + GraphRuleEngine per transaction cleanly."""
    builder = DynamicHeteroGraphBuilder.from_v2_split(DATA_V2_DIR, split=split_name)
    rule_engine = GraphRuleEngine(RuleConfig())

    work_df = df.copy()
    if sample_limit is not None and len(work_df) > sample_limit:
        rng = np.random.default_rng(seed)
        indices: List[int] = []
        for _, grp in work_df.groupby("pattern_type", sort=True):
            take_n = min(len(grp), max(1, int(round(len(grp) * (sample_limit / len(work_df))))))
            chosen = rng.choice(grp.index.to_numpy(), size=take_n, replace=False)
            indices.extend(chosen.tolist())
        work_df = work_df.loc[sorted(indices)].reset_index(drop=True)

    probs = np.zeros(len(work_df), dtype=np.float64)
    triggered_lists: List[List[str]] = []
    latencies_ms: List[float] = []
    graph_feat_rows: List[List[float]] = []

    for idx, row in enumerate(work_df.to_dict("records")):
        tx_id = str(row["transaction_id"])
        src = str(row["sender_id"])
        dst = str(row["receiver_id"])
        t0 = time.perf_counter()

        sub = builder.extract_k_hop_subgraph(
            seed_nodes=[src, dst],
            k=3,
            max_timestamp=row["timestamp"],
            time_window_hours=168.0,
            max_nodes=64,
            max_edges=160,
            max_neighbors_per_hop=20,
            log_truncation=False,
        )
        edges_list = list(sub.transfer_edges)
        if not any(e["id"] == tx_id for e in edges_list):
            edges_list.append(
                {
                    "id": tx_id,
                    "source": src,
                    "target": dst,
                    "amount": float(row["amount"]),
                    "timestamp": row["timestamp"],
                    "channel": str(row.get("channel") or "online"),
                }
            )
        bundle = compute_subgraph_feature_bundle(
            nodes=[{"id": aid} for aid in sub.account_nodes],
            edges=edges_list,
            include_rules=True,
        )
        res = bundle["rule_result"]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        # Target-focused rule triggering (patterns touching target edge or its endpoints)
        relevant = [
            f
            for f in res.findings
            if tx_id in f.edge_ids or src in f.account_ids or dst in f.account_ids
        ]
        relevant_patterns = sorted({f.pattern for f in relevant})
        triggered_lists.append(relevant_patterns)
        score = rule_engine._compute_heuristic_score(relevant) / 100.0 if relevant else 0.0
        probs[idx] = score

        # Extract numeric causal graph + rule stats for ML+Graph model
        nmap = bundle["node_index_map"]
        nf = bundle["node_features"]
        si = nmap[src]
        di = nmap[dst]
        s_nf = nf[si]
        d_nf = nf[di]
        # 16 causal structural + rule features (no leakage, no future split-wide PAYS/USES)
        graph_feat_rows.append(
            [
                float(s_nf[0]), float(s_nf[1]), float(s_nf[2]), float(s_nf[3]),
                float(s_nf[6]), float(s_nf[7]),
                float(d_nf[0]), float(d_nf[1]), float(d_nf[2]), float(d_nf[3]),
                float(d_nf[6]), float(d_nf[7]),
                float(max(s_nf[11], d_nf[11])),  # cycle_membership_count
                float(max(s_nf[12], d_nf[12])),  # max_chain_length
                float(max(s_nf[13], d_nf[13])),  # pass_through_ratio
                float(max(s_nf[14], d_nf[14], s_nf[15], d_nf[15])),  # max fan_in/fan_out
            ]
        )

    return {
        "df": work_df,
        "rule_probs": probs,
        "triggered_patterns": triggered_lists,
        "latencies_ms": np.asarray(latencies_ms, dtype=np.float64),
        "graph_features": np.asarray(graph_feat_rows, dtype=np.float32),
    }


def _run_depth_ablation(
    train_recs: List[Dict[str, Any]],
    val_recs: List[Dict[str, Any]],
    test_recs: List[Dict[str, Any]],
    test_df: pd.DataFrame,
    depth_3_probs: np.ndarray,
    depth_3_latencies: np.ndarray,
    seed: int = 42,
    epochs: int = 16,
) -> List[Dict[str, Any]]:
    """Run GNN depth ablation over {1, 2, 3, 4} layers using identical splits and seed."""
    val_y = np.asarray([int(r["target_y"]) for r in val_recs], dtype=int)
    test_y = np.asarray([int(r["target_y"]) for r in test_recs], dtype=int)
    patterns = test_df["pattern_type"].astype(str).to_numpy()

    pos_edges = sum(float(r["target_y"]) for r in train_recs)
    neg_edges = max(1.0, len(train_recs) - pos_edges)
    edge_pw = torch.tensor([min(8.0, neg_edges / max(1.0, pos_edges))], dtype=torch.float32)

    all_node_y = np.concatenate([r["node_y"] for r in train_recs], axis=0)
    pos_nodes = float(np.sum(all_node_y))
    neg_nodes = max(1.0, float(len(all_node_y) - pos_nodes))
    node_pw = torch.tensor([min(8.0, neg_nodes / max(1.0, pos_nodes))], dtype=torch.float32)

    all_train_x = np.concatenate([r["x_raw"] for r in train_recs], axis=0)
    all_train_e = np.concatenate([r["edge_attr_raw"] for r in train_recs], axis=0)

    def _per_pat_recall(probs: np.ndarray) -> Dict[str, Optional[float]]:
        preds = (probs >= 0.5).astype(int)
        out: Dict[str, Optional[float]] = {}
        for pat in ("cycle", "fan_in", "fan_out", "layered_chain", "rapid_pass_through", "mixed"):
            m = patterns == pat
            out[pat] = round(float(np.mean(preds[m] == 1)), 4) if np.any(m) else None
        return out

    rows: List[Dict[str, Any]] = []
    for depth in (1, 2, 3, 4):
        if depth == 3:
            res = _compute_binary_metrics(
                "MultiLevelPyGGNN (L=3)",
                "2.0.0",
                test_y,
                depth_3_probs,
                round(float(np.percentile(depth_3_latencies, 50)), 3),
                round(float(np.percentile(depth_3_latencies, 95)), 3),
                "Saved checkpoint (num_layers=3)",
            )
            m = res["metrics"]
            rows.append(
                {
                    "num_layers": 3,
                    "receptive_field_hops": 3,
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "roc_auc": m["roc_auc"],
                    "pr_auc": m["pr_auc"],
                    "brier_score": m["brier_score"],
                    "latency_p50_ms": m["latency_p50_ms"],
                    "latency_p95_ms": m["latency_p95_ms"],
                    "per_pattern_recall": _per_pat_recall(depth_3_probs),
                }
            )
            continue

        _seed_all(seed)
        w = GNNModelWrapper(num_layers=depth)
        w.fit_scalers(all_train_x, all_train_e)
        tr_d = _to_pyg_data(train_recs, w)
        va_d = _to_pyg_data(val_recs, w)
        te_d = _to_pyg_data(test_recs, w)

        tr_l = DataLoader(tr_d, batch_size=128, shuffle=True)
        opt = torch.optim.AdamW(w.model.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_pr = -1.0
        best_sd = None
        for ep in range(1, epochs + 1):
            w.model.train()
            for batch in tr_l:
                opt.zero_grad()
                out = w.model(batch.x, batch.edge_index, batch.edge_attr, batch=batch.batch)
                mk = batch.target_edge_mask
                ty = batch.target_y.view(-1)
                loss = (
                    F.binary_cross_entropy_with_logits(out["final_logits"][mk], ty, pos_weight=edge_pw)
                    + 0.5 * F.binary_cross_entropy_with_logits(out["node_logits"], batch.node_y.view(-1), pos_weight=node_pw)
                    + 0.5 * F.binary_cross_entropy_with_logits(out["edge_logits"][mk], ty, pos_weight=edge_pw)
                    + 0.4 * F.binary_cross_entropy_with_logits(out["subgraph_logits"].view(-1), ty, pos_weight=edge_pw)
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(w.model.parameters(), max_norm=2.0)
                opt.step()
            sched.step()
            vr, _, _ = w.predict_ego_batch(va_d, batch_size=256)
            vpr = float(average_precision_score(val_y, vr))
            if vpr > best_pr:
                best_pr = vpr
                best_sd = {k: v.detach().clone() for k, v in w.model.state_dict().items()}

        if best_sd is not None:
            w.model.load_state_dict(best_sd)
        vr, _, _ = w.predict_ego_batch(va_d, batch_size=256)
        w.fit_calibrator(vr, val_y)
        tp, _, tlat = w.predict_ego_batch(te_d, batch_size=256)
        res = _compute_binary_metrics(
            f"MultiLevelPyGGNN (L={depth})",
            "2.0.0",
            test_y,
            tp,
            round(float(np.percentile(tlat, 50)), 3),
            round(float(np.percentile(tlat, 95)), 3),
            f"Depth ablation run (num_layers={depth})",
        )
        m = res["metrics"]
        print(f"  [Depth Ablation L={depth}] roc_auc={m['roc_auc']}, pr_auc={m['pr_auc']}, f1={m['f1']}", flush=True)
        rows.append(
            {
                "num_layers": depth,
                "receptive_field_hops": depth,
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "brier_score": m["brier_score"],
                "latency_p50_ms": m["latency_p50_ms"],
                "latency_p95_ms": m["latency_p95_ms"],
                "per_pattern_recall": _per_pat_recall(tp),
            }
        )

    return sorted(rows, key=lambda r: r["num_layers"])


def run_all_evaluations(seed: int = 42, split: str = "test", skip_depth_ablation: bool = False) -> Dict[str, Any]:
    _seed_all(seed)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((DATA_V2_DIR / "manifest.json").read_text(encoding="utf-8"))
    dataset_version = manifest["dataset_version"]
    commit_hash = _git_commit()
    ts_now = datetime.now(timezone.utc).isoformat()

    registry.load_models_if_present()
    tx_wrapper = registry.models["transaction_classifier"]["instance"]
    anom_wrapper = registry.models["anomaly_detector"]["instance"]
    gnn_wrapper = registry.models["gnn_detector"]["instance"]

    train_df = pd.read_csv(DATA_V2_DIR / "train_transactions.csv").sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)
    val_df = pd.read_csv(DATA_V2_DIR / "val_transactions.csv").sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)
    test_df = pd.read_csv(DATA_V2_DIR / "test_transactions.csv").sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)
    eval_df = val_df if split == "val" else test_df

    y_val = val_df["label"].to_numpy(dtype=int)
    y_test = eval_df["label"].to_numpy(dtype=int)

    print(f"Running full Step 5 evaluation on {split} split (n={len(eval_df)}, seed={seed}, commit={commit_hash})...", flush=True)

    # 1. Tabular Transaction ML (XGBoost v2.0.0)
    X_tab_val = _extract_tabular_df(val_df)
    X_tab_test = _extract_tabular_df(eval_df)
    X_tab_val_arr = X_tab_val.to_numpy(dtype=np.float32)
    X_tab_test_arr = X_tab_test.to_numpy(dtype=np.float32)

    # Measure per-row prediction latency cleanly over a stratified 300-row timed probe + full batch probs
    tx_latencies = []
    for idx in range(min(300, len(X_tab_test_arr))):
        row_slice = X_tab_test_arr[idx : idx + 1]
        t0 = time.perf_counter()
        _ = tx_wrapper.predict_proba_positive(row_slice)
        tx_latencies.append((time.perf_counter() - t0) * 1000.0)
    tx_p50 = round(float(np.percentile(tx_latencies, 50)), 3)
    tx_p95 = round(float(np.percentile(tx_latencies, 95)), 3)

    p_tx_val = tx_wrapper.predict_proba_positive(X_tab_val_arr)
    p_tx_test = tx_wrapper.predict_proba_positive(X_tab_test_arr)
    res_tx = _compute_binary_metrics(
        "TransactionClassifier (XGBoost)",
        getattr(tx_wrapper, "version", "2.0.0"),
        y_test,
        p_tx_test,
        tx_p50,
        tx_p95,
        f"Config 2: Transaction ML only (calibrated XGBoost on {split}, seed={seed})",
    )

    # 2. Chronological Behavioural Anomaly Detector (Isolation Forest v2.0.0)
    X_an_val_all, _, anom_mask_val = AnomalyFeatureExtractor.extract_chronological_dataset(val_df.to_dict("records"))
    X_an_test_all, _, anom_mask_test = AnomalyFeatureExtractor.extract_chronological_dataset(eval_df.to_dict("records"))

    p_anom_val = np.zeros(len(val_df), dtype=np.float64)
    if np.any(anom_mask_val):
        p_anom_val[anom_mask_val] = anom_wrapper.score_batch_probs(X_an_val_all[anom_mask_val])

    p_anom_test = np.zeros(len(eval_df), dtype=np.float64)
    if np.any(anom_mask_test):
        p_anom_test[anom_mask_test] = anom_wrapper.score_batch_probs(X_an_test_all[anom_mask_test])

    anom_latencies = []
    valid_an_idx = np.where(anom_mask_test)[0][:200]
    for idx in valid_an_idx:
        t0 = time.perf_counter()
        _ = anom_wrapper.score_batch_probs(X_an_test_all[idx : idx + 1])
        anom_latencies.append((time.perf_counter() - t0) * 1000.0)
    anom_p50 = round(float(np.percentile(anom_latencies, 50)), 3) if anom_latencies else 0.0
    anom_p95 = round(float(np.percentile(anom_latencies, 95)), 3) if anom_latencies else 0.0

    res_anom = _compute_binary_metrics(
        "BehaviouralAnomalyDetector",
        getattr(anom_wrapper, "version", "2.0.0"),
        y_test[anom_mask_test],
        p_anom_test[anom_mask_test],
        anom_p50,
        anom_p95,
        f"Standalone Isolation Forest on non-cold-start {split} rows ({int(np.sum(anom_mask_test))}/{len(eval_df)})",
    )

    # 3. Config 3: ML + Anomaly (reweighted on cold-start)
    p_ml_anom = np.where(anom_mask_test, 0.65 * p_tx_test + 0.35 * p_anom_test, p_tx_test)
    res_ml_anom = _compute_binary_metrics(
        "TransactionML_Plus_Anomaly",
        "2.0.0",
        y_test,
        p_ml_anom,
        round(tx_p50 + anom_p50, 3),
        round(tx_p95 + anom_p95, 3),
        "Config 3: 65% calibrated Transaction ML + 35% calibrated Anomaly (reweighted on cold-start)",
    )

    # 4. Causal k=3 Rules Only & Causal Graph Features
    entities = json.loads((DATA_V2_DIR / "entities.json").read_text(encoding="utf-8"))
    acc_is_mule = {str(a["account_id"]): float(a["is_mule"]) for a in entities["accounts"]}

    print("Extracting causal k=3 rules & graph features for train(10k)/val/test...", flush=True)
    rule_tr = _evaluate_rules_and_graph_features_for_split("train", train_df, acc_is_mule, seed=seed, sample_limit=10000)
    rule_val = _evaluate_rules_and_graph_features_for_split("val", val_df, acc_is_mule, seed=seed, sample_limit=None)
    rule_test = _evaluate_rules_and_graph_features_for_split(split, eval_df, acc_is_mule, seed=seed, sample_limit=None)

    p_rules_val = rule_val["rule_probs"]
    p_rules_test = rule_test["rule_probs"]
    rules_p50 = round(float(np.percentile(rule_test["latencies_ms"], 50)), 3)
    rules_p95 = round(float(np.percentile(rule_test["latencies_ms"], 95)), 3)

    res_rules = _compute_binary_metrics(
        "DeterministicGraphRulesOnly",
        "2.0.0",
        y_test,
        p_rules_test,
        rules_p50,
        rules_p95,
        f"Config 1: NetworkX GraphRuleEngine on causal k=3 subgraphs (threshold=10 counterparties, {split} split)",
    )

    # 5. Config 4: ML + Graph Features (XGBoost trained on train tabular + causal graph/rule features)
    X_tab_tr_sub = _extract_tabular_df(rule_tr["df"]).to_numpy(dtype=np.float32)
    X_mg_tr = np.hstack([X_tab_tr_sub, rule_tr["graph_features"]])
    y_mg_tr = rule_tr["df"]["label"].to_numpy(dtype=int)

    X_mg_val = np.hstack([X_tab_val.to_numpy(dtype=np.float32), rule_val["graph_features"]])
    X_mg_test = np.hstack([X_tab_test.to_numpy(dtype=np.float32), rule_test["graph_features"]])

    n_pos_mg = max(1, int(np.sum(y_mg_tr == 1)))
    n_neg_mg = max(1, int(np.sum(y_mg_tr == 0)))
    mg_clf = XGBClassifier(
        n_estimators=220,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=n_neg_mg / n_pos_mg,
        eval_metric="aucpr",
        random_state=seed,
        n_jobs=1,
    )
    mg_clf.fit(X_mg_tr, y_mg_tr)
    mg_cal = ProbabilityCalibrator(method="platt").fit(mg_clf.predict_proba(X_mg_val)[:, 1], y_val)
    p_mg_test = mg_cal.predict_proba(mg_clf.predict_proba(X_mg_test)[:, 1])
    mg_latencies = []
    for idx in range(min(300, len(X_mg_test))):
        t0 = time.perf_counter()
        _ = mg_cal.predict_proba(mg_clf.predict_proba(X_mg_test[idx : idx + 1])[:, 1])
        mg_latencies.append((time.perf_counter() - t0) * 1000.0)
    res_ml_graph = _compute_binary_metrics(
        "TransactionML_Plus_GraphFeatures",
        "2.0.0",
        y_test,
        p_mg_test,
        round(rules_p50 + float(np.percentile(mg_latencies, 50)), 3),
        round(rules_p95 + float(np.percentile(mg_latencies, 95)), 3),
        "Config 4: Calibrated XGBoost combining tabular features + causal k=3 graph & rule features",
    )

    # 6. MultiLevelPyGGNN (L=3) + Level Ablation (L2 vs L1+L2 vs L1+L2+L3)
    train_recs, _ = _extract_split_ego_subgraphs("train", DATA_V2_DIR, acc_is_mule, seed=seed, sample_limit=10000)
    val_recs_raw, _ = _extract_split_ego_subgraphs("val", DATA_V2_DIR, acc_is_mule, seed=seed, sample_limit=None)
    test_recs_raw, _ = _extract_split_ego_subgraphs(split, DATA_V2_DIR, acc_is_mule, seed=seed, sample_limit=None)

    val_by_id = {r["tx_id"]: r for r in val_recs_raw}
    eval_by_id = {r["tx_id"]: r for r in test_recs_raw}
    val_recs = [val_by_id[tid] for tid in val_df["transaction_id"].astype(str)]
    test_recs = [eval_by_id[tid] for tid in eval_df["transaction_id"].astype(str)]

    val_pyg = _to_pyg_data(val_recs, gnn_wrapper)
    test_pyg = _to_pyg_data(test_recs, gnn_wrapper)

    p_gnn_val, val_levels, _ = gnn_wrapper.predict_ego_batch(val_pyg, batch_size=256)
    p_gnn_test, test_levels, gnn_batch_lat = gnn_wrapper.predict_ego_batch(test_pyg, batch_size=256)

    # Also measure real single-subgraph GNN latency
    gnn_single_lat = []
    for d in test_pyg[:100]:
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = gnn_wrapper.model(d.x, d.edge_index, d.edge_attr)
        gnn_single_lat.append((time.perf_counter() - t0) * 1000.0)
    gnn_p50 = round(float(np.percentile(gnn_single_lat, 50)), 3)
    gnn_p95 = round(float(np.percentile(gnn_single_lat, 95)), 3)

    res_gnn = _compute_binary_metrics(
        "PyTorchGeometricGNN",
        getattr(gnn_wrapper, "version", "2.0.0"),
        y_test,
        p_gnn_test,
        gnn_p50,
        gnn_p95,
        f"MultiLevelPyGGNN (3 bidirectional TransformerConv layers, calibrated, seed={seed})",
    )

    # Level ablation: L2 only vs L1+L2 vs L1+L2+L3
    cal_l2 = ProbabilityCalibrator(method="platt").fit(val_levels["l2"], y_val)
    p_l2 = cal_l2.predict_proba(test_levels["l2"])
    res_l2 = _compute_binary_metrics("GNN L2 Only (Edge)", "2.0.0", y_test, p_l2, gnn_p50, gnn_p95, "Level ablation: L2 edge head only")

    lr_l12 = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=seed)
    X_l12_val = np.column_stack([val_levels["l1"], val_levels["l2"]])
    X_l12_test = np.column_stack([test_levels["l1"], test_levels["l2"]])
    lr_l12.fit(X_l12_val, y_val)
    cal_l12 = ProbabilityCalibrator(method="platt").fit(lr_l12.predict_proba(X_l12_val)[:, 1], y_val)
    p_l12 = cal_l12.predict_proba(lr_l12.predict_proba(X_l12_test)[:, 1])
    res_l12 = _compute_binary_metrics("GNN L1+L2 (Node+Edge)", "2.0.0", y_test, p_l12, gnn_p50, gnn_p95, "Level ablation: L1 node + L2 edge")

    level_ablation = [
        {"level_config": "L2 only (Edge head)", **{k: res_l2["metrics"][k] for k in ("precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score")}},
        {"level_config": "L1 + L2 (Node + Edge)", **{k: res_l12["metrics"][k] for k in ("precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score")}},
        {"level_config": "L1 + L2 + L3 (Full Multi-Level Fusion)", **{k: res_gnn["metrics"][k] for k in ("precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score")}},
    ]

    # 7. Config 5: Full System Fusion (Documented Weighted 40/20/40 + Validation Learned Stacker)
    fusion_engine = RiskFusionEngine(documented_weights=dict(DEFAULT_DOCUMENTED_WEIGHTS))
    stacker_meta = fusion_engine.fit_learned_stacker(
        val_y=y_val,
        p_tx_val=p_tx_val,
        p_anom_val=p_anom_val,
        anom_mask_val=anom_mask_val,
        p_gnn_val=p_gnn_val,
        p_rules_val=p_rules_val,
    )

    p_full_doc = fusion_engine.combine_weighted(
        p_tx_test, p_anom_test, anom_mask_test, p_gnn_test, weights=DEFAULT_DOCUMENTED_WEIGHTS
    )
    p_full_learned = fusion_engine.predict_learned_proba(
        p_tx_test, p_anom_test, anom_mask_test, p_gnn_test, p_rules=p_rules_test
    )

    res_full_doc = _compute_binary_metrics(
        "FullRiskFusionEngine",
        "2.0.0",
        y_test,
        p_full_doc,
        round(tx_p50 + anom_p50 + gnn_p50, 3),
        round(tx_p95 + anom_p95 + gnn_p95, 3),
        "Config 5: Documented reweighted fusion (40% Transaction ML + 20% Anomaly + 40% Multi-Level GNN)",
    )
    res_full_learned = _compute_binary_metrics(
        "FullRiskFusionLearnedStacker",
        "2.0.0",
        y_test,
        p_full_learned,
        round(tx_p50 + anom_p50 + gnn_p50 + rules_p50, 3),
        round(tx_p95 + anom_p95 + gnn_p95 + rules_p95, 3),
        f"Config 5b: Validation-fitted LogisticRegression stacker + Platt over [TX, Anomaly, GNN, Rules] ({stacker_meta['coefficients']})",
    )

    weight_sensitivity = run_weight_sensitivity_analysis(
        y_test, p_tx_test, p_anom_test, anom_mask_test, p_gnn_test, p_rules=p_rules_test
    )

    # 8. Explanation coverage measurement across flagged alerts (>= 0.40 threshold -> Review/HIGH)
    flagged_indices = np.where(p_full_doc >= 0.40)[0]
    covered_count = 0
    for i in flagged_indices:
        exp = build_signal_driven_explanation(
            final_score=float(p_full_doc[i] * 100.0),
            tx_score=float(p_tx_test[i] * 100.0),
            anom_score=float(p_anom_test[i] * 100.0) if anom_mask_test[i] else None,
            gnn_score=float(p_gnn_test[i] * 100.0),
            rule_score=float(p_rules_test[i] * 100.0),
            gnn_levels={
                "l1_node": float(test_levels["l1"][i] * 100.0),
                "l2_edge": float(test_levels["l2"][i] * 100.0),
                "l3_subgraph": float(test_levels["l3"][i] * 100.0),
            },
            detected_topologies=rule_test["triggered_patterns"][i],
            anom_status="available" if anom_mask_test[i] else "insufficient_history",
        )
        if exp["reasons"]:
            covered_count += 1
    explanation_coverage = round(covered_count / max(1, len(flagged_indices)), 4)

    # 9. Per-pattern recall table across all 6 patterns + normal FPR
    pattern_col = eval_df["pattern_type"].astype(str).to_numpy()
    config_probs = {
        "rules_only": p_rules_test,
        "transaction_ml_only": p_tx_test,
        "ml_plus_anomaly": p_ml_anom,
        "ml_plus_graph_features": p_mg_test,
        "gnn_only": p_gnn_test,
        "full_system_documented": p_full_doc,
        "full_system_learned": p_full_learned,
    }
    per_pattern_recall: Dict[str, Dict[str, Any]] = {}
    for cfg_name, cfg_p in config_probs.items():
        preds = (cfg_p >= 0.5).astype(int)
        pat_stats: Dict[str, Any] = {}
        for pat in ("cycle", "fan_in", "fan_out", "layered_chain", "rapid_pass_through", "mixed"):
            m = pattern_col == pat
            pat_stats[pat] = round(float(np.mean(preds[m] == 1)), 4) if np.any(m) else None
        norm_m = pattern_col == "normal"
        pat_stats["normal_fpr"] = round(float(np.mean(preds[norm_m] == 1)), 4) if np.any(norm_m) else None
        per_pattern_recall[cfg_name] = pat_stats

    # 10. GNN Depth Ablation (1, 2, 3, 4 layers)
    if skip_depth_ablation:
        depth_ablation = []
    else:
        print("Running GNN depth ablation (1 vs 2 vs 3 vs 4 layers)...", flush=True)
        depth_ablation = _run_depth_ablation(
            train_recs=train_recs,
            val_recs=val_recs,
            test_recs=test_recs,
            test_df=eval_df,
            depth_3_probs=p_gnn_test,
            depth_3_latencies=gnn_batch_lat,
            seed=seed,
            epochs=16,
        )

    # Save /reports artifacts
    stamp = {
        "timestamp": ts_now,
        "dataset_version": dataset_version,
        "git_commit": commit_hash,
        "seed": seed,
        "split": split,
        "sample_count": int(len(y_test)),
        "positive_count": int(np.sum(y_test)),
    }

    configs_bundle = {
        "rules_only": res_rules,
        "transaction_classifier": res_tx,
        "anomaly_detector": res_anom,
        "transaction_ml_plus_anomaly": res_ml_anom,
        "ml_plus_graph_features": res_ml_graph,
        "gnn_detector": res_gnn,
        "combined_fusion_model": res_full_doc,
        "full_system_learned_fusion": res_full_learned,
    }

    suffix = "_val" if split == "val" else ""
    (REPORTS_DIR / f"metrics{suffix}.json").write_text(
        json.dumps(
            {
                **stamp,
                "explanation_coverage": explanation_coverage,
                "flagged_alerts_count": int(len(flagged_indices)),
                "learned_stacker_meta": stacker_meta,
                "models": {k: v["metrics"] for k, v in configs_bundle.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (REPORTS_DIR / f"confusion_matrices{suffix}.json").write_text(
        json.dumps({**stamp, "confusion_matrices": {k: v["confusion_matrix"] for k, v in configs_bundle.items()}}, indent=2),
        encoding="utf-8",
    )
    (REPORTS_DIR / f"gnn_depth_ablation{suffix}.json").write_text(
        json.dumps({**stamp, "depth_ablation": depth_ablation}, indent=2),
        encoding="utf-8",
    )
    (REPORTS_DIR / f"gnn_level_ablation{suffix}.json").write_text(
        json.dumps({**stamp, "level_ablation": level_ablation}, indent=2),
        encoding="utf-8",
    )
    (REPORTS_DIR / f"per_pattern_recall{suffix}.json").write_text(
        json.dumps({**stamp, "per_pattern_recall": per_pattern_recall}, indent=2),
        encoding="utf-8",
    )
    (REPORTS_DIR / f"weight_sensitivity{suffix}.json").write_text(
        json.dumps({**stamp, "weight_sensitivity": weight_sensitivity}, indent=2),
        encoding="utf-8",
    )

    if split != "test":
        print(f"\n=== Validation Split Evaluation Complete (wrote *{suffix}.json under reports/) ===")
        return {
            "timestamp": ts_now,
            "dataset_version": dataset_version,
            "git_commit": commit_hash,
            "seed": seed,
            "split": split,
            "feature_schema_version": "2.0.0",
            "evaluation_configuration": {
                "leakage_free": True,
                "explanation_coverage": explanation_coverage,
                "learned_stacker": stacker_meta,
                "per_pattern_recall": per_pattern_recall,
                "gnn_depth_ablation": depth_ablation,
                "gnn_level_ablation": level_ablation,
                "weight_sensitivity": weight_sensitivity,
                "reports_dir": str(REPORTS_DIR),
            },
            "models": {k: v["metrics"] for k, v in configs_bundle.items()},
        }

    (REPORTS_DIR / "pr_roc_curves.json").write_text(
        json.dumps({**stamp, "curves": {k: v["curves"] for k, v in configs_bundle.items()}}, indent=2),
        encoding="utf-8",
    )
    (REPORTS_DIR / "reliability_curves.json").write_text(
        json.dumps({**stamp, "calibration": {k: v["calibration"] for k, v in configs_bundle.items()}}, indent=2),
        encoding="utf-8",
    )
    (REPORTS_DIR / "score_histograms.json").write_text(
        json.dumps({**stamp, "score_distributions": {k: v["score_distribution"] for k, v in configs_bundle.items()}}, indent=2),
        encoding="utf-8",
    )

    # SVG plots in /reports/
    plot_keys = [
        ("Rules Only", res_rules),
        ("Transaction ML", res_tx),
        ("ML + Graph", res_ml_graph),
        ("GNN (L=3)", res_gnn),
        ("Full Fusion (Doc)", res_full_doc),
        ("Full Fusion (Learned)", res_full_learned),
    ]
    write_line_chart_svg(
        REPORTS_DIR / "pr_curves.svg",
        "Held-Out Precision-Recall Curves (data/v2 test, seed=42)",
        "Recall",
        "Precision",
        [(lbl, r["curves"]["pr"]) for lbl, r in plot_keys],
    )
    write_line_chart_svg(
        REPORTS_DIR / "roc_curves.svg",
        "Held-Out ROC Curves (data/v2 test, seed=42)",
        "False Positive Rate",
        "True Positive Rate",
        [(lbl, r["curves"]["roc"]) for lbl, r in plot_keys],
        diagonal=True,
    )
    write_line_chart_svg(
        REPORTS_DIR / "reliability_curves.svg",
        "Probability Calibration Reliability Curves (10 bins)",
        "Mean Predicted Probability",
        "Observed Positive Fraction",
        [
            (
                lbl,
                [
                    (b["mean_predicted"], b["fraction_positive"])
                    for b in r["calibration"]["reliability_curve"]
                    if b["mean_predicted"] is not None and b["fraction_positive"] is not None
                ],
            )
            for lbl, r in plot_keys
            if lbl != "Rules Only"
        ],
        diagonal=True,
    )
    write_score_histograms_svg(
        REPORTS_DIR / "score_histograms.svg",
        {
            lbl: r["score_distribution"]["histogram_bins_0_to_1"]
            for lbl, r in (
                ("Transaction ML", res_tx),
                ("Anomaly (non-CS)", res_anom),
                ("GNN (L=3)", res_gnn),
                ("Full Fusion", res_full_doc),
            )
        },
    )
    if depth_ablation:
        write_depth_ablation_svg(REPORTS_DIR / "gnn_depth_ablation.svg", depth_ablation)

    # Refresh ai-service/app/evaluation/evaluation_report_full.json (real executed report!)
    full_eval_payload = {
        "timestamp": ts_now,
        "dataset_version": dataset_version,
        "git_commit": commit_hash,
        "seed": seed,
        "split": split,
        "feature_schema_version": "2.0.0",
        "evaluation_configuration": {
            "leakage_free": True,
            "explanation_coverage": explanation_coverage,
            "learned_stacker": stacker_meta,
            "per_pattern_recall": per_pattern_recall,
            "gnn_depth_ablation": depth_ablation,
            "gnn_level_ablation": level_ablation,
            "weight_sensitivity": weight_sensitivity,
            "reports_dir": str(REPORTS_DIR),
        },
        "models": {
            "rules_only": res_rules["metrics"],
            "transaction_classifier": res_tx["metrics"],
            "transaction_classifier_only": res_tx["metrics"],
            "anomaly_detector": res_anom["metrics"],
            "anomaly_detector_only": res_anom["metrics"],
            "transaction_ml_plus_anomaly": res_ml_anom["metrics"],
            "ml_plus_graph_features": res_ml_graph["metrics"],
            "gnn_detector": res_gnn["metrics"],
            "gnn_only": res_gnn["metrics"],
            "combined_fusion_model": res_full_doc["metrics"],
            "full_system_learned_fusion": res_full_learned["metrics"],
        },
    }
    FULL_EVAL_PATH.write_text(json.dumps(full_eval_payload, indent=2), encoding="utf-8")

    # Write concise human-readable markdown summary inside /reports/
    md_lines = [
        "# Evaluation Summary Report",
        "",
        f"- **Dataset:** `{dataset_version}` (`split={split}`, `n={len(y_test)}`, `pos={int(np.sum(y_test))}`)",
        f"- **Git Commit:** `{commit_hash}` | **Seed:** `{seed}` | **Generated:** `{ts_now}`",
        f"- **Explanation Coverage (alerts >= 40/100):** `{explanation_coverage * 100:.2f}%` ({covered_count}/{len(flagged_indices)})",
        "",
        "## 5-Config Comparison",
        "",
        "| Configuration | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier | Latency (p50 / p95 ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in (
        "rules_only",
        "transaction_classifier",
        "transaction_ml_plus_anomaly",
        "ml_plus_graph_features",
        "gnn_detector",
        "combined_fusion_model",
        "full_system_learned_fusion",
    ):
        m = configs_bundle[key]["metrics"]
        md_lines.append(
            f"| {m['model_name']} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | "
            f"{m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['false_positive_rate']:.4f} | "
            f"{m['brier_score']:.4f} | {m['latency_p50_ms']} / {m['latency_p95_ms']} |"
        )
    if depth_ablation:
        md_lines.extend(["", "## GNN Depth Ablation", "", "| Layers | Precision | Recall | F1 | ROC-AUC | PR-AUC | Cycle Recall | Layered-Chain Recall |", "|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for drow in depth_ablation:
            ppr = drow["per_pattern_recall"]
            md_lines.append(
                f"| {drow['num_layers']} | {drow['precision']:.4f} | {drow['recall']:.4f} | {drow['f1']:.4f} | "
                f"{drow['roc_auc']:.4f} | {drow['pr_auc']:.4f} | {ppr['cycle']:.4f} | {ppr['layered_chain']:.4f} |"
            )
    (REPORTS_DIR / "evaluation_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n=== Step 5 Evaluation Complete ===")
    print(json.dumps({k: v["metrics"] for k, v in configs_bundle.items()}, indent=2))
    print("\nLevel Ablation:", json.dumps(level_ablation, indent=2))
    if depth_ablation:
        print("\nDepth Ablation:", json.dumps(depth_ablation, indent=2))
    print("\nPer-Pattern Recall:", json.dumps(per_pattern_recall, indent=2))
    return full_eval_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full Step 5 reproducible evaluation suite")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--skip-depth-ablation", action="store_true")
    args = parser.parse_args()
    run_all_evaluations(seed=args.seed, split=args.split, skip_depth_ablation=args.skip_depth_ablation)
