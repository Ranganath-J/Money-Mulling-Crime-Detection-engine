"""Step 4 training & calibration script for MultiLevelPyGGNN on data/v2/."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.config import settings
from app.features.graph_features import (
    DynamicHeteroGraphBuilder,
    compute_subgraph_feature_bundle,
)
from app.models.calibration import (
    compute_calibration_metrics,
    summarize_score_distribution,
)
from app.models.gnn_detector import (
    EDGE_FEAT_DIM,
    NODE_FEAT_DIM,
    GNNModelWrapper,
)
from app.services.model_registry import registry


DATA_V2_DIR = BASE_DIR / "data" / "v2"


def _git_commit_hash() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(BASE_DIR.parent),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _extract_split_ego_subgraphs(
    split_name: str,
    data_dir: Path,
    acc_is_mule: Dict[str, float],
    seed: int = 42,
    sample_limit: Optional[int] = None,
    k_hops: int = 3,
    time_window_hours: float = 168.0,
) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    """Build strictly causal k=3 ego-subgraphs for transactions inside one isolated split."""
    df = pd.read_csv(data_dir / f"{split_name}_transactions.csv")
    if sample_limit is not None and len(df) > sample_limit:
        # Stratified sample preserving exact class/pattern proportions
        rng = np.random.default_rng(seed)
        indices: List[int] = []
        for _, grp in df.groupby("pattern_type", sort=True):
            take_n = max(1, int(round(len(grp) * (sample_limit / len(df)))))
            take_n = min(take_n, len(grp))
            chosen = rng.choice(grp.index.to_numpy(), size=take_n, replace=False)
            indices.extend(chosen.tolist())
        df = df.loc[sorted(indices)].reset_index(drop=True)

    builder = DynamicHeteroGraphBuilder.from_v2_split(data_dir, split=split_name)
    tx_label_map = dict(zip(df["transaction_id"].astype(str), df["label"].astype(float)))
    records: List[Dict[str, Any]] = []

    for row in df.to_dict("records"):
        tx_id = str(row["transaction_id"])
        src = str(row["sender_id"])
        dst = str(row["receiver_id"])
        sub = builder.extract_k_hop_subgraph(
            seed_nodes=[src, dst],
            k=k_hops,
            max_timestamp=row["timestamp"],
            time_window_hours=time_window_hours,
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
            owns_edges=sub.owns_edges,
            uses_edges=sub.uses_edges,
            pays_edges=sub.pays_edges,
            include_rules=False,
        )
        valid_edges = bundle["valid_edges"]
        target_mask = [e["id"] == tx_id for e in valid_edges]
        if not any(target_mask):
            continue

        node_y = np.asarray([float(acc_is_mule.get(aid, 0.0)) for aid in bundle["node_ids"]], dtype=np.float32)
        edge_y = np.asarray([float(tx_label_map.get(e["id"], 0.0)) for e in valid_edges], dtype=np.float32)
        records.append(
            {
                "tx_id": tx_id,
                "pattern_type": str(row.get("pattern_type") or "normal"),
                "target_y": float(row["label"]),
                "x_raw": bundle["node_features"][:, :NODE_FEAT_DIM],
                "edge_pairs": bundle["edge_pairs"],
                "edge_attr_raw": bundle["edge_features"][:, :EDGE_FEAT_DIM],
                "node_y": node_y,
                "edge_y": edge_y,
                "target_edge_mask": np.asarray(target_mask, dtype=bool),
            }
        )

    return records, df


def _to_pyg_data(records: List[Dict[str, Any]], wrapper: GNNModelWrapper) -> List[Data]:
    data_list: List[Data] = []
    for rec in records:
        x_t, e_t = wrapper.transform_tensors(rec["x_raw"], rec["edge_attr_raw"])
        edge_index_t = torch.tensor(rec["edge_pairs"], dtype=torch.long).t().contiguous()
        data = Data(
            x=x_t,
            edge_index=edge_index_t,
            edge_attr=e_t,
            node_y=torch.tensor(rec["node_y"], dtype=torch.float32),
            edge_y=torch.tensor(rec["edge_y"], dtype=torch.float32),
            target_edge_mask=torch.tensor(rec["target_edge_mask"], dtype=torch.bool),
            target_y=torch.tensor([rec["target_y"]], dtype=torch.float32),
            tx_id=rec["tx_id"],
            pattern_type=rec["pattern_type"],
        )
        data_list.append(data)
    return data_list


def train_and_evaluate_gnn(
    seed: int = 42,
    num_layers: int = 3,
    epochs: int = 24,
    batch_size: int = 128,
    train_limit: Optional[int] = 10000,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    _seed_everything(seed)
    manifest = json.loads((DATA_V2_DIR / "manifest.json").read_text(encoding="utf-8"))
    dataset_version = manifest["dataset_version"]
    commit_hash = _git_commit_hash()

    entities = json.loads((DATA_V2_DIR / "entities.json").read_text(encoding="utf-8"))
    acc_is_mule = {str(a["account_id"]): float(a["is_mule"]) for a in entities["accounts"]}

    print(
        f"Training MultiLevelPyGGNN (layers={num_layers}, seed={seed}, epochs={epochs}, "
        f"dataset={dataset_version}, commit={commit_hash})"
    )

    train_recs, _ = _extract_split_ego_subgraphs(
        "train", DATA_V2_DIR, acc_is_mule, seed=seed, sample_limit=train_limit
    )
    val_recs, _ = _extract_split_ego_subgraphs(
        "val", DATA_V2_DIR, acc_is_mule, seed=seed, sample_limit=None
    )
    test_recs, _ = _extract_split_ego_subgraphs(
        "test", DATA_V2_DIR, acc_is_mule, seed=seed, sample_limit=None
    )

    print(
        f"Causal k=3 subgraphs extracted: Train={len(train_recs)} "
        f"(pos={sum(int(r['target_y']) for r in train_recs)}), "
        f"Val={len(val_recs)} (pos={sum(int(r['target_y']) for r in val_recs)}), "
        f"Test={len(test_recs)} (pos={sum(int(r['target_y']) for r in test_recs)})"
    )

    wrapper = GNNModelWrapper(num_layers=num_layers)
    all_train_x = np.concatenate([r["x_raw"] for r in train_recs], axis=0)
    all_train_e = np.concatenate([r["edge_attr_raw"] for r in train_recs], axis=0)
    wrapper.fit_scalers(all_train_x, all_train_e)

    train_data = _to_pyg_data(train_recs, wrapper)
    val_data = _to_pyg_data(val_recs, wrapper)
    test_data = _to_pyg_data(test_recs, wrapper)

    val_y = np.asarray([int(d.target_y.item()) for d in val_data], dtype=int)
    test_y = np.asarray([int(d.target_y.item()) for d in test_data], dtype=int)

    pos_edges = sum(float(r["target_y"]) for r in train_recs)
    neg_edges = max(1.0, len(train_recs) - pos_edges)
    edge_pos_weight = torch.tensor([min(8.0, neg_edges / max(1.0, pos_edges))], dtype=torch.float32)

    all_node_y = np.concatenate([r["node_y"] for r in train_recs], axis=0)
    pos_nodes = float(np.sum(all_node_y))
    neg_nodes = max(1.0, float(len(all_node_y) - pos_nodes))
    node_pos_weight = torch.tensor([min(8.0, neg_nodes / max(1.0, pos_nodes))], dtype=torch.float32)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(wrapper.model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_pr_auc = -1.0
    best_epoch = 0
    best_state_dict: Optional[Dict[str, torch.Tensor]] = None
    learning_curve: List[Dict[str, Any]] = []
    patience = 7
    no_improve = 0

    for ep in range(1, epochs + 1):
        wrapper.model.train()
        total_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            optimizer.zero_grad()
            out = wrapper.model(batch.x, batch.edge_index, batch.edge_attr, batch=batch.batch)
            mask = batch.target_edge_mask
            tgt_y = batch.target_y.view(-1)

            loss_final = F.binary_cross_entropy_with_logits(
                out["final_logits"][mask], tgt_y, pos_weight=edge_pos_weight
            )
            loss_l2 = F.binary_cross_entropy_with_logits(
                out["edge_logits"][mask], tgt_y, pos_weight=edge_pos_weight
            )
            loss_l1 = F.binary_cross_entropy_with_logits(
                out["node_logits"], batch.node_y.view(-1), pos_weight=node_pos_weight
            )
            loss_l3 = F.binary_cross_entropy_with_logits(
                out["subgraph_logits"].view(-1), tgt_y, pos_weight=edge_pos_weight
            )
            loss = loss_final + 0.5 * loss_l1 + 0.5 * loss_l2 + 0.4 * loss_l3
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapper.model.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        val_raw_probs, val_levels, _ = wrapper.predict_ego_batch(val_data, batch_size=256)
        val_pr_auc = float(average_precision_score(val_y, val_raw_probs))
        val_roc_auc = float(roc_auc_score(val_y, val_raw_probs))
        avg_loss = total_loss / max(1, n_batches)
        learning_curve.append(
            {
                "epoch": ep,
                "train_loss": round(avg_loss, 4),
                "val_pr_auc": round(val_pr_auc, 4),
                "val_roc_auc": round(val_roc_auc, 4),
            }
        )

        if val_pr_auc > best_val_pr_auc + 1e-4:
            best_val_pr_auc = val_pr_auc
            best_epoch = ep
            best_state_dict = {k: v.detach().clone() for k, v in wrapper.model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if ep == 1 or ep % 4 == 0 or ep == epochs:
            print(
                f"  Epoch {ep:02d}/{epochs:02d} | loss={avg_loss:.4f} | "
                f"val_pr_auc={val_pr_auc:.4f} | val_roc_auc={val_roc_auc:.4f}",
                flush=True,
            )
        if no_improve >= patience and ep >= 10:
            print(f"  Early stopping at epoch {ep} (best epoch={best_epoch}, val_pr_auc={best_val_pr_auc:.4f})", flush=True)
            break

    if best_state_dict is not None:
        wrapper.model.load_state_dict(best_state_dict)

    # Validation probability calibration (Platt scaling on raw final probabilities)
    val_raw_probs, _, _ = wrapper.predict_ego_batch(val_data, batch_size=256)
    wrapper.fit_calibrator(val_raw_probs, val_y)
    wrapper.is_fitted = True

    # Held-out test evaluation
    test_probs, test_levels, test_latencies = wrapper.predict_ego_batch(test_data, batch_size=256)
    test_pred = (test_probs >= 0.5).astype(int)
    tn = int(np.sum((test_y == 0) & (test_pred == 0)))
    fp = int(np.sum((test_y == 0) & (test_pred == 1)))
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    cal_metrics = compute_calibration_metrics(test_y, test_probs)
    dist_metrics = summarize_score_distribution(test_probs)
    p50 = round(float(np.percentile(test_latencies, 50)), 3)
    p95 = round(float(np.percentile(test_latencies, 95)), 3)

    level_metrics = {}
    for lvl_name, lvl_probs in test_levels.items():
        if lvl_name == "raw_final":
            continue
        level_metrics[lvl_name] = {
            "roc_auc": round(float(roc_auc_score(test_y, lvl_probs)), 4),
            "pr_auc": round(float(average_precision_score(test_y, lvl_probs)), 4),
        }

    test_eval_dict = {
        "model_name": wrapper.name,
        "model_version": wrapper.version,
        "status": "evaluated",
        "sample_count": int(len(test_y)),
        "positive_count": int(np.sum(test_y)),
        "negative_count": int(len(test_y) - np.sum(test_y)),
        "precision": round(float(precision_score(test_y, test_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(test_y, test_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(test_y, test_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(test_y, test_probs)), 4),
        "pr_auc": round(float(average_precision_score(test_y, test_probs)), 4),
        "false_positive_rate": round(fpr, 4),
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "notes": (
            f"MultiLevelPyGGNN (layers={num_layers}, seed={seed}, brier={cal_metrics['brier_score']}, "
            f"unique_scores={dist_metrics['unique_presentation_scores']})"
        ),
    }

    print(
        f"Test metrics (n={len(test_y)}): precision={test_eval_dict['precision']}, "
        f"recall={test_eval_dict['recall']}, f1={test_eval_dict['f1']}, "
        f"roc_auc={test_eval_dict['roc_auc']}, pr_auc={test_eval_dict['pr_auc']}, "
        f"brier={cal_metrics['brier_score']}, ece={cal_metrics['ece']}, "
        f"p50={p50}ms, p95={p95}ms"
    )
    print(f"Level AUCs on test: {level_metrics}")
    print(f"Test score distribution: {dist_metrics}")

    if save_artifacts:
        settings.model_dir.mkdir(parents=True, exist_ok=True)
        ts_now = datetime.now(timezone.utc).isoformat()
        extra_meta = {
            "dataset_version": dataset_version,
            "git_commit": commit_hash,
            "seed": seed,
            "best_epoch": best_epoch,
            "val_pr_auc": round(best_val_pr_auc, 4),
            "learning_curve": learning_curve,
            "test_metrics": test_eval_dict,
            "level_metrics": level_metrics,
            "calibration": cal_metrics,
            "score_distribution": dist_metrics,
            "timestamp": ts_now,
        }
        wrapper.save_checkpoint(settings.gnn_model_path, extra_meta=extra_meta)

        registry.register_model(
            model_key="gnn_detector",
            name=wrapper.name,
            version=wrapper.version,
            artifact_path=settings.gnn_model_path,
            dataset_version=dataset_version,
            git_commit=commit_hash,
            seed=seed,
            metrics=test_eval_dict,
            extra={
                "num_layers": num_layers,
                "best_epoch": best_epoch,
                "calibration": cal_metrics,
                "level_metrics": level_metrics,
                "score_distribution": dist_metrics,
            },
        )

        eval_path = BASE_DIR / "app" / "evaluation" / "evaluation_metrics_2a3.json"
        eval_payload = {
            "timestamp": ts_now,
            "dataset_version": dataset_version,
            "git_commit": commit_hash,
            "seed": seed,
            "split": "test",
            "arch": "MultiLevelPyGGNN",
            "num_layers": num_layers,
            "best_epoch": best_epoch,
            "learning_curve": learning_curve,
            "gnn_metrics": test_eval_dict,
            "level_metrics": level_metrics,
            "calibration": cal_metrics,
            "score_distribution": dist_metrics,
        }
        eval_path.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
        print(f"Saved checkpoint to {settings.gnn_model_path} and metrics to {eval_path}")

    return {
        "metrics": test_eval_dict,
        "level_metrics": level_metrics,
        "calibration": cal_metrics,
        "score_distribution": dist_metrics,
        "learning_curve": learning_curve,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MultiLevelPyGGNN on v2 causal k=3 subgraphs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-limit", type=int, default=10000)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    train_and_evaluate_gnn(
        seed=args.seed,
        num_layers=args.num_layers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        train_limit=None if args.train_limit <= 0 else args.train_limit,
        save_artifacts=not args.no_save,
    )
