"""Multi-level bidirectional PyTorch Geometric GNN for money-muling detection.

Architecture (`v2.0.0`):
- >= 3 message-passing layers (default ``num_layers=3``, configurable ``1..4`` for depth ablation)
  built with PyTorch Geometric ``TransformerConv(edge_dim=...)`` + LayerNorm + residual skips + Dropout.
- Bidirectional message passing (forward transfers with ``+1.0`` direction flag and reverse transfers
  with ``-1.0`` direction flag) so suspicion flows both downstream and upstream.
- Three distinct supervised analysis levels:
  - L1 (Node, 1-hop): ``node_head`` over Layer-1 embeddings -> ``node_mule_prob`` per account.
  - L2 (Edge, path): ``edge_head`` over ``[h_src, h_dst, h_src - h_dst, edge_emb]`` -> ``edge_suspicion``.
  - L3 (Subgraph, 3+ hops): ``subgraph_head`` over ``global_mean_pool || global_max_pool`` -> ``subgraph_risk``.
- Learned fusion head combining L1, L2, and L3 logits into final edge probability.
- Train-only ``StandardScaler`` for node/edge inputs + validation Platt probability calibration.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import time
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv, global_mean_pool, global_max_pool

from ..features.graph_features import (
    GNN_EDGE_FEATURE_NAMES,
    GNN_NODE_FEATURE_NAMES,
    compute_subgraph_feature_bundle,
)
from ..rules.graph_rules import GraphRuleEngine
from ..schemas.evaluation import EvaluationMetrics
from ..schemas.gnn import EdgeRiskScore, GNNPredictRequest, GNNPredictResponse
from .calibration import (
    ProbabilityCalibrator,
    compute_calibration_metrics,
    summarize_score_distribution,
)


NODE_FEAT_DIM = len(GNN_NODE_FEATURE_NAMES)  # 8 causal transfer-graph account features
EDGE_FEAT_DIM = len(GNN_EDGE_FEATURE_NAMES)  # 10 pure kinematic edge features


class MultiLevelPyGGNN(nn.Module):
    """Bidirectional multi-level PyG TransformerConv GNN with L1/L2/L3 heads + learned fusion."""

    def __init__(
        self,
        node_in_dim: int = NODE_FEAT_DIM,
        edge_in_dim: int = EDGE_FEAT_DIM,
        hidden_dim: int = 64,
        edge_emb_dim: int = 32,
        num_layers: int = 3,
        heads: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by heads")

        self.node_in_dim = int(node_in_dim)
        self.edge_in_dim = int(edge_in_dim)
        self.hidden_dim = int(hidden_dim)
        self.edge_emb_dim = int(edge_emb_dim)
        self.num_layers = int(num_layers)
        self.heads = int(heads)
        self.dropout_rate = float(dropout)

        self.node_encoder = nn.Sequential(
            nn.Linear(self.node_in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
        )
        # +1 dim for bidirectional direction flag (+1.0 forward, -1.0 reverse)
        self.edge_encoder = nn.Sequential(
            nn.Linear(self.edge_in_dim + 1, self.edge_emb_dim),
            nn.LayerNorm(self.edge_emb_dim),
            nn.GELU(),
        )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        head_out_dim = self.hidden_dim // self.heads
        for _ in range(self.num_layers):
            self.convs.append(
                TransformerConv(
                    in_channels=self.hidden_dim,
                    out_channels=head_out_dim,
                    heads=self.heads,
                    concat=True,
                    edge_dim=self.edge_emb_dim,
                    dropout=self.dropout_rate,
                )
            )
            self.norms.append(nn.LayerNorm(self.hidden_dim))
            self.dropouts.append(nn.Dropout(self.dropout_rate))

        # Level 1: Node mule classification head on Layer-1 (1-hop) representations
        self.node_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.LayerNorm(self.hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dim // 2, 1),
        )

        # Level 2: Edge suspicion head on deep embeddings + directional difference + edge embedding
        edge_head_in = (self.hidden_dim * 3) + self.edge_emb_dim
        self.edge_head = nn.Sequential(
            nn.Linear(edge_head_in, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dim, 1),
        )

        # Level 3: Subgraph pooling head (mean + max pool over k-hop subgraph nodes)
        self.subgraph_head = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dim, 1),
        )

        # Learned level-fusion head combining [L1_src, L1_dst, L2_edge, L3_subgraph] logits
        self.fusion_head = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass computing L1 node logits, L2 edge logits, L3 subgraph logits, and fused logits."""
        n_nodes = x.shape[0]
        if batch is None:
            batch = torch.zeros(n_nodes, dtype=torch.long, device=x.device)

        h = self.node_encoder(x)
        num_edges = int(edge_index.shape[1])

        if num_edges == 0:
            node_logits = self.node_head(h).squeeze(-1)
            pooled = torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1)
            subgraph_logits = self.subgraph_head(pooled).squeeze(-1)
            empty = torch.empty((0,), dtype=torch.float32, device=x.device)
            return {
                "node_embeddings": h,
                "node_logits": node_logits,
                "edge_logits": empty,
                "subgraph_logits": subgraph_logits,
                "final_logits": empty,
            }

        # Construct bidirectional edges so suspicion information flows both forward and backward
        fwd_flag = torch.ones((num_edges, 1), dtype=edge_attr.dtype, device=x.device)
        rev_flag = -torch.ones((num_edges, 1), dtype=edge_attr.dtype, device=x.device)
        fwd_attr = torch.cat([edge_attr, fwd_flag], dim=-1)
        rev_attr = torch.cat([edge_attr, rev_flag], dim=-1)

        rev_edge_index = torch.stack([edge_index[1], edge_index[0]], dim=0)
        bidir_edge_index = torch.cat([edge_index, rev_edge_index], dim=1)
        bidir_edge_emb = self.edge_encoder(torch.cat([fwd_attr, rev_attr], dim=0))
        fwd_edge_emb = bidir_edge_emb[:num_edges]

        h_l1: Optional[torch.Tensor] = None
        for idx, (conv, norm, drop) in enumerate(zip(self.convs, self.norms, self.dropouts)):
            msg = conv(h, bidir_edge_index, bidir_edge_emb)
            h = norm(h + drop(F.gelu(msg)))
            if idx == 0:
                h_l1 = h

        assert h_l1 is not None
        node_logits = self.node_head(h_l1).squeeze(-1)

        src, dst = edge_index[0], edge_index[1]
        edge_in = torch.cat([h[src], h[dst], h[src] - h[dst], fwd_edge_emb], dim=-1)
        edge_logits = self.edge_head(edge_in).squeeze(-1)

        pooled = torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1)
        subgraph_logits = self.subgraph_head(pooled).squeeze(-1)
        edge_batch = batch[src]
        edge_subgraph_logits = subgraph_logits[edge_batch]

        fusion_in = torch.stack(
            [node_logits[src], node_logits[dst], edge_logits, edge_subgraph_logits],
            dim=-1,
        )
        final_logits = self.fusion_head(fusion_in).squeeze(-1)

        return {
            "node_embeddings": h,
            "node_logits": node_logits,
            "edge_logits": edge_logits,
            "subgraph_logits": subgraph_logits,
            "final_logits": final_logits,
        }


# Backward-compatible symbol alias
MessagePassingGNN = MultiLevelPyGGNN


class GNNModelWrapper:
    """Wrapper managing MultiLevelPyGGNN checkpoints, train-only scalers, calibration, and inference."""

    def __init__(self, checkpoint_path: Optional[Path] = None, num_layers: int = 3):
        self.name = "PyTorchGeometricGNN"
        self.version = "2.0.0"
        self.device = torch.device("cpu")
        self.num_layers = int(num_layers)
        self.model_config: Dict[str, Any] = {
            "node_in_dim": NODE_FEAT_DIM,
            "edge_in_dim": EDGE_FEAT_DIM,
            "hidden_dim": 64,
            "edge_emb_dim": 32,
            "num_layers": self.num_layers,
            "heads": 4,
            "dropout": 0.15,
        }
        self.model = MultiLevelPyGGNN(**self.model_config).to(self.device)
        self.node_scaler = StandardScaler()
        self.edge_scaler = StandardScaler()
        self.scalers_fitted = False
        self.calibrator = ProbabilityCalibrator(method="platt")
        self.checkpoint_path = checkpoint_path
        self.is_fitted = False
        self.test_data_cache: Optional[Dict[str, Any]] = None
        self.cached_metrics: Optional[Dict[str, Any]] = None
        self.dataset_version: Optional[str] = None
        self.git_commit: Optional[str] = None
        self.seed: Optional[int] = None

    def fit_scalers(self, x_train: np.ndarray, edge_train: np.ndarray) -> None:
        self.node_scaler.fit(np.asarray(x_train, dtype=np.float32))
        self.edge_scaler.fit(np.asarray(edge_train, dtype=np.float32))
        # Guard against zero variance columns
        self.node_scaler.scale_ = np.where(self.node_scaler.scale_ < 1e-6, 1.0, self.node_scaler.scale_)
        self.edge_scaler.scale_ = np.where(self.edge_scaler.scale_ < 1e-6, 1.0, self.edge_scaler.scale_)
        self.scalers_fitted = True

    def transform_tensors(self, x_raw: np.ndarray, edge_raw: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        x_arr = np.asarray(x_raw, dtype=np.float32)
        e_arr = np.asarray(edge_raw, dtype=np.float32)
        if self.scalers_fitted:
            if len(x_arr) > 0:
                x_arr = self.node_scaler.transform(x_arr).astype(np.float32)
            if len(e_arr) > 0:
                e_arr = self.edge_scaler.transform(e_arr).astype(np.float32)
        return (
            torch.tensor(x_arr, dtype=torch.float32, device=self.device),
            torch.tensor(e_arr, dtype=torch.float32, device=self.device),
        )

    def fit_calibrator(self, val_raw_probs: np.ndarray, val_labels: np.ndarray) -> ProbabilityCalibrator:
        self.calibrator = ProbabilityCalibrator(method="platt").fit(val_raw_probs, val_labels)
        return self.calibrator

    def save_checkpoint(self, path: Path, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        meta = dict(extra_meta or {})
        self.dataset_version = meta.get("dataset_version", self.dataset_version)
        self.git_commit = meta.get("git_commit", self.git_commit)
        self.seed = meta.get("seed", self.seed)
        if "test_metrics" in meta:
            self.cached_metrics = meta["test_metrics"]

        checkpoint = {
            "version": self.version,
            "arch": "MultiLevelPyGGNN",
            "config": dict(self.model_config),
            "state_dict": self.model.state_dict(),
            "node_scaler_mean": self.node_scaler.mean_.tolist() if self.scalers_fitted else None,
            "node_scaler_scale": self.node_scaler.scale_.tolist() if self.scalers_fitted else None,
            "edge_scaler_mean": self.edge_scaler.mean_.tolist() if self.scalers_fitted else None,
            "edge_scaler_scale": self.edge_scaler.scale_.tolist() if self.scalers_fitted else None,
            "calibrator": self.calibrator.to_dict(),
            "meta": meta,
        }
        torch.save(checkpoint, path)
        self.checkpoint_path = path
        self.is_fitted = True

    def load_checkpoint(self, path: Path) -> bool:
        if not path.exists():
            self.is_fitted = False
            return False
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        config = checkpoint.get("config")
        if isinstance(config, dict) and checkpoint.get("arch") == "MultiLevelPyGGNN":
            self.model_config = config
            self.num_layers = int(config.get("num_layers", 3))
            self.model = MultiLevelPyGGNN(**self.model_config).to(self.device)

        self.version = str(checkpoint.get("version", self.version))
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

        if checkpoint.get("node_scaler_mean") is not None and checkpoint.get("node_scaler_scale") is not None:
            self.node_scaler.mean_ = np.asarray(checkpoint["node_scaler_mean"], dtype=np.float64)
            self.node_scaler.scale_ = np.asarray(checkpoint["node_scaler_scale"], dtype=np.float64)
            self.node_scaler.var_ = self.node_scaler.scale_ ** 2
            self.node_scaler.n_features_in_ = len(self.node_scaler.mean_)
            self.edge_scaler.mean_ = np.asarray(checkpoint["edge_scaler_mean"], dtype=np.float64)
            self.edge_scaler.scale_ = np.asarray(checkpoint["edge_scaler_scale"], dtype=np.float64)
            self.edge_scaler.var_ = self.edge_scaler.scale_ ** 2
            self.edge_scaler.n_features_in_ = len(self.edge_scaler.mean_)
            self.scalers_fitted = True

        if isinstance(checkpoint.get("calibrator"), dict):
            self.calibrator = ProbabilityCalibrator.from_dict(checkpoint["calibrator"])

        meta = checkpoint.get("meta", {})
        self.cached_metrics = meta.get("test_metrics")
        self.dataset_version = meta.get("dataset_version")
        self.git_commit = meta.get("git_commit")
        self.seed = meta.get("seed")
        self.is_fitted = True
        return True

    @staticmethod
    def _detect_graph_topologies(edge_index: List[Tuple[str, str]]) -> List[str]:
        """Deterministic NetworkX rule-assisted topology confirmation (backward-compatible helper)."""
        if not edge_index:
            return []
        synthetic_edges = [
            {
                "id": f"e_{idx}",
                "senderAccountId": src,
                "receiverAccountId": dst,
                "amount": 100.0,
                "timestamp": "2026-01-01T00:00:00+00:00",
            }
            for idx, (src, dst) in enumerate(edge_index)
        ]
        return GraphRuleEngine().analyze(synthetic_edges).detected_topologies

    def predict_subgraph(self, req: GNNPredictRequest) -> GNNPredictResponse:
        """Run 3-level bidirectional PyG GNN inference on candidate ego-subgraph."""
        if not self.is_fitted:
            return GNNPredictResponse(
                model_name=self.name,
                model_version=self.version,
                status="unavailable",
                score=None,
                transaction_id=req.target_transaction_id,
                subgraph_nodes_count=len(req.nodes),
                subgraph_edges_count=len(req.edges),
                error="GNN model is not trained or checkpoint is unavailable",
            )

        if len(req.nodes) == 0:
            return GNNPredictResponse(
                model_name=self.name,
                model_version=self.version,
                status="available",
                score=0.0,
                score_type="calibrated_probability" if self.calibrator.is_fitted else "relative_risk_score",
                transaction_id=req.target_transaction_id,
                subgraph_nodes_count=0,
                subgraph_edges_count=0,
                reasons=["Empty graph received; zero risk"],
            )

        if len(req.edges) == 0:
            return GNNPredictResponse(
                model_name=self.name,
                model_version=self.version,
                status="available",
                score=0.0,
                score_type="calibrated_probability" if self.calibrator.is_fitted else "relative_risk_score",
                transaction_id=req.target_transaction_id,
                subgraph_nodes_count=len(req.nodes),
                subgraph_edges_count=0,
                reasons=["No transaction edges in subgraph"],
            )

        requested_node_ids = {n.id for n in req.nodes}
        valid_req_edges = [e for e in req.edges if e.source in requested_node_ids and e.target in requested_node_ids]
        if len(valid_req_edges) == 0:
            return GNNPredictResponse(
                model_name=self.name,
                model_version=self.version,
                status="available",
                score=0.0,
                score_type="calibrated_probability" if self.calibrator.is_fitted else "relative_risk_score",
                transaction_id=req.target_transaction_id,
                subgraph_nodes_count=len(req.nodes),
                subgraph_edges_count=0,
                reasons=["No valid edges connected to nodes in graph"],
            )

        bundle = compute_subgraph_feature_bundle(
            nodes=[n.model_dump() for n in req.nodes],
            edges=[e.model_dump() for e in valid_req_edges],
            include_rules=True,
        )
        node_ids: List[str] = bundle["node_ids"]
        node_index_map: Dict[str, int] = bundle["node_index_map"]

        x_raw = bundle["node_features"][:, :NODE_FEAT_DIM]
        e_raw = bundle["edge_features"][:, :EDGE_FEAT_DIM]
        x_tensor, edge_attr_tensor = self.transform_tensors(x_raw, e_raw)
        edge_index_tensor = torch.tensor(bundle["edge_pairs"], dtype=torch.long, device=self.device).t().contiguous()
        batch_tensor = torch.zeros(len(node_ids), dtype=torch.long, device=self.device)

        self.model.eval()
        with torch.no_grad():
            outputs = self.model(x_tensor, edge_index_tensor, edge_attr_tensor, batch=batch_tensor)
            l1_probs = torch.sigmoid(outputs["node_logits"]).cpu().numpy()
            l2_probs = torch.sigmoid(outputs["edge_logits"]).cpu().numpy()
            l3_prob = float(torch.sigmoid(outputs["subgraph_logits"][0]).item())
            raw_final_probs = torch.sigmoid(outputs["final_logits"]).cpu().numpy()

        final_probs = (
            self.calibrator.predict_proba(raw_final_probs)
            if self.calibrator.is_fitted
            else raw_final_probs
        )
        score_type = "calibrated_probability" if self.calibrator.is_fitted else "relative_risk_score"

        rule_result = bundle["rule_result"]
        detected_topologies = list(rule_result.detected_topologies)

        node_scores = {
            nid: round(float(prob) * 100.0, 1)
            for nid, prob in zip(node_ids, l1_probs)
        }

        edge_risk_scores: List[EdgeRiskScore] = []
        target_idx: Optional[int] = None
        for idx, (prob, e) in enumerate(zip(final_probs, valid_req_edges)):
            tx_id = e.transaction_id or e.id or f"{e.source}_{e.target}_{idx}"
            score_val = round(float(prob) * 100.0, 1)
            edge_risk_scores.append(
                EdgeRiskScore(
                    transaction_id=tx_id,
                    edge_id=e.id or f"edge_{idx}",
                    source=e.source,
                    target=e.target,
                    amount=e.amount,
                    score=score_val,
                    pattern=detected_topologies[0] if detected_topologies else None,
                )
            )
            if req.target_transaction_id and (tx_id == req.target_transaction_id or e.id == req.target_transaction_id):
                target_idx = idx

        focus_idx = target_idx if target_idx is not None else (
            int(np.argmax(final_probs)) if len(final_probs) > 0 else 0
        )
        focus_edge = valid_req_edges[focus_idx]
        src_prob = float(l1_probs[node_index_map[focus_edge.source]])
        dst_prob = float(l1_probs[node_index_map[focus_edge.target]])
        l1_node_risk = round(max(src_prob, dst_prob) * 100.0, 1)
        l2_edge_risk = round(float(l2_probs[focus_idx]) * 100.0, 1)
        l3_subgraph_risk = round(l3_prob * 100.0, 1)
        overall_score = edge_risk_scores[focus_idx].score if edge_risk_scores else 0.0

        reasons: List[str] = []
        if detected_topologies:
            reasons.append(f"Network structure exhibits topologies: {', '.join(detected_topologies)}")
        if overall_score >= 60.0 or l3_subgraph_risk >= 60.0:
            reasons.append(
                f"Multi-level PyG GNN ({self.num_layers} layers) flagged flow risk "
                f"(L1 node={l1_node_risk}/100, L2 edge={l2_edge_risk}/100, L3 subgraph={l3_subgraph_risk}/100)"
            )
        else:
            reasons.append(
                f"Multi-level PyG GNN ({self.num_layers} layers) assessed subgraph flow "
                f"(L1={l1_node_risk}/100, L2={l2_edge_risk}/100, L3={l3_subgraph_risk}/100)"
            )

        return GNNPredictResponse(
            model_name=self.name,
            model_version=self.version,
            status="available",
            score=overall_score,
            score_type=score_type,
            l1_node_risk=l1_node_risk,
            l2_edge_risk=l2_edge_risk,
            l3_subgraph_risk=l3_subgraph_risk,
            node_scores=node_scores,
            level_scores={
                "l1_node": l1_node_risk,
                "l2_edge": l2_edge_risk,
                "l3_subgraph": l3_subgraph_risk,
                "final_gnn": overall_score,
            },
            transaction_id=req.target_transaction_id,
            subgraph_nodes_count=len(req.nodes),
            subgraph_edges_count=len(valid_req_edges),
            edge_scores=edge_risk_scores,
            detected_topologies=detected_topologies,
            evidence={
                "target_score": overall_score if target_idx is not None else None,
                "score_type": score_type,
                "num_layers": self.num_layers,
                "l1_node_risk": l1_node_risk,
                "l2_edge_risk": l2_edge_risk,
                "l3_subgraph_risk": l3_subgraph_risk,
                "topologies": detected_topologies,
                "rule_score": rule_result.rule_score,
                "rule_findings_count": len(rule_result.findings),
                "scored_edges_count": len(edge_risk_scores),
                "hetero_counts": bundle["hetero_counts"],
            },
            reasons=reasons,
        )

    def predict_ego_batch(self, pyg_data_list: Sequence[Any], batch_size: int = 128) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray]:
        """Run batched PyG inference returning calibrated target edge probabilities and per-graph latencies."""
        from torch_geometric.loader import DataLoader

        self.model.eval()
        raw_final_list: List[float] = []
        l1_target_list: List[float] = []
        l2_target_list: List[float] = []
        l3_list: List[float] = []
        per_sample_latencies_ms: List[float] = []

        loader = DataLoader(list(pyg_data_list), batch_size=batch_size, shuffle=False)
        with torch.no_grad():
            for batch in loader:
                t0 = time.perf_counter()
                out = self.model(batch.x, batch.edge_index, batch.edge_attr, batch=batch.batch)
                mask = batch.target_edge_mask
                tgt_src = batch.edge_index[0][mask]
                tgt_dst = batch.edge_index[1][mask]
                l1_src = torch.sigmoid(out["node_logits"][tgt_src])
                l1_dst = torch.sigmoid(out["node_logits"][tgt_dst])
                l1_tgt = torch.maximum(l1_src, l1_dst).cpu().numpy()
                l2_tgt = torch.sigmoid(out["edge_logits"][mask]).cpu().numpy()
                l3_sub = torch.sigmoid(out["subgraph_logits"]).cpu().numpy()
                fin = torch.sigmoid(out["final_logits"][mask]).cpu().numpy()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                n_in_batch = max(1, int(batch.num_graphs))
                per_sample_latencies_ms.extend([dt_ms / n_in_batch] * n_in_batch)

                l1_target_list.extend(l1_tgt.tolist())
                l2_target_list.extend(l2_tgt.tolist())
                l3_list.extend(l3_sub.tolist())
                raw_final_list.extend(fin.tolist())

        raw_final = np.asarray(raw_final_list, dtype=np.float64)
        cal_final = self.calibrator.predict_proba(raw_final) if self.calibrator.is_fitted else raw_final
        levels = {
            "l1": np.asarray(l1_target_list, dtype=np.float64),
            "l2": np.asarray(l2_target_list, dtype=np.float64),
            "l3": np.asarray(l3_list, dtype=np.float64),
            "raw_final": raw_final,
        }
        return cal_final, levels, np.asarray(per_sample_latencies_ms, dtype=np.float64)

    def evaluate(self, split: str = "test", seed: int = 42) -> EvaluationMetrics:
        """Evaluate MultiLevelPyGGNN on held-out split causal k=3 subgraphs without leakage."""
        from sklearn.metrics import (
            average_precision_score,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )

        if not self.is_fitted:
            return EvaluationMetrics(
                model_name=self.name,
                model_version=self.version,
                status="unavailable",
                notes="GNN checkpoint not available",
            )

        if self.test_data_cache and "eval_result" in self.test_data_cache:
            return EvaluationMetrics(**self.test_data_cache["eval_result"])

        if self.cached_metrics and split == "test" and not self.test_data_cache:
            return EvaluationMetrics(**self.cached_metrics)

        if not self.test_data_cache or "pyg_graphs" not in self.test_data_cache:
            return EvaluationMetrics(
                model_name=self.name,
                model_version=self.version,
                status="unavailable",
                notes="No PyG evaluation subgraphs cached",
            )

        pyg_graphs = self.test_data_cache["pyg_graphs"]
        y_true = np.asarray([int(g.target_y.item()) for g in pyg_graphs], dtype=int)
        y_prob, _, latencies = self.predict_ego_batch(pyg_graphs, batch_size=256)
        y_pred = (y_prob >= 0.5).astype(int)

        tn = int(np.sum((y_true == 0) & (y_pred == 0)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        cal = compute_calibration_metrics(y_true, y_prob)
        dist = summarize_score_distribution(y_prob)
        p50 = round(float(np.percentile(latencies, 50)), 3) if len(latencies) else 0.0
        p95 = round(float(np.percentile(latencies, 95)), 3) if len(latencies) else 0.0

        return EvaluationMetrics(
            model_name=self.name,
            model_version=self.version,
            status="evaluated",
            sample_count=len(y_true),
            positive_count=int(np.sum(y_true)),
            negative_count=int(len(y_true) - np.sum(y_true)),
            precision=round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            recall=round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            f1=round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            roc_auc=round(float(roc_auc_score(y_true, y_prob)), 4),
            pr_auc=round(float(average_precision_score(y_true, y_prob)), 4),
            false_positive_rate=round(fpr, 4),
            latency_p50_ms=p50,
            latency_p95_ms=p95,
            notes=(
                f"MultiLevelPyGGNN (layers={self.num_layers}, seed={seed}, brier={cal['brier_score']}, "
                f"unique_scores={dist['unique_presentation_scores']})"
            ),
        )
