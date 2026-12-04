"""Validated Risk Fusion & Signal-Driven Explanation Engine (Step 5).

Combines separate forensic risk signals into a single fused risk score without hiding component evidence:
- Transaction ML (`transaction_classifier`, calibrated XGBoost probability)
- Behavioural Anomaly (`anomaly_detector`, calibrated Isolation Forest; ``None`` when ``insufficient_history``)
- Multi-Level PyG GNN (`gnn_detector`, calibrated fusion of L1 node / L2 edge / L3 k=3 subgraph)
- Deterministic NetworkX Rules (`rule_score` + fired topology findings)

Supports both:
1. Documented weighted fusion (reweighted dynamically over available signals — matches live TypeScript engine), and
2. Validation-fitted calibrated logistic stacker (`fit_stacker` on `val` split only).

Produces explicit ``LOW`` / ``MEDIUM`` / ``HIGH`` risk bands, operational triage categories
(``Monitor`` / ``Review`` / ``Investigation Alert``), and signal-driven investigator explanations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from .calibration import ProbabilityCalibrator, compute_calibration_metrics, summarize_score_distribution


DEFAULT_DOCUMENTED_WEIGHTS: Dict[str, float] = {
    "transaction_classifier": 0.40,
    "anomaly_detector": 0.20,
    "gnn_detector": 0.40,
}

FULL_SIGNAL_WEIGHTS: Dict[str, float] = {
    "transaction_classifier": 0.35,
    "anomaly_detector": 0.15,
    "gnn_detector": 0.35,
    "rule_engine": 0.15,
}


def score_to_band_and_category(score_0_100: Optional[float]) -> Tuple[Optional[str], Optional[str]]:
    """Map numeric 0-100 risk score to (LOW/MEDIUM/HIGH band, Monitor/Review/Investigation Alert category)."""
    if score_0_100 is None:
        return None, None
    s = float(score_0_100)
    if s >= 75.0:
        return "HIGH", "Investigation Alert"
    if s >= 40.0:
        return "MEDIUM", "Review"
    return "LOW", "Monitor"


def build_signal_driven_explanation(
    final_score: Optional[float],
    tx_score: Optional[float],
    anom_score: Optional[float],
    gnn_score: Optional[float],
    rule_score: Optional[float] = None,
    gnn_levels: Optional[Dict[str, Optional[float]]] = None,
    top_tx_features: Optional[Sequence[str]] = None,
    detected_topologies: Optional[Sequence[str]] = None,
    anom_status: str = "available",
) -> Dict[str, Any]:
    """Generate concrete investigator reasons & structured attribution driven by real signal values."""
    band, category = score_to_band_and_category(final_score)
    reasons: List[str] = []
    contributors: List[Dict[str, Any]] = []

    if tx_score is not None:
        contributors.append({"signal": "transaction_classifier", "score": round(tx_score, 1)})
        if tx_score >= 60.0:
            feat_note = f" driven by {', '.join(top_tx_features[:3])}" if top_tx_features else ""
            reasons.append(f"Transaction ML elevated risk ({tx_score:.1f}/100){feat_note}.")

    if anom_status == "insufficient_history" or anom_score is None:
        reasons.append("Behavioural Anomaly skipped (insufficient_history < 3 prior events); weights rebalanced.")
    else:
        contributors.append({"signal": "anomaly_detector", "score": round(anom_score, 1)})
        if anom_score >= 55.0:
            reasons.append(f"Account behaviour deviated from historical baseline (anomaly {anom_score:.1f}/100).")

    if gnn_score is not None:
        contributors.append({"signal": "gnn_detector", "score": round(gnn_score, 1)})
        lvl = gnn_levels or {}
        l1 = lvl.get("l1_node")
        l2 = lvl.get("l2_edge")
        l3 = lvl.get("l3_subgraph")
        elevated_lvls = [
            f"{name}={val:.1f}"
            for name, val in (("L1_node", l1), ("L2_edge", l2), ("L3_subgraph", l3))
            if val is not None and val >= 50.0
        ]
        if gnn_score >= 55.0 or elevated_lvls:
            detail = f" ({', '.join(elevated_lvls)})" if elevated_lvls else ""
            reasons.append(f"Multi-level PyG GNN flagged network flow risk ({gnn_score:.1f}/100){detail}.")

    if detected_topologies:
        topo_str = ", ".join(sorted(set(detected_topologies)))
        r_note = f" (rule_score={rule_score:.1f}/100)" if rule_score is not None else ""
        reasons.append(f"Deterministic graph rules triggered: {topo_str}{r_note}.")
    elif rule_score is not None and rule_score > 0.0:
        reasons.append(f"Graph rule engine contributed {rule_score:.1f}/100 structural risk.")

    if not reasons and final_score is not None:
        top_sig = max(contributors, key=lambda c: c["score"])["signal"] if contributors else "none"
        reasons.append(
            f"All evaluated signals remain within baseline thresholds (band={band}, top_signal={top_sig})."
        )

    contributors.sort(key=lambda c: c["score"], reverse=True)
    return {
        "risk_band": band,
        "risk_category": category,
        "contributors": contributors,
        "detected_topologies": sorted(set(detected_topologies or [])),
        "reasons": reasons,
    }


@dataclass
class RiskFusionEngine:
    """Combines separate ML/Anomaly/GNN/Rule probabilities with documented & learned stackers."""

    documented_weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_DOCUMENTED_WEIGHTS))
    stacker_full: Optional[LogisticRegression] = None
    stacker_no_anom: Optional[LogisticRegression] = None
    stacker_calibrator: Optional[ProbabilityCalibrator] = None

    @staticmethod
    def _build_design_matrix(
        p_tx: np.ndarray,
        p_anom: np.ndarray,
        anom_mask: np.ndarray,
        p_gnn: np.ndarray,
        p_rules: Optional[np.ndarray] = None,
        include_anom: bool = True,
    ) -> np.ndarray:
        cols: List[np.ndarray] = [np.asarray(p_tx, dtype=np.float64), np.asarray(p_gnn, dtype=np.float64)]
        if p_rules is not None:
            cols.append(np.asarray(p_rules, dtype=np.float64))
        if include_anom:
            # Neutral 0.18 prior for masked cold-start + explicit availability indicator
            imputed = np.where(anom_mask, np.asarray(p_anom, dtype=np.float64), 0.18)
            cols.append(imputed)
            cols.append(anom_mask.astype(np.float64))
        return np.column_stack(cols)

    @staticmethod
    def combine_weighted(
        p_tx: np.ndarray,
        p_anom: np.ndarray,
        anom_mask: np.ndarray,
        p_gnn: np.ndarray,
        p_rules: Optional[np.ndarray] = None,
        weights: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        """Dynamic reweighted linear probability fusion matching backend ai-client semantics."""
        w = weights or DEFAULT_DOCUMENTED_WEIGHTS
        w_tx = float(w.get("transaction_classifier", 0.40))
        w_an = float(w.get("anomaly_detector", 0.20))
        w_gnn = float(w.get("gnn_detector", 0.40))
        w_rule = float(w.get("rule_engine", 0.0))

        num = (p_tx * w_tx) + (p_gnn * w_gnn)
        den = np.full_like(p_tx, w_tx + w_gnn, dtype=np.float64)
        if p_rules is not None and w_rule > 0.0:
            num = num + (p_rules * w_rule)
            den = den + w_rule

        valid_anom = np.asarray(anom_mask, dtype=bool)
        num = np.where(valid_anom, num + (p_anom * w_an), num)
        den = np.where(valid_anom, den + w_an, den)
        return np.clip(num / np.maximum(den, 1e-6), 0.0, 1.0)

    def fit_learned_stacker(
        self,
        val_y: np.ndarray,
        p_tx_val: np.ndarray,
        p_anom_val: np.ndarray,
        anom_mask_val: np.ndarray,
        p_gnn_val: np.ndarray,
        p_rules_val: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Fit calibrated logistic regression stacker strictly on validation split."""
        y = np.asarray(val_y, dtype=int)
        X_full = self._build_design_matrix(
            p_tx_val, p_anom_val, anom_mask_val, p_gnn_val, p_rules_val, include_anom=True
        )
        # Split val into first 70% stacker fit / last 30% Platt calibration to prevent overfitting calibration
        split_idx = int(len(y) * 0.70)
        lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
        lr.fit(X_full[:split_idx], y[:split_idx])
        self.stacker_full = lr

        raw_cal = lr.predict_proba(X_full[split_idx:])[:, 1]
        self.stacker_calibrator = ProbabilityCalibrator(method="platt").fit(raw_cal, y[split_idx:])

        feat_names = ["transaction_ml", "gnn"]
        if p_rules_val is not None:
            feat_names.append("rules")
        feat_names.extend(["anomaly", "has_anomaly"])
        coefs = {k: round(float(v), 4) for k, v in zip(feat_names, lr.coef_[0])}
        return {"intercept": round(float(lr.intercept_[0]), 4), "coefficients": coefs}

    def predict_learned_proba(
        self,
        p_tx: np.ndarray,
        p_anom: np.ndarray,
        anom_mask: np.ndarray,
        p_gnn: np.ndarray,
        p_rules: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if self.stacker_full is None or self.stacker_calibrator is None:
            raise RuntimeError("Learned stacker must be fitted on validation data before inference.")
        X = self._build_design_matrix(p_tx, p_anom, anom_mask, p_gnn, p_rules, include_anom=True)
        raw = self.stacker_full.predict_proba(X)[:, 1]
        return self.stacker_calibrator.predict_proba(raw)


def run_weight_sensitivity_analysis(
    y_true: np.ndarray,
    p_tx: np.ndarray,
    p_anom: np.ndarray,
    anom_mask: np.ndarray,
    p_gnn: np.ndarray,
    p_rules: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Measure robustness across weight combinations (baseline 40/20/40 vs ±0.10 & rule-augmented grids)."""
    candidates = [
        ("baseline_40_20_40", {"transaction_classifier": 0.40, "anomaly_detector": 0.20, "gnn_detector": 0.40, "rule_engine": 0.0}),
        ("tx_heavy_50_15_35", {"transaction_classifier": 0.50, "anomaly_detector": 0.15, "gnn_detector": 0.35, "rule_engine": 0.0}),
        ("gnn_heavy_30_20_50", {"transaction_classifier": 0.30, "anomaly_detector": 0.20, "gnn_detector": 0.50, "rule_engine": 0.0}),
        ("anom_light_45_10_45", {"transaction_classifier": 0.45, "anomaly_detector": 0.10, "gnn_detector": 0.45, "rule_engine": 0.0}),
        ("rule_augmented_35_15_35_15", {"transaction_classifier": 0.35, "anomaly_detector": 0.15, "gnn_detector": 0.35, "rule_engine": 0.15}),
        ("gnn_rule_focused_30_10_45_15", {"transaction_classifier": 0.30, "anomaly_detector": 0.10, "gnn_detector": 0.45, "rule_engine": 0.15}),
    ]
    rows: List[Dict[str, Any]] = []
    y = np.asarray(y_true, dtype=int)
    for label, w in candidates:
        probs = RiskFusionEngine.combine_weighted(p_tx, p_anom, anom_mask, p_gnn, p_rules=p_rules, weights=w)
        preds = (probs >= 0.5).astype(int)
        cal = compute_calibration_metrics(y, probs)
        dist = summarize_score_distribution(probs)
        rows.append(
            {
                "config": label,
                "weights": w,
                "precision": round(float(precision_score(y, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y, preds, zero_division=0)), 4),
                "f1": round(float(f1_score(y, preds, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y, probs)), 4),
                "pr_auc": round(float(average_precision_score(y, probs)), 4),
                "brier_score": cal["brier_score"],
                "unique_presentation_scores": dist["unique_presentation_scores"],
            }
        )
    return rows
