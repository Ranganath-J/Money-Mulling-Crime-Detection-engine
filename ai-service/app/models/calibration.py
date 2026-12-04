"""Validation-set probability calibration and reliability diagnostics."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Tuple
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss


def _to_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    clipped = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)


class ProbabilityCalibrator:
    """Fits Platt scaling or Isotonic regression on validation data only."""

    def __init__(self, method: Literal["platt", "isotonic"] = "platt", input_is_prob: bool = True):
        self.method = method
        self.input_is_prob = input_is_prob
        self.model: Any = None
        self.is_fitted = False

    def fit(self, raw_scores: np.ndarray, y_val: np.ndarray) -> "ProbabilityCalibrator":
        scores = np.asarray(raw_scores, dtype=np.float64)
        y = np.asarray(y_val, dtype=int)

        if self.method == "platt":
            X_cal = _to_logits(scores) if self.input_is_prob else scores.reshape(-1, 1)
            lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
            lr.fit(X_cal, y)
            self.model = lr
        elif self.method == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(scores, y)
            self.model = iso
        else:
            raise ValueError(f"Unsupported calibration method: {self.method}")

        self.is_fitted = True
        return self

    def predict_proba(self, raw_scores: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Calibrator must be fitted before calling predict_proba.")
        scores = np.asarray(raw_scores, dtype=np.float64)
        if self.method == "platt":
            X_cal = _to_logits(scores) if self.input_is_prob else scores.reshape(-1, 1)
            return self.model.predict_proba(X_cal)[:, 1]
        return np.asarray(self.model.predict(scores), dtype=np.float64)

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "method": self.method,
            "input_is_prob": self.input_is_prob,
            "is_fitted": bool(self.is_fitted),
        }
        if self.is_fitted and self.method == "platt" and self.model is not None:
            payload["coef"] = self.model.coef_.tolist()
            payload["intercept"] = self.model.intercept_.tolist()
            payload["classes"] = self.model.classes_.tolist()
        elif self.is_fitted and self.method == "isotonic" and self.model is not None:
            payload["X_thresholds"] = self.model.X_thresholds_.tolist()
            payload["y_thresholds"] = self.model.y_thresholds_.tolist()
        return payload

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ProbabilityCalibrator":
        cal = cls(
            method=payload.get("method", "platt"),
            input_is_prob=bool(payload.get("input_is_prob", True)),
        )
        if not payload.get("is_fitted"):
            return cal
        if cal.method == "platt" and "coef" in payload and "intercept" in payload:
            lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
            lr.coef_ = np.asarray(payload["coef"], dtype=np.float64)
            lr.intercept_ = np.asarray(payload["intercept"], dtype=np.float64)
            lr.classes_ = np.asarray(payload.get("classes", [0, 1]), dtype=int)
            cal.model = lr
            cal.is_fitted = True
        elif cal.method == "isotonic" and "X_thresholds" in payload and "y_thresholds" in payload:
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.X_thresholds_ = np.asarray(payload["X_thresholds"], dtype=np.float64)
            iso.y_thresholds_ = np.asarray(payload["y_thresholds"], dtype=np.float64)
            iso.X_min_ = float(iso.X_thresholds_[0])
            iso.X_max_ = float(iso.X_thresholds_[-1])
            iso.f_ = None
            cal.model = iso
            cal.is_fitted = True
        return cal


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute Brier score, Expected Calibration Error (ECE), and reliability curve bins."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)

    brier = float(brier_score_loss(y, p))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: List[Dict[str, Any]] = []
    ece = 0.0
    n = len(y)

    for idx in range(n_bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        if idx == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(np.sum(mask))
        if count > 0:
            mean_pred = float(np.mean(p[mask]))
            frac_pos = float(np.mean(y[mask]))
            ece += (count / max(1, n)) * abs(frac_pos - mean_pred)
        else:
            mean_pred = None
            frac_pos = None
        bins.append({
            "bin_lower": round(lo, 2),
            "bin_upper": round(hi, 2),
            "count": count,
            "mean_predicted": round(mean_pred, 4) if mean_pred is not None else None,
            "fraction_positive": round(frac_pos, 4) if frac_pos is not None else None,
        })

    return {
        "brier_score": round(brier, 4),
        "ece": round(float(ece), 4),
        "reliability_curve": bins,
    }


def summarize_score_distribution(probs: np.ndarray) -> Dict[str, Any]:
    """Summarize continuous spread, histogram, and unique-value counts for model outputs."""
    arr = np.asarray(probs, dtype=np.float64)
    if len(arr) == 0:
        return {"count": 0}
    hist_counts, hist_edges = np.histogram(arr, bins=np.linspace(0.0, 1.0, 11))
    return {
        "count": int(len(arr)),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "unique_4dp": int(len(np.unique(np.round(arr, 4)))),
        "unique_presentation_scores": int(len(np.unique(np.round(arr * 100.0, 1)))),
        "histogram_bins_0_to_1": [
            {
                "range": f"{lo:.1f}-{hi:.1f}",
                "count": int(c),
            }
            for c, lo, hi in zip(hist_counts, hist_edges[:-1], hist_edges[1:])
        ],
    }
