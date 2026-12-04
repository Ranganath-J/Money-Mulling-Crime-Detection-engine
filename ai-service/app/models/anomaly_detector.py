import time
from typing import Dict, Any, List, Optional
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from ..features.anomaly_features import AnomalyFeatureExtractor
from ..schemas.anomaly import AnomalyPredictRequest, AnomalyPredictResponse
from ..schemas.evaluation import EvaluationMetrics
from .calibration import (
    ProbabilityCalibrator,
    compute_calibration_metrics,
    summarize_score_distribution,
)


class BehaviouralAnomalyDetectorModel:
    """Unsupervised behavioral anomaly detector using Isolation Forest + validation Platt calibration."""

    def __init__(self, contamination: float = 0.08, random_state: int = 42):
        self.contamination = contamination
        self.random_state = random_state
        self.version = "2.0.0"
        self.name = "BehaviouralAnomalyDetector"
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=random_state,
            n_jobs=1,
        )
        self.is_fitted = False
        self.calibrator: Optional[ProbabilityCalibrator] = None
        self.calibration_method: Optional[str] = None
        self.calibration_report: Optional[Dict[str, Any]] = None
        self.training_metadata: Dict[str, Any] = {}
        self.test_data_cache: Optional[Dict[str, Any]] = None

    def fit(
        self,
        X_train_normal: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ):
        """Fit StandardScaler and Isolation Forest on normal baseline feature distributions."""
        X_scaled = self.scaler.fit_transform(X_train_normal)
        self.model.fit(X_scaled)
        self.is_fitted = True

        if X_val is not None and y_val is not None and len(np.unique(y_val)) > 1:
            self.fit_calibrator(X_val, y_val)

    def fit_calibrator(self, X_val: np.ndarray, y_val: np.ndarray) -> Dict[str, Any]:
        """Calibrate -decision_function(X_val) into a probability via Platt scaling on validation split."""
        X_val_scaled = self.scaler.transform(X_val)
        raw_val = -self.model.decision_function(X_val_scaled)

        platt = ProbabilityCalibrator(method="platt", input_is_prob=False).fit(raw_val, y_val)
        cal_val = platt.predict_proba(raw_val)
        platt_metrics = compute_calibration_metrics(y_val, cal_val)

        self.calibrator = platt
        self.calibration_method = "platt"
        self.calibration_report = {
            "method": "platt",
            "val_calibrated_metrics": platt_metrics,
        }
        return self.calibration_report

    @staticmethod
    def raw_to_relative_score(raw_score: float) -> float:
        """Fallback relative risk score (0-100) only when no calibrator is fitted."""
        score = ((0.20 - raw_score) / 0.45) * 100.0
        return float(np.clip(round(score, 1), 0.0, 100.0))

    def score_batch_probs(self, X: np.ndarray) -> np.ndarray:
        """Return calibrated probabilities (or uncalibrated scaled scores if calibrator absent)."""
        X_scaled = self.scaler.transform(X) if hasattr(self.scaler, "mean_") else X
        raw_neg = -self.model.decision_function(X_scaled)
        if self.calibrator is not None and self.calibrator.is_fitted:
            return self.calibrator.predict_proba(raw_neg)
        return np.array([self.raw_to_relative_score(-r) / 100.0 for r in raw_neg], dtype=np.float64)

    def predict_one(self, req: AnomalyPredictRequest) -> AnomalyPredictResponse:
        """Evaluate behavioral deviation for account at assessment timestamp."""
        if not self.is_fitted:
            return AnomalyPredictResponse(
                model_name=self.name,
                model_version=self.version,
                status="unavailable",
                score=None,
                account_id=req.account_id,
                error="Anomaly detector model is uninitialized or not fitted",
            )

        features, is_cold_start, summary = AnomalyFeatureExtractor.extract_features(
            current_amount=req.current_amount,
            assessment_timestamp=req.assessment_timestamp,
            history=req.history,
            min_history_required=req.min_history_required,
        )

        # Documented cold-start policy: report insufficient history and omit score (None)
        # so downstream risk fusion reweights remaining available models without inventing history.
        if is_cold_start:
            return AnomalyPredictResponse(
                model_name=self.name,
                model_version=self.version,
                status="insufficient_history",
                score=None,
                account_id=req.account_id,
                raw_anomaly_score=None,
                is_cold_start=True,
                cold_start_policy_applied=(
                    f"Insufficient history (< {req.min_history_required} prior events): "
                    "missing behavioral baseline is reported without inventing history; "
                    "score omitted (None) for fusion reweighting."
                ),
                reasons=[f"Insufficient prior account history ({summary.get('history_count', 0)} < {req.min_history_required} events)"],
                evidence=summary,
            )

        X_scaled = self.scaler.transform(features) if hasattr(self.scaler, "mean_") else features
        raw_score = float(self.model.decision_function(X_scaled)[0])
        is_calibrated = self.calibrator is not None and self.calibrator.is_fitted
        if is_calibrated:
            prob = float(self.calibrator.predict_proba(np.array([-raw_score]))[0])
            presentation_score = round(prob * 100.0, 1)
        else:
            prob = None
            presentation_score = self.raw_to_relative_score(raw_score)

        reasons: List[str] = []
        if summary.get("amount_deviation_ratio", 0) > 3.0:
            reasons.append(f"Amount {req.current_amount} deviates >3x from account average ({summary.get('historical_mean_amount')})")
        if summary.get("recent_24h_frequency", 0) >= 5:
            reasons.append("Elevated frequency: high transaction volume in 24-hour window")
        if summary.get("hours_since_last_tx", 100) < 0.2:
            reasons.append("Rapid pass-through: transaction occurred within minutes of previous activity")
        if not reasons:
            reasons.append("Transaction conforms to established account behavior pattern")

        return AnomalyPredictResponse(
            model_name=self.name,
            model_version=self.version,
            status="available",
            score=presentation_score,
            account_id=req.account_id,
            raw_anomaly_score=round(raw_score, 4),
            is_cold_start=False,
            cold_start_policy_applied=None,
            explanation={
                "score_type": "calibrated_probability" if is_calibrated else "relative_risk_score",
                "calibration_method": self.calibration_method if is_calibrated else None,
                "calibrated_probability": round(prob, 4) if prob is not None else None,
                "raw_decision_score": round(raw_score, 4),
                "summary": summary,
            },
            evidence=summary,
            reasons=reasons,
        )

    def evaluate(
        self,
        split: str = "test",
        seed: int = 42,
        X_eval: Optional[np.ndarray] = None,
        y_eval: Optional[np.ndarray] = None,
    ) -> EvaluationMetrics:
        """Evaluate fitted Isolation Forest on non-cold-start test baseline distribution."""
        if not self.is_fitted or (X_eval is None and self.test_data_cache is None):
            return EvaluationMetrics(
                model_name=self.name,
                model_version=self.version,
                status="unavailable",
                notes="Anomaly detector not fitted or evaluation dataset not cached",
            )

        from sklearn.metrics import (
            precision_score,
            recall_score,
            f1_score,
            roc_auc_score,
            average_precision_score,
            confusion_matrix,
        )

        X_test = X_eval if X_eval is not None else self.test_data_cache["X_test"]
        y_test = y_eval if y_eval is not None else self.test_data_cache["y_test"]

        y_prob = self.score_batch_probs(X_test)
        X_scaled = self.scaler.transform(X_test) if hasattr(self.scaler, "mean_") else X_test
        preds = self.model.predict(X_scaled)
        # Predict outlier if calibrated prob >= 0.5 (when calibrated) or IsolationForest outlier == -1
        y_pred = (y_prob >= 0.5).astype(int) if (self.calibrator is not None and self.calibrator.is_fitted) else (preds == -1).astype(int)

        latencies_ms: List[float] = []
        probe_n = min(200, len(X_test))
        for idx in range(probe_n):
            row = X_test[idx : idx + 1]
            t0 = time.perf_counter()
            _ = self.score_batch_probs(row)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        p50_ms = round(float(np.percentile(latencies_ms, 50)), 3) if latencies_ms else None
        p95_ms = round(float(np.percentile(latencies_ms, 95)), 3) if latencies_ms else None

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        cal_metrics = compute_calibration_metrics(y_test, y_prob)
        dist = summarize_score_distribution(y_prob)

        return EvaluationMetrics(
            model_name=self.name,
            model_version=self.version,
            status="evaluated",
            sample_count=len(y_test),
            positive_count=int(np.sum(y_test)),
            negative_count=int(len(y_test) - np.sum(y_test)),
            precision=round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            recall=round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            f1=round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            roc_auc=round(float(roc_auc_score(y_test, y_prob)), 4),
            pr_auc=round(float(average_precision_score(y_test, y_prob)), 4),
            false_positive_rate=round(fpr, 4),
            latency_p50_ms=p50_ms,
            latency_p95_ms=p95_ms,
            notes=(
                f"Isolation Forest evaluated on non-cold-start {split} set "
                f"(seed={seed}, brier={cal_metrics['brier_score']}, unique_scores={dist['unique_presentation_scores']})"
            ),
        )
