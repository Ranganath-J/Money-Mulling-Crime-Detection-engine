import time
from typing import Dict, Any, List, Optional
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from ..features.feature_extractor import TransactionFeatureExtractor, FEATURE_COLUMNS
from ..schemas.transaction import TransactionPredictRequest, TransactionPredictResponse
from ..schemas.common import RiskCategory
from ..schemas.evaluation import EvaluationMetrics
from .calibration import (
    ProbabilityCalibrator,
    compute_calibration_metrics,
    summarize_score_distribution,
)


class TransactionClassifierModel:
    """Interpretable supervised model for transaction-level money muling detection."""

    def __init__(self, model_type: str = "xgboost", random_state: int = 42, scale_pos_weight: float = 1.0):
        self.model_type = model_type
        self.random_state = random_state
        self.scale_pos_weight = float(scale_pos_weight)
        self.version = "2.0.0"
        self.name = "TransactionClassifier"

        if model_type == "random_forest":
            estimator = RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=1,
            )
        elif model_type == "xgboost":
            estimator = XGBClassifier(
                n_estimators=250,
                max_depth=5,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=1.5,
                min_child_weight=3,
                scale_pos_weight=self.scale_pos_weight,
                eval_metric="aucpr",
                random_state=random_state,
                n_jobs=1,
            )
        else:
            estimator = LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=random_state,
                solver="lbfgs",
            )

        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", estimator),
        ])
        self.is_fitted = False
        self.calibrator: Optional[ProbabilityCalibrator] = None
        self.calibration_method: Optional[str] = None
        self.calibration_report: Optional[Dict[str, Any]] = None
        self.training_metadata: Dict[str, Any] = {}
        self.test_data_cache: Optional[Dict[str, Any]] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ):
        """Fit preprocessing pipeline, classifier, and optional validation-set calibrator."""
        if self.model_type == "xgboost":
            neg = int(np.sum(y == 0))
            pos = int(np.sum(y == 1))
            weight = float(neg / max(1, pos))
            self.scale_pos_weight = weight
            self.pipeline.named_steps["classifier"].set_params(scale_pos_weight=weight)

        self.pipeline.fit(X, y)
        self.is_fitted = True

        if X_val is not None and y_val is not None and len(np.unique(y_val)) > 1:
            self.fit_calibrator(X_val, y_val)

    def fit_calibrator(self, X_val: np.ndarray, y_val: np.ndarray) -> Dict[str, Any]:
        """Fit Platt scaling (continuous) and compare against Isotonic on validation Brier score."""
        raw_val = self.pipeline.predict_proba(X_val)[:, 1]
        raw_metrics = compute_calibration_metrics(y_val, raw_val)

        platt = ProbabilityCalibrator(method="platt", input_is_prob=True).fit(raw_val, y_val)
        platt_val = platt.predict_proba(raw_val)
        platt_metrics = compute_calibration_metrics(y_val, platt_val)

        iso = ProbabilityCalibrator(method="isotonic", input_is_prob=True).fit(raw_val, y_val)
        iso_val = iso.predict_proba(raw_val)
        iso_metrics = compute_calibration_metrics(y_val, iso_val)
        iso_unique = len(np.unique(np.round(iso_val, 4)))

        # Prefer isotonic only if it meaningfully improves Brier while maintaining continuous spread
        if iso_metrics["brier_score"] < platt_metrics["brier_score"] - 0.002 and iso_unique >= 50:
            self.calibrator = iso
            self.calibration_method = "isotonic"
            selected_val_metrics = iso_metrics
        else:
            self.calibrator = platt
            self.calibration_method = "platt"
            selected_val_metrics = platt_metrics

        self.calibration_report = {
            "method": self.calibration_method,
            "val_raw_brier": raw_metrics["brier_score"],
            "val_platt_brier": platt_metrics["brier_score"],
            "val_isotonic_brier": iso_metrics["brier_score"],
            "val_calibrated_metrics": selected_val_metrics,
        }
        return self.calibration_report

    def predict_proba_positive(self, X: np.ndarray) -> np.ndarray:
        """Predict calibrated positive-class probability when calibrator is fitted, else raw score."""
        raw = self.pipeline.predict_proba(X)[:, 1]
        if self.calibrator is not None and self.calibrator.is_fitted:
            return self.calibrator.predict_proba(raw)
        return raw

    def predict_one(self, req: TransactionPredictRequest) -> TransactionPredictResponse:
        """Inference for a single transaction request."""
        if not self.is_fitted:
            return TransactionPredictResponse(
                model_name=self.name,
                model_version=self.version,
                status="unavailable",
                score=None,
                transaction_id=req.transaction_id,
                error="Model is uninitialized or not fitted",
            )

        req_dict = req.model_dump()
        vector = TransactionFeatureExtractor.extract_single_vector(req_dict)

        raw_prob = float(self.pipeline.predict_proba(vector)[0][1])
        is_calibrated = self.calibrator is not None and self.calibrator.is_fitted
        prob_suspicious = float(self.calibrator.predict_proba(np.array([raw_prob]))[0]) if is_calibrated else raw_prob
        presentation_score = round(prob_suspicious * 100.0, 1)

        if presentation_score >= 75.0:
            category: RiskCategory = "Investigation Alert"
        elif presentation_score >= 40.0:
            category: RiskCategory = "Review"
        else:
            category: RiskCategory = "Monitor"

        explanation, reasons = self._explain_prediction(vector[0])
        explanation["score_type"] = "calibrated_probability" if is_calibrated else "relative_risk_score"
        explanation["raw_probability"] = round(raw_prob, 4)
        if is_calibrated:
            explanation["calibration_method"] = self.calibration_method

        return TransactionPredictResponse(
            model_name=self.name,
            model_version=self.version,
            status="available",
            score=presentation_score,
            transaction_id=req.transaction_id,
            risk_category=category,
            confidence=round(prob_suspicious, 4) if is_calibrated else None,
            explanation=explanation,
            evidence={
                "features": {col: float(val) for col, val in zip(FEATURE_COLUMNS, vector[0])},
                "classifier_type": self.model_type,
                "calibrated": is_calibrated,
            },
            reasons=reasons,
        )

    def _explain_prediction(self, raw_features: np.ndarray) -> tuple[Dict[str, Any], List[str]]:
        reasons: List[str] = []
        explanation: Dict[str, Any] = {}

        clf = self.pipeline.named_steps["classifier"]
        scaler = self.pipeline.named_steps["scaler"]
        scaled_features = (raw_features - scaler.mean_) / np.sqrt(scaler.var_ + 1e-8)

        if hasattr(clf, "coef_"):
            coefs = clf.coef_[0]
            contributions = scaled_features * coefs
            top_indices = np.argsort(np.abs(contributions))[::-1]
            top_contributors = {
                FEATURE_COLUMNS[idx]: round(float(contributions[idx]), 3)
                for idx in top_indices[:4]
            }
            explanation["feature_contributions"] = top_contributors
        elif hasattr(clf, "feature_importances_"):
            importances = clf.feature_importances_
            ranked = sorted(
                zip(FEATURE_COLUMNS, importances, raw_features),
                key=lambda item: item[1],
                reverse=True,
            )
            explanation["feature_importance"] = {
                col: round(float(imp), 4) for col, imp, _ in ranked[:5]
            }

        feat_map = dict(zip(FEATURE_COLUMNS, raw_features))
        if feat_map["amount_zscore"] > 2.0:
            reasons.append("Transaction amount deviates significantly from prior sender baseline")
        if feat_map["recent_velocity"] >= 3.0:
            reasons.append("Elevated sender transaction velocity within 1-hour window")
        if feat_map["amount"] >= 4000.0:
            reasons.append("High monetary value transfer")
        if feat_map["account_age_days"] <= 30.0:
            reasons.append("Low observed account history age")
        if not reasons:
            reasons.append("Transaction features align with typical baseline distributions")

        return explanation, reasons

    def evaluate(
        self,
        split: str = "test",
        seed: int = 42,
        X_eval: Optional[np.ndarray] = None,
        y_eval: Optional[np.ndarray] = None,
    ) -> EvaluationMetrics:
        """Evaluate fitted model on held-out partition with measured per-request latencies."""
        if not self.is_fitted or (X_eval is None and self.test_data_cache is None):
            return EvaluationMetrics(
                model_name=self.name,
                model_version=self.version,
                status="unavailable",
                notes="Model not fitted or evaluation dataset not cached",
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

        y_prob = self.predict_proba_positive(X_test)
        y_pred = (y_prob >= 0.5).astype(int)

        # Measure real per-sample inference latency across up to 200 samples
        latencies_ms: List[float] = []
        probe_n = min(200, len(X_test))
        for idx in range(probe_n):
            row = X_test[idx : idx + 1]
            t0 = time.perf_counter()
            _ = self.predict_proba_positive(row)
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
                f"{self.model_type} evaluated on {split} set (seed={seed}, "
                f"brier={cal_metrics['brier_score']}, unique_scores={dist['unique_presentation_scores']})"
            ),
        )
