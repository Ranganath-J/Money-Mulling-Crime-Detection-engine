import json
from datetime import datetime, timezone
from typing import Dict, Any, Optional
from pathlib import Path
from ..config import settings
from ..logging import logger


class ModelRegistry:
    """Manages model artifacts, lifecycles, registry metadata, and health telemetry.
    
    Strictly follows contract rules:
    - Never fabricates fake predictions if a model is unavailable.
    - Never returns 0 to represent an unavailable score (returns None).
    - Exposes model_name, model_version, dataset_version, commit, seed, and metrics.
    """

    def __init__(self):
        self.registry_file: Path = settings.model_dir / "registry.json"
        self.registry_entries: Dict[str, Dict[str, Any]] = {}
        self.models: Dict[str, Dict[str, Any]] = {
            "transaction_classifier": {
                "name": "TransactionClassifier",
                "version": "2.0.0",
                "status": "unavailable",
                "instance": None,
                "artifact_path": str(settings.transaction_model_path),
                "last_evaluated": None,
                "metadata": {},
            },
            "anomaly_detector": {
                "name": "BehaviouralAnomalyDetector",
                "version": "2.0.0",
                "status": "unavailable",
                "instance": None,
                "artifact_path": str(settings.anomaly_model_path),
                "last_evaluated": None,
                "metadata": {},
            },
            "gnn_detector": {
                "name": "PyTorchGeometricGNN",
                "version": "1.0.0",
                "status": "unavailable",
                "instance": None,
                "artifact_path": str(settings.gnn_model_path),
                "last_evaluated": None,
                "metadata": {},
            },
        }

    def _load_registry_manifest(self) -> None:
        self.registry_file = settings.model_dir / "registry.json"
        if self.registry_file.exists():
            try:
                with self.registry_file.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    self.registry_entries = data.get("models", {})
            except Exception as exc:
                logger.warning(f"Could not read model registry manifest {self.registry_file}: {exc}")

    def register_model(
        self,
        model_key: str,
        name: str,
        version: str,
        artifact_path: Path,
        dataset_version: str,
        git_commit: str,
        seed: int,
        metrics: Dict[str, Any],
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Persist a versioned model registry entry into artifacts/registry.json."""
        self._load_registry_manifest()
        entry = {
            "name": name,
            "version": version,
            "artifact_path": str(artifact_path),
            "dataset_version": dataset_version,
            "git_commit": git_commit,
            "seed": seed,
            "metrics": metrics,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **(extra or {}),
        }
        self.registry_entries[model_key] = entry
        if model_key in self.models:
            self.models[model_key]["version"] = version
            self.models[model_key]["metadata"] = entry

        self.registry_file = settings.model_dir / "registry.json"
        self.registry_file.parent.mkdir(parents=True, exist_ok=True)
        with self.registry_file.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "models": self.registry_entries,
                },
                f,
                indent=2,
            )
        return entry

    def load_models_if_present(self):
        """Attempt to load persisted model artifacts and registry entries from disk."""
        self._load_registry_manifest()

        # Check transaction classifier artifact
        if settings.transaction_model_path.exists():
            try:
                import joblib
                loaded = joblib.load(settings.transaction_model_path)
                self.models["transaction_classifier"]["instance"] = loaded
                self.models["transaction_classifier"]["status"] = "available"
                self.models["transaction_classifier"]["version"] = getattr(loaded, "version", "2.0.0")
                self.models["transaction_classifier"]["metadata"] = (
                    getattr(loaded, "training_metadata", None)
                    or self.registry_entries.get("transaction_classifier", {})
                )
                logger.info(f"Loaded transaction classifier artifact from {settings.transaction_model_path}")
            except Exception as e:
                logger.error(f"Failed to load transaction classifier artifact: {e}")
                self.models["transaction_classifier"]["status"] = "unavailable"
        else:
            self.models["transaction_classifier"]["status"] = "unavailable"

        # Check anomaly detector artifact
        if settings.anomaly_model_path.exists():
            try:
                import joblib
                loaded = joblib.load(settings.anomaly_model_path)
                self.models["anomaly_detector"]["instance"] = loaded
                self.models["anomaly_detector"]["status"] = "available"
                self.models["anomaly_detector"]["version"] = getattr(loaded, "version", "2.0.0")
                self.models["anomaly_detector"]["metadata"] = (
                    getattr(loaded, "training_metadata", None)
                    or self.registry_entries.get("anomaly_detector", {})
                )
                logger.info(f"Loaded anomaly detector artifact from {settings.anomaly_model_path}")
            except Exception as e:
                logger.error(f"Failed to load anomaly detector artifact: {e}")
                self.models["anomaly_detector"]["status"] = "unavailable"
        else:
            self.models["anomaly_detector"]["status"] = "unavailable"

        # Check GNN model artifact
        if settings.gnn_model_path.exists():
            try:
                from ..models.gnn_detector import GNNModelWrapper
                gnn_wrapper = GNNModelWrapper()
                if gnn_wrapper.load_checkpoint(settings.gnn_model_path):
                    self.models["gnn_detector"]["instance"] = gnn_wrapper
                    self.models["gnn_detector"]["status"] = "available"
                    self.models["gnn_detector"]["version"] = getattr(gnn_wrapper, "version", "2.0.0")
                    self.models["gnn_detector"]["metadata"] = self.registry_entries.get("gnn_detector", {})
                    logger.info(f"Loaded GNN checkpoint from {settings.gnn_model_path}")
                else:
                    self.models["gnn_detector"]["status"] = "unavailable"
            except Exception as e:
                logger.error(f"Failed to load GNN model artifact: {e}")
                self.models["gnn_detector"]["status"] = "unavailable"
        else:
            self.models["gnn_detector"]["status"] = "unavailable"

    def get_model_status(self, model_key: str) -> Dict[str, Any]:
        info = self.models.get(model_key, {})
        meta = info.get("metadata") or {}
        return {
            "name": info.get("name", "Unknown"),
            "version": info.get("version", "0.0.0"),
            "status": info.get("status", "unavailable"),
            "artifact_present": Path(info.get("artifact_path", "")).exists() if info.get("artifact_path") else False,
            **({"dataset_version": meta["dataset_version"]} if "dataset_version" in meta else {}),
            **({"git_commit": meta["git_commit"]} if "git_commit" in meta else {}),
            **({"seed": meta["seed"]} if "seed" in meta else {}),
        }

    def get_overall_health(self) -> Dict[str, Any]:
        statuses = {k: self.get_model_status(k) for k in self.models}
        any_available = any(v["status"] == "available" for v in statuses.values())
        all_available = all(v["status"] == "available" for v in statuses.values())
        if all_available:
            overall_status = "ok"
        elif any_available:
            overall_status = "degraded"
        else:
            overall_status = "unavailable"

        return {
            "status": overall_status,
            "models": statuses,
        }


# Singleton instance across application
registry = ModelRegistry()
