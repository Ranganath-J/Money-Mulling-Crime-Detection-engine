# Evaluation Summary Report

- **Dataset:** `v2-seed42-scale1.0` (`split=test`, `n=7500`, `pos=1340`)
- **Git Commit:** `8580594` | **Seed:** `42` | **Generated:** `2026-12-03T19:24:32.339586+00:00`
- **Explanation Coverage (alerts >= 40/100):** `100.00%` (1267/1267)

## 5-Config Comparison

| Configuration | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier | Latency (p50 / p95 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeterministicGraphRulesOnly | 0.4087 | 0.4963 | 0.4483 | 0.6634 | 0.3822 | 0.1562 | 0.1893 | 4.221 / 14.517 |
| TransactionClassifier (XGBoost) | 0.8594 | 0.7433 | 0.7971 | 0.9672 | 0.8935 | 0.0265 | 0.0505 | 0.765 / 2.095 |
| TransactionML_Plus_Anomaly | 0.9072 | 0.6493 | 0.7569 | 0.9556 | 0.8845 | 0.0144 | 0.0576 | 11.464 / 15.847 |
| TransactionML_Plus_GraphFeatures | 0.8491 | 0.7851 | 0.8158 | 0.9721 | 0.9065 | 0.0304 | 0.0478 | 6.663 / 19.068 |
| PyTorchGeometricGNN | 0.7673 | 0.8045 | 0.7854 | 0.9659 | 0.8687 | 0.0531 | 0.0566 | 1.755 / 2.872 |
| FullRiskFusionEngine | 0.9458 | 0.7157 | 0.8148 | 0.9754 | 0.9296 | 0.0089 | 0.0488 | 13.219 / 18.719 |
| FullRiskFusionLearnedStacker | 0.9458 | 0.7299 | 0.8239 | 0.9797 | 0.9344 | 0.0091 | 0.0429 | 17.44 / 33.236 |

## GNN Depth Ablation

| Layers | Precision | Recall | F1 | ROC-AUC | PR-AUC | Cycle Recall | Layered-Chain Recall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.7689 | 0.8045 | 0.7863 | 0.9652 | 0.8744 | 0.7580 | 0.8026 |
| 2 | 0.7428 | 0.8082 | 0.7741 | 0.9613 | 0.8482 | 0.7707 | 0.8202 |
| 3 | 0.7673 | 0.8045 | 0.7854 | 0.9659 | 0.8687 | 0.7771 | 0.8026 |
| 4 | 0.7627 | 0.7843 | 0.7734 | 0.9611 | 0.8513 | 0.7643 | 0.7763 |
