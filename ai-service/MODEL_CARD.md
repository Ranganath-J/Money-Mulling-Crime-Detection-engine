# Model Cards Index — Money Muling Detection AI Service

All models are trained and evaluated strictly on versioned synthetic/anonymized financial-crime datasets (`v2-seed42-scale1.0`, `seed=42`) with entity/ring-disjoint and non-overlapping temporal `train` / `val` / `test` splits. Alerts are **investigative signals**, never automated proof of wrongdoing or payment-execution blocks.

1. [Transaction Classifier (`XGBClassifier`, v2.0.0)](docs/MODEL_CARD_TRANSACTION_CLASSIFIER.md)
2. [Behavioural Anomaly Detector (`IsolationForest`, v2.0.0)](docs/MODEL_CARD_ANOMALY_DETECTOR.md)
3. [Multi-Level PyG GNN (`MultiLevelPyGGNN`, v2.0.0)](docs/MODEL_CARD_GNN.md)
4. [Risk Fusion & Rule Engine (`FullRiskFusionEngine` + `GraphRuleEngine`, v2.0.0)](docs/MODEL_CARD_RISK_FUSION.md)

Reproduce all benchmark metrics and `/reports/` artifacts via:
```bash
make eval
# or: cd ai-service && python -u scripts/evaluate_all.py --seed 42 --split test
```
