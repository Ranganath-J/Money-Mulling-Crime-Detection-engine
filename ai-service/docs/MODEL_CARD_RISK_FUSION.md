# Model Card: Risk Fusion & Deterministic Rules (`FullRiskFusionEngine` + `GraphRuleEngine`, v2.0.0)

## 1. Architecture & Components
- **Deterministic Rules (`GraphRuleEngine`, `ai-service/app/rules/graph_rules.py`):** NetworkX `MultiDiGraph` rule engine verified for exact TypeScript ↔ Python parity (`analyzeGraph`). Detects simple directed cycles (`3..5` accounts), time-windowed `fan-in` & `fan-out` (`72h`, `>=10` distinct counterparties), time+amount `rapid-pass-through` (`24h`, `±20%`), `layered-chain` (`3..7` hops), and `high-velocity` bursts.
- **Documented Weighted Fusion (`FullRiskFusionEngine`):** Combines `40%` Transaction ML + `20%` Behavioural Anomaly + `40%` Multi-Level PyG GNN with dynamic reweighting when Anomaly returns `insufficient_history` (`< 3` prior events).
- **Validation-Learned Stacker (`FullRiskFusionLearnedStacker`):** Platt-calibrated `LogisticRegression` fitted on the validation split (`n=7,500`) over `[transaction_ml, gnn, rules, anomaly, has_anomaly]`.
- **Triage Mapping:** `LOW` (`Monitor`, `< 40`), `MEDIUM` (`Review`, `40..74.9`), `HIGH` (`Investigation Alert`, `>= 75`), accompanied by signal-driven explanations (`explanation_coverage = 1.0` across all `1,267` flagged test alerts).

## 2. Held-Out 5-Config Comparison (`reports/metrics.json`, `n=7,500`)
| Configuration | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rules Only | 0.4087 | 0.4963 | 0.4483 | 0.6634 | 0.3822 | 0.1562 | 0.1893 |
| Transaction ML Only | 0.8594 | 0.7433 | 0.7971 | 0.9672 | 0.8935 | 0.0265 | 0.0505 |
| ML + Anomaly | 0.9072 | 0.6493 | 0.7569 | 0.9556 | 0.8845 | 0.0144 | 0.0576 |
| ML + Graph Features | 0.8491 | 0.7851 | 0.8158 | 0.9721 | 0.9065 | 0.0304 | 0.0478 |
| GNN Only (`L=3`) | 0.7673 | 0.8045 | 0.7854 | 0.9659 | 0.8687 | 0.0531 | 0.0566 |
| Full System (Doc 40/20/40) | 0.9458 | 0.7157 | 0.8148 | 0.9754 | 0.9296 | 0.0089 | 0.0488 |
| Full System (Learned Stacker) | 0.9458 | 0.7299 | 0.8239 | 0.9797 | 0.9344 | 0.0091 | 0.0429 |

## 3. Weight Sensitivity & Trade-Offs (`reports/weight_sensitivity.json`)
- Documented `40/20/40` achieves the lowest false-positive rate (`0.0089`) with `PR-AUC = 0.9296`.
- Across weight perturbations (`±0.10`), PR-AUC stays stable (`0.9261–0.9310`), while shifting weight from anomaly toward ML+GNN (`45/10/45` or learned stacker) raises recall (`0.7157 -> 0.7537`) and lowers Brier score (`0.0488 -> 0.0429`).
- Standalone `Rules Only` misses planted `fan_in`/`fan_out` rings with `4..9` senders because production threshold is `10` counterparties, confirming why ML + GNN fusion is required.
