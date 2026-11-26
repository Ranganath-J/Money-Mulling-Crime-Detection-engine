# Money Muling Crime Detection Engine

A full-stack fraud intelligence project designed to detect suspicious financial transfers and possible money-muling behavior using explainable machine learning, behavioral anomaly detection, and graph-based network analysis.

This repository brings together a React dashboard, an Express backend, a PostgreSQL data layer, and a Python AI service. Together, they model a practical anti-financial-crime workflow: ingest transactions, assess them in real time, inspect account relationships, and highlight high-risk activity for human analysts.

---

## 1. Project overview

Money laundering and money muling are difficult to detect because the suspicious activity is often hidden inside normal-looking financial flows. Criminal networks do not usually show one obvious transaction; instead they build patterns over time, such as rapid account-to-account movement, unusually high transaction velocity, repeated small transfers, circular flows, fan-in/fan-out behavior, and layered pass-through chains.

This project addresses that challenge by combining three complementary signals:

- Transaction-level supervised risk scoring
- Behavioral anomaly detection based on account history
- Network-level graph analysis that finds suspicious topology patterns

The result is a decision-support platform that is not just a black-box score, but a system that surfaces risk categories, explanations, and pattern evidence.

---

## 2. Why this project matters

The underlying problem sits at the intersection of financial crime analytics, fraud detection, and graph data mining.

From a literature and applied-data-science perspective, the project reflects several commonly studied ideas:

- Supervised learning for fraud classification: models learn from known suspicious and legitimate transaction patterns.
- Anomaly detection: unusual account behavior can reveal laundering even when the transaction itself seems ordinary.
- Graph theory and network analysis: money movement between accounts creates a directed flow network, and suspicious patterns often become visible only when examined structurally.
- Explainable AI: investigators need reasons, not just a final score.
- Real-time operational intelligence: decisions must be fast enough to support human review workflows.

The project is therefore closer to an applied intelligence system than a toy model notebook. It tries to mimic how a financial analyst or fraud investigation team would work in production: assess activity, explain the rationale, and look for structural evidence of laundering behavior.

---

## 3. High-level architecture

```text
                     ┌────────────────────────────┐
                     │   React Frontend (Vite)    │
                     │  Dashboard + Network View  │
                     └────────────┬───────────────┘
                                  │ HTTP / API
                                  ▼
                     ┌────────────────────────────┐
                     │  Node.js + Express API     │
                     │  Validation + Orchestration │
                     │  PostgreSQL persistence    │
                     └────────────┬───────────────┘
                                  │
               ┌──────────────────┼──────────────────┐
               │                  │                  │
               ▼                  ▼                  ▼
  ┌────────────────────┐  ┌────────────────────┐  ┌────────────────────┐
  │ Transaction Model  │  │ Behavioural Model  │  │ Graph GNN Model     │
  │ Logistic / RF      │  │ Isolation Forest   │  │ Message-passing    │
  └────────────────────┘  └────────────────────┘  └────────────────────┘
               │                  │                  │
               └──────────────────┼──────────────────┘
                                  ▼
                     ┌────────────────────────────┐
                     │ Risk fusion + explanations │
                     └────────────────────────────┘
```

The system is designed around three layers:

1. Data collection and validation
2. AI-driven risk assessment
3. Investigation-oriented presentation

---

## 4. What the system does

The platform performs the following:

- Accepts transaction data from a user or CSV import
- Validates malformed or duplicate records
- Looks up recent account history before a transaction is assessed
- Sends the transaction to multiple AI risk models
- Combines the resulting signals into one risk score
- Stores the result in PostgreSQL
- Displays the most recent findings in a dashboard
- Allows graph-based analysis of suspicious transfer structures

This means the project covers both transaction scoring and network investigations, which is essential for financial crime contexts because single transactions often look benign but become suspicious when seen in context.

---

## 5. Main technical components

### 5.1 Frontend: analyst-facing dashboard

The React frontend provides a transaction dashboard and network explorer. It is designed for operational review rather than only raw data display.

Key frontend responsibilities:

- Show recent transactions and risk categories
- Group outcomes into Monitor / Review / Investigation Alert bands
- Display explanations and component model scores
- Allow users to inspect suspicious transactions
- Support CSV import and graph-based investigation view

The frontend is intentionally modular and simple: it focuses on usability and clear risk communication without overcomplicating the UI.

### 5.2 Backend: orchestration and persistence

The Express backend acts as the operational control layer.

Responsibilities include:

- Receiving transaction submissions
- Validating schema and parameters
- Querying historical data for each account
- Calling the AI service for transaction, anomaly, and graph-based assessment
- Fusing the component scores
- Saving records to PostgreSQL
- Exposing health and summary endpoints for monitoring

The backend also contains the CSV analysis pipeline, including validation, staging, ID handling, threshold checks, and structured analysis reports.

### 5.3 PostgreSQL: ledger and analysis storage

PostgreSQL is used as the system of record for:

- transactions
- uploaded CSV analysis jobs
- per-row validation outcomes
- graph analysis metadata

This is important in a real investigation setting because the system must persist evidence, maintain reproducibility, and let analysts review historical cases with traceability.

### 5.4 AI service: core intelligence layer

The Python AI component is the most important analytical layer. It includes multiple models that assess suspicious behavior from different perspectives.

The service is organized into:

- transaction classifier
- behavioral anomaly detector
- graph neural network detector
- risk fusion logic
- health and evaluation endpoints

---

## 6. Models and methodology

### 6.1 Transaction classifier

This model is trained to detect suspicious monetary transfers using transaction-level features such as amount, timing, account activity, and transfer context.

Typical features include:

- amount magnitude
- normalized amount behavior
- time-of-day and weekday patterns
- recent account velocity
- ratio-based flow features
- account age and history context

The model is designed to produce an interpretable score and reasons that help explain why a transaction was flagged.

### 6.2 Behavioral anomaly detector

Unlike the supervised classifier, the anomaly model focuses on unusual account behavior rather than only a single transaction.

This module looks at whether the sender or account has unusual patterns in:

- historical transfer magnitude
- recent transaction velocity
- inflow/outflow imbalance
- deviations from its own baseline

It is especially useful when suspicious activity does not behave like a typical transaction but instead resembles a changed account pattern over time.

### 6.3 Graph neural network and network topology detection

A key strength of the project is the use of graph-based analysis. Financial flows are naturally modeled as a directed network where accounts are nodes and transfers are edges.

The GNN component evaluates suspicious network structure such as:

- cycles
- fan-in behavior
- fan-out behavior
- pass-through chains
- rapid transfer patterns

This is important because money-muling schemes often rely on layered flows and circular movement designed to conceal the true source and destination of funds.

### 6.4 Risk fusion

The system combines the outputs of the component models into a final fused risk signal. In this project, the emphasis is on explainability and practical scoring rather than purely maximizing a single model score.

The fusion logic is conceptually:

- transaction classifier contributes a major share
- anomaly detection adds behavioral context
- graph analysis adds network context

This is a realistic design for financial crime systems because different types of evidence are complementary.

---

## 7. Data flow in practice

A normal investigation flow looks like this:

1. An analyst or system submits a transaction.
2. The frontend sends the transaction to the backend.
3. The backend validates the payload and fetches relevant historical account data.
4. The backend calls the AI service endpoints for model assessment.
5. Each model returns a status, score, and reasons.
6. The backend combines the available scores and stores the result in PostgreSQL.
7. The dashboard updates with the latest risk category and the current evidence.
8. If the transaction participates in a suspicious network structure, graph findings are also reported.

This is a strong operational pattern because it combines risk prediction with evidence preservation.

---

## 8. Repository layout

```text
.
├── README.md
├── docker-compose.yml
├── backend/
│   ├── src/
│   ├── package.json
│   ├── tsconfig.json
│   └── tests/
├── frontend/
│   ├── src/
│   ├── package.json
│   └── vite.config.ts
├── ai-service/
│   ├── app/
│   ├── scripts/
│   ├── tests/
│   ├── requirements.txt
│   └── README.md
├── .env
├── .env.example
└── .gitignore
```

This is a multi-service repository rather than a single monolith. Each component has a specific purpose, and the overall platform is a realistic example of how financial-risk systems are structured in practice.

---

## 9. Quick start

### Prerequisites

- Node.js 20+
- Python 3.10–3.14
- Docker Desktop (for PostgreSQL)
- A local terminal environment

### Start PostgreSQL

```bash
docker compose up -d postgres
```

### Start the AI service

```bash
cd ai-service
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# or .\.venv\Scripts\Activate.ps1  # Windows PowerShell
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload
```

### Start the backend

```bash
cd backend
npm install
npm run dev
```

### Start the frontend

```bash
cd frontend
npm install
npm run dev
```

Then open the frontend URL shown by Vite, typically http://localhost:5173.

---

## 10. How the project relates to the literature

This project sits within a broader literature on financial crime detection and fraud analytics:

- Transaction classification methods use machine learning to separate normal from suspicious payments.
- Anomaly and outlier detection methods are valuable when malicious behavior is rare and does not match a straightforward label distribution.
- Network-science approaches model the financial system as a graph, where suspicious flows are easier to detect when seen as relationships rather than isolated events.
- Explainability is a practical requirement: auditors, regulators, and investigators need to understand why a risk score was assigned.

The project is therefore a lightweight but realistic example of a decision-support pipeline for financial crime investigation, not a purely academic benchmark.

---

## 11. Strengths of the project

- Multi-model design rather than a single classifier
- Graph-aware interpretation of suspicious patterns
- Clear separation between frontend, backend, and AI service
- Event-based operational workflow that mirrors real fraud analysis
- Explainable outputs for analyst review
- Ability to analyze both real-time transactions and CSV-based network investigations

---

## 12. Limitations and future work

This project is a strong prototype, but it also has realistic limits:

- Synthetic training data is useful for demonstration and controlled evaluation, but real-world fraud environments are noisier and more adversarial.
- Rule-based graph patterns are informative but may require tuning for specific legal/regulatory environments.
- Production deployment would require deeper authentication, role-based access, audit logs, and stronger governance.
- Real financial crime systems often need better data quality management, feature source validation, and labeled operational feedback loops.

Future extensions could include:

- richer graph embeddings and temporal modeling
- stronger analyst case management workflows
- model monitoring and drift detection
- integration with production banking data systems
- cleaner compliance and explainability reporting features

---

## 13. Summary

The Money Muling Crime Detection Engine is a full-stack financial crime analytics project that combines AI, graph analysis, and operational monitoring into one investigation-oriented platform.

It is designed to answer a practical question:

How can we detect suspicious money movement patterns before they become a larger financial crime?

By combining transaction-level scoring, behavioral anomaly detection, and graph-based network analysis, the project demonstrates a realistic strategy for building an explainable, multi-signal fraud detection pipeline.

This is not only a technical implementation, but also a useful example of how modern fraud analytics systems try to bridge the gap between ML predictions and real-world investigative decision-making.
