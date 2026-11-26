# Money Muling Crime Detection Engine

## Project status
This repository is currently building an end-to-end financial crime investigation platform for detecting suspicious transaction flows and money-muling patterns. At this stage, the project includes a working frontend, backend API, PostgreSQL schema, and Python AI microservice structure. The solution is designed as an analyst-facing system that can assess transactions, review historical account behavior, and inspect suspicious network structures.

The project is not a single model notebook; it is an application with multiple layers:
- React frontend for monitoring and investigation
- Express backend for validation, orchestration, and persistence
- PostgreSQL database for transactions and analysis metadata
- Python FastAPI AI service for model-based risk scoring

---

## What we have built so far

### 1. Frontend dashboard and investigation UI
The frontend is implemented in the `frontend/` folder and includes:
- dashboard overview page
- transaction list page
- network exploration page
- pending/stub pages for investigation workflows
- metric cards and summary panels
- risk category displays for Monitor / Review / Investigation Alert

Key frontend files:
- `frontend/src/App.tsx`
- `frontend/src/pages/DashboardPage.tsx`
- `frontend/src/pages/TransactionsPage.tsx`
- `frontend/src/pages/NetworkExplorerPage.tsx`
- `frontend/src/lib/apiClient.ts`

The React app is set up to:
- fetch dashboard metrics from the backend
- display recent risk assessments
- upload CSV files for analysis
- poll analysis status while processing
- visualize network graphs and suspicious patterns

### 2. Backend API and orchestration layer
The backend is implemented in the `backend/` folder and uses Express + TypeScript.

It currently provides:
- health endpoints
- transaction retrieval and submission endpoints
- dashboard summary API
- analysis upload and status APIs
- database-backed transaction persistence
- AI service integration for score generation

Key backend files:
- `backend/src/app.ts`
- `backend/src/server.ts`
- `backend/src/config/env.ts`
- `backend/src/config/database.ts`
- `backend/src/routes/transactions.routes.ts`
- `backend/src/routes/analysis.routes.ts`
- `backend/src/services/ai-client.ts`

The backend is responsible for:
- validating input payloads
- checking DB availability
- querying historical account transactions
- building context for risk analysis
- invoking AI models in parallel
- combining model outputs into a final score
- storing the assessment JSON in PostgreSQL

### 3. PostgreSQL data layer
The database setup in `backend/src/config/database.ts` creates and manages:
- `transactions` table
- `transaction_analyses` table
- `transaction_analysis_rows` table

This layer stores:
- transaction records with risk assessment JSON
- CSV analysis jobs and statuses
- validation errors and raw row data
- graph-analysis-related metadata

The schema also includes indexes for account, date, and analysis lookup performance.

### 4. AI service and model registry
The Python AI service in `ai-service/` is structured as a FastAPI app and currently includes:
- health endpoint
- prediction routes for transaction, anomaly, and GNN models
- model registry with artifact loading behavior
- middleware for timing and error handling

Key files:
- `ai-service/app/main.py`
- `ai-service/app/api/health.py`
- `ai-service/app/api/predict.py`
- `ai-service/app/services/model_registry.py`

The AI service is designed around three complementary risk components:
- transaction classification
- behavioral anomaly detection
- graph neural network / network-structure detection

These three outputs are then fused by the backend into a single risk signal using weighted aggregation.

### 5. Risk scoring flow
The system currently implements a practical risk fusion workflow:
1. A transaction is validated.
2. Past transactions for the sender/receiver accounts are fetched.
3. The backend creates behavioral and graph context.
4. It calls three AI endpoints in parallel:
   - transaction classifier
   - anomaly detector
   - GNN detector
5. The backend converts all available scores to normalized values.
6. A weighted final score is calculated.
7. The final result is assigned a category:
   - Monitor: below 40
   - Review: 40 to 74.9
   - Investigation Alert: 75 and above

This gives a more explainable and operationally useful risk output than a single opaque prediction.

### 6. CSV analysis and graph investigation workflow
The project has a basic investigation pipeline for bulk transaction review:
- CSV upload from the frontend
- validation of CSV structure and transaction fields
- staged rows and errors stored in DB
- asynchronous processing job execution
- retrieval of analysis results and summaries
- graph and pattern exploration for suspicious flow structures

This is a major part of the project because financial crime detection is not only about isolated transactions; it is also about suspicious network behavior and systemic patterns.

---

## What is already working in the current codebase
The repository shows a strong foundation for the final product. The main completed parts are:

- project structure is in place
- frontend pages are wired to backend endpoints
- backend API contracts are implemented
- database schema is established
- AI service endpoints are defined
- model registry and health checks are implemented
- transaction risk assessment logic is present
- CSV upload and processing pipeline is partially implemented
- graph-based analysis and suspicious patterns are included in the UI flow

This means the project is already at the stage of a working prototype / MVP rather than just a design document.

---

## What remains to build
This is the remaining work needed to make the project production-ready and fully reliable.

### 1. Real model training and artifact generation
The code expects model artifacts to exist, but the repo does not yet appear to provide a fully trained production-ready ML model pipeline with real artifact outputs.

Remaining work:
- train transaction classifier on real labeled data
- train anomaly detector on historical account behavior
- train or configure the GNN model checkpoints
- save artifacts in the expected model directories
- validate model performance and calibration
- connect metrics to the evaluation endpoints

### 2. Full AI model integration and validation
The current AI service exposes the right endpoints, but the actual model behavior must be validated end-to-end.

Remaining work:
- confirm inference contracts match the backend schema
- handle edge cases when models return incomplete or missing results
- tune score thresholds and risk categories using real-world data
- test degraded/unavailable model states

### 3. Real data ingestion and cleanup workflow
The app supports CSV upload, but a production system needs strong data quality and ingestion controls.

Remaining work:
- standardize account and transaction ID handling
- support more robust duplicate detection
- handle malformed external bank formats
- validate timezone and currency normalization
- design ingestion rules for production data sources

### 4. Stronger graph detection logic
The current code structure indicates graph and pattern analysis support, but the graph detection logic still needs deeper operational validation.

Remaining work:
- verify pattern detection thresholds against real transaction data
- tune fan-in / fan-out / cycle radius logic
- reduce false positives on normal business account activity
- produce analyst-friendly network explanations

### 5. Authentication and authorization
The current project is an analyst tool, but it does not yet appear to implement role-based access or authentication.

Remaining work:
- user authentication and session management
- analyst/admin role separation
- secure access to sensitive investigation data
- audit logs for investigation actions

### 6. Deployment and environment hardening
The app is structured well for local development, but deployment-level concerns are still open.

Remaining work:
- configure Docker / production deployment pipeline
- add environment management for dev, staging, and production
- secure database credentials and secrets
- set up reverse proxy, health checks, and monitoring
- create production deployment docs

### 7. Testing, QA, and reliability engineering
The code has a clear structure, but a robust system requires stronger reliability checks.

Remaining work:
- extend backend unit and integration tests
- test AI failure paths and fallback behavior
- add frontend UI tests for dashboard and network flow
- create end-to-end validation of analysis workflows
- automate CI checks for linting, type checks, and tests

### 8. Analyst workflow completeness
The current UI is promising, but the full investigation story needs to be complete.

Remaining work:
- detail view for every transaction and account
- case creation and case management flow
- analyst notes and comments
- evidence traceability per assessed transaction
- export / reporting workflow for investigations

---

## Recommended next milestone
The project is already beyond a conceptual stage. The right next milestone is to turn the current prototype into a reliable investigation platform by focusing on these priorities:

1. Train and validate real models
2. Confirm the backend + AI service contract works on real data
3. Verify the graph detection logic on realistic transaction datasets
4. Harden CSV ingestion and analysis pipelines
5. Add authentication and secure analyst workflows
6. Prepare deployment and monitoring setup

At that point, the system will move from an intelligent demo to a credible fraud investigation platform.

---

## Final assessment
The project is currently in a strong prototype/MVP stage. It contains the essential architecture and the major logic needed for a financial crime detection application, particularly in the areas of dashboarding, database persistence, AI orchestration, and network analysis.

However, it still requires practical model training, validation, production-grade security, deployment setup, and workflow completion before it can be considered a fully operational anti-money-laundering system.

This is a good engineering foundation, and the remaining tasks are clear and achievable.
