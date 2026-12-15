# MedPredict AI — AI Early Disease Detection Platform

> End-to-end clinical AI platform: data ingestion → cleaning → biostatistics → calibrated ML risk
> models → explainability → medical imaging (CNN + U-Net) → RAG over PubMed → LLM assistant →
> real-time monitoring → MLOps. Built as a portfolio project for a **Master in Data Science**.

**🚀 Live demo:** <https://medpredict-ai-early-detection.streamlit.app> (the app may take a moment to wake up after a period of inactivity)

⚠️ **Research & education software — not a medical device.** All bundled data is synthetic.
Predictions must never be used for diagnosis or treatment decisions.

---

## What it does

| Module | Highlights |
|---|---|
| **Ingestion** | CSV · Excel · JSON · Parquet · PostgreSQL (read-only `SELECT`) · **FHIR R4** bundles & REST (`Observation`, `Patient`) · EHR long→wide pivot · LOINC mapping · column-alias harmonisation |
| **Cleaning** | Physiological plausibility rules · outliers (IQR, z-score, modified z, Isolation Forest) · imputation (median, KNN, MICE) · scaling · one-hot / ordinal encoding · data-quality profile |
| **Biostatistics** | Descriptive stats · Table 1 · correlations with FDR · auto-selected tests (t / Welch / Mann-Whitney / χ² / Fisher) + effect sizes · ANOVA + Tukey · logistic (OR) & linear (HC3, VIF) regression · **Kaplan-Meier + log-rank · Cox PH** (HR, C-index, Schoenfeld) |
| **Machine learning** | Logistic Regression · Random Forest · XGBoost · LightGBM · CatBoost · SVM · MLP · **PyTorch tabular net** — stratified CV leaderboard, probability **calibration**, Youden threshold, bootstrap AUC CI, decision-curve net benefit, **subgroup fairness audit** |
| **Risk engine** | Diabetes · cardiovascular · chronic kidney disease · hypertension · cancer — calibrated probabilities, risk bands, guideline-based recommendations (ADA, ESC/ESH, KDIGO, WHO) and critical alerts |
| **Explainability** | **SHAP** (TreeExplainer / permutation) · **LIME** · permutation importance · per-patient attributions aggregated back to clinical variables |
| **Medical imaging** | DICOM reader (PHI tags dropped) · CT windowing · **CNN classifier** (custom LesionNet or ResNet / DenseNet / EfficientNet) · **U-Net segmentation** (Dice-BCE) · **Grad-CAM** · mixed precision |
| **Generative AI** | **Claude** (streaming, PHI de-identification before any call) · automatic medical reports · personalised recommendations · medical chatbot (clinician / patient personas, red-flag emergency triage) · **RAG over PubMed** (E-utilities, hybrid BM25 + TF-IDF + optional dense retrieval, reciprocal-rank fusion, PMID citations) |
| **Dashboard** | Streamlit multi-page app, Plotly charts, light/dark themes, KPIs, cohort analytics, **real-time vital-sign monitoring** with NEWS2-style alerts |
| **MLOps** | **MLflow** tracking · file-based model registry with SHA-256 integrity and `production` alias · model cards · PSI data-drift monitoring · weekly retraining CronJob |
| **Security** | JWT (access + rotating refresh, revocation) · optional **OAuth2/OIDC** (Entra ID, Keycloak, Cognito) · **RBAC** (admin / clinician / researcher / patient) · **AES-256-GCM** field encryption with key rotation · blind index · hash-chained **audit log** · GDPR consent, export & erasure · rate limiting · security headers |

## Architecture

```mermaid
flowchart LR
  subgraph Clients
    UI[Streamlit dashboard]
    EXT[EHR / FHIR server / scripts]
  end
  subgraph Platform
    API[FastAPI /api/v1<br/>JWT · RBAC · audit]
    CORE[(medpredict core library<br/>data · stats · ml · vision · genai · mlops)]
    TR[Trainer job / CronJob]
  end
  subgraph Data
    PG[(PostgreSQL<br/>encrypted PHI)]
    RD[(Redis<br/>cache · rate limit · revocation)]
    ART[(Artifacts volume<br/>model registry · RAG index)]
    MLF[(MLflow)]
  end
  subgraph External
    LLM[Claude API]
    PM[PubMed E-utilities]
  end
  UI --> CORE
  EXT --> API --> CORE
  API --> PG & RD
  CORE --> ART
  TR --> CORE --> MLF
  CORE -. de-identified .-> LLM
  CORE --> PM
```

The **core library** (`medpredict/`) holds all data-science logic and is used by both the
FastAPI service and the Streamlit dashboard — one implementation, two front doors.
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Repository layout

```
medpredict-ai/
├── medpredict/              # core library
│   ├── data/                # schema (21 features, LOINC), synthetic cohort, ingestion, cleaning
│   ├── stats/               # biostatistics & survival analysis
│   ├── ml/                  # model zoo, training pipeline, explainability, risk engine
│   ├── vision/              # CNN, U-Net, Grad-CAM, DICOM, training & inference
│   ├── genai/               # LLM client, PubMed RAG, reports, chatbot
│   └── mlops/               # experiment tracking & model registry
├── backend/app/             # FastAPI: core (security, crypto, audit, cache), db, api/v1
├── dashboard/               # Streamlit app + 12 views
├── database/schema.sql      # PostgreSQL DDL + hardening (append-only audit, RLS)
├── scripts/train_all.py     # train & register every model
├── tests/                   # pytest suite (unit + API integration)
├── infra/docker/            # API and dashboard images (non-root, multi-stage)
├── infra/k8s/               # kustomize base + Azure (AKS) / AWS (EKS) overlays
├── .github/workflows/       # CI (lint, SAST, tests, image scan) & CD (GHCR, OIDC deploy)
├── docker-compose.yml
└── docs/                    # architecture, database, security, deployment, model card
```

## Quick start (local, no Docker)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    ·    macOS/Linux: source .venv/bin/activate
pip install -r requirements/dl.txt            # or requirements/ml.txt without PyTorch
python scripts/train_all.py --cv 3 --imaging --rag   # ~10 min on CPU
streamlit run dashboard/app.py                # http://localhost:8501
uvicorn backend.app.main:app --reload         # http://localhost:8000/docs
pytest                                        # test suite
```

Optional: `ANTHROPIC_API_KEY` enables the LLM features (otherwise deterministic offline
fallbacks are used); `MEDPREDICT_NCBI_API_KEY` raises PubMed rate limits.

With Docker: `cp .env.example .env`, fill in secrets, then
`docker compose --profile train run --rm trainer && docker compose up -d`.
Full guide: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Results on the synthetic cohort (8 000 patients, held-out test set)

Run `python scripts/train_all.py` and open the **MLOps** page for the exact numbers of your run;
each registered model ships a model card with AUROC (95 % bootstrap CI), AUPRC, Brier score,
sensitivity/specificity at the Youden threshold and the subgroup audit.
Because the data is simulated from known equations, these numbers demonstrate that the pipeline
works — they say nothing about real-world clinical performance.

## Documentation

- [Architecture](docs/ARCHITECTURE.md) — components, data flows, design decisions
- [Database](docs/DATABASE.md) — ER diagram and encryption model
- [Security & compliance](docs/SECURITY.md) — GDPR / HIPAA control mapping
- [Deployment](docs/DEPLOYMENT.md) — local, Docker Compose, AKS / EKS, CI/CD
- [Model card](docs/MODEL_CARD.md) — intended use, data, metrics, limitations

## Honest limitations

- Synthetic tabular data and synthetic imaging phantoms: no claim of clinical validity.
  The imaging pipeline is ready for public datasets (LIDC-IDRI, BraTS, ChestX-ray14) through
  `ImageFolderDataset` / `SegmentationDataset`, but has not been trained on them here.
- The LLM output is decision support text, always labelled as AI-generated and requiring review.
- Compliance features are technical controls; GDPR/HIPAA compliance also requires
  organisational measures (DPIA, BAA/DPA with processors, hosting certification such as HDS in France).
