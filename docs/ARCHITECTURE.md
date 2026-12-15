# Architecture

## 1. Principles

1. **One core, many front doors.** All data-science logic lives in the `medpredict` package.
   The FastAPI service (`backend/`) and the Streamlit dashboard (`dashboard/`) are thin
   adapters over it, so a model trained in a notebook, a CronJob or the UI behaves identically.
2. **Privacy by design.** Direct identifiers are encrypted at the field level, analytics work on
   pseudonyms, and text is de-identified before it leaves the platform for an LLM.
3. **Reproducibility.** Every training run is tracked (MLflow + JSON mirror); every model version
   is immutable, hashed (SHA-256) and promoted explicitly through a `production` alias.
4. **Graceful degradation.** No API key → deterministic offline report/answers. No PyTorch →
   imaging disabled, tabular stack still works. No Redis → in-memory cache. No MLflow → JSON runs.
5. **Calibrated, explainable, audited.** A probability shown to a clinician is calibrated, comes
   with its attribution and its guideline rationale, and the access is written to the audit chain.

## 2. Components

```mermaid
flowchart TB
  subgraph medpredict[medpredict core]
    D[data<br/>schema · synthetic · ingestion · cleaning]
    S[stats<br/>tests · regression · survival]
    M[ml<br/>models · pipeline · explain · risk]
    V[vision<br/>CNN · U-Net · Grad-CAM · DICOM]
    G[genai<br/>llm · rag · reports · chatbot]
    O[mlops<br/>tracking · registry]
  end
  D --> S & M
  M --> O
  V --> O
  M --> G
  G --> |PubMed| RAGKB[(RAG index)]
  API[FastAPI] --> medpredict
  UI[Streamlit] --> medpredict
```

| Layer | Responsibility | Key files |
|---|---|---|
| `data` | 21 clinical features with LOINC codes & plausible ranges; multi-format ingestion; cleaning pipeline | `schema.py`, `ingestion.py`, `cleaning.py` |
| `stats` | Classical biostatistics with effect sizes and multiple-testing correction | `analysis.py` |
| `ml` | Model zoo, leak-free sklearn `Pipeline` (preprocessing inside CV), calibration, threshold selection, fairness audit | `pipeline.py`, `models.py`, `explain.py`, `risk.py` |
| `vision` | Image I/O, CNN classifier, U-Net, training loop with AMP & early stopping, inference service | `models.py`, `train.py`, `inference.py` |
| `genai` | Claude client (streaming, typed errors, refusal handling, server-side fallback), PubMed RAG, reports, chatbot | `llm.py`, `rag.py`, `reports.py`, `chatbot.py` |
| `mlops` | Experiment tracking & versioned registry with integrity checks | `tracking.py` |
| `backend/app/core` | JWT/OIDC, RBAC, AES-GCM, audit hash-chain, cache/rate limit | `security.py`, `crypto.py`, `audit.py`, `cache.py` |
| `backend/app/api/v1` | REST resources: auth, patients, data & analytics, ML, imaging & GenAI, admin | `*.py` |

## 3. Key flows

### 3.1 Risk prediction (API)

```mermaid
sequenceDiagram
  participant C as Clinician
  participant A as FastAPI
  participant DB as PostgreSQL
  participant R as RiskEngine
  C->>A: POST /patients/{id}/predict (JWT)
  A->>A: RBAC predict:run · tenant scope · consent ai_risk_scoring
  A->>DB: latest observations per LOINC code
  A->>R: predict(features, explain=True)
  R->>R: load production models (sha256 verified), calibrated proba, SHAP
  R-->>A: risks + bands + attributions + recommendations
  A->>DB: predictions, alerts (critical), audit log entry
  A-->>C: PatientRiskReport
```

### 3.2 Training

`scripts/train_all.py` (or `POST /ml/train`, or the ML Lab page) →
cohort → 64/16/20 stratified split → CV leaderboard over the selected algorithms →
best model refit → calibration (isotonic/sigmoid on the validation split) →
Youden threshold → test metrics with bootstrap CI, decision curve, subgroup audit →
MLflow run → registry `models/<disease>/v<N>/` with model card → `production` alias
on first version (later promotions are a human decision).

### 3.3 RAG answer

Question → de-identification → hybrid retrieval (BM25 + TF-IDF, optional sentence-transformer
embeddings, reciprocal-rank fusion, max 2 chunks per article) → Claude prompt with numbered
sources → streamed answer with `[PMID]` citations. Without an API key, an extractive answer is
built from the top passages.

### 3.4 Chatbot safety

Red-flag patterns (chest pain, stroke signs, suicidal ideation…) short-circuit the LLM and return
emergency numbers (15/112, 3114). Patient persona never gives dosing; clinician persona cites
guidelines. All prompts are de-identified.

## 4. Design decisions

| Decision | Why |
|---|---|
| Streamlit for the UI | Fastest path to a rich data-science UI in pure Python; Plotly charts, native multipage navigation, light/dark theming. The REST API stays available for any web/mobile client. |
| Calibration + Youden threshold | Clinical scores are read as probabilities; uncalibrated boosted trees over-/under-estimate risk. |
| File-based registry + MLflow | Registry works offline and on a shared RWX volume; MLflow adds the experiment UI. |
| Field encryption in the app layer | Protects against DB dumps/backups leakage and DBA access; key rotation by key id prefix. |
| Hash-chained audit log + DB trigger | Tamper evidence (chain) and tamper resistance (append-only trigger). |
| Synthetic data generator from latent equations | Allows realistic correlations, survival times and missingness without any real patient data. |
