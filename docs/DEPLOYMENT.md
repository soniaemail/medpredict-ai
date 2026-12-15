# Deployment guide

Three targets, same images and configuration model (`MEDPREDICT_*` environment variables,
see `medpredict/config.py` and `.env.example`).

## 1. Local development (no Docker)

Requirements: Python 3.11–3.13, ~6 GB disk (PyTorch CPU).

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements/dev.txt                       # base + ML + tests
pip install -r requirements/dl.txt                        # + PyTorch, imaging, embeddings
python scripts/train_all.py --cv 3 --imaging --rag        # tabular models, CNN, U-Net, PubMed index
streamlit run dashboard/app.py                            # http://localhost:8501
uvicorn backend.app.main:app --reload                     # http://localhost:8000/docs
```

Defaults: SQLite (`artifacts/medpredict.db`), in-memory cache, MLflow in `artifacts/mlflow.db`
(`mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db`). The dashboard trains small models
on first launch if none are registered.

To create an API admin on first start set `MEDPREDICT_BOOTSTRAP_ADMIN_EMAIL` and
`MEDPREDICT_BOOTSTRAP_ADMIN_PASSWORD` (≥ 12 chars, mixed case, digit, symbol), then remove them.

Optional: `ANTHROPIC_API_KEY` (LLM features), `MEDPREDICT_NCBI_API_KEY` + `MEDPREDICT_NCBI_EMAIL`
(PubMed rate limit 10 req/s instead of 3).

## 1b. Streamlit Community Cloud (public demo)

The dashboard deploys as-is: entrypoint `dashboard/app.py`, Python **3.13**, dependencies from the
root `requirements.txt` (pinned to the versions the bundled models were trained with, CPU-only
PyTorch). Pre-trained demo models (`artifacts/models/`) and the PubMed index (`artifacts/rag/`) are
committed, so the app starts without training. Optional secrets (app ⋮ → Settings → Secrets):

```toml
ANTHROPIC_API_KEY = "..."   # enables Claude-written reports, RAG answers and the assistant
```

## 2. Docker Compose (full stack)

```bash
cp .env.example .env            # fill POSTGRES_PASSWORD, REDIS_PASSWORD, JWT secret, encryption key
docker compose build
docker compose --profile train run --rm trainer   # one-shot training into the shared volume
docker compose up -d
docker compose ps
```

| Service | URL | Notes |
|---|---|---|
| dashboard | http://localhost:8501 | Streamlit |
| api | http://localhost:8000/docs | OpenAPI (disabled when `MEDPREDICT_ENV=production`) |
| mlflow | http://localhost:5000 | experiment tracking, artifacts served by the server |
| postgres | internal | initialised with `database/schema.sql` |
| redis | internal | password-protected, AOF persistence |

Ports bind to `127.0.0.1` only; put a TLS reverse proxy in front for remote access.
The API container runs read-only, non-root, with all Linux capabilities dropped.

## 3. Kubernetes — Azure (AKS) or AWS (EKS)

### 3.1 Cloud prerequisites

| Need | Azure | AWS |
|---|---|---|
| Cluster | AKS (≥ 1.30, 3 zones, Workload Identity enabled) | EKS (≥ 1.30, 3 AZ, IRSA / Pod Identity) |
| PostgreSQL | Azure Database for PostgreSQL Flexible Server (zone-redundant HA, private endpoint, CMK) | Amazon RDS for PostgreSQL Multi-AZ (KMS encryption) |
| Redis | Azure Cache for Redis (TLS, port 6380) | ElastiCache Redis (in-transit + at-rest encryption) |
| Shared model volume (RWX) | Azure Files premium (`azurefile-csi-premium`) | EFS (`efs-sc`) |
| Secrets | Key Vault | Secrets Manager |
| Ingress & TLS | ingress-nginx + cert-manager (or Application Gateway for Containers) | ingress-nginx + cert-manager (or AWS Load Balancer Controller) |
| Registry | GHCR (or ACR) | GHCR (or ECR) |
| HIPAA / GDPR | Sign the BAA (Microsoft Product Terms), EU region (e.g. Germany West Central), HDS for France | Sign the BAA (AWS Artifact), EU region (e.g. eu-central-1) |

Cluster add-ons: ingress-nginx, cert-manager (`ClusterIssuer letsencrypt`),
External Secrets Operator (`ClusterSecretStore cloud-secret-store` pointing to Key Vault /
Secrets Manager), metrics-server (HPA), and MLflow (e.g. community Helm chart, service
`mlflow` in namespace `medpredict`, backed by PostgreSQL + Blob/S3).

### 3.2 Secrets to create in the vault

| Key | Example |
|---|---|
| `medpredict-database-url` | `postgresql+psycopg://user:***@host:5432/medpredict?sslmode=require` |
| `medpredict-redis-url` | `rediss://:***@host:6380/0` |
| `medpredict-jwt-secret` | `python -c "import secrets;print(secrets.token_urlsafe(64))"` |
| `medpredict-encryption-keys` | `k2:<new base64 32 bytes>,k1:<old>` (first key encrypts) |
| `anthropic-api-key` | optional |

### 3.3 Deploy

```bash
# initialise the database once
psql "$DATABASE_URL" -f database/schema.sql

# edit overlay placeholders (identity client id / IRSA role ARN, hosts in base Ingress)
kubectl apply -k infra/k8s/overlays/azure        # or overlays/aws
kubectl -n medpredict rollout status deploy/api
kubectl -n medpredict create job --from=cronjob/retrain initial-training
```

What you get: API (3–12 replicas, HPA on CPU, PDB, zone spread), dashboard (2 replicas,
sticky sessions for websockets), weekly retraining CronJob, TLS Ingress, default-deny
NetworkPolicies, restricted Pod Security Standard, non-root containers.

### 3.4 Operations

- **Model promotion:** retraining registers a new version but never promotes it. Review the model
  card on the MLOps page (or `GET /api/v1/ml/models/{name}/card`) and promote via the UI or
  `POST /api/v1/ml/models/{name}/promote`.
- **Key rotation:** prepend a new key id to `MEDPREDICT_ENCRYPTION_KEYS`, roll the pods; old data
  stays readable; re-encrypt at leisure.
- **Audit integrity:** schedule `GET /api/v1/admin/audit/verify` and alert on `valid=false`.
- **Backups:** managed PostgreSQL PITR (≥ 35 days), snapshot of the artifacts share.
- **Observability:** JSON logs to Azure Monitor / CloudWatch; health endpoints
  `/api/v1/health/live` and `/api/v1/health/ready`.

## 4. CI/CD (GitHub Actions)

| Workflow | Trigger | Steps |
|---|---|---|
| `ci.yml` | push to `main`, pull requests | ruff · bandit · pytest on Python 3.11/3.12/3.13 with coverage · pip-audit · Docker build + Trivy (fail on HIGH/CRITICAL) · kustomize render + kubeconform |
| `cd.yml` | tag `vX.Y.Z` or manual | build & push images to GHCR with SBOM and provenance · OIDC login to Azure or AWS (no long-lived keys) · deploy staging + smoke test · production behind a protected environment (manual approval) |

Repository configuration: secrets `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`
or `AWS_DEPLOY_ROLE_ARN`; variables `AKS_RESOURCE_GROUP`, `AKS_CLUSTER` or `EKS_CLUSTER`,
`AWS_REGION`, `STAGING_API_HOST`; environments `staging` and `production` (required reviewers).

Release:

```bash
git tag v1.0.0 && git push origin v1.0.0
```
