# Database

PostgreSQL 15+ (SQLite is used for local development and tests). The DDL is in
[`database/schema.sql`](../database/schema.sql), generated from the SQLAlchemy models in
`backend/app/db/models.py` and extended with database-level hardening.

## Entity–relationship diagram

```mermaid
erDiagram
  organizations ||--o{ users : employs
  organizations ||--o{ patients : owns
  patients ||--o{ observations : has
  patients ||--o{ consents : grants
  patients ||--o{ predictions : receives
  patients ||--o{ imaging_studies : has
  patients ||--o{ alerts : triggers
  patients ||--o{ reports : has
  users ||--o{ datasets : uploads
  users ||--o{ training_jobs : starts
  users ||--o{ audit_logs : performs

  patients {
    uuid id PK
    text mrn "AES-256-GCM"
    string mrn_index "HMAC blind index"
    string pseudonym "PSN-xxxx"
    text first_name "encrypted"
    text last_name "encrypted"
    text birth_date "encrypted"
    string sex
    string org_id FK
  }
  observations {
    uuid id PK
    uuid patient_id FK
    string code "canonical feature"
    string loinc
    float value
    string unit
    timestamptz effective_at
    string source "manual|fhir|device|import"
  }
  predictions {
    uuid id PK
    uuid patient_id FK
    string disease
    float probability
    string band
    string model_version
    json explanation
  }
  consents {
    uuid id PK
    uuid patient_id FK
    string purpose "care|ai_risk_scoring|research|llm_processing"
    bool granted
  }
  audit_logs {
    int id PK
    string action
    string resource
    string prev_hash
    string hash "sha256 chain"
  }
```

## Encryption model

| Data | Protection |
|---|---|
| MRN, names, birth date, report content | AES-256-GCM, stored as `enc:v1:<key-id>:<base64(nonce‖ciphertext‖tag)>`; keys from `MEDPREDICT_ENCRYPTION_KEYS` (Key Vault / Secrets Manager in production); the first key encrypts, all keys decrypt → rotation without downtime |
| MRN lookup | HMAC-SHA-256 blind index (`mrn_index`), unique per organisation |
| Analytics | `pseudonym` and the `v_patient_features` view — no direct identifiers |
| Passwords | Argon2id |
| At rest / in transit | Managed PostgreSQL storage encryption + TLS (`sslmode=require`) |

## Hardening in `schema.sql`

- `audit_logs` is append-only: `UPDATE`, `DELETE`, `TRUNCATE` raise an exception (trigger).
- `CHECK` constraints on probabilities, roles, alert severities and consent purposes.
- Row-level security policy for tenant isolation on `patients` (`SET app.current_org`).
- `medpredict_readonly` role restricted to de-identified analytics tables and view.

## Migrations

`schema.sql` initialises a fresh database (Docker Compose mounts it into
`docker-entrypoint-initdb.d`). For evolution in production use Alembic
(`alembic revision --autogenerate`) against the SQLAlchemy metadata.
