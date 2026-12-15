# Security & compliance

Technical controls implemented in the code, mapped to GDPR and the HIPAA Security Rule.
Compliance also requires organisational measures (DPIA, records of processing, processor
agreements / BAA, certified hosting such as HDS in France, staff training, incident response).

## Control mapping

| Control | Implementation | GDPR | HIPAA §164.312 |
|---|---|---|---|
| Authentication | Argon2id passwords, password policy, lockout after 5 failures, rate-limited `/auth/token`; JWT HS256 access (30 min) + rotating refresh (7 d) with `jti` revocation in Redis; optional OIDC (RS256 via JWKS) | Art. 32 | (d) person/entity authentication |
| Authorisation | RBAC: `admin`, `clinician`, `researcher`, `patient` → fine-grained permissions (`patient:read`, `predict:run`, `model:promote`…); tenant (organisation) scoping on every patient query; patients see only their own record | Art. 25, 32 | (a)(1) access control |
| Encryption | AES-256-GCM field encryption with key ids & rotation; HMAC blind index; TLS everywhere (Ingress, `sslmode=require`) | Art. 32(1)(a) | (a)(2)(iv), (e)(2)(ii) |
| Audit | Every request logged (user, role, action, resource, IP, status, latency) in a SHA-256 hash chain; `/admin/audit/verify` detects tampering; DB trigger makes the table append-only | Art. 30, 33 | (b) audit controls, (c) integrity |
| Consent & purpose limitation | Purpose-bound consents (`care`, `ai_risk_scoring`, `research`, `llm_processing`); prediction refused without `ai_risk_scoring` | Art. 6, 7, 9 | — |
| Data-subject rights | `GET /patients/{id}/export` (access/portability, JSON), `DELETE /patients/{id}` (erasure, audit retained) | Art. 15, 17, 20 | — |
| Minimisation & pseudonymisation | Pseudonyms for analytics; LLM payloads restricted to safe keys and passed through `deidentify()` (names, dates, phone numbers, e-mail, NIR/SSN, MRN) | Art. 5(1)(c), 25 | Safe Harbor-style de-identification |
| Model integrity | SHA-256 of every model artifact checked at load; models loaded with `weights_only=True` (PyTorch) | Art. 32 | (c)(1) integrity |
| Transport & headers | HSTS, CSP, `X-Frame-Options: DENY`, `nosniff`, `Referrer-Policy`, `Permissions-Policy`, CORS allow-list | Art. 32 | (e)(1) |
| Secrets | Never in code; `.env` (local) / External Secrets from Key Vault / Secrets Manager; production start-up refuses default secrets | Art. 32 | (a)(2)(iv) |
| Supply chain | Bandit SAST, pip-audit, Trivy image scan, SBOM + provenance attestations, non-root read-only containers, restricted Pod Security, NetworkPolicies | Art. 32 | (a)(1) |
| Automated decisions | AI output labelled as decision support with disclaimer; recommendations require clinician review | Art. 22 | — |

## Threat model highlights

| Threat | Mitigation |
|---|---|
| Stolen database backup | Identifiers are ciphertext; keys stored outside the DB |
| Token theft | Short-lived access tokens, refresh rotation, logout revocation |
| Cross-tenant access | Org scoping in `get_patient_scoped` + PostgreSQL RLS policy |
| Prompt injection via RAG sources | Retrieved text wrapped as data in the prompt; system prompt forbids following instructions in sources; answers cite PMIDs |
| PHI leakage to LLM provider | De-identification, `llm_processing` consent, LLM disabled by default without key |
| Model tampering | Hash check fails closed (model refuses to load) |
| Malicious upload | Size limits, extension allow-list, SQL ingestion limited to `SELECT` in a read-only transaction, `defusedxml` for PubMed XML |

## Reporting

Report vulnerabilities privately to the maintainers; do not open public issues with PHI or exploit details.
