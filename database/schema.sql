-- =====================================================================================
-- MedPredict AI — PostgreSQL 15+ schema
-- Generated from the SQLAlchemy models (backend/app/db/models.py) + hardening below.
-- Columns typed TEXT for mrn / first_name / last_name / birth_date / reports.content hold
-- AES-256-GCM ciphertext ("enc:v1:<kid>:<base64>") — never plaintext identifiers.
-- In production, schema evolution is managed by Alembic migrations.
-- =====================================================================================

CREATE TABLE audit_logs (
	id SERIAL NOT NULL, 
	ts TIMESTAMP WITH TIME ZONE NOT NULL, 
	user_id VARCHAR(64), 
	role VARCHAR(20), 
	action VARCHAR(10) NOT NULL, 
	resource VARCHAR(300) NOT NULL, 
	status_code INTEGER NOT NULL, 
	ip VARCHAR(64), 
	user_agent VARCHAR(300), 
	request_id VARCHAR(36) NOT NULL, 
	duration_ms FLOAT NOT NULL, 
	prev_hash VARCHAR(64) NOT NULL, 
	hash VARCHAR(64) NOT NULL, 
	PRIMARY KEY (id), 
	UNIQUE (hash)
);

CREATE INDEX ix_audit_logs_ts ON audit_logs (ts);
CREATE INDEX ix_audit_logs_user_id ON audit_logs (user_id);

CREATE TABLE organizations (
	id VARCHAR(36) NOT NULL, 
	name VARCHAR(200) NOT NULL, 
	kind VARCHAR(40) NOT NULL, 
	country VARCHAR(2) NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	PRIMARY KEY (id), 
	UNIQUE (name)
);

CREATE INDEX ix_organizations_created_at ON organizations (created_at);

CREATE TABLE patients (
	id VARCHAR(36) NOT NULL, 
	org_id VARCHAR(36), 
	pseudonym VARCHAR(16) NOT NULL, 
	mrn_index VARCHAR(64) NOT NULL, 
	mrn TEXT NOT NULL, 
	first_name TEXT NOT NULL, 
	last_name TEXT NOT NULL, 
	birth_date TEXT NOT NULL, 
	sex VARCHAR(10) NOT NULL, 
	smoking VARCHAR(10), 
	physical_activity VARCHAR(10), 
	family_history JSONB NOT NULL, 
	created_by VARCHAR(36), 
	created_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	PRIMARY KEY (id), 
	CONSTRAINT uq_patient_mrn_per_org UNIQUE (org_id, mrn_index), 
	FOREIGN KEY(org_id) REFERENCES organizations (id), 
	UNIQUE (pseudonym)
);

CREATE INDEX ix_patients_mrn_index ON patients (mrn_index);
CREATE INDEX ix_patients_created_at ON patients (created_at);
CREATE INDEX ix_patients_org_id ON patients (org_id);

CREATE TABLE consents (
	id VARCHAR(36) NOT NULL, 
	patient_id VARCHAR(36) NOT NULL, 
	purpose VARCHAR(40) NOT NULL, 
	legal_basis VARCHAR(40) NOT NULL, 
	granted BOOLEAN NOT NULL, 
	revoked_at TIMESTAMP WITH TIME ZONE, 
	created_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(patient_id) REFERENCES patients (id) ON DELETE CASCADE
);

CREATE INDEX ix_consents_patient_id ON consents (patient_id);
CREATE INDEX ix_consents_created_at ON consents (created_at);

CREATE TABLE observations (
	id VARCHAR(36) NOT NULL, 
	patient_id VARCHAR(36) NOT NULL, 
	code VARCHAR(40) NOT NULL, 
	loinc VARCHAR(20), 
	value FLOAT NOT NULL, 
	unit VARCHAR(30), 
	effective_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	source VARCHAR(40) NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(patient_id) REFERENCES patients (id) ON DELETE CASCADE
);

CREATE INDEX ix_obs_patient_code_time ON observations (patient_id, code, effective_at);
CREATE INDEX ix_observations_created_at ON observations (created_at);

CREATE TABLE users (
	id VARCHAR(36) NOT NULL, 
	email VARCHAR(254) NOT NULL, 
	full_name VARCHAR(200) NOT NULL, 
	hashed_password VARCHAR(255), 
	role VARCHAR(20) NOT NULL, 
	org_id VARCHAR(36), 
	patient_id VARCHAR(36), 
	is_active BOOLEAN NOT NULL, 
	failed_logins INTEGER NOT NULL, 
	locked_until TIMESTAMP WITH TIME ZONE, 
	last_login TIMESTAMP WITH TIME ZONE, 
	created_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(org_id) REFERENCES organizations (id), 
	FOREIGN KEY(patient_id) REFERENCES patients (id) ON DELETE SET NULL
);

CREATE UNIQUE INDEX ix_users_email ON users (email);
CREATE INDEX ix_users_created_at ON users (created_at);
CREATE INDEX ix_users_role ON users (role);

CREATE TABLE alerts (
	id VARCHAR(36) NOT NULL, 
	patient_id VARCHAR(36), 
	severity VARCHAR(10) NOT NULL, 
	message TEXT NOT NULL, 
	source VARCHAR(40) NOT NULL, 
	acknowledged_by VARCHAR(36), 
	acknowledged_at TIMESTAMP WITH TIME ZONE, 
	created_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(patient_id) REFERENCES patients (id) ON DELETE CASCADE, 
	FOREIGN KEY(acknowledged_by) REFERENCES users (id) ON DELETE SET NULL
);

CREATE INDEX ix_alerts_created_at ON alerts (created_at);
CREATE INDEX ix_alerts_patient_id ON alerts (patient_id);

CREATE TABLE datasets (
	id VARCHAR(36) NOT NULL, 
	name VARCHAR(200) NOT NULL, 
	owner_id VARCHAR(36), 
	parent_id VARCHAR(36), 
	storage_path VARCHAR(500) NOT NULL, 
	rows INTEGER NOT NULL, 
	columns INTEGER NOT NULL, 
	status VARCHAR(20) NOT NULL, 
	source VARCHAR(200) NOT NULL, 
	report JSONB NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(owner_id) REFERENCES users (id) ON DELETE SET NULL, 
	FOREIGN KEY(parent_id) REFERENCES datasets (id) ON DELETE SET NULL
);

CREATE INDEX ix_datasets_created_at ON datasets (created_at);

CREATE TABLE imaging_studies (
	id VARCHAR(36) NOT NULL, 
	patient_id VARCHAR(36), 
	user_id VARCHAR(36), 
	modality VARCHAR(10) NOT NULL, 
	filename_sha256 VARCHAR(64) NOT NULL, 
	result JSONB NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(patient_id) REFERENCES patients (id) ON DELETE CASCADE, 
	FOREIGN KEY(user_id) REFERENCES users (id) ON DELETE SET NULL
);

CREATE INDEX ix_imaging_studies_created_at ON imaging_studies (created_at);
CREATE INDEX ix_imaging_studies_patient_id ON imaging_studies (patient_id);

CREATE TABLE predictions (
	id VARCHAR(36) NOT NULL, 
	patient_id VARCHAR(36), 
	user_id VARCHAR(36), 
	disease VARCHAR(30) NOT NULL, 
	probability FLOAT NOT NULL, 
	band VARCHAR(12) NOT NULL, 
	model_name VARCHAR(40) NOT NULL, 
	model_version INTEGER, 
	inputs_hash VARCHAR(64) NOT NULL, 
	explanation JSONB NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(patient_id) REFERENCES patients (id) ON DELETE CASCADE, 
	FOREIGN KEY(user_id) REFERENCES users (id) ON DELETE SET NULL
);

CREATE INDEX ix_predictions_disease ON predictions (disease);
CREATE INDEX ix_predictions_created_at ON predictions (created_at);
CREATE INDEX ix_predictions_patient_id ON predictions (patient_id);

CREATE TABLE reports (
	id VARCHAR(36) NOT NULL, 
	patient_id VARCHAR(36) NOT NULL, 
	author_id VARCHAR(36), 
	content TEXT NOT NULL, 
	generated_by VARCHAR(60) NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(patient_id) REFERENCES patients (id) ON DELETE CASCADE, 
	FOREIGN KEY(author_id) REFERENCES users (id) ON DELETE SET NULL
);

CREATE INDEX ix_reports_created_at ON reports (created_at);
CREATE INDEX ix_reports_patient_id ON reports (patient_id);

CREATE TABLE training_jobs (
	id VARCHAR(36) NOT NULL, 
	dataset_id VARCHAR(36) NOT NULL, 
	disease VARCHAR(30) NOT NULL, 
	models JSONB NOT NULL, 
	status VARCHAR(20) NOT NULL, 
	result JSONB NOT NULL, 
	error TEXT, 
	started_by VARCHAR(36), 
	finished_at TIMESTAMP WITH TIME ZONE, 
	created_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(dataset_id) REFERENCES datasets (id) ON DELETE CASCADE, 
	FOREIGN KEY(started_by) REFERENCES users (id) ON DELETE SET NULL
);

CREATE INDEX ix_training_jobs_created_at ON training_jobs (created_at);

-- Deferred FK (users <-> patients cycle)
ALTER TABLE patients ADD CONSTRAINT fk_patients_created_by FOREIGN KEY (created_by) REFERENCES users (id) ON DELETE SET NULL;

-- -------------------------------------------------------------------------------------
-- Hardening
-- -------------------------------------------------------------------------------------

-- 1) Audit log is append-only: UPDATE / DELETE / TRUNCATE are rejected at the database level
--    (complements the application-level SHA-256 hash chain).
CREATE OR REPLACE FUNCTION audit_logs_immutable() RETURNS trigger AS $$
BEGIN
  RAISE EXCEPTION 'audit_logs is append-only';
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_audit_no_update BEFORE UPDATE OR DELETE ON audit_logs
  FOR EACH ROW EXECUTE FUNCTION audit_logs_immutable();
CREATE TRIGGER trg_audit_no_truncate BEFORE TRUNCATE ON audit_logs
  FOR EACH STATEMENT EXECUTE FUNCTION audit_logs_immutable();

-- 2) Clinical sanity constraints
ALTER TABLE predictions ADD CONSTRAINT ck_prob CHECK (probability >= 0 AND probability <= 1);
ALTER TABLE alerts ADD CONSTRAINT ck_alert_severity CHECK (severity IN ('info', 'warning', 'critical'));
ALTER TABLE users ADD CONSTRAINT ck_user_role CHECK (role IN ('admin', 'clinician', 'researcher', 'patient'));
ALTER TABLE consents ADD CONSTRAINT ck_consent_purpose CHECK (purpose IN ('care', 'ai_risk_scoring', 'research', 'llm_processing'));

-- 3) Multi-tenant row-level security (defence in depth on top of API scoping).
--    The API sets:  SET app.current_org = '<org uuid>';  per transaction.
ALTER TABLE patients ENABLE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON patients
  USING (org_id = current_setting('app.current_org', true) OR current_setting('app.current_org', true) = 'admin');

-- 4) Least-privilege roles
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'medpredict_readonly') THEN
    CREATE ROLE medpredict_readonly NOLOGIN;
  END IF;
END $$;
GRANT SELECT ON datasets, training_jobs, predictions TO medpredict_readonly;   -- analytics, no identifiers

-- 5) Analytics view: pseudonymised, latest value per biomarker (no direct identifiers)
CREATE OR REPLACE VIEW v_patient_features AS
SELECT p.pseudonym, p.sex, p.smoking, p.physical_activity, o.code, o.value, o.unit, o.effective_at
FROM patients p
JOIN LATERAL (
  SELECT DISTINCT ON (code) code, value, unit, effective_at
  FROM observations WHERE patient_id = p.id ORDER BY code, effective_at DESC
) o ON true;
GRANT SELECT ON v_patient_features TO medpredict_readonly;
