import io

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app

ADMIN = ("admin@test.org", "Adm1n!Password#2026")
EXAMPLE = {"age": 61, "sex": "male", "bmi": 32.5, "systolic_bp": 152, "diastolic_bp": 94, "glucose": 121, "hba1c": 6.3,
           "cholesterol": 236, "hdl": 37, "ldl": 162, "triglycerides": 220, "creatinine": 1.2, "egfr": 66, "crp": 5.1,
           "smoking": "current", "physical_activity": "low", "family_history_diabetes": 1}


@pytest.fixture(scope="module")
def client(trained_models):
    with TestClient(app) as c:
        yield c


def _login(client, email, password):
    r = client.post("/api/v1/auth/token", data={"username": email, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}, r.json()


@pytest.fixture(scope="module")
def admin(client):
    return _login(client, *ADMIN)[0]


@pytest.fixture(scope="module")
def clinician(client, admin):
    client.post("/api/v1/auth/users", headers=admin, json={"email": "dr.house@test.org", "full_name": "Dr Test",
                                                          "password": "Cl1nician!Pass-2026", "role": "clinician"})
    return _login(client, "dr.house@test.org", "Cl1nician!Pass-2026")[0]


@pytest.fixture(scope="module")
def researcher(client, admin):
    client.post("/api/v1/auth/users", headers=admin, json={"email": "res@test.org", "full_name": "Researcher",
                                                          "password": "Res3archer!Pass-2026", "role": "researcher"})
    return _login(client, "res@test.org", "Res3archer!Pass-2026")[0]


def test_health_and_security_headers(client):
    r = client.get("/api/v1/health/ready")
    assert r.status_code == 200 and r.json()["checks"]["database"] == "ok"
    assert r.headers["x-content-type-options"] == "nosniff" and "x-request-id" in r.headers


def test_auth_failures(client):
    assert client.get("/api/v1/patients").status_code == 401
    r = client.post("/api/v1/auth/token", data={"username": ADMIN[0], "password": "wrong"})
    assert r.status_code == 401


def test_refresh_rotation(client):
    _, tok = _login(client, *ADMIN)
    r1 = client.post("/api/v1/auth/refresh", json={"refresh_token": tok["refresh_token"]})
    assert r1.status_code == 200
    r2 = client.post("/api/v1/auth/refresh", json={"refresh_token": tok["refresh_token"]})
    assert r2.status_code == 401  # rotated token cannot be replayed


def test_weak_password_rejected(client, admin):
    r = client.post("/api/v1/auth/users", headers=admin, json={"email": "weak@test.org", "full_name": "Weak",
                                                              "password": "alllowercase1", "role": "clinician"})
    assert r.status_code == 422


def test_adhoc_risk_prediction(client, clinician):
    r = client.post("/api/v1/predict/risk", headers=clinician, json={"features": EXAMPLE})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["risks"]) == 5 and body["recommendations"] and body["disclaimer"]
    bad = client.post("/api/v1/predict/risk", headers=clinician, json={"features": {**EXAMPLE, "hba1c": 40}})
    assert bad.status_code == 422  # physiologically impossible


def test_patient_lifecycle_with_consent_and_gdpr(client, clinician, researcher, admin):
    new = {"mrn": "MRN-0001", "first_name": "Jeanne", "last_name": "Martin", "birth_date": "1964-05-02", "sex": "female",
           "smoking": "former", "physical_activity": "moderate", "family_history": {"diabetes": 1}, "consent_ai_processing": False}
    r = client.post("/api/v1/patients", headers=clinician, json=new)
    assert r.status_code == 201, r.text
    pid = r.json()["id"]
    assert client.post("/api/v1/patients", headers=clinician, json=new).status_code == 409  # duplicate MRN

    obs = [{"code": "hba1c", "value": 6.6}, {"code": "systolic_bp", "value": 186}, {"code": "diastolic_bp", "value": 104},
           {"code": "bmi", "value": 33}, {"code": "egfr", "value": 52}, {"code": "ldl", "value": 171}]
    assert client.post(f"/api/v1/patients/{pid}/observations", headers=clinician, json=obs).status_code == 201
    assert client.post(f"/api/v1/patients/{pid}/observations", headers=clinician, json=[{"code": "hba1c", "value": 99}]).status_code == 422

    # No consent yet → AI scoring blocked
    assert client.post(f"/api/v1/patients/{pid}/predict", headers=clinician).status_code == 403
    assert client.post(f"/api/v1/patients/{pid}/consents", headers=clinician,
                       json={"purpose": "ai_risk_scoring", "granted": True}).status_code == 201
    pred = client.post(f"/api/v1/patients/{pid}/predict", headers=clinician)
    assert pred.status_code == 200 and pred.json()["alerts"]  # severe BP alert

    rep = client.post(f"/api/v1/patients/{pid}/report", headers=clinician, json={"language": "English"})
    assert rep.status_code == 200 and "Risk summary" in rep.json()["markdown"] and rep.json()["llm_used"] is False

    alerts = client.get("/api/v1/alerts", headers=clinician).json()
    assert any(a["patient_id"] == pid for a in alerts)

    # Researchers never see identified records
    assert client.get(f"/api/v1/patients/{pid}", headers=researcher).status_code == 403
    search = client.get("/api/v1/patients", headers=clinician, params={"mrn": "mrn-0001"}).json()
    assert search["total"] == 1 and search["items"][0]["last_name"] == "Martin"

    export = client.get(f"/api/v1/patients/{pid}/export", headers=clinician).json()
    assert export["patient"]["first_name"] == "Jeanne" and len(export["observations"]) == 6

    assert client.delete(f"/api/v1/patients/{pid}", headers=clinician).status_code == 403  # admin only
    assert client.delete(f"/api/v1/patients/{pid}", headers=admin).status_code == 204
    assert client.get(f"/api/v1/patients/{pid}", headers=clinician).status_code == 404


def test_datasets_analytics(client, researcher):
    csv = "age,sex,bmi,glucose,has_diabetes\n" + "\n".join(
        f"{40 + i % 30},{'male' if i % 2 else 'female'},{24 + i % 9},{90 + i % 40},{int(i % 7 == 0)}" for i in range(300))
    up = client.post("/api/v1/datasets/upload", headers=researcher, files={"file": ("cohort.csv", io.BytesIO(csv.encode()), "text/csv")})
    assert up.status_code == 201, up.text
    ds = client.post("/api/v1/datasets/synthetic", headers=researcher, params={"n": 800}).json()
    clean = client.post(f"/api/v1/datasets/{ds['id']}/clean", headers=researcher, json={}).json()
    assert clean["parent_id"] == ds["id"] and clean["status"] == "cleaned"
    did = clean["id"]
    assert client.get(f"/api/v1/analytics/{did}/descriptive", headers=researcher).status_code == 200
    r = client.post(f"/api/v1/analytics/{did}/regression/logistic", headers=researcher,
                    json={"outcome": "has_cvd", "predictors": ["age", "sex", "smoking"]})
    assert r.status_code == 200 and r.json()["auc"] > 0.6
    km = client.post(f"/api/v1/analytics/{did}/survival/kaplan-meier", headers=researcher, json={"group": "sex"})
    assert km.status_code == 200 and "logrank" in km.json()
    assert client.post(f"/api/v1/analytics/{did}/compare", headers=researcher,
                       json={"variable": "nope", "group": "sex"}).status_code == 422


def test_training_job(client, researcher):
    ds = client.post("/api/v1/datasets/synthetic", headers=researcher, params={"n": 1000}).json()
    r = client.post("/api/v1/ml/train", headers=researcher,
                    json={"dataset_id": ds["id"], "disease": "hypertension", "models": ["logistic_regression"], "cv_folds": 2})
    assert r.status_code == 202
    job = client.get(f"/api/v1/ml/jobs/{r.json()['job_id']}", headers=researcher).json()
    assert job["status"] == "succeeded", job  # TestClient runs background tasks synchronously
    assert job["result"]["test_metrics"]["roc_auc"] > 0.6
    models = client.get("/api/v1/ml/models", headers=researcher).json()
    assert any(m["name"] == "hypertension" and m["version"] >= 2 for m in models)


def test_rbac_and_audit_chain(client, researcher, admin):
    assert client.get("/api/v1/admin/audit", headers=researcher).status_code == 403
    log = client.get("/api/v1/admin/audit", headers=admin).json()
    assert log and {"action", "resource", "hash"} <= set(log[0])
    assert client.get("/api/v1/admin/audit/verify", headers=admin).json()["valid"] is True
