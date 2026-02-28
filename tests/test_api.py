"""
Tests for the Diabetes Prediction API.
Run with: pytest tests/ -v
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Mock DB before importing app
@pytest.fixture(scope="module")
def client():
    from app.main import app
    from app.database import Base, engine

    # Use SQLite for testing
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.database import get_db

    test_engine = create_engine("sqlite:///./test.db", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as c:
        yield c

    Base.metadata.drop_all(bind=test_engine)
    if os.path.exists("./test.db"):
        os.remove("./test.db")


SAMPLE_PATIENT = {
    "gender": "Male",
    "age": 45.0,
    "hypertension": True,
    "heart_disease": False,
    "smoking_history": "former",
    "bmi": 32.5,
    "hba1c_level": 6.2,
    "blood_glucose_level": 145,
    "model": "random_forest",
    "save_to_db": True,
}

LOW_RISK_PATIENT = {
    "gender": "Female",
    "age": 25.0,
    "hypertension": False,
    "heart_disease": False,
    "smoking_history": "never",
    "bmi": 22.0,
    "hba1c_level": 5.0,
    "blood_glucose_level": 90,
    "model": "random_forest",
    "save_to_db": True,
}


class TestHealth:
    def test_root(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "message" in r.json()

    def test_health(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


class TestPrediction:
    def test_predict_returns_200(self, client):
        r = client.post("/predict/", json=SAMPLE_PATIENT)
        assert r.status_code == 200

    def test_predict_response_structure(self, client):
        r = client.post("/predict/", json=SAMPLE_PATIENT)
        data = r.json()
        assert "diabetes_risk" in data
        assert "risk_probability" in data
        assert "risk_percentage" in data
        assert "risk_category" in data
        assert "top_factors" in data
        assert "recommendations" in data
        assert isinstance(data["top_factors"], list)
        assert isinstance(data["recommendations"], list)

    def test_risk_probability_range(self, client):
        r = client.post("/predict/", json=SAMPLE_PATIENT)
        prob = r.json()["risk_probability"]
        assert 0.0 <= prob <= 1.0

    def test_risk_category_valid(self, client):
        r = client.post("/predict/", json=SAMPLE_PATIENT)
        assert r.json()["risk_category"] in ["Low", "Moderate", "High"]

    def test_low_risk_patient(self, client):
        r = client.post("/predict/", json=LOW_RISK_PATIENT)
        assert r.status_code == 200
        assert r.json()["risk_category"] in ["Low", "Moderate"]

    def test_logistic_regression_model(self, client):
        payload = {**SAMPLE_PATIENT, "model": "logistic_regression"}
        r = client.post("/predict/", json=payload)
        assert r.status_code == 200
        assert r.json()["model_used"] == "logistic_regression"

    def test_invalid_model(self, client):
        payload = {**SAMPLE_PATIENT, "model": "nonexistent_model"}
        r = client.post("/predict/", json=payload)
        assert r.status_code == 422  # Pydantic validation

    def test_age_out_of_range(self, client):
        payload = {**SAMPLE_PATIENT, "age": 999}
        r = client.post("/predict/", json=payload)
        assert r.status_code == 422

    def test_bmi_out_of_range(self, client):
        payload = {**SAMPLE_PATIENT, "bmi": 5.0}
        r = client.post("/predict/", json=payload)
        assert r.status_code == 422


class TestModelComparison:
    def test_compare_returns_200(self, client):
        r = client.get("/compare-models/")
        assert r.status_code == 200

    def test_compare_has_models(self, client):
        r = client.get("/compare-models/")
        data = r.json()
        assert "models" in data
        assert len(data["models"]) >= 2
        assert "best_model" in data
        assert "feature_importances" in data
        assert "dataset_info" in data

    def test_model_metrics_present(self, client):
        r = client.get("/compare-models/")
        for model in r.json()["models"]:
            assert "accuracy" in model
            assert "precision" in model
            assert "recall" in model
            assert "f1" in model
            assert "roc_auc" in model


class TestExplain:
    def test_explain_returns_200(self, client):
        payload = {k: v for k, v in SAMPLE_PATIENT.items() if k not in ("save_to_db", "patient_name", "patient_ref")}
        r = client.post("/explain/", json=payload)
        assert r.status_code == 200

    def test_explain_structure(self, client):
        payload = {k: v for k, v in SAMPLE_PATIENT.items() if k not in ("save_to_db", "patient_name", "patient_ref")}
        r = client.post("/explain/", json=payload)
        data = r.json()
        assert "shap_values" in data
        assert "feature_values" in data
        assert "summary" in data
        assert "base_value" in data
        assert len(data["shap_values"]) == 8  # 8 features

    def test_explain_summary_is_string(self, client):
        payload = {k: v for k, v in SAMPLE_PATIENT.items() if k not in ("save_to_db", "patient_name", "patient_ref")}
        r = client.post("/explain/", json=payload)
        assert isinstance(r.json()["summary"], str)
        assert len(r.json()["summary"]) > 0


class TestPatientHistory:
    def test_list_empty(self, client):
        r = client.get("/patients/?limit=5")
        assert r.status_code == 200
        assert "total" in r.json()
        assert "records" in r.json()

    def test_prediction_saved(self, client):
        client.post("/predict/", json={**SAMPLE_PATIENT, "patient_ref": "TEST-001"})
        r = client.get("/patients/?patient_ref=TEST-001")
        assert r.status_code == 200
        assert r.json()["total"] >= 1

    def test_get_record_by_id(self, client):
        resp = client.post("/predict/", json={**SAMPLE_PATIENT, "patient_ref": "TEST-002"})
        rec_id = resp.json().get("record_id")
        if rec_id:
            r = client.get(f"/patients/{rec_id}")
            assert r.status_code == 200
            assert r.json()["id"] == rec_id

    def test_filter_by_risk_category(self, client):
        r = client.get("/patients/?risk_category=High")
        assert r.status_code == 200

    def test_stats_endpoint(self, client):
        r = client.get("/patients/stats/summary")
        assert r.status_code == 200
        assert "total_predictions" in r.json()

    def test_delete_record(self, client):
        resp = client.post("/predict/", json={**SAMPLE_PATIENT, "patient_ref": "DELETE-ME"})
        rec_id = resp.json().get("record_id")
        if rec_id:
            r = client.delete(f"/patients/{rec_id}")
            assert r.status_code == 200
            r2 = client.get(f"/patients/{rec_id}")
            assert r2.status_code == 404

    def test_get_nonexistent_record(self, client):
        r = client.get("/patients/999999")
        assert r.status_code == 404
