from fastapi.testclient import TestClient

from app import app, bucket_tenure

client = TestClient(app)

VALID = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": 6, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No",
    "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.0, "TotalCharges": 510.0,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_valid():
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 100
    assert body["risk_tier"] in {"LOW", "MEDIUM", "HIGH"}
    assert body["recommended_action"]


def test_predict_rejects_unknown_category():
    r = client.post("/predict", json={**VALID, "Contract": "Month to month"})
    assert r.status_code == 422


def test_predict_rejects_missing_fields():
    r = client.post("/predict", json={"Contract": "Month-to-month"})
    assert r.status_code == 422


def test_predict_rejects_negative_tenure():
    r = client.post("/predict", json={**VALID, "tenure": -3})
    assert r.status_code == 422


def test_predict_rejects_inconsistent_internet_addons():
    payload = {**VALID, "InternetService": "No"}  # add-ons still "No"
    r = client.post("/predict", json=payload)
    assert r.status_code == 422


def test_bucket_tenure():
    assert bucket_tenure(0) == "0-1yr"
    assert bucket_tenure(12) == "0-1yr"
    assert bucket_tenure(13) == "1-2yr"
    assert bucket_tenure(48) == "2-4yr"
    assert bucket_tenure(49) == "4yr+"
