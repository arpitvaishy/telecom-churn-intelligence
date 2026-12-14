"""TelcoPulse churn-risk API.

Serves a trained scikit-learn/LightGBM pipeline (``lgbm_churn.pkl``) behind a
small FastAPI app plus the static retention dashboard.

Note on the score: the model was trained with ``class_weight="balanced"``,
which shifts predicted probabilities upward. The returned
``churn_probability`` is therefore best read as a risk score for ranking and
tiering customers, not as a calibrated probability. See README.md.
"""

import logging
import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE_DIR / "lgbm_churn.pkl"))
STATIC_DIR = BASE_DIR / "static"
SITE_URL = os.environ.get("SITE_URL", "https://telcopulse-churn.onrender.com")

YesNo = Literal["Yes", "No"]
YesNoNoService = Literal["Yes", "No", "No internet service"]
YesNoNoPhone = Literal["Yes", "No", "No phone service"]


def _load_model():
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model file not found at {MODEL_PATH}. "
            "Run `python train.py` to regenerate it."
        )
    try:
        return joblib.load(MODEL_PATH)
    except Exception as exc:  # corrupt file / version mismatch
        raise RuntimeError(
            f"Could not load model from {MODEL_PATH}: {exc}. "
            "Check that scikit-learn/lightgbm versions match requirements.txt, "
            "or regenerate with `python train.py`."
        ) from exc


model = _load_model()

app = FastAPI(title="TelcoPulse Churn Intelligence", version="1.1.0")


class CustomerInput(BaseModel):
    """One subscriber profile. All fields are required: silently defaulting
    missing fields would score an invented customer instead of the real one.
    """

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=600, description="Months with the provider")
    PhoneService: YesNo
    MultipleLines: YesNoNoPhone
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YesNoNoService
    OnlineBackup: YesNoNoService
    DeviceProtection: YesNoNoService
    TechSupport: YesNoNoService
    StreamingTV: YesNoNoService
    StreamingMovies: YesNoNoService
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0, le=10_000)
    TotalCharges: float = Field(ge=0, le=1_000_000)

    @model_validator(mode="after")
    def _check_consistency(self):
        internet_addons = [
            self.OnlineSecurity,
            self.OnlineBackup,
            self.DeviceProtection,
            self.TechSupport,
            self.StreamingTV,
            self.StreamingMovies,
        ]
        if self.InternetService == "No" and any(
            v != "No internet service" for v in internet_addons
        ):
            raise ValueError(
                "Internet add-ons must be 'No internet service' when "
                "InternetService is 'No'."
            )
        if self.InternetService != "No" and any(
            v == "No internet service" for v in internet_addons
        ):
            raise ValueError(
                "Internet add-ons cannot be 'No internet service' when the "
                "customer has internet service."
            )
        if self.PhoneService == "No" and self.MultipleLines != "No phone service":
            raise ValueError(
                "MultipleLines must be 'No phone service' when PhoneService is 'No'."
            )
        if self.PhoneService == "Yes" and self.MultipleLines == "No phone service":
            raise ValueError(
                "MultipleLines cannot be 'No phone service' when the customer "
                "has phone service."
            )
        return self


class PredictionResponse(BaseModel):
    churn_probability: float = Field(
        description="Risk score 0-100. Not a calibrated probability; see README."
    )
    risk_tier: Literal["LOW", "MEDIUM", "HIGH"]
    recommended_action: str


def bucket_tenure(t: int) -> str:
    if t <= 12:
        return "0-1yr"
    if t <= 24:
        return "1-2yr"
    if t <= 48:
        return "2-4yr"
    return "4yr+"


SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def build_features(customer: CustomerInput) -> pd.DataFrame:
    """Feature engineering. Must stay identical to train.py / the notebook."""
    data = customer.model_dump()
    data["avg_monthly_spend"] = data["TotalCharges"] / max(data["tenure"], 1)
    data["tenure_bucket"] = bucket_tenure(data["tenure"])
    data["num_services"] = sum(1 for c in SERVICE_COLS if data[c] == "Yes")
    return pd.DataFrame([data])


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerInput):
    df = build_features(customer)
    try:
        proba = float(model.predict_proba(df)[0, 1])
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed.")

    if proba >= 0.60:
        tier, action = (
            "HIGH",
            "Offer 20% 12-month loyalty discount + free Tech Support upgrade.",
        )
    elif proba >= 0.30:
        tier, action = (
            "MEDIUM",
            "Enroll in Auto-Pay credit ($5/mo) and schedule proactive check-in.",
        )
    else:
        tier, action = "LOW", "Healthy account. Eligible for add-on bundle upsell."

    return PredictionResponse(
        churn_probability=round(proba * 100, 1),
        risk_tier=tier,
        recommended_action=action,
    )


@app.get("/robots.txt", response_class=PlainTextResponse)
def robots():
    return f"User-agent: *\nAllow: /\nSitemap: {SITE_URL}/sitemap.xml\n"


@app.get("/sitemap.xml")
def sitemap():
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url>
    <loc>{SITE_URL}/</loc>
    <changefreq>weekly</changefreq>
    <priority>1.0</priority>
  </url>
</urlset>"""
    return Response(content=xml, media_type="application/xml")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")
