from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="TelcoPulse Churn Intelligence")
model = joblib.load("lgbm_churn.pkl")


class CustomerInput(BaseModel):
    gender: str = "Female"
    SeniorCitizen: int = 0
    Partner: str = "No"
    Dependents: str = "No"
    tenure: int = 6
    PhoneService: str = "Yes"
    MultipleLines: str = "No"
    InternetService: str = "Fiber optic"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "No"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "No"
    StreamingMovies: str = "No"
    Contract: str = "Month-to-month"
    PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"
    MonthlyCharges: float = 85.0
    TotalCharges: float = 510.0


def bucket_tenure(t: int) -> str:
    if t <= 12:
        return "0-1yr"
    if t <= 24:
        return "1-2yr"
    if t <= 48:
        return "2-4yr"
    return "4yr+"


@app.post("/predict")
def predict(customer: CustomerInput):
    data = customer.model_dump()
    service_cols = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    data["avg_monthly_spend"] = data["TotalCharges"] / max(data["tenure"], 1)
    data["tenure_bucket"] = bucket_tenure(data["tenure"])
    data["num_services"] = sum(1 for c in service_cols if data[c] == "Yes")

    df = pd.DataFrame([data])
    proba = float(model.predict_proba(df)[0, 1])

    if proba >= 0.60:
        tier, action = "HIGH", "Offer 20% 12-month loyalty discount + free Tech Support upgrade."
    elif proba >= 0.30:
        tier, action = "MEDIUM", "Enroll in Auto-Pay credit ($5/mo) and schedule proactive check-in."
    else:
        tier, action = "LOW", "Healthy account. Eligible for add-on bundle upsell."

    return {
        "churn_probability": round(proba * 100, 1),
        "risk_tier": tier,
        "recommended_action": action,
    }


app.mount("/static", StaticFiles(directory="static"), name="static")

from fastapi.responses import PlainTextResponse, Response

@app.get("/robots.txt", response_class=PlainTextResponse)
def robots():
    return "User-agent: *\nAllow: /\nSitemap: https://telcopulse-churn.onrender.com/sitemap.xml\n"

@app.get("/sitemap.xml")
def sitemap():
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url>
    <loc>https://telcopulse-churn.onrender.com/</loc>
    <changefreq>weekly</changefreq>
    <priority>1.0</priority>
  </url>
</urlset>"""
    return Response(content=xml, media_type="application/xml")

@app.get("/")
def home():
    return FileResponse("static/index.html")
