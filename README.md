<div align="center">

# 📡 TelcoPulse — Customer Churn Intelligence

**Predict subscriber churn before it happens — from Kaggle training to a live Telecom Retention Dashboard.**

<p>
  <a href="https://telcopulse-churn.onrender.com">
    <img src="https://img.shields.io/badge/Live_Demo-Online-10B981?style=for-the-badge&logo=render&logoColor=white" />
  </a>
  <a href="https://github.com/arpitvaishy/telecom-churn-intelligence/blob/main/telecom-churn(1).ipynb">
    <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  </a>
  <a href="#-model-benchmark">
    <img src="https://img.shields.io/badge/LightGBM-0.85_ROC--AUC-02569B?style=for-the-badge" />
  </a>
  <a href="#-api-usage">
    <img src="https://img.shields.io/badge/FastAPI-0.115-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
  </a>
  <a href="#-why-telcopulse">
    <img src="https://img.shields.io/badge/SHAP-Explainable_AI-7C3AED?style=for-the-badge" />
  </a>
  <a href="#-quickstart">
    <img src="https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white" />
  </a>
  <a href="./LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge" />
  </a>
</p>

<p>
  <a href="https://telcopulse-churn.onrender.com">🚀 Live Demo</a> ·
  <a href="https://github.com/arpitvaishy/telecom-churn-intelligence/blob/main/telecom-churn(1).ipynb">📓 Training Notebook</a> ·
  <a href="#-api-usage">⚡ API Docs</a> ·
  <a href="#-system-architecture">🧠 Architecture</a>
</p>

</div>

---

## ✨ Why TelcoPulse?

> **The Problem:** Telecom providers lose up to **26.5%** of subscribers in high-churn cohorts, and acquiring a new customer costs 5x more than retaining an existing one.  
> **The Solution:** TelcoPulse scores subscriber risk in real time using a leakage-free **LightGBM pipeline**, explains *why* using **SHAP**, and surfaces actionable retention offers in a modern **Tailwind CSS** dashboard.

- 🎯 **Leakage-Free Pipeline:** `ColumnTransformer` (`OneHotEncoder` + `StandardScaler`) bundled with `LGBMClassifier` (`class_weight="balanced"`).
- 🧩 **Telecom Feature Engineering:** Computes `avg_monthly_spend`, `tenure_bucket`, and `num_services` identically at training and inference.
- 🔍 **Explainable AI (SHAP):** Global + per-customer force explanations highlighting top drivers (month-to-month contracts, early tenure, fiber-optic pricing).
- ⚡ **Production Ready:** Containerized **FastAPI** backend serving a dark-mode **Telecom Retention UI** and `POST /predict` JSON API.

---

## 🧠 System Architecture

```mermaid
flowchart LR
    A["📂 IBM Telco Dataset\n(7,043 Subscribers)"] --> B["🧹 Cleaning & Feature Eng.\navg_monthly_spend · tenure_bucket"]
    B --> C["⚙️ Scikit-Learn Pipeline\nOneHotEncoder + StandardScaler"]
    C --> D["🌲 LightGBM Classifier\n5-Fold Stratified CV"]
    D --> E["🔍 SHAP Explainer\nGlobal & Local Drivers"]
    D --> F["💾 lgbm_churn.pkl\nExported Artifact"]
    F --> G["⚡ FastAPI Backend\nPOST /predict"]
    G --> H["📊 Telecom Dashboard UI\nRisk Meter & Retention Offer"]
```

---

## 🚦 Risk Tier Decision Engine

```mermaid
flowchart TD
    P["🔮 Predicted Churn Probability"] --> C1{"Risk Score?"}
    C1 -->|"🔴 >= 60% (HIGH)"| R1["Offer 20% 12-mo loyalty discount\n+ free Tech Support upgrade"]
    C1 -->|"🟡 30% - 59% (MEDIUM)"| R2["Enroll in Auto-Pay credit ($5/mo)\n+ proactive check-in"]
    C1 -->|"🟢 < 30% (LOW)"| R3["Healthy account — eligible for\nadd-on bundle upsell"]
```

---

## 📊 Model Benchmark

| Model | Class Balancing | ROC-AUC (Test) | Role |
| :--- | :--- | :---: | :--- |
| 📈 **Logistic Regression** | `class_weight="balanced"` | ~0.83 – 0.84 | Baseline Floor |
| 🏆 **LightGBM (Main)** | `class_weight="balanced"` | **~0.85** | **Production Model** |

<details>
<summary>📌 <b>Key Business Insights Discovered in EDA & SHAP</b></summary>

- **Contract Lock-In:** `Month-to-month` subscribers churn at ~43%, whereas `Two year` contracts drop near ~3%.
- **Early Tenure Danger Zone:** Customers in their first `0–1yr` have the sharpest churn risk.
- **Service Stickiness:** Higher `num_services` (Online Security, Tech Support, Backups) strongly reduces churn probability.

</details>

---

## 🗂️ Project Structure

```text
telecom-churn-intelligence/
├── app.py                   # ⚡ FastAPI server & inference endpoint
├── Dockerfile               # 🐳 Container build for Render / HF Spaces
├── requirements.txt         # 📦 Python dependencies
├── lgbm_churn.pkl           # 🧠 Trained scikit-learn + LightGBM pipeline
├── telecom-churn(1).ipynb   # 📓 EDA, 5-Fold CV, SHAP & training notebook
└── static/
    └── index.html           # 🎨 Telecom Retention Dashboard UI (Tailwind CSS)
```

---

## 🚀 Quickstart

### 1️⃣ Run Locally
```bash
git clone [https://github.com/arpitvaishy/telecom-churn-intelligence.git](https://github.com/arpitvaishy/telecom-churn-intelligence.git)
cd telecom-churn-intelligence

pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 7860
```
Open **`http://localhost:7860`** in your browser.

### 2️⃣ Run with Docker
```bash
docker build -t telcopulse-churn .
docker run -p 7860:7860 telcopulse-churn
```

---

## ⚡ API Usage

**Endpoint:** `POST /predict`

```bash
curl -X POST [https://telcopulse-churn.onrender.com/predict](https://telcopulse-churn.onrender.com/predict) \
  -H "Content-Type: application/json" \
  -d '{
    "Contract": "Month-to-month",
    "InternetService": "Fiber optic",
    "tenure": 6,
    "MonthlyCharges": 85.0,
    "TotalCharges": 510.0,
    "PaymentMethod": "Electronic check",
    "TechSupport": "No",
    "OnlineSecurity": "No"
  }'
```

**Response:**
```json
{
  "churn_probability": 76.4,
  "risk_tier": "HIGH",
  "recommended_action": "Offer 20% 12-month loyalty discount + free Tech Support upgrade."
}
```

---

## 🛠️ Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **ML & Data** | `LightGBM` · `scikit-learn` · `pandas` · `numpy` |
| **Explainability** | `SHAP` (`TreeExplainer`) · `Matplotlib` |
| **Backend** | `FastAPI` · `Uvicorn` · `Pydantic` · `joblib` |
| **Frontend** | `HTML5` · `Tailwind CSS` · `Vanilla JS` |
| **DevOps** | `Docker` · `Render` |
