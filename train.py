"""Train the TelcoPulse churn model and write metrics.json.

This is the script version of telecom-churn.ipynb: same data cleaning,
feature engineering, pipeline, and hyperparameters, so the deployed
artifact (lgbm_churn.pkl) can be regenerated without the notebook.

Usage:
    python train.py                 # download dataset, train, save model
    python train.py --data churn.csv
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
)
SERVICE_COLS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
# Deployed decision threshold in app.py. Metrics are reported here, not at
# the default 0.5, so the numbers describe the classifier that actually ships.
DEPLOY_THRESHOLD = 0.60


def bucket_tenure(t: int) -> str:
    if t <= 12:
        return "0-1yr"
    if t <= 24:
        return "1-2yr"
    if t <= 48:
        return "2-4yr"
    return "4yr+"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Must stay identical to app.build_features."""
    df = df.copy()
    df["avg_monthly_spend"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
    df["tenure_bucket"] = df["tenure"].apply(bucket_tenure)
    df["num_services"] = sum((df[c] == "Yes").astype(int) for c in SERVICE_COLS)
    return df


def load_data(source: str) -> pd.DataFrame:
    df = pd.read_csv(source)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    df = df.drop(columns=["customerID"])
    return add_features(df)


def make_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    cat_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", StandardScaler(), num_cols),
    ])


def make_model(preprocessor) -> Pipeline:
    return Pipeline([
        ("pre", preprocessor),
        ("clf", LGBMClassifier(
            n_estimators=600,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.9,
            colsample_bytree=0.9,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )),
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DATA_URL, help="CSV path or URL")
    parser.add_argument("--out", default="lgbm_churn.pkl")
    parser.add_argument("--metrics", default="metrics.json")
    args = parser.parse_args()

    np.random.seed(RANDOM_STATE)
    df = load_data(args.data)
    y = df["Churn"].values
    X = df.drop(columns=["Churn"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # Baseline: a fancy model has to beat this to justify itself.
    baseline = Pipeline([
        ("pre", make_preprocessor(X_train)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    baseline.fit(X_train, y_train)
    base_proba = baseline.predict_proba(X_test)[:, 1]

    model = make_model(make_preprocessor(X_train))
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]

    # Cross-validation on the training split only; the test set stays sealed.
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = []
    for tr, va in skf.split(X_train, y_train):
        fold_model = make_model(make_preprocessor(X_train))
        fold_model.fit(X_train.iloc[tr], y_train[tr])
        cv_scores.append(
            roc_auc_score(y_train[va], fold_model.predict_proba(X_train.iloc[va])[:, 1])
        )

    pred_deploy = (proba >= DEPLOY_THRESHOLD).astype(int)
    metrics = {
        "dataset_rows": int(len(df)),
        "churn_rate": round(float(y.mean()), 4),
        "holdout": {
            "logistic_regression_roc_auc": round(float(roc_auc_score(y_test, base_proba)), 4),
            "logistic_regression_pr_auc": round(float(average_precision_score(y_test, base_proba)), 4),
            "lightgbm_roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
            "lightgbm_pr_auc": round(float(average_precision_score(y_test, proba)), 4),
            "lightgbm_f1_at_0.50": round(float(f1_score(y_test, (proba >= 0.5).astype(int))), 4),
            f"lightgbm_f1_at_{DEPLOY_THRESHOLD:.2f}": round(float(f1_score(y_test, pred_deploy)), 4),
            f"confusion_matrix_at_{DEPLOY_THRESHOLD:.2f}": confusion_matrix(y_test, pred_deploy).tolist(),
        },
        "lightgbm_cv_roc_auc_mean": round(float(np.mean(cv_scores)), 4),
        "lightgbm_cv_roc_auc_std": round(float(np.std(cv_scores)), 4),
        "note": (
            "class_weight='balanced' shifts probabilities upward; treat the "
            "served score as a ranking/risk score, not a calibrated probability."
        ),
    }
    print(json.dumps(metrics, indent=2))
    print(classification_report(y_test, pred_deploy, target_names=["No churn", "Churn"]))

    # Refit on all data for deployment now that evaluation is done.
    final_model = make_model(make_preprocessor(X))
    final_model.fit(X, y)
    joblib.dump(final_model, args.out)
    Path(args.metrics).write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Saved {args.out} and {args.metrics}")


if __name__ == "__main__":
    main()
