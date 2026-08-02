"""
data_loader.py

Cached loading of the trained pipeline and the scored dataset, shared
across app.py and every page in pages/. Using Streamlit's cache
decorators here means the model and predictions are computed once per
session, not re-run on every page navigation.
"""

import joblib
import pandas as pd
import streamlit as st

from utils.data_cleaning import load_and_clean
from utils.feature_engineering import add_engineered_features, ALL_FEATURES
from utils.health_score import compute_health_score

DATA_PATH = "data/churn_raw.csv"
MODEL_PATH = "models/churn_pipeline.joblib"


@st.cache_resource
def load_pipeline():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_scored_accounts() -> pd.DataFrame:
    """
    Load, clean, and engineer the dataset, then attach the model's
    churn probability and the rule-based health score to every row.
    Only active accounts (churned == 0) are meaningful to score going
    forward, but we keep churned accounts in the frame too (flagged)
    since the Executive Overview needs both for historical KPIs.
    """
    pipeline = load_pipeline()
    df = add_engineered_features(load_and_clean(DATA_PATH))

    df["churn_probability"] = pipeline.predict_proba(df[ALL_FEATURES])[:, 1]

    health_results = df.apply(compute_health_score, axis=1)
    df["health_score"] = health_results.apply(lambda r: r.score)
    df["health_label"] = health_results.apply(lambda r: r.label)

    def risk_bucket(p):
        if p >= 0.66:
            return "High Risk"
        if p >= 0.33:
            return "Medium Risk"
        return "Healthy"
    df["risk_category"] = df["churn_probability"].apply(risk_bucket)

    return df


def active_accounts(df: pd.DataFrame) -> pd.DataFrame:
    """Accounts that are still active — the only ones that make sense
    to surface for outreach."""
    return df[df["churned"] == 0].reset_index(drop=True)
