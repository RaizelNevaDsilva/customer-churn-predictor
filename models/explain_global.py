"""
explain_global.py

Computes mean |SHAP value| per original business feature across the
full dataset, for the "Top Churn Drivers" chart on the Executive
Overview page. This is a one-time offline computation (not re-run per
Streamlit session) since it doesn't depend on any single customer.

Run from the project root:
    python -m models.explain_global
"""

import json

import joblib
import numpy as np

from utils.data_cleaning import load_and_clean
from utils.feature_engineering import add_engineered_features, ALL_FEATURES
from utils.shap_utils import compute_shap_values, _map_transformed_name_to_original


def main():
    pipeline = joblib.load("models/churn_pipeline.joblib")
    df = add_engineered_features(load_and_clean("data/churn_raw.csv"))

    shap_values, feature_names, _ = compute_shap_values(pipeline, df[ALL_FEATURES])
    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    # Aggregate one-hot-encoded columns back to their original business
    # column (e.g. all 'industry_*' dummies collapse into 'industry').
    importance_by_original = {}
    for name, value in zip(feature_names, mean_abs_shap):
        original = _map_transformed_name_to_original(name)
        importance_by_original[original] = importance_by_original.get(original, 0) + value

    top_10 = dict(sorted(importance_by_original.items(), key=lambda kv: kv[1], reverse=True)[:10])
    top_10 = {k: round(float(v), 4) for k, v in top_10.items()}

    with open("models/feature_importance.json", "w") as f:
        json.dump(top_10, f, indent=2)

    print("Top churn drivers (mean |SHAP|):")
    for k, v in top_10.items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
