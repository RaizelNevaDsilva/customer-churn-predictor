"""
feature_engineering.py

Turns the cleaned churn DataFrame (from data_cleaning.load_and_clean)
into the final feature set used for training and inference.

Kept deliberately small: every feature here maps to something a
Customer Success lead would recognize and that shows up in the SHAP
explanations later. No speculative/black-box features.
"""

import pandas as pd

from utils.data_cleaning import OBSERVATION_DATE

# Columns the model is allowed to see. Defined once here so training
# and inference can never drift apart.
CATEGORICAL_FEATURES = ["industry", "plan", "contract_type"]

NUMERIC_FEATURES = [
    "seats",
    "mrr",
    "mrr_per_seat",
    "logins_last_30d",
    "feature_adoption_pct",
    "support_tickets_90d",
    "nps_score",
    "payment_failures_90d",
    "account_age_days",
    "days_since_last_login",
]

BOOLEAN_FEATURES = [
    "auto_renew",
    "never_logged_in",
    "nps_missing",
    "is_free_plan",
]

ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES + BOOLEAN_FEATURES

TARGET = "churned"


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived columns on top of the cleaned DataFrame.

    account_age_days        -> how long the account has existed as of
                                the snapshot date (tenure)
    days_since_last_login    -> recency of engagement; for accounts that
                                never logged in, filled with account_age_days
                                (i.e. "as stale as the account itself")
                                since there's no real login to measure from
    mrr_per_seat             -> revenue efficiency; distinguishes a
                                large-but-cheap account from a small-but-
                                valuable one
    is_free_plan             -> mrr = 0 always means Free plan, but making
                                it an explicit flag avoids the model
                                conflating "no revenue" with "low revenue"
    """
    df = df.copy()

    df["account_age_days"] = (OBSERVATION_DATE - df["signup_date"]).dt.days

    days_since_login = (OBSERVATION_DATE - df["last_login_date"]).dt.days
    df["days_since_last_login"] = days_since_login.fillna(df["account_age_days"])

    df["mrr_per_seat"] = df["mrr"] / df["seats"].replace(0, pd.NA)
    df["mrr_per_seat"] = df["mrr_per_seat"].fillna(0)

    df["is_free_plan"] = df["plan"].eq("Free")

    return df


def build_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return only the columns the model should see (features + target,
    if present), in a stable order. Called right before train/predict.
    """
    df = add_engineered_features(df)
    cols = ALL_FEATURES + ([TARGET] if TARGET in df.columns else [])
    return df[cols]


if __name__ == "__main__":
    from utils.data_cleaning import load_and_clean

    cleaned = load_and_clean("data/churn_raw.csv")
    model_df = build_model_frame(cleaned)
    print(model_df.dtypes)
    print()
    print(model_df.describe(include="all").T[["count", "mean", "min", "max"]]
          if False else model_df.head())
    print()
    print("Any nulls left?")
    print(model_df.isna().sum()[model_df.isna().sum() > 0])
