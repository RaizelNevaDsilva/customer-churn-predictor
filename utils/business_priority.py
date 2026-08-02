"""
business_priority.py

Computes the "Business Priority Score" used to rank the
"Accounts to Contact This Week" leaderboard.

Formula (deliberately simple and stated explicitly, per the brief's
requirement that the formula be documented):

    priority_score = churn_probability * mrr

This is expected monthly revenue at risk. It's the same shortcut a CS
lead would do by hand on a spreadsheet: a 90%-risk Free account (mrr=0)
contributes nothing to the list, while a 40%-risk Enterprise account
worth $5,000/mo outranks a 70%-risk Starter account worth $200/mo.
Pure risk-only or revenue-only ranking would each get this wrong in
one direction, which is why the two are combined rather than one
being used alone.
"""

import pandas as pd


def compute_priority_scores(df: pd.DataFrame, churn_proba: pd.Series) -> pd.DataFrame:
    """
    df must contain 'mrr'. churn_proba is aligned by index to df.
    Returns df with two new columns: churn_probability, priority_score,
    sorted descending by priority_score.
    """
    out = df.copy()
    out["churn_probability"] = churn_proba
    out["priority_score"] = out["churn_probability"] * out["mrr"]
    return out.sort_values("priority_score", ascending=False)


def top_accounts_to_contact(df: pd.DataFrame, churn_proba: pd.Series, n: int = 25) -> pd.DataFrame:
    """Convenience wrapper: top-N accounts by priority score."""
    return compute_priority_scores(df, churn_proba).head(n)


if __name__ == "__main__":
    import joblib
    from utils.data_cleaning import load_and_clean
    from utils.feature_engineering import add_engineered_features, ALL_FEATURES

    pipeline = joblib.load("models/churn_pipeline.joblib")
    df = add_engineered_features(load_and_clean("data/churn_raw.csv"))
    active = df[df["churned"] == 0].reset_index(drop=True)
    proba = pd.Series(pipeline.predict_proba(active[ALL_FEATURES])[:, 1])

    top = top_accounts_to_contact(active, proba, n=10)
    print(top[["company_name", "mrr", "churn_probability", "priority_score"]]
          .to_string(index=False))
