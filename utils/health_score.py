"""
health_score.py

A simple, fully transparent 0-100 "Customer Health Score" — deliberately
NOT the ML model's output. It's a rule-based scorecard a CS lead could
compute by hand, meant to sit next to the churn probability as a quick
sanity-check, not replace it. Every point deduction has a one-line
reason, which the UI surfaces directly.

Score starts at 100 and loses points for specific, named behaviors.
Weights are intentionally simple round numbers rather than tuned
coefficients, to keep the score explainable end-to-end.
"""

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class HealthScoreResult:
    score: int
    deductions: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        if self.score >= 75:
            return "Healthy"
        if self.score >= 50:
            return "Needs Attention"
        return "At Risk"


def compute_health_score(row: pd.Series) -> HealthScoreResult:
    """Compute the 0-100 health score for a single customer row (expects
    the engineered feature columns from feature_engineering.py)."""
    score = 100
    deductions = []

    if row["feature_adoption_pct"] < 30:
        score -= 20
        deductions.append("Feature adoption below 30%")
    elif row["feature_adoption_pct"] < 50:
        score -= 10
        deductions.append("Feature adoption below 50%")

    if row["never_logged_in"] or row["days_since_last_login"] > 30:
        score -= 20
        deductions.append("No login in over 30 days")
    elif row["days_since_last_login"] > 14:
        score -= 10
        deductions.append("No login in over 14 days")

    if not row["auto_renew"]:
        score -= 15
        deductions.append("Auto-renew is disabled")

    if row["payment_failures_90d"] >= 2:
        score -= 20
        deductions.append(f"{int(row['payment_failures_90d'])} payment failures in 90 days")
    elif row["payment_failures_90d"] == 1:
        score -= 10
        deductions.append("1 payment failure in 90 days")

    if row["support_tickets_90d"] >= 5:
        score -= 10
        deductions.append(f"{int(row['support_tickets_90d'])} support tickets in 90 days")

    if not pd.isna(row["nps_score"]) and row["nps_score"] <= 6:
        score -= 5
        deductions.append(f"Low NPS score ({int(row['nps_score'])})")

    score = max(0, min(100, score))
    return HealthScoreResult(score=score, deductions=deductions)


if __name__ == "__main__":
    from utils.data_cleaning import load_and_clean
    from utils.feature_engineering import add_engineered_features

    df = add_engineered_features(load_and_clean("data/churn_raw.csv"))
    result = compute_health_score(df.iloc[0])
    print(df.iloc[0]["company_name"], "->", result.score, result.label)
    for d in result.deductions:
        print("  -", d)
