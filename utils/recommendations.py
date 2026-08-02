"""
recommendations.py

Turns the SHAP-derived risk reasons (utils.shap_utils.explain_customer)
into concrete Customer Success actions. Each rule is keyed to the same
`feature` name SHAP surfaced, so every recommendation traces directly
back to an explained risk factor — never a generic suggestion floating
free of the "why".
"""

from utils.shap_utils import Reason

_ACTION_MAP = {
    "feature_adoption_pct": "Schedule a product training session to raise feature adoption.",
    "logins_last_30d": "Contact this account this week — engagement has dropped sharply.",
    "days_since_last_login": "Contact this account this week — engagement has dropped sharply.",
    "never_logged_in": "Reach out to complete onboarding — this account has never logged in.",
    "auto_renew": "Enable auto-renew on this account to reduce lapse risk.",
    "payment_failures_90d": "Investigate recent billing issues before they cause a lapse.",
    "support_tickets_90d": "Review open support tickets — unresolved issues may be driving risk.",
    "nps_score": "Follow up on the low NPS score to understand dissatisfaction.",
    "nps_missing": "Send a fresh NPS survey — no feedback is on file for this account.",
    "mrr_per_seat": "Review pricing/seat allocation — revenue efficiency is unusually low.",
    "mrr": "Prioritize outreach given this account's revenue contribution.",
    "account_age_days": "Provide extra onboarding support — this is a newer account.",
    "contract_type": "Offer an annual contract to improve retention economics.",
    "is_free_plan": "Explore an upgrade conversation with this Free-tier account.",
}

_DEFAULT_ACTION = "Flag this account for a Customer Success review."


def recommend_actions(reasons: list[Reason], max_actions: int = 4) -> list[str]:
    """
    Given the top SHAP reasons for an account, return an ordered,
    de-duplicated list of recommended actions (same priority order as
    the reasons themselves).
    """
    actions = []
    for reason in reasons:
        action = _ACTION_MAP.get(reason.feature, _DEFAULT_ACTION)
        if action not in actions:
            actions.append(action)
        if len(actions) >= max_actions:
            break
    return actions


if __name__ == "__main__":
    import joblib
    from utils.data_cleaning import load_and_clean
    from utils.feature_engineering import add_engineered_features, ALL_FEATURES
    from utils.shap_utils import explain_customer

    pipeline = joblib.load("models/churn_pipeline.joblib")
    df = add_engineered_features(load_and_clean("data/churn_raw.csv"))
    active = df[df["churned"] == 0]
    proba = pipeline.predict_proba(active[ALL_FEATURES])[:, 1]
    row = active.iloc[[proba.argmax()]]

    reasons = explain_customer(pipeline, row[ALL_FEATURES])
    for action in recommend_actions(reasons):
        print("-", action)
