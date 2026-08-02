"""
shap_utils.py

Wraps SHAP around the saved churn_pipeline.joblib and translates raw
SHAP values into short, plain-English reasons a Customer Success lead
can act on without knowing what SHAP is.

Design note: SHAP runs on the *transformed* feature space (after
one-hot encoding), but the explanations shown to a user must be in
terms of the *original* business columns (e.g. "industry", not
"cat__industry_Healthcare"). explain_customer() does that mapping.
"""

import os
import sys

# Must be set before `shap` (and, transitively, lightgbm) are imported
# anywhere in the process. This module is the first thing in the app
# that imports shap, so this is the earliest safe place for it.
# Defensive fix for native-library segfaults under Streamlit: SHAP's
# compiled tree-traversal C extension and LightGBM's own OpenMP-based
# predict path can each try to spin up their own thread pool; forcing
# single-threaded execution avoids any conflict between them, and
# KMP_DUPLICATE_LIB_OK guards against a duplicate-OpenMP-runtime
# (libgomp vs libiomp) conflict, a documented cause of hard crashes
# in exactly this shap+lightgbm combination.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap


@dataclass
class Reason:
    feature: str          # original business column name
    direction: str         # "increases" or "decreases"
    shap_value: float
    plain_text: str        # human-readable explanation


# Templates for turning a feature + its value into a sentence a
# non-technical CS lead understands. Kept as simple string templates
# (not an LLM call) per the brief: "generated from the available
# features and SHAP explanations, not fabricated or based on an
# external LLM."
_TEMPLATES = {
    "feature_adoption_pct": lambda v: f"Feature adoption is only {v:.0f}%. Customers using fewer features tend to churn more often.",
    "logins_last_30d": lambda v: f"Only {v:.0f} logins in the last 30 days. Low activity is one of the strongest early churn signals.",
    "days_since_last_login": lambda v: f"No login in {v:.0f} days. Inactive accounts are significantly more likely to leave.",
    "never_logged_in": lambda v: "This account has never logged in since signup.",
    "auto_renew": lambda v: "Auto-renew is disabled. Accounts without auto-renew churn at a higher rate.",
    "payment_failures_90d": lambda v: f"{v:.0f} failed payments in the last 90 days. Billing friction strongly correlates with churn.",
    "support_tickets_90d": lambda v: f"{v:.0f} support tickets in the last 90 days, suggesting unresolved friction.",
    "nps_score": lambda v: f"NPS score of {v:.0f} indicates low satisfaction." if not pd.isna(v) else "No NPS survey response on file.",
    "nps_missing": lambda v: "This customer never responded to an NPS survey.",
    "mrr_per_seat": lambda v: f"Revenue per seat is ${v:,.0f}, which is unusually low for this plan.",
    "mrr": lambda v: f"This account contributes ${v:,.0f} in monthly recurring revenue.",
    "account_age_days": lambda v: f"This is a relatively new account ({v:.0f} days old) — new accounts churn more before they're fully onboarded.",
    "contract_type": lambda v: f"This account is on a {v} contract, which historically churns more than annual contracts.",
    "plan": lambda v: f"This account is on the {v} plan.",
    "is_free_plan": lambda v: "This is a Free-tier account with no revenue commitment.",
    "seats": lambda v: f"Only {v:.0f} licensed seats.",
    "industry": lambda v: f"Accounts in the {v} industry show a different churn pattern than average.",
}

# Fallback if a feature fires without a specific template.
_DEFAULT_TEMPLATE = lambda feature, v: f"{feature.replace('_', ' ').title()} is contributing to this account's risk."


def _map_transformed_name_to_original(transformed_name: str) -> str:
    """
    ColumnTransformer produces names like 'cat__industry_Healthcare' or
    'num__feature_adoption_pct' or 'bool__auto_renew'. Strip the
    transformer prefix and, for one-hot columns, the encoded category
    suffix, to get back to the original business column name.
    """
    name = transformed_name.split("__", 1)[-1]
    if transformed_name.startswith("cat__"):
        # one-hot name is '<original_col>_<category>' — original_col is
        # one of the known categorical columns, so match by prefix
        from utils.feature_engineering import CATEGORICAL_FEATURES
        for col in CATEGORICAL_FEATURES:
            if name.startswith(col + "_"):
                return col
    return name


_explainer_cache: dict[int, "shap.TreeExplainer"] = {}


def get_explainer(pipeline):
    """Build (once) and cache a SHAP TreeExplainer per pipeline object,
    keyed by id(pipeline). Streamlit reruns this module's callers on
    every widget interaction — constructing a new native TreeExplainer
    each time was corrupting LightGBM's OpenMP thread pool and causing
    a segfault. Since load_pipeline() is st.cache_resource'd, the same
    pipeline object persists across reruns, so id(pipeline) is a safe,
    stable cache key for the life of the session."""
    key = id(pipeline)
    if key not in _explainer_cache:
        model = pipeline.named_steps["model"]
        _explainer_cache[key] = shap.TreeExplainer(model)
    return _explainer_cache[key]


def _checkpoint(msg: str) -> None:
    """DIAGNOSTIC — unbuffered checkpoint print, thread-identified so
    concurrent Streamlit sessions/reruns don't get interleaved output
    confused with each other. Remove once root cause is confirmed."""
    import threading
    print(f"[SHAP-DEBUG] thread={threading.get_ident()} {msg}", file=sys.stderr, flush=True)


def compute_shap_values(pipeline, X_row: pd.DataFrame):
    """
    Run SHAP on a single-row (or multi-row) DataFrame of raw features
    (same shape the pipeline's .predict expects). Returns:
        shap_values   -> array, one value per transformed feature
        feature_names -> transformed feature names, same order
        base_value    -> SHAP expected value (baseline log-odds)
    """
    _checkpoint(f"START compute_shap_values, X_row shape={X_row.shape}")

    preprocessor = pipeline.named_steps["preprocess"]
    _checkpoint("got preprocessor, about to call .transform()")
    X_transformed = preprocessor.transform(X_row)
    _checkpoint(f"transform() done, X_transformed type={type(X_transformed)} shape={X_transformed.shape}")

    feature_names = preprocessor.get_feature_names_out()
    _checkpoint("got feature_names")

    explainer = get_explainer(pipeline)
    _checkpoint(f"got explainer (cached={id(pipeline) in _explainer_cache}), about to call .shap_values()")
    # check_additivity=False: skips SHAP's internal sanity check that
    # re-runs model.predict() and compares it against
    # sum(shap_values) + base_value. That extra predict call is a
    # second, separate entry point into LightGBM's native code per
    # shap_values() call — removing it eliminates one more code path
    # implicated in LightGBM+SHAP native crashes. It does not change
    # the SHAP values themselves, only skips the post-hoc check.
    shap_values = explainer.shap_values(X_transformed, check_additivity=False)
    _checkpoint(f"shap_values() RETURNED, type={type(shap_values)}")

    # LightGBM binary classifier via TreeExplainer returns a single
    # array of shape (n_rows, n_features) for the positive class.
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
        _checkpoint("unwrapped list -> positive-class array")

    return shap_values, feature_names, explainer.expected_value


def explain_customer(pipeline, X_row: pd.DataFrame, top_n: int = 4) -> list[Reason]:
    """
    Return the top_n reasons (by absolute SHAP value) this specific
    account is at risk, in plain English, ordered by contribution size.
    Only reasons that *increase* churn risk are surfaced — this powers
    the "why is this customer at risk" panel.
    """
    shap_values, feature_names, _ = compute_shap_values(pipeline, X_row)
    row_shap = shap_values[0]

    order = np.argsort(np.abs(row_shap))[::-1]

    reasons = []
    for idx in order:
        if len(reasons) >= top_n:
            break
        raw_shap = row_shap[idx]
        if raw_shap <= 0:
            continue  # only surface risk-increasing factors here
        original_col = _map_transformed_name_to_original(feature_names[idx])
        raw_value = X_row.iloc[0].get(original_col, None)

        template = _TEMPLATES.get(original_col, lambda v, c=original_col: _DEFAULT_TEMPLATE(c, v))
        text = template(raw_value)

        reasons.append(Reason(
            feature=original_col,
            direction="increases",
            shap_value=float(raw_shap),
            plain_text=text,
        ))

    return reasons


if __name__ == "__main__":
    import joblib
    from utils.data_cleaning import load_and_clean
    from utils.feature_engineering import add_engineered_features, ALL_FEATURES

    pipeline = joblib.load("models/churn_pipeline.joblib")
    df = add_engineered_features(load_and_clean("data/churn_raw.csv"))

    # Grab a high-risk active account to sanity-check the explanations
    active = df[df["churned"] == 0]
    proba = pipeline.predict_proba(active[ALL_FEATURES])[:, 1]
    riskiest_idx = proba.argmax()
    row = active.iloc[[riskiest_idx]]

    print(f"Company: {row['company_name'].values[0]}, "
          f"churn probability: {proba[riskiest_idx]:.2%}")
    for r in explain_customer(pipeline, row[ALL_FEATURES]):
        print(f"  [{r.shap_value:+.3f}] {r.plain_text}")