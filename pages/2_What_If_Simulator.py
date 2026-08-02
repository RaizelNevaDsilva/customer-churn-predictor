"""
pages/2_What_If_Simulator.py

Lets a Customer Success user hypothetically adjust an account's key
variables (feature adoption, logins, auto-renew, payment failures,
support tickets) and see the churn probability recompute instantly.
This is decision support only — nothing here writes back to the
dataset or retrains the model; it re-runs a copy of the selected row
through the already-trained pipeline.
"""

import streamlit as st

from components.risk_gauge import render_risk_gauge
from utils.data_loader import load_scored_accounts, active_accounts, load_pipeline
from utils.feature_engineering import ALL_FEATURES

st.set_page_config(page_title="What-If Simulator", page_icon="🧪", layout="wide")

with open("assets/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.title("What-If Simulator")
st.caption("Adjust an account's variables to see which interventions move the needle on churn risk. "
           "Changes here are hypothetical only — nothing is saved.")

df = load_scored_accounts()
active = active_accounts(df)
pipeline = load_pipeline()

default_company = st.session_state.get("simulator_company", active["company_name"].iloc[0])
company_options = active["company_name"].tolist()
default_idx = company_options.index(default_company) if default_company in company_options else 0

selected_company = st.selectbox("Select account", company_options, index=default_idx)
row = active[active["company_name"] == selected_company].iloc[[0]].copy()
current_proba = float(row["churn_probability"].values[0])

st.markdown("---")

control_col, result_col = st.columns([1, 1.2])

with control_col:
    st.subheader("Adjust variables")

    feature_adoption = st.slider(
        "Feature adoption (%)", 0, 100, int(row["feature_adoption_pct"].values[0]))
    logins = st.slider(
        "Logins in last 30 days", 0, 60, int(row["logins_last_30d"].values[0]))
    auto_renew = st.toggle(
        "Auto-renew enabled", value=bool(row["auto_renew"].values[0]))
    payment_failures = st.slider(
        "Payment failures (90d)", 0, 10, int(row["payment_failures_90d"].values[0]))
    support_tickets = st.slider(
        "Support tickets (90d)", 0, 15, int(row["support_tickets_90d"].values[0]))

    simulated = row.copy()
    simulated["feature_adoption_pct"] = feature_adoption
    simulated["logins_last_30d"] = logins
    simulated["auto_renew"] = auto_renew
    simulated["payment_failures_90d"] = payment_failures
    simulated["support_tickets_90d"] = support_tickets
    # Keep days_since_last_login roughly consistent with the login
    # change: more logins implies more recent activity.
    simulated["days_since_last_login"] = 0 if logins > 0 else row["days_since_last_login"].values[0]
    simulated["never_logged_in"] = logins == 0 and bool(row["never_logged_in"].values[0])

    projected_proba = float(pipeline.predict_proba(simulated[ALL_FEATURES])[:, 1][0])

with result_col:
    st.subheader("Risk impact")

    gauge_left, gauge_right = st.columns(2)
    with gauge_left:
        st.markdown("**Current Risk**")
        st.plotly_chart(render_risk_gauge(current_proba, "Healthy"), use_container_width=True,
                         key="current_gauge")
    with gauge_right:
        st.markdown("**Projected Risk**")
        st.plotly_chart(render_risk_gauge(projected_proba, "Healthy"), use_container_width=True,
                         key="projected_gauge")

    delta = projected_proba - current_proba
    if delta < -0.01:
        st.success(f"⬇ Projected risk drops by {abs(delta):.1%} with these changes.")
    elif delta > 0.01:
        st.error(f"⬆ Projected risk increases by {delta:.1%} with these changes.")
    else:
        st.info("These changes have little effect on projected risk.")
