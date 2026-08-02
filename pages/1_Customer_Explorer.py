"""
pages/1_Customer_Explorer.py

Browse active accounts (search/filter, ranked leaderboard), then select
one to see its full profile: health score, churn probability gauge,
plain-English SHAP reasons, an AI-style narrative summary, and
recommended actions. This is the core "which customers should I
contact today" workflow the brief asks for.
"""

import textwrap

import joblib
import pandas as pd
import streamlit as st

from components.kpi_card import risk_badge_html
from components.risk_gauge import render_risk_gauge
from utils.business_priority import top_accounts_to_contact
from utils.data_loader import load_scored_accounts, active_accounts, load_pipeline
from utils.feature_engineering import ALL_FEATURES
from utils.recommendations import recommend_actions
from utils.shap_utils import explain_customer

st.set_page_config(page_title="Customer Explorer", page_icon="👤", layout="wide")

with open("assets/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.title("Customer Explorer")

df = load_scored_accounts()
active = active_accounts(df)
pipeline = load_pipeline()

left, right = st.columns([1, 1.6])

# --- Left: leaderboard / search -------------------------------------
with left:
    st.subheader("Accounts to Contact This Week")
    st.caption("Ranked by Business Priority Score = churn probability × MRR")

    leaderboard = top_accounts_to_contact(active, active["churn_probability"], n=25)
    display_cols = leaderboard[["company_name", "industry", "mrr", "churn_probability", "risk_category"]].copy()
    display_cols["mrr"] = display_cols["mrr"].map(lambda v: f"${v:,.0f}")
    display_cols["churn_probability"] = display_cols["churn_probability"].map(lambda v: f"{v:.0%}")
    display_cols.columns = ["Company", "Industry", "MRR", "Churn Risk", "Category"]
    st.dataframe(display_cols, use_container_width=True, height=360, hide_index=True)

    st.markdown("---")
    st.subheader("Search Accounts")
    search = st.text_input("Company name", placeholder="e.g. Cloud Systems")
    industry_filter = st.multiselect("Industry", sorted(active["industry"].unique()))

    filtered = active.copy()
    if search:
        filtered = filtered[filtered["company_name"].str.contains(search, case=False)]
    if industry_filter:
        filtered = filtered[filtered["industry"].isin(industry_filter)]

    account_options = filtered.sort_values("churn_probability", ascending=False)["company_name"].tolist()
    selected_company = st.selectbox(
        "Select a customer to view their profile",
        options=account_options if account_options else ["No matches"],
    )

# --- Right: customer profile -----------------------------------------
with right:
    if selected_company and selected_company != "No matches":
        row = active[active["company_name"] == selected_company].iloc[[0]]
        row_features = row[ALL_FEATURES]
        proba = float(row["churn_probability"].values[0])
        risk_category = row["risk_category"].values[0]
        health_score = int(row["health_score"].values[0])
        health_label = row["health_label"].values[0]

        header_html = textwrap.dedent(f"""
            <div class="cc-glass">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <h2 style="margin-bottom:0;">{row['company_name'].values[0]}</h2>
                        <p style="color:#8b93a3; margin-top:2px;">
                            {row['industry'].values[0]} · {row['plan'].values[0]} plan ·
                            {row['contract_type'].values[0]} contract
                        </p>
                    </div>
                    {risk_badge_html(risk_category)}
                </div>
            </div>
        """).strip()
        st.markdown(header_html, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        profile_cols = st.columns(4)
        profile_cols[0].metric("MRR", f"${row['mrr'].values[0]:,.0f}")
        profile_cols[1].metric("Seats", int(row["seats"].values[0]))
        profile_cols[2].metric("Account Age", f"{int(row['account_age_days'].values[0])} days")
        profile_cols[3].metric("Health Score", f"{health_score}/100", help=health_label)

        gauge_col, insight_col = st.columns([1, 1.4])

        with gauge_col:
            st.plotly_chart(render_risk_gauge(proba, risk_category), use_container_width=True)

        reasons = explain_customer(pipeline, row_features, top_n=4)
        actions = recommend_actions(reasons)

        with insight_col:
            st.markdown("##### AI Insight")
            top_reason_text = reasons[0].plain_text.lower() if reasons else "no dominant risk factor"
            narrative = (
                f"This account has a {proba:.0%} predicted probability of churn. "
                f"The strongest contributor is that {top_reason_text} "
                f"Because this customer contributes ${row['mrr'].values[0]:,.0f}/mo in revenue, "
                f"{'prioritizing outreach this week could reduce revenue risk.' if proba >= 0.5 else 'monitoring is recommended, though this account is not in immediate danger.'}"
            )
            st.markdown(f'<div class="cc-glass">{narrative}</div>', unsafe_allow_html=True)

        st.markdown("##### Why is this customer at risk?")
        if reasons:
            for r in reasons:
                st.markdown(
                    f'<div class="cc-reason"><div class="cc-reason-dot"></div>'
                    f'<div>{r.plain_text}</div></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.write("No significant risk factors identified — this account looks healthy.")

        st.markdown("##### Recommended Actions")
        for action in actions:
            st.markdown(f'<div class="cc-action">✅ {action}</div>', unsafe_allow_html=True)

        st.page_link("pages/2_What_If_Simulator.py",
                      label=f"→ Run What-If Simulator for {selected_company}", icon="🧪")
        st.session_state["simulator_company"] = selected_company
    else:
        st.info("No accounts match your search.")