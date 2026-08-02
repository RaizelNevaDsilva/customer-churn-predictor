"""
app.py

Entry point for the Customer Churn Predictor internal tool.
This page is the Executive Overview: the KPIs a Customer Success lead
or their manager would want to see the moment the app opens — how many
accounts, how much revenue is at risk, and where the risk concentrates.

Run with: streamlit run app.py
Other pages (Customer Explorer, What-If Simulator) live in pages/ and
are picked up automatically by Streamlit's multipage navigation.
"""

import faulthandler
import sys

# DIAGNOSTIC — enabled to pinpoint the Customer Explorer segfault.
# faulthandler installs a signal handler that, on SIGSEGV, writes the
# active Python stack frame directly to stderr before the process
# dies — unlike print(), this survives the crash even if stdout is
# buffered, so it reliably shows which line was executing at fault
# time. Safe to leave enabled; negligible overhead. Remove once the
# root cause is confirmed and fixed.
faulthandler.enable(file=sys.stderr, all_threads=True)

import plotly.express as px
import streamlit as st

from components.kpi_card import kpi_card_html
from utils.data_loader import load_scored_accounts, active_accounts

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

with open("assets/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.title("Customer Success — Churn Overview")
st.caption("Internal tool · account data as of Jan 15, 2025")

df = load_scored_accounts()
active = active_accounts(df)

# --- KPI row -------------------------------------------------------
total_accounts = len(df)
churned_count = int(df["churned"].sum())
churn_rate = df["churned"].mean()
revenue_at_risk = (active["churn_probability"] * active["mrr"]).sum()
high_risk_count = (active["risk_category"] == "High Risk").sum()

kpi_cols = st.columns(5)
kpis = [
    ("Total Accounts", f"{total_accounts:,}", ""),
    ("Active Accounts", f"{len(active):,}", ""),
    ("Churned Accounts", f"{churned_count:,}", f"{churn_rate:.1%} churn rate"),
    ("Revenue at Risk / mo", f"${revenue_at_risk:,.0f}", "expected value, active accounts"),
    ("High-Risk Accounts", f"{high_risk_count:,}", "need attention this week"),
]
for col, (label, value, sub) in zip(kpi_cols, kpis):
    with col:
        st.markdown(kpi_card_html(label, value, sub), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# --- Charts row ------------------------------------------------------
chart_col1, chart_col2 = st.columns([1, 1])

with chart_col1:
    st.subheader("Risk Distribution")
    risk_counts = active["risk_category"].value_counts().reindex(
        ["Healthy", "Medium Risk", "High Risk"]).fillna(0)
    fig = px.bar(
        x=risk_counts.index, y=risk_counts.values,
        color=risk_counts.index,
        color_discrete_map={"Healthy": "#22c55e", "Medium Risk": "#f59e0b", "High Risk": "#ef4444"},
        labels={"x": "", "y": "Active accounts"},
    )
    fig.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)",
                       plot_bgcolor="rgba(0,0,0,0)", font_color="#e6e8eb", height=340)
    st.plotly_chart(fig, use_container_width=True)

with chart_col2:
    st.subheader("Churn Rate by Industry")
    industry_churn = df.groupby("industry")["churned"].mean().sort_values(ascending=True)
    fig = px.bar(
        x=industry_churn.values, y=industry_churn.index, orientation="h",
        labels={"x": "Churn rate", "y": ""},
        color=industry_churn.values, color_continuous_scale=["#22c55e", "#f59e0b", "#ef4444"],
    )
    fig.update_layout(showlegend=False, coloraxis_showscale=False,
                       paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                       font_color="#e6e8eb", height=340, xaxis_tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

chart_col3, chart_col4 = st.columns([1, 1])

with chart_col3:
    st.subheader("Plan Distribution")
    plan_counts = df["plan"].value_counts()
    fig = px.pie(names=plan_counts.index, values=plan_counts.values, hole=0.55,
                 color_discrete_sequence=["#6366f1", "#818cf8", "#a5b4fc", "#c7d2fe"])
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e6e8eb", height=320)
    st.plotly_chart(fig, use_container_width=True)

with chart_col4:
    st.subheader("Top Churn Drivers (avg. |SHAP| impact)")
    st.caption("Computed once at training time — see notebook for the full SHAP summary.")
    import json
    try:
        with open("models/feature_importance.json") as f:
            importance = json.load(f)
        fig = px.bar(
            x=list(importance.values()), y=list(importance.keys()), orientation="h",
            labels={"x": "Mean |SHAP value|", "y": ""},
        )
        fig.update_traces(marker_color="#6366f1")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           font_color="#e6e8eb", height=320,
                           yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)
    except FileNotFoundError:
        st.info("Run `python -m models.explain_global` to generate this chart.")

st.markdown("---")
st.page_link("pages/1_Customer_Explorer.py", label="→ Go to Customer Explorer", icon="👤")