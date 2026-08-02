"""
risk_gauge.py

A Plotly circular gauge for churn probability, colored by risk band.
Used on the customer profile view instead of a raw probability number.
"""

import plotly.graph_objects as go


def render_risk_gauge(churn_probability: float, risk_category: str) -> go.Figure:
    color_map = {
        "High Risk": "#ef4444",
        "Medium Risk": "#f59e0b",
        "Healthy": "#22c55e",
    }
    color = color_map.get(risk_category, "#6366f1")

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=churn_probability * 100,
        number={"suffix": "%", "font": {"size": 40, "color": "#e6e8eb"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#8b93a3", "tickwidth": 1},
            "bar": {"color": color, "thickness": 0.28},
            "bgcolor": "rgba(255,255,255,0.04)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 33], "color": "rgba(34,197,94,0.12)"},
                {"range": [33, 66], "color": "rgba(245,158,11,0.12)"},
                {"range": [66, 100], "color": "rgba(239,68,68,0.12)"},
            ],
        },
    ))
    fig.update_layout(
        height=240,
        margin=dict(t=20, b=10, l=20, r=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e6e8eb"},
    )
    return fig
