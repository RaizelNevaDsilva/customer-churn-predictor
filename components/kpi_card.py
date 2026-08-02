"""
kpi_card.py

Small reusable HTML snippets for the custom-styled KPI cards and risk
badges used across the Executive Overview and Customer Profile views.
Kept as plain HTML strings (rendered via st.markdown(..., unsafe_allow_html=True))
rather than a component library, since the styling need is simple and
this avoids an extra frontend build step for a Streamlit Cloud deploy.
"""

import textwrap

RISK_BADGE_CLASS = {
    "High Risk": "cc-badge-high",
    "Medium Risk": "cc-badge-medium",
    "Healthy": "cc-badge-low",
}


def kpi_card_html(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="cc-card-sub">{sub}</div>' if sub else ""
    return textwrap.dedent(f"""
        <div class="cc-card">
            <div class="cc-card-label">{label}</div>
            <div class="cc-card-value">{value}</div>
            {sub_html}
        </div>
    """).strip()


def risk_badge_html(risk_category: str) -> str:
    css_class = RISK_BADGE_CLASS.get(risk_category, "cc-badge-medium")
    return f'<span class="cc-badge {css_class}">{risk_category}</span>'