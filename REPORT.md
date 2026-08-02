# Customer Churn Predictor — Product Memo

## The Problem

Our B2B SaaS product is losing customers, but the Customer Success (CS) team has no systematic way to identify which accounts are likely to churn before they actually leave. This project provides a decision-support tool that predicts churn risk for active accounts, explains the reasons behind each prediction in plain language, and prioritizes accounts based on the amount of recurring revenue at risk. The goal is not simply to build an accurate machine learning model, but to help a Customer Success lead decide who to contact first and why.

## Defining Churn

The dataset is a single snapshot (January 15, 2025) containing a `churned` flag for each customer. Because there are no future observations, the model cannot predict whether a customer will churn within a fixed period such as 30 or 90 days. Instead, it estimates how similar an active account's current behaviour is to accounts that historically churned. Throughout the application, this similarity is presented as the customer's churn probability. This assumption is documented because it affects how the predictions should be interpreted.

Only active accounts (`churned = 0`) are scored for outreach, since predicting churn for customers who have already left has no business value.

## Data Cleaning

The raw dataset intentionally contained several inconsistencies that required cleaning before modelling.

Date columns contained multiple formats, including ambiguous slash-separated dates, so all dates were parsed consistently using a day-first format. The `auto_renew` column contained multiple string representations such as "Y", "Yes", "true", "1", "No", and "false", which were converted into a single boolean format.

Approximately 19% of the `nps_score` values used "—" instead of missing values. Rather than replacing these with an estimated score, they were converted to proper missing values while also creating a flag indicating that no survey response was received. Similarly, accounts that had never logged in were preserved as missing dates and represented using an explicit `never_logged_in` indicator instead of inventing login timestamps.

## Feature Engineering

Several additional business-focused features were created to improve prediction quality. These include feature adoption percentage, days since the last login, revenue per seat, indicators for customers who never logged in, and customers who never responded to an NPS survey. These engineered features capture customer engagement more effectively than the raw dataset alone.

## Model Development

The dataset was split using signup date rather than a random split so that newer customer accounts formed the test set. This better reflects how the model would be used in practice by predicting risk for recently acquired customers.

A constrained LightGBM model was selected because it handled missing values naturally and integrates directly with SHAP for explainability. The final model achieved a ROC-AUC of **0.8503**, with **93.3% Precision@75** and **35.2% Recall@75**, meaning that most accounts placed in the weekly outreach list are genuinely high-risk customers.

## Explainability

Predictions alone are not useful to Customer Success teams unless they understand why a customer is considered at risk. SHAP (SHapley Additive exPlanations) was used to identify the most influential factors behind every prediction.

Rather than displaying technical SHAP plots, the application converts these explanations into simple business language, such as "Feature adoption is only 23%" or "Auto-renew is disabled." Recommended actions are generated directly from these explanations, ensuring that every suggestion is supported by a measurable risk factor rather than being arbitrary.

## Business Priority Score

The application ranks accounts using a Business Priority Score calculated as:

**Business Priority Score = Churn Probability × Monthly Recurring Revenue (MRR)**

This approach ensures that Customer Success teams focus on customers who represent both a high probability of churn and significant revenue impact, instead of simply contacting the highest-risk accounts regardless of their business value.

## Streamlit Application

The final Streamlit application consists of three main sections. The Executive Overview presents business KPIs and portfolio-level risk. The Customer Explorer allows users to search accounts, view customer profiles, understand SHAP-based explanations, and receive recommended retention actions. The What-If Simulator enables Customer Success teams to modify factors such as feature adoption, login activity, support tickets, payment failures, and auto-renew status to see how those changes affect predicted churn risk before implementing an intervention.

## Limitations

The model predicts relative churn risk rather than a fixed time-to-churn because only a single historical snapshot is available. The dataset also contains approximately 2,600 accounts, so larger and more recent datasets would likely improve model performance. Finally, the Customer Health Score shown in the application is a transparent rule-based indicator designed to complement the machine learning model rather than replace it.

## Recommendation

This tool should be used as a decision-support system rather than an automated decision maker. The combination of churn prediction, business prioritization, explainable AI, and interactive scenario testing enables Customer Success teams to identify at-risk customers more quickly, understand the reasons behind each prediction, and prioritize outreach where it is likely to have the greatest business impact.