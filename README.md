# Customer Churn Predictor - Internal Tool

A B2B SaaS Customer Health dashboard that predicts which active accounts are likely to churn, explains why in plain English, and ranks them by revenue at risk — built for a Customer Success team, not a data science audience.

---

# 🚀 Live Demo

**Streamlit App:**  
https://customer-churn-predictor-mvedya2ozmuat32z84zzqr.streamlit.app/


---

# 📌 Project Overview

Customer churn directly impacts recurring revenue for SaaS businesses. Rather than simply predicting whether a customer will churn, this application helps Customer Success teams answer three important business questions:

- Which customers should be contacted first?
- Why are they likely to churn?
- What actions can reduce that risk?

The dashboard combines Machine Learning, SHAP explainability, business prioritization, and interactive simulations into a decision-support tool designed for non-technical stakeholders.

---

# ✨ Features

- Executive business dashboard
- Customer churn prediction using LightGBM
- SHAP-based explainable AI
- Customer risk categorization
- AI-style customer insight summaries
- Business Priority Score (Churn Probability × MRR)
- Customer search and filtering
- Recommended retention actions
- Interactive What-If Simulator
- Responsive Streamlit dashboard

---

# 🛠 Tech Stack

### Programming Language
- Python

### Machine Learning
- LightGBM
- Scikit-learn
- SHAP
- Joblib

### Data Processing
- Pandas
- NumPy

### Visualization
- Streamlit
- Plotly

---

# 📊 What's Inside

### Executive Overview (`app.py`)

- Business KPIs
- Revenue at Risk
- Risk Distribution
- Churn Rate by Industry
- Customer Plan Distribution
- Top Global Churn Drivers

### Customer Explorer (`pages/1_Customer_Explorer.py`)

- Search and browse customer accounts
- Business-priority leaderboard
- Customer profile
- Churn probability gauge
- SHAP-based plain-English explanations
- AI-style customer insight summary
- Recommended retention actions

### What-If Simulator (`pages/2_What_If_Simulator.py`)

- Modify customer behaviour variables
- Instantly recompute churn probability
- Compare current vs projected risk
- Evaluate potential retention strategies

---

# 📷 Application Screenshots

## Executive Overview

### Dashboard (Top)

![Executive Dashboard Top](images/dashboard_top.png)

### Dashboard (Bottom)

![Executive Dashboard Bottom](images/dashboard_bottom.png)

---

## Customer Explorer

### Customer Overview

![Customer Overview](images/customer_overview.png)

### Risk Factors & Recommended Actions

![Customer Risk Analysis](images/customer_risk_analysis.png)

---

## What-If Simulator

### Initial State

![What If Initial](images/whatif_initial.png)

### Updated Prediction

![What If Updated](images/whatif_updated.png)

---

# 📂 Project Structure

```text
customer-churn-predictor/
├── app.py
├── pages/
│   ├── 1_Customer_Explorer.py
│   └── 2_What_If_Simulator.py
├── components/
├── utils/
├── models/
│   ├── train.py
│   ├── explain_global.py
│   ├── churn_pipeline.joblib
│   ├── metrics.json
│   └── feature_importance.json
├── notebook/
│   └── eda_and_training.ipynb
├── data/
│   └── churn_raw.csv
├── assets/
│   └── style.css
├── REPORT.md
└── requirements.txt
```

---

# 📈 Model Performance

The final LightGBM model achieved:

- **ROC-AUC:** **0.8503**
- **Precision@75:** **93.3%**
- **Recall@75:** **35.2%**

The model was evaluated using a **time-based train/test split** on `signup_date` to better simulate real-world deployment on newer customer accounts. Full modelling decisions, baseline comparison, and evaluation are documented in the notebook and `REPORT.md`.

---

# 💡 Explainability

Every prediction is accompanied by SHAP-based explanations translated into plain-English business insights instead of raw SHAP values.

Example explanations include:

- Feature adoption is low
- Auto-renew is disabled
- Low login activity
- Payment failures
- Low customer satisfaction (NPS)

Recommended actions are generated directly from these identified risk factors, making every suggestion traceable to a specific business reason.

---

# 📄 Dataset

The project uses a simulated dataset containing approximately **2,600 B2B SaaS customer accounts** (`data/churn_raw.csv`) captured on **2025-01-15**.

Cleaning decisions, feature engineering, and modelling assumptions are documented in:

- `REPORT.md`
- `utils/data_cleaning.py`
- `notebook/eda_and_training.ipynb`

---

# 📚 Repository Contents

- Streamlit Dashboard
- Machine Learning Pipeline
- EDA & Training Notebook
- SHAP Explainability
- Product Report (`REPORT.md`)
- Complete Source Code

---

# 🚀 Future Improvements

- User authentication
- Database integration
- Real-time customer monitoring
- REST API deployment
- Automated model retraining
- Email alerts for high-risk customers

---

# 👩‍💻 Author

**Raizel Neva Dsilva**

GitHub:  
https://github.com/RaizelNevaDsilva

---