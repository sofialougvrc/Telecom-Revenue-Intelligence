# RELAY — Revenue Intelligence & Intervention Governance

**Telecommunications | Machine Learning | Revenue Intelligence | Business Analytics**

An end-to-end analytical framework integrating predictive machine learning, commercial intelligence, financial modeling, and intervention governance to support customer retention and revenue protection within the telecommunications industry.

## GCI World — Matsuo-Iwasawa Laboratory, The University of Tokyo (UTokyo)

| | |
|---|---|
| Program | GCI World 2026 September |
| Project | Final Assignment |
| Institution | Matsuo-Iwasawa Laboratory, The University of Tokyo |
| Domain | Data Science, Machine Learning & Business Consulting |
| Completion | November 2026 |

Developed as the final assignment for GCI World 2026 September, RELAY integrates applied data science and machine learning with commercial strategy, addressing a telecommunications business problem through quantitative analysis and evidence-driven decision-making.

## Project Overview

RELAY investigates customer churn, revenue exposure, operational recovery opportunities, and the financial feasibility of customer retention interventions.

The project extends beyond conventional churn prediction by incorporating revenue-weighted customer prioritization, explainable machine learning, intervention economics, and prospective experimental validation.

The analytical framework serves as the foundation for two proposed AI-driven business services designed to support commercially sustainable customer retention strategies.

## Business Problem

Telecommunications companies face the challenge of retaining customers while maintaining profitability and efficiently allocating operational resources.

Conventional retention strategies often prioritize customers according to their predicted probability of churn. However, departure probability alone does not necessarily reflect commercial exposure, intervention responsiveness, or the financial viability of retaining a customer.

RELAY addresses three fundamental dimensions:

- **Predictive Risk:** Identifying customers with an elevated probability of churn.
- **Commercial Exposure:** Evaluating the revenue associated with potential customer departures.
- **Intervention Value:** Assessing the conditions under which retention interventions could generate positive incremental contribution.

## Analytical Architecture

```
Data Validation & Preprocessing
              |
Exploratory Data Analysis
              |
Statistical Analysis & Feature Engineering
              |
Machine Learning Development
              |
Model Evaluation & Probability Calibration
              |
Explainable AI
              |
Revenue-Weighted Customer Prioritization
              |
Intervention Economics & Sensitivity Analysis
              |
Experimental Design & Financial Governance
              |
Business Strategy & Implementation
```

## Technical Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | pandas, NumPy |
| Statistical Computing | SciPy |
| Machine Learning | scikit-learn, LightGBM, XGBoost |
| Explainable AI | SHAP, Tree-Based Feature Contributions |
| Data Visualization | Matplotlib |
| Development Environment | Jupyter Notebook |
| Version Control | Git, GitHub |

## Analytical Methodology

### 01 — Data Validation & Preprocessing

- Structural and numerical data validation
- Customer-record reconciliation
- Missing-value analysis
- Numerical anomaly identification
- Variable-level data quality assessment
- Preprocessing pipeline development
- Data leakage risk assessment

### 02 — Exploratory Data Analysis

- Customer churn distribution
- Revenue concentration and commercial exposure
- Customer engagement and usage patterns
- Equipment lifecycle analysis
- Telecommunications service reliability
- Subscriber and account characteristics
- Statistical relationship analysis

### 03 — Feature Engineering

Development of predictive features representing customer behavior, commercial characteristics, historical engagement, and operational conditions.

Feature engineering and preprocessing procedures were incorporated into the model development workflow to support consistent evaluation and reduce leakage risk.

### 04 — Machine Learning Development

Four classification models were developed and evaluated:

| Model | Analytical Role |
|---|---|
| Dummy Classifier | Baseline performance benchmark |
| Logistic Regression | Statistical classification benchmark |
| LightGBM | Gradient-boosted decision tree classifier |
| XGBoost | Alternative gradient-boosted classifier |

Model development incorporated hyperparameter selection, cross-validation, comparative performance evaluation, and probability calibration.

LightGBM was selected as the preferred predictive model based on the evaluation framework, with consideration given to the narrow performance difference between the leading models.

### 05 — Model Evaluation & Explainability

The predictive models were evaluated using:

- ROC-AUC
- Average Precision
- Brier Score
- Precision and Recall
- F1 Score
- Confusion Matrix
- Top-Decile Precision
- Lift and Ranking Performance
- Probability Calibration

Feature contributions were examined to identify variables associated with predicted churn and support operational interpretation.

### 06 — Revenue-Weighted Customer Prioritization

Alternative customer selection policies were evaluated to investigate the relationship between predictive risk and commercial exposure.

The analytical framework compares:

- Conventional churn-risk prioritization
- Revenue-weighted prioritization
- Operational diagnostic filtering
- Financially governed intervention selection

Historical revenue exposure is distinguished from realized revenue retention, ensuring that predictive and commercial findings are interpreted within their appropriate limitations.

### 07 — Intervention Economics & Financial Modeling

A financial simulation framework was developed to evaluate potential customer retention interventions under alternative commercial assumptions.

The framework incorporates:

- Customer departure probability
- Intervention acceptance and effectiveness
- Revenue persistence
- Contribution margins
- Customer contact costs
- Diagnostic and escalation costs
- Fixed implementation expenditure
- Financial break-even conditions

Conservative, base, and optimistic scenarios were examined alongside sensitivity analyses to assess the conditions required for commercial viability.

### 08 — Experimental Design & Intervention Governance

A prospective controlled pilot was designed to evaluate alternative customer prioritization policies before commercial implementation.

The experimental framework incorporates:

- Randomized policy assignment
- Business-as-usual control
- Intention-to-treat analysis
- Statistical power and sample-size estimation
- Financial performance measurement
- Customer experience safeguards
- Implementation authorization criteria

## Proposed AI-Driven Business Services

### I. Customer Revenue Protection System

A predictive decision-support system designed to identify commercially relevant customer retention opportunities through machine learning and revenue-weighted prioritization.

Core capabilities:

- Predictive customer churn assessment
- Revenue exposure estimation
- Commercial customer prioritization
- Financial intervention evaluation
- Human-supervised decision authorization

### II. Customer Trend Analysis & Recovery Support

An analytical service designed to investigate operational indicators associated with customer disengagement and potential