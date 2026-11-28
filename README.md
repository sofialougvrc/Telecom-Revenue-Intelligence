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

An analytical service designed to investigate operational indicators associated with customer disengagement and potential service-related concerns.

The proposed framework incorporates four diagnostic pathways:

| Pathway | Objective |
|---|---|
| Reconnect | Investigate declining customer engagement |
| Renew | Evaluate equipment-related concerns |
| Restore | Investigate service reliability issues |
| Reconcile | Identify potential account discrepancies |

Operational indicators support investigation and appropriate recovery actions rather than automatically triggering financial concessions.

## Strategic Findings

The analytical framework distinguishes predictive performance from commercial effectiveness.

Revenue-weighted customer prioritization provides a commercial benchmark for retention resource allocation, while financial simulations evaluate the conditions necessary for economically viable interventions.

The proposed strategy emphasizes operational recovery, financial discipline, and prospective experimental validation before commercial deployment.

## Repository Contents

The repository documents the technical and analytical components of RELAY, including Python source code, Jupyter notebooks, analytical methodologies, available research outputs, and supporting documentation.

The analytical notebooks cover the complete workflow from data validation and exploratory analysis through machine learning development, commercial evaluation, financial simulation, and experimental design.

## Reproducibility & Data Availability

The original telecommunications dataset was provided through GCI World.

Source datasets, course materials, and customer-level records are excluded from the repository. Reproduction of the original empirical analysis requires authorized access to the underlying dataset.

## Methodological Limitations

- The historical dataset may not represent current production customer populations.
- The evaluation partition does not constitute independent external validation.
- Predictive associations do not establish causal relationships.
- Intervention effectiveness requires prospective experimental validation.
- Financial simulations depend on hypothetical commercial assumptions.
- Historical revenue exposure does not represent realized revenue recovery.
- The proposed business services have not been commercially deployed.

## References

1. Ascarza, E. (2018). *Retention Futility: Targeting High-Risk Customers Might Be Ineffective.* Journal of Marketing Research. https://doi.org/10.1509/jmr.16.0163

2. Ascarza, E., Iyengar, R., & Schleicher, M. (2016). *The Perils of Proactive Churn Prevention Using Plan Recommendations.* Journal of Marketing Research. https://doi.org/10.1509/jmr.13.0483

3. Verbeke, W., et al. (2012). *New Insights into Churn Prediction in the Telecommunication Sector: A Profit Driven Data Mining Approach.* European Journal of Operational Research. https://doi.org/10.1016/j.ejor.2011.09.031

4. Ke, G., et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* Advances in Neural Information Processing Systems.

5. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* https://doi.org/10.1145/2939672.2939785

6. Lundberg, S. M., & Lee, S. I. (2017). *A Unified Approach to Interpreting Model Predictions.* https://arxiv.org/abs/1705.07874

7. National Institute of Standards and Technology. (2023). *Artificial Intelligence Risk Management Framework.* https://doi.org/10.6028/NIST.AI.100-1

## Development & AI Assistance

ChatGPT and Codex were utilized throughout the research, programming, analytical development, technical verification, business strategy formulation, and documentation processes.

## Author

**Sofia Cardenas Garcia**

GCI World 2026 September

---

*RELAY — Recover the relationship before subsidizing the customer.*
