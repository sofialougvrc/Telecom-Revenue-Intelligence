# RELAY — Revenue Intelligence & Intervention Governance

### GCI World 2026 September | Official Final Assignment

`Python` `Machine Learning` `Data Science` `Financial Modeling` `Business Consulting`

## Overview

RELAY is an end-to-end machine learning and business analytics project developed
and submitted as my final assignment for **GCI World 2026 September**.

The project investigates customer churn, revenue exposure, operational recovery
opportunities, and the financial feasibility of customer retention interventions
within the telecommunications industry. Rather than treating prediction as an
isolated classification problem, it connects customer prioritization, operational
diagnosis, intervention economics and financial governance.

This is a portfolio edition of my submitted work, not an official repository
maintained or endorsed by the GCI organizers. The repository contains the actual
analytical implementation and permitted aggregate evidence—not synthetic results
standing in for the assignment.

## Business problem

Telecommunications companies must retain customers while maintaining profitability
and allocating limited operational resources. Departure probability alone does
not establish commercial value, responsiveness to an intervention or the viability
of retaining a customer. RELAY asks:

1. Which customers are most likely to churn?
2. Which customers represent the greatest commercial exposure?
3. Under what conditions would an intervention generate positive incremental contribution?

## Project architecture

```text
Data acquisition → validation and preprocessing → EDA
    → statistical analysis and feature engineering
    → model development, calibration and evaluation
    → explainability and revenue-weighted prioritization
    → intervention economics and sensitivity analysis
    → experimental design, governance and implementation
```

## Technical stack

| Category | Actual implementation |
|---|---|
| Programming | Python |
| Data manipulation | pandas, NumPy |
| Machine learning | scikit-learn, LightGBM, XGBoost |
| Statistical analysis | SciPy and custom numerical/robust-regression routines |
| Model interpretation | Native LightGBM SHAP contributions, permutation importance, logistic coefficients |
| Visualization | Matplotlib |
| Development | Jupyter Notebook |
| Version control | Git, GitHub |

The supplied README's stack has been reconciled with the executed implementation:
standalone `statsmodels`, `shap` and `seaborn` are not required by this pipeline.

## Analytical methodology

### 01. Data validation and preprocessing

Integrity and structural validation; one-to-one customer reconciliation;
missing-value and variable-level quality assessment; anomaly identification;
leakage review; train-fitted imputation, encoding, clipping and scaling. Raw
observations and potentially legitimate signed billing adjustments are preserved.

### 02. Exploratory and statistical analysis

Churn distribution, revenue concentration and exposure, engagement, equipment
lifecycle, normalized service reliability and subscription discrepancies.
Adjusted associations, intervals, distribution tests, multiplicity controls and
threshold sensitivity distinguish practical patterns from unsupported causal claims.

### 03. Feature engineering

The original dataset-specific stateless feature mapping is retained in
[`src/feature_schema.py`](src/feature_schema.py). Guarded ratios, denominator
eligibility, overlapping-window limits, missingness and sensitive-feature
exclusions are explicit. Field mappings are analytical code, not customer records.

### 04. Machine learning development

| Model | Purpose |
|---|---|
| Dummy Classifier | Baseline benchmark |
| Logistic Regression | Interpretable classification benchmark |
| LightGBM | Nonlinear gradient-boosted classifier |
| XGBoost | Alternative gradient-boosted classifier |

The project uses the original finite hyperparameter grids, three-fold development
CV, feature-block comparisons, calibration-fit/check partitions and development-only
selection rules. The full workflow executes training from raw authorized inputs.
Selected configurations are preserved in [`src/configuration.py`](src/configuration.py).

### 05. Evaluation and explainability

ROC-AUC, non-interpolated Average Precision, Brier score, precision, recall, F1,
accuracy, confusion matrices, top-decile precision, lift, calibration, bootstrap
intervals and subgroup stability are retained. Feature contributions are
associative, not evidence that changing a predictor prevents churn.

| Model | ROC-AUC | Average precision | Brier |
|---|---:|---:|---:|
| Dummy | 0.5000 | 0.4957 | 0.2500 |
| Logistic Regression | 0.6158 | 0.5984 | 0.2399 |
| **LightGBM** | **0.6727** | **0.6560** | **0.2266** |
| XGBoost | 0.6713 | 0.6550 | 0.2270 |

These are the actual **reused evaluation** results, not independent external or
production validation. LightGBM remains preferred overall; the leading models are
close and XGBoost has slightly higher top-decile precision. See the
[full metrics](results/models/holdout_metrics.csv),
[selection rationale](docs/model_selection.md) and
[evaluation notebook](notebooks/03_model_development_and_evaluation.ipynb).

![Model evaluation](figures/models/01_model_comparison.png)

### 06. Commercial customer prioritization

Risk-only, revenue-weighted, diagnostic-overlay and financially governed policies
are compared using common eligible populations and comparable resource constraints.
Historical monthly revenue associated with observed churners is not recovered
revenue or a demonstrated intervention benefit.

At 1,003 contacts in the diagnostic comparison, revenue weighting captures 17.97%
of historical churner revenue versus 12.98% for the overlay. Both have 68.59%
observed sample churn in that equal-contact comparison. This weakens the case for
using the overlay as a hard exclusion rule.

![Commercial robustness](figures/diagnostic/05_model_robustness.png)

### 07. Intervention economics

The original concession frontier and evidence against blanket concessions are
preserved. Revised zero-concession economics include departure probability,
acceptance, effectiveness, persistence, contribution margin, timing, contact,
diagnostic and escalation costs, additional recovery cost and fixed expenditure.
Spending on customers who would have stayed is included.

| Conditional scenario; equal 1,003 contacts | Risk-only net MU | Revenue-weighted net MU | Diagnostic-overlay net MU |
|---|---:|---:|---:|
| Conservative | -7,603 | -7,599 | -7,601 |
| Base | -5,811 | -5,171 | -5,459 |
| Optimistic | +6,958 | +19,484 | +13,943 |

These include the assumed fixed expense. Scenarios change several unverified
assumptions, including horizon and persistence. They are **conditional simulations,
not realized returns or validated forecasts**. MU means unspecified monetary units.
See [the complete finance table](results/diagnostic/diagnostic_policy_finance.csv).

![Financial sensitivity](figures/diagnostic/04_escalation_sensitivity.png)

### 08. Experimental design

A proposed four-arm trial compares business as usual, risk targeting, revenue
weighting and diagnostic-first RELAY. It prespecifies primary contrasts,
multiplicity control, household/account randomization, intention-to-treat
contribution per eligible customer, power assumptions, spillovers, contamination,
incomplete outcomes, customer safeguards and authorization gates. The trial was
**not conducted**. Research expenditure and deployment economics are separate;
no invented monetary value is assigned to information gained.

## Proposed business services

### Service I — Customer Revenue Protection System

A proposed decision-support system for risk assessment, revenue-weighted work
queues, operational review, consent and financially governed authorization.

### Service II — Customer Trend Analysis & Recovery Support

A proposed management and service-support system investigating engagement,
equipment, reliability and account discrepancies. Signals guide investigation and
appropriate routing rather than automatically determine eligibility or change plans.

Together these services connect predictive risk, commercial exposure and
intervention value. They have not been commercially deployed.

## Strategic conclusion

Use revenue weighting as the commercial benchmark and diagnosis as a service
process. A hard diagnostic filter has not established additional value. Preserve
financial authorization and a concession veto; establish causal contribution
through controlled experimentation before committing to deployment.

## Repository organization

```text
notebooks/     Actual executed assignment and phase notebooks, targeted-sanitized
src/           Original feature mapping, model factory, reusable methods and workflow steps
results/       Aggregate metrics, statistical/financial tables and evidence register
figures/       Original aggregate analytical visualizations
docs/          Methodology, business interpretation, implementation, audit and presentation
tests/         Programming and refactoring checks; no course data
tools/         Publication/secret audit
requirements.txt
.gitignore
README.md
```

Start with [the submitted assignment](notebooks/00_submitted_assignment.ipynb).
Historical phase notebooks are retained for analytical provenance; some reference
private phase artifacts. The submitted workflow is the primary full-reproduction
entry point.

## Reproducibility and data availability

The original telecommunications dataset was course-provided. Data, course
materials, instructions, customer-level records, predictions and trained model
files are not distributed. Authorized users must obtain the original inputs
through the course channels and keep them outside Git or under ignored `data/`.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.run_assignment --dataset /your/local/original-course-archive.zip
```

Alternatively set `COMPANY_A_DATASET` and run the submitted notebook from a fresh
kernel. Runtime files go under ignored `local_runs/`. No saved models or prior
analytical CSVs are required for the primary workflow. Python 3.12 and a supported
LightGBM/XGBoost OpenMP runtime are needed. See [execution instructions](docs/reproducibility.md).

Independent synthetic inputs are used **only for programming tests**. They do not
replace the original work, its dataset, model results or commercial findings.

## Methodological limitations

- Sampling and production prevalence are unknown; the sample may not represent live customers.
- The evaluation population was previously inspected; it is not independent external validation.
- Predictor timestamps and genuine household identifiers are unavailable.
- Predictive associations and SHAP do not establish causal effects.
- Responsiveness, acceptance, margins, costs and persistence require prospective measurement.
- Historical exposure is not realized recovery; financial simulations are hypothetical.
- The proposed services and experiment have not been commercially deployed or conducted.

See [limitations](docs/limitations.md), [publication audit](docs/confidentiality_audit.md)
and [presentation consistency notes](docs/presentation_consistency.md).

## References

- Ascarza, E. (2018). *Retention Futility: Targeting High-Risk Customers Might Be Ineffective.* [Journal of Marketing Research](https://doi.org/10.1509/jmr.16.0163).
- Ascarza, E., Iyengar, R., & Schleicher, M. (2016). *The Perils of Proactive Churn Prevention Using Plan Recommendations.* [Journal of Marketing Research](https://doi.org/10.1509/jmr.13.0483).
- Verbeke, W., et al. (2012). *New Insights into Churn Prediction in the Telecommunication Sector: A Profit Driven Data Mining Approach.* [European Journal of Operational Research](https://doi.org/10.1016/j.ejor.2011.09.031).
- Ke, G., et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS.
- Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* [DOI](https://doi.org/10.1145/2939672.2939785).
- Lundberg, S. M., & Lee, S. I. (2017). *A Unified Approach to Interpreting Model Predictions.* [arXiv](https://arxiv.org/abs/1705.07874).
- National Institute of Standards and Technology (2023). *Artificial Intelligence Risk Management Framework.* [DOI](https://doi.org/10.6028/NIST.AI.100-1).

Additional software and contextual references: [docs/references.md](docs/references.md).

## Academic context and AI disclosure

**Program:** GCI World 2026 September  
**Project type:** Official Final Assignment  
**Submission date:** November 28, 2026

This repository is a portfolio edition of my submitted assignment, not an official
repository maintained or endorsed by the GCI organizers.

ChatGPT and Codex were used extensively for research assistance, programming,
analytical development, technical verification, business strategy formulation
and documentation. Responsibility for review and interpretation remains with me.

## Author

**Sofia Cardenas Garcia**

Interests: Data Science, Machine Learning, Data Engineering, Software Engineering,
and Business Analytics.

*RELAY — Connecting predictive intelligence with commercially responsible decision-making.*
