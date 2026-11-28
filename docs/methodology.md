# Methodology and release boundary

This repository contains the original analytical implementations and reusable components extracted
from the submitted RELAY work. It is not the submitted notebook with its outputs
hidden: restricted customer-level outputs and copied source documentation are removed at cell/table level. Original field mappings, selected configurations and aggregate results are included.

## Original analytical sequence

1. Validate source integrity, complete unique keys, one-to-one joining, target
   validity, missingness, duplicates and plausible measurement domains.
2. Preserve raw observations and signed billing adjustments. Do not automatically
   delete large values. Mask impossible measurements only in a prepared view.
3. Investigate portfolio economics, engagement, equipment, reliability and
   subscription structure, accounting for denominator scope and missingness.
4. Use intervals, adjusted associations and multiplicity control. Observational
   associations and feature explanations are not causal treatment effects.
5. Use stratified development/calibration/evaluation partitions. Fit imputation,
   clipping, scaling and encoding within training folds. Keep identity and
   sensitive or discriminatory eligibility variables outside predictive features.
6. Compare Dummy Classifier, Logistic Regression, LightGBM and XGBoost with the
   original finite configuration budget and development-only selection rules.
   The original random seed and three-fold CV construction remain in code.
7. Fit sigmoid/isotonic calibration on separate development observations; choose
   on calibration-check data, then evaluate discrimination, average precision,
   Brier score, threshold metrics, ranking and stability.
8. Explain models using coefficients, permutation methods and native LightGBM
   SHAP. Credit allocation among correlated features is not an intervention plan.
9. Compare risk, probability-weighted revenue and governed intervention policies
   on the same eligible population, with comparable resource constraints.
10. Separate historical exposure from conditional treatment economics, research
    budgets and prospective experimental outcomes.

## Refactoring scope

The public modules retain the submitted transform order, model-family settings,
CV/selection rules, calibration preference, guarded ratios, ranking/tie behavior,
greedy resource accounting, concession algebra, diagnostic cost model and power
formula. Financial inputs and priors are mandatory caller-supplied assumptions.

The raw-schema adapter is published as src/feature_schema.py, and the exact original model factory is published in src/modeling.py. Complete training and search are retained in src/workflow/ and the submitted notebook. The prepared-frame helpers remain reusable components; they do not replace the actual workflow.
Additional input guards fail on invalid mathematical domains; they do not change
the formulas on their original valid domain.

Legacy phase notebooks and aggregate evidence are retained for provenance. Original raw records, private predictions and course materials remain outside Git. Synthetic tests are programming checks only, never substitutes for original findings.
