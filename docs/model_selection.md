# Original model development and selection

The fixed seed, stratified development/calibration/evaluation partitions, finite
configuration grids and fold-local transforms remain in the original workflow.
Core representation is preferred within the original CV AUC tolerance. Calibration
compares raw/sigmoid/isotonic on separate development observations, with the
original Brier tolerance favoring simpler calibration. Preferred-family selection
considers CV, calibration-check Brier, ranking and stability before holdout scoring.

The verified choice is LightGBM: 250 estimators, 31 leaves, minimum child samples
100 and L2 regularization 20, with the original learning rate and deterministic
CPU settings. All family settings and thresholds are in `src/configuration.py`.
No model is retuned or reselected for publication.

The reused-evaluation AUC difference from XGBoost is narrow; its paired interval
includes zero. XGBoost has slightly higher top-decile precision. The diagnostic
supplement therefore checks both models' commercial rankings without replacing
the preferred model based on reused outcomes.

Full CV, calibration, bootstrap, confusion, ranking and stability tables are in
`results/models/`. Native SHAP contributions are checked for raw-score additivity.
SHAP and permutation importance are not estimates of intervention effectiveness.
