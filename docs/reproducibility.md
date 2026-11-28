# Reproduce the actual assignment

Use Python 3.12 and requirements.txt. Obtain the original course archive through
authorized access; store it outside Git or under ignored data/. Neither course
materials nor raw data are hosted. The original integrity fingerprint is checked.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python tools/audit_release.py
python -m src.run_assignment --dataset /your/local/original-course-archive.zip
```

Alternatively set COMPANY_A_DATASET and run notebooks/00_submitted_assignment.ipynb
from a fresh kernel. This is the full original audit, EDA/statistics, feature
engineering, CV/search, training, calibration, evaluation, interpretation, original
concession economics, revised diagnostic analysis and verification. No saved model
or precomputed analytical CSV is required by this primary entry point.

The actual code cells are exported in execution order under src/workflow/. They
share state: run src.run_assignment rather than an arbitrary middle stage.
The reusable modules supplement rather than replace the original workflow.

Historical phase notebooks retain some private intermediate dependencies; use
the submitted workflow for standalone reproduction. Original phase and submission
files remain unchanged outside Git. Published outputs are historical executed
evidence with targeted redactions, not a new population or independent validation.

Runtime files go under ignored local_runs/. Some private intermediate results
contain individual records. Never copy them to results/ or commit them. Reaudit
notebook outputs after rerunning. Python libraries and supported OpenMP are
required; no security bypass or system-binary changes are prescribed.

Synthetic test inputs only check software behavior. They are never presented as
original assignment results. Publication preparation did not retrain or reselect
models or alter validated numerical results.
