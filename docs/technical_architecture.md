# Technical architecture

The submitted notebook is the authoritative executable workflow. Its actual
ordered code cells are exported under `src/workflow/`; `src/run_assignment.py`
preserves their shared namespace. `src/feature_schema.py` and
`src/configuration.py` retain original feature logic and verified settings.

The proposed service architecture connects authorized CRM/billing/service snapshots,
validated features, probability monitoring, revenue-aware work queues, diagnostic
routing, human verification/consent, expenditure authorization and an outcome ledger.
Governance separates ordinary care from discretionary spending and exceptional
concessions. Experimentation tests contribution against simple benchmarks.

This is proposed architecture, not a deployed customer decision system. No
proprietary integration, customer store or trained model artifact is published.
