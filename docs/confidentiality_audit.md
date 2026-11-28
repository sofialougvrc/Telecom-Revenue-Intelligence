# Publication and confidentiality audit

This portfolio publishes the author’s original analytical work and aggregate
outputs under her explicit deployment instruction. The supplied course guide
restricts disclosure of course materials; those materials are excluded. No
specific supplied rule prohibiting original student code or aggregate findings
was identified. This is not a claim of organizer permission, endorsement or a
transfer of rights in the underlying dataset. Future specific restrictions
must be reviewed against the affected artifacts.

## Included and sanitized

Seven actual executed analytical notebooks retain substantive code, methodology,
model configurations and aggregate results. Private paths and notebook metadata
were scrubbed. Only affected outputs were removed: customer-level explanations,
identifier diagnostics, copied variable-definition tables, course-material
inspection and individual SHAP dependence plots. Aggregate SHAP importance,
model metrics, financial assumptions and power calculations remain.

The presentation’s pages 3, 4, 9 and 12 were rebuilt to replace raw examples and
individual scatter plots with actual aggregate evidence. The 15-page public PDF
was then rasterized at 150 dpi into a new image-only PDF: this removes hidden,
shared resources containing removed slide content. Its numbers are historical
results, not newly estimated findings. The original PDF/PPTX is not distributed.

## Excluded materials

Original Client.csv/Record.csv, archives, course instructions and tutorials,
copied course definitions, customer IDs and raw records, individual predictions,
individual financial records, trained model assets, credentials, private
conversations and local review logs remain outside the repository.
The excluded table families are individual_explanations, id_order_diagnostics,
source_definitions and verified_variable_definitions. Identifier-field profile
rows were removed without changing remaining aggregate statistics.

## Verification and scope

All published source-table numeric columns were compared against their original
executed tables (tolerance 1e-10), with only the documented profile-row exclusions.
The submitted source notebook checksum remains unchanged. Model training and
selection were not repeated for publication. Historical execution outputs are
retained; the sanitized full empirical workflow was not freshly rerun during
publication preparation. Reproduction requires authorized original data and the
recorded environment. Twelve software tests use independent fictional fixtures.

The evidence register is reindexed to the released aggregate tables and includes
row references and hashes. It does not confer independent validation. See
presentation_consistency.md for proposal-versus-analysis scope differences.

The existing remote contains an MIT LICENSE and an initial commit with existing
author metadata. These are preserved; no history rewrite or visibility change is
performed. New commits use the author’s GitHub noreply identity. Publication scope
is original student work, not a license to redistribute course source materials.

All pinned package versions match the installed environment; `uv pip check`
confirmed compatibility across 61 installed packages. Python compilation and
all 12 unit tests passed. These checks do not replace empirical validation.
