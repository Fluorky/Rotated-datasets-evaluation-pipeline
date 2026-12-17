# V5.4-rc3 — integration and reporting engineering

## Baseline and scope

This candidate is based on the uploaded `pipeline_v54_rc2_source.zip`. RC2's complete historical publication bundle, including SQLite, is the reference. No historical dataset, training log, checkpoint, result or production database was edited. This is not a V6 architectural rewrite.

## Changes

- Add routine end-to-end tests for publication generation from 2,304 synthetic confusion matrices and 96 training runs, including repeatability, missing or changed source rejection, simulated plotting failure, and output publication locking.
- Strengthen publication verification: check the artifact manifest, expected panel, SQLite schema, integrity, foreign keys, snapshot digests, nested report scope/population, pair and ranking values, and source inventory. The enhanced verifier passed on the entire supplied RC2 archive (230 managed files and four database snapshots). It does not independently verify every scientific claim or provide a digital signature.
- Stage new reports using a cooperative directory lock. Existing results are not intentionally overwritten; this is not a distributed transaction or a power-loss durability guarantee.
- Validate GTSRB (grayscale and RGB) and LEGO image sources, labels, source confinement, split construction and output provenance. Use bounded-memory writes and managed image/label pairs. Corrupt RGB images now fail by default; `allow_corrupt=True` is an explicit legacy mode and records exclusions. The existing corrupt-image test was adjusted to request that mode; new tests assert strict default behavior. No historical dataset was regenerated.
- Require verified publication input or explicit legacy opt-in for diagnostic model summaries and AUC rankings. Match comparison panels and retain full model identity. These diagnostics do not replace the historical broad-scenario metrics. Reject unknown ranking manifest versions.
- Share deterministic scatter label placement and verified point loading rather than duplicate helpers.

## Validation

Linux CPython 3.13.5, installed container dependencies (not a fresh locked dependency install): 360 passing tests, 5 expected legacy dataset warnings (62 additional cases relative to RC2's 298). Full branch-instrumented coverage: 3,915/5,834 statements = 67.11%; 1,264/2,068 branches = 61.12%; combined 65.54%; zero excluded lines. Publication entry point combined coverage: 82.32%. Logs and machine-readable coverage data are included in the delivery bundle.

Existing RC2 results were verified with the new verifier. The tests exercise fresh synthetic raw NPY input, not a new full historical regeneration with RC3. Windows execution and complete RC3 reproduction from the original historical source archive remain required. Do not label the candidate as a final release before these checks.

## Known limits / next steps

Not all legacy plotting and presentation entry points have been migrated. Download/extraction and dataset conversion need testing on the user's actual distributions before making dataset identity claims. Benchmarks of wall time, peak RAM and disk I/O remain pending. Neither historic semantic class mapping nor binary checkpoint identity nor historical timer boundaries are established. Optuna comparisons lacking provenance remain unverified. No user Git commit or push was performed. After local acceptance and a clean Git checkpoint, begin V6.1 by extracting the pure metric and report orchestration responsibilities from `matrix_analyzer.py` without changing numerical definitions.
