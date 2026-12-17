# V7.0.0 — standalone repository and documentation

- Retain the sanitized V1–V7 framework history without raw datasets, databases,
  thesis files or the tracked `.env`.
- Clarify local installation, workspaces, branch layout and historical provenance.
- Update project links and the optional mutation-test selection for the current
  test layout. No scientific implementation, runtime dependency, schema or
  version changes.

# V7.0.0 (stable local research framework)

- Promote the accepted V7 RC1 and follow-up validation fixes; no scientific algorithm changes.
- Record the Windows audit, historical regression and lossless PNG equivalence evidence.
- Synchronize package version, CLI, citation and distribution validation.

# V7.0 RC1 (combined cleanup and validation candidate)

- Organize validation helpers and apply selected safe lint recommendations.
- Separate historical dependency pins from the updated candidate profile.
- Add one-command isolated release validation and explicit audit scope.
- Preserve the historical scientific protocol and SQLite schema.

# V6.5 (local packaging candidate)

- Add bounded runtime dependencies, optional extras, sdist and wheel metadata.
- Add `rdep` entry point, version and safe workspace initialization.
- Embed the exact frozen historical panel and scenario templates.
- Validate distribution inventory and actual installed execution outside checkout.
- Add separate cross-platform clean-runtime CI; no package publication.

# V6.4 (performance candidate)

- Profile historical verification and synthetic full reproduction.
- Bound pure scenario and identity parsing caches; reuse the canonical JSON encoder.
- Add isolated process benchmarks for wall time, CPU, peak RSS and process I/O.
- Preserve scientific definitions, schema and integrity checks.

# V6.3 (quality candidate)

- Add seeded mathematical, identity, dataset round-trip and reporting contracts.
- Add isolated curated scientific mutation runner and CI gate.
- Add exact read-only publication regression comparison with scoped snapshot mapping.
- Preserve every production source file and all scientific definitions.
- Document deferred external quality tools and measured acceptance evidence.

# V6.2 (candidate)

- Extract application use cases and immutable workspace / request contracts.
- Add portable TOML/environment/CLI path resolution and Python module entry point.
- Route publication run/verify through the main CLI; retain standalone commands.
- Reject invalid paths before legacy matrix/report writes and remove duplicate CLI SQL.
- Replace private machine paths in two presentation scripts with explicit arguments.
- Preserve scientific metrics and schema; expand integration and contract tests.

# V6.1 (candidate)

- Extract matrix domain, pure rankings, legacy repository, immutable snapshot reads, ingestion and report adapters.
- Preserve the matrix analyzer compatibility facade and existing scientific formulas and schema.
- Exercise new architecture contracts and enable CI on refactor branches.
- See [V6_1_ARCHITECTURE.md](docs/architecture/V6_1_ARCHITECTURE.md) and [AUDIT_V6_1.md](docs/audits/AUDIT_V6_1.md) for validation and limitations.

# V5.4-rc3

- Add raw-input publication integration tests and stronger report verification.
- Validate image loaders and managed dataset outputs.
- Enforce explicit reporting provenance and matched diagnostic panels.
- Share deterministic plot label placement.

# V5.4-rc1

- Address external E1–E7 regression specifications.
- Bind snapshot integrity to derived rows, code and environment; new SQLite schema 54.
- Add strict historical inventory, portable artifact verification and staged reproduction command.
- Protect NPY range resume provenance. See [AUDIT_V5_4_RC1.md](docs/audits/AUDIT_V5_4_RC1.md) for pending acceptance and remaining P2 scope.

# Changelog

## V5.3 — Scientific metrics integrity

- Added independent per-class and macro regression, axis markers, population checks and epoch-level changes. Standalone per-class exports reject duplicate scenarios and mixed class dimensions.

- Corrected epoch roles and labelled rotation geometry. New accuracy matrix CSVs use fractions.
- Enforced exact family identity, complete declared grids and model-first aggregation.
- Restricted paired Optuna differences to verified compatible runs. See [regression evidence](docs/audits/AUDIT_V5_3.md).

All notable changes to the Rotated Datasets Evaluation Pipeline should be documented in this file.

## [V5.2 scientific integrity and run identity]

- Replaced CLI log synchronization with explicit publication or Ryzen panel ingestion into a new versioned SQLite database. Added scoped snapshot replacement, source hashes and checkpoint path evidence.
- Validated epoch timing, retained unavailable timing as missing and removed premature rounding. Corrected historical efficiency rankings require a clean rebuild.
- Added exact quality and timing joins, unmatched inventories, checksum-verified plotting and complete eligible exports. Split the old robust_perf field into min_scenario_perf and trimmed_mean_perf.
- Preserved the historical publication analysis and supplementary Fixed30 protocol. See [AUDIT_V5_2.md](docs/audits/AUDIT_V5_2.md) and [SQLITE_V5_2.md](docs/architecture/SQLITE_V5_2.md) for evidence and migration.

## [V5 integrity update]

- Centralized scenario parsing, circular distances and complete-grid AUC/worst/SD metrics; preserved historical midpoint semantics.
- Removed angular gap filling and resampling from legacy plotting and Optuna comparison scripts.
- Added strict raw confusion-count validation and scenario/JSON validation; fixed GTSRB RGB scenario spelling.
- Made scoped evaluation refresh transactional; smaller snapshots require explicit `--clear`. Isolated unscoped legacy micro reads from scoped rows.
- Replaced misleading train-like/OOD gap with same-scenario/other-scenario gap. Fixed absolute per-class angle grid to `[0,360)`.
- Staged report directories and integrated publication regeneration with protocol manifests.
- 166 tests pass; 94.74% coverage in the existing scoped CI configuration. See [V5_INTEGRITY.md](docs/engineering/V5_INTEGRITY.md) for compatibility and validation limitations.

## [Unreleased]

### Added

- Added deterministic preprocessing seed support through `preprocess --seed`.
- Added explicit preprocessing overwrite support through `preprocess --overwrite`.
- Added regression tests for preprocessing, SQLite migration/idempotency, current CyCNN timing logs, IDX integrity, DB CRUD/overwrite behavior, report exports, rotation orchestration, NPY/IDX helpers, and log-ingestion workflow.
- Added `AUDIT.md` documenting correctness findings, methodological caveats, and recommended follow-up work.

### Changed

- UBYTE random range rotations now use local seeded RNG state.
- Scenario generation now uses local seeded RNG state and guarantees inclusion of the non-rotated baseline.
- NPY fixed-angle, range, and merge helpers now honor overwrite semantics.
- GTSRB input files are processed in deterministic sorted order.
- Matrix analysis now stores its derived timing cache in `analysis_training_runs` instead of reusing the canonical ingestion table.
- SQLite evaluation schema compatibility now checks and adds all required columns explicitly.
- CI coverage threshold raised to 90% after expanding regression coverage.

### Fixed

- Fixed UBYTE range preprocessing passing an unsupported `suffix` argument.
- Fixed NPY predefined merges being skipped when their output directory had already been created.
- Fixed UBYTE split generation copying labels for a split that had not yet been generated.
- Fixed `--overwrite` not propagating through NPY preprocessing.
- Fixed incomplete UBYTE output validation that checked images but not corresponding labels.
- Fixed repeated matrix ingestion creating duplicate evaluation rows.
- Fixed matrix analysis dropping and replacing the canonical `training_runs` table with an incompatible schema.
- Fixed compatibility with legacy `evaluations` databases missing current summary/timing/dataset/metric columns.
- Fixed micro re-ingestion leaving duplicate legacy rows without dataset/metric metadata.
- Fixed training-time parsing for current CyCNN logs using `Epoch time: ... s` while retaining support for historical `Elapsed time: ... sec` logs.
- Fixed LEGO IDX generation potentially declaring more records than were physically written when source images were missing.
- Fixed invalid-escape `SyntaxWarning`s in Optuna helper scripts.
- Fixed `show_table()` leaking a SQLite connection when a query failed.
- Fixed `tee_to_file("report.log")` failing when the log path had no directory component.

### Tests

- Test suite now passes 112 tests.
- Measured `src` coverage is approximately 94% (CI gate: 90%).
- `db_handler.py` and `log_ingestor.py` are at 100% measured coverage; rotation/data helpers are at ~99%; `matrix_analyzer.py` is at ~88%.
- Miniature UBYTE preprocessing passes end-to-end through rotation, merging, and scenario generation.
- Miniature NPY preprocessing passes end-to-end through rotation, merging, and scenario generation.

### Known limitations

- AUCθ currently fills missing angular bins before integration; metric semantics should be finalized before publication-quality reruns.
- Δθ inference from model/test names is ambiguous for merged or multi-angle training distributions.
- UBYTE and NPY rotation paths use different interpolation implementations.
- Repeated-seed/run identity is not yet a first-class dimension throughout the analysis database.

## Rotation-metric correctness fix (v4)

- Fixed parsing of persisted evaluation names shaped as `<train>_test_on_<test>`.
  Angular metrics now parse the actual train/test scenarios before computing
  `Δθ`, instead of accidentally taking the first angle token from the whole
  string.
- Applied the same split to train-like/OOD classification and per-class
  angle/Δθ exports.
- Removed forward/backward filling of missing `Acc(Δθ)` bins. Missing
  measurements remain missing and incomplete curves are excluded from the
  full-range AUC/worst/SD ranking.
- Added `auc_theta_coverage.csv` to make angular coverage explicit.
- Classes with zero support in a confusion matrix now remain `NaN` in
  per-class analysis instead of being treated as 0% accuracy.
- Added regression tests using the real historical naming convention that
  exposed the issue (for example `rotated-120_test_on_rotated-180`).

## V6.6.0 candidate

- Reject non-portable archive and image paths, redirected filesystem entries and ZIP member aliases.
- Preflight WSL log synchronization; safely replace files and require explicit opt-in for replacing a dataset tree.
- Add opt-in Hypothesis contracts, external quality evidence runner and manual CI workflow; automatic Mutmut configuration remains unverified offline.
- Preserve scientific calculations and package resources.
