# Code Audit — Rotated Datasets Evaluation Pipeline

> Historical audit record. For the V5 integrity update and current validation, see [V5_INTEGRITY.md](../engineering/V5_INTEGRITY.md).

## Scope

This audit covers the uploaded `develop` snapshot of the repository and focuses on correctness, reproducibility, database integrity, preprocessing, experiment analysis, testability, and publication readiness.

The repository was reviewed as a complete source tree rather than from isolated snippets. The current snapshot already contained several improvements that had appeared as issues in older copies: a single active `matrix-analyzer` CLI command, correct propagation of the selected `micro`/`macro` metric, macro accuracy that excludes classes with zero support, portable `check-logs` defaults, and an existing pytest suite.

## Validation baseline

Before applying the fixes from this audit:

- the source tree compiled successfully;
- `python -m pytest` passed 41 tests;
- baseline core coverage was approximately 32%.

After the fixes and the follow-up test-hardening pass:

- `python -m pytest -q` passes 112 tests;
- `python -m compileall -q src main.py tests` completes without warnings/errors;
- measured `src` coverage is approximately 94%, with a 90% CI gate;
- `db_handler.py` and `log_ingestor.py` reach 100% measured coverage, rotation/data helpers are approximately 99%, and `matrix_analyzer.py` is approximately 88%;
- full miniature end-to-end preprocessing was executed successfully for both UBYTE and NPY paths.

## Fixed — critical correctness issues

### UBYTE range preprocessing crashed at runtime

`rotation_pipeline.rotate_angle_ranges()` passed a `suffix=` argument to `rotate_and_save_ranges()`, while the helper did not accept that argument.

Result: the UBYTE preprocessing path could fail with `TypeError` during range generation.

The helper now accepts the suffix and the code path is covered by a regression test.

### NPY predefined merges could silently do nothing

The pipeline created the merge output directory before calling `merge_npy_dirs()`. The old merge helper interpreted an existing directory as an already completed merge and returned immediately.

Result: an apparently successful preprocessing run could leave the merged NPY dataset missing.

The merge helper now checks actual output files rather than directory existence and supports explicit overwrite behavior.

### NPY `--overwrite` did not actually overwrite rotated outputs

The CLI exposed overwrite semantics, but the lower-level NPY rotation helpers still skipped existing outputs.

Overwrite is now propagated to the NPY fixed-angle, angle-range, and merge helpers.

### UBYTE split generation could block itself with partial output

The label-copy helper copied both train and test labels while only one image split had been generated. The next split therefore saw a partial output set and aborted.

The helper now copies only the label file corresponding to the split being processed.

### Matrix ingestion was not idempotent

Repeated execution of `collect_and_store_results()` inserted another row for the same evaluation.

Result: rerunning analysis could change averages, rankings, gaps, and AUC results without any new experiment data.

Evaluation ingestion is now idempotent for the natural key:

```text
dataset + metric + model + test_case
```

Existing matching rows are replaced before the new result is stored. Legacy micro rows without metadata are also handled during re-ingestion.

### Analyzer destroyed the canonical `training_runs` table

The general ingestion layer and the matrix analyzer used the same `training_runs` table name with incompatible schemas. The analyzer dropped the table and recreated its own simplified version.

Result: running matrix analysis could destroy experiment metadata previously ingested into SQLite.

The analyzer now uses a separate derived cache table:

```text
analysis_training_runs
```

The canonical ingestion table is no longer dropped by matrix analysis.

### Legacy evaluation database migration was incomplete

The bundled/legacy `evaluations` schema may contain only:

```text
id, model, test_case, accuracy
```

while current analysis inserts additional summary, timing, dataset, and metric columns.

Migration now inspects the schema and adds every missing current evaluation column. Unexpected SQLite errors are no longer silently swallowed as if they were merely duplicate-column errors.

### Current CyCNN epoch timing was not recognized

The log parser recognized the historical format:

```text
Elapsed time: 12.5 sec
```

but the optimized CyCNN training path emits:

```text
Epoch time: 2.805 s
```

The parser now recognizes both formats, preserving compatibility with historical logs while allowing current training runs to participate in time-aware rankings.

### LEGO IDX writer could emit a corrupt file

The IDX writer declared the number of examples in the header before writing bodies. Missing source images were silently skipped.

Result: the header could claim more records than actually present in the file.

The writer now validates all source files and labels before output, rejects invalid labels, and performs stricter IDX consistency checks.

## Fixed — reproducibility and robustness

### Deterministic UBYTE rotation ranges

UBYTE random-range rotations previously used global `random.uniform()` state. NPY used its own fixed generator, so the two paths had inconsistent reproducibility behavior.

The preprocessing pipeline now accepts a seed and uses local random generators rather than mutating global RNG state.

CLI:

```text
--seed <int>
```

### Scenario generation no longer mutates global RNG state

Scenario sampling now uses a local `random.Random(seed)` instance.

### Non-rotated baseline is guaranteed in generated scenarios

The scenario generator documentation stated that the non-rotated dataset is always included, but sampling could previously omit it when `max_tests` was small.

The generator now explicitly guarantees the required baseline and raises a clear error if `max_tests` is too small to contain mandatory scenarios.

### Deterministic GTSRB file ordering

GTSRB PNG input files are sorted before conversion to IDX. Empty input sets now raise a clear error instead of failing later in a less obvious way.

## Fixed — build and CI hygiene

Two helper scripts emitted Python invalid-escape `SyntaxWarning`s. Their documentation strings were made raw strings so that full compile checks are clean.

The CI coverage threshold is now set to 90%. The expanded suite exercises database CRUD/overwrite behavior, report generation, rotation orchestration, IDX/NPY data helpers, scenario validation, and log-ingestion dispatch in addition to the earlier regression tests.

A follow-up hardening pass also fixed a SQLite connection leak in `show_table()` on query errors and made `tee_to_file()` accept a bare filename such as `report.log`.

## Tests added or extended

Regression coverage now includes:

- idempotent matrix ingestion;
- preservation of the canonical `training_runs` schema;
- migration from the legacy `evaluations` schema;
- replacement of matching legacy micro rows;
- parsing of current `Epoch time: ... s` logs;
- deterministic UBYTE range rotation;
- valid UBYTE suffix handling;
- NPY merge when the output directory already exists;
- mandatory non-rotated scenario inclusion;
- LEGO missing-image integrity failure.
- DB-handler table creation, duplicate-skip, overwrite, drop, display, and error paths;
- matrix report scoping, training-time aggregation, CSV exports, time-aware rankings, AUC on a fully observed angular grid, and per-class exports;
- IDX merge/header integrity and label alias handling;
- NPY shape normalization, fixed/range rotation, deterministic seeds, overwrite/skip behavior, and partial-merge guards;
- preprocessing orchestration for NPY and UBYTE paths, merge presets, and JSON skip/overwrite flow;
- log ingestion dispatch for training, test, empty, and ignored robocopy logs;
- plot export and GTSRB_RGB corrupt-image handling.

In addition to unit tests, miniature end-to-end preprocessing was executed for both UBYTE and NPY workflows, including rotations, predefined merges, and scenario JSON generation.

## Remaining methodological issues — intentionally not changed

The following behaviors can affect scientific results. They were deliberately not changed silently because doing so would alter the experimental definition and may make new results incomparable with historical results.

### AUCθ fills missing angle bins

The current AUCθ implementation constructs a regular 0–180° grid and forward-fills missing bins, then fills initial missing values with the first observed value.

This means an unmeasured angle can receive a copied accuracy value before trapezoidal integration.

Recommended resolution before publication-quality final runs:

1. define the expected angular coverage explicitly;
2. either reject incomplete series, or integrate only observed support;
3. export a coverage fraction alongside AUCθ;
4. version the metric definition if historical AUC values need to be retained.

The same concern applies to per-class angle heatmaps that fill missing bins for visualization.

### Δθ semantics for merged or multi-angle training sets

The current parser reduces angle ranges to interval centers and infers training rotations from model/test-case names. For merged sets or distributions containing multiple disjoint rotations, a single center may not represent the actual training distribution.

Recommended direction: store structured train/test rotation metadata in scenario records and compute distance from that metadata rather than from model-name strings.

### UBYTE and NPY rotation interpolation differ

The UBYTE path uses PIL rotation semantics while the NPY path uses OpenCV linear interpolation.

Consequently, two datasets nominally rotated by the same angle may not contain pixel-identical transformations.

Before changing this behavior, choose and document one canonical interpolation/border policy, then regenerate datasets under a versioned preprocessing definition.

### Repeated seeds/runs are not first-class experiment dimensions

Some analysis code assumes one effective value per model/test configuration. Future repeated-seed studies should store run/seed identity explicitly rather than relying on filenames or silently overwriting/aggregating duplicate labels.

## Remaining engineering debt

### Large modules

`matrix_analyzer.py` and `handler.py` contain multiple responsibilities. Recommended future split:

```text
analysis/db.py
analysis/metrics.py
analysis/rotation_metrics.py
analysis/reports.py
analysis/exports.py

preprocessing/idx.py
preprocessing/npy.py
preprocessing/rotations.py
preprocessing/scenarios.py
preprocessing/merges.py
```

### Database migrations should be formalized

The current compatibility migration is safer than before, but the project should eventually use an explicit schema version and ordered migrations rather than runtime schema probing spread across modules.

### Hard-coded paths remain in standalone helper scripts

Several research/helper scripts contain local Windows/macOS paths. These do not affect the main CLI but should be converted to CLI arguments or config files before treating the whole repository as portable.

### Dependency strategy

`requirements.txt` resembles a full environment freeze rather than a concise list of direct runtime dependencies. Consider maintaining:

```text
pyproject.toml / requirements.in   # direct dependencies
requirements-lock.txt             # reproducible resolved environment
requirements-dev.txt              # test/lint tooling
```

### Data provenance

The repository includes processed datasets and generated/experimental artifacts. For publication/archive use, document the exact source, license, checksum, preprocessing version, and redistribution status for each included dataset, especially project-specific/third-party data.

## Recommended next phases

### Phase 2 — metric definition and publication validity

- decide missing-angle/AUCθ policy;
- formalize Δθ for merged rotation distributions;
- standardize rotation interpolation and border handling;
- introduce explicit experiment/run/seed identity.

### Phase 3 — architecture

- split large analysis/preprocessing modules;
- move all DB schema handling into one layer;
- replace filename/model-name parsing with structured metadata where practical;
- centralize paths and configuration.

### Phase 4 — test expansion

Raise core coverage from ~41% toward 60–70%, prioritizing:

- AUCθ and coverage;
- scenario metadata validation;
- full DB ingestion/analysis round-trip;
- merged-dataset semantics;
- CLI integration tests;
- repeated-seed behavior;
- failure/rollback paths.

## Current verification commands

```bash
python3 -m compileall -q src main.py tests
python3 -m pytest -q
python3 -m pytest --cov=src --cov-report=term-missing
```

Current audited patch result:

```text
51 passed
compileall clean
core coverage ~41%
UBYTE miniature end-to-end: passed
NPY miniature end-to-end: passed
```
