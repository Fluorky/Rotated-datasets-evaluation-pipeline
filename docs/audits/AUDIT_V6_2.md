# V6.2 candidate — independent engineering audit

## Baseline and scope

Baseline: exact 125-file `pipeline_v61_source.zip` with V6.1 historical
publication. The archived derivation fingerprint was independently rebuilt from
normalized source bytes and the environment recorded by the producer, and
matched the V6.1 manifest. All source edits were made in a temporary local
repository, not in the user's Git working tree or raw archive.

Application services and workspace configuration are independent of Typer.
Explicit root/DB/snapshot/output parameters remain mandatory in scoped commands.
Legacy matrix export and scenario paths now accept explicit overrides. No
scientific formulas or historical inventory/schema changes were made.

## Validation

Linux CPython 3.13.5; NumPy 2.3.5, pandas 2.2.3, matplotlib 3.10.8,
OpenCV 4.13.0.92, SciPy 1.17.0, Typer 0.26.3, pytest 9.0.2,
coverage 7.13.3, Pillow 12.3.0. These are the sandbox versions, not a
reinstallation of the repository's Windows dependency pins.

- 410 tests: 368 preserved plus 42 new application/CLI cases.
- Full coverage includes every production statement and branch in `src/` and
  `main.py` with zero excluded statements. See evidence/final-coverage.json.
- Scoped CI statement coverage retains the existing 90% gate; no new omissions.
- New tests include real legacy matrix/heatmap/learning curve CLI runs outside
  the repository, immutable configuration precedence, invalid paths and empty
  logs, optuna dispatch, actual scoped ingestion, immutable report verification,
  real synthetic publication through the new CLI, repeat output rejection,
  verbose stderr behavior, and portable image tools.
- The original publication integration suite exercises 2304 synthetic matrices
  and 96 runs, and the new CLI test repeats it and checks pairs, learning curves
  and all 20 angular CSVs byte-for-byte.

## Historical regression

The new publication verification command accepted all 230 archived V6.1
artifacts and database snapshots. Using the archived V6.1 database and raw
pair exports, independently reran the existing numerical report paths for
all four datasets: 24 timing/inventory CSVs byte-identical and 80 angular CSVs
numerically equivalent (maximum absolute error 0). Historical SQLite file
SHA-256 was unchanged by the replay. The evidence script deliberately reuses
archived pair and epoch evidence; this is not a new raw NPY/log ingestion run.
No claim is made of independent regeneration of the other 52 CSV exports
or plots from raw historical files. Windows tests and full raw regeneration
remain acceptance gates on the user's computer.

## Limitations

The full statement target of 75% remains unmet. Legacy reporting and plot
scripts retain coverage gaps. The application log uses standard logging and
stderr debug output, but existing progress prints remain for compatibility.
The scoped coverage invocation can expose SQLite ResourceWarnings already
present in the V6.1 test baseline; they are not silenced. Connection ownership
in legacy code/tests requires further audit. Cross-report legacy operations
are not one atomic DB/filesystem transaction. The new source module entry
point does not establish a tested installable distribution; package resources
and wheel validation remain pending. No performance claim is made. Historical
checkpoint binary identity, semantic class mapping, and timer boundaries
remain unverified. No new training was performed.

## Final measured evidence

| Measure | Result |
|---|---:|
| Full regression suite | 410 passed, 5 warnings |
| Full statement coverage | 4548/6242 = 72.86% |
| Full branch coverage | 1395/2126 = 65.62% |
| Combined coverage | 71.02% |
| Existing scoped statement gate | 93.94% (410 passed, 13 warnings) |
| Workspace config combined coverage | 100.00% |
| Application services combined coverage | 97.80% |
| CLI combined coverage | 97.47% |
