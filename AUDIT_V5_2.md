# V5.2 scientific integrity and run identity

16 December 2026 · Validation of the uncommitted pipeline working tree

## Release scope

The historical publication panel remains primary. Fixed30 remains supplementary. The corrected efficiency reports use micro accuracy and recorded epoch durations. They support within-dataset descriptive comparisons. No retraining, publication edits, in-place database migrations, source-data changes, commits or pushes occurred.

The project identified by CODEX_HANDOFF is D:\MasterThesis\MasterThesis, origin Fluorky/MasterThesis, branch fix/v5-integrity at 0c4ba716eae822db03029f1db358bcb0486eb936. HEAD omits working V5 code. The existing index includes a PNG and a staged version of the regeneration script with further unstaged edits. Tests and several V5 modules were untracked. Before editing, the working source, tests, configs, entrypoint, project documentation, requirements and coverage configuration were copied to D:\MasterThesis\V52_20261216\before. The sibling SHA256SUMS inventory has SHA-256 `9d8a8f1e54312f99b00bbd1ca9bb2f6884d713477b3e1a96fd65b9351e4112cb`. status.txt and index.patch capture the Git state. All development and tests used isolated copies. Each affected target was checked against the backup before copying back.

## Findings in scope

| Finding | Status | Implementation and evidence |
|---|---|---|
| P0.1 Experiment identity | FIXED | src/analysis/log_ingestor.py 246 onward selects one root, hashes inputs and rejects conflicting bytes before SQLite. Unique configuration within a snapshot plus save/load path and corresponding output case establish the historical linkage. All 58,828 test logs matched. tests/test_v52.py 58–98, 154–201, 229–242 cover copies, conflicting orders, overwrite, missing evidence and isolation. |
| P0.2 Exact joins | FIXED | src/analysis/efficiency.py 12–68, matrix_analyzer.py 1260 onward and plot readers use identical scope and experiment keys. No family fallback. Integrity checks cover CSV hashes, missing keys on both sides, duplicate keys and absolute avg_perf tolerance 1e-12. tests/test_v52.py 99–112, 127–172, 245–262. Zero unmatched or ambiguous historical records. |
| P1.1 Epoch validation | FIXED | log_ingestor.py 80–129 validates sequence, orphan tags, duplicates, finite positive values and total overflow, using math.fsum once. Epoch numbering may begin at 0 or 1. No required maximum epoch count. Invalid runs keep quality but have unavailable timing. tests/test_v52.py 35–51, 154–172, 229–242. Independent Decimal reconstruction matched 76,205 observations. |
| P1.2 Atomic snapshots | FIXED | src/utils/db_handler.py 231 onward and SQLITE_V5_2.md. Validated inventories, schema 52, scoped cascading replacement in one transaction, read-only snapshot reports, no mutable V5.2 timing cache. Trigger-injected failure restored the prior snapshot. Identical repeat, changed input, deletion and stale legacy cache tests passed. Real integrity_check returned ok and foreign_key_check returned zero rows. |
| P1.7 Timing ranking | FIXED | matrix_analyzer.py 685–858. Only eligible models contribute to normalization. Score ties have deterministic secondary keys ending in full model name. All eligible records are exported. Tests 114–125 and 217–227 verify 55 timed models plus an untimed quality leader, invalid parameters, ties, nonfinite denominators and separate minimum and trimmed statistics. Every historical average-efficiency rank matched an independent reconstruction. |

Status covers the supported V5.2 ingestion and report commands. The source logs contain no explicit run_id or checkpoint_id for any of the 1,372 models. Those columns remain NULL. The recorded training save path and all evaluation load paths agree, with consistent output paths and no conflicting training artifact in the selected panel. This verifies archive-level correspondence. It cannot prove the identity of checkpoint bytes or rule out an undocumented overwrite before archiving. A change in that evidentiary standard would require new source records. Ambiguous future runs must be separated before import.

## Historical regression

Source root D:\MasterThesisLogsAll\MasterThesisLogsAll. The new isolated database is D:\MasterThesis\V52_20261216\validation\panel.db. Its source inventory contains 58,828 matrices, 58,828 evaluation logs, 1,372 training logs and zero Ryzen paths. Each model has one matching training artifact. The 16 matrix-free MNIST directories create no evaluations. V5.2 accepts all 1,372 historical timings.

| Dataset | Pairs | Eligible | Epochs | Recorded seconds | Old misses | Old top ten retained |
|---|---:|---:|---:|---:|---:|---:|
| MNIST | 14,792 | 344 | 19,615 | 2,582,760.1 | 4,921 | 7 |
| LEGO | 14,792 | 344 | 23,239 | 1,739,379.8 | 6,371 | 8 |
| GTSRB | 14,792 | 344 | 17,336 | 1,192,032.9 | 4,566 | 8 |
| GTSRB_RGB | 14,452 | 340 | 16,015 | 789,567.9 | 4,247 | 8 |
| Total | 58,828 | 1,372 | 76,205 | 6,303,740.7 | 20,105 | 31 |

**Timing.** Independently extracted decimal seconds from each archived log, replayed the old +2 offset against the old ranking_per_time.csv and compared all corrected denominators within 1e-9 seconds. Reconstructed quality means from the independently regenerated pairs and checked old ranking_quality.csv at 1e-12. Verified all per-model efficiencies at 1e-12 and the full exported order by descending avg/time, descending minimum/time and ascending name. The first verification compared sorted join keys to rank order. That check was corrected to read the ordered CSV directly. No ranking changes were needed.

LEGO now leads with VGG19 linear rotated-240 in place of VGG19 log rotated-330-360. GTSRB now leads with CyVGG19 linear rotated-240-270 in place of CyVGG19 log rotated-300-330. MNIST retains CyVGG19 linear rotated-315 and RGB retains CyVGG19 log rotated-120-150. These are configuration-level leaders. Durations do not measure verified wall-clock time, GPU throughput or hardware-adjusted efficiency.

**Quality.** Ran the unchanged publication generator from raw NPY files with an input hashing wrapper. Checked every stored pair against its independently loaded micro ratio. All 80 CSV files matched results/publication_v4 by family, transform, model and delta as applicable, with unique keys, identical fields and absolute numeric tolerance 1e-12. Recomputed endpoint-half-weighted angular means, minimum bin means and population SD from complete curves. Historical, matched and supplementary complete counts respectively were 320/320/96 for each of MNIST, LEGO and GTSRB and 316/312/96 for RGB. All 2,932 records agreed. The unequal RGB historical panels remain disclosed in V5.1. No changes were made to angular binning, missingness or model selection.

## Conflict disposition

The separate file results52/conflicts.csv records relative paths, both hashes, timing values and decisions for 341 overlapping training names. GTSRB has 172 byte-identical copies. RGB has 168 conflicting totals and one unavailable counterpart (VGG19 log upright). The publication reports include only primary roots by explicit policy. No cross-panel deduplication or arbitrary winner selection occurred. Identical copies inside a selected panel are represented once with all source paths retained. Conflicting copies inside one panel abort even when replacement is requested. This report does not infer a GPU model from a folder name.

## Tests and measurement

Nineteen initial failing cases were run before implementation (red.log). The final suite retained all 166 original tests unchanged and added 30 cases. The full run and the existing scoped coverage run each passed on both systems.

| Runtime | Full suite | Scoped statements | All statements | Branches only | Combined |
|---|---:|---:|---:|---:|---:|
| Windows Python 3.12.10 | 196 passed, 17.78 s | 1757/1855, 94.72% | 2703/5544, 48.76% | 788/1848, 42.64% | 47.23% |
| Native WSL Python 3.12.3 | 196 passed, 10.49 s | 1757/1855, 94.72% | 2703/5544, 48.76% | 788/1848, 42.64% | 47.23% |

The isolated WSL environment emitted 188 Matplotlib/pyparsing deprecation warnings. Test commands were `python -X utf8 -m pytest --cov=src --cov-report=term -q` and `python -X utf8 -m coverage run --rcfile=full.ini -m pytest -q`, followed by `python -m coverage json --rcfile=full.ini --include="src/*,main.py"`. Temporary full.ini uses source = ., branch = True, exclude_lines = (?!) and precision = 4. Full measurement includes every production Python statement and main.py with zero excluded lines. Existing .coveragerc was unchanged. Coverage measures execution, not numerical validity.

| Changed module | Statements | Branches |
|---|---:|---:|
| analysis/efficiency.py | 94.23% | 83.33% |
| analysis/log_ingestor.py | 96.12% | 89.29% |
| analysis/matrix_analyzer.py | 89.33% | 80.65% |
| utils/db_handler.py | 100.00% | 97.50% |
| cli.py | 44.12% | 15.00% |
| analysis/family_aggregator.py | 27.44% | 15.00% |
| scripts/plot_avgperf_bar.py | 16.24% | 11.76% |
| scripts/plot_delta_log_minus_linear.py | 26.60% | 21.43% |
| scripts/plot_perf_vs_time_scatter.py | 80.00% | 70.00% |
| scripts/plot_perf_vs_time_scatter_multi.py | 22.39% | 9.09% |

## Outputs and compatibility

Under D:\MasterThesis\V52_20261216, results52 contains four per-dataset validation summaries, four quality versus recorded cost plots (minutes on a logarithmic axis), all eligible rankings and manifest-backed source inventories. The global MANIFEST.json identifies output and source hashes. validation contains fresh publication CSVs and figures, raw pair tables and matrix hashes. Windows and Linux test logs and coverage JSON are siblings of these directories.

The supported CLI reads inputs directly without synchronizing mutable local copies. The legacy matrix-analyzer CLI remains available for quality only. Prior low-level V5 CRUD and analyzer compatibility APIs are retained for their existing tests and are unsuitable for scientific timing claims. Legacy summary files cannot establish experiment identity. The delta plot therefore omits unverified efficiency from such files. Use the V5.2 directory input for verified log versus linear efficiency. Unrelated learning-curve, Optuna, preprocessing and broader V6 refactoring work remains outside this release.

## Proposed commits, pending review

1. Preserve the existing V5 baseline separately after reviewing the pre-existing staged and untracked files.
2. Add strict epoch parsing, explicit panel selection and transactional schema 52 with ingestion and rollback tests.
3. Add exact report joins, ranking semantics, CLI and plotting consumers with cohort and integration tests.
4. Document migration, scientific evidence, conflict disposition and artifact checksums. Keep large generated outputs and databases outside Git.
