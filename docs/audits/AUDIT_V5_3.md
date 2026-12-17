# V5.3 scientific metrics integrity

## Baseline and scope

16 December 2026. Branch fix/v5-integrity at 0c4ba716eae822db03029f1db358bcb0486eb936 had staged, unstaged and untracked work. The working tree supplied the baseline, including V5.2. The external V53_20261216 directory holds status, index.patch, before/ and SHA256SUMS (manifest SHA256 cc2718fbdf4fc41d11ada9af3afb18bdc54b1536232852f7d4a40b20a36e073b). Source hashes agreed with the V5.2 inventory. Baseline WSL passed 196 tests. The initial regression suite produced 21 failures before implementation, including missing interfaces. See red.log. No training, optimization, production database changes or historical result replacement.

## Findings and changes

- P1.3 fixed in src/analysis/epoch_metrics.py, learning_curves.py, optuna_analyzer.py and log_ingestor.py. Joining by position could turn validation counts into fictitious training accuracy. Epoch and role now determine ownership. Counts retain integer precision. Explicit percentages use a half-unit tolerance at displayed precision against exact ratios. Bare accuracy values are fractions. Conflicting evidence and ambiguous restarts fail. Missing observations remain missing. V5.2 database compatibility fields retain their original units.
- P1.4 fixed in src/analysis/geometry.py, learning_matrix.py and src/scripts/heatmaps_and_plots_generator.py. Matrix position previously changed the inferred geometry under permutation. Both labelled axes now define the categorical plot. The separate descriptive pair mean uses fixed angles only, including 30 degrees for 330 versus 0. Range and merged scenarios remain visible. Rectangular axes are allowed. Duplicate labels, missing cells and shape errors invalidate input.
- P1.5 fixed in src/analysis/comparisons.py and src/scripts/plot_delta_log_minus_linear.py and related readers. Substring collisions could reverse family comparisons. Exact architecture and transform tokens separate cyclic variants. Ambiguous selections fail. Missing operands yield no difference. Mean, median and trimmed statistics cannot be substituted for each other.
- P1.6 fixed in src/analysis/rotation_metrics.py, angular_csv.py, matrix_analyzer.py and angular plot consumers. Endpoint checks and pooling incomplete models could manufacture valid curves. Require the declared grid from 0 through 180 degrees inclusive (publication step 15). No imputation. A scenario micro accuracy is diagonal sum divided by total support. Per-class recall divides the diagonal cell by true-class support. Unsupported classes are unavailable. Macro recall averages supported classes. Average scenario ratios within each bin without pooling counts. For each complete model integrate bin means by trapezoids and divide by 180, take the smallest bin mean and compute population SD. Then average model statistics within the family. For opposing curves [0,1,1] and [1,1,0] on a declared 90-degree grid the mean worst is 0 while the pooled minimum is 0.5. A family curve alone cannot recover model minima or SD. Legacy inspection helpers may expose observed columns or a three-point convention. Use explicit steps for scientific results. The forensic comparator remains frozen.
- P1.8 fixed in src/analysis/comparisons.py and the three Optuna comparison entry points. Family summaries are descriptive only. A paired difference requires a declared run, a pinned publication snapshot, exact configuration, upright training and identical normalized test panels. See README for the evidence contract. A digest binds bytes but cannot certify a declaration's truth.

## Historical regression

Fresh outputs under V53_20261216 used MasterThesisLogsAll/MasterThesisLogsAll. Main results retain historical broad-scenario midpoints and ties-to-even binning. Matched panels are diagnostic and Fixed30 supplementary.

| Dataset | Matrices | Models | Epochs | Recorded seconds | Complete historical / matched / Fixed30 |
|---|---:|---:|---:|---:|---:|
| MNIST |14792|344|19615|2582760.1|320 / 320 / 96|
| LEGO |14792|344|23239|1739379.8|320 / 320 / 96|
| GTSRB |14792|344|17336|1192032.9|320 / 320 / 96|
| GTSRB_RGB |14452|340|16015|789567.9|316 / 312 / 96|

Raw replay confirmed 58828 matrices, 1372 matched models, 76205 positive durations and 6303740.7 recorded seconds. The rigid parser missed 20105 observations. Totals describe logged epochs only. No ambiguous quality/timing matches were observed. Checkpoint byte identity remains unproven. Fresh SQLite integrity and foreign key checks passed. Quality and per-time ranking CSVs matched V5.2 byte for byte. The fresh ingest preceded the final percentage checks. Final parser validation replayed the logs separately. All 80 publication CSVs agreed with V4 by stable keys within 1e-12. Independent integration, minimum and population SD checks agreed for 2932 complete records across protocols.

All 58828 logged test ratios matched matrix counts and supports. None of the 76205 training epochs supplied training accuracy. MNIST epoch 0 has train loss 0.983098, validation loss 0.5431 and validation accuracy 5004/6000 = 0.834. See logs53/MNIST/mnist.csv and mnist.png. Checked 32 matrices and generated 42 and 43 scenario RGB examples. See logs53/heatmap42 and heatmap43.

Of 40 archived Optuna runs, 36 had equal panels. Four GTSRB_RGB runs (VGG19 and ResNet56, each linear and log) had 43 versus 42 scenarios despite 13 bins on both sides. The differing scenario was merged_range_180_360_plus_non_rotated. See opt53/panel_check.csv. All 40 lack verified declarations. Zero historical paired effects are reported. Positive pairing was tested synthetically. These data cannot establish an optimization benefit.

## Verification and limits

tests/test_v53.py covers epoch conflicts, units, missing roles, permutations, geometry, incomplete grids, aggregation, identity and pairing including property loops. The final extension reproduced 11 failing tests before correction, including missing validation interfaces. All original 196 tests remain intact. Windows Python 3.12.10 and Linux WSL Python 3.12.3 each passed 242 tests (20.89 and 15.63 seconds, 188 Linux warnings). Legacy scoped coverage was 2120/2269 (93.43%). With branch measurement enabled, source root ., exclude_lines set to (?!) and JSON restricted to src/* and main.py, both runs measured 2961/5085 statements (58.23%), 903/1666 branches (54.20%), combined 57.24%, zero exclusions. The suggested 65% statement target remains unmet.

| Module | Statements | Branches |
|---|---:|---:|
| rotation_metrics |97.75%|95.95%|
| matrix_analyzer |89.52%|81.20%|
| epoch_metrics |89.61%|84.09%|
| angular_csv |88.04%|78.00%|
| geometry |90.48%|81.82%|
| comparisons |84.92%|66.67%|
| learning_matrix |84.62%|63.89%|
| learning_curves |54.37%|20.00%|
| optuna_analyzer |77.45%|50.00%|
| plot_delta_log_minus_linear |41.67%|45.45%|

See coverage_modules.csv and platform JSON for all modules and exact uncovered lines. Remaining gaps include end-to-end CLI selection, legacy input rejection branches and plot generation. Historical checks outside pytest do not contribute to coverage.

## Final status and evidence

- P1.3 FIXED. Both baseline parsers produced 76110 unsupported training values each. [Epoch changes](../methodology/NUMERIC_CHANGES.md).
- P1.4 FIXED for declared axes. All 32 tables regenerated. The compatibility generate API retains the train-row convention for blank legacy corners. Strict readers and CLI require a marker or explicit confirmation.
- P1.5 FIXED for scoped inputs. Verified training populations across 16 family/dataset combinations. External CSV population declarations remain a trust boundary.
- P1.6 FIXED. See [definitions](../methodology/METRIC_DEFINITIONS.md) and [historical checks](../methodology/HISTORICAL_REGRESSION.md).
- P1.8 FIXED for comparison gating. Historical paired inference BLOCKED. The metadata contract cannot independently establish optimizer settings or checkpoint bytes.
- Macro and per-class numeric validation FIXED. Semantic class mapping BLOCKED. See [producer and replay evidence](../methodology/MACRO_VALIDATION.md).
- Full coverage target PARTIAL. Scientific validation depends on independent checks and provenance.

## Suggested commits

1. Share epoch parsing and correct learning exports with role and unit regressions.
2. Enforce labelled geometry, class validation and model-first grid metrics with regression fixtures.
3. Validate transform cohorts and gate Optuna pairing with identity and panel tests.
4. Document definitions, historical evidence and residual limitations.

Split shared test files by topic when staging. Preserve earlier user changes separately. No commits or pushes were made.
