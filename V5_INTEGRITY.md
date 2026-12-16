# V5 — Metric consistency and data integrity

## Scope and compatibility

This update is based on `audited-v4-delta-fix`. It is a correctness update, not a retraining or a change to the publication's historical midpoint protocol. Fixed30 remains an additional sensitivity analysis. Historical midpoint is a **scenario representative angle**, not the per-image rotation distance for merged or mixed distributions; the old convention for upright-containing merged fixed presets is retained for numerical compatibility. Some merged fixed presets have no representative angle and are excluded from angular metrics. Full-grid metrics require actual observations in every declared bin; `NaN`/blank means unavailable, not zero.

| Area | V5 behavior |
|---|---|
| Shared angular metrics | `src/analysis/rotation_metrics.py` handles scenario names, split, representative angle, circular delta, binning, complete-grid normalized AUC, minimum bin mean and population SD. `theta_step` must divide 180 for Δθ. |
| Historical scenario validation | Real model suffix and persisted train prefix must agree. Known scenario names and angles are checked; repeated separators and normalized duplicate pairs are rejected. Test-only legacy records can still use the model name. |
| Raw confusion matrices | `confusion_validation.py` rejects empty, nonsquare, nonreal, negative, fractional or nonfinite counts, and zero support. Integer-valued floating arrays remain supported. An import also checks consistent matrix shape. It cannot certify labels or sample identity from a count matrix alone. |
| Optuna | Three comparison scripts share the same metrics and no longer fill missing bins or extrapolate endpoints. Explicit `%` is always percentage; without `%` accuracy must be a fraction in [0,1]. Malformed/mixed/duplicate test records fail instead of being silently merged. A family curve alone cannot provide scenario-weighted average or mean per-model minimum. |
| Figures | Legacy curve loaders preserve missing values, no forward/back-fill, endpoint extrapolation or cross-curve resampling. Use freshly generated CSVs; V5 cannot determine whether an arbitrary old CSV already contains imputed values. Long-format inputs should explicitly list missing bins with blank accuracy. |
| Scenario gap | Replaced `train_test_gap.csv` by `scenario_gap.csv` (`avg_same_scenario`, `avg_other_scenario`). A same-scenario test must have the same normalized name as training. Other scenarios are not necessarily distributional OOD; unknown training labels are excluded. |
| Per-class absolute angles | `by_test` now covers the full circle `[0,360)` instead of clamping values above 180 to one bin; `by_delta` remains `[0,180]`. |
| GTSRB RGB config | Corrected 44 `non_rotrotated` occurrences. All four repository configs match the four supplied training JSONs semantically. Reused/generated scenario configs are validated. |
| DB | Explicit dataset is required. Validate source before changing evaluation rows. Import refreshes the scoped snapshot in one transaction. If a smaller snapshot omits existing pairs, default `--no-clear` fails; use `--clear` only for intentional replacement. Other dataset/metric scopes remain untouched. Unscoped legacy micro data is only used as fallback when no scoped micro rows exist; never merged with scoped data or macro data. |
| Exports | Main/per-class reports are staged, with old directories retained under `.previous-*`; failure during generation preserves the old directory. New main/publication manifests describe the protocol. DB commit and report-directory publication are separate operations; if report generation fails, rerun it before using the reports. |
| Publication | Integrated `src/scripts/regenerate_rotation_results.py`. Same historical/matched/Fixed30 CSV layout, no source modification, refuses nonempty output directory. |

## Run (Windows PowerShell, from repository root)

```powershell
python -m compileall -q src main.py tests
python -m pytest --cov=src --cov-report=term-missing --cov-fail-under=90 -q
python main.py --help
```

Back up a local SQLite database before migration/import. To analyze the complete selected source snapshot without allowing accidental removal of old pairs:

```powershell
python main.py matrix-analyzer --cm-root "D:\MasterThesisLogsAll\MasterThesisLogsAll\json_GTSRB_RGB\confusion_matrices" --db "results\db\evaluation_v5.db" --dataset GTSRB_RGB --metric micro --theta-step 15
```

The `--clear` switch now authorizes removal of obsolete pairs **only** after successful validation of the incoming snapshot. It never clears other scopes. Prefer a fresh database for forensic/publication analysis. A fresh database does not contain training time logs, so time-aware reports require separately ingested timing data. No timing claims are validated by V5.

To regenerate publication results, choose a **new output directory**:

```powershell
python -m src.scripts.regenerate_rotation_results --cm-root "D:\MasterThesisLogsAll\MasterThesisLogsAll\json_GTSRB_RGB\confusion_matrices" --dataset GTSRB_RGB --out "results\publication_v5\GTSRB_RGB"
```

A previous standalone copy of `regenerate_rotation_results.py` is superseded by this integrated version; archive it outside the repository before applying the patch if the file already exists.

## Validation performed

- Linux, Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, matplotlib 3.10.8, SQLite 3.46.1.
- 166 tests passed, including 49 additional test cases; scoped CI coverage 94.74%, gate 90%. The existing `.coveragerc` excludes scripts and several modules, so this is not whole-repository coverage.
- Actual GTSRB RGB `raw_pairs.csv` (14,452 pairs) passed validation and regenerated all 20 numeric CSV files to tolerance `1e-12` against the user's V4 archive. This tests the real archived pair metadata and accuracies, not raw NPY bytes.
- Recomputed 2,932 complete per-model metric rows from exported curves across four datasets and three protocols. Compared against the supplied V4 model metric CSVs to `1e-12`.
- Synthetic NPY end-to-end fixed-angle panel (1,152 matrices) and SQLite rollback, malformed matrices, stale exports, scenario parsing and Optuna regression tests passed.
- Historical GTSRB RGB: all four cyclic family/transform groups have 43×43 pairs; all four baseline groups have 42×42, missing `merged_range_180_360_plus_non_rotated` on both axes. The corrected configuration and missing scenario match, but the reason for the missing experiments is not established.

## Remaining limits / follow-up

V5 does not validate all original 58,828 NPY files independently here (only their exported metrics/curves and the available GTSRB RGB pair export). User-side Windows/Python 3.12 verification remains required. Actual Optuna archives were not available; the stricter parser was tested with synthetic records. Previously generated figures and externally supplied family summaries must be regenerated/verified, not reused blindly. No automatic migration of historical names or fabricated missing pairs. No training, dataset rotation algorithm, timing protocol or publication estimator change. Broad CLI/refactoring/whole-tree coverage, dataset-label integrity, timing and statistical uncertainty remain separate follow-up work.
