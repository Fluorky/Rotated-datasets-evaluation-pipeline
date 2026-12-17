# Historical reproduction (V5.4-rc1)

Use a new output directory outside the source archive. The command creates a new SQLite database inside that directory; schema 52 databases are never migrated in place. Keep the historical archive read-only and quiescent while running.

```powershell
python -m pytest -q
python -m src.scripts.reproduce_publication run --root "D:\MasterThesisLogsAll\MasterThesisLogsAll" --out "D:\MasterThesis\publication_v54_rc1"
python -m src.scripts.reproduce_publication verify --out "D:\MasterThesis\publication_v54_rc1"
```

Under WSL use `/mnt/d/...` paths. The expected historical panel is `configs/historical_panel_v53.json`. It freezes exactly the archived V5.3 model/test pairs and dimensions. A different panel must supply an explicit expected configuration (`--expected-panel`); the generic inventory does not assume fixed historical counts. The command never includes Ryzen folders implicitly. Optional `--datasets MNIST` runs one dataset only.

The output root contains `panel.sqlite`, copied expected panel, `MANIFEST.json` and one directory per dataset: `raw_pairs.csv`, `per_class_counts.csv`, `per_class_angles.csv`, `macro_model_avg.csv`, `learning_curves.csv`, heatmap CSVs, `angular/`, `timing/`, `availability.json` and a cost scatter where timing is eligible. `per_class_angles.csv` uses observed scenario means, with explicit counts and blank unsupported bins. Class indices are not semantic class names. Angular outputs preserve historical midpoint (primary), matched (diagnostic) and Fixed30 (supplementary). Timing is the sum of recorded epoch seconds, not independently verified wall-clock time. No retraining occurs.

The manifest hashes the exact tree of managed artifacts. A verified manifest is not a cryptographic signature or proof of historical checkpoint identity. Snapshot IDs change from V5.3 because schema/derivation and panel provenance are now bound. Compare metrics by stable dataset/model/scenario/metric keys rather than requiring identical snapshot IDs or image bytes.

A failed run leaves the requested output unpublished. Do not write into the staged output while the command is executing. Existing output directories are rejected; choose a fresh destination. Older entry points remain available for diagnostics, with their documented limitations. The primary command does not run Optuna or render every optional legacy plot.
