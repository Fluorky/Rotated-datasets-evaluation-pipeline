# Rotated Datasets Evaluation Pipeline

## V7.0 stable local research framework

See the [documentation index](docs/README.md) for audits, methodology, architecture,
engineering notes and release records. Historical documents retain their original scope.

Install locally from a built wheel or use `python -m pip install -e .` in a
separate virtual environment with `requirements.txt` constraints. Use Python 3.12
for the validated pinned environment: NumPy 2.0.2 has no Python 3.13 wheel.
Python 3.13 is a package target with compatible dependencies, not the pinned
historical environment. See
[V7 release notes and acceptance evidence](docs/releases/V7_RELEASE.md) and the
[validation procedure](docs/releases/V7_RELEASE_CANDIDATE.md). No PyPI publication is required.
Historical dependency pins are retained for provenance, not recommended for
new installations.

## V6.5 local packaging and portability

Install locally with `python -m pip install -e .` and use `rdep --help`.
Build a wheel and sdist using `python -m build`; no PyPI publication is
required or configured. See [local packaging and portability](docs/engineering/V6_5_PACKAGING.md)
for workspace templates, dependency constraints and clean-install validation.
The package targets Python 3.12 and 3.13.

## V6.4 performance engineering

See [performance methods and benchmarks](docs/engineering/V6_4_PERFORMANCE.md). The publication
verifier and pipeline reuse bounded pure parsing results and the canonical
SQLite digest encoder without weakening verification. Run
`python tools/benchmark_publication.py --help` for isolated timed trials.

## V6.3 quality engineering

See [quality contracts and regression tools](docs/engineering/V6_3_QUALITY.md). The seeded property
tests are part of the ordinary test suite. Run `python tools/quality_mutations.py
--out mutation-results.json` for the curated mutation gate, and
`python tools/compare_publications.py --help` for exact read-only publication
regression. The V6.2 production implementation is unchanged.

## V6.2 application architecture

The CLI delegates to typed application services. Use `--workspace` or `--config`
for portable default paths, and `python -m src publication-run` / `publication-verify`
for the verified publication workflow. See [application architecture](docs/architecture/V6_2_APPLICATION.md)
and [workspace example](workspace.example.toml). The historical protocol and SQLite schema
remain unchanged. V7 requires Python 3.12 or 3.13; pinned CI targets Python 3.12.


## V6.1 modular analysis architecture

The matrix analyzer now delegates to domain, ranking, repository, ingestion and reporting modules. Existing CLI commands and compatibility imports remain available. See [architecture and acceptance boundaries](docs/architecture/V6_1_ARCHITECTURE.md). The scientific protocol and SQLite schema remain unchanged.


## V5.3 scientific exports

Read [metric definitions](docs/methodology/METRIC_DEFINITIONS.md), [historical regression](docs/methodology/HISTORICAL_REGRESSION.md), [class validation](docs/methodology/MACRO_VALIDATION.md) and [numerical changes](docs/methodology/NUMERIC_CHANGES.md). Run Windows Python with -X utf8. New matrices mark the top-left cell train/test. Use --legacy-train-rows for a blank corner only after confirming the orientation. The Python generate compatibility API assumes training rows for legacy callers. For strict input set legacy_train_rows=False. For transform plots prefer a verified report directory. Summary CSV comparisons require matching dataset, metric micro, protocol historical_midpoint, population identifier, unit fraction and aggregation mean_of_model_metrics.

Use fresh output directories. Learning curves and new accuracy matrix CSVs use fractions. Training accuracy can be absent. For historical percentage matrices explicitly select percent in the command below. Scenario heatmaps and fixed-angle pair means answer different questions.

```sh
python -m src.scripts.heatmaps_and_plots_generator matrix.csv fresh_output --unit fraction
```

Publication curves use the historical broad panel and a 15-degree step. Matched panels are diagnostic and Fixed30 is supplementary. See [V5.3 validation](docs/audits/AUDIT_V5_3.md) for eligibility and metric definitions.

Paired Optuna comparisons require a trusted sibling <run>.protocol.json with dataset, arch, transform, metric "micro", protocol "historical_midpoint", step 15, aggregation "scenario_mean", baseline_snapshot and sha256 of the log. Supply the corresponding V5.2 database and snapshot. Only use declarations backed by experiment records. Undocumented historical runs remain legacy/unverified. Family averages are descriptive.

This repository contains a research artifact for generating rotated image dataset variants and evaluating CNN/CyCNN models across rotation-based train-test scenarios.

It supports dataset preparation, fixed-angle and angle-range rotations, train/test scenario generation, log ingestion, confusion-matrix analysis, ranking generation, and result visualization.

## Overview

The project focuses on evaluating how image classification models behave under rotation-based data transformations.

The repository supports the following workflow:

1. Prepare image datasets.
2. Generate fixed-angle and angle-range rotated variants.
3. Build train/test scenario configurations.
4. Ingest and validate experiment logs.
5. Analyze confusion matrices and evaluation results.
6. Generate heatmaps, learning curves, rankings, and model summaries.

The code is intended for experiments involving standard CNN models and rotation-aware or rotation-related architectures such as CyCNN variants.

## What this repository contains

- Dataset preparation utilities for MNIST, GTSRB, GTSRB_RGB, and LEGO-like datasets.
- Rotation pipeline for fixed-angle and angle-range dataset variants.
- Train/test scenario generation for rotated and merged datasets.
- Experiment log ingestion and validation.
- SQLite-based storage of experiment metadata and results.
- Confusion matrix analysis.
- Accuracy heatmap generation.
- Learning curve generation.
- Optuna experiment analysis.
- Best-model ranking and summary generation.
- Core tests for result logic, parser behavior, dataset conversion, and pipeline safety.

## Repository structure

```text
.
├── .github/workflows/          # GitHub Actions CI
├── configs/
│   └── scenarios/              # Train/test scenario JSON files
├── dataset/                    # Dataset files and generated dataset variants
├── results/                    # Logs, databases, plots, heatmaps, and summaries
├── src/
│   ├── analysis/               # Result analysis, log ingestion, matrices, plots
│   ├── datasets/               # Dataset preparation utilities
│   ├── pipelines/              # Dataset rotation and scenario-generation pipeline
│   ├── scripts/                # Additional plotting/export scripts
│   └── utils/                  # Shared helpers
├── tests/                      # Core tests for result logic and pipeline safety
├── main.py                     # CLI entrypoint wrapper
├── requirements.txt            # Runtime dependencies
├── requirements-dev.txt        # Test/development dependencies
├── CITATION.cff                # Machine-readable citation metadata
├── LICENSE
└── README.md
```

## Supported datasets

The repository was designed around experiments on:

- MNIST
- GTSRB
- GTSRB_RGB
- LEGO-like image datasets

Some datasets or derived files may be included directly in the repository, while others may need to be downloaded or prepared separately depending on the experiment.

## Dataset variants

The rotation pipeline can generate multiple types of dataset variants, including:

- non-rotated baseline datasets
- fixed-angle rotations, for example 30°, 45°, 60°, etc.
- angle-range rotations, for example 0–30°, 30–60°, etc.
- merged datasets combining multiple fixed-angle or angle-range variants
- train/test scenario JSON files used for systematic evaluation

Example generated variants may include names such as:

```text
rotated-30
rotated-45
rotated-0-30
merged_fixed_30
merged_fixed_45
merged_range_full_0_360
merged_range_full_0_360_plus_non_rotated
```

## Installation

Python 3.12 is recommended for the current public artifact and CI configuration.

Clone the repository:

```bash
git clone https://github.com/Fluorky/Rotated-datasets-evaluation-pipeline.git
cd Rotated-datasets-evaluation-pipeline
```

Optionally create a virtual environment. On Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For development and tests:

```bash
pip install -r requirements-dev.txt
```

If you use GPU-based model training or evaluation, make sure that your PyTorch installation matches your CUDA version.

## Usage

The repository exposes a Typer-based CLI. The recommended entrypoint is:

```bash
python main.py --help
```

You can also run the CLI module directly:

```bash
python -m src.cli --help
```

### Analyze logs and generate heatmaps

```bash
python main.py analyze \
  --dataset MNIST \
  --logs-dir results/log_files_from_slave/logs \
  --output-dir results/heatmaps
```

### V5.2 experiment ingestion and efficiency reports

Run from the repository root. Supply the parent of the json_* directories, an explicit panel and a new database. The source must stay unchanged during ingestion. The command prints a snapshot digest. Each export needs a fresh output directory.

```bash
python main.py ingest --root /mnt/d/MasterThesisLogsAll/MasterThesisLogsAll --panel publication --dataset GTSRB_RGB --metric micro --db panel52.db
python main.py efficiency --db panel52.db --snapshot "<returned-digest>" --out reports52/GTSRB_RGB/micro --top-n 50 --alpha 0.70
python -m src.scripts.plot_perf_vs_time_scatter reports52/GTSRB_RGB/micro reports52/GTSRB_RGB/cost.png GTSRB_RGB
```

On Windows use the native archive root, for example `D:\MasterThesisLogsAll\MasterThesisLogsAll`. Select `ryzen` separately. The former WSL synchronization options are retired. Read [SQLite migration](docs/architecture/SQLITE_V5_2.md) before using `--replace`. Preserve the existing V5 database. The matrix-analyzer CLI now runs quality-only with a separate database. Use the commands above for all efficiency claims.

An eligible configuration needs one unambiguous training artifact, valid consecutive epochs, one positive finite duration per epoch, matching training save and evaluation load paths and consistent output identity for every matrix. Unknown timing leaves quality available. The archive establishes path-level linkage only. A log hash does not verify checkpoint contents.

- `time_s` is the sum of recorded epoch seconds. Hardware, overhead and GPU synchronization require independent evidence.
- `avg_perf` is the arithmetic mean of scenario accuracies divided by time_s. `min_scenario_perf` uses the minimum scenario and `trimmed_mean_perf` trims floor(0.1 × n) values at each end.
- Both balanced scores normalize within the eligible cohort. The mixed score combines mean accuracy and avg_perf. The per-time score combines avg_perf and trimmed_mean_perf. Alpha in [0,1] weights the first component. CSVs include all eligible rows and top_n limits display only.
- Plot loaders validate manifest digests, exact experiment keys and avg_perf with absolute tolerance 1e-12. For plot_delta_log_minus_linear, supply a V5.2 report directory for verified efficiency or a legacy summary for quality only.

See [V5.2 validation](docs/audits/AUDIT_V5_2.md). Historical midpoint remains the primary publication protocol and Fixed30 remains supplementary.

### Check training and test logs

```bash
python main.py check-logs \
  --train "<path-to-training-logs>" \
  --test "<path-to-test-logs>"
```

### Analyze confusion matrices

```bash
python main.py matrix-analyzer \
  --cm-root "<path-to-confusion-matrix-root>" \
  --db results/db/experiment_logs.db \
  --dataset MNIST \
  --metric micro
```

Useful optional flags:

```bash
--metric micro
--metric macro
--theta-step 15
--alpha 0.70
--top-n 50
--per-class-angles
--by-delta
--clear
```

### V5 integrity and publication regeneration

See [V5_INTEGRITY.md](docs/engineering/V5_INTEGRITY.md) for the numerical protocol, snapshot import safety, output compatibility and migration instructions. `--clear` permits intentional replacement by a smaller source snapshot; without it, missing stored pairs cause an error. Invalid/empty input never clears existing evaluation data. Use a fresh database for forensic analyses and fresh output directories for publication exports.

```bash
python -m src.scripts.regenerate_rotation_results \
  --cm-root "<path-to-confusion-matrix-root>" \
  --dataset GTSRB_RGB \
  --out results/publication_v5/GTSRB_RGB
```

Historical midpoint remains a scenario proxy; Fixed30 is a separate sensitivity protocol. Missing angular observations are not imputed. Use newly generated CSVs, not legacy curves.

### Generate learning curves

```bash
python main.py learning-curves \
  --dataset MNIST \
  --logs-dir results/log_files_from_slave/logs \
  --output-dir results/plots
```

### Analyze Optuna logs

```bash
python main.py optuna-analyze \
  --dataset MNIST \
  --optuna-logs "<path-to-optuna-logs>" \
  --output-dir results
```

### Summarize best models

```bash
python main.py best-models \
  --dataset MNIST \
  --results-dir results/heatmaps
```

### Generate rotated datasets and scenarios

```bash
python main.py preprocess \
  --dataset MNIST \
  --base-dir dataset \
  --format ubyte \
  --max-tests 2000 \
  --seed 42
```

Random angle-range generation and scenario sampling are deterministic for a
given seed. Existing complete outputs are skipped by default. To intentionally
regenerate them, add:

```bash
--overwrite
```

## Running the rotation pipeline

The rotation pipeline is implemented in:

```text
src/pipelines/rotation_pipeline.py
```

Example usage from Python:

```bash
python - <<'PY'
from src.pipelines.rotation_pipeline import run_pipeline

run_pipeline(
    base_dir="dataset/MNIST",
    dataset_name="dataset_mnist_non_rotated",
    dataset_key="MNIST",
    merged_dir_name="merged_datasets",
    max_tests=2000,
    file_format="ubyte",
    seed=42,
)
PY
```

Adjust `base_dir`, `dataset_name`, `dataset_key`, and `file_format` for the dataset you want to process.

By default, the pipeline avoids overwriting complete existing outputs and rejects partial outputs. Use `--overwrite` (CLI) or `overwrite=True` (Python) only when you intentionally want to regenerate outputs.

## Results and outputs

Depending on the command, outputs may be written to:

```text
results/db/
results/heatmaps/
results/plots/
results/exports/
results/log_files_from_slave/
```

Common output types include:

- SQLite experiment databases
- CSV summaries
- accuracy matrices
- confusion-matrix-derived rankings
- learning curves
- Optuna plots
- heatmaps
- best-model summaries

## Testing

The repository includes core tests for result logic and pipeline safety.

Install the development dependencies first (this includes `pytest-cov`):

```bash
pip install -r requirements-dev.txt
```

Run tests locally:

```bash
python -m pytest -q
```

Run the same coverage gate used by CI:

```bash
python -m pytest --cov=src --cov-report=term-missing --cov-fail-under=90 -q
```

The tests focus on the parts of the repository most likely to affect scientific results:

- micro and macro accuracy from confusion matrices
- zero-support class handling in macro accuracy
- dataset and metric scoping in SQLite evaluation rows
- matrix ingestion from `confusion_matrix.npy`
- rotation interval parsing and Δθ binning
- log parsing for training and test logs
- rotation pipeline input validation, orchestration, merge presets, and overwrite safety
- IDX/NPY load, rotation, merge, shape, and partial-output behavior
- SQLite DB-handler CRUD/overwrite/error paths and analyzer report exports
- log-ingestion dispatch and plot export
- GTSRB_RGB conversion and corrupt-image validation

## Project status

[![Tests](https://github.com/Fluorky/Rotated-datasets-evaluation-pipeline/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/Fluorky/Rotated-datasets-evaluation-pipeline/actions/workflows/ci.yml)

This repository includes automated smoke tests and core logic tests for metric computation, log parsing, dataset/metric scoping, rotation-angle parsing, database ingestion, and preprocessing safeguards.

## Reproducibility notes

This repository contains research code used for dataset generation and experimental analysis.

Some paths, logs, datasets, or generated artifacts may depend on the local experimental environment used during the original work.

For reproducible use, check and adjust:

- dataset paths
- log paths
- database paths
- CUDA/PyTorch versions
- available generated dataset variants
- train/test scenario JSON files
- local paths passed through CLI arguments
- preprocessing seed (`--seed`; default: `42`)

The preprocessing pipeline uses deterministic random seeds for angle-range
rotations and train/test scenario sampling. Keep the seed together with the
experiment configuration when publishing or reproducing results.

The recommended workflow is to keep raw data, generated datasets, logs, and result artifacts clearly separated and document any experiment-specific paths before running analyses.

## Relationship to CyCNN

This repository is not a standalone reimplementation of CyCNN.

It contains dataset preparation, rotation, evaluation, and analysis utilities used around CNN/CyCNN-style experiments. If your experiment depends on an external CyCNN implementation, install and configure that project separately, then use this repository to prepare rotated datasets and analyze experiment outputs.

## Datasets and licensing

This repository may include dataset files, generated dataset variants, experiment outputs, and analysis artifacts used during the research workflow.

These files are kept in the repository to preserve the original experimental artifact structure. The MIT License in this repository applies only to the original source code, scripts, configuration files, and project-specific documentation authored for this project. It does **not** relicense external datasets, third-party data, pre-trained models, or files derived from external datasets.

Such materials remain subject to their original licenses, terms of use, attribution requirements, and citation requirements.

### Dataset provenance

The project uses or refers to the following datasets and derived variants:

| Dataset | Usage in this repository | Source / provenance | Licensing note |
|---|---|---|---|
| MNIST | Baseline image classification dataset and source for rotated variants. | MNIST handwritten digit database. | Not relicensed by this repository. |
| GTSRB | Traffic sign classification dataset and source for rotated variants. | German Traffic Sign Recognition Benchmark. | Not relicensed by this repository. |
| GTSRB_RGB | RGB-formatted GTSRB-derived variant. | Derived from GTSRB preprocessing. | Inherits GTSRB restrictions. |
| LEGO-like data | Image classification dataset used for rotation experiments. | Project-specific or third-party image data. | Verify original source terms. |
| Rotated variants | Fixed-angle, angle-range, and merged variants. | Generated by this pipeline. | Inherit source dataset restrictions. |

### Generated artifacts

This repository may also contain generated files such as:

- rotated dataset variants
- merged train/test datasets
- train/test scenario files
- experiment logs
- SQLite result databases
- confusion matrices
- plots, heatmaps, rankings, and summary tables

These artifacts are included for research transparency and reproducibility. Their reuse may still be restricted if they contain, encode, transform, or derive from external datasets.

### User responsibility

Users of this repository are responsible for ensuring that they have the appropriate rights to download, use, modify, redistribute, and publish any dataset or dataset-derived artifact.

If you use this repository in academic work, please cite the relevant original dataset papers or sources in addition to citing this repository or the associated publication.

## Citation

Citation metadata is provided in [`CITATION.cff`](CITATION.cff). 

If this repository is used in academic work, please cite the related publication or thesis when available, and use the metadata from `CITATION.cff` for citing this software artifact.

## License

This repository is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.


## V5.4-rc1 historical reproduction

See [REPRODUCIBILITY_V5_4_RC1.md](docs/engineering/REPRODUCIBILITY_V5_4_RC1.md) for the new strict panel command and [AUDIT_V5_4_RC1.md](docs/audits/AUDIT_V5_4_RC1.md) for validation and unresolved acceptance items. Use a fresh schema-54 database; existing databases are not migrated in place.

## V5.4-rc3 integration candidate

See [AUDIT_V5_4_RC3.md](docs/audits/AUDIT_V5_4_RC3.md). The publication `verify` command now checks both managed artifacts and database consistency. Use a new output directory for reproduction; verified reports are not modified by diagnostic summary commands. Legacy comparisons require explicit opt-in.

### V6.6 quality and security review

See [V6.6 quality and security review](docs/engineering/V6_6_QUALITY_SECURITY.md) for portable path checks, safe local WSL transfers, optional external audit commands and explicit limitations. The audit runner reports missing tools and nonzero results rather than silently accepting them. No publication to PyPI is required.
