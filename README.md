# Rotated Datasets Evaluation Pipeline (RDEP)

[![CI](https://github.com/Fluorky/Rotated-datasets-evaluation-pipeline/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/Fluorky/Rotated-datasets-evaluation-pipeline/actions/workflows/ci.yml)
[![Distribution validation](https://github.com/Fluorky/Rotated-datasets-evaluation-pipeline/actions/workflows/packaging.yml/badge.svg?branch=develop)](https://github.com/Fluorky/Rotated-datasets-evaluation-pipeline/actions/workflows/packaging.yml)

**V7.0.0 — stable research framework** · Python 3.12–3.13 · MIT

RDEP prepares rotated image datasets and evaluates image classifiers across
rotation-based train/test scenarios. It supports reproducible analysis of
standard CNN and rotation-aware architectures, including CyCNN variants.

The framework covers dataset preparation, experimental result ingestion and
analysis. It is not a standalone CyCNN implementation or a model-training
framework. Training, checkpoints and external model implementations must be
provided separately.

## Features

- Fixed-angle, angle-range and merged dataset variants; seeded scenario sampling.
- MNIST, GTSRB, GTSRB_RGB and LEGO-like dataset preparation.
- Validated confusion-matrix and experiment-log ingestion into SQLite.
- Micro/macro accuracy, angular robustness, model rankings and learning curves.
- Optuna comparisons and recorded training-cost analysis with provenance checks.
- Verified publication generation, artifact manifests and regression comparison.
- Local Python packaging, portable workspace configuration and automated tests.

## Quick start

The V7 development line is `develop`; `master` retains the historical V1
release. Clone `develop` explicitly to obtain the current V7 checkout:

```bash
git clone --branch develop https://github.com/Fluorky/Rotated-datasets-evaluation-pipeline.git
cd Rotated-datasets-evaluation-pipeline
```

Create a dedicated Python 3.12 virtual environment. On Linux/macOS (with
Python 3.12 installed):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the package locally using the recorded runtime constraints:

```bash
python -m pip install -c requirements.txt -e .
python -m pip check
rdep --version
rdep --help
```

Expected version: `7.0.0`. Python 3.12 is the validated pinned environment.
Python 3.13 is a package target with compatible dependencies, not the pinned
environment (NumPy 2.0.2 has no Python 3.13 wheel). For 3.13, use
`python -m pip install -e .` without the historical constraints and record the
resolved environment. `requirements-historical.txt` is a provenance record,
not a recommendation for new installations. These dependency records are not
complete cross-platform hash locks.

The `src` import namespace is retained for compatibility; use a dedicated
virtual environment to avoid conflicts with other packages. Source checkout
entry points `python -m src` and `python main.py` remain available.

## Workspaces and research inputs

Raw data, generated datasets, logs, databases and checkpoints are not supplied
as part of the clean framework repository or its Python distributions. Obtain
the required inputs separately and keep them outside the source checkout.

Create a new workspace directory with editable configuration and scenario
templates:

```bash
rdep init-workspace --out ../rdep-workspace
rdep --config ../rdep-workspace/workspace.toml --help
```

Initialization does not download data or generate datasets. Configure paths
in the copied `workspace.toml`, or supply `--workspace` before the command.
See [workspace example](workspace.example.toml) and
[application architecture](docs/architecture/V6_2_APPLICATION.md) for path
resolution and precedence. Use distinct raw-input and output locations.

### Prepare rotated datasets

After preparing the original dataset in the workspace, run for example:

```bash
rdep --config ../rdep-workspace/workspace.toml preprocess --dataset MNIST --format ubyte --max-tests 2000 --seed 42
```

Complete existing generated outputs are preserved by default. Partial or
inconsistent outputs are rejected; use `--overwrite` only for intentional
regeneration. Keep the seed and source configuration with experiment records.
Deterministic seeds alone do not guarantee byte-identical images across
different dependency versions.

### Analyze confusion matrices and experiment logs

Use explicit input paths and a new database for isolated analysis (create its
parent directory first):

```bash
rdep --workspace ../rdep-workspace matrix-analyzer --cm-root /path/to/confusion-matrices --db ../analysis-v7.db --dataset MNIST --metric micro
rdep check-logs --train /path/to/train-logs --test /path/to/test-logs
rdep learning-curves --dataset MNIST --logs-dir /path/to/logs --output-dir ../learning-curves
rdep optuna-analyze --dataset MNIST --optuna-logs /path/to/optuna-logs --output-dir ../optuna-results
```

Replace example paths with your own paths (on Windows, use native paths).
The legacy matrix analyzer is quality-only. For verified recorded-cost
analysis use the snapshot-based `ingest` and `efficiency` commands; see
[SQLite migration and snapshot workflow](docs/architecture/SQLITE_V5_2.md).
For Optuna differences use verified compatible protocols and baseline snapshots;
undocumented historical runs remain unverified.

### Reproduce and verify a historical publication

Given the separately maintained raw archive containing the expected historical
panel, generate a publication in a fresh output directory:

```bash
rdep publication-run --root /path/to/raw-archive --out ../publication-v7
rdep publication-verify --out ../publication-v7
```

The default is the bundled frozen historical panel. An explicitly selected
alternative panel is not evidence of reproduction of the historical panel.
For a subset, repeat `--dataset` as documented in the
[application architecture](docs/architecture/V6_2_APPLICATION.md).
Keep raw inputs unchanged and do not overwrite existing verified reports.

For recorded-cost reports on one dataset, the lower-level workflow is:

```bash
rdep ingest --root /path/to/raw-archive --panel publication --dataset GTSRB_RGB --metric micro --db ../panel-v7.db
rdep efficiency --db ../panel-v7.db --snapshot "<returned-digest>" --out ../efficiency-v7 --top-n 50 --alpha 0.70
```

Use a new database and fresh output paths. The `ryzen` panel is separate.
The recorded-cost metrics require unambiguous training and evaluation identity;
unverified timings do not invalidate otherwise usable quality observations.

See [historical regression](docs/methodology/HISTORICAL_REGRESSION.md),
[metric definitions](docs/methodology/METRIC_DEFINITIONS.md) and
[scientific export validation](docs/audits/AUDIT_V5_3.md).

## Scientific scope and limitations

- Historical broad-scenario midpoints are the primary publication protocol;
  matched panels are diagnostic and Fixed30 is supplementary. The midpoint
  is a scenario proxy, not a measured individual rotation angle.
- Missing angular observations are not imputed. New accuracy and learning
  curve CSVs use fractions. Legacy matrix percentages and orientation require
  explicit interpretation.
- Macro recall and class-support rules are documented in
  [class validation](docs/methodology/MACRO_VALIDATION.md).
- Recorded epoch duration sums are not wall-clock training time. Legacy
  checkpoint identities are path-based; checkpoint bytes, GPU synchronization
  and semantic class mappings have not been independently verified.
- Historical results require the original archive. The repository provides
  the code, configuration and technical evidence, not the complete raw
  experimental inputs.

The original V7 acceptance evidence and remaining limitations are recorded in
the [V7 release record](docs/releases/V7_RELEASE.md).

## Repository layout

```text
.
├── .github/workflows/      # CI, local distribution checks, optional audit
├── configs/                # Source scenario and historical panel definitions
├── docs/                   # Methodology, architecture, audits, release records
├── src/
│   ├── _resources/         # Packaged configuration resources
│   ├── analysis/           # Metrics, ingestion, storage and reporting
│   ├── application/        # Workspace and application services
│   ├── datasets/           # Dataset preparation
│   ├── pipelines/          # Rotation and scenario orchestration
│   ├── scripts/            # Reproduction and presentation utilities
│   └── utils/              # Shared helpers
├── tests/                  # Unit, integration and scientific contracts
├── tools/                  # Validation, comparison, audit and benchmarks
├── main.py                 # Compatibility entry point
├── pyproject.toml          # Package metadata and tool settings
├── requirements*.txt       # Runtime/development and historical records
├── workspace.example.toml  # Workspace configuration example
├── CITATION.cff
├── CHANGELOG.md
└── LICENSE
```

`dataset/` and `results/` are local workspace locations, not tracked raw
research data directories.

## Development and local distribution

Use the Python 3.12 environment for the pinned test dependencies:

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
python -m pytest --cov=src --cov-report=term-missing --cov-fail-under=90 -q
```

The 90% gate uses the scoped `.coveragerc`, not whole-project coverage.
Full statement and branch evidence uses `.coveragerc.full`. The CI also runs
20 curated scientific mutations on Linux; this is not full mutation testing.

Build a local sdist and wheel (no package-index publication):

```bash
python -m pip install "build>=1.2,<2"
python -m build --outdir dist
```

The wheel contains Python code, packaged configuration and metadata. The
sdist additionally includes source configuration, documentation, tests and
validation tools. For clean installation and distribution validation see
[local packaging](docs/engineering/V6_5_PACKAGING.md). CI checks Linux and
Windows; the distribution workflow tests Python 3.12 and 3.13 with compatible
resolved dependencies. External quality checks are available separately in
the [quality review](docs/engineering/V6_6_QUALITY_SECURITY.md).

## Documentation

- [Documentation index](docs/README.md)
- [V7 release and acceptance evidence](docs/releases/V7_RELEASE.md)
- [Release validation procedure](docs/releases/V7_RELEASE_CANDIDATE.md)
- [Changelog](CHANGELOG.md)

Historical audit reports preserve their original context, including earlier
paths, commit IDs, scope and limitations. They are evidence records, not
current installation instructions.

## Datasets, licensing and citation

The MIT license covers the original project code, configuration and
documentation; it does not relicense third-party datasets, external models
or their derived artifacts.

| Dataset | Provenance |
|---|---|
| MNIST | MNIST handwritten digit database |
| GTSRB | German Traffic Sign Recognition Benchmark |
| GTSRB_RGB | RGB-formatted GTSRB-derived variant |
| LEGO-like data | Verify the original dataset source and its terms |

Generated variants and dataset-derived materials remain subject to relevant
source terms and attribution requirements. Obtain and use them under the
applicable licenses. Cite original datasets and external model implementations
where appropriate.

Cite the software using [CITATION.cff](CITATION.cff). Cite the associated
research publication or thesis separately when available.

See [LICENSE](LICENSE) for the software license.
