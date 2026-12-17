# V6.2 application architecture

## Entry points

The existing `python main.py ...` and `python -m src.scripts.reproduce_publication ...`
commands remain available. `python -m src ...` is an additional equivalent entry
point when run from the source checkout. The `src.cli` module now parses arguments,
resolves default paths and dispatches to `src.application.services` instead of
orchestrating database writes or analysis itself.

New publication commands (the default expected panel is still the frozen
historical panel checked into `configs/`):

```sh
python -m src publication-run --root /path/to/raw-archive --out /path/to/new-report
python -m src publication-verify --out /path/to/new-report
```

Repeat `--dataset MNIST --dataset LEGO` to select a subset. Explicit root,
output, database and snapshot arguments remain mandatory for the scoped commands
where they were mandatory before. No implicit switch to a different snapshot,
metric or source panel is introduced.

## Workspace configuration

`Workspace` is a frozen dataclass. Loading it performs no writes and does not
change the current working directory. Copy `workspace.example.toml` to a local
configuration file or supply `--workspace` before the command name:

```sh
python main.py --workspace /path/to/work check-logs --dataset MNIST
python main.py --config workspace.example.toml matrix-analyzer --dataset MNIST --cm-root /path/to/matrices
```

Precedence is explicit command option > `RDEP_*` environment > TOML > default.
The config file itself is selected by `--config` or `RDEP_CONFIG`. A workspace
from TOML is relative to that file; an explicitly supplied workspace or
`RDEP_WORKSPACE` is relative to the caller's working directory. All configured
child paths are relative to the effective workspace; explicit command paths
remain relative to the caller as in earlier versions. An absolute path overrides
its anchor. No configuration is loaded automatically unless selected.

| TOML key under `[paths]` | Environment | Default relative to workspace |
|---|---|---|
| `workspace` | `RDEP_WORKSPACE` | caller cwd (config parent when a config is selected) |
| `results_dir` | `RDEP_RESULTS_DIR` | `results` |
| `logs_dir` | `RDEP_LOGS_DIR` | `<results_dir>/log_files_from_slave/logs` |
| `dataset_dir` | `RDEP_DATASET_DIR` | `dataset` |
| `db_path` | `RDEP_DB_PATH` | `<results_dir>/db/experiment_logs.db` (legacy matrix command only) |
| `exports_dir` | `RDEP_EXPORTS_DIR` | `<results_dir>/exports` |
| `scenarios_dir` | `RDEP_SCENARIOS_DIR` | `configs/scenarios` |

Unknown keys, non-string/empty paths and malformed TOML fail before dispatch.
TOML loading requires Python 3.11+; CI still targets Python 3.12. The two new
command-level path options are `matrix-analyzer --exports-dir` and
`preprocess --scenarios-dir`. Do not point writable legacy outputs into raw
inputs or an existing publication. Scoped publication remains immutable.

## Python application API

```python
from pathlib import Path
from src.application.config import Workspace
from src.application.services import (
    MatrixRequest, analyze_matrices, publication_run, publication_verify,
)

w = Workspace.load(workspace=Path('work'))
# Legacy quality-only analysis; verified timing uses ingest/efficiency instead.
analyze_matrices(MatrixRequest(
    cm_root=Path('raw_matrices'), db=w.db_path, dataset='MNIST',
    exports=w.exports_dir, metric='micro',
))
# Historical publication:
publication_run(Path('raw_archive'), Path('new_publication'))
record = publication_verify(Path('new_publication'))
```

`PreprocessRequest` and `MatrixRequest` are immutable typed request objects.
`verified_snapshot` returns the existing frozen snapshot records through a
replaceable `SnapshotReader` callable contract. API errors propagate normally;
CLI maps operational ValueError/OSError/SQLite/RuntimeError failures to a
nonzero exit code and an error on stderr. `--verbose` sends application debug
messages to stderr and restores logger state on exit. Existing scientific
progress output remains compatible; not every legacy print has been migrated.

`matrix-analyzer` validates ranking options and path overlaps before opening a
database or report. The duplicate CLI SQL-index implementation is removed;
the repository owns the legacy index operation. Default legacy export and
scenario locations are preserved for direct legacy callers.

## Portable presentation utilities

Two formerly machine-specific scripts now require explicit paths and do not
perform I/O when imported:

```sh
python -m src.scripts.compress_heatmaps --root input_heatmaps --out new_jpegs
python -m src.scripts.montage_confmat_vgg_vs_cyvgg --left a.png --right b.png --out new_montage.png
```

Compression preserves relative paths and stages the directory before publication;
montage refuses to overwrite an existing image. These are presentation-only
utilities, not scientific inputs. Their old no-argument invocation is intentionally
retired because it referenced private local paths.

## Boundary of V6.2

No changes to scientific formulas, historical panel definition, SQLite schema,
producer code, training or checkpoint provenance. The source checkout gains a
module entry point, not a tested installable wheel. Proper package resource
layout, full logging migration, property/mutation testing, legacy presentation
coverage and performance benchmarks remain follow-up work. Existing legacy
reporting is not made atomic across the DB and all independent report directories.
