"""Public Python use cases. Expected failures propagate to the caller.

No dependency on Typer and no process-wide cwd or environment mutation.
Legacy reporting remains distinct from verified snapshot publication.
"""
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Protocol
import logging

from .config import DATASET_CONFIG, normalize_dataset, normalize_metric
from src.analysis.learning_matrix import process_dataset, resolve_log_path
from src.analysis.log_ingestor import ingest_panel
from src.analysis.log_checker import check_test_logs, check_training_logs
from src.analysis.learning_curves import generate_learning_curves, resolve_train_path
from src.analysis.best_models import summarize_best_models
from src.analysis.optuna_analyzer import generate_optuna_learning_curves, generate_optuna_heatmaps
from src.analysis.matrix_domain import _validate_ranking
from src.analysis.rotation_metrics import angle_grid
from src.analysis.matrix_ingestion import collect_and_store_results
from src.analysis.matrix_repository import ensure_indices
from src.analysis.matrix_reporting import query_best_models, export_panel
from src.analysis.matrix_class_report import export_per_class_vs_angle
from src.analysis.matrix_io import tee_to_file, _log_header
from src.analysis.snapshot_repository import read_snapshot, SnapshotData
from src.pipelines.rotation_pipeline import run_pipeline

logger = logging.getLogger(__name__)


class SnapshotReader(Protocol):
    def __call__(self, db_path: str | Path, snapshot: str) -> SnapshotData: ...


def verified_snapshot(db: Path, snapshot: str, *, reader: SnapshotReader = read_snapshot) -> SnapshotData:
    """Read an immutable, verified snapshot via a replaceable reader contract."""
    return reader(db, snapshot)


def _require_logs(path: Path | None, dataset: str, kind: str, base: Path) -> None:
    if path is None:
        raise ValueError(f"Missing {kind} logs for {dataset}: {base}")
    if not any(p.is_file() and p.suffix.lower() in {'.txt', '.log', '.out'} for p in path.rglob('*')):
        raise ValueError(f'No {kind} log files for {dataset}: {path}')


def analyze(dataset: str, logs: Path, output: Path) -> None:
    dataset = normalize_dataset(dataset)
    _require_logs(resolve_log_path(logs, dataset), dataset, 'test', logs)
    logger.debug('Analyze test logs for %s', dataset)
    process_dataset(dataset_name=dataset, logs_base=logs, output_base=output)


def ingest(root: Path, db: Path, dataset: str, panel: str, metric: str = 'micro', *,
           replace: bool = False, expected_panel: Path | None = None) -> str:
    logger.debug("Ingest scoped panel %s/%s", dataset, panel)
    return ingest_panel(root, db, normalize_dataset(dataset), panel, normalize_metric(metric),
                        replace=replace, expected_panel=expected_panel)


def efficiency(db: Path, snapshot: str, out: Path, alpha: float = .7, top_n: int = 50) -> dict:
    return export_panel(db, snapshot, out, alpha, top_n)


def check_logs(dataset: str, logs: Path, train: Path | None = None, test: Path | None = None,
               train_marker: str = 'Training Done!', test_marker: str = 'Confusion Matrix saved as:') -> None:
    base = logs / f'json_{normalize_dataset(dataset)}'
    train, test = train or base/'train', test or base/'test'
    print(f'Checking training logs: {train}')
    check_training_logs(train, train_marker)
    print(f'\nChecking test logs: {test}')
    check_test_logs(test, test_marker)


@dataclass(frozen=True)
class MatrixRequest:
    cm_root: Path
    db: Path
    dataset: str
    exports: Path
    metric: str = 'micro'
    clear: bool = False
    theta_step: int = 15
    alpha: float = .7
    top_n: int = 50
    log_file: Path | None = None
    per_class_angles: bool = False
    by_delta: bool = False


def analyze_matrices(request: MatrixRequest) -> None:
    r = request
    dataset, metric = normalize_dataset(r.dataset), normalize_metric(r.metric)
    angle_grid(r.theta_step)
    _validate_ranking(r.alpha, r.top_n)
    if not r.cm_root.is_dir():
        raise ValueError(f'Not a directory: {r.cm_root}')
    # Validate before touching output. Legacy analysis cannot claim scoped timing.
    if r.exports.resolve().is_relative_to(r.cm_root.resolve()) or r.cm_root.resolve().is_relative_to(r.exports.resolve()):
        raise ValueError('Export and confusion-matrix roots must not overlap')
    if r.db.resolve().is_relative_to(r.cm_root.resolve()):
        raise ValueError('Database must be outside confusion-matrix root')
    if r.log_file is not None and (r.log_file.resolve().is_relative_to(r.cm_root.resolve()) or r.log_file.resolve() == r.db.resolve()):
        raise ValueError('Log file must be outside source root and distinct from database')
    # Legacy report publication renames the entire destination directory.
    # Never allow that operation to relocate the active database or tee log.
    destinations = [r.exports / dataset / metric]
    if r.per_class_angles:
        destinations.append(r.exports / dataset / ('per_class_by_delta' if r.by_delta else 'per_class_by_test'))
    for destination in destinations:
        resolved = destination.resolve()
        if destination.is_symlink() or resolved.is_relative_to(r.cm_root.resolve()) or r.cm_root.resolve().is_relative_to(resolved):
            raise ValueError('Report destination overlaps source or is redirected')
        if r.db.resolve().is_relative_to(destination.resolve()) or (
            r.log_file is not None and r.log_file.resolve().is_relative_to(destination.resolve())
        ):
            raise ValueError('Database and log must be outside report destinations')
    logger.debug("Legacy matrix analysis for %s/%s", dataset, metric)
    r.db.parent.mkdir(parents=True, exist_ok=True)
    with tee_to_file(str(r.log_file) if r.log_file else None):
        _log_header(dataset=dataset, alpha=r.alpha, metric=metric, theta_step=r.theta_step, top_n=r.top_n)
        collect_and_store_results(str(r.cm_root), str(r.db), dataset, metric, r.clear, legacy_timing=False)
        ensure_indices(str(r.db))
        query_best_models(str(r.db), dataset, r.alpha, r.top_n, r.theta_step, metric,
                          legacy_timing=False, exports_dir=r.exports)
        if r.per_class_angles:
            export_per_class_vs_angle(str(r.cm_root), dataset, r.theta_step, r.by_delta, exports_dir=r.exports)


@dataclass(frozen=True)
class PreprocessRequest:
    dataset: str
    base_dir: Path
    scenarios_dir: Path
    merged_dir_name: str = 'merged_datasets'
    max_tests: int = 2000
    file_format: str = 'ubyte'
    seed: int = 42
    overwrite: bool = False


def preprocess(request: PreprocessRequest) -> None:
    r = request
    dataset = normalize_dataset(r.dataset)
    fmt = r.file_format.strip().lower()
    if fmt not in {'ubyte', 'npy'}:
        raise ValueError('Unsupported format. Expected: ubyte or npy.')
    if type(r.max_tests) is not int or r.max_tests <= 0:
        raise ValueError('max_tests must be positive')
    if type(r.seed) is not int or r.seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    name = r.merged_dir_name
    if not name or name in {'.','..'} or Path(name).name != name or PureWindowsPath(name).name != name or ':' in name:
        raise ValueError('merged_dir_name must be a single directory name')
    logger.debug("Preprocess %s (%s)", dataset, fmt)
    run_pipeline(base_dir=r.base_dir/dataset, dataset_name=DATASET_CONFIG[dataset], dataset_key=dataset,
                 merged_dir_name=name, max_tests=r.max_tests, file_format=fmt,
                 seed=r.seed, overwrite=r.overwrite, scenarios_dir=r.scenarios_dir)


def learning_curves(dataset: str, logs: Path, output: Path) -> None:
    dataset = normalize_dataset(dataset)
    _require_logs(resolve_train_path(logs, dataset), dataset, "training", logs)
    logger.debug("Analyze training curves for %s", dataset)
    generate_learning_curves(dataset_name=dataset, logs_base=logs, output_base=output)


def optuna(dataset: str, logs: Path, output: Path, *, curves_only=False, heatmaps_only=False) -> None:
    dataset = normalize_dataset(dataset)
    if curves_only and heatmaps_only:
        raise ValueError('Use either --curves-only or --heatmaps-only, not both.')
    if not logs.is_dir():
        raise ValueError(f'Missing Optuna logs: {logs}')
    if not heatmaps_only:
        generate_optuna_learning_curves(dataset_name=dataset, optuna_logs_dir=logs, output_base=output)
    if not curves_only:
        generate_optuna_heatmaps(dataset_name=dataset, optuna_logs_dir=logs, output_base=output)


def best_models(dataset: str, results: Path, out: Path | None = None, *,
                publication_root: Path | None = None, allow_legacy=False) -> Path:
    return summarize_best_models(dataset_name=normalize_dataset(dataset), results_root=results, out_dir=out,
                          publication_root=publication_root, allow_legacy=allow_legacy)


def publication_run(root: Path, out: Path, expected_panel: Path | None = None, *, datasets=None) -> Path:
    from src.scripts.reproduce_publication import reproduce, DEFAULT_EXPECTED, DATASETS
    selected = DATASETS if datasets is None else tuple(normalize_dataset(d) for d in datasets)
    logger.debug("Reproduce publication for %s", selected)
    return reproduce(root, out, expected_panel or DEFAULT_EXPECTED, datasets=selected)


def publication_verify(out: Path) -> dict:
    from src.scripts.reproduce_publication import verify_publication
    return verify_publication(out)
