from pathlib import Path
from typing import Optional
import sqlite3
import logging
import sys

import typer

from src.application.config import Workspace, DATASET_CONFIG, normalize_dataset, normalize_metric
from src.application import services
from src import __version__
from src.resources import init_workspace

app = typer.Typer(help="CLI for generating rotated datasets and analyzing model evaluation results.", no_args_is_help=True)
SUPPORTED_DATASETS = set(DATASET_CONFIG)


def _invoke(function, *args, **kwargs):
    """Present operational failures without changing Python API exceptions."""
    try:
        return function(*args, **kwargs)
    except (ValueError, OSError, sqlite3.Error, RuntimeError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc


def _version_callback(value: bool):
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def configure(ctx: typer.Context,
              config: Optional[Path] = typer.Option(None, "--config", help="TOML workspace configuration."),
              workspace: Optional[Path] = typer.Option(None, "--workspace", help="Base directory for default paths."),
              verbose: bool = typer.Option(False, "--verbose", help="Application debug messages on stderr."),
              version: bool = typer.Option(False, "--version", callback=_version_callback, is_eager=True,
                                           help="Show package version and exit.")):
    ctx.obj = _invoke(Workspace.load, config=config, workspace=workspace)
    if verbose:
        logger = logging.getLogger('src.application')
        old_level, old_propagate = logger.level, logger.propagate
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter('%(levelname)s %(name)s: %(message)s'))
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        def cleanup():
            logger.removeHandler(handler)
            handler.close()
            logger.setLevel(old_level)
            logger.propagate = old_propagate
        ctx.call_on_close(cleanup)


def _normalize_dataset(dataset):
    return _invoke(normalize_dataset, dataset)


def _normalize_metric(metric):
    return _invoke(normalize_metric, metric)


@app.command("analyze")
def analyze_cmd(
    ctx: typer.Context,
    dataset: str = typer.Option(..., "--dataset", "-d", help="Dataset: MNIST | GTSRB | GTSRB_RGB | LEGO"),
    logs_dir: Optional[Path] = typer.Option(
        None,
        "--logs-dir",
        help="Base logs directory.",
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        help="Output directory for heatmaps.",
    ),
) -> None:
    """Analyze logs and generate accuracy heatmaps."""
    _invoke(services.analyze, dataset, logs_dir or ctx.obj.logs_dir, output_dir or ctx.obj.results_dir / "heatmaps")


@app.command("ingest")
def ingest_cmd(
    root: Path = typer.Option(..., "--root"),
    dataset: str = typer.Option(..., "--dataset"),
    panel: str = typer.Option(..., "--panel"),
    db: Path = typer.Option(..., "--db"),
    metric: str = typer.Option("micro", "--metric"),
    replace: bool = typer.Option(False, "--replace"),
    expected_panel: Optional[Path] = typer.Option(None, "--expected-panel"),
):
    """Validate training and evaluation inputs and store a scoped V5.2 snapshot."""
    typer.echo(_invoke(services.ingest, root, db, dataset, panel, metric, replace=replace, expected_panel=expected_panel))


@app.command("efficiency")
def efficiency_cmd(
    db: Path = typer.Option(..., "--db"),
    snapshot: str = typer.Option(..., "--snapshot"),
    out: Path = typer.Option(..., "--out"),
    alpha: float = typer.Option(0.7, "--alpha"),
    top_n: int = typer.Option(50, "--top-n"),
):
    """Publish a new, immutable report for one validated snapshot."""
    typer.echo(_invoke(services.efficiency, db, snapshot, out, alpha, top_n))


@app.command("check-logs")
def check_logs_cmd(
    ctx: typer.Context,
    dataset: str = typer.Option("MNIST", "--dataset", "-d", help="Dataset: MNIST | GTSRB | GTSRB_RGB | LEGO"),
    logs_dir: Optional[Path] = typer.Option(
        None,
        "--logs-dir",
        help="Base logs directory containing json_<DATASET>/train and json_<DATASET>/test.",
    ),
    train_path: Optional[Path] = typer.Option(
        None,
        "--train",
        help="Optional explicit path to training logs directory. Overrides --logs-dir/--dataset.",
    ),
    test_path: Optional[Path] = typer.Option(
        None,
        "--test",
        help="Optional explicit path to test logs directory. Overrides --logs-dir/--dataset.",
    ),
    train_marker: str = typer.Option("Training Done!", "--train-marker", help="Marker string for completed training."),
    test_marker: str = typer.Option(
        "Confusion Matrix saved as:",
        "--test-marker",
        help="Marker string for completed test.",
    ),
) -> None:
    """Check training and test logs for completion markers."""
    _invoke(services.check_logs, dataset, logs_dir or ctx.obj.logs_dir, train_path, test_path, train_marker, test_marker)


@app.command("matrix-analyzer")
def matrix_analyzer_cmd(
    ctx: typer.Context,
    cm_root: Path = typer.Option(
        ...,
        "--cm-root",
        help="Root of confusion matrices: <MODEL>/<TEST_CASE>/confusion_matrix.npy.",
    ),
    db_path: Optional[Path] = typer.Option(
        None,
        "--db",
        help="SQLite database path.",
    ),
    dataset: str = typer.Option(..., "--dataset", "-d", help="Dataset: MNIST | GTSRB | GTSRB_RGB | LEGO"),
    metric: str = typer.Option("micro", "--metric", help="Accuracy metric: micro | macro."),
    clear: bool = typer.Option(
        False,
        "--clear/--no-clear",
        help="Allow removal of stored pairs absent from this source snapshot. Validation and replacement are transactional.",
    ),
    theta_step: int = typer.Option(15, "--theta-step", help="Angle bin width in degrees for delta-theta curves."),
    alpha: float = typer.Option(0.70, "--alpha", help="Balanced score weight: alpha*quality + (1-alpha)*efficiency."),
    top_n: int = typer.Option(50, "--top-n", help="Number of top models to print."),
    log_file: Optional[Path] = typer.Option(None, "--log-file", help="Optional path for tee'd console output."),
    per_class_angles: bool = typer.Option(False, "--per-class-angles", help="Export per-class-vs-angle analysis."),
    by_delta: bool = typer.Option(False, "--by-delta", help="Use delta-theta instead of test angle for per-class analysis."),
    exports_dir: Optional[Path] = typer.Option(None, "--exports-dir"),
) -> None:
    """Analyze confusion matrices and export per-dataset rankings and summaries."""
    w = ctx.obj
    _invoke(services.analyze_matrices, services.MatrixRequest(
        cm_root=cm_root, db=db_path or w.db_path, dataset=dataset,
        exports=exports_dir or w.exports_dir, metric=metric, clear=clear,
        theta_step=theta_step, alpha=alpha, top_n=top_n, log_file=log_file,
        per_class_angles=per_class_angles, by_delta=by_delta,
    ))


@app.command("preprocess")
def preprocess_cmd(
    ctx: typer.Context,
    dataset: str = typer.Option(..., "--dataset", "-d", help="Dataset: MNIST | GTSRB | GTSRB_RGB | LEGO"),
    base_dir: Optional[Path] = typer.Option(None, "--base-dir", help="Base directory containing dataset folders."),
    merged_dir_name: str = typer.Option("merged_datasets", "--merged-dir-name", help="Merged output subdirectory name."),
    max_tests: int = typer.Option(2000, "--max-tests", help="Maximum number of generated test scenarios."),
    file_format: str = typer.Option("ubyte", "--format", "-f", help="Dataset file format: ubyte | npy."),
    seed: int = typer.Option(42, "--seed", help="Deterministic seed for random angle ranges and scenario sampling."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Regenerate existing preprocessing outputs."),
    scenarios_dir: Optional[Path] = typer.Option(None, "--scenarios-dir"),
) -> None:
    """Generate rotated dataset variants, merged datasets, and train/test scenarios."""
    w = ctx.obj
    _invoke(services.preprocess, services.PreprocessRequest(
        dataset=dataset, base_dir=base_dir or w.dataset_dir, scenarios_dir=scenarios_dir or w.scenarios_dir,
        merged_dir_name=merged_dir_name, max_tests=max_tests, file_format=file_format, seed=seed, overwrite=overwrite,
    ))


@app.command("learning-curves")
def learning_curves_cmd(
    ctx: typer.Context,
    dataset: str = typer.Option(..., "--dataset", "-d", help="Dataset: MNIST | GTSRB | GTSRB_RGB | LEGO"),
    logs_dir: Optional[Path] = typer.Option(
        None,
        "--logs-dir",
        help="Base logs directory, either parent of json_* folders or a specific json_<DATASET> folder.",
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        help="Output directory for learning curves.",
    ),
) -> None:
    """Generate learning curves from training logs."""
    _invoke(services.learning_curves, dataset, logs_dir or ctx.obj.logs_dir, output_dir or ctx.obj.results_dir / "plots")


@app.command("optuna-analyze")
def optuna_analyze_cmd(
    ctx: typer.Context,
    dataset: str = typer.Option(..., "--dataset", "-d", help="Dataset: MNIST | GTSRB | GTSRB_RGB | LEGO"),
    optuna_logs: Path = typer.Option(..., "--optuna-logs", help="Path to Optuna logs directory."),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", help="Base output directory."),
    curves_only: bool = typer.Option(False, "--curves-only", help="Generate only learning curves."),
    heatmaps_only: bool = typer.Option(False, "--heatmaps-only", help="Generate only test heatmaps."),
) -> None:
    """Analyze Optuna logs: training curves and test heatmaps."""
    _invoke(services.optuna, dataset, optuna_logs, output_dir or ctx.obj.results_dir,
            curves_only=curves_only, heatmaps_only=heatmaps_only)


@app.command("best-models")
def best_models_cmd(
    ctx: typer.Context,
    dataset: str = typer.Option(..., "--dataset", "-d", help="Dataset: MNIST | GTSRB | GTSRB_RGB | LEGO"),
    results_dir: Optional[Path] = typer.Option(
        None,
        "--results-dir",
        help="Directory containing accuracy_matrix_*.csv files generated by the analyze command.",
    ),
    out_dir: Optional[Path] = typer.Option(
        None,
        "--out-dir",
        help="Optional custom output directory. Default: <results>/<DATASET>/summary.",
    ),
    publication_root: Optional[Path] = typer.Option(None, "--publication-root"),
    allow_legacy: bool = typer.Option(False, "--allow-legacy"),
) -> None:
    """Rank models for a dataset and save CSV summaries."""
    _invoke(services.best_models, dataset, results_dir or ctx.obj.results_dir / "heatmaps", out_dir,
            publication_root=publication_root, allow_legacy=allow_legacy)


@app.command("init-workspace")
def init_workspace_cmd(out: Path = typer.Option(..., "--out")):
    """Copy bundled configuration templates into a new workspace."""
    typer.echo(_invoke(init_workspace, out))


@app.command("publication-run")
def publication_run_cmd(root: Path = typer.Option(..., "--root"), out: Path = typer.Option(..., "--out"),
                        expected_panel: Optional[Path] = typer.Option(None, "--expected-panel"),
                        datasets: Optional[list[str]] = typer.Option(None, "--dataset", "-d")):
    """Reproduce a verified historical publication in a new directory."""
    typer.echo(_invoke(services.publication_run, root, out, expected_panel, datasets=datasets or None))


@app.command("publication-verify")
def publication_verify_cmd(out: Path = typer.Option(..., "--out")):
    """Verify report files, manifest scope and database snapshots."""
    record = _invoke(services.publication_verify, out)
    typer.echo(f"Verified {len(record['files'])} files and database snapshots")


if __name__ == "__main__":
    app()
