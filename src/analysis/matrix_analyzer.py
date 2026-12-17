"""Compatibility facade for the legacy matrix analyzer API.

New code should import the responsible module directly. The facade retains
historical helper names, the optional legacy metric hint, and the per-class
exporter injection seam. No SQL, metric formulas or rendering live here.
"""
from __future__ import annotations

from typing import Optional
from .rotation_metrics import (
    interval_from_token as _interval_from_token, center_deg as _center_deg,
    delta_deg as _delta_deg, bin_delta as _bin_delta,
    split_train_test_case as _split_train_test_case,
    rotation_names_for_eval as _rotation_names_for_eval,
    angle_grid, curve_metrics, same_scenario, canonical_scenario,
)
from .matrix_domain import (
    _upper,
    _model_belongs_to_dataset,
    _micro_acc_from_cm,
    _macro_acc_from_cm,
    _per_class_acc_from_cm,
    _is_train_like,
    _angle_center_from_name,
    _norm_minmax_dict,
    _trimmed_mean,
    _validate_ranking,
    _iqr,
    _extended_stats_table,
)
from .matrix_options import (
    _normalize_metric as _impl_normalize_metric,
    _export_root as _impl_export_root,
)
from .matrix_io import (
    _staged_export,
    tee_to_file,
    _log_header,
    _ensure_dir,
    _write_csv,
    _safe_load_cm,
)
from .matrix_repository import (
    _ensure_column,
    _initialize_db,
    _ensure_eval_extra_cols,
    ensure_indices,
    create_training_runs_table,
    compute_training_times,
    _training_time_map,
    _table_has_column,
    _fetch_eval_rows as _impl_fetch_eval_rows,
    _fetch_eval_rows_full as _impl_fetch_eval_rows_full,
    _fetch_train_times,
    create_model_summary_table,
    compute_and_insert_model_summaries,
)
from .matrix_ingestion import (
    collect_and_store_results as _impl_collect_and_store_results,
)
from .matrix_reporting import (
    _export_gap_train_test as _impl_export_gap_train_test,
    _print_extended_stats,
    _print_gap_train_test as _impl_print_gap_train_test,
    _print_extended_stats_per_time,
    _print_time_aware_stats,
    _print_balanced_ranking_per_time,
    _acc_vs_delta_and_auc as _impl_acc_vs_delta_and_auc,
    query_best_models as _impl_query_best_models,
    export_panel,
)
from .matrix_class_report import (
    _export_per_class_matrix,
    export_per_class_vs_angle as _impl_export_per_class_vs_angle,
)
from .matrix_repository import ANALYSIS_TRAINING_RUNS_TABLE

_CURRENT_METRIC: Optional[str] = None


def _normalize_metric(metric: Optional[str]=None) -> str:
    """Normalize the metric, honoring the legacy facade hint."""
    return _impl_normalize_metric(metric or _CURRENT_METRIC)

def _export_root(dataset: str, metric: Optional[str]) -> str:
    return _impl_export_root(dataset, metric or _CURRENT_METRIC)

def collect_and_store_results(cm_root: str, db_path: str, dataset: Optional[str]=None, metric: str='micro', clear_dataset: bool=False, legacy_timing: bool=True) -> None:
    """Scan and transactionally replace a legacy evaluation panel."""
    return _impl_collect_and_store_results(cm_root, db_path, dataset, metric or _CURRENT_METRIC, clear_dataset, legacy_timing)

def _fetch_eval_rows(db_path: str, dataset: str, metric: Optional[str]=None):
    return _impl_fetch_eval_rows(db_path, dataset, metric or _CURRENT_METRIC)

def _fetch_eval_rows_full(db_path: str, dataset: str, metric: Optional[str]=None):
    return _impl_fetch_eval_rows_full(db_path, dataset, metric or _CURRENT_METRIC)

def _export_gap_train_test(db_path: str, dataset: str, export_dir: Optional[str], metric: Optional[str]=None):
    return _impl_export_gap_train_test(db_path, dataset, export_dir, metric or _CURRENT_METRIC)

def _print_gap_train_test(db_path: str, dataset: str, metric: Optional[str]=None):
    return _impl_print_gap_train_test(db_path, dataset, metric or _CURRENT_METRIC)

def _acc_vs_delta_and_auc(db_path: str, dataset: str, theta_step: int=15, out_dir: Optional[str]=None, metric: Optional[str]=None):
    return _impl_acc_vs_delta_and_auc(db_path, dataset, theta_step, out_dir, metric or _CURRENT_METRIC)

def query_best_models(db_path: str, dataset: str, alpha: float=0.7, top_n: int=500, theta_step: int=15, metric: Optional[str]=None, legacy_timing: bool=False, *, exports_dir=None) -> None:
    """Build the legacy per-dataset ranking and rotation report."""
    return _impl_query_best_models(db_path, dataset, alpha, top_n, theta_step, metric or _CURRENT_METRIC, legacy_timing, exports_dir=exports_dir)

def export_per_class_vs_angle(cm_root: str, dataset: str, theta_step: int=15, by_delta: bool=False, *, exports_dir=None):
    """Build per-class angle reports using the historical exporter seam."""
    return _impl_export_per_class_vs_angle(cm_root, dataset, theta_step, by_delta, exporter=_export_per_class_matrix, exports_dir=exports_dir)
