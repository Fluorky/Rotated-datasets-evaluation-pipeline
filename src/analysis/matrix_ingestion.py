"""Legacy matrix scanning and transactional ingestion orchestration."""
from __future__ import annotations

from src.analysis.rotation_metrics import canonical_scenario
from src.analysis.rotation_metrics import rotation_names_for_eval as _rotation_names_for_eval
from tqdm import tqdm
from typing import List
from typing import Optional
from typing import Tuple
import os
from .matrix_domain import _macro_acc_from_cm
from .matrix_domain import _micro_acc_from_cm
from .matrix_domain import _model_belongs_to_dataset
from .matrix_options import _normalize_metric
from .matrix_io import _safe_load_cm
from .matrix_repository import replace_evaluations

def collect_and_store_results(
        cm_root: str,
        db_path: str,
        dataset: Optional[str] = None,
        metric: str = "micro",
        clear_dataset: bool = False,
        legacy_timing: bool = True,
) -> None:
    """
    Scan confusion matrices and insert enriched rows into 'evaluations'.

    Args:
        cm_root: base dir with <MODEL>/<TEST_CASE>/confusion_matrix.npy
        db_path: SQLite file
        dataset: required, accept only models belonging to this dataset
        metric: 'micro' (default) or 'macro'
        clear_dataset: allow removing existing pairs absent from the source snapshot

    Notes:
        ``perf_per_time`` is stored per evaluation row as ``accuracy / train_time``.
        Model-level time-aware rankings are computed explicitly later as
        ``mean(accuracy) / train_time`` and ``min(accuracy) / train_time``.
        Since train time is constant per model, averaging ``accuracy / train_time``
        is numerically equivalent for the mean, but keeping the ranking calculation
        explicit makes the intended semantics clearer.
    """
    metric = _normalize_metric(metric)

    if not os.path.isdir(cm_root):
        raise ValueError(f"Not a directory: {cm_root}")
    if not dataset:
        raise ValueError("An explicit dataset is required for snapshot import")

    use_macro = metric == "macro"

    raw: List[Tuple[str, str, float]] = []
    skipped_models: List[str] = []
    shapes = set()
    seen_pairs = set()

    for model_dir in tqdm(sorted(os.listdir(cm_root)), desc="📁 Scanning models"):
        model_path = os.path.join(cm_root, model_dir)
        if not os.path.isdir(model_path):
            continue

        # dataset guard (avoid e.g. GTSRB vs GTSRB_RGB mixing)
        if dataset and not _model_belongs_to_dataset(model_dir, dataset):
            skipped_models.append(model_dir)
            continue

        for test_subdir in sorted(os.listdir(model_path)):
            cm_file = os.path.join(model_path, test_subdir, "confusion_matrix.npy")
            if not os.path.exists(cm_file):
                continue

            cm = _safe_load_cm(cm_file)
            if cm is None:
                raise ValueError(f"Invalid confusion matrix: {cm_file}")
            _, test_name = _rotation_names_for_eval(model_dir, test_subdir)
            key = (model_dir, canonical_scenario(test_name))
            if key in seen_pairs:
                raise ValueError(f"Duplicate normalized model/test pair: {key}")
            seen_pairs.add(key)
            shapes.add(cm.shape)
            if len(shapes) > 1:
                raise ValueError(f"Inconsistent class counts in {cm_root}: {shapes}")

            acc = _macro_acc_from_cm(cm) if use_macro else _micro_acc_from_cm(cm)
            raw.append((model_dir, test_subdir, float(acc)))

    if skipped_models:
        print(f"⚠️ Skipped {len(skipped_models)} model directories not matching dataset={dataset}:")
        for model_name in skipped_models[:20]:
            print(f"   - {model_name}")
        if len(skipped_models) > 20:
            print(f"   ... and {len(skipped_models) - 20} more")

    if not raw:
        raise ValueError(f"No matching confusion matrices for {dataset} in {cm_root}")

    count = replace_evaluations(db_path, dataset, metric, raw, clear_dataset, legacy_timing)
    print(f"✅ Saved {count} rows into evaluations (dataset={dataset}, metric={metric}, db: {db_path})")
