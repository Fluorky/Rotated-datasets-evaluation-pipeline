"""Pure confusion-matrix metrics, identities and ranking statistics."""
from __future__ import annotations

from src.analysis.rotation_metrics import center_deg as _center_deg
from src.analysis.rotation_metrics import interval_from_token as _interval_from_token
from src.analysis.rotation_metrics import same_scenario
from statistics import mean
from statistics import median
from statistics import stdev
from typing import Dict
from typing import List
from typing import Optional, TypedDict
import numpy as np

def _upper(s: str) -> str:
    return s.upper().replace("-", "_")


def _model_belongs_to_dataset(model_name: str, dataset: str) -> bool:
    """
    Strict dataset guard to avoid mixing GTSRB with GTSRB_RGB.
    """
    from src.analysis.inventory import model_dataset
    try:
        return model_dataset(model_name) == _upper(dataset)
    except ValueError:
        return False


def _micro_acc_from_cm(cm: np.ndarray) -> float:
    total = cm.sum(dtype=np.float64)
    return float(np.trace(cm, dtype=np.float64)) / float(total) if total > 0 else 0.0


def _macro_acc_from_cm(cm: np.ndarray) -> float:
    recalls = _per_class_acc_from_cm(cm)
    return float(np.nanmean(recalls)) if np.isfinite(recalls).any() else float("nan")


def _per_class_acc_from_cm(cm: np.ndarray) -> np.ndarray:
    """Return per-class accuracy vector (len = C)."""
    cm = cm.astype(np.float64)
    rows = cm.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        acc = np.diag(cm) / rows
        # No support means "not observed", not 0% accuracy. Keep NaN so later
        # aggregation/visualization does not invent a failure for that class.
        acc[~np.isfinite(acc)] = np.nan
    return acc


def _is_train_like(test_case: str, model_name: str = "") -> Optional[bool]:
    """Same named scenario, not a claim about distributional OOD."""
    return same_scenario(model_name, test_case)


def _angle_center_from_name(name: str) -> Optional[float]:
    iv = _interval_from_token(name)
    return _center_deg(iv) if iv else None


def _norm_minmax_dict(d: Dict[str, float]) -> Dict[str, float]:
    if not d:
        return {}
    vmin = min(d.values());
    vmax = max(d.values())
    span = (vmax - vmin) if (vmax > vmin) else 1.0
    return {k: (v - vmin) / span for k, v in d.items()}


def _trimmed_mean(values: List[float], trim: float = 0.10) -> float:
    if not values:
        return 0.0
    n = len(values);
    k = int(n * trim)
    vals = sorted(values)
    core = vals[k:n - k] if n - 2 * k > 0 else vals
    return mean(core) if core else mean(vals)


def _validate_ranking(alpha, top_n):
    if isinstance(alpha, bool) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0,1]")
    if top_n is not None and (type(top_n) is not int or top_n <= 0):
        raise ValueError("top_n must be a positive integer")


def _iqr(values: List[float]) -> float:
    if not values:
        return 0.0
    arr = np.array(values, dtype=float)
    q75 = float(np.percentile(arr, 75))
    q25 = float(np.percentile(arr, 25))
    return q75 - q25


class QualityStats(TypedDict):
    model: str
    avg: float
    median: float
    min: float
    max: float
    std: float
    robust_mean: float
    iqr: float


def _extended_stats_table(acc_by_model: Dict[str, List[float]]) -> List[QualityStats]:
    tab: List[QualityStats] = []
    for model, accs in acc_by_model.items():
        accs_clean = [a for a in accs if a is not None]
        if not accs_clean:
            continue
        tab.append({
            "model": model,
            "avg": mean(accs_clean),
            "median": median(accs_clean),
            "min": min(accs_clean),
            "max": max(accs_clean),
            "std": stdev(accs_clean) if len(accs_clean) > 1 else 0.0,
            "robust_mean": _trimmed_mean(accs_clean, trim=0.10),
            "iqr": _iqr(accs_clean),
        })
    # Order: avg desc, std asc, min desc, median desc, max desc, robust_mean desc, iqr asc
    tab.sort(key=lambda s: (-s["avg"], s["std"], -s["min"], -s["median"], -s["max"], -s["robust_mean"], s["iqr"]))
    return tab
