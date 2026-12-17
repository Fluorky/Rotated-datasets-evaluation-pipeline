"""Metric normalization and legacy export path policy."""
from __future__ import annotations

from typing import Optional
import os

def _normalize_metric(metric: Optional[str] = None) -> str:
    """
    Normalize the metric used for storing and querying evaluation rows.

    This keeps micro and macro runs separated in the database and in exports.
    """
    value = (metric or os.environ.get("MATRIX_ANALYZER_METRIC") or "micro").lower().strip()
    if value not in {"micro", "macro"}:
        raise ValueError(f"Unsupported metric: {metric!r}. Expected 'micro' or 'macro'.")
    return value


def _export_root(dataset: str, metric: Optional[str]) -> str:
    """
    Build and create an absolute export directory:
      <cwd>/results/exports/<dataset>/<metric>/
    Falls back to env MATRIX_ANALYZER_METRIC, then 'micro'.
    """
    m = _normalize_metric(metric)
    root = os.path.join(os.getcwd(), "results", "exports", dataset, m)
    print(f"\n📁 Export directory: {root}")
    return root
