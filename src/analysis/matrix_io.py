"""Filesystem and console adapters for matrix analysis."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from src.analysis.confusion_validation import load_counts
from typing import List
from typing import Optional
from typing import Tuple
from uuid import uuid4
import csv
import numpy as np
import os
import shutil
import sys
import tempfile

@contextmanager
def _staged_export(destination: Path):
    """Publish a complete report or keep the previous one; retain old reports."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    backup = destination.with_name(f"{destination.name}.previous-{uuid4().hex[:12]}")
    try:
        yield str(stage)
        if destination.exists():
            destination.rename(backup)
        try:
            stage.rename(destination)
        except OSError:
            if backup.exists():
                backup.rename(destination)
            raise
    finally:
        if stage.exists():
            shutil.rmtree(stage)


@contextmanager
def tee_to_file(log_file: Optional[str]):
    """
    Mirror stdout to a file if provided.
    Usage:
        with tee_to_file("path/to.log"):
            print("...")  # goes to console and file
    """
    if not log_file:
        yield
        return
    log_dir = os.path.dirname(log_file)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    class TeeWriter:
        def __init__(self, a, b):
            self.a, self.b = a, b

        def write(self, s):
            self.a.write(s);
            self.b.write(s)

        def flush(self):
            self.a.flush();
            self.b.flush()

    old = sys.stdout
    with open(log_file, "w", encoding="utf-8") as f:
        sys.stdout = TeeWriter(old, f)
        try:
            yield
        finally:
            sys.stdout = old


def _log_header(dataset: str, alpha: float, metric: str, theta_step: int, top_n: int):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print("═" * 70)
    print(f" Run:           {now}")
    print(f" Dataset:       {dataset}")
    print(f" Metric:        {metric}  (micro|macro)")
    print(f" Theta step:    {theta_step}°")
    print(f" Alpha balance: {alpha:.2f}")
    print(f" Top-N:         {top_n}")
    print("═" * 70)


def _ensure_dir(path: str):
    if path:
        os.makedirs(path, exist_ok=True)


def _write_csv(path: str, rows: List[Tuple], header: List[str]):
    _ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if header:
            w.writerow(header)
        for r in rows:
            w.writerow(r)


def _safe_load_cm(path: str) -> Optional[np.ndarray]:
    """
    Load and validate a confusion matrix.

    Invalid matrices are skipped with a concrete reason instead of hiding the
    original error behind a generic "failed to load" message.
    """
    try:
        return load_counts(path)
    except (OSError, ValueError, TypeError, EOFError) as exc:
        print(f"⚠️ Invalid confusion matrix {path}: {exc}")
        return None
