# -*- coding: utf-8 -*-
"""
Matrix analyzer (per-dataset), with time-aware & rotation-aware rankings.

What it does
------------
1) Reads confusion matrices from <cm_root>/<MODEL>/<TEST_CASE>/confusion_matrix.npy
2) Computes accuracy (micro or macro) per (model, test_case) and inserts into SQLite table 'evaluations'
3) Aggregates training time from 'training_logs' → 'training_runs' (compute_training_times)
4) Prints per-dataset reports:
   - Quality-only ranking (avg, median, min, max, std) + CSV
   - Time-aware ranking: avg_perf (=avg/time), robust_perf (=min/time) + CSV
   - Balanced ranking: score = alpha·norm(avg) + (1-alpha)·norm(avg_perf) + CSV
   - Balanced (per-time only): score = alpha·norm(avg_perf) + (1-alpha)·norm(robust_perf) + CSV
   - Train–test gap (train-like vs OOD) per model
   - Acc(Δθ) curves and AUCθ (angular-average accuracy) + CSV per model
5) Mirrors console output to an optional log file (tee).

Dataset scoping (strict)
------------------------
Avoids mixing datasets (e.g., GTSRB vs GTSRB_RGB):
- MNIST      → model name contains 'MNIST'
- GTSRB      → contains 'GTSRB' but NOT 'GTSRB_RGB' or 'GTSRB-RGB'
- GTSRB_RGB  → contains 'GTSRB_RGB' or 'GTSRB-RGB'
- LEGO       → contains 'LEGO'

CSV exports go to: results/exports/<DATASET>/*
"""

from __future__ import annotations

import os
import sys
import re
import csv
import math
import json
import sqlite3
import numpy as np
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional
from statistics import mean, median, stdev
from collections import defaultdict
from contextlib import contextmanager, closing
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4
from src.analysis.confusion_validation import load_counts
from src.analysis.rotation_metrics import (
    interval_from_token as _interval_from_token, center_deg as _center_deg,
    delta_deg as _delta_deg, bin_delta as _bin_delta,
    split_train_test_case as _split_train_test_case,
    rotation_names_for_eval as _rotation_names_for_eval,
    angle_grid, curve_metrics, same_scenario, canonical_scenario,
)
from datetime import datetime

# put this right after the existing imports
_CURRENT_METRIC: Optional[str] = None  # optional hint set by CLI or env


def _normalize_metric(metric: Optional[str] = None) -> str:
    """
    Normalize the metric used for storing and querying evaluation rows.

    This keeps micro and macro runs separated in the database and in exports.
    """
    value = (metric or _CURRENT_METRIC or os.environ.get("MATRIX_ANALYZER_METRIC") or "micro").lower().strip()
    if value not in {"micro", "macro"}:
        raise ValueError(f"Unsupported metric: {metric!r}. Expected 'micro' or 'macro'.")
    return value


def _export_root(dataset: str, metric: Optional[str]) -> str:
    """
    Build and create an absolute export directory:
      <cwd>/results/exports/<dataset>/<metric>/
    Falls back to _CURRENT_METRIC or env MATRIX_ANALYZER_METRIC, then 'micro'.
    """
    m = _normalize_metric(metric)
    root = os.path.join(os.getcwd(), "results", "exports", dataset, m)
    print(f"\n📁 Export directory: {root}")
    return root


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


# =============================== tee / logging ===============================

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
    f = open(log_file, "w", encoding="utf-8")
    sys.stdout = TeeWriter(old, f)
    try:
        yield
    finally:
        sys.stdout = old
        f.close()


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


# =============================== utils / io =================================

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


def _upper(s: str) -> str:
    return s.upper().replace("-", "_")


# ============================ dataset scoping ===============================

def _model_belongs_to_dataset(model_name: str, dataset: str) -> bool:
    """
    Strict dataset guard to avoid mixing GTSRB with GTSRB_RGB.
    """
    m = _upper(model_name)
    ds = _upper(dataset)
    if ds == "GTSRB_RGB":
        return ("GTSRB_RGB" in m) or ("GTSRB-RGB" in m)
    if ds == "GTSRB":
        return ("GTSRB" in m) and ("GTSRB_RGB" not in m) and ("GTSRB-RGB" not in m)
    return (ds in m)


# ============================ metrics: micro/macro ===========================

def _micro_acc_from_cm(cm: np.ndarray) -> float:
    total = cm.sum(dtype=np.float64)
    return float(np.trace(cm, dtype=np.float64)) / float(total) if total > 0 else 0.0


def _macro_acc_from_cm(cm: np.ndarray) -> float:
    recalls = _per_class_acc_from_cm(cm)
    return float(np.nanmean(recalls)) if np.isfinite(recalls).any() else float("nan")


# ============================ train-like vs OOD ==============================

def _is_train_like(test_case: str, model_name: str = "") -> Optional[bool]:
    """Same named scenario, not a claim about distributional OOD."""
    return same_scenario(model_name, test_case)


# =============================== DB schema ==================================
ANALYSIS_TRAINING_RUNS_TABLE = "analysis_training_runs"


def _ensure_column(
        conn: sqlite3.Connection,
        table: str,
        column: str,
        declaration: str,
) -> None:
    """Add a column only when it is actually missing.

    This avoids swallowing unrelated ``sqlite3.OperationalError`` exceptions
    during schema migration.
    """
    cur = conn.cursor()
    cur.execute(f"PRAGMA table_info({table})")
    existing = {row[1] for row in cur.fetchall()}
    if column in existing:
        return
    cur.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")
    conn.commit()


def _initialize_db(db_path: str) -> sqlite3.Connection:
    """
    Ensure 'evaluations' exists and always contains the newer columns:
    dataset, metric. Works for both fresh and legacy DBs.
    """
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    if conn.execute("PRAGMA user_version").fetchone()[0] == 52:
        conn.close()
        raise ValueError("Use efficiency for V5.2 snapshots")

    # Base table (legacy-compatible). If it already exists, this won't alter it.
    cur.execute("""
        CREATE TABLE IF NOT EXISTS evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model TEXT NOT NULL,
            test_case TEXT NOT NULL,
            accuracy REAL NOT NULL,
            avg REAL,
            median REAL,
            min REAL,
            max REAL,
            std REAL,
            train_time REAL,
            perf_per_time REAL
        )
    """)
    conn.commit()

    # ---- MIGRATIONS (idempotent) ----
    for column, declaration in (
        ("avg", "REAL"),
        ("median", "REAL"),
        ("min", "REAL"),
        ("max", "REAL"),
        ("std", "REAL"),
        ("train_time", "REAL"),
        ("perf_per_time", "REAL"),
        ("dataset", "TEXT"),
        ("metric", "TEXT"),
    ):
        _ensure_column(conn, "evaluations", column, declaration)

    return conn


def _ensure_eval_extra_cols(db_path: str):
    conn = _initialize_db(db_path)
    conn.close()


def ensure_indices(db_path: str):
    # Ensure legacy DBs have all columns before creating indexes on them.
    migration_conn = _initialize_db(db_path)
    migration_conn.close()

    conn = sqlite3.connect(db_path);
    cur = conn.cursor()
    cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='evaluations'")
    if not cur.fetchone():
        conn.close()
        return
    cur.execute("CREATE INDEX IF NOT EXISTS idx_eval_model   ON evaluations(model)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_eval_dataset ON evaluations(dataset)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_eval_metric  ON evaluations(metric)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_eval_m_t     ON evaluations(model, test_case)")
    conn.commit();
    conn.close()


def create_training_runs_table(db_path: str) -> None:
    """Create the matrix-analyzer training-time cache.

    The ingestion subsystem already owns a table named ``training_runs`` with a
    different schema. Older analyzer code dropped that table, destroying the
    richer ingestion metadata. Keep analyzer-derived timing data in a separate
    table instead.
    """
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(f"DROP TABLE IF EXISTS {ANALYSIS_TRAINING_RUNS_TABLE}")
    cur.execute(f"""
        CREATE TABLE {ANALYSIS_TRAINING_RUNS_TABLE} (
            model TEXT PRIMARY KEY,
            log_file TEXT,
            total_train_time REAL
        )
    """)
    conn.commit()
    conn.close()
    print(f"✅ Created table: {ANALYSIS_TRAINING_RUNS_TABLE}")
    ensure_indices(db_path)


def compute_training_times(db_path: str) -> None:
    """
    Sum 'elapsed_time' from 'training_logs' and insert into 'training_runs'.
    """
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute("""
        SELECT name FROM sqlite_master
        WHERE type='table' AND name='training_logs'
    """)
    if not cur.fetchone():
        cur.execute(f"DELETE FROM {ANALYSIS_TRAINING_RUNS_TABLE}")
        conn.commit()
        print("⚠️ Table 'training_logs' not found. Training times will be NULL.")
        conn.close()
        return

    # Legacy compatibility only. Refresh even if the source became empty.
    try:
        conn.execute("BEGIN IMMEDIATE")
        groups = defaultdict(list)
        for log_file, seconds in cur.execute("SELECT log_file, elapsed_time FROM training_logs"):
            groups[log_file].append(seconds)
        cur.execute(f"DELETE FROM {ANALYSIS_TRAINING_RUNS_TABLE}")
        for name, durations in groups.items():
            if all(t is not None and math.isfinite(t) and t > 0 for t in durations):
                cur.execute(f"INSERT INTO {ANALYSIS_TRAINING_RUNS_TABLE} VALUES (?,?,?)",
                            (name.removesuffix("_train.txt"), name, math.fsum(durations)))
        conn.commit()
    finally:
        conn.close()


def _training_time_map(cur: sqlite3.Cursor) -> Dict[str, Optional[float]]:
    """Return model -> training time from the analyzer cache or legacy table."""
    cur.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (ANALYSIS_TRAINING_RUNS_TABLE,),
    )
    if cur.fetchone():
        cur.execute(
            f"SELECT model, total_train_time FROM {ANALYSIS_TRAINING_RUNS_TABLE}"
        )
        return {
            model: (float(total_time) if total_time is not None else None)
            for model, total_time in cur.fetchall()
        }

    # Backward compatibility for callers/tests that provide the old analyzer
    # training_runs(model, ..., total_train_time) schema directly.
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='training_runs'")
    if not cur.fetchone():
        return {}
    cur.execute("PRAGMA table_info(training_runs)")
    columns = {row[1] for row in cur.fetchall()}
    if {"model", "total_train_time"}.issubset(columns):
        cur.execute("SELECT model, total_train_time FROM training_runs")
        return {
            model: (float(total_time) if total_time is not None else None)
            for model, total_time in cur.fetchall()
        }
    return {}


# ========================== ingestion from confusion matrices ===============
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

    # Group accuracies by model.
    acc_by_model: Dict[str, List[float]] = defaultdict(list)
    for model, _, accuracy in raw:
        acc_by_model[model].append(accuracy)

    if not raw:
        raise ValueError(f"No matching confusion matrices for {dataset} in {cm_root}")

    with closing(_initialize_db(db_path)) as conn, conn:
        cur = conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        time_map = _training_time_map(cur) if legacy_timing else {}
        # Build enriched rows.
        rows_to_insert = []
        for model, test_case, accuracy in raw:
            accs = acc_by_model[model]
            avg_ = mean(accs)
            med_ = median(accs)
            min_ = min(accs)
            max_ = max(accs)
            std_ = stdev(accs) if len(accs) > 1 else 0.0

            train_time = time_map.get(model)
            perf_per_time = (
                accuracy / train_time
                if train_time is not None and train_time > 0
                else None
            )

            rows_to_insert.append(
                (
                    model,
                    test_case,
                    accuracy,
                    avg_,
                    med_,
                    min_,
                    max_,
                    std_,
                    train_time,
                    perf_per_time,
                    dataset,
                    metric,
                )
            )

        # Import is a complete snapshot of the selected dataset/metric.
        # Validate before deletion and roll back all writes on any SQL failure.
        previous = set(cur.execute("SELECT model, test_case FROM evaluations WHERE dataset = ? AND metric = ?", (dataset, metric)))
        incoming = {(m,t) for m,t,_ in raw}
        missing = previous - incoming
        if missing and not clear_dataset:
            raise ValueError(f"Source snapshot omits {len(missing)} stored pairs for {dataset}/{metric}; use --clear only if replacement is intentional")
        cur.execute("DELETE FROM evaluations WHERE dataset = ? AND metric = ?", (dataset, metric))
        if metric == "micro":
            cur.executemany("DELETE FROM evaluations WHERE dataset IS NULL AND metric IS NULL AND model = ? AND test_case = ?", [(m,t) for m,t,_ in raw])
        cur.executemany(
            """
            INSERT INTO evaluations (
                model, test_case, accuracy,
                avg, median, min, max, std,
                train_time, perf_per_time,
                dataset, metric
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows_to_insert,
        )
    print(f"✅ Saved {len(rows_to_insert)} rows into evaluations (dataset={dataset}, metric={metric}, db: {db_path})")


# ========================== queries & helpers (report) ======================

def _table_has_column(cur: sqlite3.Cursor, table: str, column: str) -> bool:
    cur.execute(f"PRAGMA table_info({table})")
    return any(row[1] == column for row in cur.fetchall())


def _fetch_eval_rows(db_path: str, dataset: str, metric: Optional[str] = None):
    return [(m, a) for m, _, a in _fetch_eval_rows_full(db_path, dataset, metric)]


def _fetch_eval_rows_full(db_path: str, dataset: str, metric: Optional[str] = None):
    metric = _normalize_metric(metric)
    with closing(sqlite3.connect(db_path)) as conn:
        cur = conn.cursor()
        if _table_has_column(cur, "evaluations", "dataset") and _table_has_column(cur, "evaluations", "metric"):
            rows = cur.execute("SELECT model, test_case, accuracy FROM evaluations WHERE dataset = ? AND metric = ?", (dataset, metric)).fetchall()
            if not rows and metric == "micro":
                rows = [r for r in cur.execute("SELECT model, test_case, accuracy FROM evaluations WHERE dataset IS NULL AND metric IS NULL") if _model_belongs_to_dataset(r[0], dataset)]
        elif metric == "micro":
            rows = [r for r in cur.execute("SELECT model, test_case, accuracy FROM evaluations") if _model_belongs_to_dataset(r[0], dataset)]
        else:
            rows = []
    if len({(m,t) for m,t,_ in rows}) != len(rows):
        raise ValueError("Duplicate model/test evaluation rows; re-import a clean snapshot")
    if any(not math.isfinite(a) or not 0 <= a <= 1 for _,_,a in rows):
        raise ValueError("Invalid stored accuracy")
    return rows


def _fetch_train_times(db_path: str) -> Dict[str, float]:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    d = {
        model: float(total_time)
        for model, total_time in _training_time_map(cur).items()
        if total_time is not None
    }
    conn.close()
    return d


def _export_gap_train_test(db_path: str, dataset: str, export_dir: Optional[str], metric: Optional[str] = None):
    if not export_dir:
        return
    rows = _fetch_eval_rows_full(db_path, dataset, metric)
    per_model: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {"trainlike": [], "ood": []})
    for m, t, a in rows:
        same = _is_train_like(t, m)
        if same is not None:
            per_model[m]["trainlike" if same else "ood"].append(a)
    out = []
    for m, parts in per_model.items():
        tl, od = parts["trainlike"], parts["ood"]
        if tl and od:
            gap = mean(tl) - mean(od)
            out.append((m, gap, mean(tl), mean(od)))
    out.sort(key=lambda r: -r[1])  # biggest gap first
    _write_csv(os.path.join(export_dir, "scenario_gap.csv"), out, ["model", "gap", "avg_same_scenario", "avg_other_scenario"])


def _print_extended_stats(acc_by_model: Dict[str, List[float]], export_dir: Optional[str] = None, top_n=None):
    tab = _extended_stats_table(acc_by_model)
    print("\n📈 Extended stats per model (quality):")
    for s in tab[:top_n]:
        print(
            f"🧪 {s['model']}: avg={s['avg']:.4f}, median={s['median']:.4f}, "
            f"min={s['min']:.4f}, max={s['max']:.4f}, std={s['std']:.4f}, "
            f"robust_mean={s['robust_mean']:.4f}, iqr={s['iqr']:.4f}"
        )
    if export_dir:
        _write_csv(
            os.path.join(export_dir, "ranking_quality.csv"),
            [(s["model"], s["avg"], s["median"], s["min"], s["max"], s["std"], s["robust_mean"], s["iqr"]) for s in
             tab],
            ["model", "avg", "median", "min", "max", "std", "robust_mean", "iqr"]
        )


def _print_gap_train_test(db_path: str, dataset: str, metric: Optional[str] = None):
    rows = _fetch_eval_rows_full(db_path, dataset, metric)
    if not rows:
        return
    per_model: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {"trainlike": [], "ood": []})
    for m, t, a in rows:
        same = _is_train_like(t, m)
        if same is not None:
            per_model[m]["trainlike" if same else "ood"].append(a)
    print("\n🔀 Same-scenario vs other-scenario gap:")
    for m, parts in per_model.items():
        tl = parts["trainlike"];
        od = parts["ood"]
        if tl and od:
            gap = mean(tl) - mean(od)
            print(f"🪢 {m}: gap={gap:.4f} (same={mean(tl):.4f}, other={mean(od):.4f})")


# ============================= time-aware stats ==============================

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


def _print_extended_stats_per_time(
        acc_by_model: Dict[str, List[float]],
        train_times: Dict[str, float],
        export_dir: Optional[str] = None,
        top_n=None,
) -> None:
    rows = []
    for model, accs in acc_by_model.items():
        t = train_times.get(model)
        if not t or not math.isfinite(t) or t <= 0:
            continue
        perfs = [a / t for a in accs if a is not None]
        if not perfs:
            continue
        rows.append({
            "model": model,
            "avg_perf": mean(accs) / t,
            "median_perf": median(perfs),
            "min_perf": min(perfs),
            "max_perf": max(perfs),
            "std_perf": stdev(perfs) if len(perfs) > 1 else 0.0,
            "time": t,
        })

    rows.sort(key=lambda s: (-s["avg_perf"], -s["min_perf"], -s["median_perf"], -s["max_perf"], s["std_perf"], s["model"]))

    print("\n📈 Extended stats per model (per-time):")
    for s in rows[:top_n]:
        print(
            f"🧪 {s['model']}: "
            f"avg_perf={s['avg_perf']:.6f}, median_perf={s['median_perf']:.6f}, "
            f"min_perf={s['min_perf']:.6f}, max_perf={s['max_perf']:.6f}, "
            f"std_perf={s['std_perf']:.6f}, time={s['time']:.2f}s"
        )
    if export_dir:
        _write_csv(
            os.path.join(export_dir, "ranking_per_time.csv"),
            [(s["model"], s["avg_perf"], s["median_perf"], s["min_perf"], s["max_perf"], s["std_perf"], s["time"]) for s
             in rows],
            ["model", "avg_perf", "median_perf", "min_perf", "max_perf", "std_perf", "time_s"]
        )


def _print_time_aware_stats(
        acc_by_model: Dict[str, List[float]],
        train_times: Dict[str, float],
        alpha: float = 0.70,
        top_n: Optional[int] = None,
        export_dir: Optional[str] = None,
) -> None:
    _validate_ranking(alpha, top_n)
    eligible = {m: v for m, v in acc_by_model.items()
                if v and m in train_times and train_times[m] is not None
                and math.isfinite(train_times[m]) and train_times[m] > 0}
    avg_map = {m: mean(v) for m, v in eligible.items()}
    avg_perf = {m: a / train_times[m] for m, a in avg_map.items()}
    min_scenario_perf = {m: min(v) / train_times[m] for m, v in eligible.items()}

    norm_avg = _norm_minmax_dict(avg_map)
    norm_avg_perf = _norm_minmax_dict(avg_perf) if avg_perf else {}
    score: Dict[str, float] = {}
    for model in avg_map.keys():
        s1 = norm_avg[model]
        s2 = norm_avg_perf[model]
        score[model] = alpha * s1 + (1.0 - alpha) * s2

    def _sort_key_avgperf(m):
        return (-avg_perf.get(m, -math.inf), -min_scenario_perf.get(m, -math.inf), m)

    def _sort_key_score(m):
        return (-score.get(m, -math.inf), -avg_map.get(m, -math.inf), m)

    models = list(avg_map.keys())

    print("\n⚡ Time-aware ranking (average performance = avg/time):")
    top_avgperf = []
    for m in sorted(models, key=_sort_key_avgperf):
        t, ap, rp = train_times[m], avg_perf[m], min_scenario_perf[m]
        top_avgperf.append((m, t, ap, rp))
        if top_n is None or len(top_avgperf) <= top_n:
            print(f"🚀 {m}: train_time={t:.2f}s, avg_perf={ap:.6f}, min_scenario_perf={rp:.6f}")

    print("\n🏅 Balanced ranking (alpha-weighted quality + efficiency):")
    print(f"    score = {alpha:.2f}·norm(avg) + {1 - alpha:.2f}·norm(avg_perf)")
    top_balanced = []
    for m in sorted(models, key=_sort_key_score):
        t, ap, sc = train_times[m], avg_perf[m], score[m]
        top_balanced.append((m, sc, avg_map[m], ap, t))
        if top_n is None or len(top_balanced) <= top_n:
            print(f"🥇 {m}: score={sc:.4f}, avg={avg_map[m]:.4f}, avg_perf={ap:.6f}, time={t:.2f}s")

    if export_dir:
        _write_csv(
            os.path.join(export_dir, "ranking_timeaware_avgperf.csv"),
            [(m, ap, rp, t) for (m, t, ap, rp) in top_avgperf],
            ["model", "avg_perf", "min_scenario_perf", "time_s"]
        )
        _write_csv(
            os.path.join(export_dir, "ranking_timeaware_balanced.csv"),
            [(m, sc, avg, ap, t) for (m, sc, avg, ap, t) in top_balanced],
            ["model", "score", "avg", "avg_perf", "time_s"]
        )


def _print_balanced_ranking_per_time(
        acc_by_model: Dict[str, List[float]],
        train_times: Dict[str, float],
        alpha: float = 0.70,
        top_n: int = 20,
        export_dir: Optional[str] = None,
) -> None:
    """
    Balanced ranking based ONLY on per-time metrics:
      score = alpha·norm(avg_perf) + (1-alpha)·norm(trimmed_mean_perf)
    where:
      avg_perf    = mean(accuracy_i / time)
      trimmed_mean_perf = 10% symmetric trimmed mean of (accuracy_i / time)
    """
    _validate_ranking(alpha, top_n)
    rows = []
    for model, accs in acc_by_model.items():
        t = train_times.get(model)
        if not t or not math.isfinite(t) or t <= 0:
            continue
        perfs = [a / t for a in accs if a is not None]
        if not perfs:
            continue
        avgp = mean(accs) / t
        robp = _trimmed_mean(accs, trim=0.10) / t
        rows.append({"model": model, "avg_perf": avgp, "trimmed_mean_perf": robp, "time": t})

    if not rows:
        if export_dir:
            _write_csv(os.path.join(export_dir, "ranking_balanced_per_time.csv"), [],
                       ["model", "score", "avg_perf", "trimmed_mean_perf", "time_s"])
        print("\n⚠️ No per-time data available for balanced per-time ranking.")
        return

    min_avg = min(r["avg_perf"] for r in rows)
    max_avg = max(r["avg_perf"] for r in rows)
    min_rob = min(r["trimmed_mean_perf"] for r in rows)
    max_rob = max(r["trimmed_mean_perf"] for r in rows)
    span_avg = max(max_avg - min_avg, 1e-12)
    span_rob = max(max_rob - min_rob, 1e-12)

    for r in rows:
        r["norm_avg_perf"] = (r["avg_perf"] - min_avg) / span_avg
        r["norm_trimmed_mean_perf"] = (r["trimmed_mean_perf"] - min_rob) / span_rob
        r["score"] = alpha * r["norm_avg_perf"] + (1.0 - alpha) * r["norm_trimmed_mean_perf"]

    rows.sort(key=lambda x: (-x["score"], -x["avg_perf"], -x["trimmed_mean_perf"], x["model"]))

    print("\n🏅 Balanced ranking (per-time only):")
    print(f"    score = {alpha:.2f}·norm(avg_perf) + {1 - alpha:.2f}·norm(trimmed_mean_perf)")
    for r in rows[:top_n]:
        print(
            "🥇 {model}: score={score:.4f}, "
            "avg_perf={avg_perf:.6f}, trimmed_mean_perf={trimmed_mean_perf:.6f}, time={time:.2f}s"
            .format(**r)
        )

    if export_dir:
        _write_csv(
            os.path.join(export_dir, "ranking_balanced_per_time.csv"),
            [(r["model"], r["score"], r["avg_perf"], r["trimmed_mean_perf"], r["time"]) for r in rows],
            ["model", "score", "avg_perf", "trimmed_mean_perf", "time_s"]
        )


# ======================= rotation: Δθ, Acc(Δθ), AUCθ ========================

def _acc_vs_delta_and_auc(db_path: str, dataset: str, theta_step: int = 15,
                          out_dir: Optional[str] = None, metric: Optional[str] = None):
    xgrid = angle_grid(theta_step)
    rows = _fetch_eval_rows_full(db_path, dataset, metric)
    by_model: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
    for m, t, a in rows:
        by_model[m]  # include models with no parseable angles in coverage
        train_name, test_name = _rotation_names_for_eval(m, t)
        d = _delta_deg(train_name, test_name)
        if d is None:
            continue
        b = _bin_delta(d, theta_step)
        by_model[m][b].append(a)

    exports = []
    coverage_rows = []
    for m, bins in by_model.items():
        ys = []
        for x in xgrid:
            bucket = bins.get(x, [])
            ys.append(mean(bucket) if bucket else None)

        observed = sum(v is not None for v in ys)
        missing_bins = [x for x, v in zip(xgrid, ys) if v is None]
        coverage_rows.append(
            (m, observed, len(xgrid), observed / len(xgrid), ";".join(map(str, missing_bins)))
        )

        # Always export the actually observed curve. Missing measurements stay
        # missing; they are never forward/back-filled into synthetic results.
        if out_dir:
            _ensure_dir(out_dir)
            _write_csv(
                os.path.join(out_dir, f"acc_vs_delta_{m}.csv"),
                [[m] + ys],
                ["model"] + [f"d{x}" for x in xgrid]
            )

        # A full-range AUC/worst/SD is comparable only when every required bin
        # was actually observed.  Incomplete curves remain exported above but
        # are deliberately excluded from the ranking.
        if missing_bins:
            print(
                f"⚠️  Skipping full-range AUCθ for {m}: "
                f"missing Δθ bins {missing_bins}"
            )
            continue

        auc_norm, acc_worst, sd_theta = curve_metrics(xgrid, ys, theta_step)
        exports.append((m, auc_norm, acc_worst, sd_theta))

    exports.sort(key=lambda r: (-r[1], -r[2], r[3]))  # AUCθ desc, worst desc, SDθ asc

    if out_dir:
        _write_csv(
            os.path.join(out_dir, "auc_theta_ranking.csv"),
            [(m, a, w, s) for (m, a, w, s) in exports],
            ["model", "auc_theta_norm", "acc_worst", "sd_theta"]
        )
        _write_csv(
            os.path.join(out_dir, "auc_theta_coverage.csv"),
            coverage_rows,
            ["model", "observed_bins", "expected_bins", "coverage", "missing_bins"]
        )

    print("\n🧭 AUCθ ranking (normalized):")
    for m, a, w, s in exports[:20]:
        print(f"⦿ {m}: AUCθ={a:.4f}, worst={w:.4f}, SDθ={s:.4f}")


# ============================= legacy summary table =========================

def create_model_summary_table(db_path: str):
    """
    Optional legacy table for summaries, kept for CLI compatibility.
    """
    conn = sqlite3.connect(db_path);
    cur = conn.cursor()
    cur.execute('DROP TABLE IF EXISTS model_summary')
    cur.execute('''
        CREATE TABLE model_summary (
            model TEXT PRIMARY KEY,
            avg REAL,
            median REAL,
            min REAL,
            max REAL,
            std REAL,
            train_time REAL,
            perf_per_time REAL
        )
    ''')
    conn.commit();
    conn.close()
    print("✅ Created table: model_summary")


def compute_and_insert_model_summaries(db_path: str):
    """
    Populate 'model_summary' using 'evaluations' + 'training_runs'.
    """
    conn = sqlite3.connect(db_path);
    cur = conn.cursor()
    cur.execute('SELECT model, accuracy FROM evaluations')
    rows = cur.fetchall()

    acc_by_model: Dict[str, List[float]] = defaultdict(list)
    for model, acc in rows:
        acc_by_model[model].append(acc)

    cur.execute('SELECT model, total_train_time FROM training_runs')
    time_map = {m: t for (m, t) in cur.fetchall()}

    inserts = []
    for model, accs in acc_by_model.items():
        if not accs: continue
        avg_ = mean(accs);
        med_ = median(accs);
        min_ = min(accs);
        max_ = max(accs)
        std_ = stdev(accs) if len(accs) > 1 else 0.0
        tt = time_map.get(model)
        ppt = (avg_ / tt) if tt else None
        inserts.append((model, avg_, med_, min_, max_, std_, tt, ppt))

    if inserts:
        cur.executemany('''
            INSERT INTO model_summary (
                model, avg, median, min, max, std, train_time, perf_per_time
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', inserts)
        conn.commit()
    conn.close()
    print(f"✅ Inserted {len(inserts)} model summary rows")


# ================================ main report ===============================

def query_best_models(
        db_path: str,
        dataset: str,
        alpha: float = 0.70,
        top_n: int = 500,
        theta_step: int = 15,
        metric: Optional[str] = None,
        legacy_timing: bool = False,
) -> None:
    """
    Per-dataset report:
      - average accuracy per model
      - extended stats (quality) + CSV
      - train–test gap
      - per-time extended + time-aware + balanced per-time + CSV
      - Acc(Δθ) / AUCθ + CSV
    Exports go to: <cwd>/results/exports/<dataset>/<metric>/
    """
    angle_grid(theta_step)
    _validate_ranking(alpha, top_n)
    metric = _normalize_metric(metric)
    rows = _fetch_eval_rows(db_path, dataset, metric)
    if not rows:
        if Path(os.getcwd(), "results", "exports", dataset, metric).exists():
            raise ValueError(f"No current evaluations for {dataset}/{metric}; existing exports are stale")
        print(f"⚠️ No evaluation rows for dataset '{dataset}'.")
        return

    destination = Path(_export_root(dataset, metric))
    with _staged_export(destination) as export_root:

        # group
        acc_by_model: Dict[str, List[float]] = defaultdict(list)
        for m, a in rows:
            acc_by_model[m].append(a)

        # avg per model
        avg_list = [(m, mean(v)) for m, v in acc_by_model.items()]
        avg_list.sort(key=lambda x: -x[1])

        print("\n📊 Average accuracy per model (per-dataset):")
        for m, a in avg_list:
            print(f"🧠 {m}: {a:.4f}")
        if avg_list:
            print(f"\n🏆 Best model (by accuracy): {avg_list[0][0]} with avg accuracy: {avg_list[0][1]:.4f}")

        # quality-only extended + CSV
        _print_extended_stats(acc_by_model, export_dir=export_root)

        # train–test gap
        _print_gap_train_test(db_path, dataset, metric)

        # time-aware views
        train_times = _fetch_train_times(db_path) if legacy_timing else {}
        _print_extended_stats_per_time(acc_by_model, train_times, export_dir=export_root)
        _print_time_aware_stats(acc_by_model, train_times, alpha=alpha, top_n=top_n, export_dir=export_root)
        _print_balanced_ranking_per_time(acc_by_model, train_times, alpha=alpha, top_n=top_n, export_dir=export_root)

        # rotation stability
        delta_dir = os.path.join(export_root, "delta_curves")
        _acc_vs_delta_and_auc(db_path, dataset, theta_step=theta_step, out_dir=delta_dir, metric=metric)
        _export_gap_train_test(db_path, dataset, export_root, metric)
        Path(export_root, "MANIFEST.json").write_text(json.dumps({
            "analysis_version": "v5", "dataset": dataset, "metric": metric,
            "theta_step": theta_step, "n_pairs": len(rows), "n_models": len(acc_by_model),
            "angle_protocol": "historical midpoint scenario proxy", "imputation": False,
            "db_path": os.path.abspath(db_path),
        }, indent=2), encoding="utf-8")


def _iqr(values: List[float]) -> float:
    if not values:
        return 0.0
    arr = np.array(values, dtype=float)
    q75 = float(np.percentile(arr, 75))
    q25 = float(np.percentile(arr, 25))
    return q75 - q25


def _extended_stats_table(acc_by_model: Dict[str, List[float]]) -> List[Dict[str, float]]:
    tab = []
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


# ======== Per-class vs angle (by test-angle and by Δθ) ======================
import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt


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


def _angle_center_from_name(name: str) -> Optional[float]:
    iv = _interval_from_token(name)
    return _center_deg(iv) if iv else None


def _export_per_class_matrix(
        model: str,
        mat: np.ndarray,
        angle_bins: List[int],
        out_dir: str,
        title: str
):
    """
    mat: shape [num_classes, num_bins] in [0,1]
    angle_bins: ascending list (e.g., [0,15,...,180])
    """
    _ensure_dir(out_dir)
    # CSV (wide)
    csv_path = os.path.join(out_dir, f"{model}_per_class.csv")
    header = ["class"] + [f"{b}" for b in angle_bins]
    rows = []
    for c in range(mat.shape[0]):
        rows.append(tuple([c] + [float(x) for x in mat[c, :]]))
    _write_csv(csv_path, rows, header)

    # PNG heatmap
    png_path = os.path.join(out_dir, f"{model}_per_class.png")
    plt.figure(figsize=(14, 9), dpi=200)
    im = plt.imshow(mat, aspect="auto", vmin=0.0, vmax=1.0, origin="lower")
    plt.colorbar(im, fraction=0.046, pad=0.04, label="Per-class accuracy")
    plt.yticks(np.arange(0, mat.shape[0], max(1, mat.shape[0] // 20)))
    plt.xticks(ticks=np.arange(len(angle_bins)), labels=[str(b) for b in angle_bins], rotation=90)
    plt.xlabel("Angle bin [deg]")
    plt.ylabel("Class id")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(png_path)
    plt.close()


def export_per_class_vs_angle(
        cm_root: str,
        dataset: str,
        theta_step: int = 15,
        by_delta: bool = False,
):
    """
    Build per-class accuracy heatmaps per model:
      - by_test  : bins by test-angle center
      - by_delta : bins by Δθ(train, test)
    Exports:
      results/exports/<DATASET>/per_class_by_test/<model>_per_class.{csv,png}
      results/exports/<DATASET>/per_class_by_delta/<model>_per_class.{csv,png}
    """
    if not os.path.isdir(cm_root):
        print(f"❌ Not a directory: {cm_root}")
        return

    mode_name = "per_class_by_delta" if by_delta else "per_class_by_test"
    destination = Path("results", "exports", dataset, mode_name)
    print(f"🖨️  Exporting {mode_name} to: {destination}")
    shapes, seen = set(), set()
    angle_bins = angle_grid(theta_step) if by_delta else angle_grid(theta_step, 360)[:-1]
    with _staged_export(destination) as base_out:
        for model_dir in tqdm(sorted(os.listdir(cm_root)), desc="🎯 Per-class pass"):
            if not _model_belongs_to_dataset(model_dir, dataset):
                continue
            model_path = os.path.join(cm_root, model_dir)
            if not os.path.isdir(model_path):
                continue

            # First pass to infer number of classes
            num_classes = None
            for test_subdir in os.listdir(model_path):
                cmf = os.path.join(model_path, test_subdir, "confusion_matrix.npy")
                if os.path.exists(cmf):
                    cm = _safe_load_cm(cmf)
                    if cm is None:
                        raise ValueError(f"Invalid confusion matrix: {cmf}")
                    num_classes = cm.shape[0]
                    break
            if num_classes is None:
                continue

            # buckets: angle_bin -> list of per-class vectors
            buckets: Dict[int, List[np.ndarray]] = defaultdict(list)

            for test_subdir in sorted(os.listdir(model_path)):
                cmf = os.path.join(model_path, test_subdir, "confusion_matrix.npy")
                if not os.path.exists(cmf):
                    continue
                cm = _safe_load_cm(cmf)
                if cm is None:
                    raise ValueError(f"Invalid confusion matrix: {cmf}")
                if cm.shape[0] != num_classes:
                    raise ValueError(f"Inconsistent class count in {cmf}")
                train_name, test_name = _rotation_names_for_eval(model_dir, test_subdir)
                key = (model_dir, canonical_scenario(test_name))
                if key in seen:
                    raise ValueError(f"Duplicate model/scenario: {key}")
                seen.add(key)
                shapes.add(cm.shape)
                if len(shapes) > 1:
                    raise ValueError(f"Inconsistent class counts in {cm_root}")
                if by_delta:
                    d = _delta_deg(train_name, test_name)
                else:
                    d = _angle_center_from_name(test_name)
                if d is None:
                    continue

                b = _bin_delta(float(d), theta_step) if by_delta else int(round(d / theta_step) * theta_step) % 360
                acc_vec = _per_class_acc_from_cm(cm)
                buckets[b].append(acc_vec)

            if not buckets:
                continue

            # aggregate to matrix [C, #bins]
            mat = np.full((num_classes, len(angle_bins)), np.nan, dtype=np.float64)
            for j, b in enumerate(angle_bins):
                vecs = buckets.get(b, [])
                if not vecs:
                    continue
                V = np.stack(vecs, axis=0)  # [K, C]
                counts = np.sum(~np.isnan(V), axis=0)
                sums = np.nansum(V, axis=0)
                mat[:, j] = np.divide(
                    sums,
                    counts,
                    out=np.full(num_classes, np.nan, dtype=np.float64),
                    where=counts > 0,
                )

            # Missing class/angle observations intentionally remain NaN.  Filling
            # them from neighboring angles would fabricate measurements.

            out_dir = os.path.join(base_out)
            title = f"{model_dir} – per-class accuracy vs {'Δθ' if by_delta else 'test angle'}"
            export_name_model = model_dir.replace("/", "_").replace("\\", "_")
            _export_per_class_matrix(
                model=export_name_model,
                mat=mat,
                angle_bins=angle_bins,
                out_dir=out_dir,
                title=title
            )


def export_panel(db_path, snapshot, destination, alpha=0.7, top_n=50):
    """Export a pinned V5.2 scope. Missing checkpoint evidence excludes timing only."""
    from src.analysis.efficiency import KEY, join, digest, TOLERANCE
    _validate_ranking(alpha, top_n)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    uri = Path(db_path).resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        from src.utils.db_handler import SCHEMA_VERSION
        db.execute('BEGIN')
        if db.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
            raise ValueError("Expected a V5.2 database")
        scope = db.execute('SELECT dataset,panel,metric,snapshot FROM snapshots WHERE snapshot=?',
                           (snapshot,)).fetchone()
        if not scope:
            raise ValueError('Unknown or retired snapshot')
        common = dict(zip(KEY[:4], scope))
        scores, paths = defaultdict(list), defaultdict(set)
        for model, acc, path in db.execute(
                'SELECT model,accuracy,checkpoint_path FROM quality WHERE snapshot=? ORDER BY model,scenario',
                (snapshot,)):
            scores[model].append(acc)
            paths[model].add(path)
        quality = [dict(common, model=m, avg=mean(v),
                        checkpoint_path=next(iter(paths[m])) if len(paths[m]) == 1 else None)
                   for m, v in scores.items()]
        runs = list(db.execute('SELECT model,checkpoint_path,seconds,error FROM runs WHERE snapshot=?',
                               (snapshot,)))
        sources = list(db.execute('SELECT kind,path,sha256 FROM sources WHERE snapshot=? ORDER BY path',
                                  (snapshot,)))
    timing = [dict(common, model=m, checkpoint_path=p, time_s=t)
              for m,p,t,error in runs if t is not None and not error]
    matched, missing, extra = join(quality, timing)
    times = {r['model']: r['time_s'] for r in matched}
    evidence = {r['model']: r['checkpoint_path'] for r in quality}
    with _staged_export(destination) as folder:
        root = Path(folder)
        _print_extended_stats(scores, folder, top_n)
        _print_extended_stats_per_time(scores, times, folder, top_n)
        _print_time_aware_stats(scores, times, alpha, top_n, folder)
        _print_balanced_ranking_per_time(scores, times, alpha, top_n, folder)
        for file in root.glob('ranking*.csv'):
            with file.open(encoding='utf8', newline='') as stream:
                header, *rows = csv.reader(stream)
            _write_csv(str(file), [row + [*scope, evidence[row[0]]] for row in rows],
                       header + [*KEY[:4], 'checkpoint_path'])
        _write_csv(str(root/'sources.csv'), sources, ['kind','relative_path','sha256'])
        manifest = dict(common, version='5.2', n_pairs=sum(map(len,scores.values())),
                        n_models=len(scores), eligible=len(times), alpha=alpha, top_n_display=top_n,
                        time_s='sum of recorded epoch durations in seconds',
                        identity='unique training log and matching save/load paths for every scenario; no checkpoint byte verification',
                        tolerance=TOLERANCE, unmatched_quality=missing, unmatched_timing=extra,
                        invalid_runs={m: err for m,_,_,err in runs if err},
                        files={p.name:digest(p) for p in root.glob('*.csv')})
        (root/'MANIFEST.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    return manifest
