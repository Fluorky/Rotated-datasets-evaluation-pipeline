"""Legacy SQLite evaluation and training-time repository."""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from statistics import mean
from statistics import median
from statistics import stdev
from typing import Dict
from typing import List
from typing import Optional, Tuple
import math
import sqlite3
from .matrix_domain import _model_belongs_to_dataset
from .matrix_options import _normalize_metric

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

    if conn.execute("PRAGMA user_version").fetchone()[0] != 0:
        conn.close()
        raise ValueError("Use scoped efficiency reports for versioned snapshots")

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
        cur.execute(f"DELETE FROM {ANALYSIS_TRAINING_RUNS_TABLE}")  # nosec B608: fixed internal table constant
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
        cur.execute(f"DELETE FROM {ANALYSIS_TRAINING_RUNS_TABLE}")  # nosec B608: fixed internal table constant
        for name, durations in groups.items():
            if all(t is not None and math.isfinite(t) and t > 0 for t in durations):
                cur.execute(f"INSERT INTO {ANALYSIS_TRAINING_RUNS_TABLE} VALUES (?,?,?)",  # nosec B608: fixed table, bound data
                            (name.removesuffix("_train.txt"), name, math.fsum(durations)))
        conn.commit()
    finally:
        conn.close()


def _training_time_map(cur: sqlite3.Cursor) -> dict[str, float | None]:
    """Return model -> training time from the analyzer cache or legacy table."""
    cur.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (ANALYSIS_TRAINING_RUNS_TABLE,),
    )
    if cur.fetchone():
        cur.execute(
            f"SELECT model, total_train_time FROM {ANALYSIS_TRAINING_RUNS_TABLE}"  # nosec B608: fixed internal table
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


def _table_has_column(cur: sqlite3.Cursor, table: str, column: str) -> bool:
    cur.execute(f"PRAGMA table_info({table})")
    return any(row[1] == column for row in cur.fetchall())


def _fetch_eval_rows(db_path: str, dataset: str, metric: str | None = None):
    return [(m, a) for m, _, a in _fetch_eval_rows_full(db_path, dataset, metric)]


def _fetch_eval_rows_full(db_path: str, dataset: str, metric: str | None = None):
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


def _fetch_train_times(db_path: str) -> dict[str, float]:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    d = {
        model: float(total_time)
        for model, total_time in _training_time_map(cur).items()
        if total_time is not None
    }
    conn.close()
    return d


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

    acc_by_model: dict[str, list[float]] = defaultdict(list)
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


def replace_evaluations(db_path: str, dataset: str, metric: str,
                        raw: list[tuple[str, str, float]], clear_dataset: bool,
                        legacy_timing: bool) -> int:
    """Replace a validated legacy dataset/metric panel in one transaction."""
    # Group accuracies by model.
    acc_by_model: dict[str, list[float]] = defaultdict(list)
    for model, _, accuracy in raw:
        acc_by_model[model].append(accuracy)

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
    return len(rows_to_insert)
