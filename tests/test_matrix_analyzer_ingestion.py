import sqlite3

import numpy as np
import pytest

from src.analysis.matrix_analyzer import collect_and_store_results


def _create_training_runs_db(db_path, rows):
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE training_runs (
            model TEXT PRIMARY KEY,
            log_file TEXT,
            total_train_time REAL
        )
        """
    )
    conn.executemany(
        """
        INSERT INTO training_runs (model, log_file, total_train_time)
        VALUES (?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    conn.close()


def _write_cm(cm_root, model, test_case, cm):
    target = cm_root / model / test_case
    target.mkdir(parents=True)
    np.save(target / "confusion_matrix.npy", np.asarray(cm))


def test_collect_and_store_results_stores_dataset_metric_and_time_fields(tmp_path):
    cm_root = tmp_path / "cm"
    db_path = tmp_path / "results.db"

    _write_cm(
        cm_root,
        model="MNIST-TestModel",
        test_case="dataset_MNIST_non_rotated",
        cm=np.array([[8, 2], [1, 9]]),
    )
    _create_training_runs_db(
        db_path,
        [("MNIST-TestModel", "MNIST-TestModel_train.txt", 10.0)],
    )

    collect_and_store_results(
        cm_root=str(cm_root),
        db_path=str(db_path),
        dataset="MNIST",
        metric="micro",
        clear_dataset=False,
    )

    conn = sqlite3.connect(db_path)
    row = conn.execute(
        """
        SELECT model, test_case, accuracy, train_time, perf_per_time, dataset, metric
        FROM evaluations
        """
    ).fetchone()
    conn.close()

    assert row[0] == "MNIST-TestModel"
    assert row[1] == "dataset_MNIST_non_rotated"
    assert row[2] == pytest.approx(17 / 20)
    assert row[3] == pytest.approx(10.0)
    assert row[4] == pytest.approx((17 / 20) / 10.0)
    assert row[5] == "MNIST"
    assert row[6] == "micro"


def test_collect_and_store_results_keeps_micro_and_macro_separate(tmp_path):
    cm_root = tmp_path / "cm"
    db_path = tmp_path / "results.db"

    # micro = 90 / 101, macro = (90/100 + 0/1) / 2 = 0.45
    _write_cm(
        cm_root,
        model="MNIST-TestModel",
        test_case="dataset_MNIST_non_rotated",
        cm=np.array([[90, 10], [1, 0]]),
    )
    _create_training_runs_db(
        db_path,
        [("MNIST-TestModel", "MNIST-TestModel_train.txt", 10.0)],
    )

    collect_and_store_results(str(cm_root), str(db_path), dataset="MNIST", metric="micro")
    collect_and_store_results(str(cm_root), str(db_path), dataset="MNIST", metric="macro")

    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        """
        SELECT metric, accuracy
        FROM evaluations
        ORDER BY metric
        """
    ).fetchall()
    conn.close()

    assert rows == [
        ("macro", pytest.approx(0.45)),
        ("micro", pytest.approx(90 / 101)),
    ]


def test_clear_dataset_deletes_only_selected_dataset_and_metric(tmp_path):
    cm_root = tmp_path / "cm"
    db_path = tmp_path / "results.db"

    _write_cm(cm_root, "MNIST-TestModel", "dataset_MNIST_non_rotated", [[8, 2], [1, 9]])
    _create_training_runs_db(
        db_path,
        [("MNIST-TestModel", "MNIST-TestModel_train.txt", 10.0)],
    )

    collect_and_store_results(str(cm_root), str(db_path), dataset="MNIST", metric="micro")
    collect_and_store_results(str(cm_root), str(db_path), dataset="MNIST", metric="macro")
    collect_and_store_results(
        str(cm_root),
        str(db_path),
        dataset="MNIST",
        metric="micro",
        clear_dataset=True,
    )

    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        """
        SELECT metric, COUNT(*)
        FROM evaluations
        GROUP BY metric
        ORDER BY metric
        """
    ).fetchall()
    conn.close()

    assert rows == [("macro", 1), ("micro", 1)]


def test_collect_and_store_results_does_not_mix_gtsrb_and_gtsrb_rgb(tmp_path):
    cm_root = tmp_path / "cm"
    db_path = tmp_path / "results.db"

    _write_cm(cm_root, "GTSRB-Model", "dataset_GTSRB_non_rotated", [[5, 0], [0, 5]])
    _write_cm(cm_root, "GTSRB_RGB-Model", "dataset_GTSRB_RGB_non_rotated", [[1, 4], [0, 5]])
    _create_training_runs_db(
        db_path,
        [
            ("GTSRB-Model", "GTSRB-Model_train.txt", 10.0),
            ("GTSRB_RGB-Model", "GTSRB_RGB-Model_train.txt", 10.0),
        ],
    )

    collect_and_store_results(str(cm_root), str(db_path), dataset="GTSRB", metric="micro")

    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT model, dataset FROM evaluations").fetchall()
    conn.close()

    assert rows == [("GTSRB-Model", "GTSRB")]


def test_collect_and_store_results_is_idempotent_for_same_natural_key(tmp_path):
    cm_root = tmp_path / "cm"
    db_path = tmp_path / "results.db"

    _write_cm(cm_root, "MNIST-TestModel", "dataset_MNIST_non_rotated", [[8, 2], [1, 9]])
    _create_training_runs_db(
        db_path,
        [("MNIST-TestModel", "MNIST-TestModel_train.txt", 10.0)],
    )

    collect_and_store_results(str(cm_root), str(db_path), dataset="MNIST", metric="micro")
    collect_and_store_results(str(cm_root), str(db_path), dataset="MNIST", metric="micro")

    conn = sqlite3.connect(db_path)
    count = conn.execute(
        """
        SELECT COUNT(*) FROM evaluations
        WHERE model=? AND test_case=? AND dataset=? AND metric=?
        """,
        ("MNIST-TestModel", "dataset_MNIST_non_rotated", "MNIST", "micro"),
    ).fetchone()[0]
    conn.close()

    assert count == 1


def test_analyzer_training_time_cache_does_not_destroy_ingestion_training_runs(tmp_path):
    from src.analysis.matrix_analyzer import create_training_runs_table

    db_path = tmp_path / "results.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE training_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_id TEXT,
            log_file TEXT UNIQUE,
            dataset TEXT,
            total_train_time REAL
        )
        """
    )
    conn.execute(
        "INSERT INTO training_runs (model_id, log_file, dataset, total_train_time) VALUES (?, ?, ?, ?)",
        ("cyresnet56", "MNIST-run_train.txt", "MNIST", 12.5),
    )
    conn.commit()
    conn.close()

    create_training_runs_table(str(db_path))

    conn = sqlite3.connect(db_path)
    original = conn.execute(
        "SELECT model_id, log_file, dataset, total_train_time FROM training_runs"
    ).fetchall()
    analysis_table = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='analysis_training_runs'"
    ).fetchone()
    conn.close()

    assert original == [("cyresnet56", "MNIST-run_train.txt", "MNIST", 12.5)]
    assert analysis_table == ("analysis_training_runs",)


def test_legacy_evaluations_schema_is_migrated_before_new_insert(tmp_path):
    db_path = tmp_path / "legacy.db"
    cm_root = tmp_path / "cm"

    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model TEXT NOT NULL,
            test_case TEXT NOT NULL,
            accuracy REAL NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO evaluations (model, test_case, accuracy) VALUES (?, ?, ?)",
        ("MNIST-Legacy", "dataset_MNIST_non_rotated", 0.5),
    )
    conn.execute(
        """
        CREATE TABLE training_runs (
            model TEXT PRIMARY KEY,
            log_file TEXT,
            total_train_time REAL
        )
        """
    )
    conn.execute(
        "INSERT INTO training_runs VALUES (?, ?, ?)",
        ("MNIST-New", "MNIST-New_train.txt", 10.0),
    )
    conn.commit()
    conn.close()

    _write_cm(cm_root, "MNIST-New", "dataset_MNIST_non_rotated", [[9, 1], [1, 9]])
    collect_and_store_results(str(cm_root), str(db_path), dataset="MNIST", metric="micro")

    conn = sqlite3.connect(db_path)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(evaluations)")}
    new_row = conn.execute(
        "SELECT avg, median, min, max, std, train_time, dataset, metric "
        "FROM evaluations WHERE model='MNIST-New'"
    ).fetchone()
    conn.close()

    assert {"avg", "median", "min", "max", "std", "train_time", "perf_per_time", "dataset", "metric"}.issubset(columns)
    assert new_row[-2:] == ("MNIST", "micro")


def test_reingesting_micro_replaces_matching_legacy_null_metadata_row(tmp_path):
    db_path = tmp_path / "legacy.db"
    cm_root = tmp_path / "cm"

    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model TEXT NOT NULL,
            test_case TEXT NOT NULL,
            accuracy REAL NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO evaluations (model, test_case, accuracy) VALUES (?, ?, ?)",
        ("MNIST-TestModel", "dataset_MNIST_non_rotated", 0.1),
    )
    conn.execute(
        "CREATE TABLE training_runs (model TEXT PRIMARY KEY, log_file TEXT, total_train_time REAL)"
    )
    conn.execute(
        "INSERT INTO training_runs VALUES (?, ?, ?)",
        ("MNIST-TestModel", "MNIST-TestModel_train.txt", 10.0),
    )
    conn.commit()
    conn.close()

    _write_cm(cm_root, "MNIST-TestModel", "dataset_MNIST_non_rotated", [[9, 1], [1, 9]])
    collect_and_store_results(str(cm_root), str(db_path), dataset="MNIST", metric="micro")

    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT accuracy, dataset, metric FROM evaluations WHERE model='MNIST-TestModel'"
    ).fetchall()
    conn.close()

    assert rows == [(pytest.approx(0.9), "MNIST", "micro")]
