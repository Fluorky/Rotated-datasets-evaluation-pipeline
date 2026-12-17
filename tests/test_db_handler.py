import sqlite3
from contextlib import contextmanager

from src.utils import db_handler


@contextmanager
def _db(path):
    conn = sqlite3.connect(path)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _training_rows(log_file="run_train.txt", losses=(0.5, 0.4)):
    rows = []
    for epoch, loss in enumerate(losses, start=1):
        rows.append(
            {
                "model_id": "model-a",
                "log_file": log_file,
                "dataset": "MNIST",
                "augmentation_info": "none",
                "transform": "none",
                "batch_size": 32,
                "lr": 0.001,
                "epoch": epoch,
                "train_loss": loss,
                "val_loss": loss + 0.1,
                "accuracy": 80.0 + epoch,
                "elapsed_time": 1.5 * epoch,
                "total_train_time": 4.5,
            }
        )
    return rows


def _test_row(log_file="run_test.txt", accuracy=90.0):
    return {
        "model_id": "model-a",
        "log_file": log_file,
        "dataset": "MNIST",
        "augmentation_info": "rotated-30",
        "transform": "none",
        "batch_size": 32,
        "lr": 0.001,
        "test_loss": 0.2,
        "accuracy": accuracy,
        "correct": int(accuracy),
        "total": 100,
    }


def test_init_database_creates_all_ingestion_tables(tmp_path):
    db_path = tmp_path / "logs.db"

    db_handler.init_database(str(db_path))

    with _db(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        training_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(training_logs)")
        }
        run_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(training_runs)")
        }

    assert {"test_logs", "training_logs", "training_runs"}.issubset(tables)
    assert {"epoch", "train_loss", "val_loss", "accuracy", "elapsed_time"}.issubset(
        training_columns
    )
    assert {"model_id", "log_file", "total_train_time"}.issubset(run_columns)


def test_insert_training_logs_skips_duplicate_and_overwrites_when_requested(tmp_path):
    db_path = tmp_path / "logs.db"
    db_handler.init_database(str(db_path))

    original = _training_rows(losses=(0.5, 0.4))
    db_handler.insert_training_logs(original, str(db_path))

    # Duplicate insert without overwrite must leave the original rows untouched.
    duplicate = _training_rows(losses=(9.0, 9.0))
    db_handler.insert_training_logs(duplicate, str(db_path), overwrite=False)

    with _db(db_path) as conn:
        rows = conn.execute(
            "SELECT epoch, train_loss FROM training_logs ORDER BY epoch"
        ).fetchall()
    assert rows == [(1, 0.5), (2, 0.4)]

    replacement = _training_rows(losses=(0.25,))
    db_handler.insert_training_logs(replacement, str(db_path), overwrite=True)

    with _db(db_path) as conn:
        rows = conn.execute(
            "SELECT epoch, train_loss FROM training_logs ORDER BY epoch"
        ).fetchall()
    assert rows == [(1, 0.25)]


def test_insert_test_logs_skips_duplicate_and_overwrites_when_requested(tmp_path):
    db_path = tmp_path / "logs.db"
    db_handler.init_database(str(db_path))

    db_handler.insert_test_logs([_test_row(accuracy=90.0)], str(db_path))
    db_handler.insert_test_logs(
        [_test_row(accuracy=10.0)], str(db_path), overwrite=False
    )

    with _db(db_path) as conn:
        accuracy = conn.execute("SELECT accuracy FROM test_logs").fetchone()[0]
    assert accuracy == 90.0

    db_handler.insert_test_logs(
        [_test_row(accuracy=95.0)], str(db_path), overwrite=True
    )
    with _db(db_path) as conn:
        row = conn.execute(
            "SELECT accuracy, correct, total FROM test_logs"
        ).fetchone()
    assert row == (95.0, 95, 100)


def test_insert_training_run_skips_duplicate_and_overwrites_when_requested(tmp_path):
    db_path = tmp_path / "logs.db"
    db_handler.init_database(str(db_path))

    original = _training_rows(losses=(0.5, 0.4))
    original[0]["total_train_time"] = 12.5
    db_handler.insert_training_run(original, str(db_path))

    duplicate = _training_rows(losses=(0.1,))
    duplicate[0]["total_train_time"] = 99.0
    db_handler.insert_training_run(duplicate, str(db_path), overwrite=False)

    with _db(db_path) as conn:
        total = conn.execute(
            "SELECT total_train_time FROM training_runs WHERE log_file='run_train.txt'"
        ).fetchone()[0]
    assert total == 12.5

    duplicate[0]["total_train_time"] = 15.0
    db_handler.insert_training_run(duplicate, str(db_path), overwrite=True)
    with _db(db_path) as conn:
        total = conn.execute(
            "SELECT total_train_time FROM training_runs WHERE log_file='run_train.txt'"
        ).fetchone()[0]
    assert total == 15.0


def test_empty_insert_inputs_are_noops(tmp_path, capsys):
    db_path = tmp_path / "logs.db"
    db_handler.init_database(str(db_path))

    db_handler.insert_training_logs([], str(db_path))
    db_handler.insert_test_logs([], str(db_path))
    db_handler.insert_training_run([], str(db_path))

    output = capsys.readouterr().out
    assert "No training data to insert" in output
    assert "No test data to insert" in output
    assert "No training run data to insert" in output

    with _db(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM training_logs").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM test_logs").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM training_runs").fetchone()[0] == 0


def test_drop_table_removes_existing_table(tmp_path):
    db_path = tmp_path / "logs.db"
    db_handler.init_database(str(db_path))

    db_handler.drop_table("test_logs", str(db_path))

    with _db(db_path) as conn:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='test_logs'"
        ).fetchone()
    assert exists is None


def test_show_table_prints_rows_and_handles_missing_table(tmp_path, capsys):
    db_path = tmp_path / "logs.db"
    db_handler.init_database(str(db_path))
    db_handler.insert_test_logs([_test_row(accuracy=93.0)], str(db_path))

    db_handler.show_table("test_logs", str(db_path))
    output = capsys.readouterr().out
    assert "Showing table: test_logs" in output
    assert "93.0" in output

    db_handler.show_table("does_not_exist", str(db_path))
    output = capsys.readouterr().out
    assert "Error reading table `does_not_exist`" in output
