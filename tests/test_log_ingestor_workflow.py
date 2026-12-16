from pathlib import Path

import pytest

from src.analysis import log_ingestor as li


def test_extract_config_handles_literal_eval_failure():
    assert li.extract_config("configuration: {'model': ???}") == {}


def test_parse_test_log_returns_empty_for_malformed_test_metric_line(tmp_path):
    path = tmp_path / "MNIST-model_test_on_rotated-30.txt"
    path.write_text(
        "configuration: {'model': 'm'}\n"
        "Test loss: malformed metrics\n",
        encoding="utf-8",
    )

    assert li.parse_test_log_file(path) == []


def test_plot_metrics_saves_png_under_dataset_prefix(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = [
        {
            "epoch": 1,
            "train_loss": 0.5,
            "val_loss": 0.4,
            "accuracy": 80.0,
        },
        {
            "epoch": 2,
            "train_loss": 0.3,
            "val_loss": 0.25,
            "accuracy": 90.0,
        },
    ]

    li.plot_metrics(data, "MNIST-demo_train.txt")

    assert (tmp_path / "results" / "plots" / "mnist" / "MNIST-demo_train.png").exists()


def test_plot_metrics_without_file_path_only_renders_and_closes():
    li.plot_metrics(
        [{"epoch": 1, "train_loss": 0.5, "val_loss": 0.4, "accuracy": 80.0}],
        file_path=None,
    )


def test_collect_log_files_recurses_and_excludes_launcher_content(tmp_path):
    root = tmp_path / "logs"
    nested = root / "nested"
    launcher_dir = root / "launcher_2026"
    nested.mkdir(parents=True)
    launcher_dir.mkdir(parents=True)

    (root / "train.txt").write_text("x")
    (root / "launcher_ignore.txt").write_text("x")
    (nested / "test.txt").write_text("x")
    (nested / "notes.log").write_text("x")
    (launcher_dir / "hidden.txt").write_text("x")

    files = {Path(p).name for p in li.collect_log_files(str(root))}
    assert files == {"train.txt", "test.txt"}


def test_ingest_logs_dispatches_training_test_and_empty_files(tmp_path, monkeypatch, capsys):
    db_path = tmp_path / "results.db"
    local_logs = tmp_path / "logs"
    local_logs.mkdir()

    train = str(local_logs / "train.txt")
    test = str(local_logs / "test.txt")
    empty = str(local_logs / "empty.txt")
    robocopy = str(local_logs / "robocopy_trace.txt")

    calls = []
    monkeypatch.setattr(
        li,
        "sync_wsl_logs",
        lambda source, target, overwrite=False: calls.append(("sync", source, target, overwrite)),
    )
    monkeypatch.setattr(li, "init_database", lambda path: calls.append(("init", path)))
    monkeypatch.setattr(li, "collect_log_files", lambda path: [train, test, empty, robocopy])

    training_data = [{"log_file": "train.txt"}]
    test_data = [{"log_file": "test.txt"}]

    monkeypatch.setattr(
        li,
        "parse_log_file",
        lambda path: training_data if path == train else [],
    )
    monkeypatch.setattr(
        li,
        "parse_test_log_file",
        lambda path: test_data if path == test else [],
    )
    monkeypatch.setattr(li, "plot_metrics", lambda data, path: calls.append(("plot", data, path)))
    monkeypatch.setattr(
        li,
        "insert_training_logs",
        lambda data, path, overwrite=False: calls.append(("training", data, path, overwrite)),
    )
    monkeypatch.setattr(
        li,
        "insert_training_run",
        lambda data, path, overwrite=False: calls.append(("run", data, path, overwrite)),
    )
    monkeypatch.setattr(
        li,
        "insert_test_logs",
        lambda data, path, overwrite=False: calls.append(("test", data, path, overwrite)),
    )

    li.ingest_logs(
        "wsl-source",
        str(local_logs),
        str(db_path),
        overwrite_logs=True,
        overwrite_db=True,
    )

    assert ("sync", "wsl-source", str(local_logs), True) in calls
    assert ("init", str(db_path)) in calls
    assert ("plot", training_data, train) in calls
    assert ("training", training_data, str(db_path), True) in calls
    assert ("run", training_data, str(db_path), True) in calls
    assert ("test", test_data, str(db_path), True) in calls
    assert all(robocopy not in str(call) for call in calls)
    assert "No data found in file" in capsys.readouterr().out


def test_ingest_logs_does_not_reinitialize_existing_database(tmp_path, monkeypatch):
    db_path = tmp_path / "results.db"
    db_path.write_bytes(b"already exists")
    local_logs = tmp_path / "logs"
    local_logs.mkdir()

    monkeypatch.setattr(li, "sync_wsl_logs", lambda *a, **k: None)
    monkeypatch.setattr(li, "collect_log_files", lambda path: [])
    monkeypatch.setattr(
        li,
        "init_database",
        lambda path: (_ for _ in ()).throw(AssertionError("database must not be reinitialized")),
    )

    li.ingest_logs("source", str(local_logs), str(db_path))
