from contextlib import contextmanager
import csv
import sqlite3

import numpy as np
import pytest

from src.analysis import matrix_analyzer as ma


@contextmanager
def _db(path):
    conn = sqlite3.connect(path)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _make_eval_db(db_path):
    conn = ma._initialize_db(str(db_path))
    conn.close()
    return db_path


def _insert_eval_rows(db_path, rows):
    with _db(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO evaluations (
                model, test_case, accuracy,
                avg, median, min, max, std,
                train_time, perf_per_time, dataset, metric
            ) VALUES (?, ?, ?, NULL, NULL, NULL, NULL, NULL, NULL, NULL, ?, ?)
            """,
            rows,
        )


def _create_analysis_times(db_path, rows):
    ma.create_training_runs_table(str(db_path))
    with _db(db_path) as conn:
        conn.executemany(
            f"INSERT INTO {ma.ANALYSIS_TRAINING_RUNS_TABLE} "
            "(model, log_file, total_train_time) VALUES (?, ?, ?)",
            rows,
        )


def test_tee_to_file_mirrors_stdout(tmp_path, capsys):
    log_path = tmp_path / "logs" / "report.log"

    with ma.tee_to_file(str(log_path)):
        print("hello analyzer")

    assert "hello analyzer" in capsys.readouterr().out
    assert log_path.read_text(encoding="utf-8").strip() == "hello analyzer"


def test_tee_to_file_accepts_bare_filename(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with ma.tee_to_file("report.log"):
        print("bare filename works")

    assert (tmp_path / "report.log").read_text(encoding="utf-8").strip() == "bare filename works"


def test_write_csv_creates_parent_and_writes_header(tmp_path):
    path = tmp_path / "nested" / "report.csv"

    ma._write_csv(str(path), [("m1", 0.9), ("m2", 0.8)], ["model", "acc"])

    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows == [["model", "acc"], ["m1", "0.9"], ["m2", "0.8"]]


def test_fetch_eval_rows_scopes_dataset_and_metric_and_handles_legacy_null_rows(tmp_path):
    db_path = _make_eval_db(tmp_path / "eval.db")
    _insert_eval_rows(
        db_path,
        [
            ("MNIST-A", "rotated-0", 0.9, "MNIST", "micro"),
            ("MNIST-A", "rotated-0", 0.7, "MNIST", "macro"),
            ("GTSRB-A", "rotated-0", 0.8, "GTSRB", "micro"),
        ],
    )
    with _db(db_path) as conn:
        conn.execute(
            "INSERT INTO evaluations (model, test_case, accuracy, dataset, metric) "
            "VALUES (?, ?, ?, NULL, NULL)",
            ("MNIST-Legacy", "rotated-90", 0.6),
        )

    micro = ma._fetch_eval_rows(str(db_path), "MNIST", "micro")
    macro = ma._fetch_eval_rows(str(db_path), "MNIST", "macro")
    full = ma._fetch_eval_rows_full(str(db_path), "MNIST", "micro")

    assert micro == [("MNIST-A", 0.9)]
    assert macro == [("MNIST-A", 0.7)]
    assert sorted(full) == [
        ("MNIST-A", "rotated-0", 0.9),
    ]


def test_fetch_eval_rows_supports_legacy_schema_without_dataset_columns(tmp_path):
    db_path = tmp_path / "legacy.db"
    with _db(db_path) as conn:
        conn.execute(
            "CREATE TABLE evaluations (model TEXT, test_case TEXT, accuracy REAL)"
        )
        conn.executemany(
            "INSERT INTO evaluations VALUES (?, ?, ?)",
            [
                ("MNIST-A", "rotated-0", 0.9),
                ("GTSRB-A", "rotated-0", 0.8),
            ],
        )

    assert ma._fetch_eval_rows(str(db_path), "MNIST", "micro") == [
        ("MNIST-A", 0.9)
    ]
    assert ma._fetch_eval_rows_full(str(db_path), "GTSRB", "micro") == [
        ("GTSRB-A", "rotated-0", 0.8)
    ]


def test_compute_training_times_aggregates_epochs_into_analyzer_cache(tmp_path):
    db_path = tmp_path / "times.db"
    ma.create_training_runs_table(str(db_path))
    with _db(db_path) as conn:
        conn.execute(
            "CREATE TABLE training_logs (log_file TEXT, elapsed_time REAL)"
        )
        conn.executemany(
            "INSERT INTO training_logs VALUES (?, ?)",
            [
                ("MNIST-Model_train.txt", 1.25),
                ("MNIST-Model_train.txt", 2.50),
                ("custom.log", 4.0),
            ],
        )

    ma.compute_training_times(str(db_path))

    with _db(db_path) as conn:
        rows = conn.execute(
            f"SELECT model, log_file, total_train_time FROM {ma.ANALYSIS_TRAINING_RUNS_TABLE} "
            "ORDER BY model"
        ).fetchall()
    assert rows == [
        ("MNIST-Model", "MNIST-Model_train.txt", 3.75),
        ("custom.log", "custom.log", 4.0),
    ]
    assert ma._fetch_train_times(str(db_path)) == {
        "MNIST-Model": 3.75,
        "custom.log": 4.0,
    }


def test_compute_training_times_without_training_logs_is_safe(tmp_path, capsys):
    db_path = tmp_path / "times.db"
    ma.create_training_runs_table(str(db_path))

    ma.compute_training_times(str(db_path))

    assert "training_logs' not found" in capsys.readouterr().out
    assert ma._fetch_train_times(str(db_path)) == {}


def test_training_time_map_falls_back_to_legacy_analyzer_schema(tmp_path):
    db_path = tmp_path / "legacy-times.db"
    with _db(db_path) as conn:
        conn.execute(
            "CREATE TABLE training_runs (model TEXT PRIMARY KEY, log_file TEXT, total_train_time REAL)"
        )
        conn.executemany(
            "INSERT INTO training_runs VALUES (?, ?, ?)",
            [
                ("MNIST-A", "a_train.txt", 10.0),
                ("MNIST-B", "b_train.txt", None),
            ],
        )

    assert ma._fetch_train_times(str(db_path)) == {"MNIST-A": 10.0}


def test_training_time_map_ignores_rich_ingestion_schema_without_model_column(tmp_path):
    db_path = tmp_path / "rich-times.db"
    with _db(db_path) as conn:
        conn.execute(
            "CREATE TABLE training_runs (model_id TEXT, log_file TEXT, total_train_time REAL)"
        )
        conn.execute(
            "INSERT INTO training_runs VALUES ('m1', 'a_train.txt', 10.0)"
        )

    assert ma._fetch_train_times(str(db_path)) == {}


def test_statistical_helpers_cover_edge_cases_and_sorting():
    assert ma._norm_minmax_dict({}) == {}
    assert ma._norm_minmax_dict({"a": 5.0, "b": 5.0}) == {"a": 0.0, "b": 0.0}
    assert ma._norm_minmax_dict({"a": 1.0, "b": 3.0}) == {"a": 0.0, "b": 1.0}

    assert ma._trimmed_mean([]) == 0.0
    assert ma._trimmed_mean([0.0, 1.0, 2.0, 100.0], trim=0.25) == pytest.approx(1.5)
    assert ma._iqr([]) == 0.0
    assert ma._iqr([0.0, 1.0, 2.0, 3.0]) == pytest.approx(1.5)

    table = ma._extended_stats_table(
        {
            "better": [0.9, 0.8, None],
            "worse": [0.5, 0.6],
            "empty": [None],
        }
    )
    assert [row["model"] for row in table] == ["better", "worse"]
    assert table[0]["avg"] == pytest.approx(0.85)
    assert table[0]["min"] == pytest.approx(0.8)


def test_report_helpers_export_expected_csvs(tmp_path):
    acc_by_model = {
        "fast": [0.8, 0.9, 0.7],
        "slow": [0.9, 0.95, 0.85],
        "missing-time": [0.99],
    }
    train_times = {"fast": 10.0, "slow": 100.0, "missing-time": 0.0}

    ma._print_extended_stats(acc_by_model, str(tmp_path))
    ma._print_extended_stats_per_time(acc_by_model, train_times, str(tmp_path))
    ma._print_time_aware_stats(
        acc_by_model, train_times, alpha=0.6, top_n=10, export_dir=str(tmp_path)
    )
    ma._print_balanced_ranking_per_time(
        acc_by_model, train_times, alpha=0.6, top_n=10, export_dir=str(tmp_path)
    )

    expected = {
        "ranking_quality.csv",
        "ranking_per_time.csv",
        "ranking_timeaware_avgperf.csv",
        "ranking_timeaware_balanced.csv",
        "ranking_balanced_per_time.csv",
    }
    assert expected.issubset({path.name for path in tmp_path.iterdir()})

    with (tmp_path / "ranking_timeaware_avgperf.csv").open(
        newline="", encoding="utf-8"
    ) as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["model"] == "fast"
    assert {row["model"] for row in rows} == {"fast", "slow"}


def test_balanced_per_time_handles_no_usable_timing_data(capsys):
    ma._print_balanced_ranking_per_time(
        {"model": [0.9]}, {"model": 0.0}, alpha=0.7
    )
    assert "No per-time data available" in capsys.readouterr().out


def test_gap_export_and_print_are_dataset_and_metric_scoped(tmp_path, capsys):
    db_path = _make_eval_db(tmp_path / "eval.db")
    _insert_eval_rows(
        db_path,
        [
            ("MNIST-rotated-0", "rotated-0", 0.95, "MNIST", "micro"),
            ("MNIST-rotated-0", "rotated-90", 0.75, "MNIST", "micro"),
            ("MNIST-rotated-0", "rotated-0", 0.50, "MNIST", "macro"),
            ("GTSRB-A", "dataset_GTSRB_non_rotated", 1.00, "GTSRB", "micro"),
        ],
    )

    ma._export_gap_train_test(str(db_path), "MNIST", str(tmp_path), "micro")
    ma._print_gap_train_test(str(db_path), "MNIST", "micro")

    with (tmp_path / "scenario_gap.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["model"] == "MNIST-rotated-0"
    assert float(rows[0]["gap"]) == pytest.approx(0.20)
    assert "gap=0.2000" in capsys.readouterr().out


def test_auc_theta_uses_observed_full_grid_and_exports_files(tmp_path):
    db_path = _make_eval_db(tmp_path / "eval.db")
    model = "MNIST-rotated-0"
    _insert_eval_rows(
        db_path,
        [
            (model, "rotated-0", 1.0, "MNIST", "micro"),
            (model, "rotated-90", 0.5, "MNIST", "micro"),
            (model, "rotated-180", 0.0, "MNIST", "micro"),
        ],
    )
    out_dir = tmp_path / "delta"

    ma._acc_vs_delta_and_auc(
        str(db_path), "MNIST", theta_step=90, out_dir=str(out_dir), metric="micro"
    )

    with (out_dir / "auc_theta_ranking.csv").open(
        newline="", encoding="utf-8"
    ) as f:
        row = next(csv.DictReader(f))
    assert row["model"] == model
    # Trapezoidal area of [1.0, 0.5, 0.0] over 0..180, normalized by 180.
    assert float(row["auc_theta_norm"]) == pytest.approx(0.5)
    assert float(row["acc_worst"]) == pytest.approx(0.0)
    assert (out_dir / f"acc_vs_delta_{model}.csv").exists()
    assert (out_dir / "auc_theta_coverage.csv").exists()


def test_auc_theta_splits_real_train_test_names_before_delta(tmp_path):
    db_path = _make_eval_db(tmp_path / "eval.db")
    model = "GTSRB-RGB-custom-cyresnet56-linearpolar_rotated-120"
    _insert_eval_rows(
        db_path,
        [
            (model, "rotated-120_test_on_rotated-120", 1.0, "GTSRB_RGB", "micro"),
            (model, "rotated-120_test_on_rotated-180", 0.5, "GTSRB_RGB", "micro"),
            (model, "rotated-120_test_on_rotated-300", 0.0, "GTSRB_RGB", "micro"),
        ],
    )
    out_dir = tmp_path / "delta"

    ma._acc_vs_delta_and_auc(
        str(db_path), "GTSRB_RGB", theta_step=60, out_dir=str(out_dir), metric="micro"
    )

    with (out_dir / f"acc_vs_delta_{model}.csv").open(
        newline="", encoding="utf-8"
    ) as f:
        row = next(csv.DictReader(f))

    # 120->120 = 0°, 120->180 = 60°, 120->300 = 180°.
    assert float(row["d0"]) == pytest.approx(1.0)
    assert float(row["d60"]) == pytest.approx(0.5)
    assert float(row["d180"]) == pytest.approx(0.0)


def test_auc_theta_does_not_fill_missing_angle_bins(tmp_path, capsys):
    db_path = _make_eval_db(tmp_path / "eval.db")
    model = "MNIST-rotated-0"
    _insert_eval_rows(
        db_path,
        [
            (model, "rotated-0", 1.0, "MNIST", "micro"),
            (model, "rotated-180", 0.0, "MNIST", "micro"),
        ],
    )
    out_dir = tmp_path / "delta"

    ma._acc_vs_delta_and_auc(
        str(db_path), "MNIST", theta_step=90, out_dir=str(out_dir), metric="micro"
    )

    with (out_dir / f"acc_vs_delta_{model}.csv").open(
        newline="", encoding="utf-8"
    ) as f:
        row = next(csv.DictReader(f))
    assert row["d0"] == "1.0"
    assert row["d90"] == ""
    assert row["d180"] == "0.0"

    with (out_dir / "auc_theta_ranking.csv").open(
        newline="", encoding="utf-8"
    ) as f:
        assert list(csv.DictReader(f)) == []

    with (out_dir / "auc_theta_coverage.csv").open(
        newline="", encoding="utf-8"
    ) as f:
        coverage = next(csv.DictReader(f))
    assert coverage["observed_bins"] == "2"
    assert coverage["expected_bins"] == "3"
    assert float(coverage["coverage"]) == pytest.approx(2 / 3)
    assert coverage["missing_bins"] == "90"
    assert "Skipping full-range AUC" in capsys.readouterr().out


def test_query_best_models_runs_integrated_report_and_exports(tmp_path, monkeypatch):
    db_path = _make_eval_db(tmp_path / "eval.db")
    rows = []
    for model, values in {
        "MNIST-rotated-0-A": [0.95, 0.80, 0.60],
        "MNIST-rotated-0-B": [0.90, 0.85, 0.70],
    }.items():
        rows.extend(
            [
                (model, "dataset_MNIST_non_rotated", values[0], "MNIST", "micro"),
                (model, "rotated-90", values[1], "MNIST", "micro"),
                (model, "rotated-180", values[2], "MNIST", "micro"),
            ]
        )
    _insert_eval_rows(db_path, rows)
    _create_analysis_times(
        db_path,
        [
            ("MNIST-rotated-0-A", "a_train.txt", 10.0),
            ("MNIST-rotated-0-B", "b_train.txt", 20.0),
        ],
    )

    monkeypatch.chdir(tmp_path)
    ma.query_best_models(
        str(db_path), "MNIST", alpha=0.7, top_n=10, theta_step=90, metric="micro"
    )

    export_root = tmp_path / "results" / "exports" / "MNIST" / "micro"
    assert (export_root / "ranking_quality.csv").exists()
    assert (export_root / "ranking_per_time.csv").exists()
    assert (export_root / "ranking_timeaware_balanced.csv").exists()
    assert (export_root / "ranking_balanced_per_time.csv").exists()
    assert (export_root / "scenario_gap.csv").exists()
    assert (export_root / "delta_curves" / "auc_theta_ranking.csv").exists()


def test_query_best_models_with_no_rows_returns_without_exports(tmp_path, monkeypatch, capsys):
    db_path = _make_eval_db(tmp_path / "eval.db")
    monkeypatch.chdir(tmp_path)

    ma.query_best_models(str(db_path), "MNIST", metric="micro")

    assert "No evaluation rows" in capsys.readouterr().out
    assert not (tmp_path / "results").exists()


def test_per_class_helpers_and_export(tmp_path):
    cm = np.array([[8, 2], [0, 0]])
    values = ma._per_class_acc_from_cm(cm)
    assert values[0] == pytest.approx(0.8)
    assert np.isnan(values[1])
    assert ma._angle_center_from_name("rotated-30-60") == pytest.approx(45.0)
    assert ma._angle_center_from_name("not-an-angle") is None

    mat = np.array([[1.0, 0.8, 0.5], [0.9, 0.7, 0.4]])
    ma._export_per_class_matrix(
        "MNIST-model", mat, [0, 90, 180], str(tmp_path), "Test heatmap"
    )

    assert (tmp_path / "MNIST-model_per_class.csv").exists()
    assert (tmp_path / "MNIST-model_per_class.png").exists()


def test_export_per_class_vs_angle_aggregates_complete_grid(tmp_path, monkeypatch):
    cm_root = tmp_path / "cm"
    model = cm_root / "MNIST-rotated-0"
    for name, cm in {
        "rotated-0": [[8, 2], [1, 9]],
        "rotated-90": [[6, 4], [2, 8]],
        "rotated-180": [[5, 5], [5, 5]],
    }.items():
        target = model / name
        target.mkdir(parents=True, exist_ok=True)
        np.save(target / "confusion_matrix.npy", np.asarray(cm))

    # A model from another dataset must be ignored.
    other = cm_root / "GTSRB-rotated-0" / "rotated-0"
    other.mkdir(parents=True)
    np.save(other / "confusion_matrix.npy", np.eye(2))

    captured = {}

    def fake_export(model, mat, angle_bins, out_dir, title):
        captured["model"] = model
        captured["mat"] = mat.copy()
        captured["angle_bins"] = list(angle_bins)
        captured["title"] = title

    monkeypatch.setattr(ma, "_export_per_class_matrix", fake_export)
    monkeypatch.chdir(tmp_path)

    ma.export_per_class_vs_angle(
        str(cm_root), "MNIST", theta_step=90, by_delta=False
    )

    assert captured["model"] == "MNIST-rotated-0"
    assert captured["angle_bins"] == [0, 90, 180, 270]
    assert captured["mat"].shape == (2, 4)
    np.testing.assert_allclose(captured["mat"][0], [0.8, 0.6, 0.5, np.nan])
    np.testing.assert_allclose(captured["mat"][1], [0.9, 0.8, 0.5, np.nan])


def test_export_per_class_uses_actual_test_side_and_preserves_missing_bins(tmp_path, monkeypatch):
    cm_root = tmp_path / "cm"
    model_name = "MNIST-rotated-120"
    model = cm_root / model_name

    for name, cm in {
        "rotated-120_test_on_rotated-120": [[8, 2], [0, 0]],
        "rotated-120_test_on_rotated-180": [[6, 4], [2, 8]],
    }.items():
        target = model / name
        target.mkdir(parents=True, exist_ok=True)
        np.save(target / "confusion_matrix.npy", np.asarray(cm))

    captured = {}

    def fake_export(model, mat, angle_bins, out_dir, title):
        captured["mat"] = mat.copy()
        captured["angle_bins"] = list(angle_bins)

    monkeypatch.setattr(ma, "_export_per_class_matrix", fake_export)
    monkeypatch.chdir(tmp_path)

    ma.export_per_class_vs_angle(
        str(cm_root), "MNIST", theta_step=60, by_delta=True
    )

    assert captured["angle_bins"] == [0, 60, 120, 180]
    # Actual test sides give Δθ=0 and Δθ=60. Missing bins stay missing.
    assert captured["mat"][0, 0] == pytest.approx(0.8)
    assert captured["mat"][0, 1] == pytest.approx(0.6)
    assert np.isnan(captured["mat"][0, 2])
    assert np.isnan(captured["mat"][0, 3])
    # Class 1 had no support at Δθ=0 and must remain NaN, not be treated as 0%.
    assert np.isnan(captured["mat"][1, 0])
    assert captured["mat"][1, 1] == pytest.approx(0.8)


def test_export_per_class_vs_angle_rejects_missing_root(tmp_path, capsys):
    ma.export_per_class_vs_angle(str(tmp_path / "missing"), "MNIST")
    assert "Not a directory" in capsys.readouterr().out
