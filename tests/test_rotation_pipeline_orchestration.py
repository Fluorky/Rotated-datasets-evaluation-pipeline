from pathlib import Path

import numpy as np
import pytest

from src.pipelines import rotation_pipeline as rp


def _touch(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")


def test_validate_pipeline_inputs_rejects_file_as_base_or_dataset(tmp_path):
    base_file = tmp_path / "base-file"
    base_file.write_text("x")
    with pytest.raises(NotADirectoryError, match="Base path is not a directory"):
        rp.validate_pipeline_inputs(base_file, "dataset", file_format="ubyte")

    base = tmp_path / "base"
    base.mkdir()
    dataset_file = base / "dataset"
    dataset_file.write_text("x")
    with pytest.raises(NotADirectoryError, match="Dataset path is not a directory"):
        rp.validate_pipeline_inputs(base, "dataset", file_format="ubyte")


def test_validate_merge_sources_reports_missing_directories(tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    missing = tmp_path / "missing"

    with pytest.raises(FileNotFoundError, match="missing source directories"):
        rp._validate_merge_sources([existing, missing], "demo")


def test_expected_output_helpers_cover_npy_and_ubyte(tmp_path):
    assert rp._fixed_angle_expected_outputs(tmp_path, 30, "train", "npy") == [
        tmp_path / "rotated-30" / "train_images.npy",
        tmp_path / "rotated-30" / "train_labels.npy",
    ]
    assert rp._fixed_angle_expected_outputs(tmp_path, 30, "test", "ubyte") == [
        tmp_path / "rotated-30" / "test-images-idx3-ubyte",
        tmp_path / "rotated-30" / "test-labels-idx1-ubyte",
    ]

    assert rp._range_expected_outputs(tmp_path, [(0, 30)], "train", "npy") == [
        tmp_path / "rotated-0-30" / "train_images.npy",
        tmp_path / "rotated-0-30" / "train_labels.npy",
    ]
    assert rp._range_expected_outputs(tmp_path, [(0, 30)], "train", "ubyte") == [
        tmp_path / "rotated-0-30" / "train-images-idx3-ubyte",
        tmp_path / "rotated-0-30" / "train-labels-idx1-ubyte",
    ]

    assert rp._merge_expected_outputs(tmp_path / "out", ["train", "test"], "npy") == [
        tmp_path / "out" / "train_images.npy",
        tmp_path / "out" / "train_labels.npy",
        tmp_path / "out" / "test_images.npy",
        tmp_path / "out" / "test_labels.npy",
    ]


def test_rotate_fixed_angles_npy_dispatches_expected_calls(tmp_path, monkeypatch):
    calls = []

    monkeypatch.setattr(
        rp,
        "npy_paths",
        lambda base, dataset, split: (f"{base}/{dataset}/{split}_images.npy", f"{base}/{dataset}/{split}_labels.npy"),
    )
    monkeypatch.setattr(
        rp,
        "rotate_and_save_fixed_angle_npy",
        lambda images, labels, out, split, angle, overwrite=False: calls.append(
            (images, labels, Path(out), split, angle, overwrite)
        ),
    )

    rp.rotate_fixed_angles(
        tmp_path,
        "dataset",
        angles=[30, 60],
        splits=["train", "test"],
        file_format="npy",
        overwrite=True,
    )

    assert len(calls) == 4
    assert calls[0][3:] == ("train", 30, True)
    assert calls[-1][3:] == ("test", 60, True)


def test_rotate_fixed_angles_ubyte_dispatches_and_skips_complete_output(tmp_path, monkeypatch):
    calls = []
    dataset = tmp_path / "dataset"
    dataset.mkdir()

    # Complete train output should be skipped; test output remains missing and should run.
    _write_idx_pair(tmp_path / "rotated-30", "train")

    monkeypatch.setattr(
        rp,
        "rotate_and_save_fixed_angle",
        lambda inp, out, angle, overwrite=False: calls.append((Path(inp), Path(out), angle)),
    )

    rp.rotate_fixed_angles(
        tmp_path,
        "dataset",
        angles=[30],
        splits=["train", "test"],
        file_format="ubyte",
        overwrite=False,
    )

    assert len(calls) == 1
    assert calls[0][0] == dataset / "test-images-idx3-ubyte"
    assert calls[0][1] == tmp_path / "rotated-30" / "test-images-idx3-ubyte"


def test_rotate_angle_ranges_npy_dispatches_seed_per_split(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        rp,
        "npy_paths",
        lambda base, dataset, split: (f"{split}-images", f"{split}-labels"),
    )
    monkeypatch.setattr(
        rp,
        "rotate_and_save_ranges_npy",
        lambda images, labels, base_out, split, ranges, seed, overwrite=False: calls.append(
            (images, labels, Path(base_out), split, ranges, seed, overwrite)
        ),
    )

    rp.rotate_angle_ranges(
        tmp_path,
        "dataset",
        ranges=[(0, 30), (30, 60)],
        splits=["train", "test"],
        file_format="npy",
        overwrite=True,
        seed=100,
    )

    assert [call[5] for call in calls] == [100, 101]
    assert all(call[4] == [(0, 30), (30, 60)] for call in calls)
    assert all(call[6] is True for call in calls)


def test_rotate_angle_ranges_ubyte_skips_complete_split(tmp_path, monkeypatch):
    calls = []
    for start, end in [(0, 30), (30, 60)]:
        _write_idx_pair(tmp_path / f"rotated-{start}-{end}", "train")

    monkeypatch.setattr(
        rp,
        "rotate_and_save_ranges",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    rp.rotate_angle_ranges(
        tmp_path,
        "dataset",
        ranges=[(0, 30), (30, 60)],
        splits=["train"],
        file_format="ubyte",
        overwrite=False,
        seed=5,
    )
    assert calls == []


def test_predefined_merges_dispatches_all_npy_presets(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(rp, "_validate_merge_sources", lambda paths, name: None)
    monkeypatch.setattr(rp, "_guard_output", lambda expected, label, overwrite: True)
    monkeypatch.setattr(
        rp,
        "merge_npy_dirs",
        lambda inputs, out, splits, overwrite=False: calls.append(
            (list(inputs), Path(out).name, list(splits), overwrite)
        ),
    )

    ranges = [(i, i + 30) for i in range(0, 360, 30)]
    rp.predefined_merges(
        tmp_path,
        "dataset_MNIST_non_rotated",
        tmp_path / "merged",
        ranges,
        file_format="npy",
        overwrite=True,
    )

    assert len(calls) == 15
    names = {call[1] for call in calls}
    assert "merged_fixed_30" in names
    assert "merged_range_full_0_360_plus_non_rotated" in names
    assert "merged_range_180_360_plus_non_rotated" in names
    assert all(call[2] == ["train", "test"] for call in calls)
    assert all(call[3] is True for call in calls)


def test_predefined_merges_dispatches_ubyte_and_can_skip(tmp_path, monkeypatch):
    calls = []
    guard_calls = []
    monkeypatch.setattr(rp, "_validate_merge_sources", lambda paths, name: None)

    def fake_guard(expected, label, overwrite):
        guard_calls.append(label)
        return len(guard_calls) != 1  # skip first preset, run the rest

    monkeypatch.setattr(rp, "_guard_output", fake_guard)
    monkeypatch.setattr(
        rp,
        "merge_ubyte_files",
        lambda inputs, out, overwrite=False: calls.append((list(inputs), Path(out).name)),
    )

    ranges = [(i, i + 30) for i in range(0, 360, 30)]
    rp.predefined_merges(
        tmp_path,
        "dataset_MNIST_non_rotated",
        tmp_path / "merged",
        ranges,
        file_format="ubyte",
        overwrite=False,
    )

    assert len(guard_calls) == 15
    assert len(calls) == 14
    assert "merged_fixed_30" not in {name for _, name in calls}


def test_run_pipeline_orchestrates_npy_and_generates_json(tmp_path, monkeypatch):
    calls = []
    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(rp, "validate_pipeline_inputs", lambda *a, **k: calls.append("validate"))
    monkeypatch.setattr(rp, "rotate_fixed_angles", lambda *a, **k: calls.append("fixed"))
    monkeypatch.setattr(rp, "rotate_angle_ranges", lambda *a, **k: calls.append("ranges"))
    monkeypatch.setattr(rp, "predefined_merges", lambda *a, **k: calls.append("merges"))

    def fake_generate(merged_datasets_dir, output_json_path, max_tests, seed):
        calls.append(("json", Path(output_json_path), max_tests, seed))
        Path(output_json_path).write_text("{}", encoding="utf-8")

    monkeypatch.setattr(rp, "generate_train_test_scenarios", fake_generate)

    base = tmp_path / "data"
    base.mkdir()
    rp.run_pipeline(
        base,
        "dataset_GTSRB_RGB_non_rotated",
        "GTSRB_RGB",
        file_format="npy",
        max_tests=17,
        seed=123,
    )

    assert calls[:4] == ["validate", "fixed", "ranges", "merges"]
    json_call = calls[4]
    assert json_call[0] == "json"
    assert json_call[1] == Path("configs/scenarios/train_test_scenarios_GTSRB_RGB_non_rotated.json")
    assert json_call[2:] == (17, 123)


def test_run_pipeline_ubyte_renames_mnist_and_skips_existing_json(tmp_path, monkeypatch):
    calls = []
    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(rp, "rename_t10k_to_test", lambda path: calls.append(("rename", Path(path))))
    monkeypatch.setattr(rp, "validate_pipeline_inputs", lambda *a, **k: calls.append("validate"))
    monkeypatch.setattr(rp, "rotate_fixed_angles", lambda *a, **k: calls.append("fixed"))
    monkeypatch.setattr(rp, "rotate_angle_ranges", lambda *a, **k: calls.append("ranges"))
    monkeypatch.setattr(rp, "predefined_merges", lambda *a, **k: calls.append("merges"))
    monkeypatch.setattr(
        rp,
        "generate_train_test_scenarios",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("JSON should have been skipped")),
    )

    output = Path("configs/scenarios/train_test_scenarios_MNIST_non_rotated.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('{"dataset_MNIST_non_rotated": ["dataset_MNIST_non_rotated"]}', encoding="utf-8")

    base = tmp_path / "data"
    base.mkdir()
    rp.run_pipeline(
        base,
        "dataset_MNIST_non_rotated",
        "MNIST",
        file_format="ubyte",
        overwrite=False,
    )

    assert calls[0] == ("rename", base / "dataset_MNIST_non_rotated")
    assert calls[1:] == ["validate", "fixed", "ranges", "merges"]


def _write_idx_pair(folder, split):
    import struct
    folder.mkdir(parents=True,exist_ok=True)
    (folder/f'{split}-images-idx3-ubyte').write_bytes(struct.pack('>IIII',2051,1,2,2)+bytes(4))
    (folder/f'{split}-labels-idx1-ubyte').write_bytes(struct.pack('>II',2049,1)+bytes(1))
