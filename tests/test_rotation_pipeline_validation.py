from pathlib import Path

import numpy as np
import pytest

from src.pipelines.rotation_pipeline import (
    _guard_output,
    _output_state,
    run_pipeline,
    validate_pipeline_inputs,
)


def _touch(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"test")


def test_validate_pipeline_inputs_rejects_missing_base_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        validate_pipeline_inputs(
            base_dir=tmp_path / "missing",
            dataset_name="dataset_MNIST_non_rotated",
            file_format="ubyte",
        )


def test_validate_pipeline_inputs_rejects_invalid_file_format(tmp_path):
    base_dir = tmp_path / "dataset"
    dataset_dir = base_dir / "dataset_MNIST_non_rotated"
    dataset_dir.mkdir(parents=True)

    with pytest.raises(ValueError):
        validate_pipeline_inputs(base_dir, "dataset_MNIST_non_rotated", file_format="jpg")


def test_validate_pipeline_inputs_rejects_missing_dataset_dir(tmp_path):
    base_dir = tmp_path / "dataset"
    base_dir.mkdir()

    with pytest.raises(FileNotFoundError):
        validate_pipeline_inputs(base_dir, "dataset_MNIST_non_rotated", file_format="ubyte")


def test_validate_pipeline_inputs_accepts_complete_ubyte_dataset_layout(tmp_path):
    base_dir = tmp_path / "dataset"
    dataset_dir = base_dir / "dataset_MNIST_non_rotated"

    for split in ["train", "test"]:
        _touch(dataset_dir / f"{split}-images-idx3-ubyte")
        _touch(dataset_dir / f"{split}-labels-idx1-ubyte")

    validate_pipeline_inputs(base_dir, "dataset_MNIST_non_rotated", file_format="ubyte")


def test_validate_pipeline_inputs_accepts_complete_npy_dataset_layout(tmp_path):
    base_dir = tmp_path / "dataset"
    dataset_dir = base_dir / "dataset_GTSRB_RGB_non_rotated"
    dataset_dir.mkdir(parents=True)

    for split in ["train", "test"]:
        np.save(dataset_dir / f"{split}_images.npy", np.zeros((1, 32, 32, 3), dtype=np.uint8))
        np.save(dataset_dir / f"{split}_labels.npy", np.array([0], dtype=np.uint8))

    validate_pipeline_inputs(base_dir, "dataset_GTSRB_RGB_non_rotated", file_format="npy")


def test_run_pipeline_applies_validation_before_heavy_work(tmp_path):
    base_dir = tmp_path / "dataset"
    dataset_dir = base_dir / "dataset_MNIST_non_rotated"
    dataset_dir.mkdir(parents=True)

    with pytest.raises(FileNotFoundError):
        run_pipeline(
            base_dir=str(base_dir),
            dataset_name="dataset_MNIST_non_rotated",
            dataset_key="MNIST",
            file_format="ubyte",
        )


def test_output_state_distinguishes_missing_partial_and_complete(tmp_path):
    files = [tmp_path / "a.txt", tmp_path / "b.txt"]
    assert _output_state(files) == "missing"

    _touch(files[0])
    assert _output_state(files) == "partial"

    _touch(files[1])
    assert _output_state(files) == "complete"


def test_guard_output_skips_complete_output_when_not_overwriting(tmp_path):
    files = [tmp_path / "a.txt", tmp_path / "b.txt"]
    for file in files:
        _touch(file)

    assert _guard_output(files, label="existing output", overwrite=False) is False


def test_guard_output_rejects_partial_output_when_not_overwriting(tmp_path):
    files = [tmp_path / "a.txt", tmp_path / "b.txt"]
    _touch(files[0])

    with pytest.raises(RuntimeError):
        _guard_output(files, label="partial output", overwrite=False)


def test_guard_output_allows_any_state_when_overwriting(tmp_path):
    files = [tmp_path / "a.txt", tmp_path / "b.txt"]
    _touch(files[0])

    assert _guard_output(files, label="partial output", overwrite=True) is True


def _write_tiny_idx_dataset(dataset_dir: Path):
    import struct

    dataset_dir.mkdir(parents=True, exist_ok=True)
    for split in ["train", "test"]:
        image = np.arange(16, dtype=np.uint8).reshape(1, 4, 4)
        with open(dataset_dir / f"{split}-images-idx3-ubyte", "wb") as f:
            f.write(struct.pack(">IIII", 2051, 1, 4, 4))
            f.write(image.tobytes())
        with open(dataset_dir / f"{split}-labels-idx1-ubyte", "wb") as f:
            f.write(struct.pack(">II", 2049, 1))
            f.write(bytes([0]))


def test_ubyte_angle_range_generation_accepts_pipeline_suffix_and_is_deterministic(tmp_path):
    from src.pipelines.rotation_pipeline import rotate_angle_ranges

    outputs = []
    for run_name in ["run1", "run2"]:
        base_dir = tmp_path / run_name
        dataset_dir = base_dir / "dataset_MNIST_non_rotated"
        _write_tiny_idx_dataset(dataset_dir)

        rotate_angle_ranges(
            base_dir=base_dir,
            dataset_name="dataset_MNIST_non_rotated",
            ranges=[(0, 30)],
            splits=["train"],
            file_format="ubyte",
            seed=123,
        )

        image_path = base_dir / "rotated-0-30" / "train-images-idx3-ubyte"
        label_path = base_dir / "rotated-0-30" / "train-labels-idx1-ubyte"
        assert image_path.exists()
        assert label_path.exists()
        outputs.append(image_path.read_bytes())

    assert outputs[0] == outputs[1]


def test_npy_merge_runs_when_output_directory_already_exists(tmp_path):
    from src.utils.handler import merge_npy_dirs

    source = tmp_path / "source"
    source.mkdir()
    np.save(source / "train_images.npy", np.zeros((2, 4, 4, 3), dtype=np.uint8))
    np.save(source / "train_labels.npy", np.array([1, 2], dtype=np.uint8))

    out = tmp_path / "out"
    out.mkdir()
    merge_npy_dirs([str(source)], str(out), ["train"])

    assert (out / "train_images.npy").exists()
    assert (out / "train_labels.npy").exists()
    assert np.load(out / "train_images.npy").shape[0] == 2


def test_generate_scenarios_always_keeps_non_rotated_baseline(tmp_path):
    import json
    from src.utils.handler import generate_train_test_scenarios

    names = ["dataset_mnist_non_rotated", "rotated-30", "rotated-60"]
    for name in names:
        directory = tmp_path / name
        _write_tiny_idx_dataset(directory)

    output = tmp_path / "scenarios.json"
    generate_train_test_scenarios(str(tmp_path), str(output), max_tests=2, seed=7)
    scenarios = json.loads(output.read_text(encoding="utf-8"))

    for train_set, test_sets in scenarios.items():
        assert train_set in test_sets
        assert "dataset_mnist_non_rotated" in test_sets


def test_rotate_images_without_rng_preserves_global_random_seed_behavior():
    import random
    from src.utils.handler import rotate_images

    images = np.arange(64, dtype=np.uint8).reshape(1, 8, 8)

    random.seed(12345)
    first = rotate_images(images, (0, 45))
    random.seed(12345)
    second = rotate_images(images, (0, 45))

    assert np.array_equal(first, second)
