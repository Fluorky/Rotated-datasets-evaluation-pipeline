import json
import random
import struct
from pathlib import Path

import numpy as np
import pytest

from src.utils import handler


def _write_idx_images(path: Path, images: np.ndarray):
    images = np.asarray(images, dtype=np.uint8)
    if images.ndim == 2:
        images = images[None, ...]
    path.parent.mkdir(parents=True, exist_ok=True)
    n, rows, cols = images.shape
    with path.open("wb") as f:
        f.write(struct.pack(">IIII", 2051, n, rows, cols))
        f.write(images.tobytes())


def _write_idx_labels(path: Path, labels):
    labels = bytes(labels)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack(">II", 2049, len(labels)))
        f.write(labels)


def _write_complete_idx_dir(path: Path, train_value=1, test_value=2):
    _write_idx_images(path / "train-images-idx3-ubyte", np.full((1, 2, 2), train_value, dtype=np.uint8))
    _write_idx_labels(path / "train-labels-idx1-ubyte", [train_value])
    _write_idx_images(path / "test-images-idx3-ubyte", np.full((1, 2, 2), test_value, dtype=np.uint8))
    _write_idx_labels(path / "test-labels-idx1-ubyte", [test_value])


def _read_idx_count(path: Path, image=True):
    with path.open("rb") as f:
        if image:
            magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
            body = f.read()
            return magic, count, rows, cols, body
        magic, count = struct.unpack(">II", f.read(8))
        return magic, count, f.read()


def test_merge_ubyte_files_merges_counts_and_accepts_t10k_alias(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_complete_idx_dir(first, train_value=1, test_value=2)

    _write_idx_images(second / "train-images-idx3-ubyte", np.full((2, 2, 2), 3, dtype=np.uint8))
    _write_idx_labels(second / "train-labels-idx1-ubyte", [3, 4])
    _write_idx_images(second / "t10k-images-idx3-ubyte", np.full((2, 2, 2), 5, dtype=np.uint8))
    _write_idx_labels(second / "t10k-labels-idx1-ubyte", [5, 6])

    out = tmp_path / "merged"
    handler.merge_ubyte_files([str(first), str(second)], str(out))

    magic, count, rows, cols, body = _read_idx_count(out / "train-images-idx3-ubyte", image=True)
    assert (magic, count, rows, cols) == (2051, 3, 2, 2)
    assert len(body) == 3 * 2 * 2

    magic, count, body = _read_idx_count(out / "train-labels-idx1-ubyte", image=False)
    assert (magic, count) == (2049, 3)
    assert body == bytes([1, 3, 4])

    assert _read_idx_count(out / "test-images-idx3-ubyte", image=True)[1] == 3
    assert _read_idx_count(out / "test-labels-idx1-ubyte", image=False)[1] == 3


def test_merge_ubyte_files_rejects_missing_source_files(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _write_idx_images(source / "train-images-idx3-ubyte", np.ones((1, 2, 2), dtype=np.uint8))
    # labels and test files deliberately missing

    out = tmp_path / "merged"
    with pytest.raises(ValueError, match="incomplete"):
        handler.merge_ubyte_files([str(source)], str(out))
    assert not (out / "train-images-idx3-ubyte").exists()
    assert not (out / "train-labels-idx1-ubyte").exists()


def test_load_save_and_fixed_angle_idx_roundtrip(tmp_path):
    source_dir = tmp_path / "dataset"
    images = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    image_path = source_dir / "train-images-idx3-ubyte"
    label_path = source_dir / "train-labels-idx1-ubyte"
    _write_idx_images(image_path, images)
    _write_idx_labels(label_path, [1, 2])

    loaded, n, rows, cols = handler.load_mnist_images(str(image_path))
    np.testing.assert_array_equal(loaded, images)
    assert (n, rows, cols) == (2, 3, 3)

    rotated = handler.rotate_images_by_angle(loaded, 0)
    np.testing.assert_array_equal(rotated, images)

    requested_output = tmp_path / "placeholder" / "train-images-idx3-ubyte"
    handler.rotate_and_save_fixed_angle(str(image_path), str(requested_output), 0)

    actual = tmp_path / "rotated-0" / "train-images-idx3-ubyte"
    actual_labels = tmp_path / "rotated-0" / "train-labels-idx1-ubyte"
    assert actual.exists()
    assert actual_labels.exists()
    roundtrip, *_ = handler.load_mnist_images(str(actual))
    np.testing.assert_array_equal(roundtrip, images)


def test_copy_labels_supports_both_splits_alias_and_errors(tmp_path):
    source = tmp_path / "source"
    target = tmp_path / "target"
    _write_idx_labels(source / "train-labels-idx1-ubyte", [1])
    _write_idx_labels(source / "t10k-labels-idx1-ubyte", [2])

    handler.copy_labels_to_folders(source, target, split=None)
    assert (target / "train-labels-idx1-ubyte").exists()
    assert (target / "test-labels-idx1-ubyte").exists()

    with pytest.raises(ValueError, match="Unsupported split"):
        handler.copy_labels_to_folders(source, target, split="validation")

    missing_source = tmp_path / "missing"
    missing_source.mkdir()
    with pytest.raises(FileNotFoundError, match="Missing label file"):
        handler.copy_labels_to_folders(missing_source, target, split="train")


def test_make_merge_name_rename_and_data_detection(tmp_path):
    assert handler.make_merge_name([
        "/tmp/dataset_mnist_rotated-30",
        "/tmp/dataset_mnist_rotated-60",
    ]) == "rotated-30_rotated-60"

    dataset = tmp_path / "mnist"
    dataset.mkdir()
    (dataset / "t10k-images-idx3-ubyte").write_bytes(b"img")
    (dataset / "t10k-labels-idx1-ubyte").write_bytes(b"lbl")
    handler.rename_t10k_to_test(str(dataset))
    assert (dataset / "test-images-idx3-ubyte").read_bytes() == b"img"
    assert (dataset / "test-labels-idx1-ubyte").read_bytes() == b"lbl"

    npy_dir = tmp_path / "npy"
    npy_dir.mkdir()
    for name in ["train_images.npy", "train_labels.npy", "test_images.npy", "test_labels.npy"]:
        np.save(npy_dir / name, np.zeros((1,2,2),dtype=np.uint8) if 'images' in name else np.array([1]))
    assert handler.has_data_files(str(npy_dir)) is True

    idx_dir = tmp_path / "idx"
    _write_complete_idx_dir(idx_dir)
    assert handler.has_data_files(str(idx_dir)) is True
    assert handler.has_data_files(str(tmp_path / "empty")) is False


def test_generate_merging_scenarios_returns_all_combinations_of_two_or_more():
    scenarios = handler.generate_merging_scenarios(["a", "b", "c"])
    assert scenarios == [
        ("a", "b"),
        ("a", "c"),
        ("b", "c"),
        ("a", "b", "c"),
    ]


def test_generate_train_test_scenarios_validation_errors(tmp_path):
    no_baseline = tmp_path / "no_baseline"
    _write_complete_idx_dir(no_baseline / "rotated-30")
    with pytest.raises(ValueError, match="No baseline"):
        handler.generate_train_test_scenarios(
            str(no_baseline), str(tmp_path / "a.json"), max_tests=2
        )

    multiple = tmp_path / "multiple"
    _write_complete_idx_dir(multiple / "dataset_a_non_rotated")
    _write_complete_idx_dir(multiple / "dataset_b_non_rotated")
    with pytest.raises(ValueError, match="exactly one baseline"):
        handler.generate_train_test_scenarios(
            str(multiple), str(tmp_path / "b.json"), max_tests=2
        )

    too_small = tmp_path / "too_small"
    _write_complete_idx_dir(too_small / "dataset_mnist_non_rotated")
    _write_complete_idx_dir(too_small / "rotated-30")
    with pytest.raises(ValueError, match="max_tests=1 is too small"):
        handler.generate_train_test_scenarios(
            str(too_small), str(tmp_path / "c.json"), max_tests=1
        )


def test_generate_train_test_scenarios_is_seeded_without_mutating_global_random(tmp_path):
    root = tmp_path / "datasets"
    for name in ["dataset_mnist_non_rotated", "rotated-30", "rotated-60", "rotated-90"]:
        _write_complete_idx_dir(root / name)

    random.seed(1234)
    before = random.getstate()
    out1 = tmp_path / "one.json"
    handler.generate_train_test_scenarios(str(root), str(out1), max_tests=3, seed=77)
    after = random.getstate()
    assert before == after

    out2 = tmp_path / "two.json"
    handler.generate_train_test_scenarios(str(root), str(out2), max_tests=3, seed=77)
    assert json.loads(out1.read_text()) == json.loads(out2.read_text())


def test_npy_path_helpers_and_shape_normalization(tmp_path):
    images, labels = handler.npy_paths(str(tmp_path), "dataset", "train")
    assert Path(images).name == "train_images.npy"
    assert Path(images).parent.name == "dataset"
    assert Path(labels).name == "train_labels.npy"
    assert Path(labels).parent.name == "dataset"

    out_images, out_labels = handler._npy_out_paths(str(tmp_path / "out"), "test")
    assert Path(out_images).parent.exists()
    assert out_images.endswith("test_images.npy")
    assert out_labels.endswith("test_labels.npy")

    hw = np.zeros((4, 5), dtype=np.uint8)
    assert handler._ensure_chw(hw).shape == (1, 1, 4, 5)

    nhw = np.zeros((2, 4, 5), dtype=np.uint8)
    assert handler._ensure_chw(nhw).shape == (2, 1, 4, 5)

    hwc = np.zeros((4, 5, 3), dtype=np.uint8)
    assert handler._ensure_chw(hwc).shape == (1, 3, 4, 5)

    nhwc = np.zeros((2, 4, 5, 3), dtype=np.uint8)
    assert handler._ensure_chw(nhwc).shape == (2, 3, 4, 5)

    nchw = np.zeros((2, 3, 4, 5), dtype=np.uint8)
    assert handler._ensure_chw(nchw).shape == (2, 3, 4, 5)

    with pytest.raises(ValueError, match="Unsupported image array shape"):
        handler._ensure_chw(np.zeros((1, 2, 3, 4, 5)))


def test_cv_rotation_helpers_preserve_shape_and_zero_degree_values():
    gray = np.arange(25, dtype=np.uint8).reshape(5, 5)
    color = np.stack([gray, gray + 1, gray + 2], axis=-1)

    gray_rot = handler._rotate_image_cv(gray, 0.0)
    color_rot = handler._rotate_image_cv(color, 0.0)
    np.testing.assert_array_equal(gray_rot, gray)
    np.testing.assert_array_equal(color_rot, color)

    gray_batch = gray[None, None, :, :]
    color_batch = np.transpose(color, (2, 0, 1))[None, ...]
    np.testing.assert_array_equal(handler._rotate_batch_nchw(gray_batch, 0.0), gray_batch)
    np.testing.assert_array_equal(handler._rotate_batch_nchw(color_batch, 0.0), color_batch)


def test_fixed_angle_npy_roundtrip_skip_and_overwrite(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    images = np.arange(50, dtype=np.uint8).reshape(2, 5, 5)
    labels = np.array([3, 4], dtype=np.int64)
    np.save(source / "train_images.npy", images)
    np.save(source / "train_labels.npy", labels)

    out = tmp_path / "out"
    handler.rotate_and_save_fixed_angle_npy(
        str(source / "train_images.npy"),
        str(source / "train_labels.npy"),
        str(out),
        "train",
        0.0,
    )
    np.testing.assert_array_equal(np.load(out / "train_images.npy"), images)
    np.testing.assert_array_equal(np.load(out / "train_labels.npy"), labels)

    # A complete but modified managed pair must not be certified or rewritten.
    np.save(out / "train_images.npy", np.full_like(images, 99))
    with pytest.raises(ValueError, match="integrity"):
        handler.rotate_and_save_fixed_angle_npy(
            str(source / "train_images.npy"), str(source / "train_labels.npy"),
            str(out), "train", 0.0, overwrite=False,
        )
    assert np.all(np.load(out / "train_images.npy") == 99)

    handler.rotate_and_save_fixed_angle_npy(
        str(source / "train_images.npy"),
        str(source / "train_labels.npy"),
        str(out),
        "train",
        0.0,
        overwrite=True,
    )
    np.testing.assert_array_equal(np.load(out / "train_images.npy"), images)


def test_fixed_angle_npy_color_returns_nhwc(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    images = np.zeros((2, 5, 5, 3), dtype=np.uint8)
    images[..., 0] = 10
    labels = np.array([0, 1])
    np.save(source / "test_images.npy", images)
    np.save(source / "test_labels.npy", labels)

    out = tmp_path / "out"
    handler.rotate_and_save_fixed_angle_npy(
        str(source / "test_images.npy"),
        str(source / "test_labels.npy"),
        str(out),
        "test",
        0.0,
    )
    result = np.load(out / "test_images.npy")
    assert result.shape == images.shape
    np.testing.assert_array_equal(result, images)


def test_range_npy_is_deterministic_and_preserves_labels(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    images = np.arange(75, dtype=np.uint8).reshape(3, 5, 5)
    labels = np.array([1, 2, 3])
    np.save(source / "train_images.npy", images)
    np.save(source / "train_labels.npy", labels)

    outputs = []
    for name in ["out1", "out2"]:
        base_out = tmp_path / name
        handler.rotate_and_save_ranges_npy(
            str(source / "train_images.npy"),
            str(source / "train_labels.npy"),
            str(base_out),
            "train",
            [(0, 30)],
            seed=123,
        )
        outputs.append(np.load(base_out / "rotated-0-30" / "train_images.npy"))
        np.testing.assert_array_equal(
            np.load(base_out / "rotated-0-30" / "train_labels.npy"), labels
        )

    np.testing.assert_array_equal(outputs[0], outputs[1])


def test_range_npy_skips_existing_complete_output(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    np.save(source / "train_images.npy", np.zeros((1, 5, 5), dtype=np.uint8))
    np.save(source / "train_labels.npy", np.array([1]))

    out_dir = tmp_path / "out" / "rotated-0-30"
    out_dir.mkdir(parents=True)
    np.save(out_dir / "train_images.npy", np.full((1, 5, 5), 7, dtype=np.uint8))
    np.save(out_dir / "train_labels.npy", np.array([9]))

    handler.rotate_and_save_ranges_npy(
        str(source / "train_images.npy"),
        str(source / "train_labels.npy"),
        str(tmp_path / "out"),
        "train",
        [(0, 30)],
        overwrite=False,
    )
    assert np.load(out_dir / "train_images.npy")[0, 0, 0] == 7
    assert np.load(out_dir / "train_labels.npy")[0] == 9


def test_merge_npy_dirs_skip_partial_and_missing_sources(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    np.save(source / "train_images.npy", np.zeros((1, 2, 2), dtype=np.uint8))
    np.save(source / "train_labels.npy", np.array([1]))

    complete = tmp_path / "complete"
    complete.mkdir()
    np.save(complete / "train_images.npy", np.full((1, 2, 2), 8, dtype=np.uint8))
    np.save(complete / "train_labels.npy", np.array([8]))
    handler.merge_npy_dirs([str(source)], str(complete), ["train"], overwrite=False)
    assert np.load(complete / "train_labels.npy")[0] == 8

    partial = tmp_path / "partial"
    partial.mkdir()
    np.save(partial / "train_images.npy", np.zeros((1, 2, 2), dtype=np.uint8))
    with pytest.raises(RuntimeError, match="Partial NPY output"):
        handler.merge_npy_dirs([str(source)], str(partial), ["train"], overwrite=False)

    empty = tmp_path / "empty"
    with pytest.raises(FileNotFoundError):
        handler.merge_npy_dirs([str(tmp_path / "missing-source")], str(empty), ["train"])
    assert not (empty / "train_images.npy").exists()
    assert not (empty / "train_labels.npy").exists()
