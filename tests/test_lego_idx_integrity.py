from pathlib import Path

import pytest

from src.datasets.lego import write_idx_streaming


def test_write_idx_streaming_refuses_missing_source_images(tmp_path):
    image_root = tmp_path / "images"
    image_root.mkdir()
    out_prefix = tmp_path / "out" / "train"
    out_prefix.parent.mkdir()

    with pytest.raises(FileNotFoundError, match="source images are missing"):
        write_idx_streaming(
            [("missing.png", 0)],
            image_root,
            str(out_prefix),
            img_size=(8, 8),
        )

    assert not Path(f"{out_prefix}-images-idx3-ubyte").exists()
    assert not Path(f"{out_prefix}-labels-idx1-ubyte").exists()
