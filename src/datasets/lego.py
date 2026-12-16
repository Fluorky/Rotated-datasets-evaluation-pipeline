import os
from pathlib import Path
from collections import defaultdict
import struct
import numpy as np
from PIL import Image
import random
import json
from tqdm import tqdm

RANDOM_SEED = 42


def parse_validation_file(txt_path):
    """
    Each line is a *filename* (relative to the image folder).
    Class name = everything except the last token (the last token is e.g. "078L.png").
    Example:
        "14719 flat tile corner 2x2 078L.png"
        -> class = "14719 flat tile corner 2x2"
    """
    with open(txt_path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]

    label_map = {}
    image_entries = []

    for line in lines:
        parts = line.split()
        class_name = " ".join(parts[:-1])
        if class_name not in label_map:
            label_map[class_name] = len(label_map)
        label = label_map[class_name]
        image_entries.append((line, label))

    return image_entries, label_map


def stratified_split(entries, train_ratio=0.8, seed=RANDOM_SEED):
    """
    Stratified split per class so train and test contain the same set of classes.
    """
    by_label = defaultdict(list)
    for path, lab in entries:
        by_label[lab].append(path)

    rng = random.Random(seed)
    train_entries, test_entries = [], []
    for lab, files in sorted(by_label.items()):
        files = sorted(files)
        rng.shuffle(files)
        k = int(len(files) * train_ratio)
        train_entries += [(f, lab) for f in files[:k]]
        test_entries  += [(f, lab) for f in files[k:]]

    # Not required, but nice for determinism/readability
    train_entries.sort(key=lambda x: (x[1], x[0]))
    test_entries.sort(key=lambda x: (x[1], x[0]))
    return train_entries, test_entries


def write_idx_streaming(entries, image_folder, out_prefix, img_size=(96, 96)):
    """
    Fast, streaming IDX writer (no bytes concatenation in a loop).
    """
    rows, cols = img_size
    entries = list(entries)

    missing = [Path(image_folder) / rel for rel, _ in entries if not (Path(image_folder) / rel).is_file()]
    if missing:
        preview = "\n".join(f"  - {path}" for path in missing[:20])
        more = f"\n  ... and {len(missing) - 20} more" if len(missing) > 20 else ""
        raise FileNotFoundError(
            "Cannot write a valid IDX dataset because source images are missing:\n"
            f"{preview}{more}"
        )

    invalid_labels = [label for _, label in entries if not 0 <= int(label) <= 255]
    if invalid_labels:
        raise ValueError("IDX labels must fit in uint8 (0..255).")

    n = len(entries)

    images_path = f"{out_prefix}-images-idx3-ubyte"
    labels_path = f"{out_prefix}-labels-idx1-ubyte"

    with open(images_path, "wb") as f_img, open(labels_path, "wb") as f_lab:
        # IDX headers (MNIST-like)
        f_img.write(struct.pack(">IIII", 2051, n, rows, cols))
        f_lab.write(struct.pack(">II", 2049, n))

        for rel, label in tqdm(entries, desc=f"Writing {out_prefix}", unit="img"):
            img_path = Path(image_folder) / rel
            with Image.open(img_path) as img:
                img = img.convert("L")
                img = img.resize((cols, rows), Image.Resampling.LANCZOS)
                img_np = np.array(img, dtype=np.uint8)

            f_img.write(img_np.tobytes())
            f_lab.write(struct.pack("B", label))

    print(f"✅ Wrote {n} samples to {out_prefix}")


def sanity_check_idx(images_path, labels_path):
    with open(images_path, "rb") as f:
        magic_img, num, rows, cols = struct.unpack(">IIII", f.read(16))
        image_bytes = f.read()
    with open(labels_path, "rb") as f:
        magic_lbl, num_l = struct.unpack(">II", f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)

    if magic_img != 2051 or magic_lbl != 2049:
        raise ValueError(
            f"Invalid IDX magic values: images={magic_img}, labels={magic_lbl}"
        )
    if num != num_l or num_l != len(labels):
        raise ValueError(
            f"IDX sample-count mismatch: images={num}, labels_header={num_l}, "
            f"labels_body={len(labels)}"
        )
    expected_image_bytes = num * rows * cols
    if len(image_bytes) != expected_image_bytes:
        raise ValueError(
            f"IDX image body size mismatch: expected {expected_image_bytes} bytes, "
            f"got {len(image_bytes)}"
        )
    print(
        f"{labels_path}: num={num_l}, min={labels.min()}, max={labels.max()}, "
        f"unique={len(np.unique(labels))}"
    )



def main():
    validation_txt = "dataset/LEGO_raw/validation.txt"
    images_root    = "dataset/LEGO_raw/dataset"
    out_root       = "dataset/LEGO/dataset_LEGO_non_rotated"

    os.makedirs(out_root, exist_ok=True)

    entries, label_map = parse_validation_file(validation_txt)
    print("🔢 Total number of classes:", len(label_map))

    train_entries, test_entries = stratified_split(entries, train_ratio=0.8)

    train_classes = sorted({l for _, l in train_entries})
    test_classes  = sorted({l for _, l in test_entries})
    assert train_classes == test_classes, "Classes mismatch between train and test!"
    print(f"✅ Same classes in train and test: {len(train_classes)} classes")

    write_idx_streaming(train_entries, images_root, f"{out_root}/train", img_size=(96, 96))
    write_idx_streaming(test_entries,  images_root, f"{out_root}/test",  img_size=(96, 96))

    with open(f"{out_root}/label_map.json", "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2, ensure_ascii=False)

    sanity_check_idx(f"{out_root}/train-images-idx3-ubyte", f"{out_root}/train-labels-idx1-ubyte")
    sanity_check_idx(f"{out_root}/test-images-idx3-ubyte",  f"{out_root}/test-labels-idx1-ubyte")
