from pathlib import Path
from collections import defaultdict
from PIL import Image
import random
import json
from src.datasets.image_sources import write_images
from src.utils.dataset_artifacts import inspect_pair
from src.analysis.report_publication import new_report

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

    if not lines or len(set(lines)) != len(lines):
        raise ValueError("Empty or duplicate LEGO inventory")
    label_map = {}
    image_entries = []

    for line in lines:
        parts = line.split()
        if len(parts)<2:
            raise ValueError(f"Invalid LEGO filename: {line}")
        class_name = " ".join(parts[:-1])
        if class_name not in label_map:
            label_map[class_name] = len(label_map)
        label = label_map[class_name]
        image_entries.append((line, label))

    if len(label_map)>256:
        raise ValueError("Too many classes for IDX")
    return image_entries, label_map


def stratified_split(entries, train_ratio=0.8, seed=RANDOM_SEED):
    """
    Stratified split per class so train and test contain the same set of classes.
    """
    entries = list(entries)
    if not 0 < train_ratio < 1 or not entries or len({p for p,_ in entries}) != len(entries):
        raise ValueError("Invalid split ratio or duplicate/empty image inventory")
    by_label = defaultdict(list)
    for path, lab in entries:
        by_label[lab].append(path)

    rng = random.Random(seed)  # nosec B311: reproducible augmentation, not cryptography
    train_entries, test_entries = [], []
    for lab, files in sorted(by_label.items()):
        files = sorted(files)
        rng.shuffle(files)
        k = int(len(files) * train_ratio)
        if not 0 < k < len(files):
            raise ValueError(f"Class {lab} cannot populate both splits")
        train_entries += [(f, lab) for f in files[:k]]
        test_entries  += [(f, lab) for f in files[k:]]

    # Not required, but nice for determinism/readability
    train_entries.sort(key=lambda x: (x[1], x[0]))
    test_entries.sort(key=lambda x: (x[1], x[0]))
    return train_entries, test_entries


def write_idx_streaming(entries, image_folder, out_prefix, img_size=(96, 96), *, overwrite=False):
    write_images(entries,image_folder,out_prefix,size=img_size,mode='L',
                 resample=Image.Resampling.LANCZOS,overwrite=overwrite)


def sanity_check_idx(images_path, labels_path):
    pair = inspect_pair(images_path,labels_path,'ubyte')
    print(f'{labels_path}: {pair.count} samples; shape={pair.shape}')
    return pair


def main():
    validation_txt = "dataset/LEGO_raw/validation.txt"
    images_root    = "dataset/LEGO_raw/dataset"
    out_root       = "dataset/LEGO/dataset_LEGO_non_rotated"


    entries, label_map = parse_validation_file(validation_txt)
    print("🔢 Total number of classes:", len(label_map))

    train_entries, test_entries = stratified_split(entries, train_ratio=0.8)

    train_classes = sorted({l for _, l in train_entries})
    test_classes  = sorted({l for _, l in test_entries})
    if train_classes != test_classes:
        raise ValueError('Classes mismatch between train and test')
    with new_report(out_root) as stage:
        write_idx_streaming(train_entries,images_root,stage/'train')
        write_idx_streaming(test_entries,images_root,stage/'test')
        (stage/'label_map.json').write_text(json.dumps(label_map,indent=2,ensure_ascii=False),encoding='utf8')
        for split in ('train','test'):
            sanity_check_idx(stage/f'{split}-images-idx3-ubyte',stage/f'{split}-labels-idx1-ubyte')
