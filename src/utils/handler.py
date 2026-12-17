import os
import json
import random
import shutil
import struct
import itertools
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from typing import List, Tuple

import numpy as np
import cv2


def merge_ubyte_files(folders, output_folder, overwrite=False):
    """Strictly merge complete IDX pairs in the supplied source order."""
    from src.utils.dataset_artifacts import merge_pairs
    merge_pairs(list(folders), output_folder, ['train','test'], 'ubyte', overwrite=overwrite)


def load_mnist_images(filename: str) -> Tuple[np.ndarray, int, int, int]:
    """Read an IDX3 file only after validating its complete header and payload."""
    from src.utils.dataset_artifacts import idx_header
    _, n, rows, cols = idx_header(filename, True)
    with open(filename,'rb') as stream:
        stream.seek(16)
        images = np.frombuffer(stream.read(), dtype=np.uint8).reshape(n, rows, cols)
    return images, n, rows, cols


def rotate_images_by_angle(images: np.ndarray, angle: float) -> np.ndarray:
    """Rotates each image in the dataset by a given angle."""
    rotated_images = []
    for img in images:
        pil_img = Image.fromarray(img)  # Convert NumPy array to PIL Image
        rotated_img = pil_img.rotate(angle)  # Rotate the image
        rotated_images.append(np.array(rotated_img, dtype=np.uint8))  # Convert back to NumPy array

    return np.array(rotated_images)


def rotate_images(
    images: np.ndarray,
    angle_range: Tuple[float, float],
    rng: random.Random | None = None,
) -> np.ndarray:
    """Rotate every image by a uniformly sampled angle from ``angle_range``.

    A caller-provided RNG keeps dataset generation deterministic without
    mutating Python's process-global random state.
    """
    rotated_images = []
    for img in images:
        # Preserve the historical global-random behavior for direct callers,
        # while allowing the preprocessing pipeline to inject an isolated RNG.
        angle = rng.uniform(*angle_range) if rng is not None else random.uniform(*angle_range)  # nosec B311: reproducible augmentation, not cryptography
        pil_img = Image.fromarray(img)
        rotated_img = pil_img.rotate(angle)
        rotated_images.append(np.array(rotated_img, dtype=np.uint8))
    return np.array(rotated_images)


def save_mnist_images(filename: str, images: np.ndarray, num_images: int, rows: int, cols: int) -> None:
    """Saves images into an IDX3-UBYTE file."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'wb') as f:
        # Write header (magic nugitmber, number of images, rows, columns)
        f.write(struct.pack(">IIII", 2051, num_images, rows, cols))

        # Write image data
        f.write(images.tobytes())


def rotate_and_save_fixed_angle(input_path: str, output_path: str, angle: float, overwrite=False):
    """Generate and validate an IDX fixed-angle image/label pair."""
    from src.utils.dataset_artifacts import (Evidence, idx_labels_for_image, inspect_pair,
        publish_pair)
    if not np.isfinite(angle) or not 0 <= angle <= 360:
        raise ValueError('Invalid rotation angle')
    split = Path(output_path).name.removesuffix('-images-idx3-ubyte')
    source = inspect_pair(input_path, idx_labels_for_image(input_path,split), 'ubyte')
    evidence = Evidence([source]);contract = evidence.contract('fixed',split=split,angle=angle,format='ubyte')
    folder = Path(output_path).parent.parent / f'rotated-{angle}'
    def writer(a,b):
        images,n,rows,cols=load_mnist_images(input_path)
        save_mnist_images(str(a),rotate_images_by_angle(images,angle),n,rows,cols)
        shutil.copyfile(source.labels,b)
    publish_pair(folder,split,'ubyte',evidence,contract,writer,overwrite=overwrite)


def rotate_and_save_ranges(input_path: str, output_base: str, angle_ranges: list[tuple[int,int]],
                           split: str, suffix: str='-images-idx3-ubyte', seed: int=1337,
                           overwrite=False):
    """Preserve the historical RNG sequence, including skipped verified ranges."""
    from src.utils.dataset_artifacts import (Evidence, idx_labels_for_image, inspect_pair,
        publish_pair, pair_state)
    if suffix!='-images-idx3-ubyte':
        raise ValueError('Unsupported IDX image suffix')
    ranges = _validated_ranges(angle_ranges)
    source = inspect_pair(input_path,idx_labels_for_image(input_path,split),'ubyte')
    evidence=Evidence([source]);contract=evidence.contract('ranges',split=split,seed=seed,
        ranges=[list(r) for r in ranges],format='ubyte')
    plans=[(Path(output_base)/f'rotated-{a}-{b}',a,b) for a,b in ranges]
    states=[pair_state(folder,split,'ubyte',contract) for folder,_,_ in plans] if not overwrite else ['missing']*len(plans)
    if 'legacy' in states and 'missing' in states:
        raise ValueError('Cannot resume unverified legacy range')
    images,n,rows,cols=load_mnist_images(input_path)
    rng=random.Random(seed)  # nosec B311: reproducible augmentation, not cryptography
    for (folder,a,b),state in zip(plans,states):
        if state!='missing' and not overwrite:
            for _ in range(n):rng.uniform(a,b)
            continue
        def writer(x,y,a=a,b=b):
            save_mnist_images(str(x),rotate_images(images,(a,b),rng=rng),n,rows,cols)
            shutil.copyfile(source.labels,y)
        if not publish_pair(folder,split,'ubyte',evidence,contract,writer,overwrite=overwrite):
            # Another cooperative writer completed this range after preflight.
            for _ in range(n):rng.uniform(a,b)


def copy_labels_to_folders(source_folder, target_folder, split: str | None = None):
    """
    Copy label files (train-labels and t10k-labels) from source_folder to each folder in target_folders.

    Args:
        source_folder (str): Path to the folder where label files are located.
        target_folder (str): List of target folder paths to copy labels into.
    """
    if split is None:
        requested = {
            "train": ["train-labels-idx1-ubyte"],
            "test": ["test-labels-idx1-ubyte", "t10k-labels-idx1-ubyte"],
        }
    elif split == "train":
        requested = {"train": ["train-labels-idx1-ubyte"]}
    elif split == "test":
        requested = {"test": ["test-labels-idx1-ubyte", "t10k-labels-idx1-ubyte"]}
    else:
        raise ValueError(f"Unsupported split for IDX labels: {split!r}")

    for output_split, candidates in requested.items():
        source = next(
            (Path(source_folder) / name for name in candidates if (Path(source_folder) / name).exists()),
            None,
        )
        if source is None:
            raise FileNotFoundError(
                f"Missing label file for split={output_split!r} in {source_folder}. "
                f"Expected one of: {', '.join(candidates)}"
            )

        destination = Path(target_folder) / f"{output_split}-labels-idx1-ubyte"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        print(f"✅ Copied {source.name} → {destination.name}")



# Function to make a safe folder name
def make_merge_name(folders):
    names = []
    for path in folders:
        last = os.path.basename(path)
        last = last.replace("dataset_mnist_", "")  # Remove common prefixes
        names.append(last)
    return "_".join(names)

def rename_t10k_to_test(dataset_dir: str):
    """Rename original MNIST t10k files to test equivalents."""
    mapping = {
        "t10k-images-idx3-ubyte": "test-images-idx3-ubyte",
        "t10k-labels-idx1-ubyte": "test-labels-idx1-ubyte"
    }

    for old_name, new_name in mapping.items():
        old_path = Path(dataset_dir) / old_name
        new_path = Path(dataset_dir) / new_name
        if old_path.exists() and not new_path.exists():
            old_path.rename(new_path)
            print(f"🔁 Renamed {old_name} → {new_name}")

def has_data_files(directory: str) -> bool:
    """Discover complete, structurally valid datasets; reject ambiguous inputs."""
    from src.utils.dataset_artifacts import output_pair, pair_state, lock_path
    path=Path(directory)
    if not path.is_dir():
        return False
    present=[]
    for fmt in ('npy','ubyte'):
        files=[p for split in ('train','test') for p in output_pair(path,split,fmt)]
        if any(p.exists() for p in files):
            if not all(p.is_file() for p in files):
                raise ValueError(f'Incomplete dataset: {path}')
            present.append(fmt)
    if any(lock_path(path,split).exists() for split in ('train','test')):
        raise RuntimeError(f'Active or interrupted generation: {path}')
    if len(present)>1:
        raise ValueError(f'Ambiguous dataset format: {path}')
    if not present:
        return False
    for split in ('train','test'):
        pair_state(path,split,present[0],warn=False)
    return True


# Function to create all combinations
def generate_merging_scenarios(all_folders):
    scenarios = []
    for r in range(2, len(all_folders) + 1):  # All combinations of 2 to all
        for combo in itertools.combinations(all_folders, r):
            scenarios.append(combo)
    return scenarios


def generate_train_test_scenarios(
        merged_datasets_dir: str,
        output_json_path: str,
        max_tests: int = 20,
        seed: int = 42
):
    """
    Generates a JSON with test scenarios per training set.
    Ensures 'dataset_mnist_non_rotated' and the training set itself are included in the test list.
    Adds random diverse test sets (up to `max_tests` in total).
    """
    rng = random.Random(seed)  # nosec B311: reproducible augmentation, not cryptography

    # Recursively find all directories in the merged_datasets_dir
    all_sets = []
    for root, dirs, _ in os.walk(merged_datasets_dir):
        # Never discover a staging directory as a training scenario.
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        for d in dirs:
            full_path = os.path.join(root, d)
            if has_data_files(full_path):
                all_sets.append(full_path)

    # Sort for consistency
    all_sets = sorted(all_sets)

    result = {}

    relative_sets = [
        os.path.relpath(path, merged_datasets_dir).replace("\\", "/")
        for path in all_sets
    ]
    non_rotated_sets = [
        name
        for name in relative_sets
        if Path(name).name.startswith("dataset_") and "non_rotated" in Path(name).name
    ]
    if not non_rotated_sets:
        raise ValueError(
            "No baseline non-rotated dataset directory was found while generating scenarios."
        )
    if len(non_rotated_sets) > 1:
        raise ValueError(
            "Expected exactly one baseline non-rotated dataset directory, found: "
            + ", ".join(non_rotated_sets)
        )
    baseline_set = non_rotated_sets[0]

    for train_set in all_sets:
        # Normalize train set path for dictionary key
        train_set_name = os.path.relpath(train_set, merged_datasets_dir).replace("\\", "/")

        # Base tests always include the non-rotated dataset and the training set itself.
        base_tests = [train_set_name]
        if baseline_set != train_set_name:
            base_tests.append(baseline_set)

        if max_tests < len(base_tests):
            raise ValueError(
                f"max_tests={max_tests} is too small for train_set={train_set_name!r}; "
                f"at least {len(base_tests)} tests are required to include the training "
                "set and the non-rotated baseline."
            )

        # Generate a random selection of additional test sets
        candidates = [
            name for name in relative_sets
            if name not in base_tests
        ]
        rng.shuffle(candidates)

        # Create the final list of test sets
        selected_tests = list(base_tests)
        for test in candidates:
            if len(selected_tests) >= max_tests:
                break
            selected_tests.append(test)

        # Sort for consistency and assign to result
        result[train_set_name] = sorted(selected_tests)

    from src.analysis.rotation_metrics import validate_scenario_config
    validate_scenario_config(result)

    # Write a complete JSON before replacing an existing configuration.
    import tempfile
    target = Path(output_json_path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf8',dir=target.parent,delete=False) as f:
            temporary = Path(f.name)
            json.dump(result,f,indent=2)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"✅ Train-test scenarios saved to {output_json_path}")


def npy_paths(base_dir: str, dataset_name: str, split: str) -> Tuple[str, str]:
    """Return (images.npy, labels.npy) for a split."""
    images = os.path.join(base_dir, dataset_name, f"{split}_images.npy")
    labels = os.path.join(base_dir, dataset_name, f"{split}_labels.npy")
    return images, labels

def _npy_out_paths(root_out: str, split: str) -> Tuple[str, str]:
    """Return output (images.npy, labels.npy) under a given directory."""
    os.makedirs(root_out, exist_ok=True)
    return (os.path.join(root_out, f"{split}_images.npy"),
            os.path.join(root_out, f"{split}_labels.npy"))

def _load_npy_pair(images_path: str, labels_path: str) -> Tuple[np.ndarray, np.ndarray]:
    X = np.load(images_path, mmap_mode=None)
    y = np.load(labels_path, mmap_mode=None)
    return X, y

def _save_npy_pair(images_out: str, labels_out: str, X: np.ndarray, y: np.ndarray) -> None:
    np.save(images_out, X)
    np.save(labels_out, y)

def _ensure_chw(X: np.ndarray) -> np.ndarray:
    """
    Accept HxW, HxWxC, or NxHxW(/C). Return NxCxHxW for rotation with OpenCV.
    """
    X = np.asarray(X)
    if X.ndim == 2:  # H, W -> 1 image
        X = X[None, None, :, :]
    elif X.ndim == 3:
        # Either N,H,W or H,W,C
        if X.shape[-1] in (1, 3):          # H,W,C  -> N=1
            X = np.transpose(X, (2, 0, 1))[None, ...]  # 1,C,H,W
        else:                                # N,H,W  (grayscale)
            X = X[:, None, :, :]             # N,1,H,W
    elif X.ndim == 4:
        # N,H,W,C or N,C,H,W
        if X.shape[-1] in (1, 3):
            X = np.transpose(X, (0, 3, 1, 2))  # N,C,H,W
        # else assume already N,C,H,W
    else:
        raise ValueError(f"Unsupported image array shape: {X.shape}")
    return X

def _rotate_image_cv(img_hw_or_hwc: np.ndarray, angle_deg: float) -> np.ndarray:
    """
    Rotate a single image (H,W) or (H,W,C) by angle (degrees, center rotation, keep size).
    Uses BORDER_CONSTANT (black) like common preprocessing.
    """
    if img_hw_or_hwc.ndim == 2:
        H, W = img_hw_or_hwc.shape
        C = None
    else:
        H, W, C = img_hw_or_hwc.shape

    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle_deg, 1.0)
    border = cv2.BORDER_CONSTANT
    if C is None:
        return cv2.warpAffine(img_hw_or_hwc, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=border)
    else:
        # rotate each channel then stack
        chans = [cv2.warpAffine(img_hw_or_hwc[..., c], M, (W, H), flags=cv2.INTER_LINEAR, borderMode=border)
                 for c in range(C)]
        return np.stack(chans, axis=-1)

def _rotate_batch_nchw(X: np.ndarray, angle_deg: float) -> np.ndarray:
    """
    Rotate a batch in NCHW and return NCHW. Internally converts per-image to HWC/HW.
    """
    N, C, H, W = X.shape
    out = np.empty_like(X)
    for i in range(N):
        xi = X[i]
        if C == 1:
            img = xi[0]                          # H,W
            rot = _rotate_image_cv(img, angle_deg)
            out[i, 0] = rot
        else:
            img = np.transpose(xi, (1, 2, 0))    # H,W,C
            rot = _rotate_image_cv(img, angle_deg)
            out[i] = np.transpose(rot, (2, 0, 1))
    return out

def rotate_and_save_fixed_angle_npy(images_in: str, labels_in: str, out_dir: str,
                                    split: str, angle: float, overwrite: bool=False):
    from src.utils.dataset_artifacts import Evidence, inspect_pair, publish_pair
    if not np.isfinite(angle) or not 0<=angle<=360:raise ValueError('Invalid rotation angle')
    source=inspect_pair(images_in,labels_in,'npy');evidence=Evidence([source])
    contract=evidence.contract('fixed',split=split,angle=angle,format='npy')
    def writer(a,b):
        x,y=_load_npy_pair(images_in,labels_in)
        x=_rotate_batch_nchw(_batch_nchw(x),angle)
        _save_npy_pair(str(a),str(b),x[:,0] if x.shape[1]==1 else np.transpose(x,(0,2,3,1)),y)
    publish_pair(out_dir,split,'npy',evidence,contract,writer,overwrite=overwrite)

def rotate_and_save_ranges_npy(images_in: str, labels_in: str, base_out: str, split: str,
                               ranges: List[Tuple[int,int]], seed: int=1337, overwrite: bool=False):
    from src.utils.dataset_artifacts import Evidence, inspect_pair, publish_pair, pair_state
    ranges=_validated_ranges(ranges)
    source=inspect_pair(images_in,labels_in,'npy');evidence=Evidence([source])
    contract=evidence.contract('ranges',split=split,seed=seed,ranges=[list(r) for r in ranges],format='npy')
    plans=[(Path(base_out)/f'rotated-{a}-{b}',a,b) for a,b in ranges]
    states=[pair_state(folder,split,'npy',contract) for folder,_,_ in plans] if not overwrite else ['missing']*len(plans)
    if 'legacy' in states and 'missing' in states:raise ValueError('Cannot resume unverified legacy range')
    if not overwrite and all(s!='missing' for s in states):return
    x,y=_load_npy_pair(images_in,labels_in);x=_batch_nchw(x)
    rng=np.random.default_rng(seed)
    for (folder,a,b),state in zip(plans,states):
        angles=rng.uniform(low=a,high=b,size=(source.count,)).astype(np.float32)
        if state!='missing' and not overwrite:continue
        def writer(images,labels,angles=angles):
            rotated=np.empty_like(x)
            for i,angle in enumerate(angles):rotated[i]=_rotate_batch_nchw(x[i:i+1],float(angle))[0]
            _save_npy_pair(str(images),str(labels),rotated[:,0] if rotated.shape[1]==1 else np.transpose(rotated,(0,2,3,1)),y)
        publish_pair(folder,split,'npy',evidence,contract,writer,overwrite=overwrite)

def merge_npy_dirs(input_dirs: List[str], out_dir: str, splits: List[str], overwrite: bool=False):
    from src.utils.dataset_artifacts import merge_pairs
    merge_pairs(list(input_dirs),out_dir,list(splits),'npy',overwrite=overwrite)


def _validated_ranges(ranges):
    ranges=[tuple(r) for r in ranges]
    if not ranges or len(set(ranges))!=len(ranges) or any(len(r)!=2 or not 0<=r[0]<r[1]<=360 for r in ranges):
        raise ValueError('Invalid or duplicate ranges')
    return ranges


def _batch_nchw(images):
    """Paired NPY arrays always have a sample axis; never infer HWC from rank 3."""
    if images.ndim==3:return images[:,None,:,:]
    if images.ndim!=4:raise ValueError('Expected NHW, NHWC or NCHW')
    first,last=images.shape[1] in (1,3),images.shape[-1] in (1,3)
    if first==last:raise ValueError('Ambiguous or unsupported channel layout')
    return np.transpose(images,(0,3,1,2)) if last else images
