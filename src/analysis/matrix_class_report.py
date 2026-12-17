"""Per-class angular aggregation and rendering."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from src.analysis.rotation_metrics import angle_grid
from src.analysis.rotation_metrics import bin_delta as _bin_delta
from src.analysis.rotation_metrics import canonical_scenario
from src.analysis.rotation_metrics import delta_deg as _delta_deg
from src.analysis.rotation_metrics import rotation_names_for_eval as _rotation_names_for_eval
from tqdm import tqdm
from typing import Dict
from typing import List
from typing import Optional
import numpy as np
import os
from .matrix_domain import _angle_center_from_name
from .matrix_io import _ensure_dir
from .matrix_domain import _model_belongs_to_dataset
from .matrix_domain import _per_class_acc_from_cm
from .matrix_io import _safe_load_cm
from .matrix_io import _staged_export
from .matrix_io import _write_csv
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

def _export_per_class_matrix(
        model: str,
        mat: np.ndarray,
        angle_bins: List[int],
        out_dir: str,
        title: str
):
    """
    mat: shape [num_classes, num_bins] in [0,1]
    angle_bins: ascending list (e.g., [0,15,...,180])
    """
    _ensure_dir(out_dir)
    # CSV (wide)
    csv_path = os.path.join(out_dir, f"{model}_per_class.csv")
    header = ["class"] + [f"{b}" for b in angle_bins]
    rows = []
    for c in range(mat.shape[0]):
        rows.append(tuple([c] + [float(x) for x in mat[c, :]]))
    _write_csv(csv_path, rows, header)

    # PNG heatmap
    png_path = os.path.join(out_dir, f"{model}_per_class.png")
    plt.figure(figsize=(14, 9), dpi=200)
    im = plt.imshow(mat, aspect="auto", vmin=0.0, vmax=1.0, origin="lower")
    plt.colorbar(im, fraction=0.046, pad=0.04, label="Per-class accuracy")
    plt.yticks(np.arange(0, mat.shape[0], max(1, mat.shape[0] // 20)))
    plt.xticks(ticks=np.arange(len(angle_bins)), labels=[str(b) for b in angle_bins], rotation=90)
    plt.xlabel("Angle bin [deg]")
    plt.ylabel("Class id")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(png_path)
    plt.close()


def export_per_class_vs_angle(
        cm_root: str,
        dataset: str,
        theta_step: int = 15,
        by_delta: bool = False,
        *, exporter=None, exports_dir: Optional[Path] = None,
):
    """
    Build per-class accuracy heatmaps per model:
      - by_test  : bins by test-angle center
      - by_delta : bins by Δθ(train, test)
    Exports:
      results/exports/<DATASET>/per_class_by_test/<model>_per_class.{csv,png}
      results/exports/<DATASET>/per_class_by_delta/<model>_per_class.{csv,png}
    """
    if exporter is None:
        exporter = _export_per_class_matrix
    if not os.path.isdir(cm_root):
        print(f"❌ Not a directory: {cm_root}")
        return

    mode_name = "per_class_by_delta" if by_delta else "per_class_by_test"
    destination = (Path(exports_dir) if exports_dir is not None else Path("results", "exports")) / dataset / mode_name
    print(f"🖨️  Exporting {mode_name} to: {destination}")
    shapes, seen = set(), set()
    angle_bins = angle_grid(theta_step) if by_delta else angle_grid(theta_step, 360)[:-1]
    with _staged_export(destination) as base_out:
        for model_dir in tqdm(sorted(os.listdir(cm_root)), desc="🎯 Per-class pass"):
            if not _model_belongs_to_dataset(model_dir, dataset):
                continue
            model_path = os.path.join(cm_root, model_dir)
            if not os.path.isdir(model_path):
                continue

            # First pass to infer number of classes
            num_classes = None
            for test_subdir in os.listdir(model_path):
                cmf = os.path.join(model_path, test_subdir, "confusion_matrix.npy")
                if os.path.exists(cmf):
                    cm = _safe_load_cm(cmf)
                    if cm is None:
                        raise ValueError(f"Invalid confusion matrix: {cmf}")
                    num_classes = cm.shape[0]
                    break
            if num_classes is None:
                continue

            # buckets: angle_bin -> list of per-class vectors
            buckets: Dict[int, List[np.ndarray]] = defaultdict(list)

            for test_subdir in sorted(os.listdir(model_path)):
                cmf = os.path.join(model_path, test_subdir, "confusion_matrix.npy")
                if not os.path.exists(cmf):
                    continue
                cm = _safe_load_cm(cmf)
                if cm is None:
                    raise ValueError(f"Invalid confusion matrix: {cmf}")
                if cm.shape[0] != num_classes:
                    raise ValueError(f"Inconsistent class count in {cmf}")
                train_name, test_name = _rotation_names_for_eval(model_dir, test_subdir)
                key = (model_dir, canonical_scenario(test_name))
                if key in seen:
                    raise ValueError(f"Duplicate model/scenario: {key}")
                seen.add(key)
                shapes.add(cm.shape)
                if len(shapes) > 1:
                    raise ValueError(f"Inconsistent class counts in {cm_root}")
                if by_delta:
                    d = _delta_deg(train_name, test_name)
                else:
                    d = _angle_center_from_name(test_name)
                if d is None:
                    continue

                b = _bin_delta(float(d), theta_step) if by_delta else int(round(d / theta_step) * theta_step) % 360
                acc_vec = _per_class_acc_from_cm(cm)
                buckets[b].append(acc_vec)

            if not buckets:
                continue

            # aggregate to matrix [C, #bins]
            mat = np.full((num_classes, len(angle_bins)), np.nan, dtype=np.float64)
            for j, b in enumerate(angle_bins):
                vecs = buckets.get(b, [])
                if not vecs:
                    continue
                V = np.stack(vecs, axis=0)  # [K, C]
                counts = np.sum(~np.isnan(V), axis=0)
                sums = np.nansum(V, axis=0)
                mat[:, j] = np.divide(
                    sums,
                    counts,
                    out=np.full(num_classes, np.nan, dtype=np.float64),
                    where=counts > 0,
                )

            # Missing class/angle observations intentionally remain NaN.  Filling
            # them from neighboring angles would fabricate measurements.

            out_dir = os.path.join(base_out)
            title = f"{model_dir} – per-class accuracy vs {'Δθ' if by_delta else 'test angle'}"
            export_name_model = model_dir.replace("/", "_").replace("\\", "_")
            exporter(
                model=export_name_model,
                mat=mat,
                angle_bins=angle_bins,
                out_dir=out_dir,
                title=title
            )
