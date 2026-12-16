# src/analysis/learning_matrix.py
"""
Build accuracy matrices and heatmaps from test log files.

Changes in this version:
- Do NOT canonicalize arches: cyresnet56, resnet56, cyvgg19, vgg19 are distinct.
- Detect (arch, activation) ONLY from the TRAIN label (before "_test_on_").
- Case-insensitive, recursive scan; supports flat and nested test layouts.
- Color scale is GLOBAL per dataset (across all model groups): vmin = global min,
  vmax = global max, so the gradient always starts at the smallest value.
- Heatmap tiles are SQUARE (square=True + equal aspect).
"""

from __future__ import annotations

import re
from pathlib import Path
from collections import defaultdict
from typing import Optional, Dict, List, Tuple

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# Distinct groups we want to output
MODEL_KEYS: List[str] = [
    "cyresnet56_logpolar",
    "cyresnet56_linearpolar",
    "cyvgg19_logpolar",
    "cyvgg19_linearpolar",
    "resnet56_logpolar",
    "resnet56_linearpolar",
    "vgg19_logpolar",
    "vgg19_linearpolar",
]

from src.analysis.epoch_metrics import accuracy
from src.analysis.geometry import validate
from src.analysis.comparisons import identity, dataset_of
from src.analysis.rotation_metrics import rotation_names_for_eval, canonical_scenario, split_train_test_case


def resolve_log_path(logs_base: Path, dataset_name: str) -> Optional[Path]:
    """
    Given a logs base (e.g., E:\\MasterThesisLogsAll or E:\\...\\json_GTSRB),
    try to locate the '.../test' directory for the dataset.
    Return the first existing path, or None.
    """
    candidates = [
        logs_base / "test",
        logs_base / f"json_{dataset_name}" / "test",
        logs_base / f"json_{dataset_name.lower()}" / "test",
        logs_base / f"json_{dataset_name.upper()}" / "test",
        logs_base / dataset_name / "test",
        logs_base / dataset_name.lower() / "test",
        logs_base / dataset_name.upper() / "test",
    ]
    for p in candidates:
        if p.exists() and p.is_dir():
            return p
    return None


def process_dataset(dataset_name: str, logs_base: Path, output_base: Path):
    """
    Process test logs for the given dataset and produce:
      - CSV accuracy matrices for each group in MODEL_KEYS
      - Heatmap PNGs using a unified vmin/vmax per dataset
    """

    # ---- Display & export tuning ----
    ACC_DECIMALS   = 2
    BASE_ANNOT_FS  = 9
    BASE_TICK_FS   = 10
    LABEL_FONTSIZE = 10
    TITLE_FONTSIZE = 14

    # cell sizing
    BASE_CELL_IN   = 0.45   # inches per cell (width/height) in your previous setup
    CELL_SCALE     = 4    # <--- enlarge cells by 1.5x
    CELL_W_IN      = BASE_CELL_IN * CELL_SCALE
    CELL_H_IN      = BASE_CELL_IN * CELL_SCALE

    # fonts scale a bit with cells
    ANNOT_FONTSIZE = int(round(BASE_ANNOT_FS*1.5))
    TICK_FONTSIZE  = int(round(BASE_TICK_FS  * (0.9 + 0.1*1.3)))  # subtle bump

    MAX_FIG_W, MAX_FIG_H = 40, 40
    BASE_DPI = 96

    # Optional post-processing (Pillow)
    ENABLE_PNG_OPTIM = True
    PNG_COMPRESS_LEVEL = 9
    WRITE_JPG = True
    JPG_QUALITY = 85
    # ---------------------------------

    # Locate /test
    log_path = resolve_log_path(Path(logs_base), dataset_name)
    output_path = Path(output_base) / dataset_name
    output_path.mkdir(parents=True, exist_ok=True)

    if not log_path:
        print(f"❌ Not found: no expected 'test' directory for '{dataset_name}' under base '{logs_base}'")
        print("   Checked for paths like:")
        print(f"   - {Path(logs_base) / f'json_{dataset_name}' / 'test'}")
        print(f"   - {Path(logs_base) / dataset_name / 'test'}")
        return

    results: Dict[str, Dict[str, Dict[str, float]]] = {key: defaultdict(dict) for key in MODEL_KEYS}

    patterns = ("**/*.txt", "**/*.log", "**/*.out")
    log_files = []
    for pat in patterns:
        log_files.extend(log_path.glob(pat))
    if not log_files:
        print(f"⚠️ No log files found under: {log_path}")
        return

    evidence = defaultdict(list)
    row_models = {}
    all_values: List[float] = []

    for log_file in sorted(log_files):
        if not log_file.is_file():
            continue
        model, test_label = split_train_test_case(log_file.stem)
        if model is None:
            continue
        arch, act = identity(model)
        if not arch or not act:
            continue
        if dataset_of(model) != dataset_name.upper().replace('-', '_'):
            raise ValueError(f"Dataset mismatch: {log_file}")
        text = log_file.read_text(encoding="utf-8-sig")
        records = re.findall(r"(?im)^Test loss:.*?Accuracy:\s*([^\r\n]+)", text)
        if len(records) != 1:
            raise ValueError(f"Expected one test accuracy: {log_file}")
        value, correct, total = accuracy(records[0])
        train, test = rotation_names_for_eval(model, test_label)
        group = f"{arch}_{act}"
        row_key = group, canonical_scenario(train)
        if row_models.setdefault(row_key, model) != model:
            raise ValueError(f'Multiple model identities for heatmap row: {row_key}')
        row = results[group][train]
        if canonical_scenario(test) in {canonical_scenario(t) for t in row}:
            raise ValueError(f"Duplicate test: {log_file}")
        row[test] = value
        evidence[group].append((train,test,correct,total,value))
        all_values.append(value)

    vmin = min(all_values) if all_values else None
    vmax = max(all_values) if all_values else None

    # Build CSVs and heatmaps per model group
    for group_key, data in results.items():
        if not data:
            print(f"⚠️ No data found for: {group_key}")
            continue

        df = pd.DataFrame(data).T
        if df.empty:
            print(f"⚠️ Empty DataFrame for: {group_key}")
            continue

        df = validate(df).sort_index().sort_index(axis=1)
        pd.DataFrame(evidence[group_key], columns=['train','test','correct','total','accuracy']).to_csv(
            output_path / f"counts_{group_key}.csv", index=False)

        # --- CSV
        csv_path = output_path / f"accuracy_matrix_{group_key}.csv"
        df.to_csv(csv_path, index_label='train/test')
        print(f"✅ Saved CSV: {csv_path}")

        # --- Heatmap (cells enlarged 1.5x)
        n_rows, n_cols = df.shape

        # per-cell sizing -> figure size, clamped
        fig_w = min(MAX_FIG_W, max(8, n_cols * CELL_W_IN))
        fig_h = min(MAX_FIG_H, max(6, n_rows * CELL_H_IN))
        figsize = (fig_w, fig_h)

        plt.figure(figsize=figsize)
        ax = sns.heatmap(
            df.astype(float)*100,
            annot=True,
            fmt=f".{ACC_DECIMALS}f",
            annot_kws={"fontsize": ANNOT_FONTSIZE},
            cmap="Purples",
            vmin=vmin*100,
            vmax=vmax*100,
            square=True,
            cbar_kws={"label": "Accuracy [%]", "shrink": 0.85},
        )
        ax.set_aspect("equal", adjustable="box")

        ax.set_title(f"Accuracy Heatmap – {group_key.replace('_', ' ').title()}",
                     fontsize=TITLE_FONTSIZE, pad=8)
        ax.set_ylabel("Training scenario", fontsize=LABEL_FONTSIZE)
        ax.set_xlabel("Test scenario", fontsize=LABEL_FONTSIZE)
        # Tick labels (consistent spacing on X)
        labels = [t.get_text() for t in ax.get_xticklabels()]
        ax.set_xticklabels(
            labels,
            rotation=45,
            ha="right",  # align to the tick position
            rotation_mode="anchor",  # rotate around the anchor (keeps spacing visually even)
        )
        ax.tick_params(axis="x", pad=6, labelsize=TICK_FONTSIZE)
        ax.tick_params(axis="y", labelrotation=0, labelsize=TICK_FONTSIZE)

        # ax.tick_params(axis="x", labelrotation=60, labelsize=TICK_FONTSIZE)
        # ax.tick_params(axis="y", labelrotation=0,  labelsize=TICK_FONTSIZE)

        if ax.collections and ax.collections[0].colorbar:
            ax.collections[0].colorbar.ax.tick_params(labelsize=TICK_FONTSIZE)

        plt.tight_layout()

        png_path = output_path / f"heatmap_{group_key}.png"
        plt.savefig(png_path, dpi=BASE_DPI, bbox_inches="tight")
        plt.close()
        print(f"🖼️ Saved heatmap: {png_path}")

        # Optional: compress/convert via Pillow
        if ENABLE_PNG_OPTIM:
            try:
                from PIL import Image
                Image.open(png_path).save(
                    png_path, format="PNG", optimize=True, compress_level=PNG_COMPRESS_LEVEL
                )
            except Exception as e:
                print(f"⚠️ PNG optimization skipped: {e}")

        if WRITE_JPG:
            try:
                from PIL import Image
                jpg_path = output_path / f"heatmap_{group_key}.jpg"
                Image.open(png_path).convert("RGB").save(
                    jpg_path, format="JPEG", quality=JPG_QUALITY, optimize=True, progressive=True
                )
            except Exception as e:
                print(f"⚠️ JPEG export skipped: {e}")

    print(f"✅ Finished dataset: {dataset_name}")
