# src/analysis/learning_curves.py
"""
Generate combined learning curves from training logs.

Per run it plots:
- Left Y:  train_loss (green, solid) + val_loss (blue, dashed)
- Right Y: train_acc  (orange, solid) + val_acc  (red, dashed) — in %

Extras:
- Detects the LAST "Model saved at:" checkpoint and marks it with a vertical line.
- Full-precision fractions and counts are exported beside each plot.
- Works when --logs-dir points either to the parent of json_* or directly to json_DATASET.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from collections import defaultdict

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

# ---------- Colors ----------
TRAIN_LOSS_COLOR = "#2ca02c"  # green
VAL_LOSS_COLOR   = "#1f77b4"  # blue
TRAIN_ACC_COLOR  = "#ff7f0e"  # orange
VAL_ACC_COLOR    = "#d62728"  # red
CKPT_LINE_COLOR  = "#555555"  # grey

# ---------- Grouping tokens (optional) ----------
MODEL_KEYS: List[str] = [
    "cyresnet56_logpolar", "cyresnet56_linearpolar",
    "cyvgg19_logpolar",    "cyvgg19_linearpolar",
    "resnet56_logpolar",   "resnet56_linearpolar",
    "vgg19_logpolar",      "vgg19_linearpolar",
]
from src.analysis.epoch_metrics import parse_training_log
from src.analysis.comparisons import identity, dataset_of


def resolve_train_path(logs_base: Path, dataset_name: str) -> Optional[Path]:
    """Find '<...>/train' under various common layouts."""
    for p in [
        logs_base / "train",
        logs_base / f"json_{dataset_name}" / "train",
        logs_base / f"json_{dataset_name.lower()}" / "train",
        logs_base / f"json_{dataset_name.upper()}" / "train",
        logs_base / dataset_name / "train",
        logs_base / dataset_name.lower() / "train",
        logs_base / dataset_name.upper() / "train",
    ]:
        if p.exists() and p.is_dir():
            return p
    return None


def shorten_label(label: str) -> str:
    """Drop long prefixes like '...-xxx-yyy_' for nicer titles."""
    return re.sub(r'^.+?-[^-]+-[^_]+_', '', label)


def _plot_combined(df: pd.DataFrame, title: str, out_path: Path, ckpt_epoch: Optional[int] = None):
    """
    One figure per run:
      - Left Y: train_loss (green) + val_loss (blue)
      - Right Y: train_acc (orange) + val_acc (red) in %
      - Vertical dotted line at the last checkpoint epoch (if present).
    """
    if df.empty:
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path.with_suffix('.csv'), index=False)
    df = df.assign(acc=df.acc*100, val_acc=df.val_acc*100)
    fig, ax = plt.subplots(figsize=(10, 6))

    lines, labels = [], []

    # Loss (left)
    if "loss" in df and df["loss"].notna().any():
        l1, = ax.plot(df["epoch"], df["loss"], marker="o",
                      color=TRAIN_LOSS_COLOR, label="train_loss")
        lines.append(l1); labels.append("train_loss")

    if "val_loss" in df and df["val_loss"].notna().any():
        l2, = ax.plot(df["epoch"], df["val_loss"], marker="o", linestyle="--", alpha=0.95,
                      color=VAL_LOSS_COLOR, label="val_loss")
        lines.append(l2); labels.append("val_loss")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, which="both", alpha=0.3)

    # Accuracy (right)
    ax2 = ax.twinx()
    acc_series = pd.concat(
        [df.get("acc", pd.Series(dtype=float)),
         df.get("val_acc", pd.Series(dtype=float))],
        ignore_index=True
    ).dropna()

    if "acc" in df and df["acc"].notna().any():
        l3, = ax2.plot(df["epoch"], df["acc"], marker="s",
                       color=TRAIN_ACC_COLOR, label="train_acc")
        lines.append(l3); labels.append("train_acc")

    if "val_acc" in df and df["val_acc"].notna().any():
        l4, = ax2.plot(df["epoch"], df["val_acc"], marker="s", linestyle="--", alpha=0.95,
                       color=VAL_ACC_COLOR, label="val_acc")
        lines.append(l4); labels.append("val_acc")

    ax2.set_ylabel("Accuracy [%]")
    is_percent = (not acc_series.empty and acc_series.min() >= 0.0 and acc_series.max() <= 100.0)
    if is_percent:
        ax2.set_ylim(0, 100)
        ax2.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))

    # Checkpoint marker (vertical line on the left axis)
    if ckpt_epoch is not None:
        v = ax.axvline(x=ckpt_epoch, color=CKPT_LINE_COLOR, linestyle=":", linewidth=2,
                       label=f"ckpt@{ckpt_epoch}")
        lines.append(v); labels.append(f"ckpt@{ckpt_epoch}")

    # Legend below
    ncols = min(4, max(1, len(labels)))
    fig.legend(handles=lines, labels=labels,
               loc="upper center", bbox_to_anchor=(0.5, -0.08),
               ncol=ncols, frameon=True, title="Metrics")
    fig.subplots_adjust(bottom=0.18)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_learning_curves(dataset_name: str, logs_base: Path, output_base: Path):
    """
    Scan training logs and save per-run PNGs under:
      <output>/<DATASET>/learning_curves/<group_key>/<short>_combined.png
    """
    train_path = resolve_train_path(Path(logs_base), dataset_name)
    output_root = Path(output_base) / dataset_name / "learning_curves"
    output_root.mkdir(parents=True, exist_ok=True)

    if not train_path:
        print(f"❌ Not found: no expected 'train' directory for '{dataset_name}' under base '{logs_base}'")
        return

    patterns = ("**/*train*.txt", "**/*.txt", "**/*.log", "**/*.out")
    files: List[Path] = []
    for pat in patterns:
        files.extend(train_path.glob(pat))

    if not files:
        print(f"⚠️ No training log files found under: {train_path}")
        return

    groups: Dict[str, List[Tuple[str, Path]]] = defaultdict(list)

    for f in sorted({p for p in files if p.is_file()}):
        stem = f.stem
        tlabel = stem
        arch, act = identity(tlabel)
        if not arch or not act:
            continue
        if dataset_of(tlabel) not in (None,dataset_name.upper().replace('-', '_')):
            raise ValueError(f"Unexpected run dataset: {f}")
        group_key = f"{arch}_{act}"
        if group_key not in MODEL_KEYS:
            continue
        groups[group_key].append((tlabel, f))

    if not groups:
        print("⚠️ No recognizable training runs found.")
        return

    for group_key, runs in groups.items():
        out_dir = output_root / group_key
        out_dir.mkdir(parents=True, exist_ok=True)

        if len({label.casefold() for label,_ in runs}) != len(runs):
            raise ValueError(f"Duplicate training labels: {group_key}")
        for train_label, path in runs:
            df, ckpt_epoch = parse_training_log(path)
            short = train_label
            _plot_combined(
                df,
                title=f"Learning Curve – {short}",
                out_path=out_dir / f"{short}_combined.png",
                ckpt_epoch=ckpt_epoch,
            )

    print(f"✅ Learning curves generated under: {output_root}")
