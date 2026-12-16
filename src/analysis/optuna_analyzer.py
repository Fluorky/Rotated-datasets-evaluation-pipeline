# src/analysis/optuna_analyzer.py
# -*- coding: utf-8 -*-
"""
Optuna logs analyzer (learning curves + 1-row heatmaps) with strict dataset matching.

Usage:
    python -m src.analysis.optuna_analyzer --dataset GTSRB \
        --optuna-logs "E:\\MasterThesisLogsAll\\optuna_checked\\logs" \
        --output "results\\fig"

Functions:
- generate_optuna_learning_curves(dataset, logs_dir, out_root)
- generate_optuna_heatmaps(dataset, logs_dir, out_root)

Important: strict dataset matching via the token:
  'custom_dataset_<DATASET>_non_rotated' in the .log filename.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import seaborn as sns


from src.analysis.comparisons import check_run, dataset_of
from src.analysis.epoch_metrics import parse_training_log
from src.analysis.learning_curves import _plot_combined as _plot_learning_curve


def _matches_dataset(filename, dataset_name):
    return dataset_of(filename) == dataset_name.upper().replace('-', '_')


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def _wrap_tick(s: str, every: int = 22) -> str:
    s = s.replace("_", " ")
    return "\n".join(s[i:i+every] for i in range(0, len(s), every))


from src.analysis.rotation_metrics import parse_optuna_test_results


# =================== Public API =============================================

def generate_optuna_learning_curves(dataset_name: str, optuna_logs_dir: Path, output_base: Path) -> None:
    logs_dir = Path(optuna_logs_dir)
    if not logs_dir.exists():
        print(f"ERROR: Optuna logs dir not found: {logs_dir}")
        return

    files = [p for p in logs_dir.glob("*.log") if p.is_file() and _matches_dataset(p.name, dataset_name)]
    if not files:
        print(f"WARNING: No Optuna .log files found for dataset '{dataset_name}' in: {logs_dir}")
        return

    out_root = Path(output_base) / dataset_name / "optuna" / "learning_curves"
    _ensure_dir(out_root)

    for f in sorted(files):
        df, ckpt_epoch = parse_training_log(f)
        train_label, _ = parse_optuna_test_results(f)
        short_label = f.stem
        arch, act = check_run(f, train_label, dataset_name)
        group = f"{arch}_{act}".strip("_")
        out_dir = out_root / group
        _ensure_dir(out_dir)
        title = f"Learning Curve – {arch} · {act} – {short_label}"
        _plot_learning_curve(df, title, out_dir / f"{short_label}_combined.png", ckpt_epoch)

    print(f"OK: Optuna learning curves saved under: {out_root}")

def generate_optuna_heatmaps(dataset_name: str, optuna_logs_dir: Path, output_base: Path) -> None:
    logs_dir = Path(optuna_logs_dir)
    if not logs_dir.exists():
        print(f"ERROR: Optuna logs dir not found: {logs_dir}")
        return

    files = [p for p in logs_dir.glob("*.log") if p.is_file() and _matches_dataset(p.name, dataset_name)]
    if not files:
        print(f"WARNING: No Optuna .log files found for dataset '{dataset_name}' in: {logs_dir}")
        return

    out_root = Path(output_base) / dataset_name / "optuna" / "heatmaps"
    _ensure_dir(out_root)

    for f in sorted(files):
        train_label, results = parse_optuna_test_results(f)
        if not results:
            continue

        short_label = f.stem
        cols = sorted(results.keys(), key=lambda s: s.lower())

        df_csv = pd.DataFrame([[results[c] for c in cols]], columns=cols, index=[short_label])

        arch, act = check_run(f, train_label, dataset_name)
        group = f"{arch}_{act}".strip("_")

        out_dir = out_root / group
        _ensure_dir(out_dir)

        csv_path = out_dir / f"{short_label}_accuracy.csv"
        df_csv.to_csv(csv_path)

        plot_cols = [_wrap_tick(c, every=22) for c in cols]
        df_plot = pd.DataFrame([[results[c] for c in cols]], columns=plot_cols, index=[short_label])

        fig_w = min(max(14, len(cols) * 0.7), 36)
        fig_h = 6.0
        plt.figure(figsize=(fig_w, fig_h), dpi=200)

        ax = sns.heatmap(
            df_plot.astype(float)*100,
            annot=True, fmt=".2f",
            cmap="jet",
            vmin=0, vmax=100,
            cbar_kws={"label": "Accuracy [%]"},
            square=False,
            annot_kws={"fontsize": 8},
        )
        ax.set_aspect("auto")

        plt.title(f"Optuna Accuracy – {arch} · {act} – {short_label}")
        plt.xlabel("Test dataset")
        plt.ylabel("Run")
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)

        plt.tight_layout()
        png_path = out_dir / f"{short_label}_heatmap.png"
        plt.savefig(png_path, dpi=200)
        plt.close()

        print(f"CSV: {csv_path}")
        print(f"PNG: {png_path}")

    print(f"OK: Optuna heatmaps saved under: {out_root}")


# =================== CLI =====================================================

def main():
    ap = argparse.ArgumentParser(description="Analyze Optuna logs: learning curves and 1-row heatmaps.")
    ap.add_argument("--dataset", "-d", required=True, help="MNIST | GTSRB | GTSRB_RGB | LEGO (case-insensitive)")
    ap.add_argument("--optuna-logs", required=True, help="Folder with Optuna *.log files")
    ap.add_argument("--output", required=True, help="Output folder for figures/CSV")
    ap.add_argument("--what", choices=["curves", "heatmaps", "both"], default="both")
    args = ap.parse_args()

    ds = args.dataset
    logs = Path(args.optuna_logs)
    out  = Path(args.output)

    if args.what in ("curves", "both"):
        generate_optuna_learning_curves(ds, logs, out)
    if args.what in ("heatmaps", "both"):
        generate_optuna_heatmaps(ds, logs, out)

if __name__ == "__main__":
    main()
