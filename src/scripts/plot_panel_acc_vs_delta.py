if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import os
import re
import sys
import csv
import math
import argparse
import numpy as np
import matplotlib.pyplot as plt

# ------------- CSV loaders (wide or long) -----------------

ANGLE_COL_RE = re.compile(r'^[dD](\d+)$')  # d0, d15, ..., d180

from src.analysis.angular_csv import display, family_file


def load_curve(path, step=None):
    return (*display(path, step), _guess_label_from_path(path))


def _guess_label_from_path(path):
    base = os.path.basename(path)
    name = os.path.splitext(base)[0]
    # e.g., family_acc_vs_delta_CyResNet56-linear -> CyResNet56-linear
    m = re.search(r"family_acc_vs_delta_(.+)$", name)
    return m.group(1) if m else name

# ------------- plotting -----------------

def plot_panel(pairs, out_png):
    """
    pairs: list of dicts:
      [
        {"title": "MNIST", "base_csv": "...VGG19-linear.csv", "cy_csv": "...CyVGG19-linear.csv"},
        {"title": "GTSRB", ...},
        {"title": "GTSRB_RGB", ...},
        {"title": "LEGO", ...},
      ]
    """
    if len(pairs) != 4:
        raise ValueError("Provide exactly 4 pairs (for 2×2 panel).")

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    axes = axes.ravel()

    for ax, cfg in zip(axes, pairs):
        xb, yb, lb = load_curve(cfg["base_csv"],15)
        xc, yc, lc = load_curve(cfg["cy_csv"],15)

        ax.plot(xb, yb, label=lb, linewidth=2)
        ax.plot(xc, yc, label=lc, linewidth=2)
        ax.set_title(cfg["title"])
        ax.set_xlim(0, 180)
        ax.set_ylim(0, 1)
        ax.grid(True, linestyle="--", alpha=0.4)

    axes[2].set_xlabel("Δθ [deg]")
    axes[3].set_xlabel("Δθ [deg]")
    axes[0].set_ylabel("Acc(Δθ)")
    axes[2].set_ylabel("Acc(Δθ)")

    # single legend outside
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    plt.tight_layout(rect=[0,0.05,1,1])
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=220)
    print("Saved:", out_png)

# ------------- CLI ----------------------

def parse_args():
    ap = argparse.ArgumentParser(description="Make 2×2 panel of Acc(Δθ) for four datasets.")
    ap.add_argument("--mnist", nargs=2, metavar=("BASE_CSV","CY_CSV"))
    ap.add_argument("--gtsrb", nargs=2, metavar=("BASE_CSV","CY_CSV"))
    ap.add_argument("--gtsrb_rgb", nargs=2, metavar=("BASE_CSV","CY_CSV"))
    ap.add_argument("--lego", nargs=2, metavar=("BASE_CSV","CY_CSV"))
    ap.add_argument("--out", required=True, help="Output PNG, e.g. results/fig/acc_vs_delta_panel_2x2.png")
    return ap.parse_args()

def main():
    args = parse_args()
    pairs = []
    if args.mnist:
        pairs.append({"title":"MNIST","base_csv":args.mnist[0],"cy_csv":args.mnist[1]})
    if args.gtsrb:
        pairs.append({"title":"GTSRB","base_csv":args.gtsrb[0],"cy_csv":args.gtsrb[1]})
    if args.gtsrb_rgb:
        pairs.append({"title":"GTSRB_RGB","base_csv":args.gtsrb_rgb[0],"cy_csv":args.gtsrb_rgb[1]})
    if args.lego:
        pairs.append({"title":"LEGO","base_csv":args.lego[0],"cy_csv":args.lego[1]})
    # ensure order MNIST, GTSRB, GTSRB_RGB, LEGO
    title_order = ["MNIST","GTSRB","GTSRB_RGB","LEGO"]
    pairs.sort(key=lambda d: title_order.index(d["title"]))
    plot_panel(pairs, args.out)

if __name__ == "__main__":
    main()
