if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import os
import re
import csv
import math
import argparse
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")  # headless safe
import matplotlib.pyplot as plt

# ---------------------------- config (defaults) -----------------------------

DEFAULT_DATASET = "LEGO"  # MNIST | GTSRB | GTSRB_RGB | LEGO
DEFAULT_METRIC = "micro"
EXPORT_ROOT_TPL = "results/exports/{dataset}/{metric}"
OUT_TPL = "results/fig/perf_vs_time_scatter_{dataset}_{metric}.png"

# Labeling
LABEL_ALL = True  # label every point
SHORTEN_LABELS = True  # shorten long model names
MAX_LABEL_LEN = 60  # hard cap after shortening
FONT_SIZE = 7.5
BOX_ALPHA = 0.55
ARROW_ALPHA = 0.6

# Collision-avoidance (label repelling)
REPEL_ITERS = 250  # iterations of the repelling loop
REPEL_STRENGTH = 0.003  # base step size in data units (scaled internally)
MIN_SEP_X_CHARS = 1.2  # desired horizontal separation in "character widths"
MIN_SEP_Y_LINES = 1.0  # desired vertical separation in "text line heights"

# Colors per family (consistent & colorblind-friendly-ish)
FAMILY_COLORS = {
    "VGG19": "#F28E2B",
    "ResNet56": "#E15759",
    "CyVGG19": "#4E79A7",
    "CyResNet56": "#59A14F",
}

# ------------------------------ helpers -------------------------------------

from src.analysis.comparisons import architecture as detect_family


def shorten_model_label(s: str) -> str:
    """Make labels shorter but still informative."""
    if not SHORTEN_LABELS:
        return s[:MAX_LABEL_LEN]
    # Drop dataset prefix if present (e.g., "LEGO-" at start)
    s2 = re.sub(r"^(MNIST|GTSRB|GTSRB[_-]RGB|LEGO)[-_]", "", s, flags=re.IGNORECASE)
    # Collapse multiple underscores/dashes/spaces
    s2 = re.sub(r"[\s_-]+", "_", s2).strip("_")

    # Keep the most useful tail (often transform + angle); ensure family stays
    fam = detect_family(s)
    if fam != "Other":
        # ensure family token present at front
        if not s2.lower().startswith(fam.lower()):
            s2 = f"{fam}_{s2}"
    return (s2[:MAX_LABEL_LEN]).strip("_")


from src.analysis.scatter_points import verified_points, repel


def repel_labels(points, ax, iters=REPEL_ITERS, strength=REPEL_STRENGTH):
    return repel(points,[p[0] for p in points],ax,fontsize=FONT_SIZE,iters=iters,
                 strength=strength,min_sep_x=MIN_SEP_X_CHARS,min_sep_y=MIN_SEP_Y_LINES)


# ------------------------------- plotting -----------------------------------

def plot_scatter(points, fam_count, dataset, metric, out_path):
    plt.figure(figsize=(10.5, 8.0), dpi=140)
    ax = plt.gca()

    # draw points
    for (model, avg, avg_perf, fam) in points:
        ax.scatter(avg, avg_perf, s=22, alpha=0.75,
                   color=FAMILY_COLORS.get(fam, "#999999"), linewidths=0.0)

    # legend
    handles = []
    labels = []
    for fam, col in FAMILY_COLORS.items():
        if fam_count.get(fam, 0) > 0:
            h = plt.Line2D([0], [0], marker="o", linestyle="",
                           markersize=6, color=col, label=fam)
            handles.append(h);
            labels.append(fam)
    ax.legend(handles, labels, title="Family", loc="upper left")

    ax.set_xlabel("Avg accuracy")
    ax.set_ylabel("Avg perf (mean(acc) / train_time)")
    ax.set_title(f"{dataset} — per-time vs average (metric={metric})")
    ax.grid(True, alpha=0.25)

    # label everything (with repelling)
    if LABEL_ALL and points:
        # shorten labels
        labels_map = {m: shorten_model_label(m) for (m, *_rest) in points}

        # ensure fixed limits before repelling
        xs = [p[1] for p in points];
        ys = [p[2] for p in points]
        pad_x = (max(xs) - min(xs)) * 0.04 if xs else 0.05
        pad_y = (max(ys) - min(ys)) * 0.08 if ys else 0.005
        ax.set_xlim(min(xs) - pad_x, max(xs) + pad_x)
        ax.set_ylim(min(ys) - pad_y, max(ys) + pad_y)

        pos = repel_labels(points, ax, iters=REPEL_ITERS, strength=REPEL_STRENGTH)

        for (model, x, y, fam) in points:
            lx, ly = pos[model]
            txt = labels_map[model]
            ax.annotate(
                txt, (x, y), xytext=(lx, ly),
                textcoords="data",
                fontsize=FONT_SIZE,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=BOX_ALPHA),
                arrowprops=dict(arrowstyle="-", lw=0.6,
                                color=FAMILY_COLORS.get(fam, "#666666"),
                                alpha=ARROW_ALPHA),
                ha="left", va="center"
            )

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


# ------------------------------- main ---------------------------------------

def main():
    global LABEL_ALL, SHORTEN_LABELS, REPEL_ITERS, REPEL_STRENGTH

    ap = argparse.ArgumentParser(
        description="Scatter: avg accuracy vs per-time performance with non-overlapping labels.")
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--metric", default=DEFAULT_METRIC, choices=["micro", "macro"])
    ap.add_argument("--exports-root", default="results/exports")
    ap.add_argument("--out", default=None, help="Output PNG; default based on dataset/metric.")
    ap.add_argument("--label-all", action="store_true", help="Force labeling of all points.")
    ap.add_argument("--no-short", action="store_true", help="Do not shorten labels.")
    ap.add_argument("--repel-iters", type=int, default=REPEL_ITERS)
    ap.add_argument("--repel-strength", type=float, default=REPEL_STRENGTH)
    args = ap.parse_args()

    if args.label_all:
        LABEL_ALL = True
    SHORTEN_LABELS = not args.no_short
    REPEL_ITERS = args.repel_iters
    REPEL_STRENGTH = args.repel_strength

    root = os.path.join(args.exports_root, args.dataset, args.metric)
    out = args.out or OUT_TPL.format(dataset=args.dataset, metric=args.metric)

    points, fam_count = verified_points(root, args.dataset, args.metric)
    if not points:
        raise SystemExit("No common models between ranking_quality.csv and ranking_timeaware_avgperf.csv.")

    print("[INFO] Points per family:", dict(fam_count))
    # Sort for stable rendering (helps legend/overdraw)
    points.sort(key=lambda t: (t[3], -t[1], -t[2]))

    plot_scatter(points, fam_count, args.dataset, args.metric, out)


if __name__ == "__main__":
    main()
