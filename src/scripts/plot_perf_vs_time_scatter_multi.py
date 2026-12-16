# save as: scripts/plot_perf_vs_time_scatter_multi.py
# Python 3.x
if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import os, re, csv, math, argparse
from collections import defaultdict
from typing import Dict, List, Tuple
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

# ========================= Defaults & Styles =========================
DEFAULT_DATASETS = ["MNIST", "GTSRB", "GTSRB_RGB", "LEGO"]
DEFAULT_METRIC   = "micro"
EXPORT_ROOT_TPL  = "results/exports/{dataset}/{metric}"

FAMILY_COLORS = {
    "VGG19":      "#F28E2B",
    "ResNet56":   "#E15759",
    "CyVGG19":    "#4E79A7",
    "CyResNet56": "#59A14F",
    "Other":      "#9e9e9e",
}

# Label appearance
USE_SHORT_LABELS = False        # <- FULL labels by default
MAX_LABEL_LEN    = 2000         # effectively unlimited when USE_SHORT_LABELS=False
FONT_SIZE        = 7.5
BOX_ALPHA        = 0.55
ARROW_ALPHA      = 0.6

# Repulsion (applied after selection)
REPEL_ITERS      = 400
REPEL_STRENGTH   = 0.004
MIN_SEP_X_CHARS  = 1.1
MIN_SEP_Y_LINES  = 1.0

# ============================== Helpers ==============================
from src.analysis.comparisons import architecture as detect_family


def make_label_full(model_name: str) -> str:
    """Return the full model name (optionally shortened if the flag is on)."""
    if not USE_SHORT_LABELS:
        return model_name
    # optional compact form (kept for completeness; off by default)
    s = re.sub(r"[\s]+", " ", model_name).strip()
    return s if len(s) <= MAX_LABEL_LEN else (s[:MAX_LABEL_LEN-1] + "…")

from src.analysis.scatter_points import verified_points, repel


def repel_labels(points, labels, ax, iters=REPEL_ITERS, strength=REPEL_STRENGTH):
    return repel(points,labels,ax,fontsize=FONT_SIZE,iters=iters,strength=strength,
                 min_sep_x=MIN_SEP_X_CHARS,min_sep_y=MIN_SEP_Y_LINES)

# ===================== Label selection strategies =====================
def select_labels_per_family(points, k_per_family=1):
    """Pick up to K labels per family by highest avg_perf."""
    idx = []
    byfam = defaultdict(list)
    for i, p in enumerate(points):
        byfam[p[3]].append((i, p))
    for fam, arr in byfam.items():
        arr.sort(key=lambda t: -t[1][2])  # by avg_perf desc
        idx += [i for (i, _) in arr[:k_per_family]]
    return sorted(set(idx))

def select_labels_grid(points, ncols=5, nrows=4):
    """Split plot into a grid and keep 1 representative (highest z-score) per cell."""
    if not points: return []
    xs = np.array([p[1] for p in points]); ys = np.array([p[2] for p in points])
    xmin,xmax = xs.min(), xs.max(); ymin,ymax = ys.min(), ys.max()
    bx = np.linspace(xmin, xmax, ncols+1)
    by = np.linspace(ymin, ymax, nrows+1)
    a = (xs - xs.mean())/(xs.std()+1e-9)
    b = (ys - ys.mean())/(ys.std()+1e-9)
    score = np.hypot(a, b)
    chosen = {}
    for i,(m,x,y,f) in enumerate(points):
        cx = np.searchsorted(bx, x, side="right")-1
        cy = np.searchsorted(by, y, side="right")-1
        cx = max(0, min(ncols-1, cx)); cy = max(0, min(nrows-1, cy))
        key = (cx,cy)
        if key not in chosen or score[i] > chosen[key][0]:
            chosen[key] = (score[i], i)
    return sorted(set([i for _, i in chosen.values()]))

def filter_min_distance(points, base_idx, min_dx=0.02, min_dy=0.0002):
    """Drop labels closer than thresholds (data units) to already-kept labels."""
    keep, used = [], []
    for i in base_idx:
        xi, yi = points[i][1], points[i][2]
        ok = True
        for j in used:
            xj, yj = points[j][1], points[j][2]
            if abs(xi-xj) < min_dx and abs(yi-yj) < min_dy:
                ok = False; break
        if ok:
            keep.append(i); used.append(i)
    return keep

# =============================== Plotting ===============================
def plot_scatter(points, fam_count, dataset, metric, out_path,
                 label_strategy="per_family",
                 k_per_family=1, grid_cols=5, grid_rows=4,
                 min_dx=0.02, min_dy=0.0002):
    plt.figure(figsize=(12, 9), dpi=140); ax = plt.gca()

    # scatter points
    for (model, avg, avg_perf, fam) in points:
        ax.scatter(avg, avg_perf, s=22, alpha=0.78,
                   color=FAMILY_COLORS.get(fam, FAMILY_COLORS["Other"]),
                   linewidths=0)

    # legend
    handles, labels = [], []
    for fam, col in FAMILY_COLORS.items():
        if fam_count.get(fam, 0) > 0:
            h = plt.Line2D([0],[0], marker="o", linestyle="", markersize=6, color=col, label=fam)
            handles.append(h); labels.append(fam)
    # if handles:
    #     ax.legend(handles, labels, title="Family", loc="upper left")
    #
    # # axes & title
    # ax.set_xlabel("Avg accuracy")
    # ax.set_ylabel("Avg perf (mean(acc) / train_time)")
    # ax.set_title(f"{dataset} — per-time vs average (metric={metric})")
    # ax.grid(True, alpha=0.25)
    if handles:
        ax.legend(handles, labels, title="Rodzina modelu", loc="upper left")
    ax.set_xlabel("Średnia dokładność (avg)")
    ax.set_ylabel("Średnia wydajność per-time (avg_perf)")
    ax.set_title(f"{dataset} — kompromis jakość / czas trenowania (metryka={metric})")
    ax.grid(True, alpha=0.25)



    # comfortable margins
    if points:
        xs = np.array([p[1] for p in points]); ys = np.array([p[2] for p in points])
        pad_x = (xs.max() - xs.min()) * 0.08 if xs.max() > xs.min() else 0.02
        pad_y = (ys.max() - ys.min()) * 0.15 if ys.max() > ys.min() else 0.005
        ax.set_xlim(xs.min() - pad_x, xs.max() + pad_x)
        ax.set_ylim(ys.min() - pad_y, ys.max() + pad_y)

    # ----- label selection -----
    if label_strategy == "none":
        idx_to_label = []
    elif label_strategy == "per_family":
        idx = select_labels_per_family(points, k_per_family=k_per_family)
        idx_to_label = filter_min_distance(points, idx, min_dx=min_dx, min_dy=min_dy)
    elif label_strategy == "grid":
        idx = select_labels_grid(points, ncols=grid_cols, nrows=grid_rows)
        idx_to_label = filter_min_distance(points, idx, min_dx=min_dx, min_dy=min_dy)
    else:
        idx_to_label = []

    labels = []
    sel_points = []
    for i in idx_to_label:
        m, x, y, fam = points[i]
        labels.append(make_label_full(m))
        sel_points.append(points[i])

    # repelled annotations
    if sel_points:
        pos = repel_labels(sel_points, labels, ax)
        for (model, x, y, fam), lab in zip(sel_points, labels):
            lx, ly = pos[model]
            ax.annotate(
                lab, (x, y), xytext=(lx, ly), textcoords="data",
                fontsize=FONT_SIZE,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=BOX_ALPHA),
                arrowprops=dict(arrowstyle="-", lw=0.6,
                                color=FAMILY_COLORS.get(fam, "#666666"), alpha=ARROW_ALPHA),
                ha="left", va="center"
            )

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")

# ================================ Runner =================================
def run_for_dataset(dataset: str, metric: str, exports_root: str, out_dir: str, args):
    root = os.path.join(exports_root, dataset, metric)
    out  = os.path.join(out_dir, f"perf_vs_time_scatter_{dataset}_{metric}.png")

    points, fam_count = verified_points(root, dataset, metric)
    if not points:
        print(f"[WARN] No points for {dataset}/{metric}"); return

    # stable ordering (family, then by accuracy/perf)
    points.sort(key=lambda t: (t[3], -t[1], -t[2]))
    print(f"[INFO] {dataset}: points per family -> {dict(fam_count)} (total={len(points)})")

    plot_scatter(
        points, fam_count, dataset, metric, out,
        label_strategy=args.label_strategy,
        k_per_family=args.labels_per_family,
        grid_cols=args.grid_cols, grid_rows=args.grid_rows,
        min_dx=args.min_dx, min_dy=args.min_dy
    )

def main():
    global USE_SHORT_LABELS, REPEL_ITERS, REPEL_STRENGTH

    ap = argparse.ArgumentParser(
        description="Scatter plots (avg accuracy vs per-time performance) with readable labels."
    )
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="Datasets to plot. If omitted and --all not set, uses default list.")
    ap.add_argument("--all", action="store_true", help="Plot all default datasets.")
    ap.add_argument("--metric", default="micro", choices=["micro","macro"])
    ap.add_argument("--exports-root", default="results/exports")
    ap.add_argument("--out-dir", default="results/figv4")

    # Labeling strategies
    ap.add_argument("--label-strategy", default="per_family",
                    choices=["none","per_family","grid"],
                    help="none = no labels; per_family = up to K per family; grid = up to 1 per grid cell.")
    ap.add_argument("--labels-per-family", type=int, default=1,
                    help="K labels per family (used by --label-strategy=per_family).")
    ap.add_argument("--grid-cols", type=int, default=5, help="Grid columns (for grid strategy).")
    ap.add_argument("--grid-rows", type=int, default=4, help="Grid rows (for grid strategy).")
    ap.add_argument("--min-dx", type=float, default=0.02, help="Min X distance between labels after selection.")
    ap.add_argument("--min-dy", type=float, default=0.0002, help="Min Y distance between labels after selection.")
    ap.add_argument("--short", action="store_true", help="Use shortened labels (OFF by default).")
    ap.add_argument("--repel-iters", type=int, default=REPEL_ITERS)
    ap.add_argument("--repel-strength", type=float, default=REPEL_STRENGTH)

    args = ap.parse_args()
    USE_SHORT_LABELS = args.short
    REPEL_ITERS      = args.repel_iters
    REPEL_STRENGTH   = args.repel_strength

    datasets = DEFAULT_DATASETS if args.all else (args.datasets or DEFAULT_DATASETS)
    for ds in datasets:
        run_for_dataset(ds, args.metric, args.exports_root, args.out_dir, args)

if __name__ == "__main__":
    main()
