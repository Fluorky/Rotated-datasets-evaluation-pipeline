#!/usr/bin/env python3
# scripts/plot_avgperf_bar.py
# -*- coding: utf-8 -*-

from __future__ import annotations
if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import csv, os, sys, argparse, re
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ---- Family detection & colors ---------------------------------------------

def detect_family(name: str) -> str:
    from src.analysis.comparisons import architecture
    return architecture(name).removesuffix('19').removesuffix('56')


FAMILY_COLORS = {
    "CyVGG":    "#1f77b4",  # blue
    "VGG":      "#ff7f0e",  # orange
    "ResNet":   "#2ca02c",  # green
    "CyResNet": "#d62728",  # red
    "Other":    "#7f7f7f",  # gray
}

# ---- IO ---------------------------------------------------------------------

def load_rows(csv_path: str):
    from pathlib import Path
    from src.analysis.efficiency import read_report
    path = Path(csv_path)
    if path.name != "ranking_timeaware_avgperf.csv":
        raise ValueError("Expected the V5.2 average performance ranking")
    rows = read_report(path.parent)
    for row in rows:
        row["min_scenario_perf"] = float(row["min_scenario_perf"])
    return sorted(rows, key=lambda row: (-row["avg_perf"], row["model"])), True


def plot_avgperf(
    csv_path: str,
    out_png: str,
    *,
    top_k: int = 30,
    horizontal: bool = True,
    title: str | None = None,
    base_font: float = 8.0,
    tick_font: float = 8.0,
    label_font: float = 9.0,
    title_font: float = 10.0,
    legend_font: float = 8.0,
    dpi: int = 300,
    figsize_w: float | None = None,
    figsize_h: float | None = None,
    strip_prefix: str | None = None,
    family_colors: dict[str, str] = FAMILY_COLORS,
):
    rows, has_robust = load_rows(csv_path)
    if not rows:
        raise SystemExit("No data rows in CSV.")
    rows = rows[:max(1, top_k)]

    labels = [(r["model"][len(strip_prefix):] if strip_prefix and r["model"].startswith(strip_prefix) else r["model"])
              for r in rows]
    avgp = [r["avg_perf"] for r in rows]
    robp = [r["min_scenario_perf"] for r in rows]
    fams = [detect_family(r["model"]) for r in rows]
    colors = [family_colors.get(f, family_colors["Other"]) for f in fams]

    # auto figure size
    max_label_len = max(len(s) for s in labels)
    if figsize_w is None or figsize_h is None:
        if horizontal:
            n = len(rows)
            auto_h = max(4.0, 0.28 * n)
            auto_w = max(10.0, 8.0 + 0.12 * max_label_len)
            figsize = (figsize_w or auto_w, figsize_h or auto_h)
        else:
            n = len(rows)
            auto_w = max(10.0, 8.0 + 0.06 * max_label_len)
            auto_h = 6.0
            figsize = (figsize_w or auto_w, figsize_h or auto_h)
    else:
        figsize = (figsize_w, figsize_h)

    plt.rcParams["font.size"] = base_font
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=False)

    if horizontal:
        y = list(range(len(rows)))
        # ax.barh(y, avgp, color=colors, edgecolor="none", label="avg_perf")
        ax.barh(y, avgp, color=colors, edgecolor="none", label="avg_perf", alpha=0.8)

        if has_robust and any(v is not None for v in robp):
            ys = [i for i, v in enumerate(robp) if v is not None]
            xs = [v for v in robp if v is not None]
            point_colors = [colors[i] for i in ys]
            # ax.scatter(xs, ys, marker="o", s=18, label="min_scenario_perf", c=point_colors)
            ax.scatter(xs, ys, marker="o", s=18, label="min_scenario_perf", c=point_colors, zorder=3)

        ax.set_yticks(y, labels=labels)
        ax.tick_params(axis="y", labelsize=tick_font)
        ax.tick_params(axis="x", labelsize=tick_font)
        ax.invert_yaxis()
        ax.set_xlabel("performance per time (Acc/time)", fontsize=label_font)
        plt.subplots_adjust(left=0.28, right=0.98, top=0.90, bottom=0.06)
    else:
        x = list(range(len(rows)))
        ax.bar(x, avgp, color=colors, edgecolor="none", label="avg_perf")

        if has_robust and any(v is not None for v in robp):
            xs = [i for i, v in enumerate(robp) if v is not None]
            ys = [v for v in robp if v is not None]
            point_colors = [colors[i] for i in xs]
            # ax.scatter(xs, ys, marker="o", s=18, label="min_scenario_perf", c=point_colors)
            ax.scatter(xs, ys, marker="o", s=18, label="min_scenario_perf", c=point_colors, zorder=3)

        ax.set_xticks(x, labels=labels, rotation=30, ha="right")
        ax.tick_params(axis="x", labelsize=tick_font)
        ax.tick_params(axis="y", labelsize=tick_font)
        ax.set_ylabel("performance per time (Acc/time)", fontsize=label_font)
        plt.subplots_adjust(left=0.10, right=0.98, top=0.90, bottom=0.35)

    if title:
        ax.set_title(title, fontsize=title_font)

    ax.grid(True, axis="both", linestyle="--", alpha=0.35)

    # family legend
    fam_order = ["VGG", "CyVGG", "ResNet", "CyResNet", "Other"]
    fam_patches = [Patch(facecolor=family_colors[f], label=f) for f in fam_order if any(ff == f for ff in fams)]

    leg1 = ax.legend(handles=fam_patches, title="Family", loc="upper left", bbox_to_anchor=(1.01, 1.00),
                     frameon=True, prop={"size": legend_font})
    ax.add_artist(leg1)

    if has_robust:
        ax.legend(title="Metrics", loc="upper left", bbox_to_anchor=(1.01, 0.74),
                  frameon=True, prop={"size": legend_font})

    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")

# ---- CLI --------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Plot time-aware performance (avg_perf, min_scenario_perf) colored by model family.")
    ap.add_argument("csv", help="ranking_timeaware_avgperf.csv")
    ap.add_argument("out", help="output PNG")
    ap.add_argument("--top-k", type=int, default=30)
    ap.add_argument("--horizontal", action="store_true", help="use horizontal bars (default)")
    ap.add_argument("--vertical", action="store_true", help="use vertical bars")
    ap.add_argument("--base-font", type=float, default=8.0)
    ap.add_argument("--tick-font", type=float, default=8.0)
    ap.add_argument("--label-font", type=float, default=9.0)
    ap.add_argument("--title-font", type=float, default=10.0)
    ap.add_argument("--legend-font", type=float, default=8.0)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--fig-w", type=float, default=None)
    ap.add_argument("--fig-h", type=float, default=None)
    ap.add_argument("--title", type=str, default=None)
    ap.add_argument("--strip-prefix", type=str, default=None)
    return ap.parse_args(argv)

def main(argv=None):
    args = parse_args(argv)
    horizontal = True
    if args.vertical:
        horizontal = False
    elif args.horizontal:
        horizontal = True

    plot_avgperf(
        args.csv, args.out,
        top_k=args.top_k, horizontal=horizontal, title=args.title,
        base_font=args.base_font, tick_font=args.tick_font, label_font=args.label_font,
        title_font=args.title_font, legend_font=args.legend_font,
        dpi=args.dpi, figsize_w=args.fig_w, figsize_h=args.fig_h,
        strip_prefix=args.strip_prefix,
    )

if __name__ == "__main__":
    main()
