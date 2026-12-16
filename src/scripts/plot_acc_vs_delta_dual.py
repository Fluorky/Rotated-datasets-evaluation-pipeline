if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import csv, os, sys
import matplotlib.pyplot as plt

from src.analysis.angular_csv import display, family_file


def read_curve(filepath, step=None):
    return display(filepath, step)


def plot_dual(csv_a, label_a, csv_b, label_b, title, out_png):
    xs_a, ys_a = read_curve(csv_a,15)
    xs_b, ys_b = read_curve(csv_b,15)

    plt.figure()
    plt.plot(xs_a, ys_a, label=label_a)
    plt.plot(xs_b, ys_b, label=label_b)
    plt.xlabel("Δθ [deg]")
    plt.ylabel("Acc(Δθ)")
    plt.title(title)
    plt.xlim(0, 180)
    plt.ylim(0.0, 1.0)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    print(f"[OK] Saved: {out_png}")

if __name__ == "__main__":
    # Example CLI:
    # python scripts/plot_acc_vs_delta_dual.py A.csv "ResNet56-linear" B.csv "CyResNet56-linear" "LEGO — Acc(Δθ)" out.png
    if len(sys.argv) != 7:
        print("Usage: python plot_acc_vs_delta_dual.py <csv_a> <label_a> <csv_b> <label_b> <title> <out_png>")
        sys.exit(1)
    _, ca, la, cb, lb, ti, outp = sys.argv
    plot_dual(ca, la, cb, lb, ti, outp)
