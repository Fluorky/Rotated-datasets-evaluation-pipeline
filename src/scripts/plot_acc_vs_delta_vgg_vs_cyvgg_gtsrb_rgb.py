# save as: scripts/plot_acc_vs_delta_vgg_vs_cyvgg_gtsrb_rgb.py
import os, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# Support both ``python -m src.scripts...`` and direct script execution.
if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from src.analysis.rotation_metrics import curve_metrics


# --- CONFIG ---
VGG_CSV = "results/exports_family/GTSRB_RGB/micro/family_curves/family_acc_vs_delta_VGG19-log.csv"
CYVGG_CSV = "results/exports_family/GTSRB_RGB/micro/family_curves/family_acc_vs_delta_CyVGG19-log.csv"
SEP = ","  # change to ";" if your CSVs use the European format
OUT_PNG = "results/fig/acc_vs_delta_GTSRB_RGB_VGG19_vs_CyVGG19_log.png"


from src.analysis.angular_csv import display, report


def load_curve(path, sep=",", step=None):
    return display(path,step,sep)


load_delta_curve = load_curve


def auc_norm(deg, acc, step=90):
    # Compatibility API for a 90-degree protocol. Plot entry points declare 15 degrees.
    order = np.argsort(deg)
    return curve_metrics(np.asarray(deg)[order],np.asarray(acc)[order],step)[0]


auc_theta_norm = auc_norm


def main():
    x_vgg,y_vgg,auc_vgg,w_vgg,_,_ = report(VGG_CSV,15,SEP)
    x_cy,y_cy,auc_cy,w_cy,_,_ = report(CYVGG_CSV,15,SEP)
    plt.figure(figsize=(8.8, 5.2), dpi=150)
    plt.plot(x_vgg, y_vgg, label=f"VGG19-log  (AUCθ={auc_vgg:.3f}, mean model minimum={w_vgg:.3f})")
    plt.plot(x_cy , y_cy , label=f"CyVGG19-log (AUCθ={auc_cy:.3f}, mean model minimum={w_cy:.3f})")
    plt.xlabel("Δθ [deg]")
    plt.ylabel("Acc (micro)")
    plt.title("GTSRB_RGB — Acc(Δθ): VGG19-log vs CyVGG19-log")
    plt.xlim(0, 180)
    plt.ylim(0, 1.0)
    plt.grid(True, alpha=0.3)
    plt.legend()
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUT_PNG)
    print(f"[OK] Saved: {OUT_PNG}")

    # --- print differences (for use in text) ---
    print("\nDifference summary (CyVGG19-log minus VGG19-log):")
    print(f"AUCθ: {auc_cy:.3f} – {auc_vgg:.3f}  (Δ {auc_cy-auc_vgg:+.3f})")
    print(f"mean model minimum: {w_cy:.3f} – {w_vgg:.3f}  (Δ {w_cy-w_vgg:+.3f})")


if __name__ == "__main__":
    main()
