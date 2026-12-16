# save as: scripts/plot_acc_delta_gtsrb_rgb_vgg_vs_cyvgg.py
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


# --- INPUTS (replace with ResNet vs CyResNet variant if you want) ---
CSV_BASE = "results/exports_family/GTSRB_RGB/micro/family_curves"
CSV_A = os.path.join(CSV_BASE, "family_acc_vs_delta_VGG19-log.csv")
CSV_B = os.path.join(CSV_BASE, "family_acc_vs_delta_CyVGG19-log.csv")
label_A = "VGG19-log"
label_B = "CyVGG19-log"
out_png = "results/fig/acc_delta_gtsrb_rgb_vgglog_vs_cyvgglog.png"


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
    degA, accA_s, aucA, worstA, _, _ = report(CSV_A,15)
    degB, accB_s, aucB, worstB, _, _ = report(CSV_B,15)
    plt.figure(figsize=(7.2, 4.5), dpi=150)
    plt.plot(degA, accA_s, label=f"{label_A} (AUC={aucA:.3f}, mean model minimum={worstA:.3f})")
    plt.plot(degB, accB_s, label=f"{label_B} (AUC={aucB:.3f}, mean model minimum={worstB:.3f})")
    plt.xlabel(r"$\Delta\theta$ [deg]")
    plt.ylabel("Acc (micro)")
    plt.title("GTSRB_RGB — Acc(Δθ): VGG19-log vs CyVGG19-log")
    plt.xlim(0, 180); plt.ylim(0.0, 1.0)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower left")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    plt.savefig(out_png)
    print(f"Saved: {out_png}")

    # --- Alternative variant (ResNet vs CyResNet) ---
    # CSV_A = os.path.join(CSV_BASE, "family_acc_vs_delta_ResNet56-log.csv")
    # CSV_B = os.path.join(CSV_BASE, "family_acc_vs_delta_CyResNet56-log.csv")
    # label_A = "ResNet56-log"; label_B = "CyResNet56-log"
    # out_png = "results/fig/acc_delta_gtsrb_rgb_reslog_vs_cyreslog.png"


if __name__ == "__main__":
    main()
