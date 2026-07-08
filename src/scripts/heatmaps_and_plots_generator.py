import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# === Load matrices (GTSRB RGB, LinearPolar) ===
paths = {
    "CyResNet56_Linear": "/mnt/data/accuracy_matrix_cyresnet56_linearpolar.csv",
    "ResNet56_Linear": "/mnt/data/accuracy_matrix_resnet56_linearpolar.csv",
    "CyVGG19_Linear": "/mnt/data/accuracy_matrix_cyvgg19_linearpolar.csv",
    "VGG19_Linear": "/mnt/data/accuracy_matrix_vgg19_linearpolar.csv",
}

def load_numeric_csv(path):
    df = pd.read_csv(path, header=None)
    df = df.apply(pd.to_numeric, errors="coerce")
    return df

mats = {k: load_numeric_csv(v) for k, v in paths.items()}

# === Helpers ===
def plot_heatmap_deg(df, title, outfile, cmap='magma'):
    M = df.values.astype(float)
    n = M.shape[0]
    # map pixel grid to degrees 0..360
    extent = (0, 360, 0, 360)
    plt.figure(figsize=(6.2, 5.4))
    plt.imshow(M, origin='lower', extent=extent, aspect='auto', cmap=cmap)
    cbar = plt.colorbar()
    cbar.set_label("Accuracy [%]")
    plt.title(title)
    plt.xlabel("Test θ [deg]")
    plt.ylabel("Train θ [deg]")
    # Ticks every 60 degrees
    ticks = np.arange(0, 361, 60)
    plt.xticks(ticks)
    plt.yticks(ticks)
    plt.tight_layout()
    plt.savefig(outfile, dpi=220)
    plt.close()

def delta_stats(df):
    """Return angles [deg], mean acc per Δθ, and std per Δθ."""
    M = df.values.astype(float)
    n = M.shape[0]
    means, stds, angles = [], [], []
    for d in range(n):
        vals = [M[i, (i + d) % n] for i in range(n) if not np.isnan(M[i, (i + d) % n])]
        if len(vals) == 0:
            m, s = np.nan, np.nan
        else:
            m, s = float(np.mean(vals)), float(np.std(vals))
        means.append(m); stds.append(s)
        angles.append(360 * d / n)
    return np.array(angles), np.array(means), np.array(stds)

def plot_delta_curves(df_base, df_cy, title, outfile,
                      color_cy='#008080', color_base='#444444'):
    ang_b, mean_b, std_b = delta_stats(df_base)
    ang_c, mean_c, std_c = delta_stats(df_cy)
    plt.figure(figsize=(7.0, 5.2))
    # Base
    plt.plot(ang_b, mean_b, marker='o', label=title.split(' — ')[-1].split(' vs ')[0], color=color_base)
    plt.fill_between(ang_b, mean_b-std_b, mean_b+std_b, alpha=0.15, color=color_base)
    # Cy
    plt.plot(ang_c, mean_c, marker='o', label='Cy' + title.split(' vs ')[-1].split(' vs ')[0], color=color_cy)
    plt.fill_between(ang_c, mean_c-std_c, mean_c+std_c, alpha=0.20, color=color_cy)
    plt.xlabel("Δθ [degrees]")
    plt.ylabel("Mean accuracy [%]")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(outfile, dpi=220)
    plt.close()

# === Render improved heatmaps with clean labels & new colormap ===
plot_heatmap_deg(mats["CyResNet56_Linear"], "GTSRB RGB — CyResNet56 (LinearPolar) — Accuracy [%]",
                 "/mnt/data/gtsrb_rgb_cyresnet56_linear_heatmap_clean.png", cmap='magma')

plot_heatmap_deg(mats["ResNet56_Linear"], "GTSRB RGB — ResNet56 (LinearPolar) — Accuracy [%]",
                 "/mnt/data/gtsrb_rgb_resnet56_linear_heatmap_clean.png", cmap='magma')

plot_heatmap_deg(mats["CyVGG19_Linear"], "GTSRB RGB — CyVGG19 (LinearPolar) — Accuracy [%]",
                 "/mnt/data/gtsrb_rgb_cyvgg19_linear_heatmap_clean.png", cmap='magma')

plot_heatmap_deg(mats["VGG19_Linear"], "GTSRB RGB — VGG19 (LinearPolar) — Accuracy [%]",
                 "/mnt/data/gtsrb_rgb_vgg19_linear_heatmap_clean.png", cmap='magma')

# === Render Δθ curves with mean ± std bands and new colors ===
plot_delta_curves(mats["ResNet56_Linear"], mats["CyResNet56_Linear"],
                  "GTSRB RGB — ResNet56 vs CyResNet56 — Accuracy vs Δθ",
                  "/mnt/data/gtsrb_rgb_resnet_delta_summary_clean.png",
                  color_cy="#0E7C7B", color_base="#8B0000")

plot_delta_curves(mats["VGG19_Linear"], mats["CyVGG19_Linear"],
                  "GTSRB RGB — VGG19 vs CyVGG19 — Accuracy vs Δθ",
                  "/mnt/data/gtsrb_rgb_vgg_delta_summary_clean.png",
                  color_cy="#0E7C7B", color_base="#8B0000")

{
 "heatmaps_clean": [
     "/mnt/data/gtsrb_rgb_cyresnet56_linear_heatmap_clean.png",
     "/mnt/data/gtsrb_rgb_resnet56_linear_heatmap_clean.png",
     "/mnt/data/gtsrb_rgb_cyvgg19_linear_heatmap_clean.png",
     "/mnt/data/gtsrb_rgb_vgg19_linear_heatmap_clean.png",
 ],
 "delta_curves_clean": [
     "/mnt/data/gtsrb_rgb_resnet_delta_summary_clean.png",
     "/mnt/data/gtsrb_rgb_vgg_delta_summary_clean.png",
 ]
}
