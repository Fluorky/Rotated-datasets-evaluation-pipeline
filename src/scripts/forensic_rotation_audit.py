#!/usr/bin/env python3
r"""
Forensic audit of rotation experiments from confusion_matrix.npy files.

Scans only .npy matrices (ignores large PNG heatmaps), reconstructs:
- raw micro accuracy per train->test pair,
- legacy Δθ exactly as old matrix_analyzer effectively interpreted names,
- corrected midpoint Δθ after splitting "_test_on_",
- strict fixed-angle Δθ using only non-rotated / rotated-N scenarios,
- family-level Acc(Δθ) curves and normalized trapezoidal AUC.

Usage:
    python forensic_rotation_audit.py ^
      --cm-root "D:\...\logs\json_GTSRB_RGB\confusion_matrices" ^
      --out "D:\...\forensic_GTSRB_RGB"
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


ANGLE_TOKEN = re.compile(
    r"(?i)(?:rotated-(\d+)(?:-(\d+))?)|(?:range[_-](\d+)[_-](\d+))|(?:full[_-]0[_-]360)"
)
FIXED_TOKEN = re.compile(r"(?i)^rotated-(\d+(?:\.\d+)?)$")


def family_polar(model: str) -> tuple[str, str]:
    s = model.lower()
    if "cyresnet56" in s:
        family = "CyResNet56"
    elif "resnet56" in s:
        family = "ResNet56"
    elif "cyvgg19" in s:
        family = "CyVGG19"
    elif "vgg19" in s:
        family = "VGG19"
    else:
        family = "OTHER"

    if "logpolar" in s:
        polar = "log"
    elif "linearpolar" in s:
        polar = "linear"
    else:
        polar = "other"
    return family, polar


def train_scenario_from_model(model: str) -> str:
    m = re.search(r"(?:linearpolar|logpolar)_(.*)$", model, re.I)
    return m.group(1) if m else model


def split_test_case(test_case: str) -> tuple[str | None, str]:
    parts = re.split(r"(?i)_test_on_", test_case, maxsplit=1)
    if len(parts) == 2:
        return parts[0], parts[1]
    return None, test_case


def interval_from_token(name: str) -> tuple[float, float] | None:
    s = name.lower()
    m = ANGLE_TOKEN.search(s)
    if not m:
        if "non_rotated" in s:
            return (0.0, 0.0)
        return None

    if m.group(1):
        a = float(m.group(1))
        b = float(m.group(2)) if m.group(2) else a
        return (a, b)

    if m.group(3):
        return (float(m.group(3)), float(m.group(4)))

    return (0.0, 360.0)


def center_deg(iv: tuple[float, float]) -> float:
    a, b = iv
    if b >= a:
        return (a + b) / 2.0
    return (a + ((b + 360.0 - a) / 2.0)) % 360.0


def circular_delta(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return 360.0 - d if d > 180.0 else d


def midpoint_delta(train_name: str, test_name: str) -> float | None:
    ti = interval_from_token(train_name)
    vi = interval_from_token(test_name)
    if ti is None or vi is None:
        return None
    return circular_delta(center_deg(ti), center_deg(vi))


def fixed_angle(name: str) -> float | None:
    s = name.lower().replace("\\", "/").split("/")[-1]
    if "non_rotated" in s and "merged" not in s:
        return 0.0
    m = FIXED_TOKEN.fullmatch(s)
    return float(m.group(1)) if m else None


def bin_delta(d: float | None, step: int) -> float | None:
    if d is None or not np.isfinite(d):
        return None
    return float(min(int(round(d / step) * step), 180))


def micro_accuracy(cm: np.ndarray) -> float:
    total = float(cm.sum())
    return float(np.trace(cm)) / total if total > 0 else np.nan


def validate_cm(cm: np.ndarray, path: Path) -> None:
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(f"{path}: matrix must be square 2D, got {cm.shape}")
    if not np.all(np.isfinite(cm)):
        raise ValueError(f"{path}: matrix contains non-finite values")
    if np.any(cm < 0):
        raise ValueError(f"{path}: matrix contains negative counts")


def normalized_auc(curve: pd.DataFrame) -> float | None:
    curve = curve.sort_values("delta")
    if len(curve) < 2:
        return None
    x = curve["delta"].to_numpy(dtype=float)
    y = curve["accuracy"].to_numpy(dtype=float)
    span = x[-1] - x[0]
    if span <= 0:
        return None
    return float(np.trapezoid(y, x) / span)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cm-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--theta-step", type=int, default=15)
    args = ap.parse_args()

    root = args.cm_root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(root.rglob("confusion_matrix.npy"))
    if not files:
        raise SystemExit(f"No confusion_matrix.npy files under: {root}")

    rows = []
    errors = []

    for i, p in enumerate(files, 1):
        try:
            rel = p.relative_to(root)
            if len(rel.parts) < 3:
                raise ValueError(f"unexpected layout: {rel}")

            model = rel.parts[0]
            test_case = rel.parts[1]
            train_from_case, actual_test = split_test_case(test_case)
            train_from_model = train_scenario_from_model(model)

            cm = np.load(p, allow_pickle=False)
            validate_cm(cm, p)
            acc = micro_accuracy(cm)

            family, polar = family_polar(model)

            # Legacy behavior: parse first angle token from whole model/test_case strings.
            old_delta = midpoint_delta(model, test_case)

            # Minimal parser fix: split _test_on_ first.
            corrected_delta = midpoint_delta(train_from_model, actual_test)

            # Methodologically strict curve: fixed-angle train and fixed-angle test only.
            tr_fixed = fixed_angle(train_from_model)
            te_fixed = fixed_angle(actual_test)
            strict_delta = (
                circular_delta(tr_fixed, te_fixed)
                if tr_fixed is not None and te_fixed is not None
                else None
            )

            prefix_matches = (
                train_from_case is None
                or train_from_case == train_from_model
            )

            rows.append(
                {
                    "model": model,
                    "family": family,
                    "polar": polar,
                    "train_from_model": train_from_model,
                    "train_from_test_case": train_from_case,
                    "test": actual_test,
                    "test_case_raw": test_case,
                    "accuracy": acc,
                    "n": int(cm.sum()),
                    "old_delta": old_delta,
                    "corrected_midpoint_delta": corrected_delta,
                    "strict_fixed_delta": strict_delta,
                    "prefix_matches_model": prefix_matches,
                    "path": str(p),
                }
            )
        except Exception as e:
            errors.append({"path": str(p), "error": repr(e)})

        if i % 1000 == 0:
            print(f"Scanned {i}/{len(files)} matrices...")

    df = pd.DataFrame(rows)
    df.to_csv(out / "raw_pairs.csv", index=False)

    if errors:
        pd.DataFrame(errors).to_csv(out / "errors.csv", index=False)

    # Old-vs-corrected parser impact.
    comparable = df.dropna(subset=["old_delta", "corrected_midpoint_delta"]).copy()
    comparable["delta_changed"] = (
        np.abs(comparable["old_delta"] - comparable["corrected_midpoint_delta"]) > 1e-9
    )
    comparable.to_csv(out / "old_vs_corrected_delta.csv", index=False)

    def aggregate_curve(delta_col: str, filename: str) -> pd.DataFrame:
        x = df.dropna(subset=[delta_col, "accuracy"]).copy()
        x["delta"] = x[delta_col].map(lambda v: bin_delta(float(v), args.theta_step))
        agg = (
            x.groupby(["family", "polar", "delta"], as_index=False)
             .agg(accuracy=("accuracy", "mean"), n_pairs=("accuracy", "size"))
             .sort_values(["family", "polar", "delta"])
        )
        agg.to_csv(out / filename, index=False)
        return agg

    corr_curve = aggregate_curve(
        "corrected_midpoint_delta", "family_acc_delta_corrected_midpoint.csv"
    )
    strict_curve = aggregate_curve(
        "strict_fixed_delta", "family_acc_delta_strict_fixed.csv"
    )

    def auc_table(curve: pd.DataFrame, filename: str) -> pd.DataFrame:
        result = []
        for (family, polar), g in curve.groupby(["family", "polar"]):
            result.append(
                {
                    "family": family,
                    "polar": polar,
                    "auc_over_observed_span": normalized_auc(g),
                    "min_delta": float(g["delta"].min()),
                    "max_delta": float(g["delta"].max()),
                    "n_delta_bins": int(g["delta"].nunique()),
                    "n_pairs": int(g["n_pairs"].sum()),
                }
            )
        result = pd.DataFrame(result).sort_values(
            "auc_over_observed_span", ascending=False
        )
        result.to_csv(out / filename, index=False)
        return result

    corr_auc = auc_table(
        corr_curve, "family_auc_corrected_midpoint.csv"
    )
    strict_auc = auc_table(
        strict_curve, "family_auc_strict_fixed.csv"
    )

    changed = int(comparable["delta_changed"].sum()) if len(comparable) else 0
    total_cmp = len(comparable)
    mismatch = int((~df["prefix_matches_model"]).sum())

    summary = [
        f"CM root: {root}",
        f"confusion_matrix.npy files: {len(files)}",
        f"successfully parsed: {len(df)}",
        f"errors: {len(errors)}",
        f"train-prefix/model mismatches: {mismatch}",
        f"rows comparable old vs corrected Δθ: {total_cmp}",
        f"rows whose Δθ changes after splitting _test_on_: {changed}",
        f"change rate: {(changed / total_cmp * 100.0) if total_cmp else 0.0:.2f}%",
        "",
        "Corrected midpoint family AUC:",
        corr_auc.to_string(index=False),
        "",
        "Strict fixed-angle family AUC:",
        strict_auc.to_string(index=False),
        "",
        "IMPORTANT:",
        "- corrected_midpoint reproduces the old midpoint concept but fixes parsing;",
        "- strict_fixed uses only non-rotated / rotated-N train/test scenarios;",
        "- merged/range scenarios are intentionally excluded from strict_fixed;",
        "- no missing Δθ bins are forward/back-filled.",
    ]

    (out / "SUMMARY.txt").write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
