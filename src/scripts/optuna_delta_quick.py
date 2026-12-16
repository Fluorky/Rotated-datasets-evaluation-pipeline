"""Compare archived Optuna measurements with explicitly scoped baselines."""
import argparse
from pathlib import Path

if __package__ in (None, ""):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from src.analysis.comparisons import write_comparisons
from src.analysis.rotation_metrics import parse_optuna_test_results, curve_from_pairs


from src.analysis.comparisons import family_summary as load_family_summary, load_family_curve_baseline


def compute_for_dataset(dataset,logs_dir,out_dir,family_dir=None,family_summary=None,
                        theta_step=15,print_mapping=False):
    return write_comparisons(dataset,logs_dir,out_dir,family_summary,theta_step,print_mapping,family_dir)


def main():
    ap = argparse.ArgumentParser(description="Build Optuna delta tables for one or many datasets.")
    ap.add_argument("--dataset", nargs="+", required=True,
                    help="One or more dataset names, e.g. GTSRB GTSRB_RGB LEGO MNIST")
    ap.add_argument("--optuna-logs", required=True,
                    help="Directory with Optuna .log files")
    ap.add_argument("--out", default="results/fig",
                    help="Output directory for CSVs (default: results/fig)")

    # You can provide either per-dataset --family-dir/--family-summary,
    # or a --family-root to auto-resolve <root>/<DATASET>/micro
    ap.add_argument("--family-dir", default=None,
                    help="Path to family exports for ONE dataset (results/exports_family/<DATASET>/micro)")
    ap.add_argument("--family-summary", default=None,
                    help="Path to family_summary_<DATASET>_micro.csv for ONE dataset")
    ap.add_argument("--family-root", default=None,
                    help="If provided, use <root>/<DATASET>/micro for family-dir and family-summary")

    ap.add_argument("--theta-step", type=int, default=15,
                    help="Δθ bin size in degrees (default: 15)")
    ap.add_argument("--print-mapping", action="store_true",
                    help="Print baseline keys detected from family summary")
    args = ap.parse_args()

    logs_dir = Path(args.optuna_logs)
    out_dir  = Path(args.out)

    # process each dataset
    for ds in args.dataset:
        ds_upper = ds.strip().upper()
        ds_lower = ds.strip().lower()

        # Resolve family paths:
        fam_dir = Path(args.family_dir) if args.family_dir else None
        fam_sum = Path(args.family_summary) if args.family_summary else None

        if args.family_root:
            # Prefer per-dataset subdir under family_root
            root = Path(args.family_root)
            candidate_dir = root / ds_upper / "micro"
            candidate_sum = candidate_dir / f"family_summary_{ds_upper}_micro.csv"
            if candidate_dir.exists():
                fam_dir = candidate_dir
            if candidate_sum.exists():
                fam_sum = candidate_sum

        print(f"--- DATASET: {ds_upper} ---")
        if fam_dir:  print(f"family-dir: {fam_dir}")
        if fam_sum:  print(f"family-summary: {fam_sum}")

        compute_for_dataset(
            dataset=ds_upper,
            logs_dir=logs_dir,
            out_dir=out_dir,
            family_dir=fam_dir,
            family_summary=fam_sum,
            theta_step=args.theta_step,
            print_mapping=args.print_mapping
        )


if __name__ == "__main__":
    main()
