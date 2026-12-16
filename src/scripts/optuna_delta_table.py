"""Compare archived Optuna measurements with explicitly scoped baselines."""
import argparse
from pathlib import Path

if __package__ in (None, ""):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from src.analysis.comparisons import write_comparisons
from src.analysis.rotation_metrics import parse_optuna_test_results, curve_from_pairs


from src.analysis.comparisons import family_summary as load_family_baseline


def acc_delta_curve_and_auc(train_label,test_map,theta_step=15):
    x,y,(auc,worst,_) = curve_from_pairs(train_label,test_map.items(),theta_step)
    return x,y,auc,worst


def build_table_for_dataset(dataset,logs_dir,out_dir,family_summary=None,
                            theta_step=15,print_mapping=False):
    return write_comparisons(dataset,logs_dir,out_dir,family_summary,theta_step,print_mapping)


def main():
    p = argparse.ArgumentParser(description="Build Optuna vs baseline delta table for a dataset.")
    p.add_argument("--dataset", required=True, help="Dataset name, e.g. LEGO, MNIST, GTSRB, GTSRB_RGB")
    p.add_argument("--optuna-logs", required=True, help="Directory with Optuna .log files")
    p.add_argument("--out", default="results/fig", help="Output directory (default: results/fig)")
    p.add_argument("--family-summary", default=None,
                   help="Optional path to results/exports_family/<DATASET>/micro/family_summary_<DATASET>_micro.csv")
    p.add_argument("--theta-step", type=int, default=15, help="Bin size (deg) for Δθ curve/AUC (default: 15)")
    p.add_argument("--print-mapping", action="store_true", help="Print baseline keys and unmatched runs")
    args = p.parse_args()

    logs_dir = Path(args.optuna_logs)
    out_dir = Path(args.out)

    build_table_for_dataset(
        dataset=args.dataset,
        logs_dir=logs_dir,
        out_dir=out_dir,
        family_summary=Path(args.family_summary) if args.family_summary else None,
        theta_step=args.theta_step,
        print_mapping=args.print_mapping
    )

if __name__ == "__main__":
    main()
