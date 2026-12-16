"""Compare archived Optuna measurements with explicitly scoped baselines."""
import argparse
from pathlib import Path

if __package__ in (None, ""):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from src.analysis.comparisons import write_comparisons
from src.analysis.rotation_metrics import parse_optuna_test_results, curve_from_pairs


from statistics import mean


def parse_optuna_log(path):
    train,tests = parse_optuna_test_results(path)
    return train,list(tests.items())


def metrics_from_pairs(train_label,pairs,theta_step=15):
    _,_,(auc,worst,_) = curve_from_pairs(train_label,pairs,theta_step)
    return mean(a for _,a in pairs) if pairs else float("nan"),auc,worst,len(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--optuna-logs", required=True)
    parser.add_argument("--db", required=True)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--theta-step", type=int, default=15)
    parser.add_argument("--out", default="results/fig")
    args = parser.parse_args()
    print(write_comparisons(args.dataset,args.optuna_logs,args.out,step=args.theta_step,
                            db=args.db,snapshot=args.snapshot))


if __name__ == "__main__":
    main()
