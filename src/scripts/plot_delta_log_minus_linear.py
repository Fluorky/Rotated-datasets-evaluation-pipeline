if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import csv, os, sys, re
from statistics import mean
import matplotlib.pyplot as plt

# --- helpers ---------------------------------------------------------------

def read_rows(path):
    """Read CSV rows into a list of dictionaries."""
    with open(path, newline="", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        if not rdr.fieldnames or len(set(rdr.fieldnames)) != len(rdr.fieldnames):
            raise ValueError("Missing or duplicate columns")
        return list(rdr)


def validate_summary(rows, dataset):
    """Validate a declared family population before computing any difference."""
    if not rows or len({r.get("population") for r in rows}) != 1:
        raise ValueError("Incompatible populations")
    expected = dict(dataset=dataset, metric="micro", protocol="historical_midpoint",
                    unit="fraction", aggregation="mean_of_model_metrics")
    for row in rows:
        if not row.get("population") or any(row.get(k) != v for k, v in expected.items()):
            raise ValueError("Missing or incompatible summary metadata")
        for key, value in extract_metrics(row).items():
            if key != "avg_perf" and value is not None and not 0 <= value <= 1:
                raise ValueError("Accuracy outside fraction range")

def get_float(row, candidates):
    import math
    values = [float(row[k]) for k in candidates if row.get(k) not in (None,"")]
    if len(values)>1 or any(not math.isfinite(v) for v in values):
        raise ValueError(f"Ambiguous or nonfinite metric: {candidates}")
    return values[0] if values else None


def difference(linear,log):
    return None if linear is None or log is None else log-linear


def extract_metrics(row):
    """Extract key metrics from a row (adjusted to match your CSV column names)."""
    return {
        "avg":      get_float(row, ["avg","mean","avg_mean"]),
        "auc":      get_float(row, ["auc_theta","auc_theta_norm","auc","auc_theta_mean"]),
        "worst":    get_float(row, ["acc_worst","worst","worst_acc","acc_worst_mean"]),
        "avg_perf": get_float(row, ["avg_perf","perf_per_time","avg_perf_mean"]),
    }

def find_variant(rows, family_key, variant_tag):
    """
    Works with a CSV where column 'family' contains combined names, e.g.:
    'CyResNet56-linear' and 'CyResNet56-log'.

    variant_tag: 'linear' or 'log'
    """
    from src.analysis.comparisons import family_key as parse_key
    key = parse_key(dict(arch=family_key,act=variant_tag))
    matches = [r for r in rows if parse_key(r)==key]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous family: {key}")
    return (matches[0].get("family", family_key), extract_metrics(matches[0])) if matches else (None, None)


def verified_variants(root, dataset, family):
    from src.analysis.efficiency import read_report
    rows = read_report(root, dataset, "micro")
    result = []
    populations = []
    from src.analysis.rotation_metrics import MODEL_SUFFIX, validate_scenario
    for tag in ("linear", "log"):
        from src.analysis.comparisons import identity
        cohort = [r for r in rows if identity(r["model"]) == (family.lower(), tag+"polar")]
        if cohort:
            population = [validate_scenario(MODEL_SUFFIX.search(r["model"])[1]) for r in cohort]
            if len(population) != len(set(population)):
                raise ValueError("Ambiguous training scenarios")
            populations.append(set(population))
            result.append(dict(family=f"{family}-{tag}", avg=mean(r["avg"] for r in cohort),
                               avg_perf=mean(r["avg_perf"] for r in cohort)))
    if len(populations) == 2 and populations[0] != populations[1]:
        raise ValueError("Different training populations")
    return result


def format_line(metric, lin_val, log_val):
    """Format a delta line: linear → log with Δ difference."""
    if lin_val is None or log_val is None:
        return f"{metric}: n/a"
    delta = log_val - lin_val
    return f"{metric} {lin_val:.3f} → {log_val:.3f} (Δ {delta:+.3f})"

def plot_delta_bars(out_png, deltas_dict, title=None):
    """Create a bar plot showing deltas (log − linear) for metrics."""
    keys = ["avg","auc","worst","avg_perf"]
    labels = ["avg","AUC_theta","worst","avg_perf"]
    labels = [label for k, label in zip(keys, labels) if deltas_dict.get(k) is not None]
    vals = [deltas_dict[k] for k in keys if deltas_dict.get(k) is not None]

    x = list(range(len(labels)))
    plt.figure()
    plt.bar(x, vals)
    plt.axhline(0.0, linewidth=1)
    plt.xticks(x, labels, rotation=0)
    plt.ylabel("Δ (log − linear)")
    if title:
        plt.title(title)
    plt.grid(True, axis="y", linestyle="--", alpha=0.5)
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    print("Saved:", out_png)

# --- main ------------------------------------------------------------------

def main():
    if len(sys.argv) < 5:
        print("Usage:")
        print("  python scripts/plot_delta_log_minus_linear.py "
              "<summary_csv> <dataset> <family_key> <out_png>")
        print("Example:")
        print("  python scripts/plot_delta_log_minus_linear.py "
              "results/exports_family/MNIST/micro/family_summary_MNIST_micro.csv "
              "MNIST CyResNet56 results/fig/delta_log_minus_linear_MNIST_CyResNet56.png")
        sys.exit(1)

    summary_csv = sys.argv[1]
    dataset     = sys.argv[2]
    family_key  = sys.argv[3]
    out_png     = sys.argv[4]

    if os.path.isdir(summary_csv):
        rows = verified_variants(summary_csv, dataset, family_key)
    else:
        rows = read_rows(summary_csv)
        validate_summary(rows, dataset)
        for row in rows:
            for column in ("avg_perf", "perf_per_time", "avg_perf_mean"):
                row.pop(column, None)

    # match entries like 'CyResNet56-linear' / 'CyResNet56-log' in the 'family' column
    name_lin, m_lin = find_variant(rows, family_key, "linear")
    name_log, m_log = find_variant(rows, family_key, "log")

    if m_lin is None or m_log is None:
        print(f"Could not find linear/log pair for '{family_key}'. "
              f"Check names in {summary_csv}")
        # for convenience — print available 'family' values
        fam_vals = sorted({(r.get('family') or '') for r in rows})
        print("Available 'family' values:", fam_vals)
        sys.exit(2)

    # compute deltas (log - linear)
    deltas = {}
    for k in ["avg","auc","worst","avg_perf"]:
        v_lin = m_lin.get(k)
        v_log = m_log.get(k)
        deltas[k] = difference(v_lin,v_log)

    # print summary lines for thesis/report
    print(f"[{dataset}] {family_key} — log vs linear:")
    print(format_line("avg",       m_lin.get("avg"),      m_log.get("avg")))
    print(format_line("AUC_theta", m_lin.get("auc"),      m_log.get("auc")))
    print(format_line("worst",     m_lin.get("worst"),    m_log.get("worst")))
    print(format_line("avg_perf",  m_lin.get("avg_perf"), m_log.get("avg_perf")))

    # plot
    ttl = f"{dataset}: Δ(log−linear) — {family_key}"
    plot_delta_bars(out_png, deltas, title=ttl)

if __name__ == "__main__":
    main()
