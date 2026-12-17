"""Ranking, angular and scoped snapshot reporting orchestration."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from src.analysis.rotation_metrics import angle_grid
from src.analysis.rotation_metrics import bin_delta as _bin_delta
from src.analysis.rotation_metrics import curve_metrics
from src.analysis.rotation_metrics import delta_deg as _delta_deg
from src.analysis.rotation_metrics import rotation_names_for_eval as _rotation_names_for_eval
from statistics import mean
from typing import Dict
from typing import List
from typing import Optional
import csv
import json
import os
from .matrix_io import _ensure_dir
from .matrix_options import _export_root
from .matrix_domain import _extended_stats_table
from .matrix_repository import _fetch_eval_rows
from .matrix_repository import _fetch_eval_rows_full
from .matrix_repository import _fetch_train_times
from .matrix_domain import _is_train_like
from .matrix_options import _normalize_metric
from .matrix_io import _staged_export
from .matrix_domain import _validate_ranking
from .matrix_io import _write_csv
from .matrix_rankings import extended_stats_per_time, time_aware_rankings, balanced_efficiency
from .snapshot_repository import read_snapshot

def _export_gap_train_test(db_path: str, dataset: str, export_dir: Optional[str], metric: Optional[str] = None):
    if not export_dir:
        return
    rows = _fetch_eval_rows_full(db_path, dataset, metric)
    per_model: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {"trainlike": [], "ood": []})
    for m, t, a in rows:
        same = _is_train_like(t, m)
        if same is not None:
            per_model[m]["trainlike" if same else "ood"].append(a)
    out = []
    for m, parts in per_model.items():
        tl, od = parts["trainlike"], parts["ood"]
        if tl and od:
            gap = mean(tl) - mean(od)
            out.append((m, gap, mean(tl), mean(od)))
    out.sort(key=lambda r: -r[1])  # biggest gap first
    _write_csv(os.path.join(export_dir, "scenario_gap.csv"), out, ["model", "gap", "avg_same_scenario", "avg_other_scenario"])


def _print_extended_stats(acc_by_model: Dict[str, List[float]], export_dir: Optional[str] = None, top_n=None):
    tab = _extended_stats_table(acc_by_model)
    print("\n📈 Extended stats per model (quality):")
    for s in tab[:top_n]:
        print(
            f"🧪 {s['model']}: avg={s['avg']:.4f}, median={s['median']:.4f}, "
            f"min={s['min']:.4f}, max={s['max']:.4f}, std={s['std']:.4f}, "
            f"robust_mean={s['robust_mean']:.4f}, iqr={s['iqr']:.4f}"
        )
    if export_dir:
        _write_csv(
            os.path.join(export_dir, "ranking_quality.csv"),
            [(s["model"], s["avg"], s["median"], s["min"], s["max"], s["std"], s["robust_mean"], s["iqr"]) for s in
             tab],
            ["model", "avg", "median", "min", "max", "std", "robust_mean", "iqr"]
        )


def _print_gap_train_test(db_path: str, dataset: str, metric: Optional[str] = None):
    rows = _fetch_eval_rows_full(db_path, dataset, metric)
    if not rows:
        return
    per_model: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {"trainlike": [], "ood": []})
    for m, t, a in rows:
        same = _is_train_like(t, m)
        if same is not None:
            per_model[m]["trainlike" if same else "ood"].append(a)
    print("\n🔀 Same-scenario vs other-scenario gap:")
    for m, parts in per_model.items():
        tl = parts["trainlike"];
        od = parts["ood"]
        if tl and od:
            gap = mean(tl) - mean(od)
            print(f"🪢 {m}: gap={gap:.4f} (same={mean(tl):.4f}, other={mean(od):.4f})")


def _print_extended_stats_per_time(
        acc_by_model: Dict[str, List[float]],
        train_times: Dict[str, float],
        export_dir: Optional[str] = None,
        top_n=None,
) -> None:
    rows = extended_stats_per_time(acc_by_model, train_times)

    print("\n📈 Extended stats per model (per-time):")
    for s in rows[:top_n]:
        print(
            f"🧪 {s['model']}: "
            f"avg_perf={s['avg_perf']:.6f}, median_perf={s['median_perf']:.6f}, "
            f"min_perf={s['min_perf']:.6f}, max_perf={s['max_perf']:.6f}, "
            f"std_perf={s['std_perf']:.6f}, time={s['time']:.2f}s"
        )
    if export_dir:
        _write_csv(
            os.path.join(export_dir, "ranking_per_time.csv"),
            [(s["model"], s["avg_perf"], s["median_perf"], s["min_perf"], s["max_perf"], s["std_perf"], s["time"]) for s
             in rows],
            ["model", "avg_perf", "median_perf", "min_perf", "max_perf", "std_perf", "time_s"]
        )


def _print_time_aware_stats(
        acc_by_model: Dict[str, List[float]],
        train_times: Dict[str, float],
        alpha: float = 0.70,
        top_n: Optional[int] = None,
        export_dir: Optional[str] = None,
) -> None:
    _validate_ranking(alpha, top_n)
    top_avgperf, top_balanced = time_aware_rankings(acc_by_model, train_times, alpha)

    print("\n⚡ Time-aware ranking (average performance = avg/time):")
    for m, t, ap, rp in top_avgperf[:top_n]:
        print(f"🚀 {m}: train_time={t:.2f}s, avg_perf={ap:.6f}, min_scenario_perf={rp:.6f}")

    print("\n🏅 Balanced ranking (alpha-weighted quality + efficiency):")
    print(f"    score = {alpha:.2f}·norm(avg) + {1 - alpha:.2f}·norm(avg_perf)")
    for m, sc, avg, ap, t in top_balanced[:top_n]:
        print(f"🥇 {m}: score={sc:.4f}, avg={avg:.4f}, avg_perf={ap:.6f}, time={t:.2f}s")

    if export_dir:
        _write_csv(
            os.path.join(export_dir, "ranking_timeaware_avgperf.csv"),
            [(m, ap, rp, t) for (m, t, ap, rp) in top_avgperf],
            ["model", "avg_perf", "min_scenario_perf", "time_s"]
        )
        _write_csv(
            os.path.join(export_dir, "ranking_timeaware_balanced.csv"),
            [(m, sc, avg, ap, t) for (m, sc, avg, ap, t) in top_balanced],
            ["model", "score", "avg", "avg_perf", "time_s"]
        )


def _print_balanced_ranking_per_time(
        acc_by_model: Dict[str, List[float]],
        train_times: Dict[str, float],
        alpha: float = 0.70,
        top_n: int = 20,
        export_dir: Optional[str] = None,
) -> None:
    """
    Balanced ranking based ONLY on per-time metrics:
      score = alpha·norm(avg_perf) + (1-alpha)·norm(trimmed_mean_perf)
    where:
      avg_perf    = mean(accuracy_i / time)
      trimmed_mean_perf = 10% symmetric trimmed mean of (accuracy_i / time)
    """
    _validate_ranking(alpha, top_n)
    rows = balanced_efficiency(acc_by_model, train_times, alpha)

    if not rows:
        if export_dir:
            _write_csv(os.path.join(export_dir, "ranking_balanced_per_time.csv"), [],
                       ["model", "score", "avg_perf", "trimmed_mean_perf", "time_s"])
        print("\n⚠️ No per-time data available for balanced per-time ranking.")
        return

    print("\n🏅 Balanced ranking (per-time only):")
    print(f"    score = {alpha:.2f}·norm(avg_perf) + {1 - alpha:.2f}·norm(trimmed_mean_perf)")
    for r in rows[:top_n]:
        print(
            "🥇 {model}: score={score:.4f}, "
            "avg_perf={avg_perf:.6f}, trimmed_mean_perf={trimmed_mean_perf:.6f}, time={time:.2f}s"
            .format(**r)
        )

    if export_dir:
        _write_csv(
            os.path.join(export_dir, "ranking_balanced_per_time.csv"),
            [(r["model"], r["score"], r["avg_perf"], r["trimmed_mean_perf"], r["time"]) for r in rows],
            ["model", "score", "avg_perf", "trimmed_mean_perf", "time_s"]
        )


def _acc_vs_delta_and_auc(db_path: str, dataset: str, theta_step: int = 15,
                          out_dir: Optional[str] = None, metric: Optional[str] = None):
    xgrid = angle_grid(theta_step)
    rows = _fetch_eval_rows_full(db_path, dataset, metric)
    by_model: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
    for m, t, a in rows:
        by_model[m]  # include models with no parseable angles in coverage
        train_name, test_name = _rotation_names_for_eval(m, t)
        d = _delta_deg(train_name, test_name)
        if d is None:
            continue
        b = _bin_delta(d, theta_step)
        by_model[m][b].append(a)

    exports = []
    coverage_rows = []
    for m, bins in by_model.items():
        ys = []
        for x in xgrid:
            bucket = bins.get(x, [])
            ys.append(mean(bucket) if bucket else None)

        observed = sum(v is not None for v in ys)
        missing_bins = [x for x, v in zip(xgrid, ys) if v is None]
        coverage_rows.append(
            (m, observed, len(xgrid), observed / len(xgrid), ";".join(map(str, missing_bins)))
        )

        # Always export the actually observed curve. Missing measurements stay
        # missing; they are never forward/back-filled into synthetic results.
        if out_dir:
            _ensure_dir(out_dir)
            _write_csv(
                os.path.join(out_dir, f"acc_vs_delta_{m}.csv"),
                [[m] + ys],
                ["model"] + [f"d{x}" for x in xgrid]
            )

        # A full-range AUC/worst/SD is comparable only when every required bin
        # was actually observed.  Incomplete curves remain exported above but
        # are deliberately excluded from the ranking.
        if missing_bins:
            print(
                f"⚠️  Skipping full-range AUCθ for {m}: "
                f"missing Δθ bins {missing_bins}"
            )
            continue

        auc_norm, acc_worst, sd_theta = curve_metrics(xgrid, ys, theta_step)
        exports.append((m, auc_norm, acc_worst, sd_theta))

    exports.sort(key=lambda r: (-r[1], -r[2], r[3]))  # AUCθ desc, worst desc, SDθ asc

    if out_dir:
        _write_csv(
            os.path.join(out_dir, "auc_theta_ranking.csv"),
            [(m, a, w, s) for (m, a, w, s) in exports],
            ["model", "auc_theta_norm", "acc_worst", "sd_theta"]
        )
        _write_csv(
            os.path.join(out_dir, "auc_theta_coverage.csv"),
            coverage_rows,
            ["model", "observed_bins", "expected_bins", "coverage", "missing_bins"]
        )

    print("\n🧭 AUCθ ranking (normalized):")
    for m, a, w, s in exports[:20]:
        print(f"⦿ {m}: AUCθ={a:.4f}, worst={w:.4f}, SDθ={s:.4f}")


def query_best_models(
        db_path: str,
        dataset: str,
        alpha: float = 0.70,
        top_n: int = 500,
        theta_step: int = 15,
        metric: Optional[str] = None,
        legacy_timing: bool = False,
        *, exports_dir: Optional[Path] = None,
) -> None:
    """
    Per-dataset report:
      - average accuracy per model
      - extended stats (quality) + CSV
      - train–test gap
      - per-time extended + time-aware + balanced per-time + CSV
      - Acc(Δθ) / AUCθ + CSV
    Exports go to: <cwd>/results/exports/<dataset>/<metric>/
    """
    angle_grid(theta_step)
    _validate_ranking(alpha, top_n)
    metric = _normalize_metric(metric)
    destination = Path(exports_dir) / dataset / metric if exports_dir is not None else Path(_export_root(dataset, metric))
    rows = _fetch_eval_rows(db_path, dataset, metric)
    if not rows:
        if destination.exists():
            raise ValueError(f"No current evaluations for {dataset}/{metric}; existing exports are stale")
        print(f"⚠️ No evaluation rows for dataset '{dataset}'.")
        return

    with _staged_export(destination) as export_root:

        # group
        acc_by_model: Dict[str, List[float]] = defaultdict(list)
        for m, a in rows:
            acc_by_model[m].append(a)

        # avg per model
        avg_list = [(m, mean(v)) for m, v in acc_by_model.items()]
        avg_list.sort(key=lambda x: -x[1])

        print("\n📊 Average accuracy per model (per-dataset):")
        for m, a in avg_list:
            print(f"🧠 {m}: {a:.4f}")
        if avg_list:
            print(f"\n🏆 Best model (by accuracy): {avg_list[0][0]} with avg accuracy: {avg_list[0][1]:.4f}")

        # quality-only extended + CSV
        _print_extended_stats(acc_by_model, export_dir=export_root)

        # train–test gap
        _print_gap_train_test(db_path, dataset, metric)

        # time-aware views
        train_times = _fetch_train_times(db_path) if legacy_timing else {}
        _print_extended_stats_per_time(acc_by_model, train_times, export_dir=export_root)
        _print_time_aware_stats(acc_by_model, train_times, alpha=alpha, top_n=top_n, export_dir=export_root)
        _print_balanced_ranking_per_time(acc_by_model, train_times, alpha=alpha, top_n=top_n, export_dir=export_root)

        # rotation stability
        delta_dir = os.path.join(export_root, "delta_curves")
        _acc_vs_delta_and_auc(db_path, dataset, theta_step=theta_step, out_dir=delta_dir, metric=metric)
        _export_gap_train_test(db_path, dataset, export_root, metric)
        Path(export_root, "MANIFEST.json").write_text(json.dumps({
            "analysis_version": "v5", "dataset": dataset, "metric": metric,
            "theta_step": theta_step, "n_pairs": len(rows), "n_models": len(acc_by_model),
            "angle_protocol": "historical midpoint scenario proxy", "imputation": False,
            "db_path": os.path.abspath(db_path),
        }, indent=2), encoding="utf-8")


def export_panel(db_path, snapshot, destination, alpha=0.7, top_n=50):
    """Export a pinned V5.2 scope. Missing checkpoint evidence excludes timing only."""
    from src.analysis.efficiency import KEY, join, digest, TOLERANCE
    _validate_ranking(alpha, top_n)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    data = read_snapshot(db_path, snapshot)
    scope = data.scope
    common = dict(zip(KEY[:4], scope))
    scores, paths = defaultdict(list), defaultdict(set)
    for model, acc, path in data.quality:
        scores[model].append(acc)
        paths[model].add(path)
    quality = [dict(common, model=m, avg=mean(v),
                    checkpoint_path=next(iter(paths[m])) if len(paths[m]) == 1 else None)
               for m, v in scores.items()]
    runs = data.runs
    sources = data.sources
    timing = [dict(common, model=m, checkpoint_path=p, time_s=t)
              for m,p,t,error in runs if t is not None and not error]
    matched, missing, extra = join(quality, timing)
    times = {r['model']: r['time_s'] for r in matched}
    evidence = {r['model']: r['checkpoint_path'] for r in quality}
    with _staged_export(destination) as folder:
        root = Path(folder)
        _print_extended_stats(scores, folder, top_n)
        _print_extended_stats_per_time(scores, times, folder, top_n)
        _print_time_aware_stats(scores, times, alpha, top_n, folder)
        _print_balanced_ranking_per_time(scores, times, alpha, top_n, folder)
        for file in root.glob('ranking*.csv'):
            with file.open(encoding='utf8', newline='') as stream:
                header, *rows = csv.reader(stream)
            _write_csv(str(file), [row + [*scope, evidence[row[0]]] for row in rows],
                       header + [*KEY[:4], 'checkpoint_path'])
        _write_csv(str(root/'sources.csv'), sources, ['kind','relative_path','sha256'])
        manifest = dict(common, version='5.4', n_pairs=sum(map(len,scores.values())),
                        n_models=len(scores), eligible=len(times), alpha=alpha, top_n_display=top_n,
                        time_s='sum of recorded epoch durations in seconds',
                        identity='unique training log and matching save/load paths for every scenario; no checkpoint byte verification',
                        tolerance=TOLERANCE, unmatched_quality=missing, unmatched_timing=extra,
                        invalid_runs={m: err for m,_,_,err in runs if err},
                        files={p.name:digest(p) for p in root.glob('*.csv')})
        (root/'MANIFEST.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    return manifest
