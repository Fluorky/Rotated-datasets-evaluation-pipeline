"""Pure ranking computations: no database, console or filesystem access."""
from __future__ import annotations

import math
from statistics import mean, median, stdev
from typing import Dict, List, NamedTuple, TypedDict
from .matrix_domain import _norm_minmax_dict, _trimmed_mean, _validate_ranking


class PerTimeStats(TypedDict):
    model: str
    avg_perf: float
    median_perf: float
    min_perf: float
    max_perf: float
    std_perf: float
    time: float


class AveragePerformance(NamedTuple):
    model: str
    seconds: float
    avg_perf: float
    min_scenario_perf: float


class BalancedQuality(NamedTuple):
    model: str
    score: float
    avg: float
    avg_perf: float
    seconds: float


class EfficiencyBase(TypedDict):
    model: str
    avg_perf: float
    trimmed_mean_perf: float
    time: float


class BalancedEfficiency(EfficiencyBase):
    norm_avg_perf: float
    norm_trimmed_mean_perf: float
    score: float


def extended_stats_per_time(acc_by_model: Dict[str, List[float]],
                            train_times: Dict[str, float]) -> List[PerTimeStats]:
    rows: List[PerTimeStats] = []
    for model, accs in acc_by_model.items():
        t = train_times.get(model)
        if not t or not math.isfinite(t) or t <= 0:
            continue
        perfs = [a / t for a in accs if a is not None]
        if not perfs:
            continue
        rows.append({
            "model": model,
            "avg_perf": mean(accs) / t,
            "median_perf": median(perfs),
            "min_perf": min(perfs),
            "max_perf": max(perfs),
            "std_perf": stdev(perfs) if len(perfs) > 1 else 0.0,
            "time": t,
        })

    rows.sort(key=lambda s: (-s["avg_perf"], -s["min_perf"], -s["median_perf"], -s["max_perf"], s["std_perf"], s["model"]))

    return rows


def time_aware_rankings(acc_by_model: Dict[str, List[float]], train_times: Dict[str, float],
                        alpha: float = 0.70) -> tuple[list[AveragePerformance], list[BalancedQuality]]:
    _validate_ranking(alpha, None)
    eligible = {m: v for m, v in acc_by_model.items()
                if v and m in train_times and train_times[m] is not None
                and math.isfinite(train_times[m]) and train_times[m] > 0}
    avg_map = {m: mean(v) for m, v in eligible.items()}
    avg_perf = {m: a / train_times[m] for m, a in avg_map.items()}
    min_scenario_perf = {m: min(v) / train_times[m] for m, v in eligible.items()}

    norm_avg = _norm_minmax_dict(avg_map)
    norm_avg_perf = _norm_minmax_dict(avg_perf) if avg_perf else {}
    score: Dict[str, float] = {}
    for model in avg_map.keys():
        s1 = norm_avg[model]
        s2 = norm_avg_perf[model]
        score[model] = alpha * s1 + (1.0 - alpha) * s2

    def _sort_key_avgperf(m):
        return (-avg_perf.get(m, -math.inf), -min_scenario_perf.get(m, -math.inf), m)

    def _sort_key_score(m):
        return (-score.get(m, -math.inf), -avg_map.get(m, -math.inf), m)

    models = list(avg_map.keys())

    avg_rows = [AveragePerformance(m, train_times[m], avg_perf[m], min_scenario_perf[m])
                for m in sorted(models, key=_sort_key_avgperf)]
    balanced_rows = [BalancedQuality(m, score[m], avg_map[m], avg_perf[m], train_times[m])
                     for m in sorted(models, key=_sort_key_score)]
    return avg_rows, balanced_rows


def balanced_efficiency(acc_by_model: Dict[str, List[float]], train_times: Dict[str, float],
                        alpha: float = 0.70) -> List[BalancedEfficiency]:
    _validate_ranking(alpha, None)
    rows: List[EfficiencyBase] = []
    for model, accs in acc_by_model.items():
        t = train_times.get(model)
        if not t or not math.isfinite(t) or t <= 0:
            continue
        perfs = [a / t for a in accs if a is not None]
        if not perfs:
            continue
        avgp = mean(accs) / t
        robp = _trimmed_mean(accs, trim=0.10) / t
        rows.append({"model": model, "avg_perf": avgp, "trimmed_mean_perf": robp, "time": t})

    if not rows:
        return []

    min_avg = min(r["avg_perf"] for r in rows)
    max_avg = max(r["avg_perf"] for r in rows)
    min_rob = min(r["trimmed_mean_perf"] for r in rows)
    max_rob = max(r["trimmed_mean_perf"] for r in rows)
    span_avg = max(max_avg - min_avg, 1e-12)
    span_rob = max(max_rob - min_rob, 1e-12)

    results: List[BalancedEfficiency] = []
    for r in rows:
        norm_avg = (r["avg_perf"] - min_avg) / span_avg
        norm_rob = (r["trimmed_mean_perf"] - min_rob) / span_rob
        results.append(BalancedEfficiency(**r, norm_avg_perf=norm_avg,
                                          norm_trimmed_mean_perf=norm_rob,
                                          score=alpha * norm_avg + (1.0 - alpha) * norm_rob))

    results.sort(key=lambda x: (-x["score"], -x["avg_perf"], -x["trimmed_mean_perf"], x["model"]))

    return results
