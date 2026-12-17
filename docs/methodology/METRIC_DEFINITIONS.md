# V5.3 metric definitions

## Observations

A quality observation belongs to one dataset, panel, metric, snapshot, full model and normalized test scenario. An epoch belongs to one run and position with an explicit epoch label. Repeated tags may supply different fields. Conflicting fields or ambiguous restarts invalidate the record. A family groups configurations and cannot identify a run.

The count matrix uses true rows and predicted columns in numeric label order. For row i, support is the row sum. Per-class recall is the diagonal count divided by row support. Zero support yields NaN. Column normalization measures precision. Macro recall is the arithmetic mean across supported rows. Micro accuracy divides the diagonal sum by total support. Empty, nonsquare, negative, nonfinite and nonintegral count matrices are invalid. Scenario averages weight each observed scenario equally. Pooling counts weights by support and estimates a different quantity.

Accuracy is a fraction in [0,1]. The epoch grammar reads a bare scalar as a fraction, 1% and 1/100 as 0.01. Exact counts take precedence over a consistent rounded display within half the last printed unit. Missing loss and accuracy remain missing. Plots may display percentages. Legacy SQLite accuracy_pct and the baseline parser fields in the change report use percentages.

## Rotation

A train/test matrix has training rows and test columns. The categorical view requires complete labelled data. Missing cells invalidate that view and are never filled. Fixed-pair plots use only single orientations. Upright is zero. For angles a and b, d = abs(a-b) modulo 360 and delta = min(d,360-d). Absolute angle bins wrap around the full circle. Delta bins include 180.

The primary broad protocol uses historical interval midpoints and the original merged-scenario rules. A midpoint is a proxy. Undefined proxies contribute no angular observation. Round to the nearest grid step with ties to even. Historical and matched midpoint grids use 0 through 180 by 15 degrees. Matched is diagnostic. Fixed30 uses the seven bins from 0 through 180 by 30 degrees on the common fixed scenarios and is supplementary. Absolute per-class summaries use 0 through 345 by 15 degrees.

Within a model average available scenario ratios per bin. For class-specific means omit unsupported class entries only. Retain empty bins as missing. Require every declared delta bin exactly once in the final model curve for scalar metrics. AUC is trapezoidal area divided by 180 degrees, an angular-average accuracy. A high AUC alone does not establish rotation stability. Worst is the lowest bin mean. Angular SD uses the population denominator, the number of bins. Report arithmetic means of these model metrics over the same eligible models with n_models. The minimum of the family curve is a different statistic. Never infer mean model minima or SD from that curve.

## Efficiency and comparisons

Sum valid recorded epoch seconds for a matched run. avg_perf is scenario mean accuracy divided by those seconds, in fraction per second. It excludes unlogged costs. Require matching dataset, panel, metric, snapshot, model and checkpoint path. Cross-dataset hardware is uncontrolled. Signed transform differences are log minus linear on compatible populations. Missing operands yield no result. A paired Optuna comparison requires matching declared protocol, metric, dataset, architecture, transform, upright training and normalized tests with a pinned baseline. Undocumented family exports are descriptive only.
