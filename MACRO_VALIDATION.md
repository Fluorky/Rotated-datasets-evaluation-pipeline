# Historical macro and per-class validation

**FIXED for numeric class indices. BLOCKED for unverified human-readable class names.**

Read-only producer inspection at CyCNN-Enhanced revision 1d6d565cd8c70c140dffd6f36146f30819e5e79b, cycnn/main.py lines 292–311, SHA256 8fc0ae184cee635f30070100247f7fcce34e1e16f8c511177ecf86423dc9785e. The producer appends labels and argmax predictions separately, calls confusion_matrix(all_labels, all_preds, labels=list(range(num_classes))) and saves that array. The class count uses union cardinality, which would be unsafe for sparse non-contiguous IDs. No row was unsupported in these files. The available source cannot authenticate the exact historical executable or bind each numeric ID to a semantic class name.

| Dataset | Models | Unique pairs | Rows | Unsupported class observations |
|---|---:|---:|---:|---:|
| MNIST |344|14792|10|0|
| LEGO |344|14792|50|0|
| GTSRB |344|14792|43|0|
| GTSRB_RGB |340|14452|43|0|

validate_classes.py rehashed each NPY against the raw inventory and checked dimensions and normalized pair uniqueness. Independent Python row sums, diagonal ratios and math.fsum agreed with the production vector and macro to absolute 1e-12. Transposition changed macro beyond 1e-12 in all 58828 cases while preserving trace and total. This sensitivity check alone cannot determine orientation. Each dataset had nine distinct row-support vectors. The most frequent MNIST vector starts 980, 1135, 1032 and LEGO has 32 observations per class in its most frequent vector.

reports/*_macro.csv contains row macro and the transposed diagnostic. *_per_class.csv preserves diagonal counts, supports and recalls by numeric index. *_angles.csv includes 24 absolute and 13 delta bins per model with scenario counts, using scenario means. check.py independently intercepted production matrices before rendering and checked every populated export against the regenerated tables including NaNs. Each dataset has 24 models with no defined training midpoint. Their delta rows remain missing in the audit tables and production skips those empty plots. Both paths use the shared historical midpoint convention. The reference distance uses a separate signed modular expression.

The standalone production exporter now rejects duplicate normalized tests and inconsistent class counts across models before publishing staged output. The asymmetric test distinguishes macro 0.575 from transposed 0.625 and excludes a third unsupported row. Historical data contained neither structural error.
