# V5.3 historical regression

Use [AUDIT_V5_3.md](../audits/AUDIT_V5_3.md) for the dataset breakdown. The raw root was D:/MasterThesisLogsAll/MasterThesisLogsAll. All validation used isolated outputs. No Ryzen panel was implicitly added. No ambiguous quality/timing matches occurred.

| Comparison | Key or population | Result |
|---|---|---|
| V4 publication CSV | dataset, protocol and file-specific stable keys | 80/80 within absolute 1e-12 |
| Angular model records | dataset, protocol, model | 2932/2932 complete records agreed |
| V5.2 snapshot inventory | snapshot | 4 identical |
| Runs | snapshot, model | 1372 identical |
| Epochs | snapshot, model, position | 76205 identical including seconds and loss fields |
| Quality | snapshot, model, scenario | 58828 identical |
| Input provenance | snapshot, path | 119028 identical |
| Ranking and source CSV | dataset, file, model or relative path | all 24 identical including non-leaders |

timing.py compared complete SQLite rows ordered by primary key using isolated immutable inputs and compared CSV dictionaries by unique keys. timing.log contains counts. Recorded time sums to 6303740.7 seconds. The rigid parser lost 20105 observations. The raw log replay separately validated the final epoch parser. Existing V5.3 publication and timing outputs were retained for the extension, which changes per-class checks and presentation readers. The complete class pass reread every matrix. See MACRO_VALIDATION.md and NUMERIC_CHANGES.md.

The archive separates publication quality and angular results in validation/, verified rankings in results53/, corrected epochs in curves/, 32 labelled matrix and plot sets in heatmaps/, historical optimizer outputs in opt53/ and class evidence in reports/. Use Python UTF-8 mode on Windows, including when redirecting console output. A first redirected run failed under CP1250 before generating class exports. The rerun with -X utf8 completed.
