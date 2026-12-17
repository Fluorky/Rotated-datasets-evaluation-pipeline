# V5.2 to V5.3 numerical changes

The four reports/*_old_new.csv tables join 76205 archived training epoch records by dataset, source and epoch. Unprefixed fields use corrected fractions. learning_ and optuna_ are percentages returned by the two frozen baseline parsers applied to the same training logs, including when a parser would not display that column. These are not 76205 Optuna trials.

| Dataset | Epochs | Spurious training accuracies per parser | Lost training losses in learning_curves |
|---|---:|---:|---:|
| MNIST |19615|19520|19520|
| LEGO |23239|23239|23239|
| GTSRB |17336|17336|17336|
| GTSRB_RGB |16015|16015|16015|

Each old parser emitted 76110 unsupported training accuracies. The corrected parser reports none and recovers all 76205 training losses. Each baseline parser lacked 95 validation accuracies on MNIST. All other validation accuracies agreed after conversion within absolute 1e-12. For MNIST upright CyResNet56 linear epoch zero, learning_curves emitted 9.266667% and optuna_analyzer emitted 83.4% for training. Both fields are now missing. Validation remains 5004/6000. Historical claims based on training accuracy or the generalization gap cannot be supported by these logs.

The MNIST micro family_summary loader replay gave eight quick mappings versus zero table mappings on the saved baseline, then eight each. This recovers descriptive identities only. The 40 archived optimization runs have no verified paired effect. See opt53/panel_check.csv.

No publication CSV, eligible angular metric or verified timing value changed in the tested regression. Replacing positional heatmap geometry changes the estimand. There is no one-to-one mapping from fabricated angle indices to labelled fixed pairs. Macro and per-class tables are new validation outputs. The transposed macro column is a sensitivity diagnostic, never a historical baseline.
