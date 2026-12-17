# Test layout

Tests use descriptive names. Historical audit documents retain the original paths at the referenced versions. The following table maps them to the new names. Ordinary pytest discovery is unchanged; `quality_hypothesis.py` remains an explicit opt-in suite because Hypothesis is optional.

| Previous name | New name |
|---|---|
| `test_v5_integrity.py` | `test_scientific_integrity.py` |
| `test_v52.py` | `test_snapshot_ingestion_and_efficiency.py` |
| `test_v53.py` | `test_analysis_and_reporting_regressions.py` |
| `test_v53_validation.py` | `test_class_recall_and_cohort_validation.py` |
| `test_external_v53_review.py` | `test_experiment_identity_regressions.py` |
| `test_v54_integrity.py` | `test_publication_integrity.py` |
| `test_v54_rc2_engineering.py` | `test_epoch_parser_and_dataset_artifacts.py` |
| `test_rc3_dataset_loaders.py` | `test_dataset_loader_contracts.py` |
| `test_rc3_reporting.py` | `test_legacy_reporting_contracts.py` |
| `test_v61_architecture.py` | `test_analysis_architecture.py` |
| `test_v62_application.py` | `test_application_services_and_cli.py` |
| `test_v63_properties.py` | `test_scientific_properties.py` |
| `test_v63_quality_tools.py` | `test_regression_and_mutation_tools.py` |
| `test_v63_reporting_contracts.py` | `test_reporting_contracts.py` |
| `test_v64_performance.py` | `test_performance_contracts.py` |
| `test_v65_packaging.py` | `test_package_distribution.py` |
| `test_v66_quality_audit.py` | `test_external_quality_audit.py` |
| `test_v66_security.py` | `test_filesystem_security.py` |
