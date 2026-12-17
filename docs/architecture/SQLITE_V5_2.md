# V5.2 SQLite schema and migration

## Clean rebuild

Use a new database path with an existing parent directory. Leave the old database and reports intact. The V5.2 CLI reads a declared panel directly. Do not copy the V5 training_runs, training_logs or analysis_training_runs tables into this database. Basenames and old totals cannot recover run provenance. Rebuild from source and compare quality before releasing timing. The legacy matrix-analyzer command uses a separate quality database. Never point it at the panel database.

The schema is created inside BEGIN IMMEDIATE with foreign keys enabled and PRAGMA user_version=52. A nonempty unversioned database or another schema version is refused. Use a single writer and a static source tree for each import. A failed initial creation may leave an empty SQLite file. No partially populated snapshot is committed.

| Table | Identity and contents |
|---|---|
| snapshots | Snapshot digest as primary key. Unique scope (dataset, panel, metric). |
| sources | Snapshot and relative POSIX path. Kind and SHA-256 of exact input bytes. Includes all discovered training copies, matrices and the corresponding test logs when present. |
| runs | Snapshot and full model configuration name. One accepted training artifact per configuration, source digest, parsed configuration, hardware lines, nullable recorded IDs and checkpoint path, validated seconds or failure reason. |
| epochs | Snapshot, model and sequence position. Original epoch, duration, losses and printed validation accuracy in percent. Position preserves evidence of repeated epoch numbers. |
| quality | Snapshot, model and scenario. Matrix-derived accuracy as fraction and test checkpoint path where supported by the test log. |

The snapshot digest covers version, scope and sorted (kind, relative path, SHA-256) triples. Reordering discovery leaves it unchanged. The log digest identifies content. It cannot certify checkpoint bytes. Identical training copies within scope share a run while retaining each source path. Different bytes for the same model abort validation even with replacement. Distinct runs must be curated into separate input sets. This release intentionally refuses to select among competing runs.

The publication panel selects exactly json_MNIST, json_LEGO, json_GTSRB or json_GTSRB_RGB for the requested dataset. The ryzen panel is limited to the two GTSRB variants with the _ryzen suffix. Do not combine source trees manually. Within the selected tree, training files use train/**/*_train.txt, matrices use confusion_matrices/model/case/confusion_matrix.npy and evidence uses test/model/model_test_on_scenario.txt.

The importer validates and hashes inputs before opening SQLite. Identical snapshots are no-ops. Changes, additions and removals require --replace. Replacement deletes only the selected snapshot and its children via cascading foreign keys, then inserts the new snapshot and children in the same transaction. An empty matrix inventory is refused. Removing a training file can legitimately leave quality with unavailable timing. Recheck the intended panel inventory before authorizing a smaller replacement. Derived rankings read one pinned transaction without a mutable timing cache. Retired IDs cannot be exported from the refreshed database.

## Release check

1. Run ingest separately for each dataset and requested metric, specifying the panel. Record the returned snapshot digest.
2. Run efficiency with that digest and a fresh output directory. Review unmatched_quality, unmatched_timing and invalid_runs in MANIFEST.json. Verify sources.csv with the original archive. Keep manifests with their CSVs.
3. Check PRAGMA integrity_check and PRAGMA foreign_key_check. Compare the source inventory, quality keys, rank denominators and eligible model counts. Publish a new immutable results directory. A database commit and report publication are separate operations.
4. For rollback, retain the previous database and report directories. Rebuild a retired scope from the original verified source inventory if required.
