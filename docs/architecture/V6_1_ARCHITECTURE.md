# V6.1 — Modular analysis architecture

## Scope and compatibility

This change is a structural refactoring of the accepted V5.4 RC3 source tree (the V5.4.0 baseline). It does not redefine the historical midpoint protocol, supplementary Fixed30 or matched panels, micro/macro accuracy, missing-class policy, timing denominator, ranking formulas or SQLite schema 54. Existing CLI options and the analyzer's function-level entry points remain available. Arbitrary monkeypatching of private module globals is not a supported API; the existing per-class exporter injection seam and `_CURRENT_METRIC` hint are retained at the compatibility facade.

## Module ownership

| Module | Responsibility |
| --- | --- |
| `matrix_analyzer.py` | Compatibility facade; no SQL, metric formulas or rendering |
| `matrix_domain.py` | Confusion-matrix arithmetic, model identity, descriptive statistics |
| `matrix_rankings.py` | Pure time-aware and balanced ranking calculation; typed result records |
| `matrix_options.py` | Metric normalization and legacy export path policy |
| `matrix_io.py` | CSV, staging, console tee and validated matrix loading |
| `matrix_repository.py` | Legacy SQLite schema, queries and transactional replacement |
| `snapshot_repository.py` | Read-only pinned snapshot retrieval, verification and immutable typed records |
| `matrix_ingestion.py` | Legacy matrix scan and orchestration of repository writes |
| `matrix_reporting.py` | Ranking and angular report orchestration and presentation |
| `matrix_class_report.py` | Per-class angular aggregation and rendering |

Dependencies flow from application/reporting to domain, repository and I/O. The domain/ranking modules do not import the facade, SQLite or Matplotlib. The publication and ingestion clients import the responsible modules directly. The legacy CLI continues to use the facade, retaining its metric-hint behavior. Legacy repository and versioned snapshot repository remain distinct; no database migration is introduced.

`read_snapshot()` opens SQLite in URI read-only mode, verifies the schema and selected snapshot inside one read transaction, and returns immutable typed scope, quality, timing and source rows. `export_panel()` consumes these records and preserves the existing join, ordering, CSV schema and provenance. The pure ranking functions return full cohorts; the display limit remains a reporting concern only.

## Acceptance and boundaries

- Full Linux regression suite and coverage; architecture contract tests cover pure ranking ties and endpoints, the legacy metric hint, dependency direction, and read-only immutable snapshot retrieval.
- Replayed 80 angular CSVs and 24 timing/inventory CSVs against RC3. No numeric changes. This replay used archived pairs and the verified RC3 database, not all original raw files.
- Windows tests and a fresh full historical raw-data reproduction must pass before tagging the V6.1 release. Code fingerprint and newly generated snapshot identifiers are expected to change; scientific data must not.
- Legacy reporting still contains angle aggregation and rendering orchestration; the older summary-table interfaces are retained for compatibility. Further extraction, static type checking, application/CLI redesign, broader property/mutation tests, remaining legacy scripts and performance benchmarks are subsequent work. There is no claim of fully typed code or a performance speedup.
