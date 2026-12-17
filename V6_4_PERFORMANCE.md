# V6.4 — performance engineering

V6.4 uses the verified V6.3.0-rc1 source baseline. It optimizes repeated pure
parsing and snapshot serialization, without changing metrics, source checks,
SQLite schema 54, artifact layouts or CLI compatibility.

## Implementation

- `rotation_metrics.py`: bounded LRU caches (4096 entries each) for successful
  immutable scenario validation and angle token parsing. Public input validation
  and exceptions are preserved; non-plain-string objects bypass the cache.
- `comparisons.py`: bounded cache (8192 entries) of immutable per-label tokens.
  Every combination of labels is still checked for conflicting identities.
- `db_handler.py`: reuse one JSONEncoder per snapshot digest, preserving every
  serialized row, ordering, separator and UTF-8 byte in the original algorithm.
  Database reads and integrity checks are never cached.
- No multiprocessing of scientific computation, no skipped validation, no
  schema migration, no approximate arithmetic, and no new dependency.

Cache bounds are entry counts, not guaranteed byte limits. The benchmark shows
an approximately 1.25 MiB increase in peak memory for verification in this
Linux environment. The caches do not retain matrices, mutable arrays, files,
SQLite connections or computed scientific outcomes.

## Measure before optimizing further

`tools/benchmark_publication.py` works from the source checkout. It runs each
trial in a fresh interpreter, with the Agg renderer, and reports wall and CPU
time, process peak RSS and platform-specific I/O counters. It retains all trials
and their min/median/max. Wall and CPU time exclude imports; peak RSS includes
imports. Process wall time is recorded separately. It does not flush the OS
filesystem cache, control thermal conditions or promise physical disk throughput.
Linux `/proc/self/io` character counters include buffered reads; `read_bytes`
can be zero on a warm cache. Windows counters use the process transfer count
and peak working set. Cross-platform I/O/RSS figures are not directly comparable.
The Windows resource branch is pending local validation.

The `--repo` option selects the source implementation to import; it is not an
installer or verifier of the selected checkout. Use the same interpreter,
dependencies, physical machine, unchanged input, filesystem/cache policy and
parameters for both implementations. Keep benchmark results outside inputs.
`--out` must be a new path. Reproduction runs create fresh output directories
in a temporary directory, removed after each run; choose `--scratch` on the
same drive you intend to benchmark, with sufficient free disk space.
The raw source archive must be quiescent; the benchmark does not lock or take
an atomic copy of it. It checks each run through the selected implementation,
not an independent raw-input auditor. Verify numerical equivalence separately
with `tools/compare_publications.py`.

### Historical verification

Extract the verified V6.3 source ZIP into a separate directory or use a clean
worktree at `v6.3.0-rc1`. The tool is invoked from V6.4 for both versions:

```powershell
python tools/benchmark_publication.py `
    --repo "D:\MasterThesis\v63_benchmark_source" `
    --mode verify --publication "D:\MasterThesis\publication_v62" `
    --repeats 3 --out "D:\MasterThesis\benchmark_v63_verify.json"
python tools/benchmark_publication.py `
    --mode verify --publication "D:\MasterThesis\publication_v62" `
    --repeats 3 --out "D:\MasterThesis\benchmark_v64_verify.json"
```

### Full historical reproduction (optional timed repeats)

```powershell
python tools/benchmark_publication.py `
    --repo "D:\MasterThesis\v63_benchmark_source" `
    --mode reproduce --root "D:\MasterThesisLogsAll\MasterThesisLogsAll" `
    --expected-panel "configs/historical_panel_v53.json" `
    --scratch "D:\MasterThesis" --repeats 3 `
    --out "D:\MasterThesis\benchmark_v63_reproduce.json"
python tools/benchmark_publication.py `
    --mode reproduce --root "D:\MasterThesisLogsAll\MasterThesisLogsAll" `
    --expected-panel "configs/historical_panel_v53.json" `
    --scratch "D:\MasterThesis" --repeats 3 `
    --out "D:\MasterThesis\benchmark_v64_reproduce.json"
```

These six full runs are optional and can be expensive. They are distinct from
acceptance, which requires one full V6.4 reproduction and exact regression
against the frozen V6.2 publication (V6.3 production code was unchanged).

## Interpretation

The supplied historical publication was verified with three fresh processes
per implementation. A deterministic synthetic panel used 2304 matrices,
96 runs, 10 classes, NumPy seed 640, and positive integer diagonal-dominant
counts. Both implementations used the same generated input. Synthetic
reproduction includes rendering plots and all validations. See the audit and
raw JSON reports for results and trial variability. A speedup for historical
verification is not evidence of the same speedup for full raw reproduction.
Further performance work should be justified by local raw-archive profiles,
not by weakening scientific integrity.

The bundle includes `evidence/make_synthetic_panel.py`, which recreates the
benchmark workload in a new directory using the existing integration fixture.
The synthetic checkpoint logs contain fixture placeholder ratios, not computed
accuracy for the random matrices; this is a performance workload only.
