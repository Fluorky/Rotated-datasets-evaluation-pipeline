# V6.1 candidate — engineering audit

## Decision

Accept for local installation/testing. Do not mark the release final until Windows tests, raw historical reproduction, and Git checkpoints are completed. The work is based on the full RC3 source archive, not on the user's live filesystem. No training was run, no historical source file modified, and no remote Git operation performed.

## Evidence

- RC3 source ZIP: verified its derivation fingerprint against the RC3 publication manifest using the manifest's recorded environment.
- Initial extraction: 145 targeted regression tests passed.
- Final Linux CPython 3.13.5 full suite: 368 passed, 5 expected legacy-generation warnings. All original 360 tests retained without changing their assertions. Full coverage: 4195/6041 statements (69.44%); 1299/2068 branches (62.81%); combined 67.75%; zero exclusions in the full configuration.
- Existing scoped CI gate: 368 passed, 93.21% statement coverage (scope and exclusions differ from the full report). Additional warnings in this run were observed; inspect the retained log.
- `compileall` and `python main.py --help` succeeded.
- Original monolithic analyzer: 1316 lines. Compatibility facade: 113 lines. Logic was moved into nine smaller modules; total code size did not decrease, and code-wide static type checking was not performed.
- Verified all 230 archived publication artifacts and all four database snapshots using the refactored verifier.
- Recomputed 104 CSVs: 80 angular exports and 24 timing/inventory files. All fields equivalent in emitted order; all 24 timing/inventory files byte identical, angular files differed in serialization only, maximum numeric absolute difference 0. No snapshot-ID normalization required in this replay, since it used the original pinned snapshots. All 1372 models eligible for timing. The input database's SHA-256 was unchanged after replay.
- New tests check the independent ranking API, tie ordering, alpha endpoints, the facade metric hint and immutable/read-only snapshot boundary.

## Remaining limitations

The 104-CSV replay is not a new raw-to-publication run: the original 58,828 NPY matrices and 60,200 logs were not present in this environment. The remaining 52 publication CSVs were verified for archived integrity but not independently regenerated during this step. Windows validation is pending. Newly generated report fingerprints and snapshot IDs should change. No measured performance improvement is claimed. Legacy angle/per-class orchestration, summary-table APIs, several standalone reports, static typing of the complete codebase, broader property/mutation testing and benchmark baselines are deferred. Historical checkpoint-byte identity, timer boundaries and semantic class mapping remain unverified. No change to scientific protocol or schema 54 is intended.

## Installation and review

The overlay installer checks the exact RC3 source archive against both the local working tree and the committed `v5.4.0` baseline (CRLF-normalized). It refuses to modify a nonmatching baseline. It backs up touched existing files, rolls back ordinary write failures, and leaves the Git index untouched. The staging option uses the explicit overlay allowlist and verifies index blobs. The two logical commit groups are `core` (implementation and new tests) and `release` (documentation and CI). Never use `git add -A` in a working tree with generated data.
