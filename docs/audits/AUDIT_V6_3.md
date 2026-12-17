# V6.3 quality engineering — acceptance evidence

Date: 2026-12-17. Baseline: supplied V6.2 source archive (133 files).
Candidate: test/tool/documentation/CI changes only; 72 production Python files
under src/ remain byte-identical and the entire production source set matches.
No SQLite schema, scientific formula, dependency or raw dataset is changed.

## Historical V6.2 acceptance

The supplied publication_v62 archive was extracted separately from publication_v61.
The V6.2 CLI verified 230 managed artifacts and all four database snapshots.
The derivation fingerprint reconstructed from normalized source bytes and the
recorded Windows environment equals the manifest fingerprint. The expected-panel
hash matches. The new comparison tool independently verified both publications:

- 136 CSV byte-identical, 20 equal after explicitly mapping snapshot fields, no differing fields.
- 28 PNG byte-identical; 24 SVG equal after normalization of dates and internal IDs/references.
- SQLite integrity OK and no foreign-key violations. Bidirectional comparison of
  sources (119028), runs (1372), epochs (76205) and quality (58828) gave zero differences
  after mapping snapshot identity to dataset/panel/metric. Sum of elapsed epoch seconds: 6303740.7.
- No other managed artifact differences except intentionally separate log/manifest/database metadata.

The raw input archive is not available here. This is a read-only comparison of
verified supplied publications, not independent regeneration from raw input.
The local Windows V6.2 test/commit log has not been supplied.

## V6.3 Linux evidence

Python 3.13.5; NumPy 2.3.5. Full production coverage (src/* and main.py, no excluded lines):

| Metric | Value |
|---|---:|
| Pytest | 508 passed, 5 expected legacy warnings |
| Added tests | 98 |
| Statement | 5253 / 6242 = 84.16% |
| Branch | 1604 / 2126 = 75.45% |
| Combined | 81.94% |
| Excluded lines | 0 |
| Scoped statement gate | 3102 / 3282 = 94.52% (gate 90%) |
| Curated mutations killed | 20 / 20 |
| Mutation infrastructure errors | 0 |

All 410 original tests are retained byte-for-byte. The initial mutation trial
had 19/20 killed: removing the finite-curve check alone still propagated NaN
in all three metrics for the test case. That non-discriminating mutation was
replaced by explicit zero imputation (a substantive failure); the final 20
catalog entries all fail their relevant property tests. Both evidence reports
are retained. The final mutation gate first passes the unmodified property suite.
This is not a general mutation engine or a Mutmut-derived score.

The comparative tool was executed against the full V6.1 and V6.2 archives,
with exact figures required. Its unit tests also exercise altered CSV values,
wrong snapshot metadata, altered SVG geometry/colors, SQLite scope/value
changes, and mutation-runner classification of failing/collection/skipped tests.

## Outstanding work

- Local Windows test and mutation runs, and Git candidate verification.
- Scoped coverage >=95% remains a separate engineering target; measured 94.52%, above the CI gate of 90%.
- Package repository DNS unavailable in this sandbox. Hypothesis, Mutmut, Ruff,
  Mypy, Radon, Bandit and pip-audit could not be installed. No claim of external
  static analysis, typing, vulnerability auditing, automatic mutation coverage,
  or Hypothesis shrinking is made. Seeded generative contracts and the curated
  runner are tested alternatives for this candidate, not equivalent tools.
- Known historical limits remain: checkpoint bytes and timer boundaries not
  independently verified; semantic class mapping unavailable.
- Legacy presentation and forensic scripts still have limited guarantees. Tests
  preserve known diagnostic semantics, not certify every legacy presentation path.
- No new performance or packaging claim. V6.4 and external quality checks remain.
