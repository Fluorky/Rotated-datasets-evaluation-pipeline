# V6.6 candidate audit

## Scope and baseline

Exact V6.5 source archive (159 entries), not an arbitrary later working tree. User-provided Windows log confirms wheel/sdist build, clean runtime installation, `pip check`, installed smoke test, full historical regression (156 CSV, 52 figures, 255433 rows, no differences), commits c12e996 and d667a2d and push. The pasted log starts during mutation testing; it does not contain the V6.5 Windows ordinary pytest summary or the tag. No PyPI publication or visibility change.

## Findings and remediation

| Finding | Remediation | Evidence |
|---|---|---|
| ZIP validation did not reject Windows device/ADS names, trailing aliases, conflicting implicit directory spellings or special member modes. | Portable component validation and preflight; reject case-fold and kind collisions before writing. | Regression tests for hostile member names, conflicting entries and special file modes. |
| Image root resolution could accept a redirected root; manifest scan checked symlinks but not Windows junctions. | Explicit path-component checks; junction detection. | Symlink and simulated junction tests. |
| WSL sync could write through destination links; overlapping paths or missing input were not rejected. | Preflight disjoint ordinary trees, reject redirected and conflicting entries, replace directory entries atomically per file. | Symlink and hardlink preservation, missing/overlap/conflict tests. |
| WSL dataset copying deleted the existing tree before copying. | Explicit replacement opt-in, stage copy first, rollback and preserve failed rollback backup. | Simulated publish and restore failures. |

## Local evidence (Linux Python 3.13.5)

- Ordinary offline tests: **571 passed, 5 expected legacy warnings** (49 additions vs V6.5). No test exclusions in the full coverage configuration.
- Full statement coverage: 5403/6377 = **84.73%**. Branch: 1660/2176 = **76.29%**. Combined: **82.58%**. Zero excluded lines. Opt-in third-party tests are not included in this count.
- Curated mutations: 20/20 killed, 0 infrastructure errors. This is not a full Mutmut score.
- Historical reference supplied V6.2: 230 artifacts and database snapshots verified; 80 angular + 24 timing CSV replayed, 104/104 exact records, max absolute numeric difference 0, reference SQLite unchanged. This is not an independent run from all raw historical inputs.
- Full synthetic reproduction: 2304 matrices, 96 runs; 39 CSV and 13 figures agree with installed V6.5 baseline; 7200 rows of four substantive SQLite tables match. Snapshot IDs appropriately changed.
- Production scientific numeric algorithms and bundled resources are unchanged. Version bumped to 6.6.0; release acceptance remains a candidate until remaining gates pass.

## External tool and security limitations

Attempting to install external quality tools in this environment failed at package resolution (Hypothesis unavailable). No Hypothesis, Ruff, Mypy, Radon, Bandit, pip-audit or Mutmut execution is asserted. The new external audit runner and its fail-closed verdicts have unit tests; its local trial correctly exited nonzero with unavailable tools and blocked/incomplete runtime inventory. Separate quality CI is manual and not yet executed. The authoring environment's system-site-packages runtime has ambiguous duplicate distribution metadata; the isolated runtime without dependencies fails `pip check`. Neither is represented as an audited clean environment. See V6_6_QUALITY_SECURITY.md for local commands and scope.

Known historical limitations remain: unavailable binary checkpoint identity, unknown CUDA synchronization/timing boundaries, semantic class mapping. Filesystem protections assume a cooperative local environment; no guarantee against hostile concurrent writes, archive decompression exhaustion, or malicious Kaggle downloads. Native Windows and real WSL/UNC behavior require user-side validation. No dependency vulnerability conclusion can be drawn until the external audit is actually run and findings are reviewed.
