# V7.0 release candidate — local research framework

> Historical candidate record. See [V7_RELEASE.md](V7_RELEASE.md) for subsequent acceptance evidence and stable release instructions. The current driver follows the checkout version.

V6.7 and V6.8 are combined into one candidate (`7.0.0rc1` in Python metadata). The
baseline is the two V6.6 remediation commits ending at `512da3f`. No training,
public upload, license change, schema migration or change to the historical
scientific protocol is intended. Keep the existing research environments and
raw archives unchanged.

## What changed

- Split angular CSV validation, epoch-field/timing parsing and publication
  verification into smaller helpers; retain public interfaces and validation order.
- Apply selected exact-source Ruff recommendations from the V6.6 Windows audit;
  retain compatibility re-exports and pytest fixtures. Fix eager loop closure
  bindings and the stdout file context manager. No blanket unsafe lint fixes.
- Correct dependency candidates using the supplied audit: Pillow 13.0.0,
  fonttools 4.60.2, and pip 26.3.1 in the newly created environments. The old
  requirements file is retained as `requirements-historical.txt` for documenting
  historical environments; it is NOT recommended for new installations. These
  constraints are not a complete hash-locked, multi-platform dependency solution.
- Include Pillow and fonttools in new publication derivation fingerprints;
  pre-existing manifests can still be verified. Dataset generation already binds
  Pillow, OpenCV, NumPy and generation code to its provenance.
- Fix Bandit quiet JSON collection. Reviewed `nosec` comments are specific to
  deterministic augmentation (B311) and known internal SQL identifiers or quoted
  identifiers (B608); no global security-rule exclusions. New findings require review.
- Explicit reproducible lint scope: correctness rules E9/E711/E712/E713/E714/E721/E722/F63/F7/F82/F811/
  F402/B023/S110 are required. The former E4/E7 prefixes incorrectly included
  style-only rules; those findings remain in the extended report. The extended Ruff report is preserved as an advisory
  report; remaining style debt is not claimed to be zero. Radon remains informative.
  Mypy is scoped to the four declared files, not a whole-project typing certificate.
- Keep the 20 curated scientific mutations as a required gate. Full Mutmut is
  optional and not measured by this release driver. This is not a security certification.

## One local validation round

Run from the checkout using Python 3.12 or 3.13 (PowerShell example):

```powershell
python tools/validate_release.py `
    --root "D:\MasterThesisLogsAll\MasterThesisLogsAll" `
    --reference "D:\MasterThesis\publication_v66" `
    --out "D:\MasterThesis\v7_rc1_validation" `
    --jobs 4
```

This creates two new virtual environments (runtime and quality), builds the
sdist and wheel, installs both environments from the local wheel using the new
constraints, checks dependencies, runs the test and curated mutation suites,
measures complete coverage, validates the installed package with a synthetic
panel, audits the actual runtime dependency inventory and reproduces the complete
historical publication outside the checkout. Reports are written to the new
output directory. No PyPI publication, no existing environment upgrades, no Git
changes, and no existing output replacement. A failed independent check does not
prevent collecting later evidence. Setup failures stop dependent checks.

`release-summary.json` is the overall gate; `audit/summary.json`, audit stdout
and stderr, `regression.json`, `coverage.json`, `mutations.json`, `packaging.json`
and `logs/` contain evidence. All required steps must pass. Coverage thresholds
are 80% statements and 75% branches, with the full denominator. The regression
is strict: CSV content, DB records, other artifacts and normalized figures must
agree. PNG byte equality remains the default comparison policy. The release driver
explicitly permits compression-only differences if every decoded 8-bit RGB/RGBA
pixel and every non-IDAT PNG chunk match exactly. Both strict and lossless outcomes
are recorded; differing pixels, dimensions, metadata or SVGs still fail. Never
rewrite old results to force agreement. Missing tools, inventory omissions,
new vulnerabilities or an invalid audit report are not successes.

This candidate is not the final tag. It has not yet been validated using the
updated Windows dependency profile. Re-run any required failed gate with its
logged command and a fresh output destination; save the evidence, do not bypass
it. A local stable `7.0.0` version and tag can be prepared after acceptance.

Historical scope and limitations are unchanged: 58,828 matrix evaluations, 1,372
models and 76,205 recorded epochs in the archived panel. Checkpoint identities
remain legacy path-based evidence, elapsed times are recorded epoch sums rather
than wall-clock training time, and semantic class names are not independently
verified. The supplementary fixed-angle panel is not the primary historical protocol.
