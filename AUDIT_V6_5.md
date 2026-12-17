# V6.5 local distribution audit

Baseline: V6.4.0, source archive supplied in the conversation. Candidate package
version 6.5.0. Scope: local wheel/sdist, CLI, workspace resources and verification.
No publication to PyPI, change in repository visibility, or license change.

Scientific definitions, schema 54 and historical panel contents are preserved.
The bundled frozen expected panel SHA-256 is
`5dadc73ca056260dd89c408ba05866260bbf7fc6b331e69eb8cee4bbcb914f13`.
Existing root configuration remains available; resource copies are tested.

See the accompanying validation logs, coverage, mutation and regression reports
for actual measured results. Tests of package installation are distinct from
ordinary source tests. The package uses the legacy `src` namespace; a dedicated
virtual environment is recommended. The local functional test environment
inherits existing dependencies; no claim of fresh dependency resolution or
security clearance is made. The cross-platform packaging CI workflow is provided
but its remote status is not independently confirmed. Windows runtime and full
historical reproduction from source logs remain local acceptance gates.

## Measured local evidence (Linux, Python 3.13.5)

- 522/522 tests passed, including 10 new packaging contracts; 5 expected legacy
  warnings. Full statement coverage 5298/6287 = 84.27%; branch coverage
  1614/2136 = 75.56%; combined 82.06%; zero excluded lines.
- 20/20 curated scientific mutations detected; zero infrastructure errors.
- Built sdist using setuptools 82.0.1; built wheel from extracted sdist using
  pip 25.1.1 without build isolation. Wheel inventory: 80 package files and
  6 distribution metadata files; all RECORD hashes and lengths matched.
- Isolated package-only venv: installation `--no-deps --no-index`, import and
  distribution metadata verified. Functional venv uses the existing host
  scientific libraries through a .pth path (not independent resolution).
- Installed-wheel CLI executed outside checkout: `rdep --version`, `--help`,
  `init-workspace`, module entry point, historical verification 230/230,
  synthetic reproduction and verification 59/59. Installed and checkout
  derivation fingerprints identical in the same environment.
- Full synthetic comparison against V6.4: 39/39 CSV (34 byte-identical, 5
  snapshot-ID-only), 7/7 PNG, 6/6 normalized SVG, 7200 database records
  (4704 sources, 96 runs, 96 epochs, 2304 quality) all equivalent.
- Existing environment's unrelated `moviepy`/Pillow conflict was reported by
  pip check; no claim that the shared environment is globally dependency-clean.
  Clean online runtime resolution and security auditing remain to be tested.
- The original license and CITATION.cff were not modified. No package index
  publication or external repository operation was performed.
- Editable install also verified outside the checkout. Explicit setuptools
  package-dir mapping avoids a discovered namespace-only `src` from a host
  dependency taking precedence over the editable import finder. A regular
  conflicting `src` package remains unsupported; use a dedicated environment.
