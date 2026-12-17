# V7.0.0 — stable local research framework

## Acceptance basis (17 December 2026)

The local Windows RC1 validation was performed on the 173-file candidate
(commit `1ed1707`), followed by audit and lossless-figure gate corrections
(commit `17030bb`). The reported 75 production Python source SHA-256 values
match the exact archived candidate, normalized for CRLF. This release promotes
that accepted code, changing only `src/__init__.py` among production modules
(version metadata). No metrics, historical panel, dependencies or schema change.
The release driver also explicitly requires the build-frontend step.

Evidence from the user's Windows RC1 run: 582 passed, four skipped because of
symlink permissions; 84.7785% statement and 76.2145% branch coverage; 20/20
curated mutations detected. The preceding Linux candidate had 586 passed.
All five required external tool checks passed in the follow-up: Hypothesis,
Ruff correctness rules, scoped Mypy, Bandit and pip-audit (27 external installed
distributions, zero reported vulnerabilities). The extended Ruff report has
findings; Radon is informational. Full Mutmut was not run. These are scoped
checks, not a guarantee of security or exhaustive correctness.

Historical V6.6 versus V7 RC1 regression: 230 verified artifacts in each;
136 identical CSVs, 20 differing only in declared snapshot identifiers;
24 normalized SVGs equal; 28 PNGs have exact decoded pixels, dimensions,
mode and non-IDAT chunks, with different compressed encoding only. All
119028 source records, 1372 run records, 76205 epoch records and 58828 quality
records agree after snapshot scope mapping. No other stable artifact differences.
Historical archive reproduction on Windows took 253 seconds in this run.

## Local installation and release validation

Use Python 3.12 or 3.13 and a separate environment. Build locally with
`python -m build --outdir <new-dist-directory>` and install the generated
`rotated_datasets_evaluation_pipeline-7.0.0-py3-none-any.whl` using
`python -m pip install -c requirements.txt <wheel-path>`. Run `pip check`,
`rdep --version` and `rdep publication-verify --out <publication>`.
No upload to PyPI or modification of repository visibility is intended.
The complete validation driver remains `tools/validate_release.py` (new output
root required). Keep the original RC1 reports, follow-up reports and historical
publications intact. The stable version metadata changes the derivation hash;
new stable reproductions have new snapshot identifiers. Do not relabel or
modify the accepted RC1 publication to pretend it was produced by 7.0.0.

The final Windows wheel build, installed-runtime check and stable version
regression are to be run locally before the stable tag. Existing scientific
limitations remain: legacy checkpoint identities are path-based; epoch time
sums are not wall-clock training time; semantic class names have not been
independently verified; the frozen observed panel is not proof of intended
experimental design. The dependency constraints are not a complete hash-locked
cross-platform environment. Historical pins are retained for documentation,
not security recommendations. New image generation with updated dependencies
is not established to be byte-identical to historical training datasets.


## Standalone repository migration

The original V7 acceptance record above is preserved as historical evidence.
The final Windows stable validation subsequently reported a clean local wheel
installation and historical regression against RC1: 230 managed artifacts in
each publication, 136 byte-identical CSVs, 20 CSVs differing only in declared
snapshot identifiers, 24 normalized SVGs equal, and 28 byte-identical PNGs.
The 255,433 substantive database rows agreed after snapshot scope mapping.
No additional training was performed.

The standalone framework history was filtered to retain selected code,
configuration, tests and technical documentation paths, excluding the thesis,
raw datasets, databases and the tracked `.env`. Original research repository
commit IDs are not rewritten in the historical evidence above. The corresponding
original and sanitized commit IDs (abbreviated) are:

| Record | Original | Sanitized |
|---|---|---|
| V1 release | `f1f10a8` | `b64341d` |
| V7 release (`v7.0.0`) | `d789db3` | `722980b` |
| V7 documentation housekeeping | `b036aca` | `c03e506` |

The history integration commit `08c56c2` retains both development lines.
Before this documentation update, the 177 retained V7 files matched the
original housekeeping tree by Git mode, path and blob ID. The Windows
migration checkout passed 597 tests (four skipped), `pip check`, and CLI
version verification. Its locally built wheel and sdist passed the distribution
inventory checker. These migration checks did not rerun the full raw-archive
scientific reproduction.

The intended branch layout is `master` for the sanitized V1 release and
`develop` for V7. The documentation and package/tool metadata follow-up
does not change the scientific implementation, schema, runtime dependencies
or package version. The V7 tag refers to the sanitized original release,
not the later housekeeping, integration or documentation commits.

The original repository and offline backups retain the original commit IDs.
Filtering the reachable history is not proof of removal from remote caches,
pull request references, forks or historical Git LFS storage.
