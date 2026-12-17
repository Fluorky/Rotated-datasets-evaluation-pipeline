# V6.3 — quality engineering candidate

## Scope and compatibility

This version intentionally changes **no production Python file**. It adds seeded
mathematical and data-operation contracts, reporting regressions, a curated
mutation runner, and a read-only publication comparison tool. The V6.2
publication derivation fingerprint remains applicable in the same environment.
There is no reason to repeat training or regenerate the unchanged historical
publication solely because tests, tools and CI changed.

## Run the tests

From the repository root in an environment with the existing requirements:

```powershell
python -m pytest -q
python -m coverage run --branch --rcfile=.coveragerc.full -m pytest -q
python -m coverage report --rcfile=.coveragerc.full --include="src/*,main.py" -m
python -m coverage json --rcfile=.coveragerc.full --include="src/*,main.py" -o full-coverage.json
```

The full metric covers all production Python under `src/` and `main.py`; the
existing scoped CI gate is a distinct metric and keeps its existing exclusions.
The quality tooling is outside the production denominator and has its own tests.

## Generative contracts

The standard test suite generates deterministic input populations with seeded
NumPy and Python RNGs. Every seed is visible in the test ID. The confusion-count
oracle uses integer sums and exact rational arithmetic; angular distances use
independent wrapped representatives, and curve AUC uses explicit endpoint
weights. Test cases include missing class support, geometry symmetry and
periodicity, invalid log/epoch identities, incompatible timing joins, exact
expected panel membership, and both IDX and NPY merge round trips. Missing
observations remain missing. Report tests exercise real file output and known
legacy diagnostic behavior rather than substituting a mocked plotting result.

This is seeded generative / metamorphic testing, not Hypothesis shrinking.

## Curated mutation gate

```powershell
python tools/quality_mutations.py --out mutation-results.json --jobs 2
```

The runner first checks the unmodified property suite in an isolated temporary
copy. Each of the 20 explicit mutations is applied independently to another
copy, its anchor must occur exactly once, and its modified source must compile.
Pytest runs only the relevant property test; JUnit results distinguish actual
failed tests from import/collection errors, missing evidence, skips or timeouts.
A surviving mutant or an infrastructure error makes the command fail. The
runner never mutates the real repository and CI runs it on Linux. The score is
for this finite, intentionally chosen scientific fault catalog, not all possible
mutants or a Mutmut score. Windows execution is available for local verification.

## Read-only publication comparison

```powershell
python tools/compare_publications.py `
    --reference D:\MasterThesis\publication_v61 `
    --candidate D:\MasterThesis\publication_v62 `
    --out D:\MasterThesis\regression_v61_v62.json `
    --require-figures
```

The tool runs the existing full verifier on both directories, then compares
scope, expected-panel hash, artifact inventory, CSV fields, and all four
scientific SQLite tables in both directions. It maps only declared snapshot
IDs, preserving the dataset/panel/metric scope and all numeric field values.
PNG comparisons are exact. SVG comparison normalizes generation dates and
internal element IDs/references, not geometry or colors. Figure equality can
be required for the same rendering environment; without `--require-figures`
figure differences are reported separately and do not alone fail the numerical
regression. The tool writes a fresh JSON result outside both publications.
It does not replace independent source-file checks, a trusted signature, or
validation of historical checkpoint bytes. Keep the original result archives.

## Deferred tools and release criteria

The development environment could not resolve the Python package repository;
Hypothesis, Mutmut, Ruff, Mypy, Radon, Bandit and pip-audit could not be installed.
No external-tool results, security findings, general mutation score or static
typing certification are asserted. Those checks require an environment with
working package installation and a separately scoped configuration. No
production behavior is changed merely to satisfy a coverage metric. The
previous historical limitations (checkpoint identity, timer boundaries, semantic
class mapping) remain. See [AUDIT_V6_3.md](../audits/AUDIT_V6_3.md) for measured evidence and outstanding
local acceptance. The Linux targeted mutation gate is additional to, not a
replacement for, ordinary Windows/Linux tests.
