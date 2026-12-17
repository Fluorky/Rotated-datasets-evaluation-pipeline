# V6.6 — Quality & security review candidate

This is a local research framework. Nothing in this release publishes to PyPI or changes repository visibility. The release is **not a security certification**. The baseline is the verified V6.5 source snapshot; the scientific protocol, schema 54 and numeric algorithms are unchanged.

## Security changes

- GTSRB ZIP extraction preflights portable member names, case-folded aliases (including implicit parent directories), file/directory conflicts and member types before writing. Windows device names, ADS syntax, traversal and trailing-dot/space names are rejected on all platforms. Previously completed splits remain untouched; extraction is transactional per split, not across both splits.
- Image paths reject redirected roots and components, including Windows junctions. Manifest inventories reject junctions as well as symlinks.
- WSL sync preflights source and destination trees, rejects overlapping trees, links/junctions, unsupported files and incompatible destination entries. Existing files are skipped unless overwrite is requested. Replacement is via a new temporary file, so a destination hard link is not written through. This is per-file atomic replacement, not a transaction across the entire sync.
- `copy_to_wsl_ubuntu_raw(source, destination, *, overwrite=False)` now requires explicit `overwrite=True` to replace an existing tree (intentional safety-related API change). It stages before replacing the old tree and restores the old tree after a failed publish. If rollback also fails, `.wsl-copy-*/previous` is preserved for recovery; do not delete it before inspecting it.

These are cooperative local filesystem protections. They do not defend against hostile concurrent writers, provide power-loss durability or enforce archive decompression quotas. Kaggle download/extraction delegated to its client and legacy cleanup helpers remain trusted-input operations. Real WSL/UNC transfers and native Windows junction behavior require local validation. Symlink tests may skip if Windows denies link creation. Historical dataset bytes do not need regeneration solely for these changes; future image-generation manifests correctly bind changed loader code.

## External audit (separate environment)

Do not upgrade the verified research runtime to satisfy analysis tools. Build/install the V6.6 wheel locally in a separate runtime and use a separate quality environment. Example PowerShell from the repository root:

```powershell
python -m venv D:\MasterThesis\rdep66_quality
& D:\MasterThesis\rdep66_quality\Scripts\python.exe -m pip install -c requirements.txt '.[quality,test]'
& D:\MasterThesis\rdep66_quality\Scripts\python.exe tools/audit_quality.py `
    --runtime-python D:\MasterThesis\rdep66_runtime\Scripts\python.exe `
    --out D:\MasterThesis\quality-evidence-v66
```

The output directory must be new. `summary.json` records per-tool status, exact source hashes, versions, return codes and durations; raw stdout/stderr are retained. The dependency inventory comes from the explicit runtime interpreter, requires a venv, a single installed local project and a passing `pip check`. The unpublished local package is explicitly excluded from vulnerability lookups; all other installed versions are pinned for read-only `pip-audit`. Skipped, missing or incomplete audit entries are not accepted as clean. The vulnerability service receives package names/versions, not research data. The runner does not install or repair packages. A nonzero result means the audit needs review, not necessarily that a vulnerability was found.

| Check | Scope |
|---|---|
| Hypothesis | Explicit `tests/quality_hypothesis.py`: generated confusion matrices, circular geometry and trapezoid AUC with shrinking. Not part of the ordinary offline pytest count. |
| Ruff | Default lint rules across src/tests/tools/main.py, no autofix. |
| Mypy | Selected domain, rotation, configuration and path modules; checks untyped bodies, imports followed silently, missing third-party stubs ignored. Not strict whole-project typing. |
| Radon | Cyclomatic complexity inventory of src and main.py; informational, no artificial threshold. |
| Bandit | Default recursive scan of production src. Findings need review; no blanket suppressions. |
| pip-audit | Exact installed versions from the nominated runtime; external vulnerability service required. No dependency resolution or updates by the audit runner. |

A manually triggered GitHub Actions workflow runs the external audit in separate environments and retains evidence even on failure. No deployment steps are present. It is not asserted green until executed.

## Automatic mutation testing (separate, optional WSL step)

The existing 20 curated scientific mutations remain a regular independent gate. Full automatic Mutmut is separate. Mutmut 3 requires a fork-capable platform; use Linux or WSL, not native Windows. Use a disposable checkout of the verified candidate and a dedicated environment. The `tool.mutmut` configuration selects scientific contract tests; the resulting mutation population is **not** whole-project coverage. Install `.[quality,test]`, run `mutmut run`, then `mutmut results` (or `mutmut export-cicd-stats` if supported by the installed version). Preserve the version and complete results, including survivors, timeout and untested counts. Never apply mutants to the working research checkout. Configuration follows the upstream 3.10+ documentation but was not executable in the offline authoring environment.

## Release acceptance

Run ordinary pytest + full coverage, targeted mutations, package build and installed smoke test, one full historical reproduction and `compare_publications.py`. Then run the external audit. Review nonzero results before calling V6.6 final. No security findings are suppressed solely to achieve a passing badge. Existing historical limitations (checkpoint binary identities, timing boundaries, semantic class mapping) remain.
