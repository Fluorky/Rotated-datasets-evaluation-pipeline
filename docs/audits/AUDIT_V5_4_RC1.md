# V5.4-rc1 — external integrity and reproduction implementation

## Scope and decision

This is a release candidate based on the exact uploaded V5.3 working tree, not an assertion that the whole V5.4 roadmap is complete. All 75 files in the archived V5.3 source manifest matched SHA-256 before editing. The original source ZIP and historical result archives were not modified. No access to the user's live Git working tree or full raw historical archive was available; no user commits, pushes, training, or production database operations were performed.

## External findings

| Finding | Status in the tested scope | Evidence |
|---|---|---|
| E1 conflicting dataset identity | FIXED | Exact dataset prefix and agreement of tokens, declared configuration and scenario; explicit historical `*-custom` aliases. |
| E2 one-sided explicit identity | FIXED | Run ID, checkpoint ID and checkpoint SHA-256 must agree when supplied; preserve quality and exclude timing when evidence disagrees. Legacy path evidence still does not verify checkpoint bytes. |
| E3 modified derived snapshot | FIXED | Schema 54 binds a digest of stored source, run, epoch, quality and scope rows; verify on reuse, report and pinned comparison. Snapshot identity also binds actual code, environment and optional expected panel. No security signature is claimed. |
| E4 ambiguous metric role | FIXED | Unqualified accuracy outside a declared record role raises, rather than fabricating training accuracy. |
| E5 incorrect/duplicate validation identity | FIXED for reproduced cases | Current epoch mismatch and duplicate validation records rejected. Timing ingestion and full learning parser still differ in supported syntax; general unification is deferred. |
| E6 model-level statistics from family labels | FIXED | Explicit `aggregation=model` and model identity required. Unknown single curve permits descriptive AUC only; model minimum, SD and eligible count unavailable. |
| E7 cross-run heatmap projection | FIXED for reproduced cases | Each group/scenario row must correspond to one full model identity. |

All eight original external regression cases failed on baseline and pass after fixes. Existing tests retained, except two fixture/API adjustments: schema version assertion updated to 54; synthetic angular rows now declare aggregation and full model names, preserving numerical assertions. No historical angle metric definition changed.

## Additional V5.4 work

- Exact versioned historical panel derived from the supplied V5.3 observed inventory, including the 42/43 RGB exception; expected pairs and class dimensions validated before writes. This is a frozen observed reference, not proof of the originally intended experiment design. The generic ingestion path accepts an explicit `expected_panel`; unscoped legacy diagnostics are not certified complete.
- New `reproduce_publication` command stages a fresh schema-54 database, replays hash-bound confusion matrices, exports per-pair micro/macro/counts, indexed per-class angular data (including missing bins), learning curve CSVs, heatmap tables, historical/matched/Fixed30 results, timing rankings and the verified quality-versus-cost figure. Source archive must be quiescent. Artifacts are published to a new directory only. This is not a distributed transaction over source files and filesystem.
- Portable root manifest records derivation, environment, scope, snapshot IDs, expected-panel digest and hashes of the complete managed artifact set. Reject missing/extra/changed files, symlinks, duplicate manifest keys, scope and schema mismatch. Standalone hashes detect accidental inconsistency, not malicious tampering.
- NPY range generation consumes RNG draws even on skipped ranges, records input/output hashes, seed, ordered ranges and derivation in sidecars; refuses partial files, unverifiable mixed legacy resumes, changed seed or corrupted verified outputs. Complete legacy outputs are preserved without certification. General IDX/fixed/merge generator manifests are deferred.
- Negative supplied efficiency ratios rejected and ratio recomputed. Completion marker scanner fails on empty/unreadable/missing-marker logs; it does not certify training completeness.

## Execution evidence

Linux CPython 3.13.5 using installed packages (not a fresh locked dependency environment). 269 tests passed twice under full statement and branch coverage instrumentation. Full scope `src/*,main.py`, no exclusions: 3173/5471 statements = 57.9967%; 993/1828 branches = 54.3217%. Combined coverage is 57.0763%. Baseline V5.3 statement 58.23%, branch 54.20%; added code increases denominator. Windows execution is pending.

- Archived historical pair CSV replay: 58,828 pairs / 1,372 models; all 80 regenerated CSVs match both V4 and V5.3 at absolute tolerance 1e-12, maximum difference 4.440892098500626e-16; 2,932 angular metric records. Inputs were archived numeric pair exports, not original NPYs.
- Historical timing evidence replay: 1,372 models, 76,205 epoch headers/durations, 6,303,740.7 recorded seconds. Recomputed 20 ranking CSVs and copied the previously declared four source inventories into an isolated synthetic replay DB; 24 CSVs match V5.3 by stable keys excluding new snapshot IDs, maximum numeric difference 0. No claim that this re-verifies raw checkpoints, original logs or source hashes. The timing extraction lacks all original validation lines.
- End-to-end synthetic integration: 4,608 generated NPYs, 192 training runs with full 15-degree panel, fresh database, all 59 managed artifacts verified. Second run produced identical CSVs. Removing an expected matrix prevented publication. A deliberately smaller smoke fixture exposed a historical dataset alias mismatch; fixed and regression-tested. See evidence scripts/logs in delivery bundle.

## Remaining acceptance items

PARTIAL: full V5.4 P2 scope across all historical standalone/legacy presentation entry points, global inventory routing, complete generator provenance for IDX/fixed/merge, historical raw full reproduction, independently run Windows tests and full validation of all optional plots. The new primary reproduction command writes the main numerical reports and plots; no claim of reproducing all 32 legacy heatmap images or all per-run learning curve images. No verified historical Optuna paired comparison or semantic class name mapping. The archived full raw NPY/log panel is available only on the user's machine. Snapshot schema 52 is intentionally not migrated in place: use a new database. Do not start V6 until local acceptance and remaining P2 tasks are reviewed.
