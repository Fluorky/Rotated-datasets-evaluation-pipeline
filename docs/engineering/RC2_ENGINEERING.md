# Installing and validating the RC2 overlay

Apply only to the exact working source used to generate `V5_4_RC1_results(2).zip`. The guard verifies RC1's recorded derivation fingerprint (using its recorded environment) before making any change. It deliberately has no skip-verification flag. An updated or partly changed tree needs a new reviewed patch. The full RC1 source was not available to the overlay author; unchanged portions are preserved by targeted function replacement.

```powershell
python .\apply_rc2.py --repo "D:\MasterThesis\MasterThesis"
python .\apply_rc2.py --repo "D:\MasterThesis\MasterThesis" --apply
cd D:\MasterThesis\MasterThesis
python -m pytest -q
python -m coverage run --branch --rcfile=.coveragerc.full -m pytest -q
python -m coverage json --rcfile=.coveragerc.full --include="src/*,main.py" -o full-coverage.json
```

Expect 298 tests on the known 269-test RC1, if no further tests exist. The new suite adds 29 parameterized cases. Run the new historical reproduction in a new directory, without training or editing historical inputs.

```powershell
python -X utf8 -m src.scripts.reproduce_publication run --root "D:\MasterThesisLogsAll\MasterThesisLogsAll" --out "D:\MasterThesis\publication_v54_rc2"
python -X utf8 -m src.scripts.reproduce_publication verify --out "D:\MasterThesis\publication_v54_rc2"
```

For *new* generated datasets, `train_generation.json` and `test_generation.json` record generation contracts and payload hashes. A legacy complete pair is not equivalent to a verified new pair; it may be preserved, but never silently mixed with a missing range. Use explicit overwrite only in a new or intentionally regenerable directory. Schema-1 RC1 manifests are older evidence, not silently upgraded. A surviving `.train_generation.lock` or `.test_generation.lock` indicates an active/interrupted write. Inspect the hidden staging/previous files and ensure no generator is running before manual recovery; do not blindly remove the lock. The lock is cooperative, not a distributed transaction. Do not generate into historical publication inputs.

Do not use `git add -A`; review the changed files, keep datasets and results outside source commits, and finish the incomplete V5.3 Git checkpoint if it is still pending. Installation does not change the Git index. See [AUDIT_V5_4_RC2.md](../audits/AUDIT_V5_4_RC2.md) for verified scope and remaining work.
