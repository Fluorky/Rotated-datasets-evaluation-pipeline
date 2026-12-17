"""Run curated, independently applied scientific-code mutations in a temporary tree.

A killed mutant must produce an actual failing test, not a collection/import
error or timeout. This is a targeted mutation suite, not a general mutation engine.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parents[1]
TEST = 'tests/test_scientific_properties.py::'


@dataclass(frozen=True)
class Mutant:
    name: str
    path: str
    before: str
    after: str
    test: str


MUTANTS = (
    Mutant('micro_wrong_denominator','matrix_domain.py','total = cm.sum(dtype=np.float64)','total = cm.max()', 'test_confusion_properties'),
    Mutant('micro_wrong_diagonal','matrix_domain.py','np.trace(cm, dtype=np.float64)','np.sum(cm, dtype=np.float64)', 'test_confusion_properties'),
    Mutant('macro_weighted_by_support','matrix_domain.py','float(np.nanmean(recalls))','_micro_acc_from_cm(cm)', 'test_confusion_properties'),
    Mutant('recall_wrong_axis','matrix_domain.py','rows = cm.sum(axis=1)','rows = cm.sum(axis=0)', 'test_confusion_properties'),
    Mutant('invent_missing_class','matrix_domain.py','acc[~np.isfinite(acc)] = np.nan','acc[~np.isfinite(acc)] = 0.0', 'test_confusion_properties'),
    Mutant('negative_counts','confusion_validation.py',' or (cm < 0).any()','', 'test_invalid_counts'),
    Mutant('fractional_counts','confusion_validation.py',' or not np.equal(cm, np.floor(cm)).all()','', 'test_invalid_counts'),
    Mutant('zero_support','confusion_validation.py',' or total <= 0','', 'test_invalid_counts'),
    Mutant('narrow_overflow','matrix_domain.py','total = cm.sum(dtype=np.float64)','total = cm.sum(dtype=cm.dtype)', 'test_narrow_integer_counts_do_not_overflow'),
    Mutant('no_angle_wrap','rotation_metrics.py','return min(d, 360-d)','return d', 'test_circular_distance_properties'),
    Mutant('auc_unweighted','rotation_metrics.py','float(np.sum((y[:-1]+y[1:])*dx/2)/180)','float(y.mean())', 'test_curve_properties'),
    Mutant('worst_is_best','rotation_metrics.py','float(y.min())','float(y.max())', 'test_curve_properties'),
    Mutant('impute_missing_angle','rotation_metrics.py','nan = float(\'nan\')', 'y = np.nan_to_num(y, nan=0.0)\n    nan = float(\'nan\')', 'test_curve_properties'),
    Mutant('duplicates_accepted','rotation_metrics.py','if key in seen:','if False:', 'test_pairs_order_and_no_imputation'),
    Mutant('time_multiply','matrix_rankings.py','a / train_times[m]','a * train_times[m]', 'test_time_rankings_properties'),
    Mutant('time_best_not_worst','matrix_rankings.py','min(v) / train_times[m]','max(v) / train_times[m]', 'test_time_rankings_properties'),
    Mutant('percent_units','epoch_metrics.py','(100 if match[2] else 1)','1', 'test_accuracy_units_and_counts'),
    Mutant('ignore_ratio_conflict','epoch_metrics.py','or abs(pct - Decimal(100*n)/d) > tolerance','', 'test_accuracy_units_and_counts'),
    Mutant('join_ignores_checkpoint','efficiency.py','tuple(row[k] for k in KEY)','tuple(row[k] for k in KEY[:-1]) + ("ignored",)', 'test_join_never_crosses_identity'),
    Mutant('inventory_ignores_missing','inventory.py','if missing or extra:','if extra:', 'test_inventory_requires_exact_multiset'),
)


def run_tests(root: Path, selector: str, timeout: int) -> tuple[str, str]:
    xml = root/'result.xml'
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONUTF8='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', PYTHONDONTWRITEBYTECODE='1')
    # Do not let an inherited PYTHONPATH select the unmutated repository.
    env.pop('PYTHONPATH',None)
    try:
        proc = subprocess.run([sys.executable,'-m','pytest','-q',selector,'--junitxml',str(xml)],
                              cwd=root,env=env,capture_output=True,text=True,encoding='utf8',errors='replace',timeout=timeout)
    except subprocess.TimeoutExpired:
        return 'timeout','pytest exceeded timeout'
    if not xml.is_file():
        return 'error',(proc.stdout+proc.stderr)[-1800:]
    try:
        tree=ET.parse(xml)
        failures=tree.findall('.//testcase/failure')
        errors=tree.findall('.//testcase/error')
        cases=tree.findall('.//testcase')
    except ET.ParseError as exc:
        return 'error',str(exc)
    if proc.returncode==0 and cases and not failures and not errors and not tree.findall('.//testcase/skipped'):
        return 'passed',f'{len(cases)} cases passed'
    if proc.returncode==1 and failures and not errors:
        return 'failed',f'{len(failures)} failing cases: '+str(failures[0].get('message',''))[:300]
    return 'error',(proc.stdout+proc.stderr)[-1800:]


def copy_tree(destination: Path):
    for folder in ('src','tests','configs'):
        shutil.copytree(ROOT/folder,destination/folder,ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.pyc'))
    for name in ('pytest.ini','pyproject.toml','setup.cfg'):
        if (ROOT/name).is_file(): shutil.copy2(ROOT/name,destination/name)


def evaluate(mutant: Mutant, timeout: int) -> dict:
    with tempfile.TemporaryDirectory(prefix='rdep-mutation-') as name:
        root=Path(name);copy_tree(root)
        path=root/'src/analysis'/mutant.path
        source=path.read_text(encoding='utf8')
        if source.count(mutant.before)!=1:
            return {'name':mutant.name,'status':'error','detail':'Mutation anchor not unique'}
        changed=source.replace(mutant.before,mutant.after,1)
        try: compile(changed,str(path),'exec')
        except SyntaxError as exc:
            return {'name':mutant.name,'status':'error','detail':str(exc)}
        path.write_text(changed,encoding='utf8')
        status,detail=run_tests(root,TEST+mutant.test,timeout)
        return {'name':mutant.name,'status':{'passed':'survived','failed':'killed'}.get(status,status),'detail':detail}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--timeout',type=int,default=90)
    args=parser.parse_args(argv)
    if args.jobs<1 or args.timeout<1:parser.error('jobs and timeout must be positive')
    with tempfile.TemporaryDirectory(prefix='rdep-mutation-baseline-') as name:
        root=Path(name);copy_tree(root)
        baseline,detail=run_tests(root,'tests/test_scientific_properties.py',args.timeout)
    if baseline!='passed':
        print('Baseline failed:',detail,file=sys.stderr);return 2
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as executor:
        results=list(executor.map(lambda mutant:evaluate(mutant,args.timeout),MUTANTS))
    killed=sum(r['status']=='killed' for r in results)
    report={'scope':'curated scientific mutants, not general mutation coverage','baseline':detail,'total':len(MUTANTS),
            'killed':killed,'survived':sum(r['status']=='survived' for r in results),
            'errors':sum(r['status'] in {'error','timeout'} for r in results),
            'score':killed/len(MUTANTS),'mutants':results}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    for r in results: print(f"{r['status']:>8} {r['name']} — {r['detail'][:180]}")
    print(f'Killed {killed}/{len(MUTANTS)}; errors={report["errors"]}')
    return 0 if killed==len(MUTANTS) else 1


if __name__=='__main__':
    raise SystemExit(main())
