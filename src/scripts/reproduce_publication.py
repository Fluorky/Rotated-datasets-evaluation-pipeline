"""Reproduce the historical publication from an explicitly declared panel.

Reads only source files. A fresh SQLite database and report tree are staged together.
This command does not claim verification of historical checkpoint bytes or timer boundaries.
"""
import argparse
import csv
import io
import hashlib
import json
from collections import defaultdict
from contextlib import closing, redirect_stdout
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import shutil

import numpy as np
import pandas as pd

from src.analysis.matrix_domain import _micro_acc_from_cm, _macro_acc_from_cm, _per_class_acc_from_cm
from src.analysis.matrix_reporting import export_panel
from src.analysis.log_ingestor import ingest_panel
from src.analysis.confusion_validation import validate_counts
from src.analysis.provenance import write_manifest, verify_manifest, file_sha256
from src.analysis.rotation_metrics import rotation_names_for_eval, midpoint, delta_deg, bin_delta
from src.utils.db_handler import SCHEMA_VERSION, verify_snapshot
from src.analysis.report_publication import new_report
from src.analysis.inventory import load_expected, require_complete, pair_key
from src.scripts.regenerate_rotation_results import regenerate
from src.scripts.plot_perf_vs_time_scatter import plot

from src.resources import DEFAULT_EXPECTED

DATASETS = ('MNIST', 'LEGO', 'GTSRB', 'GTSRB_RGB')


def _read_verified(root, rel, digest):
    path = root / rel
    if path.resolve() != path or not path.is_relative_to(root):
        raise ValueError('Redirected source')
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Source changed after ingestion: {rel}')
    return data


def _class_and_pair_exports(root, db, snapshot, folder, dataset):
    """Replay exactly the matrices committed to this snapshot, not a second glob."""
    with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro', uri=True)) as conn:
        conn.execute('BEGIN')
        verify_snapshot(conn,snapshot)
        sources = list(conn.execute("SELECT path,sha256 FROM sources WHERE snapshot=? AND kind='matrix' ORDER BY path", (snapshot,)))
        expected = {(m,c):v for m,c,v in conn.execute('SELECT model,scenario,accuracy FROM quality WHERE snapshot=?',(snapshot,))}
    seen = set()
    # The per-class CSV retains numerator and denominator for independent verification.
    buckets = defaultdict(list)
    with (folder/'raw_pairs.csv').open('x',encoding='utf8',newline='') as raw, \
         (folder/'per_class_counts.csv').open('x',encoding='utf8',newline='') as classes:
        r = csv.writer(raw); r.writerow(['model','test_case_raw','accuracy','n','macro'])
        c = csv.writer(classes); c.writerow(['model','test_case_raw','class_index','tp','support','recall'])
        for rel,digest in sources:
            model,case = Path(rel).parts[-3:-1]
            key = model,case
            if key in seen or key not in expected:
                raise ValueError(f'Unexpected matrix identity: {key}')
            seen.add(key)
            cm = validate_counts(np.load(io.BytesIO(_read_verified(root,rel,digest)),allow_pickle=False))
            accuracy = _micro_acc_from_cm(cm)
            if accuracy != expected[key]:
                raise ValueError(f'Quality mismatch on replay: {key}')
            macro = _macro_acc_from_cm(cm)
            vector = _per_class_acc_from_cm(cm)
            r.writerow([model,case,accuracy,int(cm.sum(dtype=np.float64)),macro])
            for i,(tp,support,recall) in enumerate(zip(cm.diagonal(),cm.sum(axis=1,dtype=np.float64),vector)):
                c.writerow([model,case,i,int(tp),int(support),recall if np.isfinite(recall) else ''])
            train,test = rotation_names_for_eval(model,case)
            absolute = midpoint(test); delta = delta_deg(train,test)
            if absolute is not None:
                buckets[model,'absolute',int(round(absolute/15)*15)%360].append(vector)
            if delta is not None:
                buckets[model,'delta',bin_delta(delta,15)].append(vector)
    if seen != set(expected):
        raise ValueError('Missing matrices on replay')
    with (folder/'per_class_angles.csv').open('x',encoding='utf8',newline='') as stream:
        w=csv.writer(stream); w.writerow(['model','kind','degrees','class_index','observations','recall'])
        for model in sorted({m for m,_ in seen}):
            for kind, stop in [('absolute',360),('delta',195)]:
                for degree in range(0,stop,15):
                    vectors=buckets.get((model,kind,degree), [])
                    arr=np.asarray(vectors).reshape(-1,len(vector))
                    counts=np.isfinite(arr).sum(axis=0)
                    values=np.divide(np.nansum(arr,axis=0),counts,out=np.full(arr.shape[1],np.nan),where=counts>0)
                    for i,(count,value) in enumerate(zip(counts,values)):
                        w.writerow([model,kind,degree,i,int(count),value if count else ''])


def _learning_exports(root, db, snapshot, folder):
    from src.analysis.epoch_metrics import parse_training_lines
    from src.analysis.rotation_metrics import canonical_scenario
    from src.analysis.comparisons import identity
    from src.analysis.geometry import validate
    with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro', uri=True)) as conn:
        conn.execute('BEGIN')
        verify_snapshot(conn,snapshot)
        trains = list(conn.execute("SELECT path,sha256 FROM sources WHERE snapshot=? AND kind='train' ORDER BY path",(snapshot,)))
    seen={}
    frames=[]
    for rel,digest in trains:
        model=Path(rel).name.removesuffix('_train.txt')
        if model in seen:
            if seen[model]!=digest:
                raise ValueError(f'Conflicting training logs: {model}')
            continue
        seen[model]=digest
        lines=_read_verified(root,rel,digest).decode('utf-8-sig').splitlines()
        frame,checkpoint=parse_training_lines(lines)
        if not frame.empty:
            frames.append(frame.assign(model=model,checkpoint_epoch=checkpoint))
    if not frames:
        raise ValueError('No learning curves')
    pd.concat(frames,ignore_index=True).to_csv(folder/'learning_curves.csv',index=False)
    raw=pd.read_csv(folder/'raw_pairs.csv')
    raw.groupby('model',sort=True).macro.mean().rename('macro_avg').to_csv(folder/'macro_model_avg.csv')
    groups=defaultdict(list)
    row_ids={}
    for row in raw.itertuples(index=False):
        train,test=rotation_names_for_eval(row.model,row.test_case_raw)
        group=identity(row.model)
        key=group,canonical_scenario(train)
        if row_ids.setdefault(key,row.model)!=row.model:
            raise ValueError(f'Ambiguous heatmap model: {key}')
        groups[group].append((train,test,row.accuracy))
    heatmaps=folder/'heatmaps';heatmaps.mkdir()
    for (arch,transform),rows in sorted(groups.items()):
        frame=pd.DataFrame(rows,columns=['train','test','accuracy']).pivot(index='train',columns='test',values='accuracy')
        validate(frame).to_csv(heatmaps/f'{arch}_{transform}.csv',index_label='train/test')


def reproduce(root, out, expected_panel=DEFAULT_EXPECTED, *, datasets=DATASETS):
    root, out = Path(root).resolve(), Path(out).absolute()
    expected_panel = Path(expected_panel).resolve()
    if out.resolve().is_relative_to(root) or out.exists():
        raise ValueError('Use a new output directory outside source root')
    datasets = tuple(datasets)
    if not datasets or len(set(datasets))!=len(datasets) or not set(datasets)<=set(DATASETS):
        raise ValueError('Invalid dataset selection')
    if not root.is_dir():
        raise ValueError('Missing source directory')
    with new_report(out) as stage:
        db = stage/'panel.sqlite'
        panel_copy = stage/'expected_panel.json'
        shutil.copyfile(expected_panel,panel_copy)
        snapshots = {}
        for ds in datasets:
            folder = stage/ds; folder.mkdir()
            snapshot = ingest_panel(root, db, ds, 'publication','micro',expected_panel=panel_copy)
            snapshots[ds] = snapshot
            _class_and_pair_exports(root,db,snapshot,folder,ds)
            _learning_exports(root,db,snapshot,folder)
            # Both quality/angle and timing artifacts share exactly the committed source panel.
            with (folder/'generation.log').open('x',encoding='utf8') as log, redirect_stdout(log):
                regenerate(SimpleNamespace(raw_pairs=folder/'raw_pairs.csv',cm_root=None,
                                            dataset=ds,out=folder/'angular',expected_panel=panel_copy))
                report = export_panel(db,snapshot,folder/'timing')
            if report['eligible']:
                plot(folder/'timing',folder/'quality_vs_training_cost.png',ds)
            (folder/'availability.json').write_text(json.dumps({
                'eligible_timing':report['eligible'], 'quality_models':report['n_models'],
                'checkpoint_identity':'path-based legacy evidence, not binary verification',
                'class_mapping':'class indices only',
                'optuna':'not evaluated by this historical publication command'},indent=2),encoding='utf8')
        # Verify again that every source included in the DB still matches before publishing.
        with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)) as conn:
            for snapshot in snapshots.values():
                verify_snapshot(conn,snapshot)
            for rel,digest in conn.execute('SELECT DISTINCT path,sha256 FROM sources ORDER BY path'):
                _read_verified(root,rel,digest)
        scope = {'panel':'publication','datasets':list(datasets),'metric':'micro','protocol':'historical_midpoint'}
        write_manifest(stage,scope,snapshots=snapshots,expected_panel_sha256=file_sha256(panel_copy),
                       supplementary=['matched_midpoint','fixed30'],
                       limitations=['historical checkpoint bytes unverified','timer boundaries unverified',
                                    'semantic class mapping unavailable','source archive assumed quiescent'])
        verify_publication(stage)
    return out


def _publication_scope(root, record):
    scope = record['scope']
    datasets = scope.get('datasets')
    if (not isinstance(datasets, list) or not datasets or
            len(set(datasets)) != len(datasets) or not set(datasets) <= set(DATASETS) or
            scope != {'panel':'publication', 'datasets':datasets, 'metric':'micro',
                      'protocol':'historical_midpoint'}):
        raise ValueError('Invalid publication scope')
    snapshots = record.get('snapshots')
    if not isinstance(snapshots, dict) or set(snapshots) != set(datasets):
        raise ValueError('Missing or unexpected publication snapshot')
    panel = root/'expected_panel.json'
    if file_sha256(panel) != record.get('expected_panel_sha256'):
        raise ValueError('Expected panel digest mismatch')
    return snapshots, panel


def _verify_database_scope(db, snapshots):
    if db.execute('PRAGMA user_version').fetchone()[0] != SCHEMA_VERSION:
        raise ValueError('Unexpected publication database schema')
    if db.execute('PRAGMA integrity_check').fetchall() != [('ok',)] or db.execute('PRAGMA foreign_key_check').fetchone():
        raise ValueError('Publication database integrity failure')
    expected_scopes = {(s,d,'publication','micro') for d,s in snapshots.items()}
    if set(db.execute('SELECT snapshot,dataset,panel,metric FROM snapshots')) != expected_scopes:
        raise ValueError('Publication database scope mismatch')


def _verify_pair_export(folder, values):
    # Bind the actual pair export to the committed quality rows.
    seen = set()
    with (folder/'raw_pairs.csv').open(encoding='utf8',newline='') as stream:
        for row in csv.DictReader(stream):
            key = row['model'],row['test_case_raw']
            if key in seen or key not in values or float(row['accuracy']) != values[key]:
                raise ValueError('Pair export disagrees with database')
            seen.add(key)
    if seen != set(values):
        raise ValueError('Incomplete pair export')


def _verify_rankings(db, folder, dataset, snapshot, timing):
    # Nested source inventory and every ranking identity must refer to the same snapshot.
    from src.analysis.efficiency import read_report
    matches = read_report(folder/'timing',dataset,'micro')
    from math import isclose
    from statistics import mean
    scores,paths=defaultdict(list),defaultdict(set)
    for model,acc,path in db.execute('SELECT model,accuracy,checkpoint_path FROM quality WHERE snapshot=?',(snapshot,)):
        scores[model].append(acc); paths[model].add(path)
    quality_paths={m:next(iter(ps)) if len(ps)==1 else None for m,ps in paths.items()}
    with (folder/'timing/ranking_quality.csv').open(encoding='utf8',newline='') as stream:
        quality=list(csv.DictReader(stream))
    if (len(quality)!=len(scores) or {r['model'] for r in quality}!=set(scores) or
            any(not isclose(float(r['avg']),mean(scores[r['model']]),rel_tol=0,abs_tol=1e-12) or
                (r['checkpoint_path'] or None)!=quality_paths[r['model']] for r in quality)):
        raise ValueError('Quality ranking disagrees with database')
    eligible={m:float(seconds) for m,path,seconds,error in db.execute(
        'SELECT model,checkpoint_path,seconds,error FROM runs WHERE snapshot=?',(snapshot,))
        if seconds is not None and not error and path and quality_paths.get(m)==path}
    if (len(matches)!=timing.get('eligible') or len(matches)!=len(eligible) or
            {r['model'] for r in matches}!=set(eligible) or
            any(not isclose(r['time_s'],eligible[r['model']],rel_tol=0,abs_tol=1e-12) or
                not isclose(float(r['min_scenario_perf']),min(scores[r['model']])/eligible[r['model']],rel_tol=0,abs_tol=1e-12)
                for r in matches)):
        raise ValueError('Timing ranking disagrees with database')


def _verify_source_inventory(db, folder, snapshot):
    with (folder/'timing/sources.csv').open(encoding='utf8',newline='') as stream:
        rows = [(r['kind'],r['relative_path'],r['sha256']) for r in csv.DictReader(stream)]
    actual = set(db.execute('SELECT kind,path,sha256 FROM sources WHERE snapshot=?',(snapshot,)))
    if len(rows) != len(actual) or set(rows) != actual:
        raise ValueError('Source inventory mismatch')


def _verify_dataset_report(root, db, panel, dataset, snapshot):
    verify_snapshot(db,snapshot)
    pairs, _ = load_expected(panel,dataset,'publication')
    values = {(m,c):a for m,c,a in db.execute('SELECT model,scenario,accuracy FROM quality WHERE snapshot=?',(snapshot,))}
    require_complete((pair_key(dataset,m,c) for m,c in values),pairs)
    folder = root/dataset
    timing = json.loads((folder/'timing/MANIFEST.json').read_text(encoding='utf8'))
    angular = json.loads((folder/'angular/MANIFEST.json').read_text(encoding='utf8'))
    if any(timing.get(k) != v for k,v in dict(dataset=dataset,panel='publication',metric='micro',snapshot=snapshot).items()):
        raise ValueError('Timing report scope mismatch')
    if (angular.get('dataset') != dataset or angular.get('metric') != 'micro' or
            angular.get('protocols') != ['historical_midpoint','matched_midpoint','fixed30'] or
            angular.get('imputation') is not False):
        raise ValueError('Angular report scope mismatch')
    models = len({m for m,c in values})
    if any(m.get('n_pairs') != len(values) or m.get('n_models') != models for m in (timing,angular)):
        raise ValueError('Report population mismatch')
    _verify_pair_export(folder, values)
    _verify_rankings(db, folder, dataset, snapshot, timing)
    _verify_source_inventory(db, folder, snapshot)


def verify_publication(root):
    """Check root hashes, declared inventory, database and nested report scopes.

    These checks establish internal consistency, not a trusted signature or
    re-verification of source checkpoint bytes. Open SQLite read-only.
    """
    root = Path(root)
    record = verify_manifest(root)
    snapshots, panel = _publication_scope(root, record)
    with closing(sqlite3.connect((root/'panel.sqlite').resolve().as_uri()+'?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        _verify_database_scope(db, snapshots)
        for dataset, snapshot in snapshots.items():
            _verify_dataset_report(root, db, panel, dataset, snapshot)
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run'); run.add_argument('--root',type=Path,required=True);run.add_argument('--out',type=Path,required=True)
    run.add_argument('--expected-panel',type=Path,default=DEFAULT_EXPECTED)
    run.add_argument('--datasets',nargs='+',choices=DATASETS,default=DATASETS)
    check=sub.add_parser('verify');check.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='run':
        print(reproduce(args.root,args.out,args.expected_panel,datasets=args.datasets))
    else:
        print('Verified',len(verify_publication(args.out)['files']),'files and database snapshots')

if __name__=='__main__':
    main()
