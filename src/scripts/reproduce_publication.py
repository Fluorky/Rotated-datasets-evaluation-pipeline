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
import tempfile
import shutil

import numpy as np
import pandas as pd

from src.analysis import matrix_analyzer as ma
from src.analysis.log_ingestor import ingest_panel
from src.analysis.confusion_validation import validate_counts
from src.analysis.provenance import write_manifest, verify_manifest, file_sha256
from src.analysis.rotation_metrics import rotation_names_for_eval, midpoint, delta_deg, bin_delta
from src.utils.db_handler import verify_snapshot
from src.scripts.regenerate_rotation_results import regenerate
from src.scripts.plot_perf_vs_time_scatter import plot

DATASETS = ('MNIST', 'LEGO', 'GTSRB', 'GTSRB_RGB')
DEFAULT_EXPECTED = Path(__file__).resolve().parents[2] / 'configs/historical_panel_v53.json'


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
            accuracy = ma._micro_acc_from_cm(cm)
            if accuracy != expected[key]:
                raise ValueError(f'Quality mismatch on replay: {key}')
            macro = ma._macro_acc_from_cm(cm)
            vector = ma._per_class_acc_from_cm(cm)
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
    out.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.publication-',dir=out.parent))
    try:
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
                report = ma.export_panel(db,snapshot,folder/'timing')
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
        verify_manifest(stage,scope=scope)
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return out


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
        print('Verified',len(verify_manifest(args.out)['files']),'files')

if __name__=='__main__':
    main()
