"""Exercise the complete publication command against synthetic raw files."""
import csv
import json
from pathlib import Path
import sqlite3
import hashlib

import numpy as np
import pytest
from src.scripts import reproduce_publication as pub
from src.analysis.report_publication import new_report
from src.analysis.provenance import file_sha256


def make_panel(root, *, full=True, timing=True):
    panel = root/'json_MNIST'
    models = {}
    for arch in ('vgg19','cyvgg19','resnet56','cyresnet56') if full else ('vgg19',):
        for polar in ('linear','log') if full else ('linear',):
            for angle in range(0,360,30) if full else (0,):
                model = f'MNIST-{arch}-{polar}polar_rotated-{angle}'
                models[model] = []
                save = f'saves/{model}.pt'
                train = panel/'train'/f'{model}_train.txt'
                train.parent.mkdir(parents=True,exist_ok=True)
                train.write_text(f"configuration: {{'dataset':'MNIST','model_save_path':'{save}'}}\n"
                    '[Epoch 0] Train Loss: 1\nValidation loss: 0.3, Accuracy: 3/4 (75%)\nEpoch time: 2 s\n',encoding='utf8')
                for b in range(0,360,15) if full else (0,):
                    test = f'rotated-{b}'
                    models[model].append(test)
                    case = f'rotated-{angle}_test_on_{test}'
                    folder = panel/'confusion_matrices'/model/case
                    folder.mkdir(parents=True)
                    np.save(folder/'confusion_matrix.npy',np.array([[2,1],[0,1]]))
                    log = panel/'test'/model/f'{model}_test_on_{test}.txt'
                    log.parent.mkdir(parents=True,exist_ok=True)
                    log.write_text(f"configuration: {{'dataset':'MNIST','model_path':'{save if timing else 'other.pt'}','output_dir':'{folder.as_posix()}'}}\nTest loss: .2, Accuracy: 3/4 (75%)\n",encoding='utf8')
    expected = root.parent/'expected.json'
    expected.write_text(json.dumps({'schema':1,'panel':'publication','datasets':{'MNIST':{'classes':2,'models':models}}}),encoding='utf8')
    return expected


@pytest.fixture(scope='module')
def completed(tmp_path_factory):
    base=tmp_path_factory.mktemp('full-publication')
    root=base/'input'; spec=make_panel(root)
    out=base/'report'
    pub.reproduce(root,out,spec,datasets=['MNIST'])
    return base,root,spec,out


def test_full_publication_from_raw(completed):
    base,root,spec,out=completed
    record=pub.verify_publication(out)
    assert record['scope']['datasets']==['MNIST']
    with sqlite3.connect(out/'panel.sqlite') as db:
        assert db.execute('select count(*) from quality').fetchone()[0]==2304
        assert db.execute('select count(*),sum(seconds) from runs').fetchone()==(96,192)
    with (out/'MNIST/per_class_counts.csv').open() as f:
        rows=list(csv.DictReader(f)); assert len(rows)==4608
        assert {float(r['recall']) for r in rows}=={2/3,1}
    with (out/'MNIST/learning_curves.csv').open() as f:
        rows=list(csv.DictReader(f));assert len(rows)==96
        assert all(r['acc']=='' and float(r['val_acc'])==.75 for r in rows)
    assert len(list((out/'MNIST/heatmaps').glob('*.csv')))==8
    assert (out/'MNIST/quality_vs_training_cost.png').stat().st_size>1000
    assert len(list((out/'MNIST/angular').glob('*.csv')))==20
    assert pub.reproduce.__module__=='src.scripts.reproduce_publication'
    with pytest.raises(ValueError):pub.reproduce(root,out,spec,datasets=['MNIST'])


@pytest.mark.parametrize('kind',['scope','snapshot','population','pair','source'])
def test_verifier_rejects_rehashed_inconsistent_metadata(completed,tmp_path,kind):
    import shutil
    out=tmp_path/'report'; shutil.copytree(completed[3],out)
    root_manifest=out/'MANIFEST.json'; m=json.loads(root_manifest.read_text())
    if kind=='scope':m['scope']['metric']='macro'
    elif kind=='snapshot':m['snapshots']['MNIST']='wrong'
    elif kind=='population':
        rel='MNIST/angular/MANIFEST.json';path=out/rel
        a=json.loads(path.read_text());a['n_models']+=1;path.write_text(json.dumps(a));m['files'][rel]=file_sha256(path)
    else:
        rel='MNIST/raw_pairs.csv' if kind=='pair' else 'MNIST/timing/sources.csv'
        path=out/rel; lines=path.read_text().splitlines();lines.pop();path.write_text('\n'.join(lines)+'\n');m['files'][rel]=file_sha256(path)
        if kind=='source':
            tr='MNIST/timing/MANIFEST.json'; t=out/tr; meta=json.loads(t.read_text());meta['files']['sources.csv']=file_sha256(path);t.write_text(json.dumps(meta));m['files'][tr]=file_sha256(t)
    root_manifest.write_text(json.dumps(m))
    with pytest.raises(ValueError):pub.verify_publication(out)


@pytest.mark.parametrize('mode',['missing','changed','plot_failure'])
def test_failed_reproduction_never_publishes(tmp_path,monkeypatch,mode):
    root=tmp_path/'input';spec=make_panel(root,full=False);out=tmp_path/'report'
    cm=next(root.rglob('confusion_matrix.npy'))
    if mode=='missing':cm.unlink()
    elif mode=='changed':
        original=pub.ingest_panel
        def ingest(*a,**kw):
            snapshot=original(*a,**kw);np.save(cm,np.eye(2,dtype=int));return snapshot
        monkeypatch.setattr(pub,'ingest_panel',ingest)
    else:
        monkeypatch.setattr(pub,'regenerate',lambda args:None)
        def fail(*a,**kw):raise OSError('simulated plot failure')
        monkeypatch.setattr(pub,'plot',fail)
    with pytest.raises((ValueError,OSError)):pub.reproduce(root,out,spec,datasets=['MNIST'])
    assert not out.exists() and not list(tmp_path.glob('.report*'))


def test_publication_lock_and_existing_report(tmp_path):
    out=tmp_path/'report'
    with new_report(out) as stage:
        (stage/'data').write_text('one')
        with pytest.raises(RuntimeError,match='Active'): 
            with new_report(out):pass
    with pytest.raises(FileExistsError):
        with new_report(out):pass
    assert (out/'data').read_text()=='one'
    assert not list(tmp_path.glob('.report*'))


def test_verified_diagnostic_report_retains_full_identity(completed,tmp_path):
    from src.analysis.best_models import summarize_best_models
    from src.analysis.provenance import verify_manifest
    out=completed[3]
    summary=summarize_best_models('MNIST',None,tmp_path/'summary',publication_root=out)
    record=verify_manifest(summary)
    assert record['source_status']=='verified_publication_snapshot'
    assert record['scope']['snapshot']==pub.verify_publication(out)['snapshots']['MNIST']
    with (summary/'overall_top_models.csv').open() as f:
        rows=list(csv.DictReader(f));assert len(rows)==96
        assert all(r['run_identity'].startswith('MNIST-') and int(r['n_pairs'])==24 for r in rows)
    with pytest.raises(ValueError,match='modify'):summarize_best_models('MNIST',None,out/'summary',publication_root=out)
    with pytest.raises(ValueError,match='not present'):summarize_best_models('GTSRB',None,tmp_path/'other',publication_root=out)


def test_repeat_publication_csvs(completed):
    base,root,spec,out=completed
    second=base/'repeat';pub.reproduce(root,second,spec,datasets=['MNIST'])
    for path in out.rglob('*.csv'):
        assert path.read_bytes()==(second/path.relative_to(out)).read_bytes(),path
    assert pub.verify_publication(out)['snapshots']==pub.verify_publication(second)['snapshots']


def test_verified_auc_plot_uses_declared_protocol(completed,tmp_path):
    from src.scripts.plot_auc_theta_ranking import plot_ranking
    out=completed[3]
    plot=tmp_path/'auc.png'
    rows=plot_ranking('MNIST',plot,publication_root=out,protocol='fixed30',top_n=4)
    assert len(rows)==4 and all(abs(x-.75)<1e-12 for x in rows.auc)
    assert plot.stat().st_size>1000
    with pytest.raises(ValueError,match='modify'):plot_ranking('MNIST',out/'new.png',publication_root=out)
