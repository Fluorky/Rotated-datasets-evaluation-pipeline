import json
from pathlib import Path
import sqlite3
import hashlib

import numpy as np
import pytest
from src.analysis.inventory import load_expected, require_complete, pair_key, model_dataset
from src.analysis.provenance import write_manifest, verify_manifest
from src.analysis import log_ingestor as li, matrix_analyzer as ma
from src.utils.handler import rotate_and_save_ranges_npy
from test_experiment_identity_regressions import make_panel, ingest


def test_exact_expected_panel_rejects_missing_extra_and_wrong_dataset(tmp_path):
    model='GTSRB-custom-vgg19-logpolar_rotated-0'
    spec=tmp_path/'expected.json'
    spec.write_text(json.dumps({'schema':1,'panel':'publication','datasets':{
        'GTSRB':{'classes':2,'models':{model:['rotated-60','rotated-90']}}}}))
    pairs,classes=load_expected(spec,'GTSRB','publication')
    assert classes==2
    require_complete(pairs,pairs)
    for wrong in [[(model,'rotated-60')],list(pairs)+[(model,'rotated-30')],list(pairs)*2]:
        with pytest.raises(ValueError):
            require_complete(wrong,pairs)
    for m,c in [(model,'dataset_MNIST_non_rotated'),('fake-'+model,'rotated-60')]:
        with pytest.raises(ValueError):
            pair_key('GTSRB',m,c)
    assert model_dataset(model)=='GTSRB'
    make_panel(tmp_path)
    with pytest.raises(ValueError,match='Panel mismatch'):
        li.ingest_panel(tmp_path,tmp_path/'new.db','GTSRB','publication','micro',expected_panel=spec)
    assert not (tmp_path/'new.db').exists()


@pytest.mark.parametrize('metadata', ['GTSRB-custom','gtsrb_custom','GTSRB'])
def test_historical_metadata_aliases(tmp_path,metadata):
    make_panel(tmp_path,metadata_dataset=metadata)
    assert ingest(tmp_path)


@pytest.mark.parametrize('field', ['run_id','checkpoint_id','checkpoint_sha256'])
def test_one_sided_test_identity_excludes_timing(tmp_path,field):
    _,test=make_panel(tmp_path)
    test.write_text(test.read_text().replace("{'model_path'", "{'"+field+"':'abc','model_path'"))
    snapshot=ingest(tmp_path)
    assert ma.export_panel(tmp_path/'audit.sqlite',snapshot,tmp_path/'report')['eligible']==0


def test_tampered_snapshot_blocks_report(tmp_path):
    make_panel(tmp_path);snapshot=ingest(tmp_path)
    with sqlite3.connect(tmp_path/'audit.sqlite') as db:
        db.execute('UPDATE runs SET seconds=1')
    with pytest.raises(ValueError,match='integrity'):
        ma.export_panel(tmp_path/'audit.sqlite',snapshot,tmp_path/'report')
    assert not (tmp_path/'report').exists()


@pytest.mark.parametrize('mutation',['missing','changed','extra','traversal','schema','scope'])
def test_manifest_exact_set(tmp_path,mutation):
    (tmp_path/'a.csv').write_text('a\n1\n')
    scope={'dataset':'MNIST','snapshot':'x'}
    write_manifest(tmp_path,scope)
    assert verify_manifest(tmp_path,scope=scope)['scope']==scope
    p=tmp_path/'MANIFEST.json'
    if mutation=='missing': (tmp_path/'a.csv').unlink()
    elif mutation=='changed': (tmp_path/'a.csv').write_text('a\n2\n')
    elif mutation=='extra': (tmp_path/'extra.csv').touch()
    else:
        record=json.loads(p.read_text())
        if mutation=='traversal': record['files']['../outside']='0'*64
        elif mutation=='schema': record['schema']=2
        else: record['scope']['snapshot']='y'
        p.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        verify_manifest(tmp_path,scope=scope)


def test_resume_preserves_rng_sequence(tmp_path):
    x=tmp_path/'x.npy'; y=tmp_path/'y.npy'
    np.save(x,np.arange(7*9*9,dtype=np.uint8).reshape(7,9,9)); np.save(y,np.arange(7))
    ranges=[(0,30),(30,60),(60,90)]
    for name in ['clean','resume']:
        rotate_and_save_ranges_npy(str(x),str(y),str(tmp_path/name),'train',ranges,seed=12)
    folder=tmp_path/'resume'/'rotated-30-60'
    for p in folder.glob('*.npy'):p.unlink()
    rotate_and_save_ranges_npy(str(x),str(y),str(tmp_path/'resume'),'train',ranges,seed=12)
    for p in (tmp_path/'clean').rglob('*.npy'):
        assert p.read_bytes()==(tmp_path/'resume'/p.relative_to(tmp_path/'clean')).read_bytes()
    (folder/'train_labels.npy').unlink()
    with pytest.raises(RuntimeError,match='Partial NPY output'):
        rotate_and_save_ranges_npy(str(x),str(y),str(tmp_path/'resume'),'train',ranges,seed=12)


def test_marker_scan_fails_closed(tmp_path):
    from src.analysis.log_checker import check_training_logs
    with pytest.raises(ValueError):check_training_logs(tmp_path)
    p=tmp_path/'train.txt';p.write_bytes(b'\xff')
    with pytest.raises(ValueError):check_training_logs(tmp_path)
    p.write_text('Training Done!');check_training_logs(tmp_path)


def test_family_count_unknown_and_model_declaration(tmp_path):
    from src.analysis.angular_csv import report
    p=tmp_path/'curves.csv'
    p.write_text('model,0,90,180\nVGG19-linearpolar,1,.5,1\n')
    assert report(p,90)[-1] is None
    p.write_text('model,aggregation,0,90,180\nVGG19-linearpolar,model,1,.5,1\n')
    with pytest.raises(ValueError):report(p,90)
    p.write_text('model,aggregation,0,90,180\nMNIST-vgg19-linearpolar_rotated-0,model,1,.5,1\n')
    assert report(p,90)[-1]==1


def test_resume_changed_seed_and_legacy_mixture_rejected(tmp_path):
    x=tmp_path/'x.npy'; y=tmp_path/'y.npy'
    np.save(x,np.arange(7*9*9,dtype=np.uint8).reshape(7,9,9)); np.save(y,np.arange(7))
    ranges=[(0,30),(30,60)]
    out=tmp_path/'out'
    rotate_and_save_ranges_npy(str(x),str(y),str(out),'train',ranges,seed=12)
    for path in (out/'rotated-30-60').glob('*.npy'):path.unlink()
    with pytest.raises(ValueError,match='provenance'):
        rotate_and_save_ranges_npy(str(x),str(y),str(out),'train',ranges,seed=13)
    (out/'rotated-0-30'/'train_generation.json').unlink()
    with pytest.raises(ValueError,match='unverified'):
        rotate_and_save_ranges_npy(str(x),str(y),str(out),'train',ranges,seed=12)


def test_canonical_dataset_aliases_join(tmp_path):
    _,test=make_panel(tmp_path,metadata_dataset='GTSRB-custom')
    test.write_text(test.read_text().replace("'GTSRB-custom'", "'GTSRB'"))
    snapshot=ingest(tmp_path)
    assert ma.export_panel(tmp_path/'audit.sqlite',snapshot,tmp_path/'report')['eligible']==1
