"""Regression tests for epoch identity, dataset provenance and safe generation."""
import json
from pathlib import Path
import random
import struct

import numpy as np
import pytest

from src.analysis.epoch_metrics import parse_training_lines
from src.analysis.log_ingestor import _parse_training
from src.utils import handler as h
from src.utils import dataset_artifacts as da
from src.pipelines.rotation_pipeline import rotate_angle_ranges


def idx(folder, split='train', count=2, shape=(5,5), value=1):
    folder.mkdir(parents=True,exist_ok=True)
    a,b=da.output_pair(folder,split,'ubyte')
    a.write_bytes(struct.pack('>IIII',2051,count,*shape)+bytes([value])*(count*shape[0]*shape[1]))
    b.write_bytes(struct.pack('>II',2049,count)+bytes([value])*count)
    return a,b


def npy(folder, split='train', count=2, shape=(5,5), value=1):
    folder.mkdir(parents=True,exist_ok=True)
    a,b=da.output_pair(folder,split,'npy')
    np.save(a,np.full((count,*shape),value,dtype=np.uint8));np.save(b,np.full(count,value,dtype=np.int64))
    return a,b


def test_shared_epoch_contract_and_delayed_validation():
    lines=['configuration: {}','[Epoch 0] Train Loss: 1','Epoch time: 2 s',
           '[Epoch 1] Train Loss: .8','[Epoch 0] Validation loss: .7, Accuracy: 2/3 (66.67%)',
           'Validation loss: .6, Accuracy: 3/4 (75%)','Epoch time: 3 sec']
    frame,_=parse_training_lines(lines);rows=_parse_training('MNIST_train.txt',lines)
    assert frame.val_acc.tolist()==[2/3,.75]
    assert [r['val_acc'] for r in rows]==frame.val_acc.tolist()
    assert rows[0]['accuracy']==66.67 and rows[1]['total_train_time']==5
    assert frame.acc.isna().all()


@pytest.mark.parametrize('bad',['Accuracy: 80%','[Epoch 1] Validation loss: .2',
                                'Validation loss: .2, Accuracy: 50%\nValidation accuracy: .6',
                                'Validation loss: inf','Validation accuracy: 3/2'])
def test_shared_parser_rejects_invalid_metrics(bad):
    lines=['configuration: {}','[Epoch 0] Train Loss: 1',*bad.splitlines(),'Epoch time: 2 s']
    for parse in (parse_training_lines,lambda x:_parse_training('MNIST_train.txt',x)):
        with pytest.raises(ValueError):parse(lines)


def test_timing_attached_to_wrong_epoch_is_invalid():
    rows=_parse_training('MNIST_train.txt',['configuration: {}','[Epoch 0] Train Loss: 1','[Epoch 1] Epoch time: 2 s'])
    assert rows[0]['total_train_time'] is None and rows[0]['timing_error']


@pytest.mark.parametrize('fmt',['npy','ubyte'])
def test_resume_preserves_full_range_rng_sequence(tmp_path,fmt):
    make=npy if fmt=='npy' else idx
    a,b=make(tmp_path/'input',shape=(7,7))
    # Nonconstant pixels, so different angles actually change the output.
    if fmt=='npy':np.save(a,np.arange(98,dtype=np.uint8).reshape(2,7,7))
    else:a.write_bytes(struct.pack('>IIII',2051,2,7,7)+np.arange(98,dtype=np.uint8).tobytes())
    ranges=[(0,30),(30,60),(60,90)]
    def run(out,seed=12):
        if fmt=='npy':h.rotate_and_save_ranges_npy(str(a),str(b),str(out),'train',ranges,seed=seed)
        else:h.rotate_and_save_ranges(str(a),str(out),ranges,'train',seed=seed)
    clean=tmp_path/'clean';resumed=tmp_path/'resume';run(clean);run(resumed)
    for p in da.output_pair(resumed/'rotated-30-60','train',fmt):p.unlink()
    with pytest.raises(ValueError,match='provenance'):run(resumed,seed=13)
    run(resumed)
    for p in clean.rglob('*'):
        if p.is_file():assert p.read_bytes()==(resumed/p.relative_to(clean)).read_bytes(),p


@pytest.mark.parametrize('kind',['magic','truncated','count','geometry'])
def test_idx_merge_validates_all_sources_before_output(tmp_path,kind):
    good=tmp_path/'good';bad=tmp_path/'bad'
    for folder in (good,bad):
        idx(folder);idx(folder,'test')
    a,b=da.output_pair(bad,'test','ubyte')
    if kind=='magic':a.write_bytes(struct.pack('>IIII',999,2,5,5)+bytes(50))
    elif kind=='truncated':a.write_bytes(a.read_bytes()[:-1])
    elif kind=='count':b.write_bytes(struct.pack('>II',2049,1)+b'\x01')
    else:idx(bad,'test',shape=(4,4))
    out=tmp_path/'out'
    with pytest.raises(ValueError):h.merge_ubyte_files([str(good),str(bad)],str(out))
    assert not out.exists()


@pytest.mark.parametrize('kind',['shape','label_count','dtype','duplicate','missing'])
def test_npy_merge_invalid_second_source(tmp_path,kind):
    a,b=tmp_path/'a',tmp_path/'b';npy(a);x,y=npy(b)
    inputs=[str(a),str(b)]
    if kind=='shape':np.save(x,np.zeros((2,6,6),dtype=np.uint8))
    elif kind=='label_count':np.save(y,np.array([1]))
    elif kind=='dtype':np.save(x,np.zeros((2,5,5),dtype=np.float32))
    elif kind=='duplicate':inputs=[str(a),str(a)]
    else:y.unlink()
    out=tmp_path/'out'
    with pytest.raises((ValueError,FileNotFoundError)):h.merge_npy_dirs(inputs,str(out),['train'])
    assert not out.exists()


@pytest.mark.parametrize('fmt',['npy','ubyte'])
def test_streamed_merge_preserves_order_and_rejects_changed_sources(tmp_path,fmt):
    make=npy if fmt=='npy' else idx
    a,b=tmp_path/'a',tmp_path/'b';out=tmp_path/'out'
    for split in ('train','test'):make(a,split,count=2,value=4);make(b,split,count=3,value=7)
    def run():
        if fmt=='npy':h.merge_npy_dirs([str(a),str(b)],str(out),['train','test'])
        else:h.merge_ubyte_files([str(a),str(b)],str(out))
    run();x,y=da.output_pair(out,'train',fmt)
    labels=np.load(y).tolist() if fmt=='npy' else list(y.read_bytes()[8:])
    assert labels==[4,4,7,7,7]
    assert da.pair_state(out,'train',fmt)=='verified'
    run()
    make(a,'train',count=2,value=5)
    with pytest.raises(ValueError,match='provenance'):run()


def test_fixed_rotation_grayscale_width_three_is_not_color(tmp_path):
    a,b=npy(tmp_path/'input',shape=(5,3))
    out=tmp_path/'out'
    h.rotate_and_save_fixed_angle_npy(str(a),str(b),str(out),'train',0)
    assert np.load(out/'train_images.npy').shape==(2,5,3)


def test_pair_publication_rolls_back_writer_failure(tmp_path):
    a,b=npy(tmp_path/'input');out=tmp_path/'out';h.rotate_and_save_fixed_angle_npy(str(a),str(b),str(out),'train',0)
    before={p.name:p.read_bytes() for p in out.iterdir()}
    evidence=da.Evidence([da.inspect_pair(a,b,'npy')]);contract=evidence.contract('fixed',angle=90)
    def writer(x,y):
        np.save(x,np.zeros((2,5,5),dtype=np.uint8));raise OSError('simulated disk failure')
    with pytest.raises(OSError):da.publish_pair(out,'train','npy',evidence,contract,writer,overwrite=True)
    assert {p.name:p.read_bytes() for p in out.iterdir()}==before
    da.lock_path(out,'train').touch()
    with pytest.raises(RuntimeError,match='interrupted'):h.rotate_and_save_fixed_angle_npy(str(a),str(b),str(out),'train',0,overwrite=True)


def test_merge_rejects_corrupted_managed_source(tmp_path):
    a,b=npy(tmp_path/'input');out=tmp_path/'managed'
    h.rotate_and_save_fixed_angle_npy(str(a),str(b),str(out),'train',0)
    np.save(out/'train_labels.npy',np.array([9,9],dtype=np.int64))
    with pytest.raises(ValueError,match='Source integrity'):h.merge_npy_dirs([str(out)],str(tmp_path/'merge'),['train'])


def test_pipeline_resumes_verified_ranges(tmp_path):
    idx(tmp_path/'dataset',shape=(7,7));ranges=[(0,30),(30,60)]
    def run():rotate_angle_ranges(tmp_path,'dataset',ranges,['train'],seed=42)
    run();a,b=da.output_pair(tmp_path/'rotated-30-60','train','ubyte');original=a.read_bytes();a.unlink();b.unlink()
    run();assert a.read_bytes()==original


def test_range_legacy_mixture_fails_closed(tmp_path):
    a,b=npy(tmp_path/'input');base=tmp_path/'out';npy(base/'rotated-0-30')
    with pytest.raises(ValueError,match='unverified'):
        h.rotate_and_save_ranges_npy(str(a),str(b),str(base),'train',[(0,30),(30,60)])
    assert not (base/'rotated-30-60').exists()


def test_failed_final_replace_restores_previous_pair(tmp_path,monkeypatch):
    a,b=npy(tmp_path/'input');out=tmp_path/'out'
    h.rotate_and_save_fixed_angle_npy(str(a),str(b),str(out),'train',0)
    before={p.name:p.read_bytes() for p in out.iterdir()}
    original=Path.replace
    failed=False
    def replace(src,dest):
        nonlocal failed
        if not failed and Path(dest)==out/'train_labels.npy' and src.parent.name.startswith('.train-stage-'):
            failed=True
            raise OSError('simulated replacement failure')
        return original(src,dest)
    monkeypatch.setattr(Path,'replace',replace)
    with pytest.raises(OSError):h.rotate_and_save_fixed_angle_npy(str(a),str(b),str(out),'train',90,overwrite=True)
    assert failed and {p.name:p.read_bytes() for p in out.iterdir()}==before


def test_scenario_discovery_never_silently_ignores_partial_dataset(tmp_path):
    base=tmp_path/'dataset_mnist_non_rotated';idx(base);idx(base,'test')
    idx(tmp_path/'rotated-30')
    output=tmp_path/'scenarios.json';output.write_text('old')
    with pytest.raises(ValueError,match='Incomplete'):h.generate_train_test_scenarios(str(tmp_path),str(output))
    assert output.read_text()=='old'


def test_ambiguous_test_aliases_are_rejected(tmp_path):
    idx(tmp_path,'test');idx(tmp_path,'train')
    a,b=da.output_pair(tmp_path,'test','ubyte')
    (tmp_path/'t10k-images-idx3-ubyte').write_bytes(a.read_bytes())
    (tmp_path/'t10k-labels-idx1-ubyte').write_bytes(b.read_bytes())
    with pytest.raises(ValueError,match='ambiguous'):da.idx_source(tmp_path,'test')


def test_verified_fixed_output_checks_requested_angle(tmp_path):
    a,b=npy(tmp_path/'input');out=tmp_path/'out'
    h.rotate_and_save_fixed_angle_npy(str(a),str(b),str(out),'train',0)
    with pytest.raises(ValueError,match='provenance'):
        h.rotate_and_save_fixed_angle_npy(str(a),str(b),str(out),'train',90)
