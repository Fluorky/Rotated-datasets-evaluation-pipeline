"""Seeded generative contracts with independent mathematical oracles.

Each seed is reproducible and reported by pytest. No external generator required.
"""

from fractions import Fraction
import math
import random

import numpy as np
import pytest

from src.analysis.confusion_validation import validate_counts, load_counts
from src.analysis import matrix_domain as domain, matrix_rankings as ranks
from src.analysis.rotation_metrics import circular_delta, curve_metrics, angle_grid, curve_from_pairs
from src.analysis.epoch_metrics import accuracy
from src.analysis.efficiency import join, KEY
from src.analysis.inventory import require_complete


@pytest.mark.parametrize('seed', range(12))
def test_confusion_properties(seed):
    rng = np.random.default_rng(seed)
    for _ in range(24):
        n = int(rng.integers(2, 12))
        cm = rng.integers(0, 100, size=(n,n), dtype=np.int64)
        cm[0] = 0  # an unobserved class must remain missing
        cm[1,1] += 1
        validate_counts(cm)
        rows = cm.tolist()
        total = sum(map(sum, rows))
        diag = sum(row[i] for i,row in enumerate(rows))
        expected = [Fraction(row[i], sum(row)) if sum(row) else None for i,row in enumerate(rows)]
        recall = domain._per_class_acc_from_cm(cm)
        assert np.isnan(recall[0])
        for actual, ref in zip(recall, expected):
            if ref is None: assert np.isnan(actual)
            else: assert actual == pytest.approx(float(ref), abs=1e-14)
        observed = [x for x in expected if x is not None]
        micro = float(Fraction(diag,total)); macro = float(sum(observed)/len(observed))
        assert domain._micro_acc_from_cm(cm) == pytest.approx(micro, abs=1e-14)
        assert domain._macro_acc_from_cm(cm) == pytest.approx(macro, abs=1e-14)
        perm = rng.permutation(n)
        transformed = cm[np.ix_(perm,perm)] * int(rng.integers(1,100))
        assert domain._micro_acc_from_cm(transformed) == pytest.approx(micro)
        assert domain._macro_acc_from_cm(transformed) == pytest.approx(macro)
        np.testing.assert_allclose(domain._per_class_acc_from_cm(transformed), recall[perm], equal_nan=True)


@pytest.mark.parametrize('n', [2,3,10,43,50])
def test_extreme_confusions(n):
    cm = np.diag(np.arange(1,n+1))
    wrong = np.roll(cm,1,axis=1)
    for fn in (domain._micro_acc_from_cm, domain._macro_acc_from_cm):
        assert fn(cm)==1
        assert fn(wrong)==0
    assert math.isnan(domain._macro_acc_from_cm(np.zeros((n,n))))


@pytest.mark.parametrize('bad', [np.array([[1,-1],[0,2]]), np.array([[1,.5],[0,2]]),
    np.array([[1,np.nan],[0,2]]), np.array([[1,np.inf],[0,2]]), np.zeros((2,2)),
    np.ones((2,3)), np.array([1,2]), np.array([[1+0j]]), np.ones((0,0))])
def test_invalid_counts(bad):
    with pytest.raises(ValueError): validate_counts(bad)


def test_narrow_integer_counts_do_not_overflow(tmp_path):
    cm=np.full((50,50),255,dtype=np.uint8)
    path=tmp_path/'counts.npy';np.save(path,cm)
    np.testing.assert_array_equal(load_counts(path),cm)
    assert domain._micro_acc_from_cm(cm)==pytest.approx(1/50)
    archive=tmp_path/'archive.npz';np.savez(archive,cm=cm)
    with pytest.raises(ValueError,match='single NPY'):load_counts(archive)


@pytest.mark.parametrize('seed', range(6))
def test_circular_distance_properties(seed):
    rng=random.Random(seed)
    for _ in range(100):
        a,b,c=(rng.randint(-3600,3600) for _ in range(3))
        # Independent oracle: compare representatives on a wrapped line.
        expected=min(abs(a%360-(b%360+k*360)) for k in (-1,0,1))
        d=circular_delta(a,b)
        assert d==expected and 0<=d<=180
        assert circular_delta(b,a)==d
        assert circular_delta(a+360*7,b-360*3)==d
        assert circular_delta(a,c)<=d+circular_delta(b,c)
        assert circular_delta(a,a)==0
    assert circular_delta(None,0) is None


@pytest.mark.parametrize('step',[1,5,15,30,45,90,180])
def test_curve_properties(step):
    xs=angle_grid(step)
    rng=np.random.default_rng(step)
    for _ in range(10):
        ys=rng.integers(0,101,size=len(xs))/100
        auc,worst,sd=curve_metrics(xs,ys,step)
        # Uniform trapezoid with half weight on endpoints.
        ref=(sum(ys[1:-1])+(ys[0]+ys[-1])/2)/(len(xs)-1)
        assert auc==pytest.approx(ref,abs=1e-14)
        assert worst==min(ys)
        assert sd==pytest.approx(float(np.sqrt(np.mean((ys-np.mean(ys))**2))))
        assert worst-1e-14<=auc<=max(ys)+1e-14
        rev=curve_metrics(xs,ys[::-1],step)
        assert rev==pytest.approx((auc,worst,sd))
        missing=ys.copy();missing[0]=np.nan
        assert all(math.isnan(x) for x in curve_metrics(xs,missing,step))
    assert curve_metrics(xs,[.625]*len(xs),step)==pytest.approx((.625,.625,0))
    with pytest.raises(ValueError):curve_metrics(xs,[1.1]*len(xs),step)


def test_pairs_order_and_no_imputation():
    pairs=[(f'rotated-{i}',i/360) for i in range(0,360,30)]
    x,y,m=curve_from_pairs('rotated-0',pairs,30)
    xx,yy,mm=curve_from_pairs('rotated-0',list(reversed(pairs)),30)
    assert x==xx and y==yy and m==mm
    assert y[1]==pytest.approx(.5)  # 30 and 330 share the bin
    _,_,missing=curve_from_pairs('rotated-0',pairs[1:],30)
    assert all(math.isnan(v) for v in missing)
    with pytest.raises(ValueError,match='Duplicate'):curve_from_pairs('rotated-0',pairs+pairs[:1],30)


@pytest.mark.parametrize('seed',range(8))
def test_time_rankings_properties(seed):
    rng=random.Random(seed)
    data={f'm{i}':[rng.randrange(101)/100 for _ in range(13)] for i in range(8)}
    data.update(missing=[1.],zero=[1.],bad=[1.])
    times={f'm{i}':rng.randint(1,100) for i in range(8)}|{'zero':0.,'bad':float('nan')}
    for alpha in (0.,.3,1.):
        avg,balanced=ranks.time_aware_rankings(data,times,alpha)
        assert {r.model for r in avg}=={f'm{i}' for i in range(8)}
        for r in avg:
            assert r.avg_perf==pytest.approx(sum(data[r.model])/len(data[r.model])/times[r.model])
            assert r.min_scenario_perf==pytest.approx(min(data[r.model])/times[r.model])
        assert all(0<=r.score<=1 for r in balanced)
        reversed_data={k:list(reversed(v)) for k,v in reversed(list(data.items()))}
        assert ranks.time_aware_rankings(reversed_data,times,alpha)==(avg,balanced)
        assert ranks.balanced_efficiency(reversed_data,times,alpha)==ranks.balanced_efficiency(data,times,alpha)
        scaled={k:v*10 for k,v in times.items()}
        a2,b2=ranks.time_aware_rankings(data,scaled,alpha)
        assert [r.model for r in a2]==[r.model for r in avg]
        assert {r.model:r.avg_perf for r in a2}==pytest.approx({r.model:r.avg_perf/10 for r in avg})
        assert {r.model:r.score for r in b2}==pytest.approx({r.model:r.score for r in balanced})


def test_accuracy_units_and_counts():
    for n in range(101):
        assert accuracy(f'{n}/100 ({n}%)')==(n/100,n,100)
        assert accuracy(f'{n}%')==(n/100,None,None)
    for bad in ['100','-0.1','101%','1/0','4/3','1/2 (70%)','nan']:
        with pytest.raises(ValueError):accuracy(bad)


@pytest.mark.parametrize('field',KEY)
def test_join_never_crosses_identity(field):
    base=dict(zip(KEY,['MNIST','publication','micro','snapshot-a','m1','checkpoint-a']))
    q=base|{'avg':.8}; t=base|{'time_s':2.}
    rows,missing,extra=join([q],[t]); assert rows[0]['avg_perf']==pytest.approx(.4)
    assert not missing and not extra
    rows,missing,extra=join([q],[t|{field:'different'}])
    assert not rows and len(missing)==len(extra)==1
    with pytest.raises(ValueError):join([q,q],[t])


def test_inventory_requires_exact_multiset():
    pairs=[('m',str(i)) for i in range(20)]
    require_complete(reversed(pairs),set(pairs))
    for observed in (pairs[:-1],pairs+[pairs[0]],pairs[:-1]+[('m','extra')]):
        with pytest.raises(ValueError):require_complete(observed,set(pairs))


@pytest.mark.parametrize('fmt',['npy','ubyte'])
@pytest.mark.parametrize('seed',[0,17,101])
def test_merge_preserves_all_samples_and_labels(tmp_path,fmt,seed):
    from src.utils.handler import merge_npy_dirs, merge_ubyte_files, load_mnist_images
    from src.utils.dataset_artifacts import inspect_pair, output_pair
    from test_handler_data_ops import _write_idx_images, _write_idx_labels, _read_idx_count
    rng=np.random.default_rng(seed)
    sources=[tmp_path/f'source-{i}' for i in range(3)]
    expected={}
    for split in ('train','test'):
        xs=[];ys=[]
        for folder in sources:
            folder.mkdir(exist_ok=True)
            n=int(rng.integers(1,8));x=rng.integers(0,256,(n,5,7),dtype=np.uint8)
            y=rng.integers(0,10,n,dtype=np.uint8)
            a,b=output_pair(folder,split,fmt)
            if fmt=='npy':np.save(a,x);np.save(b,y)
            else:_write_idx_images(a,x);_write_idx_labels(b,y)
            xs.append(x);ys.append(y)
        expected[split]=(np.concatenate(xs),np.concatenate(ys))
    out=tmp_path/'merged'
    def merge():
        if fmt=='npy':merge_npy_dirs([str(p) for p in sources],str(out),['train','test'])
        else:merge_ubyte_files([str(p) for p in sources],str(out))
    merge()
    hashes={p.name:p.read_bytes() for p in out.iterdir() if p.is_file()}
    for split,(x,y) in expected.items():
        a,b=output_pair(out,split,fmt)
        assert inspect_pair(a,b,fmt).count==len(y)
        actual_x,actual_y=(np.load(a),np.load(b)) if fmt=='npy' else (load_mnist_images(str(a))[0],np.frombuffer(_read_idx_count(b,False)[2],dtype=np.uint8))
        np.testing.assert_array_equal(actual_x,x);np.testing.assert_array_equal(actual_y,y)
    merge()
    assert {p.name:p.read_bytes() for p in out.iterdir() if p.is_file()}==hashes


@pytest.mark.parametrize('lines,message',[
    (['configuration: {}','configuration: {}'],'Ambiguous training restart'),
    (['[Epoch 0] [Epoch 1] Train Loss: 1'],'Ambiguous epoch tags'),
    (['Train Loss: 1'],'Metric without epoch'),
    (['[Epoch 0] Train Loss: 1','[Epoch 2] Model saved at: x'],'Checkpoint references'),
    (['[Epoch 1] Train Loss: 1','[Epoch 0] Train Loss: 1'],'Ambiguous training restart'),
])
def test_epoch_parser_rejects_ambiguous_identity(lines,message):
    from src.analysis.epoch_metrics import parse_epoch_records
    with pytest.raises(ValueError,match=message):parse_epoch_records(lines)


def test_epoch_parser_non_strict_records_restart_error_and_unknown_start():
    from src.analysis.epoch_metrics import parse_epoch_records
    rows,_,error=parse_epoch_records(['configuration: {}','configuration: {}','[Epoch 5] Train Loss: 1','Epoch time: 2 s'],strict_metrics=False)
    assert len(rows)==1 and rows[0]['epoch']==5
    assert error=='ambiguous initial epoch, multiple configurations'
    assert accuracy('2/3')==(2/3,2,3)


@pytest.mark.parametrize('case',['scope','classes','empty','duplicate','bad_model','unknown_panel'])
def test_expected_inventory_rejects_invalid_definitions(tmp_path,case):
    import json
    from src.analysis.inventory import load_expected
    model='MNIST-vgg19-linearpolar_rotated-0'
    record={'classes':10,'models':{model:['rotated-0']}}
    spec={'schema':1,'panel':'publication','datasets':{'MNIST':record}}
    if case=='scope':spec['panel']='ryzen'
    elif case=='classes':record['classes']=True
    elif case=='empty':record['models']={}
    elif case=='duplicate':record['models'][model]=['rotated-0','ROTATED-0']
    elif case=='bad_model':record['models']={'MNIST-unknown-rotated-0':['rotated-0']}
    else:record['models'][model]='missing-panel'
    path=tmp_path/'expected.json';path.write_text(json.dumps(spec),encoding='utf8')
    with pytest.raises(ValueError):load_expected(path,'MNIST','publication')
