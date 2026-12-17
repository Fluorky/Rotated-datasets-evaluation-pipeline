"""Regression tests for the publication analysis integrity boundary."""
from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd
import pytest

from src.analysis import matrix_analyzer as ma
from src.analysis import rotation_metrics as rm
from src.analysis.confusion_validation import load_counts, validate_counts
from src.scripts import optuna_delta_quick as quick, optuna_delta_table as table
from src.scripts import optuna_vs_baseline_nonrot as nonrot
from src.scripts import regenerate_rotation_results as regen
from src.scripts import plot_acc_vs_delta_all_in_one as allplot
from src.scripts import plot_acc_vs_delta_2x2_family as panel2
from src.scripts import plot_acc_vs_delta_dual as dual
from src.scripts import plot_panel_acc_vs_delta as panel
from src.scripts import plot_acc_delta_gtsrb_rgb_vgg_vs_cyvgg as special
from src.scripts import plot_acc_vs_delta_vgg_vs_cyvgg_gtsrb_rgb as special2


@pytest.mark.parametrize('bad', [np.zeros((2,2)), np.empty((0,0)), np.array([[.4,.6],[.1,.9]]),
    np.array([[1,np.nan],[0,2]]), np.array([[1,np.inf],[0,2]]), np.array([[1,-1],[0,2]]),
    np.ones((2,2),dtype=complex), np.ones((2,2),dtype=bool), np.array([['1']]), np.ones((2,3))])
def test_invalid_raw_counts(bad):
    with pytest.raises(ValueError):
        validate_counts(bad)


def test_load_rejects_npz(tmp_path):
    p = tmp_path / 'x.npz'
    np.savez(p, cm=np.eye(2))
    with pytest.raises(ValueError,match='NPY'):
        load_counts(p)


def test_float_integer_counts_and_large_sum():
    assert np.array_equal(validate_counts(np.array([[3.,0.],[1.,2.]])), [[3,0],[1,2]])
    big = np.array([[2**62,0],[0,2**62]],dtype=np.int64)
    assert ma._micro_acc_from_cm(validate_counts(big)) == 1


@pytest.mark.parametrize('step',[0,-15,7,181,15.0,True])
def test_invalid_theta_step(step):
    with pytest.raises(ValueError,match='theta_step'):
        rm.angle_grid(step)


def test_complete_grid_metrics_and_no_imputation():
    x,y,metrics=rm.curve_from_pairs('rotated-120', [('rotated-120',.9),('rotated-210',.5),('rotated-300',.3)],90)
    assert x==[0,90,180] and y==[.9,.5,.3]
    assert metrics==pytest.approx((.55,.3,np.std(y)))
    x,y,metrics=rm.curve_from_pairs('rotated-120',[('rotated-120',.9)],90)
    assert y[0]==.9 and np.isnan(y[1:]).all() and np.isnan(metrics).all()
    assert np.isnan(rm.curve_metrics([0,60,180],[.9,.8,.7])).all()
    assert np.isnan(rm.curve_metrics([30,60],[.9,.8])).all()
    with pytest.raises(ValueError,match='Accuracy'):
        rm.curve_metrics([0,180],[1.1,.1])
    with pytest.raises(ValueError,match='Invalid accuracy'):
        rm.curve_from_pairs('rotated-120',[('rotated-120',1.1)])


def test_parser_known_historical_names_and_aliases():
    model='GTSRB-RGB-custom-cyresnet56-linearpolar_rotated-120'
    case='rotated-120_test_on_merged_datasets_merged_range_0_180'
    t,v=rm.rotation_names_for_eval(model,case)
    assert rm.delta_deg(t,v)==30
    assert rm.fixed_angle(t)==120 and rm.fixed_angle(v) is None
    assert rm.midpoint('merged_datasets_merged_fixed_30') is None
    assert rm.midpoint('merged_datasets_merged_fixed_30_plus_non_rotated')==0
    assert rm.midpoint('merged_datasets_merged_range_full_0_360')==180
    assert rm.canonical_scenario('merged_datasets/merged_fixed_30')==rm.canonical_scenario('merged_datasets_merged_fixed_30')
    with pytest.raises(ValueError,match='prefix mismatch'):
        rm.rotation_names_for_eval(model,'rotated-90_test_on_rotated-120')
    with pytest.raises(ValueError,match='Invalid scenario'):
        rm.rotation_names_for_eval(model,'rotated-120_test_on_rotated-999')
    with pytest.raises(ValueError,match='Split train/test'):
        rm.interval_from_token(case)
    with pytest.raises(ValueError,match='Invalid train/test'):
        rm.split_train_test_case('rotated-90_test_on_')
    with pytest.raises(ValueError,match='Invalid train/test'):
        rm.split_train_test_case('a_test_on_b_test_on_c')
    with pytest.raises(ValueError,match='prefix mismatch'):
        rm.curve_from_pairs('rotated-120',[('rotated-90_test_on_rotated-0',.7)])


def test_repo_scenario_configs_complete():
    root=Path(__file__).resolve().parents[1]/'configs'/'scenarios'
    for p in root.glob('*.json'):
        d=rm.load_scenario_config(p)
        assert len(d)==43
        assert all(len(v)==43 and set(v)==set(d) for v in d.values())


@pytest.mark.parametrize('config',[{}, {'rotated-90':[]}, {'rotated-90':['rotated-0']},
    {'rotated-90':['rotated-90','rotated-90']}, {'rotated-999':['rotated-999']},
    {'merged_range_180_360_plus_non_rotrotated':['merged_range_180_360_plus_non_rotrotated']}])
def test_reject_bad_config(config):
    with pytest.raises(ValueError):
        rm.validate_scenario_config(config)


def test_duplicate_json_keys(tmp_path):
    p=tmp_path/'config.json'
    p.write_text('{"rotated-90":["rotated-90"],"rotated-90":["rotated-90"]}')
    with pytest.raises(ValueError,match='Duplicate JSON key'):
        rm.load_scenario_config(p)


def test_optuna_common_parser_percent_and_missing_bins(tmp_path):
    p=tmp_path/'MNIST-cyresnet56-linearpolar.log'
    p.write_text('[TEST] rotated-0_test_on_rotated-0 loss=1.2 acc=0.9%\n')
    train, pairs = quick.parse_optuna_test_results(p)
    assert train=='rotated-0' and pairs=={'rotated-0':pytest.approx(.009)}
    assert table.parse_optuna_test_results(p)==(train,pairs)
    assert nonrot.parse_optuna_log(p)==(train,list(pairs.items()))
    x,y,a,w=table.acc_delta_curve_and_auc(train,pairs)
    assert y[0]==pytest.approx(.009) and np.isnan(y[1:]).all()
    assert np.isnan([a,w]).all()
    avg,a,w,n=nonrot.metrics_from_pairs(train,list(pairs.items()))
    assert avg==pytest.approx(.009) and n==1 and np.isnan([a,w]).all()
    # Full workflow, not only helper: CSV leaves undefined metrics empty.
    output,count=quick.compute_for_dataset('MNIST',tmp_path,tmp_path/'out')
    assert count==1
    with output.open(encoding="utf-8", newline="") as f:
        row=next(csv.DictReader(f))
    assert float(row['avg'])==pytest.approx(.009) and row['AUC_theta']=='' and row['worst']==''


@pytest.mark.parametrize('text',[ '[TEST] rotated-0_test_on_rotated-0 loss=1 acc=101%',
    '[TEST] rotated-0_test_on_rotated-0 loss=1 acc=90%\n[TEST] rotated-0_test_on_rotated-0 loss=1 acc=90%',
    '[TEST] rotated-0_test_on_rotated-0 loss=1 acc=90%\n[TEST] rotated-30_test_on_rotated-0 loss=1 acc=90%',
    '[TEST] malformed', '[TEST] rotated-0 loss=1 acc=.8'])
def test_bad_optuna_log_fails_closed(tmp_path,text):
    p=tmp_path/'bad.log';p.write_text(text)
    with pytest.raises(ValueError):
        rm.parse_optuna_test_results(p)


@pytest.mark.parametrize('loader',[allplot.load_curve_wide,panel2.load_curve_wide,dual.read_curve,panel.load_curve,special.load_delta_curve,special2.load_curve])
def test_plot_loaders_preserve_missing_values(tmp_path,loader):
    p=tmp_path/'curve.csv';p.write_text('model,d0,d60,d120,d180\nmodel,,0.8,,0.4\n')
    x,y,*_=loader(str(p)); assert list(x)==[0,60,120,180]
    np.testing.assert_allclose(np.asarray(y,float),[np.nan,.8,np.nan,.4],equal_nan=True)


def test_special_auc_does_not_extrapolate_or_fill():
    for fn in (special.auc_norm,special2.auc_theta_norm):
        assert np.isnan(fn(np.array([30,90]),np.array([.8,.7])))
        assert np.isnan(fn(np.array([0,90,180]),np.array([.8,np.nan,.7])))
        assert fn(np.array([0,90,180]),np.array([.8,.7,.6]))==pytest.approx(.7)


def write_cm(root,model,case,cm):
    p=root/model/case/'confusion_matrix.npy';p.parent.mkdir(parents=True,exist_ok=True);np.save(p,cm);return p


def eval_rows(db):
    with closing(sqlite3.connect(db)) as c, c:
        return c.execute('SELECT model,test_case,accuracy,dataset,metric FROM evaluations ORDER BY model,test_case,metric').fetchall()


def test_snapshot_validation_and_sql_rollback(tmp_path):
    root=tmp_path/'cm'; db=tmp_path/'eval.db';m='MNIST-rotated-0'
    a=write_cm(root,m,'rotated-0',[[9,1],[1,9]])
    b=write_cm(root,m,'rotated-90',[[7,3],[3,7]])
    ma.collect_and_store_results(str(root),str(db),'MNIST')
    ma.collect_and_store_results(str(root),str(db),'MNIST','macro')
    before=eval_rows(db)
    for bad in (tmp_path/'missing',tmp_path/'empty'):
        if bad.name=='empty': bad.mkdir()
        with pytest.raises(ValueError):
            ma.collect_and_store_results(str(bad),str(db),'MNIST',clear_dataset=True)
        assert eval_rows(db)==before
    np.save(b,np.zeros((2,2)))
    with pytest.raises(ValueError,match='Invalid confusion matrix'):
        ma.collect_and_store_results(str(root),str(db),'MNIST',clear_dataset=True)
    assert eval_rows(db)==before
    b.unlink() # intentional smaller snapshot
    np.save(a,[[8,2],[2,8]])
    with pytest.raises(ValueError,match="omits"):
        ma.collect_and_store_results(str(root),str(db),'MNIST')
    assert eval_rows(db)==before
    with closing(sqlite3.connect(db)) as c, c:
        c.execute("CREATE TRIGGER reject_insert BEFORE INSERT ON evaluations BEGIN SELECT RAISE(ABORT,'injected error'); END")
    with pytest.raises(sqlite3.IntegrityError,match='injected error'):
        ma.collect_and_store_results(str(root),str(db),'MNIST',clear_dataset=True)
    assert eval_rows(db)==before
    with closing(sqlite3.connect(db)) as c, c:
        c.execute('DROP TRIGGER reject_insert')
    ma.collect_and_store_results(str(root),str(db),'MNIST',clear_dataset=True)
    after=eval_rows(db)
    assert len(after)==3
    assert [r for r in after if r[-1]=='micro']==[(m,'rotated-0',.8,'MNIST','micro')]


def test_snapshot_rejects_conflicting_shapes_and_train_prefix(tmp_path):
    root=tmp_path/'cm';db=tmp_path/'eval.db';m='MNIST-custom-cyresnet56-linearpolar_rotated-120'
    write_cm(root,m,'rotated-120_test_on_rotated-120',np.eye(2))
    p=write_cm(root,m,'rotated-120_test_on_rotated-180',np.eye(3))
    with pytest.raises(ValueError,match='Inconsistent class counts'):
        ma.collect_and_store_results(str(root),str(db),'MNIST')
    assert not db.exists()
    p.unlink();write_cm(root,m,'rotated-90_test_on_rotated-180',np.eye(2))
    with pytest.raises(ValueError,match='prefix mismatch'):
        ma.collect_and_store_results(str(root),str(db),'MNIST')
    assert not db.exists()


def test_staged_export_preserves_previous_on_failure_and_removes_stale(tmp_path):
    target=tmp_path/'micro';target.mkdir();(target/'old.csv').write_text('old')
    with pytest.raises(RuntimeError):
        with ma._staged_export(target) as path:
            (Path(path)/'new.csv').write_text('partial');raise RuntimeError('failed')
    assert (target/'old.csv').read_text()=='old' and not (target/'new.csv').exists()
    with ma._staged_export(target) as path:
        (Path(path)/'new.csv').write_text('new')
    assert sorted(p.name for p in target.iterdir())==['new.csv']
    assert next(tmp_path.glob('micro.previous-*')).joinpath('old.csv').read_text()=='old'


def test_legacy_micro_fallback_is_not_macro(tmp_path):
    db=tmp_path/'old.db'
    with closing(sqlite3.connect(db)) as c, c:
        c.execute('CREATE TABLE evaluations(model TEXT,test_case TEXT,accuracy REAL)')
        c.execute("INSERT INTO evaluations VALUES('MNIST-rotated-0','rotated-0',.8)")
    assert ma._fetch_eval_rows(str(db),'MNIST','macro')==[]
    assert ma._fetch_eval_rows(str(db),'MNIST','micro')==[('MNIST-rotated-0',.8)]


def test_per_class_absolute_angle_270_has_distinct_bin(tmp_path,monkeypatch):
    root=tmp_path/'cm'; m='MNIST-rotated-0';write_cm(root,m,'rotated-180',[[9,1],[1,9]]);write_cm(root,m,'rotated-270',[[5,5],[5,5]])
    captured={}
    def capture(**kw): captured.update(kw)
    monkeypatch.setattr(ma,'_export_per_class_matrix',capture);monkeypatch.chdir(tmp_path)
    ma.export_per_class_vs_angle(str(root),'MNIST',90,False)
    assert captured['angle_bins']==[0,90,180,270]
    np.testing.assert_allclose(captured['mat'][0],[np.nan,np.nan,.9,.5],equal_nan=True)


def test_publication_regeneration_end_to_end(tmp_path,monkeypatch):
    root=tmp_path/'cm';out=tmp_path/'output'
    for f,p in sorted(regen.GROUPS):
        for a in regen.GRID:
            tr='dataset_mnist_non_rotated' if a==0 else f'rotated-{a}'
            model=f'MNIST-custom-{f}-{p}polar_{tr}'
            for b in regen.GRID:
                te='dataset_mnist_non_rotated' if b==0 else f'rotated-{b}'
                write_cm(root,model,f'{tr}_test_on_{te}',[[9,1],[1,9]] if f.startswith('Cy') else [[6,4],[4,6]])
    monkeypatch.setattr(regen,'plots',lambda *a,**k:None)
    monkeypatch.setattr(sys,'argv',['regen','--cm-root',str(root),'--dataset','MNIST','--out',str(out)])
    regen.main()
    df=pd.read_csv(out/'fixed30_family_metrics.csv')
    np.testing.assert_allclose(df.auc,[.9]*4+[.6]*4)
    assert (df.n_models==12).all()
    assert (out/'historical_midpoint_coverage.csv').exists()
    assert (out/'SUMMARY.txt').exists()
    with pytest.raises(ValueError,match='empty'):
        regen.main()


def test_optuna_table_reads_v5_family_csv_and_leaves_incomplete_auc_empty(tmp_path):
    p=tmp_path/'family.csv'; p.write_text('family,polar,auc,worst\nCyResNet56,linear,0.9,0.8\n')
    log=tmp_path/'MNIST-cyresnet56-linearpolar.log';log.write_text('[TEST] rotated-0_test_on_rotated-0 loss=1 acc=90%\n')
    assert quick.load_family_summary(p)[('cyresnet56','linearpolar')]=={'auc':.9,'worst':.8}
    assert table.load_family_baseline(p)[('cyresnet56','linearpolar')]=={'auc':.9,'worst':.8}
    output,count=table.build_table_for_dataset('MNIST',tmp_path,tmp_path/'out',p)
    assert count==1
    with output.open(encoding="utf-8", newline="") as f:
        row=next(csv.DictReader(f))
    assert row['AUC_theta']=='' and row['ΔAUC']=='' and float(row['base_auc'])==.9


def test_optuna_family_curve_uses_sorted_grid_and_no_fabricated_worst(tmp_path):
    p=tmp_path/'family_acc_vs_delta_CyResNet56-linear.csv'
    p.write_text('model,d180,d0,d90\nfamily,0.6,0.8,0.7\n')
    avg,auc,worst=quick.load_family_curve_baseline(tmp_path,'cyresnet56','linearpolar')
    assert avg is None and worst is None and auc==pytest.approx(.7)
    p.write_text('model,d180,d0,d90\nfamily,0.6,0.8,\n')
    assert quick.load_family_curve_baseline(tmp_path,'cyresnet56','linearpolar') is None
