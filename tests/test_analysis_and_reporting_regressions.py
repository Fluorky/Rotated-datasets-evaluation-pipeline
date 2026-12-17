import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis import learning_curves, optuna_analyzer, rotation_metrics as rm


@pytest.mark.parametrize('module', [learning_curves, optuna_analyzer])
def test_mnist(tmp_path, module):
    p = tmp_path/'log.txt'
    p.write_text("Train data: 54000 samples\n[Epoch 0] Train Loss: 0.983098\n"
                 "[Epoch 1] Train Loss: .55\n[Epoch 0] Validation loss: 0.5431, Accuracy: 5004/6000 (83.40%)\n"
                 "[Epoch 1] Validation accuracy: 1%\n")
    df,_ = module.parse_training_log(p)
    assert df.loss.tolist() == [.983098,.55]
    assert df.acc.isna().all()
    assert df.val_acc.tolist() == [.834,.01]
    assert df.val_correct[0] == 5004 and df.val_total[0] == 6000


@pytest.mark.parametrize('v', ['1%', '1/100 (1.00%)', '0.01'])
def test_fraction(v):
    from src.analysis.epoch_metrics import accuracy
    assert accuracy(v)[0] == .01


@pytest.mark.parametrize('v', ['2/1', '1/0', '1/2 (51%)', '1/2 (50.01%)','101%', '1.2','nan'])
def test_invalid(v):
    from src.analysis.epoch_metrics import accuracy
    with pytest.raises(ValueError):
        accuracy(v)


@pytest.mark.parametrize('v', ['Train Loss: .1','Train Loss: .2','Accuracy: 1/100\n[Epoch 0] Accuracy: 1/99'])
def test_duplicate(tmp_path, v):
    p = tmp_path/'log.txt'
    p.write_text('[Epoch 0] Train Loss: .1\n[Epoch 0] '+v)
    with pytest.raises(ValueError):
        learning_curves.parse_training_log(p)


def test_geometry():
    from src.analysis.geometry import delta_stats
    df=pd.DataFrame([[.3,.8,.2],[.4,.1,.7]],index=['rotated-330','merged_fixed_30'],
                    columns=['rotated-0','rotated-330','rotated-30-60'])
    assert delta_stats(df).equals(delta_stats(df.iloc[::-1,::-1]))
    assert delta_stats(df).loc[30,'accuracy']==.3
    assert delta_stats(df)['count'].sum()==2
    for bad in [df.set_axis(['rotated-0']*2),df*math.nan]:
        with pytest.raises(ValueError):
            delta_stats(bad)


def test_declared_grid():
    assert np.isnan(rm.curve_metrics([0,180],[.1,.9],step=15)).all()
    assert rm.curve_metrics([0,180],[.1,.9],step=180)[0]==.5
    for step in (1,5,10,15,30,45,60,90,180):
        x=rm.angle_grid(step)
        for i in range(len(x)):
            assert np.isnan(rm.curve_metrics(x[:i]+x[i+1:],[.7]*(len(x)-1),step=step)).all()
    for a in range(0,361,5):
        assert rm.midpoint(rm.validate_scenario(f'rotated-{a}'))==a%360
        for b in range(0,361,15):
            assert rm.circular_delta(a,b)==rm.circular_delta(b+360,a)<=180


def test_family_grid():
    from src.analysis.angular_csv import aggregate
    for values in [[[1,0,1],[0,1,0]],[[0,1,0],[1,0,1]]]:
        y,metrics,n=aggregate(values,90)
        assert n==2 and min(y)==.5 and metrics[1]==0
    y,metrics,n=aggregate([[1,np.nan,1],[np.nan,1,0]],90)
    assert n==0 and np.isnan(y).all() and np.isnan(metrics).all()


@pytest.mark.parametrize('arch',['vgg19','resnet56'])
def test_identity(arch):
    from src.analysis.comparisons import identity
    for a in (arch,'cy'+arch):
        assert identity(a+'-log-polar')==(a,'logpolar')
        assert identity(a+'-linearpolar')==(a,'linearpolar')
    for labels in [(arch,'cy'+arch),('cy'+arch,arch)]:
        with pytest.raises(ValueError):
            identity(*labels)


def test_optuna_panels():
    from src.analysis.comparisons import paired
    with pytest.raises(ValueError):
        paired('rotated-0',{'rotated-30':.3},'rotated-0',{'rotated-330':.4})
    with pytest.raises(ValueError):
        paired('rotated-90',{'rotated-30':.3},'rotated-0',{'rotated-30':.4})


def test_long_and_wide(tmp_path):
    from src.analysis.angular_csv import report, display
    p=tmp_path/'a.csv'
    for text in ['model,aggregation,d0,d180\nMNIST-vgg19-logpolar_rotated-0,model,1,1\n','model,aggregation,delta,accuracy\nMNIST-vgg19-logpolar_rotated-0,model,180,1\nMNIST-vgg19-logpolar_rotated-0,model,0,1\n']:
        p.write_text(text)
        assert np.isnan(display(p,90)[1][1])
        assert report(p,90)[-1]==0
        assert report(p,180)[2]==1
    p.write_text('model,aggregation,d0,d90,d180\nMNIST-vgg19-logpolar_rotated-0,model,1,,1\nMNIST-vgg19-logpolar_rotated-30,model,,1,\n')
    assert report(p,90)[-1]==0
    p.write_text('model,aggregation,d0,d90,d180\nMNIST-vgg19-logpolar_rotated-0,model,1,0,1\nMNIST-vgg19-logpolar_rotated-30,model,0,1,0\n')
    assert report(p,90)[3]==0
    for text in ['model,d0,d0\na,1,1','delta,acc\n0,1\n0,1','model,d0\na,1\na,1']:
        p.write_text(text)
        with pytest.raises(ValueError):
            display(p,15)


def test_split_identity_and_missing():
    from src.scripts.plot_delta_log_minus_linear import find_variant,difference
    for arch in ['VGG19','ResNet56']:
        rows=[dict(family='Cy'+arch+'-linear',avg='.1'),
              dict(arch=arch,polar='linear-polar',avg='.8',median_mean='.7')]
        for records in [rows,rows[::-1]]:
            assert find_variant(records,arch,'linear')[1]['avg']==.8
        with pytest.raises(ValueError):
            find_variant(rows+rows,arch,'linear')
        assert find_variant([dict(family=arch+'-linear',median_mean='.7')],arch,'linear')[1]['avg'] is None
    assert difference(None,1) is None and difference(1,None) is None


def test_family_comparison_and_conflict(tmp_path):
    from src.analysis.comparisons import write_comparisons
    log=tmp_path/'MNIST-vgg19-linearpolar.log'
    log.write_text('[TEST] rotated-0_test_on_rotated-0 loss=1 acc=1/100 (1%)')
    summary=tmp_path/'summary.csv'
    summary.write_text('family,avg_mean,median_mean\nVGG19-linear,.8,.2\n')
    file,_=write_comparisons('MNIST',tmp_path,tmp_path/'out',summary)
    with file.open(encoding='utf8') as f:
        row=next(csv.DictReader(f))
    assert row['comparison']=='descriptive_family_legacy/unverified'
    assert float(row['avg'])==.01 and float(row['base_avg'])==.8 and row['Δavg']==''
    log.write_text('[TEST] cyvgg19-linearpolar_rotated-0_test_on_rotated-0 loss=1 acc=.8')
    with pytest.raises(ValueError):
        write_comparisons('MNIST',tmp_path,tmp_path/'out',summary)


def test_pinned_comparison(tmp_path):
    from src.analysis.comparisons import compare_run
    from src.utils.db_handler import store_snapshot
    import hashlib,json
    db=tmp_path/'test.db'
    model='MNIST-vgg19-linearpolar_rotated-0'
    rows=[(model,'rotated-0_test_on_rotated-0',.7,None)]
    store_snapshot(db,('MNIST','publication','micro'),'s',dict(quality=rows,epochs=[],runs=[],sources=[]))
    log=tmp_path/'MNIST-vgg19-linearpolar.log'
    log.write_text('[TEST] rotated-0_test_on_rotated-0 loss=1 acc=.8')
    assert compare_run(log,'MNIST',15,db,'s')[0]=='legacy/unverified'
    meta=dict(dataset='MNIST',metric='micro',arch='vgg19',transform='linearpolar',step=15,
              protocol='historical_midpoint',aggregation='scenario_mean',baseline_snapshot='s',
              sha256=hashlib.sha256(log.read_bytes()).hexdigest())
    log.with_suffix('.protocol.json').write_text(json.dumps(meta))
    status,base,name=compare_run(log,'MNIST',15,db,'s')
    assert status=='paired_scenarios' and base['avg']==.7 and name==model
    for key in meta:
        log.with_suffix('.protocol.json').write_text(json.dumps(dict(meta,**{key:'wrong'})))
        with pytest.raises(ValueError):
            compare_run(log,'MNIST',15,db,'s')


def test_export_and_dimensions(tmp_path):
    from src.analysis.geometry import load_matrix
    from src.scripts.heatmaps_and_plots_generator import generate
    p=tmp_path/'matrix.csv'
    p.write_text(',rotated-330,rotated-0\nrotated-0,.75,.9\n')
    generate(p,tmp_path/'out')
    assert (tmp_path/'out'/'scenarios.png').stat().st_size>1000
    assert pd.read_csv(tmp_path/'out'/'fixed_pair_delta.csv').delta.tolist()==[0,30]
    for content in [',rotated-0,rotated-0\nrotated-0,1,1',',rotated-0\nrotated-0,1,1']:
        p.write_text(content)
        with pytest.raises(ValueError):
            load_matrix(p)


def test_learning_matrix_counts(tmp_path):
    from src.analysis.learning_matrix import process_dataset
    d=tmp_path/'json_MNIST'/'test'
    d.mkdir(parents=True)
    (d/'MNIST-vgg19-logpolar_rotated-330_test_on_rotated-0.txt').write_text(
        'Other (50%)\nTest loss: .7, Accuracy: 2/3 (66.67%)')
    process_dataset('MNIST',tmp_path,tmp_path/'out')
    folder=tmp_path/'out'/'MNIST'
    row=pd.read_csv(folder/'counts_vgg19_logpolar.csv').iloc[0]
    assert row.correct==2 and row.total==3 and row.accuracy==pytest.approx(2/3)
    df=pd.read_csv(folder/'accuracy_matrix_vgg19_logpolar.csv',index_col=0)
    assert df.loc['rotated-330','rotated-0']==pytest.approx(2/3)


def test_plot_exports_fraction(tmp_path):
    p=tmp_path/'mnist.txt'
    p.write_text('[Epoch 0] Train Loss: .983098\n[Epoch 0] Validation loss: .5431, Accuracy: 5004/6000 (83.40%)')
    frame,_=learning_curves.parse_training_log(p)
    learning_curves._plot_combined(frame,'MNIST',tmp_path/'curve.png')
    row=pd.read_csv(tmp_path/'curve.csv').iloc[0]
    assert row.val_acc==.834 and pd.isna(row.acc)
    assert (tmp_path/'curve.png').stat().st_size>1000


def test_identity_plot_consumers():
    from src.scripts.plot_auc_theta_ranking import shorten_label
    from src.scripts.plot_avgperf_bar import detect_family
    from src.scripts.family_leaders_cy_vs_cnn import split_cy_vs_cnn
    from src.analysis.comparisons import identity
    assert shorten_label('MNIST-CyVGG19-linearpolar_rotated-0') == ('CyVGG19-linear',True)
    assert identity('notvgg19-linearpolar')[0] is None
    assert detect_family('LEGO-cyresnet56-logpolar_rotated-0')=='CyResNet'
    rows=[{'family':'CyVGG19-linear'},{'family':'VGG19-linear'}]
    assert split_cy_vs_cnn(rows)==split_cy_vs_cnn(rows[::-1])
    with pytest.raises(ValueError):
        split_cy_vs_cnn(rows*2)


def test_optuna_export(tmp_path):
    p=tmp_path/'MNIST-vgg19-logpolar.log'
    p.write_text('[Epoch 1] Train loss: .7, accuracy: 1/100 (1%)\n'
                 '[Epoch 1] Validation loss: .3, accuracy: .5\n'
                 '[TEST] rotated-0_test_on_rotated-30 loss=1 acc=1%')
    out=tmp_path/'out'
    optuna_analyzer.generate_optuna_learning_curves('MNIST',tmp_path,out)
    optuna_analyzer.generate_optuna_heatmaps('MNIST',tmp_path,out)
    frame=pd.read_csv(next(out.rglob('*_combined.csv')))
    assert frame.acc[0]==.01 and frame.val_acc[0]==.5
    assert pd.read_csv(next(out.rglob('*_accuracy.csv')))['rotated-30'][0]==.01


@pytest.mark.parametrize('size',[42,43])
def test_panel_permutation(size):
    from src.analysis.geometry import delta_stats
    labels=[f'rotated-{i}' for i in range(size)]
    df=pd.DataFrame(np.random.default_rng(42).random((size,size)),index=labels,columns=labels)
    assert delta_stats(df).equals(delta_stats(df.iloc[::-1,::-1]))


def test_family_legacy_and_cache(tmp_path):
    from src.analysis.comparisons import family_summary
    from src.analysis.angular_csv import family_file
    p=tmp_path/'legacy.csv'
    p.write_text('family,avg_mean,median_mean,auc_theta_mean,acc_worst_mean\nVGG19-log,.7,.5,.75,.3\n')
    assert family_summary(p)[('vgg19','logpolar')]==dict(avg=.7,auc=.75,worst=.3)
    p.write_text('family,polar,avg,metric\nVGG19,log,.7,macro\n')
    with pytest.raises(ValueError):
        family_summary(p)
    for act in ['log','logpolar']:
        (tmp_path/f'family_acc_vs_delta_VGG19-{act}.csv').touch()
    with pytest.raises(ValueError):
        family_file(tmp_path,'VGG19','log')


def test_mixed_models_and_legacy_family(tmp_path):
    from src.analysis.angular_csv import report
    p=tmp_path/'family_acc_vs_delta_VGG19-log.csv'
    p.write_text('family,d0,d90,d180\nVGG19-log,1,.5,1\n')
    assert report(p,90)[2]==.75 and math.isnan(report(p,90)[3])
    p.write_text('family,d0,d90,d180\nCyVGG19-log,1,.5,1\n')
    with pytest.raises(ValueError):
        report(p,90)
    p.write_text('model,d0,d90,d180\nCyVGG19-logpolar_rotated-0,1,.5,1\nVGG19-logpolar_rotated-0,.5,1,.5\n')
    with pytest.raises(ValueError):
        report(p,90)
