"""Exercise rendering and filesystem failure paths with meaningful assertions."""
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from PIL import Image

from src.analysis import family_aggregator as family, learning_curves as learning
from src.analysis.matrix_io import _staged_export, tee_to_file
from src.scripts import plot_avgperf_bar as bars, plot_perf_vs_time_scatter_multi as scatter
from src.analysis.log_ingestor import ingest_panel
from src.analysis.matrix_reporting import export_panel
from test_publication_integration import make_panel


@pytest.fixture
def ranking(tmp_path):
    root=tmp_path/'raw';spec=make_panel(root,full=False)
    db=tmp_path/'panel.sqlite';snapshot=ingest_panel(root,db,'MNIST','publication','micro',expected_panel=spec)
    report=tmp_path/'ranking';export_panel(db,snapshot,report)
    return report


@pytest.mark.parametrize('horizontal',[True,False])
def test_bar_plot_uses_verified_data(ranking,tmp_path,horizontal):
    rows,robust=bars.load_rows(str(ranking/'ranking_timeaware_avgperf.csv'))
    assert robust and len(rows)==1 and rows[0]['avg_perf']==pytest.approx(.375)
    output=tmp_path/'plots'/'bars.png'
    with plt.rc_context():
        bars.plot_avgperf(str(ranking/'ranking_timeaware_avgperf.csv'),str(output),horizontal=horizontal,
                          title='Synthetic verified data',dpi=60,figsize_w=5,figsize_h=4,strip_prefix='MNIST-')
    with Image.open(output) as img:
        assert img.width>100 and img.height>100
    assert plt.get_fignums()==[]
    with pytest.raises(ValueError):bars.load_rows(str(ranking/'ranking_quality.csv'))
    p=ranking/'ranking_timeaware_avgperf.csv';p.write_bytes(p.read_bytes()+b'\n')
    with pytest.raises(ValueError):bars.load_rows(str(p))


def test_scatter_selection_and_rendering(tmp_path,monkeypatch):
    points=[('MNIST-vgg19-linearpolar_rotated-0',.7,.02,'VGG19'),
            ('MNIST-vgg19-logpolar_rotated-0',.71,.021,'VGG19'),
            ('MNIST-cyvgg19-linearpolar_rotated-0',.9,.05,'CyVGG19')]
    counts=Counter(p[3] for p in points)
    assert scatter.select_labels_per_family(points)==[1,2]
    assert scatter.select_labels_grid([])==[]
    assert set(scatter.select_labels_grid(points,ncols=1,nrows=1))=={2}
    assert scatter.filter_min_distance(points,[0,1,2],min_dx=.02,min_dy=.01)==[0,2]
    monkeypatch.setattr(family,'REPEL_ITERS',2)
    monkeypatch.setattr(family,'LABEL_ALL',True)
    out=tmp_path/'family.png';family.plot_scatter(points,counts,'MNIST','micro',str(out))
    assert out.stat().st_size>1000
    for strategy in ('per_family','grid','all','none'):
        out=tmp_path/f'{strategy}.png'
        scatter.plot_scatter(points,counts,'MNIST','micro',str(out),label_strategy=strategy)
        assert out.stat().st_size>1000
    assert plt.get_fignums()==[]


def test_learning_curves_export_observed_metrics(tmp_path):
    root=tmp_path/'raw';make_panel(root,full=False)
    target=tmp_path/'plots';learning.generate_learning_curves('MNIST',root,target)
    csvs=list(target.rglob('*.csv'));pngs=list(target.rglob('*.png'))
    assert len(csvs)==len(pngs)==1
    frame=pd.read_csv(csvs[0]);assert frame.epoch.tolist()==[0]
    assert frame.loss.tolist()==[1.] and frame.val_loss.tolist()==[.3]
    assert frame.acc.isna().all() and frame.val_acc.tolist()==[.75]
    assert pngs[0].stat().st_size>1000 and not plt.get_fignums()


def test_learning_curves_empty_and_wrong_dataset(tmp_path):
    root=tmp_path/'raw';target=tmp_path/'plots';learning.generate_learning_curves('MNIST',root,target)
    assert not list(target.rglob('*.png'))
    train=root/'json_MNIST'/'train';train.mkdir(parents=True)
    learning.generate_learning_curves('MNIST',root,target)
    (train/'unrecognized.txt').write_text('nothing')
    learning.generate_learning_curves('MNIST',root,target)
    (train/'LEGO-vgg19-linearpolar_rotated-0.txt').write_text('nothing')
    with pytest.raises(ValueError,match='Unexpected run dataset'):
        learning.generate_learning_curves('MNIST',root,target)
    assert not list(target.rglob('*.png'))


def test_staged_export_rolls_back_after_rename_failure(tmp_path,monkeypatch):
    out=tmp_path/'report';out.mkdir();(out/'old.txt').write_text('old')
    rename=Path.rename
    def fail_stage(self,target):
        if self.name.startswith('.report-'):raise OSError('injected rename failure')
        return rename(self,target)
    monkeypatch.setattr(Path,'rename',fail_stage)
    with pytest.raises(OSError,match='injected'):
        with _staged_export(out) as stage:(Path(stage)/'new.txt').write_text('new')
    assert (out/'old.txt').read_text()=='old' and not (out/'new.txt').exists()
    assert not list(tmp_path.glob('.report-*'))


def test_tee_restores_stdout_after_exception(tmp_path,capsys):
    target=tmp_path/'log'/'run.log'
    with pytest.raises(RuntimeError):
        with tee_to_file(str(target)):
            print('recorded',flush=True)
            raise RuntimeError('injected')
    print('outside')
    assert target.read_text()=='recorded\n'
    assert capsys.readouterr().out=='recorded\noutside\n'


def test_forensic_legacy_delta_is_distinguished_from_corrected(tmp_path,monkeypatch):
    """The forensic tool intentionally exposes the old parser error, not a new protocol."""
    import sys
    import numpy as np
    from src.scripts import forensic_rotation_audit as audit
    root=tmp_path/'matrices';model='MNIST-cyvgg19-linearpolar_rotated-0'
    for angle,cm in [(0,[[2,0],[0,2]]),(90,[[1,1],[1,1]]),(180,[[0,2],[2,0]])]:
        path=root/model/f'rotated-0_test_on_rotated-{angle}'/'confusion_matrix.npy'
        path.parent.mkdir(parents=True);np.save(path,np.asarray(cm))
    bad=root/model/'rotated-0_test_on_rotated-30'/'confusion_matrix.npy'
    bad.parent.mkdir(parents=True);np.save(bad,np.array([[1,-1],[0,1]]))
    out=tmp_path/'audit'
    monkeypatch.setattr(sys,'argv',['audit','--cm-root',str(root),'--out',str(out),'--theta-step','90'])
    audit.main()
    pairs=pd.read_csv(out/'raw_pairs.csv').sort_values('strict_fixed_delta')
    assert pairs.old_delta.tolist()==[0,0,0]
    assert pairs.corrected_midpoint_delta.tolist()==[0,90,180]
    assert pairs.accuracy.tolist()==[1,.5,0]
    assert len(pd.read_csv(out/'errors.csv'))==1
    auc=pd.read_csv(out/'family_auc_strict_fixed.csv').iloc[0]
    assert auc.auc_over_observed_span==pytest.approx(.5) and auc.n_pairs==3
    assert 'errors: 1' in (out/'SUMMARY.txt').read_text(encoding='utf8')


def test_angular_panel_display_does_not_fill_missing_values(tmp_path):
    from src.scripts import plot_panel_acc_vs_delta as panel
    from src.analysis.angular_csv import display, aggregate
    import numpy as np
    xs=list(range(0,181,15));values=[.8]*len(xs);values[3]=np.nan
    rows=pd.DataFrame({'delta':xs,'accuracy':values})
    files=[]
    for label in ('VGG19-linear','CyVGG19-linear'):
        f=tmp_path/f'family_acc_vs_delta_{label}.csv';rows.to_csv(f,index=False);files.append(f)
    x,y=display(files[0],15);assert x.tolist()==xs and np.isnan(y[3])
    curve,metrics,count=aggregate([values],15)
    assert np.isnan(curve).all() and all(np.isnan(m) for m in metrics) and count==0
    with pytest.raises(ValueError):panel.plot_panel([],str(tmp_path/'bad.png'))
    pairs=[dict(title=d,base_csv=str(files[0]),cy_csv=str(files[1])) for d in ('MNIST','GTSRB','GTSRB_RGB','LEGO')]
    out=tmp_path/'panel.png'
    try:
        panel.plot_panel(pairs,str(out))
        assert out.stat().st_size>1000
    finally:
        plt.close('all')  # legacy renderer leaves the figure open


def test_delta_summary_rejects_noncomparable_populations(tmp_path):
    from src.scripts import plot_delta_log_minus_linear as delta
    scope=dict(dataset='MNIST',metric='micro',protocol='historical_midpoint',unit='fraction',aggregation='mean_of_model_metrics',population='same')
    rows=[scope|dict(family='CyVGG19-linear',avg=.6,auc=.55,worst=.3),scope|dict(family='CyVGG19-log',avg=.7,auc=.6,worst=.25)]
    delta.validate_summary(rows,'MNIST')
    _,a=delta.find_variant(rows,'CyVGG19','linear');_,b=delta.find_variant(rows,'CyVGG19','log')
    ds={k:delta.difference(a[k],b[k]) for k in a}
    assert ds['avg']==pytest.approx(.1) and ds['auc']==pytest.approx(.05) and ds['worst']==pytest.approx(-.05)
    assert ds['avg_perf'] is None
    assert delta.format_line('avg',None,.5)=='avg: n/a'
    with pytest.raises(ValueError,match='populations'):delta.validate_summary([rows[0],rows[1]|{'population':'other'}],'MNIST')
    with pytest.raises(ValueError,match='Ambiguous'):delta.find_variant(rows+rows[:1],'CyVGG19','linear')
    out=tmp_path/'delta.png'
    try:
        delta.plot_delta_bars(str(out),ds,'Test');assert out.stat().st_size>1000
    finally:plt.close('all')


@pytest.fixture
def comparison_csv(tmp_path):
    root=tmp_path/'inputs';root.mkdir()
    run='custom_dataset_mnist_non_rotated_'+('x_'*40)+'test.log'
    row=dict(run=run,arch='resnet56',act='linearpolar',comparison='paired_scenarios',unit='fraction',protocol='historical_midpoint',
             avg_base=.6,avg_opt=.75,AUC_base=.55,AUC_opt=.7,worst_base=.2,worst_opt=.3,d_avg=.15,d_AUC=.15,d_worst=.1)
    frame=pd.DataFrame([row]);frame.to_csv(root/'comparison_MNIST.csv',index=False)
    return root,frame


@pytest.mark.parametrize('split',[False,True])
def test_markdown_export_preserves_paired_deltas(comparison_csv,tmp_path,monkeypatch,split):
    from src.scripts import csv_to_md as md
    root,frame=comparison_csv
    monkeypatch.setattr(md,'find_csv_dir',lambda _:root)
    out=tmp_path/'export'/'table.md'
    args=['--out',str(out),'--compact','--keep-run','--precision','3','--wrap-cells','latex']
    md.main(args+(['--split'] if split else []))
    text=out.read_text(encoding='utf8')
    assert '0.750' in text and '0.600' in text and '0.150' in text
    assert 'custom_dataset' not in text and r'\allowbreak{}' in text
    assert ('| arch | act | d_avg |' in text) == split
    assert md.quick_line_block('MNIST',frame.assign(comparison='legacy/unverified'))==''
    with pytest.raises(ValueError,match='Ambiguous'):md.quick_line_block('MNIST',pd.concat([frame,frame]))
    assert md.dataset_from_stem('GTSRB_RGB_test')=='GTSRB_RGB'
    assert md.dataset_from_stem('GTSRB_test')=='GTSRB'


@pytest.mark.parametrize('fmt,drop',[('md',False),('latex',False),('latex',True)])
def test_optuna_table_export_preserves_values_and_labels(comparison_csv,tmp_path,monkeypatch,fmt,drop):
    from src.scripts import optuna_delta_csv_to_tex as table
    root,frame=comparison_csv
    monkeypatch.setattr(table,'find_csv_dir',lambda _:root)
    out=tmp_path/'export'/f'table.{fmt}'
    table.main(['--format',fmt,'--out',str(out),'--precision','3','--truncate-run','30']+(['--drop-run'] if drop else []))
    text=out.read_text(encoding='utf8')
    assert '0.750' in text and '0.600' in text and '0.150' in text
    if fmt=='latex':
        assert r'\begin{longtable}' in text and r'\end{longtable}' in text
        assert ('p{.46\\textwidth}' in text) == (not drop)
        assert ('…' in text)==(not drop)
        assert r'\rightarrow' in text
    else:assert 'avg 0.600 → 0.750' in text
    assert table.quick_line_block('MNIST',frame.assign(comparison='legacy/unverified'),latex=fmt=='latex')==''
    with pytest.raises(ValueError,match='Ambiguous'):table.quick_line_block('MNIST',pd.concat([frame,frame]))


def test_combined_angular_plot_accepts_verified_curve_geometry(tmp_path):
    from src.scripts import plot_acc_vs_delta_all_in_one as combined
    root=tmp_path/'curves';root.mkdir()
    with pytest.raises(RuntimeError,match='No curves'):
        try:combined.plot_all_on_one('MNIST',str(root),str(tmp_path/'missing.png'))
        finally:plt.close('all')
    frame=pd.DataFrame({'delta':range(0,181,15),'accuracy':[.6]*13})
    for family_name in combined.FAMILIES:
        for act in ('linear','log'):
            frame.to_csv(root/f'family_acc_vs_delta_{family_name}-{act}.csv',index=False)
    out=tmp_path/'combined.png';combined.plot_all_on_one('MNIST',str(root),str(out),dpi=60,ymin=.5,ymax=1.)
    assert out.stat().st_size>1000 and not plt.get_fignums()
