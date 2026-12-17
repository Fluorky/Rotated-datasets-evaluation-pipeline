import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from typer.testing import CliRunner

from src.analysis import best_models as bm, family_aggregator as fa
from src.analysis.scatter_points import repel, stable_jitter
from src.scripts import plot_perf_vs_time_scatter_multi as multi
from src.analysis.provenance import verify_manifest
from src.cli import app


def matrix(path, rows, columns, values):
    path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(values,index=rows,columns=columns).to_csv(path,index_label='train/test')


def test_legacy_ranking_declares_matched_panel_and_preserves_rows(tmp_path):
    base=tmp_path/'MNIST'
    matrix(base/'accuracy_matrix_vgg19_linearpolar.csv',['rotated-0','rotated-30'],['rotated-0','rotated-60'],[[.8,.7],[1,.99]])
    matrix(base/'accuracy_matrix_cyvgg19_linearpolar.csv',['rotated-0'],['rotated-0','rotated-90'],[[.9,.2]])
    with pytest.raises(ValueError,match='legacy'):bm.summarize_best_models('MNIST',tmp_path)
    out=bm.summarize_best_models('MNIST',tmp_path,allow_legacy=True)
    record=verify_manifest(out)
    assert record['source_status']=='legacy/unverified'
    assert record['panels']==dict(test_panel=['rotated-0'],family_train_panel=['rotated-0'],observed_pairs=6,common_test_pairs=3,matched_family_pairs=2)
    family=pd.read_csv(out/'overall_top_by_model.csv')
    assert family.model.tolist()==['cyvgg19_linearpolar','vgg19_linearpolar']
    assert family.mean_acc.tolist()==[.9,.8]
    assert family.n_pairs.tolist()==[1,1]
    runs=pd.read_csv(out/'overall_top_models.csv');assert len(runs)==3 and runs.mean_acc.iloc[0]==1
    assert runs.run_identity.isna().all()
    with pytest.raises(FileExistsError):bm.summarize_best_models('MNIST',tmp_path,allow_legacy=True)


@pytest.mark.parametrize('error',['duplicate','unmatched_train','unmatched_test','wrong_dataset','empty'])
def test_legacy_ranking_rejects_ambiguous_or_empty_panel(tmp_path,error):
    base=tmp_path/'MNIST';base.mkdir()
    if error!='empty':
        matrix(base/'accuracy_matrix_vgg19_linearpolar.csv',['rotated-0'],['rotated-0'],[[.8]])
        if error=='duplicate':matrix(base/'accuracy_matrix_VGG19-linearpolar.csv',['rotated-0'],['rotated-0'],[[.8]])
        elif error=='unmatched_train':matrix(base/'accuracy_matrix_cyvgg19_linearpolar.csv',['rotated-30'],['rotated-0'],[[.8]])
        elif error=='unmatched_test':matrix(base/'accuracy_matrix_cyvgg19_linearpolar.csv',['rotated-0'],['rotated-30'],[[.8]])
        else:matrix(base/'accuracy_matrix_cyvgg19_linearpolar.csv',['dataset_LEGO_non_rotated'],['rotated-0'],[[.8]])
    with pytest.raises(ValueError):bm.summarize_best_models('MNIST',tmp_path,allow_legacy=True)
    assert not (base/'summary').exists()


def test_repeller_is_deterministic_and_bounds_checked(tmp_path):
    points=[('m1',.5,.1,'VGG19'),('m2',.5,.1,'CyVGG19'),('m3',.8,.2,'ResNet56')]
    fig,ax=plt.subplots();ax.set_xlim(0,1);ax.set_ylim(0,1)
    one=fa.repel_labels(points,ax,iters=3);two=fa.repel_labels(points,ax,iters=3)
    assert one==two and set(one)=={'m1','m2','m3'}
    assert all(0<=v<=1 for xy in one.values() for v in xy)
    assert 0<=stable_jitter('m')<1
    assert multi.repel_labels(points,['a','b','c'],ax,iters=3)
    with pytest.raises(ValueError):multi.repel_labels(points,['a'],ax)
    plt.close(fig)


def test_cli_legacy_summary_explicit_policy(tmp_path):
    base=tmp_path/'MNIST';matrix(base/'accuracy_matrix_vgg19_linearpolar.csv',['rotated-0'],['rotated-0'],[[.8]])
    runner=CliRunner();args=['best-models','--dataset','mnist','--results-dir',str(tmp_path)]
    assert runner.invoke(app,args).exit_code!=0
    result=runner.invoke(app,args+['--allow-legacy'])
    assert result.exit_code==0, result.exception
    assert (base/'summary/MANIFEST.json').is_file()
    assert runner.invoke(app,['best-models','--dataset','unknown']).exit_code!=0


@pytest.mark.parametrize('bad',['negative','inf','duplicate','wrong_dataset','worst','empty'])
def test_legacy_auc_validation(tmp_path,bad):
    from src.scripts.plot_auc_theta_ranking import load_rankings
    model='MNIST-vgg19-linearpolar_rotated-0'; data=[(model,.8,.6)]
    if bad=='negative':data=[(model,-.1,.6)]
    elif bad=='inf':data=[(model,float('inf'),.6)]
    elif bad=='duplicate':data*=2
    elif bad=='wrong_dataset':data=[(model.replace('MNIST','LEGO'),.8,.6)]
    elif bad=='worst':data=[(model,.8,.9)]
    else:data=[]
    path=tmp_path/'ranking.csv';pd.DataFrame(data,columns=['model','auc','worst']).to_csv(path,index=False)
    with pytest.raises(ValueError):load_rankings('MNIST',legacy_csv=path)


def test_legacy_auc_plot_explicit_label(tmp_path):
    from src.scripts.plot_auc_theta_ranking import load_rankings,plot_ranking
    path=tmp_path/'ranking.csv';pd.DataFrame([('MNIST-vgg19-linearpolar_rotated-0',.7,.6),
        ('MNIST-cyvgg19-linearpolar_rotated-0',.9,.85)],columns=['model','auc','worst']).to_csv(path,index=False)
    rows,label=load_rankings('MNIST',legacy_csv=path)
    assert 'legacy-unverified' in label and rows.auc.tolist()==[.9,.7]
    output=tmp_path/'plot.png';plot_ranking('MNIST',output,legacy_csv=path,top_n=1)
    assert output.exists()
    with pytest.raises(FileExistsError):plot_ranking('MNIST',output,legacy_csv=path)
