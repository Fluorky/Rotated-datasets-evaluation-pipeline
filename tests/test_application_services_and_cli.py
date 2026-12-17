"""Application/CLI contracts: explicit paths, no cwd changes, fail-closed routing."""
from dataclasses import FrozenInstanceError, replace
from contextlib import closing
from pathlib import Path
import ast
import hashlib
import sqlite3
import subprocess
import sys

import pytest
from typer.testing import CliRunner
from PIL import Image

from src.application.config import Workspace, normalize_dataset, normalize_metric
from src.application import services as svc
from src.cli import app
from src.scripts import reproduce_publication as pub
from test_publication_integration import make_panel, completed as completed


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    import os
    for name in os.environ:
        if name.startswith('RDEP_'):
            monkeypatch.delenv(name)


def test_workspace_defaults_are_read_only(tmp_path):
    root = tmp_path/'not-created'
    w = Workspace.load(cwd=root, environ={})
    assert w.root == root
    assert w.logs_dir == root/'results/log_files_from_slave/logs'
    assert w.dataset_dir == root/'dataset'
    assert w.db_path == root/'results/db/experiment_logs.db'
    assert w.exports_dir == root/'results/exports'
    assert w.scenarios_dir == root/'configs/scenarios'
    assert not root.exists()
    with pytest.raises(FrozenInstanceError):
        w.root = tmp_path


def test_config_precedence_and_anchors(tmp_path, monkeypatch):
    config = tmp_path/'conf'/'project.toml'; config.parent.mkdir()
    config.write_text('[paths]\nworkspace="../work"\nresults_dir="generated"\nlogs_dir="archive"\nexports_dir="exports"\n', encoding='utf8')
    caller = tmp_path/'caller'; caller.mkdir(); monkeypatch.chdir(caller)
    w = Workspace.load(config=config, environ={})
    assert w.root == tmp_path/'work' and w.logs_dir == w.root/'archive'
    assert w.db_path == w.root/'generated/db/experiment_logs.db'
    assert w.exports_dir == w.root/'exports'
    env = {'RDEP_CONFIG': str(config), 'RDEP_WORKSPACE': 'environment', 'RDEP_LOGS_DIR':'from-env'}
    w = Workspace.load(environ=env)
    assert w.root == caller/'environment' and w.logs_dir == w.root/'from-env'
    w = Workspace.load(config=config, workspace=Path('explicit'), environ=env)
    assert w.root == caller/'explicit' and w.logs_dir == w.root/'from-env'
    assert Path.cwd() == caller and not w.root.exists()


@pytest.mark.parametrize('content', ['[other]\nkey="x"', '[paths]\nwat="x"', '[paths]\nlogs_dir=42', '[paths]\nlogs_dir=" "', 'paths="x"', '[paths'])
def test_reject_invalid_config(tmp_path, content):
    p=tmp_path/'bad.toml'; p.write_text(content, encoding='utf8')
    with pytest.raises(ValueError):
        Workspace.load(config=p, environ={})
    result=CliRunner().invoke(app,['--config',str(p),'check-logs'])
    assert result.exit_code == 1 and 'Error:' in result.output


def test_missing_config_and_empty_environment(tmp_path):
    with pytest.raises(FileNotFoundError):
        Workspace.load(config=tmp_path/'missing.toml', environ={})
    with pytest.raises(ValueError,match='empty'):
        Workspace.load(environ={'RDEP_WORKSPACE':' '})


@pytest.mark.parametrize('name,expected',[('mnist','MNIST'),(' GTSRB-RGB ','GTSRB_RGB'),('lego','LEGO')])
def test_dataset_normalization(name, expected):
    assert normalize_dataset(name)==expected
    assert normalize_metric(' Macro ')=='macro'
    from src.cli import _normalize_dataset, _normalize_metric
    assert _normalize_dataset(name)==expected and _normalize_metric('MICRO')=='micro'


def test_application_import_has_no_cli_or_cwd_mutation():
    for path in (Path(svc.__file__), Path(svc.__file__).with_name('config.py')):
        tree=ast.parse(path.read_text(encoding='utf8'))
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                assert not any(n.name.startswith(('typer','src.cli')) for n in node.names)
            elif isinstance(node,ast.ImportFrom):
                assert not (node.module or '').startswith(('typer','src.cli'))
            elif isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):
                assert node.func.attr!='chdir'


def test_cli_check_logs_actual_and_override(tmp_path, monkeypatch):
    caller=tmp_path/'caller'; caller.mkdir(); monkeypatch.chdir(caller)
    work=tmp_path/'work'; train=work/'logs/json_MNIST/train'; test=work/'logs/json_MNIST/test'
    train.mkdir(parents=True); test.mkdir(parents=True)
    (train/'one.txt').write_text('Training Done!'); (test/'one.txt').write_text('Confusion Matrix saved as:')
    monkeypatch.setenv('RDEP_LOGS_DIR','logs')
    runner=CliRunner(); args=['--workspace',str(work),'check-logs','-d','mnist']
    result=runner.invoke(app,args)
    assert result.exit_code==0 and result.output.count('1 logs contain completion marker')==2
    result=runner.invoke(app,args+['--train',str(tmp_path/'missing')])
    assert result.exit_code==1 and 'No logs discovered' in result.output
    assert Path.cwd()==caller and not (caller/'results').exists()


def test_real_matrix_use_case_through_cli(tmp_path, monkeypatch):
    import numpy as np
    caller=tmp_path/'caller'; caller.mkdir(); monkeypatch.chdir(caller)
    cm=tmp_path/'raw/MNIST-vgg19-linearpolar_rotated-0/rotated-0_test_on_rotated-0'
    cm.mkdir(parents=True); np.save(cm/'confusion_matrix.npy',np.array([[2,1],[0,1]]))
    original=hashlib.sha256((cm/'confusion_matrix.npy').read_bytes()).hexdigest()
    work=tmp_path/'workspace'; exports=tmp_path/'custom-exports'; log=tmp_path/'matrix.log'
    args=['--workspace',str(work),'matrix-analyzer','--cm-root',str(tmp_path/'raw'),'-d','mnist',
          '--exports-dir',str(exports),'--metric','macro','--per-class-angles','--by-delta','--log-file',str(log)]
    result=CliRunner().invoke(app,args)
    assert result.exit_code==0, result.output
    db=work/'results/db/experiment_logs.db'
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute('select accuracy,metric from evaluations').fetchall()==[(pytest.approx(5/6),'macro')]
        assert conn.execute("select count(*) from sqlite_master where name='idx_eval_dataset'").fetchone()==(1,)
    assert (exports/'MNIST/macro/ranking_quality.csv').is_file()
    assert list((exports/'MNIST/per_class_by_delta').glob('*.csv'))
    assert log.is_file() and not (caller/'results').exists() and Path.cwd()==caller
    assert hashlib.sha256((cm/'confusion_matrix.npy').read_bytes()).hexdigest()==original


@pytest.mark.parametrize('override,match', [({'dataset':'bad'},'Unsupported dataset'),({'metric':'bad'},'Unsupported metric'),({'theta_step':7},'step'),({'alpha':2},'alpha'),({'top_n':0},'top_n')])
def test_invalid_matrix_requests_before_writes(tmp_path, override, match):
    raw=tmp_path/'raw';raw.mkdir(); r=svc.MatrixRequest(raw,tmp_path/'db'/'x.sqlite','MNIST',tmp_path/'exports')
    with pytest.raises(ValueError,match=match):svc.analyze_matrices(replace(r,**override))
    assert not r.db.parent.exists() and not r.exports.exists()


@pytest.mark.parametrize('kind',['missing','overlap','db_inside','log_inside','db_in_report','log_in_report'])
def test_matrix_path_preflight(tmp_path,kind):
    raw=tmp_path/'raw';raw.mkdir();r=svc.MatrixRequest(raw,tmp_path/'db.sqlite','MNIST',tmp_path/'exports')
    if kind=='missing':r=replace(r,cm_root=tmp_path/'missing')
    elif kind=='overlap':r=replace(r,exports=raw/'export')
    elif kind=='db_inside':r=replace(r,db=raw/'db.sqlite')
    elif kind=='log_inside':r=replace(r,log_file=raw/'log.txt')
    elif kind=='db_in_report':r=replace(r,db=r.exports/'MNIST/micro/db.sqlite')
    else:r=replace(r,log_file=r.exports/'MNIST/micro/log.txt')
    with pytest.raises(ValueError):svc.analyze_matrices(r)
    assert not r.db.exists() and not r.exports.exists()


def test_preprocess_passes_scenarios_and_format(tmp_path,monkeypatch):
    from src.pipelines import rotation_pipeline as rp
    calls=[]
    for name in ['validate_pipeline_inputs','rotate_fixed_angles','rotate_angle_ranges','predefined_merges']:
        monkeypatch.setattr(rp,name,lambda *a,**k:None)
    def generate(**kw):
        calls.append(kw);Path(kw['output_json_path']).write_text('{}')
    monkeypatch.setattr(rp,'generate_train_test_scenarios',generate)
    w=tmp_path/'workspace'; target=tmp_path/'scenarios'
    result=CliRunner().invoke(app,['--workspace',str(w),'preprocess','-d','GTSRB-RGB','--format','NPY','--seed','13','--max-tests','9','--scenarios-dir',str(target)])
    assert result.exit_code==0,result.output
    assert calls==[dict(merged_datasets_dir=str(w/'dataset/GTSRB_RGB'),output_json_path=str(target/'train_test_scenarios_GTSRB_RGB_non_rotated.json'),max_tests=9,seed=13)]


@pytest.mark.parametrize('override',[{'file_format':'zip'},{'max_tests':0},{'seed':-1},{'merged_dir_name':'../escape'},{'merged_dir_name':'a\\b'},{'merged_dir_name':''}])
def test_preprocess_rejects_bad_requests(tmp_path,override):
    r=svc.PreprocessRequest('MNIST',tmp_path/'data',tmp_path/'configs')
    with pytest.raises(ValueError):svc.preprocess(replace(r,**override))
    assert not r.base_dir.exists() and not r.scenarios_dir.exists()


def test_learning_and_heatmap_actual_through_cli(tmp_path):
    root=tmp_path/'raw';make_panel(root,full=False)
    runner=CliRunner(); work=tmp_path/'work';base=['--workspace',str(work)]
    for command,folder in [('learning-curves','plots'),('analyze','heatmaps')]:
        result=runner.invoke(app,base+[command,'-d','MNIST','--logs-dir',str(root)])
        assert result.exit_code==0,result.output
        assert list((work/'results'/folder).rglob('*.csv'))
        assert list((work/'results'/folder).rglob('*.png'))
        result=runner.invoke(app,base+[command,'-d','MNIST','--logs-dir',str(tmp_path/'absent')])
        assert result.exit_code==1 and 'Missing' in result.output


def test_optuna_options_and_error_mapping(tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr(svc,'generate_optuna_learning_curves',lambda **kw:calls.append(('curves',kw)))
    monkeypatch.setattr(svc,'generate_optuna_heatmaps',lambda **kw:calls.append(('heatmaps',kw)))
    runner=CliRunner(); args=['optuna-analyze','-d','LEGO','--optuna-logs',str(tmp_path),'--output-dir',str(tmp_path/'out')]
    for extra,expected in [([],['curves','heatmaps']),(['--heatmaps-only'],['heatmaps']),(['--curves-only'],['curves'])]:
        calls.clear();res=runner.invoke(app,args+extra);assert res.exit_code==0,res.output
        assert [x[0] for x in calls]==expected and all(x[1]['dataset_name']=='LEGO' for x in calls)
    assert runner.invoke(app,args+['--curves-only','--heatmaps-only']).exit_code==1
    with pytest.raises(ValueError,match='Missing Optuna'):svc.optuna('LEGO',tmp_path/'missing',tmp_path/'out')
    with pytest.raises(ValueError,match='Unsupported metric'):svc.ingest(tmp_path,tmp_path/'no.db','LEGO','publication','invalid')


def test_snapshot_application_contract(tmp_path):
    root=tmp_path/'raw'; spec=make_panel(root,full=False);db=tmp_path/'panel.sqlite'
    snap=svc.ingest(root,db,'mnist','publication',expected_panel=spec)
    data=svc.verified_snapshot(db,snap)
    assert data.scope.snapshot==snap and data.quality[0].accuracy==.75
    assert svc.verified_snapshot(db,'injected',reader=lambda d,s:data) is data
    assert svc.efficiency(db,snap,tmp_path/'report')['eligible']==1
    with pytest.raises(sqlite3.OperationalError):svc.verified_snapshot(tmp_path/'missing.sqlite','missing')
    assert not (tmp_path/'missing.sqlite').exists()


def test_publication_cli_and_python_api(tmp_path,monkeypatch,completed):
    existing=completed[3];runner=CliRunner()
    res=runner.invoke(app,['publication-verify','--out',str(existing)])
    assert res.exit_code==0 and 'files and database snapshots' in res.output
    assert svc.publication_verify(existing)['scope']['datasets']==['MNIST']
    assert runner.invoke(app,['publication-verify','--out',str(tmp_path/'missing')]).exit_code==1
    calls=[]
    def reproduce(root,out,spec,*,datasets):
        calls.append((root,out,spec,datasets));return out
    monkeypatch.setattr(pub,'reproduce',reproduce)
    out=tmp_path/'new'; root=tmp_path/'raw'
    res=runner.invoke(app,['publication-run','--root',str(root),'--out',str(out),'-d','mnist','-d','LEGO'])
    assert res.exit_code==0,res.output
    assert calls==[(root,out,pub.DEFAULT_EXPECTED,('MNIST','LEGO'))]
    assert svc.publication_run(root,out)==out and calls[-1][-1]==pub.DATASETS


def test_portable_image_scripts(tmp_path):
    from src.scripts.compress_heatmaps import compress_tree, main as compress_main
    from src.scripts.montage_confmat_vgg_vs_cyvgg import montage, main as montage_main, load_resize_to_same_height
    raw=tmp_path/'raw';raw.mkdir(); left=raw/'left.png';right=raw/'right.png'
    Image.new('RGB',(50,40),'red').save(left);Image.new('RGB',(30,20),'blue').save(right)
    out=tmp_path/'compressed';compress_main(['--root',str(raw),'--out',str(out),'--max-size','15'])
    with Image.open(out/'left.jpg') as im:assert max(im.size)==15
    with pytest.raises(FileExistsError):compress_tree(raw,out)
    for source,dest,params in [(raw,raw/'sub',{}),(raw,tmp_path/'bad',{'max_size':0}),(tmp_path/'missing',tmp_path/'bad',{})]:
        with pytest.raises(ValueError):compress_tree(source,dest,**params)
    target=tmp_path/'montage.png';montage_main(['--left',str(left),'--right',str(right),'--out',str(target)])
    with Image.open(target) as im:assert im.size==(103,100)
    with pytest.raises(ValueError):montage(left,right,left)
    with pytest.raises(FileExistsError):montage(left,right,target)
    assert load_resize_to_same_height(left,10).size==(12,10)
    with pytest.raises(ValueError):load_resize_to_same_height(left,0)


def test_module_entry_point():
    result=subprocess.run([sys.executable,'-m','src','--help'],capture_output=True,text=True,encoding='utf8')
    assert result.returncode==0 and 'publication-run' in result.stdout


def test_verbose_cli_preserves_stdout_and_restores_logger(tmp_path):
    import logging
    root=tmp_path/'raw';spec=make_panel(root,full=False);db=tmp_path/'db.sqlite'
    logger=logging.getLogger('src.application'); before=(logger.level,logger.propagate,tuple(logger.handlers))
    args=['--verbose','ingest','--root',str(root),'--db',str(db),'--dataset','MNIST','--panel','publication','--expected-panel',str(spec)]
    res=CliRunner().invoke(app,args)
    assert res.exit_code==0,res.output
    snap=res.stdout.strip()
    assert snap==svc.verified_snapshot(db,snap).scope.snapshot
    assert 'DEBUG src.application.services: Ingest scoped panel' in res.stderr
    assert (logger.level,logger.propagate,tuple(logger.handlers))==before


def test_cli_valid_toml_and_empty_logs(tmp_path):
    config=tmp_path/'workspace.toml';config.write_text('[paths]\nworkspace="work"\nlogs_dir="logs"\n')
    root=tmp_path/'work/logs/json_MNIST';(root/'train').mkdir(parents=True);(root/'test').mkdir()
    for name in ['analyze','learning-curves']:
        result=CliRunner().invoke(app,['--config',str(config),name,'-d','MNIST'])
        assert result.exit_code==1 and 'log files' in result.output
    assert not (tmp_path/'work/results').exists()


def test_real_publication_run_via_cli(completed,tmp_path):
    _,raw,spec,original=completed
    out=tmp_path/'report'
    runner=CliRunner();res=runner.invoke(app,['publication-run','--root',str(raw),'--out',str(out),'--expected-panel',str(spec),'-d','MNIST'])
    assert res.exit_code==0,res.output
    assert svc.publication_verify(out)['scope']['datasets']==['MNIST']
    paths=[original/'MNIST/raw_pairs.csv',original/'MNIST/learning_curves.csv',*sorted((original/'MNIST/angular').glob('*.csv'))]
    assert len(paths)==22
    for path in paths:
        assert path.read_bytes()==(out/path.relative_to(original)).read_bytes()
    assert runner.invoke(app,['publication-run','--root',str(raw),'--out',str(out),'--expected-panel',str(spec),'-d','MNIST']).exit_code==1
