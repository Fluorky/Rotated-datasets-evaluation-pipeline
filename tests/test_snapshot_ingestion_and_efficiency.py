import csv
import json
import sqlite3

import numpy as np
import pytest

from src.analysis import log_ingestor as li, matrix_analyzer as ma

MODEL = 'GTSRB-custom-vgg19-logpolar_rotated-30'
CASE = 'rotated-30_test_on_rotated-60'
HEADER = "[Epoch 0] Train Loss: 1\n"
TIME = "Elapsed time: 1.23456 sec\n"


def make(root, suffix='', model=MODEL):
    folder = root / ('json_GTSRB' + suffix)
    train = folder / 'train' / (model + '_train.txt')
    train.parent.mkdir(parents=True, exist_ok=True)
    save = 'saves/' + model + '.pt'
    train.write_text(f"configuration: {{'model_save_path':'{save}'}}\n" + HEADER + TIME)
    cm = folder / 'confusion_matrices' / model / CASE
    cm.mkdir(parents=True)
    np.save(cm / 'confusion_matrix.npy', np.eye(2))
    test = folder / 'test' / model / (model + '_test_on_rotated-60.txt')
    test.parent.mkdir(parents=True)
    test.write_text(f"configuration: {{'model_path':'{save}', 'output_dir':'{cm.as_posix()}'}}\n")
    return train


@pytest.mark.parametrize('bad', ['', 'Elapsed time: 0 sec', 'Epoch time: -1 s',
    'Elapsed time: NaN sec', 'Epoch time: infinity s', 'Epoch time: 1e999 s',
    TIME + TIME, TIME.strip() + ' ' + TIME, TIME + HEADER + TIME,
    TIME + HEADER.replace('0', '2') + TIME, TIME + 'Epoch time: NaN s'])
def test_bad_epoch(tmp_path, bad):
    f = make(tmp_path)
    f.write_text(f.read_text().replace(TIME, bad))
    rows = li.parse_log_file(f)
    assert rows[0]['train_loss'] == 1
    assert rows[0]['total_train_time'] is None and rows[0]['timing_error']


def test_orphan_and_early_stop(tmp_path):
    f = make(tmp_path)
    valid = f.read_text().replace(TIME, 'Model saved at: saves/model.pt\nEpoch time: 2 s\nEarly stopping')
    f.write_text(valid)
    assert li.parse_log_file(f)[0]['total_train_time'] == 2
    f.write_text(TIME + valid)
    assert li.parse_log_file(f)[0]['total_train_time'] is None


def ingest(root, panel='publication', **kw):
    return li.ingest_panel(root, root / 'new.db', 'GTSRB', panel, 'micro', **kw)


@pytest.mark.parametrize('swap', [False, True])
@pytest.mark.parametrize('replace', [False, True])
def test_conflicts(tmp_path, swap, replace):
    f = make(tmp_path)
    copy = f.parent / 'copies' / f.name
    copy.parent.mkdir()
    copy.write_bytes(f.read_bytes())
    (copy if swap else f).write_text(f.read_text().replace('1.23456', '2'))
    with pytest.raises(ValueError, match='conflict'):
        ingest(tmp_path, replace=replace)
    assert not (tmp_path / 'new.db').exists()


def test_snapshot(tmp_path):
    f = make(tmp_path)
    copy = f.parent / 'copies' / f.name
    copy.parent.mkdir()
    copy.write_bytes(f.read_bytes())
    other = make(tmp_path, '_ryzen')
    other.write_text(other.read_text().replace('1.23456', '3'))
    first = ingest(tmp_path)
    assert ingest(tmp_path) == first
    ingest(tmp_path, 'ryzen')
    with sqlite3.connect(tmp_path / 'new.db') as c:
        assert c.execute('select count(*) from epochs').fetchone()[0] == 2
        assert c.execute('select count(*) from sources where kind="train"').fetchone()[0] == 3
        copy.unlink()
        with pytest.raises(ValueError):
            ingest(tmp_path)
        ingest(tmp_path, replace=True)
        f.write_text(f.read_text().replace('1.23456', '4'))
        with pytest.raises(ValueError):
            ingest(tmp_path)
        c.execute("create trigger fail before insert on epochs begin select raise(abort,'stop'); end")
        with pytest.raises(sqlite3.IntegrityError):
            ingest(tmp_path, replace=True)
        assert sorted(c.execute('select seconds from runs')) == [(1.23456,), (3.0,)]
        c.execute('drop trigger fail')
        f.unlink()
        ingest(tmp_path, replace=True)
        assert c.execute('select seconds from runs').fetchall() == [(3.0,)]


def test_exact_join():
    from src.analysis.efficiency import join
    row = dict(dataset='GTSRB', panel='publication', metric='micro', snapshot='s',
               model=MODEL, checkpoint_path='a.pt')
    q = dict(row, avg=.8)
    t = dict(row, time_s=2, avg_perf=.4)
    assert join([q], [t])[0][0]['avg'] == .8
    for key in row:
        changed = dict(t, **{key: row[key] + '0'})
        assert join([q], [changed]) == ([], [MODEL], [changed['model']])
    for qs, ts in [([q,q],[t]), ([q],[t,t]), ([q],[dict(t,avg_perf=.9)])]:
        with pytest.raises(ValueError):
            join(qs, ts)


def test_cohort(tmp_path):
    a = {str(i): [.5] for i in range(55)}
    t = {m: 1 for m in a}
    a['missing'] = [1]
    ma._print_time_aware_stats(a,t,top_n=1,export_dir=str(tmp_path))
    with (tmp_path/'ranking_timeaware_balanced.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    assert [r['model'] for r in rows] == sorted(t)
    for alpha, n in [(2,1), (float('nan'),1), (.5,0), (.5,-1)]:
        with pytest.raises(ValueError):
            ma._print_time_aware_stats(a,t,alpha,n)


def test_full_report_and_plots(tmp_path):
    from src.analysis import efficiency, family_aggregator
    from src.scripts import plot_perf_vs_time_scatter as scatter
    from src.scripts import plot_perf_vs_time_scatter_multi as multi
    from src.scripts import plot_avgperf_bar as bar
    make(tmp_path)
    snapshot = ingest(tmp_path)
    folder = tmp_path/'report'
    result = ma.export_panel(tmp_path/'new.db', snapshot, folder)
    assert result['eligible'] == 1
    assert result['unmatched_quality'] == result['unmatched_timing'] == []
    assert efficiency.read_report(folder)[0]['avg_perf'] == pytest.approx(1/1.23456)
    for consumer in (multi, family_aggregator):
        assert consumer.verified_points(folder, 'GTSRB', 'micro')[0][0][0] == MODEL
    assert bar.load_rows(folder/'ranking_timeaware_avgperf.csv')[0][0]['time_s'] == 1.23456
    scatter.plot(folder, tmp_path/'cost.png', 'GTSRB')
    assert (tmp_path/'cost.png').stat().st_size > 1000
    with pytest.raises(FileExistsError):
        ma.export_panel(tmp_path/'new.db', snapshot, folder)
    with pytest.raises(ValueError):
        efficiency.read_report(folder, 'LEGO')
    (folder/'ranking_quality.csv').write_text('tampered')
    with pytest.raises(ValueError):
        efficiency.read_report(folder)


@pytest.mark.parametrize('bad', ['time', 'path', 'missing', 'run'])
def test_unavailable_keeps_quality(tmp_path, bad):
    f = make(tmp_path)
    test = next((tmp_path/'json_GTSRB'/'test').rglob('*.txt'))
    if bad == 'time':
        f.write_text(f.read_text().replace(TIME,''))
    elif bad == 'missing':
        test.unlink()
    elif bad == 'path':
        test.write_text(test.read_text().replace('saves/', 'other/'))
    else:
        f.write_text(f.read_text().replace('{', "{'run_id':1,"))
        test.write_text(test.read_text().replace('{', "{'run_id':2,"))
    s = ingest(tmp_path)
    report = ma.export_panel(tmp_path/'new.db', s, tmp_path/'out')
    assert report['eligible'] == 0 and report['n_models'] == 1
    assert report['unmatched_quality'] == [MODEL]
    if bad != 'time':
        assert report['unmatched_timing'] == [MODEL]


def test_scope_and_legacy_protection(tmp_path):
    import shutil
    make(tmp_path)
    for panel in [None,'mixed']:
        with pytest.raises(ValueError):
            ingest(tmp_path,panel)
    db = tmp_path/'new.db'
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE legacy(x)')
    with pytest.raises(ValueError):
        ingest(tmp_path,replace=True)
    old = db.read_bytes()
    target = tmp_path/'isolated.db'
    for ds in ('GTSRB', 'MNIST'):
        if ds == 'MNIST':
            shutil.copytree(tmp_path/'json_GTSRB', tmp_path/'json_MNIST')
            for p in sorted((tmp_path/'json_MNIST').rglob('*'),key=lambda p:-len(p.parts)):
                if p.is_file() and p.suffix == '.txt':
                    p.write_text(p.read_text().replace('GTSRB','MNIST'))
                p.rename(p.with_name(p.name.replace('GTSRB','MNIST')))
        for metric in ('micro','macro'):
            li.ingest_panel(tmp_path,target,ds,'publication',metric)
    assert db.read_bytes() == old
    with sqlite3.connect(target) as conn:
        assert conn.execute('select count(*) from snapshots').fetchone()[0] == 4
        from src.utils.db_handler import SCHEMA_VERSION
        assert conn.execute('pragma user_version').fetchone()[0] == SCHEMA_VERSION == 54
        assert conn.execute('pragma foreign_key_check').fetchall() == []


def test_cache_purge(tmp_path):
    db = str(tmp_path/'legacy.db')
    ma.create_training_runs_table(db)
    with sqlite3.connect(db) as conn:
        conn.execute('create table training_logs(log_file,elapsed_time)')
        conn.execute("insert into training_logs values ('x_train.txt', 0.000123)")
    ma.compute_training_times(db)
    assert ma._fetch_train_times(db) == {'x': .000123}
    with sqlite3.connect(db) as conn:
        conn.execute('delete from training_logs')
    ma.compute_training_times(db)
    assert ma._fetch_train_times(db) == {}


def test_rank_definitions(tmp_path):
    a = {'m':[0]+[1]*9, 'bad':[1]}
    times = {'m':2,'bad':float('inf')}
    for fn in (ma._print_time_aware_stats, ma._print_balanced_ranking_per_time):
        fn(a,times,export_dir=str(tmp_path))
    for file,col,expected in [('ranking_timeaware_avgperf','min_scenario_perf',0),
                              ('ranking_balanced_per_time','trimmed_mean_perf',.5)]:
        with (tmp_path/(file+'.csv')).open(encoding='utf8') as stream:
            row, = csv.DictReader(stream)
        assert float(row['avg_perf']) == .45 and float(row[col]) == expected


def test_reversed_discovery_and_overflow(tmp_path, monkeypatch):
    from pathlib import Path
    f = make(tmp_path)
    copy = f.parent/'duplicate'/f.name
    copy.parent.mkdir()
    copy.write_bytes(f.read_bytes())
    original = Path.rglob
    first = ingest(tmp_path)
    monkeypatch.setattr(Path, 'rglob', lambda p, pattern: reversed(list(original(p,pattern))))
    assert ingest(tmp_path) == first
    f.write_text(f.read_text().replace(TIME,'Epoch time: 1e308 s\n'+HEADER.replace('0','1')+'Epoch time: 1e308 s'))
    assert li.parse_log_file(f)[0]['total_train_time'] is None
    with pytest.raises(ValueError,match='conflict'):
        ingest(tmp_path,replace=True)


def test_cli_and_family_metrics(tmp_path):
    from typer.testing import CliRunner
    from src.cli import app
    from src.scripts.plot_delta_log_minus_linear import verified_variants, find_variant
    make(tmp_path)
    runner = CliRunner()
    args = ['ingest','--db',str(tmp_path/'cli.db'),'--dataset','GTSRB','--root',str(tmp_path)]
    assert runner.invoke(app,args).exit_code != 0
    run = runner.invoke(app,args+['--panel','publication'])
    assert run.exit_code == 0, run.output
    folder = tmp_path/'cli-report'
    result = runner.invoke(app,['efficiency','--db',str(tmp_path/'cli.db'),
                                '--snapshot',run.stdout.strip(),'--out',str(folder)])
    assert result.exit_code == 0, result.output
    assert verified_variants(folder,'GTSRB','VGG19')[0]['avg_perf'] == pytest.approx(1/1.23456)
    assert find_variant([{'family':'CyVGG19-log'}],'VGG19','log') == (None,None)
    with pytest.raises(ValueError):
        li.ingest_logs(str(tmp_path),str(tmp_path/'copy'),str(tmp_path/'cli.db'))


def test_bad_provenance_and_legacy(tmp_path):
    make(tmp_path)
    s = ingest(tmp_path)
    with pytest.raises(ValueError):
        ma._initialize_db(str(tmp_path/'new.db'))
    with pytest.raises(ValueError):
        ma.export_panel(tmp_path/'new.db',s+'x',tmp_path/'out')
    with pytest.raises(ValueError):
        li.ingest_panel(tmp_path,tmp_path/'new.db','unsupported','publication','micro')
    with pytest.raises(ValueError):
        li.ingest_panel(tmp_path,tmp_path/'new.db','MNIST','publication','micro')
    with pytest.raises(ValueError):
        li.ingest_panel(tmp_path,tmp_path/'new.db','LEGO','ryzen','micro')
