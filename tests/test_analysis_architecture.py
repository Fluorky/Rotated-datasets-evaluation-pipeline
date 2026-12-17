"""Contract tests for the extracted analysis layers, independent of plotting."""
import ast
import hashlib
from dataclasses import FrozenInstanceError
from pathlib import Path
import sqlite3

import numpy as np
import pytest

from src.analysis import matrix_analyzer as facade
from src.analysis import matrix_domain as domain
from src.analysis import matrix_rankings as rankings
from src.analysis.matrix_reporting import export_panel
from src.analysis.snapshot_repository import read_snapshot, SnapshotScope
from src.analysis.log_ingestor import ingest_panel


@pytest.mark.parametrize('alpha', [0., .3, 1.])
def test_pure_rankings_keep_full_population_and_tie_order(alpha, capsys):
    values = {'z': [.25, .75], 'a': [.25, .75], 'b': [.5, 1.], 'missing': [1.], 'bad': [1.]}
    times = {'a': 2., 'z': 2., 'b': 4., 'bad': float('nan')}
    avg, balanced = rankings.time_aware_rankings(values, times, alpha)
    assert [r.model for r in avg] == ['a', 'z', 'b']
    assert [r.avg_perf for r in avg] == [.25, .25, .1875]
    assert [r.min_scenario_perf for r in avg] == [.125, .125, .125]
    assert {r.model: r.score for r in balanced} == pytest.approx({'a': 1-alpha, 'z': 1-alpha, 'b': alpha})
    assert [r['model'] for r in rankings.extended_stats_per_time(values,times)] == ['a','z','b']
    assert [r['model'] for r in rankings.balanced_efficiency(values,times,alpha)] == ['a','z','b']
    assert capsys.readouterr().out == ''


def test_rankings_empty_and_invalid_alpha():
    assert rankings.time_aware_rankings({'a': [1.]}, {'a': 0.}) == ([], [])
    assert rankings.balanced_efficiency({'a': [1.]}, {'a': 0.}) == []
    for fn in (rankings.time_aware_rankings, rankings.balanced_efficiency):
        with pytest.raises(ValueError,match='alpha'):
            fn({}, {}, float('nan'))


def test_legacy_metric_hint_is_only_at_facade(monkeypatch, tmp_path):
    from src.analysis.matrix_options import _normalize_metric
    monkeypatch.setenv('MATRIX_ANALYZER_METRIC','micro')
    monkeypatch.setattr(facade,'_CURRENT_METRIC','macro')
    assert _normalize_metric() == 'micro'
    assert facade._normalize_metric() == 'macro'
    assert facade._normalize_metric('micro') == 'micro'
    assert facade._micro_acc_from_cm is domain._micro_acc_from_cm
    assert facade._macro_acc_from_cm is domain._macro_acc_from_cm
    assert facade.export_panel is export_panel
    db=tmp_path/'legacy.db'
    with facade._initialize_db(str(db)) as conn:
        conn.executemany('insert into evaluations(model,test_case,accuracy,dataset,metric) values (?,?,?,?,?)',[
            ('MNIST-vgg19','rotated-0',.8,'MNIST','micro'),('MNIST-vgg19','rotated-0',.7,'MNIST','macro')])
    conn.close()
    assert facade._fetch_eval_rows(str(db),'MNIST') == [('MNIST-vgg19',.7)]
    assert facade._fetch_eval_rows(str(db),'MNIST','micro') == [('MNIST-vgg19',.8)]


def test_snapshot_boundary_is_pinned_immutable_and_read_only(tmp_path):
    from test_publication_integration import make_panel
    root=tmp_path/'archive'; spec=make_panel(root,full=False)
    db=tmp_path/'panel.sqlite'; snap=ingest_panel(root,db,'MNIST','publication','micro',expected_panel=spec)
    digest=lambda: hashlib.sha256(db.read_bytes()).hexdigest()
    original=digest(); data=read_snapshot(db,snap)
    assert data.scope == SnapshotScope('MNIST','publication','micro',snap)
    assert len(data.quality)==len(data.runs)==1 and len(data.sources)==3
    assert data.quality[0].accuracy==.75 and data.runs[0].seconds==2
    with pytest.raises(FrozenInstanceError):
        data.scope = None
    with pytest.raises(AttributeError):
        data.quality[0].accuracy = 0
    assert export_panel(db,snap,tmp_path/'report')['eligible']==1
    assert digest()==original
    with pytest.raises(ValueError,match='Unknown or retired'):
        read_snapshot(db,'missing')
    with pytest.raises(sqlite3.OperationalError):
        read_snapshot(tmp_path/'missing.sqlite',snap)
    assert not (tmp_path/'missing.sqlite').exists()


@pytest.mark.parametrize('name', ['matrix_domain','matrix_rankings'])
def test_compute_modules_have_no_io_adapter_imports(name):
    path=Path(domain.__file__).with_name(name+'.py')
    for node in ast.walk(ast.parse(path.read_text(encoding='utf8'))):
        if isinstance(node,ast.Import):
            modules=[a.name for a in node.names]
        elif isinstance(node,ast.ImportFrom):
            modules=[node.module or '']
        else:
            continue
        assert not any(m.split('.')[-1] in {'sqlite3','matplotlib','matrix_analyzer','matrix_reporting',
                                              'matrix_repository','snapshot_repository','matrix_io'} for m in modules)
