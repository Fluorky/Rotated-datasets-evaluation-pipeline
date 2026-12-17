"""Performance changes must preserve contracts, not merely pass timed runs."""
from contextlib import closing
import hashlib
import json
import sqlite3
from pathlib import Path

import pytest
from src.analysis import comparisons as c, rotation_metrics as r
from src.utils.db_handler import snapshot_digest, store_snapshot, verify_snapshot
from tools.benchmark_publication import summarize, resources, main


def test_bounded_caches_and_conflict_validation():
    for cache in (r._validate_scenario_text,r._interval_from_text,c._label_tokens):
        cache.cache_clear()
    for _ in range(3):
        assert r.validate_scenario('ROTATED-30') == 'rotated-30'
        assert r.interval_from_token('ROTATED-30') == (30.,30.)
        assert c.dataset_of('GTSRB_RGB-vgg19','dataset_GTSRB_RGB_non_rotated') == 'GTSRB_RGB'
        with pytest.raises(ValueError,match='Conflicting'):
            c.dataset_of('GTSRB_RGB-vgg19','dataset_GTSRB_non_rotated')
        with pytest.raises(ValueError):
            r.validate_scenario('rotated-361')
        with pytest.raises(ValueError):
            r.validate_scenario([])
    assert r._validate_scenario_text.cache_info().hits > 0
    assert r._interval_from_text.cache_info().hits > 0
    assert c._label_tokens.cache_info().hits > 0
    for i in range(9000):
        c.dataset_of(f'MNIST-model-{i}')
        r.validate_scenario(f'dataset_mnist-{i}_non_rotated')
    for cache in (r._validate_scenario_text,r._interval_from_text,c._label_tokens):
        assert cache.cache_info().currsize <= cache.cache_info().maxsize
        cache.cache_clear()


def test_digest_matches_original_canonical_encoding(tmp_path):
    db_path=tmp_path/'db.sqlite'
    store_snapshot(db_path,('MNIST','publication','micro'),'snap',{
        'sources':[('matrix','źródło\\a.npy','abc'),('test','a','def')],
        'runs': [('模型','x','{"a":1}', '[]',None,None,'x.pt',1.25,None)],
        'epochs':[('模型',0,1,1.25,None,0.2,75.0)],
        'quality':[('模型','rotated-0',0.75,'x.pt'),('模型','rotated-15',0.0,None)]})
    with closing(sqlite3.connect(db_path)) as db:
        h=hashlib.sha256()
        for table in ('snapshots','sources','runs','epochs','quality'):
            h.update(table.encode()+b'\0')
            for row in sorted(json.dumps(tuple(row),ensure_ascii=False,allow_nan=False,separators=(',',':'))
                              for row in db.execute(f'SELECT * FROM {table} WHERE snapshot=?',('snap',))):
                h.update(row.encode('utf8')+b'\n')
        assert snapshot_digest(db,'snap')==h.hexdigest()
        verify_snapshot(db,'snap')
        db.execute("UPDATE quality SET accuracy=0.1")
        with pytest.raises(ValueError,match='integrity'):
            verify_snapshot(db,'snap')


def test_benchmark_summary_and_resources():
    result=summarize([dict(wall_seconds=2,cpu_seconds=1,peak_rss_bytes=100,io_delta={'rchar':8}),
                      dict(wall_seconds=4,cpu_seconds=3,peak_rss_bytes=200,io_delta={'rchar':12})])
    assert result['wall_seconds']=={'median':3,'min':2,'max':4}
    assert result['io_delta_median']=={'rchar':10}
    assert resources()['peak_rss_bytes']>0


def test_benchmark_rejects_output_inside_reference(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(['--mode','verify','--publication',str(tmp_path),'--out',str(tmp_path/'benchmark.json')])
    assert exc.value.code==2
    assert not (tmp_path/'benchmark.json').exists()
