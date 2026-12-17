"""Regressions for concrete external audit findings."""
from contextlib import closing
import sqlite3

import pandas as pd
import pytest

from src.scripts import regenerate_rotation_results as regen
from src.utils import db_handler


def test_table_helpers_treat_input_as_one_identifier(tmp_path, capsys):
    path = tmp_path / 'db.sqlite'
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('CREATE TABLE protected (x TEXT)')
        db.execute("INSERT INTO protected VALUES ('private sentinel')")
        db.execute('CREATE TABLE "name with ""quote" (x TEXT)')
        db.execute('INSERT INTO "name with ""quote" VALUES (123)')
    db_handler.show_table('name with "quote', str(path))
    assert '123' in capsys.readouterr().out
    db_handler.show_table('protected WHERE 1=1 --', str(path))
    assert 'private sentinel' not in capsys.readouterr().out
    db_handler.drop_table('protected; --', str(path))
    db_handler.drop_table('name with "quote', str(path))
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT x FROM protected').fetchone() == ('private sentinel',)
        assert not db.execute('SELECT 1 FROM sqlite_master WHERE name=?', ('name with "quote',)).fetchone()


@pytest.mark.parametrize('bad', ['', 'bad\x00name', None, 42])
def test_table_drop_rejects_invalid_identifier_before_opening_db(tmp_path, bad):
    path = tmp_path / 'db.sqlite'
    with pytest.raises(ValueError, match='Invalid table name'):
        db_handler.drop_table(bad, str(path))
    assert not path.exists()


def test_auc_consistency_guard_raises_on_invalid_family_mean(tmp_path, monkeypatch):
    frame = pd.DataFrame([
        ('VGG19', 'linear', model, angle, score)
        for model, score in [('a', .25), ('b', .75)]
        for angle in [0, 90, 180]
    ], columns=['family', 'polar', 'model', 'angle', 'accuracy'])
    # Deliberately break the linearity of the computed AUC.
    monkeypatch.setattr(regen, 'curve_metrics', lambda x, y, **kw: (float(y.mean() ** 2), 0., 0.))
    with pytest.raises(ValueError, match='Family AUC'):
        regen.summarize(frame, 'angle', [0, 90, 180], tmp_path, 'guard')
