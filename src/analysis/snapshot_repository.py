"""Read-only, verified snapshot boundary for reporting services."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sqlite3
from typing import NamedTuple
from src.utils.db_handler import SCHEMA_VERSION, verify_snapshot


class SnapshotScope(NamedTuple):
    dataset: str
    panel: str
    metric: str
    snapshot: str


class QualityRow(NamedTuple):
    model: str
    accuracy: float
    checkpoint_path: str | None


class RunRow(NamedTuple):
    model: str
    checkpoint_path: str | None
    seconds: float | None
    error: str | None


class SourceRow(NamedTuple):
    kind: str
    path: str
    sha256: str


@dataclass(frozen=True)
class SnapshotData:
    scope: SnapshotScope
    quality: tuple[QualityRow, ...]
    runs: tuple[RunRow, ...]
    sources: tuple[SourceRow, ...]


def read_snapshot(db_path: str | Path, snapshot: str) -> SnapshotData:
    """Materialize one pinned snapshot without creating or changing a DB."""
    uri = Path(db_path).resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute('BEGIN')
        if db.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
            raise ValueError("Expected a V5.4 database")
        scope = db.execute('SELECT dataset,panel,metric,snapshot FROM snapshots WHERE snapshot=?',
                           (snapshot,)).fetchone()
        if not scope:
            raise ValueError('Unknown or retired snapshot')
        verify_snapshot(db, snapshot)
        quality = tuple(QualityRow(*r) for r in db.execute(
            'SELECT model,accuracy,checkpoint_path FROM quality WHERE snapshot=? ORDER BY model,scenario',
            (snapshot,)))
        runs = tuple(RunRow(*r) for r in db.execute(
            'SELECT model,checkpoint_path,seconds,error FROM runs WHERE snapshot=?', (snapshot,)))
        sources = tuple(SourceRow(*r) for r in db.execute(
            'SELECT kind,path,sha256 FROM sources WHERE snapshot=? ORDER BY path', (snapshot,)))
    return SnapshotData(SnapshotScope(*scope), quality, runs, sources)
