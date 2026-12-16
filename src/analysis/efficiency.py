"""One exact experiment join for reports and plots. No label inference."""
import csv
import hashlib
import json
import math
from pathlib import Path

KEY = ('dataset', 'panel', 'metric', 'snapshot', 'model', 'checkpoint_path')
TOLERANCE = 1e-12


def _index(rows):
    index = {}
    seen = set()
    for row in rows:
        key = tuple(row[k] for k in KEY)
        if not all(key[:-1]) or key[:-1] in seen:
            raise ValueError(f'Missing or ambiguous identity: {key}')
        seen.add(key[:-1])
        index[key] = row
    return index


def join(quality, timing):
    q, t = _index(quality), _index(timing)
    matches = {k for k in q.keys() & t.keys() if k[-1]}
    rows = []
    for k in sorted(matches):
        avg, seconds = float(q[k]['avg']), float(t[k]['time_s'])
        if not (0 <= avg <= 1 and math.isfinite(seconds) and seconds > 0):
            raise ValueError(f'Invalid accuracy or duration for {k}')
        expected = avg / seconds
        perf = float(t[k].get('avg_perf', expected))
        if not math.isfinite(perf) or perf < 0 or not math.isclose(perf, expected, rel_tol=0, abs_tol=TOLERANCE):
            raise ValueError(f'Inconsistent avg_perf for {k}')
        rows.append(dict(t[k], avg=avg, time_s=seconds, avg_perf=expected))
    return (rows, sorted(q[k]['model'] for k in q.keys() - matches),
            sorted(t[k]['model'] for k in t.keys() - matches))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_report(root, dataset=None, metric=None):
    root = Path(root)
    manifest = json.loads((root / 'MANIFEST.json').read_text(encoding='utf8'))
    if manifest.get('version') not in ('5.2', '5.4'):
        raise ValueError('Unsupported ranking manifest version')
    if manifest.get('version') == '5.4':
        from src.analysis.provenance import _files
        if _files(root) != manifest['files']:
            raise ValueError('Modified, missing or unexpected ranking artifact')
    if ((dataset and dataset != manifest['dataset']) or
            (metric and metric != manifest['metric'])):
        raise ValueError('Wrong report scope')

    def read(name):
        path = root / name
        if digest(path) != manifest['files'][name]:
            raise ValueError(f'Stale or modified file: {path}')
        with path.open(encoding='utf8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        if any(r[k] != manifest[k] for r in rows for k in KEY[:4]):
            raise ValueError(f'Scope mismatch in {path}')
        return rows

    rows, missing, extra = join(read('ranking_quality.csv'), read('ranking_timeaware_avgperf.csv'))
    print('Quality without verified timing:', missing, 'Timing without quality:',
          extra + manifest['unmatched_timing'])
    if extra or missing != manifest['unmatched_quality']:
        raise ValueError('Unexplained unmatched records')
    return rows
