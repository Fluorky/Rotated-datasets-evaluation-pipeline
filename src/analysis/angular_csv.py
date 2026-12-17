"""Model-first angular reports. No degree interpolation or implicit unit conversion."""
import csv
from pathlib import Path
import re
from statistics import mean

import numpy as np
from src.analysis.rotation_metrics import angle_grid, curve_metrics


def aggregate(values, step):
    grid = angle_grid(step)
    rows = np.asarray(values, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != len(grid):
        raise ValueError('Grid shape mismatch')
    if np.isinf(rows).any() or ((rows<0)|(rows>1)).any():
        raise ValueError('Expected accuracy fractions')
    eligible = rows[np.isfinite(rows).all(axis=1)]
    if not len(eligible):
        return np.full(len(grid),np.nan), (np.nan,)*3, 0
    scores = [curve_metrics(grid,row,step) for row in eligible]
    return np.array([mean(col) for col in eligible.T]), tuple(mean(col) for col in zip(*scores)), len(eligible)


def _validate_curve_identity(path, records):
    from src.analysis.comparisons import identity, family_key
    groups = set()
    for row in records:
        if row.get('family') or row.get('arch'):
            groups.add(family_key(row))
        model_key = identity(row.get('model',''))
        if all(model_key):
            groups.add(model_key)
    if len(groups)>1:
        raise ValueError('Select one family and transform before aggregation')
    if 'family_acc_vs_delta_' in Path(path).stem and groups:
        label = Path(path).stem.split('family_acc_vs_delta_',1)[1]
        if family_key({'family':label}) not in groups:
            raise ValueError('Curve identity disagrees with filename')


def _parse_curve_records(names, records):
    degrees = [k for k in names if k.lower() in ('delta','delta_deg','theta','theta_deg')]
    cols = [(int(k.lower().removeprefix('d')),k) for k in names if re.fullmatch(r'[dD]?\d+',k)]
    data = {}
    if degrees:
        measures = [k for k in names if k.lower() in ('acc','accuracy','acc_mean','mean_acc','avg','mean')]
        if len(degrees)!=1 or len(measures)!=1 or cols:
            raise ValueError('Ambiguous long curve schema')
        for row in records:
            key = row.get('model','').strip()
            d = float(row[degrees[0]])
            series = data.setdefault(key,{})
            if d in series:
                raise ValueError('Duplicate model/degree')
            series[d] = row[measures[0]]
    else:
        if not cols or len({d for d,_ in cols})!=len(cols):
            raise ValueError('Missing or duplicate angle columns')
        for row in records:
            key = row.get('model','').strip()
            if key in data:
                raise ValueError('Duplicate or unnamed model rows')
            data[key] = {d:row[k] for d,k in cols}
    if len(data)>1 and '' in data:
        raise ValueError('Missing model identity')
    return data


def _curve_grid(data, step):
    observed = set().union(*(set(r) for r in data.values()))
    grid = sorted(observed) if step is None else angle_grid(step)
    if observed-set(grid) or any(not 0<=d<=180 for d in observed):
        raise ValueError('Unexpected angle')
    rows = np.array([[float(data[m].get(d) or 'nan') for d in grid] for m in sorted(data)])
    if ((rows<0)|(rows>1)).any():
        raise ValueError('Expected fractions')
    return grid, rows


def _model_aggregation(records, data):
    from src.analysis.comparisons import identity
    levels = {r.get('aggregation', '').strip() for r in records}
    if len(levels) != 1 or not levels <= {'', 'model', 'family_mean'}:
        raise ValueError('Conflicting or unknown curve aggregation')
    individual = levels == {'model'}
    if individual and (not all(m and m.lower() != 'family' for m in data)
                       or any(not all(identity(m)) or not re.search(r'(?:linear|log)polar_', m, re.I) for m in data)):
        raise ValueError('Model curves require full model identity')
    if not individual and len(data) != 1:
        raise ValueError('Declare model aggregation before combining curves')
    return individual


def read_curves(path, step, sep=','):
    """Reindex declared bins, including absent long rows. None permits raw viewing only."""
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, delimiter=sep)
        names = reader.fieldnames or []
        if len(set(names)) != len(names):
            raise ValueError('Duplicate column')
        records = list(reader)
    if not records or any(None in r or None in r.values() for r in records):
        raise ValueError('Empty or ragged curves')
    _validate_curve_identity(path, records)
    data = _parse_curve_records(names, records)
    grid, rows = _curve_grid(data, step)
    individual = _model_aggregation(records, data)
    return np.asarray(grid), rows, individual


def display(path, step=None, sep=','):
    x,rows,_ = read_curves(path,step,sep)
    if len(rows)==1:
        return x,rows[0]
    if step is None:
        raise ValueError('Declare step for multi-model aggregation')
    return x,aggregate(rows,step)[0]


def report(path, step=15, sep=','):
    x,rows,individual = read_curves(path,step,sep)
    y,(auc,worst,sd),n = aggregate(rows,step)
    if not individual:
        # A family curve alone cannot recover the distribution of model minima.
        worst = sd = np.nan
        n = None  # population unknown, not one eligible model
    return x,y,auc,worst,sd,n


def family_file(directory, family, transform):
    pattern = re.compile(rf'family_acc_vs_delta_{re.escape(family)}[-_]{re.escape(transform)}(?:[-_]?polar)?\.csv', re.I)
    hits = [p for p in Path(directory).glob('*.csv') if pattern.fullmatch(p.name)]
    if len(hits)>1:
        raise ValueError('Ambiguous family curve files')
    return str(hits[0]) if hits else None
