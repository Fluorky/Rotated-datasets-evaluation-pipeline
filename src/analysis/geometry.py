"""Labeled train-by-test scenario matrices with optional fixed-angle projection."""
import csv
from pathlib import Path
import numpy as np
import pandas as pd
from src.analysis.rotation_metrics import validate_scenario, circular_delta, fixed_angle


def validate(frame):
    if frame.empty:
        raise ValueError('Empty scenario matrix')
    for axis in (frame.index, frame.columns):
        normalized = [validate_scenario(s) for s in axis]
        if len(set(normalized)) != len(axis):
            raise ValueError('Duplicate scenario')
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError('Missing or invalid accuracy fraction')
    return frame


def load_matrix(path, unit='fraction', *, legacy_train_rows=False):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        rows = list(reader)
    if len(header)<2 or not rows:
        raise ValueError('Empty scenario matrix')
    if header[0] != 'train/test' and not (legacy_train_rows and header[0] == ''):
        raise ValueError("Expected train/test axis marker or explicit legacy train rows")
    if any(len(row) != len(header) for row in rows):
        raise ValueError('Ragged matrix')
    if unit not in ('fraction','percent'):
        raise ValueError('Declare fraction or percent')
    frame = pd.DataFrame([r[1:] for r in rows], index=[r[0] for r in rows],
                         columns=header[1:], dtype=float)
    return validate(frame / (100 if unit == 'percent' else 1))


def delta_stats(frame):
    """Descriptive fixed-pair means only. Never assign degrees to mixed scenarios."""
    from collections import defaultdict
    from statistics import mean, pstdev
    groups = defaultdict(list)
    for train, row in validate(frame).iterrows():
        for test, value in row.items():
            distance = circular_delta(fixed_angle(train), fixed_angle(test))
            if distance is not None:
                groups[distance].append(float(value))
    rows = [(d, mean(v), pstdev(v), len(v)) for d,v in sorted(groups.items())]
    return pd.DataFrame(rows, columns=['delta','accuracy','pair_sd','count']).set_index('delta')
