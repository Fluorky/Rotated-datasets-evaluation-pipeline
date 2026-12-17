"""Role-aware epoch metrics. All accuracies are fractions until rendering."""
from decimal import Decimal
import math
from pathlib import Path
import re

import pandas as pd

NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
EPOCH = re.compile(r'\bepoch\s*[:#]?\s*(\d+)', re.I)
FIELD = re.compile(r'\b(?:(train(?:ing)?|trn|val(?:idation)?)[ _-]*)?'
                   r'(loss|accuracy|acc|top-?1)\s*[:=]\s*', re.I)
RATIO = re.compile(rf'(\d+)\s*/\s*(\d+)(?:\s*\(\s*({NUMBER})\s*%\s*\))?')
COLUMNS = ['epoch','loss','val_loss','acc','val_acc','correct','total','val_correct','val_total']


def accuracy(value):
    """Return fraction and optional integer counts. Bare values must be fractions."""
    value = value.strip()
    match = RATIO.fullmatch(value)
    if match:
        n, d = int(match[1]), int(match[2])
        if not 0 <= n <= d or not d:
            raise ValueError(f'Invalid accuracy counts: {value}')
        if match[3]:
            pct = Decimal(match[3])
            tolerance = Decimal('0.5').scaleb(pct.as_tuple().exponent)
            if not 0 <= pct <= 100 or abs(pct - Decimal(100*n)/d) > tolerance:
                raise ValueError(f'Conflicting ratio and percentage: {value}')
        return n/d, n, d
    match = re.fullmatch(rf'({NUMBER})\s*(%?)', value)
    if not match:
        raise ValueError(f'Invalid accuracy: {value}')
    fraction = float(match[1]) / (100 if match[2] else 1)
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError(f'Invalid accuracy: {value}')
    return fraction, None, None


# Timing and metric records use one epoch identity.  The historical percentage is
# retained separately from the exact fraction for the old SQLite/report API.
TIME_MARKER = re.compile(r'\b(?:Elapsed|Epoch)\s+time\s*:', re.I)
TIME_VALUE = re.compile(rf'({NUMBER})\s*(?:sec|s)\b', re.I)


def _parse_metric_fields(line, fields, markers, tagged, current, rows, train_order, errors, strict_metrics):
    role = None
    for i, field in enumerate(fields):
        if field[1]:
            role = 'val_' if field[1].lower().startswith('v') else ''
        if role is None:
            raise ValueError(f'Ambiguous metric role: {line}')
        loss = field[2].lower() == 'loss'
        key = role + ('loss' if loss else 'acc')
        epoch = tagged if tagged is not None else current
        if epoch is None:
            raise ValueError(f'Metric without epoch: {line}')
        end = min([m.start() for m in fields[i+1:]+markers if m.start() >= field.end()] or [len(line)])
        value = line[field.end():end].strip(' ,;|\t')
        if key == 'loss':
            if epoch in train_order:
                if strict_metrics:
                    raise ValueError(f'Duplicate training epoch {epoch}')
                errors.add('duplicate, gap or restart')
                current = epoch
                continue
            if not train_order and epoch not in (0,1):
                errors.add('ambiguous initial epoch')
            if train_order and epoch != train_order[-1]+1:
                errors.add('duplicate, gap or restart')
                if strict_metrics and epoch < train_order[-1]:
                    raise ValueError('Ambiguous training restart')
            train_order.append(epoch)
            current = epoch
            rows[epoch] = {'epoch':epoch, 'elapsed_time':None}
        if epoch not in rows:
            raise ValueError(f'Metric for unknown training epoch {epoch}')
        row = rows[epoch]
        if key in row:
            raise ValueError(f'Duplicate or conflicting {key} at epoch {epoch}')
        if loss:
            number = float(value)
            if not math.isfinite(number):
                raise ValueError('Nonfinite loss')
            row[key] = number
        else:
            fraction, correct, total = accuracy(value)
            row[key], row[role+'correct'], row[role+'total'] = fraction, correct, total
            if role == 'val_':
                ratio = RATIO.fullmatch(value)
                row['val_reported_pct'] = float(ratio[3]) if ratio and ratio[3] else fraction*100
    return current


def _record_epoch_timing(line, markers, fields, tagged, current, rows, errors):
    for marker in markers:
        if current is None or (tagged is not None and tagged != current) or (
                fields and marker.start() < fields[0].start()):
            errors.add('orphan timing')
            continue
        match = TIME_VALUE.match(line[marker.end():].lstrip())
        seconds = float(match[1]) if match else math.nan
        if rows[current]['elapsed_time'] is not None:
            errors.add('duplicate timing')
        elif not math.isfinite(seconds) or seconds <= 0:
            errors.add('invalid timing')
        else:
            rows[current]['elapsed_time'] = seconds


def parse_epoch_records(lines, *, strict_metrics=True):
    """Return (ordered records, checkpoint epoch, timing error).

    Explicit validation tags may refer to a previously seen epoch. Unqualified
    metrics have no role unless an explicit role occurred on the same line.
    Bad timing never becomes a valid duration. For ingestion only, repeated
    training headers are retained as a timing error rather than a second epoch.
    """
    rows = {}
    current = checkpoint = None
    train_order = []
    errors = set()
    configurations = 0
    for raw in lines:
        line = raw.strip()
        if line.lower().startswith('configuration:'):
            configurations += 1
            if configurations > 1 or rows:
                if strict_metrics:
                    raise ValueError('Ambiguous training restart')
                errors.add('multiple configurations')
            continue
        if line.upper().startswith(('[TEST]', 'TEST LOSS:')):
            continue
        tags = list(EPOCH.finditer(line))
        markers = list(TIME_MARKER.finditer(line))
        fields = list(FIELD.finditer(line))
        if not fields and not markers and 'model saved at' not in line.lower():
            continue
        if len(tags) > 1:
            raise ValueError(f'Ambiguous epoch tags: {line}')
        tagged = int(tags[0][1]) if tags else None
        current = _parse_metric_fields(line, fields, markers, tagged, current, rows,
                                       train_order, errors, strict_metrics)
        _record_epoch_timing(line, markers, fields, tagged, current, rows, errors)
        if 'model saved at' in line.lower():
            checkpoint = tagged if tagged is not None else current
            if checkpoint is not None and checkpoint not in rows:
                raise ValueError('Checkpoint references an unknown training epoch')
    ordered = [rows[k] for k in sorted(rows)]
    if any(row['elapsed_time'] is None for row in ordered):
        errors.add('missing timing')
    return ordered, checkpoint, ', '.join(sorted(errors)) or None


def parse_training_lines(lines):
    rows, checkpoint, _ = parse_epoch_records(lines)
    frame = pd.DataFrame(rows, columns=COLUMNS)
    for name in COLUMNS[5:]:
        frame[name] = pd.array([row.get(name) for row in rows], dtype='Int64')
    return frame, checkpoint


def parse_training_log(path):
    return parse_training_lines(Path(path).read_text(encoding='utf-8-sig').splitlines())
