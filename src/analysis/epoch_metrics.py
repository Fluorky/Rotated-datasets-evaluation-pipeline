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


def parse_training_log(path):
    return parse_training_lines(Path(path).read_text(encoding='utf-8-sig').splitlines())


def parse_training_lines(lines):
    rows = {}
    epoch = checkpoint = None
    last_train = -1
    configurations = 0
    for line in lines:
        if line.lstrip().lower().startswith('configuration:'):
            configurations += 1
            if configurations > 1 or rows:
                raise ValueError("Ambiguous training restart")
            continue
        if line.lstrip().upper().startswith(('[TEST]', 'TEST LOSS:')):
            continue
        tags = list(EPOCH.finditer(line))
        if len(tags) > 1:
            raise ValueError(f'Ambiguous epoch tags: {line}')
        if tags:
            epoch = int(tags[0][1])
        if epoch is None:
            continue
        if 'model saved at' in line.lower():
            checkpoint = epoch
        role = 'val_' if re.match(r'(?i)^\s*(?:\[epoch[^]]*\]\s*)?val(?:idation)?\b',line) else None
        fields = list(FIELD.finditer(line))
        for i, field in enumerate(fields):
            if field[1]:
                role = 'val_' if field[1].lower().startswith('v') else ''
            if role is None:
                raise ValueError(f'Ambiguous metric role at epoch {epoch}: {line}')
            loss = field[2].lower() == 'loss'
            key = role + ('loss' if loss else 'acc')
            row = rows.setdefault(epoch, {'epoch':epoch})
            if key in row:
                raise ValueError(f'Duplicate or conflicting {key} at epoch {epoch}')
            end = fields[i+1].start() if i+1 < len(fields) else len(line)
            value = line[field.end():end].strip(' ,;|\t')
            if loss:
                if key == 'loss' and epoch < last_train:
                    raise ValueError('Ambiguous training restart')
                if key == 'loss':
                    last_train = epoch
                row[key] = float(value)
                if not math.isfinite(row[key]):
                    raise ValueError('Nonfinite loss')
            else:
                row[key], row[role+'correct'], row[role+'total'] = accuracy(value)
    frame = pd.DataFrame([rows[k] for k in sorted(rows)], columns=COLUMNS)
    for name in COLUMNS[5:]:
        frame[name] = pd.array([rows[k].get(name) for k in sorted(rows)], dtype='Int64')
    return frame, checkpoint
