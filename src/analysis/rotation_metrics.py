"""Shared angular metrics. Historical midpoint is a scenario proxy, not a sample angle.

Preserves v4 midpoint semantics (including upright-containing merged fixed sets).
Use fixed_angle for unambiguous single-orientation comparisons.
"""
from collections import defaultdict
from functools import lru_cache
from statistics import mean
import re
import numpy as np

ANGLE_TOKEN = re.compile(r'(?i)(?:rotated-(\d+)(?:-(\d+))?)|(?:range[_-](\d+)[_-](\d+))|(?:full[_-]0[_-]360)')
TRAIN_TEST_SEPARATOR = re.compile(r'(?i)_test_on_')
MODEL_SUFFIX = re.compile(r'(?i)(?:linear|log)polar_(.+)$')
SCENARIO = re.compile(r'(?i)(?:dataset_[\w-]+_non_rotated|rotated-\d+(?:-\d+)?|(?:(?:[\w-]+[/\\])|merged_datasets_)?merged_(?:fixed_(?:30|45|all)|range_(?:full_)?\d+_\d+)(?:_plus_non_rotated)?)')


def split_train_test_case(case):
    parts = TRAIN_TEST_SEPARATOR.split(case)
    if len(parts) == 1 and case:
        return None, case
    if len(parts) != 2 or not all(parts):
        raise ValueError(f'Invalid train/test name: {case!r}')
    return tuple(parts)


def canonical_scenario(name):
    """Normalize only the known path encoding, never silently fix historical typos."""
    s = name.lower().replace('\\', '/').replace('merged_datasets/', 'merged_datasets_')
    if s.startswith('merged_datasets_'):
        s = s[len('merged_datasets_'):]
    return s


def validate_scenario(name):
    if not isinstance(name, str):
        raise ValueError(f'Invalid scenario: {name!r}')
    return (_validate_scenario_text(name) if type(name) is str
            else _validate_scenario_text.__wrapped__(name))


@lru_cache(maxsize=4096)
def _validate_scenario_text(name):
    if not SCENARIO.fullmatch(name):
        raise ValueError(f'Invalid scenario: {name!r}')
    iv = interval_from_token(name)
    if iv is not None and not all(0 <= v <= 360 for v in iv):
        raise ValueError(f'Invalid scenario angle: {name!r}')
    return canonical_scenario(name)


def rotation_names_for_eval(model, case):
    train, test = split_train_test_case(case)
    suffix = MODEL_SUFFIX.search(model)
    if suffix:
        expected = suffix[1]
        expected_id = validate_scenario(expected)
        if train is not None and validate_scenario(train) != expected_id:
            raise ValueError(f'Train/test prefix mismatch: {model!r}, {case!r}')
        validate_scenario(test)
        return train or expected, test
    if train is not None:
        validate_scenario(train)
        validate_scenario(test)
    return train or model, test


def interval_from_token(name):
    # Do not cache non-string inputs or exceptions. Only immutable geometry.
    return _interval_from_text(name) if type(name) is str else _interval_from_text.__wrapped__(name)


@lru_cache(maxsize=4096)
def _interval_from_text(name):
    if TRAIN_TEST_SEPARATOR.search(name):
        raise ValueError('Split train/test before parsing an angle')
    s = name.lower()
    m = ANGLE_TOKEN.search(s)
    if not m:
        return (0., 0.) if 'non_rotated' in s else None
    if m[1]:
        return float(m[1]), float(m[2] or m[1])
    if m[3]:
        return float(m[3]), float(m[4])
    return 0., 360.


def center_deg(interval):
    a, b = interval
    return (a + b) / 2 if b >= a else (a + (b + 360 - a) / 2) % 360


def midpoint(name):
    iv = interval_from_token(name)
    return center_deg(iv) % 360 if iv is not None else None


def fixed_angle(name):
    if re.fullmatch(r'dataset_[\w-]+_non_rotated', name, re.I):
        return 0
    m = re.fullmatch(r'rotated-(\d+)', name, re.I)
    return int(m[1]) % 360 if m and int(m[1]) <= 360 else None


def circular_delta(a, b):
    if a is None or b is None:
        return None
    d = abs(a-b) % 360
    return min(d, 360-d)


def delta_deg(train, test):
    return circular_delta(midpoint(train), midpoint(test))


def angle_grid(step, maximum=180):
    if isinstance(step, bool) or not isinstance(step, (int, np.integer)) or step <= 0 or maximum % step:
        raise ValueError(f'theta_step must be a positive integer divisor of {maximum}: {step!r}')
    return list(range(0, maximum+1, step))


def bin_delta(d, step=15):
    angle_grid(step)
    return None if d is None else min(int(round(d/step)*step), 180)


def curve_metrics(xs, ys, step=15):
    """Full, uniform 0..180 grid only; missing observations yield NaN metrics."""
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    nan = float('nan')
    expected = angle_grid(step)
    if np.any((y < 0) | (y > 1)):
        raise ValueError('Accuracy must be in [0, 1]')
    if not np.array_equal(x, expected) or y.shape != x.shape or not np.isfinite(y).all():
        return nan, nan, nan
    dx = np.diff(x)
    return float(np.sum((y[:-1]+y[1:])*dx/2)/180), float(y.min()), float(y.std())


def curve_from_pairs(train, pairs, step=15):
    xs = angle_grid(step)
    buckets = defaultdict(list)
    seen = set()
    for test, accuracy in pairs:
        if not np.isfinite(accuracy) or not 0 <= accuracy <= 1:
            raise ValueError(f'Invalid accuracy: {accuracy}')
        prefix, actual = split_train_test_case(test)
        suffix = MODEL_SUFFIX.search(train)
        expected = suffix[1] if suffix else train
        if prefix is not None and canonical_scenario(prefix) not in {canonical_scenario(expected), canonical_scenario(train)}:
            raise ValueError(f'Train/test prefix mismatch: {train}, {test}')
        validate_scenario(actual)
        key = canonical_scenario(actual)
        if key in seen:
            raise ValueError(f'Duplicate test scenario: {actual}')
        seen.add(key)
        b = bin_delta(delta_deg(expected, actual), step)
        if b is not None:
            buckets[b].append(accuracy)
    ys = [mean(buckets[b]) if buckets[b] else float('nan') for b in xs]
    return xs, ys, curve_metrics(xs, ys, step)


def same_scenario(model, case):
    train, test = rotation_names_for_eval(model, case)
    # Unknown model metadata cannot establish a same-distribution comparison.
    try:
        return validate_scenario(train) == validate_scenario(test)
    except ValueError:
        iv = interval_from_token(train)
        # Legacy model identifiers with a known scenario suffix.
        suffix = re.search(r'(?i)(dataset_[\w-]+_non_rotated|rotated-\d+(?:-\d+)?)$', train)
        if iv is not None and suffix:
            try:
                return validate_scenario(suffix[1]) == validate_scenario(test)
            except ValueError:
                pass
        return None


def parse_optuna_test_results(path):
    """One run, one train scenario; explicit '%' always means percentage."""
    from src.analysis.epoch_metrics import accuracy
    pattern = re.compile(r'^\s*\[TEST\]\s+(\S+)\s+loss\s*=\s*\S+\s+acc\s*=\s*(.+?)\s*$', re.I)
    results = {}
    seen = set()
    train = None
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        match = pattern.fullmatch(line)
        if not match:
            if line.lstrip().upper().startswith('[TEST]'):
                raise ValueError(f'Malformed test record in {path}: {line}')
            continue
        label, value = match.groups()
        tr, te = split_train_test_case(label)
        if tr is None:
            raise ValueError(f'Missing train/test separator in {path}: {label}')
        validate_scenario(te)
        suffix = MODEL_SUFFIX.search(tr)
        validate_scenario(suffix[1] if suffix else tr)
        acc, _, _ = accuracy(value)
        if train is not None and train != tr:
            raise ValueError(f'Mixed training scenarios in {path}')
        if canonical_scenario(te) in seen:
            raise ValueError(f'Duplicate test scenario in {path}: {te}')
        seen.add(canonical_scenario(te))
        train = tr
        results[te] = acc
    return train, results


def validate_scenario_config(config):
    """Reject malformed/duplicate names and references outside the train panel."""
    if not isinstance(config, dict) or not config:
        raise ValueError('Scenario config must be a nonempty object')
    keys = [validate_scenario(k) for k in config]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate normalized training scenarios')
    allowed = set(keys)
    for key, tests in config.items():
        if not isinstance(tests, list) or not tests:
            raise ValueError(f'No test scenarios for {key}')
        ids = [validate_scenario(t) for t in tests]
        if len(set(ids)) != len(ids):
            raise ValueError(f'Duplicate test scenario for {key}')
        if not set(ids) <= allowed or validate_scenario(key) not in ids:
            raise ValueError(f'Unknown test scenario or missing self-test for {key}')
    return config


def load_scenario_config(path):
    import json

    def unique_pairs(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError(f'Duplicate JSON key: {k}')
            result[k] = v
        return result
    with open(path, encoding='utf-8') as f:
        return validate_scenario_config(json.load(f, object_pairs_hook=unique_pairs))
