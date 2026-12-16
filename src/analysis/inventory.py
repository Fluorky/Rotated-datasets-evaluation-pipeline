"""Explicit expected model/test panels. Observations never define completeness."""
import json
import re
from pathlib import Path

from src.analysis.comparisons import dataset_of, identity
from src.analysis.rotation_metrics import rotation_names_for_eval, validate_scenario


def model_dataset(model):
    """Require a dataset prefix plus agreement of all other dataset tokens."""
    prefix = re.match(r"(?i)^(gtsrb(?:[-_]rgb)?|mnist|lego)(?=[-_]|$)", model)
    if not prefix:
        return None
    result = prefix[1].upper().replace("-", "_")
    if dataset_of(model) != result:
        raise ValueError(f"Conflicting dataset labels: {model}")
    return result


def pair_key(dataset, model, case):
    train, test = rotation_names_for_eval(model, case)
    if model_dataset(model) != dataset or dataset_of(model, train, test) != dataset:
        raise ValueError(f'Conflicting dataset identity: {model}/{case}')
    return model, validate_scenario(test)


def load_expected(path, dataset, panel):
    spec = json.loads(Path(path).read_text(encoding='utf8'))
    if spec.get('schema') != 1 or spec.get('panel') != panel:
        raise ValueError('Wrong expected panel schema or scope')
    record = spec['datasets'][dataset]
    models = record['models']
    if not models or type(record['classes']) is not int or record['classes'] <= 0:
        raise ValueError('Invalid expected inventory')
    pairs = set()
    for model, tests in models.items():
        if isinstance(tests, str):
            tests = record.get('test_panels', {}).get(tests)
        if not isinstance(tests, list) or not tests or not all(identity(model)):
            raise ValueError(f'Invalid expected model: {model}')
        for test in tests:
            key = pair_key(dataset, model, test)
            if key in pairs:
                raise ValueError(f'Duplicate expected pair: {key}')
            pairs.add(key)
    return pairs, record['classes']


def require_complete(observed, expected):
    observed = list(observed)
    actual = set(observed)
    if len(actual) != len(observed):
        raise ValueError('Conflicting observed inventory: duplicate normalized pair')
    missing, extra = expected-actual, actual-expected
    if missing or extra:
        raise ValueError(f'Panel mismatch: {len(missing)} missing, {len(extra)} unexpected; '
                         f'examples: {sorted(missing)[:3]} / {sorted(extra)[:3]}')
