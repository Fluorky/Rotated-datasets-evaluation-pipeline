"""Validated identities and comparison scope for archived Optuna reports."""
import csv
from functools import lru_cache
import math
from pathlib import Path
import re
from statistics import mean

from src.analysis.rotation_metrics import (
    curve_from_pairs, fixed_angle, parse_optuna_test_results,
    MODEL_SUFFIX, validate_scenario,
)


@lru_cache(maxsize=8192)
def _label_tokens(pattern, label):
    # Immutable result, bounded by individual labels (not model/test pairs).
    return frozenset(re.sub('[-_ ]', '', m.lower())
                     for m in re.findall(r'(?i)(?<![a-z0-9])(?:'+pattern+r')(?![a-z0-9])', label))


def _token(pattern, labels):
    found = set()
    for label in labels:
        if label:
            tokens = (_label_tokens(pattern, label) if type(label) is str
                      else _label_tokens.__wrapped__(pattern, label))
            found.update(tokens)
    if len(found)>1:
        raise ValueError(f'Conflicting identities: {sorted(found)}')
    return next(iter(found), None)


def identity(*labels):
    return (_token(r'(?:cy)?(?:vgg19|resnet56)', labels),
            _token(r'(?:log|linear)[-_ ]?polar', labels))


def architecture(label):
    arch,_ = identity(label)
    return {token.lower():token for token in ('VGG19','CyVGG19','ResNet56','CyResNet56')}.get(arch,'Other')


def dataset_of(*labels):
    value = _token(r'gtsrb(?:[_-]?rgb)?|mnist|lego', labels)
    if value:
        return 'GTSRB_RGB' if value=='gtsrbrgb' else value.upper()


def family_key(row):
    labels = [row.get(k,'').strip() for k in ('arch','family','model')]
    variants = [row.get(k,'').strip() for k in ('polar','act','transform')]
    for label in labels:
        match = re.fullmatch(r'((?:cy)?(?:vgg19|resnet56))[-_](linear|log)',label,re.I)
        if match:
            variants.append(match[2])
    for v in variants:
        if v and not re.fullmatch(r'(?:linear|log)(?:[-_ ]?polar)?',v,re.I):
            raise ValueError(f'Invalid transform: {v}')
    key = identity(*labels, *(v+'polar' if v.lower() in ('linear','log') else v for v in variants))
    if not all(key):
        raise ValueError(f'Incomplete family identity: {row}')
    return key


def check_run(path, train, dataset):
    path = Path(path)
    text = path.read_text(encoding='utf-8-sig')
    labels = [path.stem, train, *re.findall(r'(?im)^Training\s+([^\n]+)',text),
              *re.findall(r'(?im)^\[TEST\]\s+(\S+)',text)]
    key = identity(*labels)
    if not all(key) or dataset_of(*labels)!=dataset.upper().replace('-','_'):
        raise ValueError(f'Unresolved or conflicting run identity: {path}')
    return key


def paired(train, tests, baseline_train, baseline):
    panels = []
    for label, values in ((train,tests),(baseline_train,baseline)):
        suffix = MODEL_SUFFIX.search(label)
        if fixed_angle(suffix[1] if suffix else label) != 0:
            raise ValueError('Both runs must use upright training')
        panel = {validate_scenario(t) for t in values}
        if len(panel) != len(values) or not panel:
            raise ValueError('Invalid paired panel')
        panels.append(panel)
    if panels[0] != panels[1]:
        raise ValueError('Different normalized test panels')
    return True


def family_summary(path, print_mapping=False, dataset=None):
    if path is None:
        return {}
    result = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError('Missing or duplicate CSV fields')
        for row in reader:
            if None in row or None in row.values():
                raise ValueError('Ragged family CSV')
            key = family_key(row)
            if key in result:
                raise ValueError(f'Duplicate family baseline: {key}')
            if row.get('aggregation') and row['aggregation'] not in ('family_mean','mean_of_model_metrics'):
                raise ValueError('Unsupported aggregation')
            if dataset and row.get('dataset') and row['dataset'].upper()!=dataset.upper():
                raise ValueError('Wrong baseline dataset')
            if row.get('metric','micro').lower()!='micro':
                raise ValueError('Wrong baseline metric')
            entry = {}
            unit = row.get('unit','fraction')
            if unit not in ('fraction','percent'):
                raise ValueError('Unknown accuracy unit')
            for name,aliases in (('avg',('avg','avg_mean')),('auc',('auc','auc_theta_mean','auc_theta_norm')),
                                 ('worst',('worst','acc_worst_mean'))):
                vals = [float(row[k])/(100 if unit=='percent' else 1) for k in aliases if row.get(k)]
                if len(vals)>1 or any(not 0<=v<=1 for v in vals):
                    raise ValueError(f'Ambiguous or invalid {name}')
                if vals:
                    entry[name] = vals[0]
            result[key] = entry
    if print_mapping:
        print(sorted(result))
    return result


def load_family_curve_baseline(family_dir, arch, act, step=None):
    """The legacy one-curve API returns a descriptive integral only."""
    from src.analysis.angular_csv import family_file, report, read_curves
    file = family_file(family_dir,arch,act.removesuffix('polar'))
    if not file:
        return None
    if step is None:
        # Legacy inspection only. Production callers always supply the protocol.
        x,_,_ = read_curves(file,None)
        if len(x)<3 or not float(x[1]).is_integer() or x[1]<=0 or 180%x[1]:
            return None
        step = int(x[1])
    _,_,auc,_,_,n = report(file,step)
    return (None,auc,None) if math.isfinite(auc) else None


def metrics(train, tests, step):
    _,_,(auc,worst,sd) = curve_from_pairs(train,tests.items(),step)
    return dict(avg=mean(tests.values()),auc=auc,worst=worst,sd=sd)


def upright_baseline(db_path, snapshot, dataset, key):
    """Read only one explicitly pinned, recomputable baseline configuration."""
    from contextlib import closing
    import sqlite3
    from src.analysis.rotation_metrics import rotation_names_for_eval
    from src.utils.db_handler import SCHEMA_VERSION, verify_snapshot
    uri = Path(db_path).resolve().as_uri()+'?mode=ro'
    with closing(sqlite3.connect(uri,uri=True)) as db:
        db.execute('BEGIN')
        if db.execute('PRAGMA user_version').fetchone()[0]!=SCHEMA_VERSION:
            raise ValueError('Legacy/unverified baseline database')
        scope = db.execute('SELECT dataset,panel,metric FROM snapshots WHERE snapshot=?',(snapshot,)).fetchone()
        if scope != (dataset,'publication','micro'):
            raise ValueError('Baseline scope mismatch')
        verify_snapshot(db, snapshot)
        grouped = {}
        for model,case,value in db.execute('SELECT model,scenario,accuracy FROM quality WHERE snapshot=?',(snapshot,)):
            if identity(model)!=key:
                continue
            train,test = rotation_names_for_eval(model,case)
            if fixed_angle(train)!=0:
                continue
            tests = grouped.setdefault((model,train),{})
            if test in tests:
                raise ValueError('Duplicate baseline scenario')
            tests[test] = value
    if len(grouped)!=1:
        raise ValueError('Missing or ambiguous upright configuration')
    ((model,train),tests), = grouped.items()
    return model,train,tests


def compare_run(path, dataset, step, db, snapshot):
    """A trusted caller must provide a content-bound declaration for paired output."""
    import hashlib
    import json
    train,tests = parse_optuna_test_results(path)
    if not train or not tests:
        raise ValueError('No Optuna observations')
    key = check_run(path,train,dataset)
    tr_suffix = MODEL_SUFFIX.search(train)
    if fixed_angle(tr_suffix[1] if tr_suffix else train) != 0:
        raise ValueError('Expected upright training')
    metadata = path.with_suffix('.protocol.json')
    if not metadata.exists():
        return 'legacy/unverified',{},None
    def unique(items):
        data = dict(items)
        if len(data) != len(items):
            raise ValueError('Duplicate protocol field')
        return data

    declaration = json.loads(metadata.read_text(encoding='utf8'), object_pairs_hook=unique)
    required = dict(dataset=dataset,arch=key[0],transform=key[1],metric='micro',
                    protocol='historical_midpoint',step=step,aggregation='scenario_mean',
                    baseline_snapshot=snapshot,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if any(declaration.get(k)!=v for k,v in required.items()):
        raise ValueError('Protocol declaration mismatch')
    model,base_train,base_tests = upright_baseline(db,snapshot,dataset,key)
    paired(train,tests,base_train,base_tests)
    return 'paired_scenarios',metrics(base_train,base_tests,step),model


def write_comparisons(dataset, logs_dir, out_dir, family_summary_path=None, step=15,
                      print_mapping=False, family_dir=None, db=None, snapshot=None):
    from src.analysis.rotation_metrics import angle_grid
    angle_grid(step)
    dataset = dataset.upper().replace('-','_')
    summaries = family_summary(family_summary_path,print_mapping,dataset)
    rows = []
    for path in sorted(Path(logs_dir).glob('*.log')):
        if dataset_of(path.stem)!=dataset:
            continue
        train,tests = parse_optuna_test_results(path)
        if not tests:
            continue
        key = check_run(path,train,dataset)
        result = metrics(train,tests,step)
        model = None
        if db is not None:
            status,base,model = compare_run(path,dataset,step,db,snapshot)
        else:
            base = summaries.get(key,{})
            if not base and family_dir:
                curve = load_family_curve_baseline(family_dir,*key,step=step)
                if curve:
                    base = {'auc':curve[1]}
            status = 'descriptive_family_legacy/unverified' if base else 'run_only'
        row = dict(run=path.name,arch=key[0],act=key[1],dataset=dataset,comparison=status,
                   baseline_model=model,baseline_snapshot=snapshot if model else None,
                   train=train,n_tests=len(tests),unit='fraction',protocol='historical_midpoint',
                   theta_step=step,aggregation='scenario_mean',metric='micro' if model else 'unverified')
        for metric,display in [('avg','avg'),('auc','AUC_theta'),('worst','worst'),('sd','sd_theta')]:
            value = result[metric]
            reference = base.get(metric)
            delta = value-reference if model and reference is not None else math.nan
            row[display] = value if math.isfinite(value) else None
            row['base_'+metric] = reference if reference is not None and math.isfinite(reference) else None
            row['Δ'+('AUC' if metric=='auc' else metric)] = delta if math.isfinite(delta) else None
        rows.append(row)
    prefix = 'optuna_delta_'+dataset.lower() if db is None else 'optuna_vs_baseline_nonrot_'+dataset
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True,exist_ok=True)
    file = out_dir/(prefix+'_micro.csv')
    if not rows:
        raise ValueError(f'No eligible test logs for {dataset}')
    with file.open('w',encoding='utf8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return file,len(rows)
