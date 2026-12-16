"""Diagnostic rankings on explicitly matched train and test panels.

The publication's historical broad-scenario metrics remain unchanged. Legacy
heatmaps have no verified snapshot identity and require explicit opt-in.
"""
from pathlib import Path

import pandas as pd

from src.analysis.comparisons import identity, dataset_of
from src.analysis.geometry import load_matrix
from src.analysis.rotation_metrics import canonical_scenario, rotation_names_for_eval
from src.analysis.provenance import file_sha256, write_manifest, verify_manifest
from src.analysis.report_publication import new_report


def _category(name):
    return next((p for p in ('dataset','merged','rotated') if name.lower().startswith(p)), 'other')


def _legacy_rows(base,dataset):
    rows = []
    sources = {}
    groups = set()
    for path in sorted(base.glob('accuracy_matrix_*.csv')):
        group = identity(path.stem.removeprefix('accuracy_matrix_'))
        if not all(group) or group in groups:
            raise ValueError(f'Invalid or duplicate model group: {path.name}')
        groups.add(group)
        digest = file_sha256(path)
        frame = load_matrix(path)
        if file_sha256(path) != digest:
            raise ValueError(f'Matrix changed during read: {path.name}')
        sources[path.name] = digest
        for train,row in frame.iterrows():
            for test,acc in row.items():
                declared = dataset_of(train,test)
                if declared is not None and declared!=dataset:
                    raise ValueError('Legacy matrix scenario belongs to another dataset')
                rows.append(dict(group='_'.join(group), train=canonical_scenario(train),
                                 test=canonical_scenario(test), run='', accuracy=float(acc)))
    if not rows:
        raise ValueError('No accuracy matrices')
    return pd.DataFrame(rows),sources


def _publication_rows(root,dataset):
    from src.scripts.reproduce_publication import verify_publication
    record = verify_publication(root)
    if dataset not in record['scope']['datasets']:
        raise ValueError('Dataset is not present in the publication')
    relative = f'{dataset}/raw_pairs.csv'
    path = root/relative
    rows = []
    raw = pd.read_csv(path)
    for row in raw.itertuples(index=False):
        train,test = rotation_names_for_eval(row.model,row.test_case_raw)
        group = identity(row.model)
        if not all(group):
            raise ValueError(f'Unknown architecture/transform: {row.model}')
        rows.append(dict(group='_'.join(group),train=canonical_scenario(train),
                         test=canonical_scenario(test),run=row.model,accuracy=row.accuracy))
    sources = {'MANIFEST.json':file_sha256(root/'MANIFEST.json'), relative:record['files'][relative]}
    if file_sha256(path) != sources[relative]:
        raise ValueError('Publication pair export changed during read')
    return pd.DataFrame(rows),sources,record['snapshots'][dataset]


def summarize_rows(rows):
    """Return deterministic tables and the exact matched diagnostic panels."""
    if rows.empty or rows.duplicated(['group','train','test']).any():
        raise ValueError('Empty or ambiguous experiment matrix')
    if not rows.accuracy.between(0,1).all():
        raise ValueError('Missing or invalid accuracy')
    panels = []
    for _,run in rows.groupby(['group','train']):
        if run.run.nunique()!=1:
            raise ValueError('Multiple run identities in one training row')
        panels.append(set(run.test))
    tests = set.intersection(*panels)
    if not tests:
        raise ValueError('No common test panel')
    observed = rows[rows.test.isin(tests)].copy()
    trains = set.intersection(*(set(g.train) for _,g in observed.groupby('group')))
    if not trains:
        raise ValueError('No common training panel for family comparison')
    observed['category'] = observed.test.map(_category)
    keys=['group','train','run']
    winners = (observed.sort_values(['test','accuracy','group','train','run'],
                                    ascending=[True,False,True,True,True])
               .drop_duplicates('test')[['test','accuracy',*keys]]
               .rename(columns={'test':'test_case','accuracy':'best_acc','group':'best_model',
                                'train':'best_train_label','run':'run_identity'}))
    runs = observed.groupby(keys,as_index=False,dropna=False).agg(mean_acc=('accuracy','mean'),n_pairs=('accuracy','size'))
    families = (observed[observed.train.isin(trains)].groupby('group',as_index=False)
                .agg(mean_acc=('accuracy','mean'),n_pairs=('accuracy','size'),n_train=('train','nunique')))
    categories = observed.groupby(keys+['category'],as_index=False).agg(mean_acc=('accuracy','mean'),n_pairs=('accuracy','size'))
    tables = {'winners_by_test_case.csv':winners}
    for name,table in [('overall_top_models',runs),('overall_top_by_model',families),('category_top_models',categories)]:
        table=table.rename(columns={'group':'model','train':'train_label','run':'run_identity'})
        tables[name+'.csv']=table.sort_values(['mean_acc','model'],ascending=[False,True],kind='stable')
    return tables,dict(test_panel=sorted(tests),family_train_panel=sorted(trains),
                       observed_pairs=len(rows),common_test_pairs=len(observed),
                       matched_family_pairs=int(families.n_pairs.sum()))


def summarize_best_models(dataset_name, results_root, out_dir=None, *, publication_root=None, allow_legacy=False):
    """Write new diagnostic artifacts, never overwrite a verified publication."""
    if publication_root is not None and allow_legacy:
        raise ValueError("Select one source policy")
    if publication_root is not None:
        base = Path(publication_root).resolve()
        rows,sources,snapshot = _publication_rows(base,dataset_name)
        source_status = 'verified_publication_snapshot'
        destination = Path(out_dir) if out_dir is not None else base.with_name(f'{base.name}-{dataset_name}-summary')
        if destination.resolve().is_relative_to(base):
            raise ValueError('Summary must not modify the publication tree')
    else:
        if not allow_legacy:
            raise ValueError('Use a verified publication root or explicitly allow unverified legacy matrices')
        base = Path(results_root)/dataset_name
        rows,sources = _legacy_rows(base,dataset_name)
        snapshot = None
        source_status = 'legacy/unverified'
        destination = Path(out_dir) if out_dir is not None else base/'summary'
    tables,panels = summarize_rows(rows)
    with new_report(destination) as stage:
        for name,table in tables.items():
            table.to_csv(stage/name,index=False)
        for rel,digest in sources.items():
            if file_sha256(base/rel)!=digest:
                raise ValueError(f'Source changed while generating summary: {rel}')
        scope = {'dataset':dataset_name,'metric':'micro' if snapshot else 'unverified_fraction',
                 'protocol':'matched_test_and_family_train_diagnostic','snapshot':snapshot}
        write_manifest(stage,scope,source_status=source_status,sources=sources,panels=panels,
                       limitations=['descriptive rankings; not paired statistical inference',
                                    'legacy matrices do not establish full model identity'] if not snapshot else
                                   ['descriptive rankings; not paired statistical inference'])
        verify_manifest(stage,scope=scope)
    print(f'Saved diagnostic summary: {destination} ({source_status})')
    return destination
