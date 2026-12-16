"""Render model-level AUC rankings from a verified publication (or explicit legacy input)."""
if __package__ in (None, ''):
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0,str(_Path(__file__).resolve().parents[2]))

import argparse
import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.comparisons import architecture, identity
from src.analysis.inventory import model_dataset
from src.analysis.provenance import file_sha256
from src.analysis.rotation_metrics import curve_metrics

PROTOCOLS = ('historical_midpoint','matched_midpoint','fixed30')


def find_col(df,candidates):
    hits = [c for c in df.columns if c.lower() in [k.lower() for k in candidates]]
    if len(hits)!=1:
        raise ValueError(f'Expected one metric column: {candidates}')
    return hits[0]


def shorten_label(model):
    family = architecture(model)
    _,act = identity(model)
    return f"{family}-{(act or '?').removesuffix('polar')}", family.startswith('Cy')


def wrap_label(text,width=40):
    text = re.sub(r'\s*-\s*',' - ',text.replace('_',' '))
    return textwrap.fill(re.sub(r'\s+',' ',text).strip(),width=width,break_long_words=False)


def load_rankings(dataset, *, publication_root=None, legacy_csv=None, protocol='historical_midpoint'):
    if (publication_root is None)==(legacy_csv is None):
        raise ValueError('Select one verified publication or explicit legacy CSV')
    if protocol not in PROTOCOLS:
        raise ValueError('Unknown angular protocol')
    if publication_root is not None:
        from src.scripts.reproduce_publication import verify_publication
        root=Path(publication_root)
        manifest=verify_publication(root)
        if dataset not in manifest['scope']['datasets']:
            raise ValueError('Dataset is not present in the publication')
        path=root/dataset/'angular'/f'{protocol}_model_metrics.csv'
        curves_path=root/dataset/'angular'/f'{protocol}_model_curves.csv'
        frame=pd.read_csv(path)
        curves=pd.read_csv(curves_path)
        for p in (path,curves_path):
            if file_sha256(p)!=manifest['files'][p.relative_to(root).as_posix()]:
                raise ValueError('Angular source changed during read')
        step=30 if protocol=='fixed30' else 15
        grid=list(range(0,181,step)); cols=list(map(str,grid))
        if curves.model.duplicated().any():
            raise ValueError('Duplicate angular curve')
        complete=curves.dropna(subset=cols)
        expected={row[0]:curve_metrics(grid,row[1:],step=step) for row in complete[['model',*cols]].itertuples(index=False,name=None)}
        if len(frame)!=len(expected) or set(frame.model)!=set(expected):
            raise ValueError('Angular ranking population mismatch')
        for row in frame.itertuples(index=False):
            if not np.allclose([row.auc,row.worst,row.sd_theta],expected[row.model],rtol=0,atol=1e-12):
                raise ValueError('Angular metrics disagree with model curves')
        source=f'{dataset} / {protocol} / micro'
    else:
        frame=pd.read_csv(legacy_csv)
        source=f'{dataset} / legacy-unverified (protocol unknown)'
    model=find_col(frame,['model']); auc=find_col(frame,['auc_theta_norm','auc_theta','auc'])
    aliases={'worst':['acc_worst','worst'],'sd_theta':['sd_theta','sd','std']}
    data=pd.DataFrame({'model':frame[model],'auc':pd.to_numeric(frame[auc],errors='raise')})
    for key,names in aliases.items():
        if any(c.lower() in names for c in frame):
            data[key]=pd.to_numeric(frame[find_col(frame,names)],errors='raise')
    if data.model.isna().any() or data.model.duplicated().any() or any(model_dataset(m)!=dataset or not all(identity(m)) for m in data.model):
        raise ValueError('Invalid or ambiguous model identity')
    for key in data.columns.drop('model'):
        values=data[key].dropna()
        if not np.isfinite(values).all() or not values.between(0,1).all():
            raise ValueError(f'Invalid angular metric: {key}')
    data=data.dropna(subset=['auc'])
    if data.empty:
        raise ValueError('No complete AUC curves to rank')
    if 'worst' in data and (data.worst>data.auc+1e-12).any():
        raise ValueError('Minimum exceeds angular-average accuracy')
    order=['auc']+[k for k in aliases if k in data]+['model']
    return data.sort_values(order,ascending=[k in ('sd_theta','model') for k in order]),source


def plot_ranking(dataset,output,*,publication_root=None,legacy_csv=None,protocol='historical_midpoint',top_n=20):
    if top_n<=0:
        raise ValueError('top_n must be positive')
    output=Path(output)
    if output.exists():
        raise FileExistsError(output)
    if publication_root is not None and output.resolve().is_relative_to(Path(publication_root).resolve()):
        raise ValueError('Plot must not modify the publication tree')
    data,source=load_rankings(dataset,publication_root=publication_root,legacy_csv=legacy_csv,protocol=protocol)
    top=data.head(top_n)
    fig,ax=plt.subplots(figsize=(12,min(18,max(6,.5*len(top)))),dpi=150)
    try:
        y=np.arange(len(top))
        colors=['#2b8cbe' if architecture(m).startswith('Cy') else '#9e9e9e' for m in top.model]
        bars=ax.barh(y,top.auc,color=colors,edgecolor='black',linewidth=.3)
        ax.set_yticks(y,[wrap_label(m) for m in top.model],fontsize=8)
        ax.invert_yaxis();ax.set_xlim(0,1.05);ax.set_xlabel(r'Normalized AUC$_\theta$')
        ax.set_title(source);ax.grid(axis='x',alpha=.25)
        for bar,value in zip(bars,top.auc):
            ax.text(value+.005,bar.get_y()+bar.get_height()/2,f'{value:.3f}',va='center',fontsize=8)
        fig.tight_layout();output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(output)
    finally:
        plt.close(fig)
    return top


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sources=parser.add_mutually_exclusive_group(required=True)
    sources.add_argument('--publication-root',type=Path);sources.add_argument('--legacy-csv',type=Path)
    parser.add_argument('--dataset',required=True);parser.add_argument('--protocol',choices=PROTOCOLS,default=PROTOCOLS[0])
    parser.add_argument('--out',required=True,type=Path);parser.add_argument('--top-n',type=int,default=20)
    args=parser.parse_args();print(plot_ranking(args.dataset,args.out,publication_root=args.publication_root,
        legacy_csv=args.legacy_csv,protocol=args.protocol,top_n=args.top_n).to_string(index=False))


if __name__=='__main__':
    main()
