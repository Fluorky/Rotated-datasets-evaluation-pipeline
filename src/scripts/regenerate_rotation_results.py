#!/usr/bin/env python3
"""Read-only regeneration of rotation results. Python 3.12, numpy/pandas/matplotlib.

Publication protocol: historical midpoint; fixed-angle panel is a sensitivity check.
Historical sensitivity: midpoint, 15-degree bins; no missing-bin imputation;
full-grid per-model metrics only. Merged fixed names retain legacy parser semantics
in the historical sensitivity analysis only. Outputs never modify source data.
"""
import argparse
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.analysis.rotation_metrics import fixed_angle as fixed, midpoint, circular_delta as delta, curve_metrics, bin_delta, rotation_names_for_eval
from src.analysis.confusion_validation import load_counts
from src.analysis.matrix_io import _staged_export
from src.analysis.matrix_domain import _model_belongs_to_dataset, _micro_acc_from_cm
from src.analysis.rotation_metrics import canonical_scenario

FAMILIES = ('VGG19', 'CyVGG19', 'ResNet56', 'CyResNet56')
GROUPS = {(f,p) for f in FAMILIES for p in ('linear','log')}
GRID = list(range(0,360,30))


def classify(model):
    m = re.search(r'(?i)(?:^|[-_])(cyresnet56|resnet56|cyvgg19|vgg19)-(linear|log)polar_(.+)$',model)
    if not m: raise ValueError(f'Unrecognized model: {model}')
    return next(f for f in FAMILIES if f.lower()==m[1].lower()),m[2].lower(),m[3]

def load(args):
    if args.raw_pairs:
        d=pd.read_csv(args.raw_pairs,usecols=['model','test_case_raw','accuracy','n'])
    else:
        rows=[]
        shape=None
        root=args.cm_root.resolve()
        for p in sorted(root.glob('*/*/confusion_matrix.npy')):
            model,case,_=p.relative_to(root).parts
            cm=load_counts(p)
            if shape is None: shape=cm.shape
            if cm.shape!=shape: raise ValueError(f"Inconsistent class count: {p}")
            rows.append((model,case,_micro_acc_from_cm(cm),int(cm.sum(dtype=np.float64))))
        d=pd.DataFrame(rows,columns=['model','test_case_raw','accuracy','n'])
    if d.empty: raise ValueError('No evaluation records')
    if not all(_model_belongs_to_dataset(m,args.dataset) for m in d.model): raise ValueError('Mixed or incorrect dataset')
    if d.duplicated(['model','test_case_raw']).any(): raise ValueError('Duplicate model/test pairs')
    if not np.isfinite(d.accuracy).all() or not d.accuracy.between(0,1).all() or not np.isfinite(d.n).all() or not (d.n>0).all() or not (d.n==np.floor(d.n)).all(): raise ValueError('Invalid accuracy/support')
    parsed=[]
    for m,c in zip(d.model,d.test_case_raw):
        f,p,t=classify(m)
        train,test=rotation_names_for_eval(m,c)
        if '_test_on_' not in c.lower(): raise ValueError(f'Missing pair prefix: {c}')
        parsed.append((f,p,train,test))
    d[['family','polar','train','test']]=pd.DataFrame(parsed,index=d.index)
    normalized = d.assign(train=d.train.map(canonical_scenario),test=d.test.map(canonical_scenario))
    if normalized.duplicated(['family','polar','train','test']).any(): raise ValueError('Duplicate normalized scenario pair')
    from src.analysis.inventory import pair_key, load_expected, require_complete
    observed = [pair_key(args.dataset,m,c) for m,c in zip(d.model,d.test_case_raw)]
    if getattr(args,'expected_panel',None):
        expected, classes = load_expected(args.expected_panel,args.dataset,'publication')
        require_complete(observed, expected)
        if not args.raw_pairs and shape != (classes,classes):
            raise ValueError('Unexpected class count')
    if set(zip(d.family,d.polar))!=GROUPS: raise ValueError('Expected all eight family/transform combinations')
    d['train_angle']=d.train.map(fixed); d['test_angle']=d.test.map(fixed)
    d['mid_delta']=[delta(midpoint(t),midpoint(v)) for t,v in zip(d.train,d.test)]
    return d

def summarize(d, col, grid, out, stem):
    keys=['family','polar','model']
    b=d.dropna(subset=[col]).groupby(keys+[col]).accuracy.mean().unstack().reindex(columns=grid)
    # Include models for which no angles were parseable, not just models present in b.
    b=b.reindex(pd.MultiIndex.from_frame(d[keys].drop_duplicates()))
    b.to_csv(out/f'{stem}_model_curves.csv')
    coverage=b.notna().sum(axis=1).rename('observed_bins').to_frame(); coverage['expected_bins']=len(grid); coverage['complete']=coverage.observed_bins==len(grid)
    coverage.to_csv(out/f'{stem}_coverage.csv')
    c=b.dropna(); x=np.asarray(grid,float); y=c.to_numpy(float)
    metrics=pd.DataFrame([curve_metrics(x,row,step=grid[1]-grid[0]) for row in y],columns=['auc','worst','sd_theta'],index=c.index)
    metrics.to_csv(out/f'{stem}_model_metrics.csv')
    fam=metrics.groupby(level=[0,1]).agg(auc=('auc','mean'),worst=('worst','mean'),sd_theta=('sd_theta','mean'),n_models=('auc','size')).sort_values('auc',ascending=False)
    curves=c.groupby(level=[0,1]).mean()
    if len(c):
        check=np.array([curve_metrics(x,row,step=grid[1]-grid[0])[0] for row in curves.to_numpy()])
        if not np.allclose(check, fam.reindex(curves.index).auc):
            raise ValueError("Family AUC is inconsistent with mean model curves")
    fam.to_csv(out/f'{stem}_family_metrics.csv'); curves.to_csv(out/f'{stem}_family_curves.csv')
    return fam,curves

def plots(fam,curves,out,stem,dataset,description):
    colors=dict(zip(FAMILIES,['#1f77b4','#2ca02c','#ff7f0e','#d62728']))
    fig,ax=plt.subplots(figsize=(10,5.4))
    for (f,p),row in curves.iterrows(): ax.plot(curves.columns,row,marker='o',ms=3,linestyle='--' if p=='log' else '-',color=colors[f],label=f'{f} – {p}')
    ax.set(xlabel=r'$\Delta\theta$ [deg]',ylabel=r'Acc($\Delta\theta$)',title=f'{dataset} — {description}',ylim=(0,1),xlim=(0,180));ax.set_xticks(range(0,181,30));ax.grid(alpha=.22);ax.legend(loc='center left',bbox_to_anchor=(1,.5),frameon=False);fig.tight_layout()
    for ext in ('png','svg'): fig.savefig(out/f'{stem}_acc_delta.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5.2)); labels=[f'{f} – {p}' for f,p in fam.index]; bars=ax.barh(labels,fam.auc,color=[colors[f] for f,p in fam.index],edgecolor='black',linewidth=.5)
    for bar,(_,p),v in zip(bars,fam.index,fam.auc):
        if p=='log': bar.set_hatch('//')
        ax.text(v+.008,bar.get_y()+bar.get_height()/2,f'{v:.3f}',va='center')
    ax.invert_yaxis();ax.set(xlim=(0,1.04),xlabel=r'Normalized AUC$_\theta$',title=f'{dataset} — {description}');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True);fig.tight_layout()
    for ext in ('png','svg'): fig.savefig(out/f'{stem}_auc.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);src=p.add_mutually_exclusive_group(required=True);src.add_argument('--raw-pairs',type=Path);src.add_argument('--cm-root',type=Path);p.add_argument('--dataset',required=True);p.add_argument('--out',required=True,type=Path);p.add_argument('--expected-panel',type=Path);args=p.parse_args()
    return regenerate(args)

def regenerate(args):
    out=args.out
    if out.exists() and any(out.iterdir()): raise ValueError(f'Output directory must be empty: {out}')
    d=load(args)
    keys=['family','polar']
    s=d[d.train_angle.isin(GRID)&d.test_angle.isin(GRID)].copy()
    expected={(a,b) for a in GRID for b in GRID}
    for k,g in s.groupby(keys):
        if len(g)!=len(expected) or set(zip(g.train_angle,g.test_angle))!=expected: raise ValueError(f'Incomplete/duplicate fixed panel {k}: {len(g)}')
    if set(zip(s.family,s.polar))!=GROUPS: raise ValueError('Missing fixed panel family')
    with _staged_export(out) as staged:
        out = Path(staged)
        d.groupby(keys).agg(n_pairs=('accuracy','size'),n_models=('model','nunique'),avg=('accuracy','mean')).to_csv(out/'historical_avg.csv')
        panels=[set(zip(g.train.map(canonical_scenario),g.test.map(canonical_scenario))) for _,g in d.groupby(keys)]; common=set.intersection(*panels)
        common_d=d[[pair in common for pair in zip(d.train.map(canonical_scenario),d.test.map(canonical_scenario))]].copy();common_d.groupby(keys).agg(n_pairs=('accuracy','size'),n_models=('model','nunique'),avg=('accuracy','mean')).to_csv(out/'common_panel_avg.csv')
        d['mid_bin']=d.mid_delta.map(lambda x: bin_delta(x,15) if pd.notna(x) else np.nan)
        common_d['mid_bin']=common_d.mid_delta.map(lambda x: bin_delta(x,15) if pd.notna(x) else np.nan)
        for label,frame in [('historical_midpoint',d),('matched_midpoint',common_d)]:
            fam,curves=summarize(frame,'mid_bin',list(range(0,181,15)),out,label); plots(fam,curves,out,label,args.dataset,'legacy midpoint sensitivity' if label.startswith('historical') else 'matched midpoint sensitivity')
        s['delta']= [delta(a,b) for a,b in zip(s.train_angle,s.test_angle)]
        fam,curves=summarize(s,'delta',list(range(0,181,30)),out,'fixed30')
        if not (fam.n_models==12).all():
            raise ValueError('Fixed30 requires exactly 12 complete models per family')
        plots(fam,curves,out,'fixed30',args.dataset,'common fixed-angle panel (30°)')
        s.groupby(keys).agg(n_pairs=('accuracy','size'),avg=('accuracy','mean')).to_csv(out/'fixed30_avg.csv')
        s.groupby(keys+['delta']).size().rename('n_pairs').to_csv(out/'fixed30_pair_counts.csv')
        # Upright-only and best augmented comparator are descriptive (selection on test panel).
        m=s.groupby(keys+['model','train_angle']).accuracy.mean().rename('avg_fixed_panel').reset_index();m.to_csv(out/'fixed30_train_comparison.csv',index=False)
        text=f'{args.dataset}: {len(d)} pairs; {d.model.nunique()} models; {len(common)} shared train/test pairs per family; fixed panel {len(s)} pairs (144 per family).\n\nFixed30 sensitivity results:\n{fam.to_string()}\n\nHistorical midpoint is a scenario-proxy analysis: merged/full-range midpoint and some plus_non_rotated tokens are ambiguous, not exact rotation distances. Fixed30 uses 12 fixed train angles and 12 fixed test angles, 7 delta bins, no imputation. Worst is minimum mean-bin accuracy per model (then family mean), not minimum individual scenario. AUC measures angular-average accuracy, not stability alone. No timing claims.\n'
        (out/'SUMMARY.txt').write_text(text,encoding='utf-8');print(text)
        (out/'MANIFEST.json').write_text(json.dumps({'analysis_version':'v5','dataset':args.dataset,'metric':'micro','n_pairs':len(d),'n_models':int(d.model.nunique()),'shared_pairs_per_family':len(common),'source':(args.raw_pairs or args.cm_root).name,'source_kind':'raw_pairs_csv' if args.raw_pairs else 'confusion_matrices','protocols':['historical_midpoint','matched_midpoint','fixed30'],'imputation':False},indent=2),encoding='utf-8')
if __name__=='__main__':main()
