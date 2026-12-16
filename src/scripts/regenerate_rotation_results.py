#!/usr/bin/env python3
"""Read-only regeneration of rotation results. Python 3.12, numpy/pandas/matplotlib.

Primary protocol: common uniform 30-degree fixed-angle train/test panel (0..330).
Historical sensitivity: midpoint, 15-degree bins; no missing-bin imputation;
full-grid per-model metrics only. Merged fixed names retain legacy parser semantics
in the historical sensitivity analysis only. Outputs never modify source data.
"""
import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FAMILIES = ('VGG19', 'CyVGG19', 'ResNet56', 'CyResNet56')
GROUPS = {(f,p) for f in FAMILIES for p in ('linear','log')}
ANGLE = re.compile(r'(?i)(?:rotated-(\d+)(?:-(\d+))?)|(?:range[_-](\d+)[_-](\d+))|(?:full[_-]0[_-]360)')
GRID = list(range(0,360,30))

def classify(model):
    m = re.search(r'(?i)(?:^|[-_])(cyresnet56|resnet56|cyvgg19|vgg19)-(linear|log)polar_(.+)$',model)
    if not m: raise ValueError(f'Unrecognized model: {model}')
    return next(f for f in FAMILIES if f.lower()==m[1].lower()),m[2].lower(),m[3]

def fixed(s):
    if re.fullmatch(r'dataset_[\w-]+_non_rotated',s,re.I): return 0
    m=re.fullmatch(r'rotated-(\d+)',s,re.I)
    return int(m[1])%360 if m else None

def midpoint(s):
    m=ANGLE.search(s)
    if not m: return 0. if 'non_rotated' in s.lower() else None
    if m[1]: a,b=float(m[1]),float(m[2] or m[1])
    elif m[3]: a,b=float(m[3]),float(m[4])
    else: a,b=0.,360.
    return (a+((b-a) if b>=a else b+360-a)/2)%360

def delta(a,b):
    if a is None or b is None: return None
    x=abs(a-b)%360
    return min(x,360-x)

def load(args):
    if args.raw_pairs:
        d=pd.read_csv(args.raw_pairs,usecols=['model','test_case_raw','accuracy','n'])
    else:
        rows=[]
        root=args.cm_root.resolve()
        for p in sorted(root.glob('*/*/confusion_matrix.npy')):
            model,case,_=p.relative_to(root).parts
            cm=np.load(p,allow_pickle=False)
            if cm.ndim!=2 or cm.shape[0]!=cm.shape[1] or cm.shape[0]==0 or not np.isfinite(cm).all() or (cm<0).any() or not np.equal(cm,np.floor(cm)).all() or cm.sum()<=0:
                raise ValueError(f'Invalid count matrix: {p}')
            rows.append((model,case,float(np.trace(cm)/cm.sum()),int(cm.sum())))
        d=pd.DataFrame(rows,columns=['model','test_case_raw','accuracy','n'])
    if d.empty: raise ValueError('No evaluation records')
    if d.duplicated(['model','test_case_raw']).any(): raise ValueError('Duplicate model/test pairs')
    if not np.isfinite(d.accuracy).all() or not d.accuracy.between(0,1).all() or not (d.n>0).all(): raise ValueError('Invalid accuracy/support')
    parsed=[]
    for m,c in zip(d.model,d.test_case_raw):
        f,p,t=classify(m); pair=re.split('_test_on_',c,maxsplit=1,flags=re.I)
        if len(pair)!=2 or pair[0]!=t: raise ValueError(f'Train/test prefix mismatch: {m}, {c}')
        parsed.append((f,p,t,pair[1]))
    d[['family','polar','train','test']]=pd.DataFrame(parsed,index=d.index)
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
    auc=(np.trapezoid if hasattr(np,'trapezoid') else np.trapz)(y,x,axis=1)/180
    metrics=pd.DataFrame({'auc':auc,'worst':y.min(axis=1),'sd_theta':y.std(axis=1)},index=c.index) if len(c) else pd.DataFrame(columns=['auc','worst','sd_theta'],index=c.index)
    metrics.to_csv(out/f'{stem}_model_metrics.csv')
    fam=metrics.groupby(level=[0,1]).agg(auc=('auc','mean'),worst=('worst','mean'),sd_theta=('sd_theta','mean'),n_models=('auc','size')).sort_values('auc',ascending=False)
    curves=c.groupby(level=[0,1]).mean()
    if len(c):
        check=(np.trapezoid if hasattr(np,'trapezoid') else np.trapz)(curves.to_numpy(),x,axis=1)/180
        assert np.allclose(check,fam.reindex(curves.index).auc)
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
    p=argparse.ArgumentParser(description=__doc__);src=p.add_mutually_exclusive_group(required=True);src.add_argument('--raw-pairs',type=Path);src.add_argument('--cm-root',type=Path);p.add_argument('--dataset',required=True);p.add_argument('--out',required=True,type=Path);args=p.parse_args()
    out=args.out
    if out.exists() and any(out.iterdir()): raise ValueError(f'Output directory must be empty: {out}')
    d=load(args)
    keys=['family','polar']
    s=d[d.train_angle.isin(GRID)&d.test_angle.isin(GRID)].copy()
    expected={(a,b) for a in GRID for b in GRID}
    for k,g in s.groupby(keys):
        if len(g)!=len(expected) or set(zip(g.train_angle,g.test_angle))!=expected: raise ValueError(f'Incomplete/duplicate fixed panel {k}: {len(g)}')
    if set(zip(s.family,s.polar))!=GROUPS: raise ValueError('Missing fixed panel family')
    out.mkdir(parents=True,exist_ok=True)
    d.groupby(keys).agg(n_pairs=('accuracy','size'),n_models=('model','nunique'),avg=('accuracy','mean')).to_csv(out/'historical_avg.csv')
    panels=[set(zip(g.train,g.test)) for _,g in d.groupby(keys)]; common=set.intersection(*panels)
    common_d=d[[pair in common for pair in zip(d.train,d.test)]].copy();common_d.groupby(keys).agg(n_pairs=('accuracy','size'),n_models=('model','nunique'),avg=('accuracy','mean')).to_csv(out/'common_panel_avg.csv')
    d['mid_bin']=d.mid_delta.map(lambda x: round(x/15)*15 if pd.notna(x) else np.nan)
    common_d['mid_bin']=common_d.mid_delta.map(lambda x: round(x/15)*15 if pd.notna(x) else np.nan)
    for label,frame in [('historical_midpoint',d),('matched_midpoint',common_d)]:
        fam,curves=summarize(frame,'mid_bin',list(range(0,181,15)),out,label); plots(fam,curves,out,label,args.dataset,'legacy midpoint sensitivity' if label.startswith('historical') else 'matched midpoint sensitivity')
    s['delta']= [delta(a,b) for a,b in zip(s.train_angle,s.test_angle)]
    fam,curves=summarize(s,'delta',list(range(0,181,30)),out,'fixed30'); assert (fam.n_models==12).all()
    plots(fam,curves,out,'fixed30',args.dataset,'common fixed-angle panel (30°)')
    s.groupby(keys).agg(n_pairs=('accuracy','size'),avg=('accuracy','mean')).to_csv(out/'fixed30_avg.csv')
    s.groupby(keys+['delta']).size().rename('n_pairs').to_csv(out/'fixed30_pair_counts.csv')
    # Upright-only and best augmented comparator are descriptive (selection on test panel).
    m=s.groupby(keys+['model','train_angle']).accuracy.mean().rename('avg_fixed_panel').reset_index();m.to_csv(out/'fixed30_train_comparison.csv',index=False)
    text=f'{args.dataset}: {len(d)} pairs; {d.model.nunique()} models; {len(common)} shared train/test pairs per family; fixed panel {len(s)} pairs (144 per family).\n\nPrimary fixed30 family results:\n{fam.to_string()}\n\nHistorical midpoint is a sensitivity analysis only: merged/full-range midpoint and some plus_non_rotated tokens are ambiguous, not exact rotation distances. Fixed30 uses 12 fixed train angles and 12 fixed test angles, 7 delta bins, no imputation. Worst is minimum mean-bin accuracy per model (then family mean), not minimum individual scenario. AUC measures angular-average accuracy, not stability alone. No timing claims.\n'
    (out/'SUMMARY.txt').write_text(text,encoding='utf-8');print(text)
if __name__=='__main__':main()
