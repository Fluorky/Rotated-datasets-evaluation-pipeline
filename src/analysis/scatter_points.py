"""Shared, verified points and stable plot jitter for report renderers."""
from collections import Counter
import hashlib

from src.analysis.comparisons import architecture
from src.analysis.efficiency import read_report


def verified_points(root, dataset, metric):
    rows = read_report(root, dataset, metric)
    points = [(row['model'], row['avg'], row['avg_perf'], architecture(row['model']))
              for row in rows]
    return points, Counter(p[3] for p in points)


def stable_jitter(model):
    return (int.from_bytes(hashlib.sha256(model.encode('utf8')).digest()[:8], 'big') % 997) / 997.0


def repel(points, labels, ax, *, fontsize, iters, strength, min_sep_x, min_sep_y):
    """Deterministic approximate label repulsion, with cached box dimensions."""
    import math
    if len(points)!=len(labels) or len({p[0] for p in points})!=len(points):
        raise ValueError('Labels must match unique points')
    xmin,xmax=ax.get_xlim();ymin,ymax=ax.get_ylim()
    sx,sy=xmax-xmin,ymax-ymin
    pos={};sizes={}
    for (model,x,y,_),text in zip(points,labels):
        j=stable_jitter(model)-.5
        pos[model]=[x+j*sx*.002,y+j*sy*.004]
        sizes[model]=(max(1,len(text))*sx*.006*(fontsize/10)/2,
                      (1+text.count('\n'))*sy*.018*(fontsize/10)/2)
    models=list(pos)
    xm,ym=sx*.01,sy*.01
    for _ in range(iters):
        moved=0
        for i,mi in enumerate(models):
            xi,yi=pos[mi];wi,hi=sizes[mi]
            for mj in models[i+1:]:
                xj,yj=pos[mj];wj,hj=sizes[mj]
                if abs(xi-xj)<wi+wj+max(wi,wj)*min_sep_x and abs(yi-yj)<hi+hj+max(hi,hj)*min_sep_y:
                    vx,vy=xi-xj,yi-yj
                    # Equivalent to the previous norm-scaled repulsion.
                    dx,dy=strength*vx,strength*vy
                    xi+=dx;yi+=dy
                    pos[mj]=[xj-dx,yj-dy];moved+=1
            pos[mi]=[min(max(xi,xmin+xm),xmax-xm),min(max(yi,ymin+ym),ymax-ym)]
        if not moved:
            break
    return pos
