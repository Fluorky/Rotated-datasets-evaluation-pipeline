"""Generate a categorical heatmap and a separate fixed-pair distance plot."""
if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from src.analysis.geometry import load_matrix, delta_stats


def generate(path, out, unit='fraction', legacy_train_rows=True):
    """Compatibility API for train-row tables. The CLI requires explicit legacy opt-in."""
    data = load_matrix(path, unit, legacy_train_rows=legacy_train_rows)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stats = delta_stats(data)
    stats.to_csv(out/'fixed_pair_delta.csv')
    fig,ax = plt.subplots(figsize=(max(8,len(data.columns)*.36), max(5,len(data)*.33)))
    sns.heatmap(data, ax=ax, vmin=0, vmax=1, xticklabels=True, yticklabels=True,
                cmap='viridis', cbar_kws={'label':'Accuracy (fraction)'})
    ax.set(xlabel='Test scenario', ylabel='Training scenario', title=Path(path).stem)
    fig.savefig(out/'scenarios.png', bbox_inches='tight', dpi=150)
    plt.close(fig)
    fig,ax = plt.subplots(figsize=(8,5))
    ax.scatter(stats.index, stats.accuracy)
    ax.set(xlim=(-3,183), ylim=(0,1.02), xlabel='Shortest circular distance (degrees)',
           ylabel='Mean pair accuracy (fraction)', title='Fixed angles only')
    if stats.empty:
        ax.text(.5,.5,'No fixed-angle pairs',transform=ax.transAxes, ha='center')
    fig.savefig(out/'fixed_pair_delta.png', bbox_inches='tight', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path')
    parser.add_argument('out')
    parser.add_argument('--unit', choices=['fraction','percent'], required=True)
    parser.add_argument('--legacy-train-rows', action='store_true',
                        help='Confirm blank-corner CSV has training rows and test columns')
    generate(**vars(parser.parse_args()))
