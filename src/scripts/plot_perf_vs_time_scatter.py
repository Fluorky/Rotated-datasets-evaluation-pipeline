"""Plot exact V5.2 quality versus recorded training cost."""
if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from src.analysis.efficiency import read_report
from src.analysis.comparisons import architecture


def plot(root, output, dataset, metric='micro'):
    rows = read_report(root, dataset, metric)
    if not rows:
        raise ValueError('No verified matches')
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    fig.subplots_adjust(left=.11, right=.97, top=.83, bottom=.19)
    fig.text(.11, .92, 'Quality vs. training cost', fontsize=21, weight='bold', color='#18334c')
    fig.text(.11, .865, f"{dataset}   /   {rows[0]['panel']}   /   {metric} accuracy   /   {len(rows)} models",
             fontsize=11, color='#44596b')
    styles = [('CyResNet56','#00766c'), ('CyVGG19','#2365a2'),
              ('ResNet56','#c75721'), ('VGG19','#88417b'), ('Other','#666666')]
    for family, color in styles:
        group = [r for r in rows if architecture(r['model']) == family]
        if group:
            ax.scatter([r['time_s']/60 for r in group], [r['avg'] for r in group],
                       s=32, color=color, alpha=.77, edgecolors='white', linewidths=.4, label=family)
    ax.set_xlabel('Recorded epoch time (minutes, log scale)')
    ax.set_xscale('log')
    ax.set_ylabel('Mean test scenario accuracy')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_axisbelow(True)
    ax.grid(alpha=.22)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False, loc='best', ncol=2)
    fig.text(.11,.045,'Each point represents one training configuration. Recorded durations exclude unmeasured overhead.',
             color='#44596b', fontsize=9)
    fig.savefig(output, dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root')
    parser.add_argument('output')
    parser.add_argument('dataset')
    parser.add_argument('--metric', default='micro')
    plot(**vars(parser.parse_args()))
