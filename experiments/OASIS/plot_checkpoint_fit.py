"""Plot the paired checkpoints and full three-minute paths from a completed fit."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator


def main(folder, per_event=None):
    report = json.loads((folder / 'fit-result.json').read_text(encoding='utf-8'))
    individual = (json.loads((per_event / 'event-fit-result.json').read_text(encoding='utf-8'))
                  if per_event is not None else None)
    names = ('Lego parenting letter', 'Putin motorcade image post')
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5), sharey=True, layout='constrained')
    for i, ax in enumerate(axes):
        def curve(arm):
            scope = report[arm]['events'][i]['folder']
            with (folder / scope / 'curves.csv').open(encoding='utf-8', newline='') as handle:
                return [r for r in csv.DictReader(handle) if int(r['minute']) % 3 == 0]
        values = curve('fitted')
        x = [int(r['minute']) for r in values]
        ix = [x.index(t) for t in report['checkpoints']]
        dense = np.linspace(0, 90, 361)
        series = [
            ('Twitter15 reference', '#263646', '-', values, 'real_scale'),
            ('Qwen, always exposed', '#a16125', '-', curve('control'), 'sim_scale'),
            ('Qwen, fitted exposure', '#007c85', '-', values, 'sim_scale'),
            ('Fitted exposure, new seed', '#52a19a', '--', curve('seed_check'), 'sim_scale'),
        ]
        if individual:
            path = per_event / individual[i]['final']['folder'] / 'curves.csv'
            with path.open(encoding='utf-8', newline='') as handle:
                event_rows = [r for r in csv.DictReader(handle) if int(r['minute']) % 3 == 0]
            series = [series[0], series[2],
                      ('Qwen, fitted separately per event', '#557339', '-', event_rows, 'sim_scale')]
        for label, color, ls, rows, key in series:
            y = [int(r[key]) for r in rows]
            ax.plot(dense, PchipInterpolator(x, y)(dense), ls=ls, lw=2, c=color, label=label)
            ax.scatter([x[j] for j in ix], [y[j] for j in ix], c=color, s=22, zorder=4)
        for t in report['checkpoints'][:-1]:
            ax.axvline(t, c='#a0aab3', ls=':', lw=1)
        ax.set(title=names[i], xlabel='Minutes', xlim=(0, 92), xticks=[0, 9, 30, 60, 90])
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Cumulative distinct participants')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=2 if not individual else 3, frameon=False)
    fig.suptitle('Twitter15 training events: fit to minutes 9, 30 and 90')
    filename = 'three-checkpoint-by-event.png' if individual else 'three-checkpoint-fit.png'
    fig.savefig(folder / filename, dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--per-event', type=Path)
    args = parser.parse_args()
    main(args.output, args.per_event)
