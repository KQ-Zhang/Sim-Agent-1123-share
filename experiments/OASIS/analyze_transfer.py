"""Summarize paired 90-minute transfer runs at three-minute checkpoints."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from run_api import write
from run_transfer import EVENTS

LABELS = dict(zip(EVENTS, ('Spider photo', 'Kansas Ebola test report', 'Tesla Nevada factory')))
CHECKPOINTS = (0, 9, 30, 60, 90)


def read_run(run):
    if run['exit_code']:
        return None
    path = Path(run['run'])
    config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
    summary = json.loads((path / 'summary.json').read_text(encoding='utf-8'))
    with (path / 'curves.csv').open(encoding='utf-8', newline='') as stream:
        series = {int(row['minute']): (int(row['sim_scale']), int(row['real_scale']))
                  for row in csv.DictReader(stream) if int(row['minute']) % 3 == 0}
    actions = (path / 'actions.jsonl').read_text(encoding='utf-8').splitlines()
    if (summary['status'] != 'complete' or len(actions) != summary['api_decisions']
            or config['source_id'] != run['event'] or list(series) != list(range(0, 91, 3))):
        raise ValueError(f'Incomplete or mismatched run: {path}')
    return series, summary, config


def summarize(series, summary):
    errors = {minute: sim - real for minute, (sim, real) in series.items()}
    return dict(checkpoints={t: series[t][0] for t in CHECKPOINTS},
                mae=mean(abs(x) for x in errors.values()), signed_end_error=errors[90],
                early_mae=mean(abs(errors[t]) for t in (3, 6, 9)),
                late_growth=series[90][0] - series[30][0], requests=summary['api_decisions'])


def analyze(folder):
    receipts = json.loads((folder / 'runs.json').read_text(encoding='utf-8'))
    available = {(run['event'], run['arm']): read_run(run) for run in receipts}
    results, plot_data = [], []
    for event in EVENTS:
        baseline = available[(event, 'baseline')]
        phased = available[(event, 'phased')]
        if not (baseline and phased):
            continue
        base_series, base_summary, bcfg = baseline
        phase_series, phase_summary, pcfg = phased
        varying = {'early_activation', 'early_minutes', 'prompt_policy', 'active_prompt_minutes'}
        if {k: v for k, v in bcfg.items() if k not in varying} != {k: v for k, v in pcfg.items() if k not in varying}:
            raise ValueError(f'Mismatched pair: {event}')
        reference = {t: v[1] for t, v in base_series.items()}
        if reference != {t: v[1] for t, v in phase_series.items()}:
            raise ValueError(f'Mismatched reference: {event}')
        base = summarize(base_series, base_summary)
        phase = summarize(phase_series, phase_summary)
        results.append(dict(event=event, label=LABELS[event], topic=bcfg['case'], capacity=bcfg['users'],
                            reference={t: reference[t] for t in CHECKPOINTS},
                            reference_late_growth=reference[90] - reference[30], baseline=base,
                            phased=phase, mae_change=phase['mae'] - base['mae']))
        plot_data.append((event, base_series, phase_series))
    write(folder / 'comparison.json', {'paired_events': results, 'runs': receipts,
                                      'mae_minutes': list(range(0, 91, 3))})
    if plot_data:
        plot(folder, plot_data)


def plot(folder, plot_data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.interpolate import PchipInterpolator

    fig, axs = plt.subplots(1, len(plot_data), figsize=(4.5 * len(plot_data), 4.2),
                            sharey=True, squeeze=False, layout='constrained')
    for ax, (event, base, phase) in zip(axs[0], plot_data):
        x = list(base)
        fine = np.linspace(x[0], x[-1], 361)
        for label, color, values in [('Twitter15 reference', '#263646', [v[1] for v in base.values()]),
                                     ('Baseline', '#a16125', [v[0] for v in base.values()]),
                                     ('Frozen phased policy', '#007c85', [v[0] for v in phase.values()])]:
            ax.plot(fine, PchipInterpolator(x, values)(fine), color=color, lw=2, label=label)
            ax.scatter(x, values, color=color, s=8, alpha=.7)
        ax.axhline(111, color='#636c74', linestyle='--', alpha=.7, linewidth=1)
        ax.axvline(30, color='#a0aab3', linestyle=':', linewidth=1)
        ax.set(title=LABELS[event], xlabel='Minutes', xlim=(0, 90), xticks=[0, 9, 30, 60, 90])
        ax.grid(alpha=.2)
    axs[0][0].set_ylabel('Distinct users (cumulative)')
    handles, labels = axs[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False)
    fig.suptitle('Twitter15: transfer to new source posts on a fixed 111-agent network')
    fig.savefig(folder / 'transfer-3min.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', type=Path)
    analyze(parser.parse_args().suite)
