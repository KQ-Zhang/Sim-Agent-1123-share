"""Compare frozen communities on the same training events with fresh seed pairs."""
import argparse
import csv
from pathlib import Path
from statistics import mean

from refit_twitter15_community import PHASES, baseline_pins, digest, load, paired, read, summarize, write


def analyze(root, refit):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    manifest = refit / 'train-manifest.json'
    cases = read(manifest)['cases']
    selection = read(refit / 'selection.json')
    chosen = refit / selection['candidate']
    assert digest(chosen / 'bank.json') == selection['bank_sha']
    assert digest(chosen / 'policy.json') == selection['policy_sha']
    seeds = (46, 47)
    assert not set(seeds) & set(selection['screen_seeds'])
    base = load(root / 'train-frozen', manifest, seeds, pins=baseline_pins(refit))
    updated = load(root / 'train-refit', manifest, seeds,
                   pins=(selection['bank_sha'], read(chosen / 'policy.json')))
    paired(base, updated)
    arms = {'frozen': base, 'refit': updated}
    stats = {arm: summarize(runs) for arm, runs in arms.items()}
    by_event = {arm: {r['event']: r for r in s['by_event']} for arm, s in stats.items()}
    rows = []
    for idx, case in enumerate(cases, 1):
        event = case['event']
        r, n = (by_event[arm][event] for arm in arms)
        row = dict(panel=idx, event_id=event, category=case['category'], size_bin=case['size_bin'],
                   previous_mae=r['mae'], refit_mae=n['mae'], delta_mae=n['mae'] - r['mae'])
        for i, minute in enumerate((3, 9, 30, 90)):
            row.update({f'ref_{minute}': r['actual'][i], f'previous_{minute}': r['simulated'][i],
                        f'refit_{minute}': n['simulated'][i]})
        row['caption'] = case['caption']
        rows.append(row)

    phases = []
    for a, b in PHASES:
        phase = {'start': a, 'end': b}
        for arm, runs in arms.items():
            observed = [r['ref'][b//3] - r['ref'][a//3] for r in runs.values()]
            simulated = [r['sim'][b//3] - r['sim'][a//3] for r in runs.values()]
            phase['mean_real_new'] = mean(observed)
            phase[arm] = dict(mean_sim_new=mean(simulated),
                              mean_new_count_abs_error=mean(abs(s-y) for s, y in zip(simulated, observed)))
        phases.append(phase)
    out = dict(train_manifest_sha256=digest(manifest), candidate=selection['candidate'], seeds=seeds,
               total_runs=sum(map(len, arms.values())), case_count=len(cases), stats=stats,
               checkpoint_means={m: {s: mean(row[f'{s}_{m}'] for row in rows)
                                     for s in ('ref','previous','refit')} for m in (3,9,30,90)},
               improved=sum(r['delta_mae'] < 0 for r in rows), tied=sum(r['delta_mae'] == 0 for r in rows),
               reference_initial_offsets={c['event']: c['reference'][0] for c in cases if c['reference'][0]!=1},
               per_seed={s: {arm: mean(r['mae'] for (event, seed), r in runs.items() if seed == s)
                             for arm, runs in arms.items()} for s in seeds},
               phases=phases, per_event=rows)
    write(root / 'training-comparison.json', out)
    with (root / 'training-per-event.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

    minutes = list(range(0, 91, 3))
    ymax = max(max(r['sim'][-1], r['ref'][-1]) for runs in arms.values() for r in runs.values())
    fig, axes = plt.subplots(4, 3, figsize=(13, 11), sharex=True, sharey=True)
    for ax, case, row in zip(axes.flat, cases, rows):
        ax.plot(minutes, case['reference'], color='#253449', lw=2.1, label='Real Twitter15 cascade')
        for arm, color, label in [('frozen', '#a36030', 'Previous community'),
                                  ('refit', '#008386', 'Refit community')]:
            curves = [arms[arm][(case['event'], seed)]['sim'] for seed in seeds]
            ax.plot(minutes, list(map(mean, zip(*curves))), color=color, lw=1.9, label=label)
            ax.fill_between(minutes, list(map(min, zip(*curves))), list(map(max, zip(*curves))), color=color, alpha=.12)
        ax.set(xlim=(0, 90), ylim=(0, ymax*1.05), xticks=(0, 9, 30, 60, 90))
        ax.grid(alpha=.2)
        ax.set_title(f"{row['panel']:02d}  {case['category']} / {case['size_bin']}  |  ΔMAE {row['delta_mae']:+.1f}", fontsize=10)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .014), ncol=3, frameon=False)
    fig.supxlabel('Minutes', y=.057); fig.supylabel('Cumulative distinct participants', x=.013)
    fig.suptitle('Twitter15 training-set fit with fresh seeds (46 and 47)', fontsize=15)
    fig.tight_layout(rect=(.035, .075, 1, .956))
    fig.savefig(root / 'training-curves.png', dpi=155)
    plt.close(fig)
    print({arm: {key: s[key] for key in ('mean_mae','final_mae','final_bias','by_size')} for arm,s in stats.items()})
    print('Improved:',out['improved'],'out of',len(rows),'Per-seed:',out['per_seed'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('refit', type=Path)
    args = parser.parse_args()
    analyze(args.root, args.refit)
