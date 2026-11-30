"""Align published-in-project OASIS runs and full-curve probability references."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


MINUTES = list(range(0, 91, 3))
INDICES = [1, 7, 30]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_curve(path):
    with path.open(encoding='utf-8', newline='') as handle:
        rows = {int(row['minute']): row for row in csv.DictReader(handle)}
    return [[float(rows[t][k]) for t in MINUTES] for k in ('sim_scale', 'real_scale')]


def metrics(actual, simulated):
    error = np.abs(np.asarray(simulated) - actual)
    return dict(mae=float(error.mean()), p3=float(error[1]), p21=float(error[7]), p90=float(error[30]))


def extract(runs):
    probability = {r['event']: r for r in read(runs / 'twitter15-probability-20261129/curves.json')}
    refit = runs / 'refit-twitter15-7bFpbkdO'
    audit = runs / 'fit-audit-twitter15-vytuixcC'
    frozen = runs / 'frozen-twitter15-KMsckz3s/results'
    extension = runs / 'gepa-twitter15-extension-20261130'
    formal = read(runs / 'gepa-twitter15-formal-20261129/test/comparison.json')
    extra = read(extension / 'comparison.json')
    comparison = read(refit / 'comparison.json')
    old = read(frozen / 'comparison.json')
    training = read(audit / 'training-comparison.json')
    all_rows = []

    def paired(cohort, event, observations, baseline=None):
        p = probability[event]
        actual = np.asarray(p['actual'])
        predictions = {'probability_full_curve': p['mae_fit_curve']} if baseline is None else baseline
        for method, replicates in observations.items():
            if any(not np.array_equal(observed, actual) for _, observed in replicates):
                raise ValueError(f'Mismatched reference: {cohort}, {event}, {method}')
            predictions[method] = np.mean([pred for pred, _ in replicates], axis=0)
        for model, predicted in predictions.items():
            all_rows.append(dict(cohort=cohort, event=event, model=model, **metrics(actual, predicted)))

    for row in old['by_event']:
        event = row['event']
        paired('frozen_new_12', event, {arm: [read_curve(frozen / f'{arm}-{seed}-{event}' / 'curves.csv')
                                            for seed in old['seeds']] for arm in ('shared', 'frozen')})
    for cohort, folder, summary, seeds, prefix in (
        ('refit_train_12', audit, training['stats'], training['seeds'], 'train'),
        ('refit_test_12', refit, comparison['test_stats'], comparison['test_seeds'], 'test'),
    ):
        for row in summary['frozen']['by_event']:
            event = row['event']
            paired(cohort, event, {arm: [read_curve(folder / f'{prefix}-{arm}' /
                                                  f'seed-{seed}-{event}' / 'curves.csv')
                                       for seed in seeds] for arm in ('frozen', 'refit')})

    for row in formal['A']['events']:
        event = row['event']
        observations = {}
        for arm, payload in formal.items():
            match = next(r for r in payload['events'] if r['event'] == event)
            series = []
            for trial in match['by_seed'].values():
                time, simulated, actual = zip(*trial['curve'])
                assert list(time) == MINUTES
                series.append((simulated, actual))
            observations['GEPA_' + arm] = series
        paired('gepa_test_3', event, observations)

    for event in extra['B0']['fresh_test']['events']:
        observations = {}
        for arm, payload in extra.items():
            seeds = payload['fresh_test']['events'][event]['seeds']
            observations['GEPA_' + arm] = [
                read_curve(extension.joinpath(*Path(trial['artifact']).parts[-2:], 'sim', 'curves.csv'))
                for trial in seeds.values()
            ]
        paired('gepa_extension_test_2', event, observations)

    digs = runs / 'digg2009-prompt-comparison-plan-20261129/results/case-curves.json'
    oasis = runs / 'oasis-expanded-topology-comparison-20261129/results/case-curves.json'
    oasis_rows = {row['event']: row for row in read(oasis)}
    for row in read(digs):
        event = row['event']
        arms, other = row['arms'], oasis_rows[event]
        assert row['actual'] == other['actual']
        paired('topology_20', event, {
            f'{network}_{arm}': [(table[arm]['curve'], row['actual'])]
            for network, table in (('Digg', arms), ('OASIS', other['arms'])) for arm in ('B', 'C')
        }, baseline={'probability_full_curve': arms['A_retrospective']['curve'],
                     'probability_predictive': arms['A']['curve']})
    return all_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = extract(args.runs)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ('per-event', data),
        ('summary', [dict(cohort=cohort, model=model, events=len(subset),
                         **{key: float(np.mean([r[key] for r in subset])) for key in ('mae', 'p3', 'p21', 'p90')})
                     for cohort, model in dict.fromkeys((r['cohort'], r['model']) for r in data)
                     for subset in [[r for r in data if (r['cohort'], r['model']) == (cohort, model)]]]),
    ):
        with (args.output / f'{name}.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
