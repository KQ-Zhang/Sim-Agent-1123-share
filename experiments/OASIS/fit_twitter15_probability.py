"""Fit per-event Bernoulli growth hazards from archived Twitter15 curves on CPU."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np


POPULATION = 600
ENDS = (3, 10, 30)
# Integer expected counts, more resolution near saturation, and exact
# saturation bounds for the fixed activation schedule.
GRID_EXTRA = np.array([599.125, 599.25, 599.5, 599.75, 599.875, 599.9375,
                       599.96875, 599.984375, 599.9921875])


def expected(hazards):
    result = [1.]
    remaining = POPULATION - 1.
    for start, end, hazard in zip((0, *ENDS), ENDS, hazards):
        for _ in range(start, end):
            remaining *= 1 - hazard
            result.append(POPULATION - remaining)
    return result


def transition_likelihood(reference, activation):
    observed = np.minimum(reference, POPULATION)
    raw, constrained, risk, growth = [], [], [], []
    for start, end, limit in zip((0, *ENDS), ENDS, activation):
        opportunities = int(np.sum(POPULATION - observed[start:end]))
        successes = int(observed[end] - observed[start])
        hazard = successes / opportunities if opportunities else None
        raw.append(hazard)
        constrained.append(min(hazard, limit) if hazard is not None else None)
        risk.append(opportunities)
        growth.append(successes)
    return raw, constrained, risk, growth


def initialize(activation):
    global GRID, LOG_SURVIVAL, STAGES, ACTIVATION
    ACTIVATION = activation
    rounds = np.diff((0, *ENDS))
    factor = np.cumprod((1 - np.array(activation)) ** rounds)
    bounds = POPULATION - (POPULATION - 1) * factor
    GRID = np.unique(np.r_[np.arange(1, POPULATION), GRID_EXTRA, bounds])
    LOG_SURVIVAL = np.log(POPULATION - GRID)
    STAGES = []
    for index, (round_count, limit) in enumerate(zip(rounds, activation)):
        left = LOG_SURVIVAL[:1] if index == 0 else LOG_SURVIVAL
        delta = LOG_SURVIVAL[None, :] - left[:, None]
        authorized = (delta <= 1e-10) & (delta >= round_count * np.log1p(-limit) - 1e-10)
        trajectories = tuple(
            (POPULATION - np.exp(left[:, None] + delta * step / round_count)).astype(np.float32)
            for step in range(1, round_count + 1)
        )
        STAGES.append((authorized, trajectories))


def mae_grid_fit(reference):
    costs = np.zeros(1)
    parents = []
    for start, (authorized, trajectories) in zip((0, *ENDS), STAGES):
        stage_cost = np.zeros(authorized.shape, dtype=np.float32)
        for offset, trajectory in enumerate(trajectories, 1):
            stage_cost += np.abs(trajectory - reference[start + offset])
        combined = stage_cost + costs[:, None]
        combined[~authorized] = np.inf
        parent = np.argmin(combined, axis=0)
        costs = combined[parent, np.arange(len(GRID))]
        parents.append(parent)
    endpoints = []
    index = int(np.argmin(costs))
    for parent in reversed(parents):
        endpoints.append(index)
        index = parent[index]
    ends = LOG_SURVIVAL[endpoints[::-1]]
    return [max(0., min(limit, float(-np.expm1(delta / count))))
            for delta, count, limit in zip(np.diff(np.r_[LOG_SURVIVAL[0], ends]),
                                           np.diff((0, *ENDS)), ACTIVATION)]


def distance(actual, simulated):
    return mean(abs(a - b) for a, b in zip(actual, simulated))


def fit_event(item):
    event = item['event']
    if 'input_error' in item:
        return dict(event=event, status='invalid_reference', reason=item['input_error'])
    reference = item['reference']
    if len(reference) != 31 or reference[0] < 1 or any(
            a > b for a, b in zip(reference, reference[1:])):
        raise ValueError(f'Unexpected reference for {event}')
    mle, constrained, risk, growth = transition_likelihood(reference, ACTIVATION)
    mle_curve = expected([p or 0. for p in constrained])
    grid = mae_grid_fit(reference)
    grid_curve = expected(grid)
    if distance(reference, mle_curve) < distance(reference, grid_curve):
        selected = [p or 0. for p in constrained]
        selected_curve = mle_curve
        selected_method = 'constrained_mle'
    else:
        selected, selected_curve = grid, grid_curve
        selected_method = 'mae_endpoint_grid'
    return dict(event=event, status='complete', actual=reference,
                mle_hazard=mle, mle_limited_hazard=constrained, risk=risk, growth=growth,
                mle_limited_curve=mle_curve, mae_fit_hazard=selected, mae_fit_curve=selected_curve,
                selected_method=selected_method, mae_mle_limited=distance(reference, mle_curve),
                mae_selected=distance(reference, selected_curve),
                population_error_floor=sum(max(0, count - POPULATION) for count in reference) / len(reference))


def write_csv(output, rows, activation):
    columns = ['event', 'status', 'reason', 'actual_0', 'actual_9', 'actual_30', 'actual_90',
               'expected_90', 'mae_selected', 'mae_mle_limited', 'population_error_floor',
               'selected_method']
    phase_names = ('0_9', '9_30', '30_90')
    field_names = ('risk_sum', 'growth', 'mle_hazard', 'mle_limited_hazard', 'mae_fit_hazard',
                   'activation', 'exposure_if_conversion_is_one', 'minimum_conversion_at_fixed_activation')
    columns.extend(f'{name}_{phase}' for phase in phase_names for name in field_names)
    with (output / 'best-configs.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for result in rows:
            row = {k: result[k] for k in columns if k in result}
            if result['status'] == 'complete':
                reference = result['actual']
                row.update(actual_0=reference[0], actual_9=reference[3], actual_30=reference[10],
                           actual_90=reference[30], expected_90=result['mae_fit_curve'][-1])
                for index, phase in enumerate(phase_names):
                    effective = result['mae_fit_hazard'][index]
                    active = activation[index]
                    row.update({f'{key}_{phase}': value for key, value in zip(field_names, (
                        result['risk'][index], result['growth'][index], result['mle_hazard'][index],
                        result['mle_limited_hazard'][index], effective, active, effective / active,
                        effective / active))})
            writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=24)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    activation = tuple(manifest['activation'])
    events = manifest['events']
    args.output.mkdir(parents=True, exist_ok=True)
    print(f'Fitting {len(events)} events with {args.workers} CPU workers', flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(activation,)) as pool:
        for count, row in enumerate(pool.map(fit_event, events, chunksize=4), 1):
            rows.append(row)
            if count % 100 == 0 or count == len(events):
                print(f'{count}/{len(events)} evaluated', flush=True)
    write_csv(args.output, rows, activation)
    (args.output / 'curves.json').write_text(json.dumps(rows), encoding='utf-8')
    fitted = [row for row in rows if row['status'] == 'complete']
    summary = dict(status_counts=Counter(row['status'] for row in rows),
                   population=POPULATION, activation=activation, grid_points=len(GRID_EXTRA) + 602,
                   phase_end_minutes=[end * 3 for end in ENDS],
                   mean_mae_selected=mean(r['mae_selected'] for r in fitted),
                   median_mae_selected=median(r['mae_selected'] for r in fitted),
                   mean_mae_mle_limited=mean(r['mae_mle_limited'] for r in fitted),
                   initial_count_above_one=sum(r['actual'][0] > 1 for r in fitted),
                   cases_above_capacity=sum(r['actual'][-1] > POPULATION for r in fitted),
                   cases_at_rate_bound=[sum(abs(r['mae_fit_hazard'][i] - a) < 1e-7 for r in fitted)
                                        for i, a in enumerate(activation)],
                   mae_method_counts=Counter(r['selected_method'] for r in fitted))
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()