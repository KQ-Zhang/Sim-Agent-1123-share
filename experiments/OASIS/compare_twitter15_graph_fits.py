"""Paired same-sample calibration of four sparse Twitter15 propagation graphs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from numba import njit
import numpy as np

from fit_twitter15_equivalent import ENDS, TAU, event_rates, load_events


ROOT = 32
SEED = 312190
NETWORKS = ('random', 'community', 'nested', 'oasis')
DISCOVERY = .50


def make_graphs(baseline):
    n = baseline['agent_count']
    original = [tuple(edge) for edge in baseline['edges']]
    outdegree = np.bincount([u for u, _ in original], minlength=n)
    graphs = {'oasis': original}
    rng = np.random.default_rng(SEED)
    permutation = rng.permutation(n)
    inverse = np.argsort(permutation)
    for topology in NETWORKS[:-1]:
        rng = np.random.default_rng(SEED)
        pairs = []
        for follower, degree in enumerate(outdegree):
            destinations = set()
            position = int(inverse[follower])
            large = permutation[(position // 75) * 75:(position // 75 + 1) * 75]
            small = large[(position % 75 // 19) * 19:(position % 75 // 19 + 1) * 19]
            for _ in range(degree):
                mode = rng.random()
                pool = permutation
                if topology == 'nested' and mode < .60:
                    pool = small
                elif topology != 'random' and mode < .84:
                    pool = large
                eligible = [v for v in pool if v != follower and v not in destinations]
                destinations.add(int(rng.choice(eligible)))
            pairs.extend((follower, target) for target in sorted(destinations))
        graphs[topology] = pairs
    return graphs


def reverse_edges(edges, n):
    counts = np.bincount([publisher for _, publisher in edges], minlength=n)
    incoming = np.full((n, counts.max()), -1, dtype=np.int32)
    cursor = np.zeros(n, dtype=np.int32)
    for follower, publisher in sorted(edges):
        incoming[publisher, cursor[publisher]] = follower
        cursor[publisher] += 1
    return incoming, counts


@njit(cache=True)
def replay(incoming, counts, rates, scales, seed):
    n = len(counts)
    np.random.seed(seed)
    seen = np.zeros(n, dtype=np.bool_)
    seen[ROOT] = True
    active = np.empty(n, dtype=np.int32)
    active[0] = ROOT
    birth = np.zeros(n, dtype=np.int32)
    depth = np.zeros(n, dtype=np.int32)
    cumulative = np.ones(91, dtype=np.int32)
    size = 1
    direct = 0
    deepest = 0
    decay = np.exp(-np.arange(91) / TAU)
    weights = np.empty(n, dtype=np.float64)
    for t in range(1, 91):
        phase = 0 if t <= 3 else (1 if t <= 21 else 2)
        prior_size = size
        weights[0] = rates[phase, 0] * scales[0]
        peer_rate = rates[phase, 1] * scales[1]
        for i in range(1, prior_size):
            weights[i] = weights[i - 1] + peer_rate * decay[t - birth[i]]
        total = weights[prior_size - 1]
        for _ in range(np.random.poisson(total)):
            i = np.searchsorted(weights[:prior_size], np.random.random() * total, side='right')
            author = active[i]
            discover = np.random.random() < DISCOVERY
            draw = np.random.random()
            if discover:
                target = int(draw * n)
            elif counts[author] > 0:
                target = incoming[author, int(draw * counts[author])]
            else:
                continue
            if seen[target]:
                continue
            seen[target] = True
            active[size] = target
            birth[size] = t
            depth[size] = depth[i] + 1
            deepest = max(deepest, depth[size])
            direct += int(i == 0)
            size += 1
        cumulative[t] = size
    return cumulative, deepest, direct / max(size - 1, 1)


@njit(cache=True)
def batch(incoming, counts, rates, scales, seeds):
    curves = np.zeros((len(rates), 91))
    shape = np.zeros((len(rates), 2))
    for i in range(len(rates)):
        for j in range(seeds.shape[1]):
            curve, depth, share = replay(incoming, counts, rates[i], scales, seeds[i, j])
            curves[i] += curve
            shape[i, 0] += depth
            shape[i, 1] += share
    return curves / seeds.shape[1], shape / seeds.shape[1]


def errors(actual, expected):
    difference = np.abs(actual - expected)
    mae = difference[:, 1:].mean(axis=1)
    checkpoints = difference[:, ENDS]
    score = .5 * (mae + checkpoints.mean(axis=1))
    return np.column_stack((score, mae, checkpoints))


def run(args):
    events, excluded, archive_total = load_events(args.archive, args.texts)
    rows = [row for row in events if row['curve'][90] < 500]
    baseline_raw = args.oasis.read_bytes()
    baseline = json.loads(baseline_raw)
    networks = make_graphs(baseline)
    n = baseline['agent_count']
    rng = np.random.default_rng(SEED)
    rate_bank = np.asarray([event_rates(row) for row in rows])
    actual = np.asarray([row['curve'] for row in rows])
    actual_shape = np.asarray([row['shape'][:2] for row in rows])
    tuning_seeds = rng.integers(2**31 - 1, size=(len(rows), args.fit_draws))
    evaluation_seeds = rng.integers(2**31 - 1, size=(len(rows), args.eval_draws))
    grid = [(a, b) for a in (1., 1.5, 2., 2.5, 3., 3.5, 4.)
            for b in (1., 1.5, 2., 2.5, 3.)]
    metric_names = ('objective', 'mae_minutes_1_90', 'mae_3', 'mae_21', 'mae_90')
    results, details, predictions = {}, {}, {}
    print(f'Fitting and evaluating the same {len(rows)} cascades', flush=True)
    for name in NETWORKS:
        graph = networks[name]
        incoming, counts = reverse_edges(graph, n)
        tried = []
        for pair in grid:
            projected, _ = batch(incoming, counts, rate_bank, np.asarray(pair), tuning_seeds)
            tried.append((float(errors(actual, projected)[:, 0].mean()), pair))
        _, best = min(tried)
        expected, shapes = batch(incoming, counts, rate_bank, np.array(best), evaluation_seeds)
        err = errors(actual, expected)
        results[name] = dict(zip(metric_names, err.mean(axis=0).tolist()))
        results[name].update(
            multipliers=best, root_followers=int(counts[ROOT]), edge_count=len(graph),
            expected_final_mean=float(expected[:, 90].mean()),
            mean_depth_error=float(np.abs(shapes[:, 0] - actual_shape[:, 0]).mean()),
            mean_root_share_error=float(np.abs(shapes[:, 1] - actual_shape[:, 1]).mean()),
            grid_results=[dict(scales=pair, objective=score) for score, pair in tried])
        details[name] = err
        predictions[name] = {'mean_curve': expected.mean(axis=0).tolist(),
                             'median_curve': np.median(expected, axis=0).tolist()}
        results[name]['examples'] = {
            row['event']: {'actual': actual[i, list(ENDS)].tolist(),
                           'expected': expected[i, list(ENDS)].tolist()}
            for i, row in enumerate(rows)
            if row['event'] in ('491241885399539712', '366025766183514112')}
        print(name, best, {metric: round(results[name][metric], 3) for metric in metric_names}, flush=True)
    samples = rng.integers(len(rows), size=(2000, len(rows)))
    for name in NETWORKS[:-1]:
        delta = details[name][:, 1] - details['oasis'][:, 1]
        results[name]['mae_difference_vs_oasis_bootstrap_95'] = np.quantile(
            delta[samples].mean(axis=1), [.025, .975]).tolist()
    args.output.mkdir(parents=True, exist_ok=False)
    summary = dict(
        archive_total=archive_total, included=len(rows), invalid_or_short=len(excluded),
        excluded_500_or_more=len(events) - len(rows), rule='90-minute cumulative unique users < 500',
        same_data_for_fit_and_evaluation=True, checkpoints=ENDS, agents=n,
        edges_per_graph=len(baseline['edges']), oasis_graph_sha256=hashlib.sha256(baseline_raw).hexdigest(),
        probability_of_global_discovery=DISCOVERY, fit_draws=args.fit_draws, evaluation_draws=args.eval_draws,
        observed_mean_checkpoints=actual[:, ENDS].mean(axis=0).tolist(), models=results)
    for name, data in {
        'summary': summary, 'graphs': networks,
        'population-curves': {'observed': actual.mean(axis=0).tolist(), **predictions},
    }.items():
        (args.output / f'{name}.json').write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    with (args.output / 'per-event.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['event', 'actual_3', 'actual_21', 'actual_90',
                         *(f'{name}_{metric}' for name in NETWORKS for metric in metric_names)])
        for i, row in enumerate(rows):
            writer.writerow([row['event'], *actual[i, list(ENDS)],
                             *(v for name in NETWORKS for v in details[name][i])])
    print(f'Completed: {args.output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'texts', 'oasis', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--fit-draws', type=int, default=4)
    parser.add_argument('--eval-draws', type=int, default=24)
    run(parser.parse_args())
