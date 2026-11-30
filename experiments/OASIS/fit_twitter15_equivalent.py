"""Fit and compare synthetic propagation networks at 3, 21 and 90 minutes."""
import argparse
import ast
from collections import defaultdict, deque
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from numba import njit


ENDS = (3, 21, 90)
POPULATION = 8192
CONTACTS = 40
TAU = 20.0
SEED = 312190
TOPOLOGIES = ('branching', 'random', 'community', 'nested')
EXAMPLES = {'MH17': '491241885399539712', 'Fukushima': '366025766183514112'}
METRICS = ('count_3', 'count_21', 'count_90', 'max_depth_90', 'root_share_90', 'peer_branching_p90_90')


def parse_tree(data, event):
    """Keep first user participation and derive a time-respecting BFS tree."""
    first, links, roots = {}, set(), []
    for line in data.decode('utf-8').splitlines():
        if not line.strip():
            continue
        left, right = map(ast.literal_eval, line.split('->', 1))
        user, tweet, minute = right
        minute = float(minute)
        first[user] = min(first.get(user, math.inf), minute)
        if left[0] == 'ROOT':
            roots.append((user, tweet, minute))
        else:
            links.add((left[0], user, float(left[2]), minute))
    if len(roots) != 1 or roots[0][1:] != (event, 0.0):
        raise ValueError('missing or invalid root sentinel')
    root = roots[0][0]
    if first[root] != 0 or min(first.values()) < 0:
        raise ValueError('negative participation time')
    visible = {u: t for u, t in first.items() if t <= 90}
    edges = defaultdict(set)
    for parent, child, start, end in links:
        if (parent != child and parent in visible and child in visible
                and visible[parent] <= start <= end == visible[child]):
            edges[parent].add(child)
    depths, parents = {root: 0}, {}
    queue = deque([root])
    while queue:
        parent = queue.popleft()
        for child in sorted(edges[parent]):
            if child in depths:
                continue
            depths[child] = depths[parent] + 1
            parents[child] = parent
            queue.append(child)
    users = [root] + sorted((u for u in visible if u != root), key=lambda u: (visible[u], u))
    minute = np.array([math.ceil(visible[u]) for u in users], dtype=np.int64)
    depth = np.array([depths.get(u, -1) for u in users], dtype=np.int64)
    # Non-root posts at delay 0 count at minute 0, with first-phase rate estimation.
    curve = np.searchsorted(minute, np.arange(91), side='right')
    child_counts = np.unique([p for p in parents.values() if p != root], return_counts=True)[1]
    reached = len(depths) - 1
    shape = [max(depths.values()), sum(depth == 1) / max(reached, 1),
             float(np.quantile(child_counts, .9)) if len(child_counts) else 0.]
    return dict(event=event, minute=minute, depth=depth, curve=curve, shape=shape,
                coverage=(reached / (len(users) - 1) if len(users) > 1 else 1.),
                observed_through=max(first.values()))


def news_group(body):
    body = body.lower()
    if any(word in body for word in ('mh17', 'mh 17', 'malaysia airlines', 'malaysian jet', 'buk missile')):
        return 'MH17-related'
    if 'fukushima' in body:
        return 'Fukushima-related'
    return None


def load_events(archive, texts):
    groups = {}
    for line in texts.read_text(encoding='utf-8').splitlines():
        parts = line.split('\t')
        if len(parts) >= 4:
            groups[parts[1]] = news_group(' '.join(parts[2:-1]))
    events, rejected = [], {}
    with ZipFile(archive) as bundle:
        names = sorted(n for n in bundle.namelist() if '/twitter15/tree/' in n and n.endswith('.txt'))
        for name in names:
            event = Path(name).stem
            try:
                row = parse_tree(bundle.read(name), event)
            except ValueError as error:
                rejected[event] = str(error)
                continue
            if row['observed_through'] < 90:
                rejected[event] = 'last recorded participation before minute 90'
                continue
            row['group'] = groups.get(event)
            row['date'] = ((int(event) >> 22) + 1288834974657) / 86400000
            events.append(row)
    return events, rejected, len(names)


def split_events(events):
    cases = [row for row in events if row['group'] or row['event'] in EXAMPLES.values()]
    remaining = sorted((row for row in events if not row['group'] and
                        row['event'] not in EXAMPLES.values()), key=lambda row: row['date'])
    first, second = (remaining[int(len(remaining) * p)]['date'] for p in (.65, .87))
    train = [row for row in remaining if row['date'] < first - 7]
    validation = [row for row in remaining if first <= row['date'] < second - 7]
    test = [row for row in remaining if row['date'] >= second]
    return train, validation, test, cases, [first, second]


def event_rates(row):
    minute, depth = row['minute'][1:], row['depth'][1:]
    rates = np.empty((3, 2))
    share = (np.sum(depth == 1) + 1) / (np.sum(depth > 0) + 2)
    for i, (start, end) in enumerate(zip((0, *ENDS), ENDS)):
        phase = (minute <= end) & ((minute > start) if i else (minute >= 0))
        unknown = np.sum(phase & (depth < 0))
        direct = np.sum(phase & (depth == 1)) + share * unknown
        secondary = np.sum(phase & (depth > 1)) + (1. - share) * unknown
        ages = np.arange(start + 1, end + 1)[:, None] - minute[None, :]
        exposure = np.sum(np.exp(-np.maximum(ages, 0) / TAU) * (ages > 0))
        # One exposure-unit of smoothing limits estimates with small risk sets.
        rates[i] = (direct / (end - start), (secondary + .02) / (exposure + 1))
    return rates


def contacts(topology, seed):
    if topology == 'branching':
        return np.empty((0, 0), dtype=np.int32)
    rng = np.random.default_rng(seed)
    shape = (POPULATION, CONTACTS)
    graph = rng.integers(POPULATION, size=shape, dtype=np.int32)
    if topology == 'random':
        return graph
    node = np.arange(POPULATION, dtype=np.int32)[:, None]
    same = rng.random(shape)
    block = POPULATION // 8
    broad = (node // block) * block + rng.integers(block, size=shape, dtype=np.int32)
    graph = np.where(same < .84, broad, graph)
    if topology == 'nested':
        block //= 4
        local = (node // block) * block + rng.integers(block, size=shape, dtype=np.int32)
        graph = np.where(same < .60, local, graph)
    return graph


def export_contact_graph(output, candidates):
    """Save the best validation candidate with an explicit shared graph."""
    topology = min((t for t in TOPOLOGIES if t != 'branching'),
                   key=lambda t: candidates[t]['validation_loss'])
    seed = SEED + 1
    np.savez_compressed(output / 'contact-graph.npz', targets=contacts(topology, seed),
                        topology=topology, seed=seed, checkpoints=ENDS, decay_minutes=TAU,
                        rate_multipliers=candidates[topology]['multipliers'])


@njit(cache=True)
def grow(graph, rates, multiplier, seed, prefix_minute, prefix_depth, start):
    np.random.seed(seed)
    seen = np.zeros(POPULATION, dtype=np.bool_)
    seen[0] = True
    nodes = np.zeros(POPULATION, dtype=np.int32)
    births = np.zeros(POPULATION, dtype=np.int32)
    depths = np.zeros(POPULATION, dtype=np.int32)
    offspring = np.zeros(POPULATION, dtype=np.int32)
    curve = np.ones(91, dtype=np.int32)
    size = 1
    for i in range(1, len(prefix_minute)):
        target = np.random.randint(1, POPULATION)
        while seen[target]:
            target = np.random.randint(1, POPULATION)
        seen[target] = True
        nodes[size] = target
        births[size] = prefix_minute[i]
        depths[size] = max(1, prefix_depth[i])
        size += 1
    for minute in range(start + 1):
        curve[minute] = np.searchsorted(prefix_minute, minute, side='right')
    for minute in range(start + 1, 91):
        phase = 0 if minute <= 3 else (1 if minute <= 21 else 2)
        prior_size = size
        for i in range(prior_size):
            if i == 0:
                strength = rates[phase, 0] * multiplier[0]
            else:
                strength = rates[phase, 1] * multiplier[1] * np.exp(-(minute - births[i]) / TAU)
            for _ in range(np.random.poisson(strength)):
                if i == 0 or graph.shape[0] == 0:
                    target = np.random.randint(POPULATION)
                else:
                    target = graph[nodes[i], np.random.randint(graph.shape[1])]
                if seen[target]:
                    continue
                seen[target] = True
                nodes[size] = target
                births[size] = minute
                depths[size] = depths[i] + 1
                offspring[i] += 1
                size += 1
        curve[minute] = size
    nonzero = offspring[1:size][offspring[1:size] > 0]
    branch_p90 = np.quantile(nonzero, .9) if len(nonzero) else 0.
    return curve, np.array([float(np.max(depths[:size])),
                             offspring[0] / max(size - 1, 1), branch_p90])


def simulate(graph, rates, multiplier, seeds, prefix=None):
    if prefix is None:
        minute, depth, start = np.array([0]), np.array([0]), 0
    else:
        mask = prefix['minute'] <= 3
        minute, depth, start = prefix['minute'][mask], prefix['depth'][mask], 3
    curves, shapes = zip(*(grow(graph, rate, multiplier, int(seed), minute, depth, start)
                           for rate, seed in zip(rates, seeds)))
    return np.asarray(curves), np.asarray(shapes)


def observed_metrics(rows):
    return np.asarray([[*row['curve'][list(ENDS)], *row['shape']] for row in rows])


def simulated_metrics(curves, shapes):
    return np.column_stack((curves[:, list(ENDS)], shapes))


def distribution_loss(actual, generated):
    """Compare log-scaled counts, tree shapes, and consecutive growth ratios."""
    columns = np.array([0, 1, 2, 3, 5])
    actual, generated = actual.copy(), generated.copy()
    actual[:, columns] = np.log1p(actual[:, columns])
    generated[:, columns] = np.log1p(generated[:, columns])
    quantiles = np.linspace(.05, .95, 19)
    marginal = np.mean(abs(np.quantile(actual, quantiles, axis=0) -
                           np.quantile(generated, quantiles, axis=0)), axis=0)
    # Also compare growth ratios, so independently good counts cannot conceal timing mismatch.
    real_growth = actual[:, 1:3] - actual[:, :2]
    sim_growth = generated[:, 1:3] - generated[:, :2]
    growth = np.mean(abs(np.quantile(real_growth, quantiles, axis=0) -
                         np.quantile(sim_growth, quantiles, axis=0)))
    return float((np.mean(marginal[:3]) + np.mean(marginal[3:]) + growth) / 3)


def metric_quantiles(values):
    return {name: [round(float(x), 3) for x in np.quantile(values[:, i], [.1, .5, .9])]
            for i, name in enumerate(METRICS)}


def forecasts(graph, multiplier, bank, train, rows, rng, draws):
    training_curves = np.asarray([row['curve'] for row in train])
    log_prefix = np.log1p(training_curves[:, 3])
    early_shares = training_curves[:, 1:3] / training_curves[:, 3:4]
    results = []
    comparisons = []
    for row in rows:
        early = row['curve'][1:3] / row['curve'][3]
        distance = abs(log_prefix - np.log1p(row['curve'][3])) + np.mean(abs(early_shares - early), axis=1)
        closest = np.argsort(distance, kind='stable')[:max(10, int(np.sqrt(len(train))))]
        sample = rng.choice(closest, draws)
        rate_sample = bank[sample]
        curves, _ = simulate(graph, rate_sample, multiplier, rng.integers(2**31 - 1, size=draws), row)
        analogs = training_curves[sample].copy()
        analogs[:, 4:] += (row['curve'][3] - analogs[:, 3])[:, None]
        analogs[:, :4] = row['curve'][:4]
        for predictions, output in ((curves, results), (analogs, comparisons)):
            quantiles = np.quantile(predictions, [.1, .5, .9], axis=0)
            output.append(dict(
                event=row['event'], count_3=int(row['curve'][3]), actual_curve=row['curve'].tolist(),
                quantile_curves=quantiles.tolist(),
                checkpoints={str(t): [int(row['curve'][t]), *quantiles[:, t].tolist()] for t in ENDS},
                mae_4_90=float(np.mean(abs(quantiles[1, 4:] - row['curve'][4:])))))
    return results, comparisons


def forecast_summary(rows):
    output = {'events': len(rows), 'mae_curve_4_90': float(np.mean([r['mae_4_90'] for r in rows]))}
    for minute in (21, 90):
        actual, low, median, high = np.asarray([r['checkpoints'][str(minute)] for r in rows]).T
        output[str(minute)] = {'mae': float(np.mean(abs(median - actual))),
                               'p10_p90_coverage': float(np.mean((low <= actual) & (actual <= high)))}
    return output


def run(args):
    events, rejected, total = load_events(args.archive, args.texts)
    train, validation, test, reserved, boundaries = split_events(events)
    bank = np.asarray([event_rates(row) for row in train])
    print(f'Trees: {total}; train: {len(train)}; validation: {len(validation)}; test: {len(test)}', flush=True)
    rng = np.random.default_rng(SEED)
    draws = args.draws
    batch = bank[rng.integers(len(bank), size=draws)]
    validation_seeds = rng.integers(2**31 - 1, size=draws)
    test_batch = bank[rng.integers(len(bank), size=draws * 3)]
    test_seeds = rng.integers(2**31 - 1, size=draws * 3)
    val_target, test_target = observed_metrics(validation), observed_metrics(test)
    candidates = {}
    for topology in TOPOLOGIES:
        graph = contacts(topology, SEED)
        best = (math.inf, None)
        for direct in (.75, 1., 1.25, 1.5, 1.75):
            for peer in (.40, .70, 1., 1.30, 1.60):
                pair = (direct, peer)
                curves, shapes = simulate(graph, batch, np.asarray(pair), validation_seeds)
                score = distribution_loss(val_target, simulated_metrics(curves, shapes))
                if score < best[0]:
                    best = (score, pair)
        candidates[topology] = {'validation_loss': best[0], 'multipliers': best[1]}
        print(f'{topology}: validation {best[0]:.4f}, multipliers {best[1]}', flush=True)

    selected = min(candidates, key=lambda key: candidates[key]['validation_loss'])
    blind_curves = {}
    for topology, result in candidates.items():
        # Test different synthetic graph seeds in addition to different event seeds.
        curves, shapes = [], []
        for block in range(3):
            graph = contacts(topology, SEED + 1 + block)
            segment = slice(block * draws, (block + 1) * draws)
            trial = simulate(graph, test_batch[segment], np.asarray(result['multipliers']), test_seeds[segment])
            curves.append(trial[0])
            shapes.append(trial[1])
        curve = np.concatenate(curves)
        values = simulated_metrics(curve, np.concatenate(shapes))
        result['test_loss'] = distribution_loss(test_target, values)
        result['test_quantiles_p10_p50_p90'] = metric_quantiles(values)
        actual_median = np.median(np.asarray([r['curve'] for r in test]), axis=0)
        result['test_median_curve_mae'] = float(np.mean(abs(np.median(curve, axis=0) - actual_median)))
        blind_curves[topology] = curve

    graph = contacts(selected, SEED + 1)
    multiplier = np.asarray(candidates[selected]['multipliers'])
    examples = [next(row for row in reserved if row['event'] == key) for key in EXAMPLES.values()]
    test_forecasts, test_analogs = forecasts(graph, multiplier, bank, train, test, rng, args.forecast_draws)
    example_forecasts, example_analogs = forecasts(graph, multiplier, bank, train, examples, rng, args.forecast_draws)
    for name, row in zip(EXAMPLES, example_forecasts):
        row['name'] = name

    args.output.mkdir(parents=True, exist_ok=False)
    curves = {'actual_test': np.asarray([r['curve'] for r in test]).tolist()}
    for topology, samples in blind_curves.items():
        curves[topology] = np.quantile(samples, [.1, .5, .9], axis=0).tolist()
    outputs = {
        'summary.json': dict(
            total=total, archive_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),
            excluded=len(rejected), train=len(train), validation=len(validation), test=len(test),
            named_group_reserved=len(reserved), embargo=len(events) - sum(map(len, (train, validation, test, reserved))),
            cutoff_utc=[datetime.fromtimestamp(day * 86400, timezone.utc).isoformat() for day in boundaries],
            timepoints=ENDS, population=POPULATION, contacts=CONTACTS, delay_decay_minutes=TAU,
            simulation_draws_per_test_topology=draws * 3, forecast_draws=args.forecast_draws,
            shape_coverage_median=float(np.median([r['coverage'] for r in test])),
            selected=selected, candidates=candidates, test_observed_quantiles_p10_p50_p90=metric_quantiles(test_target),
            forecast=forecast_summary(test_forecasts),
            empirical_analog_forecast=forecast_summary(test_analogs),
            examples=[{k: r[k] for k in ('event', 'name', 'checkpoints', 'mae_4_90')} for r in example_forecasts]),
        'curves.json': curves,
        'forecasts.json': {'test': test_forecasts, 'examples': example_forecasts,
                           'test_analogs': test_analogs, 'example_analogs': example_analogs},
        'split.json': {**{label: [r['event'] for r in rows] for label, rows in
                           zip(('train', 'validation', 'test', 'reserved'), (train, validation, test, reserved))},
                       'excluded': rejected},
        'rate-bank.json': [{'event': row['event'], 'rates': rates.tolist()} for row, rates in zip(train, bank)],
    }
    for name, data in outputs.items():
        (args.output / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    export_contact_graph(args.output, candidates)
    print(f'Selected {selected}; wrote {args.output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--texts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=384)
    parser.add_argument('--forecast-draws', type=int, default=128)
    run(parser.parse_args())
