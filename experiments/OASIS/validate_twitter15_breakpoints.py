"""Validate continuous piecewise propagation curves on Twitter15."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from math import log, log1p
from pathlib import Path
from statistics import mean, median

import numpy as np


CAPACITY = 600
TOTAL = 30
CUTOFFS = (10, 15, 20)
FIXED = (3, 10)
MIN_SEGMENT = 3
MAX_BREAKS = 2
PENALTIES = (0., 0.5, 1., 2., 4., 8., 16.)
HALF_LIVES = (None, 15, 30, 60, 120)
MODELS = ('constant', 'fixed', 'recent', 'adaptive', 'fixed_decay', 'adaptive_decay')


def mean_curve(initial, hazards):
    remaining = CAPACITY - min(initial, CAPACITY)
    curve = [CAPACITY - remaining]
    for hazard in hazards:
        remaining *= 1 - hazard
        curve.append(CAPACITY - remaining)
    return curve


def prefix_likelihood(actual):
    clipped = np.minimum(actual, CAPACITY)
    exposure = np.r_[0, np.cumsum(CAPACITY - clipped[:-1])]
    growth = clipped - clipped[0]

    def segment(start, end):
        n = int(exposure[end] - exposure[start])
        k = int(growth[end] - growth[start])
        if n == 0:
            return 0., 0.
        hazard = min(.99, k / n)
        cost = -k * log(hazard) if k else 0.
        cost -= (n - k) * log1p(-hazard)
        return hazard, cost

    return segment


def adaptive_paths(segment, end, min_segment=MIN_SEGMENT):
    """Find each exact minimum-likelihood partition with 0, 1 or 2 breaks."""
    costs = {(a, b): segment(a, b)[1] for a in range(end)
             for b in range(a + min_segment, end + 1)}
    previous = {b: (costs[0, b], ()) for b in range(min_segment, end + 1)}
    paths = [previous[end]]
    for count in range(1, MAX_BREAKS + 1):
        current = {}
        for b in range((count + 1) * min_segment, end + 1):
            current[b] = min(
                (previous[a][0] + costs[a, b], (*previous[a][1], a))
                for a in range(count * min_segment, b - min_segment + 1)
            )
        previous = current
        paths.append(previous[end])
    return paths


def adaptive_breaks(paths, end, penalty):
    return min(paths, key=lambda path: (path[0] + penalty * len(path[1]) * log(end),
                                       len(path[1]), path[1]))[1]


def segment_hazards(segment, end, breaks):
    return [segment(a, b)[0] for a, b in zip((0, *breaks), (*breaks, end))]


def expand(breaks, end, rates):
    return [q for a, b, q in zip((0, *breaks), (*breaks, end), rates) for _ in range(a, b)]


def forecast(initial, hazard, cutoff, half_life):
    steps = TOTAL - cutoff
    hazards = ([hazard] * steps if half_life is None else
               [hazard * 2 ** (-3 * i / half_life) for i in range(steps)])
    return mean_curve(initial, hazards)[1:]


def score(actual, predicted):
    residuals = [p - y for y, p in zip(actual, predicted)]
    return (mean(abs(x) for x in residuals), abs(residuals[-1]), residuals[-1])


def fixed_breaks(end):
    return tuple(k for k in FIXED if k < end)


def full_fit(actual, penalty):
    segment = prefix_likelihood(actual)
    fixed = fixed_breaks(TOTAL)
    adaptive = adaptive_breaks(adaptive_paths(segment, TOTAL), TOTAL, penalty)
    out = {}
    for name, breaks in zip(('fixed', 'adaptive'), (fixed, adaptive)):
        rates = segment_hazards(segment, TOTAL, breaks)
        curve = mean_curve(actual[0], expand(breaks, TOTAL, rates))
        out[name] = dict(break_minutes=[3 * k for k in breaks], rates=rates, curve=curve,
                         mae=score(actual, curve)[0])
    return out


def prepare_forecasts(actual, cutoff):
    segment = prefix_likelihood(actual[:cutoff + 1])
    paths = adaptive_paths(segment, cutoff)
    fixed = fixed_breaks(cutoff)
    context = dict(
        constant=segment(0, cutoff)[0],
        fixed=segment(fixed[-1] if fixed else 0, cutoff)[0],
        recent=segment(cutoff - 5, cutoff)[0],
        adaptive={},
    )
    for penalty in PENALTIES:
        breaks = adaptive_breaks(paths, cutoff, penalty)
        context['adaptive'][penalty] = (segment(breaks[-1] if breaks else 0, cutoff)[0], breaks)
    return context


def development_losses(rows):
    fixed = {half: [] for half in HALF_LIVES}
    adaptive = {(p, half): [] for p in PENALTIES for half in HALF_LIVES}
    for row in rows:
        actual = row['reference']
        for cutoff, context in row['contexts'].items():
            initial, target = actual[cutoff], actual[cutoff + 1:]
            for half in HALF_LIVES:
                fixed[half].append(score(target, forecast(initial, context['fixed'], cutoff, half))[0])
                for penalty, (hazard, _) in context['adaptive'].items():
                    adaptive[penalty, half].append(score(target, forecast(initial, hazard, cutoff, half))[0])
    fixed_loss = {key: mean(values) for key, values in fixed.items()}
    adaptive_loss = {key: mean(values) for key, values in adaptive.items()}
    return fixed_loss, adaptive_loss


def predict_all(row, settings):
    actual = row['reference']
    out = {}
    for cutoff, context in row['contexts'].items():
        hazard, breaks = context['adaptive'][settings['adaptive_penalty']]
        decay_hazard, decay_breaks = context['adaptive'][settings['adaptive_decay_penalty']]
        policies = (
            (context['constant'], None, ()),
            (context['fixed'], None, fixed_breaks(cutoff)),
            (context['recent'], None, ()),
            (hazard, None, breaks),
            (context['fixed'], settings['fixed_half_life'], fixed_breaks(cutoff)),
            (decay_hazard, settings['adaptive_half_life'], decay_breaks),
        )
        methods = {}
        for method, (q, half_life, knots) in zip(MODELS, policies):
            curve = forecast(actual[cutoff], q, cutoff, half_life)
            mae, end_error, bias = score(actual[cutoff + 1:], curve)
            methods[method] = dict(mae=mae, endpoint_error=end_error, endpoint_bias=bias,
                                   break_minutes=[3 * k for k in knots], curve=curve)
        out[3 * cutoff] = methods
    return out


def metrics(rows):
    by_cutoff = {}
    for cutoff in (3 * step for step in CUTOFFS):
        by_cutoff[cutoff] = {
            model: {
                key: mean(row['forecasts'][cutoff][model][key] for row in rows)
                for key in ('mae', 'endpoint_error', 'endpoint_bias')
            } for model in MODELS
        }
    overview = {
        model: {
            key: mean(group[model][key] for group in by_cutoff.values())
            for key in ('mae', 'endpoint_error', 'endpoint_bias')
        } for model in MODELS
    }
    return dict(events=len(rows), overview=overview, by_cutoff=by_cutoff)


def paired_interval(rows, model, baseline):
    delta = np.array([
        mean(r['forecasts'][c][model]['mae'] - r['forecasts'][c][baseline]['mae']
             for c in r['forecasts']) for r in rows
    ])
    rng = np.random.default_rng(42)
    draws = delta[rng.integers(0, len(delta), size=(4000, len(delta)))].mean(axis=1)
    return dict(mean_delta=float(delta.mean()), interval_95=np.quantile(draws, [.025, .975]).tolist(),
                events_improved=int(np.count_nonzero(delta < -1e-8)),
                events_worsened=int(np.count_nonzero(delta > 1e-8)))


def retrospective(rows):
    fixed = [row['full']['fixed']['mae'] for row in rows]
    adaptive = [row['full']['adaptive']['mae'] for row in rows]
    return dict(fixed_mean=mean(fixed), adaptive_mean=mean(adaptive),
                fixed_median=median(fixed), adaptive_median=median(adaptive),
                adaptive_improved=sum(x < y - 1e-8 for x, y in zip(adaptive, fixed)),
                breakpoint_counts=Counter(len(row['full']['adaptive']['break_minutes']) for row in rows),
                breakpoint_minutes=Counter(k for row in rows for k in row['full']['adaptive']['break_minutes']))


def boundary_sensitivity(rows):
    """Describe full-curve breakpoint locations under different minimum lengths."""
    results = []
    for minimum in (2, 3, 4):
        for penalty in (0., .5):
            first = Counter()
            counts = Counter()
            for row in rows:
                segment = prefix_likelihood(row['actual'])
                paths = adaptive_paths(segment, TOTAL, min_segment=minimum)
                breaks = adaptive_breaks(paths, TOTAL, penalty)
                counts[len(breaks)] += 1
                if breaks:
                    first[3 * breaks[0]] += 1
            results.append(dict(min_segment_minutes=3 * minimum, penalty=penalty,
                                first_break_minutes=first, breakpoint_counts=counts))
    return results


def export_csv(path, rows):
    fields = ['event', 'split', 'status', 'reason', 'actual_0', 'actual_90', 'over_capacity',
              'full_fixed_mae', 'full_adaptive_mae', 'adaptive_break_minutes', 'adaptive_rates']
    fields.extend(f'{m}_{k}_mae' for m in (30, 45, 60) for k in MODELS)
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        for row in rows:
            base = dict(event=row['event'], status=row['status'])
            if row['status'] != 'complete':
                writer.writerow(dict(base, reason=row['reason']))
                continue
            actual = row['actual']
            adaptive = row['full']['adaptive']
            writer.writerow(dict(base, split=row['split'], actual_0=actual[0], actual_90=actual[-1],
                                 over_capacity=actual[-1] > CAPACITY,
                                 full_fixed_mae=row['full']['fixed']['mae'],
                                 full_adaptive_mae=adaptive['mae'],
                                 adaptive_break_minutes=json.dumps(adaptive['break_minutes']),
                                 adaptive_rates=json.dumps(adaptive['rates']),
                                 **{f'{m}_{k}_mae': f['mae'] for m, fs in row['forecasts'].items()
                                    for k, f in fs.items()}))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    raw = args.manifest.read_bytes()
    events = json.loads(raw)['events']
    args.output.mkdir(parents=True, exist_ok=True)
    valid, invalid = [], []
    for item in events:
        event = item['event']
        if 'input_error' in item:
            invalid.append(dict(event=event, status='invalid_reference', reason=item['input_error']))
            continue
        # The split uses source IDs only, before inspecting curve outcomes.
        assignment = int(hashlib.sha256(f'twitter15-breakpoints-v1:{event}'.encode()).hexdigest()[:8], 16)
        split = 'test' if assignment % 4 == 0 else 'development'
        actual = item['reference']
        if len(actual) != TOTAL + 1 or actual[0] < 1 or any(a > b for a, b in zip(actual, actual[1:])):
            raise ValueError(f'Invalid cumulative series for {event}')
        valid.append(dict(event=event, reference=actual, split=split,
                          contexts={cutoff: prepare_forecasts(actual, cutoff) for cutoff in CUTOFFS}))
    dev = [row for row in valid if row['split'] == 'development']
    print(f'{len(dev)} development | {len(valid)-len(dev)} test | {len(invalid)} invalid', flush=True)
    fixed_loss, adaptive_loss = development_losses(dev)
    flat = min(PENALTIES, key=lambda p: (adaptive_loss[p, None], -p))
    p_decay, half = min(adaptive_loss, key=lambda key: (adaptive_loss[key], -key[0]))
    fixed_half = min(fixed_loss, key=fixed_loss.get)
    settings = dict(adaptive_penalty=flat, adaptive_decay_penalty=p_decay,
                    adaptive_half_life=half, fixed_half_life=fixed_half)
    print(f'Development-selected settings: {settings}', flush=True)
    rows = [
        dict(event=row['event'], split=row['split'], status='complete', actual=row['reference'],
             full=full_fit(row['reference'], flat), forecasts=predict_all(row, settings))
        for row in valid
    ]
    heldout = [row for row in rows if row['split'] == 'test']
    within = [row for row in heldout if row['actual'][-1] <= CAPACITY]
    pairs = (('adaptive', 'fixed'), ('adaptive_decay', 'fixed_decay'),
             ('adaptive_decay', 'fixed'), ('adaptive_decay', 'recent'))
    summary = dict(
        manifest_sha256=hashlib.sha256(raw).hexdigest(), population=CAPACITY,
        eligible=len(rows), invalid=len(invalid), development=len(dev), settings=settings,
        max_breakpoints=MAX_BREAKS, min_segment_minutes=3 * MIN_SEGMENT,
        development_tuning=dict(fixed=[dict(half_life=h, mae=x) for h, x in fixed_loss.items()],
                                adaptive=[dict(penalty=p, half_life=h, mae=x)
                                          for (p, h), x in adaptive_loss.items()]),
        test=metrics(heldout), test_within_capacity=metrics(within),
        paired={f'{model}_vs_{baseline}': paired_interval(heldout, model, baseline)
                for model, baseline in pairs},
        retrospective_all=retrospective(rows), retrospective_test=retrospective(heldout),
        retrospective_boundary_sensitivity=boundary_sensitivity(rows),
    )
    all_rows = sorted([*rows, *invalid], key=lambda row: row['event'])
    export_csv(args.output / 'events.csv', all_rows)
    write_json(args.output / 'curves.json', all_rows)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'test': summary['test']['overview'],
                      'retrospective_all': summary['retrospective_all']}, indent=2), flush=True)


if __name__ == '__main__':
    main()