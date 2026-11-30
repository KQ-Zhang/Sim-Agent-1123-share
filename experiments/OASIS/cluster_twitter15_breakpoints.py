"""Cluster aligned Twitter15 propagation rates and check alternative representations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits


COUNTS = tuple(range(2, 9))
RANDOM_SEED = 42
EARLY, LATER = 'early_concentrated', 'later_sustained'
DETAIL_NAMES = {
    3: ('早期集中', '逐步衰减', '后程偏重'),
    4: ('快速集中', '早期活跃后衰减', '中段持续', '后程偏重'),
}


def rates_by_round(fit):
    breaks = fit['break_minutes']
    rates = fit['rates']
    return [q for a, b, q in zip((0, *breaks), (*breaks, 90), rates)
            for _ in range((b - a) // 3)]


def normalized_growth(y):
    change = y - y[:, :1]
    return change / change[:, -1:]


def features(shape, intensity, dev, weight=0.):
    # The sum of coordinate variances sets one common scale for the shape block.
    x = shape[:, 1:-1]
    x = x / np.sqrt(x[dev].var(axis=0).sum())
    level = (intensity - np.mean(intensity[dev])) / np.std(intensity[dev])
    if weight:
        x = np.column_stack((x, weight * level))
    return x


def fit_model(x, dev, k, seed=RANDOM_SEED, n_init=20):
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(x[dev])


def compare_k(x, dev, test):
    candidates = []
    for k in COUNTS:
        model = fit_model(x, dev, k)
        candidates.append(dict(k=k, development=float(silhouette_score(x[dev], model.labels_)),
                               test=float(silhouette_score(x[test], model.predict(x[test])))))
    return candidates


def stability(x, dev, test, baseline):
    rng = np.random.default_rng(RANDOM_SEED)
    pool = np.flatnonzero(dev)
    reference = baseline.predict(x[test])
    scores = []
    for _ in range(100):
        selected = rng.choice(pool, size=int(.8 * len(pool)), replace=False)
        fit = fit_model(x, selected, baseline.n_clusters, seed=int(rng.integers(2**31)), n_init=10)
        scores.append(adjusted_rand_score(reference, fit.predict(x[test])))
    return dict(repetitions=100, training_fraction=.8, median_ari=float(np.median(scores)),
                ari_p10=float(np.quantile(scores, .10)), ari_p90=float(np.quantile(scores, .90)))


def summarize_cluster(label, mask, events, actual, actual_share, rate, hazard_share, dev, distances):
    times = (3, 10, 20)
    first_half = np.argmax(actual_share[mask] >= .5, axis=1) * 3
    ranked = np.flatnonzero(mask)[np.argsort(distances[mask])]
    return dict(
        label=label, events=int(mask.sum()), development=int((mask & dev).sum()),
        test=int((mask & ~dev).sum()),
        observed_share_median={str(t * 3): float(np.median(actual_share[mask, t])) for t in times},
        hazard_share_median={str(t * 3): float(np.median(hazard_share[mask, t])) for t in times},
        median_minutes_to_half=float(np.median(first_half)),
        median_actual_90=float(np.median(actual[mask, -1])),
        over_600=int((actual[mask, -1] > 600).sum()),
        median_phase_rate={f'{a * 3}_{b * 3}': float(np.median(rate[mask, a:b].mean(axis=1)))
                           for a, b in zip((0, 3, 10), (3, 10, 30))},
        representative_events=[events[i]['event'] for i in ranked[:5]],
    )


def export_assignments(path, rows, labels, shape, actual, actual_share, rate, distances, detailed):
    fields = ['event', 'status', 'split', 'cluster', 'cluster_k3', 'cluster_k4', 'actual_90',
              'first_9min_share', 'first_30min_share', 'first_60min_share',
              'hazard_share_9min', 'hazard_share_30min', 'hazard_share_60min',
              'mean_rate_0_9', 'mean_rate_9_30', 'mean_rate_30_90',
              'distance_to_cluster_center', 'reason']
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        for row, i in rows:
            out = dict(event=row['event'], split=row.get('split', ''), status=row['status'])
            if i is None:
                if row['status'] == 'complete':
                    out.update(status='no_growth', actual_90=row['actual'][-1],
                               reason='No observed increase over 0–90 minutes')
                else:
                    out['reason'] = row['reason']
            else:
                out.update(cluster=labels[i], actual_90=int(actual[i, -1]),
                           distance_to_cluster_center=distances[i])
                out.update({f'cluster_k{k}': f'{k}{chr(65 + ids[i])}'
                            for k, ids in detailed.items()})
                for t in (3, 10, 20):
                    out[f'first_{t*3}min_share'] = actual_share[i, t]
                    out[f'hazard_share_{t*3}min'] = shape[i, t]
                for a, b in zip((0, 3, 10), (3, 10, 30)):
                    out[f'mean_rate_{a*3}_{b*3}'] = np.mean(rate[i, a:b])
            writer.writerow(out)


def plot(output, summary, labels, rates, share, actual, font):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, fontManager

    if font:
        fontManager.addfont(font)
        plt.rcParams['font.family'] = FontProperties(fname=font).get_name()
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    colors = ('#007b78', '#a14c25')
    names = ('早期集中型', '较晚持续型')
    ids = (EARLY, LATER)
    minutes = np.arange(0, 91, 3)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout='constrained')
    fig.suptitle('Twitter15 传播时序聚类', x=.02, ha='left', fontweight='bold', fontsize=20)
    rate_ax, share_ax, score_ax, size_ax = axes.flat
    for label, name, color in zip(ids, names, colors):
        mask = labels == label
        q25, q50, q75 = np.quantile(rates[mask] * 100, [.25, .5, .75], axis=0)
        rate_ax.stairs(q50, minutes, baseline=None, lw=2.3, color=color, label=f'{name}（{mask.sum():,}）')
        rate_ax.fill_between(minutes, np.r_[q25, q25[-1]], np.r_[q75, q75[-1]],
                             step='post', color=color, alpha=.12)
        q25, q50, q75 = np.quantile(share[mask] * 100, [.25, .5, .75], axis=0)
        share_ax.plot(minutes, q50, color=color, lw=2.3, label=name)
        share_ax.fill_between(minutes, q25, q75, color=color, alpha=.12)
    rate_ax.set(title='分段拟合的转发概率', ylabel='每轮概率（%）', xlabel='分钟')
    rate_ax.legend(frameon=False, fontsize=9, loc='upper right')
    share_ax.set(title='真实累计新增占比', ylabel='占 90 分钟新增人数（%）', xlabel='分钟')
    share_ax.legend(frameon=False, fontsize=9)
    for key, label, color in (('development', '开发事件', '#344f69'), ('test', '留出事件', '#6c64a0')):
        scores = [r[key] for r in summary['selection']]
        score_ax.plot(COUNTS, scores, marker='o', color=color, label=label)
    score_ax.set(title='不同类数的轮廓系数', xlabel='类别数', ylabel='轮廓系数', xticks=COUNTS)
    score_ax.legend(frameon=False, fontsize=9)
    boxes = size_ax.boxplot([actual[labels == label, -1] for label in ids],
                            tick_labels=names, patch_artist=True, whis=(10, 90),
                            showfliers=False, medianprops={'color': '#263548'})
    for box, color in zip(boxes['boxes'], colors):
        box.set_facecolor(color)
        box.set_alpha(.35)
    size_ax.set(title='90 分钟真实参与规模', ylabel='累计人数（对数轴）', yscale='log')
    for ax in axes.flat:
        ax.grid(axis='y', alpha=.17)
        ax.set_axisbelow(True)
        title = ax.get_title()
        ax.set_title('')
        ax.set_title(title, loc='left')
    fig.savefig(output / 'clusters.png', dpi=160, facecolor='white')


def detailed_partitions(x, dev, test, within, labels, events, actual, actual_share, rate, shape):
    configurations, ordered_assignments = {}, {}
    for k, names in DETAIL_NAMES.items():
        model = fit_model(x, dev, k)
        ids = model.predict(x)
        distances = model.transform(x)[np.arange(len(x)), ids]
        order = np.argsort(-model.cluster_centers_.mean(axis=1))
        ordered = np.argsort(order)[ids]
        ordered_assignments[k] = ordered
        clusters = []
        for i, name in enumerate(names):
            mask = ordered == i
            profile = summarize_cluster(f'{k}{chr(65+i)}', mask, events, actual,
                                        actual_share, rate, shape, dev, distances)
            profile.update(name=name, original_early=int((mask & (labels == EARLY)).sum()),
                           original_later=int((mask & (labels == LATER)).sum()))
            clusters.append(profile)
        constrained = fit_model(x, dev & within, k).predict(x[within])
        configurations[k] = dict(
            clusters=clusters, stability=stability(x, dev, test, model),
            within_capacity_refit_ari=float(adjusted_rand_score(ids[within], constrained)),
        )
    return configurations, ordered_assignments


def plot_detailed(output, details, assignments, rates, actual_share):
    import matplotlib.pyplot as plt

    minutes = np.arange(0, 91, 3)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.3), layout='constrained')
    fig.suptitle('三类与四类传播时序对照', x=.02, ha='left', fontsize=20, fontweight='bold')
    palette = ('#007b78', '#5364a6', '#ab7729', '#a14729')
    for (k, detail), (share_ax, rate_ax) in zip(details.items(), axes):
        for i, profile in enumerate(detail['clusters']):
            mask = assignments[k] == i
            label = f"{profile['label']}  {profile['name']}（{mask.sum()}）"
            color = palette[i]
            q50 = np.median(rates[mask], axis=0) * 100
            share_ax.plot(minutes, np.median(actual_share[mask], axis=0) * 100,
                          color=color, lw=2.2, label=label)
            rate_ax.stairs(q50, minutes, baseline=None, color=color, lw=2.2)
        share_ax.set_title(f'{k} 类的真实累计增长', loc='left')
        share_ax.set_ylabel('占 90 分钟新增人数（%）')
        share_ax.set_ylim(0, 105)
        share_ax.legend(loc='lower right', frameon=False, fontsize=9)
        rate_ax.set_title(f'{k} 类的拟合转发概率', loc='left')
        rate_ax.set_ylabel('每轮概率（%）')
        for ax in (share_ax, rate_ax):
            ax.set(xlabel='分钟', xticks=(0, 15, 30, 45, 60, 75, 90))
            ax.grid(axis='y', alpha=.17)
            ax.set_axisbelow(True)
    ymax = max(ax.get_ylim()[1] for ax in axes[:, 1])
    for ax in axes[:, 1]:
        ax.set_ylim(0, ymax)
    fig.savefig(output / 'clusters-k3-k4.png', dpi=160, facecolor='white')


def run(source, output, font):
    raw = source.read_bytes()
    all_events = json.loads(raw)
    valid = [r for r in all_events if r['status'] == 'complete']
    events = [r for r in valid if r['actual'][-1] > r['actual'][0]]
    rate = np.array([rates_by_round(r['full']['adaptive']) for r in events])
    if rate.shape != (len(events), 30) or np.any(rate < 0) or np.any(rate >= 1):
        raise ValueError('Invalid fitted rate schedule')
    actual = np.array([r['actual'] for r in events])
    simulated = np.array([r['full']['adaptive']['curve'] for r in events])
    hazard = -np.log1p(-rate)
    cumulative = np.column_stack((np.zeros(len(rate)), np.cumsum(hazard, axis=1)))
    if np.any(cumulative[:, -1] <= 0) or np.any(simulated[:, -1] <= simulated[:, 0]):
        raise ValueError('Growing events require a nonzero fitted hazard and expected growth')
    shape = cumulative / cumulative[:, -1:]
    actual_share = normalized_growth(actual)
    fit_share = normalized_growth(simulated)
    magnitude = np.log1p(simulated[:, -1] - simulated[:, 0])
    dev = np.array([r['split'] == 'development' for r in events])
    test = ~dev
    x = features(shape, magnitude, dev)
    selection = compare_k(x, dev, test)
    chosen = max(selection, key=lambda r: r['development'])['k']
    model = fit_model(x, dev, chosen)
    if chosen != 2:
        raise ValueError(f'The summary labels require two clusters, selected {chosen}')
    assignment = model.predict(x)
    early_id = max(range(chosen), key=lambda i: np.median(shape[assignment == i, 10]))
    labels = np.where(assignment == early_id, EARLY, LATER)
    distance = model.transform(x)[np.arange(len(x)), assignment]
    clusters = [summarize_cluster(label, labels == label, events, actual, actual_share, rate, shape,
                                  dev, distance) for label in (EARLY, LATER)]
    within = actual[:, -1] <= 600
    fixed_rate = np.array([rates_by_round(r['full']['fixed']) for r in events])
    fixed_hazard = np.column_stack((np.zeros(len(rate)), np.cumsum(-np.log1p(-fixed_rate), axis=1)))
    fixed_shape = fixed_hazard / fixed_hazard[:, -1:]
    sensitivity = {}
    for name, series, weight, subset in (
            ('fixed_breakpoint_hazard_timing', fixed_shape, 0., np.ones_like(dev)),
            ('observed_growth_timing', actual_share, 0., np.ones_like(dev)),
            ('fitted_growth_timing', fit_share, 0., np.ones_like(dev)),
            ('below_capacity_hazard_timing', shape, 0., within),
            ('hazard_timing_plus_quarter_weight_size', shape, .25, np.ones_like(dev)),
            ('hazard_timing_plus_half_weight_size', shape, .50, np.ones_like(dev)),
            ('hazard_timing_plus_equal_weight_size', shape, 1., np.ones_like(dev)),
    ):
        training = subset & dev
        xt = features(series, magnitude, training, weight)
        scores = compare_k(xt, training, subset & test)
        best = max(scores, key=lambda r: r['development'])
        alt = fit_model(xt, training, best['k']).predict(xt[subset])
        alternative_groups = []
        for i in range(best['k']):
            mask = alt == i
            alternative_groups.append(dict(
                events=int(mask.sum()),
                median_actual_90=float(np.median(actual[subset, -1][mask])),
                median_actual_share_30=float(np.median(actual_share[subset, 10][mask])),
            ))
        sensitivity[name] = dict(selected_k=best['k'], scores=scores,
                                 ari_to_main=float(adjusted_rand_score(assignment[subset], alt)),
                                 cluster_profiles=alternative_groups)
    detailed, detailed_assignments = detailed_partitions(
        x, dev, test, within, labels, events, actual, actual_share, rate, shape)
    summary = dict(input_sha256=hashlib.sha256(raw).hexdigest(), valid=len(valid), assigned=len(events),
                   no_growth=len(valid)-len(events), invalid=len(all_events)-len(valid),
                   development=int(dev.sum()), test=int(test.sum()), selected_k=chosen,
                   selection=selection, clusters=clusters, stability=stability(x, dev, test, model),
                   sensitivity=sensitivity, detailed_partitions=detailed)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    index = {r['event']: i for i, r in enumerate(events)}
    export_assignments(output / 'events.csv', [(r, index.get(r['event'])) for r in all_events],
                       labels, shape, actual, actual_share, rate, distance, detailed_assignments)
    plot(output, summary, labels, rate, actual_share, actual, font)
    plot_detailed(output, detailed, detailed_assignments, rate, actual_share)
    print(json.dumps({'clusters': clusters, 'selection': selection, 'stability': summary['stability'],
                      'sensitivity': {x: (r['selected_k'], r['ari_to_main'])
                                      for x, r in sensitivity.items()}}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('curves', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--font', type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.curves, args.output, args.font)