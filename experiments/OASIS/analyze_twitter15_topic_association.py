"""Join Twitter15 topics with four propagation clusters and test the association."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from scipy.stats import chi2, random_table
from sklearn.feature_extraction.text import TfidfVectorizer

from label_twitter15_topics import TOPICS, source_rows


MODES = {'4A': '快速集中', '4B': '早期活跃后衰减', '4C': '中段持续', '4D': '后程偏重'}
PARTITIONS = {
    2: {'2A': '早期集中型', '2B': '较晚持续型'},
    3: {'3A': '早期集中', '3B': '逐步衰减', '3C': '后程偏重'},
    4: MODES,
}
TWO_MODE_CODES = {'early_concentrated': '2A', 'later_sustained': '2B', '': ''}
STATUS = {'complete': '纳入相关性分析', 'no_growth': '90 分钟无新增', 'invalid_reference': '根帖校验失败'}
VERACITY = {'true': '真实', 'false': '虚假', 'unverified': '未经证实', 'non-rumor': '非传闻'}
OASIS_TOPICS = dict(zip(
    ('Entertainment', 'Terrorism & War', 'Politics', 'Business', 'Science & Technology',
     'Health', 'Natural Disasters', 'Education', 'Urban Legends', 'Others'),
    (t for t in TOPICS if t != 'sports'),
))
SIZE_BINS = (75, 150, 300, 600)
RESAMPLES = 19999
SEED = 42


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def percent_adjusted(p):
    """Benjamini–Hochberg correction across cells with positive expectations."""
    q = np.ones(p.shape)
    ix = np.argsort(p)
    ranked = np.minimum.accumulate((p[ix] * len(ix) / np.arange(1, len(ix)+1))[::-1])[::-1]
    q[ix] = np.minimum(ranked, 1.)
    return q


def contingency(rows, strata=None, topic_field='topic', modes=MODES):
    lookup = {k: i for i,k in enumerate(TOPICS)}
    mode_indices = {mode: i for i, mode in enumerate(modes)}
    ids = np.array([lookup[r[topic_field]] * len(modes) + mode_indices[r['mode']] for r in rows])
    shape = len(TOPICS), len(modes)

    def counts(index):
        return np.bincount(ids[index], minlength=np.prod(shape)).reshape(shape)

    if strata is None:
        return [counts(slice(None))]
    groups = {}
    for index, row in enumerate(rows):
        key = strata(row)
        groups.setdefault(key, []).append(index)
    return [counts(index) for index in groups.values()]


def independence_test(rows, strata=None, topic_field='topic', modes=MODES):
    blocks = contingency(rows, strata, topic_field, modes)
    observed = sum(blocks)
    expected = np.zeros_like(observed, dtype=float)
    simulated = np.zeros((RESAMPLES, *observed.shape), dtype=np.int32)
    rng = np.random.default_rng(SEED)
    for block in blocks:
        row_margins, col_margins = block.sum(axis=1), block.sum(axis=0)
        expected += np.outer(row_margins, col_margins) / block.sum()
        ri = np.flatnonzero(row_margins)
        ci = np.flatnonzero(col_margins)
        if len(ri) == 1 or len(ci) == 1:
            simulated += block
        else:
            samples = random_table.rvs(row_margins[ri], col_margins[ci],
                                       size=RESAMPLES, random_state=rng)
            simulated[:, ri[:, None], ci[None, :]] += samples
    valid = expected > 0
    residual = observed[valid] - expected[valid]
    simulated_residual = simulated[:, valid] - expected[valid]
    statistic = float(np.sum(residual**2 / expected[valid]))
    null = np.sum(simulated_residual**2 / expected[valid], axis=1)
    global_p = (1 + int(np.count_nonzero(null >= statistic - 1e-10))) / (RESAMPLES+1)
    cell_p = (1 + (np.abs(simulated_residual) >= np.abs(residual) - 1e-10).sum(axis=0)) / (RESAMPLES+1)
    cell_q = np.ones_like(expected)
    cell_q[valid] = percent_adjusted(cell_p)
    df = (np.count_nonzero(observed.sum(axis=1))-1)*(np.count_nonzero(observed.sum(axis=0))-1)
    result = dict(events=len(rows), strata=len(blocks), statistic=statistic, p_permutation=global_p,
                  observed=observed.tolist(), expected=expected.tolist(), cell_q=cell_q.tolist())
    if strata is None:
        dim = min(np.count_nonzero(observed.sum(axis=1))-1, np.count_nonzero(observed.sum(axis=0))-1)
        result.update(df=int(df), p_asymptotic=float(chi2.sf(statistic, df)),
                      cramers_v=float(np.sqrt(statistic/(len(rows)*dim))),
                      expected_cells_below_five=int(np.sum(expected[valid] < 5)))
    return result


def size_band(row):
    return int(np.searchsorted(SIZE_BINS, row['actual_90'], side='left'))


def group_similar_headlines(rows, threshold=.8):
    texts = []
    for row in rows:
        text = re.sub(r'https?://\S+|\burl\b|@\w+', ' ', row['headline'].lower())
        texts.append(' '.join(re.findall(r'[\w]+', text)))
    terms = TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), sublinear_tf=True).fit_transform(texts)
    sim = (terms @ terms.T).tocoo()
    parents = list(range(len(rows)))

    def root(index):
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for i, j, score in zip(sim.row, sim.col, sim.data):
        if i < j and score >= threshold:
            a, b = root(i), root(j)
            parents[max(a,b)] = min(a,b)
    buckets = {}
    for index, row in enumerate(rows):
        buckets.setdefault(root(index), []).append(row)
    reps = []
    for group in buckets.values():
        rep = min(group, key=lambda r: sha256(r['event'].encode()).hexdigest())
        reps.append(rep)
        for row in group:
            row['story_group'] = rep['event']
            row['story_group_size'] = len(group)
    return reps, Counter(len(group) for group in buckets.values())


def atlas(rows, result, mode_labels=MODES):
    observed = np.array(result['observed'])
    expected = np.array(result['expected'])
    q = np.array(result['cell_q'])
    counts = Counter(r['topic'] for r in rows)
    mode_totals = observed.sum(axis=0)
    return [
        dict(topic=topic, name=TOPICS[topic][0], all_events=counts[topic], eligible=int(observed[i].sum()),
             cells=[dict(mode=code, count=int(observed[i,j]),
                         share=float(observed[i,j]/max(1, observed[i].sum())),
                         difference_vs_overall=float(observed[i,j]/max(1, observed[i].sum())-mode_totals[j]/mode_totals.sum()),
                         expected=float(expected[i,j]), q=float(q[i,j]))
                    for j,code in enumerate(mode_labels)])
        for i,topic in enumerate(TOPICS)
    ]


def compare_partitions(rows, eligible, representatives, results):
    comparison = {}
    for k, modes in PARTITIONS.items():
        if k == 4:
            primary = results['primary']
            deduplicated = results['story_representatives']
        else:
            def use_partition(r):
                return dict(r, mode=r[f'mode_k{k}'])
            primary = independence_test([use_partition(r) for r in eligible], modes=modes)
            deduplicated = independence_test([use_partition(r) for r in representatives], modes=modes)
        comparison[k] = dict(modes=modes, topics=atlas(rows, primary, modes), primary=primary,
                             deduplicated=deduplicated)
    return comparison


def plot(partitions, output, font):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from matplotlib.font_manager import FontProperties, fontManager
    if font:
        fontManager.addfont(font)
        plt.rcParams['font.family'] = FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    fig, panes = plt.subplots(
        1, len(partitions), figsize=(4.5 + 1.35 * sum(partitions), 7.2), layout='constrained',
        squeeze=False, gridspec_kw={'width_ratios': list(partitions)},
    )
    axes = panes[0]
    fig.suptitle('Twitter15 各内容主题的传播模式占比',
                 fontweight='bold', fontsize=20, x=.02, ha='left')
    for index, (ax, (k, result)) in enumerate(zip(axes, partitions.items())):
        rows = sorted(result['topics'], key=lambda row: -row['eligible'])
        percentages = np.array([[cell['share'] for cell in row['cells']] for row in rows])
        img = ax.imshow(percentages, cmap='Blues', vmin=0, vmax=1, aspect='auto')
        ax.set_title(f'{k} 类传播', fontsize=14, pad=12)
        ax.set_yticks(range(len(rows)), [
            f"{row['name']}（{row['eligible']}）" if index == 0 else '' for row in rows
        ])
        ax.set_xticks(range(k), [f'{code}\n{name}' for code, name in result['modes'].items()])
        for i in range(len(rows)):
            for j in range(k):
                share = percentages[i, j]
                ax.text(j, i, f'{share:.1%}', ha='center', va='center', fontsize=10,
                        color='white' if share >= .60 else '#142239')
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel('百分比以该主题有传播分类的事件数为分母' if index == 0 else '',
                      fontsize=10, labelpad=10)
    bar = fig.colorbar(img, ax=axes.tolist(), shrink=.8, ticks=np.linspace(0, 1, 6),
                       format=PercentFormatter(xmax=1, decimals=0))
    bar.set_label('主题内占比', fontsize=11)
    fig.savefig(output, dpi=170, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('texts', type=Path)
    parser.add_argument('labels', type=Path)
    parser.add_argument('clusters', type=Path)
    parser.add_argument('oasis', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--font', type=Path)
    parser.add_argument('--review', type=Path)
    args = parser.parse_args()
    texts = source_rows(args.texts)
    payload = json.loads(args.labels.read_text(encoding='utf-8'))
    if payload['source_sha256'] != sha256(args.texts.read_bytes()).hexdigest():
        raise ValueError('Topic labels have different source headlines')
    labels = payload['labels']
    review = json.loads(args.review.read_text(encoding='utf-8')) if args.review else {}
    if set(review) - set(labels) or set(review.values()) - set(TOPICS):
        raise ValueError('Headline review contains unknown events or labels')
    cluster_rows = csv_rows(args.clusters)
    clusters = {r['event']: r for r in cluster_rows}
    if len(clusters) != len(cluster_rows) or {r[0] for r in texts} != set(labels) or set(labels) != set(clusters):
        raise ValueError('All three input event sets must match one-to-one')
    oasis = {r['id']: r['topic_category'] for r in csv_rows(args.oasis) if r['source']=='twitter15'}
    rows = []
    for event, headline, veracity in texts:
        cluster = clusters[event]
        row = dict(event=event, headline=headline, veracity=veracity, status=cluster['status'],
                   mode=cluster['cluster_k4'], mode_k2=TWO_MODE_CODES[cluster['cluster']],
                   mode_k3=cluster['cluster_k3'], actual_90=int(cluster['actual_90']) if cluster['actual_90'] else None,
                   first_30min_share=float(cluster['first_30min_share']) if cluster['first_30min_share'] else None,
                   oasis=oasis.get(event, ''), **labels[event])
        if event in review:
            row.update(manual_checked=True, manual_changed=row['topic'] != review[event],
                       topic=review[event])
        rows.append(row)
    eligible = [r for r in rows if r['status']=='complete']
    if any(r['mode'] not in MODES for r in eligible):
        raise ValueError('Every eligible event requires a four-cluster label')
    story_reps, story_profile = group_similar_headlines(eligible)
    main_result = independence_test(eligible)
    results = dict(
        primary=main_result,
        veracity_stratified=independence_test(eligible, strata=lambda r: r['veracity']),
        size_stratified=independence_test(eligible, strata=size_band),
        size_and_veracity_stratified=independence_test(eligible, strata=lambda r: (r['veracity'],size_band(r))),
        within_600=independence_test([r for r in eligible if r['actual_90']<=600]),
        agreed_topic_only=independence_test([r for r in eligible if not r['adjudicated']]),
        pass_a=independence_test(eligible, topic_field='pass_a'),
        pass_b=independence_test(eligible, topic_field='pass_b'),
        story_representatives=independence_test(story_reps),
        story_representatives_stratified=independence_test(story_reps, strata=lambda r: (r['veracity'],size_band(r))),
        exclude_other=independence_test([r for r in eligible if r['topic']!='other']),
    )
    comparison = compare_partitions(rows, eligible, story_reps, results)
    overlap = [r for r in rows if r['oasis']]
    result = dict(
        status_counts=Counter(r['status'] for r in rows),
        spot_checked=len(review), spot_changes=sum(r.get('manual_changed', False) for r in rows),
        topic_agreements=sum(not r['adjudicated'] for r in rows),
        oasis_matches=sum(r['topic']==OASIS_TOPICS[r['oasis']] for r in overlap), oasis_rows=len(overlap),
        story_group_sizes=story_profile, size_bins=SIZE_BINS, permutations=RESAMPLES,
        topics={k:v[0] for k,v in TOPICS.items()}, modes=MODES, statuses=STATUS, veracity=VERACITY,
        topic_table=atlas(rows, main_result), adjusted_topic_table=atlas(rows, results['size_and_veracity_stratified']),
        results=results, partitions=comparison,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'topic-association.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    (args.output/'events.json').write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')
    plot({4: comparison[4]}, args.output/'topic-patterns.png', args.font)
    plot(comparison, args.output/'topic-patterns-k2-k3-k4.png', args.font)
    for name,r in results.items():
        print(name,r['events'],r['p_permutation'],r.get('cramers_v'),r['statistic'])
    print('Annotation agreement',result['topic_agreements'], 'OASIS agreement',result['oasis_matches'], '/', len(overlap))
    print('Headline groups',story_profile)
    for k, partition in comparison.items():
        main, dedup = partition['primary'], partition['deduplicated']
        print(f'K={k}: counts={list(map(sum, zip(*main["observed"])))} '
              f'p={main["p_permutation"]} V={main["cramers_v"]} dedup_p={dedup["p_permutation"]}')


if __name__ == '__main__':
    main()