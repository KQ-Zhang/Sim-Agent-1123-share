"""Compare the Digg and expanded OASIS runs matched by event, seed and prompt arm."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

from run import MINUTES, digest, interval, read, save, summarize_scores


ARMS = ('B', 'C')
MODE_NAMES = ('快速集中', '早期活跃后衰减', '中段持续', '后程偏重')


def exposure(folder):
    with (folder/'actions.jsonl').open(encoding='utf-8') as handle:
        actions = [json.loads(line) for line in handle]
    return [(row['round'], row['agent']) for row in actions]


def metrics(folder, run):
    result = dict(run['score'])
    cascade = read(folder/'cascade.json')
    if len(cascade) != run['curve'][-1] or cascade[0]['author'] != 32:
        raise ValueError(f'Cascade and participation count disagree in {folder}')
    depths = [post['depth'] for post in cascade[1:]]
    result.update(max_depth=max(depths, default=0),
                  mean_repost_depth=mean(depths) if depths else None,
                  direct_root_repost_pct=100*depths.count(1)/len(depths) if depths else None,
                  follow_actions=run['actions'].get('follow', 0))
    return result


def graph_stats(path):
    graph = read(path)
    edges = graph['edges']
    outgoing = Counter(a for a, _ in edges)
    incoming = Counter(b for _, b in edges)
    root_followers = {a for a, b in edges if b == 32}
    return dict(agents=graph['agent_count'], edges=len(edges),
                nonzero_outdegree=len(outgoing), nonzero_indegree=len(incoming),
                max_outdegree=max(outgoing.values()), max_indegree=max(incoming.values()),
                root_indegree=len(root_followers)), root_followers


def matched_pairs(results):
    rows = read(results/'pairs.json')
    pairs = {(row['case'], row['seed']): row for row in rows}
    if len(rows) != 60 or len(pairs) != 60 or not all(row['exposure_verified'] for row in rows):
        raise ValueError(f'Expected 60 verified event-seed pairs in {results}')
    return pairs


def compare(digg, oasis, digg_graph):
    digg_spec, oasis_spec = (read(folder/'run-spec.json') for folder in (digg, oasis))
    ignored = {'git_commit', 'topology'}
    if ({k: v for k, v in digg_spec.items() if k not in ignored}
            != {k: v for k, v in oasis_spec.items() if k not in ignored}):
        raise ValueError('Run specs disagree on the frozen simulation inputs')
    if read(digg/'probability.json') != read(oasis/'probability.json'):
        raise ValueError('The shared probability-model report changed between topologies')
    oasis_graph = oasis/'oasis-expanded-network-600.json'
    graph_hashes = (digest(digg_graph), digest(oasis_graph))
    digg_stats, digg_root = graph_stats(digg_graph)
    oasis_stats, oasis_root = graph_stats(oasis_graph)
    if ((digg_stats['edges'], oasis_stats['edges']) != (23302, 447)
            or (len(digg_root), len(oasis_root)) != (73, 73)
            or oasis_spec['topology']['sha256'] != graph_hashes[1]):
        raise ValueError('Unexpected initial network')
    original, expanded = (matched_pairs(folder) for folder in (digg, oasis))
    if original.keys() != expanded.keys():
        raise ValueError('Mismatched event-seed sets')
    cases = read(digg/'case-curves.json')
    oasis_cases = {row['case']: row for row in read(oasis/'case-curves.json')}
    if len(cases) != 20 or {row['case'] for row in cases} != oasis_cases.keys():
        raise ValueError('Expected the same 20 cases across both topologies')
    records = []
    for case in cases:
        code = case['case']
        if (any(case[key] != oasis_cases[code][key] for key in ('event', 'mode', 'source_text', 'actual'))
                or {seed for event, seed in original if event == code} != {51, 52, 53}):
            raise ValueError(f'Mismatched event identity, data or seeds for {code}')
        for arm in ARMS:
            runs = dict(digg=[], oasis=[])
            curve_gap = []
            for seed in (51, 52, 53):
                d, o = (data[code, seed]['arms'][arm] for data in (original, expanded))
                df, of = digg/d['path'], oasis/o['path']
                configs = [read(folder/'config.json') for folder in (df, of)]
                for index, config in enumerate(configs):
                    if config.pop('following_edges') != (23302, 447)[index]:
                        raise ValueError(f'Wrong edge count in {code}/{seed}/{arm}')
                    if config['input_sha256'].pop('initial_follow_network.json') != graph_hashes[index]:
                        raise ValueError(f'Wrong graph SHA-256 in {code}/{seed}/{arm}')
                d_exposure, o_exposure = (exposure(folder) for folder in (df, of))
                if (configs[0] != configs[1] or d['exposure_sha256'] != o['exposure_sha256']
                        or len(d_exposure) != d['decisions'] or len(o_exposure) != o['decisions']
                        or d_exposure != o_exposure):
                    raise ValueError(f'Runs are not paired on configuration and exposure: {code}/{seed}/{arm}')
                runs['digg'].append(metrics(df, d))
                runs['oasis'].append(metrics(of, o))
                curve_gap.append(mean(abs(x-y) for x, y in zip(d['curve'], o['curve'])))
            row = {k: case[k] for k in ('case', 'event', 'mode')}
            row.update(arm=arm, curve_gap=mean(curve_gap))
            for name, values in runs.items():
                row.update({f'{name}_{k}': v for k, v in summarize_scores(values).items()})
            row['delta_mae'] = row['oasis_mae'] - row['digg_mae']
            row['delta_end_count'] = row['oasis_end_count'] - row['digg_end_count']
            records.append(row)

    def summarize(rows):
        means = summarize_scores([{k: v for k, v in row.items() if k not in ('case', 'event', 'mode', 'arm')}
                                  for row in rows])
        deltas = [row['delta_mae'] for row in rows]
        return dict(events=len(rows), oasis_improved=sum(v < -1e-9 for v in deltas),
                    ties=sum(abs(v) <= 1e-9 for v in deltas), delta_mae_95_interval=interval(deltas),
                    **means)

    changes = {(row['case'], row['arm']): row['delta_mae'] for row in records}
    interaction = [changes[case['case'], 'C'] - changes[case['case'], 'B'] for case in cases]
    result = dict(graphs=dict(digg=digg_stats, oasis=oasis_stats, publisher_follower_overlap=len(digg_root & oasis_root)),
                  run_revisions=dict(digg=digg_spec['git_commit'], oasis=oasis_spec['git_commit']),
                  verified_cross_topology_matches=len(records)*3,
                  actual_mean_curve=[mean(values) for values in zip(*(row['actual'] for row in cases))],
                  prompt_topology_interaction=dict(delta_mae=mean(interaction), interval_95=interval(interaction)),
                  overall={arm: summarize([row for row in records if row['arm'] == arm]) for arm in ARMS},
                  by_mode={mode: {arm: summarize([row for row in records if row['arm'] == arm and row['mode'] == mode])
                                  for arm in ARMS} for mode in ('4A', '4B', '4C', '4D')})
    return result, records, cases, oasis_cases


def render(path, records, digg_cases, oasis_cases, font):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, fontManager

    if font:
        fontManager.addfont(font)
        plt.rcParams['font.family'] = FontProperties(fname=font).get_name()
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.unicode_minus': False})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7), sharey='row', layout='constrained')
    fig.suptitle('同一批 Twitter15 原帖在两个初始社区中的传播', fontsize=17)
    actual = [mean(values) for values in zip(*(row['actual'] for row in digg_cases))]
    for col, (arm, label) in enumerate(zip(ARMS, ('B · 原始提示词', 'C · 调优后提示词'))):
        curves, differences = axes[:, col]
        curves.set_title(label, fontsize=12)
        curves.plot(MINUTES, actual, label='真实记录', color='#253149', ls='--', lw=2)
        for cases, legend, color in ((digg_cases, 'Digg · 23,302 条边', '#3866a6'),
                                    (oasis_cases.values(), '扩展 OASIS · 447 条边', '#be572c')):
            average = [mean(values) for values in zip(*(row['arms'][arm]['curve'] for row in cases))]
            curves.plot(MINUTES, average, color=color, label=legend, lw=2.4)
        curves.set(xlabel='分钟', xlim=(0, 90), xticks=(0, 9, 30, 60, 90))
        curves.legend(frameon=False, loc='upper left', fontsize=9)
        rows = [row for row in records if row['arm'] == arm]
        changes = [row['delta_mae'] for row in rows]
        differences.bar(range(len(rows)), changes, color=['#be572c' if x > 0 else '#3866a6' for x in changes])
        differences.axhline(0, color='#253149', lw=.8)
        differences.set_xticks(range(2, 20, 5), MODE_NAMES, fontsize=9)
        for divider in (4.5, 9.5, 14.5):
            differences.axvline(divider, color='#d8dce2', lw=1)
        for axis in (curves, differences):
            axis.grid(axis='y', alpha=.2)
            axis.set_axisbelow(True)
    axes[0, 0].set_ylabel('平均累计参与人数')
    axes[1, 0].set_ylabel('整段 MAE 差值（扩展 OASIS − Digg）')
    fig.savefig(path, dpi=155, facecolor='white')
    plt.close(fig)
    render_all_curves(path.with_name('all-model-curves.png'), digg_cases, oasis_cases, plt)


def render_all_curves(path, digg_cases, oasis_cases, plt):
    fig, ax = plt.subplots(figsize=(11, 6.4), facecolor='white')
    fig.subplots_adjust(left=.095, right=.973, top=.77, bottom=.16)
    fig.text(.095, .945, 'Twitter15 传播曲线对比', fontsize=21, fontweight='bold', va='top')
    fig.text(.095, .875, '同一批 20 条原帖 · 两种初始社区 · 0–90 分钟', color='#45536a', fontsize=11)

    actual = [mean(values) for values in zip(*(row['actual'] for row in digg_cases))]
    probability = [mean(values) for values in zip(*(row['arms']['A']['curve'] for row in digg_cases))]
    ax.plot(MINUTES, actual, label='Twitter15 真实记录', color='#263347', lw=2.3, ls=':')
    ax.plot(MINUTES, probability, label='A · 概率模型（留出预测）', color='#00836c', lw=2.7)
    for arm, label, color in (('B', '原始提示词', '#3866a6'), ('C', '调优后提示词', '#bc5329')):
        for cases, network, style in ((digg_cases, 'Digg', '-'),
                                      (oasis_cases.values(), '扩展 OASIS', (0, (4, 3)))):
            average = [mean(values) for values in zip(*(row['arms'][arm]['curve'] for row in cases))]
            ax.plot(MINUTES, average, label=f'{arm} · {label} / {network}', color=color, lw=2.3,
                    ls=style, marker='o' if network == '扩展 OASIS' else None, markevery=(2, 4),
                    markersize=4.2, markerfacecolor='white', markeredgewidth=1.2)

    ax.set(xlabel='发帖后经过的分钟数', ylabel='平均累计参与人数', xlim=(0, 90), ylim=(0, 420),
           xticks=(0, 9, 30, 60, 90), yticks=range(0, 401, 50))
    ax.grid(color='#e0e6ef', linewidth=.8)
    ax.set_axisbelow(True)
    for edge in ('bottom', 'left'):
        ax.spines[edge].set_color('#9ba7b7')
    ax.tick_params(length=0, pad=6, labelcolor='#45536a')
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.012, 1, .10), mode='expand',
              ncols=3, frameon=False, borderaxespad=0, fontsize=10)
    fig.text(.095, .045, 'A 组用 988 条独立校准事件估计参数。B/C 每条事件取 3 个随机种子的平均轨迹。',
             color='#45536a', fontsize=10)
    fig.savefig(path, dpi=175, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('digg', type=Path)
    parser.add_argument('oasis', type=Path)
    parser.add_argument('digg_graph', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--font', type=Path)
    args = parser.parse_args()
    result, records, digg_cases, oasis_cases = compare(args.digg, args.oasis, args.digg_graph)
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output/'topology-summary.json', result)
    with (args.output/'topology-per-event.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    render(args.output/'topology-comparison.png', records, digg_cases, oasis_cases, args.font)


if __name__ == '__main__':
    main()
