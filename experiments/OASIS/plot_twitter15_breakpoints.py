"""Plot retrospective fits and held-out Twitter15 forecasts."""
import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager


def plot(directory, font_path):
    summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    rows = json.loads((directory / 'curves.json').read_text(encoding='utf-8'))
    test = [r for r in rows if r.get('split') == 'test' and r['actual'][-1] <= 600]
    choices = [
        r for r in test
        if r['full']['adaptive']['break_minutes']
        and r['full']['adaptive']['break_minutes'][0] != 9
        and r['full']['fixed']['mae'] - r['full']['adaptive']['mae'] >= 2
    ]
    target = median(r['actual'][-1] for r in test)
    example = min(choices, key=lambda r: abs(r['actual'][-1] - target))
    actual = example['actual']
    minutes = range(0, 91, 3)

    if font_path:
        fontManager.addfont(font_path)
        plt.rcParams['font.family'] = FontProperties(fname=font_path).get_name()
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.unicode_minus': False})
    actual_color, fixed_color, adaptive_color, decay_color = '#222f43', '#a95729', '#007b78', '#594fa1'
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8), layout='constrained')
    history, future, forecast_mae, knots = axes.flat
    fig.suptitle('Twitter15 传播曲线与拐点验证', x=.02, ha='left', fontsize=20, fontweight='bold')

    history.plot(minutes, actual, color=actual_color, lw=2.4, label='实际传播')
    history.plot(minutes, example['full']['fixed']['curve'],
                 color=fixed_color, label='固定拐点')
    history.plot(minutes, example['full']['adaptive']['curve'],
                 color=adaptive_color, label='自动拐点')
    for minute in example['full']['adaptive']['break_minutes']:
        history.axvline(minute, color=adaptive_color, lw=1, ls=':', alpha=.6)
    history.set(title='用整段数据拟合同一个事件', xlabel='分钟', ylabel='累计参与人数')
    history.legend(frameon=False, fontsize=9)

    future.axvspan(0, 30, color='#ecf1f6', label='模型可见数据')
    future.plot(minutes, actual, color=actual_color, lw=2.4, label='实际传播')
    forecasts = example['forecasts']['30']
    for name, color, label in (
            ('fixed', fixed_color, '固定拐点'),
            ('adaptive', adaptive_color, '自动拐点'),
            ('fixed_decay', decay_color, '固定拐点＋平滑衰减')):
        curve = [actual[10], *forecasts[name]['curve']]
        future.plot(range(30, 91, 3), curve, color=color, lw=1.7, ls='--', label=label)
    future.set(title='只看前 30 分钟后预测同一事件', xlabel='分钟', ylabel='累计参与人数')
    future.legend(frameon=False, fontsize=9)

    cutoff_scores = summary['test']['by_cutoff']
    for name, color, label in (
            ('fixed', fixed_color, '固定拐点'),
            ('adaptive', adaptive_color, '自动拐点'),
            ('fixed_decay', decay_color, '固定拐点＋平滑衰减'),
            ('adaptive_decay', '#598643', '自动拐点＋平滑衰减')):
        forecast_mae.plot((30, 45, 60), [cutoff_scores[str(x)][name]['mae'] for x in (30, 45, 60)],
                          color=color, marker='o', label=label)
    forecast_mae.set(title=f"{summary['test']['events']} 个留出事件的预测误差",
                     xlabel='已观测时长（分钟）', ylabel='后续曲线 MAE（人数）', xticks=(30, 45, 60))
    forecast_mae.legend(frameon=False, fontsize=9)

    for item, color in zip(
            (s for s in summary['retrospective_boundary_sensitivity'] if s['penalty'] == 0),
            (fixed_color, adaptive_color, decay_color)):
        values = item['first_break_minutes']
        x = range(6, 82, 3)
        knots.plot(x, [values.get(str(k), 0) for k in x], marker='.', color=color,
                   label=f"最短段 {item['min_segment_minutes']} 分钟")
    knots.set(title='最短分段如何影响第一个拐点',
              xlabel='第一个拐点（分钟）', ylabel='事件数', xticks=(6, 9, 12, 21, 36, 60, 81))
    knots.legend(frameon=False, fontsize=9)

    for ax in axes.flat:
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
        ax.title.set_ha('left')
        ax.title.set_position((0, ax.title.get_position()[1]))
    figure_path = directory / 'validation.png'
    fig.savefig(figure_path, dpi=160, facecolor='white')
    print(f'Example event {example["event"]}; figure {figure_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--font', type=Path)
    args = parser.parse_args()
    plot(args.directory, args.font)