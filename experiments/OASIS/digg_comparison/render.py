"""Render the 20-event Digg comparison after all seed pairs are complete."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager

from run import MINUTES, read


MODE_NAMES = ('快速集中', '早期活跃后衰减', '中段持续', '后程偏重')
ARMS = (
    ('A', '概率预测', '#4368aa', '--'),
    ('B', '原始提示词', '#aa5e25', '-'),
    ('C', '调优提示词', '#007a73', '-'),
)


def render(results, font):
    summary = read(results/'summary.json')
    cases = read(results/'case-curves.json')
    if summary['status'] != 'complete' or len(cases) != 20:
        raise ValueError('The complete 20-event report is required')
    if font:
        fontManager.addfont(font)
        plt.rcParams['font.family'] = FontProperties(fname=font).get_name()
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.unicode_minus': False, 'font.size': 9})
    fig, panes = plt.subplots(4, 5, figsize=(15, 9), sharex=True, sharey='col')
    fig.subplots_adjust(left=.078, right=.99, top=.88, bottom=.14, hspace=.15, wspace=.21)
    fig.suptitle('Twitter15 二十条原帖的传播曲线对照', fontsize=17, x=.02, y=.975, ha='left')
    for col, pane in enumerate(panes[0]):
        pane.set_title(['45–79 人', '80–119 人', '120–159 人', '160–219 人', '220–299 人'][col],
                       fontsize=11, fontweight='bold', pad=12)
    for idx, (pane, case) in enumerate(zip(panes.flat, cases)):
        if idx % 5 == 0:
            pane.set_ylabel(MODE_NAMES[idx // 5] + '\n累计参与人数')
        pane.plot(MINUTES, case['actual'], color='#223048', lw=1.9, label='真实记录')
        for arm, label, color, style in ARMS:
            pane.plot(MINUTES, case['arms'][arm]['curve'], color=color, ls=style, lw=1.55, label=label)
        delta = case['arms']['C']['score']['mae'] - case['arms']['B']['score']['mae']
        pane.text(.04, .96, f"{case['case']}  ΔMAE {delta:+.1f}", transform=pane.transAxes,
                  va='top', fontsize=8, color='#33445d')
        pane.set(xticks=(0, 30, 60, 90), xlim=(0, 90))
        pane.grid(axis='y', alpha=.18)
        pane.set_axisbelow(True)
    for col in range(5):
        highest = max(max(case['actual'], default=0) for case in cases[col::5])
        simulated = max(max(case['arms'][arm]['curve']) for case in cases[col::5]
                        for arm, *_ in ARMS)
        panes[0, col].set_ylim(0, max(highest, simulated) * 1.10)
    handles, labels = panes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .058),
               ncol=4, frameon=False)
    fig.text(.5, .034, '横轴为分钟。橙线和绿线为三个种子的平均轨迹。ΔMAE 为调优组减原始组。',
             ha='center', fontsize=10)
    destination = results/'comparison.png'
    fig.savefig(destination, dpi=165, facecolor='white')
    plt.close(fig)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--font', type=Path)
    args = parser.parse_args()
    print(render(args.results, args.font))