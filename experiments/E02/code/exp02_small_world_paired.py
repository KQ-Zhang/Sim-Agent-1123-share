"""E02–E03 规则传播配对，兼供后续时间与画像实验。

固定邻居组和全局组共享图规模、画像和配对随机数。输出原始配对记录、逐轮 P10/P50/P90 和差值图。
日内访问权重从 E06 起复用。该模块不需要 vLLM。"""

# Support direct execution from the experiment code directory.
import sys as _experiment_sys
from pathlib import Path as _ExperimentPath
for _experiment_root in _ExperimentPath(__file__).resolve().parents:
    if (_experiment_root / "organize_experiments.py").is_file():
        _experiment_sys.path.insert(0, str(_experiment_root))
        break


import argparse
import csv
import json
import math
import random
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import repeat
from pathlib import Path

import numpy as np

from exp01_small_world_pilot import (
    FACTS,
    NEIGHBORS,
    REWIRING,
    SEED,
    STEPS,
    fixed_graph,
    publication_probability,
    synthetic_profiles,
)

ARMS = ("network", "random")
METRICS = ("first", "repeat", "cumulative", "reached", "cards")
VISIT_METRICS = ("visitors", "background_cards")
STEP_MINUTES = 30
QUANTILES = (0.1, 0.5, 0.9)


def daily_visit_weight(hour):
    """用三个截断余弦峰给出上午、下午与晚间的用户活跃权重。"""
    weight = 0.05
    for center, width, amplitude in ((10.5, 4.0, .79), (15.0, 4.0, .75), (20.0, 4.2, .87)):
        distance = abs((hour - center + 12) % 24 - 12)
        if distance < width:
            weight += amplitude * (1 + math.cos(math.pi * distance / width)) / 2
    return min(1.0, weight)


@dataclass(frozen=True)
class VisitSchedule:
    """分开表达用户日内访问与焦点源帖随事件年龄进入候选的机会。"""
    start_hour: float
    diurnal: bool
    staggered: bool

    def local_hour(self, step):
        return (self.start_hour + (step - 0.5) * STEP_MINUTES / 60) % 24

    def rates(self, step):
        activity = daily_visit_weight(self.local_hour(step)) if self.diurnal else 1.0
        if not self.staggered:
            return activity, float(step <= 2)
        age = (step - 1) * STEP_MINUTES / 60
        if age < 3:
            announcement = .08 + .72 * (1 - math.cos(math.pi * age / 3)) / 2
        elif age < 9:
            announcement = .8 * (1 + math.cos(math.pi * (age - 3) / 6)) / 2
        else:
            announcement = 0.0
        return activity, announcement


def plan_sessions(nodes, seed, schedule, steps, user_profiles):
    """预抽每步访问与源帖可用随机数，两组共用同一批会话。"""
    if schedule is None:
        return [(None, step <= 2, nodes) for step in range(1, steps + 1)]
    timing_rng = np.random.default_rng(seed + 2)
    visit_factors = None
    if schedule.diurnal and user_profiles is not None:
        visit_factors = np.array([p["visit_factors"] for p in user_profiles])
    sessions = []
    for step in range(1, steps + 1):
        visit_probability, announcement = schedule.rates(step)
        if visit_factors is not None:
            hour = int(schedule.local_hour(step))
            visit_probability = np.minimum(1, visit_probability * visit_factors[:, hour])
        visit_draws, announcement_draws = timing_rng.random((2, nodes))
        visits = visit_draws < visit_probability
        sessions.append((visits, announcement_draws < announcement, int(visits.sum())))
    return sessions


def simulate_pair(nodes, seed, schedule=None, steps=STEPS, interest_factors=None, user_profiles=None):
    """在共同随机条件下推进固定邻居组与全局组并返回逐轮统计。"""
    graph, edges, _ = fixed_graph(nodes, seed)
    rng = random.Random(seed + 1)
    if user_profiles is None:
        profiles = synthetic_profiles(nodes, rng)
    else:
        if len(user_profiles) != nodes:
            raise ValueError(f"Expected {nodes} account profiles, found {len(user_profiles)}")
        profiles = [dict(profile) for profile in user_profiles]
    if interest_factors is not None:
        for profile, factor in zip(profiles, interest_factors, strict=True):
            profile["interest"] *= factor
    draws = [[rng.random() for _ in profiles] for _ in range(steps)]
    sessions = plan_sessions(nodes, seed, schedule, steps, user_profiles)
    metrics = METRICS if schedule is None else METRICS + VISIT_METRICS
    curves = {}
    for arm in ARMS:
        recent_publishers = deque(maxlen=3)
        participants = set()
        curve = [{metric: 0 for metric in metrics}]
        for step, draws_for_step in enumerate(draws, start=1):
            eligible = set().union(*recent_publishers)
            decay = math.exp(-0.08 * (step - 1))
            visits, public, visitor_count = sessions[step - 1]
            publishers = set()
            reached = cards_delivered = 0
            for node, profile in enumerate(profiles):
                if visits is not None and not visits[node]:
                    continue
                available = len(graph[node] & eligible) if arm == "network" else len(eligible) - (node in eligible)
                public_available = public if visits is None else bool(public[node])
                cards = min(2, available) + (public_available and available < 2)
                reached += cards > 0
                cards_delivered += cards
                probability = publication_probability(profile, node in participants, decay, cards)
                if draws_for_step[node] < probability:
                    publishers.add(node)
            first = len(publishers - participants)
            participants.update(publishers)
            recent_publishers.append(publishers)
            frame = {
                "first": first,
                "repeat": len(publishers) - first,
                "cumulative": len(participants),
                "reached": reached,
                "cards": cards_delivered,
            }
            if schedule is not None:
                # Each visiting agent receives two cards. Unused slots show other topics.
                frame.update(visitors=visitor_count, background_cards=2 * visitor_count - cards_delivered)
            curve.append(frame)
        curves[arm] = curve
    return {"nodes": nodes, "seed": seed, "edges": len(edges), "arms": curves}


def progress(sizes, results, pairs, started, output, phase):
    completed = sum(len(items) for items in results.values())
    elapsed = time.monotonic() - started
    total = len(sizes) * pairs
    eta = f"{elapsed / completed * (total - completed):.1f}s" if 0 < completed < total else "—"
    lines = [
        "Fixed small-world vs global random",
        f"{phase}   |   Paired runs {completed}/{total}   |   Elapsed {elapsed:.1f}s   |   Simulations remaining {eta}",
        "",
    ]
    for nodes in sizes:
        items = results[nodes]
        done = len(items)
        width = 24
        filled = done * width // pairs
        lines.append(f"{nodes:>5} nodes   [{'#' * filled}{'.' * (width - filled)}]   {done:>2}/{pairs}")
        if items:
            ends = {arm: items[-1]["arms"][arm][-1]["cumulative"] for arm in ARMS}
            lines.append(f"              Latest pair: {ends['network']} vs {ends['random']} final unique publishers")
    lines.extend(["", "Publication rule: synthetic, shared random draws within each pair.",
                  "Uncertainty bands: P10–P90 across paired runs.", "", str(output)])
    if phase == "Complete":
        lines.append("curves.png   |   quantiles.csv   |   pairs.jsonl   |   summary.json")
    if sys.stdout.isatty():
        print("\x1b[2J\x1b[H" + "\n".join(lines), flush=True)
    else:
        print(f"{phase}: {completed}/{total} ({elapsed:.1f}s)", flush=True)


def aggregate(results, output):
    """按节点规模和轮次汇总两组分位数及种子内差值。"""
    bands_by_size = []
    rows = []
    for nodes, pairs in results.items():
        table = {}
        for arm in ARMS:
            table[arm] = {}
            for metric in pairs[0]["arms"][arm][0]:
                data = [[frame[metric] for frame in pair["arms"][arm]] for pair in pairs]
                bands = np.quantile(data, QUANTILES, axis=0)
                table[arm][metric] = bands
                for step, (lower, median, upper) in enumerate(bands.T):
                    rows.append((nodes, arm, metric, step, step * STEP_MINUTES, lower, median, upper))
        deltas = np.array([
            [100 * (network["cumulative"] - control["cumulative"]) / nodes
             for network, control in zip(pair["arms"]["network"], pair["arms"]["random"])]
            for pair in pairs
        ])
        delta_bands = np.quantile(deltas, QUANTILES, axis=0)
        table["paired"] = delta_bands
        for step, (lower, median, upper) in enumerate(delta_bands.T):
            rows.append((nodes, "paired", "cumulative_difference_pp", step, step * STEP_MINUTES, lower, median, upper))
        summary = {
            "pairs": len(pairs),
            "final_unique_p10_p50_p90": {
                arm: table[arm]["cumulative"][:, -1].tolist() for arm in ARMS
            },
            "paired_final_difference_pp_p10_p50_p90": delta_bands[:, -1].tolist(),
            "fixed_neighbor_lower_in_pairs": int(np.count_nonzero(deltas[:, -1] < 0)),
        }
        bands_by_size.append((nodes, table, summary))
    with (output / "quantiles.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("nodes", "arm", "metric", "step", "minutes", "p10", "p50", "p90"))
        writer.writerows(rows)
    return bands_by_size


def plot_curves(bands, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#a2adba",
        "axes.labelcolor": "#344354",
        "xtick.color": "#46576a",
        "ytick.color": "#46576a",
        "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(len(bands), 3, figsize=(15, 3.8 * len(bands) + 1.2), squeeze=False)
    fig.patch.set_facecolor("#fbfcfe")
    hours = np.arange(STEPS + 1) * STEP_MINUTES / 60
    styles = {"network": ("#205ba5", "-", "Fixed neighbors"),
              "random": ("#b64d1b", "--", "Global random")}
    delta_color = "#5b408b"
    for index, (nodes, table, _) in enumerate(bands):
        panels = (("cumulative", "Cumulative participation"),
                  ("first", "New participants per step"),
                  ("paired", "Paired cumulative gap"))
        for col, (metric, title) in enumerate(panels):
            ax = axes[index, col]
            ax.set_facecolor(fig.get_facecolor())
            if metric == "paired":
                lower, median, upper = table["paired"]
                ax.fill_between(hours, lower, upper, color=delta_color, alpha=.15, linewidth=0)
                ax.plot(hours, median, color=delta_color, linewidth=2.4)
                ax.axhline(0, color="#8898aa", linewidth=1)
                ax.set_ylabel("Fixed neighbors − global random (pp)")
            else:
                for arm, (color, line, _) in styles.items():
                    lower, median, upper = table[arm][metric] * (100 / nodes)
                    ax.fill_between(hours, lower, upper, color=color, alpha=.14, linewidth=0)
                    ax.plot(hours, median, color=color, linestyle=line, linewidth=2.4)
                ax.set_ylim(bottom=0)
                ax.set_ylabel("Share of accounts (%)")
            ax.set_title(f"{nodes:,} nodes · {title}", loc="left", pad=10, fontweight="bold")
            ax.set_xlim(0, hours[-1])
            ax.set_xlabel("Hours since announcement")
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dce3eb", linewidth=.75)
    for column in range(3):
        bottom = min(ax.get_ylim()[0] for ax in axes[:, column])
        top = max(ax.get_ylim()[1] for ax in axes[:, column])
        for ax in axes[:, column]:
            ax.set_ylim(bottom, top)
    handles = [Line2D([0], [0], color=color, linestyle=line, label=label, linewidth=2.4)
               for color, line, label in styles.values()]
    fig.suptitle("How far does an announcement spread?", x=.09, y=.98, ha="left",
                 fontsize=19, color="#152c45", fontweight="bold")
    fig.text(.09, .932, "Median curves and 10th–90th percentile bands across independent paired runs",
             fontsize=10, color="#46576a")
    fig.legend(handles=handles, ncol=2, loc="upper left", bbox_to_anchor=(.08, .916), frameon=False)
    fig.subplots_adjust(left=.09, right=.975, top=.81, bottom=.08, hspace=.52, wspace=.33)
    for extension in ("png", "svg"):
        fig.savefig(output / f"curves.{extension}", dpi=165)
    plt.close(fig)


def run(output, sizes, pairs, seed_base, workers, schedule=None):
    """批量调度种子配对，持续写入进度与结果后渲染曲线。"""
    output.mkdir(parents=True, exist_ok=True)
    results = {nodes: [] for nodes in sizes}
    started = time.monotonic()
    with (output / "pairs.jsonl").open("x", encoding="utf-8") as log, ProcessPoolExecutor(max_workers=workers) as pool:
        progress(sizes, results, pairs, started, output, "Simulating")
        for nodes in sizes:
            first_seed = seed_base + nodes * 10_000
            for pair in pool.map(simulate_pair, repeat(nodes, pairs), range(first_seed, first_seed + pairs), repeat(schedule)):
                results[nodes].append(pair)
                log.write(json.dumps(pair, separators=(",", ":")) + "\n")
                log.flush()
                progress(sizes, results, pairs, started, output, "Simulating")
    progress(sizes, results, pairs, started, output, "Drawing curves")
    bands = aggregate(results, output)
    plot_curves(bands, output)
    summary = {
        "event": FACTS, "steps": STEPS, "step_minutes": STEP_MINUTES, "seed_base": seed_base,
        "neighbors": NEIGHBORS, "rewiring_probability": REWIRING,
        "card_budget": 2, "post_window_steps": 3,
        "visit_schedule": None if schedule is None else {
            "start_hour_beijing": schedule.start_hour,
            "diurnal": schedule.diurnal,
            "staggered": schedule.staggered,
            "visit_and_announcement_probabilities": [schedule.rates(step) for step in range(1, STEPS + 1)],
        },
        "decision": "synthetic-probability-rule",
        "content": "publication records only; wording does not enter the decision rule",
        "quantiles": QUANTILES,
        "by_size": {nodes: summary for nodes, _, summary in bands},
    }
    if schedule is None or not schedule.staggered:
        summary["announcement_steps"] = [1, 2]
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    progress(sizes, results, pairs, started, output, "Complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare paired social-media simulations at fixed network sizes.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--nodes", nargs="+", type=int, default=[200, 1_000])
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--start-hour", type=float, help="Announcement start in Beijing time, as a decimal hour.")
    parser.add_argument("--diurnal", action="store_true")
    parser.add_argument("--staggered", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.pairs <= 10_000 or min(args.nodes) <= NEIGHBORS or len(set(args.nodes)) != len(args.nodes):
        parser.error("use distinct node counts above the neighborhood degree and 1–10,000 pairs")
    if args.workers < 1:
        parser.error("use at least one worker")
    schedule = None
    if args.diurnal or args.staggered:
        if args.start_hour is None or not 0 <= args.start_hour < 24:
            parser.error("set --start-hour between 0 (inclusive) and 24 (exclusive) for timed visits")
        schedule = VisitSchedule(args.start_hour, args.diurnal, args.staggered)
    run(args.output, args.nodes, args.pairs, args.seed, args.workers, schedule)
