"""E07 真实事件规则回放，E09 加入历史画像。

定义 043 和 104 的事件资料和不同回放起点。prepare 生成场景、画像、历史标题相关性和真实首次发布曲线。
run 执行规则配对，report 汇总保存的试验。封存的 baseline-0 有独立源码副本。"""

# Support direct execution from the experiment code directory.
import sys as _experiment_sys
from pathlib import Path as _ExperimentPath
for _experiment_root in _ExperimentPath(__file__).resolve().parents:
    if (_experiment_root / "organize_experiments.py").is_file():
        _experiment_sys.path.insert(0, str(_experiment_root))
        break


import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from math import isfinite
from pathlib import Path

import numpy as np

from exp05_evaluate_push_schedule import NODES, PAIRS, write_json
from exp02_small_world_paired import ARMS, VisitSchedule, simulate_pair
from exp01_small_world_pilot import SEED

BEIJING = timezone(timedelta(hours=8))
EVENTS = {
    "043": {
        "title": "市场监管总局发布携程行政处罚决定",
        "text": "市场监管总局公布对携程集团滥用市场支配地位行为作出的行政处罚决定。",
        "source": "https://www.samr.gov.cn/zw/xzcfjd/art/2026/art_b1d5546730274f488a23aa524ccf6c67.html",
        "start": "2026-07-25T10:00:00+08:00",
        "history_pattern": "携程|在线旅游|酒店预订|订酒店|民宿|旅游平台|反垄断|市场监管",
    },
    "104": {
        "title": "国防部回应日菲海域划界谈判",
        "text": "国防部新闻发言人就日菲启动台湾以东海域划界谈判作出回应。",
        "source": "https://www.mod.gov.cn/gfbw/xwfyr/yzxwfb/16466312.html",
        "start": "2026-06-09T15:14:00+08:00",
        "source_web_start": "2026-06-09T15:30:55+08:00",
        "history_pattern": "国防|军事|海警|南海|台海|台湾|外交|菲律宾|日本",
    },
}


def parse_time(value):
    """兼容 ISO 时间及不同精度的 Unix 时间戳，统一成可比较的时间。"""
    try:
        seconds = float(value)
        if not isfinite(seconds) or seconds <= 0:
            return None
        while seconds >= 100_000_000_000:
            seconds /= 1000
        return datetime.fromtimestamp(seconds, timezone.utc)
    except (ValueError, TypeError, OSError, OverflowError):
        try:
            result = datetime.fromisoformat(value)
            return result if result.tzinfo else result.replace(tzinfo=BEIJING)
        except (TypeError, ValueError):
            return None


def observed_first_times(folder):
    """从采集分片提取每个作者第一次发布该事件的时间。"""
    first = {}
    for file in sorted(folder.glob("videos_part_*.json")):
        for row in json.loads(file.read_text(encoding="utf-8-sig")):
            info = row.get("video_info") or {}
            authors = row.get("dc_author_ids") or []
            author = (authors[0] if authors else None) or row.get("dc_author_id") or info.get("dc_author_id")
            when = parse_time(info.get("publish_time"))
            if author and when and (author not in first or when < first[author]):
                first[author] = when
    return first


def observed_curve(folder, start):
    """按起点后的半小时分桶，并另外统计起点前已有作者。"""
    begin = datetime.fromisoformat(start)
    meta = json.loads((folder / "summary.json").read_text(encoding="utf-8-sig"))
    assert parse_time(meta["query_start"]) <= begin
    assert parse_time(meta["query_end"]) >= begin + timedelta(hours=6)
    counts = [0] * 12
    prefix = 0
    for when in observed_first_times(folder).values():
        bin_index = int((when - begin).total_seconds() // 1800)
        if bin_index < 0:
            prefix += 1
        elif bin_index < 12:
            counts[bin_index] += 1
    return {"first": counts, "prior_authors": prefix, "total": sum(counts)}


def prepare(raw_root, historical_posts, output):
    """利用起点前资料初始化同一批账号并导出回放场景与审计信息。"""
    from exp09_account_profiles import build_profiles

    cutoff = min(datetime.fromisoformat(event["start"]) for event in EVENTS.values())
    if raw_root.name.endswith("_清洗"):
        account_root, event_root = raw_root.parent, raw_root
    else:
        account_root = raw_root
        event_root, = raw_root.glob("*_清洗")
    patterns = [event["history_pattern"] for event in EVENTS.values()]
    profiles, audit = build_profiles(historical_posts, account_root, cutoff, patterns, NODES, parse_time)
    output.mkdir(parents=True, exist_ok=True)
    (output / "profiles.json").write_text(json.dumps(profiles, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    write_json(output / "profile-audit.json", audit)
    scenarios = []
    for event_id, event in EVENTS.items():
        folder, = event_root.glob(f"{event_id}_*")
        factors = [
            round(.75 + .60 * min(1, p["topic_title_hits"][event_id] / (p["published_with_title"] + 6) / .20), 5)
            for p in profiles
        ]
        anchors = [("observed", event["start"])]
        if event_id == "043":
            anchors.extend((f"clock-{hour:02}", f"2026-07-25T{hour:02}:00:00+08:00") for hour in (5, 15, 20))
        else:
            anchors.append(("official-web", event["source_web_start"]))
        for kind, start in anchors:
            local = datetime.fromisoformat(start)
            case = {"key": f"{event_id}-{kind}", "event_id": event_id, "hour": local.hour + local.minute / 60 + local.second / 3600,
                    "start": start, "title": event["title"], "source": event["source"], "text": event["text"]}
            if kind in ("observed", "official-web"):
                case["observed"] = observed_curve(folder, start)
            scenarios.append(case)
        write_json(output / f"affinity-{event_id}.json", {
            "history_cutoff": cutoff.isoformat(), "matching_accounts": audit["event_topic_matches"][event_id],
            "population": len(profiles), "factors": factors,
        })
    write_json(output / "cases.json", scenarios)


def initialize_worker(profiles, factors):
    global worker_profiles, worker_factors
    worker_profiles, worker_factors = profiles, factors


def trial(job):
    case, seed = job
    result = simulate_pair(
        NODES, seed, VisitSchedule(case["hour"], True, True), steps=12,
        interest_factors=worker_factors[case["event_id"]], user_profiles=worker_profiles,
    )
    return {"key": case["key"], "seed": seed, "arms": result["arms"]}


def run(folder, workers):
    """按场景批量运行 30 个配对种子并保存原始曲线。"""
    cases = json.loads((folder / "cases.json").read_text(encoding="utf-8"))
    factors = {event: json.loads((folder / f"affinity-{event}.json").read_text(encoding="utf-8"))["factors"] for event in EVENTS}
    profiles = None
    profile_file = folder / "profiles.json"
    if profile_file.is_file():
        profiles = [
            {"role": profile["role"], "interest": profile["activity_factor"], "visit_factors": profile["visit_factors"]}
            for profile in json.loads(profile_file.read_text(encoding="utf-8"))
        ]
    with (folder / "trials.jsonl").open("x", encoding="utf-8") as stream, ProcessPoolExecutor(
        max_workers=workers, initializer=initialize_worker, initargs=(profiles, factors)
    ) as pool:
        for case in cases:
            jobs = [(case, SEED + NODES * 10_000 + j) for j in range(PAIRS)]
            for j, result in enumerate(pool.map(trial, jobs), 1):
                stream.write(json.dumps(result, separators=(",", ":")) + "\n")
                stream.flush()
                print(f"{case['key']} | {j}/{PAIRS} paired runs", flush=True)
    print(f"Complete | {len(cases) * PAIRS} paired runs | {folder.resolve()}", flush=True)


def report(folder):
    """把规则回放和采集曲线分别汇总为形状与发帖规模指标。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False})
    cases = json.loads((folder / "cases.json").read_text(encoding="utf-8"))
    trials = [json.loads(line) for line in (folder / "trials.jsonl").read_text(encoding="utf-8").splitlines()]
    stats = {}
    for case in cases:
        samples = [row for row in trials if row["key"] == case["key"]]
        assert len(samples) == len({sample["seed"] for sample in samples}) == PAIRS
        item = {"case": case, "arms": {}}
        for arm in ARMS:
            arrays = [sample["arms"][arm][1:] for sample in samples]
            first = np.array([[step["first"] for step in curve] for curve in arrays])
            assert np.all(first.sum(axis=1) > 0)
            percentages = 100 * first / first.sum(axis=1, keepdims=True)
            item["arms"][arm] = {
                "first": np.quantile(percentages, [.1, .5, .9], axis=0).tolist(),
                "cumulative": np.quantile(percentages.cumsum(axis=1), [.1, .5, .9], axis=0).tolist(),
                "final_pct": np.quantile(100 * first.sum(axis=1) / NODES, [.1, .5, .9]).tolist(),
                "first_hour_visitors_pct": float(np.median([50 * sum(row["visitors"] for row in steps[:2]) / NODES for steps in arrays])),
                "first_hour_participants_pct": float(np.median(first[:, :2].sum(axis=1) * 100 / NODES)),
            }
        stats[case["key"]] = item
    write_json(folder / "summary.json", stats)
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.5))
    fig.patch.set_facecolor("#f8fafc")
    x = np.arange(12)/2 + .25
    for ax, key in zip(axes[:2], ("043-observed", "104-observed")):
        item = stats[key]
        counts = np.array(item["case"]["observed"]["first"])
        ax.bar(x, counts * 100 / counts.sum(), width=.40, color="#2c3e50", alpha=.24, label=f"采集观测（{counts.sum():,} 个账号）")
        for arm, color, line, label in (("network","#205ba5","-","固定邻居"),("random","#af4d23","--","全局随机")):
            low, median, high = item["arms"][arm]["first"]
            ax.fill_between(x,low,high,color=color,alpha=.15,linewidth=0)
            ax.plot(x,median,color=color,ls=line,lw=2,label=label)
        ax.set_title(f"{item['case']['event_id']} · 每半小时首次参与",loc="left",fontweight="bold")
        ax.set_ylabel("占各自 6 小时参与者的比例（%）")
        ax.legend(frameon=False,fontsize=8)
    palette = ("#78519a", "#157a70", "#205ba5", "#af4d23")
    for key, color in zip(("043-clock-05","043-observed","043-clock-15","043-clock-20"),palette):
        item = stats[key]
        label = item["case"]["start"][11:16]
        curve = np.median([[step["cumulative"] for step in row["arms"]["network"]] for row in trials if row["key"] == key], axis=0)
        axes[2].plot(np.arange(13)/2,100*curve/NODES,color=color,lw=2,label=label)
    axes[2].set_title("043 · 同一消息改变发布时间",loc="left",fontweight="bold")
    axes[2].set_ylabel("累计参与占候选账号（%）")
    axes[2].legend(frameon=False,title="北京时间",ncol=2)
    for ax in axes:
        ax.set_facecolor(fig.get_facecolor())
        ax.set(xlim=(0,6),xlabel="触发后（小时）",ylim=(0,None))
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dbe4ed",linewidth=.8)
    fig.suptitle("单波次事件回放与发布时段对照", x=.07,y=.98,ha="left",fontsize=21,fontweight="bold",color="#16324d")
    fig.text(.07,.87,"1 万账号 · 每组 30 次配对 · 左两图阴影为 P10–P90 · 右图采用固定邻居分发",color="#43566c")
    fig.subplots_adjust(left=.07,right=.975,bottom=.15,top=.76,wspace=.34)
    fig.savefig(folder/"event-replay.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run", "report"):
        command = commands.add_parser(name)
        command.add_argument("folder", type=Path)
        if name == "prepare":
            command.add_argument("raw_root", type=Path)
            command.add_argument("historical_posts", type=Path)
        elif name == "run":
            command.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.raw_root, args.historical_posts, args.folder)
    elif args.command == "run":
        run(args.folder, args.workers)
    else:
        report(args.folder)
