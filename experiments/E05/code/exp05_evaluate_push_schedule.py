"""E05–E06 时间机制的历史对照与绘图。

从事件参考包提取真实首次发布序列，构造 baseline、clock、rollout、combined 和钟点实验。
当前入口调用用户侧日内节律版本。E05 的历史输出保存在 push-timing 目录。"""

# Support direct execution from the experiment code directory.
import sys as _experiment_sys
from pathlib import Path as _ExperimentPath
for _experiment_root in _ExperimentPath(__file__).resolve().parents:
    if (_experiment_root / "organize_experiments.py").is_file():
        _experiment_sys.path.insert(0, str(_experiment_root))
        break


import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from exp02_small_world_paired import ARMS, VisitSchedule, daily_visit_weight, simulate_pair
from exp01_small_world_pilot import SEED

NODES = 10_000
PAIRS = 30
VARIANTS = {
    "baseline": (False, False),
    "clock": (True, False),
    "rollout": (False, True),
    "combined": (True, True),
}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare(reference, archive, output):
    """读取参考包、确定对齐时间并写入真实事件与合成钟点的场景文件。"""
    import pandas as pd
    from docx import Document

    facts = reference / "data" / "fact_layer" / "v0.1"
    curves = pd.read_parquet(facts / "event_truth_curve.parquet", filters=[("platform", "==", "ALL")])
    catalog = pd.read_parquet(facts / "event_catalog.parquet").set_index("event_id")
    with ZipFile(archive) as bundle:
        manifest = json.loads(bundle.read("core/outputs/media-eikos-30m-pilot-v0.1/dataset_manifest.json"))
    splits = {row["event"]: row["split"] for row in manifest["event_split"]}
    report, = (reference / "outputs").glob("*106x5.docx")
    cases = []
    for table in Document(report).tables:
        for row in table.rows[1:]:
            cells = [cell.text for cell in row.cells]
            if "机构正式发布" not in cells[2]:
                continue
            match = re.search(r"\[(\d+)\]", cells[0])
            post_count = re.search(r"原始帖子：([\d,]+)", cells[0])
            if not match or not post_count:
                continue
            number = int(match[1])
            event_id = f"event_{number:03d}"
            event = catalog.loc[event_id]
            if event.reported_videos != int(post_count[1].replace(",", "")):
                continue
            observed = curves[curves.event_id == event_id].set_index("bucket_start").sort_index()
            start = observed[observed.new_accounts > 0].index.min()
            if not event.query_start <= start or start + pd.Timedelta(hours=6) > event.query_end:
                continue
            buckets = pd.date_range(start, periods=12, freq="30min")
            first = observed.new_accounts.reindex(buckets, fill_value=0).to_numpy(int)
            if first.sum() < 15:
                continue
            local = start.tz_convert("Asia/Shanghai")
            cases.append({
                "key": f"{number:03d}", "name": event.event_name, "original_split": splits.get(number),
                "start": local.isoformat(), "hour": local.hour + local.minute / 60,
                "steps": 12, "first": first.tolist(), "variants": list(VARIANTS),
            })
    for hour in (0, 10):
        cases.append({"key": f"clock-{hour:02d}", "hour": hour, "steps": 48, "variants": ["combined"]})
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, cases)


def trial(job):
    """将场景与种子映射成一次规则模型配对。"""
    case, seed = job
    result = {}
    for variant in case["variants"]:
        diurnal, staggered = VARIANTS[variant]
        schedule = VisitSchedule(case["hour"], diurnal, staggered)
        result[variant] = simulate_pair(NODES, seed, schedule, case["steps"])["arms"]
    return {"key": case["key"], "seed": seed, "variants": result}


def run(case_file, output, workers):
    cases = json.loads(case_file.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    total = len(cases) * PAIRS
    completed = 0
    with (output / "trials.jsonl").open("x", encoding="utf-8") as log, ProcessPoolExecutor(max_workers=workers) as pool:
        for case in cases:
            jobs = [(case, SEED + NODES * 10_000 + index) for index in range(PAIRS)]
            for index, result in enumerate(pool.map(trial, jobs), start=1):
                log.write(json.dumps(result, separators=(",", ":")) + "\n")
                log.flush()
                completed += 1
                print(f"{completed}/{total} | {case['key']} | {index}/{PAIRS} matched seeds", flush=True)
    print(f"Complete | {completed}/{total} | {output}", flush=True)


def summarize(cases, trials):
    """汇总归一化累计曲线、峰值桶、最终人数与真实形状误差。"""
    summary = {}
    for case in cases:
        key = case["key"]
        samples = [row for row in trials if row["key"] == key]
        if len(samples) != PAIRS or len({row["seed"] for row in samples}) != PAIRS:
            raise ValueError(f"Missing or duplicate trials for {key}")
        observed = np.array(case["first"], dtype=float) if "first" in case else None
        if observed is not None:
            observed /= observed.sum() / 100
        results = {}
        for variant in case["variants"]:
            results[variant] = {}
            for arm in ARMS:
                curves = [sample["variants"][variant][arm][1:] for sample in samples]
                count = np.array([[step["first"] for step in curve] for curve in curves])
                reach = np.array([[step["reached"] for step in curve] for curve in curves])
                visits = np.array([[step["visitors"] for step in curve] for curve in curves])
                result = {
                    "median_visitors_pct": np.median(visits * (100 / NODES), axis=0).tolist(),
                    "median_reached_pct": np.median(reach * (100 / NODES), axis=0).tolist(),
                }
                if observed is not None:
                    if np.any(count.sum(axis=1) == 0):
                        raise ValueError(f"Zero-publication trial for {key}/{variant}/{arm}")
                    first = 100 * count / count.sum(axis=1, keepdims=True)
                    cumulative = first.cumsum(axis=1)
                    first_band = np.quantile(first, [.1, .5, .9], axis=0)
                    cumulative_band = np.quantile(cumulative, [.1, .5, .9], axis=0)
                    result.update({
                        "first": first_band.tolist(), "cumulative": cumulative_band.tolist(),
                        "peak_bucket": int(np.argmax(first_band[1]) + 1),
                        "cumulative_mae_pp": float(np.mean(np.abs(cumulative_band[1] - observed.cumsum()))),
                        "final_count_median": float(np.median(count.sum(axis=1))),
                    })
                results[variant][arm] = result
        summary[key] = {
            "case": case, "observed_peak_bucket": None if observed is None else int(observed.argmax() + 1),
            "observed_first_pct": None if observed is None else observed.tolist(), "variants": results,
        }
    return summary


def plot(summary, output):
    """绘制真实事件形状和不同时间处理的曲线。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D

    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False})
    fig, axes = plt.subplots(2, 2, figsize=(12.3, 8.0))
    fig.patch.set_facecolor("#f8fafc")
    clock, reach, cumulative, first = axes.flat
    for ax in axes.flat:
        ax.set_facecolor(fig.get_facecolor())
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce4ee", linewidth=.8)
    time = np.linspace(0, 24, 481)
    navy, teal, purple, ink = "#2b579b", "#008172", "#8052a3", "#273746"
    clock.plot(time, [100 * daily_visit_weight(hour) for hour in time], color=navy, lw=2.4)
    clock.set(xlim=(0,24),ylim=(0,100),xticks=range(0,25,4),xlabel="北京时间（小时）",ylabel="账号访问概率（% / 半小时）")
    clock.set_title("用户访问节律",loc="left",pad=12,fontweight="bold")
    for key, color, label in (("clock-00",purple,"00:00 发布"),("clock-10",teal,"10:00 发布")):
        values = summary[key]["variants"]["combined"]["network"]
        hours = np.arange(1,len(values["median_reached_pct"])+1)/2
        reach.plot(hours, values["median_visitors_pct"], color=color, linestyle="--", label=label+" · 到访", lw=1.7)
        reach.plot(hours, values["median_reached_pct"], color=color, label=label+" · 收到事件内容", lw=2.2)
    reach.set(xlim=(0,24),ylim=(0,126),xticks=range(0,25,4),yticks=range(0,101,20),
              xlabel="公告发布后（小时）",ylabel="本轮账号占比（%）")
    reach.legend(frameon=False, ncol=2, fontsize=8, loc="upper right")
    reach.set_title("访问平台与收到事件内容",loc="left",pad=12,fontweight="bold")
    event = summary["159"]
    observed = np.array(event["observed_first_pct"])
    midpoints = np.arange(12)/2 + .25
    end = np.arange(13)/2
    cumulative.step(end,np.r_[0,observed.cumsum()],where="post",color=ink,lw=2.1,zorder=4)
    first.bar(midpoints,observed,width=.40,color=ink,alpha=.22,zorder=2)
    styles = {"baseline":("#a84927","--","原规则"),"clock":(navy,":","只加访问节律"),
              "rollout":(purple,"-.","只逐步推送"),"combined":(teal,"-","两项都加")}
    for variant,(color,style,label) in styles.items():
        values = event["variants"][variant]["network"]
        cumulative.plot(end,np.r_[0,values["cumulative"][1]],color=color,ls=style,lw=2)
        first.plot(midpoints,values["first"][1],color=color,ls=style,lw=2)
        if variant == "combined":
            low,_,high = values["first"]
            first.fill_between(midpoints,low,high,color=color,alpha=.15,linewidth=0)
    for ax,title in ((cumulative,"真实案例 159 · 累计首次参与"),(first,"真实案例 159 · 每半小时首次参与")):
        ax.set(xlim=(0,6),ylim=(0,None),xlabel="首个采集时间桶后（小时）",ylabel="占各自前 6 小时参与者的比例（%）")
        ax.set_title(title,loc="left",pad=12,fontweight="bold")
    handles = [Line2D([0],[0],color=ink,lw=2.1,label="真实观测（18 个账号）")]
    handles.extend(Line2D([0],[0],color=c,ls=s,lw=2,label=l) for c,s,l in styles.values())
    fig.suptitle("用户访问节律与群体传播时机",x=.075,y=.975,ha="left",fontweight="bold",fontsize=21,color="#172f48")
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.069,.927),ncol=5,frameon=False)
    fig.subplots_adjust(left=.079,right=.968,top=.835,bottom=.087,hspace=.56,wspace=.30)
    fig.savefig(output / "visit-timing.png",dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    for name in ("reference", "archive", "cases"):
        prepare_parser.add_argument(name, type=Path)
    run_parser = commands.add_parser("run")
    report_parser = commands.add_parser("report")
    for command in (run_parser, report_parser):
        command.add_argument("cases", type=Path)
        command.add_argument("output", type=Path)
    run_parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.reference, args.archive, args.cases)
    elif args.command == "run":
        run(args.cases, args.output, args.workers)
    else:
        cases = json.loads(args.cases.read_text(encoding="utf-8"))
        trials = list(map(json.loads,(args.output/"trials.jsonl").read_text(encoding="utf-8").splitlines()))
        summary = summarize(cases,trials)
        write_json(args.output/"summary.json",summary)
        plot(summary,args.output)
