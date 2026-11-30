"""E10–E11 Qwen3.5-0.8B 的发布决策与正文选择。

vLLM 批量返回限制在合法动作字母上的分数。以配对随机数抽样动作，原创正文可用审核过的事实选项约束。
同时输出每步决策、发帖记录、规则基线对比及模型背景和提示词说明。"""

# Support direct execution from the experiment code directory.
import sys as _experiment_sys
from pathlib import Path as _ExperimentPath
for _experiment_root in _ExperimentPath(__file__).resolve().parents:
    if (_experiment_root / "organize_experiments.py").is_file():
        _experiment_sys.path.insert(0, str(_experiment_root))
        break


import argparse
import json
import math
import random
import urllib.request
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import permutations
from pathlib import Path

import numpy as np

from exp02_small_world_paired import ARMS, VisitSchedule, plan_sessions, simulate_pair
from exp01_small_world_pilot import GPUS, SEED, fixed_graph

MODEL = "qwen35-08b"
MODEL_PATH = "/mnt/lc_share/llm/qwen/Qwen3.5-0.8B"
ACTIONS = ("silent", "repost", "original")
ORDERS = tuple(permutations(ACTIONS))
LABELS = dict(zip(ACTIONS, ("本轮不发布", "转发第一张相关卡片", "根据已知事实撰写一条原创帖"), strict=True))
LETTERS = "ABC"
ACTION_LETTERS = "ABCDEFGH"
STEPS = 12
CASE_KEYS = ("043-observed", "104-observed")
DECISION_SYSTEM = (
    "模拟账号对相关内容的一个动作。考虑它的真实发文频率和兴趣，按账号此刻的行为选择。"
    "看到卡片后可以保持沉默。只输出一个选项字母。"
)
GROUNDED_TEXTS = {
    "043": (
        "市场监管总局公布了对携程集团作出的行政处罚决定，涉及滥用市场支配地位。",
        "携程集团因滥用市场支配地位受到行政处罚，市场监管总局已公布决定。",
        "关注携程行政处罚：市场监管总局已公布针对其滥用市场支配地位行为的决定。",
    ),
    "104": (
        "国防部新闻发言人就日菲启动台湾以东海域划界谈判作出回应。",
        "日菲启动台湾以东海域划界谈判，国防部新闻发言人对此作出回应。",
        "关注日菲海域划界谈判：国防部新闻发言人已就此事作出回应。",
    ),
}


class CompletionClient:
    """封装本地 tokenizer、按 GPU 轮转的 vLLM 请求、输出索引检查和提示评分缓存。"""
    def __init__(self, pool, *, exact_scores=False, cache_size=32768, model_path=MODEL_PATH):
        from transformers import AutoTokenizer

        self.pool = pool
        self.exact_scores = exact_scores
        self.cache_size = cache_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        letters = ACTION_LETTERS
        encoded = [self.tokenizer.encode(letter, add_special_tokens=False) for letter in letters]
        if any(len(ids) != 1 for ids in encoded):
            raise ValueError("Each action label must be a single token")
        self.token_ids = dict(zip(letters, (ids[0] for ids in encoded), strict=True))
        self.batches = 0
        self.prompts_scored = 0
        self.cache = OrderedDict()

    @lru_cache(maxsize=32768)
    def prompt(self, system, user):
        return self.tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )

    @staticmethod
    def request(gpu, prompts, settings, *, model=MODEL, port_base=18300):
        payload = {"model": model, "prompt": prompts, "temperature": 0, "add_special_tokens": False, **settings}
        req = urllib.request.Request(
            f"http://127.0.0.1:{port_base + gpu}/v1/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as response:
            choices = sorted(json.load(response)["choices"], key=lambda row: row["index"])
        if [c["index"] for c in choices] != list(range(len(prompts))):
            raise ValueError("Completion response does not match request order")
        return choices

    def complete(self, prompts, *, decision, letters=LETTERS):
        labels = letters if decision else ""
        settings = (
            {"allowed_token_ids": [self.token_ids[letter] for letter in labels],
             "max_tokens": 1, "logprobs": len(labels)}
            if decision else {"max_tokens": 64}
        )
        if decision and self.exact_scores:
            settings["logprob_token_ids"] = settings["allowed_token_ids"]
        unique = list(dict.fromkeys(prompts))
        known = {}
        missing = []
        for prompt in unique:
            key = labels, prompt
            if key in self.cache:
                known[prompt] = self.cache[key]
                self.cache.move_to_end(key)
            else:
                missing.append(prompt)
        pending = []
        for index in range(0, len(missing), 24):
            gpu = GPUS[self.batches % len(GPUS)]
            self.batches += 1
            batch = missing[index:index+24]
            pending.append((batch, self.pool.submit(self.request, gpu, batch, settings)))
        self.prompts_scored += len(missing)
        for batch, job in pending:
            for prompt, choice in zip(batch, job.result(), strict=True):
                known[prompt] = choice
                self.cache[labels, prompt] = choice
                if len(self.cache) > self.cache_size:
                    self.cache.popitem(last=False)
        return [known[prompt] for prompt in prompts]


def profile_context(profile, event_id, already_published):
    return (
        f"账号角色：{profile['role']}。近90天可见发帖{profile['posts_90d']}条，"
        f"历史标题命中本话题{profile['topic_title_hits'][event_id]}次，"
        f"本事件已发过：{'是' if already_published else '否'}。"
    )


def decision_prompt(context, cards, order):
    card_text = "\n".join(f"卡片{i}：{card['text'][:240]}" for i, card in enumerate(cards, 1))
    options = "\n".join(f"{letter}：{LABELS[action]}" for letter, action in zip(LETTERS, order, strict=True))
    return DECISION_SYSTEM, f"{context}\n{card_text}\n{options}"


def grounded_candidates(case):
    """校验焦点事件的三条事实正文候选，兼容旧的内置案例。"""
    candidates = case.get("grounded_texts")
    if candidates is None:
        return GROUNDED_TEXTS[case["event_id"]]
    if (not isinstance(candidates, list) or len(candidates) != len(LETTERS) or
            any(not isinstance(text, str) or not text.strip() for text in candidates)):
        raise ValueError("A custom focal event requires three non-empty grounded text options")
    return tuple(candidates)


def grounded_prompt(case, role):
    style = "简短资讯报道口吻" if role == "资讯型" else "自然的读者分享口吻"
    candidates = grounded_candidates(case)
    options = "\n".join(f"{letter}：{sentence}" for letter, sentence in zip(LETTERS, candidates, strict=True))
    return (
        f"为一个使用{style}的账号选择最合适的社交平台正文。只输出选项字母。",
        f"事件事实：{case['text']}\n{options}",
    )


def choose_action(choice, order, draw, letters=LETTERS):
    """把合法字母的对数分数归一化，并用给定随机数抽取动作。"""
    logprobs = choice["logprobs"]["top_logprobs"][0]
    if not all(letter in logprobs for letter in letters):
        raise ValueError(f"Missing log probabilities for {letters}: {tuple(logprobs)}")
    weights = np.exp([logprobs[letter] for letter in letters])
    weights /= weights.sum()
    index = min(int(np.searchsorted(weights.cumsum(), draw, side="right")), len(order) - 1)
    return order[index], {name: round(float(p), 8) for name, p in zip(order, weights, strict=True)}


def simulate_llm(case, profiles, seed, client, action_log, grounded):
    """分开执行会话曝光、动作评分和正文选择，下一轮才让新帖参与推荐。"""
    nodes = len(profiles)
    graph, _, _ = fixed_graph(nodes, seed)
    schedule = VisitSchedule(case["hour"], True, True)
    sessions = plan_sessions(nodes, seed, schedule, STEPS, profiles)
    rng = random.Random(seed + 1)
    wording_rng = random.Random(seed + 3)
    public = {"id": "source", "step": 0, "text": case["text"]}
    history = {arm: deque(maxlen=3) for arm in ARMS}
    participated = {arm: set() for arm in ARMS}
    empty = {key: 0 for key in ("first", "repeat", "cumulative", "reached", "cards", "visitors", "background_cards",
                                 *ACTIONS, "generation_failed")}
    curves = {arm: [empty.copy()] for arm in ARMS}
    for step, (visits, public_available, visitor_count) in enumerate(sessions, 1):
        draws = [rng.random() for _ in profiles]
        jobs, prompts = [], []
        card_count = dict.fromkeys(ARMS, 0)
        for arm in ARMS:
            eligible = {node: post for batch in history[arm] for node, post in batch.items()}
            rank = {node: (-post["step"], node) for node, post in eligible.items()}
            global_sources = sorted(rank, key=rank.__getitem__)[:3] if arm != "network" else []
            for node in np.flatnonzero(visits).tolist():
                if arm == "network":
                    picked = sorted(graph[node] & eligible.keys(), key=rank.__getitem__)[:2]
                else:
                    picked = [other for other in global_sources if other != node][:2]
                cards = [eligible[other] for other in picked]
                if public_available[node] and len(cards) < 2:
                    cards.insert(0, public)
                if not cards:
                    continue
                card_count[arm] += len(cards)
                order = ORDERS[(node + step + seed) % len(ORDERS)]
                context = profile_context(profiles[node], case["event_id"], node in participated[arm])
                prompts.append(client.prompt(*decision_prompt(context, cards, order)))
                jobs.append((arm, node, cards, order))
        choices = client.complete(prompts, decision=True)
        records, to_write, write_prompts = [], [], []
        for (arm, node, cards, order), choice in zip(jobs, choices, strict=True):
            action, probabilities = choose_action(choice, order, draws[node])
            record = {
                "event": case["event_id"], "seed": seed, "arm": arm, "step": step, "node": node,
                "action": action, "p": probabilities, "cards": [card["id"] for card in cards],
            }
            records.append(record)
            if action == "repost":
                record.update(text=cards[0]["text"], repost_of=cards[0]["id"])
            elif action == "original":
                if grounded:
                    write_prompts.append(client.prompt(*grounded_prompt(case, profiles[node]["role"])))
                else:
                    style = "简短资讯报道口吻" if profiles[node]["role"] == "资讯型" else "自然的读者分享口吻"
                    write_prompts.append(client.prompt(
                        f"用{style}写一条约40字的社交平台帖。只写给定事实，禁止添加未经证实的细节。"
                        "正文直接面向平台读者，禁止提及账号设定、发帖历史或写作任务。",
                        f"事件事实：{case['text']}",
                    ))
                to_write.append(record)
        for record, result in zip(to_write, client.complete(write_prompts, decision=grounded), strict=True):
            if grounded:
                record["text"], _ = choose_action(result, GROUNDED_TEXTS[case["event_id"]], wording_rng.random())
            else:
                record["text"] = " ".join(result["text"].split())
        for record in records:
            if record.get("text"):
                record["post_id"] = f"{record['arm']}:{step}:{record['node']}"
            action_log.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        action_log.flush()
        for arm in ARMS:
            own = [record for record in records if record["arm"] == arm]
            published = {
                row["node"]: {"id": row["post_id"], "step": step, "text": row["text"]}
                for row in own if "post_id" in row
            }
            first = len(published.keys() - participated[arm])
            participated[arm].update(published)
            history[arm].append(published)
            curves[arm].append({
                "first": first, "repeat": len(published) - first, "cumulative": len(participated[arm]),
                "reached": len(own), "cards": card_count[arm], "visitors": visitor_count,
                "background_cards": 2 * visitor_count - card_count[arm],
                **{action: sum(r["action"] == action for r in own) for action in ACTIONS},
                "generation_failed": sum(r["action"] == "original" and not r["text"] for r in own),
            })
        print(f"{case['event_id']} seed={seed} step={step:02d}/{STEPS} decisions={len(records)} new_texts={len(to_write)}", flush=True)
    return curves


def run(inputs, output, nodes, repeats, grounded):
    output.mkdir(parents=True, exist_ok=True)
    all_profiles = json.loads((inputs / "profiles.json").read_text(encoding="utf-8"))
    profiles = all_profiles[:nodes]
    if len(profiles) != nodes or nodes < 7 or repeats < 1:
        raise ValueError("Invalid cohort or replicate count")
    cases = [case for case in json.loads((inputs / "cases.json").read_text(encoding="utf-8")) if case["key"] in CASE_KEYS]
    runtime = [{"role": p["role"], "interest": p["activity_factor"], "visit_factors": p["visit_factors"]} for p in profiles]
    with ThreadPoolExecutor(max_workers=8) as pool, (output / "actions.jsonl").open("x", encoding="utf-8") as actions, (
        output / "runs.jsonl"
    ).open("x", encoding="utf-8") as runs:
        client = CompletionClient(pool)
        for case in cases:
            factors = json.loads((inputs / f"affinity-{case['event_id']}.json").read_text(encoding="utf-8"))["factors"][:nodes]
            for offset in range(repeats):
                seed = SEED + nodes * 10_000 + offset
                baseline = simulate_pair(nodes, seed, VisitSchedule(case["hour"], True, True), steps=STEPS,
                                         interest_factors=factors, user_profiles=runtime)["arms"]
                llm = simulate_llm(case, profiles, seed, client, actions, grounded)
                for arm in ARMS:
                    if [f["visitors"] for f in baseline[arm]] != [f["visitors"] for f in llm[arm]]:
                        raise ValueError("Paired visit draws differ")
                runs.write(json.dumps({"case": case, "nodes": nodes, "seed": seed, "grounded": grounded, "baseline": baseline, "llm": llm},
                                      ensure_ascii=False, separators=(",", ":")) + "\n")
                runs.flush()
        print(f"Complete | {len(cases)*repeats} paired replay seeds | {client.batches} vLLM batch requests | "
              f"{client.prompts_scored} prompt evaluations", flush=True)


def describe(inputs, output, nodes):
    """导出每个节点的可读背景与平台、决策和生成提示词。"""
    profiles = json.loads((inputs / "profiles.json").read_text(encoding="utf-8"))[:nodes]
    cases = [case for case in json.loads((inputs / "cases.json").read_text(encoding="utf-8")) if case["key"] in CASE_KEYS]
    if len(profiles) != nodes or len(cases) != len(CASE_KEYS):
        raise ValueError("Incomplete profile or event snapshot")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "agent-backgrounds.jsonl").open("w", encoding="utf-8") as stream:
        for node, profile in enumerate(profiles):
            context = {case["event_id"]: profile_context(profile, case["event_id"], False) for case in cases}
            stream.write(json.dumps({"node": node, "initial_context": context}, ensure_ascii=False) + "\n")
    sections = [
        "# 1 万账号实验的实际提示词",
        "模型为 Qwen3.5-0.8B 基座，采用其聊天模板，关闭思考输出。",
        "每个节点的初始背景见 agent-backgrounds.jsonl。是否已发布在每轮按实际行为更新。",
        "决策选项的 A/B/C 顺序按节点、轮次和随机种子轮换。下面用 A=不发布、B=转发、C=原创展示实际文本。",
    ]
    for case in cases:
        event_id = case["event_id"]
        profile = next(p for p in profiles if p["topic_title_hits"][event_id] > 0)
        system, user = decision_prompt(profile_context(profile, event_id, False), [{"text": case["text"]}], ACTIONS)
        sections.extend([f"## 案例 {event_id} 的决策", "### System", f"```text\n{system}\n```",
                         "### User", f"```text\n{user}\n```"])
        for role in ("资讯型", "读者型"):
            system, user = grounded_prompt(case, role)
            sections.extend([f"## 案例 {event_id} 的{role}发帖", "### System", f"```text\n{system}\n```",
                             "### User", f"```text\n{user}\n```"])
    (output / "prompts.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def report(output):
    """汇总对照两组的首次发帖形状、发布规模和动作分布。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False})
    runs = [json.loads(line) for line in (output / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = {"model": MODEL_PATH, "nodes": runs[0]["nodes"], "grounded": runs[0].get("grounded", False), "events": {}}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.1))
    fig.patch.set_facecolor("#f8fafc")
    x = np.arange(STEPS)/2 + .25
    for row, key in enumerate(CASE_KEYS):
        selected = [r for r in runs if r["case"]["key"] == key]
        case = selected[0]["case"]
        observed = np.array(case["observed"]["first"])
        item = {"observed_6h": int(observed.sum()), "observed_peak_bin": int(observed.argmax())+1,
                "paired_seeds": len(selected), "arms": {}}
        for column, arm in enumerate(ARMS):
            ax = axes[row, column]
            ax.bar(x, observed * 100 / observed.sum(), width=.41, color="#34495e", alpha=.24, label="采集观测")
            metrics = {}
            for name, color, line, label in (("baseline","#bc581e","--","实验 0"),("llm","#225b9e","-","Qwen3.5-0.8B")):
                frames = [r[name][arm][1:] for r in selected]
                counts = np.array([[f["first"] for f in steps] for steps in frames])
                total = counts.sum(axis=1)
                percentages = np.divide(counts * 100, total[:,None], out=np.zeros_like(counts,dtype=float), where=total[:,None]>0)
                curve = np.median(percentages,axis=0)
                ax.plot(x,curve,color=color,ls=line,lw=2,label=label)
                metrics[name] = {
                    "median_unique_6h": float(np.median(total)),
                    "median_curve_peak_bin": int(curve.argmax())+1 if np.any(curve) else None,
                    "shape_mae_pp": float(np.mean(np.abs(curve - observed*100/observed.sum()))),
                    "total_exposed_account_steps": sum(f["reached"] for steps in frames for f in steps),
                    "total_post_steps": sum(f["first"]+f["repeat"] for steps in frames for f in steps),
                }
                if name == "llm":
                    metrics[name]["actions"] = {k: sum(f[k] for steps in frames for f in steps) for k in (*ACTIONS,"generation_failed")}
            item["arms"][arm] = metrics
            ax.set_title(f"{case['event_id']} · {'固定邻居' if arm == 'network' else '全局候选'}",loc="left",fontweight="bold")
            ax.set(xlim=(0,6),ylim=(0,None),xlabel="事件触发后（小时）",ylabel="占各自 6 小时首次参与账号（%）")
            ax.grid(axis="y",color="#dbe4ed",linewidth=.8)
            ax.set_axisbelow(True)
            ax.set_facecolor(fig.get_facecolor())
            ax.legend(frameon=False, fontsize=9)
        summary["events"][case["event_id"]] = item
    fig.suptitle("发帖决策对照 · 规则概率与 Qwen3.5-0.8B",x=.083,y=.98,ha="left",fontsize=21,fontweight="bold",color="#16324d")
    wording = "事实约束选句" if summary["grounded"] else "自由生成正文"
    fig.text(.083,.927,f"{summary['nodes']} 个账号 · 每案 {len(selected)} 个配对种子 · {wording} · 曲线按各自 6 小时首次参与总量归一化",
             color="#43566c")
    fig.subplots_adjust(left=.083,right=.973,bottom=.09,top=.845,hspace=.50,wspace=.30)
    fig.savefig(output / "decision-comparison.png",dpi=165)
    plt.close(fig)
    (output/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "report", "describe"):
        sub = commands.add_parser(name)
        sub.add_argument("output", type=Path)
        if name in ("run", "describe"):
            sub.add_argument("inputs", type=Path)
            sub.add_argument("--nodes", type=int, default=200 if name == "run" else 10_000)
        if name == "run":
            sub.add_argument("--repeats", type=int, default=3)
            sub.add_argument("--grounded", action="store_true", help="Use the model to select from fact-checked post wording.")
    args = parser.parse_args()
    if args.command == "run":
        run(args.inputs,args.output,args.nodes,args.repeats,args.grounded)
    elif args.command == "describe":
        describe(args.inputs,args.output,args.nodes)
    else:
        report(args.output)
