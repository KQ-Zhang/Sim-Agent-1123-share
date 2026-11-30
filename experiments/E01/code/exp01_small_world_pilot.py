"""E01 固定小世界试跑与公共图结构。

先在 48 节点上比较固定邻居与全局候选。概率规则产生发布动作，vLLM 为选中的动作生成样例文本。
图生成和发布概率也供后续实验调用。试跑输出 trace.json，包含连边、画像、逐步结果和模型请求分布。"""

# Support direct execution from the experiment code directory.
import sys as _experiment_sys
from pathlib import Path as _ExperimentPath
for _experiment_root in _ExperimentPath(__file__).resolve().parents:
    if (_experiment_root / "organize_experiments.py").is_file():
        _experiment_sys.path.insert(0, str(_experiment_root))
        break


import argparse
import concurrent.futures
import json
import math
import random
import urllib.request
from collections import Counter
from pathlib import Path

SEED = 20261111
NODES = 48
NEIGHBORS = 6
REWIRING = 0.12
STEPS = 12
GPUS = (0, 3, 4, 5)
FACTS = "【虚构演练】市图书馆公告：周六 09:00 至 12:00 开放新馆试运行预约。预约通过图书馆小程序办理。"
PUBLIC = {"author": -1, "step": 0, "text": FACTS}


def fixed_graph(nodes=NODES, seed=SEED):
    """以指定种子构建无向小世界图，返回邻接集合、去重边和重连边。"""
    rng = random.Random(seed)
    graph = [set() for _ in range(nodes)]
    for offset in range(1, NEIGHBORS // 2 + 1):
        for source in range(nodes):
            target = (source + offset) % nodes
            graph[source].add(target)
            graph[target].add(source)
    shortcuts = set()
    for offset in range(1, NEIGHBORS // 2 + 1):
        for source in range(nodes):
            target = (source + offset) % nodes
            if rng.random() >= REWIRING:
                continue
            blocked = sorted(graph[source] | {source})
            if len(blocked) == nodes:
                continue
            # Draw the same rank as choice over the allowed nodes without scanning the population.
            replacement = rng.randrange(nodes - len(blocked))
            for node in blocked:
                if node > replacement:
                    break
                replacement += 1
            graph[source].remove(target)
            graph[target].remove(source)
            shortcuts.discard(tuple(sorted((source, target))))
            graph[source].add(replacement)
            graph[replacement].add(source)
            shortcuts.add(tuple(sorted((source, replacement))))
    edges = [(source, target) for source in range(nodes) for target in sorted(graph[source]) if source < target]
    return graph, edges, shortcuts


def add_small_world_links(base, degree, seed):
    """Add mostly local links while retaining every edge of the base network."""
    nodes = len(base)
    previous_degree = sum(map(len, base)) // nodes
    if degree % 2 or not previous_degree <= degree < nodes:
        raise ValueError("Target degree must be even and within the available neighbor count")
    rng = random.Random(seed)
    graph = [neighbors.copy() for neighbors in base]
    edge_target = nodes * degree // 2
    edge_count = sum(map(len, graph)) // 2
    for offset in range(previous_degree // 2 + 1, degree // 2 + 1):
        for source, adjacent in enumerate(graph):
            target = (source + offset) % nodes
            if rng.random() < REWIRING or target in adjacent:
                blocked = sorted(adjacent | {source})
                if len(blocked) == nodes:
                    continue
                target = rng.randrange(nodes - len(blocked))
                for node in blocked:
                    if node > target:
                        break
                    target += 1
            adjacent.add(target)
            graph[target].add(source)
            edge_count += 1
    if edge_count < edge_target:
        # A nearly complete source can exhaust its own links before all offsets.
        for source, adjacent in enumerate(graph):
            for target in range(source + 1, nodes):
                if target not in adjacent:
                    adjacent.add(target)
                    graph[target].add(source)
                    edge_count += 1
                    if edge_count == edge_target:
                        return graph
    return graph


def synthetic_profiles(nodes, rng):
    """为虚构公告试跑生成合成角色和兴趣系数。"""
    return [
        {"role": "资讯型" if node % 6 == 0 else "读者型", "interest": rng.uniform(0.6, 1.45)}
        for node in range(nodes)
    ]


def publication_probability(profile, already_published, decay, card_count):
    """按兴趣、重复发布状态、时间衰减及卡片数计算规则发布概率。"""
    baseline = 0.25 if profile["role"] == "资讯型" else 0.11
    novelty = 0.38 if already_published else 1
    return 1 - (1 - baseline * profile["interest"] * novelty * decay) ** card_count


def model_post(gpu, style, cards):
    """通过对应 GPU 的 vLLM 端点生成固定事实下的样例正文。"""
    style_note = ("用简洁的本地资讯口吻" if style == "资讯型" else "用普通读者分享消息的口吻")
    recent = "\n".join(card["text"] for card in cards)
    payload = {
        "model": "qwen35-08b",
        "messages": [
            {"role": "system", "content": "你在虚构社交平台演练中。仅输出一条不超过55个汉字的中文帖子。只能改述给定公告中的事实。"},
            {"role": "user", "content": f"{style_note}写一条帖子。\n可核实事实：{FACTS}\n刚看到的内容：\n{recent}"},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": 96,
        "temperature": 0,
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{18300 + gpu}/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        result = json.load(response)
    text = " ".join(result["choices"][0]["message"]["content"].split())
    if not text:
        raise ValueError(f"GPU {gpu} returned empty content")
    return text


def run(output):
    """用同一小世界图与随机序列执行两组试跑并写出逐轮追踪。"""
    graph, edges, shortcuts = fixed_graph()
    rng = random.Random(SEED + 1)
    profiles = synthetic_profiles(NODES, rng)
    draws = [[rng.random() for _ in profiles] for _ in range(STEPS)]
    ranks = [[rng.sample(range(NODES), NODES) for _ in profiles] for _ in range(STEPS)]
    initial = {
        "step": 0, "published": [], "seen": [[] for _ in profiles],
        "p": [0] * NODES, "posts": [], "unique": 0,
    }
    arms = {"network": [initial], "random": [initial]}
    feeds = {arm: [] for arm in arms}
    participants = {arm: Counter() for arm in arms}
    requests = Counter()
    cache = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        for step in range(1, STEPS + 1):
            decay = math.exp(-0.08 * (step - 1))
            pending = {}
            current = {}
            for arm in arms:
                eligible = {}
                for post in feeds[arm]:
                    if step - post["step"] <= 3:
                        eligible[post["author"]] = post
                seen = []
                probabilities = []
                publishers = []
                cards_by_node = {}
                for node, profile in enumerate(profiles):
                    permitted = graph[node] if arm == "network" else eligible
                    authors = [
                        other for other in ranks[step - 1][node]
                        if other != node and other in permitted and other in eligible
                    ]
                    cards = [eligible[other] for other in authors[:2]]
                    if step <= 2 and len(cards) < 2:
                        cards.insert(0, PUBLIC)
                    seen.append([card["author"] for card in cards])
                    p = publication_probability(profile, bool(participants[arm][node]), decay, len(cards))
                    probabilities.append(round(p, 4))
                    if draws[step - 1][node] < p:
                        publishers.append(node)
                        cards_by_node[node] = cards
                        key = (step, node, tuple(card["text"] for card in cards))
                        if key not in cache and key not in pending:
                            gpu = GPUS[sum(requests.values()) % len(GPUS)]
                            requests[gpu] += 1
                            pending[key] = pool.submit(model_post, gpu, profile["role"], cards)
                current[arm] = (seen, probabilities, publishers, cards_by_node)

            cache.update((key, future.result()) for key, future in pending.items())
            for arm, (seen, probabilities, publishers, cards_by_node) in current.items():
                posts = []
                for node in publishers:
                    key = (step, node, tuple(card["text"] for card in cards_by_node[node]))
                    posts.append({"author": node, "step": step, "text": cache[key]})
                participants[arm].update(publishers)
                feeds[arm].extend(posts)
                arms[arm].append({
                    "step": step, "published": publishers, "seen": seen, "p": probabilities,
                    "posts": posts, "unique": len(participants[arm]),
                })
            print(f"step {step:02}: " + ", ".join(f"{arm}={len(arms[arm][-1]['published'])}" for arm in arms), flush=True)

    trace = {
        "seed": SEED, "n": NODES, "k": NEIGHBORS, "rewiring": REWIRING,
        "edges": [[a, b, (a, b) in shortcuts] for a, b in edges],
        "profiles": profiles, "step_minutes": 30, "event": FACTS, "arms": arms,
        "gpu_requests": requests, "model": "qwen35-08b", "decision": "synthetic-probability-rule",
    }
    output.write_text(json.dumps(trace, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({
        "posts": {arm: len(posts) for arm, posts in feeds.items()},
        "distinct_authors": {arm: len(counts) for arm, counts in participants.items()},
        "requests": requests,
    }), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
