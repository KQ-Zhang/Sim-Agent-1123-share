"""E14–E15 从回放前历史标题构建兴趣信号。

extract 对照保存的画像核实队列，按截止时间抽取标题。build 或 build-suite 用本地 BGE-M3 生成分数。
每个符合条件的账号留出一条标题用于评估，样本少的兴趣信号收缩。"""

# Support direct execution from the experiment code directory.
import sys as _experiment_sys
from pathlib import Path as _ExperimentPath
for _experiment_root in _ExperimentPath(__file__).resolve().parents:
    if (_experiment_root / "organize_experiments.py").is_file():
        _experiment_sys.path.insert(0, str(_experiment_root))
        break

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np


PROFILE_FIELDS = ("role", "activity_factor", "visit_factors", "posts_90d", "topic_title_hits")
TITLE_LIMIT = 17


def cohort_digest(profiles):
    """对运行时画像字段及其节点顺序计算指纹，防止兴趣矩阵与账号错位。"""
    rows = [{key: profile[key] for key in PROFILE_FIELDS} for profile in profiles]
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def extract(history, profile_dir, output):
    """从已验证的历史账户队列中抽取近期去重标题并应用时间折扣。"""
    import duckdb

    from exp09_account_profiles import observed_accounts
    from exp07_event_replay import EVENTS

    profiles = json.loads((profile_dir / "profiles.json").read_text(encoding="utf-8"))
    audit = json.loads((profile_dir / "profile-audit.json").read_text(encoding="utf-8"))
    cutoff = datetime.fromisoformat(audit["cutoff"])
    patterns = [EVENTS[event]["history_pattern"] for event in ("043", "104")]
    cohort = observed_accounts(history, cutoff, patterns, len(profiles))
    for node, (_, platform, last, titles, hit_043, hit_104, hours, days) in enumerate(cohort):
        profile = profiles[node]
        expected = (node, platform, last, titles, hit_043, hit_104, len(hours or ()), days)
        observed = (profile["node"], profile["platform"], datetime.fromisoformat(profile["last_observed_publication"]),
                    profile["published_with_title"], profile["topic_title_hits"]["043"],
                    profile["topic_title_hits"]["104"], profile["posts_90d"], profile["active_days_90d"])
        if expected != observed:
            raise ValueError(f"History no longer matches the saved cohort at node {node}")
    histories = [[] for _ in profiles]
    with duckdb.connect() as db:
        db.execute("create temp table cohort as select unnest(?::varchar[]) as account_id, unnest(?::integer[]) as node",
                   [[row[0] for row in cohort], list(range(len(cohort)))])
        rows = db.execute("""
            with clean as (
                select node, publish_time, substr(trim(regexp_replace(title, '\\s+', ' ', 'g')), 1, 180) as title
                from read_parquet(?) join cohort using (account_id)
                where publish_time < ? and nullif(trim(title), '') is not null
            ), unique_titles as (
                select node, title, max(publish_time) as published
                from clean where title <> '' group by node, title
            )
            select node, title, published from unique_titles
            qualify row_number() over (partition by node order by published desc, title) <= ?
            order by node, published desc, title
        """, [str(history), cutoff, TITLE_LIMIT]).fetchall()
    for node, title, published in rows:
        age_days = (cutoff - published).total_seconds() / 86400
        histories[node].append([title, math.exp2(-age_days / 60)])
    payload = {"cutoff": cutoff.isoformat(), "cohort": cohort_digest(profiles), "histories": histories}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
    print(f"Verified cohort of {len(histories):,} accounts | selected {len(rows):,} pre-cutoff titles", flush=True)


def encode(texts, model_path, device):
    """批量计算本地 BGE-M3 的归一化 CLS 向量。"""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(
        model_path, local_files_only=True, dtype=torch.float16 if device.startswith("cuda") else torch.float32,
    ).to(device).eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(texts), 64):
            batch = tokenizer(texts[start:start + 64], padding=True, truncation=True,
                              max_length=192, return_tensors="pt").to(device)
            cls = model(**batch).last_hidden_state[:, 0].float()
            result.append(torch.nn.functional.normalize(cls, dim=1).cpu().numpy())
    return np.concatenate(result)


def candidate_texts(prepared):
    from exp10_llm_action_replay import grounded_candidates

    scenario = json.loads((prepared / "scenario.json").read_text(encoding="utf-8"))
    case = scenario["case"]
    cards = list(dict.fromkeys(row["text"] for row in scenario["seeds"]))
    if case:
        cards = list(dict.fromkeys([*cards, case["text"], *grounded_candidates(case)]))
    if not cards:
        raise ValueError("The prepared replay has no candidate titles")
    return cards


def build(history_path, scenarios, model_path, device):
    """为一个或多个场景生成训练兴趣、留出相似度与证据置信度矩阵。"""
    data = json.loads(history_path.read_text(encoding="utf-8"))
    candidates = [(candidate_texts(prepared), output) for prepared, output in scenarios]
    histories = data["histories"]
    titles = list(dict.fromkeys(
        [*(title for cards, _ in candidates for title in cards), *(title for history in histories for title, _ in history)]
    ))
    print(f"Encoding {len(titles):,} distinct titles with {model_path.name}", flush=True)
    embeddings = encode(titles, model_path, device)
    by_title = {title: index for index, title in enumerate(titles)}
    account_vectors = np.zeros((len(histories), embeddings.shape[1]), dtype=np.float32)
    holdout_vectors = np.zeros_like(account_vectors)
    confidence = np.zeros(len(histories), dtype=np.float32)
    held_out = np.zeros(len(histories), dtype=bool)
    for node, history in enumerate(histories):
        if len(history) >= 3:
            holdout, history = history[0], history[1:]
            holdout_vectors[node] = embeddings[by_title[holdout[0]]]
            held_out[node] = True
        if history:
            vectors = embeddings[[by_title[title] for title, _ in history]]
            weights = np.asarray([weight for _, weight in history], dtype=np.float32)
            average = weights @ vectors
            account_vectors[node] = average / np.linalg.norm(average)
            confidence[node] = weights.sum() / (weights.sum() + 2)
    metadata = {
        "cutoff": data["cutoff"], "cohort": data["cohort"], "encoder": model_path.name,
        "max_recent_titles": TITLE_LIMIT, "recency_half_life_days": 60,
        "with_history": int((confidence > 0).sum()), "with_held_out_title": int(held_out.sum()),
    }
    print(f"Interest cohort | {metadata}", flush=True)
    for cards, output in candidates:
        card_vectors = embeddings[[by_title[title] for title in cards]]
        similarities = account_vectors @ card_vectors.T
        held_out_scores = holdout_vectors @ card_vectors.T
        with output.open("xb") as stream:
            np.savez_compressed(stream, titles=np.asarray(cards), similarities=similarities,
                                held_out_scores=held_out_scores, confidence=confidence, held_out=held_out,
                                metadata=json.dumps(metadata))
        print(f"Scored {len(cards):,} candidate texts | {output}", flush=True)


class FeedInterests:
    """加载按账号和候选文本索引的分数，校验队列指纹及回放截止时间。"""
    def __init__(self, file, profiles, nodes, start):
        with np.load(file, allow_pickle=False) as data:
            self.metadata = json.loads(data["metadata"].item())
            if self.metadata["cohort"] != cohort_digest(profiles):
                raise ValueError("Interest scores belong to a different account cohort")
            if datetime.fromisoformat(self.metadata["cutoff"]) > start:
                raise ValueError("Interest history ends after the replay starts")
            self.columns = {title: col for col, title in enumerate(data["titles"])}
            self.similarities = data["similarities"][:nodes]
            self.holdout = data["held_out_scores"][:nodes]
            self.confidence = data["confidence"][:nodes]
            self.held_out = data["held_out"][:nodes]
        known = self.confidence > 0
        if len(known) != nodes:
            raise ValueError("Interest scores do not cover the requested cohort")
        self.baseline = (self.similarities[known].mean(axis=0) if known.any()
                         else np.zeros(len(self.columns), dtype=np.float32))
        lift = np.clip((self.similarities - self.baseline) / .25, -1, 1)
        self.affinity = lift * self.confidence[:, None]

    def impressions(self, nodes, columns):
        known = self.confidence[nodes] > 0
        held_out = self.held_out[nodes]
        return {
            "history_impressions": int(known.sum()),
            "history_similarity_sum": float(self.similarities[nodes[known], columns[known]].sum(dtype=np.float64)),
            "held_out_impressions": int(held_out.sum()),
            "held_out_similarity_sum": float(self.holdout[nodes[held_out], columns[held_out]].sum(dtype=np.float64)),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("extract")
    prepare.add_argument("history", type=Path)
    prepare.add_argument("profiles", type=Path)
    prepare.add_argument("output", type=Path)
    for name in ("build", "build-suite"):
        scores = commands.add_parser(name)
        scores.add_argument("history", type=Path)
        scores.add_argument("prepared", type=Path)
        scores.add_argument("output", type=Path)
        scores.add_argument("--model", type=Path, default=Path("/mnt/lc_share/llm/bge-m3"))
        scores.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "extract":
        extract(args.history, args.profiles, args.output)
    elif args.command == "build":
        build(args.history, [(args.prepared, args.output)], args.model, args.device)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        scenarios = [(file.parent, args.output / f"{file.parent.name}.npz")
                     for file in sorted(args.prepared.glob("*/scenario.json"))]
        if not scenarios:
            parser.error("No prepared scenarios found")
        build(args.history, scenarios, args.model, args.device)
