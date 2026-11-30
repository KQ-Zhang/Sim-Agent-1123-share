"""E09 用回放前的真实账号快照和作品初始化画像。

使用稳定哈希抽样固定节点顺序。账号标签来自可追溯快照，活动节律来自发布时段的收缩估计。
输出画像和覆盖率审计，后续语义兴趣提取会复核同一节点顺序。"""

# Support direct execution from the experiment code directory.
import sys as _experiment_sys
from pathlib import Path as _ExperimentPath
for _experiment_root in _ExperimentPath(__file__).resolve().parents:
    if (_experiment_root / "organize_experiments.py").is_file():
        _experiment_sys.path.insert(0, str(_experiment_root))
        break


import json
import re
from collections import Counter, defaultdict
from datetime import timedelta
from math import log1p
from statistics import median

import duckdb

HISTORY_DAYS = 90
HOUR_PRIOR_POSTS = 12
MEDIA_NAME = re.compile(r"^(?:新华社|央视新闻|中央广播电视总台)$|(?:日报|晚报|晨报|时报|新闻网|报社|电视台|广播电台|融媒体中心|通讯社)$")
PUBLIC_NAME = re.compile(r"(?:人民政府|公安局|人民法院|人民检察院|市场监督管理局|教育局|气象台|消防救援支队|管理委员会|博物馆|图书馆|大学)$")
COMPANY_NAME = re.compile(r"(?:有限公司|股份公司|有限责任公司|工作室|协会|基金会)$")
PERSONAL_INTRO = re.compile(r"个人账号|个人博客|独立创作者|个人博主|个人创作")


def observed_accounts(history_file, cutoff, patterns, population):
    """从回放前 Parquet 历史构建稳定队列并聚合标题命中、时段和活跃天数。"""
    with duckdb.connect() as db:
        return db.execute("""
            WITH history AS (
                SELECT account_id, platform, title, publish_time,
                       timezone('Asia/Shanghai', publish_time) AS local_time
                FROM read_parquet($1)
                WHERE publish_time < $2 AND account_id IS NOT NULL
            ), cohort AS (
                SELECT account_id
                FROM history
                WHERE title IS NOT NULL AND trim(title) <> ''
                GROUP BY account_id
                ORDER BY md5(account_id || ':event-replay-v1'), account_id
                LIMIT $3
            )
            SELECT h.account_id, arg_max(h.platform, h.publish_time), max(h.publish_time),
                   count(*) FILTER (WHERE title IS NOT NULL AND trim(title) <> ''),
                   count(*) FILTER (WHERE regexp_matches(title, $4)),
                   count(*) FILTER (WHERE regexp_matches(title, $5)),
                   list(extract(hour FROM local_time)) FILTER (WHERE publish_time >= $6),
                   count(DISTINCT CAST(local_time AS DATE)) FILTER (WHERE publish_time >= $6)
            FROM cohort JOIN history h ON cohort.account_id = h.account_id
            GROUP BY h.account_id
            ORDER BY md5(h.account_id || ':event-replay-v1'), h.account_id
        """, [str(history_file), cutoff, population, *patterns, cutoff - timedelta(days=HISTORY_DAYS)]).fetchall()


def snapshot_profiles(root, ids, cutoff, parse_time):
    """读取账号采集分片并保留每个账号截止时间前的最新可用快照。"""
    latest = {}
    matched = set()
    paths = [*root.glob("*/accounts/accounts_part_*.json"), *root.glob("*_清洗/*/accounts_part_*.json")]
    for file in sorted(paths):
        for row in json.loads(file.read_text(encoding="utf-8-sig")):
            key = str(row.get("dc_author_id") or row.get("es_id") or "")
            if key not in ids:
                continue
            matched.add(key)
            dates = [parse_time(row.get(field)) for field in ("crawl_time", "update_time")]
            times = [date for date in dates if date is not None]
            if not times or max(times) >= cutoff:
                continue
            stamp = max(times)
            if key not in latest or stamp > latest[key][0]:
                latest[key] = stamp, row
    return latest, len(matched), len(paths)


def account_kind(row):
    """依据结构字段、账号名和简介返回类型及证据来源。"""
    name = re.sub(r"(?:官方账号|官方微博|官方抖音|官方号|官方)$", "", str(row.get("author_name") or "")).strip()
    if str(row.get("gov_media_type")) == "1":
        return "政务媒体", "gov_media_type"
    if str(row.get("media_type")) == "1":
        return "媒体", "media_type"
    for rule, kind in ((PUBLIC_NAME, "公共机构"), (MEDIA_NAME, "媒体"), (COMPANY_NAME, "其他机构")):
        if rule.search(name):
            return kind, "account_name_pattern"
    if PERSONAL_INTRO.search(str(row.get("intro") or "")):
        return "个人创作者", "self_description_pattern"
    return "未识别", None


def nonnegative_int(value):
    try:
        number = int(value)
        return number if number >= 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def build_profiles(history_file, account_root, cutoff, patterns, population, parse_time):
    """综合发布与身份资料生成逐节点画像、平台小时先验和审计计数。"""
    rows = observed_accounts(history_file, cutoff, patterns, population)
    if len(rows) != population:
        raise ValueError(f"Expected {population} candidate accounts, found {len(rows)}")
    latest, matched, scanned_files = snapshot_profiles(account_root, {str(row[0]) for row in rows}, cutoff, parse_time)
    platform_hours = defaultdict(Counter)
    platform_days = defaultdict(list)
    all_hours = Counter()
    for _, platform, _, _, _, _, hours, active_days in rows:
        platform_hours[platform].update(hours or [])
        platform_days[platform].append(active_days)
        all_hours.update(hours or [])

    total = sum(all_hours.values()) + 24
    all_distribution = [(all_hours[hour] + 1) / total for hour in range(24)]
    day_medians = {platform: median(days) for platform, days in platform_days.items()}
    hour_priors = {
        platform: [(counts[hour] + 48 * all_distribution[hour]) / (sum(counts.values()) + 48) for hour in range(24)]
        for platform, counts in platform_hours.items()
    }
    profiles = []
    for node, (account, platform, last_post, titles, topic_043, topic_104, hours, active_days) in enumerate(rows):
        stamp, account_row = latest.get(str(account), (None, {}))
        kind, evidence = account_kind(account_row)
        hours = Counter(hours or [])
        post_count = sum(hours.values())
        prior = hour_priors[platform]
        hour_distribution = [
            (hours[hour] + HOUR_PRIOR_POSTS * prior[hour]) / (post_count + HOUR_PRIOR_POSTS)
            for hour in range(24)
        ]
        raw_activity = (1 + log1p(active_days)) / (1 + log1p(day_medians[platform]))
        activity = 1 + post_count / (post_count + HOUR_PRIOR_POSTS) * (min(1.45, max(.60, raw_activity)) - 1)
        profiles.append({
            "node": node, "platform": platform, "account_kind": kind, "account_kind_evidence": evidence,
            "role": "资讯型" if kind in {"媒体", "政务媒体", "公共机构"} else "读者型",
            "account_snapshot_at": stamp.isoformat() if stamp else None,
            "fans_at_snapshot": nonnegative_int(account_row.get("fans_num")),
            "following_at_snapshot": nonnegative_int(account_row.get("follower_num")),
            "last_observed_publication": last_post.isoformat(), "published_with_title": titles,
            "posts_90d": post_count, "active_days_90d": active_days,
            "observed_posts_by_beijing_hour": [hours[hour] for hour in range(24)],
            "topic_title_hits": {"043": topic_043, "104": topic_104},
            "activity_factor": round(activity, 6),
            "visit_factors": [round(min(1.5, max(.5, p / base)), 6) for p, base in zip(hour_distribution, prior, strict=True)],
        })
    audit = {
        "cutoff": cutoff.isoformat(), "population": len(profiles), "history_window_days": HISTORY_DAYS,
        "snapshot_files_scanned": scanned_files, "accounts_matching_any_snapshot": matched,
        "accounts_with_pre_cutoff_snapshot": len(latest),
        "accounts_with_pre_cutoff_fan_count": sum(p["fans_at_snapshot"] is not None for p in profiles),
        "accounts_with_publications_in_90d": sum(p["posts_90d"] > 0 for p in profiles),
        "median_posts_90d": median(p["posts_90d"] for p in profiles),
        "account_kinds": dict(Counter(p["account_kind"] for p in profiles)),
        "kind_evidence": dict(Counter(p["account_kind_evidence"] or "none" for p in profiles)),
        "platforms": dict(Counter(p["platform"] or "未知" for p in profiles)),
        "event_topic_matches": {e: sum(p["topic_title_hits"][e] > 0 for p in profiles) for e in ("043", "104")},
        "visit_proxy": "observed posting hour distribution shrunk to same-platform history, multiplied into population visit schedule",
    }
    return profiles, audit
