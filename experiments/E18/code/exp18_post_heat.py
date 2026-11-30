"""E18 逐帖热度账本，E19 平台渠道复用。

每个帖子 ID 独立记录最近三轮的推荐曝光及直接转发。上一轮之前的贡献逐轮衰减。
新生成的转发是独立帖子，随后才开始累积自己的曝光和直接转发。"""

# Support direct execution from the experiment code directory.
import sys as _experiment_sys
from pathlib import Path as _ExperimentPath
for _experiment_root in _ExperimentPath(__file__).resolve().parents:
    if (_experiment_root / "organize_experiments.py").is_file():
        _experiment_sys.path.insert(0, str(_experiment_root))
        break

from collections import Counter, deque
from dataclasses import dataclass, field


HEAT_WINDOW = 3
HEAT_DECAY = .5
REPOST_WEIGHT = 4


@dataclass(frozen=True)
class PostHeat:
    """保存一条帖子的衰减曝光、直接转发和可序列化热度。"""
    views: float = 0.0
    direct_reposts: float = 0.0

    @property
    def score(self):
        return self.views + REPOST_WEIGHT * self.direct_reposts

    def as_record(self):
        return {"weighted_views": self.views, "weighted_direct_reposts": self.direct_reposts, "score": self.score}


COLD_HEAT = PostHeat()


@dataclass
class PostHeatLedger:
    """按已完成轮次维护并重建逐帖热度快照。"""
    rounds: deque = field(default_factory=lambda: deque(maxlen=HEAT_WINDOW))

    def append(self, views, direct_reposts):
        self.rounds.append((views, direct_reposts))

    def snapshot(self):
        views, reposts = Counter(), Counter()
        for age, (round_views, round_reposts) in enumerate(reversed(self.rounds)):
            weight = HEAT_DECAY ** age
            for post_id, count in round_views.items():
                views[post_id] += weight * count
            for post_id, count in round_reposts.items():
                reposts[post_id] += weight * count
        return {post_id: PostHeat(views[post_id], reposts[post_id]) for post_id in views.keys() | reposts.keys()}
