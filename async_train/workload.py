"""确定性工作负载：同一随机种子生成同一套样本与事件流，供两种策略公平对比。

模型：样本批按泊松间隔到达；每批分配给最早空闲的节点；
节点按各自速度计算（slow-0 明显更慢，其梯度包可能在两组参数换代之间才返回）。
时间线与梯度数值都只取决于 seed，与协调器策略无关。
"""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class StartEvent:
    time: float
    worker: str
    batch_id: int


@dataclass(frozen=True)
class FinishEvent:
    time: float
    worker: str
    batch_id: int
    start_time: float


@dataclass(frozen=True)
class Workload:
    events: tuple                 # StartEvent / FinishEvent 按时间排序
    payloads: dict                # (batch_id, group) -> 梯度数值
    n_batches: int
    workers: tuple


DEFAULT_WORKERS = (
    ("fast-0", 1.0),
    ("fast-1", 1.3),
    ("mid-0", 2.2),
    ("slow-0", 5.0),  # 慢节点：返回时部分参数组可能已换代
)


def generate_workload(seed: int = 11, n_batches: int = 60,
                      groups=("embed", "encoder", "decoder", "head"),
                      workers=DEFAULT_WORKERS) -> Workload:
    rng = random.Random(seed)
    free_at = {name: 0.0 for name, _ in workers}
    latency = dict(workers)
    events: list = []
    t = 0.0
    for b in range(n_batches):
        t += rng.expovariate(1.0 / 0.9)  # 样本批到达间隔
        name = min(free_at, key=lambda w: (free_at[w], w))  # 最早空闲节点
        start = max(t, free_at[name])
        dur = latency[name] * rng.uniform(0.7, 1.3)
        events.append(StartEvent(start, name, b))
        events.append(FinishEvent(start + dur, name, b, start))
        free_at[name] = start + dur
    # 同一时刻先处理 Finish（释放节点）再处理 Start，保证确定性
    events.sort(key=lambda e: (e.time, 0 if isinstance(e, FinishEvent) else 1))
    payloads = {(b, g): rng.gauss(0.0, 1.0) for b in range(n_batches) for g in groups}
    return Workload(tuple(events), payloads, n_batches, tuple(w for w, _ in workers))
