"""异步训练核心：参数组版本、提交组（必须同时提交的耦合参数）与梯度裁决。

核心不变量：
1. 每个参数组有独立的版本号；梯度携带其计算时所见的基准版本（base_version）。
2. 每个参数组有各自的最大延迟 max_staleness：
   当前版本 - base_version <= max_staleness 时梯度才算新鲜，否则过期。
3. 提交组（commit group）内的耦合参数必须同时提交：
   优化器的一次更新必须使用同一批样本算出的梯度。
   若只应用组内一部分梯度而丢弃另一部分，旧基准上算出的梯度会污染耦合参数，
   因此一个提交组只能整组接受或整组拒绝。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Sequence


class Policy(str, Enum):
    WAIT_ALL = "wait_all"      # 全部等待：整包任一梯度过期/缺失即整包拒绝
    DEPENDENCY = "dependency"  # 按依赖裁决：以提交组为单位接受或拒绝


@dataclass(frozen=True)
class GroupSpec:
    """一个参数组：名字 + 允许的最大版本滞后。"""

    name: str
    max_staleness: int

    def __post_init__(self) -> None:
        if self.max_staleness < 0:
            raise ValueError(f"{self.name}: max_staleness 必须 >= 0")


@dataclass(frozen=True)
class Gradient:
    group: str
    base_version: int  # 计算该梯度时所见的参数版本
    batch_id: int      # 来自哪一批样本
    payload: float = 0.0


@dataclass(frozen=True)
class Bundle:
    """一个节点用同一批样本一次算出的若干组梯度。"""

    bundle_id: str
    worker: str
    batch_id: int
    gradients: tuple[Gradient, ...]


class Decision(str, Enum):
    ACCEPT = "accept"
    REJECT = "reject"


@dataclass(frozen=True)
class GroupDecision:
    group: str
    decision: Decision
    reason: str
    batch_id: int
    base_version: int
    version_before: int
    version_after: int
    payload: float

    def to_record(self) -> dict:
        return {
            "group": self.group,
            "decision": self.decision.value,
            "reason": self.reason,
            "batch_id": self.batch_id,
            "base_version": self.base_version,
            "version_before": self.version_before,
            "version_after": self.version_after,
            "payload": self.payload,
        }


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def decisions_digest(decision_records: Sequence[dict]) -> str:
    """全部决策记录的摘要，用于重启后核对裁决历史是否一致。"""
    return hashlib.sha256(_canonical(list(decision_records)).encode("utf-8")).hexdigest()


class ConfigError(ValueError):
    pass


class Coordinator:
    """协调器：裁决到达的梯度包，并按提交组原子地应用。"""

    def __init__(self, specs, commit_groups, policy, journal=None):
        specs = list(specs)
        self.specs = {s.name: s for s in specs}
        if len(self.specs) != len(specs):
            raise ConfigError("参数组名重复")
        self.commit_groups = tuple(frozenset(cg) for cg in commit_groups)
        self._validate_commit_groups()
        self.policy = Policy(policy)
        self.versions = {name: 0 for name in self.specs}
        self.values = {name: 0.0 for name in self.specs}  # 简化参数值：接受的梯度直接累加
        self.journal = journal
        self.decision_log: list[dict] = []  # 内存中的决策流水，供重启后比对
        if self.journal is not None:
            self.journal.append({"type": "config", **self.config_record()})

    # ---- 配置校验 ----

    def _validate_commit_groups(self) -> None:
        seen: list[str] = []
        for cg in self.commit_groups:
            if not cg:
                raise ConfigError("提交组不能为空")
            unknown = cg - set(self.specs)
            if unknown:
                raise ConfigError(f"提交组包含未知参数组: {sorted(unknown)}")
            seen.extend(cg)
        if set(seen) != set(self.specs) or len(seen) != len(self.specs):
            raise ConfigError("提交组必须构成全部参数组的一个划分（每组恰好出现一次）")

    def config_record(self) -> dict:
        return {
            "groups": {n: s.max_staleness for n, s in sorted(self.specs.items())},
            "commit_groups": sorted(sorted(cg) for cg in self.commit_groups),
            "policy": self.policy.value,
        }

    # ---- 新鲜度 ----

    def staleness(self, g: Gradient) -> int:
        return self.versions[g.group] - g.base_version

    def is_fresh(self, g: Gradient) -> bool:
        return self.staleness(g) <= self.specs[g.group].max_staleness

    # ---- 裁决 ----

    def submit(self, bundle: Bundle) -> list[GroupDecision]:
        self._validate_bundle(bundle)
        if self.policy is Policy.WAIT_ALL:
            decisions = self._adjudicate_wait_all(bundle)
        else:
            decisions = self._adjudicate_dependency(bundle)
        for d in decisions:
            if d.decision is Decision.ACCEPT:
                self.versions[d.group] = d.version_after
                self.values[d.group] += d.payload
        record = {
            "bundle_id": bundle.bundle_id,
            "worker": bundle.worker,
            "batch_id": bundle.batch_id,
            "items": [d.to_record() for d in decisions],
        }
        self.decision_log.append(record)
        if self.journal is not None:
            self.journal.append({"type": "decision", **record})
        return decisions

    def _validate_bundle(self, bundle: Bundle) -> None:
        groups = [g.group for g in bundle.gradients]
        if len(set(groups)) != len(groups):
            raise ValueError(f"{bundle.bundle_id}: 同一参数组出现多次")
        unknown = set(groups) - set(self.specs)
        if unknown:
            raise ValueError(f"{bundle.bundle_id}: 未知参数组 {sorted(unknown)}")
        for g in bundle.gradients:
            if g.batch_id != bundle.batch_id:
                raise ValueError(
                    f"{bundle.bundle_id}: 梯度 batch_id 与包不一致"
                    "（优化器更新必须使用同一批样本的梯度）"
                )
            if g.base_version < 0 or g.base_version > self.versions[g.group]:
                raise ValueError(
                    f"{bundle.bundle_id}: {g.group} 的 base_version={g.base_version} 非法"
                    f"（当前版本 {self.versions[g.group]}）"
                )

    def _accept(self, g: Gradient, reason: str = "fresh") -> GroupDecision:
        vb = self.versions[g.group]
        return GroupDecision(g.group, Decision.ACCEPT, reason, g.batch_id,
                             g.base_version, vb, vb + 1, g.payload)

    def _reject(self, g: Gradient, reason: str) -> GroupDecision:
        vb = self.versions[g.group]
        return GroupDecision(g.group, Decision.REJECT, reason, g.batch_id,
                             g.base_version, vb, vb, g.payload)

    def _adjudicate_wait_all(self, bundle: Bundle) -> list[GroupDecision]:
        """全部等待：任何一组过期或缺失，整包拒绝，不允许部分提交。"""
        covered = {g.group for g in bundle.gradients}
        missing = set(self.specs) - covered
        stale = {g.group for g in bundle.gradients if not self.is_fresh(g)}
        veto = bool(missing) or bool(stale)
        out = []
        for g in sorted(bundle.gradients, key=lambda x: x.group):
            if not veto:
                out.append(self._accept(g))
            elif g.group in stale:
                out.append(self._reject(g, "stale"))
            elif missing:
                out.append(self._reject(g, "bundle-incomplete"))
            else:
                out.append(self._reject(g, "bundle-veto"))  # 被同包过期梯度连坐
        return out

    def _adjudicate_dependency(self, bundle: Bundle) -> list[GroupDecision]:
        """按依赖裁决：以提交组为单位接受/拒绝，互不耦合的组互不影响。"""
        by_group = {g.group: g for g in bundle.gradients}
        out: list[GroupDecision] = []
        for cg in sorted(self.commit_groups, key=lambda c: sorted(c)):
            members = [by_group[n] for n in sorted(cg) if n in by_group]
            if not members:
                continue  # 该包不涉及此提交组
            missing = cg - set(by_group)
            stale = {m.group for m in members if not self.is_fresh(m)}
            if not missing and not stale:
                out.extend(self._accept(m) for m in members)
                continue
            # 组内有成员过期或覆盖不全：整组拒绝，避免污染耦合参数
            for m in members:
                if m.group in stale:
                    reason = "stale"
                elif missing:
                    reason = "commit-group-incomplete"
                else:
                    reason = "commit-group-veto"  # 被同组过期成员连坐
                out.append(self._reject(m, reason))
        return out

    # ---- 关机 / 恢复 ----

    def close(self) -> None:
        """写入关机检查点：最终版本、参数值与全部决策的摘要。"""
        if self.journal is not None:
            self.journal.append({
                "type": "shutdown",
                "versions": dict(sorted(self.versions.items())),
                "values": dict(sorted(self.values.items())),
                "digest": decisions_digest(self.decision_log),
            })
            self.journal.close()
            self.journal = None

    @classmethod
    def recover(cls, journal_path: str):
        """从日志恢复协调器（先完整校验，再续接哈希链追加）。"""
        from .journal import Journal, replay_and_verify

        report = replay_and_verify(journal_path)
        if not report.ok:
            raise RuntimeError(f"日志校验失败，拒绝恢复: {report.violations}")
        coord = cls(report.specs, report.commit_groups, report.policy)
        coord.versions = dict(report.versions)
        coord.values = dict(report.values)
        coord.decision_log = list(report.decision_log)
        coord.journal = Journal(journal_path)  # 追加模式，延续哈希链
        return coord, report
