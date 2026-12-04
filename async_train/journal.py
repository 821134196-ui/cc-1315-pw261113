"""持久化与重启核对：哈希链 JSONL 日志 + 回放校验。

每条记录携带前一条记录的哈希，构成哈希链：
- 任何一条记录被篡改、删除或重排，链校验都会失败；
- 重启时从头回放，重建各参数组版本，并逐条核对裁决是否满足全部不变量：
  1. 接受的梯度在裁决时刻满足该组最大延迟约束；
  2. 版本链连续（version_before 等于回放到的当前版本）；
  3. 提交组原子性：同一提交组要么整组接受（且包内覆盖完整、来自同一批样本），
     要么整组拒绝，绝不允许只提交耦合参数的一部分；
  4. 关机检查点中的版本、参数值与决策摘要与回放结果一致。
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field

from .core import GroupSpec, Policy, decisions_digest

GENESIS = "0" * 64


class JournalCorruption(RuntimeError):
    pass


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _chain_hash(prev: str, record: dict) -> str:
    return hashlib.sha256((prev + _canonical(record)).encode("utf-8")).hexdigest()


class Journal:
    """追加式日志。打开已存在的文件时会先校验整条链再续写。"""

    def __init__(self, path: str):
        self.path = path
        self._prev = self._scan(path)  # 校验已有链并取末尾哈希
        self._fh = open(path, "a", encoding="utf-8")
        self._closed = False

    @staticmethod
    def _scan(path: str) -> str:
        prev = GENESIS
        if not os.path.exists(path):
            return prev
        with open(path, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("prev") != prev:
                    raise JournalCorruption(f"{path}:{lineno}: 哈希链断裂")
                if obj.get("hash") != _chain_hash(prev, obj["record"]):
                    raise JournalCorruption(f"{path}:{lineno}: 记录哈希不匹配（被篡改？）")
                prev = obj["hash"]
        return prev

    def append(self, record: dict) -> str:
        if self._closed:
            raise RuntimeError("日志已关闭")
        h = _chain_hash(self._prev, record)
        self._fh.write(json.dumps(
            {"prev": self._prev, "hash": h, "record": record}, ensure_ascii=False
        ) + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self._prev = h
        return h

    def close(self) -> None:
        if not self._closed:
            self._fh.close()
            self._closed = True


def read_records(path: str) -> list[dict]:
    """读取并校验哈希链，返回记录载荷列表。链损坏时抛 JournalCorruption。"""
    Journal._scan(path)  # 先整体校验
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line)["record"])
    return records


@dataclass
class VerificationReport:
    ok: bool
    violations: list[str] = field(default_factory=list)
    specs: list[GroupSpec] = field(default_factory=list)
    commit_groups: list[frozenset] = field(default_factory=list)
    policy: str = ""
    versions: dict = field(default_factory=dict)
    values: dict = field(default_factory=dict)
    decision_log: list[dict] = field(default_factory=list)
    accepted: list[dict] = field(default_factory=list)   # 接受的梯度及其版本
    rejected: list[dict] = field(default_factory=list)   # 拒绝的梯度及其版本
    checkpoints_ok: int = 0

    def summary(self) -> str:
        status = "通过" if self.ok else f"失败（{len(self.violations)} 处违规）"
        return (
            f"核对{status}：回放 {len(self.decision_log)} 条决策，"
            f"接受 {len(self.accepted)} 条梯度 / 拒绝 {len(self.rejected)} 条，"
            f"检查点 {self.checkpoints_ok} 个"
        )


def replay_and_verify(path: str) -> VerificationReport:
    """重启后核对：回放日志，重建状态并逐条验证全部不变量。"""
    report = VerificationReport(ok=True)
    try:
        records = read_records(path)
    except JournalCorruption as exc:
        report.ok = False
        report.violations.append(str(exc))
        return report
    if not records or records[0].get("type") != "config":
        report.ok = False
        report.violations.append("日志缺少 config 首记录")
        return report

    cfg = records[0]
    specs = {n: GroupSpec(n, s) for n, s in cfg["groups"].items()}
    commit_groups = [frozenset(cg) for cg in cfg["commit_groups"]]
    group_to_cg = {g: cg for cg in commit_groups for g in cg}
    policy = Policy(cfg["policy"])
    report.specs = list(specs.values())
    report.commit_groups = commit_groups
    report.policy = policy.value

    versions = {n: 0 for n in specs}
    values = {n: 0.0 for n in specs}
    decision_log: list[dict] = []

    def fail(msg: str) -> None:
        report.ok = False
        report.violations.append(msg)

    for rec in records[1:]:
        rtype = rec.get("type")
        if rtype == "decision":
            _verify_decision(rec, specs, group_to_cg, policy, versions, values,
                             decision_log, report, fail)
        elif rtype == "shutdown":
            # 检查点：版本、参数值、决策摘要都必须与回放结果一致
            if rec.get("versions") != dict(sorted(versions.items())):
                fail("检查点版本与回放不一致")
            if rec.get("values") != dict(sorted(values.items())):
                fail("检查点参数值与回放不一致")
            if rec.get("digest") != decisions_digest(decision_log):
                fail("检查点决策摘要与回放不一致")
            if report.ok:
                report.checkpoints_ok += 1
        else:
            fail(f"未知记录类型: {rtype!r}")

    report.versions = versions
    report.values = values
    report.decision_log = decision_log
    return report


def _verify_decision(rec, specs, group_to_cg, policy, versions, values,
                     decision_log, report, fail) -> None:
    items = rec.get("items", [])
    tag = rec.get("bundle_id", "?")
    seen = set()
    for it in items:
        g = it["group"]
        if g not in specs:
            fail(f"{tag}: 未知参数组 {g}")
            continue
        if g in seen:
            fail(f"{tag}: 参数组 {g} 重复出现")
        seen.add(g)
        if it["batch_id"] != rec["batch_id"]:
            fail(f"{tag}: {g} 的 batch_id 与包不一致")
        cur = versions[g]
        # 版本链必须连续
        if it["version_before"] != cur:
            fail(f"{tag}: {g} version_before={it['version_before']} != 回放版本 {cur}")
        if not (0 <= it["base_version"] <= it["version_before"]):
            fail(f"{tag}: {g} base_version={it['base_version']} 越界")
        if it["decision"] == "accept":
            # 不变量 1：接受时必须满足该组最大延迟约束
            staleness = it["version_before"] - it["base_version"]
            if staleness > specs[g].max_staleness:
                fail(
                    f"{tag}: 接受了过期梯度 {g}（滞后 {staleness} > "
                    f"max_staleness {specs[g].max_staleness}）"
                )
            if it["version_after"] != it["version_before"] + 1:
                fail(f"{tag}: {g} 接受后版本未 +1")
            versions[g] = it["version_after"]
            values[g] += it["payload"]
            report.accepted.append({"bundle_id": tag, "worker": rec["worker"], **it})
        elif it["decision"] == "reject":
            if it["version_after"] != it["version_before"]:
                fail(f"{tag}: {g} 被拒绝但版本发生变化")
            report.rejected.append({"bundle_id": tag, "worker": rec["worker"], **it})
        else:
            fail(f"{tag}: {g} 未知决策 {it['decision']!r}")

    # 不变量 3：提交组原子性 + 同批样本
    by_cg: dict = {}
    for it in items:
        cg = group_to_cg.get(it["group"])
        if cg is not None:
            by_cg.setdefault(cg, []).append(it)
    for cg, members in by_cg.items():
        accepted = [m for m in members if m["decision"] == "accept"]
        if accepted:
            if len(accepted) != len(members) or len(members) != len(cg):
                fail(f"{tag}: 提交组 {sorted(cg)} 被部分提交（污染耦合参数）")
            if len({m["batch_id"] for m in accepted}) != 1:
                fail(f"{tag}: 提交组 {sorted(cg)} 的梯度不来自同一批样本")
        if policy is Policy.WAIT_ALL and accepted and len(items) != len(specs):
            fail(f"{tag}: wait_all 策略下存在非全量提交")

    decision_log.append({
        "bundle_id": rec["bundle_id"],
        "worker": rec["worker"],
        "batch_id": rec["batch_id"],
        "items": items,
    })
