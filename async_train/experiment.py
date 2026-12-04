"""实验：同一套样本上对比「全部等待」与「按依赖裁决」，并在重启后核对裁决记录。"""
from __future__ import annotations

import os
import tempfile
from collections import Counter
from dataclasses import dataclass, field

from .core import Bundle, Coordinator, Decision, Gradient, GroupSpec, Policy
from .journal import Journal, replay_and_verify
from .workload import StartEvent, Workload, generate_workload

# 参数组：各自的最大延迟（单位：该组版本号）
SPECS = [
    GroupSpec("embed", 3),
    GroupSpec("encoder", 1),
    GroupSpec("decoder", 1),
    GroupSpec("head", 2),
]

# 必须同时提交的提交组（耦合参数）：encoder 与 decoder 耦合，必须同批提交；
# embed、head 各自独立。提交组构成全部参数组的划分，配置时即显式声明。
COMMIT_GROUPS = [
    frozenset({"encoder", "decoder"}),
    frozenset({"embed"}),
    frozenset({"head"}),
]


@dataclass
class Metrics:
    policy: str
    bundles: int = 0
    accepted_gradients: int = 0
    rejected_gradients: int = 0
    full_accept_bundles: int = 0
    partial_accept_bundles: int = 0
    full_reject_bundles: int = 0
    reject_reasons: Counter = field(default_factory=Counter)
    applied_per_group: Counter = field(default_factory=Counter)
    final_versions: dict = field(default_factory=dict)

    @property
    def accept_rate(self) -> float:
        total = self.accepted_gradients + self.rejected_gradients
        return self.accepted_gradients / total if total else 0.0


def run_policy(policy, workload: Workload, specs=SPECS,
               commit_groups=COMMIT_GROUPS, journal_path: str | None = None):
    """在同一工作负载上运行一种策略，返回 (协调器, 指标)。"""
    journal = Journal(journal_path) if journal_path else None
    coord = Coordinator(specs, commit_groups, policy, journal=journal)
    m = Metrics(policy=Policy(policy).value)
    inflight: dict[str, tuple[int, dict]] = {}  # worker -> (batch_id, 基准版本快照)
    for e in workload.events:
        if isinstance(e, StartEvent):
            inflight[e.worker] = (e.batch_id, dict(coord.versions))
            continue
        batch_id, base = inflight.pop(e.worker)
        bundle = Bundle(
            bundle_id=f"{e.worker}#b{batch_id}",
            worker=e.worker,
            batch_id=batch_id,
            gradients=tuple(
                Gradient(g, base[g], batch_id, workload.payloads[(batch_id, g)])
                for g in sorted(coord.specs)
            ),
        )
        decisions = coord.submit(bundle)
        m.bundles += 1
        acc = [d for d in decisions if d.decision is Decision.ACCEPT]
        rej = [d for d in decisions if d.decision is Decision.REJECT]
        m.accepted_gradients += len(acc)
        m.rejected_gradients += len(rej)
        if not rej:
            m.full_accept_bundles += 1
        elif not acc:
            m.full_reject_bundles += 1
        else:
            m.partial_accept_bundles += 1
        for d in rej:
            m.reject_reasons[d.reason] += 1
        for d in acc:
            m.applied_per_group[d.group] += 1
    m.final_versions = dict(coord.versions)
    if journal:
        coord.close()
    return coord, m


def _print_table(results: dict[str, Metrics], group_names) -> None:
    print("\n== 同一套样本上的策略对比 ==")
    head = f"{'策略':<12}{'接受梯度':>8}{'拒绝梯度':>8}{'接受率':>8}" \
           f"{'整包接受':>8}{'部分接受':>8}{'整包拒绝':>8}"
    print(head)
    print("-" * len(head))
    for name, m in results.items():
        print(f"{name:<12}{m.accepted_gradients:>8}{m.rejected_gradients:>8}"
              f"{m.accept_rate:>8.1%}{m.full_accept_bundles:>8}"
              f"{m.partial_accept_bundles:>8}{m.full_reject_bundles:>8}")
    print("\n各参数组最终版本（已应用的更新数）：")
    print(f"{'组':<10}" + "".join(f"{name:>14}" for name in results))
    for g in group_names:
        row = f"{g:<10}"
        for name in results:
            m = results[name]
            row += f"{m.final_versions[g]:>7}/{m.applied_per_group[g]:<6}"
        print(row)
    for name, m in results.items():
        if m.reject_reasons:
            reasons = ", ".join(f"{r}×{n}" for r, n in sorted(m.reject_reasons.items()))
            print(f"  [{name}] 拒绝原因: {reasons}")


def _print_restart_check(policy_name: str, coord: Coordinator, journal_path: str,
                         show: int = 4) -> None:
    """模拟重启：丢掉内存中的协调器，只凭日志重建并核对。"""
    report = replay_and_verify(journal_path)
    assert report.ok, f"{policy_name} 重启核对失败: {report.violations}"
    assert report.versions == coord.versions, "回放版本与关机前不一致"
    assert report.values == coord.values, "回放参数值与关机前不一致"
    assert report.decision_log == coord.decision_log, "回放决策流与关机前不一致"
    print(f"  [{policy_name}] 重启后{report.summary()}，"
          f"版本/参数值/决策摘要均与关机前一致 ✔")
    # 抽样展示：优先展示滞后最大的拒绝（慢节点在换代之间返回的情形）
    stale = [e for e in report.rejected if e["reason"] == "stale"]
    stale.sort(key=lambda e: e["version_before"] - e["base_version"], reverse=True)
    for e in stale[:show]:
        print(f"      拒绝样例: {e['bundle_id']} 的 {e['group']} 梯度 "
              f"(base_version={e['base_version']}, 裁决时版本={e['version_before']}, "
              f"滞后 {e['version_before'] - e['base_version']}) → {e['reason']}")
    for e in report.accepted[:2]:
        print(f"      接受样例: {e['bundle_id']} 的 {e['group']} 梯度 "
              f"(base_version={e['base_version']} → 版本 {e['version_after']})")


def main(seed: int = 11, n_batches: int = 60) -> None:
    workload = generate_workload(seed=seed, n_batches=n_batches,
                                 groups=tuple(s.name for s in SPECS))
    print("参数组与最大延迟: " + ", ".join(f"{s.name}≤{s.max_staleness}" for s in SPECS))
    print("必须同时提交的提交组: " + ", ".join(
        "{" + ", ".join(sorted(cg)) + "}" for cg in COMMIT_GROUPS))
    print(f"工作负载: {n_batches} 批样本, 节点 {list(workload.workers)}"
          f"（slow-0 为慢节点，可能在两组参数换代之间返回）")

    journal_dir = tempfile.mkdtemp(prefix="async_train_journal_")
    results: dict[str, Metrics] = {}
    coords: dict[str, Coordinator] = {}
    for policy in (Policy.WAIT_ALL, Policy.DEPENDENCY):
        path = os.path.join(journal_dir, f"{policy.value}.jsonl")
        coord, m = run_policy(policy, workload, journal_path=path)
        results[policy.value] = m
        coords[policy.value] = coord

    _print_table(results, [s.name for s in SPECS])

    print(f"\n== 重启后核对（日志目录 {journal_dir}） ==")
    for policy in (Policy.WAIT_ALL, Policy.DEPENDENCY):
        path = os.path.join(journal_dir, f"{policy.value}.jsonl")
        _print_restart_check(policy.value, coords[policy.value], path)


if __name__ == "__main__":
    main()
