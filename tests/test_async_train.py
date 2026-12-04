"""异步训练系统的行为测试与重启核对测试。"""
import json

import pytest

from async_train import (
    Bundle,
    ConfigError,
    Coordinator,
    Decision,
    Gradient,
    GroupSpec,
    Journal,
    JournalCorruption,
    Policy,
    generate_workload,
    replay_and_verify,
    run_policy,
)

SPECS = [
    GroupSpec("embed", 3),
    GroupSpec("encoder", 1),
    GroupSpec("decoder", 1),
    GroupSpec("head", 2),
]
CGS = [frozenset({"encoder", "decoder"}), frozenset({"embed"}), frozenset({"head"})]
ALL = ("embed", "encoder", "decoder", "head")


def make_bundle(worker, batch_id, base, groups=ALL):
    return Bundle(
        bundle_id=f"{worker}#b{batch_id}",
        worker=worker,
        batch_id=batch_id,
        gradients=tuple(Gradient(g, base[g], batch_id, 0.1) for g in groups),
    )


def fresh_base(coord):
    return dict(coord.versions)


def dec_of(decisions, group):
    return next(d for d in decisions if d.group == group)


# ---------- 配置 ----------

def test_commit_groups_must_partition():
    with pytest.raises(ConfigError):
        Coordinator(SPECS, [frozenset({"encoder", "decoder"})], Policy.DEPENDENCY)
    with pytest.raises(ConfigError):
        Coordinator(SPECS, [frozenset({"encoder", "nope"}), *CGS[1:]], Policy.DEPENDENCY)


# ---------- 每组独立的最大延迟 ----------

def test_per_group_staleness_boundary():
    coord = Coordinator(SPECS, CGS, Policy.DEPENDENCY)
    coord.submit(make_bundle("w", 1, fresh_base(coord)))  # 全部 v0 -> v1
    # head 允许滞后 2：基于 v0 的梯度在 v1 时仍新鲜；再推进一次到 v2 仍新鲜
    coord.submit(make_bundle("w", 2, fresh_base(coord)))  # 全部 v1 -> v2
    d = coord.submit(make_bundle("slow", 3, {"embed": 2, "encoder": 2,
                                             "decoder": 2, "head": 0}))
    assert dec_of(d, "head").decision is Decision.ACCEPT   # 滞后 2，恰好到界
    # 再推进 head 一次后，同一基准就过期了
    coord.submit(make_bundle("w", 4, fresh_base(coord)))
    d = coord.submit(make_bundle("slow", 5, {"embed": 3, "encoder": 3,
                                             "decoder": 3, "head": 0}))
    assert dec_of(d, "head").decision is Decision.REJECT
    assert dec_of(d, "head").reason == "stale"


# ---------- 慢节点在两组参数换代之间返回 ----------

def test_slow_node_returns_between_generations_dependency():
    coord = Coordinator(SPECS, CGS, Policy.DEPENDENCY)
    coord.submit(make_bundle("w", 1, fresh_base(coord)))  # v0 -> v1
    coord.submit(make_bundle("w", 2, fresh_base(coord)))  # v1 -> v2
    # 慢节点的包基于 v0 计算，此刻才返回：encoder/decoder 已滞后 2（上限 1），
    # embed 滞后 2（上限 3）仍新鲜，head 滞后 2（上限 2）仍新鲜
    d = coord.submit(make_bundle("slow", 3, {g: 0 for g in ALL}))
    assert dec_of(d, "encoder").decision is Decision.REJECT
    assert dec_of(d, "decoder").decision is Decision.REJECT
    assert dec_of(d, "embed").decision is Decision.ACCEPT
    assert dec_of(d, "head").decision is Decision.ACCEPT
    # 只有被接受的组换代
    assert coord.versions == {"embed": 3, "encoder": 2, "decoder": 2, "head": 3}


def test_wait_all_rejects_whole_bundle_in_same_scenario():
    coord = Coordinator(SPECS, CGS, Policy.WAIT_ALL)
    coord.submit(make_bundle("w", 1, fresh_base(coord)))
    coord.submit(make_bundle("w", 2, fresh_base(coord)))
    d = coord.submit(make_bundle("slow", 3, {g: 0 for g in ALL}))
    assert all(x.decision is Decision.REJECT for x in d)
    assert dec_of(d, "embed").reason == "bundle-veto"  # 本身新鲜但被连坐
    assert coord.versions == {"embed": 2, "encoder": 2, "decoder": 2, "head": 2}


# ---------- 提交组原子性：不污染耦合参数 ----------

def test_coupled_groups_commit_atomically():
    # encoder 与 decoder 耦合但延迟上限不同：encoder≤0，decoder≤2
    specs = [GroupSpec("encoder", 0), GroupSpec("decoder", 2)]
    cgs = [frozenset({"encoder", "decoder"})]
    coord = Coordinator(specs, cgs, Policy.DEPENDENCY)
    coord.submit(make_bundle("w", 1, fresh_base(coord), groups=("encoder", "decoder")))
    # 慢节点的包基于 v0：encoder 滞后 1 过期，decoder 滞后 1 仍新鲜，
    # 但 decoder 必须与 encoder 同批提交，单独接受会污染耦合参数 → 连坐拒绝
    d = coord.submit(make_bundle("slow", 2, {"encoder": 0, "decoder": 0},
                                 groups=("encoder", "decoder")))
    assert dec_of(d, "encoder").reason == "stale"
    assert dec_of(d, "decoder").decision is Decision.REJECT
    assert dec_of(d, "decoder").reason == "commit-group-veto"
    assert coord.versions == {"encoder": 1, "decoder": 1}  # 均未推进


def test_incomplete_commit_group_rejected():
    coord = Coordinator(SPECS, CGS, Policy.DEPENDENCY)
    # 包只覆盖 encoder 而缺 decoder：即使新鲜也不能单独提交
    d = coord.submit(make_bundle("w", 1, {"encoder": 0, "embed": 0, "head": 0},
                                 groups=("encoder", "embed", "head")))
    assert dec_of(d, "encoder").decision is Decision.REJECT
    assert dec_of(d, "encoder").reason == "commit-group-incomplete"
    assert dec_of(d, "embed").decision is Decision.ACCEPT
    assert coord.versions["encoder"] == 0


def test_same_batch_enforced():
    coord = Coordinator(SPECS, CGS, Policy.DEPENDENCY)
    bad = Bundle("b", "w", 1, (Gradient("embed", 0, 1), Gradient("head", 0, 2)))
    with pytest.raises(ValueError, match="同一批"):
        coord.submit(bad)


# ---------- 同一套样本上的策略对比 ----------

def test_same_workload_both_policies():
    workload = generate_workload(seed=11, n_batches=60)
    _, mw = run_policy(Policy.WAIT_ALL, workload)
    _, md = run_policy(Policy.DEPENDENCY, workload)
    for m in (mw, md):
        assert m.accepted_gradients + m.rejected_gradients == m.bundles * len(ALL)
        assert m.full_accept_bundles + m.partial_accept_bundles \
            + m.full_reject_bundles == m.bundles
    # wait_all 从不部分接受；dependency 在慢节点场景下应有部分接受
    assert mw.partial_accept_bundles == 0
    assert md.partial_accept_bundles > 0
    # 同一时间线下，按依赖裁决接受的梯度不少于全部等待
    assert md.accepted_gradients >= mw.accepted_gradients


# ---------- 重启后核对 ----------

def test_restart_verification(tmp_path):
    path = str(tmp_path / "j.jsonl")
    workload = generate_workload(seed=3, n_batches=40)
    coord, _ = run_policy(Policy.DEPENDENCY, workload, journal_path=path)
    report = replay_and_verify(path)
    assert report.ok, report.violations
    assert report.versions == coord.versions
    assert report.values == coord.values
    assert report.decision_log == coord.decision_log
    assert len(report.accepted) + len(report.rejected) == 40 * len(ALL)
    # 接受的每条梯度都满足最大延迟约束（回放已逐条核对，这里再抽查语义）
    for e in report.accepted:
        limit = {s.name: s.max_staleness for s in SPECS}[e["group"]]
        assert e["version_before"] - e["base_version"] <= limit


def test_tamper_detection(tmp_path):
    path = tmp_path / "j.jsonl"
    coord = Coordinator(SPECS, CGS, Policy.DEPENDENCY, journal=Journal(str(path)))
    coord.submit(make_bundle("w", 1, fresh_base(coord)))
    coord.close()
    lines = path.read_text(encoding="utf-8").splitlines()
    obj = json.loads(lines[1])
    obj["record"]["items"][0]["decision"] = "reject"  # 篡改一条裁决
    lines[1] = json.dumps(obj, ensure_ascii=False)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = replay_and_verify(str(path))
    assert not report.ok
    assert any("哈希" in v for v in report.violations)


def test_recover_and_continue(tmp_path):
    path = str(tmp_path / "j.jsonl")
    workload = generate_workload(seed=5, n_batches=20)
    coord, _ = run_policy(Policy.DEPENDENCY, workload, journal_path=path)
    # 重启：只凭日志恢复，然后继续接受新梯度
    restored, report = Coordinator.recover(path)
    assert report.ok
    assert restored.versions == coord.versions
    d = restored.submit(make_bundle("w", 100, fresh_base(restored)))
    assert all(x.decision is Decision.ACCEPT for x in d)
    restored.close()
    # 恢复后继续写的日志仍能通过完整核对
    report2 = replay_and_verify(path)
    assert report2.ok, report2.violations
    assert report2.versions == restored.versions
