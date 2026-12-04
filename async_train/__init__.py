"""小型异步训练系统：分组最大延迟 + 提交组原子性 + 可核对的持久化裁决。"""

from .core import (
    Bundle,
    ConfigError,
    Coordinator,
    Decision,
    Gradient,
    GroupDecision,
    GroupSpec,
    Policy,
)
from .journal import Journal, JournalCorruption, replay_and_verify
from .workload import generate_workload
from .experiment import run_policy

__all__ = [
    "Bundle",
    "ConfigError",
    "Coordinator",
    "Decision",
    "Gradient",
    "GroupDecision",
    "GroupSpec",
    "Journal",
    "JournalCorruption",
    "Policy",
    "generate_workload",
    "replay_and_verify",
    "run_policy",
]
