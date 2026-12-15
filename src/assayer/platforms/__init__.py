"""assayer platforms —— 平台适配层（设计文档 §3.5）。

平台 = 调度器（SLURM/PBS/无）+ 传输（SSH/SFTP）+ 远端环境探测。
新增调度器只需实现 :class:`~assayer.platforms.base.PlatformAdapter`
（全局判据 8 / 设计文档 §13）。

依赖方向：``platforms/`` 只允许依赖 ``models/`` 与 ``config/``；
**不得 import ``state/``**（设计文档 §2.1）——持久化由 ``cli/`` 侧的控制器负责。
"""

from __future__ import annotations

from assayer.platforms.base import (
    CommandResult,
    EnvProbe,
    JobHandle,
    PlatformAdapter,
    PlatformError,
    SchedulerState,
    TransferReport,
)
from assayer.platforms.scheduler import SchedulerAdapter

__all__ = [
    "CommandResult",
    "EnvProbe",
    "JobHandle",
    "PlatformAdapter",
    "PlatformError",
    "SchedulerAdapter",
    "SchedulerState",
    "TransferReport",
]
