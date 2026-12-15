"""作业状态枚举与合法边（设计文档 §6 状态机）。

**状态机不在 models/**：本模块只放状态集，以及"哪些边合法"的纯函数
（:func:`can_transition` / :func:`is_terminal`）。真正的转移（合法性检查、副作用、
落库）在 :mod:`assayer.state.machine`——它是 ``state/`` 包里的主动控制器；
``state/`` 的其余部分是被动持久层（设计文档 §2.1 推论 3），不反向 import 业务包。
"""

from __future__ import annotations

from enum import Enum


class JobState(str, Enum):
    """作业生命周期状态（设计文档 §6 的完整状态集）。"""

    # 规划前
    CREATED = "CREATED"
    PLANNED = "PLANNED"
    RENDERED = "RENDERED"
    UPLOADED = "UPLOADED"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    # 非终态中间态
    SUSPENDED = "SUSPENDED"
    RESUMING = "RESUMING"
    TO_RETRY = "TO_RETRY"
    RETRY = "RETRY"
    # 终态
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMEOUT = "TIMEOUT"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    UPLOAD_FAILED = "UPLOAD_FAILED"
    QUEUE_TIMEOUT = "QUEUE_TIMEOUT"


TERMINAL_STATES: frozenset[JobState] = frozenset(
    {
        JobState.SUCCEEDED,
        JobState.FAILED,
        JobState.CANCELLED,
        JobState.TIMEOUT,
        JobState.VALIDATION_FAILED,
        JobState.UPLOAD_FAILED,
        JobState.QUEUE_TIMEOUT,
    }
)

#: 允许的转移（设计文档 §6 图）。控制器只能沿这些边走。
ALLOWED_TRANSITIONS: dict[JobState, frozenset[JobState]] = {
    JobState.CREATED: frozenset({JobState.PLANNED, JobState.FAILED}),
    JobState.PLANNED: frozenset({JobState.RENDERED, JobState.FAILED}),
    JobState.RENDERED: frozenset({JobState.UPLOADED, JobState.VALIDATION_FAILED}),
    JobState.UPLOADED: frozenset({JobState.QUEUED, JobState.UPLOAD_FAILED, JobState.RUNNING}),
    JobState.QUEUED: frozenset(
        {JobState.RUNNING, JobState.QUEUE_TIMEOUT, JobState.CANCELLED, JobState.FAILED}
    ),
    JobState.RUNNING: frozenset(
        {
            JobState.SUCCEEDED,
            JobState.FAILED,
            JobState.TIMEOUT,
            JobState.CANCELLED,
            JobState.SUSPENDED,
        }
    ),
    JobState.SUSPENDED: frozenset({JobState.RESUMING, JobState.TO_RETRY, JobState.CANCELLED}),
    JobState.RESUMING: frozenset({JobState.RUNNING, JobState.TO_RETRY, JobState.FAILED}),
    JobState.TO_RETRY: frozenset({JobState.RETRY, JobState.FAILED}),
    JobState.RETRY: frozenset({JobState.QUEUED, JobState.FAILED}),
    JobState.SUCCEEDED: frozenset(),
    JobState.FAILED: frozenset(),
    JobState.CANCELLED: frozenset(),
    JobState.TIMEOUT: frozenset(),
    JobState.VALIDATION_FAILED: frozenset(),
    JobState.UPLOAD_FAILED: frozenset(),
    JobState.QUEUE_TIMEOUT: frozenset(),
}

#: 调度器状态 → 作业状态的映射（P0 只覆盖 SLURM 常用取值）。
#:
#: 注意这张表只是"调度器词汇 → 作业状态"的**提示**，不是转移指令：
#: ``COMPLETED``/``FAILED``/``TIMEOUT``/``NODE_FAIL`` 这类调度器终态一律
#: **延后给三源判定**（设计文档 §6/§8.1），由 ``apply_convergence`` 决定
#: SUCCEEDED/FAILED/SUSPENDED——控制器不得拿映射值抢先落终态（B-4）。
#: ``NODE_FAIL`` 归 SUSPENDED 而不是 TO_RETRY：设计文档 §6 图上没有
#: ``RUNNING → TO_RETRY`` 这条边，节点故障与墙钟耗尽同走"断点续算/重排"
#: 路径（SUSPENDED → RESUMING/TO_RETRY，P2-02）。
SCHEDULER_STATE_MAP: dict[str, JobState] = {
    "PENDING": JobState.QUEUED,
    "CONFIGURING": JobState.QUEUED,
    "REQUEUED": JobState.QUEUED,
    "RESIZING": JobState.QUEUED,
    "RUNNING": JobState.RUNNING,
    "COMPLETING": JobState.RUNNING,
    "COMPLETED": JobState.SUCCEEDED,
    "FAILED": JobState.FAILED,
    "NODE_FAIL": JobState.SUSPENDED,
    "PREEMPTED": JobState.SUSPENDED,
    "SUSPENDED": JobState.SUSPENDED,
    "TIMEOUT": JobState.TIMEOUT,
    "CANCELLED": JobState.CANCELLED,
    "BOOT_FAIL": JobState.FAILED,
    "DEADLINE": JobState.TIMEOUT,
    "OUT_OF_MEMORY": JobState.FAILED,
}

#: 调度器**终态**词汇（SLURM 词表；PBS/LSF 适配器已把自家状态归一到
#: :class:`~assayer.platforms.base.SchedulerState` 的同一套词）。只有这些状态
#: 才值得去拉输出做三源判定；``PENDING``/``RUNNING``/``SUSPENDED``/
#: ``PREEMPTED`` 不在内——作业还可能被拉起/续算，把它们当证据会把"还在跑"
#: 判成终态（B-7）。
SCHEDULER_TERMINAL_STATES: frozenset[str] = frozenset(
    {
        "COMPLETED",
        "CD",
        "FAILED",
        "TIMEOUT",
        # SLURM 的 ``DEADLINE`` 在适配器里已归一到 TIMEOUT，这里保留原词是
        # 为了绕过适配器直传原始 sacct 状态时也不把它当"还在跑"（machine.py
        # 的 SUSPENDED 归因集同样收 DEADLINE）。
        "DEADLINE",
        "CANCELLED",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "BOOT_FAIL",
    }
)


def is_terminal(state: JobState) -> bool:
    """该状态是否终态（终态不再有出边；同态重记由调用方的 ``allow_same`` 决定）。"""
    return state in TERMINAL_STATES


def can_transition(source: JobState, target: JobState) -> bool:
    """``source → target`` 是否是合法边（合法边的唯一真源）。"""
    return target in ALLOWED_TRANSITIONS.get(source, frozenset())


def map_scheduler_state(raw: str) -> JobState | None:
    """把 ``squeue``/``sacct`` 的原始状态字符串映射为作业状态。"""
    return SCHEDULER_STATE_MAP.get(str(raw).strip().upper())
