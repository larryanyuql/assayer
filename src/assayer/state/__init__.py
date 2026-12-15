"""assayer state —— 状态机 + SQLite + 内容寻址缓存（设计文档 §3.6、§6、§10.1）。

**被动持久层**：只提供 save/load/query 与状态转移的合法性检查，
不反向 import ``selector/`` ``planner/`` ``engines/`` ``platforms/`` ``cli/``
（设计文档 §2.1 推论 3，由 import-linter 契约保证）。

架构判据的运行时守卫在 :mod:`assayer.state.guards`：
``converged=false`` 不写结果库、提交不得绕过 ``plan()``。
"""

from __future__ import annotations

from assayer.state.cache import CacheEntry, ResultCache, cache_key_for_payload
from assayer.state.guards import (
    ConvergenceGuardError,
    PlanGuardError,
    require_converged,
    require_planned,
)
from assayer.state.machine import (
    IllegalTransitionError,
    JobStateMachine,
    TransitionResult,
    resume_from_store,
)
from assayer.state.store import (
    SCHEMA_VERSION,
    JobStore,
    ResultNotCacheableError,
)

__all__ = [
    "SCHEMA_VERSION",
    "CacheEntry",
    "ConvergenceGuardError",
    "IllegalTransitionError",
    "JobStateMachine",
    "JobStore",
    "PlanGuardError",
    "ResultCache",
    "ResultNotCacheableError",
    "TransitionResult",
    "cache_key_for_payload",
    "require_converged",
    "require_planned",
    "resume_from_store",
]
