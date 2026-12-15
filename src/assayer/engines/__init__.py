"""assayer engines —— 引擎适配层（设计文档 §3.4）。

新增引擎（QE/CP2K）只需实现 :class:`~assayer.engines.base.EngineAdapter` 并注册，
不改 ``selector/`` ``planner/`` ``state/``（全局判据 8 / 设计文档 §13）。
"""

from __future__ import annotations

from assayer.engines.base import (
    EngineAdapter,
    RenderOutput,
    ValidationContext,
)

__all__ = [
    "EngineAdapter",
    "RenderOutput",
    "ValidationContext",
]
