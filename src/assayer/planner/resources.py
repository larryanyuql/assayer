"""**转发模块**：资源估算实现已迁到 :mod:`assayer.selector.resources`。

为什么迁走：``selector/score.py`` 的 ``platform_fit`` 因子需要"配方需求 vs 平台资源"
这同一份估算（判"装不装得下"），把它留在 ``planner/`` 会让选择器反向依赖规划器
（违反设计文档 §2.1）。新代码请直接 import :mod:`assayer.selector.resources`。
"""

from __future__ import annotations

from assayer.selector.resources import (
    KNOWN_PROFILE_KEYS,
    PlatformFit,
    ResourceEstimate,
    estimate_resources,
    platform_fit,
)

__all__ = [
    "KNOWN_PROFILE_KEYS",
    "PlatformFit",
    "ResourceEstimate",
    "estimate_resources",
    "platform_fit",
]
