"""VASP 侧的 ``cost_guard`` 入口——实现在 :mod:`assayer.engines.validators.cost`。

P5-01 把这条**与引擎无关**的判据移进共享包（QE 也要用同一份实现），这里保留
re-export 只为不打断既有 import 路径与测试（``from assayer.engines.vasp.validators.cost
import validate_cost_guard`` 照旧可用）。新代码请直接 import 共享实现。
"""

from __future__ import annotations

from assayer.engines.validators.cost import validate_cost_guard

__all__ = ["validate_cost_guard"]
