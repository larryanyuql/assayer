"""引擎**共享**的物理校验器（跨引擎复用同一份实现）。

本包有三个不依赖 VASP 专属事实的校验器：``cost_guard``（机时越界）、
``kpoint_density``（k 点密度）、``slab_vacuum``（板层真空）；VASP 与 QE 两个引擎
都直接挂载它们。本 ``__init__`` 只保留历史的 ``cost_guard`` 入口，另两个请从
各自模块 import。

放在这里而不是引擎子包的理由：同一套判据若两个引擎各写一份，迟早会分叉，
而"某一边少查了一条"不会有任何报错。VASP 专属的校验器（泛函-赝势、+U、
磁初始化、ENCUT）在 ``engines/vasp/validators/``。
"""

from __future__ import annotations

from assayer.engines.validators.cost import validate_cost_guard

__all__ = ["validate_cost_guard"]
