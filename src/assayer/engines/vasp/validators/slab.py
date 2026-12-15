"""VASP 侧的 ``slab_vacuum`` 入口——实现在 :mod:`assayer.engines.validators.slab`。

P5-01 把这条**与引擎无关**的判据移进共享包（QE 的板层同样需要真空门槛），这里
保留 re-export 只为不打断既有 import 路径与测试。新代码请直接 import 共享实现。
"""

from __future__ import annotations

from assayer.engines.validators.slab import DEFAULT_VACUUM_MIN, validate_slab_vacuum

__all__ = ["DEFAULT_VACUUM_MIN", "validate_slab_vacuum"]
