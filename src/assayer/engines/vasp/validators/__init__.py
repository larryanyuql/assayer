"""物理校验器（设计文档 §3.4 表）。

每个校验器都是**纯函数**：``(context) -> list[Diagnostic]``，只读不改。
把校验器与引擎分开（而不是塞进渲染逻辑）是为了让"拦截科研事故"这件事
可以被单独测试、单独审计——设计文档 §3.4：「每条校验器都有对应正/反用例」。

P1-07 起是完整集（``engines/vasp/adapter.py::VALIDATORS`` 里按固定顺序挂载）：

==============================  ==========================================
``functional_potential_match``  泛函 vs 赝势家族（GW 版赝势）
``ldau_sanity``                 +U 的元素顺序/通道/金属误用
``magnetic_init_consistency``   磁序 vs ISPIN vs MAGMOM
``encut_sufficiency``           ENCUT ≥ ENMAX（体积弛豫要 1.3×）
``kpoint_density``              k 网格实际密度
``slab_vacuum``                 板层真空层与偶极修正
``cost_guard``                  单作业机时越界
==============================  ==========================================

**为什么顺序固定**：``must=True`` 的快速预检会在第一条 error 上提前返回，
所以"根本性错配"（泛函/赝势、+U、磁初始化）排在"数值充裕度"与"几何/成本"之前，
报出来的永远是最该先修的那条。
"""

from __future__ import annotations

from typing import Any, Protocol

from assayer.engines.base import ValidationContext
from assayer.models.plan import Diagnostic


class ValidatorCallable(Protocol):
    """校验器签名。``must=True`` 时只跑"必须通过"的那一档（快速预检）。"""

    def __call__(self, context: ValidationContext) -> list[Diagnostic]: ...


def _incar_value(parameters: dict[str, Any], name: str) -> Any:
    for key, value in parameters.items():
        if key.upper() == name.upper():
            return value
    return None


__all__ = ["ValidatorCallable"]
