"""**转发模块**：参数解析实现已迁到 :mod:`assayer.selector.parameters`。

为什么迁走：参数解析是选择器的第 3 步（设计文档 §3.2.2），而打分器必须看到
"已解析的参数"（泛函/+U/ENCUT/k 网格）才能判断方法是否与材料匹配。留在
``planner/`` 会让 ``selector/`` 反向 import（违反设计文档 §2.1 的依赖方向）。

本模块保留**同名同签名**的再导出，既有的 ``from assayer.planner.resolve import ...``
与 ``assayer.planner`` 聚合导出都不受影响。新代码请直接 import
:mod:`assayer.selector.parameters`。
"""

from __future__ import annotations

from assayer.selector.parameters import (
    AUTO_VALUES,
    EngineParameterResolver,
    ResolutionTrace,
    ResolvedParameters,
    applicable_modifiers,
    modifier_reasons,
    platform_preference_parameters,
    resolve_parameters,
    resolve_step_parameters,
    resolve_trace,
    user_policy_parameters,
)

__all__ = [
    "AUTO_VALUES",
    "EngineParameterResolver",
    "ResolutionTrace",
    "ResolvedParameters",
    "applicable_modifiers",
    "modifier_reasons",
    "platform_preference_parameters",
    "resolve_parameters",
    "resolve_step_parameters",
    "resolve_trace",
    "user_policy_parameters",
]
