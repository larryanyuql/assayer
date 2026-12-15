"""assayer planner —— 执行规划层（设计文档 §3.3）。

职责边界（很重要）：planner **只做编排与算术**——拓扑排序、资源估算、
成本核算、内容指纹、参数优先级合成。它不知道 INCAR/KPOINTS 的写法，
也不 import ``engines/`` / ``platforms/``（设计文档 §2.1 硬约束，由
``import-linter`` 契约「planner 不能依赖 engines/platforms/state/analysis/cli」保证）。

产品渲染的"骨架"（section 结构 + 已解析参数）由**引擎**产出
（``EngineAdapter.build_render_document``，P5-01 起），结构定义在
:mod:`assayer.models.render_doc`；planner 只把它塞进
:class:`assayer.models.PlanStep` 的 ``extra["render_doc"]``。把骨架变成具体文件文本
仍是 ``engines/`` 的事，接线在 ``cli/``（唯一组合根）。
"""

from __future__ import annotations

from assayer.planner.dag import (
    DependencyCycleError,
    MissingPrerequisiteError,
    StepNode,
    build_step_graph,
    resolve_recipe_closure,
    topological_stages,
)
from assayer.planner.fingerprint import plan_fingerprint, step_cache_key
from assayer.planner.plan import (
    EngineAdapterLike,
    Planner,
    PlatformAdapterLike,
    plan_for_material,
)
from assayer.planner.render import (
    RENDER_DOC_SCHEMA,
    FileDocument,
    FileSection,
    RenderDocument,
    SectionKind,
)
from assayer.planner.resolve import (
    ResolutionTrace,
    ResolvedParameters,
    applicable_modifiers,
    platform_preference_parameters,
    resolve_parameters,
    resolve_trace,
    user_policy_parameters,
)
from assayer.planner.resources import ResourceEstimate, estimate_resources

__all__ = [
    "RENDER_DOC_SCHEMA",
    "DependencyCycleError",
    "EngineAdapterLike",
    "FileDocument",
    "FileSection",
    "MissingPrerequisiteError",
    "Planner",
    "PlatformAdapterLike",
    "RenderDocument",
    "ResolutionTrace",
    "ResolvedParameters",
    "ResourceEstimate",
    "SectionKind",
    "StepNode",
    "applicable_modifiers",
    "build_step_graph",
    "estimate_resources",
    "plan_fingerprint",
    "plan_for_material",
    "platform_preference_parameters",
    "resolve_parameters",
    "resolve_recipe_closure",
    "resolve_trace",
    "step_cache_key",
    "topological_stages",
    "user_policy_parameters",
]
