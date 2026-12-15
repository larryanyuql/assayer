"""assayer selector —— L1 选择核心（设计文档 §3.2.2，任务 P1-02…P1-06）。

三段式：**约束求解 + 加权打分 + 冲突解释**，不是一堆 if-else。

::

    filter.py       Step 1 硬约束过滤（淘汰也留原因）
    closure.py      Step 2 依赖闭包（拓扑排序 / 环 / 缺失前置）
    parameters.py   Step 3 参数解析（用户 > modifiers > 平台 > 引擎默认）
    resources.py    资源估算与 platform_fit（Step 1 与 Step 4 共用同一份估算）
    score.py        Step 4 加权打分（权重来自 config/scoring.yaml）
    explain.py      Step 5 校验与解释（置信度 / 对比表 / 拒绝静默选择）
    selector.py     把上面五步接成一条流水线（:class:`Selector`）

**依赖方向**（设计文档 §2.1）：``selector/`` 只允许依赖 ``models/`` ``registry/``
``config/``，**不得**依赖 ``planner/`` 及其下层。参数解析与资源估算的**实现**放在这里
（而不是 ``planner/``）正是为了守住这条：打分器必须看到已解析的参数才能判断方法是否匹配，
而 ``planner/resolve.py`` 与 ``planner/resources.py`` 只做转发。

**物理知识不在这里**：泛函名、元素表、U 值、展宽方式一律来自 ``recipes/*.yaml`` 与
``config/*.yaml``；本包只实现"怎么比、怎么算、怎么解释"。
"""

from __future__ import annotations

from assayer.selector.closure import (
    ClosureNode,
    ClosurePolicyName,
    ClosureResult,
    DependencyCycleError,
    MissingPrerequisiteError,
    resolve_closure,
    topological_order,
)
from assayer.selector.explain import (
    SELECT_HINT,
    CandidateView,
    DecisionStatus,
    Explanation,
    SelectionDecision,
    build_candidate_views,
    decide,
    explain_selection,
)
from assayer.selector.filter import (
    RULE_APPLICABILITY,
    RULE_COVERAGE,
    RULE_PREREQUISITE,
    RULE_RESOURCE,
    FilterOutcome,
    FilterResult,
    FilterStatus,
    filter_candidates,
    filter_one,
)
from assayer.selector.parameters import (
    ResolutionTrace,
    ResolvedParameters,
    resolve_parameters,
    resolve_step_parameters,
    resolve_trace,
)
from assayer.selector.resources import (
    PlatformFit,
    ResourceEstimate,
    estimate_resources,
    platform_fit,
)
from assayer.selector.score import (
    ScoreBreakdown,
    ScoringConfig,
    accuracy_alignment,
    confidence_of,
    method_fitness,
    recipe_coverage,
    score_recipe,
    scoring_config_from_mapping,
)
from assayer.selector.selector import (
    ChosenBy,
    ParameterResolverLike,
    Selection,
    Selector,
    score_many,
)

__all__ = [
    "RULE_APPLICABILITY",
    "RULE_COVERAGE",
    "RULE_PREREQUISITE",
    "RULE_RESOURCE",
    "SELECT_HINT",
    "CandidateView",
    "ChosenBy",
    "ClosureNode",
    "ClosurePolicyName",
    "ClosureResult",
    "DecisionStatus",
    "DependencyCycleError",
    "Explanation",
    "FilterOutcome",
    "FilterResult",
    "FilterStatus",
    "MissingPrerequisiteError",
    "ParameterResolverLike",
    "PlatformFit",
    "ResolutionTrace",
    "ResolvedParameters",
    "ResourceEstimate",
    "ScoreBreakdown",
    "ScoringConfig",
    "Selection",
    "SelectionDecision",
    "Selector",
    "accuracy_alignment",
    "build_candidate_views",
    "confidence_of",
    "decide",
    "estimate_resources",
    "explain_selection",
    "filter_candidates",
    "filter_one",
    "method_fitness",
    "platform_fit",
    "recipe_coverage",
    "resolve_closure",
    "resolve_parameters",
    "resolve_step_parameters",
    "resolve_trace",
    "score_many",
    "score_recipe",
    "scoring_config_from_mapping",
    "topological_order",
]
