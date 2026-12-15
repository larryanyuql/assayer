"""选择核心入口：约束求解 + 加权打分 + 冲突解释（设计文档 §3.2.2）。

``Selector.select()`` 的实际顺序（**闭包在打分之后**，因为它要用胜者）：

::

    filter_candidates            硬约束过滤（淘汰也留原因）
        ↓
    每个未淘汰候选：resolve_step_parameters → platform_fit → score_recipe
                                 （合并优先级：用户 > modifiers > 配方模板 >
                                 平台偏好；``auto`` 再由引擎解析）
        ↓
    定 leader（显式指定 / 唯一候选 / 与第二名差距够大）
        ↓
    resolve_closure              依赖闭包（拓扑 / 环 / 缺前置；只在有唯一
                                  leader 时展开）
        ↓
    explain_selection            校验与解释（置信度 / 对比表 / 拒绝静默选择）

打分依赖已解析参数（ENCUT 够不够、k 网格够不够密），所以参数解析发生在打分
**之前**、且是**逐候选**做的；闭包反过来依赖打分选出的 leader。

**本模块不替用户做决定**：决策档位为 ``ambiguous`` / ``low_confidence`` 时
``Selection.requires_explicit_selection`` 为真，调用方（``planner``）必须报错要求
``--select``，不得自己挑一个。
"""

from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from assayer.models.calc import CalcSpec
from assayer.models.material import MaterialSpec
from assayer.models.plan import Diagnostic, Severity
from assayer.models.platform import PlatformSpec
from assayer.registry.registry import RecipeRegistry
from assayer.registry.schema import EngineStep, Recipe
from assayer.selector.closure import (
    ClosurePolicyName,
    ClosureResult,
    resolve_closure,
)
from assayer.selector.explain import (
    Explanation,
    SelectionDecision,
    explain_selection,
)
from assayer.selector.filter import FilterResult, filter_candidates
from assayer.selector.parameters import (
    EngineParameterResolver,
    ResolvedParameters,
    resolve_step_parameters,
)
from assayer.selector.resources import PlatformFit, platform_fit
from assayer.selector.score import (
    ScoreBreakdown,
    ScoringConfig,
    confidence_of,
    score_recipe,
    scoring_config_from_mapping,
)

#: ``requested_recipe`` 的来源：用户显式指定 / 打分选中 / 自动补齐的前置
ChosenBy = Literal["user", "score", "closure"]


class ParameterResolverLike(EngineParameterResolver, Protocol):
    """选择器需要的引擎能力：解析 ``auto`` + 报出二进制版本。

    与 ``planner.EngineAdapterLike`` 同源，但只声明选择器真正用到的部分。
    """

    def engine_binary_version(self) -> str | None: ...


class Selection(BaseModel):
    """一次选择的完整结果。"""

    model_config = ConfigDict(extra="forbid")

    material_fingerprint: str
    calculation_type: str
    requested_recipe: str | None = Field(
        default=None, description="用户 --select 指定的配方（若有）"
    )
    chosen_by: ChosenBy = "score"
    requires_explicit_selection: bool = False
    decision: SelectionDecision
    explanation: Explanation
    filter_result: FilterResult
    closure: ClosureResult
    scores: list[ScoreBreakdown] = Field(default_factory=list)
    resolved_by_recipe: dict[str, dict[str, Any]] = Field(
        default_factory=dict, description="配方 id → 首个步骤的已解析参数（含引擎 auto 解析）"
    )
    resolved_traces: dict[str, dict[str, Any]] = Field(
        default_factory=dict, description="配方 id → 参数解析轨迹（JSON 形式）"
    )
    platform_fits: dict[str, PlatformFit] = Field(default_factory=dict)

    @property
    def chosen(self) -> str | None:
        return self.requested_recipe if self.chosen_by == "user" else self.decision.chosen_recipe_id

    @property
    def diagnostics(self) -> list[Diagnostic]:
        """选择期的诊断（阻断项只有"必须显式指定"这一条）。"""
        items: list[Diagnostic] = []
        if self.requires_explicit_selection:
            items.append(
                Diagnostic(
                    code="selection_ambiguous"
                    if self.decision.status == "ambiguous"
                    else "selection_low_confidence",
                    severity=Severity.ERROR,
                    message=self.decision.conclusion,
                    hint=self.decision.hint,
                    context={"calculation_type": self.calculation_type},
                )
            )
        for item in self.closure.diagnostics:
            items.append(
                Diagnostic(
                    code=str(item.get("code", "closure")),
                    severity=Severity.INFO,
                    message=str(item.get("message", "")),
                    context={"recipe": item.get("recipe")},
                )
            )
        return items


class Selector:
    """L1 选择核心。无状态：可复用，也可每次新建。"""

    def __init__(
        self,
        registry: RecipeRegistry,
        platform: PlatformSpec,
        *,
        engine: ParameterResolverLike,
        scoring: ScoringConfig | dict[str, Any] | None = None,
        closure_policy: ClosurePolicyName = "auto",
    ) -> None:
        self.registry = registry
        self.platform = platform
        self.engine = engine
        self.config = (
            scoring
            if isinstance(scoring, ScoringConfig)
            else scoring_config_from_mapping(scoring or {})
        )
        self.closure_policy = closure_policy

    # ------------------------------------------------------------------ 主流程

    def select(
        self,
        *,
        material: MaterialSpec,
        calc: CalcSpec,
        requested_recipe: str | None = None,
    ) -> Selection:
        """对该计算类型做完整选择。``requested_recipe`` 非空时只校验并锁定该配方。"""
        explicit = requested_recipe or calc.policy.select_recipe
        filter_result = filter_candidates(
            self.registry,
            material=material,
            calc=calc,
            platform=self.platform,
            engine=self.engine.name,
            recipe_ids=[explicit] if explicit else None,
        )

        scores: list[ScoreBreakdown] = []
        fits: dict[str, PlatformFit] = {}
        resolved_by_recipe: dict[str, dict[str, Any]] = {}
        traces: dict[str, dict[str, Any]] = {}
        method_of: dict[str, str | None] = {}
        functional_of: dict[str, str | None] = {}
        version_of: dict[str, str] = {}

        candidates = [o for o in filter_result.outcomes if not o.rejected]
        for outcome in candidates:
            recipe = self.registry.get(outcome.recipe_id)
            version_of[recipe.id] = recipe.version
            method_of[recipe.id] = recipe.method
            step = recipe.engine_recipe(self.engine.name).steps[0]
            functional_of[recipe.id] = (
                recipe.engines[self.engine.name].functional
                if self.engine.name in recipe.engines
                else None
            )
            resolved = resolve_step_parameters(
                recipe,
                step,
                engine=self.engine.name,
                material=material,
                calc=calc,
                platform=self.platform,
                resolver=self.engine,
            )
            resolved_by_recipe[recipe.id] = resolved.flattened()
            traces[recipe.id] = resolved.trace.model_dump(mode="json")
            fit = self._platform_fit(recipe, step, material, resolved)
            fits[recipe.id] = fit
            scores.append(
                score_recipe(
                    recipe,
                    material=material,
                    calc=calc,
                    platform=self.platform,
                    config=self.config,
                    filter_outcome=outcome,
                    fit=fit,
                    resolved=resolved,
                    total_prerequisites=list(recipe.prerequisite_recipes())
                    + list(recipe.applicability.requires_prerequisite),
                    engine=self.engine.name,
                )
            )

        # 闭包：只在"有唯一胜者"时才展开——歧义场景不许凭空加机时预算
        # （用户还没确认选谁，就把前置作业塞进计划，等于替他做了决定）
        leader = None
        if explicit or len(candidates) == 1:
            leader = explicit or candidates[0].recipe_id
        elif scores:
            ordered = sorted(scores, key=lambda s: s.total, reverse=True)
            if len(ordered) > 1 and _is_clear_winner(ordered[0], ordered[1], self.config):
                leader = ordered[0].recipe_id
        closure = self._closure(
            [leader] if leader else [],
            material=material,
            calc=calc,
        )

        explanation = explain_selection(
            filter_result=filter_result,
            scores=scores,
            config=self.config,
            closure=closure,
            method_of=method_of,
            functional_of=functional_of,
            version_of=version_of,
            forced_recipe_id=explicit,
            modifier_traces=[
                {
                    "recipe": recipe_id,
                    "modifiers": [
                        {
                            "when": m.get("when"),
                            "set": m.get("set"),
                            "reason": m.get("reason"),
                            "applied": m.get("applied"),
                        }
                        for m in (traces[recipe_id].get("modifiers") or [])
                    ],
                }
                for recipe_id in sorted(traces)
            ],
            notes=[
                f"打分权重来自 config/scoring.yaml（version {self.config.version}）",
                f"闭包策略：{self.closure_policy}",
            ],
        )
        decision = explanation.decision
        if explicit:
            chosen_by: ChosenBy = "user"
        elif decision.chosen_recipe_id is None:
            chosen_by = "closure"
        else:
            chosen_by = "score"
        return Selection(
            material_fingerprint=material.fingerprint(),
            calculation_type=calc.calculation_type,
            requested_recipe=explicit,
            chosen_by=chosen_by,
            requires_explicit_selection=decision.requires_explicit_selection,
            decision=decision,
            explanation=explanation,
            filter_result=filter_result,
            closure=closure,
            scores=scores,
            resolved_by_recipe=resolved_by_recipe,
            resolved_traces=traces,
            platform_fits=fits,
        )

    # ------------------------------------------------------------------ 内部

    def _platform_fit(
        self,
        recipe: Recipe,
        step: EngineStep,
        material: MaterialSpec,
        resolved: ResolvedParameters,
    ) -> PlatformFit:
        """打分用的适配度：与 ``filter.py`` 同一套硬需求口径（否则两处会得出相反结论）。"""
        return platform_fit(
            recipe,
            step,
            platform=self.platform,
            num_sites=material.num_sites,
            required_cores=_as_int(recipe.resource_profile.get("cores_min")),
            license_tokens=_as_int(recipe.resource_profile.get("license_tokens")),
        )

    def _closure(
        self,
        recipe_ids: list[str],
        *,
        material: MaterialSpec,
        calc: CalcSpec,
    ) -> ClosureResult:
        if not recipe_ids:
            return ClosureResult(nodes=[], policy=self.closure_policy)
        return resolve_closure(
            recipe_ids,
            registry=self.registry,
            policy=self.closure_policy,
            requested_types={calc.calculation_type: recipe_ids[0]},
        )


def score_many(
    registry: RecipeRegistry,
    *,
    material: MaterialSpec,
    calc: CalcSpec,
    platform: PlatformSpec,
    engine: ParameterResolverLike,
    scoring: ScoringConfig | dict[str, Any] | None = None,
) -> list[ScoreBreakdown]:
    """跑一次完整选择、**只返回打分**（``recipes list --score`` 与测试用）。

    "只打分"说的是**返回值**只含 ``ScoreBreakdown``，不是"轻量打分路径"：
    内部照走 ``Selector.select()``（过滤、逐候选解析参数、定 leader、展开闭包、
    生成解释全做），只是把结论丢在返回值之外。所以它会付出完整选择的成本；
    选择不确定时也不在这里抛错（要不要报错由 ``planner`` 按
    ``requires_explicit_selection`` 决定）。
    """
    return (
        Selector(registry, platform, engine=engine, scoring=scoring)
        .select(material=material, calc=calc)
        .scores
    )


def _is_clear_winner(best: ScoreBreakdown, second: ScoreBreakdown, config: ScoringConfig) -> bool:
    """按与 :func:`assayer.selector.explain.decide` **同一套阈值**判断是否有唯一胜者。

    两处必须一致：否则会出现"报告说分歧、计划却已经展开了一个配方的闭包"。
    置信度直接复用 :func:`~assayer.selector.score.confidence_of`，不另写一份公式。
    """
    confidence = confidence_of([best.total, second.total], config)
    if confidence < config.decision.confidence_threshold:
        return False
    return (best.total - second.total) >= config.decision.top_gap_threshold


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


__all__ = [
    "ChosenBy",
    "ParameterResolverLike",
    "Selection",
    "Selector",
    "score_many",
]
