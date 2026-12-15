"""硬约束过滤：把"根本不能算"的候选淘汰掉，并**逐条记录淘汰原因**（设计文档 §3.2.2 Step 1）。

这是选择器的第一步，也是"拒绝静默选择"的第一道保障：淘汰不是把候选悄悄删掉，
而是产出 :class:`~assayer.models.plan.RecipeScore`（``rejected=True`` +
``rejection_reasons``），解释报告会把它们连同原因一起打印出来——用户能看见
"为什么这个配方没被选中"（任务 P1-02 的判据）。

三类硬约束，与设计文档 Step 1 逐条对应：

1. **适用范围**：``calculation_type`` / 维度 / 金属性 / 磁序 / 元素 / 位点数 /
   ``excludes`` / ``conditions`` —— 判定复用 :meth:`RecipeRegistry.explain_exclusion`，
   保证"注册表发现"与"选择器过滤"用的是同一套规则（只有一处实现）。
2. **提供性质**：用户点名要的性质必须在 ``provides`` 里。
3. **平台资源**：核数/内存/墙钟/许可证装不下 → 淘汰（设计文档 Step 1 最后一条）。

本模块是**纯函数式**的：不修改传入对象，只返回结果。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from assayer.models.calc import CalcSpec
from assayer.models.material import MaterialSpec
from assayer.models.plan import RecipeScore
from assayer.models.platform import PlatformSpec
from assayer.registry.registry import RecipeRegistry
from assayer.registry.schema import Recipe
from assayer.selector.resources import PlatformFit, platform_fit

#: 淘汰规则标识（稳定，供解释报告与测试断言）
RULE_APPLICABILITY = "applicability"
RULE_COVERAGE = "property_coverage"
RULE_RESOURCE = "platform_resource"
RULE_PREREQUISITE = "prerequisite_unavailable"

FilterStatus = Literal["hit", "rejected"]


class FilterOutcome(BaseModel):
    """一个候选配方的过滤结果（命中或淘汰 + 可审查的依据）。"""

    model_config = ConfigDict(extra="forbid")

    recipe_id: str
    status: FilterStatus
    reasons: list[str] = Field(default_factory=list, description="淘汰原因（命中时为空）")
    details: list[dict[str, Any]] = Field(
        default_factory=list, description="结构化依据：{rule, field, expected, actual}"
    )
    estimated_core_hours: float | None = None
    platform_risks: list[str] = Field(default_factory=list)

    @property
    def rejected(self) -> bool:
        return self.status == "rejected"

    @property
    def rules(self) -> list[str]:
        return sorted({str(d.get("rule")) for d in self.details})


class FilterResult(BaseModel):
    """一次硬约束过滤的完整结果。"""

    model_config = ConfigDict(extra="forbid")

    outcomes: list[FilterOutcome] = Field(default_factory=list)
    calculation_type: str | None = None
    engine: str | None = None

    @property
    def hits(self) -> list[FilterOutcome]:
        return [o for o in self.outcomes if o.status == "hit"]

    @property
    def rejected(self) -> list[FilterOutcome]:
        return [o for o in self.outcomes if o.status == "rejected"]

    def outcome(self, recipe_id: str) -> FilterOutcome:
        for item in self.outcomes:
            if item.recipe_id == recipe_id:
                return item
        raise KeyError(f"过滤结果里没有配方 {recipe_id!r}")

    def scores(self) -> list[RecipeScore]:
        """转成解释报告用的打分明细（淘汰者带 ``rejection_reasons``）。"""
        return [
            RecipeScore(
                recipe_id=o.recipe_id,
                recipe_version="",
                total=0.0,
                rejected=o.rejected,
                rejection_reasons=list(o.reasons),
                estimated_core_hours=o.estimated_core_hours,
                risks=list(o.platform_risks),
            )
            for o in self.outcomes
        ]


def filter_candidates(
    registry: RecipeRegistry,
    *,
    material: MaterialSpec,
    calc: CalcSpec,
    platform: PlatformSpec,
    engine: str,
    recipe_ids: list[str] | None = None,
) -> FilterResult:
    """对该计算类型的所有候选（或指定子集）跑一遍硬约束。

    ``recipe_ids`` 给定时只过滤这些 id（``--select`` 只校验指定配方时用）。
    """
    if recipe_ids is None:
        candidates = registry.filter_by_type(calc.calculation_type)
    else:
        candidates = [r for r in registry.all() if r.id in set(recipe_ids)]

    outcomes: list[FilterOutcome] = []
    for recipe in candidates:
        outcomes.append(
            filter_one(
                registry,
                recipe,
                material=material,
                calc=calc,
                platform=platform,
                engine=engine,
            )
        )
    return FilterResult(outcomes=outcomes, calculation_type=calc.calculation_type, engine=engine)


def filter_one(
    registry: RecipeRegistry,
    recipe: Recipe,
    *,
    material: MaterialSpec,
    calc: CalcSpec,
    platform: PlatformSpec,
    engine: str,
) -> FilterOutcome:
    """单个配方过一遍硬约束。"""
    details: list[dict[str, Any]] = []
    reasons: list[str] = []

    # ── 1. 适用范围（与 registry 的发现用同一实现）──
    for item in registry.explain_exclusion(recipe, material, engine=engine):
        rule = str(item.get("rule") or RULE_APPLICABILITY)
        details.append({**item, "rule": rule})
        reasons.append(_render_reason(item))

    # ── 2. 提供性质：点名要的性质必须真的产出 ──
    requested = [p for p in calc.requested_properties if p]
    if requested:
        missing = sorted(set(requested) - set(recipe.provides))
        if missing:
            details.append(
                {
                    "rule": RULE_COVERAGE,
                    "field": "provides",
                    "expected": requested,
                    "actual": sorted(recipe.provides),
                }
            )
            reasons.append(f"配方不提供请求的性质 {missing}（它提供 {sorted(recipe.provides)}）")

    # ── 3. 前置配方必须在注册表里能解析（缺失前置不静默补齐）──
    for prerequisite in recipe.applicability.requires_prerequisite:
        if prerequisite == recipe.id:
            details.append(
                {
                    "rule": RULE_PREREQUISITE,
                    "field": "applicability.requires_prerequisite",
                    "expected": "另一个配方",
                    "actual": prerequisite,
                }
            )
            reasons.append(f"配方把 {prerequisite!r} 声明为自己的前置：自环无法展开")
        elif prerequisite not in registry:
            details.append(
                {
                    "rule": RULE_PREREQUISITE,
                    "field": "applicability.requires_prerequisite",
                    "expected": prerequisite,
                    "actual": "注册表里不存在",
                }
            )
            reasons.append(f"前置配方 {prerequisite!r} 不在注册表里，无法展开依赖闭包")

    # ── 4. 平台资源 ──
    # 注意：这里**只**检查硬需求（cores_min / memory_gb_required / min_walltime_hours /
    # license_tokens）。``memory_gb_per_node`` 是资源假设而非需求，超出平台只产生
    # 告警（见 ``selector/resources.py::platform_fit`` 的两条语义说明）。
    if engine not in recipe.engines:
        # 引擎不支持时不再往下算资源画像：``engine_recipe`` 会抛 KeyError，
        # 而这属于"已被上面的适用范围规则淘汰"，不该变成异常
        fit: PlatformFit | None = None
    else:
        fit = platform_fit(
            recipe,
            recipe.engine_recipe(engine).steps[0],
            platform=platform,
            num_sites=material.num_sites,
            required_cores=_declared_int(recipe.resource_profile.get("cores_min")),
            license_tokens=_declared_int(recipe.resource_profile.get("license_tokens")),
        )
    fatal = fit is not None and not (
        fit.fits_cores and fit.fits_memory and fit.fits_walltime and fit.fits_license
    )
    for risk in fit.risks if fit is not None else []:
        details.append(
            {
                "rule": RULE_RESOURCE,
                "field": "resource_profile",
                "expected": "平台资源装得下",
                "actual": risk,
            }
        )
    if fatal and fit is not None:
        reasons.extend(fit.risks)

    status: FilterStatus = "rejected" if reasons else "hit"
    return FilterOutcome(
        recipe_id=recipe.id,
        status=status,
        reasons=reasons,
        details=details,
        estimated_core_hours=(
            fit.estimate.estimated_core_hours
            if fit is not None and fit.estimate is not None
            else None
        ),
        platform_risks=[] if fit is None or fatal else list(fit.risks),
    )


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def _render_reason(item: dict[str, Any]) -> str:
    return f"{item.get('field')}: 期望 {item.get('expected')}，实际 {item.get('actual')}"


def _declared_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


__all__ = [
    "RULE_APPLICABILITY",
    "RULE_COVERAGE",
    "RULE_PREREQUISITE",
    "RULE_RESOURCE",
    "FilterOutcome",
    "FilterResult",
    "FilterStatus",
    "filter_candidates",
    "filter_one",
]
