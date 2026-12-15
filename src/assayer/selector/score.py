"""加权打分（设计文档 §3.2.2 Step 4，任务 P1-05）。

**权重一律来自 ``config/scoring.yaml``**，本模块只提供"因子怎么算"。这条纪律
（全局判据 1 的同类要求）让课题组可以按自己的习惯调参而不改代码，也让打分可复现：
同一输入 → 同一分数，无随机、无时间依赖。

七项因子 + 四项惩罚，与设计文档 §3.2.2 的 ``score()`` 骨架逐条对应：

======  ==========================================================
因子     含义（每个都归一化到 [0, 1]，再乘权重）
======  ==========================================================
method_fitness    泛函阶梯与材料特征是否匹配（**主导项**）
recipe_coverage   目标性质覆盖度
accuracy_alignment  fast|balanced|accurate 与配方精度对齐
platform_fit      内存/并行/墙钟/许可证装不装得下
cache_reuse       已缓存的前置作业比例（P2-01 起才有真实值）
preference_match  课题组偏好（平台 preferences.default_functional）
======  ==========================================================

惩罚项（直接扣分，不归一化）：``missing_prerequisite`` / ``license_or_memory_risk`` /
``unsupported_engine`` / ``unvalidated_recipe``。

**两处刻意的设计**（都是为了"算得对"而不是"看起来聪明"）：

* ``method_fitness`` 对"含 f/d 电子却用纯 GGA"给 0 分——这条判据来自配方自己的
  ``method_bias`` 与材料字段，不在这里硬编码任何元素表（全局判据 1）。
* ``license_or_memory_risk`` 惩罚**昂贵方法**（hybrid/GW）撞上平台许可证或内存上限的情形，
  而不是无条件惩罚贵方法——贵但装得下只是"慢"，不是"错"。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from assayer.models.calc import CalcSpec
from assayer.models.material import MaterialSpec
from assayer.models.platform import PlatformSpec
from assayer.registry.schema import Recipe
from assayer.selector.filter import FilterOutcome
from assayer.selector.parameters import ResolvedParameters
from assayer.selector.resources import PlatformFit

#: 方法阶梯（低 → 高）。配方 ``method_bias`` 的键若在这里，就参与阶梯比较。
METHOD_LADDER: tuple[str, ...] = ("LDA", "GGA", "GGA+U", "meta-GGA", "hybrid", "GW")

#: 昂贵方法：撞上许可证/内存上限时要额外惩罚
EXPENSIVE_METHODS: frozenset[str] = frozenset({"hybrid", "GW"})

#: 强制需要 +U 或杂化泛函的材料特征（物理事实，非元素表）
CORRELATED_FLAGS: tuple[str, ...] = ("contains_f", "contains_heavy")

Accuracy = Literal["fast", "balanced", "accurate"]
_ACCURACY_ORDER: dict[str, int] = {"fast": 0, "balanced": 1, "accurate": 2}


class ScoreWeights(BaseModel):
    """因子权重（``scoring.yaml`` 的 ``weights`` 段）。"""

    model_config = ConfigDict(extra="forbid")

    method_fitness: float = 100.0
    recipe_coverage: float = 60.0
    accuracy_alignment: float = 25.0
    platform_fit: float = 20.0
    cache_reuse: float = 15.0
    preference_match: float = 10.0


class ScorePenalties(BaseModel):
    """惩罚项（``scoring.yaml`` 的 ``penalties`` 段）。"""

    model_config = ConfigDict(extra="forbid")

    missing_prerequisite: float = 40.0
    license_or_memory_risk: float = 30.0
    unsupported_engine: float = 100.0
    unvalidated_recipe: float = 25.0


class DecisionConfig(BaseModel):
    """置信度与"拒绝静默选择"阈值（``scoring.yaml`` 的 ``decision`` 段）。"""

    model_config = ConfigDict(extra="forbid")

    confidence_threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    top_gap_threshold: float = Field(default=25.0, ge=0.0)
    normalize_by: Literal["max_abs_score", "max_score"] = "max_abs_score"


class MethodBiasScale(BaseModel):
    """``method_bias`` → ``[floor, 1.0]`` 的归一化范围（见 scoring.yaml 的校准说明）。

    **为什么地板不是 1.0**：配方表达的是"相对泛函阶梯的偏好"（GGA 打底、hybrid 加分），
    不是"GGA 完全不可用"。地板取 1.0 会让阶梯失效，取 0 会让一个完全正确的 GGA
    配方把置信度压到阈值以下——两种都错。
    """

    model_config = ConfigDict(extra="forbid")

    floor: float = Field(default=0.75, ge=0.0, le=1.0)
    span: float = Field(default=40.0, gt=0.0)
    reference: float = Field(default=-10.0)


class ScoringConfig(BaseModel):
    """完整打分配置（从 ``scoring.yaml`` 解析）。"""

    model_config = ConfigDict(extra="forbid")

    version: int = 1
    weights: ScoreWeights = Field(default_factory=ScoreWeights)
    penalties: ScorePenalties = Field(default_factory=ScorePenalties)
    decision: DecisionConfig = Field(default_factory=DecisionConfig)
    method_bias_defaults: dict[str, float] = Field(default_factory=dict)
    method_bias_scale: MethodBiasScale = Field(default_factory=MethodBiasScale)

    @property
    def maximum_score(self) -> float:
        """理论最高分：所有因子取 1.0。置信度分母就是它（``normalize_by=max_abs_score``）。"""
        return float(
            sum(
                (
                    self.weights.method_fitness,
                    self.weights.recipe_coverage,
                    self.weights.accuracy_alignment,
                    self.weights.platform_fit,
                    self.weights.cache_reuse,
                    self.weights.preference_match,
                )
            )
        )


def scoring_config_from_mapping(document: dict[str, Any] | None) -> ScoringConfig:
    """把 ``scoring.yaml`` 的原始映射解析成 :class:`ScoringConfig`（缺段取默认）。"""
    payload = dict(document or {})
    payload.pop("schema", None)
    return ScoringConfig.model_validate(
        {
            "version": payload.get("version", 1),
            "weights": payload.get("weights") or {},
            "penalties": payload.get("penalties") or {},
            "decision": payload.get("decision") or {},
            "method_bias_defaults": payload.get("method_bias_defaults") or {},
            "method_bias_scale": payload.get("method_bias_scale") or {},
        }
    )


def method_bias(recipe: Recipe, config: ScoringConfig) -> float:
    """配方的方法偏置：配方自己写的优先，否则用配置里的默认阶梯。"""
    method = (recipe.method or "").strip()
    if method and method in recipe.method_bias:
        return float(recipe.method_bias[method])
    if method and method in config.method_bias_defaults:
        return float(config.method_bias_defaults[method])
    return 0.0


def ladder_index(method: str | None) -> int | None:
    """方法在泛函阶梯上的位置；未知方法返回 ``None``（不参与阶梯比较）。"""
    if not method:
        return None
    normalized = method.strip()
    for index, name in enumerate(METHOD_LADDER):
        if normalized == name or normalized.startswith(name):
            return index
    return None


# ---------------------------------------------------------------------------
# 各因子
# ---------------------------------------------------------------------------


def method_fitness(
    recipe: Recipe,
    material: MaterialSpec,
    config: ScoringConfig,
    *,
    resolved: ResolvedParameters | None = None,
) -> tuple[float, list[str], list[str]]:
    """方法正确性：泛函阶梯是否与材料特征匹配。返回 ``(f, 理由, 风险)``。

    判定只看**材料字段**（``contains_f``/``contains_heavy``/``vdw_dominated``/
    ``metallicity``/``band_gap_ev``）与**配方的 method/method_bias**，
    没有任何元素硬编码（全局判据 1）。
    """
    method = (recipe.method or "").strip()
    effective = _effective_method(recipe, resolved)
    reasons: list[str] = []
    risks: list[str] = []
    index = ladder_index(effective or method)
    base = _bias_to_fraction(method_bias(recipe, config), config.method_bias_scale)

    correlated = [flag for flag in CORRELATED_FLAGS if bool(getattr(material, flag, False))]
    has_u = "U" in (effective or method).upper() or (effective or method) in {"hybrid", "GW"}

    if correlated and not has_u:
        # 含 f/d 电子却用纯 GGA/LDA：不自相互作用修正 → 系统性错，直接 0 分
        risks.append(
            f"材料含 {', '.join(correlated)} 电子，而配方方法 {effective or method or '未声明'}"
            " 不做自相互作用修正（+U/杂化）"
        )
        return 0.0, reasons, risks

    if correlated and has_u:
        reasons.append(f"材料含 {', '.join(correlated)} 电子 → 需要 +U/杂化泛函，配方满足")

    if material.vdw_dominated:
        dispersion = None
        if resolved is not None:
            dispersion = resolved.flattened().get("dispersion")
        if not dispersion:
            risks.append("材料标记为 vdW 主导，但配方没有启用色散校正（层间距会明显错误）")
            return min(base, 0.25), reasons, risks
        reasons.append(f"vdW 主导体系 → 已启用色散校正 {dispersion}")
        base = max(base, 0.8)

    if (
        material.metallicity is not None
        and material.metallicity.value == "metal"
        and index is not None
        and index >= METHOD_LADDER.index("hybrid")
    ):
        risks.append("金属体系用杂化/GW 泛函：成本高且 +U 会人为扭曲金属性")
        base = min(base, 0.5)

    if material.band_gap_ev is not None and material.band_gap_ev > 3.0:
        if index is not None and index <= METHOD_LADDER.index("GGA"):
            risks.append(f"宽带隙材料（{material.band_gap_ev} eV）用纯 GGA：带隙会被严重低估")
            base = min(base, 0.6)
        elif index is not None and index >= METHOD_LADDER.index("hybrid"):
            reasons.append(f"宽带隙 {material.band_gap_ev} eV → 杂化泛函与实验值匹配")

    return _clamp(base), reasons, risks


def recipe_coverage(recipe: Recipe, calc: CalcSpec) -> float:
    """目标性质覆盖度；用户没点名性质时按"该配方的常规产出"给满分。

    进入打分前 :mod:`assayer.selector.filter` 已把"不覆盖请求性质"的候选淘汰，所以
    对正常候选该因子恒 1.0；它只对 ``--select`` 强制的候选有区分度（强制配方允许覆盖
    不全，扣分仍要可见）——不是死权重，但别指望它在自动选择里拉开差距。
    """
    requested = {p for p in calc.requested_properties if p}
    if not requested:
        return 1.0
    provided = set(recipe.provides)
    return len(requested & provided) / len(requested)


def accuracy_alignment(recipe: Recipe, calc: CalcSpec) -> float:
    """精度档对齐：``accurate`` 用快配方（或反之）都扣分。

    距离按档位线性衰减，最低 0 —— 精度不匹配是"结果可用性"问题，不该被当成硬约束
    淘汰（用户可能就是要快速粗筛），但必须体现在分数上。
    """
    requested = _ACCURACY_ORDER.get(calc.policy.accuracy, 1)
    actual = _ACCURACY_ORDER.get(recipe.accuracy, 1)
    distance = abs(requested - actual)
    return _clamp(1.0 - 0.6 * distance)


def platform_fitness(fit: PlatformFit | None) -> float:
    if fit is None:
        return 1.0
    return _clamp(fit.ratio)


def cache_reuse_ratio(cached_prerequisites: list[str], total_prerequisites: list[str]) -> float:
    """已缓存的前置比例。

    现状（2026-11-20）：打分阶段**仍不传** ``cached_prerequisites``（无前置 = 满分）。
    原因：一条前置是否命中要先算它的 cache_key，而 cache_key 依赖该前置换算后的全部
    参数与资源——等于为每个候选配方现场规划一遍，超出选择期的职责。P2-01 已把 CAS
    命中判定落在 ``Planner``（计划里标 ``cache_hit``）与 ``submit``（跳过/--force），
    这条因子等"按缓存复用率给配方排序"成为真实需求时再接（见 §5d 的取舍说明）。
    """
    if not total_prerequisites:
        return 1.0
    hits = len(set(cached_prerequisites) & set(total_prerequisites))
    return hits / len(total_prerequisites)


def preference_match(recipe: Recipe, platform: PlatformSpec) -> float:
    """课题组偏好：平台 ``default_functional`` 与配方泛函一致 → 满分。"""
    preferred = (platform.preferences.default_functional or "").strip()
    if not preferred:
        return 1.0
    method = (recipe.method or "").strip()
    engine_recipe = recipe.engines.get(platform.engine)
    functional = (engine_recipe.functional if engine_recipe is not None else None) or ""
    if functional.strip().upper() == preferred.upper():
        return 1.0
    if method and method.upper() in preferred.upper():
        return 1.0
    return 0.25


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------


class ScoreBreakdown(BaseModel):
    """一个候选的完整打分明细（可复现、可审查）。"""

    model_config = ConfigDict(extra="forbid")

    recipe_id: str
    total: float
    factors: dict[str, float] = Field(default_factory=dict)
    penalties: dict[str, float] = Field(default_factory=dict)
    reasons: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    estimated_core_hours: float | None = None

    @property
    def applied_penalties(self) -> dict[str, float]:
        return {k: v for k, v in self.penalties.items() if v}


def score_recipe(
    recipe: Recipe,
    *,
    material: MaterialSpec,
    calc: CalcSpec,
    platform: PlatformSpec,
    config: ScoringConfig,
    filter_outcome: FilterOutcome | None = None,
    fit: PlatformFit | None = None,
    resolved: ResolvedParameters | None = None,
    cached_prerequisites: list[str] | None = None,
    total_prerequisites: list[str] | None = None,
    engine: str | None = None,
) -> ScoreBreakdown:
    """算出一个候选的总分与明细。纯函数，无副作用。"""
    weights = config.weights
    penalties_cfg = config.penalties

    fitness, fitness_reasons, fitness_risks = method_fitness(
        recipe, material, config, resolved=resolved
    )
    factors = {
        "method_fitness": fitness,
        "recipe_coverage": recipe_coverage(recipe, calc),
        "accuracy_alignment": accuracy_alignment(recipe, calc),
        "platform_fit": platform_fitness(fit),
        "cache_reuse": cache_reuse_ratio(cached_prerequisites or [], total_prerequisites or []),
        "preference_match": preference_match(recipe, platform),
    }
    total = (
        weights.method_fitness * factors["method_fitness"]
        + weights.recipe_coverage * factors["recipe_coverage"]
        + weights.accuracy_alignment * factors["accuracy_alignment"]
        + weights.platform_fit * factors["platform_fit"]
        + weights.cache_reuse * factors["cache_reuse"]
        + weights.preference_match * factors["preference_match"]
    )

    reasons: list[str] = list(fitness_reasons)
    risks: list[str] = list(fitness_risks)
    if factors["recipe_coverage"] < 1.0:
        reasons.append(f"覆盖请求性质 {factors['recipe_coverage']:.0%}")
    if factors["accuracy_alignment"] < 1.0:
        risks.append(f"精度档不匹配：用户要 {calc.policy.accuracy}，配方是 {recipe.accuracy}")

    applied_penalties: dict[str, float] = {
        "missing_prerequisite": 0.0,
        "license_or_memory_risk": 0.0,
        "unsupported_engine": 0.0,
        "unvalidated_recipe": 0.0,
    }

    missing = _unsatisfied_prerequisites(recipe, total_prerequisites or [])
    if missing:
        applied_penalties["missing_prerequisite"] = penalties_cfg.missing_prerequisite
        total -= penalties_cfg.missing_prerequisite
        risks.append(f"前置条件未满足：{', '.join(missing)}（会追加机时）")

    if fit is not None and (
        not (fit.fits_cores and fit.fits_memory and fit.fits_walltime and fit.fits_license)
        or (_is_expensive(recipe, resolved) and platform.resources.license_tokens is not None)
    ):
        applied_penalties["license_or_memory_risk"] = penalties_cfg.license_or_memory_risk
        total -= penalties_cfg.license_or_memory_risk
        risks.extend(fit.risks)

    if engine is not None and engine not in recipe.engines:
        applied_penalties["unsupported_engine"] = penalties_cfg.unsupported_engine
        total -= penalties_cfg.unsupported_engine
        risks.append(f"配方不支持引擎 {engine}（支持 {sorted(recipe.engines)}）")

    if not recipe.validation:
        applied_penalties["unvalidated_recipe"] = penalties_cfg.unvalidated_recipe
        total -= penalties_cfg.unvalidated_recipe
        risks.append("配方没有声明任何验收判据（validation）：算完无法自动判定是否算对")

    if filter_outcome is not None:
        reasons.extend(filter_outcome.reasons)
        risks.extend(filter_outcome.platform_risks)

    return ScoreBreakdown(
        recipe_id=recipe.id,
        total=round(total, 4),
        factors={k: round(v, 6) for k, v in factors.items()},
        penalties=applied_penalties,
        reasons=reasons,
        risks=risks,
        estimated_core_hours=(
            fit.estimate.estimated_core_hours
            if fit is not None and fit.estimate is not None
            else (filter_outcome.estimated_core_hours if filter_outcome else None)
        ),
    )


def confidence_of(scores: list[float], config: ScoringConfig) -> float:
    """置信度 = 最高分 / 理论最高分（``normalize_by`` 决定分母）。"""
    if not scores:
        return 0.0
    best = max(scores)
    if config.decision.normalize_by == "max_score":
        denominator = max(best, 1e-9)
    else:
        denominator = config.maximum_score or 1e-9
    return _clamp(best / denominator)


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def _effective_method(recipe: Recipe, resolved: ResolvedParameters | None) -> str | None:
    """解析后的方法（用户/修饰符可能把泛函改成 HSE06）——打分要看**实际会用**的方法。"""
    if resolved is None:
        return None
    flattened = resolved.flattened()
    functional = flattened.get("functional")
    if not functional:
        return None
    if flattened.get("lda_u") or flattened.get("hubbard_u"):
        return f"GGA+U ({functional})"
    return str(functional)


def _is_expensive(recipe: Recipe, resolved: ResolvedParameters | None) -> bool:
    method = _effective_method(recipe, resolved) or ""
    return any(name.lower() in method.lower() for name in EXPENSIVE_METHODS)


def _unsatisfied_prerequisites(recipe: Recipe, satisfied: list[str]) -> list[str]:
    declared = set(recipe.prerequisite_recipes()) | set(recipe.applicability.requires_prerequisite)
    return sorted(declared - set(satisfied))


def _bias_to_fraction(bias: float, scale: MethodBiasScale) -> float:
    """方法偏置（如 GGA=0、GGA+U=15、hybrid=30）→ ``[floor, 1.0]`` 的因子。

    线性映射，端点由配置给出（``scoring.yaml`` 的 ``method_bias_scale``）：

    * ``bias ≤ reference``（默认 LDA 的 -10）→ ``floor``（默认 0.75）
    * ``bias ≥ reference + span``（默认 +30 = hybrid）→ 1.0
    * 中间线性插值

    这样"方法越高越优先"的配方意图能直接进入分数，而不会盖过物理正确性判据
    （后者在 :func:`method_fitness` 里以 0 分的形式否决）。
    """
    span = scale.span
    position = (float(bias) - scale.reference) / span
    return _clamp(scale.floor + (1.0 - scale.floor) * position)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


__all__ = [
    "CORRELATED_FLAGS",
    "EXPENSIVE_METHODS",
    "METHOD_LADDER",
    "DecisionConfig",
    "MethodBiasScale",
    "ScoreBreakdown",
    "ScorePenalties",
    "ScoreWeights",
    "ScoringConfig",
    "accuracy_alignment",
    "cache_reuse_ratio",
    "confidence_of",
    "ladder_index",
    "method_bias",
    "method_fitness",
    "platform_fitness",
    "preference_match",
    "recipe_coverage",
    "score_recipe",
    "scoring_config_from_mapping",
]
