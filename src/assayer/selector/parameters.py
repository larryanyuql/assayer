"""参数解析：用户 > 配方 modifiers > 配方模板 > 平台偏好（设计文档 §3.2.2 Step 3）。

**为什么在 `selector/` 而不是 `planner/`**：参数解析是选择器的第 3 步，而且
`score.py` 必须能看到"已解析的参数"才能判断泛函/+U/展宽是否与材料匹配。放在
`planner/` 会让 `selector/` 需要反向 import（违反设计文档 §2.1）。因此这里是
**唯一实现**，`planner/resolve.py` 只做转发（保持既有 import 路径不断）。

四条硬规则，都在 :func:`resolve_parameters` 里显式实现，不靠约定：

1. **优先级固定**：越靠后应用越优先。冲突时保留优先级高者，并把冲突写进
   :class:`ResolutionTrace` —— 让"为什么我的 +U 值没生效"能被回答。
2. **每条 modifier 的 reason 必留痕**（任务 P1-04 的判据），无论它是否最终生效。
3. **物理参数一律来自配方/平台配置**，本模块只做合并与打字，不产生任何
   泛函/元素相关的分支（全局判据 1）。
4. **不可解析的 ``auto`` 必须显式记录**：``ENCUT: auto`` 这类值在此处保持为
   ``"auto"``，由引擎用材料与赝势信息解析；解析结果用 ``replace`` 回填。
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from assayer.models.calc import CalcPolicy, CalcSpec
from assayer.models.material import MaterialSpec
from assayer.models.platform import PlatformSpec
from assayer.registry.schema import EngineStep, Modifier, Recipe, when_matches

#: 允许引擎在渲染期解析的"自动值"
AUTO_VALUES: frozenset[Any] = frozenset({"auto", "AUTO", None})


def _is_auto_value(value: Any) -> bool:
    """:data:`AUTO_VALUES` 的显式谓词版（B-5）。

    为什么不能用 ``value in AUTO_VALUES``：集合成员判定要求值**可哈希**，而
    合法参数值里有 dict（``CalcPolicy.hubbard_u``）和 list（显式 k 网格）——
    旧写法会让 ``assayer plan`` 在参数解析第一步就
    ``TypeError: unhashable type: 'dict'``，+U 的用户策略通道整个不可用。
    """
    return value is None or (isinstance(value, str) and value.upper() == "AUTO")


#: 判定"这个键是不是该引擎的输入标签"的回调（由引擎提供，见 :class:`EngineParameterResolver`）。
#: **由调用方注入**而不是在这里 import 引擎：`selector/` 不得依赖 `engines/`
#: （设计文档 §2.1），而"标签名怎么拼"是引擎的知识。
TagChecker = Callable[[str], bool]


class EngineParameterResolver(Protocol):
    """引擎的 ``auto`` 解析能力（结构化协议，避免 ``selector/`` import ``engines/``）。

    ``VaspAdapter`` 天然满足它：``(parameters, material, step_name=...) -> dict``，
    外加 ``is_known_tag``（标签名归一化用）。
    """

    name: str

    def resolve_parameters(
        self,
        parameters: dict[str, Any],
        material: MaterialSpec,
        *,
        step_name: str = ...,
    ) -> dict[str, Any]: ...

    def is_known_tag(self, name: str) -> bool: ...


class ResolutionTrace(BaseModel):
    """参数解析的完整审计轨迹（``plan --explain`` 直接打印它）。"""

    model_config = ConfigDict(extra="forbid")

    step_name: str
    recipe_template: dict[str, Any] = Field(default_factory=dict)
    platform_defaults: dict[str, Any] = Field(default_factory=dict)
    modifiers: list[dict[str, Any]] = Field(default_factory=list)
    user_overrides: dict[str, Any] = Field(default_factory=dict)
    conflicts: list[dict[str, Any]] = Field(default_factory=list)
    auto_parameters: list[str] = Field(default_factory=list)
    precedence: tuple[str, ...] = (
        "recipe_template",
        "platform_preferences",
        "recipe_modifiers",
        "user_overrides",
    )

    @property
    def reasons(self) -> list[str]:
        """所有生效 modifier 的 reason（供解释报告与 provenance）。"""
        return [str(m["reason"]) for m in self.modifiers if m.get("applied") and m.get("reason")]

    @property
    def applied_modifiers(self) -> list[dict[str, Any]]:
        return [m for m in self.modifiers if m.get("applied")]

    def describe(self) -> str:
        lines = [f"参数解析：{self.step_name}"]
        for name in self.precedence:
            if name == "recipe_modifiers":
                for item in self.modifiers:
                    flag = "✔" if item.get("applied") else "✘"
                    lines.append(
                        f"  {flag} modifier {item.get('when')} → {item.get('set')}"
                        f"  reason: {item.get('reason') or '（未声明）'}"
                    )
            else:
                values = getattr(self, name)
                if values:
                    lines.append(f"  {name}: {values}")
        for conflict in self.conflicts:
            lines.append(f"  ! 冲突 {conflict['key']}：保留 {conflict['kept_from']} 的值")
        if self.auto_parameters:
            lines.append(f"  待引擎解析的自动值：{self.auto_parameters}")
        return "\n".join(lines)


class ResolvedParameters(BaseModel):
    """解析后的参数集 + 轨迹。"""

    model_config = ConfigDict(extra="forbid")

    technical: dict[str, Any] = Field(default_factory=dict)
    physical: dict[str, Any] = Field(default_factory=dict)
    trace: ResolutionTrace

    def flattened(self) -> dict[str, Any]:
        """供渲染与 cache_key 使用的扁平视图（物理项在后，覆盖同名技术项）。"""
        merged = dict(self.technical)
        merged.update(self.physical)
        return merged

    def with_overrides(self, overrides: dict[str, Any]) -> ResolvedParameters:
        physical = dict(self.physical)
        technical = dict(self.technical)
        for key, value in overrides.items():
            if key in technical and key not in physical:
                technical[key] = value
            else:
                physical[key] = value
        return ResolvedParameters(technical=technical, physical=physical, trace=self.trace)


# ---------------------------------------------------------------------------
# 平台偏好 → 引擎参数映射
# ---------------------------------------------------------------------------


def platform_preference_parameters(platform: PlatformSpec) -> dict[str, Any]:
    """平台 ``preferences`` → 引擎参数（**优先级最低**，可被配方覆盖）。

    注意：``default_functional`` **不在此处**——配方的 ``engines.<engine>.functional``
    是权威；平台偏好只在配方没写时兜底（见 :func:`resolve_parameters`）。
    """
    prefs = platform.preferences
    values: dict[str, Any] = {
        "encut_factor": prefs.encut_factor,
        "encut_min": prefs.encut_min,
        "kpoint_density": prefs.kpoint_density,
        "kpoint_density_line": prefs.kpoint_density_line,
        "ediff": prefs.ediff,
        "ediffg": prefs.ediffg,
    }
    if prefs.vdw_default:
        values["dispersion"] = prefs.vdw_default
    values.update(prefs.extra)
    return values


def user_policy_parameters(policy: CalcPolicy, spec: CalcSpec) -> dict[str, Any]:
    """用户显式意图 → 参数（**优先级最高**）。

    三条来源，越具体越优先：

    1. ``CalcSpec.options``（如 ``relax_cell: false``）——最贴近这一次计算；
    2. ``CalcPolicy`` 的科学意图（functional / hubbard_u / spin_orbit / vdw）；
    3. 无（其余交给配方与平台）。

    ``options`` 放最后写入，保证"这次计算的显式选项"压过同名的策略字段。
    """
    values: dict[str, Any] = {}
    if policy.functional is not None:
        values["functional"] = policy.functional
    if policy.hubbard_u:
        values["hubbard_u"] = {k: float(v) for k, v in policy.hubbard_u.items()}
        values["lda_u"] = True
    if policy.spin_orbit:
        values["spin_orbit"] = True
        values["lsorbit"] = True
    if policy.vdw_correction is not None:
        values["dispersion"] = policy.vdw_correction.value
    values.update(spec.options)
    return values


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def resolve_parameters(
    recipe: Recipe,
    step: EngineStep,
    *,
    engine: str,
    material: MaterialSpec,
    calc: CalcSpec,
    platform: PlatformSpec,
    is_engine_tag: TagChecker | None = None,
) -> ResolvedParameters:
    """把配方模板、平台偏好、modifiers、用户意图合成为最终参数。

    ``is_engine_tag`` 由调用方注入（一般传 ``engine.is_known_tag``）；给了它，
    引擎输入标签就会按大小写归一，物理修饰不会再被模板的同名不同大小写键遮蔽。
    """
    engine_recipe = recipe.engine_recipe(engine)
    template = _engine_template(engine_recipe.functional, step)

    platform_defaults = platform_preference_parameters(platform)
    if "functional" not in template and platform.preferences.default_functional:
        platform_defaults.setdefault("functional", platform.preferences.default_functional)

    technical: dict[str, Any] = {"engine": engine, "step_name": step.name}
    physical: dict[str, Any] = {}

    conflicts: list[dict[str, Any]] = []

    # 优先级从低到高依次应用：后写覆盖先写，且每次覆盖都留痕
    for key, value in platform_defaults.items():
        _assign(
            physical,
            key,
            deepcopy(value),
            "platform_preferences",
            conflicts,
            is_engine_tag=is_engine_tag,
        )
    for key, value in template.items():
        _assign(
            physical,
            key,
            deepcopy(value),
            "recipe_template",
            conflicts,
            is_engine_tag=is_engine_tag,
        )

    modifier_records: list[dict[str, Any]] = []
    for modifier in recipe.modifiers:
        matched = when_matches(modifier.when, material)
        # 步骤作用域（可选）：``steps`` 非空时只对该步骤生效。材料性质匹配但步骤不在
        # 作用域内，要留一条"为什么没生效"的记录——否则用户看到配方写了 ISMEAR=-5
        # 却没生效，只能去读源码。
        in_scope = not modifier.steps or step.name in modifier.steps
        record: dict[str, Any] = {
            "when": dict(modifier.when),
            "set": deepcopy(modifier.set),
            "reason": modifier.reason,
            "steps": list(modifier.steps),
            "applied": bool(matched and in_scope),
            "overwrites": {},
        }
        if matched and not in_scope:
            record["skipped"] = f"仅适用于步骤 {modifier.steps}（当前步骤 {step.name}）"
        if matched and in_scope:
            for key, value in modifier.set.items():
                canonical = key.upper() if is_engine_tag and is_engine_tag(key) else key
                if canonical in physical and physical[canonical] != value:
                    record["overwrites"][canonical] = physical[canonical]
                _assign(
                    physical,
                    key,
                    deepcopy(value),
                    "recipe_modifiers",
                    conflicts,
                    is_engine_tag=is_engine_tag,
                )
        modifier_records.append(record)

    overrides = user_policy_parameters(calc.policy, calc)
    for key, value in overrides.items():
        _assign(
            physical, key, deepcopy(value), "user_overrides", conflicts, is_engine_tag=is_engine_tag
        )

    # 记录仍需引擎解析的自动值。B-5：必须走显式谓词，dict/list 值（hubbard_u、
    # 显式 k 网格）在 ``in AUTO_VALUES`` 下会抛 TypeError 让 plan 直接崩。
    auto_parameters = sorted(k for k, v in physical.items() if _is_auto_value(v))

    trace = ResolutionTrace(
        step_name=step.name,
        recipe_template=template,
        platform_defaults=platform_defaults,
        modifiers=modifier_records,
        user_overrides=overrides,
        conflicts=conflicts,
        auto_parameters=auto_parameters,
    )
    return ResolvedParameters(technical=technical, physical=physical, trace=trace)


def resolve_trace(
    recipe: Recipe,
    step: EngineStep,
    *,
    engine: str,
    material: MaterialSpec,
    calc: CalcSpec,
    platform: PlatformSpec,
    is_engine_tag: TagChecker | None = None,
) -> ResolutionTrace:
    return resolve_parameters(
        recipe,
        step,
        engine=engine,
        material=material,
        calc=calc,
        platform=platform,
        is_engine_tag=is_engine_tag,
    ).trace


def resolve_step_parameters(
    recipe: Recipe,
    step: EngineStep,
    *,
    engine: str,
    material: MaterialSpec,
    calc: CalcSpec,
    platform: PlatformSpec,
    resolver: EngineParameterResolver,
    step_name: str | None = None,
) -> ResolvedParameters:
    """在 :func:`resolve_parameters` 之上再让**引擎**解析 ``auto``（ENCUT/NCORE/...）。

    这是"选择器看到的参数"与"真正渲染的参数"之间的那道桥：打分要看 ENCUT 是否
    够、k 网格是否够密、ISPIN 是否与磁序一致，而这些值只有在引擎解析之后才确定。
    """
    tag_checker = getattr(resolver, "is_known_tag", None)
    resolved = resolve_parameters(
        recipe,
        step,
        engine=engine,
        material=material,
        calc=calc,
        platform=platform,
        is_engine_tag=tag_checker if callable(tag_checker) else None,
    )
    flattened = resolved.flattened()
    flattened["cores_total"] = flattened.get("cores_total") or 0
    engine_parameters = resolver.resolve_parameters(
        flattened,
        material,
        step_name=step_name or step.name,
    )
    return resolved.with_overrides(engine_parameters)


def _engine_template(functional: str | None, step: EngineStep) -> dict[str, Any]:
    """配方的引擎模板 → 扁平参数（截面参数名保持配方的写法）。"""
    template: dict[str, Any] = {}
    if functional:
        template["functional"] = functional
    template.update(deepcopy(step.incar))
    # KPOINTS 以 ``kpoints_*`` 前缀进入参数空间，避免与 INCAR 的 KPAR 等混淆
    for key, value in step.kpoints.items():
        template[key if key.startswith("kpoints_") else f"kpoints_{key}"] = value
    for key, value in step.poscar.items():
        template.setdefault(key, value)
    for key, value in step.potcar.items():
        template[f"potcar_{key}"] = value
    return template


def _assign(
    store: dict[str, Any],
    key: str,
    value: Any,
    source: str,
    conflicts: list[dict[str, Any]],
    *,
    is_engine_tag: TagChecker | None = None,
) -> None:
    """写入一个参数；**引擎输入标签按大小写归一**后再判冲突。

    为什么必须归一：参数是逐层覆盖的（平台 → 配方模板 → modifiers → 用户），
    但配方作者写 ``ISMEAR``（模板惯用大写）、modifier 写 ``ismear``（小写）时，
    大小写敏感的 dict 会让两个键**并存**，渲染器按插入序取值 ⇒ 先写入的模板值赢，
    物理修饰被静默丢弃（金属被当半导体）。归一后 ``_assign`` 能正确判冲突并留痕，
    解释报告里也会出现"覆盖 ISMEAR：保留 recipe_modifiers 的值"。

    ``is_engine_tag`` 由引擎注入（``selector/`` 不得 import ``engines/``）；
    为 ``None`` 时不做归一（调用方明确不需要时，例如纯参数合并的单元测试）。
    """
    canonical = key.upper() if (is_engine_tag is not None and is_engine_tag(key)) else key
    if canonical != key:
        store.pop(key, None)
    if canonical in store and store[canonical] != value:
        conflicts.append({"key": canonical, "kept_from": source, "discarded": store[canonical]})
    store[canonical] = value


def modifier_reasons(resolved: ResolvedParameters) -> list[str]:
    return resolved.trace.reasons


def applicable_modifiers(recipe: Recipe, material: MaterialSpec) -> list[Modifier]:
    """该材料命中的 modifiers（不应用，只列出——selector 说明报告会用到）。"""
    return [m for m in recipe.modifiers if when_matches(m.when, material)]


__all__ = [
    "AUTO_VALUES",
    "EngineParameterResolver",
    "ResolutionTrace",
    "ResolvedParameters",
    "TagChecker",
    "applicable_modifiers",
    "modifier_reasons",
    "platform_preference_parameters",
    "resolve_parameters",
    "resolve_step_parameters",
    "resolve_trace",
    "user_policy_parameters",
]
