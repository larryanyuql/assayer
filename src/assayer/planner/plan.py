"""规划器：把"材料 + 计算 + 平台"编译成可审查的 ``ExecutionPlan``（设计文档 §3.3.1）。

**全局判据 2**：``plan()`` 与 ``submit()`` 强制分离。本模块只产出计划，
不产生任何远端副作用；提交路径必须消费一个**已经产出并落盘**的计划
（见 ``cli/commands/submit.py``：没有 ``--plan`` 就现场规划，绝不跳过规划）。

**"选哪个配方"不在这里决定**：从 P1 起，配方选择由
:class:`assayer.selector.selector.Selector` 完成（硬约束过滤 → 依赖闭包 →
参数解析 → 加权打分 → 解释报告）。planner 只消费它的结论，并在
"必须显式指定"时**拒绝规划**（绝不自己挑一个）。

引擎与平台的接线方式（保持依赖方向 §2.1）：本模块不 import ``engines/``，
而是接收已经构造好的适配器对象；``cli/`` 是唯一组合根，它把
``planner.Planner`` 与具体引擎/平台适配器接在一起。

**CAS 查询同理以可调用对象注入**（P2-01）：本模块不 import ``state/``，
``Planner(cache_lookup=...)`` 拿到的是"cache_key → 命中摘要"的函数，
组合根负责把 :class:`assayer.state.cache.ResultCache` 适配成
:class:`CachedResult`。命中的作业会在计划里打 ``cache_hit=True`` 并写入
``extra["cache"]`` 证据，``submit`` 据此跳过（``--force`` 传 ``use_cache=False``，
让计划按全部重算生成）。
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from assayer.models.calc import CalcSpec, Request
from assayer.models.material import MaterialSpec
from assayer.models.plan import (
    Diagnostic,
    ExecutionPlan,
    PlanStep,
    RecipeScore,
    SelectionReport,
    Severity,
)
from assayer.models.platform import PlatformSpec
from assayer.planner.dag import (
    build_step_graph,
    resolve_recipe_closure,
    topological_stages,
)
from assayer.planner.fingerprint import plan_fingerprint, step_cache_key
from assayer.registry.registry import RecipeRegistry
from assayer.registry.schema import EngineStep, Recipe
from assayer.selector.parameters import (
    ResolutionTrace,
    ResolvedParameters,
    resolve_parameters,
)
from assayer.selector.resources import estimate_resources
from assayer.selector.score import ScoringConfig, scoring_config_from_mapping
from assayer.selector.selector import Selection, Selector

#: 引擎输入里"这一趟会动离子/晶胞"的 ``calculation`` 取值（QE 风格；VASP 不写它，
#: 用 IBRION/ISIF/NSW）。大小写不敏感比较。
_RELAX_CALCULATION_VALUES: frozenset[str] = frozenset(
    {"relax", "vc-relax", "md", "md-vc", "md-nvt", "md-npt"}
)

#: ``calculation_type`` 名字里出现这些片段 → 配方层意图就是弛豫（启发式）。
_RELAX_TYPE_MARKERS: tuple[str, ...] = ("relax", "optimi", "md")

#: VASP 的 ``IBRION`` 里"有限位移 / DFPT 响应"取值（5/6/8）：它们会动原子/扰动势，
#: 但**不是离子弛豫**（没有"跑到某个极小点"的语义）。``allow_relax=False`` 不得拦它们。
_DISPLACEMENT_IBRION: frozenset[int] = frozenset({5, 6, 8})

#: 运维参数：即使被用户显式覆盖也不得进 cache_key（调度/渲染辅助量，不是科学输入）。
#: ``NCORE``/``KPAR`` 由核数布局派生，``SYSTEM``/``executable`` 是渲染/执行辅助名，
#: ``max_cost_core_hours`` 是配额。用户显式给这些值只改运维行为，不改物理。
_OPERATIONAL_FINGERPRINT_KEYS: frozenset[str] = frozenset(
    {
        "cores_total",
        "ncore",
        "kpar",
        "system",
        "executable",
        "step_name",
        "engine",
        "max_cost_core_hours",
    }
)


@dataclass(frozen=True)
class CachedResult:
    """一次 CAS 命中的摘要（由组合根从 ``state.ResultCache`` 适配而来）。

    ``planner/`` 不允许 import ``state/``（设计文档 §2.1），所以 CAS 能力以
    :data:`CacheLookup` 可调用对象注入。这里只保留"计划里要留证据"的那部分：
    ``result`` 是 ``ParsedResult.model_dump(mode="json")`` 的视图，``provenance``
    是缓存写入时记下的来源（run_id / remote_job_id / cached_at）。缓存目录路径
    不进入计划——``ExecutionPlan`` 必须能纯 JSON 往返。
    """

    cache_key: str
    result: Mapping[str, Any]
    provenance: Mapping[str, Any] = field(default_factory=dict)

    @property
    def energy_ev(self) -> float | None:
        value = self.result.get("energy_ev")
        return float(value) if isinstance(value, (int, float)) else None


#: ``cache_key → 命中摘要``（未命中返回 None）。由 ``cli/`` 用真实 CAS 实现。
CacheLookup = Callable[[str], CachedResult | None]


class EngineAdapterLike(Protocol):
    """planner 需要的引擎能力（结构化协议，避免 import engines/）。"""

    name: str

    def resolve_parameters(
        self,
        parameters: dict[str, Any],
        material: MaterialSpec,
        *,
        step_name: str = ...,
    ) -> dict[str, Any]: ...

    def fingerprint_view(
        self,
        parameters: dict[str, Any],
        keys: Sequence[str],
    ) -> dict[str, Any]:
        """把已解析参数投影成参与 cache_key 的科学输入视图（P-2）。"""
        ...

    def validate_steps(
        self,
        steps: list[tuple[PlanStep, dict[str, Any]]],
        *,
        material: MaterialSpec,
        must: bool = ...,
    ) -> list[Diagnostic]: ...

    def engine_binary_version(self) -> str | None: ...

    def is_known_tag(self, name: str) -> bool: ...

    def build_render_document(
        self,
        *,
        recipe_id: str,
        recipe_version: str,
        step_name: str,
        parameters: dict[str, Any],
        material: MaterialSpec,
    ) -> dict[str, Any]: ...


class PlatformAdapterLike(Protocol):
    """planner 需要的平台能力。"""

    name: str

    def render_submit_script(self, step: PlanStep) -> str: ...


class Planner:
    """把请求编译成计划。

    **实例可以跨请求复用**：``selections``（计算类型 → 选择结果）与
    ``_resolved_cache``（配方 id → 选择期已解析参数）只是一次 ``plan()`` 调用内部的
    工作状态，``plan()`` 入口会先清空它们——上一请求的配方选择与已解析参数不会串进
    本次计划（审查报告 P-3 / docstring S-2 记录的"跨请求复用"缺陷已修复）。

    复用只在**一次 plan() 内部**有意为之：选择期与规划期共用同一份已解析参数，
    避免"打分用的参数"和"提交的参数"分叉（见 :meth:`_resolved_parameters`）。
    因为每次 ``plan()`` 入口都会复位，同一实例连续规划不同请求与每次新建实例等价。
    """

    def __init__(
        self,
        registry: RecipeRegistry,
        platform: PlatformSpec,
        engine: EngineAdapterLike,
        *,
        engine_version: str | None = None,
        scoring: ScoringConfig | dict[str, Any] | None = None,
        cache_lookup: CacheLookup | None = None,
    ) -> None:
        self.registry = registry
        self.platform = platform
        self.engine = engine
        self._engine_version_override = engine_version
        #: 打分权重（来自 ``config/scoring.yaml``；``cli`` 把上下文里那份传进来）
        self.scoring = (
            scoring
            if isinstance(scoring, ScoringConfig)
            else scoring_config_from_mapping(scoring or {})
        )
        #: CAS 查询（P2-01）。None = 不做命中判定（API 调用方未接线时的默认行为）。
        self.cache_lookup = cache_lookup
        self.selections: dict[str, Selection] = {}
        #: 配方 id → 选择期已解析的参数（避免规划期再解析一遍导致两侧分叉）
        self._resolved_cache: dict[str, ResolvedParameters] = {}

    # ------------------------------------------------------------------ 主流程

    def plan(
        self,
        request: Request,
        *,
        request_id: str | None = None,
        use_cache: bool = True,
    ) -> ExecutionPlan:
        """把请求编译成计划。

        ``use_cache=False`` 是 ``--force`` 的语义：**不查 CAS、计划里不出现命中标记**，
        提交时全部作业重算。默认 ``True``：命中收敛结果的作业标 ``cache_hit``，
        ``submit`` 据此跳过它们。
        """
        # 复位跨请求状态：实例因此可以复用。必须在任何选择/解析之前清空——
        # ``_select`` 会往 selections 里写、``_resolved_parameters`` 会读并回填
        # ``_resolved_cache``；不清空就会把上一请求的选择（闭包范围）与已解析参数
        # （可能来自别的材料）串进本次计划。
        self.selections.clear()
        self._resolved_cache.clear()
        material = request.material
        namespace = _namespace(material)
        selection = self._select(request)
        resolved_recipes = self._expand_closure(selection)
        plan_request_id = request_id or f"{namespace}-{uuid.uuid4().hex[:8]}"
        engine_version = (
            self._engine_version_override or self.engine.engine_binary_version() or "unknown"
        )

        nodes = build_step_graph(resolved_recipes, engine=self.engine.name, namespace=namespace)
        stages = topological_stages(nodes)
        calc_by_type = {calc.calculation_type: calc for calc in request.calculations}

        steps: list[PlanStep] = []
        plan_diagnostics: list[Diagnostic] = []
        #: 已发过"配方未声明 fingerprint_keys"警告的配方 id（同一份计划只报一次）
        fingerprint_warned: set[str] = set()
        for node in nodes:
            recipe = node.recipe
            calc = _calc_for_recipe(recipe, calc_by_type, request)
            step_template = node.recipe_step()
            resolved = self._resolved_parameters(
                recipe, step_template, material=material, calc=calc
            )
            estimate = estimate_resources(
                recipe,
                step_template,
                platform=self.platform,
                num_sites=material.num_sites,
            )
            # 把资源估算的结果（核数）回灌进参数空间：``NCORE: auto`` 只能在这里
            # 解析成确定值（渲染期不允许出现 auto）。
            parameter_input: dict[str, Any] = {
                **normalize_incar_keys(
                    resolved.flattened(), is_engine_tag=self.engine.is_known_tag
                ),
                "cores_total": estimate.request.total_cores,
            }
            # M-3a：``CalcPolicy.max_cost_core_hours`` 必须真正接线。它在这里与
            # ``cores_total`` 同级进入参数空间（键名不变），于是
            # ``engines/validators/cost.py``（读 parameters）、planner 的整计划
            # ``_cost_guard``（读 resolved_parameters）与提交守卫
            # （``cli/commands/submit.py`` 读 resolved_parameters）都按
            # "平台与用户取更小值"生效，而不是静默 no-op。
            if calc.policy.max_cost_core_hours is not None:
                parameter_input["max_cost_core_hours"] = float(calc.policy.max_cost_core_hours)
            parameters = self.engine.resolve_parameters(
                parameter_input,
                material,
                step_name=node.step_name,
            )
            # ``max_cost_core_hours`` 是**运维参数**（不是引擎输入）：引擎已经看到它
            # （与 cores_total 同级），但绝不能泄漏进渲染骨架/INCAR——VASP 的严格
            # 标签检查会把它当未知标签拒绝。这里先摘出，等 PlanStep 建好、render_doc
            # 已生成后再回填到 ``resolved_parameters``（cost_guard 校验器与提交守卫
            # 读的就是那里）。
            cost_limit = parameters.pop("max_cost_core_hours", None)
            # P-2 收口（复核必修 1）：cache_key 的参数部分 = （配方
            # ``fingerprint_keys`` **∪ 用户显式覆盖**）的引擎投影。为什么必须并上
            # 用户显式：配方白名单只代表"作者认为哪些键表征科学输入"；用户通过
            # ``options``/``policy``/``--select`` 改掉白名单外的科学参数
            # （``EDIFF``/``SIGMA``/``NSW``/``ISMEAR``/``IVDW``…）时若键不变，就会
            # **错误命中旧结果**——比"换核数布局白丢缓存"更严重。
            explicit_keys = _user_explicit_parameter_keys(resolved.trace.user_overrides, parameters)
            fingerprint_parameters = self._fingerprint_parameters(
                recipe,
                parameters,
                explicit_keys=explicit_keys,
                diagnostics=plan_diagnostics,
                warned=fingerprint_warned,
            )
            # 单作业级校验：必须在 render_doc 就绪之后跑，因为 kpoint_density
            # 这类校验器读的就是渲染文档里的 k 网格。
            for warning in estimate.warnings:
                plan_diagnostics.append(
                    Diagnostic(
                        code="resource_estimate",
                        severity=Severity.WARNING,
                        message=warning,
                        context={"step": node.id},
                    )
                )
            # 渲染骨架由**引擎**产出（P5-01）：要出哪几个文件、每个文件由哪些截面
            # 组成是引擎事实，planner 只负责保存。以前 planner 用一张只有 vasp 的
            # ``ENGINE_OUTPUT_FILES`` 表造骨架，加一个引擎就得改 planner。
            #
            # 骨架要携带**引擎解析后**的参数（ENCUT=auto、k 网格、IVDW 等），
            # 否则 KPOINTS 截面里没有网格、kpoint_density 校验器无从判断。
            render_doc = self.engine.build_render_document(
                recipe_id=recipe.id,
                recipe_version=recipe.version,
                step_name=node.step_name,
                parameters=parameters,
                material=material,
            )

            step = PlanStep(
                id=node.id,
                recipe_id=recipe.id,
                recipe_version=recipe.version,
                step_name=node.step_name,
                engine=self.engine.name,
                stage=node.stage,
                resolved_parameters=parameters,
                resource_request=estimate.request,
                inputs_from=node.inputs_from,
                outputs=node.outputs,
                restart_from=dict(step_template.restart_from),
                estimated_core_hours=estimate.estimated_core_hours,
                modifier_reasons=resolved.trace.reasons,
                extra={
                    "render_doc": dict(render_doc),
                    "resolution_trace": resolved.trace.model_dump(mode="json"),
                    "resource_basis": estimate.basis,
                    # 资源估算与平台上限：引擎侧校验器（cost_guard 等）需要它，
                    # 而 engines/ 不允许 import platforms/（设计文档 §2.1）
                    "resource_estimate": {
                        "request": estimate.request.model_dump(mode="json"),
                        "estimated_core_hours": estimate.estimated_core_hours,
                        "platform_limits": {
                            "max_cost_core_hours": self.platform.resources.max_cost_core_hours,
                            "cores_per_node": self.platform.resources.cores_per_node,
                            "nodes_max": self.platform.resources.nodes_max,
                            "memory_gb_per_node": self.platform.resources.memory_gb_per_node,
                            "walltime_max": self.platform.resources.walltime_max,
                        },
                    },
                    "requested_properties": list(calc.requested_properties),
                    "calculation_type": calc.calculation_type,
                    # 解释报告的完整视图（``plan --explain`` 直接渲染它）；
                    # 与 ``ExecutionPlan.selection_report`` 是同一份事实的两个投影
                    "selection": _selection_payload(self.selections.get(calc.calculation_type)),
                },
            )
            if cost_limit is not None:
                step.resolved_parameters["max_cost_core_hours"] = cost_limit
            step.cache_key = step_cache_key(
                step,
                material_fingerprint=material.fingerprint(),
                engine_version=engine_version,
                material=material,
                fingerprint_parameters=fingerprint_parameters,
            )
            # P2-01：规划期查 CAS。命中只打标记、不改变计划的科学内容
            # （cache_key/参数/资源都不动），所以计划指纹在命中前后保持不变。
            if use_cache and self.cache_lookup is not None:
                cached = self.cache_lookup(step.cache_key)
                if cached is not None:
                    _mark_cache_hit(step, cached)
            # 命中缓存的作业**不会被提交**，因此不跑引擎校验：校验器里有
            # cost_guard 这类"本次会不会超配额"的判断，让不执行的作业去撞
            # 阻断性诊断会错误地拦下"纯复用"的提交。科学类校验器则必然与
            # 当初跑出该结果时一致（cache_key 覆盖了全部科学输入）。
            if not step.cache_hit:
                # 单作业级校验：必须在 render_doc 就绪之后跑，因为 kpoint_density
                # 这类校验器读的就是渲染文档里的 k 网格。
                step_diagnostics = self.engine.validate_steps(
                    [(step, step.resolved_parameters)], material=material, must=False
                )
                for diagnostic in step_diagnostics:
                    if diagnostic.severity is Severity.ERROR:
                        step.diagnostics.append(diagnostic)
                plan_diagnostics.extend(step_diagnostics)
            steps.append(step)

        # M-3b：``allow_relax=False`` 不再静默 no-op。判据用配方步骤模板的弛豫声明；
        # 直接请求的计算类型 → ERROR（阻断提交），依赖闭包补齐的前置弛豫 → WARNING
        # （否则每个依赖 structure_optimization 的静态配方都无法规划，见报告"取舍"）。
        plan_diagnostics.extend(self._relax_policy_diagnostics(request, calc_by_type, steps))

        # 跨作业的引擎级校验（P1-07 起校验器覆盖了泛函/赝势、+U、磁矩、真空层等一致性判据）
        # 同样只对**本次会执行**的作业跑（命中缓存的不提交，见上）。
        executed = [(step, step.resolved_parameters) for step in steps if not step.cache_hit]
        for diagnostic in self.engine.validate_steps(executed, material=material, must=False):
            if diagnostic not in plan_diagnostics:
                plan_diagnostics.append(diagnostic)

        plan_diagnostics.extend(
            self._cost_guard(steps, request=request, resolved_recipes=resolved_recipes)
        )

        plan = ExecutionPlan(
            request_id=plan_request_id,
            material_fingerprint=material.fingerprint(),
            platform=self.platform.name,
            steps=steps,
            stages=stages,
            total_core_hours=round(sum(step.estimated_core_hours for step in steps), 4),
            selection_report=_selection_report(selection),
            diagnostics=plan_diagnostics,
            metadata={
                "engine": self.engine.name,
                "engine_version": engine_version,
                "namespace": namespace,
                "num_sites": material.num_sites,
                "recipes": [
                    {"id": r.id, "version": r.version, "layer": r.source_layer}
                    for r in resolved_recipes
                ],
                "node_by_id": {node.id: {"recipe": node.recipe.id} for node in nodes},
                "stages": stages,
                "cache": _cache_summary(steps),
            },
        )
        plan.fingerprint = plan_fingerprint(plan)
        return plan

    # ------------------------------------------------------------------ 选择

    def _select(self, request: Request) -> Selection:
        """对请求里每个计算类型跑一遍选择核心；**必须显式指定时不静默挑。**"""
        explicit = {
            calc.calculation_type: calc.policy.select_recipe
            for calc in request.calculations
            if calc.policy.select_recipe
        }
        selector = Selector(
            self.registry,
            self.platform,
            engine=self.engine,
            scoring=self.scoring,
        )
        primary: Selection | None = None
        for calc in request.calculations:
            selection = selector.select(
                material=request.material,
                calc=calc,
                requested_recipe=explicit.get(calc.calculation_type),
            )
            self.selections[calc.calculation_type] = selection
            if selection.requires_explicit_selection:
                if not selection.filter_result.outcomes:
                    raise LookupError(
                        f"计算类型 {calc.calculation_type!r} 没有可用配方"
                        f"（材料 {request.material.reduced_formula}）："
                        "该类型下没有任何配方。可用 --select recipe=<id> 显式指定，"
                        "或把配方放进 recipes/builtin/ 或 $PROJECT/.assayer/recipes/"
                    )
                report = selection.explanation.render()
                raise LookupError(
                    f"计算类型 {calc.calculation_type!r} 的选择不确定"
                    f"（材料 {request.material.reduced_formula}）：\n{report}"
                )
            if selection.chosen is None:  # pragma: no cover - 由上面的分支覆盖
                raise LookupError(
                    f"计算类型 {calc.calculation_type!r} 没有可用配方"
                    f"（材料 {request.material.reduced_formula}）"
                )
            if primary is None:
                primary = selection
        if primary is None:  # pragma: no cover - Request 至少有一条计算
            raise LookupError("请求里没有任何计算")
        return primary

    def _expand_closure(self, selection: Selection) -> list[Recipe]:
        """按选中结果展开依赖闭包（含自动补齐的前置配方）。"""
        chosen: list[str] = []
        for calc_type in sorted(self.selections):
            item = self.selections[calc_type]
            if item.chosen and item.chosen not in chosen:
                chosen.append(item.chosen)
        if not chosen and selection.chosen:
            chosen = [selection.chosen]
        if not chosen:  # pragma: no cover - _select 已保证 chosen 非空
            raise LookupError("没有选中任何配方，无法展开依赖闭包")
        return resolve_recipe_closure(chosen, self.registry.get)

    def _resolved_parameters(
        self,
        recipe: Recipe,
        step: EngineStep,
        *,
        material: MaterialSpec,
        calc: CalcSpec,
    ) -> ResolvedParameters:
        """取选择期算好的参数（含引擎 auto 解析）；缺失时现场重算一次。

        为什么要复用：``selector`` 用同一份已解析参数打分（ENCUT 够不够、k 网格够不够密），
        规划期再解析一遍就等于让"打分的参数"和"提交的参数"有机会分叉——那正是
        "看起来算对了"的事故来源。
        """
        first_step = recipe.engine_recipe(self.engine.name).steps[0]
        if step.name == first_step.name:
            for selection in self.selections.values():
                if selection.chosen != recipe.id:
                    continue
                physical = selection.resolved_by_recipe.get(recipe.id)
                trace = selection.resolved_traces.get(recipe.id)
                if physical is None or trace is None:
                    continue
                resolved = ResolvedParameters(
                    technical={},
                    physical=dict(physical),
                    trace=ResolutionTrace.model_validate(trace),
                )
                self._resolved_cache[recipe.id] = resolved
                return resolved
            if recipe.id in self._resolved_cache:
                return self._resolved_cache[recipe.id]
        return resolve_parameters(
            recipe,
            step,
            engine=self.engine.name,
            material=material,
            calc=calc,
            platform=self.platform,
        )

    # ------------------------------------------------------------------ 内部

    def _fingerprint_parameters(
        self,
        recipe: Recipe,
        parameters: dict[str, Any],
        *,
        explicit_keys: Sequence[str] = (),
        diagnostics: list[Diagnostic],
        warned: set[str],
    ) -> dict[str, Any]:
        """按``fingerprint_keys ∪ 用户显式覆盖``把已解析参数投影成缓存键视图（P-2）。

        键集合（两条来源，缺一不可）：

        * 配方 ``engines.<engine>.fingerprint_keys``：作者声明的科学输入；
        * ``explicit_keys``：用户在 ``options``/``policy``/``--select`` 里**显式给出**
          的参数键（来自 ``resolved.trace.user_overrides``）。只靠配方白名单会让
          "用户改了白名单外的 EDIFF/SIGMA/NSW/ISMEAR/IVDW" 静默命中旧缓存——
          这是比缓存失效更严重的**复用错结果**。

        运维键（``cores_total``/``NCORE``/``KPAR``/``SYSTEM``/``executable``/
        ``max_cost_core_hours`` 等，见 ``_OPERATIONAL_FINGERPRINT_KEYS``）即使被用户
        显式覆盖也**不进键**：它们只改调度/渲染行为，不改物理；核数布局变化因此
        不会让同一科学输入失效。

        投影由**引擎**负责（:meth:`EngineAdapter.fingerprint_view`）：别名与复合键
        （VASP 的 ``KPOINTS_density``→网格、``LDAU``→四个标签、``POTCAR_hash``→
        赝势哈希）是引擎知识，planner 不得 import engines/。引擎没实现该方法时
        （测试 double / 尚未接线的第三方适配器）走 :func:`_fallback_fingerprint_view`
        的本地兜底（大小写不敏感按名精确取键、缺键写 ``None``）。

        白名单为空（配方未声明 ``fingerprint_keys``）时**不能静默退化成空 dict**：
        退回全参数（天然包含用户显式覆盖），并在 plan 诊断里发 WARNING 说明
        "缓存键包含运维参数、换平台/核数布局会失效"。
        """
        declared = list(recipe.engine_recipe(self.engine.name).fingerprint_keys)
        if declared:
            keys = _merge_fingerprint_keys(declared, explicit_keys)
            view = getattr(self.engine, "fingerprint_view", None)
            projected = (
                dict(view(dict(parameters), keys))
                if callable(view)
                else _fallback_fingerprint_view(parameters, keys)
            )
            self._warn_unresolved_fingerprint_keys(
                recipe,
                declared,
                projected,
                parameters,
                diagnostics=diagnostics,
                warned=warned,
            )
            return projected
        if recipe.id not in warned:
            warned.add(recipe.id)
            diagnostics.append(
                Diagnostic(
                    code="fingerprint_keys_missing",
                    severity=Severity.WARNING,
                    message=(
                        f"配方 {recipe.id!r} 的 {self.engine.name!r} 引擎没有声明 "
                        "fingerprint_keys：cache_key 退化为包含全部已解析参数"
                        "（cores_total/NCORE 等运维参数也在内），换平台或核数布局会让"
                        "同一科学输入的缓存失效"
                    ),
                    hint="在配方 engines.<engine>.fingerprint_keys 里列出参与缓存的科学输入",
                    context={"recipe": recipe.id, "engine": self.engine.name},
                )
            )
        return dict(parameters)

    def _warn_unresolved_fingerprint_keys(
        self,
        recipe: Recipe,
        declared: Sequence[str],
        projected: Mapping[str, Any],
        parameters: Mapping[str, Any],
        *,
        diagnostics: list[Diagnostic],
        warned: set[str],
    ) -> None:
        """白名单里"声明了但解析后完全没有该键"的项发 WARNING（复核建议 7）。

        判定必须**窄**，否则会把合法缺省当拼写错误刷屏：

        * 投影值非 ``None`` → 该键有数据，不报；
        * 参数里有同名（大小写不敏感）→ 有数据，不报；
        * 引擎 ``supports_fingerprint_keys`` 认识它（别名/复合键）→ 不报；
        * 引擎 ``is_known_tag`` 认识它（真实引擎标签，只是本配方没设）→ 不报。

        剩下的大概率是拼错的键名（如 ``ENCUTT``），但也可能是本引擎不实现的配方
        声明——所以是 WARNING 而不是 ERROR，且每个（配方, 键集合）只报一次。
        """
        supports = getattr(self.engine, "supports_fingerprint_keys", None) or set()
        supported = {str(name).upper() for name in supports}
        parameter_names = {str(name).upper() for name in parameters}
        is_known_tag = getattr(self.engine, "is_known_tag", None)
        unresolved: list[str] = []
        for key in declared:
            name = str(key)
            if projected.get(name) is not None:
                continue
            if name.upper() in parameter_names or name.upper() in supported:
                continue
            if callable(is_known_tag) and is_known_tag(name):
                continue
            unresolved.append(name)
        if not unresolved:
            return
        marker = f"{self.engine.name}:{recipe.id}:{','.join(sorted(unresolved))}"
        if marker in warned:
            return
        warned.add(marker)
        diagnostics.append(
            Diagnostic(
                code="fingerprint_key_unresolved",
                severity=Severity.WARNING,
                message=(
                    f"配方 {recipe.id!r} 的 {self.engine.name!r} fingerprint_keys 声明了 "
                    f"{unresolved}，但解析后的参数里没有这些键（引擎投影为 None）："
                    "可能是拼写错误，或该参数在本引擎/配方下不产生。它们仍以 None 进 "
                    "cache_key（声明了就一定进键）"
                ),
                hint="核对配方 engines.<engine>.fingerprint_keys 的键名拼写",
                context={
                    "recipe": recipe.id,
                    "engine": self.engine.name,
                    "keys": unresolved,
                },
            )
        )

    def _relax_policy_diagnostics(
        self,
        request: Request,
        calc_by_type: dict[str, CalcSpec],
        steps: Sequence[PlanStep],
    ) -> list[Diagnostic]:
        """``allow_relax=False`` 的规划期拒绝/告警（M-3b）。

        判据是步骤模板的弛豫声明（见 :func:`relaxation_declarations`，启发式；
        真值仍由引擎校验器兜底）。两档严重度：

        * 配方属于**本次直接请求的计算类型** → ``ERROR``：策略是硬边界，直接阻断；
          命中缓存的步骤降为 ``WARNING``（本次不执行弛豫，只是复用已有结果）。
        * 依赖闭包**自动补齐的前置弛豫** → ``WARNING``：不是静默忽略，但也不阻断，
          否则任何依赖 ``structure_optimization`` 的静态计算都无法规划。用户要
          "真正只做静态"需提供已弛豫结构/命中缓存或显式指定静态配方。
        """
        if not any(calc.policy.allow_relax is False for calc in request.calculations):
            return []
        diagnostics: list[Diagnostic] = []
        for step in steps:
            recipe = self.registry.get(step.recipe_id)
            calc = _calc_for_recipe(recipe, calc_by_type, request)
            if calc.policy.allow_relax is not False:
                continue
            templates = {item.name: item for item in recipe.engine_recipe(self.engine.name).steps}
            template = templates.get(step.step_name)
            if template is None:  # pragma: no cover - build_step_graph 只造合法步骤
                continue
            declarations = relaxation_declarations(
                template, calculation_type=recipe.calculation_type
            )
            if not declarations:
                continue
            evidence = "、".join(declarations)
            direct = recipe.calculation_type in calc_by_type
            if direct and step.cache_hit:
                severity = Severity.WARNING
                message = (
                    f"策略 allow_relax=false，但步骤 {step.id}（配方 {recipe.id}）"
                    f"声明了弛豫（{evidence}）；该步骤命中缓存、本次不会执行弛豫，"
                    "但计划仍复用它的结果"
                )
            elif direct:
                severity = Severity.ERROR
                message = (
                    f"策略 allow_relax=false，但计划步骤 {step.id}（配方 {recipe.id}）"
                    f"声明了弛豫：{evidence}。若只想做静态计算，请改用已弛豫的结构"
                    "（命中缓存或显式选择静态配方），或允许弛豫（allow_relax=true）"
                )
            elif step.cache_hit:
                continue
            else:
                severity = Severity.WARNING
                message = (
                    f"策略 allow_relax=false 只约束直接请求的计算类型；依赖闭包自动"
                    f"补齐的前置弛豫步骤 {step.id}（配方 {recipe.id}，{evidence}）"
                    "仍会执行。要真正只做静态计算，请提供已弛豫结构（或命中缓存）"
                    "并显式指定静态配方"
                )
            diagnostics.append(
                Diagnostic(
                    code="allow_relax_disabled",
                    severity=severity,
                    message=message,
                    hint=("把 policy.allow_relax 设为 true，或改用不弛豫的配方/已弛豫结构"),
                    context={
                        "step": step.id,
                        "recipe": recipe.id,
                        "declarations": declarations,
                        "direct_request": direct,
                        "cache_hit": step.cache_hit,
                    },
                )
            )
        return diagnostics

    def _cost_guard(
        self,
        steps: Sequence[PlanStep],
        *,
        request: Request,
        resolved_recipes: Sequence[Recipe],
    ) -> list[Diagnostic]:
        """成本守卫（设计文档 §8.1、§3.4 cost_guard）。

        两层，**口径不同，不能混**（复核建议 4）：

        * **计划级**：本次实际要花的总机时 vs **平台**
          ``resources.max_cost_core_hours``。
        * **计算级**：按请求里的 :class:`CalcSpec` 分组求和，与**该计算**的
          ``policy.max_cost_core_hours``（与平台配额取较小值）比。用户上限是"这个
          计算"的预算，不是整份计划的预算——拿所有步骤的最小上限去卡计划总额，会把
          "一条 3 core·h 的计算 + 一条 1000 core·h 的计算、用户只给前者限 3" 错判成
          整份计划超配额。依赖闭包自动补齐的前置步骤归属到依赖它的计算
          （共享前置同时计入各依赖方，偏保守）。平台更紧时计划级诊断已覆盖，这里
          不重复报。

        注意与 ``selector`` 的 ``platform_fit`` 的分工：那里比的是"单个配方的资源画像
        装不装得下"（选择期），这里比的是"本次要花的机时"（规划期）。

        P2-01 起命中缓存的作业**不计入**本次配额：它们不会被提交、不花机时。
        计划总机时（``ExecutionPlan.total_core_hours``）仍按全量展示，那是对
        "从零算一遍"的成本报价；这里比的是本次**实际要花**的。
        """
        diagnostics: list[Diagnostic] = []
        pool = self.platform.resources
        executed = [step for step in steps if not step.cache_hit]
        skipped = len(steps) - len(executed)
        total = sum(step.estimated_core_hours for step in executed)
        platform_limit = pool.max_cost_core_hours

        def skipped_note() -> str:
            return f"；{skipped} 个作业命中缓存，已不计入本次配额" if skipped else ""

        # ① 计划级：平台配额是整份计划唯一的总量上限。
        if platform_limit is not None and total > platform_limit:
            diagnostics.append(
                Diagnostic(
                    code="cost_guard",
                    severity=Severity.ERROR,
                    message=(
                        f"本次计划预估 {total:.1f} core·h 超出平台 {self.platform.name} 配额 "
                        f"{platform_limit:.1f} core·h（resources.max_cost_core_hours）"
                        + skipped_note()
                    ),
                    hint="分片提交、降低精度档（accuracy=fast）或提高平台配额",
                    context={
                        "scope": "plan",
                        "estimated_core_hours": total,
                        "limit": platform_limit,
                        "skipped_cached_steps": skipped,
                    },
                )
            )

        # ② 计算级：用户策略上限属于单个 CalcSpec（含它依赖闭包里的前置步骤）。
        owners = self._recipe_owners(request, resolved_recipes)
        steps_by_id = {step.id: step for step in steps}
        for calc in request.calculations:
            cap = calc.policy.max_cost_core_hours
            if cap is None:
                continue
            owned_ids = sorted(
                step.id
                for step in executed
                if calc.calculation_type in owners.get(step.recipe_id, ())
            )
            group_total = sum(steps_by_id[step_id].estimated_core_hours for step_id in owned_ids)
            effective = min(cap, platform_limit) if platform_limit is not None else cap
            if group_total <= effective:
                continue
            if platform_limit is not None and cap >= platform_limit:
                continue  # 平台更紧：计划级诊断已按平台配额报过
            source = (
                f"（取平台配额 {platform_limit:.1f} 与用户的较小值）"
                if platform_limit is not None
                else ""
            )
            diagnostics.append(
                Diagnostic(
                    code="cost_guard",
                    severity=Severity.ERROR,
                    message=(
                        f"计算类型 {calc.calculation_type!r} 预估 {group_total:.1f} core·h "
                        f"超出用户策略 max_cost_core_hours={cap:.1f} core·h"
                        f"{source}" + skipped_note()
                    ),
                    hint="降低该计算的精度档/体系规模，或提高 policy.max_cost_core_hours",
                    context={
                        "scope": "calculation",
                        "calculation_type": calc.calculation_type,
                        "estimated_core_hours": group_total,
                        "limit": effective,
                        "user_limit": cap,
                        "steps": owned_ids,
                        "skipped_cached_steps": skipped,
                    },
                )
            )
        return diagnostics

    def _recipe_owners(
        self, request: Request, resolved_recipes: Sequence[Recipe]
    ) -> dict[str, list[str]]:
        """配方 id → 依赖它的请求计算类型（成本归属用，复核建议 4）。

        从每个计算**选中的配方**沿 ``prerequisite_recipes()`` 向下走，把前置配方
        标记成该计算的成本归属。共享前置会同时属于多个计算（重复计入各自预算，
        偏保守——宁可早报也不漏报）。
        """
        by_id = {recipe.id: recipe for recipe in resolved_recipes}
        owners: dict[str, list[str]] = {}
        for calc in request.calculations:
            selection = self.selections.get(calc.calculation_type)
            if selection is None or selection.chosen is None:  # pragma: no cover - _select 保证
                continue
            pending = [selection.chosen]
            seen: set[str] = set()
            while pending:
                recipe_id = pending.pop()
                if recipe_id in seen:
                    continue
                seen.add(recipe_id)
                bucket = owners.setdefault(recipe_id, [])
                if calc.calculation_type not in bucket:
                    bucket.append(calc.calculation_type)
                recipe = by_id.get(recipe_id)
                if recipe is None:  # pragma: no cover - 闭包只含已加载配方
                    continue
                pending.extend(recipe.prerequisite_recipes())
        return owners


def normalize_incar_keys(
    parameters: dict[str, Any], *, is_engine_tag: Callable[[str], bool]
) -> dict[str, Any]:
    """消掉引擎输入标签的**同义不同大小写**重复键，保留**最后写入**的那份。

    为什么必须做：参数是按"平台 → 配方模板 → modifiers → 用户"逐层 ``_assign``
    覆盖的，但覆盖是按**大小写敏感**的键做的。于是 ``step.incar`` 里的
    ``ISMEAR: 0`` 与 modifier 里的 ``ismear: -5`` 会**同时存在**，渲染器按插入序
    取值 ⇒ 先插入的 ``ISMEAR: 0`` 赢，物理修饰被静默丢弃（金属被当成半导体）。
    （``selector.parameters._assign`` 拿到引擎的标签判定后已经会归一，这里是
    不依赖引擎适配器时的兜底。）

    ``is_engine_tag`` 由**调用方**注入（一般是 ``engine.is_known_tag``）：
    ``planner/`` 不得 import ``engines/``（设计文档 §2.1），而"标签名怎么拼"
    是引擎的知识。
    """
    last_position: dict[str, int] = {}
    for index, key in enumerate(parameters):
        if is_engine_tag(key):
            last_position[key.upper()] = index
    if not last_position:
        return dict(parameters)

    result: dict[str, Any] = {}
    for index, (key, value) in enumerate(parameters.items()):
        if is_engine_tag(key) and last_position[key.upper()] != index:
            continue  # 被更靠后写入的同义键覆盖
        result[key] = value
    return result


#: 0.1.0 起公开的**英式**拼写别名，保留到下一个主版本（0.2.0 起推荐
#: :func:`normalize_incar_keys`；两者是同一个函数对象，不是第二份实现）。
normalise_incar_keys = normalize_incar_keys


def relaxation_declarations(step: EngineStep, *, calculation_type: str | None = None) -> list[str]:
    """返回步骤模板里"会动离子/晶胞"的**声明证据**；空表 = 判为静态（M-3b）。

    这是 engine-neutral 的**启发式**，不是物理真值：真正的合法性仍由引擎校验器
    兜底（例如 VASP 对 IBRION/ISIF/NSW 组合的校验）。规则（引擎输入键大小写
    不敏感，对应 :class:`assayer.registry.schema.EngineStep` 的 ``incar`` 槽）：

    1. ``IBRION`` 显式给出时**以它为准**：
       ``-1`` = 固定离子做静态/非自洽（**忽略 ISIF/NSW**——静态步写
       ``ISIF=2``/``NSW=1`` 是常见且合法的，见 ``phonon_forces``）；
       ``5/6/8`` = 有限位移或 DFPT 响应（弹性/介电/力常数，**不是弛豫**，见
       ``phonon_finite_displacement`` 的 ``born_charges``/``frozen_phonon_forces``）；
       其余值（0/1/2/3/4/7/…）= 弛豫/MD，记为证据；
    2. 没给 ``IBRION`` 时，``ISIF`` 存在或 ``NSW`` > 0 视为弛豫声明
       （有最大离子步数、作者在考虑晶胞/离子自由度）；
    3. ``calculation`` 属于弛豫/MD 类（QE 的 ``relax``/``vc-relax``/``md*``）；
    4. ``calculation_type`` 名字含 ``relax``/``optimi``/``md``（配方层意图；
       步骤模板没写 VASP 标签时仍能认出"这个计算类型本身就是弛豫"）。

    对内置配方的分类结论（48 个 VASP 步骤逐条核过，测试参数化钉住）：判为弛豫
    的步骤只出现在 ``adsorption``（2）、``cohp``、``defect_charged``、
    ``defect_neutral``、``elastic_tensor``（``relax_reference`` 一条；
    ``elastic_tensor`` 步 ``IBRION=6`` 是响应）、``formation_energy``（2）、
    ``heterostructure``、``neb``（3）、``phonon_finite_displacement``
    （``relax_supercell``；``born_charges``/``frozen_phonon_forces`` 是响应）、
    ``structure_optimization``（2）、``surface_energy``、``vdw_structure``、
    ``workfunction``；``phonon_forces`` 的 ``IBRION=-1/ISIF=2/NSW=1`` 判为静态。

    返回的字符串直接进诊断消息，让用户看见"哪一条声明"触发了拒绝。
    """
    incar = {str(key).strip().upper(): value for key, value in step.incar.items()}
    evidence: list[str] = []
    ibrion = _as_int(incar.get("IBRION"))
    if ibrion is not None:
        # -1 = 静态（ISIF/NSW 无意义）；5/6/8 = 位移/响应（不是弛豫）。
        if ibrion != -1 and ibrion not in _DISPLACEMENT_IBRION:
            evidence.append(f"IBRION={ibrion}")
    else:
        if "ISIF" in incar:
            evidence.append(f"ISIF={incar['ISIF']}")
        nsw = _as_int(incar.get("NSW"))
        if nsw is not None and nsw > 0:
            evidence.append(f"NSW={nsw}")
    calculation = incar.get("CALCULATION")
    if isinstance(calculation, str) and calculation.strip().lower() in _RELAX_CALCULATION_VALUES:
        evidence.append(f"calculation={calculation.strip()}")
    if calculation_type and any(
        marker in calculation_type.lower() for marker in _RELAX_TYPE_MARKERS
    ):
        evidence.append(f"calculation_type={calculation_type}")
    return evidence


def _fallback_fingerprint_view(
    parameters: Mapping[str, Any], keys: Sequence[str]
) -> dict[str, Any]:
    """引擎未实现 ``fingerprint_view`` 时的本地兜底：大小写不敏感按名精确取键。

    它**只**为兼容未实现该方法的引擎而存在：别名/复合键（VASP 的
    ``KPOINTS_density``→网格、``LDAU``→四个标签、``POTCAR_hash``→赝势哈希）只有
    引擎自己知道，兜底不做猜测。缺键写 ``None`` 而不是省略——"声明了就一定进键"
    必须可证，省略会让"白名单里的键没生效"从缓存键上看不出来。
    """
    lowered = {str(name).lower(): value for name, value in parameters.items()}
    return {key: lowered.get(str(key).lower()) for key in keys}


def _user_explicit_parameter_keys(
    user_overrides: Mapping[str, Any], parameters: Mapping[str, Any]
) -> list[str]:
    """用户显式给出的参数（``options``/``policy``/``--select``）→ 已解析参数里的键名。

    ``trace.user_overrides`` 用用户/语义写法（可能是小写 ``ediff``、``lsorbit``、
    ``dispersion``），``parameters`` 里是归一后的键（``EDIFF``/``LSORBIT``/…）；
    这里按大小写不敏感映射到**实际存在的键名**，引擎投影才能取到值（取不到的键仍按
    原写法传下去，引擎别名可能认识它）。运维键被过滤：用户显式调 ``NCORE`` 是调度
    选择，不是物理输入，不能让核数布局重新进入 cache_key。
    """
    actual = {str(name).lower(): str(name) for name in parameters}
    keys: list[str] = []
    seen: set[str] = set()
    for raw in user_overrides:
        name = str(raw)
        lowered = name.lower()
        if lowered in _OPERATIONAL_FINGERPRINT_KEYS:
            continue
        resolved_name = actual.get(lowered, name)
        if resolved_name.lower() in seen:
            continue
        seen.add(resolved_name.lower())
        keys.append(resolved_name)
    return keys


def _merge_fingerprint_keys(declared: Sequence[str], explicit: Sequence[str]) -> list[str]:
    """配方白名单 ∪ 用户显式键（保序、大小写不敏感去重；P-2 复核必修 1）。"""
    merged: list[str] = []
    seen: set[str] = set()
    for key in [*declared, *explicit]:
        lowered = str(key).lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        merged.append(str(key))
    return merged


def _as_int(value: Any) -> int | None:
    """VASP 标签值（``"2"``/``2``/``2.0``）→ int；不可解析返回 ``None``。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _selection_payload(selection: Selection | None) -> dict[str, Any]:
    """解释报告里"这个作业属于哪次选择"的摘要（进 ``PlanStep.extra``）。"""
    if selection is None:
        return {}
    decision = selection.decision
    chosen = decision.chosen_recipe_id or selection.requested_recipe
    return {
        "calculation_type": selection.calculation_type,
        "chosen": chosen,
        "chosen_by": selection.chosen_by,
        "confidence": decision.confidence,
        "status": decision.status,
        "conclusion": decision.conclusion,
        "candidates": [
            {
                "recipe_id": c.recipe_id,
                "total": c.total,
                "factors": c.factors,
                "reasons": c.reasons,
                "risks": c.risks,
            }
            for c in selection.explanation.ranked
        ],
        "rejected": [
            {"recipe_id": c.recipe_id, "reasons": c.rejection_reasons}
            for c in selection.explanation.rejected
        ],
        "closure": selection.closure.recipe_ids,
        "modifier_traces": selection.explanation.modifier_traces,
    }


def _namespace(material: MaterialSpec) -> str:
    """作业 id 的命名空间（设计文档 §4 的例子是 ``LiFePO4/opt_cell``）。"""
    return material.reduced_formula


def _selection_report(selection: Selection) -> SelectionReport:
    """把选择结果投影成计划里的 :class:`SelectionReport`（**同一份事实，两个视图**）。

    ``ExecutionPlan`` 是落盘并跨会话重读的对象，所以 ``selection_report`` 保留
    稳定的字段（分数/置信度/理由/风险）；完整解释（含闭包来源、参数轨迹）
    随 ``PlanStep.extra["selection"]`` 一起写盘，``plan --explain`` 直接渲染它。
    """
    decision = selection.decision
    scores: list[RecipeScore] = []
    for candidate in selection.explanation.ranked:
        scores.append(
            RecipeScore(
                recipe_id=candidate.recipe_id,
                recipe_version=candidate.version,
                total=candidate.total,
                breakdown=dict(candidate.factors),
                # 打分理由来自 factors（比"选中 X"这类结论句有用得多）
                reasons=list(candidate.reasons),
                risks=list(candidate.risks),
                estimated_core_hours=candidate.estimated_core_hours,
            )
        )
    for candidate in selection.explanation.rejected:
        scores.append(
            RecipeScore(
                recipe_id=candidate.recipe_id,
                recipe_version=candidate.version,
                total=0.0,
                rejected=True,
                rejection_reasons=list(candidate.rejection_reasons),
            )
        )
    return SelectionReport(
        scores=scores,
        chosen_recipe_id=decision.chosen_recipe_id or selection.requested_recipe,
        confidence=decision.confidence,
        requires_explicit_selection=decision.requires_explicit_selection,
        notes=[
            decision.conclusion,
            f"闭包顺序：{' → '.join(selection.closure.recipe_ids) or '（无）'}",
            *[str(item.get("message")) for item in selection.closure.diagnostics[:5]],
        ],
    )


def _calc_for_recipe(
    recipe: Recipe, calc_by_type: dict[str, CalcSpec], request: Request
) -> CalcSpec:
    if recipe.calculation_type in calc_by_type:
        return calc_by_type[recipe.calculation_type]
    # 前置配方（如 structure_optimization）没有直接出现在请求里：
    # 用请求里第一条计算作为策略来源，保证 accuracy/functional 等意图不会丢。
    return next(iter(request.calculations))


def _mark_cache_hit(step: PlanStep, cached: CachedResult) -> None:
    """把一次 CAS 命中写进计划：布尔标记 + 证据（能量/来源）+ 计划级汇总。

    证据只放**摘要**（能量、band gap、缓存时间、来源 run/job），不放 ``ParsedResult``
    全文：计划要落盘并由 ``submit --plan`` 重读，塞整份结果会让 plan.json 变成
    第二份结果库，且一旦缓存更新就与 CAS 分叉。
    """
    step.cache_hit = True
    step.extra["cache"] = {
        "cache_key": cached.cache_key,
        "converged": cached.result.get("converged"),
        "energy_ev": cached.energy_ev,
        "band_gap_ev": cached.result.get("band_gap_ev"),
        "cached_at": cached.provenance.get("cached_at"),
        "run_id": cached.provenance.get("run_id"),
        "remote_job_id": cached.provenance.get("remote_job_id"),
    }


def _cache_summary(steps: Sequence[PlanStep]) -> dict[str, Any]:
    """计划级缓存汇总（写进 ``ExecutionPlan.metadata["cache"]``，不进指纹）。"""
    hits = [step for step in steps if step.cache_hit]
    return {
        "hits": [step.id for step in hits],
        "hit_count": len(hits),
        "skipped_core_hours": round(sum(step.estimated_core_hours for step in hits), 4),
    }


def plan_for_material(
    registry: RecipeRegistry,
    platform: PlatformSpec,
    engine: EngineAdapterLike,
    material: MaterialSpec,
    calculations: list[CalcSpec],
    *,
    request_id: str | None = None,
    engine_version: str | None = None,
    scoring: ScoringConfig | dict[str, Any] | None = None,
    cache_lookup: CacheLookup | None = None,
    use_cache: bool = True,
) -> ExecutionPlan:
    """便捷入口：材料 + 计算列表 → 计划。"""
    request = Request(
        material=material,
        calculations=calculations,
        platform=platform.name,
    )
    planner = Planner(
        registry,
        platform,
        engine,
        engine_version=engine_version,
        scoring=scoring,
        cache_lookup=cache_lookup,
    )
    return planner.plan(request, request_id=request_id, use_cache=use_cache)


__all__ = [
    "CacheLookup",
    "CachedResult",
    "EngineAdapterLike",
    "Planner",
    "PlatformAdapterLike",
    "normalise_incar_keys",
    "normalize_incar_keys",
    "plan_for_material",
    "relaxation_declarations",
]
