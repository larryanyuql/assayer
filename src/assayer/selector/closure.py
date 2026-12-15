"""依赖闭包：递归展开 ``depends_on`` → 拓扑有序的配方序列（设计文档 §3.2.2 Step 2）。

四件事，对应任务 P1-03 的四条验收：

1. **递归展开**：``depends_on[].recipe`` 与 ``applicability.requires_prerequisite``
   两种前置声明都展开（前者带产物传递，后者只是"必须先有"）。
2. **环检测**：自环与跨配方环都在选择期报 :class:`DependencyCycleError`，消息里带环路径。
3. **缺失前置**：按 :data:`ClosurePolicy` 处理——
   ``auto`` 从注册表**自动补齐**（登记进报告的 ``added``，用户能看见机时预算怎么涨的）、
   ``confirm`` 抛 :class:`MissingPrerequisiteError` 要求显式确认、``strict`` 同样报错但措辞更硬。
4. **产物绑定**：把 ``depends_on[].pass_to`` 归一化成 ``inputs_from``，让规划器不必再解释一遍。

与 ``planner/dag.py`` 的分工：本模块只决定**要哪些配方、按什么顺序**；把配方展开成
带 stage 的步骤图仍然由 ``planner`` 负责（那是规划器的职责，见设计文档 §3.3.1）。

:class:`DependencyCycleError` / :class:`MissingPrerequisiteError` 与 ``planner/dag.py``
抛的是**同一对类**（唯一定义在 :mod:`assayer.errors`），所以调用方用任一包导出的类
都能同时捕获选择期与规划期的错误。
"""

from __future__ import annotations

import graphlib
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from assayer.errors import DependencyCycleError, MissingPrerequisiteError
from assayer.registry.schema import Recipe

#: 产物 → 下游输入名（与 ``planner.dag.DEFAULT_PASS_TO`` 同一套约定，此处只做归一化展示）
DEFAULT_PASS_TO: dict[str, str] = {
    "CONTCAR": "poscar",
    "CHGCAR": "chgcar",
    "WAVECAR": "wavecar",
    "vasprun.xml": "vasprun",
}

#: 闭包策略。``confirm``/``strict`` 当前与 ``auto`` 走同一实现（只在"前置不在注册表"
#: 时的报错文案上不同），保留是因为这是公开 API 的策略枚举、且表达未来语义；CLI 目前
#: 不暴露该参数（始终 ``auto``）——真要区别时再实现，而不是让用户以为选了有效
#: （V-10 复核结论，2026-12-13）。
ClosurePolicyName = Literal["auto", "confirm", "strict"]


class ClosureNode(BaseModel):
    """闭包里的一个配方。

    不是 frozen 的：``level``（拓扑层级）要在建完节点列表后由
    :func:`_assign_levels` 统一回填——逐个算需要先知道前置的 level。
    """

    model_config = ConfigDict(extra="forbid")

    recipe_id: str
    calculation_type: str
    version: str
    depth: int = Field(
        default=0, ge=0, description="DFS 深度：0 = 用户直接点名；>0 = 由前置展开进来"
    )
    level: int = Field(
        default=0, ge=0, description="拓扑层级（stage）：前置为 0，后继按最长路径 +1"
    )
    requested: bool = Field(default=False, description="用户是否直接点名")
    required_by: tuple[str, ...] = Field(default_factory=tuple, description="谁把它拉进来的")
    prerequisites: tuple[str, ...] = Field(
        default_factory=tuple,
        description="它依赖谁（真依赖边，用于拓扑复核与 stage 分配）",
    )
    inputs_from: dict[str, list[str]] = Field(
        default_factory=dict, description="输入名 → [上游配方:产物]"
    )
    outputs: tuple[str, ...] = Field(default_factory=tuple)

    @property
    def added(self) -> bool:
        return not self.requested


class ClosureResult(BaseModel):
    """闭包展开结果（拓扑有序：前置在前）。"""

    model_config = ConfigDict(extra="forbid")

    nodes: list[ClosureNode] = Field(default_factory=list)
    policy: ClosurePolicyName = "auto"
    diagnostics: list[dict[str, Any]] = Field(
        default_factory=list, description="自动补齐等需要用户知道的事"
    )

    @property
    def recipe_ids(self) -> list[str]:
        return [n.recipe_id for n in self.nodes]

    @property
    def added(self) -> list[ClosureNode]:
        """非用户点名、由闭包补齐的配方。"""
        return [n for n in self.nodes if n.added]

    @property
    def stages(self) -> list[list[str]]:
        """拓扑层级分组（同一 stage 内互不依赖，可并行）。

        用的是 :attr:`ClosureNode.level`（最长路径层级）而**不是** ``depth``：
        ``depth`` 是 DFS 深度，"用户点名的配方"永远是 0，把它当 stage 会让
        前置排在后继后面。
        """
        by_level: dict[int, list[str]] = {}
        for node in self.nodes:
            by_level.setdefault(node.level, []).append(node.recipe_id)
        return [by_level[key] for key in sorted(by_level)]

    def prerequisites_of(self, recipe_id: str) -> list[str]:
        """该配方的真依赖（"它依赖谁"），用于拓扑复核与下游解释。"""
        for node in self.nodes:
            if node.recipe_id == recipe_id:
                return list(node.prerequisites)
        raise KeyError(f"闭包里没有配方 {recipe_id!r}")


def resolve_closure(
    recipe_ids: list[str],
    *,
    registry: Any,
    policy: ClosurePolicyName = "auto",
    requested_types: dict[str, str] | None = None,
) -> ClosureResult:
    """把用户点名的配方展开成完整闭包。

    ``registry`` 需要提供 ``__contains__`` 与 ``get``（:class:`RecipeRegistry` 都满足）；
    ``requested_types`` 是"计算类型 → 该类型的用户点名配方 id"，用于判断
    ``requires_prerequisite`` 是否**已经被这次请求覆盖**（覆盖了就不重复加）。
    """
    overrides: dict[str, str] = dict(requested_types or {})
    diagnostics: list[dict[str, Any]] = []
    order: list[str] = []
    state: dict[str, int] = {}  # 0 = 未访问, 1 = 访问中, 2 = 已完成
    depths: dict[str, int] = {}
    #: 前置 → 谁需要它（"toy_parent 被 toy_child 要求"）。用于解释报告，**不是**依赖边。
    required_by: dict[str, list[str]] = {}
    #: 配方 → 它依赖谁。**这才是依赖边**，拓扑复核与 stage 分配都用它。
    prerequisites: dict[str, list[str]] = {}
    inputs_from: dict[str, dict[str, list[str]]] = {}
    outputs: dict[str, tuple[str, ...]] = {}

    def visit(
        recipe_id: str,
        *,
        depth: int,
        requester: str | None,
        stack: tuple[str, ...],
    ) -> None:
        depths[recipe_id] = max(depths.get(recipe_id, 0), depth)
        if requester is not None:
            required_by.setdefault(recipe_id, []).append(requester)
        if state.get(recipe_id) == 2:
            return
        if state.get(recipe_id) == 1:
            cycle = " → ".join([*stack[stack.index(recipe_id) :], recipe_id])
            raise DependencyCycleError(f"配方依赖成环：{cycle}")
        recipe = _lookup(registry, recipe_id, policy=policy)
        state[recipe_id] = 1
        stack = (*stack, recipe_id)

        # 前置来源一：depends_on（带产物传递）
        for dependency in recipe.depends_on:
            upstream = str(dependency["recipe"])
            prerequisites.setdefault(recipe_id, []).append(upstream)
            visit(upstream, depth=depth + 1, requester=recipe_id, stack=stack)
            _bind_products(
                inputs_from.setdefault(recipe_id, {}),
                upstream_id=upstream,
                dependency=dependency,
                upstream_outputs=outputs.get(upstream, ()),
            )
        # 前置来源二：applicability.requires_prerequisite（只是"必须先有"）
        for prerequisite in recipe.applicability.requires_prerequisite:
            if overrides.get(_type_of(registry, prerequisite)) == prerequisite:
                # 这次请求已经点了它：登记依赖关系，但不再递归（它由请求自己展开）
                prerequisites.setdefault(recipe_id, []).append(prerequisite)
                required_by.setdefault(prerequisite, []).append(recipe_id)
                continue
            prerequisites.setdefault(recipe_id, []).append(prerequisite)
            visit(prerequisite, depth=depth + 1, requester=recipe_id, stack=stack)

        state[recipe_id] = 2
        order.append(recipe_id)

    for recipe_id in recipe_ids:
        if state.get(recipe_id) != 2:
            visit(recipe_id, depth=0, requester=None, stack=())
        else:  # pragma: no cover - 同名重复请求
            depths[recipe_id] = 0

    nodes: list[ClosureNode] = []
    for recipe_id in order:
        recipe = registry.get(recipe_id)
        engine_outputs = _declared_outputs(recipe)
        outputs[recipe_id] = engine_outputs
        nodes.append(
            ClosureNode(
                recipe_id=recipe_id,
                calculation_type=recipe.calculation_type,
                version=recipe.version,
                depth=depths.get(recipe_id, 0),
                requested=recipe_id in set(recipe_ids),
                required_by=tuple(sorted(set(required_by.get(recipe_id, [])))),
                prerequisites=tuple(dict.fromkeys(prerequisites.get(recipe_id, []))),
                inputs_from=inputs_from.get(recipe_id, {}),
                outputs=engine_outputs,
            )
        )

    _assign_levels(nodes)
    diagnostics.extend(_order_diagnostics(nodes))
    result = ClosureResult(nodes=nodes, policy=policy, diagnostics=diagnostics)
    _verify_topological(result)
    return result


def _assign_levels(nodes: list[ClosureNode]) -> None:
    """按拓扑序给每个节点定层级：``level = max(前置 level) + 1``。

    ``nodes`` 已经是拓扑序（前置在前），所以一趟线性扫描即可。
    """
    by_id = {node.recipe_id: node for node in nodes}
    for node in nodes:
        parents = [by_id[parent] for parent in node.prerequisites if parent in by_id]
        node.level = 0 if not parents else 1 + max(parent.level for parent in parents)


def topological_order(recipe_ids: list[str], *, registry: Any) -> list[str]:
    """只要顺序（不做产物绑定的轻量入口）。成环即抛错。"""
    return resolve_closure(recipe_ids, registry=registry).recipe_ids


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def _lookup(registry: Any, recipe_id: str, *, policy: ClosurePolicyName) -> Recipe:
    if recipe_id in registry:
        recipe: Recipe = registry.get(recipe_id)
        return recipe
    known = ", ".join(getattr(registry, "ids", lambda: [])()) or "（空）"
    message = f"缺少前置配方 {recipe_id!r}：它既不在注册表里，也没被这次请求点名。现有配方：{known}"
    if policy == "auto":
        raise MissingPrerequisiteError(message + "；auto 只能补齐注册表里已有的前置")
    raise MissingPrerequisiteError(message + "；请显式加入计划（或把该配方放进 recipes/ 层）")


def _type_of(registry: Any, recipe_id: str) -> str:
    if recipe_id in registry:
        return str(registry.get(recipe_id).calculation_type)
    return recipe_id


def _declared_outputs(recipe: Recipe) -> tuple[str, ...]:
    """配方声明的产物（各引擎步骤 ``depends_on`` 的 ``outputs`` 汇总，去重保序）。"""
    collected: list[str] = []
    for dependency in recipe.depends_on:
        for produced in dependency.get("outputs") or []:
            if str(produced) not in collected:
                collected.append(str(produced))
    return tuple(collected)


def _bind_products(
    sink: dict[str, list[str]],
    *,
    upstream_id: str,
    dependency: dict[str, Any],
    upstream_outputs: tuple[str, ...],
) -> None:
    pass_to = dependency.get("pass_to") or {}
    produced_list = [str(p) for p in (dependency.get("outputs") or upstream_outputs)]
    for produced in produced_list:
        local_name = str(pass_to.get(produced, DEFAULT_PASS_TO.get(produced, produced)))
        reference = f"{upstream_id}:{produced}"
        sink.setdefault(local_name, [])
        if reference not in sink[local_name]:
            sink[local_name].append(reference)


def _order_diagnostics(nodes: list[ClosureNode]) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    for node in nodes:
        if node.added:
            diagnostics.append(
                {
                    "code": "prerequisite_added",
                    "recipe": node.recipe_id,
                    "required_by": list(node.required_by),
                    "message": (
                        f"为满足前置要求，自动加入配方 {node.recipe_id}"
                        f"（由 {', '.join(node.required_by) or '直接请求'} 要求）"
                    ),
                }
            )
    return diagnostics


def _verify_topological(result: ClosureResult) -> None:
    """用 graphlib 复核一次：本模块算出来的顺序必须真的是拓扑序。

    自证式检查——顺序错会让下游作业永远等不到输入，而这种错在下游很难定位。
    用的是 ``prerequisites``（真依赖边），**不是** ``required_by``（"谁把我拉进来的"，
    方向相反：把它当依赖边会伪造出环）。

    ``sorter.add(node_id)`` 必须对**每个**节点都调一次：只加依赖边的话，
    无前置的节点不会进入 sorter，``static_order()`` 的长度就对不上。
    """
    sorter: graphlib.TopologicalSorter[str] = graphlib.TopologicalSorter()
    positions = {node.recipe_id: index for index, node in enumerate(result.nodes)}
    for node in result.nodes:
        sorter.add(node.recipe_id, *node.prerequisites)
    try:
        order = list(sorter.static_order())
    except graphlib.CycleError as exc:  # pragma: no cover - visit() 已经抓过环
        raise DependencyCycleError(f"配方依赖成环：{exc.args}") from exc
    for parent, child in _edges(result):
        if positions[parent] >= positions[child]:
            raise DependencyCycleError(  # pragma: no cover - 防御
                f"闭包顺序不是拓扑序：{parent} 排在 {child} 之后"
            )
    if len(order) != len(result.nodes):  # pragma: no cover - 防御
        raise DependencyCycleError("闭包里存在未展开的节点")


def _edges(result: ClosureResult) -> list[tuple[str, str]]:
    """依赖边 ``(前置, 后继)``。"""
    ids = {node.recipe_id for node in result.nodes}
    return [
        (parent, node.recipe_id)
        for node in result.nodes
        for parent in node.prerequisites
        if parent in ids
    ]


__all__ = [
    "DEFAULT_PASS_TO",
    "ClosureNode",
    "ClosurePolicyName",
    "ClosureResult",
    "DependencyCycleError",
    "MissingPrerequisiteError",
    "resolve_closure",
    "topological_order",
]
