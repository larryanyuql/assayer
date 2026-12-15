"""作业 DAG：配方依赖闭包展开、拓扑排序、环检测、产物绑定（设计文档 §3.3.1）。

P0 的最小实现覆盖三件事：

1. **配方内**：``engines.<engine>.steps[].depends_on_step`` → 串行链；
2. **配方间**：``depends_on[].recipe`` → 前一个配方最后一个步骤的产物
   （``CONTCAR/CHGCAR/WAVECAR``）注入后一个配方的第一个步骤；
3. **环**：自环与跨配方的环都必须在规划期报错，而不是让作业永远排队等自己。

缺失前置（``depends_on`` 指向不存在的配方）在此报错——**静默补齐是禁止的**：
它会悄悄改变用户的机时预算（设计文档 §3.2.2 Step 2 要求"自动补齐或要求用户确认"，
P0 阶段选择"要求确认"，即报错并给出可用配方列表）。

:class:`DependencyCycleError` / :class:`MissingPrerequisiteError` 与
``selector/closure.py`` 抛的是**同一对类**（唯一定义在 :mod:`assayer.errors`），
所以调用方用任一包导出的类都能同时捕获选择期与规划期的错误。
"""

from __future__ import annotations

import graphlib
from dataclasses import dataclass, field
from typing import Any

from assayer.errors import DependencyCycleError, MissingPrerequisiteError
from assayer.registry.schema import Recipe

#: 步骤间传递的产物 → 下一步骤的输入名（设计文档 §3.2.1 depends_on.pass_to）
DEFAULT_PASS_TO: dict[str, str] = {
    "CONTCAR": "poscar",
    "CHGCAR": "chgcar",
    "WAVECAR": "wavecar",
    "vasprun.xml": "vasprun",
}


@dataclass
class StepNode:
    """DAG 节点：配方的某个步骤 + 它在依赖图里的位置。"""

    id: str
    recipe: Recipe
    step_name: str
    engine: str
    depends_on: list[str] = field(default_factory=list)
    inputs_from: dict[str, list[str]] = field(default_factory=dict)
    outputs: list[str] = field(default_factory=list)
    stage: int = 0

    def recipe_step(self) -> Any:
        """对应的配方步骤（``EngineStep``）；引擎渲染时需要它的模板。"""
        for step in self.recipe.engine_recipe(self.engine).steps:
            if step.name == self.step_name:
                return step
        raise KeyError(f"配方 {self.recipe.id!r} 没有步骤 {self.step_name!r}")


def resolve_recipe_closure(
    recipe_ids: list[str],
    lookup: Any,
) -> list[Recipe]:
    """递归展开 ``depends_on``，返回**拓扑有序**的配方列表（前置在前）。

    ``lookup`` 是 ``Callable[[str], Recipe]``（一般是 ``RecipeRegistry.get``）。
    """
    ordered: list[Recipe] = []
    visited: set[str] = set()
    in_progress: list[str] = []

    def visit(recipe_id: str) -> None:
        if recipe_id in visited:
            return
        if recipe_id in in_progress:
            cycle = " → ".join([*in_progress[in_progress.index(recipe_id) :], recipe_id])
            raise DependencyCycleError(f"配方依赖成环：{cycle}")
        try:
            recipe = lookup(recipe_id)
        except KeyError as exc:
            raise MissingPrerequisiteError(str(exc)) from exc
        in_progress.append(recipe_id)
        for prerequisite in recipe.prerequisite_recipes():
            visit(prerequisite)
        in_progress.pop()
        visited.add(recipe_id)
        ordered.append(recipe)
        if recipe_id in recipe.prerequisite_recipes():
            # 自环（A depends_on A）不会在上面的 in_progress 检查里出现，
            # 因为 recipe_id 已 pop；单独抓一次
            raise DependencyCycleError(f"配方 {recipe_id!r} 依赖它自己")

    for rid in recipe_ids:
        visit(rid)
    return ordered


def build_step_graph(
    recipes: list[Recipe],
    *,
    engine: str,
    namespace: str,
) -> list[StepNode]:
    """把（已拓扑排序的）配方序列展开成步骤节点列表，并接好产物传递。"""
    nodes: list[StepNode] = []
    last_step_of_recipe: dict[str, str] = {}
    first_step_of_recipe: dict[str, str] = {}

    for recipe in recipes:
        engine_recipe = recipe.engine_recipe(engine)
        previous_in_recipe: str | None = None
        for step in engine_recipe.steps:
            node_id = f"{namespace}/{recipe.id}:{step.name}"
            node = StepNode(
                id=node_id,
                recipe=recipe,
                step_name=step.name,
                engine=engine,
                outputs=_step_outputs(step.name),
            )
            if previous_in_recipe is not None:
                node.depends_on.append(previous_in_recipe)
                # 配方内产物传递（P3-01 真实算例踩到）：``restart_from`` 写的是
                # "语义名 → 上游产物文件"（如 band 步的 ``{poscar: CONTCAR,
                # chgcar: CHGCAR}``）。不把它接进 ``inputs_from``，下游作业目录里
                # 就只有渲染出的空占位——``ICHARG=11`` 读不到 CHGCAR 会直接拒绝运行。
                for local_name, produced in (step.restart_from or {}).items():
                    node.inputs_from.setdefault(local_name, []).append(
                        f"{previous_in_recipe}:{produced}"
                    )
            nodes.append(node)
            if previous_in_recipe is None:
                first_step_of_recipe[recipe.id] = node_id
            previous_in_recipe = node_id
        last_step_of_recipe[recipe.id] = previous_in_recipe or ""

    # 配方间产物绑定：前置配方最后一个步骤 → 本配方第一个步骤
    by_id = {node.id: node for node in nodes}
    for recipe in recipes:
        for dependency in recipe.depends_on:
            upstream_recipe = str(dependency["recipe"])
            upstream_id = last_step_of_recipe.get(upstream_recipe)
            downstream_id = first_step_of_recipe.get(recipe.id)
            if not upstream_id or not downstream_id:
                raise MissingPrerequisiteError(
                    f"配方 {recipe.id!r} 依赖 {upstream_recipe!r}，但它不在本次展开结果里"
                )
            downstream = by_id[downstream_id]
            if upstream_id not in downstream.depends_on:
                downstream.depends_on.append(upstream_id)
            pass_to = dependency.get("pass_to") or {}
            outputs = dependency.get("outputs") or by_id[upstream_id].outputs
            for produced in outputs:
                local_name = str(pass_to.get(produced, DEFAULT_PASS_TO.get(produced, produced)))
                downstream.inputs_from.setdefault(local_name, []).append(
                    f"{upstream_id}:{produced}"
                )
    return nodes


def _step_outputs(step_name: str) -> list[str]:
    """步骤声明的产物（P0 阶段以小写步骤名约定，未来由配方显式声明）。"""
    mapping = {
        "relax_ions": ["CONTCAR", "CHGCAR"],
        "relax_cell": ["CONTCAR", "CHGCAR", "OUTCAR", "vasprun.xml"],
        "scf": ["CHGCAR", "WAVECAR", "OUTCAR"],
        "band": ["EIGENVAL", "OUTCAR"],
        "dos": ["DOSCAR", "OUTCAR"],
        "optics": ["vasprun.xml", "OUTCAR"],
    }
    return list(mapping.get(step_name, ["OUTCAR"]))


def topological_stages(nodes: list[StepNode]) -> list[list[str]]:
    """拓扑排序 → 并行分组（设计文档 §3.3.1 职责 1）。

    同一 stage 内的作业互不依赖，可并行提交（受平台 ``max_parallel_jobs`` 约束）。
    """
    sorter: graphlib.TopologicalSorter[str] = graphlib.TopologicalSorter()
    for node in nodes:
        sorter.add(node.id, *node.depends_on)
    try:
        generation = list(sorter.static_order())
    except graphlib.CycleError as exc:  # pragma: no cover - 上面已抓自环/配方环
        raise DependencyCycleError(f"步骤依赖成环：{exc.args}") from exc

    depth: dict[str, int] = {}
    by_id = {node.id: node for node in nodes}
    for node_id in generation:
        node = by_id[node_id]
        depth[node_id] = (
            0 if not node.depends_on else 1 + max(depth[parent] for parent in node.depends_on)
        )
        node.stage = depth[node_id]

    stages: dict[int, list[str]] = {}
    for node_id in generation:
        stages.setdefault(depth[node_id], []).append(node_id)
    return [stages[key] for key in sorted(stages)]


def merge_stages_with_existing(
    nodes: list[StepNode], base_stages: list[list[str]]
) -> list[list[str]]:
    """把已有计划的分组与本次展开合并（``plan`` 的增量场景用）。"""
    seen = {node.id for node in nodes}
    merged = [list(stage) for stage in base_stages]
    for node in sorted(nodes, key=lambda n: n.id):
        if node.id not in seen:  # pragma: no cover - 防御
            continue
        while len(merged) <= node.stage:
            merged.append([])
        if node.id not in merged[node.stage]:
            merged[node.stage].append(node.id)
    return merged
