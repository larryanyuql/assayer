"""``assayer recipes list`` —— 浏览配方及其适用条件（设计文档 §11、§3.2.1）。

四种视角：

* 全量列表（``--type`` / ``--layer`` 过滤）；
* **候选判定**（``--for <POSCAR>``）：命中的排前面，被淘汰的逐条给出**被哪条规则淘汰**
  ——这是"解释报告"的一部分（任务 P0-02 / P1-01 的判据）；
* **打分排序**（``--for <POSCAR> --type <计算类型>``）：直接跑选择核心
  （硬约束 → 闭包 → 参数解析 → 加权打分 → 解释），打印得分明细、机时估计、
  风险与淘汰原因，以及"是否需要显式 --select"（任务 P1-01 / P1-05 / P1-06）；
* 单配方详情（``--show <id>``）：参数模板、modifiers、适用条件、依赖、来源层。
"""

from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from assayer.cli.context import AppContext
from assayer.models.calc import CalcSpec
from assayer.models.material import MaterialSpec
from assayer.registry.loader import LAYER_BUILTIN, LAYER_PROJECT, LAYER_USER
from assayer.registry.schema import CALCULATION_TYPES, Recipe

LAYER_CHOICES = (LAYER_BUILTIN, LAYER_USER, LAYER_PROJECT)


def run_recipes_list(
    context: AppContext,
    *,
    console: Console,
    calculation_type: str | None = None,
    poscar: str | None = None,
    show: str | None = None,
    engine: str | None = None,
    layer: str | None = None,
    scored: bool = False,
) -> int:
    registry = context.registry
    if show:
        try:
            recipe = registry.get(show)
        except KeyError as exc:
            console.print(f"[red]{exc}[/red]")
            return 1
        _print_recipe(console, recipe, registry)
        return 0

    if calculation_type is not None and calculation_type not in CALCULATION_TYPES:
        console.print(
            f"[red]未知计算类型 {calculation_type!r}[/red]；合法值（设计文档 §5）："
            f"{', '.join(CALCULATION_TYPES)}"
        )
        return 1

    recipes = registry.filter_by_type(calculation_type)
    if layer:
        if layer not in LAYER_CHOICES:
            console.print(f"[red]未知层 {layer!r}[/red]；合法值：{', '.join(LAYER_CHOICES)}")
            return 1
        recipes = [r for r in recipes if r.source_layer == layer]
    if not recipes:
        console.print(
            f"[yellow]没有配方（过滤条件：type={calculation_type!r}, layer={layer!r}）；"
            f"已加载 {len(registry)} 个配方，合法类型：{', '.join(CALCULATION_TYPES)}[/yellow]"
        )
        return 1

    if poscar and calculation_type:
        return _print_scored_candidates(
            context, console, poscar, calculation_type, engine=engine, scored=scored
        )
    if poscar:
        return _print_candidates(context, console, recipes, poscar, engine=engine)

    _print_library(console, registry, recipes, layer=layer)
    return 0


def _print_library(console: Console, registry, recipes: list[Recipe], *, layer: str | None) -> None:
    title = f"配方库（{len(recipes)} 个"
    if layer:
        title += f"，层 {layer}"
    title += "）"
    table = Table(title=title)
    for column in ("id", "版本", "计算类型", "方法", "精度", "提供", "适用条件", "来源层"):
        table.add_column(column, overflow="fold")
    for recipe in recipes:
        table.add_row(
            recipe.id,
            recipe.version,
            recipe.calculation_type,
            recipe.method or "-",
            recipe.accuracy,
            ", ".join(recipe.provides),
            recipe.matcher_summary(),
            recipe.source_layer or "-",
        )
    console.print(table)
    _print_load_errors(console, registry)


def _print_load_errors(console: Console, registry) -> None:
    if not registry.errors:
        return
    console.print(f"\n[yellow]加载期问题 {len(registry.errors)} 条：[/yellow]")
    for message in registry.errors:
        console.print(f"  [yellow]![/yellow] {message}")
    blocking = registry.non_builtin_problems
    if blocking:
        console.print(
            f"[red]其中 {len(blocking)} 个来自用户/项目配方层：这些覆盖没有生效，"
            "plan/submit 会被阻断（exit 2）；修好或删掉后重跑[/red]"
        )


def _print_candidates(
    context: AppContext,
    console: Console,
    recipes: list[Recipe],
    poscar: str,
    *,
    engine: str | None,
) -> int:
    path = Path(poscar)
    if not path.is_file():
        console.print(f"[red]找不到结构文件：{path}[/red]")
        return 1
    material = MaterialSpec.from_poscar(str(path))
    effective_engine = engine or context.platform(None).engine
    _print_material(console, material)

    hits: list[tuple[Recipe, list[dict]]] = []
    misses: list[tuple[Recipe, list[dict]]] = []
    for recipe in recipes:
        reasons = context.registry.explain_exclusion(recipe, material, engine=effective_engine)
        (misses if reasons else hits).append((recipe, reasons))

    table = Table(title=f"命中 {len(hits)} 个 / 淘汰 {len(misses)} 个（引擎 {effective_engine}）")
    for column in ("配方", "结论", "依据 / 淘汰规则"):
        table.add_column(column, overflow="fold")
    for recipe, _ in hits:
        table.add_row(recipe.id, "[green]命中[/green]", recipe.matcher_summary())
    for recipe, reasons in misses:
        rendered = "；".join(
            f"{reason['field']}: 期望 {reason['expected']}，实际 {reason['actual']}"
            for reason in reasons[:3]
        )
        table.add_row(recipe.id, "[red]淘汰[/red]", rendered)
    console.print(table)
    return 0


def _print_scored_candidates(
    context: AppContext,
    console: Console,
    poscar: str,
    calculation_type: str,
    *,
    engine: str | None,
    scored: bool,
) -> int:
    """跑一遍**真正的选择核心**并打印解释报告（P1-01 / P1-05 / P1-06 的判据）。"""
    path = Path(poscar)
    if not path.is_file():
        console.print(f"[red]找不到结构文件：{path}[/red]")
        return 1
    material = MaterialSpec.from_poscar(str(path))
    platform = context.platform(None)
    effective_engine = engine or platform.engine
    adapter = context.engine(effective_engine, platform=platform.name)
    _print_material(console, material)
    console.print(
        f"[dim]平台 {platform.name}：{platform.resources.cores_per_node} 核/节点 × "
        f"≤{platform.resources.nodes_max} 节点，内存 {platform.resources.memory_gb_per_node:.0f} GB/节点，"
        f"墙钟上限 {platform.resources.walltime_max}，"
        f"配额 {platform.resources.max_cost_core_hours or '未设'} core·h[/dim]"
    )

    from assayer.selector.selector import Selector

    selector = Selector(
        context.registry,
        platform,
        engine=adapter,
        scoring=context.scoring,
    )
    try:
        selection = selector.select(
            material=material,
            calc=CalcSpec(calculation_type=calculation_type),
        )
    except Exception as exc:  # 选择期的报错（环/缺前置）必须回显给用户
        console.print(f"[red]选择失败：{exc}[/red]")
        return 1

    decision = selection.decision
    style = {
        "selected": "green",
        "forced": "green",
        "ambiguous": "yellow",
        "low_confidence": "yellow",
        "no_candidate": "red",
    }.get(decision.status, "white")
    console.print(
        Panel(
            f"[bold]{calculation_type}[/bold] 的选择结论\n"
            f"[{style}]{decision.conclusion}[/{style}]\n"
            f"置信度 {decision.confidence:.2f}"
            + (f"　前两名词分差 {decision.top_gap:.1f}" if decision.top_gap is not None else "")
            + (
                f"\n[yellow]{decision.hint}[/yellow]"
                if decision.requires_explicit_selection
                else ""
            ),
            title="选择核心（filter → closure → resolve → score → explain）",
            border_style=style,
        )
    )

    table = Table(title="打分排序（权重来自 config/scoring.yaml）")
    for column in ("#", "配方", "版本", "方法", "得分", "core·h", "命中理由", "风险"):
        table.add_column(column, overflow="fold")
    for candidate in selection.explanation.candidates:
        table.add_row(
            f"#{candidate.rank}",
            candidate.recipe_id,
            candidate.version or "-",
            candidate.method or "-",
            f"{candidate.total:.1f}",
            f"{candidate.estimated_core_hours:.1f}"
            if candidate.estimated_core_hours is not None
            else "-",
            "；".join(candidate.reasons[:2]) or "-",
            "；".join(candidate.risks[:2]) or "-",
        )
    console.print(table)

    if scored:
        _print_score_factors(console, selection)

    if selection.explanation.rejected:
        rejected = Table(title="被硬约束淘汰（P1-02：淘汰原因必须可审查）")
        for column in ("配方", "规则", "淘汰原因"):
            rejected.add_column(column, overflow="fold")
        for candidate in selection.explanation.rejected:
            rules = "、".join(
                sorted(
                    {
                        str(item.get("rule"))
                        for outcome in selection.filter_result.outcomes
                        if outcome.recipe_id == candidate.recipe_id
                        for item in outcome.details
                    }
                )
            )
            rejected.add_row(
                candidate.recipe_id,
                rules or "-",
                "；".join(candidate.rejection_reasons) or "-",
            )
        console.print(rejected)

    if selection.closure.nodes:
        table = Table(title="依赖闭包（拓扑序：前置在前）")
        for column in ("#", "配方", "来源", "被谁要求", "产物传递"):
            table.add_column(column, overflow="fold")
        for index, node in enumerate(selection.closure.nodes):
            transferred = "；".join(
                f"{local} ← {', '.join(sources)}" for local, sources in node.inputs_from.items()
            )
            table.add_row(
                str(index),
                node.recipe_id,
                "[yellow]自动补齐[/yellow]" if node.added else "用户点名",
                ", ".join(node.required_by) or "-",
                transferred or "-",
            )
        console.print(table)
    elif not decision.requires_explicit_selection:
        console.print("[dim]（无需前置配方）[/dim]")

    _print_modifier_traces(console, selection)
    _print_load_errors(console, context.registry)
    return 0


def _print_score_factors(console: Console, selection) -> None:
    table = Table(title="打分明细（因子 × 权重 + 惩罚项）")
    for column in (
        "配方",
        "method_fitness",
        "coverage",
        "accuracy",
        "platform",
        "cache",
        "preference",
        "惩罚",
    ):
        table.add_column(column, overflow="fold")
    for score in selection.scores:
        penalties = "；".join(
            f"{name} -{value:.0f}" for name, value in score.penalties.items() if value
        )
        table.add_row(
            score.recipe_id,
            f"{score.factors.get('method_fitness', 0.0):.2f}",
            f"{score.factors.get('recipe_coverage', 0.0):.2f}",
            f"{score.factors.get('accuracy_alignment', 0.0):.2f}",
            f"{score.factors.get('platform_fit', 0.0):.2f}",
            f"{score.factors.get('cache_reuse', 0.0):.2f}",
            f"{score.factors.get('preference_match', 0.0):.2f}",
            penalties or "-",
        )
    console.print(table)


def _print_modifier_traces(console: Console, selection) -> None:
    for trace in selection.explanation.modifier_traces:
        modifiers = trace.get("modifiers") or []
        if not modifiers:
            continue
        console.print(f"[bold]{trace.get('recipe')}[/bold] 的物理修饰（modifier）：")
        for item in modifiers:
            flag = "[green]✔[/green]" if item.get("applied") else "[dim]✘[/dim]"
            console.print(
                f"  {flag} {item.get('when')} → {item.get('set')}"
                f"　[dim]{item.get('reason') or '（未声明 reason）'}[/dim]"
            )


def _print_material(console: Console, material: MaterialSpec) -> None:
    console.print(
        f"材料 [bold]{material.reduced_formula}[/bold]（{material.num_sites} 原子，"
        f"维度 {material.dimensionality.value}，"
        f"金属性 {material.metallicity.value if material.metallicity else '未声明'}，"
        f"磁序 {material.magnetic_order.value}，"
        f"含 f {material.contains_f}，含重元素 {material.contains_heavy}，"
        f"vdW 主导 {material.vdw_dominated}）"
    )


def _print_recipe(console: Console, recipe: Recipe, registry) -> None:
    console.print(
        f"[bold]{recipe.id}[/bold] v{recipe.version}　"
        f"（{recipe.calculation_type}，方法 {recipe.method or '-'}，精度 {recipe.accuracy}）"
    )
    if recipe.description:
        console.print(f"  {recipe.description.strip()}")
    console.print(f"  提供性质：{', '.join(recipe.provides)}")
    console.print(f"  适用条件：{recipe.matcher_summary()}")
    if recipe.applicability.requires_prerequisite:
        console.print(f"  前置配方：{', '.join(recipe.applicability.requires_prerequisite)}")
    if recipe.depends_on:
        console.print("  依赖：" + ", ".join(str(dep.get("recipe")) for dep in recipe.depends_on))
    for layer, path in registry.layers_of(recipe.id):
        console.print(f"  [dim]来源层 {layer}: {path}[/dim]")

    for engine_name, engine_recipe in recipe.engines.items():
        table = Table(title=f"引擎 {engine_name} 的步骤（functional={engine_recipe.functional}）")
        for column in ("步骤", "说明", "INCAR 关键项", "KPOINTS"):
            table.add_column(column, overflow="fold")
        for step in engine_recipe.steps:
            incar_bits = ", ".join(f"{k}={v}" for k, v in list(step.incar.items())[:5])
            kpoints = ", ".join(f"{k}={v}" for k, v in step.kpoints.items())
            table.add_row(step.name, step.description or "-", incar_bits, kpoints)
        console.print(table)
        if engine_recipe.fingerprint_keys:
            console.print(f"  指纹键：{', '.join(engine_recipe.fingerprint_keys)}")

    if recipe.modifiers:
        console.print("[bold]物理修饰（modifiers）[/bold]")
        for modifier in recipe.modifiers:
            scope = f"（仅步骤 {', '.join(modifier.steps)}）" if modifier.steps else ""
            console.print(
                f"  when {modifier.when} → set {modifier.set}{scope}\n"
                f"    [dim]{modifier.reason or '（未声明 reason）'}[/dim]"
            )
    if recipe.validation:
        console.print("[bold]验收判据[/bold]")
        for check in recipe.validation:
            value = f" = {check.value}" if check.value is not None else ""
            console.print(f"  {check.check}{value}（{check.severity}）")
    if recipe.resource_profile:
        console.print(f"[bold]资源画像[/bold]：{recipe.resource_profile}")
    if recipe.notes:
        console.print("[bold]备注[/bold]")
        for note in recipe.notes:
            console.print(f"  · {note}")
