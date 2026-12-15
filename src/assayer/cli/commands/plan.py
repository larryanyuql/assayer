"""``assayer plan`` —— 规划（不提交，最重要的一步，设计文档 §11）。

**全局判据 2**：``plan`` 是唯一产出计划的入口，``submit`` 只能消费它的产物。
本命令**不做任何远端操作**，因此可以随时跑、反复跑。
"""

from __future__ import annotations

from rich.console import Console

from assayer.cli.common import (
    InputError,
    load_request,
    print_plan,
    write_plan_artifacts,
)
from assayer.cli.context import AppContext
from assayer.planner.plan import Planner


def run_plan(
    context: AppContext,
    *,
    input_path: str,
    console: Console,
    platform: str | None = None,
    explain: bool = False,
    save: bool = True,
    json_output: bool = False,
    select: list[str] | None = None,
    force: bool = False,
) -> int:
    """执行规划并打印作业清单。返回退出码（0 = 成功）。"""
    request = load_request(input_path, platform=platform)
    request = _apply_select(request, select or [])
    spec = context.platform(request.platform)
    engine = context.engine(spec.engine, platform=spec.name)
    planner = Planner(
        context.registry,
        spec,
        engine,
        scoring=context.scoring,
        # CAS 查询以可调用对象注入：planner/ 不 import state/（依赖方向 §2.1）
        cache_lookup=context.cached_result,
    )
    plan = planner.plan(request, use_cache=not force)
    # `--json` 的 stdout 必须是纯 JSON（脚本可消费）：人类可读的提示一律走 stderr。
    note = Console(stderr=True) if json_output else console
    if force:
        note.print("[yellow]--force：忽略 CAS 命中判定，计划按全部重算生成[/yellow]")

    if json_output:
        console.print_json(plan.model_dump_json())
    else:
        print_plan(console, plan, explain=explain)

    if save:
        directory = context.runs(plan.request_id)
        artifacts = write_plan_artifacts(plan, directory)
        note.print(f"\n[dim]计划已写入 {artifacts['plan']}（运行目录 {directory}）[/dim]")
    blocking = plan.blocking_diagnostics
    if blocking:
        note.print(
            f"\n[bold red]计划含 {len(blocking)} 条阻断性诊断：提交会被拒绝（submit 的守卫）[/bold red]"
        )
        return 2
    return 0


def _apply_select(request, selections: list[str]):
    """``--select recipe=<id>`` / ``--select functional=<name>``（设计文档 §3.2.2）。"""
    recipe_choice: str | None = None
    overrides: dict[str, str] = {}
    for item in selections:
        if "=" not in item:
            raise InputError(f"--select 的格式是 key=value，得到 {item!r}")
        key, _, value = item.partition("=")
        key = key.strip()
        value = value.strip()
        if key == "recipe":
            recipe_choice = value
        elif key == "functional":
            overrides["functional"] = value
        else:
            raise InputError(
                f"未知的 --select 键 {key!r}；P0 支持 recipe=<配方id> 与 functional=<泛函>"
            )
    calculations = []
    for calc in request.calculations:
        policy = calc.policy
        updates: dict[str, object] = {}
        if recipe_choice:
            updates["select_recipe"] = recipe_choice
        if overrides.get("functional"):
            updates["functional"] = overrides["functional"]
        if updates:
            policy = policy.model_copy(update=updates)
        calculations.append(calc.model_copy(update={"policy": policy}))
    return request.model_copy(update={"calculations": calculations})
