"""``assayer batch expand`` / ``assayer batch plan``（P4-01 批量入口）。

* ``expand``：批量材料 → **请求列表**（任务清单 P4-01 的验收标准：批量材料
  展开为请求列表）。可落盘成 JSON，后续批次直接读同一份请求。
* ``plan``：对每条请求走**已有的** :class:`~assayer.planner.plan.Planner`
  （选择核心 → 依赖闭包 → 参数 → 校验），把每条计划写进 ``.assayer/runs/<run_id>/``，
  再写一份**批次清单**（哪条材料对应哪个 run、多少作业、多少机时、哪些阻断）。
  ``plan`` 与 ``submit`` 仍然分离：本命令不连接远端、不提交任何作业。

并行配额与 ``on_error`` 策略由 ``assayer batch run``（P4-02）执行；``batch plan``
的清单里把策略标成 ``enforced: false`` 并给出**将被使用**的配额与其来源，
避免"配了但没生效"被误读。两条命令的 run_id 是同一个确定性值（P4-02），
所以 ``batch plan`` 看到的 run 就是 ``batch run`` 会提交的那个。
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from assayer.cli.batch import (
    BatchExpansion,
    batch_run_id,
    expand_payload,
    load_batch,
    manifest_document,
    plan_request,
    refuse_workflow_batch,
    resolve_budget,
)
from assayer.cli.common import print_plan, write_plan_artifacts
from assayer.cli.context import AppContext
from assayer.config import batches_dir
from assayer.models.calc import Request

EXIT_OK = 0
EXIT_PARTIAL = 1
EXIT_USAGE = 2


# ---------------------------------------------------------------------------
# batch expand
# ---------------------------------------------------------------------------


def run_batch_expand(
    context: AppContext,
    *,
    batch_path: str,
    console: Console,
    json_output: bool = False,
    out: str | None = None,
    keep_duplicates: bool = False,
    platform: str | None = None,
) -> int:
    """展开成请求列表；``--out`` 落盘、``--json`` 打到标准输出。"""
    if platform is not None:
        context.platform(platform)  # 提前校验平台名存在（否则报错要到每条请求才出现）
    expansion = load_batch(batch_path, keep_duplicates=keep_duplicates)
    refuse_workflow_batch(expansion, command="batch expand")
    payload = expand_payload(expansion, platform=platform)

    if out is not None:
        target = Path(out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if json_output:
        console.print_json(json.dumps(payload, ensure_ascii=False))
        return _expand_exit_code(expansion)

    _print_header(console, expansion, command="batch expand", platform=platform)
    _print_entries(console, expansion)
    _print_skips_and_failures(console, expansion)
    if out is not None:
        console.print(f"\n[dim]请求列表已写入 {target}（{len(expansion.entries)} 条请求）[/dim]")
    if not expansion.entries:
        console.print(
            "[bold red]这一批没有展开出任何材料[/bold red]：先修上面 failures 的每一条原因"
        )
    return _expand_exit_code(expansion)


def _expand_exit_code(expansion: BatchExpansion) -> int:
    if not expansion.entries:
        return EXIT_USAGE
    # 单条材料读不出来不算整批失败，但要能被脚本看见
    return EXIT_OK if not expansion.failures else EXIT_PARTIAL


# ---------------------------------------------------------------------------
# batch plan
# ---------------------------------------------------------------------------


def run_batch_plan(
    context: AppContext,
    *,
    batch_path: str,
    console: Console,
    platform: str | None = None,
    explain: bool = False,
    json_output: bool = False,
    force: bool = False,
    keep_duplicates: bool = False,
    manifest_path: str | None = None,
) -> int:
    """逐条规划（串行）并写批次清单；单条失败只记录、不中断整批。"""
    if platform is not None:
        context.platform(platform)
    expansion = load_batch(batch_path, keep_duplicates=keep_duplicates)
    refuse_workflow_batch(expansion, command="batch plan")
    pairs = expansion.requests(platform=platform)

    records: list[dict[str, Any]] = []
    for entry, request in pairs:
        record: dict[str, Any] = {
            "entry_id": entry.entry_id,
            "formula": entry.formula,
            "num_sites": entry.num_sites,
            "fingerprint": entry.fingerprint,
            "source": entry.source,
            "source_path": entry.source_path,
            "request_fingerprint": request.request_fingerprint(),
        }
        run_id = batch_run_id(expansion.batch_id, entry, request)
        record["run_id"] = run_id
        try:
            plan = plan_request(context, request, force=force, request_id=run_id)
            artifacts = write_plan_artifacts(plan, context.runs(run_id))
        except Exception as exc:
            record.update(
                {
                    "status": "failed",
                    "reason": "plan_failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            records.append(record)
            continue
        record.update(
            {
                "status": "planned",
                "plan_path": str(artifacts["plan"]),
                "num_steps": len(plan.steps),
                "total_core_hours": plan.total_core_hours,
                "cache_hits": len(plan.cache_hits),
                "skipped_core_hours": plan.cache_hit_core_hours,
                "blocking": len(plan.blocking_diagnostics),
                "blocking_diagnostics": [
                    {
                        "code": diagnostic.code,
                        "message": diagnostic.message,
                        "hint": diagnostic.hint,
                    }
                    for diagnostic in plan.blocking_diagnostics
                ],
                "steps": [
                    {
                        "id": step.id,
                        "step_name": step.step_name,
                        "recipe_id": step.recipe_id,
                        "recipe_version": step.recipe_version,
                        "stage": step.stage,
                        "cache_key": step.cache_key,
                        "cache_hit": step.cache_hit,
                        "estimated_core_hours": step.estimated_core_hours,
                    }
                    for step in plan.steps
                ],
            }
        )
        records.append(record)
        if explain and not json_output:
            print_plan(console, plan, explain=True)

    manifest = _manifest(expansion, records, platform=platform, pairs=pairs, context=context)
    target = (
        Path(manifest_path)
        if manifest_path
        else batches_dir(context.project_dir) / f"{expansion.batch_id}-plan-{_stamp()}.json"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    if json_output:
        console.print_json(json.dumps(manifest, ensure_ascii=False))
        return _plan_exit_code(manifest, expansion)

    _print_header(console, expansion, command="batch plan", platform=platform)
    if force:
        console.print("[yellow]--force：忽略 CAS 命中判定，计划按全部重算生成[/yellow]")
    _print_records(console, records)
    _print_blocking(console, records)
    _print_skips_and_failures(console, expansion, records=records)
    console.print(f"\n[dim]批次清单已写入 {target}[/dim]")
    return _plan_exit_code(manifest, expansion)


def _plan_exit_code(manifest: dict[str, Any], expansion: BatchExpansion) -> int:
    if not expansion.entries:
        return EXIT_USAGE
    counts = manifest["counts"]
    problems = counts["failed"] + counts["blocked"] + int(counts.get("expansion_failures", 0))
    return EXIT_PARTIAL if problems else EXIT_OK


def _manifest(
    expansion: BatchExpansion,
    records: list[dict[str, Any]],
    *,
    platform: str | None,
    pairs: list[tuple[Any, Request]],
    context: AppContext,
) -> dict[str, Any]:
    """批次清单（``batch plan`` 版）：策略**只登记**，但给出将被使用的配额。"""
    policy = {
        **expansion.policy.as_dict(),
        "enforced": False,
        "note": (
            "batch plan 不提交，策略只登记；并行配额与 on_error 在 `assayer batch run`"
            "（P4-02）里执行"
        ),
    }
    if pairs:
        try:
            spec = context.platform(pairs[0][1].platform)
        except Exception:  # 平台名不存在：展开阶段已经逐条报过，这里不再造二次错误
            spec = None
        if spec is not None:
            budget = resolve_budget(expansion.policy, platform_spec=spec)
            policy["budget"] = budget.as_dict()
    return manifest_document(
        expansion,
        records,
        command="batch plan",
        platform=platform,
        policy=policy,
    )


# ---------------------------------------------------------------------------
# 展示
# ---------------------------------------------------------------------------


def _print_header(
    console: Console, expansion: BatchExpansion, *, command: str, platform: str | None
) -> None:
    policy = expansion.policy
    policy_text = (
        f"max_parallel_jobs={policy.max_parallel_jobs or '未设'}　on_error={policy.on_error}"
    )
    console.print(
        Panel(
            f"[bold]{command}[/bold]　批次 [cyan]{expansion.batch_id}[/cyan]\n"
            f"批量文件 {expansion.batch_file}　材料 {len(expansion.entries)} 条\n"
            f"模板 {expansion.template_path or '（batch 内联 calculations）'}　"
            f"平台 [cyan]{platform or expansion.platform or '（模板决定）'}[/cyan]\n"
            f"策略 {policy_text}　[dim]（plan 只登记；配额与 on_error 见 batch run）[/dim]",
            title="assayer batch",
            border_style="cyan",
        )
    )
    for warning in expansion.warnings:
        console.print(f"[yellow]提示[/yellow]：{warning}")


def _print_entries(console: Console, expansion: BatchExpansion) -> None:
    if not expansion.entries:
        return
    table = Table(title="请求列表（材料 → 请求）", show_lines=False)
    for column in ("#", "材料", "约化式", "位点", "结构指纹", "来源", "计算"):
        table.add_column(column, overflow="fold")
    for index, entry in enumerate(expansion.entries, start=1):
        calculations = ", ".join(calc.calculation_type for calc in expansion.calculations)
        table.add_row(
            str(index),
            entry.entry_id,
            entry.formula,
            str(entry.num_sites),
            entry.fingerprint[:12],
            f"{entry.source}:{Path(entry.source_path).name}",
            calculations,
        )
    console.print(table)


def _print_records(console: Console, records: list[dict[str, Any]]) -> None:
    table = Table(title="逐条规划结果（串行；单条失败不中断整批）", show_lines=False)
    for column in ("材料", "约化式", "状态", "作业", "core·h", "缓存命中", "阻断", "run_id"):
        table.add_column(column, overflow="fold")
    for record in records:
        status = (
            "[green]planned[/green]" if record.get("status") == "planned" else "[red]failed[/red]"
        )
        table.add_row(
            record["entry_id"],
            record["formula"],
            status,
            str(record.get("num_steps", "-")),
            f"{record.get('total_core_hours', 0.0):.1f}"
            if record.get("status") == "planned"
            else "-",
            str(record.get("cache_hits", "-")),
            str(record.get("blocking", "-")),
            record.get("run_id", "-"),
        )
    console.print(table)
    if records:
        planned = [record for record in records if record.get("status") == "planned"]
        total = sum(float(record.get("total_core_hours", 0.0)) for record in planned)
        hours = sum(float(record.get("skipped_core_hours", 0.0)) for record in planned)
        console.print(
            f"合计 {len(planned)} 条计划、"
            f"{sum(int(record.get('num_steps', 0)) for record in planned)} 个作业、"
            f"[bold]{total:.1f}[/bold] core·h"
            + (f"（缓存命中可省 {hours:.1f} core·h）" if hours else "")
        )


def _print_blocking(console: Console, records: list[dict[str, Any]]) -> None:
    """把阻断性诊断直接打到终端：只报"阻断 4"而不给原因，等于让人去翻 plan.json。"""
    for record in records:
        details = record.get("blocking_diagnostics") or []
        if not details:
            continue
        console.print(
            f"[bold red]阻断[/bold red] {record['entry_id']}：{len(details)} 条"
            "（该条 submit 会被拒绝；先改请求或材料性质）"
        )
        for diagnostic in details[:5]:
            console.print(f"  • [red]{diagnostic['code']}[/red]：{diagnostic['message']}")
            if diagnostic.get("hint"):
                console.print(f"    [dim]建议：{diagnostic['hint']}[/dim]")
        if len(details) > 5:
            console.print(f"  … 其余 {len(details) - 5} 条见批次清单")


def _print_skips_and_failures(
    console: Console, expansion: BatchExpansion, *, records: list[dict[str, Any]] | None = None
) -> None:
    for skip in expansion.skipped:
        console.print(f"[dim]跳过[/dim] {skip.source}：{skip.detail}")
    for failure in expansion.failures:
        console.print(
            f"[yellow]展开失败[/yellow] {failure.source}（{failure.reason}）：{failure.detail}"
        )
    for record in records or []:
        if record.get("status") == "failed":
            console.print(
                f"[bold red]规划失败[/bold red] {record['entry_id']}（{record['source_path']}）："
                f"{record['error']}"
            )


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%dT%H%M%S")
