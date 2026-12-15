"""``assayer workflow``：分级筛选工作流的 ``list`` / ``plan`` / ``run``（P4-04）。

判据（任务清单 §7）：**粗筛参数与升级策略正确**。三条命令分别落在哪里：

* ``workflow list``——各配方层 ``workflows/`` 里有哪些工作流、每阶段算什么、筛什么；
* ``workflow plan``——把**第一阶段**逐条规划（不提交、不连远端），并把各阶段
  **实际会用的解析后参数**摊开：粗筛的 ``EDIFF``/``EDIFFG``/k 网格与升级阶段的
  配方默认值并排，提交前就能审；
* ``workflow run`` ——按阶段执行：提交 → 等终态 → 筛选 → 下一阶段**只用通过的材料**；
* ``workflow summary`` ——把报告渲染成**汇总表**（markdown/csv/json）：一行一条材料，
  含各阶段判定、能量、受力、解析后参数与"升级 − 粗筛"的级差（P4-05 的交付物；
  ``workflow run --summary out.csv`` 可在跑完后顺手落一份）。

三条不变量（"升级策略正确"的落地）
--------------------------------
1. **上一阶段没跑完，绝不进入下一阶段**：``input: previous`` 的输入就是上一阶段最后
   一个作业的**结构产物**（VASP 的 ``CONTCAR``、QE 的 ``pw.out``——由引擎契约给，
   见 ``_artifact_contract``），没跑完就没有可筛的东西——``drain_runs`` 等终态，
   等不到就如实停下（``pending``/``--max-wait`` 用完），并把"重跑本命令继续"写进结论。
2. **被筛掉的材料不升级**：判定逐条带规则与实测值（``checks``），``rejected`` 是筛选的
   正常产物，不是失败；``no_result``/``pending`` 才是"算了但没结果/还没算完"，
   ``blocked``/``deferred``/``skipped``/``failed`` 是"没提交/提交失败"（四类分开记，
   不许把前者写成后者）。
3. **不重写排程与提交**：提交走 ``batch_run.drive_entries``（与 ``batch run`` 同一份），
   轮询走 ``drain_runs`` → ``assayer status --poll``，产物走 ``assayer fetch``。

**为什么 ``--wait`` 默认开**：分级筛选的下一步依赖上一步的结果，"提交完就退出"等于
只做了第一段。要只提交第一段就显式给 ``--no-wait``（结论会写明"重跑继续"）。
"""

from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm
from rich.table import Table

from assayer.cli.batch import (
    ON_ERROR_CHOICES,
    BatchExpansion,
    JobBudget,
    MaterialEntry,
    batch_run_id,
    failure_payload,
    load_batch,
    plan_request,
    resolve_budget,
    skip_payload,
)
from assayer.cli.commands.batch_run import WorkItem, drain_runs, drive_entries
from assayer.cli.commands.fetch import run_fetch
from assayer.cli.common import InputError, load_plan, write_plan_artifacts
from assayer.cli.context import AppContext
from assayer.cli.spec import step_dir_name
from assayer.cli.workflow import (
    DECISION_BLOCKED,
    DECISION_CACHED,
    DECISION_DEFERRED,
    DECISION_FAILED,
    DECISION_KINDS,
    DECISION_NO_RESULT,
    DECISION_PASSED,
    DECISION_SKIPPED,
    SUMMARY_FORMATS,
    WorkflowEntry,
    decision_counts,
    derived_material,
    discover_workflows,
    evaluate_screen,
    final_step,
    format_for_path,
    load_workflow,
    parameter_evidence,
    parameters_text,
    render_payload,
    report_document,
    stage_request,
    summary_document,
)
from assayer.config import workflows_dir
from assayer.models.material import MaterialSpec
from assayer.models.plan import ExecutionPlan
from assayer.models.records import JobRecord, ResultRecord
from assayer.models.result import ParsedResult
from assayer.models.state import TERMINAL_STATES, JobState
from assayer.registry.workflow import ScreenRules, Workflow, WorkflowStage

EXIT_OK = 0
EXIT_PARTIAL = 1
EXIT_USAGE = 2


# ---------------------------------------------------------------------------
# 公共装配
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Setup:
    """一份"批次 + 工作流 + 平台 + 配额"的装配结果（三条命令共用）。"""

    workflow: WorkflowEntry
    expansion: BatchExpansion
    platform: str
    budget: JobBudget
    on_error: str

    @property
    def document(self) -> Workflow:
        return self.workflow.workflow


def _setup(
    context: AppContext,
    *,
    batch_path: str,
    console: Console,
    workflow_arg: str | None,
    platform: str | None,
    max_parallel: int | None,
    on_error: str | None,
    keep_duplicates: bool,
) -> Setup:
    expansion = load_batch(batch_path, keep_duplicates=keep_duplicates)
    if workflow_arg is not None:
        entry = load_workflow(context.registry, workflow_arg)
        if expansion.workflow_path is not None:
            declared = load_workflow(context.registry, expansion.workflow_path)
            if declared.id != entry.id:
                raise InputError(
                    f"--workflow {entry.id} 与批次文件声明的 {declared.id} 不一致："
                    "两处只能有一个权威，改一处或去掉 --workflow"
                )
    elif expansion.workflow_path is not None:
        entry = load_workflow(context.registry, expansion.workflow_path)
    else:
        raise InputError(
            f"{expansion.batch_file.name} 没有指定工作流：在 batch: 段里写 "
            "`workflow: <文件|id>`，或用 --workflow 指定"
            "（内置示例：high_throughput）"
        )

    platform_name = platform or expansion.platform
    if platform_name is None:
        raise InputError(
            "没有指定平台：在 batch: 段里写 platform:，或用 --platform 指定"
            "（工作流的每一阶段都要落到具体平台上）"
        )
    spec = context.platform(platform_name)  # 名字不存在就在这里报
    budget = resolve_budget(expansion.policy, platform_spec=spec, override=max_parallel)
    return Setup(
        workflow=entry,
        expansion=expansion,
        platform=spec.name,
        budget=budget,
        on_error=on_error or expansion.policy.on_error,
    )


def _validate_common(
    *,
    poll_interval: float,
    on_error: str | None,
    max_parallel: int | None,
    json_output: bool,
    yes: bool,
    dry_run: bool,
) -> None:
    if max_parallel is not None and max_parallel < 1:
        raise InputError(f"--max-parallel 必须是 ≥1 的整数，得到 {max_parallel}")
    if on_error is not None and on_error not in ON_ERROR_CHOICES:
        raise InputError(f"--on-error 只能是 {list(ON_ERROR_CHOICES)}，得到 {on_error!r}")
    if poll_interval < 0:
        raise InputError(f"--poll-interval 不能是负数，得到 {poll_interval}")
    if json_output and not yes and not dry_run:
        raise InputError(
            "--json 需要同时给 --yes：提交前的确认是非交互模式给不出的"
            "（先不带 --json 跑一遍看清要提交什么，再加 --yes）"
        )


# ---------------------------------------------------------------------------
# workflow list
# ---------------------------------------------------------------------------


def run_workflow_list(context: AppContext, *, console: Console, json_output: bool = False) -> int:
    """列出各配方层里的工作流（阶段、筛选规则与来源文件）。"""
    entries = discover_workflows(context.registry)
    if json_output:
        payload = {
            "schema": "assayer.workflow.list/1",
            "workflows": [
                {**entry.workflow.as_dict(), "path": str(entry.path), "layer": entry.layer}
                for entry in entries
            ],
        }
        console.print_json(json.dumps(payload, ensure_ascii=False))
        return EXIT_OK
    if not entries:
        console.print(
            "[yellow]没有任何工作流文档[/yellow]：在各配方层的 workflows/ 子目录里放一份 "
            "assayer.workflow/1 文档（内置示例：recipes/builtin/workflows/high_throughput.yaml）"
        )
        return EXIT_OK
    table = Table(title="分级筛选工作流（各配方层 workflows/）")
    for column in ("工作流", "版本", "阶段（输入 → 计算）", "筛选规则", "来源"):
        table.add_column(column, overflow="fold")
    for entry in entries:
        workflow = entry.workflow
        stages = "\n".join(
            f"{stage.id}（{_input_label(stage.input)}）→ {'+'.join(stage.calculation_types)}"
            for stage in workflow.stages
        )
        screens = (
            "\n".join(
                f"{stage.id}：{_screen_summary(stage.screen)}"
                for stage in workflow.stages
                if stage.screen is not None
            )
            or "（无：全部放行）"
        )
        table.add_row(
            workflow.id,
            workflow.version,
            stages,
            screens,
            f"{entry.layer}：{entry.path.name}",
        )
    console.print(table)
    console.print(
        "[dim]run 用 `assayer workflow run <批次文件>`（批次里 batch.workflow 指向工作流）；"
        "只看阶段与参数用 `assayer workflow plan <批次文件>`[/dim]"
    )
    return EXIT_OK


def _input_label(value: str) -> str:
    return "原始结构" if value == "original" else "上一阶段结构产物"


def _screen_summary(rules: ScreenRules | None) -> str:
    if rules is None:  # pragma: no cover - 调用方已过滤
        return "（无）"
    bits: list[str] = []
    if rules.require:
        bits.append("必须有 " + "/".join(rules.require))
    if rules.max_force_ev_per_ang is not None:
        bits.append(f"受力 ≤ {rules.max_force_ev_per_ang:g} eV/Å")
    if rules.band_gap_ev:
        bits.append(f"带隙 {rules.band_gap_ev} eV")
    return "；".join(bits) or "（空规则：全部放行）"


# ---------------------------------------------------------------------------
# 阶段工作项
# ---------------------------------------------------------------------------


def _stage_items(
    setup: Setup, stage: WorkflowStage, *, upstream: dict[str, dict[str, Any]]
) -> tuple[list[WorkItem], list[dict[str, Any]]]:
    """为一个阶段构造工作项；``input: previous`` 用上一阶段**结构产物**出来的材料。

    返回 ``(工作项, 被跳过的说明)``——跳过的每一条都要说明"为什么这一阶段没有它"，
    否则"100 个结构筛出 12 个升级"这件事就没法对账。
    """
    items: list[WorkItem] = []
    skipped: list[dict[str, Any]] = []
    for entry in setup.expansion.entries:
        if stage.input == "previous":
            outcome = upstream.get(entry.entry_id)
            if outcome is None:
                skipped.append(
                    {
                        "entry_id": entry.entry_id,
                        "reason": "not_passed",
                        "detail": "上一阶段没有放行（见上一阶段的 checks）",
                    }
                )
                continue
            material = outcome.get("material")
            if material is None:  # pragma: no cover - 放行的条目必然有材料
                skipped.append(
                    {
                        "entry_id": entry.entry_id,
                        "reason": "no_structure",
                        "detail": "上一阶段放行但没拿到结构产物",
                    }
                )
                continue
            structure_entry = MaterialEntry(
                entry_id=entry.entry_id,
                material=material,
                source=f"{stage.input}:{outcome.get('stage_id')}",
                source_path=str(outcome.get("structure_path") or ""),
                properties=dict(entry.properties),
                fingerprint=material.fingerprint(),
            )
        else:
            structure_entry = entry
        request = stage_request(
            setup.document, stage.id, material=structure_entry.material, platform=setup.platform
        )
        items.append(WorkItem(entry=structure_entry, request=request))
    return items, skipped


def _run_id(setup: Setup, item: WorkItem) -> str:
    return batch_run_id(setup.expansion.batch_id, item.entry, item.request)


# ---------------------------------------------------------------------------
# workflow plan
# ---------------------------------------------------------------------------


def run_workflow_plan(
    context: AppContext,
    *,
    batch_path: str,
    console: Console,
    workflow_arg: str | None = None,
    platform: str | None = None,
    max_parallel: int | None = None,
    force: bool = False,
    keep_duplicates: bool = False,
    report_path: str | None = None,
    json_output: bool = False,
) -> int:
    """逐条规划**第一阶段**并摊开各阶段参数（不提交、不连远端）。"""
    setup = _setup(
        context,
        batch_path=batch_path,
        console=console,
        workflow_arg=workflow_arg,
        platform=platform,
        max_parallel=max_parallel,
        on_error=None,
        keep_duplicates=keep_duplicates,
    )
    expansion = setup.expansion
    target = _report_target(context, expansion, report_path)
    stages_payload: list[dict[str, Any]] = []

    if not expansion.entries:
        report = report_document(
            command="workflow plan",
            workflow=setup.document,
            batch=_batch_payload(expansion, platform=setup.platform),
            stages=[],
            counts=_workflow_counts([], expansion=expansion),
        )
        _write_report(target, report)
        if json_output:
            console.print_json(json.dumps(report, ensure_ascii=False))
            return EXIT_USAGE
        _print_header(console, setup, command="workflow plan")
        _print_expansion_problems(console, expansion)
        console.print(
            "[bold red]这一批没有展开出任何材料[/bold red]：先修上面 failures 的每一条原因"
        )
        console.print(f"[dim]工作流报告已写入 {target}[/dim]")
        return EXIT_USAGE

    first = setup.document.stages[0]
    items, skipped = _stage_items(setup, first, upstream={})
    records: list[dict[str, Any]] = []
    for item in items:
        run_id = _run_id(setup, item)
        record: dict[str, Any] = {
            "entry_id": item.entry.entry_id,
            "formula": item.entry.formula,
            "run_id": run_id,
            "request_fingerprint": item.request.request_fingerprint(),
            "source": item.entry.source,
            "source_path": item.entry.source_path,
            "material_fingerprint": item.entry.material.fingerprint(),
        }
        try:
            plan = plan_request(context, item.request, force=force, request_id=run_id)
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
        _fill_stage_record(record, plan, artifacts)
        records.append(record)

    stages_payload.append(
        _stage_block(
            setup, first, records=records, skipped=skipped, final=len(setup.document.stages) == 1
        )
    )

    # 后续阶段：没有上一阶段的 CONTCAR 就没法真规划，但参数可以先摊开给审查
    if len(setup.document.stages) > 1 and items:
        stages_payload.extend(_later_stage_previews(context, setup, items[0], force=force))

    counts = _workflow_counts(stages_payload, expansion=expansion)
    report = report_document(
        command="workflow plan",
        workflow=setup.document,
        batch=_batch_payload(expansion, platform=setup.platform),
        stages=stages_payload,
        counts=counts,
    )
    _write_report(target, report)

    if json_output:
        console.print_json(json.dumps(report, ensure_ascii=False))
        return _plan_exit_code(counts)

    _print_header(console, setup, command="workflow plan")
    _print_expansion_problems(console, expansion)
    _print_stages(console, stages_payload)
    for note in setup.budget.notes:
        console.print(f"[yellow]提示[/yellow]：{note}")
    for stage in setup.document.stages:
        if stage.screen is not None:
            console.print(
                f"[bold]筛选规则[/bold] {stage.id}：{_screen_summary(stage.screen)}"
                "　[dim]（判定要看真实结果，run 时逐条给实际值）[/dim]"
            )
    console.print(
        "\n[dim]这是**只规划**：没有提交、没有连远端。规划目录 "
        f"{context.runs()}\\<run_id>\\plan.json 与 run 时是同一份。[/dim]"
    )
    console.print(f"[dim]工作流报告已写入 {target}[/dim]")
    return _plan_exit_code(counts)


def _later_stage_previews(
    context: AppContext, setup: Setup, sample: WorkItem, *, force: bool
) -> list[dict[str, Any]]:
    """后续阶段的**参数预览**（拿第一条材料的原始结构当示例输入）。

    为什么不做真规划：``input: previous`` 的输入是上一阶段的结构产物（``CONTCAR``/
    ``pw.out``），现在还不存在。参数（EDIFF/EDIFFG/k 网格）与几何基本无关，用示例
    输入摊出来足够回答"升级会不会把粗筛的降级项带过去"；**这个预览不写运行目录，
    也不产生运行 id**。
    """
    previews: list[dict[str, Any]] = []
    for stage in setup.document.stages[1:]:
        request = stage_request(
            setup.document, stage.id, material=sample.entry.material, platform=setup.platform
        )
        block: dict[str, Any] = {
            "id": stage.id,
            "description": stage.description,
            "input": stage.input,
            "preview": True,
            "note": (
                "参数预览：真实输入的结构产物还没产生，这里用第一条材料的原始结构作示例；"
                "参数与几何无关，数值可当真"
            ),
            "calculations": [calc.as_dict() for calc in stage.calculations],
            "screen": stage.screen.as_dict() if stage.screen else None,
            "entries": [],
            "skipped": [],
        }
        try:
            plan = plan_request(context, request, force=force, request_id=f"preview-{stage.id}")
        except Exception as exc:
            block["error"] = f"{type(exc).__name__}: {exc}"
            previews.append(block)
            continue
        step = final_step(plan)
        block["final_step"] = step.id
        block["recipe"] = {"id": step.recipe_id, "version": step.recipe_version}
        block["parameters"] = parameter_evidence(step)
        block["estimated_core_hours"] = plan.total_core_hours
        block["blocking"] = len(plan.blocking_diagnostics)
        previews.append(block)
    return previews


# ---------------------------------------------------------------------------
# workflow run
# ---------------------------------------------------------------------------


def run_workflow_run(
    context: AppContext,
    *,
    batch_path: str,
    console: Console,
    workflow_arg: str | None = None,
    platform: str | None = None,
    max_parallel: int | None = None,
    on_error: str | None = None,
    yes: bool = False,
    dry_run: bool = False,
    force: bool = False,
    wait: bool = True,
    poll_interval: float = 60.0,
    max_wait: float | None = None,
    keep_duplicates: bool = False,
    report_path: str | None = None,
    summary_path: str | None = None,
    json_output: bool = False,
) -> int:
    """按阶段执行分级筛选：提交 → 等终态 → 筛选 → 下一阶段只用通过的材料。"""
    _validate_common(
        poll_interval=poll_interval,
        on_error=on_error,
        max_parallel=max_parallel,
        json_output=json_output,
        yes=yes,
        dry_run=dry_run,
    )
    setup = _setup(
        context,
        batch_path=batch_path,
        console=console,
        workflow_arg=workflow_arg,
        platform=platform,
        max_parallel=max_parallel,
        on_error=on_error,
        keep_duplicates=keep_duplicates,
    )
    expansion = setup.expansion
    target = _report_target(context, expansion, report_path)
    workflow = setup.document
    started = time.monotonic()

    if not expansion.entries:
        report = report_document(
            command="workflow run",
            workflow=workflow,
            batch=_batch_payload(expansion, platform=setup.platform),
            stages=[],
            counts=_workflow_counts([], expansion=expansion),
        )
        _write_report(target, report)
        if summary_path:
            _write_summary(Path(summary_path), report)
        if json_output:
            console.print_json(json.dumps(report, ensure_ascii=False))
            return EXIT_USAGE
        _print_header(console, setup, command="workflow run")
        _print_expansion_problems(console, expansion)
        console.print(
            "[bold red]这一批没有展开出任何材料[/bold red]：先修上面 failures 的每一条原因"
        )
        console.print(f"[dim]工作流报告已写入 {target}[/dim]")
        return EXIT_USAGE

    if not dry_run and not yes:
        spec = context.platform(setup.platform)
        if not Confirm.ask(
            f"确认向 {spec.connection.target} 提交 {len(expansion.entries)} 条材料的"
            f"分级筛选（工作流 {workflow.id} v{workflow.version}，"
            f"阶段 {'→'.join(workflow.stage_ids)}，最多 {setup.budget.max_jobs} 个作业并行）？",
            default=False,
        ):
            console.print("已取消（未提交任何作业）")
            return EXIT_PARTIAL

    quiet = json_output
    if not quiet:
        _print_header(console, setup, command="workflow run")
        for note in setup.budget.notes:
            console.print(f"[yellow]提示[/yellow]：{note}")
        _print_expansion_problems(console, expansion)

    stages_payload: list[dict[str, Any]] = []
    upstream: dict[str, dict[str, Any]] = {}
    for index, stage in enumerate(workflow.stages):
        final = index == len(workflow.stages) - 1
        needs_structure = any(later.input == "previous" for later in workflow.stages[index + 1 :])
        if not quiet:
            console.print(
                f"\n[bold]阶段 {index + 1}/{len(workflow.stages)}：{stage.id}[/bold]"
                f"（{_input_label(stage.input)}）"
                + (f"　[dim]{stage.description}[/dim]" if stage.description else "")
            )
        items, skipped = _stage_items(setup, stage, upstream=upstream)
        drive = drive_entries(
            context,
            console if not quiet else _sink(),
            items=items,
            batch_id=expansion.batch_id,
            platform_label=setup.platform,
            budget=setup.budget,
            on_error=setup.on_error,
            dry_run=dry_run,
            force=force,
            wait=bool(wait) and not dry_run,
            poll_interval=poll_interval,
            max_wait=max_wait,
            quiet=quiet,
            started=started,
        )
        _enrich_records(context, setup, items, drive.records)
        drain: dict[str, Any] | None = None
        if wait and not dry_run:
            finished, rounds, gave_up = drain_runs(
                context,
                console if not quiet else _sink(),
                run_ids=_item_run_ids(setup, items),
                poll_interval=poll_interval,
                max_wait=max_wait,
                started=started,
                quiet=quiet,
            )
            drain = {"finished": finished, "rounds": rounds, "reason": gave_up}
            if not finished and not quiet:
                console.print(f"[yellow]阶段 {stage.id} 没有全部到终态[/yellow]：{gave_up}")

        decisions = _evaluate_stage(
            context,
            console,
            setup=setup,
            stage=stage,
            items=items,
            records=drive.records,
            needs_structure=needs_structure,
            final=final,
            dry_run=dry_run,
            force=force,
            quiet=quiet,
        )
        upstream = _upstream_from(setup, stage, items, decisions)
        block = _stage_block(
            setup,
            stage,
            records=drive.records,
            skipped=skipped,
            final=final,
            drive=drive,
            drain=drain,
            decisions=decisions,
        )
        stages_payload.append(block)
        if not quiet:
            _print_stage_results(console, block, items=len(items))

    counts = _workflow_counts(stages_payload, expansion=expansion)
    report = report_document(
        command="workflow run",
        workflow=workflow,
        batch=_batch_payload(expansion, platform=setup.platform),
        stages=stages_payload,
        counts=counts,
    )
    report["state"] = {
        "wait": bool(wait),
        "dry_run": bool(dry_run),
        "poll_interval": poll_interval,
        "max_wait": max_wait,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    _write_report(target, report)
    summary_target: Path | None = None
    if summary_path:
        summary_target = Path(summary_path)
        _write_summary(summary_target, report)
    context.store.append_audit(
        "workflow_run",
        {
            "run_id": expansion.batch_id,
            "step_id": "-",
            "platform": setup.platform,
            "detail": (
                f"工作流 {workflow.id} v{workflow.version}：阶段 {counts['stages']} 个、"
                f"提交 {counts['submitted']} 条、筛掉 {counts['rejected']} 条、"
                f"升级 {counts['upgraded']} 条、失败 {counts['failed']} 条"
            ),
            "report": str(target),
            "summary": str(summary_target) if summary_target else None,
            "counts": counts,
        },
    )

    if json_output:
        console.print_json(json.dumps(report, ensure_ascii=False))
        return _run_exit_code(counts, dry_run=dry_run)

    _print_totals(console, setup, counts, dry_run=dry_run, wait=wait)
    console.print(f"\n[dim]工作流报告已写入 {target}[/dim]")
    if summary_target is not None:
        console.print(f"[dim]汇总表已写入 {summary_target}[/dim]")
    return _run_exit_code(counts, dry_run=dry_run)


def run_workflow_summary(
    context: AppContext,
    *,
    console: Console,
    report_path: str | None = None,
    fmt: str = "auto",
    output: str | None = None,
) -> int:
    """``assayer workflow summary``：把一份工作流报告渲染成汇总表（只读，不连远端）。

    表是从**报告**算出来的视图：报告的每一项判定都带规则、期望值与实测值，表只做
    行列整理，不新增判断。因此"表说通过"与"报告说通过"永远一致；要复核就回看报告里的
    ``checks``。
    """
    report_target = _summary_report(context, report_path)
    format_name = _summary_format(fmt, output)
    report = json.loads(report_target.read_text(encoding="utf-8"))
    summary = summary_document(report)
    payload = render_payload(summary, format_name)
    if output:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        # 与 `assayer export --format csv` 同一口径：带 BOM，Excel 打开中文表头不乱码
        encoding = "utf-8-sig" if format_name == "csv" else "utf-8"
        target.write_text(payload, encoding=encoding, newline="\n")
        console.print(
            f"已写出 {target}（来源 {report_target}，{len(payload.splitlines())} 行，"
            f"格式 {format_name}）"
        )
        return EXIT_OK
    # 直接写 stdout：汇总表是给机器/管道用的，rich 会在 80 列折行把一行拆成两行
    stream = console.file
    stream.write(payload if payload.endswith("\n") else payload + "\n")
    stream.flush()
    return EXIT_OK


def _summary_report(context: AppContext, report_path: str | None) -> Path:
    """要渲染哪份报告：显式给了就用手给的，否则取 ``workflows/`` 里最新的一份。"""
    if report_path:
        target = Path(report_path)
        if not target.is_file():
            raise InputError(f"工作流报告不存在：{report_path}")
        return target
    directory = workflows_dir(context.project_dir)
    candidates = (
        sorted(directory.glob("*.json"), key=lambda item: item.stat().st_mtime)
        if directory.is_dir()
        else []
    )
    if not candidates:
        raise InputError(
            f"{directory} 里没有工作流报告：先跑 `assayer workflow run`（或 `--report` 指定位置），"
            "或用 `assayer workflow summary REPORT.JSON` 指定文件"
        )
    return candidates[-1]


def _summary_format(fmt: str | None, output: str | None) -> str:
    key = (fmt or "auto").strip().lower()
    if key in {"", "auto"}:
        return format_for_path(output) if output else "markdown"
    if key not in SUMMARY_FORMATS:
        raise InputError(f"不支持的汇总表格式 {fmt!r}；可用：{' / '.join(SUMMARY_FORMATS)}")
    return key


def _item_run_ids(setup: Setup, items: list[WorkItem]) -> list[str]:
    return [_run_id(setup, item) for item in items]


def _enrich_records(
    context: AppContext, setup: Setup, items: list[WorkItem], records: list[dict[str, Any]]
) -> None:
    """把计划里的"最终作业 + 配方 + 解析后参数"补进逐条记录。

    阶段表要能回答"这一条到底用什么参数跑的"——粗筛与升级的差别全在这几项上，
    只靠 run 目录里的 plan.json 去翻就没法在报告里对账。
    """
    by_entry = {item.entry.entry_id: item for item in items}
    for record in records:
        item = by_entry.get(str(record.get("entry_id")))
        if item is None:  # pragma: no cover - 记录都来自本次 items
            continue
        # "这一阶段到底拿什么结构算的"：升级阶段的指纹必然与批次条目不同
        record.setdefault("material_fingerprint", item.entry.material.fingerprint())
        plan = _load_plan_or_none(context, _run_id(setup, item))
        if plan is None:
            continue
        step = final_step(plan)
        record.setdefault("final_step", step.id)
        record.setdefault("recipe", {"id": step.recipe_id, "version": step.recipe_version})
        record.setdefault("parameters", parameter_evidence(step))


def _evaluate_stage(
    context: AppContext,
    console: Console,
    *,
    setup: Setup,
    stage: WorkflowStage,
    items: list[WorkItem],
    records: list[dict[str, Any]],
    needs_structure: bool,
    final: bool,
    dry_run: bool,
    force: bool,
    quiet: bool,
) -> list[dict[str, Any]]:
    """对一个阶段的每个条目做筛选判定（``--dry-run`` 时只留空，没有真实结果可判）。

    判定分两段，顺序不能反（C-1）：

    1. **先看 ``drive_entries`` 的记录**：``blocked``/``deferred``/``skipped`` 是
       "这一条没提交"，``failed`` 是"提交/作业失败"——它们**没有远端产物**，直接落
       对应判定（``blocked``/``deferred``/``skipped``/``failed``），绝不 fetch、绝不落
       ``no_result``。以前不分流，这些条目会走到 fetch，拿不到 OUTCAR/CONTCAR 后被写成
       ``no_result``、理由还是"远端产物可能已被清理"——把"没提交"报成"结果丢了"，
       且同一材料在计数里同时出现 blocked 与 no_result。
    2. 只有**真的提交过**的条目才走 fetch → 三源判定 → 筛选。

    判定前要 fetch **完整**产物（``stages[].screen`` 有规则、或后面还要用上一阶段的
    结构产物、或这是**最后一个阶段**时）：``status --poll`` 只读 OUTCAR 的**摘要**
    （head + grep 关键行），而最大受力在 VASP 6 的 ``FORCES: max atom, RMS`` 之后
    **换行**给出——摘要里没有那几个数，于是 ``max_force_ev_per_ang`` 是 ``None``。拿这个
    ``None`` 去筛，结果就是"全部因缺证据被拒绝"（2026-12-01 在测试机上真实撞到：
    两条材料都被判"结果里没有最大受力"）。所以：**先把完整产物拉回来，再判定**。
    最后一个阶段也拉：流水线的产物就是幸存者的完整结果。

    C-2：产物清单与"上一阶段的结构产物"来自**引擎契约**（``_artifact_contract``），
    不再写死 ``OUTCAR``/``CONTCAR``；非 POSCAR 风格的结构产物（QE 的 ``pw.out``）
    交给 :func:`_material_from_structure` 的通用解析。C-3：是否重取由"文件齐全
    **且**本地已有一次完整判定"决定，``run_fetch`` 的退出码不再被丢弃。
    M1：``status == "cached"``（作业全命中 CAS、没有远端作业）走
    :func:`_cached_decision`——用 CAS 里的收敛结果判定、并把结构产物回放到本运行，
    不再落 ``no_result``。
    """
    if dry_run:
        return []
    needs_outputs = stage.screen is not None or needs_structure or final
    by_entry = {str(record.get("entry_id")): record for record in records}
    decisions: list[dict[str, Any]] = []
    for item in items:
        run_id = _run_id(setup, item)
        record = by_entry.get(item.entry.entry_id) or {}
        status = str(record.get("status") or "")
        preflight = _STATUS_DECISIONS.get(status)
        if preflight is not None:
            decisions.append(
                _preflight_decision(
                    stage=stage, item=item, run_id=run_id, record=record, decision=preflight
                )
            )
            continue
        plan = _load_plan_or_none(context, run_id)
        jobs = _jobs_of(context, run_id)
        failures = _failures_of(context, run_id)
        if plan is None:
            verdict = evaluate_screen(None, result=None, jobs=jobs, failures=failures)
            if status == "cached":
                # CAS 命中但没有计划目录：没有作业可拉、也没有可回放的步骤信息，
                # 仍然**不能**报 no_result（结果在 CAS 里，不在"丢了"这一档）。
                decisions.append(
                    {
                        "entry_id": item.entry.entry_id,
                        "run_id": run_id,
                        "stage": stage.id,
                        "status": status,
                        "final_step": None,
                        "decision": DECISION_CACHED,
                        "cache_hit": True,
                        "reason": (
                            "命中 CAS（这一条没有提交作业），但计划目录缺失，无法确定"
                            "回放哪一步的结果：本运行不升级；重跑或 --force 强制重算"
                        ),
                        "checks": [
                            {
                                "rule": "cache_plan",
                                "expected": "有计划目录（能定位命中的步骤）",
                                "actual": None,
                                "passed": False,
                                "message": "计划目录缺失：无法从 CAS 回放判定",
                            }
                        ],
                        "result": None,
                    }
                )
                continue
            decisions.append(
                {
                    "entry_id": item.entry.entry_id,
                    "run_id": run_id,
                    "stage": stage.id,
                    "status": status,
                    "final_step": None,
                    "decision": verdict.decision,
                    "reason": "没有计划目录（这条没有真的规划成功）：" + verdict.reason,
                    "checks": verdict.checks,
                }
            )
            continue
        step = final_step(plan)
        contract = _artifact_contract(
            context, step, platform=_run_platform(context, run_id, setup.platform)
        )
        if status == "cached":
            # M1：作业全命中 CAS（没有远端作业）。用 CAS 里已收敛的结果做筛选判定，
            # 并通过回放 CAS 产物（CONTCAR/CHGCAR…）把结构交给下一阶段——否则升级链
            # 在这里断掉，而报告会把它写成"结果丢了"。
            decisions.append(
                _cached_decision(
                    context,
                    stage=stage,
                    item=item,
                    run_id=run_id,
                    step=step,
                    contract=contract,
                    needs_structure=needs_structure,
                )
            )
            continue
        result = _find_result(context, run_id, step.id)
        outputs: Path | None = None
        outputs_problem = ""
        outputs_decision = DECISION_NO_RESULT
        live = [job for job in jobs if job.state not in TERMINAL_STATES]
        if needs_outputs and not live:
            outcome = _fetch_outputs(
                context,
                console,
                run_id=run_id,
                step=step,
                contract=contract,
                jobs=jobs,
                submit_status=status,
                want_structure=needs_structure,
                quiet=quiet,
                force=force,
            )
            outputs, outputs_problem, outputs_decision = (
                outcome.outputs,
                outcome.problem,
                outcome.decision,
            )
            if not outputs_problem:
                # fetch 会用**完整**产物重解析并写库：最大受力只有这样才有值
                result = _find_result(context, run_id, step.id)
        decision: dict[str, Any] = {
            "entry_id": item.entry.entry_id,
            "run_id": run_id,
            "stage": stage.id,
            "status": status,
            "engine": contract.engine,
            "final_step": step.id,
            "recipe": {"id": step.recipe_id, "version": step.recipe_version},
            "parameters": parameter_evidence(step),
            "result": _result_summary(result),
        }
        if outputs_problem:
            decision.update(
                {
                    "decision": outputs_decision,
                    "reason": outputs_problem,
                    "checks": [
                        {
                            "rule": "outputs_present",
                            "expected": (
                                "引擎契约要求的产物已拉回且能判定："
                                + "、".join(contract.file_names(want_structure=needs_structure))
                            ),
                            "actual": str(outputs) if outputs else None,
                            "passed": False,
                            "message": outputs_problem,
                        }
                    ],
                    "outputs": str(outputs) if outputs else None,
                }
            )
            decisions.append(decision)
            continue
        verdict = evaluate_screen(stage.screen, result=result, jobs=jobs, failures=failures)
        decision.update(
            {
                "decision": verdict.decision,
                "reason": verdict.reason,
                "checks": verdict.checks,
                "outputs": str(outputs) if outputs else None,
            }
        )
        if verdict.decision == DECISION_PASSED and needs_structure:
            structure_path = contract.structure_path(outputs)
            if structure_path is None:
                problem = (
                    "这一条判定通过，但引擎契约里的结构产物没有拿到（"
                    f"{contract.structure or '引擎未声明结构产物'}）：不能带着它升级"
                )
                decision.update(
                    {
                        "decision": DECISION_NO_RESULT,
                        "reason": problem,
                        "checks": [
                            *(decision.get("checks") or []),
                            {
                                "rule": "structure_present",
                                "expected": f"有结构产物（{contract.structure or '?'}）",
                                "actual": None,
                                "passed": False,
                                "message": problem,
                            },
                        ],
                    }
                )
            else:
                decision["structure"] = {
                    "path": str(structure_path),
                    "file": structure_path.name,
                    "format": contract.structure_format,
                    "engine": contract.engine,
                }
        decisions.append(decision)
    return decisions


def _find_result(context: AppContext, run_id: str, step_id: str) -> ResultRecord | None:
    return next(
        (record for record in _results_of(context, run_id) if record.step_id == step_id),
        None,
    )


# ---------------------------------------------------------------------------
# 引擎产物契约（C-2）：不 import 任何具体引擎，只问接口
# ---------------------------------------------------------------------------

#: POSCAR 风格的结构文件名/后缀：只有这几种才用 ``MaterialSpec.from_poscar`` 解析
_POSCAR_STYLE_NAMES = frozenset({"POSCAR", "CONTCAR"})
_POSCAR_STYLE_SUFFIXES = frozenset({".vasp", ".poscar", ".contcar"})


@dataclass(frozen=True)
class _ArtifactContract:
    """一步作业的产物契约（C-2）：**全部来自引擎/配方**，不写死文件名。

    * ``required``——``engine.required_outputs()``：缺了就不能判定；
    * ``structure``——"上一阶段最终结构"在哪个文件里：取本步 ``step.restart_from``
      的 ``poscar``（VASP：``CONTCAR``）或 ``structure``（QE：``pw.out``）；配方没
      声明时才退回引擎产物清单里的 POSCAR 风格文件名；
    * ``structure_format``——``poscar`` 才用 ``Poscar``，其余交给通用第三方解析
      （见 :func:`_material_from_structure`）。
    """

    engine: str
    required: tuple[str, ...]
    structure: str | None
    structure_format: str

    def file_names(self, *, want_structure: bool) -> tuple[str, ...]:
        """要"齐全"才算完整的文件名（结构产物只在下一阶段真的要用时才要求）。"""
        names = list(self.required)
        if want_structure and self.structure and self.structure not in names:
            names.append(self.structure)
        return tuple(names)

    def structure_path(self, outputs: Path | None) -> Path | None:
        if outputs is None or not self.structure:
            return None
        candidate = outputs / Path(self.structure).name
        return candidate if _nonempty(candidate) else None


def _structure_format(name: str | None) -> str:
    """``poscar`` = POSCAR 风格；``auto`` = 交给通用解析；``""`` = 没声明。"""
    if not name:
        return ""
    candidate = Path(name)
    if (
        candidate.name.upper() in _POSCAR_STYLE_NAMES
        or candidate.suffix.lower() in _POSCAR_STYLE_SUFFIXES
    ):
        return "poscar"
    return "auto"


def _structure_artifact_name(step: Any, engine: Any) -> str | None:
    """引擎/配方声明的"上一阶段最终结构"文件名（C-2）。

    配方 ``restart_from`` 是**语义名 → 上游产物文件**：VASP 写
    ``{poscar: CONTCAR}``、QE 写 ``{structure: pw.out}``。这里只认这两个语义名，
    拿不到才退回引擎产物清单里的 POSCAR 风格文件名（单步配方的 VASP 用 CONTCAR）。
    """
    restart = {str(key).lower(): str(value) for key, value in (step.restart_from or {}).items()}
    declared = restart.get("poscar") or restart.get("structure")
    if declared:
        return declared
    candidates = [
        *engine.cache_products(step.step_name),
        *engine.fetch_files(),
        *engine.fetch_step_files(step.step_name),
    ]
    for name in candidates:
        if _structure_format(str(name)) == "poscar":
            return str(name)
    return None


def _artifact_contract(context: AppContext, step: Any, *, platform: str) -> _ArtifactContract:
    """从**引擎接口**取本步的产物清单（C-2）。

    ``required_outputs()`` / ``fetch_files()`` / ``fetch_step_files()`` /
    ``cache_products()`` 都是 ``engines/base.py`` 的契约；workflow 侧不认识
    OUTCAR/CONTCAR/pw.out 这些具体文件名——它们由引擎与配方（``restart_from``）给。
    """
    spec = context.platform(platform)
    engine = context.engine(step.engine or spec.engine, platform=spec.name)
    structure = _structure_artifact_name(step, engine)
    return _ArtifactContract(
        engine=str(getattr(engine, "name", "") or step.engine),
        required=tuple(str(name) for name in engine.required_outputs()),
        structure=structure,
        structure_format=_structure_format(structure),
    )


def _run_platform(context: AppContext, run_id: str, fallback: str) -> str:
    """运行记录里记的平台（引擎由平台配置决定；取不到才用调用方的）。"""
    record = context.store.load_run(run_id)
    return str(record.platform) if record is not None and record.platform else fallback


# ---------------------------------------------------------------------------
# 结构产物解析（C-2）：POSCAR 用一个解析器，其余用通用第三方解析
# ---------------------------------------------------------------------------


def _material_from_structure(path: Path, *, structure_format: str) -> MaterialSpec:
    """把"上一阶段的结构产物"读成 ``MaterialSpec``。

    两种口径（C-2）：

    * ``poscar``：``Poscar.from_file``（保留 Selective dynamics），与既有行为一致；
    * ``auto``：非 POSCAR 风格（QE 的 ``pw.out`` 把几何内联在输出里）。用**通用第三方
      解析**：先 ``ase.io.espresso.read_espresso_out``（取**最后一帧**——``vc-relax``
      的 ``Begin final coordinates`` 就在最后），再退回 ``ase.io.read`` 自动识别格式；
      最后经 pymatgen ``AseAtomsAdaptor`` 变成 ``Structure``。

    两条都失败就抛 ``ValueError``（带上每次尝试的异常），由调用方把这一条降级成
    ``no_result`` 并写明"本引擎的结构产物无法在本地解析 + 文件名"。**不**退回"沿用
    上一阶段输入材料"：那会让 QE 的升级阶段从原始构型重算，是静默错。
    """
    if structure_format == "poscar":
        return MaterialSpec.from_poscar(str(path))
    atoms = _atoms_from_generic_output(path)
    from pymatgen.io.ase import AseAtomsAdaptor

    structure = AseAtomsAdaptor.get_structure(atoms)
    return MaterialSpec.from_structure(structure, source_path=str(path))


def _atoms_from_generic_output(path: Path) -> Any:
    """通用结构解析：先按 QE 输出解析，再让 ASE 自动识别（返回 ``Atoms``）。"""
    errors: list[str] = []
    try:
        from ase.io.espresso import read_espresso_out

        with path.open("r", encoding="utf-8", errors="replace") as handle:
            images = [atoms for atoms in read_espresso_out(handle) if atoms is not None]
        if images:
            return images[-1]
        errors.append("ASE 的 QE 输出解析器没有读到原子构型")
    except Exception as exc:
        errors.append(f"ase.io.espresso：{type(exc).__name__}: {exc}")
    try:
        import ase.io

        return ase.io.read(str(path), index=-1)
    except Exception as exc:
        errors.append(f"ase.io.read：{type(exc).__name__}: {exc}")
    raise ValueError("；".join(errors))


# ---------------------------------------------------------------------------
# 阶段判定：先按 drive 记录分流，再 fetch + 三源判定（C-1）
# ---------------------------------------------------------------------------

#: drive 记录里的条目状态 → 阶段判定（C-1）。这四种都**不该进 fetch**：
#:
#: * ``blocked``/``deferred``/``skipped``——这一条**从未提交**（计划被拒/配额不够/
#:   策略跳过），远端根本没有产物，去 fetch 只会得到"没有作业记录"再被写成
#:   ``no_result``；
#: * ``failed``——规划/提交/作业失败，失败**有归因**（诊断码/退出码），不是"结果丢了"。
_STATUS_DECISIONS: dict[str, str] = {
    "blocked": DECISION_BLOCKED,
    "deferred": DECISION_DEFERRED,
    "skipped": DECISION_SKIPPED,
    "failed": DECISION_FAILED,
}

#: 作业终态里"没成功"的那一组（与 ``batch_run.FAILED_STATES`` 同口径）
_FAILED_JOB_STATES: frozenset[JobState] = TERMINAL_STATES - {JobState.SUCCEEDED}


def _preflight_decision(
    *,
    stage: WorkflowStage,
    item: WorkItem,
    run_id: str,
    record: dict[str, Any],
    decision: str,
) -> dict[str, Any]:
    """把 drive 记录的 blocked/deferred/skipped/failed **直接**变成阶段判定（C-1）。

    这些条目没有远端产物，判定必须由**提交记录**给出：理由里原样带上 drive 的阻断
    诊断码/失败细节（``detail``）——报告要让用户看到"是计划被拒"还是"配额不够"，
    而不是"远端产物可能已被清理"。
    """
    status = str(record.get("status") or "")
    codes = [
        str(diagnostic.get("code"))
        for diagnostic in (record.get("blocking_diagnostics") or [])
        if diagnostic.get("code")
    ]
    detail = str(record.get("error") or record.get("detail") or "").strip()
    if decision == DECISION_BLOCKED:
        reason = "计划有阻断性诊断，这一条没有提交（不 fetch、不判定）"
        if codes:
            reason += "：" + "、".join(dict.fromkeys(codes))
        elif detail:
            reason += "：" + detail
        expected = "没有阻断性诊断（submit 会接受这个计划）"
    elif decision == DECISION_DEFERRED:
        reason = "配额/等待预算不足，本轮没有提交（不 fetch、不判定；重跑同一条命令会继续）"
        if detail:
            reason += "：" + detail
        expected = "本轮拿到配额并提交"
    elif decision == DECISION_SKIPPED:
        reason = "被 on_error=stop 策略跳过（不 fetch、不判定）"
        if detail:
            reason += "：" + detail
        expected = "前面的条目全部成功（on_error=stop 不会跳过）"
    else:
        reason = "规划/提交/作业失败，这一条没有可判定的结果（不 fetch、不判定）"
        if detail:
            reason += "：" + detail
        expected = "计划可提交、提交成功且作业成功"
    checks: list[dict[str, Any]] = [
        {
            "rule": f"submit:{status or 'unknown'}",
            "expected": expected,
            "actual": status,
            "passed": False,
            "message": reason,
        }
    ]
    if codes:
        checks.append(
            {
                "rule": "blocking_diagnostics",
                "expected": "没有阻断性诊断",
                "actual": codes,
                "passed": False,
                "message": reason,
            }
        )
    payload: dict[str, Any] = {
        "entry_id": item.entry.entry_id,
        "run_id": run_id,
        "stage": stage.id,
        "status": status,
        "final_step": record.get("final_step"),
        "recipe": record.get("recipe"),
        "parameters": dict(record.get("parameters") or {}),
        "result": None,
        "decision": decision,
        "reason": reason,
        "checks": checks,
    }
    if codes:
        payload["blocking_diagnostics"] = codes
    return payload


def _cached_decision(
    context: AppContext,
    *,
    stage: WorkflowStage,
    item: WorkItem,
    run_id: str,
    step: Any,
    contract: _ArtifactContract,
    needs_structure: bool,
) -> dict[str, Any]:
    """CAS 命中（``status == "cached"``）的条目用**缓存结果**做判定（M1）。

    为什么不能沿用 ``no_result``：这一条确实没有提交作业，但结果并没有丢——它在 CAS
    里（``state/cache.py``：``result.json`` 只在收敛时写入，``outputs/`` 有
    CONTCAR/CHGCAR 的哈希清单）。所以判定走"读缓存 → 同一套 ``evaluate_screen`` 筛"；
    通过且下一阶段要用结构时，把 CAS 里**经过哈希校验**的结构产物回放到本运行的
    ``outputs/``，升级链就不断。

    判定词是 ``cached``（不是 ``passed``）：看板要能区分"本运行真算通过"和"从缓存回放
    通过"，筛选结论放在 ``screen`` 里。CAS 条目缺失/损坏时同样落 ``cached``（不升级、
    不计失败退出），理由写清"为什么不能升级"。
    """
    base: dict[str, Any] = {
        "entry_id": item.entry.entry_id,
        "run_id": run_id,
        "stage": stage.id,
        "status": "cached",
        "cache_hit": True,
        "cache_key": str(step.cache_key or ""),
        "engine": contract.engine,
        "final_step": step.id,
        "recipe": {"id": step.recipe_id, "version": step.recipe_version},
        "parameters": parameter_evidence(step),
        "result": None,
    }
    key = str(step.cache_key or "")
    entry = context.cache.get(key) if len(key) >= 4 else None
    cache_check: dict[str, Any] = {
        "rule": "cache_hit",
        "expected": "CAS 里有该步骤的收敛结果（result.json）",
        "actual": key or None,
        "passed": entry is not None,
        "message": (
            f"CAS 命中 {key[:12]}：有收敛结果"
            if entry is not None
            else f"CAS 条目 {key[:12] or '（空 cache_key）'} 不可读：被并发清理/损坏/未收敛"
        ),
    }
    if entry is None:
        base.update(
            {
                "decision": DECISION_CACHED,
                "reason": (
                    "命中 CAS（这一条没有提交作业），但缓存条目在判定时已不可读"
                    "（被并发清理/损坏/未收敛）：本运行不升级；重跑或 --force 强制重算"
                ),
                "checks": [cache_check],
            }
        )
        return base
    try:
        parsed = ParsedResult.model_validate(entry.result)
        parsed = parsed.model_copy(update={"step_id": step.id, "cache_key": key})
        record = ResultRecord.from_parsed(parsed, run_id=run_id)
    except Exception as exc:
        base.update(
            {
                "decision": DECISION_CACHED,
                "reason": (
                    "命中 CAS（这一条没有提交作业），但缓存结果无法还原成结果记录"
                    f"（{type(exc).__name__}: {exc}）：本运行不升级；--force 可强制重算"
                ),
                "checks": [
                    cache_check,
                    {
                        "rule": "cache_result",
                        "expected": "CAS 的 result.json 可还原为收敛结果",
                        "actual": f"{type(exc).__name__}: {exc}",
                        "passed": False,
                        "message": "缓存结果损坏：不能拿它做判定",
                    },
                ],
            }
        )
        return base
    verdict = evaluate_screen(stage.screen, result=record, jobs=[], failures=[])
    checks: list[dict[str, Any]] = [cache_check, *verdict.checks]
    base.update(
        {
            "decision": DECISION_CACHED,
            "result": _result_summary(record),
            "checks": checks,
            "screen": {
                "decision": verdict.decision,
                "reason": verdict.reason,
                "checks": verdict.checks,
            },
        }
    )
    if verdict.decision != DECISION_PASSED:
        base["reason"] = (
            f"命中 CAS（这一条没有提交作业）：缓存结果没有通过本阶段筛选 —— {verdict.reason}"
        )
        return base
    structure_name = contract.structure
    payload = entry.product_bytes(structure_name) if structure_name else None
    if not needs_structure:
        base["reason"] = "命中 CAS（这一条没有提交作业）：按缓存结果通过筛选"
        return base
    if payload is None:
        # 结构产物没进 CAS（超过体积上限/旧条目没有哈希清单）：这条不升级，但**不**
        # 算失败——结果本身是好的，只是"没有可回放的几何"。
        base.update(
            {
                "reason": (
                    "命中 CAS（这一条没有提交作业）：按缓存结果通过筛选，但 CAS 里没有"
                    f"可回放的结构产物（{structure_name or '引擎未声明结构产物'}）："
                    "本运行不升级；--force 可强制重算"
                ),
                "checks": [
                    *checks,
                    {
                        "rule": "cache_structure",
                        "expected": f"CAS 里有 {structure_name} 的哈希校验产物",
                        "actual": None,
                        "passed": False,
                        "message": "CAS 没有结构产物：不能交给下一阶段（不升级，也不算失败）",
                    },
                ],
                "structure": {
                    "path": None,
                    "file": structure_name,
                    "format": contract.structure_format,
                    "engine": contract.engine,
                },
            }
        )
        return base
    outputs = _outputs_dir(context, run_id, step.id)
    outputs.mkdir(parents=True, exist_ok=True)
    target = outputs / Path(str(structure_name)).name
    target.write_bytes(payload)
    base["structure"] = {
        "path": str(target),
        "file": target.name,
        "format": contract.structure_format,
        "engine": contract.engine,
        "source": "cache",
    }
    base["reason"] = (
        "命中 CAS（这一条没有提交作业）：按缓存结果通过筛选，"
        f"结构产物 {target.name} 已从 CAS 回放到本运行的 outputs/"
    )
    return base


def _upstream_from(
    setup: Setup,
    stage: WorkflowStage,
    items: list[WorkItem],
    decisions: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """把"本阶段放行的条目 → 下一阶段的输入材料"整理出来（C-2）。

    结构产物文件由引擎契约决定（``decision["structure"]["file"]``：VASP 是
    ``CONTCAR``，QE 是 ``pw.out``），不再写死 ``CONTCAR``。解析**必须容错**
    （P4 阶段审查 D3）：``fetch`` 只校验哈希与存在、不解析结构，所以传输截断/占位的
    坏文件能进本地 ``outputs/``；以前它会在阶段之间抛 ``IndexError``，整条
    ``workflow run`` 崩在阶段 1 之后。现在把这一条降级成 ``no_result``（其余材料照常
    升级），报告照写，理由里带上解析异常与文件名。
    """
    by_entry = {item.entry.entry_id: item for item in items}
    upstream: dict[str, dict[str, Any]] = {}
    for decision in decisions:
        kind = decision.get("decision")
        if kind == DECISION_CACHED:
            # M1：缓存回放且筛选通过 = 与 passed 同等放行（结构产物已回放到 outputs/）
            if (decision.get("screen") or {}).get("decision") != DECISION_PASSED:
                continue
        elif kind != DECISION_PASSED:
            continue
        structure = decision.get("structure") or {}
        path = structure.get("path")
        if not path:
            continue
        original = by_entry.get(str(decision["entry_id"]))
        if original is None:  # pragma: no cover - 决策来自本阶段条目
            continue
        path_obj = Path(str(path))
        structure_format = str(structure.get("format") or _structure_format(path_obj.name))
        try:
            material = _material_from_structure(path_obj, structure_format=structure_format)
        except Exception as exc:
            if structure_format == "poscar":
                reason = (
                    f"上一阶段的 CONTCAR 解析失败（{type(exc).__name__}: {exc}）："
                    "这条不能带着坏结构升级"
                )
                expected = "上一阶段 CONTCAR 可解析"
            else:
                reason = (
                    f"本引擎的结构产物无法在本地解析（{path_obj.name}）："
                    f"{type(exc).__name__}: {exc}；这条不能带着坏结构升级"
                )
                expected = f"上一阶段结构产物可解析（{path_obj.name}）"
            decision.update(
                {
                    "decision": DECISION_NO_RESULT,
                    "reason": reason,
                    "checks": [
                        *(decision.get("checks") or []),
                        {
                            "rule": "structure_parse",
                            "expected": expected,
                            "actual": f"{type(exc).__name__}: {exc}",
                            "passed": False,
                            "message": (
                                "产物已在本机：修/换结构产物后重跑（--force 会强制重取），"
                                "或换一条材料"
                            ),
                        },
                    ],
                    "structure": {**structure, "path": None},
                }
            )
            continue
        material = derived_material(material, properties=original.entry.properties)
        upstream[str(decision["entry_id"])] = {
            "stage_id": stage.id,
            "structure_path": str(path_obj),
            "structure_file": path_obj.name,
            "material": material,
            "result": decision.get("result"),
        }
    return upstream


@dataclass(frozen=True)
class _FetchOutcome:
    """一次"保证产物完整"的结果（C-3）。

    ``problem`` 为空 = 产物齐全且已有一次完整判定；否则 ``decision`` 说明这条该落
    哪个判定（``failed``/``no_result``），``problem`` 是给用户看的具体理由。
    """

    outputs: Path | None
    problem: str
    decision: str


def _nonempty(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:  # pragma: no cover - 极罕见的瞬时 IO/权限问题
        return False


def _missing_names(outputs: Path, names: tuple[str, ...]) -> list[str]:
    return [name for name in names if not _nonempty(outputs / Path(name).name)]


def _last_failure(context: AppContext, run_id: str, step_id: str) -> dict[str, Any] | None:
    """这一次运行里该作业最后一条失败记录（没有就是 ``None``）。"""
    relevant = [
        failure
        for failure in _failures_of(context, run_id)
        if str(failure.get("step_id")) == str(step_id)
    ]
    return relevant[-1] if relevant else None


def _has_conclusion(context: AppContext, run_id: str, step_id: str) -> bool:
    """本地是否已有**一次完整的判定结论**（C-3 的"已完整"判据之一）。

    只看"文件在不在"会漏掉两类不该复用本地产物的状态：一次瞬断拉回半截文件、或用户
    手动 ``fetch`` 时作业还在跑（``fetch`` 拒绝判定）。所以"已完整"必须是文件齐全
    **且**"这一次真的完成过三源判定"：结果库里有该作业的结果，或失败记录的 ``evidence``
    带 ``convergence``（``fetch`` 只在三源齐了、判定跑完后才写这种证据；"缺文件/调度器
    状态不明"写的失败记录不带它）。
    """
    if _find_result(context, run_id, step_id) is not None:
        return True
    failure = _last_failure(context, run_id, step_id)
    if failure is None:
        return False
    evidence = failure.get("evidence")
    if isinstance(evidence, str):
        try:
            evidence = json.loads(evidence)
        except ValueError:  # pragma: no cover - 老库里可能不是 JSON
            evidence = None
    return isinstance(evidence, dict) and "convergence" in evidence


def _fetch_outputs(
    context: AppContext,
    console: Console,
    *,
    run_id: str,
    step: Any,
    contract: _ArtifactContract,
    jobs: list[JobRecord],
    submit_status: str,
    want_structure: bool,
    quiet: bool,
    force: bool = False,
) -> _FetchOutcome:
    """确保该作业的**完整**产物在本地（C-2/C-3）：不完整就 ``assayer fetch`` 重取。

    为什么要完整产物：``status --poll`` 的摘要里 ``FORCES: max atom, RMS`` 后面的数值
    **换行了**，摘要只保留匹配行本身 ⇒ 最大受力解析不出来；筛选（尤其"受力 ≤ 阈值"）
    必须建立在完整产物上。结构产物同时是 ``input: previous`` 阶段的输入，一次拉回即用。

    C-3 的两处口径修正：

    * **不再"文件存在即成功"**：一次瞬断、或作业还在跑时手动 ``fetch`` 会留下半截
      文件；只有"文件齐全 **且** 本地已有完整判定"才算完整（见 :func:`_has_conclusion`），
      否则重取——重跑同一条命令因此真的能继续；
    * **``run_fetch`` 的退出码不再丢弃**：非零写进判定理由并落 ``failed``，不再静默
      当成"拿到产物"。``--force`` 可强制重取。

    缺文件时的理由按原因分开（C-1d）：**从未提交**（没有作业记录）/ 命中 CAS（没有远端
    作业）/ **作业失败**（没有可判定产物）/ **远端真的没有契约要求的产物**；一律不再写
    "远端产物可能已被清理"。
    """
    outputs = _outputs_dir(context, run_id, step.id)
    names = contract.file_names(want_structure=want_structure)
    missing = _missing_names(outputs, names)
    if not force and not missing and _has_conclusion(context, run_id, step.id):
        return _FetchOutcome(outputs, "", "")
    if not jobs:
        # 没有作业记录 = 这一条没有真的提交过（blocked/deferred/skipped 已在判定前
        # 分流；走到这里的是 CAS 命中或历史遗留的半截运行）。**不去 fetch**：没有作业
        # 可拉，也不许把理由写成"远端产物可能已被清理"。
        what = (
            "全部作业命中 CAS（缓存命中，没有远端作业记录）"
            if submit_status == "cached"
            else "没有任何作业记录（这一条没有真的提交过）"
        )
        return _FetchOutcome(
            outputs, f"{what}；本地也没有完整产物：缺 {missing or names}", DECISION_NO_RESULT
        )
    try:
        code = run_fetch(context, console=_sink() if quiet else console, run_id=run_id, force=force)
    except Exception as exc:
        return _FetchOutcome(
            outputs,
            f"assayer fetch 调用失败：{type(exc).__name__}: {exc}",
            DECISION_FAILED,
        )
    missing = _missing_names(outputs, names)
    # 先看"这一次真的拿到了完整产物并完成判定"：``run_fetch`` 是对**整个 run**
    # （可能含多个步骤作业）拉回，别的作业失败会让返回码非零，但本步的证据完整时
    # 不该被牵连成失败。
    if not missing and _has_conclusion(context, run_id, step.id):
        return _FetchOutcome(outputs, "", "")
    if code != 0:
        return _FetchOutcome(
            outputs,
            f"assayer fetch 返回 {code}（拉回没成功；这是拉取失败，不是「远端产物已被清理」）"
            + (f"：仍缺 {missing}" if missing else ""),
            DECISION_FAILED,
        )
    if missing:
        failed = sorted({job.state.value for job in jobs if job.state in _FAILED_JOB_STATES})
        if failed:
            return _FetchOutcome(
                outputs,
                f"作业未成功（{', '.join(failed)}），没有可判定的产物：缺 {missing}",
                DECISION_FAILED,
            )
        return _FetchOutcome(
            outputs,
            f"作业已到终态，但远端没有引擎契约要求的产物（{contract.engine}）：缺 {missing}",
            DECISION_FAILED,
        )
    if not _has_conclusion(context, run_id, step.id):
        failure = _last_failure(context, run_id, step.id)
        detail = str((failure or {}).get("reason") or "").strip()
        return _FetchOutcome(
            outputs,
            "产物已拉回，但 fetch 没完成三源判定" + (f"：{detail}" if detail else ""),
            DECISION_NO_RESULT,
        )
    return _FetchOutcome(outputs, "", "")


def _outputs_dir(context: AppContext, run_id: str, step_id: str) -> Path:
    record = context.store.load_run(run_id)
    base = (
        Path(record.local_dir) if record is not None and record.local_dir else context.runs(run_id)
    )
    return base / step_dir_name(step_id) / "outputs"


# ---------------------------------------------------------------------------
# 状态读取（全部走 SQLite / 运行目录，不连远端）
# ---------------------------------------------------------------------------


def _load_plan_or_none(context: AppContext, run_id: str) -> ExecutionPlan | None:
    path = context.runs(run_id) / "plan.json"
    if not path.is_file():
        record = context.store.load_run(run_id)
        if record is not None and record.local_dir:
            alternative = Path(record.local_dir) / "plan.json"
            if alternative.is_file():
                path = alternative
            else:
                return None
        else:
            return None
    try:
        return load_plan(path)
    except Exception:  # 计划文件坏掉：当作没有（判定会落到 no_result，原因写清楚）
        return None


def _jobs_of(context: AppContext, run_id: str) -> list[JobRecord]:
    try:
        return context.store.load_jobs(run_id)
    except Exception:  # pragma: no cover - 老库
        return []


def _results_of(context: AppContext, run_id: str) -> list[ResultRecord]:
    try:
        return context.store.list_results(run_id)
    except Exception:  # pragma: no cover - 老库
        return []


def _failures_of(context: AppContext, run_id: str) -> list[dict[str, Any]]:
    try:
        return context.store.list_failures(run_id)
    except Exception:  # pragma: no cover - 老库
        return []


# ---------------------------------------------------------------------------
# 记录与报告
# ---------------------------------------------------------------------------


def _fill_stage_record(
    record: dict[str, Any], plan: ExecutionPlan, artifacts: dict[str, Path]
) -> None:
    step = final_step(plan)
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
                {"code": item.code, "message": item.message, "hint": item.hint}
                for item in plan.blocking_diagnostics
            ],
            "final_step": step.id,
            "recipe": {"id": step.recipe_id, "version": step.recipe_version},
            "parameters": parameter_evidence(step),
        }
    )


def _stage_block(
    setup: Setup,
    stage: WorkflowStage,
    *,
    records: list[dict[str, Any]],
    skipped: list[dict[str, Any]],
    final: bool,
    drive: Any | None = None,
    drain: dict[str, Any] | None = None,
    decisions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    decisions = decisions or []
    statuses: dict[str, int] = {}
    for record in records:
        status = str(record.get("status", "-"))
        statuses[status] = statuses.get(status, 0) + 1
    block: dict[str, Any] = {
        "id": stage.id,
        "description": stage.description,
        "input": stage.input,
        "final": final,
        "calculations": [calc.as_dict() for calc in stage.calculations],
        "screen": stage.screen.as_dict() if stage.screen else None,
        "budget": setup.budget.as_dict(),
        "counts": {
            "entries": len(records),
            "skipped": len(skipped),
            "steps": sum(int(record.get("num_steps", 0)) for record in records),
            "total_core_hours": round(
                sum(float(record.get("total_core_hours", 0.0)) for record in records), 4
            ),
            "statuses": statuses,
            "decisions": _decision_counts_payload(decisions),
        },
        "entries": records,
        "skipped": skipped,
        "decisions": decisions,
    }
    if drive is not None:
        block["drive"] = {
            "in_flight": drive.in_flight,
            "wait_rounds": drive.wait_rounds,
            "overruns": drive.overruns,
            "run_ids": list(drive.run_ids),
        }
    if drain is not None:
        block["drain"] = drain
    return block


def _decision_counts_payload(decisions: list[dict[str, Any]]) -> dict[str, int]:
    """报告里的逐阶段判定合计：**键集稳定**（C-1 新增词即使为 0 也出现）。

    ``cli.workflow.decision_counts`` 的返回值只保证四个既有词，看板/汇总要按新增词
    取值时希望"0 条"与"没统计"分得开，所以这里把 ``DECISION_KINDS`` 补齐。
    """
    counts = decision_counts(decisions)
    for kind in DECISION_KINDS:
        counts.setdefault(kind, 0)
    return counts


def _batch_payload(expansion: BatchExpansion, *, platform: str) -> dict[str, Any]:
    return {
        "id": expansion.batch_id,
        "file": str(expansion.batch_file),
        "platform": platform,
        "policy": expansion.policy.as_dict(),
        "counts": dict(expansion.counts),
        "entries": [
            {
                "entry_id": entry.entry_id,
                "formula": entry.formula,
                "num_sites": entry.num_sites,
                "fingerprint": entry.fingerprint,
                "source": entry.source,
                "source_path": entry.source_path,
            }
            for entry in expansion.entries
        ],
        "skipped": [skip_payload(item) for item in expansion.skipped],
        "failures": [failure_payload(item) for item in expansion.failures],
    }


def _workflow_counts(
    stages: list[dict[str, Any]], *, expansion: BatchExpansion | None = None
) -> dict[str, Any]:
    counts: dict[str, Any] = {
        "stages": len(stages),
        "entries": 0,
        "submitted": 0,
        "completed": 0,
        "cached": 0,
        "rendered": 0,
        "deferred": 0,
        "skipped_by_policy": 0,
        "failed": 0,
        "blocked": 0,
        "expansion_failures": 0,
        "steps": 0,
        "total_core_hours": 0.0,
        "passed": 0,
        "rejected": 0,
        "no_result": 0,
        "pending": 0,
        "upgraded": 0,
    }
    #: 逐条判定合计（C-1）：键集合 = ``cli.workflow.DECISION_KINDS``，新增词只追加。
    #: ``blocked``/``deferred``/``skipped`` 在这里是**判定**层面的"没提交"，
    #: 与上面同名的**提交状态**计数（statuses 聚合）是两个口径，不要混用。
    decision_totals: dict[str, int] = dict.fromkeys(DECISION_KINDS, 0)
    #: 一条材料只要进过任一后续阶段就算"升级过"——**按 entry 去重**（C-1）：
    #: 以前 ``sum(entries)`` 在 3 阶段工作流里会把同一材料重复计"升级"。
    upgraded_entries: set[str] = set()
    for index, stage in enumerate(stages):
        statuses = (stage.get("counts") or {}).get("statuses") or {}
        for key in (
            "submitted",
            "completed",
            "cached",
            "rendered",
            "deferred",
            "skipped",
            "failed",
            "blocked",
        ):
            target = "skipped_by_policy" if key == "skipped" else key
            counts[target] += int(statuses.get(key, 0))
        # ``workflow plan`` 的后续阶段把阻断诊断记在条目的 ``blocking`` 上（status 仍是
        # planned）——以前只数 statuses["blocked"]，于是"4 条阻断"被报成 blocked=0、exit 0
        # （P4 阶段审查 D5）。run 路径的阻断条目 status 就是 blocked，已由上一行计入，
        # 这里用 status != "blocked" 避免重复。
        counts["blocked"] += sum(
            1
            for record in (stage.get("entries") or [])
            if record.get("status") != "blocked" and int(record.get("blocking") or 0) > 0
        )
        counts["steps"] += int((stage.get("counts") or {}).get("steps", 0))
        counts["total_core_hours"] += float(
            (stage.get("counts") or {}).get("total_core_hours", 0.0)
        )
        decisions = (stage.get("counts") or {}).get("decisions") or {}
        for key, value in decisions.items():
            decision_totals[key] = decision_totals.get(key, 0) + int(value)
        if index == 0:
            counts["entries"] = int((stage.get("counts") or {}).get("entries", 0))
        else:
            for record in stage.get("entries") or []:
                upgraded_entries.add(str(record.get("entry_id")))
            for decision in stage.get("decisions") or []:
                upgraded_entries.add(str(decision.get("entry_id")))
    # 既有扁平字段保持原义（"全部阶段合计"），新增判定在 ``decisions`` 里逐项可见。
    for key in ("passed", "rejected", "no_result", "pending"):
        counts[key] = decision_totals.get(key, 0)
    counts["decisions"] = decision_totals
    counts["upgraded"] = len(upgraded_entries)
    if expansion is not None:
        # 展开失败（坏结构文件）也算部分成功：少了一条材料却 exit 0 会把脚本骗过去（D6）
        counts["expansion_failures"] = len(expansion.failures)
    counts["total_core_hours"] = round(float(counts["total_core_hours"]), 4)
    return counts


def _result_summary(result: ResultRecord | None) -> dict[str, Any] | None:
    if result is None:
        return None
    return {
        "step_id": result.step_id,
        "cache_key": result.cache_key,
        "energy_ev": result.energy_ev,
        "band_gap_ev": result.band_gap_ev,
        "max_force_ev_per_ang": result.max_force_ev_per_ang,
        "walltime_seconds": result.walltime_seconds,
        "recorded_at": result.recorded_at,
    }


def _report_target(context: AppContext, expansion: BatchExpansion, report_path: str | None) -> Path:
    if report_path:
        return Path(report_path)
    return workflows_dir(context.project_dir) / f"{expansion.batch_id}-{_stamp()}.json"


def _write_report(target: Path, report: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_summary(target: Path, report: dict[str, Any]) -> None:
    """``workflow run --summary``：报告刚落盘，顺手按后缀格式写一份汇总表。"""
    summary = summary_document(report)
    format_name = format_for_path(target)
    payload = render_payload(summary, format_name)
    target.parent.mkdir(parents=True, exist_ok=True)
    encoding = "utf-8-sig" if format_name == "csv" else "utf-8"
    target.write_text(payload, encoding=encoding, newline="\n")


def _plan_exit_code(counts: dict[str, Any]) -> int:
    problems = counts["failed"] + counts["blocked"] + int(counts.get("expansion_failures", 0))
    return EXIT_PARTIAL if problems else EXIT_OK


def _run_exit_code(counts: dict[str, Any], *, dry_run: bool) -> int:
    if dry_run:
        return _plan_exit_code(counts)
    decisions = counts.get("decisions") or {}
    # 判定层面的"没走完"（C-1）：blocked/deferred/skipped/failed 以前不计入退出码，
    # 只有 no_result/pending 计——于是"一条提交失败"可能 exit 0。提交状态聚合
    # （counts["blocked"] 等）与判定可能指同一条材料，这里只求"有没有问题"，
    # 重复相加不会改变布尔结论。
    problems = (
        counts["failed"]
        + counts["blocked"]
        + counts["deferred"]
        + counts["skipped_by_policy"]
        + counts["no_result"]
        + counts["pending"]
        + int(decisions.get(DECISION_FAILED, 0))
        + int(decisions.get(DECISION_BLOCKED, 0))
        + int(decisions.get(DECISION_DEFERRED, 0))
        + int(decisions.get(DECISION_SKIPPED, 0))
        + int(counts.get("expansion_failures", 0))
    )
    return EXIT_PARTIAL if problems else EXIT_OK


# ---------------------------------------------------------------------------
# 展示
# ---------------------------------------------------------------------------


def _sink() -> Console:
    return Console(file=io.StringIO(), width=120, force_terminal=False)


def _print_header(console: Console, setup: Setup, *, command: str) -> None:
    workflow = setup.document
    stages = " → ".join(
        f"{stage.id}（{_input_label(stage.input)}：{'+'.join(stage.calculation_types)}）"
        for stage in workflow.stages
    )
    console.print(
        Panel(
            f"[bold]{command}[/bold]　工作流 [cyan]{workflow.id}[/cyan] v{workflow.version}"
            f"（{setup.workflow.layer}：{setup.workflow.path.name}）\n"
            f"批次 [cyan]{setup.expansion.batch_id}[/cyan]　"
            f"批量文件 {setup.expansion.batch_file}　材料 {len(setup.expansion.entries)} 条\n"
            f"平台 [cyan]{setup.platform}[/cyan]　配额 [bold]{setup.budget.max_jobs}[/bold] 个作业"
            f"并行（来源 {setup.budget.source}）　on_error={setup.on_error}\n"
            f"阶段 {stages}",
            title="assayer workflow",
            border_style="cyan",
        )
    )
    for warning in setup.expansion.warnings:
        console.print(f"[yellow]提示[/yellow]：{warning}")


def _print_expansion_problems(console: Console, expansion: BatchExpansion) -> None:
    for skip in expansion.skipped:
        console.print(f"[dim]跳过[/dim] {skip.source}：{skip.detail}")
    for failure in expansion.failures:
        console.print(
            f"[yellow]展开失败[/yellow] {failure.source}（{failure.reason}）：{failure.detail}"
        )


_STAGE_STATUS_STYLE = {
    "submitted": "green",
    "resumed": "cyan",
    "completed": "green",
    "cached": "green",
    "rendered": "cyan",
    "planned": "cyan",
    "failed": "red",
    "blocked": "red",
    "deferred": "yellow",
    "skipped": "yellow",
}

_DECISION_STYLE = {
    "passed": "green",
    "rejected": "yellow",
    "no_result": "red",
    "pending": "cyan",
    # C-1：没提交/失败的判定单独配色，别和 no_result（"算完了没结果"）混成一色
    "blocked": "red",
    "deferred": "yellow",
    "skipped": "yellow",
    "failed": "red",
    # M1：从 CAS 回放（没提交作业、结果来自缓存）用青色，和"真算通过"的绿区分开
    "cached": "cyan",
}


def _print_stages(console: Console, stages: list[dict[str, Any]]) -> None:
    for index, stage in enumerate(stages, start=1):
        if stage.get("preview"):
            _print_preview(console, stage)
            continue
        console.print(
            f"\n[bold]阶段 {index}/{len(stages)}：{stage['id']}[/bold]"
            f"（{_input_label(str(stage['input']))}）"
            + ("　[dim]最终阶段[/dim]" if stage.get("final") else "")
        )
        _print_stage_entries(console, stage)


def _print_stage_entries(console: Console, stage: dict[str, Any]) -> None:
    entries = stage.get("entries") or []
    if entries:
        table = Table(title=f"{stage['id']}：逐条结果", show_lines=False)
        for column in ("材料", "状态", "作业", "core·h", "配方", "参数", "run_id"):
            table.add_column(column, overflow="fold")
        for record in entries:
            status = str(record.get("status", "-"))
            style = _STAGE_STATUS_STYLE.get(status, "white")
            recipe = record.get("recipe") or {}
            table.add_row(
                str(record.get("entry_id")),
                f"[{style}]{status}[/{style}]",
                str(record.get("num_steps", "-")),
                f"{float(record.get('total_core_hours', 0.0)):.1f}"
                if record.get("num_steps")
                else "-",
                str(recipe.get("id", "-")),
                parameters_text(record.get("parameters") or {}),
                str(record.get("run_id", "-")),
            )
        console.print(table)
    for skip in stage.get("skipped") or []:
        console.print(f"[dim]未进入本阶段[/dim] {skip['entry_id']}：{skip['detail']}")
    for record in entries:
        for diagnostic in record.get("blocking_diagnostics") or []:
            console.print(
                f"  [red]{diagnostic['code']}[/red] {record['entry_id']}：{diagnostic['message']}"
            )


def _print_preview(console: Console, stage: dict[str, Any]) -> None:
    console.print(
        f"\n[bold]阶段预览：{stage['id']}[/bold]（{_input_label(str(stage['input']))}）"
        "　[dim]参数可审，未规划运行目录[/dim]"
    )
    if "error" in stage:
        console.print(f"[red]预览失败[/red]：{stage['error']}")
        return
    recipe = stage.get("recipe") or {}
    console.print(
        f"  配方 {recipe.get('id', '-')} v{recipe.get('version', '-')}　"
        f"最终作业 {stage.get('final_step', '-')}　"
        f"预估 {float(stage.get('estimated_core_hours', 0.0)):.1f} core·h"
    )
    console.print(f"  参数 {parameters_text(stage.get('parameters') or {})}")
    console.print(f"  [dim]{stage.get('note', '')}[/dim]")


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _print_stage_results(console: Console, stage: dict[str, Any], *, items: int) -> None:
    decisions = stage.get("decisions") or []
    if not decisions:
        if items:
            console.print(
                f"[dim]本阶段 {items} 条：--dry-run 只渲染，不做筛选判定[/dim]"
                if stage.get("final") is False
                else f"[dim]本阶段 {items} 条[/dim]"
            )
        return
    table = Table(title=f"{stage['id']}：筛选判定（通过才进入下一阶段）", show_lines=False)
    for column in ("材料", "判定", "理由", "结果摘要"):
        table.add_column(column, overflow="fold")
    for decision in decisions:
        style = _DECISION_STYLE.get(str(decision.get("decision")), "white")
        table.add_row(
            str(decision.get("entry_id")),
            f"[{style}]{decision.get('decision')}[/{style}]",
            str(decision.get("reason", ""))[:120],
            _decision_result_text(decision),
        )
    console.print(table)
    counts = (stage.get("counts") or {}).get("decisions") or {}
    summary = (
        f"  合计 通过 {counts.get('passed', 0)}、筛掉 {counts.get('rejected', 0)}、"
        f"没结果 {counts.get('no_result', 0)}、未就绪 {counts.get('pending', 0)}"
    )
    # 只在真的出现时补"没提交/失败"的四类（C-1）：正常跑完的批次不增加噪声
    extra = [
        (key, label)
        for key, label in (
            ("blocked", "阻断"),
            ("deferred", "延迟"),
            ("skipped", "跳过"),
            ("failed", "失败"),
        )
        if counts.get(key)
    ]
    if extra:
        summary += "；未提交/失败：" + "、".join(
            f"{label} {counts.get(key, 0)}" for key, label in extra
        )
    if counts.get(DECISION_CACHED):
        summary += f"；缓存回放 {counts.get(DECISION_CACHED)}"
    console.print(summary)


def _decision_result_text(decision: dict[str, Any]) -> str:
    result = decision.get("result") or {}
    bits: list[str] = []
    if result.get("energy_ev") is not None:
        bits.append(f"E={float(result['energy_ev']):.4f} eV")
    if result.get("max_force_ev_per_ang") is not None:
        bits.append(f"Fmax={float(result['max_force_ev_per_ang']):.4f} eV/Å")
    if result.get("band_gap_ev") is not None:
        bits.append(f"Eg={float(result['band_gap_ev']):.3f} eV")
    structure = decision.get("structure") or {}
    if structure.get("path"):
        # C-2：结构产物名由引擎契约给（VASP 的 CONTCAR、QE 的 pw.out）
        name = str(structure.get("file") or Path(str(structure["path"])).name)
        bits.append(f"{name}✓")
    return "　".join(bits) or "-"


def _print_totals(
    console: Console, setup: Setup, counts: dict[str, Any], *, dry_run: bool, wait: bool
) -> None:
    if dry_run:
        console.print(
            f"\n合计 {counts['stages']} 个阶段、{counts['entries']} 条材料："
            f"已渲染 {counts['rendered']}、失败 {counts['failed']}、阻断 {counts['blocked']}"
            "（--dry-run：没有连接远端）"
        )
        return
    console.print(
        f"\n合计 {counts['stages']} 个阶段、{counts['entries']} 条材料："
        f"提交 {counts['submitted']}、已终态 {counts['completed']}、"
        f"缓存命中 {counts['cached']}、延迟 {counts['deferred']}、"
        f"失败 {counts['failed']}、阻断 {counts['blocked']}"
    )
    console.print(
        f"筛选：通过 {counts['passed']}、筛掉 {counts['rejected']}、"
        f"没结果 {counts['no_result']}、未就绪 {counts['pending']}；"
        f"升级 {counts['upgraded']} 条"
    )
    decisions = counts.get("decisions") or {}
    extra = [
        (key, label)
        for key, label in (
            ("blocked", "阻断"),
            ("deferred", "延迟"),
            ("skipped", "跳过"),
            ("failed", "失败"),
        )
        if decisions.get(key)
    ]
    if extra:
        console.print(
            "未提交/失败（不参与分级）："
            + "、".join(f"{label} {decisions.get(key, 0)}" for key, label in extra)
        )
    if decisions.get(DECISION_CACHED):
        console.print(f"缓存回放 {decisions.get(DECISION_CACHED)} 条（未提交作业，判定来自 CAS）")
    console.print(
        f"作业 {counts['steps']} 个、{counts['total_core_hours']:.1f} core·h"
        f"（配额 {setup.budget.max_jobs}/{setup.budget.source}）"
    )
    if counts["pending"] and wait:
        console.print(
            "[yellow]有阶段没等到终态[/yellow]：重跑同一条命令会从断点继续（已提交的作业不会重提）"
        )
    elif counts["no_result"]:
        console.print(
            "[yellow]有材料没有收敛结果[/yellow]：它们不会升级，原因见各阶段判定表"
            "（`--json` 或报告文件里有逐条 checks）"
        )


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%dT%H%M%S")
