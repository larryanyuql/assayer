"""``assayer reconcile`` —— 处理"提交过但说不清"的作业（P2-07 恢复闭环）。

不是一个会自动跑的东西：**它只做操作者明确要它做的事**。默认（不带参数）列出所有
待对账作业及其同目录的提交标记，让人看见"这些作业卡在哪、为什么"；真正的动作是
两个显式开关：

* ``--adopt STEP=JOBID``：远端已有作业号（``squeue``/``sacct`` 里查得到），认领它，
  不重新提交；
* ``--resubmit STEP``：确认远端**没有**这个作业，允许重新提交一次（会先写新的提交
  标记，再 sbatch）。

为什么必须人工裁决：``sbatch`` 的响应丢在返回路上时，远端可能已经受理——自动重提
就是重复计算，自动放弃就是永久卡死（设计文档 §6「崩溃恢复」：重复提交比漏提交更贵）。
"""

from __future__ import annotations

from rich.console import Console
from rich.table import Table

from assayer.cli.commands.resume import (
    RESUMABLE_STATES,
    UNSUBMITTED_STATES,
    _inherited_trigger,
    _plan_of,
    _restart_fresh,
    adopt_remote_job,
)
from assayer.cli.commands.submit import submit_one_step
from assayer.cli.context import AppContext
from assayer.models.records import JobRecord
from assayer.models.state import TERMINAL_STATES
from assayer.state.machine import JobStateMachine, resume_from_store


def run_reconcile(
    context: AppContext,
    *,
    console: Console,
    run_id: str | None = None,
    adopt: list[str] | None = None,
    resubmit: list[str] | None = None,
) -> int:
    adopt = list(adopt or [])
    resubmit = list(resubmit or [])
    if adopt or resubmit:
        return _apply(context, console, run_id=run_id, adopt=adopt, resubmit=resubmit)

    pending = _pending(context, run_id)
    if not pending:
        console.print("[green]没有待对账作业[/green]（提交标记都能对上本地记录）")
        return 0
    _print_pending(console, pending)
    return 1 if any(kind == "uncertain" for kind, _job in pending) else 0


# ---------------------------------------------------------------------------
# 列出
# ---------------------------------------------------------------------------


def _pending(context: AppContext, run_id: str | None) -> list[tuple[str, JobRecord]]:
    """待对账 / 待补提交的作业（按运行、作业排序）。"""
    jobs = (
        context.store.load_jobs(run_id)
        if run_id
        else context.store.load_all_jobs(exclude_terminal=True)
    )
    pending: list[tuple[str, JobRecord]] = []
    for job in jobs:
        if job.state in TERMINAL_STATES:
            continue
        uncertain = (job.evidence or {}).get("submit_uncertain")
        if isinstance(uncertain, dict) and uncertain.get("token"):
            pending.append(("uncertain", job))
        elif job.state in UNSUBMITTED_STATES and not job.remote_job_id:
            pending.append(("unsubmitted", job))
    return pending


def _print_pending(console: Console, pending: list[tuple[str, JobRecord]]) -> None:
    table = Table(title="待对账作业（取消提交状态不明的作业请先人工确认远端）")
    for column in ("运行", "作业", "状态", "类型", "标记", "远端目录"):
        table.add_column(column, overflow="fold")
    for kind, job in pending:
        uncertain = (job.evidence or {}).get("submit_uncertain") or {}
        marker = ""
        if isinstance(uncertain, dict) and uncertain.get("token"):
            marker = (
                f"{uncertain.get('action') or '?'} · "
                f"{str(uncertain.get('token'))[:8]}… · {uncertain.get('at') or '时间未知'}"
            )
        table.add_row(
            job.run_id,
            job.step_id,
            job.state.value,
            "提交状态不明（需裁决）" if kind == "uncertain" else "未提交（下轮自动补）",
            marker or "-",
            str(job.remote_dir or "-"),
        )
    console.print(table)
    console.print(
        "认领远端已有作业： [cyan]assayer reconcile --adopt <step_id>=<job_id>[/cyan]\n"
        "确认远端没有作业后重提： [cyan]assayer reconcile --resubmit <step_id>[/cyan]"
    )


# ---------------------------------------------------------------------------
# 动作
# ---------------------------------------------------------------------------


def _apply(
    context: AppContext,
    console: Console,
    *,
    run_id: str | None,
    adopt: list[str],
    resubmit: list[str],
) -> int:
    errors = 0
    machines: dict[str, JobStateMachine] = {}

    def machine_for(rid: str) -> JobStateMachine:
        if rid not in machines:
            machines[rid] = resume_from_store(context.store, rid)
        return machines[rid]

    for item in adopt:
        step, _, job_id = item.partition("=")
        step, job_id = step.strip(), job_id.strip()
        if not step or not job_id:
            console.print(f"[red]--adopt 需要 <step_id>=<job_id>：{item}[/red]")
            errors += 1
            continue
        job = _find(context, run_id, step)
        if job is None:
            console.print(f"[red]找不到作业：{step}[/red]")
            errors += 1
            continue
        machine = machine_for(job.run_id)
        record = context.store.load_run(job.run_id)
        platform = (record.platform if record else None) or job.platform or "?"
        adopt_remote_job(
            context,
            machine,
            machine.record(job.step_id),
            job_id,
            console=console,
            platform=platform,
            source="reconcile --adopt",
        )

    for item in resubmit:
        job = _find(context, run_id, item.strip())
        if job is None:
            console.print(f"[red]找不到作业：{item}[/red]")
            errors += 1
            continue
        errors += _resubmit_one(context, console, machine_for(job.run_id), job)
    return errors


def _resubmit_one(
    context: AppContext, console: Console, machine: JobStateMachine, job: JobRecord
) -> int:
    run = context.store.load_run(job.run_id)
    plan = _plan_of(run)
    if plan is None:
        console.print(f"[red]{job.step_id}：运行记录里没有落盘计划，无法重提[/red]")
        return 1
    step = next((item for item in plan.steps if item.id == job.step_id), None)
    if step is None:
        console.print(f"[red]{job.step_id}：计划里没有这个作业，无法重提[/red]")
        return 1
    platform = (run.platform if run else None) or job.platform or context.default_platform_name()
    spec = context.platform(platform)
    adapter = context.platform_adapter(spec.name)
    engine = context.engine(spec.engine, platform=spec.name)
    live = machine.record(job.step_id)
    try:
        if live.state in UNSUBMITTED_STATES:
            job_id = submit_one_step(
                context,
                console,
                plan,
                step,
                spec=spec,
                adapter=adapter,
                engine=engine,
                machine=machine,
            )
        elif live.state in RESUMABLE_STATES:
            outcome = _restart_fresh(
                context,
                machine,
                live,
                step,
                trigger=_inherited_trigger(live),
                reason="reconcile --resubmit：操作者确认远端没有该作业",
                spec=spec,
                adapter=adapter,
                engine=engine,
                script_name=adapter.submit_script_name,
                console=console,
                confirm_no_remote_job=True,
            )
            if outcome.action not in ("restarted", "resumed"):
                return 1
            job_id = str(machine.record(job.step_id).remote_job_id or "")
        else:
            console.print(f"[red]{job.step_id}：状态 {live.state.value} 不支持重提[/red]")
            return 1
    except Exception as exc:
        console.print(f"[red]{job.step_id} 重提失败[/red]：{type(exc).__name__}: {exc}")
        return 1
    machine.merge_evidence(job.step_id, {"submit_uncertain": None})
    context.store.append_audit(
        "reconcile_resubmit",
        {
            "run_id": job.run_id,
            "step_id": job.step_id,
            "platform": spec.name,
            "detail": f"操作者确认远端没有该作业后重提，新作业 {job_id}",
            "remote_job_id": job_id,
        },
    )
    console.print(
        f"[green]{job.step_id}[/green]：已重提（作业号 {job_id}）；用 status --poll 继续跟踪"
    )
    return 0


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def _find(context: AppContext, run_id: str | None, step: str) -> JobRecord | None:
    jobs = context.store.load_jobs(run_id) if run_id else context.store.load_all_jobs()
    for job in jobs:
        if job.state in TERMINAL_STATES:
            continue
        if job.step_id == step or job.step_id.endswith(f":{step}"):
            return job
    return None
