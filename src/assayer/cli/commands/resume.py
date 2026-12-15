"""自动断点续算 + 抢占重排/重试配额（P2-02 / P2-03）。

设计文档 §6 的续算分支：

```text
被抢占/墙钟耗尽/节点故障 → SUSPENDED
                              │ 有 WAVECAR/CHGCAR/CONTCAR 且兼容
                              ▼
                          RESUMING ──▶ RUNNING
                              │
                     断点不兼容 / 没有断点 → TO_RETRY → RETRY ──▶ QUEUED（全新计算）
```

三条纪律：

1. **不兼容就重算，不赌**：``NBANDS``/``KPOINTS``/``ENCUT`` 任一无法核对或与
   本次计划不同，一律走 ``TO_RETRY → RETRY → QUEUED``（全新计算），并把结论写进
   作业证据与审计（判据来自 :mod:`assayer.engines.vasp.restart`）；
2. **续算有上限**：连续就地续算超过 ``max_resume_attempts`` 次，说明断点一直救不
   回来（或平台环境有问题），强制降级为全新计算——否则会无限循环烧机时；
3. **抢占与失败分开记账（P2-03）**：设计文档 §6 要求「抢占重排不占用重试配额」。
   被 ``PREEMPTED`` 打断的重新提交只消耗 ``max_preemption_resumes``（安全阀），
   不消耗 ``max_retries``；非抢占原因（墙钟、节点故障、续算被拒……）每次重新提交
   （续算与降级重算都算）消耗一次 ``max_retries``，用尽后落 ``FAILED`` 等人工介入
   （任务清单 P2-03「重试上限生效」）。

调用点：``status --poll`` 在完成本轮三源判定之后调用
:func:`resume_suspended_jobs`。本模块**不做轮询、不做收敛判定**，只处理"已经处于
``SUSPENDED``/``RESUMING``（或上次降级停在 ``TO_RETRY``/``RETRY``）的作业"。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from rich.console import Console

from assayer.cli.commands.submit import remote_dir_for, submit_one_step
from assayer.cli.common import files_from_render_output, render_step
from assayer.cli.context import AppContext
from assayer.cli.recovery import (
    confirmed,
    marker_conflict,
    new_marker,
    read_marker,
    write_marker,
)
from assayer.engines.vasp.restart import (  # noqa: F401  (兼容 re-export)
    RESTART_FILES,
    ResumeAssessment,
)
from assayer.models.plan import ExecutionPlan, PlanStep
from assayer.models.platform import RetryPolicy
from assayer.models.records import JobRecord, utc_now
from assayer.models.state import JobState
from assayer.state.machine import JobStateMachine

#: 触发一次"重新提交"的原因。抢占与失败走同一条续算路径，但**预算不同**：
#: 抢占重排不占用重试配额（设计文档 §6「抢占处理」）。
ResumeTrigger = Literal["preempted", "other"]

#: 同一作业连续就地续算的默认上限（真正生效的值来自 ``PlatformSpec.retry``）。
MAX_RESUME_ATTEMPTS = RetryPolicy().max_resume_attempts

#: 触发"续算决策"的作业状态。``TO_RETRY``/``RETRY`` 也在内：控制器可能在
#: 降级途中重启，下一轮 ``status --poll`` 要能把它继续推到 ``QUEUED``。
RESUMABLE_STATES: frozenset[JobState] = frozenset(
    {JobState.SUSPENDED, JobState.RESUMING, JobState.TO_RETRY, JobState.RETRY}
)

#: 还没有远端作业号的"提交链"状态。P2-07 的自动补提交只处理这三种——
#: 它们一定停在上传阶段（``sbatch`` 之前），重提是安全的。
UNSUBMITTED_STATES: frozenset[JobState] = frozenset(
    {JobState.PLANNED, JobState.RENDERED, JobState.UPLOADED}
)

#: 预算名 → ``RetryPolicy`` 里的字段名（审计与报错共用）。
_BUDGET_FIELDS: dict[str, str] = {
    "retry": "max_retries",
    "preemption": "max_preemption_resumes",
}


@dataclass
class ResumeOutcome:
    """一个作业的处理结果（供测试与终端汇总）。"""

    step_id: str
    action: Literal[
        "resumed", "restarted", "failed", "skipped", "adopted", "recovered", "reconcile"
    ]
    detail: str
    trigger: ResumeTrigger | None = None


def resume_suspended_jobs(
    context: AppContext,
    machine: JobStateMachine,
    *,
    console: Console,
    adapter: Any | None = None,
    engine: Any | None = None,
    spec: Any | None = None,
    policy: RetryPolicy | None = None,
) -> list[ResumeOutcome]:
    """对本次运行里所有"可续算状态"的作业执行一次续算/重试决策。

    ``adapter``/``engine``/``spec`` 由调用方（``status --poll``）传入可复用——
    轮询刚刚为同一平台造过适配器，没必要再连一次；不传则按作业记录的平台现造。
    ``policy`` 覆盖平台配置里的 :class:`RetryPolicy`（测试与临时调参用）。
    """
    jobs = [job for job in machine.jobs() if job.state in RESUMABLE_STATES]
    if not jobs:
        return []

    run = context.store.load_run(machine.run_id)
    plan = _plan_of(run)
    if plan is None:
        console.print(f"[yellow]{machine.run_id}：运行记录里没有落盘计划，无法自动续算[/yellow]")
        return []

    platform_name = _platform_of(jobs) or machine.platform
    if spec is None:
        spec = context.platform(platform_name)
    if adapter is None:
        adapter = context.platform_adapter(spec.name)
    if engine is None:
        engine = context.engine(spec.engine, platform=spec.name)
    resolved_policy = policy or _policy_of(spec)
    script_name = adapter.submit_script_name

    outcomes: list[ResumeOutcome] = []
    for job in jobs:
        step = _step_of(plan, job.step_id)
        if step is None:
            console.print(f"[yellow]{job.step_id}：计划里找不到该作业，跳过自动续算[/yellow]")
            outcomes.append(ResumeOutcome(job.step_id, "skipped", "计划里没有该作业"))
            continue
        try:
            outcomes.append(
                _resume_one(
                    context,
                    machine,
                    job,
                    step,
                    spec=spec,
                    adapter=adapter,
                    engine=engine,
                    script_name=script_name,
                    console=console,
                    policy=resolved_policy,
                )
            )
        except Exception as exc:
            # P2-06：断点探测/取回上次输入时断网，不能让整个轮询崩掉；状态不动，
            # 下一轮 `status --poll` 再试（这是"断网后自动恢复"的关键一层）。
            detail = f"续算决策失败：{type(exc).__name__}: {exc}"
            context.store.append_audit(
                "resume_error",
                {
                    "run_id": machine.run_id,
                    "step_id": job.step_id,
                    "platform": spec.name,
                    "detail": detail,
                },
            )
            console.print(f"[yellow]{job.step_id}：{detail}[/yellow]（下一轮轮询重试）")
            outcomes.append(ResumeOutcome(job.step_id, "skipped", detail))
    return outcomes


# ---------------------------------------------------------------------------
# 单个作业
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ResumeCall:
    """一次续算决策里固定不变的参数（作业 + 步骤 + 调用方装配好的平台对象）。

    ``_resume_one`` 的 10 个参数分两段生命周期：``context``/``machine``/``job``/
    ``step``/``console``/``policy`` 是"处理这个作业"的固定背景，``spec``/``adapter``/
    ``engine``/``script_name`` 是 ``status --poll`` 这一轮复用、不必重连的平台装配。
    五个"降级为全新计算"的分支原本各自把其中 8 个参数逐字重复一遍，收进这里之后
    每个分支只剩一行 ``call.restart(trigger, reason)``。
    """

    context: AppContext
    machine: JobStateMachine
    job: JobRecord
    step: PlanStep
    spec: Any
    adapter: Any
    engine: Any
    script_name: str
    console: Console
    policy: RetryPolicy

    def restart(
        self,
        trigger: ResumeTrigger,
        reason: str,
        *,
        files: dict[str, str | bytes] | None = None,
        assessment: ResumeAssessment | None = None,
    ) -> ResumeOutcome:
        """降级为全新计算：固定参数在这里补齐，语义与逐个分支展开时逐字一致。"""
        return _restart_fresh(
            self.context,
            self.machine,
            self.job,
            self.step,
            trigger=trigger,
            reason=reason,
            spec=self.spec,
            adapter=self.adapter,
            engine=self.engine,
            script_name=self.script_name,
            console=self.console,
            files=files,
            assessment=assessment,
        )


@dataclass(frozen=True)
class _ResumeProbe:
    """断点探测结果：兼容性判定 + 本次计划的输入 + 远端上次的文件（续算渲染要用）。"""

    assessment: ResumeAssessment
    files: dict[str, str | bytes]
    previous: dict[str, str]


def _resume_one(
    context: AppContext,
    machine: JobStateMachine,
    job: JobRecord,
    step: PlanStep,
    *,
    spec: Any,
    adapter: Any,
    engine: Any,
    script_name: str,
    console: Console,
    policy: RetryPolicy,
) -> ResumeOutcome:
    """对一个作业做一次续算决策：能续就重新提交，不能续就降级为全新计算。"""
    call = _ResumeCall(
        context=context,
        machine=machine,
        job=job,
        step=step,
        spec=spec,
        adapter=adapter,
        engine=engine,
        script_name=script_name,
        console=console,
        policy=policy,
    )
    # P2-07：先问远端标记——上一次尝试有没有走到 sbatch，只有它知道。
    # 有标记、没作业号 → 无法证明远端没有作业，停手等 reconcile（不盲重提）；
    # 有标记、作业号与本地不同 → 远端作业已存在，认领而不是再提交一次。
    gate = _marker_gate(context, machine, job, console=console, adapter=adapter, spec=spec)
    if gate is not None:
        return gate
    if job.state in (JobState.TO_RETRY, JobState.RETRY):
        # 已经在"降级为全新计算"的轨道上（上次续算被拒/失败/控制器重启停在半路）：
        # 决策已经做过，把它推完（TO_RETRY→RETRY→QUEUED），不要反复重判——
        # 重判可能把它推回 RESUMING，也会重复扣预算。预算按当时的触发原因记。
        return call.restart(_inherited_trigger(job), "继承上次的降级决定（TO_RETRY/RETRY）")

    trigger = _trigger_of(job)
    if job.state is not JobState.RESUMING:
        # RESUMING 是"已经决定并正在重新提交"的中间态（控制器可能在途中重启）：
        # 这一笔预算在成功提交时才记账，所以这里不再用配额挡它，先把在途动作做完。
        exhausted = _budget_exhausted(job, trigger, policy)
        if exhausted is not None:
            return _fail_exhausted(
                context,
                machine,
                job,
                trigger=trigger,
                spec=spec,
                budget=exhausted,
                policy=policy,
                console=console,
            )

    attempts = _attempts(job)
    remote_dir = job.remote_dir
    if not remote_dir:
        return call.restart(trigger, "作业没有远端目录记录，无法取断点")

    # 连续就地续算的上限：**只统计非抢占的续算**（抢占有自己的安全阀）。
    if trigger == "other":
        resume_used = len(_triggered_attempts(job, "other"))
        if resume_used >= policy.max_resume_attempts:
            return call.restart(
                trigger, f"续算次数已达上限（{resume_used}/{policy.max_resume_attempts}）"
            )

    # P5-01：断点续算是**引擎能力**，不是所有引擎都有。恢复前先问两件事：
    # ① 引擎声明了哪些断点产物（``restart_assets()``）；② 它有没有实现续算判定
    # （``check_resume``/``render_resume``）。缺任一项就**降级为全新计算**——
    # 拿一份读不懂的断点去续算比多算一遍危险得多。
    if not _supports_resume(engine):
        return call.restart(
            trigger, f"引擎 {getattr(engine, 'name', '?')} 不提供断点续算，降级为全新计算"
        )

    probe = _probe_restart_assets(call, str(remote_dir))
    if not probe.assessment.resumable:
        return call.restart(
            trigger,
            "断点不兼容：" + "；".join(probe.assessment.reasons),
            files=probe.files,
            assessment=probe.assessment,
        )
    return _submit_resume(call, trigger=trigger, probe=probe, attempts=attempts)


def _probe_restart_assets(call: _ResumeCall, remote_dir: str) -> _ResumeProbe:
    """重新渲染本次计划的输入，并让它与远端上次那份断点产物做兼容性判定（P5-01）。"""
    fresh_files = files_from_render_output(render_step(call.engine, call.step), call.step)
    sizes = call.adapter.stat_remote_files(remote_dir, list(call.engine.restart_assets()))
    previous = call.adapter.fetch_text_files(remote_dir, ["INCAR", "KPOINTS", "CONTCAR"])
    assessment = call.engine.check_resume(
        call.step,
        previous_incar=str(previous.get("INCAR") or ""),
        previous_kpoints=str(previous.get("KPOINTS") or ""),
        current_kpoints=str(fresh_files.get("KPOINTS") or ""),
        artifacts=sizes,
    )
    return _ResumeProbe(assessment=assessment, files=fresh_files, previous=previous)


def _submit_resume(
    call: _ResumeCall,
    *,
    trigger: ResumeTrigger,
    probe: _ResumeProbe,
    attempts: list[dict[str, Any]],
) -> ResumeOutcome:
    """把"可续算"变成一次真正的重新提交，并记账（提交失败降级回 ``TO_RETRY``）。

    异常边界与原实现一致：只有"渲染续算输入 → 上传 → 提交"在 ``try`` 内，失败落
    ``TO_RETRY``、记 ``resume_failed`` 审计并返回 ``skipped``；成功才转 ``RUNNING``
    并记预算。
    """
    job = call.job
    machine = call.machine
    console = call.console
    assessment = probe.assessment
    console.print(f"[green]{job.step_id}[/green]：可续算（{assessment.summary}）→ 重新提交")
    if job.state is JobState.RESUMING:
        # 控制器重启后停在 RESUMING：不再补一条同状态事件，直接重新提交（RESUMING→RUNNING）
        machine.merge_evidence(job.step_id, {"resume_retry": {"at": utc_now()}})
    else:
        machine.transition(
            job.step_id,
            JobState.RESUMING,
            reason=f"断点续算：{assessment.summary}",
            attempt=job.attempt + 1,
            evidence={
                "resume": assessment.model_dump(mode="json"),
                "resume_attempt": len(attempts) + 1,
                "trigger": trigger,
            },
        )
    flags = assessment.checks
    try:
        output = call.engine.render_resume(
            call.step,
            has_wavecar=bool(flags.get("has_wavecar")),
            has_chgcar=bool(flags.get("has_chgcar")),
            contcar_text=str(probe.previous.get("CONTCAR") or "") or None,
        )
        resume_files = files_from_render_output(output, call.step)
        job_id = _upload_and_submit(
            spec=call.spec,
            adapter=call.adapter,
            step=call.step,
            remote_dir=str(job.remote_dir),
            files=resume_files,
            script_name=call.script_name,
            request_extra={
                "resumed": True,
                "resume_mode": assessment.mode,
                "resume_trigger": trigger,
                "resume_evidence": assessment.model_dump(mode="json"),
            },
            console=console,
            run_id=machine.run_id,
            action="resume",
            attempt=job.attempt + 1,
        )
    except Exception as exc:  # 续算提交失败不能把 status 轮询带崩
        machine.transition(
            job.step_id,
            JobState.TO_RETRY,
            reason=f"续算提交失败：{type(exc).__name__}: {exc}",
        )
        call.context.store.append_audit(
            "resume_failed",
            {
                "run_id": machine.run_id,
                "step_id": job.step_id,
                "platform": call.spec.name,
                "trigger": trigger,
                "detail": f"{type(exc).__name__}: {exc}",
            },
        )
        console.print(
            f"[red]{job.step_id} 续算提交失败[/red]：{type(exc).__name__}: {exc}"
            "（下一轮轮询会降级为全新计算）"
        )
        return ResumeOutcome(job.step_id, "skipped", f"续算提交失败：{exc}", trigger)

    machine.transition(
        job.step_id,
        JobState.RUNNING,
        reason="续算已重新提交（设计文档 §6：RESUMING → RUNNING）",
        remote_job_id=job_id,
        evidence={"resubmitted": True, "resubmitted_at": utc_now(), "remote_job_id": job_id},
    )
    attempt_entry = {
        "at": utc_now(),
        "mode": assessment.mode,
        "remote_job_id": job_id,
        "trigger": trigger,
    }
    machine.merge_evidence(
        job.step_id,
        {
            "resume_attempts": [*attempts, attempt_entry],
            **_budget_entry(job, trigger, action="resume", mode=assessment.mode, job_id=job_id),
        },
    )
    call.context.store.append_audit(
        "resume_submitted",
        {
            "run_id": machine.run_id,
            "step_id": job.step_id,
            "platform": call.spec.name,
            "trigger": trigger,
            "detail": f"{assessment.summary}；新作业号 {job_id}",
            "cache_key": job.cache_key,
        },
    )
    return ResumeOutcome(job.step_id, "resumed", assessment.summary, trigger)


def _restart_fresh(
    context: AppContext,
    machine: JobStateMachine,
    job: JobRecord,
    step: PlanStep,
    *,
    trigger: ResumeTrigger,
    reason: str,
    spec: Any,
    adapter: Any,
    engine: Any,
    script_name: str,
    console: Console,
    files: dict[str, str | bytes] | None = None,
    assessment: ResumeAssessment | None = None,
    confirm_no_remote_job: bool = False,
) -> ResumeOutcome:
    """降级为全新计算：``TO_RETRY → RETRY → QUEUED``（不读任何断点）。

    成功提交后才记预算（``retry_events`` / ``preemption_resumes``）：预算记的是
    "真正发生的一次重新提交"，上传失败这种传输层问题不算一次科学重试（否则一次
    网络抖动就会吃掉一个配额）。

    ``confirm_no_remote_job``：由 ``assayer reconcile --resubmit`` 传入——操作者
    已经确认远端没有这个作业（否则标记闸门会拦住自动重提）。
    """
    if not job.remote_dir:
        reason = f"{reason}；且作业没有远端目录记录，无法重新提交"
        console.print(f"[red]{job.step_id}：{reason}（需要人工介入）[/red]")
        context.store.record_failure(machine.run_id, job.step_id, reason)
        return ResumeOutcome(job.step_id, "skipped", reason, trigger)
    if not confirm_no_remote_job:
        gate = _marker_gate(context, machine, job, console=console, adapter=adapter, spec=spec)
        if gate is not None:
            return gate
    console.print(f"[yellow]{job.step_id}：续算降级为全新计算[/yellow] —— {reason}")
    # 先把"这次重算算哪个预算、为什么"落证据：控制器若在提交途中重启，
    # 下一轮仍能按同一个触发原因记账，不至于把抢占记成失败重试。
    machine.merge_evidence(
        job.step_id,
        {"retry_trigger": trigger, "retry_reason": reason},
    )
    record = machine.record(job.step_id)
    if record.state in (JobState.SUSPENDED, JobState.RESUMING):
        machine.transition(job.step_id, JobState.TO_RETRY, reason=reason)
    record = machine.record(job.step_id)
    if record.state is JobState.TO_RETRY:
        machine.transition(
            job.step_id,
            JobState.RETRY,
            reason="降级为全新计算（不读断点）",
            attempt=job.attempt + 1,
        )
    if files is None:
        files = files_from_render_output(render_step(engine, step), step)

    try:
        job_id = _upload_and_submit(
            spec=spec,
            adapter=adapter,
            step=step,
            remote_dir=str(job.remote_dir),
            files=files,
            script_name=script_name,
            request_extra={
                "resumed": False,
                "restart_reason": reason,
                "restart_trigger": trigger,
                **(
                    {"resume_evidence": assessment.model_dump(mode="json")}
                    if assessment is not None
                    else {}
                ),
            },
            console=console,
            run_id=machine.run_id,
            action="restart",
            attempt=job.attempt + 1,
        )
    except Exception as exc:  # 提交失败不能把 status 轮询带崩；留在 RETRY，下一轮再试
        context.store.append_audit(
            "restart_failed",
            {
                "run_id": machine.run_id,
                "step_id": job.step_id,
                "platform": spec.name,
                "trigger": trigger,
                "detail": f"{type(exc).__name__}: {exc}",
            },
        )
        console.print(
            f"[red]{job.step_id} 全新计算提交失败[/red]：{type(exc).__name__}: {exc}"
            "（下一轮轮询会重试提交）"
        )
        return ResumeOutcome(job.step_id, "skipped", f"全新计算提交失败：{exc}", trigger)

    machine.transition(
        job.step_id,
        JobState.QUEUED,
        reason="全新计算已重新提交（不读断点）",
        remote_job_id=job_id,
        evidence={
            "restart": {
                "reason": reason,
                "trigger": trigger,
                "resubmitted_at": utc_now(),
                "remote_job_id": job_id,
            },
            **({"resume_rejection": assessment.model_dump(mode="json")} if assessment else {}),
        },
    )
    machine.merge_evidence(
        job.step_id,
        _budget_entry(
            job,
            trigger,
            action="restart",
            mode=(assessment.mode if assessment is not None else "none"),
            job_id=job_id,
        ),
    )
    context.store.append_audit(
        "resume_rejected",
        {
            "run_id": machine.run_id,
            "step_id": job.step_id,
            "platform": spec.name,
            "trigger": trigger,
            "detail": f"降级为全新计算：{reason}；新作业号 {job_id}",
            "cache_key": job.cache_key,
        },
    )
    return ResumeOutcome(job.step_id, "restarted", reason, trigger)


def _fail_exhausted(
    context: AppContext,
    machine: JobStateMachine,
    job: JobRecord,
    *,
    trigger: ResumeTrigger,
    spec: Any,
    budget: tuple[str, int],
    policy: RetryPolicy,
    console: Console,
) -> ResumeOutcome:
    """预算用尽：停止自动重新提交，落 ``FAILED`` 并等人工介入（P2-03）。"""
    kind, used = budget
    limit = int(getattr(policy, _BUDGET_FIELDS[kind]))
    if kind == "retry":
        reason = (
            f"重试配额已用尽（{used}/{limit}）：非抢占原因连续打断，停止自动重新提交，需要人工介入"
        )
        audit_action = "retry_exhausted"
    else:
        reason = (
            f"抢占重排次数已达安全阀（{used}/{limit}）：作业在该队列上无法存活，"
            "停止自动重排，需要人工介入"
        )
        audit_action = "preemption_cap"
    payload = {
        "kind": kind,
        "used": used,
        "limit": limit,
        "trigger": trigger,
        "policy": policy.model_dump(mode="json"),
    }
    machine.merge_evidence(job.step_id, {audit_action: payload})
    record = machine.record(job.step_id)
    if record.state in (JobState.SUSPENDED, JobState.RESUMING):
        machine.transition(job.step_id, JobState.TO_RETRY, reason=reason)
    if machine.record(job.step_id).state is JobState.TO_RETRY:
        machine.transition(
            job.step_id, JobState.FAILED, reason=reason, evidence={audit_action: payload}
        )
    context.store.record_failure(
        machine.run_id, job.step_id, reason, evidence={audit_action: payload}
    )
    context.store.append_audit(
        audit_action,
        {
            "run_id": machine.run_id,
            "step_id": job.step_id,
            "platform": spec.name,
            "trigger": trigger,
            "detail": reason,
            "cache_key": job.cache_key,
        },
    )
    console.print(f"[red]{job.step_id}：{reason}[/red]")
    return ResumeOutcome(job.step_id, "failed", reason, trigger)


# ---------------------------------------------------------------------------
# 预算与触发原因
# ---------------------------------------------------------------------------


def _policy_of(spec: Any) -> RetryPolicy:
    policy = getattr(spec, "retry", None)
    return policy if isinstance(policy, RetryPolicy) else RetryPolicy()


def _trigger_of(job: JobRecord) -> ResumeTrigger:
    """这次打断是立刻就要重排的**抢占**吗（决定走哪个预算）。

    证据优先级：本轮调度器状态 > ``scontrol show job`` 的细节 > 历史 ``preempted``
    记录。都查不到就按"其他失败"计——那会消耗重试配额（保守：宁可早点停下来问人，
    也不要把一个反复超时的作业当成被抢占而无限重排）。
    """
    evidence = job.evidence or {}
    scheduler_state = str(evidence.get("scheduler_state") or "").upper()
    if scheduler_state == "PREEMPTED":
        return "preempted"
    scontrol = evidence.get("scontrol")
    if isinstance(scontrol, dict) and scontrol.get("preempted") is True:
        state = str(scontrol.get("state") or "").upper()
        if state in {"PREEMPTED", "SUSPENDED", "", "UNKNOWN"}:
            return "preempted"
    preempted = evidence.get("preempted")
    if isinstance(preempted, dict) and (
        str(preempted.get("scheduler_state") or "").upper() == "PREEMPTED"
    ):
        return "preempted"
    return "other"


def _inherited_trigger(job: JobRecord) -> ResumeTrigger:
    """继承的降级决定当初是按哪个预算记的（``retry_trigger`` 证据）。"""
    stored = str((job.evidence or {}).get("retry_trigger") or "other")
    return "preempted" if stored == "preempted" else "other"


def _budget_exhausted(
    job: JobRecord, trigger: ResumeTrigger, policy: RetryPolicy
) -> tuple[str, int] | None:
    """返回超预算的 ``(预算名, 已用次数)``；还有余量则返回 ``None``。"""
    if trigger == "preempted":
        used = len(_entries(job, "preemption_resumes"))
        if used >= policy.max_preemption_resumes:
            return ("preemption", used)
        return None
    used = len(_entries(job, "retry_events"))
    if used >= policy.max_retries:
        return ("retry", used)
    return None


def _budget_entry(
    job: JobRecord,
    trigger: ResumeTrigger,
    *,
    action: str,
    mode: str,
    job_id: str,
) -> dict[str, list[dict[str, Any]]]:
    """一次**成功的**重新提交该记到哪个预算里。"""
    key = "preemption_resumes" if trigger == "preempted" else "retry_events"
    return {
        key: [
            *_entries(job, key),
            {
                "at": utc_now(),
                "action": action,
                "trigger": trigger,
                "mode": mode,
                "remote_job_id": job_id,
            },
        ]
    }


def _triggered_attempts(job: JobRecord, trigger: ResumeTrigger) -> list[dict[str, Any]]:
    """按触发原因筛 ``resume_attempts``（P2-02 的老记录没有 ``trigger``，按"其他"算）。"""
    return [item for item in _attempts(job) if str(item.get("trigger") or "other") == trigger]


# ---------------------------------------------------------------------------
# 提交
# ---------------------------------------------------------------------------


def _upload_and_submit(
    *,
    spec: Any,
    adapter: Any,
    step: PlanStep,
    remote_dir: str,
    files: dict[str, str | bytes],
    script_name: str,
    request_extra: dict[str, Any],
    console: Console,
    run_id: str,
    action: str = "resume",
    attempt: int = 1,
) -> str:
    """上传输入并提交到**原来的远端目录**（断点文件留在那里，不重传 GB 级 WAVECAR）。

    P2-07：``sbatch`` 之前写提交标记、拿到作业号后回填——并发/崩溃后靠它判断
    "远端到底有没有作业"，而不是猜。
    """
    payload = {
        "step_id": step.id,
        "recipe": f"{step.recipe_id}@{step.recipe_version}",
        "cache_key": step.cache_key,
        "plan_fingerprint": (step.extra or {}).get("plan_fingerprint", ""),
        **request_extra,
        "submitted_at": utc_now(),
    }
    upload = dict(files)
    upload[script_name] = adapter.render_submit_script(step, files=dict(files))
    upload[".assayer_request.json"] = json.dumps(payload, ensure_ascii=False, indent=2)
    report = adapter.upload_files(remote_dir, upload)
    if not report.verified:
        console.print(
            f"[yellow]{step.id}：上传完成但哈希校验未通过/未执行"
            f"（{'；'.join(report.diagnostics) or '远端缺少 sha256sum'}）[/yellow]"
        )
    marker = new_marker(
        run_id=run_id,
        step_id=step.id,
        action=action,
        attempt=attempt,
        plan_fingerprint=str(payload.get("plan_fingerprint") or ""),
    )
    write_marker(adapter, remote_dir, marker)
    # 续算/重提**不**钉调度器依赖（``depends_on``）：上游作业号可能已经被调度器
    # 清出内存（作业早跑完、sacct 已滚掉），``afterok`` 一个查不到的 id 会让作业永远
    # 停在 PENDING。续算图上正确性由脚本内的"产物就位"块保证；首轮提交时上游都是同一
    # 波 sbatch 出来的作业号，钉依赖才安全（见 ``cli/commands/submit.py``）。
    handle = adapter.submit(remote_dir, script_name)
    write_marker(adapter, remote_dir, confirmed(marker, str(handle.remote_job_id)))
    return str(handle.remote_job_id)


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def _plan_of(run: Any) -> ExecutionPlan | None:
    payload = getattr(run, "plan", None)
    if not payload:
        return None
    return ExecutionPlan.model_validate(payload)


def _platform_of(jobs: list[JobRecord]) -> str | None:
    for job in jobs:
        name = getattr(job, "platform", None)
        if name:
            return str(name)
    return None


def _step_of(plan: ExecutionPlan, step_id: str) -> PlanStep | None:
    for step in plan.steps:
        if step.id == step_id:
            return step
    return None


def _supports_resume(engine: Any) -> bool:
    """这个引擎能不能断点续算（P5-01）。

    判据是**能力**而不是引擎名：VASP 适配器实现了 ``check_resume``/``render_resume``
    且声明了 ``restart_assets()``；QE 适配器只声明产物（``qe.save``）却读不懂它，
    于是这里返回 ``False``，恢复路径降级成全新计算。**不知道就重算**——拿一份读不懂
    的断点续算，比多算一遍贵得多。
    """
    restart = getattr(engine, "restart_assets", None)
    if not callable(restart) or not restart():
        return False
    return callable(getattr(engine, "check_resume", None)) and callable(
        getattr(engine, "render_resume", None)
    )


def _attempts(job: JobRecord) -> list[dict[str, Any]]:
    recorded = job.evidence.get("resume_attempts") or []
    if not isinstance(recorded, list):
        return []
    return [item for item in recorded if isinstance(item, dict)]


def _entries(job: JobRecord, key: str) -> list[dict[str, Any]]:
    recorded = job.evidence.get(key) or []
    if not isinstance(recorded, list):
        return []
    return [item for item in recorded if isinstance(item, dict)]


# ---------------------------------------------------------------------------
# P2-07：提交标记的三种处置（认领 / 待对账 / 放行）
# ---------------------------------------------------------------------------


def recover_unsubmitted_jobs(
    context: AppContext,
    machine: JobStateMachine,
    *,
    console: Console,
    adapter: Any | None = None,
    engine: Any | None = None,
    spec: Any | None = None,
) -> list[ResumeOutcome]:
    """接管停在 ``PLANNED``/``RENDERED``/``UPLOADED`` 的作业（P2-07）。

    三种情况分开办：

    * 远端**没有**提交标记 → 上一次根本没走到 ``sbatch``，直接补提交（安全）；
    * 标记里有作业号 → 认领它，不再提交；
    * 标记里没有作业号 → 无法证明远端没有作业，停手、记 ``reconcile_required``。

    补提交走 :func:`assayer.cli.commands.submit.submit_one_step`——与命令行提交
    同一条代码路径（幂等补推状态、重传覆盖同名文件、先写标记再 sbatch）。
    """
    jobs = [
        job for job in machine.jobs() if job.state in UNSUBMITTED_STATES and not job.remote_job_id
    ]
    if not jobs:
        return []
    run = context.store.load_run(machine.run_id)
    plan = _plan_of(run)
    if plan is None:
        console.print(f"[yellow]{machine.run_id}：运行记录里没有落盘计划，无法补提交[/yellow]")
        return []
    platform_name = _platform_of(jobs) or machine.platform
    spec = spec or context.platform(platform_name)
    adapter = adapter or context.platform_adapter(spec.name)
    engine = engine or context.engine(spec.engine, platform=spec.name)

    outcomes: list[ResumeOutcome] = []
    for job in jobs:
        step = _step_of(plan, job.step_id)
        if step is None:
            console.print(f"[yellow]{job.step_id}：计划里找不到该作业，跳过补提交[/yellow]")
            outcomes.append(ResumeOutcome(job.step_id, "skipped", "计划里没有该作业"))
            continue
        remote_dir = job.remote_dir or remote_dir_for(spec, machine.run_id, step)
        try:
            marker = read_marker(adapter, remote_dir)
        except Exception as exc:  # 读标记失败 = 证据缺失，不动手
            detail = f"读取提交标记失败：{type(exc).__name__}: {exc}"
            context.store.append_audit(
                "resume_error",
                {
                    "run_id": machine.run_id,
                    "step_id": job.step_id,
                    "platform": spec.name,
                    "detail": detail,
                },
            )
            console.print(f"[yellow]{job.step_id}：{detail}[/yellow]（下一轮重试）")
            outcomes.append(ResumeOutcome(job.step_id, "skipped", detail))
            continue

        conflict = marker_conflict(marker, known_job_id=None)
        if conflict == "adopt" and marker is not None:
            outcomes.append(
                _adopt_marker(context, machine, job, marker, console=console, platform=spec.name)
            )
            continue
        if conflict == "uncertain" and marker is not None:
            outcomes.append(
                _mark_uncertain(context, machine, job, marker, console=console, platform=spec.name)
            )
            continue

        try:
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
        except Exception as exc:  # 补提交失败：状态留在原处，下一轮再来
            detail = f"崩溃恢复补提交失败：{type(exc).__name__}: {exc}"
            context.store.append_audit(
                "resume_error",
                {
                    "run_id": machine.run_id,
                    "step_id": job.step_id,
                    "platform": spec.name,
                    "detail": detail,
                },
            )
            console.print(f"[yellow]{job.step_id}：{detail}[/yellow]（下一轮重试）")
            outcomes.append(ResumeOutcome(job.step_id, "skipped", detail))
            continue
        context.store.append_audit(
            "submit_recovered",
            {
                "run_id": machine.run_id,
                "step_id": job.step_id,
                "platform": spec.name,
                "detail": f"崩溃恢复：自动补提交，远端作业 {job_id}",
                "state_before": job.state.value,
                "remote_job_id": job_id,
            },
        )
        console.print(f"[green]{job.step_id}[/green]：崩溃恢复 → 自动补提交（作业号 {job_id}）")
        outcomes.append(ResumeOutcome(job.step_id, "recovered", f"补提交 {job_id}"))
    return outcomes


def _marker_gate(
    context: AppContext,
    machine: JobStateMachine,
    job: JobRecord,
    *,
    console: Console,
    adapter: Any,
    spec: Any,
) -> ResumeOutcome | None:
    """续算前的标记闸门：返回 ``None`` 表示"可以继续按断点办事"。"""
    if not job.remote_dir:
        return None
    try:
        marker = read_marker(adapter, str(job.remote_dir))
    except Exception as exc:  # 读不到 = 证据缺失；**这一轮不决策**（下一轮重试）
        detail = f"读取提交标记失败：{type(exc).__name__}: {exc}"
        console.print(f"[yellow]{job.step_id}：{detail}[/yellow]（本轮不续算，下一轮重试）")
        return ResumeOutcome(job.step_id, "skipped", detail)
    conflict = marker_conflict(marker, known_job_id=job.remote_job_id)
    if not conflict or marker is None:
        return None
    if conflict == "adopt":
        return _adopt_marker(context, machine, job, marker, console=console, platform=spec.name)
    return _mark_uncertain(context, machine, job, marker, console=console, platform=spec.name)


def _adopt_marker(
    context: AppContext,
    machine: JobStateMachine,
    job: JobRecord,
    marker: Any,
    *,
    console: Console,
    platform: str,
) -> ResumeOutcome:
    """认领远端已有作业：本地没记作业号，但远端确实提交过（响应丢在返回路上）。"""
    job_id = str(marker.remote_job_id)
    outcome = adopt_remote_job(
        context,
        machine,
        job,
        job_id,
        console=console,
        platform=platform,
        marker_token=marker.token,
        source="标记",
    )
    return outcome


def adopt_remote_job(
    context: AppContext,
    machine: JobStateMachine,
    job: JobRecord,
    remote_job_id: str,
    *,
    console: Console,
    platform: str,
    marker_token: str = "",
    source: str = "对账",
) -> ResumeOutcome:
    """把远端已有作业号写回本地记录（``status`` 认领与 ``reconcile --adopt`` 共用）。"""
    job_id = str(remote_job_id)
    if job.state is JobState.TO_RETRY:
        machine.transition(job.step_id, JobState.RETRY, reason="对账：认领远端作业前离开 TO_RETRY")
    target = JobState.RUNNING if job.state is JobState.RESUMING else JobState.QUEUED
    evidence: dict[str, Any] = {
        "adopted": {"remote_job_id": job_id, "at": utc_now(), "source": source},
        "submit_uncertain": None,
    }
    if marker_token:
        evidence["submit_token"] = marker_token
    machine.transition(
        job.step_id,
        target,
        reason=f"对账：认领远端作业 {job_id}（{source}）",
        remote_job_id=job_id,
        evidence=evidence,
    )
    context.store.append_audit(
        "submit_adopted",
        {
            "run_id": machine.run_id,
            "step_id": job.step_id,
            "platform": platform,
            "detail": f"认领远端作业 {job_id}（来源：{source}）",
            "remote_job_id": job_id,
            "submit_token": marker_token,
        },
    )
    console.print(f"[green]{job.step_id}[/green]：认领远端作业 {job_id}（不重复提交）")
    return ResumeOutcome(job.step_id, "adopted", f"认领远端作业 {job_id}")


def _mark_uncertain(
    context: AppContext,
    machine: JobStateMachine,
    job: JobRecord,
    marker: Any,
    *,
    console: Console,
    platform: str,
) -> ResumeOutcome:
    """远端有标记但没有作业号：可能已提交、也可能没有，**不自动重提**。"""
    detail = (
        f"远端有提交标记但没有作业号（token {marker.token[:8]}…，动作 {marker.action}，"
        f"{marker.at or '时间未知'}）：无法确认 sbatch 是否已被受理，已停手"
    )
    known = (job.evidence or {}).get("submit_uncertain") or {}
    same_token = isinstance(known, dict) and known.get("token") == marker.token
    machine.merge_evidence(
        job.step_id,
        {
            "submit_uncertain": {
                "token": marker.token,
                "action": marker.action,
                "at": marker.at,
                "detected_at": utc_now(),
                "remote_dir": job.remote_dir,
                "corrupt": bool(getattr(marker, "corrupt", False)),
            }
        },
    )
    if not same_token:
        context.store.append_audit(
            "reconcile_required",
            {
                "run_id": machine.run_id,
                "step_id": job.step_id,
                "platform": platform,
                "detail": detail,
                "remote_dir": job.remote_dir,
                "submit_token": marker.token,
                "state": job.state.value,
            },
        )
        console.print(
            f"[yellow]{job.step_id}：{detail}[/yellow]；用 [cyan]assayer reconcile[/cyan] "
            "认领作业号或明确重提"
        )
    return ResumeOutcome(job.step_id, "reconcile", detail)


__all__ = [
    "MAX_RESUME_ATTEMPTS",
    "RESUMABLE_STATES",
    "UNSUBMITTED_STATES",
    "ResumeOutcome",
    "ResumeTrigger",
    "recover_unsubmitted_jobs",
    "resume_suspended_jobs",
]
