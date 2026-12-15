"""``assayer status`` —— 轮询 + 三源交叉判定（设计文档 §6、§11）。

这是"无人值守安全"的关键命令，因此它做的事比"查一下队列"多：

1. 从 SQLite 重建内存态（崩溃恢复：控制器重启后照样接管未终态作业）；
2. 对每个非终态作业查询调度器（``squeue``/``sacct``）；
3. 拉回 ``.assayer_status`` 与**引擎主输出**的关键行（VASP 是 OUTCAR、QE 是
   ``pw.out``；文件清单由引擎的 ``evidence_files()`` 给，只取关键行不拉整份）；
4. 三源交叉判定（全局判据 3），把结论落进状态机；
5. ``--all`` 跨运行汇总。
"""

from __future__ import annotations

import os
import socket
import uuid
from typing import Any

from rich.console import Console
from rich.table import Table

from assayer.cli.common import read_heartbeat
from assayer.cli.context import AppContext
from assayer.models.records import JobRecord, utc_now
from assayer.models.state import (
    SCHEDULER_TERMINAL_STATES,
    TERMINAL_STATES,
    JobState,
    can_transition,
    map_scheduler_state,
)
from assayer.state.machine import IllegalTransitionError, JobStateMachine, resume_from_store
from assayer.state.store import ResultNotCacheableError

#: 调度器给出的终态（只有这些才值得去拉输出做三源判定）。
#: 真源在 :mod:`assayer.models.state`（``SCHEDULER_TERMINAL_STATES``），
#: ``fetch`` 也用同一份词汇表拒绝"还在跑"的判定（B-7）。
FINAL_SCHEDULER_STATES = SCHEDULER_TERMINAL_STATES

#: "还没开始跑"的调度器状态（尚未占槽、尚未产生任何证据）。
_PENDING_STATES = frozenset({"PENDING", "CONFIGURING", "REQUEUED", "RESIZING"})

#: SLURM 表达"依赖永远满足不了"的 Reason（``afterok`` 的上游失败了）。
#: 注意 **不能** 把裸 ``Dependency`` 也算进来：那只是"正在等依赖"，属正常排队。
_NEVER_SATISFIED_REASONS = frozenset({"DEPENDENCYNEVERSATISFIED"})


def run_status(
    context: AppContext,
    *,
    console: Console,
    run_id: str | None = None,
    show_all: bool = False,
    poll: bool = False,
    write_results: bool = True,
) -> int:
    """``status`` 入口：单运行轮询，或 ``--all`` 跨运行接管（P2-05 崩溃恢复）。"""
    if run_id:
        if show_all:
            console.print("[yellow]--all 与 run_id 同时给出：按 run_id 处理[/yellow]")
        return _status_one_run(
            context, console, run_id=run_id, poll=poll, write_results=write_results
        )
    if show_all:
        return _status_all_runs(context, console=console, poll=poll, write_results=write_results)
    runs = context.store.list_runs(limit=1)
    if not runs:
        console.print("[yellow]还没有任何运行记录；先跑 assayer plan / submit[/yellow]")
        return 1
    run_id = runs[0].run_id
    console.print(f"[dim]未指定 run_id，使用最近一次运行：{run_id}[/dim]")
    return _status_one_run(context, console, run_id=run_id, poll=poll, write_results=write_results)


def _status_one_run(
    context: AppContext,
    console: Console,
    *,
    run_id: str,
    poll: bool,
    write_results: bool,
) -> int:
    machine = resume_from_store(context.store, run_id)
    jobs = machine.jobs()
    if not jobs:
        console.print(f"[yellow]运行 {run_id} 里没有作业记录[/yellow]")
        return 1

    # ⚠️ 平台必须取自**作业记录**，不能回退到"默认平台"：作业是在某个平台上提交的，
    # 用默认平台（常常是 local，host=localhost）去轮询，只会得到
    # `kex_exchange_identification: write: Connection refused` 这种莫名其妙的错误
    # （2026-10-01 踩过：作业在测试机上跑，`status --poll` 却去连 localhost）。
    platform_name = _platform_of(machine, jobs)
    poll_errors = 0
    if poll:
        pending = [job for job in jobs if job.state not in TERMINAL_STATES]
        owner = _lease_owner()
        if pending and not context.store.acquire_lease(run_id, owner=owner):
            # P2-07：另一个控制器正在接管这个运行——两个进程同时续算会把同一作业
            # 各提交一次；这里直接让路，不算失败。
            console.print(
                f"[yellow]另一个控制器正在接管 {run_id}[/yellow]（租约未到期；本进程不重复轮询）"
            )
            context.store.append_audit(
                "takeover_skipped",
                {
                    "run_id": run_id,
                    "step_id": "-",
                    "platform": platform_name or "-",
                    "detail": f"租约被占用（holder={context.store.lease_owner(run_id)}）",
                },
            )
            _print_jobs(console, jobs, title=f"运行 {run_id}")
            return 0
        try:
            if pending:
                _audit_takeover(context, run_id, pending, platform=platform_name)
            poll_errors = _poll_once(
                context,
                machine,
                jobs,
                console=console,
                write_results=write_results,
                platform_name=platform_name,
            )
        finally:
            if pending:
                context.store.release_lease(run_id, owner=owner)

    _print_jobs(console, machine.jobs(), title=f"运行 {run_id}")
    summary = machine.summary()
    console.print(
        f"[bold]合计[/bold] {summary['total']} 个作业，"
        f"已终态 {summary['terminal']}，"
        f"分布 {summary['by_state']}"
    )
    if poll_errors:
        console.print(
            f"[yellow]本轮有 {poll_errors} 处轮询失败或终态判定未通过[/yellow]"
            "（轮询失败的下一轮重试；FAILED/CANCELLED 为终态）"
        )
        return 1
    return 0


def _status_all_runs(
    context: AppContext,
    *,
    console: Console,
    poll: bool,
    write_results: bool,
) -> int:
    """``status --all``：跨运行汇总；``--poll`` 时**逐个运行重建并接管**（P2-05）。

    崩溃恢复的入口就是这个组合：本地控制器可能在任何时刻被杀掉，重启后**没有**
    内存态——只有 SQLite 里的 ``job_state`` 与事件。``--all --poll`` 会按运行分组：

    1. :func:`assayer.state.machine.resume_from_store` 从库重建状态机（并留接管事件）；
    2. 每个运行用它**自己**的平台适配器轮询（不能拿默认平台去查别的集群）；
    3. 三源判定 / 自动续算 / 写结果与 CAS 与单运行路径完全相同；
    4. 一个运行接管失败（平台连不上/记录缺失）或单轮轮询遇到断网抖动，不拖垮其它运行：
       状态不推进、留证据与审计，命令最终用退出码 1 报出，下一轮重试即可恢复（P2-06）。

    不带 ``--poll`` 时只列出"哪些运行还有未终态作业"，**不连接任何远端**。
    """
    runs = context.store.list_runs(limit=None)  # 全部运行（P4-03 起不再截断到 50）
    _print_runs(context, console, runs)

    pending = context.store.load_all_jobs(exclude_terminal=True)
    if not pending:
        console.print("\n[green]没有未终态作业：全部运行都已闭环[/green]")
        _print_store_totals(context, console)
        return 0

    groups = _group_by_run(pending)
    console.print(f"\n[bold]未终态作业 {len(pending)} 个，分布在 {len(groups)} 个运行[/bold]")
    if not poll:
        _print_jobs(
            console,
            pending,
            title="未终态作业（加 --poll 接管：从 SQLite 重建内存态 → 查调度器 → 三源判定）",
        )
        _print_store_totals(context, console)
        return 0

    errors = 0
    owner = _lease_owner()
    for pending_run_id in sorted(groups):
        record = context.store.load_run(pending_run_id)
        if record is None:
            console.print(
                f"[yellow]{pending_run_id}：有未终态作业但运行记录缺失，跳过接管[/yellow]"
            )
            context.store.append_audit(
                "takeover_failed",
                {
                    "run_id": pending_run_id,
                    "step_id": "-",
                    "platform": "-",
                    "detail": "运行记录缺失，无法重建内存态并接管",
                },
            )
            errors += 1
            continue

        # P2-07：一个运行只允许一个控制器接管（租约 30 分钟，进程崩溃后自然过期）。
        if not context.store.acquire_lease(pending_run_id, owner=owner):
            console.print(
                f"[yellow]{pending_run_id}：另一个控制器正在接管[/yellow]"
                "（租约未到期；本进程跳过，避免重复提交）"
            )
            context.store.append_audit(
                "takeover_skipped",
                {
                    "run_id": pending_run_id,
                    "step_id": "-",
                    "platform": record.platform,
                    "detail": f"租约被占用（holder={context.store.lease_owner(pending_run_id)}）",
                },
            )
            continue
        try:
            machine = resume_from_store(context.store, pending_run_id)
            live_jobs = machine.jobs()
            platform_name = _platform_of(machine, live_jobs) or record.platform
            _audit_takeover(context, pending_run_id, groups[pending_run_id], platform=platform_name)
            try:
                poll_errors = _poll_once(
                    context,
                    machine,
                    live_jobs,
                    console=console,
                    write_results=write_results,
                    platform_name=platform_name,
                )
                errors += poll_errors
                if poll_errors:
                    console.print(
                        f"[yellow]{pending_run_id}：本轮 {poll_errors} 处轮询失败"
                        "或终态判定未通过[/yellow]（轮询失败的下一轮重试）"
                    )
            except Exception as exc:  # 一个运行接管失败不能拖垮其它运行
                console.print(f"[red]{pending_run_id} 接管失败[/red]：{type(exc).__name__}: {exc}")
                context.store.append_audit(
                    "takeover_failed",
                    {
                        "run_id": pending_run_id,
                        "step_id": "-",
                        "platform": platform_name or "-",
                        "detail": f"{type(exc).__name__}: {exc}",
                        "pending_jobs": [job.step_id for job in groups[pending_run_id]],
                    },
                )
                errors += 1
                continue

            console.print(f"\n[bold]{pending_run_id}[/bold]（{record.platform}）：接管完成")
            _print_jobs(console, machine.jobs(), title=f"运行 {pending_run_id}（接管后）")
        finally:
            context.store.release_lease(pending_run_id, owner=owner)

    _print_store_totals(context, console)
    if errors:
        console.print(f"[red]{errors} 处接管/轮询失败[/red]（原因见上；状态未推进的下一轮会重试）")
        return 1
    return 0


def _group_by_run(jobs: list[JobRecord]) -> dict[str, list[JobRecord]]:
    groups: dict[str, list[JobRecord]] = {}
    for job in jobs:
        groups.setdefault(job.run_id, []).append(job)
    return groups


def _lease_owner() -> str:
    """本进程的租约身份（主机:进程:随机后缀；便于事后从审计里认出是谁占的锁）。"""
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"


def _audit_takeover(
    context: AppContext,
    run_id: str,
    jobs: list[JobRecord],
    *,
    platform: str | None,
) -> None:
    """接管留痕（P2-05）：跨进程重建内存态这件事本身也要进审计（P2-04 双落盘）。"""
    counts: dict[str, int] = {}
    for job in jobs:
        counts[job.state.value] = counts.get(job.state.value, 0) + 1
    context.store.append_audit(
        "controller_takeover",
        {
            "run_id": run_id,
            "step_id": "-",
            "platform": platform or "-",
            "detail": (
                f"从 SQLite 重建内存态并接管 {len(jobs)} 个未终态作业"
                f"（{'，'.join(f'{state}×{count}' for state, count in sorted(counts.items()))}）"
            ),
            "jobs": sorted(job.step_id for job in jobs),
            "pending_states": counts,
        },
    )


# ---------------------------------------------------------------------------
# 轮询
# ---------------------------------------------------------------------------


def _platform_of(machine: JobStateMachine, jobs: list[JobRecord]) -> str | None:
    """这次运行是在哪个平台上提交的（取第一条带平台记录的作业）。

    作业记录里的 ``platform`` 由 ``submit`` 写入，比"默认平台"可靠得多——默认平台
    常常是 local（host=localhost），拿它去轮询远端作业只会得到
    ``kex_exchange_identification: write: Connection refused``（2026-10-01 踩过）。
    """
    for job in jobs:
        name = getattr(job, "platform", None)
        if name:
            return str(name)
    platform = getattr(machine, "platform", None)
    return str(platform) if platform else None


def _poll_once(
    context: AppContext,
    machine: JobStateMachine,
    jobs: list[JobRecord],
    *,
    console: Console,
    write_results: bool,
    platform_name: str | None = None,
) -> int:
    """跑一轮轮询，返回**失败次数**（0 表示这一轮全部成功）。

    P2-06：远端抖动/断网时，单次查询或取证据失败**不推进状态**、不行进半截判定，
    只记证据 + ``poll_failed`` 审计；下一轮 ``status --poll`` 自然重试。控制器
    不该因为一次网络错误就崩掉——否则"断网后自动恢复"只是空话。
    """
    errors = 0
    adapter = context.platform_adapter(
        platform_name or machine.platform or context.default_platform_name()
    )
    # P2-07：先把停在 PLANNED/RENDERED/UPLOADED 的作业接管掉（补提交 / 认领远端作业 /
    # 记待对账），再按作业号轮询。否则崩溃在提交窗口的作业永远没有作业号，
    # 会被下面的 pending 过滤静默跳过——那正是"重启后自动接管"最该覆盖的一幕。
    errors += _recover_unsubmitted(
        context, machine, console=console, adapter=adapter, platform_name=platform_name
    )
    jobs = machine.jobs()
    pending = [job for job in jobs if job.state not in TERMINAL_STATES and job.remote_job_id]
    if not pending:
        console.print("[dim]没有需要轮询的作业（未终态作业都还没有远端作业号）[/dim]")
        return errors + _auto_resume_safely(
            context, machine, console=console, adapter=adapter, platform_name=platform_name
        )

    try:
        states = adapter.query([str(job.remote_job_id) for job in pending])
    except Exception as exc:
        errors += 1
        _record_poll_error(
            context,
            machine,
            pending,
            exc,
            phase="query",
            console=console,
            platform_name=platform_name,
        )
        return errors + _auto_resume_safely(
            context, machine, console=console, adapter=adapter, platform_name=platform_name
        )

    use_heartbeat = adapter.scheduler in {"local", "none", ""}
    for job in pending:
        try:
            outcome = _poll_job(
                context,
                machine,
                job,
                adapter=adapter,
                use_heartbeat=use_heartbeat,
                raw_state=states.get(str(job.remote_job_id)),
                console=console,
                write_results=write_results,
                platform_name=platform_name,
            )
        except Exception as exc:  # 单作业失败不影响同轮其它作业
            errors += 1
            _record_poll_error(
                context,
                machine,
                [job],
                exc,
                phase="job",
                console=console,
                platform_name=platform_name,
            )
        else:
            # B-4：判定落 FAILED/CANCELLED 终态要顶起退出码——"轮询成功"与
            # "作业没算对"是两回事，无人值守时后者必须从退出码上看得见。
            errors += outcome

    # P2-02：本轮判定后，对 SUSPENDED（墙钟/节点故障/抢占）作业自动续算
    return errors + _auto_resume_safely(
        context, machine, console=console, adapter=adapter, platform_name=platform_name
    )


def _poll_job(
    context: AppContext,
    machine: JobStateMachine,
    job: JobRecord,
    *,
    adapter: Any,
    use_heartbeat: bool,
    raw_state: Any,
    console: Console,
    write_results: bool,
    platform_name: str | None,
) -> int:
    """单个作业的一轮轮询；返回 1 表示该作业**终态判定未通过**（需要人关注）。

    网络/远端错误直接抛给 :func:`_poll_once`（不推进状态，记 ``poll_failed``）；
    状态机合法性错误**不走**那条吞异常的路，在本函数里就被显式记录（B-4）。
    """
    scheduler_state = raw_state.value if raw_state else "UNKNOWN"

    # 无调度器平台（direct mpirun）：没有 squeue/sacct 可查，终态信号只能来自
    # 每个作业**自己目录**里的 ``.assayer_status``（EXIT_CODE 写回即结束）。
    # ⚠️ 这里必须用 job.remote_dir 逐个探测：平台级的 query() 只能看一个共享
    # 工作目录，拿不到每个作业的状态——那会让作业永远停在 QUEUED（踩过）。
    remote_dir = job.remote_dir
    heartbeat = ""
    heartbeat_note = ""
    if use_heartbeat and remote_dir and scheduler_state not in FINAL_SCHEDULER_STATES:
        heartbeat, heartbeat_note = read_heartbeat(adapter, remote_dir)
        if heartbeat:
            scheduler_state = "COMPLETED"
            if "POTCAR_MISSING" in heartbeat:
                # 赝势没拼出来：这是环境问题，不是"算失败"，单独标记便于排查
                scheduler_state = "FAILED"
        elif heartbeat_note:
            # 心跳读不到有两种可能：作业真在跑，或**读失败**。后者必须让人看见，
            # 否则"轮询毫无反应"会被误当成"作业还慢"（2026-10-01 踩过）
            console.print(f"[yellow]提示[/yellow] {job.step_id}：{heartbeat_note}")

    # P2-03：抢占检测。``squeue``/``sacct`` 只给粗粒度状态，``scontrol show job``
    # 的 ``PreemptTime`` 才能区分"被抢占"与"自己超时"——两者的重试预算不同
    # （抢占重排不占用重试配额）。查不到就当作"这一路证据缺失"，不猜。
    scontrol = None
    if scheduler_state not in FINAL_SCHEDULER_STATES:
        scontrol = _inspect_job(adapter, str(job.remote_job_id))
        if scontrol is not None:
            machine.merge_evidence(job.step_id, {"scontrol": scontrol.model_dump(mode="json")})
            if scontrol.preempted and scheduler_state != "PREEMPTED":
                scheduler_state = "PREEMPTED"
            # P3-01 未决项 3：``afterok`` 依赖在上游失败/被取消后**永远不会**满足，
            # SLURM 会把作业一直挂在 PENDING 并给出这个 Reason。不处理的话，一个
            # 下游作业会永远停在 QUEUED——比直接失败更难发现。
            if scheduler_state in _PENDING_STATES and _dependency_never_satisfied(scontrol):
                _fail_never_satisfied_dependency(
                    context,
                    machine,
                    job,
                    scontrol,
                    console=console,
                    platform_name=platform_name,
                )
                return 1

    machine.merge_evidence(
        job.step_id,
        {
            "scheduler_state": scheduler_state,
            "polled_at": utc_now(),
            **({"heartbeat": heartbeat[:4000]} if heartbeat else {}),
            **({"heartbeat_note": heartbeat_note} if heartbeat_note else {}),
            **(
                {
                    "preempted": {
                        "scheduler_state": scheduler_state,
                        "at": utc_now(),
                        **(
                            {"scontrol": scontrol.model_dump(mode="json")}
                            if scontrol is not None
                            else {}
                        ),
                    }
                }
                if scheduler_state == "PREEMPTED"
                else {}
            ),
        },
    )

    # P2-06：已经在"重排/续算途中"的作业，调度器报的是**上一次尝试**的状态
    # （旧作业号还在 squeue/sacct 里）；不能再拿它推进状态或做三源判定，
    # 否则会往一个正在重新提交的作业上落 SUSPENDED/FAILED（甚至走非法边）。
    # ⚠️ 这道闸门必须在**任何**状态推进之前：RETRY + 旧作业号的 PENDING
    # 会把 RETRY → QUEUED 这条"合法但属于旧尝试"的边提前走掉。
    if job.state in {JobState.TO_RETRY, JobState.RETRY, JobState.RESUMING}:
        machine.merge_evidence(
            job.step_id,
            {"stale_attempt_state": f"{job.state.value} ← 调度器：{scheduler_state}"},
        )
        return 0

    # ── CANCELLED：终态，但**不做三源判定**（B-4 同族）──
    # 取消是用户/管理员行为，作业没跑完，收敛证据不可能齐全；拿它做三源判定
    # 只会在已终态的作业上撞非法转移。直接落 CANCELLED 并留审计与失败原因。
    if scheduler_state in {"CANCELLED", "CD"}:
        return _finalize_cancelled(
            context, machine, job, console=console, platform_name=platform_name
        )

    mapped = map_scheduler_state(scheduler_state)
    # 只把"排队/运行/挂起"这几类**非终态**映射回作业状态；本轮到此为止
    # （不需要拉 OUTCAR）。终态一律延后给三源判定。
    if scheduler_state not in FINAL_SCHEDULER_STATES:
        if mapped is not None and mapped is not job.state:
            if can_transition(job.state, mapped):
                machine.transition(job.step_id, mapped, reason=f"调度器：{scheduler_state}")
                if mapped is JobState.SUSPENDED and scheduler_state == "PREEMPTED":
                    context.store.append_audit(
                        "preemption_detected",
                        {
                            "run_id": machine.run_id,
                            "step_id": job.step_id,
                            "platform": platform_name or machine.platform,
                            "detail": (
                                f"scontrol/sacct 判定抢占（{scontrol.summary}）"
                                if scontrol is not None
                                else "调度器状态 PREEMPTED"
                            ),
                            "remote_job_id": job.remote_job_id,
                        },
                    )
            else:
                # 状态机不允许这条边（如 QUEUED → SUSPENDED）：显式留证据，
                # 不硬闯也不吞异常——B-4 消除的正是"except Exception 只记
                # evidence"那种看不见的降级。
                machine.merge_evidence(
                    job.step_id,
                    {
                        "blocked_transition": (
                            f"{job.state.value} → {mapped.value} ← {scheduler_state}"
                        )
                    },
                )
        return 0

    # ── 调度器终态（COMPLETED/FAILED/TIMEOUT/NODE_FAIL/…）：延后给三源判定 ──
    # B-4：以前只有 TIMEOUT 走这里，COMPLETED 会立刻 machine.transition(
    # SUCCEEDED)，随后 apply_convergence 对"已 SUCCEEDED 但未收敛"抛
    # IllegalTransitionError、被上层 except 吞成 poll_error——作业永久假成功、
    # 无结果无失败记录。终态结论只能由 apply_convergence 从运行态给出。
    machine.merge_evidence(
        job.step_id,
        {"scheduler_terminal": scheduler_state, "deferred_to_convergence": True},
    )

    # ── 三源交叉判定 ──
    if not remote_dir:
        return 0
    # P5-01：判定用**这个作业的引擎**（不是硬编码的 VASP 解析器）。哪些文件算证据、
    # 什么算收敛、致命标记怎么认，都是引擎事实（EngineAdapter.evidence_files /
    # convergence_evidence / parse）。
    engine = _engine_for(context, machine, platform_name)
    remote_text = _fetch_evidence(adapter, remote_dir, engine.evidence_files())
    payload = {**remote_text, "scheduler_state": scheduler_state}
    report = engine.convergence_evidence(payload)
    result = engine.parse(
        payload,
        step_id=job.step_id,
        cache_key=_cache_key_for(context, machine.run_id, job),
    )
    try:
        machine.apply_convergence(job.step_id, report, result=result)
    except IllegalTransitionError as exc:
        # 状态机拒绝落终态（如作业已停在 SUSPENDED/别的终态上收到旧作业号的
        # 终态报告）：**不吞**——落失败记录 + 审计 + 退出码 1，让"这条判定
        # 没法落库"看得见，而不是变成一条没人读的 poll_error（B-4）。
        detail = f"三源判定结论无法落库：{type(exc).__name__}: {exc}"
        context.store.record_failure(
            machine.run_id,
            job.step_id,
            detail,
            evidence={
                "convergence": report.model_dump(mode="json"),
                "scheduler_state": scheduler_state,
            },
        )
        context.store.append_audit(
            "convergence_transition_rejected",
            {
                "run_id": machine.run_id,
                "step_id": job.step_id,
                "platform": platform_name or machine.platform,
                "detail": detail,
                "remote_job_id": job.remote_job_id,
            },
        )
        console.print(f"[red]{job.step_id}：{detail}[/red]")
        return 1
    if report.converged and write_results:
        _store_result(context, machine.run_id, job.step_id, result)
        return 0
    if not report.converged:
        context.store.record_failure(
            machine.run_id,
            job.step_id,
            report.reason,
            evidence={"convergence": report.model_dump(mode="json")},
        )
        context.store.append_audit(
            "not_converged",
            {
                "run_id": machine.run_id,
                "step_id": job.step_id,
                "platform": machine.platform,
                "detail": report.reason,
            },
        )
        console.print(f"[red]{job.step_id} 未通过三源判定[/red]：{report.reason}")
        # SUSPENDED 是可续算的中间态（本轮的自动续算会接管），退出码不顶起；
        # 只有落成 FAILED 终态才算"这一轮有人需要关注"。
        return 1 if machine.record(job.step_id).state is JobState.FAILED else 0
    return 0


def _finalize_cancelled(
    context: AppContext,
    machine: JobStateMachine,
    job: JobRecord,
    *,
    console: Console,
    platform_name: str | None,
) -> int:
    """调度器报 ``CANCELLED``：直接落 CANCELLED 终态，**跳过**三源判定（B-4）。

    为什么不做三源判定：被取消的作业没有完整输出，``convergence_evidence``
    必然给出 converged=False；再走 ``apply_convergence`` 只会在已终态的作业上
    撞非法转移。取消也不是"算失败"——它是"没算完"，所以失败记录里写明原因、
    审计里写明动作，让人能从 ``assayer results``/审计追到"为什么没有结果"。
    """
    reason = "调度器报 CANCELLED：作业被取消，未做三源判定（收敛证据不可能完整）"
    context.store.record_failure(
        machine.run_id,
        job.step_id,
        reason,
        evidence={"scheduler_state": "CANCELLED", "remote_job_id": job.remote_job_id},
    )
    context.store.append_audit(
        "job_cancelled",
        {
            "run_id": machine.run_id,
            "step_id": job.step_id,
            "platform": platform_name or machine.platform,
            "detail": reason,
            "remote_job_id": job.remote_job_id,
        },
    )
    console.print(f"[red]{job.step_id} 被取消[/red]：调度器 CANCELLED（终态，跳过三源判定）")
    if can_transition(job.state, JobState.CANCELLED):
        machine.transition(job.step_id, JobState.CANCELLED, reason=reason)
    else:
        # 不在 §6 合法边上的状态（理论上不应出现）：显式留证据，不硬闯。
        machine.merge_evidence(
            job.step_id,
            {"blocked_transition": f"{job.state.value} → CANCELLED ← 调度器"},
        )
    return 1


def _recover_unsubmitted(
    context: AppContext,
    machine: JobStateMachine,
    *,
    console: Console,
    adapter: Any,
    platform_name: str | None,
) -> int:
    """接管"还没拿到作业号"的作业（P2-07）；返回 1 表示有待对账/失败需要关注。"""
    from assayer.cli.commands.resume import recover_unsubmitted_jobs

    try:
        outcomes = recover_unsubmitted_jobs(context, machine, console=console, adapter=adapter)
    except Exception as exc:
        detail = f"崩溃恢复补提交失败：{type(exc).__name__}: {exc}"
        context.store.append_audit(
            "resume_error",
            {
                "run_id": machine.run_id,
                "step_id": "-",
                "platform": platform_name or machine.platform or "-",
                "detail": detail,
            },
        )
        console.print(f"[yellow]提示[/yellow] {detail}（下一轮轮询重试）")
        return 1
    if any(item.action == "reconcile" for item in outcomes):
        console.print("[yellow]存在待对账作业[/yellow]（见上；用 assayer reconcile 处理）")
        return 1
    return 0


def _record_poll_error(
    context: AppContext,
    machine: JobStateMachine,
    jobs: list[JobRecord],
    exc: Exception,
    *,
    phase: str,
    console: Console,
    platform_name: str | None,
) -> None:
    """记录一次轮询失败（断网/远端抖动）：证据 + 审计 + 提示，**不推进状态**。

    证据里留 `poll_error`（at/phase/detail）供事后看"这一轮是被什么打断的"；
    审计走 P2-04 的双落盘，长时间无人值守时能追到网络的抖动时刻。
    """
    detail = f"本轮轮询失败（{phase}）：{type(exc).__name__}: {exc}"
    at = utc_now()
    for job in jobs:
        machine.merge_evidence(
            job.step_id,
            {"poll_error": {"at": at, "phase": phase, "detail": detail}},
        )
    context.store.append_audit(
        "poll_failed",
        {
            "run_id": machine.run_id,
            "step_id": jobs[0].step_id if len(jobs) == 1 else "-",
            "platform": platform_name or machine.platform or "-",
            "detail": detail,
            "phase": phase,
            "jobs": sorted(job.step_id for job in jobs),
        },
    )
    console.print(f"[yellow]提示[/yellow] {detail}（状态未推进，下一轮轮询重试）")


def _auto_resume_safely(
    context: AppContext,
    machine: JobStateMachine,
    *,
    console: Console,
    adapter: Any | None = None,
    platform_name: str | None = None,
) -> int:
    """自动续算的安全包装：这一路失败只记审计 + 返回 1，不把轮询带崩。

    返回值同时把「有待对账作业」（``reconcile``）算作需要人工关注：命令以退出码 1
    结束，而不是假装这一轮全部正常。
    """
    try:
        outcomes = _auto_resume(context, machine, console=console, adapter=adapter)
        waiting = [item for item in outcomes if item.action == "reconcile"]
        if waiting:
            console.print(
                f"[yellow]{len(waiting)} 个作业待对账[/yellow]（用 assayer reconcile 认领作业号或明确重提）"
            )
            return 1
        return 0
    except Exception as exc:
        detail = f"本轮自动续算失败：{type(exc).__name__}: {exc}"
        context.store.append_audit(
            "resume_error",
            {
                "run_id": machine.run_id,
                "step_id": "-",
                "platform": platform_name or machine.platform or "-",
                "detail": detail,
            },
        )
        console.print(f"[yellow]提示[/yellow] {detail}（下一轮轮询重试）")
        return 1


def _auto_resume(
    context: AppContext,
    machine: JobStateMachine,
    *,
    console: Console,
    adapter: Any | None = None,
) -> list[Any]:
    """对"可续算状态"的作业做一次续算/重排决策（P2-02/P2-03；只决策与重新提交，不轮询）。"""
    from assayer.cli.commands.resume import resume_suspended_jobs

    return resume_suspended_jobs(context, machine, console=console, adapter=adapter)


def _inspect_job(adapter: Any, job_id: str) -> Any:
    """读作业详情（``scontrol show job``，P2-03 抢占检测）。

    返回 ``JobDetails`` 或 ``None``。**查不到/查询报错都返回 ``None``**：这类细节是
    补充证据，不该让一次 ``scontrol`` 失败把整轮轮询带崩；主状态仍由 ``squeue``/
    ``sacct`` 给出，缺失时按"没有被抢占"处理（那会消耗重试配额，比无限重排安全）。
    """
    inspector = getattr(adapter, "inspect_job", None)
    if not callable(inspector):
        return None
    try:
        return inspector(job_id)
    except Exception:
        return None


def _dependency_never_satisfied(scontrol: Any) -> bool:
    """``scontrol`` 的 ``Reason`` 是否表示"依赖永远满足不了"（P3-01 未决项 3）。"""
    reason = str(getattr(scontrol, "reason", "") or "").strip().upper()
    return reason in _NEVER_SATISFIED_REASONS


def _fail_never_satisfied_dependency(
    context: AppContext,
    machine: JobStateMachine,
    job: JobRecord,
    scontrol: Any,
    *,
    console: Console,
    platform_name: str | None,
) -> None:
    """把"依赖永远满足不了"的作业落成 FAILED，并留一条审计。

    为什么不重试：依赖是**本 run 的上游作业号**，上游失败/取消后不会自愈；重排只会
    再挂一次。人工该做的是看上游为什么失败（``assayer status`` + 上游的
    ``.assayer_status``），而不是让下游无限排队。
    """
    reason = str(getattr(scontrol, "reason", "") or "").strip()
    console.print(
        f"[red]{job.step_id}：调度器依赖永远无法满足[/red]（Reason={reason or 'Dependency'}）"
        "——上游作业失败/被取消；修好上游后重跑本 run"
    )
    context.store.append_audit(
        "dependency_never_satisfied",
        {
            "run_id": machine.run_id,
            "step_id": job.step_id,
            "platform": platform_name or machine.platform,
            "detail": f"调度器 Reason={reason}（上游作业未成功，afterok 永不满足）",
            "remote_job_id": job.remote_job_id,
            "reason": reason,
        },
    )
    if job.state is JobState.FAILED:
        return
    try:
        machine.transition(job.step_id, JobState.FAILED, reason=f"调度器依赖无法满足：{reason}")
    except IllegalTransitionError:
        # 状态机不允许这条边时**不能**只留在 QUEUED 当没看见：把证据写清楚，
        # 让下一次人工/对账能看到"这条作业其实已经废了"。只拦状态机错误；
        # 其它异常（网络/库）照常上抛给 _poll_once 的 per-job 处理（B-4：
        # 不用 ``except Exception`` 把所有失败都压成一条证据）。
        machine.merge_evidence(
            job.step_id,
            {"dependency_never_satisfied": {"reason": reason, "blocked_transition": True}},
        )


def _engine_for(context: AppContext, machine: JobStateMachine, platform_name: str | None) -> Any:
    """这次轮询该用哪个引擎：按**运行所属平台**的 ``engine`` 配置取（P5-01）。

    不按作业记录里的字段取：``job_state`` 没有存引擎名，而"这个平台跑什么引擎"
    是平台配置的事实（``PlatformSpec.engine``）——与 ``submit`` 侧同一条口径。
    """
    name = platform_name or machine.platform or context.default_platform_name()
    spec = context.platform(name)
    return context.engine(spec.engine, platform=spec.name)


def _fetch_evidence(adapter: Any, remote_dir: str, files: list[str]) -> dict[str, str]:
    """取三源判定所需的证据（文件清单由**引擎**给，见 ``evidence_files``）。

    走适配器的 ``fetch_text_files(full=False)``：只要关键行摘要——
    判定不需要完整输出文件（那样会把几十 MB 读回来）。
    """
    fetcher = getattr(adapter, "fetch_text_files", None)
    if callable(fetcher):
        try:
            return dict(fetcher(remote_dir, files, full=False))
        except TypeError:  # pragma: no cover - 老签名兼容
            return dict(fetcher(remote_dir, files))
    return dict(adapter.fetch_text_files(remote_dir, files))


def _cache_key_for(context: AppContext, run_id: str, job: JobRecord) -> str:
    """作业的 cache_key：优先取 job 记录，退回**计划里**那一步的 cache_key。

    为什么需要退回：``job_state`` 行的 ``cache_key`` 可能是空的（老记录、
    或作业登记时还没算出来），而 CAS 的写入必须有真实键——没有键就没法缓存，
    这里绝不能拿空串去写（``ResultCache.path_for('')`` 会直接抛错）。
    """
    if job.cache_key:
        return job.cache_key
    run = context.store.load_run(run_id)
    if run and run.plan:
        for payload in run.plan.get("steps", []):
            if payload.get("id") == job.step_id and payload.get("cache_key"):
                return str(payload["cache_key"])
    return ""


def _store_result(context: AppContext, run_id: str, step_id: str, result: Any) -> None:
    """写结果库 + CAS。**非收敛结果会被 guard 拒绝**（全局判据 4）。"""
    try:
        context.store.write_parsed_result(run_id, result)
    except ResultNotCacheableError as exc:
        context.store.record_failure(run_id, step_id, str(exc))
        return
    job = context.store.load_job(run_id, step_id)
    provenance = {
        "run_id": run_id,
        "step_id": step_id,
        "platform": job.platform if job else None,
        "remote_job_id": job.remote_job_id if job else None,
    }
    context.cache.put_result(result.cache_key, result, provenance=provenance)


# ---------------------------------------------------------------------------
# 展示
# ---------------------------------------------------------------------------


def _print_jobs(console: Console, jobs: list[JobRecord], *, title: str) -> None:
    table = Table(title=title)
    for column in ("作业", "状态", "尝试", "远端作业号", "调度器", "最后轮询", "证据"):
        table.add_column(column, overflow="fold")
    style = {
        JobState.SUCCEEDED: "green",
        JobState.FAILED: "red",
        JobState.TIMEOUT: "red",
        JobState.VALIDATION_FAILED: "red",
        JobState.UPLOAD_FAILED: "red",
        JobState.QUEUE_TIMEOUT: "red",
        JobState.RUNNING: "cyan",
        JobState.QUEUED: "yellow",
    }
    for job in jobs:
        colour = style.get(job.state, "white")
        evidence = job.evidence.get("convergence") or {}
        note = evidence.get("reason", "") if isinstance(evidence, dict) else ""
        table.add_row(
            job.step_id,
            f"[{colour}]{job.state.value}[/{colour}]",
            str(job.attempt),
            str(job.remote_job_id or "-"),
            job.scheduler_state or "-",
            job.last_poll or "-",
            str(note)[:60],
        )
    console.print(table)


def _print_runs(context: AppContext, console: Console, runs: list[Any]) -> None:
    table = Table(title="全部运行")
    for column in ("run_id", "平台", "作业数", "状态分布", "创建时间", "计划指纹"):
        table.add_column(column, overflow="fold")
    for run in runs:
        jobs = context.store.load_jobs(run.run_id)
        counts: dict[str, int] = {}
        for job in jobs:
            counts[job.state.value] = counts.get(job.state.value, 0) + 1
        table.add_row(
            run.run_id,
            run.platform,
            str(len(jobs)),
            ", ".join(f"{k}×{v}" for k, v in sorted(counts.items())) or "-",
            run.created_at,
            run.plan_fingerprint[:12],
        )
    console.print(table)


def _print_store_totals(context: AppContext, console: Console) -> None:
    results = context.store.list_results()
    failures = context.store.list_failures()
    console.print(
        f"\n结果库 {len(results)} 条（只有 converged=true 的结果会在这里）；"
        f"失败记录 {len(failures)} 条（未收敛结果的去向）"
    )
