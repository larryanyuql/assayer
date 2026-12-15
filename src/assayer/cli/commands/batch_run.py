"""``assayer batch run``（P4-02 并行配额 + 错误策略）。

任务清单 P4-02 的判据是两句：**并行数受配额限制**、**单条失败不中断整批（按策略
继续/跳过）**。本模块就是这两句的执行层。

口径（都写进批次清单，不靠口头约定）
----------------------------------
* **一条材料 = 一个运行**。run_id 由批次 id + 条目 id + 请求指纹确定
  （:func:`assayer.cli.batch.batch_run_id`），所以重跑同一个批次不会重复提交：
  已有作业号的步骤在 ``submit_one_step`` 里直接返回，本模块连 ``submit`` 都不再走。
* **配额按作业计**：提交一条材料之前，先算「本批次在飞作业数 + 这条要提交的作业数」
  会不会超过上限（:func:`assayer.cli.batch.decide_submission`）。
  - 不够且 ``--wait``：轮询（复用 ``assayer status --poll`` 的三源判定/续算/写结果），
    腾出槽位再提交；
  - 不够且没有 ``--wait``：本条及后续登记为 ``deferred``（**不提交**），退出码 1；
    稍后重跑同一批次从断点继续。
  - 单条材料自己就超过配额：**等前批清零后整条提交**，清单与审计里记
    ``quota_overrun``——一条材料的作业是原子单位（下游依赖上游），拆成两次提交
    只会留下一个悬空的 DAG。
* **在飞只算本批次的运行**：历史运行留下的未终态记录（作业早就不在了、只是没人
  轮询）不该把新批次永久堵死；要按整台机器卡总量请调平台配置或 ``--max-parallel``。
* **提交完全复用 ``assayer submit``**：渲染、上传、提交标记、调度器依赖、CAS 跳过、
  机时配额、审计都在 ``run_submit(plan_path=...)`` 里，批次层不重写一份。

``on_error``：``continue``（默认）单条失败只记录、继续下一条；``stop`` 失败后不再
提交后续条目（**已提交的作业不撤回**，它们照常由各自的运行跑完）。

**排程只写一次**：``drive_entries`` 是"逐条：规划 → 查配额 → 提交"的唯一实现，
``run_batch_run`` 与 ``workflow run``（P4-04，分级筛选的每个阶段）都调它。
另写一份就会分叉——配额算术、重跑不重提、``on_error`` 处置这些坑都得再踩一遍。
"""

from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass, field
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
    QuotaDecision,
    batch_run_id,
    decide_submission,
    load_batch,
    manifest_document,
    plan_request,
    refuse_workflow_batch,
    resolve_budget,
)
from assayer.cli.commands.status import run_status
from assayer.cli.commands.submit import run_submit
from assayer.cli.common import InputError, write_plan_artifacts
from assayer.cli.context import AppContext
from assayer.config import batches_dir
from assayer.models.calc import Request
from assayer.models.plan import ExecutionPlan
from assayer.models.records import JobRecord
from assayer.models.state import TERMINAL_STATES, JobState

EXIT_OK = 0
EXIT_PARTIAL = 1
EXIT_USAGE = 2

#: "到终态但没成功"的作业状态集合。终态 ≠ 成功——P4 阶段审查 D2 就是"只看是否终态"
#: 把全部 FAILED 的批次重跑记成 ``completed`` 并 exit 0。
FAILED_STATES: frozenset[JobState] = TERMINAL_STATES - {JobState.SUCCEEDED}

#: 轮询连续失败多少轮就停下（断网/适配器坏了时不要无限等）
STALL_ROUNDS = 3


# ---------------------------------------------------------------------------
# 排程的输入与输出
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkItem:
    """一次要提交的「材料 + 请求」。

    ``run_id`` 不在这里：它由 ``batch_run_id(批次 id, 材料条目, 请求)`` 确定性算出，
    所以"重跑同一个批次/同一个阶段"必然落在同一个运行目录上（不重复提交的前提）。
    """

    entry: MaterialEntry
    request: Request


@dataclass
class DriveOutcome:
    """一次逐条驱动（规划 → 配额 → 提交）的结果。"""

    records: list[dict[str, Any]] = field(default_factory=list)
    run_ids: list[str] = field(default_factory=list)
    in_flight: int = 0
    overruns: list[dict[str, Any]] = field(default_factory=list)
    wait_rounds: int = 0


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def run_batch_run(
    context: AppContext,
    *,
    batch_path: str,
    console: Console,
    platform: str | None = None,
    max_parallel: int | None = None,
    on_error: str | None = None,
    yes: bool = False,
    dry_run: bool = False,
    force: bool = False,
    wait: bool = False,
    poll_interval: float = 60.0,
    max_wait: float | None = None,
    keep_duplicates: bool = False,
    manifest_path: str | None = None,
    json_output: bool = False,
) -> int:
    """按配额提交整批材料（逐条规划 → 查配额 → 提交），并写批次清单。"""
    if max_parallel is not None and max_parallel < 1:
        raise InputError(f"--max-parallel 必须是 ≥1 的整数，得到 {max_parallel}")
    if on_error is not None and on_error not in ON_ERROR_CHOICES:
        raise InputError(f"--on-error 只能是 {list(ON_ERROR_CHOICES)}，得到 {on_error!r}")
    if poll_interval < 0:
        raise InputError(f"--poll-interval 不能是负数，得到 {poll_interval}")
    if json_output and not yes and not dry_run:
        # stdout 要留给 JSON：非交互模式不能停下来等确认，也不该把提示混进管道
        raise InputError(
            "--json 需要同时给 --yes：提交前的确认是非交互模式给不出的"
            "（先不带 --json 跑一遍看清要提交什么，再加 --yes）"
        )
    if platform is not None:
        context.platform(platform)

    expansion = load_batch(batch_path, keep_duplicates=keep_duplicates)
    refuse_workflow_batch(expansion, command="batch run")
    pairs = expansion.requests(platform=platform)
    policy_on_error = on_error or expansion.policy.on_error

    bundle = _prepare(context, expansion, pairs, platform=platform, max_parallel=max_parallel)
    budget = bundle["budget"]

    target = (
        Path(manifest_path)
        if manifest_path
        else batches_dir(context.project_dir) / f"{expansion.batch_id}-run-{_stamp()}.json"
    )

    if not pairs:
        # 空批次是用法错误（材料来源没匹配、MP 查询筛空、全部去重…）。清单照样写，
        # 因为 failures 才是"为什么一条都没有"的唯一记录。
        manifest = _manifest(
            expansion,
            [],
            platform=platform,
            budget=budget,
            on_error=policy_on_error,
            extra_state={"in_flight": 0, "wait_rounds": 0, "dry_run": dry_run, "wait": wait},
        )
        _write_manifest(target, manifest)
        if json_output:
            console.print_json(json.dumps(manifest, ensure_ascii=False))
            return EXIT_USAGE
        _print_header(
            console,
            expansion,
            platform=platform,
            budget=budget,
            on_error=policy_on_error,
            dry_run=dry_run,
            wait=wait,
            count=0,
        )
        _print_skips_and_failures(console, expansion)
        console.print(
            "[bold red]这一批没有展开出任何材料[/bold red]：先修上面 failures 的每一条原因"
        )
        console.print(f"[dim]批次清单已写入 {target}[/dim]")
        return EXIT_USAGE

    if not dry_run and not yes:
        spec = context.platform(pairs[0][1].platform)
        if not Confirm.ask(
            f"确认向 {spec.connection.target} 提交 {len(pairs)} 条材料"
            f"（最多 {budget.max_jobs} 个作业并行，on_error={policy_on_error}）？",
            default=False,
        ):
            console.print("已取消（未提交任何作业）")
            return EXIT_PARTIAL

    if not json_output:
        _print_header(
            console,
            expansion,
            platform=platform,
            budget=budget,
            on_error=policy_on_error,
            dry_run=dry_run,
            wait=wait,
            count=len(pairs),
        )
        for note in budget.notes:
            console.print(f"[yellow]提示[/yellow]：{note}")

    drive = drive_entries(
        context,
        console,
        items=[WorkItem(entry=entry, request=request) for entry, request in pairs],
        batch_id=expansion.batch_id,
        platform_label=platform or expansion.platform,
        budget=budget,
        on_error=policy_on_error,
        dry_run=dry_run,
        force=force,
        wait=wait,
        poll_interval=poll_interval,
        max_wait=max_wait,
        quiet=json_output,
    )
    records = drive.records
    inflight = drive.in_flight
    overruns = drive.overruns
    wait_rounds = drive.wait_rounds

    if wait and not dry_run:
        # --wait 只保证"轮到槽位"，不保证"作业成功"：末了一轮轮询 + 按库刷新，
        # 让失败进清单与退出码（否则全 FAILED 的批次会以 exit 0 结束）。
        poll_runs(
            context,
            _quiet_console(),
            run_ids=[str(record.get("run_id", "")) for record in records],
            quiet=True,
        )
        _refresh_outcomes(context, records)
        inflight = inflight_jobs(context, [str(record.get("run_id", "")) for record in records])

    manifest = _manifest(
        expansion,
        records,
        platform=platform,
        budget=budget,
        on_error=policy_on_error,
        overruns=overruns,
        extra_state={
            "in_flight": inflight,
            "wait_rounds": wait_rounds,
            "dry_run": dry_run,
            "wait": wait,
        },
    )
    _write_manifest(target, manifest)
    context.store.append_audit(
        "batch_run",
        {
            "run_id": expansion.batch_id,
            "step_id": "-",
            "platform": manifest["platform"] or "-",
            "detail": (
                f"批次 {expansion.batch_id}：提交 {manifest['counts'].get('submitted', 0)} 条、"
                f"已在飞 {manifest['counts'].get('resumed', 0)} 条、"
                f"延迟 {manifest['counts'].get('deferred', 0)} 条、失败 "
                f"{manifest['counts']['failed']} 条（配额 {budget.max_jobs}/{budget.source}，"
                f"on_error={policy_on_error}，在飞 {inflight}）"
            ),
            "manifest": str(target),
            "counts": dict(manifest["counts"]),
            "quota": budget.as_dict(),
            "overruns": overruns,
        },
    )

    if json_output:
        console.print_json(json.dumps(manifest, ensure_ascii=False))
        return _run_exit_code(manifest, expansion)

    _print_records(console, records)
    _print_blocking(console, records)
    _print_skips_and_failures(console, expansion, records=records)
    _print_totals(console, manifest, budget, inflight=inflight, wait_rounds=wait_rounds)
    console.print(f"\n[dim]批次清单已写入 {target}[/dim]")
    return _run_exit_code(manifest, expansion)


# ---------------------------------------------------------------------------
# 主循环
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _DriveOptions:
    """``drive_entries`` 里逐条不变、原先平铺在 14 个参数中的那些参数。"""

    platform_label: str | None
    budget: JobBudget
    on_error: str
    dry_run: bool
    force: bool
    wait: bool
    poll_interval: float
    max_wait: float | None
    quiet: bool


@dataclass
class _DriveContext:
    """一次 ``drive_entries`` 调用的运行上下文：协作者 + 不变参数 + 可变记账。

    拆出来是为了让下面的私有步骤函数只收一个对象，而不是把 14 个参数一路下传；
    循环结束由 :func:`drive_entries` 汇总成 :class:`DriveOutcome`。
    """

    context: AppContext
    console: Console
    options: _DriveOptions
    run_ids: list[str]
    started: float
    in_flight: int
    records: list[dict[str, Any]] = field(default_factory=list)
    overruns: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str | None = None
    deferred_reason: str | None = None
    wait_rounds: int = 0


def drive_entries(
    context: AppContext,
    console: Console,
    *,
    items: list[WorkItem],
    batch_id: str,
    platform_label: str | None,
    budget: JobBudget,
    on_error: str,
    dry_run: bool,
    force: bool,
    wait: bool,
    poll_interval: float,
    max_wait: float | None,
    quiet: bool,
    started: float | None = None,
) -> DriveOutcome:
    """逐条：规划 → 查配额（必要时等）→ 提交。

    ``batch run`` 用一次（整批材料），``workflow run`` 每个阶段用一次——排程逻辑
    只此一份（见模块 docstring）。``started`` 给定时，``--max-wait`` 从那个时刻算起
    （工作流跨阶段共用一个等待预算），默认从现在算。

    公开签名与 :class:`DriveOutcome` 保持不变；参数收进 :class:`_DriveOptions`，
    逐条推进按职责拆成下面几个私有步骤函数（规划 / 重跑判定 / 配额 / 提交 / 失败记账）。
    """
    options = _DriveOptions(
        platform_label=platform_label,
        budget=budget,
        on_error=on_error,
        dry_run=dry_run,
        force=force,
        wait=wait,
        poll_interval=poll_interval,
        max_wait=max_wait,
        quiet=quiet,
    )
    run_ids = [batch_run_id(batch_id, item.entry, item.request) for item in items]
    in_flight = inflight_jobs(context, run_ids)
    started_at = time.monotonic() if started is None else started
    drive = _DriveContext(
        context=context,
        console=console,
        options=options,
        run_ids=run_ids,
        started=started_at,
        in_flight=in_flight,
    )

    for item, run_id in zip(items, run_ids, strict=True):
        _drive_one(drive, item, run_id)

    return DriveOutcome(
        records=drive.records,
        run_ids=run_ids,
        in_flight=drive.in_flight,
        overruns=drive.overruns,
        wait_rounds=drive.wait_rounds,
    )


def _drive_one(drive: _DriveContext, item: WorkItem, run_id: str) -> None:
    """推进一条材料：规划 → 重跑判定 → 配额 → 提交；任一步"到此为止"即记账返回。"""
    record = _base_record(item.entry, item.request, run_id)

    if drive.stop_reason is not None:
        record.update({"status": "skipped", "reason": "on_error_stop", "detail": drive.stop_reason})
        drive.records.append(record)
        return
    if drive.deferred_reason is not None:
        record.update({"status": "deferred", "reason": "quota", "detail": drive.deferred_reason})
        drive.records.append(record)
        return

    # ── 1) 规划（判据"批量材料展开为请求列表"之后的第一步，与 batch plan 同路径） ──
    planned = _plan_entry(drive, record, item.request, run_id)
    if planned is None:
        return
    plan, artifacts = planned

    if plan.blocking_diagnostics:
        _fail_entry(
            drive,
            record,
            status="blocked",
            reason="blocked",
            error=(
                f"计划有 {len(plan.blocking_diagnostics)} 条阻断性诊断，"
                "submit 会被拒绝（见 blocking_diagnostics）"
            ),
        )
        return

    needed = len(plan.steps)
    if drive.options.dry_run:
        _dry_run_entry(drive, record, artifacts)
        return

    # ── 2) 已经提交过？重跑同一批次不重复提交 ──
    if _reuse_existing_jobs(drive, record, plan, run_id):
        return

    # ── 3) 配额 ──
    if not _acquire_quota(drive, record, needed):
        return

    # ── 4) 提交（复用 assayer submit：渲染/上传/标记/依赖/审计都在那里） ──
    _submit_entry(drive, record, artifacts, run_id)


def _plan_entry(
    drive: _DriveContext, record: dict[str, Any], request: Request, run_id: str
) -> tuple[ExecutionPlan, dict[str, Path]] | None:
    """规划并写计划产物；失败记 ``plan_failed`` 并返回 ``None``。"""
    try:
        plan = plan_request(drive.context, request, force=drive.options.force, request_id=run_id)
        artifacts = write_plan_artifacts(plan, drive.context.runs(run_id))
    except Exception as exc:
        _fail_entry(drive, record, reason="plan_failed", error=f"{type(exc).__name__}: {exc}")
        return None
    _fill_plan_fields(record, plan, artifacts)
    return plan, artifacts


def _dry_run_entry(
    drive: _DriveContext, record: dict[str, Any], artifacts: dict[str, Path]
) -> None:
    """``--dry-run``：只渲染、不连远端；渲染失败仍按 ``on_error`` 决定是否停。"""
    code = run_submit(
        drive.context,
        console=_quiet_console() if drive.options.quiet else drive.console,
        plan_path=str(artifacts["plan"]),
        platform=None,
        yes=True,
        dry_run=True,
        force=drive.options.force,
    )
    record.update(
        {
            "status": "rendered" if code == 0 else "failed",
            "reason": "" if code == 0 else "render_failed",
            "detail": "已渲染，未连接远端（--dry-run）",
        }
    )
    if code != 0:
        record["error"] = f"assayer submit --dry-run 返回 {code}"
        drive.stop_reason = _maybe_stop(drive.options.on_error, record, drive.stop_reason)
    drive.records.append(record)


def _reuse_existing_jobs(
    drive: _DriveContext, record: dict[str, Any], plan: ExecutionPlan, run_id: str
) -> bool:
    """重跑同一批次不重复提交：已有作业就按状态记 ``resumed``/``completed``/``failed``。

    返回 ``True`` 表示本条已处理完（不再提交）。
    """
    existing = _existing_jobs(drive.context, run_id)
    resumed = _resume_status(existing, plan)
    if resumed is None:
        return False
    states = sorted({job.state.value for job in existing if job.state in FAILED_STATES})
    record.update(
        {
            "status": resumed,
            "remote_job_ids": _remote_ids(existing),
            "detail": (
                f"已全部终态（{len(existing)} 个作业），本次不重提"
                if resumed == "completed"
                else (
                    f"已全部终态但未成功（{', '.join(states)}），本次不重提；"
                    "修好原因后用 --force 重提或换批次"
                    if resumed == "failed"
                    else f"已有 {len(existing)} 个作业在跑，本次不重提"
                )
            ),
            "reason": "jobs_failed" if resumed == "failed" else "",
        }
    )
    if resumed == "failed":
        record["error"] = f"作业终态为 {', '.join(states)}，没有可用结果"
    drive.records.append(record)
    drive.in_flight = inflight_jobs(drive.context, drive.run_ids)
    record["in_flight_after"] = drive.in_flight
    return True


def _acquire_quota(drive: _DriveContext, record: dict[str, Any], needed: int) -> bool:
    """查配额；不够且 ``--wait`` 时轮询等槽位。返回 ``False`` 表示本条记了 ``deferred``。"""
    options = drive.options
    decision = decide_submission(options.budget, inflight=drive.in_flight, needed=needed)
    if not decision.allowed:
        if not options.wait:
            drive.deferred_reason = decision.detail
            record.update({"status": "deferred", "reason": "quota", "detail": decision.detail})
            drive.records.append(record)
            return False
        decision, drive.wait_rounds, gave_up = _wait_for_slot(
            drive.context,
            drive.console,
            budget=options.budget,
            run_ids=drive.run_ids,
            needed=needed,
            poll_interval=options.poll_interval,
            max_wait=options.max_wait,
            started=drive.started,
            quiet=options.quiet,
            rounds_so_far=drive.wait_rounds,
        )
        drive.in_flight = inflight_jobs(drive.context, drive.run_ids)
        if gave_up is not None:
            drive.deferred_reason = gave_up
            record.update({"status": "deferred", "reason": "quota", "detail": gave_up})
            drive.records.append(record)
            return False
    if decision.action == "drain":
        overrun = {
            "entry_id": record["entry_id"],
            "needed_jobs": needed,
            "max_jobs": options.budget.max_jobs,
            "detail": decision.detail,
        }
        drive.overruns.append(overrun)
        record["quota_overrun"] = decision.detail
        drive.context.store.append_audit(
            "batch_quota_overrun",
            {
                "run_id": record["run_id"],
                "step_id": "-",
                "platform": options.platform_label or "-",
                "detail": decision.detail,
                **overrun,
            },
        )
    record["quota"] = decision.detail
    return True


def _submit_entry(
    drive: _DriveContext, record: dict[str, Any], artifacts: dict[str, Path], run_id: str
) -> None:
    """复用 ``assayer submit`` 提交；失败记 ``submit_failed`` 并按 ``on_error`` 处置。"""
    try:
        code = run_submit(
            drive.context,
            console=_quiet_console() if drive.options.quiet else drive.console,
            plan_path=str(artifacts["plan"]),
            platform=None,
            yes=True,
            dry_run=False,
            force=drive.options.force,
        )
    except Exception as exc:
        _fail_entry(
            drive,
            record,
            reason="submit_failed",
            error=f"{type(exc).__name__}: {exc}",
            refresh_in_flight=True,
        )
        return
    if code != 0:
        _fail_entry(
            drive,
            record,
            reason="submit_failed",
            error=f"assayer submit 返回 {code}（未提交完这一条）",
            refresh_in_flight=True,
        )
        return

    jobs = _existing_jobs(drive.context, run_id)
    remote = _remote_ids(jobs)
    if remote:
        record.update(
            {
                "status": "submitted",
                "remote_job_ids": remote,
                "detail": f"提交 {len(remote)} 个作业",
            }
        )
    else:
        record.update(
            {"status": "cached", "detail": "全部作业命中 CAS，无需提交（--force 可强制重算）"}
        )
    drive.records.append(record)
    drive.in_flight = inflight_jobs(drive.context, drive.run_ids)
    record["in_flight_after"] = drive.in_flight
    if not drive.options.quiet:
        drive.console.print(
            f"  [green]已提交[/green] {record['entry_id']}："
            f"{record['detail']}　[dim]在飞 {drive.in_flight}/{drive.options.budget.max_jobs}[/dim]"
        )


def _fail_entry(
    drive: _DriveContext,
    record: dict[str, Any],
    *,
    reason: str,
    error: str,
    status: str = "failed",
    refresh_in_flight: bool = False,
) -> None:
    """一条失败的统一收尾：写字段 → 入清单 → 打日志 → 按 ``on_error`` 记停止原因。

    规划失败、计划阻断、提交异常、提交退出码非零原本是四段逐字复制
    （``update`` → ``append`` → ``_note_failure`` → ``_maybe_stop``）；
    ``refresh_in_flight`` 对应提交侧两条"失败后重新数在飞"的尾部。
    """
    record.update({"status": status, "reason": reason, "error": error})
    drive.records.append(record)
    _note_failure(drive.console, record, quiet=drive.options.quiet)
    drive.stop_reason = _maybe_stop(drive.options.on_error, record, drive.stop_reason)
    if refresh_in_flight:
        drive.in_flight = inflight_jobs(drive.context, drive.run_ids)


def _wait_for_slot(
    context: AppContext,
    console: Console,
    *,
    budget: JobBudget,
    run_ids: list[str],
    needed: int,
    poll_interval: float,
    max_wait: float | None,
    started: float,
    quiet: bool,
    rounds_so_far: int,
) -> tuple[QuotaDecision, int, str | None]:
    """轮询到腾出槽位；返回 ``(最后的决定, 累计轮数, 放弃原因或 None)``。

    **只等不猜**：轮询失败（断网/适配器坏）不推进任何状态，连续
    :data:`STALL_ROUNDS` 轮全失败就停下并如实报告，而不是在这里无限等下去。
    """
    inflight = inflight_jobs(context, run_ids)
    decision = decide_submission(budget, inflight=inflight, needed=needed)
    rounds = rounds_so_far
    failures = 0
    while not decision.allowed:
        if max_wait is not None and time.monotonic() - started >= max_wait:
            return (
                decision,
                rounds,
                (f"--max-wait {max_wait:g}s 用完：在飞 {inflight}，本条需 {needed}"),
            )
        time.sleep(poll_interval)
        rounds += 1
        errors, detail = poll_runs(context, console, run_ids=run_ids, quiet=quiet)
        inflight = inflight_jobs(context, run_ids)
        if not quiet:
            console.print(
                f"[dim]第 {rounds} 轮等待：在飞 {inflight}/{budget.max_jobs}"
                + (f"（{detail}）" if detail else "")
                + "[/dim]"
            )
        if errors:
            failures += 1
            if failures >= STALL_ROUNDS:
                return (
                    decision,
                    rounds,
                    (
                        f"连续 {failures} 轮轮询失败（{detail or '无详情'}）——不猜，先停下；"
                        "修好通道后重跑同一批次即可从断点继续"
                    ),
                )
        else:
            failures = 0
        decision = decide_submission(budget, inflight=inflight, needed=needed)
    return decision, rounds, None


def poll_runs(
    context: AppContext, console: Console, *, run_ids: list[str], quiet: bool = False
) -> tuple[int, str]:
    """对这些运行里**还有未终态作业**的跑一轮 ``assayer status --poll``。

    复用 ``status`` 而不是自己查队列：三源判定、断点续算、写结果/CAS、租约与崩溃
    接管都在那里，批次层再写一份只会分叉。
    """
    errors = 0
    details: list[str] = []
    buffer = io.StringIO()
    sink = Console(file=buffer, width=120, force_terminal=False)
    for run_id in run_ids:
        if not has_live_jobs(context, run_id):
            continue
        try:
            code = run_status(context, console=sink, run_id=run_id, poll=True)
        except Exception as exc:
            errors += 1
            details.append(f"{run_id}：{type(exc).__name__}: {exc}")
            continue
        if code != 0:
            errors += 1
            details.append(f"{run_id}：status 退出码 {code}")
    if errors and not quiet:
        for line in buffer.getvalue().strip().splitlines()[-8:]:
            console.print(f"[dim]{line}[/dim]")
    return errors, "；".join(details)


def drain_runs(
    context: AppContext,
    console: Console,
    *,
    run_ids: list[str],
    poll_interval: float,
    max_wait: float | None,
    started: float,
    quiet: bool = False,
) -> tuple[bool, int, str | None]:
    """把这些运行一轮轮轮询到**全部作业终态**；返回 ``(是否全部终态, 轮数, 放弃原因)``。

    与 :func:`drive_entries` 里的"等槽位"不同：那一个是"腾出配额就提交下一条"，
    本函数是"**等这一阶段真的跑完**"。分级筛选必须等——下一阶段的输入就是这一阶段的
    ``CONTCAR``，没跑完就没有可筛的东西。

    同样**只等不猜**：连续 :data:`STALL_ROUNDS` 轮轮询全失败就停下并如实报告，
    而不是把"读不到状态"当成"还在跑"耗到天荒地老。
    """
    if not any(has_live_jobs(context, run_id) for run_id in run_ids):
        return True, 0, None
    rounds = 0
    failures = 0
    detail = ""
    while True:
        if max_wait is not None and time.monotonic() - started >= max_wait:
            live = sum(1 for run_id in run_ids if has_live_jobs(context, run_id))
            return False, rounds, f"--max-wait {max_wait:g}s 用完：还有 {live} 个运行有未终态作业"
        time.sleep(poll_interval)
        rounds += 1
        errors, detail = poll_runs(context, console, run_ids=run_ids, quiet=quiet)
        if not any(has_live_jobs(context, run_id) for run_id in run_ids):
            return True, rounds, None
        if not quiet:
            live = sum(1 for run_id in run_ids if has_live_jobs(context, run_id))
            console.print(
                f"[dim]第 {rounds} 轮等待终态：{live} 个运行仍有在飞作业"
                + (f"（{detail}）" if detail else "")
                + "[/dim]"
            )
        if errors:
            failures += 1
            if failures >= STALL_ROUNDS:
                return (
                    False,
                    rounds,
                    (
                        f"连续 {failures} 轮轮询失败（{detail or '无详情'}）——不猜，先停下；"
                        "修好通道后重跑同一条命令即可从断点继续"
                    ),
                )
        else:
            failures = 0


# ---------------------------------------------------------------------------
# 状态查询
# ---------------------------------------------------------------------------


def inflight_jobs(context: AppContext, run_ids: list[str]) -> int:
    """本批次在飞作业数（已提交且未到终态）。**只数本批次自己的运行**。"""
    total = 0
    for run_id in dict.fromkeys(run_ids):
        for job in context.store.load_jobs(run_id):
            if job.state not in TERMINAL_STATES:
                total += 1
    return total


def _existing_jobs(context: AppContext, run_id: str) -> list[JobRecord]:
    try:
        return context.store.load_jobs(run_id)
    except Exception:  # 老库/空库：当作没有记录，交给 submit 路径去建
        return []


def has_live_jobs(context: AppContext, run_id: str) -> bool:
    return any(job.state not in TERMINAL_STATES for job in _existing_jobs(context, run_id))


def _resume_status(jobs: list[JobRecord], plan: ExecutionPlan) -> str | None:
    """``resumed`` / ``completed`` / ``failed`` / ``None``（需要提交）。

    ``completed`` 只表示"全部到终态**且都成功**"；有坏终态（FAILED/TIMEOUT/CANCELLED…）
    时返回 ``failed``，让清单与退出码如实反映"这批没算成"，而不是"已全部终态"。
    """
    if not jobs:
        return None
    by_step = {job.step_id: job for job in jobs}
    for step in plan.steps:
        job = by_step.get(step.id)
        if job is None or not job.remote_job_id:
            return None
    live = [
        by_step[step.id] for step in plan.steps if by_step[step.id].state not in TERMINAL_STATES
    ]
    if live:
        return "resumed"
    return (
        "failed"
        if any(by_step[step.id].state in FAILED_STATES for step in plan.steps)
        else "completed"
    )


def _remote_ids(jobs: list[JobRecord]) -> dict[str, str]:
    return {job.step_id: str(job.remote_job_id) for job in jobs if job.remote_job_id}


def _refresh_outcomes(context: AppContext, records: list[dict[str, Any]]) -> None:
    """``--wait`` 之后把"提交成功但作业失败"如实记进清单（P4 阶段审查 D2b）。

    只刷新状态仍是 ``submitted``/``resumed`` 的记录（``failed``/``blocked``/``deferred``
    已有更具体的原因，不动）。有坏终态就改成 ``failed``、原因 ``job_failed``——
    清单计数与退出码随即反映"这批没算成"，与 ``results`` 看板不再自相矛盾。
    """
    for record in records:
        if record.get("status") not in {"submitted", "resumed"}:
            continue
        jobs = _existing_jobs(context, str(record.get("run_id", "")))
        failed = [job for job in jobs if job.state in FAILED_STATES]
        if not failed:
            continue
        states = ", ".join(sorted({job.state.value for job in failed}))
        record.update(
            {
                "status": "failed",
                "reason": "job_failed",
                "detail": f"轮询结束时 {len(failed)} 个作业未成功：{states}",
                "error": f"作业终态为 {states}",
            }
        )


# ---------------------------------------------------------------------------
# 清单
# ---------------------------------------------------------------------------


def _prepare(
    context: AppContext,
    expansion: BatchExpansion,
    pairs: list[tuple[Any, Request]],
    *,
    platform: str | None,
    max_parallel: int | None,
) -> dict[str, Any]:
    """定配额（并提前校验平台名）。

    空批次（一条材料都没展开出来）不去解析配额：那时平台的候选者可能根本不存在，
    报"配额解析失败"会盖住真正的原因（failures 里每一条都有具体理由）。
    """
    spec = None
    if not pairs:
        budget = JobBudget(
            max_jobs=max(1, int(expansion.policy.max_parallel_jobs or 1)),
            source="unused",
            notes=("没有展开出材料，配额未使用",),
        )
        return {"budget": budget, "spec": spec}
    spec = context.platform(platform or pairs[0][1].platform)
    budget = resolve_budget(expansion.policy, platform_spec=spec, override=max_parallel)
    return {"budget": budget, "spec": spec}


def _manifest(
    expansion: BatchExpansion,
    records: list[dict[str, Any]],
    *,
    platform: str | None,
    budget: JobBudget,
    on_error: str,
    overruns: list[dict[str, Any]] | None = None,
    extra_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    overruns = overruns or []
    extra_state = extra_state or {}

    def _count(status: str) -> int:
        return sum(1 for record in records if record.get("status") == status)

    policy = {
        **expansion.policy.as_dict(),
        "enforced": True,
        "on_error_effective": on_error,
        "budget": budget.as_dict(),
        "note": (
            "并行配额与 on_error 由 batch run 执行；在飞作业数只统计本批次自己的运行"
            "（历史遗留的未终态记录不该把新批次永久堵死）"
        ),
    }
    extra = {
        "quota": {
            "budget": budget.as_dict(),
            "on_error": on_error,
            "wait": bool(extra_state.get("wait", False)),
            "wait_rounds": int(extra_state.get("wait_rounds", 0)),
            "overruns": overruns,
        },
        "state": {
            "in_flight": int(extra_state.get("in_flight", 0)),
            "dry_run": bool(extra_state.get("dry_run", False)),
        },
    }
    return manifest_document(
        expansion,
        records,
        command="batch run",
        platform=platform,
        policy=policy,
        counts_extra={
            "submitted": _count("submitted"),
            "resumed": _count("resumed"),
            "completed": _count("completed"),
            "cached": _count("cached"),
            "rendered": _count("rendered"),
            "deferred": _count("deferred"),
            "skipped_by_policy": _count("skipped"),
            "in_flight": int(extra_state.get("in_flight", 0)),
            "quota_overruns": len(overruns),
        },
        extra=extra,
    )


def _write_manifest(target: Path, manifest: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _run_exit_code(manifest: dict[str, Any], expansion: BatchExpansion) -> int:
    if not expansion.entries:
        return EXIT_USAGE
    counts = manifest["counts"]
    problems = (
        counts["failed"]
        + counts["blocked"]
        + counts["deferred"]
        + counts["skipped_by_policy"]
        # 展开失败（坏结构文件）也算部分成功：少了一条材料却 exit 0 会把脚本骗过去
        + int(counts.get("expansion_failures", 0))
    )
    return EXIT_PARTIAL if problems else EXIT_OK


# ---------------------------------------------------------------------------
# 记录
# ---------------------------------------------------------------------------


def _base_record(entry: Any, request: Request, run_id: str) -> dict[str, Any]:
    return {
        "entry_id": entry.entry_id,
        "formula": entry.formula,
        "num_sites": entry.num_sites,
        "fingerprint": entry.fingerprint,
        "source": entry.source,
        "source_path": entry.source_path,
        "request_fingerprint": request.request_fingerprint(),
        "run_id": run_id,
    }


def _fill_plan_fields(
    record: dict[str, Any], plan: ExecutionPlan, artifacts: dict[str, Path]
) -> None:
    record.update(
        {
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
        }
    )


def _maybe_stop(on_error: str, record: dict[str, Any], current: str | None) -> str | None:
    if current is not None or on_error != "stop":
        return current
    return f"{record['entry_id']} 失败（on_error=stop）"


# ---------------------------------------------------------------------------
# 展示
# ---------------------------------------------------------------------------


def _print_header(
    console: Console,
    expansion: BatchExpansion,
    *,
    platform: str | None,
    budget: JobBudget,
    on_error: str,
    dry_run: bool,
    wait: bool,
    count: int,
) -> None:
    flags = []
    if dry_run:
        flags.append("--dry-run（只渲染）")
    if wait:
        flags.append("--wait（配额满时轮询等槽位）")
    console.print(
        Panel(
            f"[bold]batch run[/bold]　批次 [cyan]{expansion.batch_id}[/cyan]\n"
            f"批量文件 {expansion.batch_file}　材料 {count} 条\n"
            f"平台 [cyan]{platform or expansion.platform or '（模板决定）'}[/cyan]　"
            f"配额 [bold]{budget.max_jobs}[/bold] 个作业并行（来源 {budget.source}）　"
            f"on_error={on_error}\n" + (f"选项 {'、'.join(flags)}" if flags else "选项 无"),
            title="assayer batch",
            border_style="cyan",
        )
    )
    for warning in expansion.warnings:
        console.print(f"[yellow]提示[/yellow]：{warning}")


def _print_records(console: Console, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    table = Table(title="逐条结果（单条失败按 on_error 处置，不中断整批）", show_lines=False)
    for column in ("材料", "状态", "作业", "core·h", "在飞后", "run_id", "说明"):
        table.add_column(column, overflow="fold")
    styles = {
        "submitted": "green",
        "resumed": "cyan",
        "completed": "green",
        "cached": "green",
        "rendered": "cyan",
        "failed": "red",
        "blocked": "red",
        "deferred": "yellow",
        "skipped": "yellow",
    }
    for record in records:
        status = str(record.get("status", "-"))
        table.add_row(
            record["entry_id"],
            f"[{styles.get(status, 'white')}]{status}[/{styles.get(status, 'white')}]",
            str(record.get("num_steps", "-")),
            f"{float(record.get('total_core_hours', 0.0)):.1f}" if record.get("num_steps") else "-",
            str(record.get("in_flight_after", "-")),
            record["run_id"],
            str(record.get("detail") or record.get("error") or "")[:60],
        )
    console.print(table)


def _print_blocking(console: Console, records: list[dict[str, Any]]) -> None:
    """阻断性诊断打出来：只报"阻断 1"而不给原因，等于让人去翻清单。"""
    for record in records:
        details = record.get("blocking_diagnostics") or []
        if not details:
            continue
        console.print(f"[bold red]阻断[/bold red] {record['entry_id']}：{len(details)} 条")
        for diagnostic in details[:5]:
            console.print(f"  • [red]{diagnostic['code']}[/red]：{diagnostic['message']}")
            if diagnostic.get("hint"):
                console.print(f"    [dim]建议：{diagnostic['hint']}[/dim]")
        if len(details) > 5:
            console.print(f"  … 其余 {len(details) - 5} 条见批次清单")


def _print_skips_and_failures(
    console: Console,
    expansion: BatchExpansion,
    *,
    records: list[dict[str, Any]] | None = None,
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
                f"[bold red]失败[/bold red] {record['entry_id']}"
                f"（{record.get('reason') or 'error'}）：{record.get('error', '')}"
            )
        elif record.get("status") in {"deferred", "skipped"}:
            console.print(
                f"[yellow]{'延迟' if record['status'] == 'deferred' else '跳过'}[/yellow] "
                f"{record['entry_id']}：{record.get('detail', '')}"
            )


def _print_totals(
    console: Console,
    manifest: dict[str, Any],
    budget: JobBudget,
    *,
    inflight: int,
    wait_rounds: int,
) -> None:
    counts = manifest["counts"]
    console.print(
        f"\n合计 {counts['entries']} 条材料：提交 {counts.get('submitted', 0)}、"
        f"已在飞 {counts.get('resumed', 0)}、已终态 {counts.get('completed', 0)}、"
        f"缓存命中 {counts.get('cached', 0)}、延迟 {counts.get('deferred', 0)}、"
        f"失败 {counts['failed']}、阻断 {counts['blocked']}、策略跳过 {counts.get('skipped_by_policy', 0)}"
    )
    console.print(
        f"作业 {counts['steps']} 个、{counts['total_core_hours']:.1f} core·h"
        + (
            f"（缓存命中可省 {counts['skipped_core_hours']:.1f} core·h）"
            if counts["skipped_core_hours"]
            else ""
        )
        + f"；当前在飞 {inflight}/{budget.max_jobs}"
        + (f"，等待 {wait_rounds} 轮" if wait_rounds else "")
    )
    if counts.get("deferred"):
        console.print(
            "[yellow]有延迟条目[/yellow]：重跑同一批次会从断点继续（已提交的作业不会重提）"
        )


def _note_failure(console: Console, record: dict[str, Any], *, quiet: bool) -> None:
    if quiet:
        return
    console.print(
        f"[bold red]{record.get('reason') or '失败'}[/bold red] {record['entry_id']}："
        f"{record.get('error', '')}"
    )


def _quiet_console() -> Console:
    return Console(file=io.StringIO(), width=120, force_terminal=False)


def _stamp() -> str:
    from datetime import datetime

    return datetime.now().strftime("%Y%m%dT%H%M%S")
