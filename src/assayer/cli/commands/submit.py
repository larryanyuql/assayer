"""``assayer submit`` —— 渲染 → 上传 → 提交（设计文档 §11）。

**全局判据 2**：本命令**必须消费一份已产出或当场产出的计划**，
不允许"直接拼远端命令"。保护措施有三层：

1. 没有 ``--plan`` 时先跑 :class:`~assayer.planner.plan.Planner`（绝不跳过规划）；
2. :func:`assayer.state.guards.require_planned` 拒绝带阻断性诊断的计划；
3. ``--dry-run`` 只渲染不连接远端，``--yes`` 之外一律先要求确认。

**全局判据 3/4** 在 ``status``/``fetch`` 里落地：提交只负责把作业送出去，
判定"算没算对"要靠三源交叉，非收敛结果不写结果库。

**P2-07 恢复闭环**：运行记录在**第一次上传之前**落库（崩溃后 ``status --all --poll``
才认得这个运行）；``--dry-run`` 不写任何状态；每次 ``sbatch`` 之前在远端目录写
提交标记（见 :mod:`assayer.cli.recovery`），让"远端有没有作业"这件事在崩溃后仍可判定。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.prompt import Confirm

from assayer.cli.common import (
    files_from_render_output,
    load_request,
    print_plan,
    render_step,
)
from assayer.cli.context import AppContext
from assayer.cli.recovery import confirmed, new_marker, write_marker
from assayer.models.plan import ExecutionPlan, PlanStep
from assayer.models.records import RunRecord, utc_now
from assayer.models.state import JobState
from assayer.planner.plan import Planner
from assayer.platforms.base import (
    OPTIONAL_PRODUCTS,
    PlatformError,
    staged_products,
    step_dir_name,
)
from assayer.state.guards import QuotaExceededError, require_planned, require_within_quota
from assayer.state.machine import JobStateMachine

#: 从"已规划"推进到"已排队"的本地状态序列（``submit_one_step`` 幂等补推进）。
_SUBMIT_CHAIN = (JobState.PLANNED, JobState.RENDERED, JobState.UPLOADED)


def run_submit(
    context: AppContext,
    *,
    console: Console,
    input_path: str | None = None,
    plan_path: str | None = None,
    platform: str | None = None,
    only: list[str] | None = None,
    yes: bool = False,
    dry_run: bool = False,
    force: bool = False,
) -> int:
    plan = _resolve_plan(
        context,
        input_path=input_path,
        plan_path=plan_path,
        platform=platform,
        console=console,
        force=force,
    )
    require_planned(plan, where="assayer submit")
    if force:
        console.print("[yellow]--force：忽略 CAS 命中判定，全部作业重新计算[/yellow]")
    spec = context.platform(plan.platform)
    adapter = context.platform_adapter(spec.name)
    engine = context.engine(spec.engine, platform=spec.name)

    chosen = _select_steps(plan, only)
    # P2-01：CAS 命中的作业默认跳过（幂等提交；--force 时全部保留）
    selected = _drop_cache_hits(context, plan, chosen, force=force, console=console)
    # P3-01 未决项 2：命中的上游如果**没有缓存产物**，下游脚本会等一个不存在的目录。
    # 这类上游要重新纳入本次提交（先判断再提交，不留半个 run）。
    if selected:
        selected = _restore_required_upstreams(context, plan, selected, console=console)
    skipped_count = len(chosen) - len(selected)
    if not selected:
        console.print(
            f"[bold green]全部 {len(chosen)} 个作业命中 CAS，无需提交任何作业[/bold green]；"
            "加 --force 可强制重算。"
        )
        return 0
    # P2-04：提交时再验一次配额（--plan 复用旧计划 / --only 子集 / 配额被调小都挡得住），
    # 超了就**在这里**停住——下面这行之后才会建目录、渲染、连远端。
    _check_submit_quota(context, plan, selected, spec, skipped_cached=skipped_count)

    run_dir = context.runs(plan.request_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    console.print(
        f"[bold]提交准备[/bold]：{len(selected)} 个作业 → 平台 [cyan]{spec.name}[/cyan]"
        f"（{adapter.scheduler}，{spec.connection.target}）"
        + (f"；另跳过 {skipped_count} 个 CAS 命中作业" if skipped_count else "")
    )

    # ── 渲染（本地，纯函数） ──
    for step in selected:
        output = render_step(engine, step)
        for diagnostic in output.diagnostics:
            style = "yellow" if diagnostic.severity.value == "warning" else "red"
            console.print(f"[{style}]{diagnostic.code}[/{style}]：{diagnostic.message}")
        files = files_from_render_output(output, step)
        local_step_dir = run_dir / _safe(step.id)
        local_step_dir.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            target = local_step_dir / name
            if isinstance(content, bytes):
                target.write_bytes(content)
            else:
                target.write_text(content, encoding="utf-8")
        console.print(
            f"  已渲染 [bold]{step.id}[/bold]：{', '.join(sorted(files))}"
            f" → [dim]{local_step_dir}[/dim]"
        )

    if dry_run:
        # P2-07：dry-run **不写状态库**。以前它会留下 PLANNED/RENDERED 而没有运行记录，
        # 让 `status --all --poll` 每次都报"运行记录缺失"、退出码 1，且永远修不好。
        console.print("\n[yellow]--dry-run：已渲染但未连接远端、未提交（也不写运行状态）[/yellow]")
        return 0

    if not yes and not Confirm.ask(
        f"确认向 {spec.connection.target} 提交 {len(selected)} 个作业？", default=False
    ):
        console.print("已取消（未提交任何作业）")
        return 1

    # ── 上传 + 提交 ──
    # P5-03：容器是"可复现"的锚点，提交前必须确认它真的在（运行时在、镜像在、哈希对得上）。
    # 探测失败就**拒绝提交**：一个起不来的容器比没提交更贵——它会让作业停在 QUEUED，
    # 让三源判定拿不到任何证据，还得人工去 reconcile。
    container_probe = adapter.probe_container()
    container_facts: dict[str, str] = {}
    if container_probe is not None:
        if not container_probe.ok:
            raise PlatformError(
                f"平台 {spec.name} 配了容器但不可用，拒绝提交：" + "；".join(container_probe.errors)
            )
        container_facts = container_probe.facts()
        console.print(
            f"  容器：[cyan]{container_facts.get('runtime')}[/cyan] "
            f"{container_facts.get('image')}"
            + (
                f"（{container_facts['digest']}）"
                if container_facts.get("digest")
                else "（[yellow]内容哈希取不到，溯源里不会有 digest[/yellow]）"
            )
        )
    # P2-07：运行记录先落库（在第一次上传之前）。崩溃若发生在任何一次 sbatch 之前/之间，
    # `status --all --poll` 仍然看得见这个运行并接管它留在 PLANNED/RENDERED/UPLOADED 的作业；
    # 不先写就会留下"作业有行、运行无行"的孤儿——那种孤儿连 takeover 都进不去。
    _save_run(context, plan, run_dir, remote_job_ids={}, container=container_facts)
    machine = JobStateMachine(plan.request_id, context.store, platform=spec.name)
    submitted: dict[str, str] = {}
    for step in selected:
        submitted[step.id] = submit_one_step(
            context,
            console,
            plan,
            step,
            spec=spec,
            adapter=adapter,
            engine=engine,
            machine=machine,
            force=force,
        )

    _save_run(context, plan, run_dir, remote_job_ids=submitted, container=container_facts)
    console.print(
        f"\n[bold]提交完成[/bold]：{len(selected)} 个作业"
        + (f"（另跳过 {skipped_count} 个 CAS 命中作业）" if skipped_count else "")
        + f"。用 [cyan]assayer status {plan.request_id}[/cyan] 查看进度"
    )
    return 0


# ---------------------------------------------------------------------------
# 单步提交（命令行与崩溃恢复共用）
# ---------------------------------------------------------------------------


def remote_dir_for(spec: Any, run_id: str, step: PlanStep) -> str:
    """作业的远端目录（与提交时一致；恢复路径靠它找到标记与断点）。

    **必须用 ``step.id`` 而不是 ``step.step_name``**：一个 DAG 里同名步骤很常见
    （``structure_optimization:relax_ions`` 与 ``formation_energy:relax_ions``），
    按 step_name 建目录会让两个作业**写同一个远端目录**——后提交的覆盖前一个的
    INCAR/POSCAR，下游拿到的是别人的 CONTCAR，而两边都"跑成功了"。
    2026-11-22 在 Al 的 P3-02 请求上真实撞到（两条 relax_ions 共用一个目录）。
    """
    return f"{spec.connection.remote_workdir.rstrip('/')}/{run_id}/{_safe(step.id)}"


def dependency_targets(
    plan: ExecutionPlan, step: PlanStep, machine: JobStateMachine
) -> tuple[dict[str, list[str]], list[str]]:
    """本步能钉住的调度器依赖：``({上游 step_id: [作业号]}, 钉不住的原因[])``。

    依赖只从 :func:`~assayer.platforms.base.staged_products` 来——那是"引擎**真的**
    会当输入读"的产物（CHGCAR/CONTCAR/WAVECAR）。只有确实要等上游产物的步骤才该
    串依赖，否则会把只是共用同一材料的作业也串成一串（白等）。

    **全有才钉**：任一上游没有作业号（``--only`` 只提交下游、上游 CAS 命中被跳过、
    跨 run 复用）就整体退回脚本内等待，并返回原因供审计。只钉一半会让"下游为什么
    提前放行"难以解释，而脚本内等待本来就是正确性闸门——退回它的代价只是占一个槽位，
    不是算错。

    作业号**每次提交时现取**（不缓存）：续算会让上游换号（P2-02），拿旧号钉依赖
    会让下游等一个永远不会结束的作业。
    """
    pairs = staged_products(step)
    if not pairs:
        return {}, []
    records = {job.step_id: job for job in machine.jobs()}
    pinned: dict[str, list[str]] = {}
    reasons: list[str] = []
    for pair in pairs:
        upstream = _upstream_step(plan, pair.upstream_step)
        if upstream is None:
            reasons.append(f"{pair.upstream_step}：计划里没有唯一的同名步骤，无法定位上游")
            continue
        if upstream.id == step.id:  # pragma: no cover - 防御：DAG 不该有自环
            continue
        record = records.get(upstream.id)
        job_id = str(record.remote_job_id).strip() if record and record.remote_job_id else ""
        if not job_id:
            reasons.append(f"{upstream.id}：没有远端作业号（未提交/CAS 命中/跨 run）")
            continue
        ids = pinned.setdefault(upstream.id, [])
        if job_id not in ids:
            ids.append(job_id)
    if reasons:
        return {}, list(dict.fromkeys(reasons))
    return pinned, []


def cached_products_for(
    step: PlanStep, plan: ExecutionPlan, cache: Any
) -> tuple[dict[str, bytes], list[tuple[str, str]], list[tuple[str, str]], list[str]]:
    """命中 CAS 的上游产物 → 本地文件（P3-01 未决项 2 的产物回放）。

    返回 ``(要随输入一起上传的字节, satisfied, skipped, problems)``：

    * ``satisfied``：已经在本作业目录里就位的 ``(上游步骤名, 产物名)``——脚本里
      这些 pair 不进等待循环（上游被跳过提交，远端根本没有它的目录，等下去只会超时）；
    * ``skipped``：可选项（``WAVECAR``）且缓存里没有——照常开跑，只是没有加速文件；
    * ``problems``：**必需**产物不可用（文件缺失，或 manifest 里没有哈希证据/
      哈希对不上——写盘被打断的半截 CHGCAR 就落在这里）——调用方 fail-closed
      （宁可让人补 ``fetch``，也不拿半截/未校验的 CHGCAR 去跑 ``ICHARG=11``）。

    只处理"上游 ``cache_hit``"的 pair：上游在本 run 里会被提交时，产物由作业脚本
    从远端目录拷，那是既有链路，不该在这里兜。
    """
    files: dict[str, bytes] = {}
    satisfied: list[tuple[str, str]] = []
    skipped: list[tuple[str, str]] = []
    problems: list[str] = []
    for pair in staged_products(step):
        upstream = _upstream_step(plan, pair.upstream_step)
        if upstream is None or upstream.id == step.id or not upstream.cache_hit:
            continue
        payload = cache.entry(upstream.cache_key).product_bytes(pair.product)
        if payload is None:
            if pair.product in OPTIONAL_PRODUCTS:
                skipped.append((pair.upstream_step, pair.product))
            else:
                problems.append(f"{upstream.id}:{pair.product}")
            continue
        files[pair.local_name] = payload
        satisfied.append((pair.upstream_step, pair.product))
    return files, satisfied, skipped, problems


def _restore_required_upstreams(
    context: AppContext, plan: ExecutionPlan, selected: list[PlanStep], *, console: Console
) -> list[PlanStep]:
    """CAS 命中但**必需产物不可用**时，把那个上游重新纳入本次提交（方案 C 回退）。

    为什么要有这一步：产物回放只在"CAS 里真有 CHGCAR/CONTCAR"时成立；老缓存条目
    （``put_outputs`` 接线之前写的）只有 ``result.json``。若照旧跳过上游，下游脚本
    等的是一个永远不存在的目录，最后以 ``STAGING_FAILED=timeout`` 收场——比直接
    重算更贵。所以这里提前判断，把上游加回来重算，并在审计里写清原因。

    "不可用"的判据完全交给 :meth:`~assayer.state.cache.CacheEntry.product_bytes`
    的 fail-closed 结果，包含三类：文件**缺失**；manifest 里**没有 sha256 记录**
    （旧条目、或写盘在"产物落盘 → 清单落盘"之间被打断的半截产物）；文件在但**哈希
    不符**（缓存被手改/半截覆盖）。记录为 ``skipped``（超上限没入库）同样不可用。
    只要不是"有哈希证据且校验通过"的产物，就不能让下游空等，也不能拿它去跑
    ``ICHARG=11``。

    只对**必需**产物触发；``WAVECAR`` 缺失不算（见 :data:`OPTIONAL_PRODUCTS`）。
    """
    chosen = {step.id: step for step in selected}
    console_notes: list[str] = []
    changed = True
    while changed:
        changed = False
        for step in list(chosen.values()):
            for pair in staged_products(step):
                upstream = _upstream_step(plan, pair.upstream_step)
                if upstream is None or upstream.id in chosen or upstream.id == step.id:
                    continue
                if not upstream.cache_hit or pair.product in OPTIONAL_PRODUCTS:
                    continue
                if context.cache.entry(upstream.cache_key).product_bytes(pair.product) is not None:
                    continue
                # 命中但没有产物 → 恢复提交（它自己可能也有前置，下一轮循环继续处理）
                chosen[upstream.id] = upstream
                upstream.cache_hit = False
                note = (
                    f"{upstream.id}：CAS 命中但 {pair.product} 不可用"
                    f"（缺失/无哈希证据/哈希不符；{step.id} 需要它）"
                    f"→ 重新提交该上游，而不是让下游空等"
                )
                console_notes.append(note)
                context.store.append_audit(
                    "product_replay_fallback",
                    {
                        "run_id": plan.request_id,
                        "step_id": upstream.id,
                        "detail": note,
                        "needed_by": step.id,
                        "product": pair.product,
                        "cache_key": upstream.cache_key,
                    },
                )
                changed = True
    for note in console_notes:
        console.print(f"[yellow]{note}[/yellow]")
    return [step for step in plan.steps if step.id in chosen]


def _upstream_step(plan: ExecutionPlan, directory: str) -> PlanStep | None:
    """按作业**目录名**找计划里的上游步骤。

    目录名与步骤一一对应（``step_dir_name(step.id)``），所以不需要"重名时不猜"——
    旧实现按裸步骤名找，两个配方都有 ``relax_ions`` 时会返回 ``None``，等于把
    产物回放**静默关掉**（多算一遍上游，或者拿不到 CHGCAR 直接失败）。
    """
    matches = [item for item in plan.steps if step_dir_name(item.id) == directory]
    if len(matches) > 1:  # pragma: no cover - 目录名由 unique 的 step.id 生成，撞不上
        raise ValueError(f"目录名 {directory!r} 对应多个步骤：{[m.id for m in matches]}")
    return matches[0] if matches else None


def submit_one_step(
    context: AppContext,
    console: Console,
    plan: ExecutionPlan,
    step: PlanStep,
    *,
    spec: Any,
    adapter: Any,
    engine: Any,
    machine: JobStateMachine,
    force: bool = False,
) -> str:
    """把一个作业从"已规划"推进到"已排队"（P2-07：幂等，可被恢复路径重放）。

    幂等性来自两处：状态转移只补缺失的边（``CREATED → PLANNED → RENDERED → UPLOADED``），
    远端上传覆盖同名文件；本地已有作业号时直接返回，不会二次 ``sbatch``。
    """
    record = machine.ensure_job(step.id, cache_key=step.cache_key)
    if record.remote_job_id:
        return str(record.remote_job_id)
    if record.state is JobState.CREATED:
        machine.transition(
            step.id,
            JobState.PLANNED,
            reason="计划已产出（含参数解析与资源估算）",
            evidence={"recipe": f"{step.recipe_id}@{step.recipe_version}", "stage": step.stage},
        )
    record = machine.record(step.id)
    if not record.cache_key:
        # cache_key 必须落进**记录字段**：status --poll 落库时要拿它写 CAS，
        # job.cache_key 为空会让缓存写入直接抛错。
        record.cache_key = step.cache_key
        context.store.upsert_job(record)

    files = dict(files_from_render_output(render_step(engine, step), step))
    remote_dir = remote_dir_for(spec, plan.request_id, step)
    script_name = adapter.submit_script_name
    # P3-01 未决项 2：上游命中 CAS 时，把它的产物（CONTCAR/CHGCAR）直接预置到本作业
    # 目录，并让脚本跳过对上游目录的等待。**必须在上传前**合并：FILES 里的 POSCAR
    # 要被上游 CONTCAR 覆盖（band 步的几何来自上游优化结果，不是规划期的输入结构）。
    replay_files, satisfied, skipped_optional, problems = cached_products_for(
        step, plan, context.cache
    )
    if problems:
        refused = (
            f"{step.id}：上游命中 CAS 但产物不可用（{', '.join(problems)}）；"
            "缺失/无哈希证据/哈希不符，拒绝按 ICHARG=11 回放（fail-closed）"
        )
        # 这是**明确失败**而不是带栈崩溃：先落失败记录与审计，再交给 CLI 的 _guard
        # 翻译成可读错误 + 稳定退出码 1。没有这两条留痕，事后只能看到"submit 出错"。
        context.store.record_failure(
            plan.request_id,
            step.id,
            refused,
            evidence={"products": list(problems), "cache_products": "unavailable"},
        )
        context.store.append_audit(
            "product_replay_rejected",
            {
                "run_id": plan.request_id,
                "step_id": step.id,
                "platform": spec.name,
                "detail": refused,
                "products": list(problems),
            },
        )
        raise PlatformError(
            f"{refused}；请先 `assayer fetch {plan.request_id}` 补齐该上游，或加 --force 重算整链"
        )
    files.update(replay_files)
    files[script_name] = adapter.render_submit_script(
        step, files=dict(files), satisfied=tuple(satisfied), skipped=tuple(skipped_optional)
    )
    if satisfied:
        context.store.append_audit(
            "product_replay",
            {
                "run_id": plan.request_id,
                "step_id": step.id,
                "platform": spec.name,
                "detail": "上游命中 CAS：产物已预置到作业目录，脚本不再等待上游目录",
                "products": [
                    {
                        "local_name": name,
                        "bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                    for name, payload in sorted(replay_files.items())
                ],
                "satisfied": [f"{upstream_step}:{product}" for upstream_step, product in satisfied],
                "skipped": [
                    f"{upstream_step}:{product}" for upstream_step, product in skipped_optional
                ],
            },
        )
    files[".assayer_request.json"] = json.dumps(
        {
            "step_id": step.id,
            "recipe": f"{step.recipe_id}@{step.recipe_version}",
            "cache_key": step.cache_key,
            "plan_fingerprint": plan.fingerprint,
            "material_fingerprint": plan.material_fingerprint,
            "resolved_parameters": {
                k: v for k, v in step.resolved_parameters.items() if k != "enmax"
            },
            "submitted_at": utc_now(),
        },
        ensure_ascii=False,
        indent=2,
    )
    if machine.record(step.id).state in (JobState.CREATED, JobState.PLANNED):
        machine.transition(
            step.id,
            JobState.RENDERED,
            reason="本地渲染完成（含物理校验）",
            evidence={"files": sorted(files)},
        )

    report = adapter.upload_files(remote_dir, files)
    if not report.verified:
        console.print(
            f"[yellow]{step.id}：上传完成但哈希校验未通过/未执行"
            f"（{'；'.join(report.diagnostics) or '远端缺少 sha256sum'}）[/yellow]"
        )
    if machine.record(step.id).state is not JobState.UPLOADED:
        machine.transition(
            step.id,
            JobState.UPLOADED,
            reason="上传完成",
            evidence={
                "remote_dir": remote_dir,
                "transfer": report.model_dump(mode="json"),
            },
        )
    # 远端目录必须写进**记录字段**（不只是 evidence）：status --poll 靠 job.remote_dir
    # 逐个探测心跳与拉 OUTCAR，只写 evidence 会让轮询拿不到目录。
    uploaded = machine.record(step.id)
    uploaded.remote_dir = remote_dir
    context.store.upsert_job(uploaded)
    if not force and context.cache.has(step.cache_key):
        console.print(f"[dim]{step.id}：CAS 已有收敛结果（cache_key 命中），仍然提交[/dim]")

    # P3-01 未决项 3：把"上游已提交"的关系交给调度器（SLURM 的 afterok），
    # 让下游在调度器里等，而不是已经占着槽位在脚本里 sleep。钉不上就退回脚本等待。
    depends_on: dict[str, list[str]] = {}
    if adapter.supports_dependencies:
        depends_on, unpinned = dependency_targets(plan, step, machine)
        if unpinned:
            context.store.append_audit(
                "dependency_unpinned",
                {
                    "run_id": plan.request_id,
                    "step_id": step.id,
                    "platform": spec.name,
                    "detail": "上游作业号不全，退回脚本内等待：" + "；".join(unpinned),
                    "reasons": unpinned,
                },
            )

    # P2-07：先写标记再 sbatch；拿到作业号后回填。崩溃落在两者之间时，
    # 恢复路径会看到"有标记、无作业号"并停手对账，而不是盲目重提。
    marker = new_marker(
        run_id=plan.request_id,
        step_id=step.id,
        action="submit",
        attempt=uploaded.attempt,
        plan_fingerprint=plan.fingerprint,
        depends_on=depends_on,
    )
    write_marker(adapter, remote_dir, marker)
    handle = adapter.submit(
        remote_dir,
        script_name,
        depends_on=[job_id for ids in depends_on.values() for job_id in ids] or None,
    )
    write_marker(adapter, remote_dir, confirmed(marker, str(handle.remote_job_id)))
    machine.transition(
        step.id,
        JobState.QUEUED,
        reason=f"已提交（{adapter.scheduler}）",
        remote_job_id=handle.remote_job_id,
        evidence={
            "remote_job_id": handle.remote_job_id,
            "submit_token": marker.token,
            **({"depends_on": depends_on} if depends_on else {}),
        },
    )
    context.store.append_audit(
        "submit",
        {
            "run_id": plan.request_id,
            "step_id": step.id,
            "platform": spec.name,
            "detail": f"远端作业 {handle.remote_job_id}",
            "state": JobState.QUEUED.value,
            "cache_key": step.cache_key,
            # 设计文档 §8.2：审计要能追到"哪个作业、拿什么参数指纹提交的"
            "plan_fingerprint": plan.fingerprint,
            "material_fingerprint": plan.material_fingerprint,
            "recipe": f"{step.recipe_id}@{step.recipe_version}",
            "scheduler": adapter.scheduler,
            "remote_job_id": handle.remote_job_id,
            "remote_dir": remote_dir,
            "submit_token": marker.token,
            # 依赖进审计：事后能回答"这个下游为什么在排队/为什么被放行"
            **({"depends_on": depends_on} if depends_on else {}),
        },
    )
    console.print(
        f"  [green]已提交[/green] {step.id} → 作业号 {handle.remote_job_id}"
        + (
            "（依赖上游 "
            + "、".join(f"{step_id}={','.join(ids)}" for step_id, ids in depends_on.items())
            + "）"
            if depends_on
            else ""
        )
    )
    return str(handle.remote_job_id)


# ---------------------------------------------------------------------------
# 内部
# ---------------------------------------------------------------------------


def _save_run(
    context: AppContext,
    plan: ExecutionPlan,
    run_dir: Path,
    *,
    remote_job_ids: dict[str, str],
    container: dict[str, str] | None = None,
) -> None:
    """落运行记录（幂等 upsert）。提交前先落一份，提交后再回填作业号。

    ``container`` 是提交时探测到的容器事实（运行时/镜像/内容哈希）。它落在
    ``runs.metadata`` 而不是结果里：一次 run 用哪个镜像是**运行级**事实，结果级的
    溯源由 :meth:`~assayer.state.store.JobStore.provenance_facts` 从这里补进去。
    """
    metadata: dict[str, Any] = {}
    if remote_job_ids:
        metadata.update({"remote_job_ids": dict(remote_job_ids), "submitted_at": utc_now()})
    if container:
        metadata["container"] = dict(container)
    context.store.save_run(
        RunRecord(
            run_id=plan.request_id,
            platform=plan.platform,
            material_fingerprint=plan.material_fingerprint,
            plan_fingerprint=plan.fingerprint,
            local_dir=str(run_dir),
            plan=json.loads(plan.model_dump_json()),
            metadata=metadata,
        )
    )


def _resolve_plan(
    context: AppContext,
    *,
    input_path: str | None,
    plan_path: str | None,
    platform: str | None,
    console: Console,
    force: bool = False,
) -> ExecutionPlan:
    """取得计划：优先 ``--plan``（复用已审查过的计划），否则当场规划。"""
    if plan_path:
        path = Path(plan_path)
        if not path.is_file():
            raise FileNotFoundError(f"--plan 指向的文件不存在：{path}")
        console.print(f"[dim]复用已产出的计划：{path}[/dim]")
        plan = ExecutionPlan.model_validate_json(path.read_text(encoding="utf-8"))
        if force:
            # 落盘的计划可能带着规划期的命中标记；--force 要在**本次提交**里作废它们
            _clear_cache_hits(plan)
        return plan
    if not input_path:
        raise ValueError("submit 需要输入文件，或用 --plan 指定已产出的 plan.json")
    request = load_request(input_path, platform=platform)
    spec = context.platform(request.platform)
    engine = context.engine(spec.engine, platform=spec.name)
    plan = Planner(
        context.registry,
        spec,
        engine,
        scoring=context.scoring,
        # CAS 查询以可调用对象注入：planner/ 不 import state/（依赖方向 §2.1）
        cache_lookup=context.cached_result,
    ).plan(request, use_cache=not force)
    print_plan(console, plan)
    return plan


def _clear_cache_hits(plan: ExecutionPlan) -> None:
    """``--force``：删掉计划里的缓存命中标记，让提交路径按"全部未命中"处理。"""
    for step in plan.steps:
        if step.cache_hit:
            step.cache_hit = False
            step.extra.pop("cache", None)
    plan.metadata.pop("cache", None)


def _drop_cache_hits(
    context: AppContext,
    plan: ExecutionPlan,
    chosen: list[PlanStep],
    *,
    force: bool,
    console: Console,
) -> list[PlanStep]:
    """剔除命中 CAS 的作业（P2-01 幂等提交；``--force`` 时原样保留）。

    规划期的命中在提交前**再验一次**：计划可能先落盘、后清缓存（``--plan`` 复用的
    路径尤其如此）。计划里的标记不能比 CAS 现状更可信——宁可重算，不可错用。
    """
    if force:
        return list(chosen)
    selected: list[PlanStep] = []
    for step in chosen:
        if not step.cache_hit:
            selected.append(step)
            continue
        if not context.cache.has(step.cache_key):
            step.cache_hit = False
            step.extra.pop("cache", None)
            console.print(
                f"[yellow]{step.id}：计划标记为缓存命中，但 CAS 已无该条目；回退为提交[/yellow]"
            )
            selected.append(step)
            continue
        cached = step.extra.get("cache") or {}
        energy = cached.get("energy_ev")
        detail = f"复用能量 {energy} eV" if energy is not None else "复用已有收敛结果"
        if cached.get("run_id"):
            detail += f"（来源 run {cached['run_id']}）"
        console.print(
            f"[green]{step.id}[/green]：CAS 命中，跳过提交（{detail}）；--force 可强制重算"
        )
        context.store.append_audit(
            "cache_hit_skip",
            {
                "run_id": plan.request_id,
                "step_id": step.id,
                "platform": plan.platform,
                "detail": f"CAS 命中，跳过提交（{detail}）",
                "cache_key": step.cache_key,
                "energy_ev": energy,
            },
        )
    return selected


def _check_submit_quota(
    context: AppContext,
    plan: ExecutionPlan,
    selected: list[PlanStep],
    spec: Any,
    *,
    skipped_cached: int = 0,
) -> None:
    """提交前的配额守卫（P2-04）：超了就落失败记录 + 审计，再抛给 CLI 统一处理。

    **不在超配额时假装提交**：抛异常发生在建运行目录、渲染、连远端之前，
    所以超配额不会留下半个运行目录、也不会往集群推任何文件。
    """
    executed = [step for step in selected if not step.cache_hit]
    total = round(sum(step.estimated_core_hours for step in executed), 4)
    limit = _quota_limit(spec, executed)
    try:
        require_within_quota(
            estimated_core_hours=total,
            limit=limit,
            where="assayer submit",
            platform=spec.name,
            skipped_cached=skipped_cached,
        )
    except QuotaExceededError as exc:
        step_id = executed[0].id if executed else "-"
        context.store.record_failure(plan.request_id, step_id, str(exc))
        context.store.append_audit(
            "quota_rejected",
            {
                "run_id": plan.request_id,
                "step_id": step_id,
                "platform": spec.name,
                "detail": str(exc),
                "plan_fingerprint": plan.fingerprint,
                "material_fingerprint": plan.material_fingerprint,
                "estimated_core_hours": total,
                "limit": limit,
                "steps": [step.id for step in executed],
            },
        )
        raise


def _quota_limit(spec: Any, steps: list[PlanStep]) -> float | None:
    """本次提交的配额上限：平台 ``max_cost_core_hours``，可被作业参数收紧（取更小）。

    口径与 :meth:`assayer.planner.plan.Planner._cost_guard` 一致：缓存的作业不提交，
    因此不参与机时求和（由调用方先过滤 ``cache_hit``）。
    """
    raw_limit = spec.resources.max_cost_core_hours
    limit: float | None = float(raw_limit) if raw_limit is not None else None
    for step in steps:
        override = step.resolved_parameters.get("max_cost_core_hours")
        if override:
            limit = min(limit, float(override)) if limit is not None else float(override)
    return limit


def _select_steps(plan: ExecutionPlan, only: list[str] | None) -> list[PlanStep]:
    if not only:
        return list(plan.steps)
    wanted = set(only)
    selected = [step for step in plan.steps if step.step_name in wanted or step.id in wanted]
    missing = wanted - {step.step_name for step in selected} - {step.id for step in selected}
    if missing:
        available = ", ".join(step.step_name for step in plan.steps)
        raise ValueError(f"--only 指定的作业不存在：{sorted(missing)}；可用：{available}")
    return selected


def _safe(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_." else "_" for char in value)
