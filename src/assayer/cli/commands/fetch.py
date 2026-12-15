"""``assayer fetch`` —— 拉回结果、落 CAS、解析出能量与力（设计文档 §11、§3.6）。

两步走，顺序不能反：

1. **拉回**：把远端结果文件拉到 ``<run_dir>/<step>/outputs/``（哈希校验，设计文档 §8.1）；
2. **解析 + 判定**：三源交叉判定（全局判据 3），**只有收敛才写结果库与 CAS**
   （全局判据 4）；未收敛只记失败原因与证据。

**产物清单与解析器都由引擎提供**（P5-01）：``engine.fetch_files()`` /
``fetch_step_files()`` / ``required_outputs()`` / ``cache_products()`` /
``parse()`` / ``convergence_evidence()``。以前这些是写在本模块里的 VASP 常量，
加一个引擎就得改 cli——那正是"插件位"要避免的事。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from assayer.analysis.band import analyze_band_structure
from assayer.analysis.dos import summarize_dos
from assayer.cli.common import read_heartbeat
from assayer.cli.context import AppContext
from assayer.engines.vasp.doscar import DoscarFormatError, parse_doscar, species_from_poscar
from assayer.engines.vasp.eigenval import (
    EigenvalFormatError,
    lattice_matrix_from_poscar,
    parse_efermi_from_outcar,
    parse_eigenval,
)
from assayer.engines.vasp.outputs import (
    CACHE_PRODUCTS,
    DEFAULT_FILES,
    STEP_OUTPUT_FILES,
)
from assayer.engines.vasp.parser import (
    describe_doscar_error,
    lorbit_for_doscar,
    parse_lorbit_from_outcar,
)
from assayer.models.state import SCHEDULER_TERMINAL_STATES, TERMINAL_STATES, JobState
from assayer.state.machine import IllegalTransitionError, JobStateMachine, resume_from_store
from assayer.state.store import ResultNotCacheableError

#: 兼容 re-export：产物清单的真源在 ``engines/vasp/outputs.py``（P5-01）。
#: 既有调用方（含测试）继续按 ``fetch.DEFAULT_FILES`` 等旧名引用。
__all__ = [
    "CACHE_PRODUCTS",
    "DEFAULT_FILES",
    "STEP_OUTPUT_FILES",
    "export_results",
    "run_fetch",
    "terminal_steps",
]

#: 允许 ``fetch`` 做三源判定的调度器状态（B-7）。
#:
#: 终态词表与 ``status`` 共用（``models.state.SCHEDULER_TERMINAL_STATES``）；
#: 额外收进 ``PREEMPTED``——被抢占的作业**已经不在跑**，输出是半截的，
#: 该做的是 ``apply_convergence`` 归到 SUSPENDED 走续算（P2-03），而不是
#: 拒绝判定。``PENDING``/``RUNNING``/``COMPLETING``/``SUSPENDED`` 这些非终态
#: 一律**拒绝判定**：作业还没算完就落终态 FAILED，远端结果就永远收不回来了。
FETCH_JUDGABLE_STATES: frozenset[str] = SCHEDULER_TERMINAL_STATES | {"PREEMPTED"}


def run_fetch(
    context: AppContext,
    *,
    console: Console,
    run_id: str | None = None,
    step: str | None = None,
    files: list[str] | None = None,
    force: bool = False,
) -> int:
    if not run_id:
        runs = context.store.list_runs(limit=1)
        if not runs:
            console.print("[yellow]还没有任何运行记录[/yellow]")
            return 1
        run_id = runs[0].run_id
    record = context.store.load_run(run_id)
    if record is None:
        console.print(f"[red]找不到运行 {run_id}[/red]")
        return 1

    machine = resume_from_store(context.store, run_id)
    jobs = machine.jobs()
    if step:
        jobs = [job for job in jobs if job.step_id == step or job.step_id.endswith(f":{step}")]
    if not jobs:
        console.print("[yellow]没有匹配的作业[/yellow]")
        return 1

    adapter = context.platform_adapter(record.platform)
    platform_spec = context.platform(record.platform)
    engine = context.engine(platform_spec.engine, platform=platform_spec.name)
    wanted = list(files or engine.fetch_files())
    console.print(
        f"从 [cyan]{adapter.spec.connection.target}[/cyan] 拉回 "
        f"{len(jobs)} 个作业的结果（引擎 {engine.name}；基础 {len(wanted)} 类文件）"
    )

    rows: list[tuple[str, str, str, str]] = []
    errors = 0
    for job in jobs:
        if job.state is JobState.CANCELLED:
            # 作业已被取消：没有结果可收回，三源判定也落不进终态（B-4 同族：
            # CANCELLED 是终态，apply_convergence 从它出发只有非法边）。
            # 直接跳过而不是每跑一次 fetch 就记一条"判定无法落库"的失败。
            console.print(f"[yellow]{job.step_id}：作业已取消（CANCELLED），跳过结果判定[/yellow]")
            rows.append((job.step_id, "（跳过）", "已取消", "取消终态：不判定、不收结果"))
            continue
        if not job.remote_dir:
            console.print(f"[yellow]{job.step_id}：没有远端目录记录，跳过[/yellow]")
            continue
        wanted_for_job = _files_for_job(engine, job.step_id, wanted, explicit=bool(files))
        local_dir = Path(record.local_dir or context.runs(run_id)) / _safe(job.step_id) / "outputs"
        try:
            report = _collect(adapter, job.remote_dir, wanted_for_job, local_dir)
        except Exception as exc:
            # P2-06：拉回过程中断网不能把命令打崩；留审计，下一次 fetch 再试
            detail = f"拉回失败（断网/远端异常）：{type(exc).__name__}: {exc}"
            context.store.append_audit(
                "fetch_failed",
                {
                    "run_id": run_id,
                    "step_id": job.step_id,
                    "platform": record.platform,
                    "detail": detail,
                },
            )
            console.print(f"[yellow]{job.step_id}：{detail}[/yellow]（可重跑 assayer fetch）")
            rows.append((job.step_id, "（失败）", "拉回失败", detail[:80]))
            errors += 1
            continue
        fetched = sorted(report.hashes)
        rows.append(
            (
                job.step_id,
                ", ".join(fetched) or "（无）",
                "校验通过" if report.verified else "未校验",
                "；".join(report.diagnostics)[:80],
            )
        )

        outputs = _load_outputs(local_dir, wanted_for_job)
        missing = [name for name in engine.required_outputs() if name not in outputs]
        if missing:
            # 缺解析必需文件时**不做判定**：宁可留一个明确的失败记录，
            # 也不能拿半个输出判"收敛"（全局判据 3 的精神）。
            reason = f"拉回的文件缺少解析必需项：{missing}"
            context.store.record_failure(
                run_id,
                job.step_id,
                reason,
                evidence={"local_dir": str(local_dir), "fetched": fetched},
            )
            console.print(f"[red]{job.step_id}：{reason}[/red]")
            rows.append((job.step_id, ", ".join(fetched) or "（无）", "缺文件", reason[:80]))
            continue
        scheduler_state, state_note = _scheduler_state_for(adapter, job)
        if not scheduler_state:
            # P2-07：不能再拿"上次轮询留下的证据"当默认值——没跑过 status 时它是空的，
            # 三源缺源会把**已收敛**的作业判成未收敛并落 FAILED（终态，退不回来）。
            # 现在改成：状态不明就不判定，记失败 + 审计，退出码 1，让人先补一次 --poll。
            reason = f"无法确认调度器状态：{state_note}"
            context.store.record_failure(
                run_id,
                job.step_id,
                reason,
                evidence={"fetched": fetched, "remote_job_id": job.remote_job_id},
            )
            context.store.append_audit(
                "fetch_state_unknown",
                {
                    "run_id": run_id,
                    "step_id": job.step_id,
                    "platform": record.platform,
                    "detail": reason,
                    "remote_job_id": job.remote_job_id,
                },
            )
            console.print(
                f"[red]{job.step_id}：{reason}[/red]（本次不判定；先跑 assayer status --poll）"
            )
            rows.append((job.step_id, ", ".join(fetched) or "（无）", "缺调度器状态", reason[:80]))
            errors += 1
            continue
        if scheduler_state.upper() not in FETCH_JUDGABLE_STATES:
            # B-7：调度器说作业**还没结束**（RUNNING/PENDING/…）——把它当三源
            # 证据只会得到 converged=False 并落 FAILED 终态，远端还在烧机、
            # 结果永远收不回来。与"状态不明"同一条纪律：拒绝判定、留失败
            # 记录与审计、退出码 1，状态一步不动。
            reason = (
                f"调度器状态 {scheduler_state}：作业尚未结束，拒绝判定（不落终态；"
                "等调度器给出终态后再跑 fetch）"
            )
            context.store.record_failure(
                run_id,
                job.step_id,
                reason,
                evidence={
                    "scheduler_state": scheduler_state,
                    "refused": "not_terminal",
                    "fetched": fetched,
                    "remote_job_id": job.remote_job_id,
                },
            )
            context.store.append_audit(
                "fetch_not_terminal",
                {
                    "run_id": run_id,
                    "step_id": job.step_id,
                    "platform": record.platform,
                    "detail": reason,
                    "remote_job_id": job.remote_job_id,
                    "scheduler_state": scheduler_state,
                },
            )
            console.print(f"[red]{job.step_id}：{reason}[/red]（本次不判定）")
            rows.append((job.step_id, ", ".join(fetched) or "（无）", "调度器非终态", reason[:80]))
            errors += 1
            continue
        payload = {**outputs, "scheduler_state": scheduler_state}
        convergence = engine.convergence_evidence(payload)
        result = engine.parse(
            payload,
            step_id=job.step_id,
            cache_key=job.cache_key or "",
        )
        result = result.model_copy(
            update={"step_id": job.step_id, "cache_key": job.cache_key or ""}
        )
        # 能带/DOS 步：把 EIGENVAL/DOSCAR 的结论并进 ParsedResult（带隙类型、
        # 带边、E_F 处态密度）。只存摘要，不把 MB 级数组写进 SQLite/CAS。
        # 这是 **VASP 特有**的增强（解析器读的是 EIGENVAL/DOSCAR 格式），所以按引擎
        # 分派：新的引擎要么提供自己的增强，要么就停在"能量/受力"这一层。
        result = _engine_result_enrichment(engine.name)(result, payload, job.step_id)

        # 先落结果/失败记录，**再**推进状态（B-7）：终态 SUCCEEDED 必须蕴含
        # "结果已写库"——否则崩在两步之间会留下没有结果的假成功（与 B-4 同一条
        # 纪律：终态结论要能被结果库/失败记录解释）。
        persisted = True
        if convergence.converged:
            persisted = _persist(
                context,
                machine,
                job.step_id,
                result,
                record.platform,
                job.remote_job_id,
                console,
                local_dir=local_dir,
                # P5-01：哪些文件能当缓存产物是**引擎**事实（QE 没有可回放的产物）
                cache_products=engine.cache_products(_step_name(job.step_id)),
            )
        else:
            context.store.record_failure(
                run_id,
                job.step_id,
                convergence.reason,
                evidence={
                    "convergence": convergence.model_dump(mode="json"),
                    "local_dir": str(local_dir),
                },
            )
            context.store.append_audit(
                "fetch_not_converged",
                {
                    "run_id": run_id,
                    "step_id": job.step_id,
                    "platform": record.platform,
                    "detail": convergence.reason,
                },
            )
            console.print(f"[red]{job.step_id} 未收敛[/red]：{convergence.reason}")
            if force:
                console.print(
                    "  [yellow]--force 只影响缓存命中判定，不能把未收敛结果写进结果库[/yellow]"
                )

        if not persisted:
            # 结果没落库（ResultNotCacheableError）：不推进终态，留待人工处理；
            # 推成 SUCCEEDED 就是"显示成功但没有结果"的假成功。
            errors += 1
            continue

        # 三源判定的**终态归因**由状态机统一裁决（B-7）：先把"这一次"的调度器
        # 状态写进证据（``apply_convergence`` 靠它把 TIMEOUT/NODE_FAIL/PREEMPTED
        # 归到 SUSPENDED 走续算），再让它从运行态合法地落 SUCCEEDED/FAILED/
        # SUSPENDED——不再绕过它直接 ``_safe_transition(FAILED)``。
        machine.merge_evidence(job.step_id, {"scheduler_state": scheduler_state})
        try:
            machine.apply_convergence(job.step_id, convergence, result=result)
        except IllegalTransitionError as exc:
            # 状态机拒绝落终态（如作业已停在别的终态）：**不吞**——落失败
            # 记录 + 审计 + 退出码 1，让"这次判定没法落库"看得见。
            detail = f"三源判定结论无法落库：{type(exc).__name__}: {exc}"
            context.store.record_failure(
                run_id,
                job.step_id,
                detail,
                evidence={
                    "convergence": convergence.model_dump(mode="json"),
                    "scheduler_state": scheduler_state,
                },
            )
            context.store.append_audit(
                "fetch_transition_rejected",
                {
                    "run_id": run_id,
                    "step_id": job.step_id,
                    "platform": record.platform,
                    "detail": detail,
                    "remote_job_id": job.remote_job_id,
                },
            )
            console.print(f"[red]{job.step_id}：{detail}[/red]")
            rows.append((job.step_id, ", ".join(fetched) or "（无）", "判定未落库", detail[:80]))
            errors += 1

    table = Table(title="拉回结果")
    for column in ("作业", "文件", "哈希校验", "说明"):
        table.add_column(column, overflow="fold")
    for row in rows:
        table.add_row(*row)
    console.print(table)
    if errors:
        console.print(f"[yellow]{errors} 个作业拉回失败[/yellow]（见上；可重跑 assayer fetch）")
        return 1
    return 0


def _collect(adapter, remote_dir: str, files: list[str], local_dir: Path):
    return adapter.collect_outputs(remote_dir, files, str(local_dir))


def _scheduler_state_for(adapter: Any, job: Any) -> tuple[str, str]:
    """取"这一次"的调度器状态（P2-07）；返回 ``(状态, 拿不到的原因)``。

    优先级：现查（``squeue``/``sacct``）→ 无调度器平台读心跳 →
    （**只有真调度器平台**才）退回上次轮询留下的证据。
    三者都没有时返回空串，调用方**必须拒绝判定**——把"缺证据"当成"未收敛"是错的。

    为什么无调度器平台不能退回"上次的证据"：那边的 ``query()`` 永远只会说
    ``UNKNOWN``（作业状态在各自的作业目录里，平台级查询看不见），所以那条证据
    是"零信息量但非空"的字符串，正好骗过调用方的空串闸门。
    """
    if job.remote_job_id:
        try:
            states = adapter.query([str(job.remote_job_id)])
        except Exception as exc:  # 查询断网：状态不明，但不要落终态
            return "", f"查询调度器失败（{type(exc).__name__}: {exc}）"
        raw = states.get(str(job.remote_job_id))
        value = str(getattr(raw, "value", raw) or "")
        if value and value.upper() != "UNKNOWN":
            return value, ""
    if adapter.scheduler in {"local", "none", ""} and job.remote_dir:
        heartbeat, note = read_heartbeat(adapter, str(job.remote_dir))
        if heartbeat:
            # 与 status --poll 同口径：心跳里有 POTCAR_MISSING 是环境问题，不是"算失败"
            return ("FAILED" if "POTCAR_MISSING" in heartbeat else "COMPLETED"), ""
        # 心跳里没有 ``EXIT_CODE=`` = **作业还在跑**（脚本一开头就写了 STARTED_AT）。
        # ⚠️ 这里**绝不能**退回"上次轮询留下的证据"：无调度器平台的 ``query()`` 只会说
        # ``UNKNOWN``，那个字符串没有任何信息量，可它非空、能骗过调用方的
        # `if not scheduler_state` 闸门，于是"还在跑"会被判成"未通过三源判定"
        # 并落 FAILED（终态，退不回来）。2026-12-04 真实撞到：4 分钟的 vc-relax
        # 在跑到第 6 分钟时被一次 ``fetch`` 判死。
        return "", note
    recorded = str((job.evidence or {}).get("scheduler_state") or "")
    if recorded:
        return recorded, ""
    return "", "调度器没有给出状态，也没有上次轮询的证据"


def _load_outputs(local_dir: Path, wanted: list[str]) -> dict[str, str]:
    payload: dict[str, str] = {}
    for name in wanted:
        path = local_dir / Path(name).name
        if path.is_file():
            payload[name] = path.read_text(encoding="utf-8", errors="replace")
    return payload


def _files_for_job(engine: Any, step_id: str, base: list[str], *, explicit: bool) -> list[str]:
    """按步骤名给单个作业补上该步的产物（``--files`` 显式指定时原样使用）。"""
    if explicit:
        return list(base)
    extras = engine.fetch_step_files(_step_name(step_id))
    return list(dict.fromkeys([*base, *extras]))


def _step_name(step_id: str) -> str:
    """``Si/structure_optimization:band`` → ``band``。"""
    return step_id.rsplit(":", 1)[-1].rsplit("/", 1)[-1]


def _without_enrichment(result, outputs: dict[str, str], step_id: str = ""):
    del outputs, step_id
    return result


def _with_electronic_structure(result, outputs: dict[str, str], step_id: str = ""):
    """把 EIGENVAL/DOSCAR 的结论并进 ``ParsedResult``（带隙、带边、E_F 处 DOS）。

    解析失败**不**推翻收敛判定（三源判定已经做过），只在 ``properties`` 里留
    ``*_error``：一份写坏的 EIGENVAL 是"结果不完整"，不是"作业没算对"。
    """
    del step_id
    properties = dict(result.properties)
    updates: dict[str, object] = {}

    eigenval = outputs.get("EIGENVAL")
    if isinstance(eigenval, str) and eigenval.strip():
        try:
            bands = parse_eigenval(
                eigenval,
                efermi=parse_efermi_from_outcar(outputs.get("OUTCAR")),
                lattice=lattice_matrix_from_poscar(outputs.get("CONTCAR")),
            )
            gap = analyze_band_structure(bands)
        except (EigenvalFormatError, ValueError) as exc:
            properties["electronic_structure_error"] = str(exc)
        else:
            updates["band_gap_ev"] = gap.gap_ev
            updates["band_gap_type"] = gap.gap_type
            properties["electronic_structure"] = {
                "source": "eigenval_band",
                "gap_ev": gap.gap_ev,
                "gap_type": gap.gap_type,
                "is_metal": gap.is_metal,
                "vbm_ev": gap.vbm_ev,
                "cbm_ev": gap.cbm_ev,
                "vbm_kpoint_index": gap.vbm_kpoint_index,
                "cbm_kpoint_index": gap.cbm_kpoint_index,
                "direct_gap_ev": gap.direct_gap_ev,
                "spin": gap.spin,
                "n_kpoints": bands.n_kpoints,
                "n_bands": bands.n_bands,
                "n_electrons": bands.n_electrons,
                "efermi": bands.efermi,
                "distance_unit": bands.distance_unit,
                "kpoint_sampling": gap.kpoint_sampling,
                "diagnostics": gap.diagnostics,
            }

    doscar = outputs.get("DOSCAR")
    if isinstance(doscar, str) and doscar.strip():
        # LORBIT 是 DOSCAR 投影列含义的唯一文件证据（DOSCAR 自己不写）：
        # fetch 默认会拉回 OUTCAR，所以从这里取；只有 4 列二义性才真的依赖它。
        lorbit_echo = parse_lorbit_from_outcar(outputs.get("OUTCAR"))
        lorbit = lorbit_for_doscar(lorbit_echo)
        try:
            dos = parse_doscar(
                doscar,
                species=species_from_poscar(outputs.get("CONTCAR")),
                lorbit=lorbit,
            )
        except DoscarFormatError as exc:
            properties["dos_error"] = describe_doscar_error(exc, lorbit_echo)
        else:
            properties["dos"] = summarize_dos(dos)

    if not updates and properties == result.properties:
        return result
    return result.model_copy(update={"properties": properties, **updates})


#: 引擎名 → 结果增强函数。**查表，不写 if 链**（P5-04）：表里没有的引擎就是
#: "不增强"，加第三引擎不用改本文件。
#:
#: 为什么这件事不能放进引擎适配器：增强读的是 **EIGENVAL/DOSCAR 的格式**并调用
#: ``analysis/``（带隙/态密度）。``engines/`` 不得 import ``analysis/``
#: （设计文档 §2.1），而 ``cli/`` 是唯一的组合根——"哪个引擎的结果能再被压成
#: 带隙/DOS 摘要"只能在这里说，且只以**一个登记项**的形式说。
_RESULT_ENRICHERS: dict[str, Any] = {"vasp": _with_electronic_structure}


def _engine_result_enrichment(engine_name: str):
    """引擎 → 结果增强函数（默认只做"什么都不加"）。"""
    return _RESULT_ENRICHERS.get(engine_name, _without_enrichment)


#: 缓存进 CAS ``outputs/`` 的产物的**默认值**（P3-01 未决项 2）：真源是各引擎的
#: ``EngineAdapter.cache_products()``（VASP 那份在 ``engines/vasp/outputs.py``，本模块
#: 已 re-export 同名的 ``CACHE_PRODUCTS``）。WAVECAR 不在任何一份清单里：它是 GB 级的
#: 可选加速项（``LWAVE=false`` 时根本没有）。


def _persist(
    context: AppContext,
    machine: JobStateMachine,
    step_id: str,
    result,
    platform: str,
    remote_job_id: str | None,
    console: Console,
    *,
    local_dir: Path | None = None,
    cache_products: tuple[str, ...] = (),
) -> bool:
    """写结果库 + CAS（两者都只在收敛时写）；返回结果是否真的落库。

    返回值给调用方决定"要不要推进终态"：``write_parsed_result`` 拒收
    （``ResultNotCacheableError``）时**不能**落 SUCCEEDED，否则结果库里没有
    这条结果、状态却是成功——正是 B-4 要消灭的"假成功"。
    """
    try:
        context.store.write_parsed_result(machine.run_id, result)
    except ResultNotCacheableError as exc:
        context.store.record_failure(machine.run_id, step_id, str(exc))
        console.print(f"[red]{step_id}：{exc}[/red]")
        return False
    context.cache.put_result(
        result.cache_key,
        result,
        provenance={
            "run_id": machine.run_id,
            "step_id": step_id,
            "platform": platform,
            "remote_job_id": remote_job_id,
            "result": result.model_dump(mode="json"),
        },
    )
    if local_dir is not None and cache_products:
        _cache_products(
            context,
            machine.run_id,
            step_id,
            result.cache_key,
            local_dir,
            console,
            product_names=cache_products,
        )
    electronic = (result.properties or {}).get("electronic_structure") or {}
    parts: list[str] = []
    if result.energy_ev is not None:
        parts.append(f"能量 {result.energy_ev} eV")
    if result.max_force_ev_per_ang is not None:
        parts.append(f"最大受力 {result.max_force_ev_per_ang} eV/Å")
    if electronic:
        if electronic.get("is_metal"):
            parts.append("金属（无带隙）")
        elif electronic.get("gap_type"):
            kind = "直接" if electronic["gap_type"] == "direct" else "间接"
            parts.append(f"{kind}带隙 {electronic.get('gap_ev'):.4f} eV")
    if (result.properties or {}).get("dos"):
        parts.append("已记录 DOS 摘要")
    if result.walltime_seconds is not None:
        parts.append(f"机时 {result.walltime_seconds:.0f}s")
    console.print(f"  [green]{step_id}[/green]：" + "，".join(parts or ["已写结果库"]))
    return True


def _cache_products(
    context: AppContext,
    run_id: str,
    step_id: str,
    cache_key: str,
    local_dir: Path,
    console: Console,
    *,
    product_names: tuple[str, ...] = CACHE_PRODUCTS,
) -> None:
    """把引擎声明的缓存产物（VASP：CONTCAR/CHGCAR）写进 CAS ``outputs/``（P3-01 未决项 2）。

    **失败不阻断结果入库**：产物只是"下次能不能复用"，而结果已经收敛、已经写库。
    但失败必须留审计与提示——否则下次 CAS 命中时会冒出一个"上游命中却说缺产物"的
    怪现象，没人能追到原因。

    按**字节**读（不经过 ``_load_outputs`` 的文本解码）：CHGCAR 是纯 ASCII，但重写
    一遍纯属自找编码风险；文件大小天生就是哈希的输入。
    """
    files: dict[str, bytes] = {}
    for name in product_names:
        path = local_dir / name
        try:
            if path.is_file() and path.stat().st_size > 0:
                files[name] = path.read_bytes()
        except OSError as exc:  # pragma: no cover - 磁盘满/权限这类环境故障
            context.store.append_audit(
                "cache_products_failed",
                {
                    "run_id": run_id,
                    "step_id": step_id,
                    "detail": f"读 {name} 失败：{type(exc).__name__}: {exc}",
                },
            )
            console.print(f"[yellow]{step_id}：产物 {name} 未能入缓存（{exc}）[/yellow]")
            return
    if not files:
        return
    try:
        manifest = context.cache.merge_outputs(cache_key, files)
    except OSError as exc:  # pragma: no cover - 同上
        context.store.append_audit(
            "cache_products_failed",
            {
                "run_id": run_id,
                "step_id": step_id,
                "detail": f"写缓存失败：{type(exc).__name__}: {exc}",
            },
        )
        console.print(f"[yellow]{step_id}：产物未能入缓存（{exc}）[/yellow]")
        return
    stored = {name: entry for name, entry in manifest.items() if entry.get("sha256")}
    skipped = {name: entry for name, entry in manifest.items() if entry.get("skipped")}
    context.store.append_audit(
        "cache_products",
        {
            "run_id": run_id,
            "step_id": step_id,
            "cache_key": cache_key,
            "products": stored,
            "skipped": skipped,
        },
    )
    if skipped:
        console.print(
            f"  [yellow]{step_id}[/yellow]：产物超过缓存上限未入库（{', '.join(skipped)}），"
            "下次该上游命中 CAS 时会自动重算它而不是回放产物"
        )


def _safe(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_." else "_" for char in value)


def export_results(context: AppContext, run_id: str | None = None) -> str:
    """结构化导出（含 provenance）——``assayer export`` 的单运行旧入口。

    P4-03 起真正的实现在 :func:`assayer.cli.commands.summary.export_document`：
    单运行只是"作用域"的一种，跨运行/整批导出与看板共用同一份采集，
    免得两处各自拼 payload 而口径分叉。
    """
    from assayer.cli.commands.summary import export_document

    return export_document(context, run_id=run_id)


def terminal_steps(context: AppContext, run_id: str) -> list[str]:
    """已终态的作业（``fetch`` 只对终态作业有意义，但 P0 允许强制拉回）。"""
    return [
        record.step_id
        for record in context.store.load_jobs(run_id)
        if record.state in TERMINAL_STATES
    ]
