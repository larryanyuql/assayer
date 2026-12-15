"""结果汇总与看板（P4-03）。

数据**全部来自 SQLite**（``runs`` / ``job_state`` / ``results`` / ``failures``），
不连接任何远端。看板回答三个问题：这批材料算完了吗、算出了什么、能不能复现。

两个入口共用一套采集（:func:`collect`）：

* ``assayer results``——人看的看板（运行表 + 结果表 + 失败表 + 合计）；
* ``assayer export``——机器用的导出（``--format json|csv``，一个文档含 provenance）。

"汇总"是一次**查询**，不是新表：结果库已经是 SQLite 里的唯一真源，再存一份汇总表
只会长出两个真源（谁先更新？），看板与导出都在同一份数据上算，口径自然一致。

``provenance`` 的两半在这里合并：解析器只填它在 VASP 输出里读得到的事实（版本/赝势哈希/
起止时间），配方与版本、解析后参数、平台、远端作业号、材料指纹来自
:meth:`~assayer.state.store.JobStore.provenance_facts`。写库时（P4-03 起）已经补过，
这里再补一次是为了**本次改动之前落库的旧记录**——老库的看板同样要能指向复现路径。
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from assayer import __version__
from assayer.cli.common import InputError
from assayer.cli.context import AppContext
from assayer.models.records import JobRecord, RunRecord, utc_now
from assayer.models.state import TERMINAL_STATES, JobState
from assayer.state.store import merge_provenance, missing_provenance

#: 汇总文档的 schema（``assayer export --format json`` 的顶层标识）
SUMMARY_SCHEMA = "assayer.summary/1"
#: 批次清单的 schema（``batch plan`` / ``batch run`` 写出，这里只读）
BATCH_SCHEMA = "assayer.batch.manifest/1"

#: 不算"ok"的终态：看板按它们标出"有失败"
BAD_STATES = frozenset(
    {
        JobState.FAILED,
        JobState.VALIDATION_FAILED,
        JobState.UPLOAD_FAILED,
        JobState.QUEUE_TIMEOUT,
        JobState.TIMEOUT,
    }
)


@dataclass(slots=True)
class ResultRow:
    """一条结果（= 一个作业的一次结果库记录）。"""

    run_id: str
    material: str
    step_id: str
    state: str
    recipe_id: str
    recipe_version: str
    engine: str
    engine_version: str
    energy_ev: float | None
    band_gap_ev: float | None
    max_force_ev_per_ang: float | None
    walltime_seconds: float | None
    core_hours: float | None
    platform: str | None
    remote_job_id: str | None
    cache_key: str
    recorded_at: str
    provenance: dict[str, Any]
    provenance_missing: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "material": self.material,
            "step_id": self.step_id,
            "state": self.state,
            "recipe_id": self.recipe_id,
            "recipe_version": self.recipe_version,
            "engine": self.engine,
            "engine_version": self.engine_version,
            "energy_ev": self.energy_ev,
            "band_gap_ev": self.band_gap_ev,
            "max_force_ev_per_ang": self.max_force_ev_per_ang,
            "walltime_seconds": self.walltime_seconds,
            "core_hours": self.core_hours,
            "platform": self.platform,
            "remote_job_id": self.remote_job_id,
            "cache_key": self.cache_key,
            "recorded_at": self.recorded_at,
            "provenance": self.provenance,
            "provenance_missing": list(self.provenance_missing),
        }


@dataclass(slots=True)
class RunSummary:
    """一个运行在看板上的那一行（结果 + 作业状态 + 机时）。"""

    run_id: str
    material: str
    platform: str
    created_at: str
    plan_fingerprint: str
    jobs: int
    states: dict[str, int]
    results: int
    failures: int
    core_hours: float
    walltime_seconds: float
    status: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "material": self.material,
            "platform": self.platform,
            "created_at": self.created_at,
            "plan_fingerprint": self.plan_fingerprint,
            "jobs": self.jobs,
            "states": dict(self.states),
            "results": self.results,
            "failures": self.failures,
            "core_hours": round(self.core_hours, 4),
            "walltime_seconds": round(self.walltime_seconds, 4),
            "status": self.status,
        }


@dataclass(slots=True)
class Summary:
    scope: dict[str, Any]
    runs: list[RunSummary] = field(default_factory=list)
    rows: list[ResultRow] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)
    jobs: list[JobRecord] = field(default_factory=list)
    #: 批次清单里有 run_id 但库里没有运行记录的材料（规划过、还没提交）
    pending: list[dict[str, Any]] = field(default_factory=list)
    #: 批次清单里被展开期跳过的材料（指纹重复等），与结果无关但影响"为什么少一条"
    skipped: list[dict[str, Any]] = field(default_factory=list)
    batch: dict[str, Any] | None = None

    def counts(self) -> dict[str, Any]:
        complete = [row for row in self.rows if not row.provenance_missing]
        states: dict[str, int] = {}
        for job in self.jobs:
            states[job.state.value] = states.get(job.state.value, 0) + 1
        return {
            "runs": len(self.runs),
            "results": len(self.rows),
            "failures": len(self.failures),
            "jobs": len(self.jobs),
            "states": dict(sorted(states.items())),
            "core_hours": round(sum(row.core_hours or 0.0 for row in self.rows), 4),
            "walltime_seconds": round(sum(row.walltime_seconds or 0.0 for row in self.rows), 4),
            "provenance_complete": len(complete),
            "provenance_incomplete": len(self.rows) - len(complete),
        }

    def payload(self) -> dict[str, Any]:
        scope = dict(self.scope)
        single = scope.get("kind") == "run"
        document: dict[str, Any] = {
            "schema": SUMMARY_SCHEMA,
            "generated_at": utc_now(),
            "assayer_version": __version__,
            "scope": scope,
            # 单运行导出保留这个顶层字段（``assayer export <run_id>`` 的旧用法照旧可读）
            "run_id": scope["run_ids"][0] if single and scope.get("run_ids") else None,
            "counts": self.counts(),
            "runs": [run.as_dict() for run in self.runs],
            "results": [row.as_dict() for row in self.rows],
            "failures": [dict(item) for item in self.failures],
            "jobs": [job.model_dump(mode="json") for job in self.jobs],
            "pending": [dict(item) for item in self.pending],
            "skipped": [dict(item) for item in self.skipped],
        }
        if self.batch is not None:
            document["batch"] = self.batch
        return document


# ---------------------------------------------------------------------------
# 采集
# ---------------------------------------------------------------------------


def collect(
    context: AppContext,
    *,
    run_id: str | None = None,
    batch_path: str | Path | None = None,
    all_runs: bool = False,
) -> Summary:
    """按作用域从 SQLite 采一份汇总；**只读**，不连远端、不写库。

    作用域优先级：``run_id`` > ``--batch`` > ``--all`` > 最近一次运行。
    批次作用域用清单里的 ``run_id`` 定位（这就是 P4-01/P4-02 把 run_id 写进清单的用处）；
    清单里有、库里没有的条目不会让命令失败——它们是"规划过但还没提交"，进 ``pending``。
    """
    if run_id:
        record = context.store.load_run(run_id)
        if record is None:
            raise LookupError(f"结果库里没有运行 {run_id}（先 submit / status --poll）")
        return _collect_runs(
            context,
            [record],
            scope={"kind": "run", "run_ids": [run_id]},
        )
    if batch_path:
        manifest = _load_manifest(batch_path)
        labels, pending = _batch_labels(manifest)
        records = []
        for identifier in labels:
            record = context.store.load_run(identifier)
            if record is not None:
                records.append(record)
        return _collect_runs(
            context,
            records,
            scope={
                "kind": "batch",
                "run_ids": list(labels),
                "batch": {
                    "path": str(Path(batch_path).resolve()),
                    "batch_id": manifest.get("batch_id"),
                    "command": manifest.get("command"),
                    "entries": len(manifest.get("entries") or []),
                },
            },
            labels=labels,
            pending=pending,
            skipped=[dict(item) for item in manifest.get("skipped") or []],
            batch={
                "batch_id": manifest.get("batch_id"),
                "command": manifest.get("command"),
                "generated_at": manifest.get("generated_at"),
                "policy": manifest.get("policy"),
                "counts": manifest.get("counts"),
                "failures": [dict(item) for item in manifest.get("failures") or []],
            },
        )
    records = context.store.list_runs(limit=None)
    if all_runs:
        # 看板按"发生的顺序"读（store 给的是 updated_at 倒序）；同一秒的并列用 run_id 定序，
        # 否则同一批材料在多台机器/多次运行里读出来的行序会飘。
        ordered = sorted(records, key=lambda record: (record.created_at, record.run_id))
        return _collect_runs(
            context,
            ordered,
            scope={"kind": "all", "run_ids": [record.run_id for record in ordered]},
        )
    if not records:
        raise LookupError("结果库里还没有任何运行记录（先 submit / status --poll）")
    latest = records[0]
    return _collect_runs(context, [latest], scope={"kind": "run", "run_ids": [latest.run_id]})


def _collect_runs(
    context: AppContext,
    records: list[RunRecord],
    *,
    scope: dict[str, Any],
    labels: dict[str, str] | None = None,
    pending: list[dict[str, Any]] | None = None,
    skipped: list[dict[str, Any]] | None = None,
    batch: dict[str, Any] | None = None,
) -> Summary:
    summary = Summary(
        scope=scope,
        pending=list(pending or []),
        skipped=list(skipped or []),
        batch=batch,
    )
    for record in records:
        summary.runs.append(_run_summary(context, record, label=(labels or {}).get(record.run_id)))
        jobs = context.store.load_jobs(record.run_id)
        summary.jobs.extend(jobs)
        by_step = {job.step_id: job for job in jobs}
        steps = _plan_steps(record)
        material = (labels or {}).get(record.run_id) or _material_name(record)
        for result in context.store.list_results(record.run_id):
            summary.rows.append(
                _result_row(context, record, result, by_step.get(result.step_id), steps)
            )
        for failure in context.store.list_failures(record.run_id):
            summary.failures.append(
                {
                    "run_id": failure.get("run_id", record.run_id),
                    "material": material,
                    "step_id": failure.get("step_id"),
                    "reason": failure.get("reason"),
                    "recorded_at": failure.get("recorded_at"),
                }
            )
    # ``pending`` 只留"清单里有 run_id、库里却没有运行记录"的材料：那是"规划过但没跑"，
    # 与"跑完了"在同一个字段里混着会让人以为结果丢了。
    found = {run.run_id for run in summary.runs}
    summary.pending = [item for item in summary.pending if item["run_id"] not in found]
    return summary


def _run_summary(context: AppContext, record: RunRecord, *, label: str | None) -> RunSummary:
    jobs = context.store.load_jobs(record.run_id)
    results = context.store.list_results(record.run_id)
    failures = context.store.list_failures(record.run_id)
    states: dict[str, int] = {}
    for job in jobs:
        states[job.state.value] = states.get(job.state.value, 0) + 1
    walltime = sum(result.walltime_seconds or 0.0 for result in results)
    core_hours = sum(_result_core_hours(_plan_steps(record), result) for result in results)
    return RunSummary(
        run_id=record.run_id,
        material=label or _material_name(record),
        platform=record.platform,
        created_at=record.created_at,
        plan_fingerprint=record.plan_fingerprint,
        jobs=len(jobs),
        states=dict(sorted(states.items())),
        results=len(results),
        failures=len(failures),
        core_hours=core_hours,
        walltime_seconds=walltime,
        status=_run_status(jobs),
    )


def _run_status(jobs: list[JobRecord]) -> str:
    """看板上的运行状态：进行中 / 有失败 / 已完成 / 无作业。

    只看作业状态**不代表**算对了（三源判定在结果库里），所以这里只说
    "还有没有在跑的""有没有落到失败终态的"，不冒充收敛判定。
    """
    if not jobs:
        return "无作业"
    if any(job.state not in TERMINAL_STATES for job in jobs):
        return "进行中"
    if any(job.state in BAD_STATES for job in jobs):
        return "有失败"
    return "已完成"


def _result_row(
    context: AppContext,
    record: RunRecord,
    result: Any,
    job: JobRecord | None,
    steps: dict[str, dict[str, Any]],
) -> ResultRow:
    # 旧记录（本次改动之前落库的）的 provenance 里 recipe/platform 等是空的：导出时补齐
    provenance = merge_provenance(
        result.provenance, context.store.provenance_facts(record.run_id, result.step_id)
    )
    cores = _cores(steps.get(result.step_id))
    walltime = result.walltime_seconds
    return ResultRow(
        run_id=record.run_id,
        material=_material_name(record),
        step_id=result.step_id,
        state=job.state.value if job is not None else "-",
        recipe_id=str(provenance.get("recipe_id") or ""),
        recipe_version=str(provenance.get("recipe_version") or ""),
        engine=str(provenance.get("engine") or ""),
        engine_version=str(provenance.get("engine_version") or ""),
        energy_ev=result.energy_ev,
        band_gap_ev=result.band_gap_ev,
        max_force_ev_per_ang=result.max_force_ev_per_ang,
        walltime_seconds=walltime,
        core_hours=None if (cores is None or walltime is None) else walltime * cores / 3600.0,
        platform=provenance.get("platform"),
        remote_job_id=provenance.get("remote_job_id"),
        cache_key=result.cache_key,
        recorded_at=result.recorded_at,
        provenance=provenance,
        provenance_missing=missing_provenance(provenance),
    )


def _result_core_hours(steps: dict[str, dict[str, Any]], result: Any) -> float:
    cores = _cores(steps.get(result.step_id))
    if cores is None or result.walltime_seconds is None:
        return 0.0
    return float(result.walltime_seconds) * cores / 3600.0


def _plan_steps(record: RunRecord) -> dict[str, dict[str, Any]]:
    plan = record.plan or {}
    return {str(step.get("id")): step for step in plan.get("steps") or []}


def _cores(step: dict[str, Any] | None) -> int | None:
    """作业用了几核：优先计划里解析出的 ``cores_total``，退到 ``resource_request``。"""
    if not step:
        return None
    parameters = step.get("resolved_parameters") or {}
    cores = parameters.get("cores_total")
    if isinstance(cores, (int, float)) and cores > 0:
        return int(cores)
    request = step.get("resource_request") or {}
    nodes = request.get("nodes")
    per_node = request.get("cores_per_node")
    if isinstance(nodes, int) and isinstance(per_node, int) and nodes > 0 and per_node > 0:
        return nodes * per_node
    return None


def _material_name(record: RunRecord) -> str:
    """材料名：计划里的 ``namespace``（= 约化化学式），没有就退回步骤 id 的前缀。"""
    plan = record.plan or {}
    name = (plan.get("metadata") or {}).get("namespace")
    if name:
        return str(name)
    for step in plan.get("steps") or []:
        identifier = str(step.get("id") or "")
        if "/" in identifier:
            return identifier.split("/", 1)[0]
    return record.run_id


def _load_manifest(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    if not target.is_file():
        raise InputError(
            f"批次清单不存在：{target}（--batch 指向 `batch plan`/`batch run` 写出的 JSON）"
        )
    try:
        manifest = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InputError(f"{target} 不是合法 JSON：{exc}") from exc
    if not isinstance(manifest, dict) or not str(manifest.get("schema", "")).startswith(
        "assayer.batch.manifest"
    ):
        raise InputError(
            f"{target} 不是批次清单（schema 应为 {BATCH_SCHEMA}）：拿 `batch plan/run --manifest` 重新生成"
        )
    return manifest


def _batch_labels(manifest: dict[str, Any]) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """清单 → ``{run_id: 材料名}`` 与"有 run_id 但库里没有"的条目。

    材料名取清单里的 ``formula``（批量展开时已经算好）；没有公式就退回 ``entry_id``。
    """
    labels: dict[str, str] = {}
    pending: list[dict[str, Any]] = []
    for entry in manifest.get("entries") or []:
        identifier = entry.get("run_id")
        if not identifier:
            continue
        label = str(entry.get("formula") or entry.get("entry_id") or identifier)
        labels[str(identifier)] = label
        pending.append(
            {
                "entry_id": entry.get("entry_id"),
                "formula": entry.get("formula"),
                "run_id": identifier,
                "status": entry.get("status"),
                "reason": entry.get("reason"),
            }
        )
    return labels, pending


# ---------------------------------------------------------------------------
# 渲染：看板
# ---------------------------------------------------------------------------


def render(console: Console, summary: Summary, *, failed_only: bool = False) -> None:
    """人看的看板：运行表 + 结果表 + 失败表 + 合计。"""
    scope = _scope_label(summary)
    if failed_only:
        # ``--failed`` 是"为什么没结果"的自查入口：没失败就一句话，不刷整张表
        if not summary.failures:
            console.print(
                f"[green]{scope}：没有失败记录[/green]（失败记录是未收敛/未通过判定的去向）"
            )
        else:
            _print_failures(console, summary)
        return
    if summary.runs:
        _print_runs(console, summary, scope=scope)
    _print_results(console, summary, scope=scope)
    _print_failures(console, summary)
    _print_totals(console, summary)
    _print_pending(console, summary)


def _scope_label(summary: Summary) -> str:
    kind = summary.scope.get("kind")
    if kind == "batch":
        batch = summary.batch or {}
        return f"批次 {batch.get('batch_id') or '-'}（{batch.get('command') or '-'}）"
    if kind == "all":
        return "全部运行"
    run_ids = summary.scope.get("run_ids") or []
    return f"运行 {run_ids[0] if run_ids else '-'}"


def _print_runs(console: Console, summary: Summary, *, scope: str) -> None:
    table = Table(title=f"运行（{scope}）")
    for column in ("材料", "run_id", "平台", "作业", "状态", "结果", "失败", "core·h"):
        table.add_column(column, overflow="fold")
    for run in summary.runs:
        states = ", ".join(f"{name}×{count}" for name, count in run.states.items()) or "-"
        table.add_row(
            run.material,
            run.run_id,
            run.platform,
            str(run.jobs),
            f"{run.status}　[dim]{states}[/dim]",
            str(run.results),
            str(run.failures),
            f"{run.core_hours:.2f}" if run.core_hours else "-",
        )
    console.print(table)


def _print_results(console: Console, summary: Summary, *, scope: str) -> None:
    table = Table(title=f"结果（{scope}；只有收敛结果进结果库）")
    for column in (
        "材料",
        "步骤",
        "配方",
        "E / eV",
        "带隙 / eV",
        "最大力 / eV·Å⁻¹",
        "core·h",
        "溯源",
    ):
        table.add_column(column, overflow="fold")
    for row in summary.rows:
        table.add_row(
            row.material,
            _step_label(row),
            f"{row.recipe_id} v{row.recipe_version}" if row.recipe_id else "-",
            _number(row.energy_ev, 6),
            _number(row.band_gap_ev, 4),
            _number(row.max_force_ev_per_ang, 4),
            _number(row.core_hours, 3),
            _provenance_cell(row),
        )
    if not summary.rows:
        console.print("[yellow]没有结果（要么还没收敛，要么还没 fetch）[/yellow]")
    else:
        console.print(table)


def _step_label(row: ResultRow) -> str:
    """步骤列去掉材料前缀：材料已经单独一列，``Si/structure_optimization:relax_cell``
    在 80 列终端里会折成四行，``structure_optimization:relax_cell`` 两行就够。"""
    prefix = f"{row.material}/"
    return row.step_id[len(prefix) :] if row.step_id.startswith(prefix) else row.step_id


def _provenance_cell(row: ResultRow) -> str:
    if not row.provenance_missing:
        return "[green]✓[/green]"
    return f"[yellow]缺 {', '.join(row.provenance_missing)}[/yellow]"


def _number(value: float | None, digits: int) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _print_failures(console: Console, summary: Summary) -> None:
    if not summary.failures:
        return
    table = Table(title=f"失败记录 {len(summary.failures)} 条（未收敛结果的去向，不入结果库）")
    for column in ("材料", "步骤", "原因", "时间"):
        table.add_column(column, overflow="fold")
    for failure in summary.failures:
        table.add_row(
            str(failure.get("material") or "-"),
            str(failure.get("step_id") or "-"),
            str(failure.get("reason") or "-"),
            str(failure.get("recorded_at") or "-"),
        )
    console.print(table)


def _print_totals(console: Console, summary: Summary) -> None:
    counts = summary.counts()
    line = (
        f"\n合计 {counts['runs']} 个运行 / {counts['results']} 条结果 / "
        f"{counts['failures']} 条失败；机时 {counts['core_hours']:.2f} core·h"
    )
    if counts["results"]:
        line += f"；溯源完整 [green]{counts['provenance_complete']}[/green]/{counts['results']}"
        if counts["provenance_incomplete"]:
            line += f"（[yellow]{counts['provenance_incomplete']} 条缺字段[/yellow]）"
    console.print(line)
    if counts["states"]:
        console.print(
            "[dim]" + "、".join(f"{k}×{v}" for k, v in counts["states"].items()) + "[/dim]"
        )


def _print_pending(console: Console, summary: Summary) -> None:
    if not summary.pending:
        return
    names = "、".join(
        f"{item.get('formula') or item.get('entry_id') or item.get('run_id')}"
        f"（{item.get('status') or '-'}）"
        for item in summary.pending[:10]
    )
    more = f" 等 {len(summary.pending)} 条" if len(summary.pending) > 10 else ""
    console.print(
        f"[yellow]批次里有 {len(summary.pending)} 条材料还没有运行记录[/yellow]：{names}{more}\n"
        "[dim]规划过不等于跑过——它们还在 `batch run` 的 deferred/未提交状态[/dim]"
    )


# ---------------------------------------------------------------------------
# 渲染：导出
# ---------------------------------------------------------------------------


def export_document(
    context: AppContext,
    *,
    run_id: str | None = None,
    batch_path: str | Path | None = None,
    all_runs: bool = False,
    fmt: str = "json",
) -> str:
    """``assayer export`` 的正文：``json``（含 provenance 的完整文档）或 ``csv``（一行一条结果）。"""
    normalized = fmt.lower()
    if normalized not in {"json", "csv"}:
        raise InputError(f"不支持的导出格式 {fmt!r}（可选：json、csv）")
    summary = collect(context, run_id=run_id, batch_path=batch_path, all_runs=all_runs)
    if normalized == "csv":
        return _to_csv(summary)
    return json.dumps(summary.payload(), ensure_ascii=False, indent=2, default=str)


def _to_csv(summary: Summary) -> str:
    """CSV 一行一条结果；失败记录只在 JSON 里（两种行混在一张表里没法用）。"""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        [
            "run_id",
            "material",
            "step_id",
            "state",
            "recipe_id",
            "recipe_version",
            "engine",
            "engine_version",
            "energy_ev",
            "band_gap_ev",
            "max_force_ev_per_ang",
            "walltime_seconds",
            "core_hours",
            "platform",
            "remote_job_id",
            "cache_key",
            "recorded_at",
            "provenance",
            "provenance_missing",
        ]
    )
    for row in summary.rows:
        writer.writerow(
            [
                row.run_id,
                row.material,
                row.step_id,
                row.state,
                row.recipe_id,
                row.recipe_version,
                row.engine,
                row.engine_version,
                _csv_number(row.energy_ev),
                _csv_number(row.band_gap_ev),
                _csv_number(row.max_force_ev_per_ang),
                _csv_number(row.walltime_seconds),
                _csv_number(row.core_hours),
                row.platform or "",
                row.remote_job_id or "",
                row.cache_key,
                row.recorded_at,
                json.dumps(row.provenance, ensure_ascii=False, sort_keys=True),
                ";".join(row.provenance_missing),
            ]
        )
    return buffer.getvalue()


def _csv_number(value: float | None) -> str:
    return "" if value is None else f"{value:.10g}"


# ---------------------------------------------------------------------------
# 命令入口
# ---------------------------------------------------------------------------


def run_results(
    context: AppContext,
    *,
    console: Console,
    run_id: str | None = None,
    show_all: bool = False,
    batch_path: str | Path | None = None,
    failed_only: bool = False,
) -> int:
    """``assayer results``：看板（只读，不连远端）。"""
    if run_id and (show_all or batch_path):
        raise InputError("run_id、--all、--batch 只能选一个作用域")
    if show_all and batch_path:
        raise InputError("--all 与 --batch 只能选一个作用域")
    try:
        summary = collect(context, run_id=run_id, batch_path=batch_path, all_runs=show_all)
    except LookupError as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        return 1
    render(console, summary, failed_only=failed_only)
    return 0


def run_export(
    context: AppContext,
    *,
    console: Console,
    run_id: str | None = None,
    show_all: bool = False,
    batch_path: str | Path | None = None,
    fmt: str = "json",
    output: str | Path | None = None,
) -> int:
    """``assayer export``：机器用的导出（``json`` 含失败/pending，``csv`` 只有结果行）。"""
    if run_id and (show_all or batch_path):
        raise InputError("run_id、--all、--batch 只能选一个作用域")
    if show_all and batch_path:
        raise InputError("--all 与 --batch 只能选一个作用域")
    try:
        payload = export_document(
            context, run_id=run_id, batch_path=batch_path, all_runs=show_all, fmt=fmt
        )
    except LookupError as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        return 1
    if output:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        # UTF-8 带 BOM：CSV 用 Excel 打开时中文表头/化学式才不乱码
        encoding = "utf-8-sig" if fmt.lower() == "csv" else "utf-8"
        target.write_text(payload, encoding=encoding, newline="\n")
        console.print(f"已写出 {target}（{len(payload.splitlines())} 行，格式 {fmt.lower()}）")
    else:
        # 直接写 stdout：导出内容是给机器吃的（`| jq` / `| ConvertFrom-Csv`），
        # rich 会在 80 列处自动折行，把一行 JSON 折成两行——那是坏输出。
        stream = console.file
        stream.write(payload if payload.endswith("\n") else payload + "\n")
        stream.flush()
    return 0
