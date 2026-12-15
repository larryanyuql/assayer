"""分级筛选工作流（P4-04）：发现、筛选判定、阶段请求与报告载荷。

职责边界
--------
* ``registry/workflow.py``：工作流文档的**语法**（``assayer.workflow/1``）；
* **本模块**：工作流的**领域逻辑**——从配方层发现工作流、把一个阶段编译成请求、
  对阶段结果做筛选判定、组装工作流报告（``assayer.workflow.report/1``）；
* ``cli/commands/workflow.py``：``workflow list/plan/run`` 三条命令的编排（提交、轮询、
  拉回、写报告）。它们与 ``batch`` 共用同一套排程（``cli/commands/batch_run.drive_entries``），
  不另写一个调度器。

**为什么放在 ``cli/``**：与 ``cli/batch.py`` 同因——它要同时读配方层目录、造 ``models``
对象、读 SQLite 结果，正是组合根的活；放进 ``registry/`` 会把 IO 与 state 拉进下层。

筛选口径（判据"粗筛参数与升级策略正确"的落点）
--------------------------------------------
1. **粗筛参数**不是代码里的常量，而是工作流文档里的 ``options``，经参数解析后进
   ``PlanStep.resolved_parameters``；本模块把它们摘成报告里的证据（:func:`parameter_evidence`）。
2. **升级策略**是"阶段输入的来源"与"阶段自己的参数"两件事：``input: previous`` 的
   阶段用上一阶段最后一个作业的 ``CONTCAR`` 当输入（:func:`derived_material`），
   参数则由它自己的 ``calculations`` 决定（不给 ``options`` 就是配方默认值）。
3. **缺证据不判定**：没有收敛结果就记 ``no_result``，绝不拿"没有结果"当"通过"。

汇总表（P4-05）
--------------
:func:`summary_document` 把一份 ``assayer.workflow.report/1`` 压成**一行一条材料**的
表（``assayer.workflow.summary/1``）：每阶段的判定、能量、受力、解析后参数与 run_id，
外加"最终阶段 − 第一阶段"的级差。markdown / csv / json 三种渲染也在这里，命令层只
负责选文件、打印与写盘——**表是报告的视图，不是第二个真源**（报告仍由 ``workflow run``
写一次；表随时可以从报告重算）。
"""

from __future__ import annotations

import csv
import io
import json
import statistics
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from assayer.models.calc import Request
from assayer.models.material import MaterialSpec
from assayer.models.plan import ExecutionPlan
from assayer.models.records import JobRecord, ResultRecord
from assayer.models.state import TERMINAL_STATES
from assayer.registry.loader import WORKFLOW_SUBDIR
from assayer.registry.registry import RecipeRegistry
from assayer.registry.workflow import (
    ScreenRules,
    Workflow,
    compare,
    load_workflow_file,
)

#: 工作流报告的 schema
REPORT_SCHEMA = "assayer.workflow.report/1"

#: 一条材料在一个阶段里的判定
DECISION_PASSED = "passed"
DECISION_REJECTED = "rejected"
DECISION_NO_RESULT = "no_result"
DECISION_PENDING = "pending"
#: C-1：调度器/配额/策略层面的"**没提交**"。这些条目在 ``drive_entries`` 里有明确
#: 记录（``blocked``/``deferred``/``skipped``），必须与"算完了但没结果"分开——
#: 以前它们被拿去做 fetch 判定、落成 ``no_result``，理由还写"远端产物可能已被清理"，
#: 等于把"没提交"报成"结果丢了"。
DECISION_BLOCKED = "blocked"
DECISION_DEFERRED = "deferred"
DECISION_SKIPPED = "skipped"
#: C-1：提交/作业失败（可归因的失败），同样不是 ``no_result``
DECISION_FAILED = "failed"
#: M1（复核）：这一条**没有提交作业**，判定用的是 CAS 里已经算好的结果。
#: 它既不是 ``no_result``（结果在）也不是 ``passed``（本运行没真算）——单独成词，
#: 这样"从缓存回放"与"这次真算通过"在看板上分得开。
DECISION_CACHED = "cached"

#: 全部判定词（顺序 = 报告/看板的展示顺序）。新增只追加，不改既有词。
DECISION_KINDS: tuple[str, ...] = (
    DECISION_PASSED,
    DECISION_REJECTED,
    DECISION_NO_RESULT,
    DECISION_PENDING,
    DECISION_BLOCKED,
    DECISION_DEFERRED,
    DECISION_SKIPPED,
    DECISION_FAILED,
    DECISION_CACHED,
)

#: 报告里"这条材料没走完"的判定（要计入退出码）。
#:
#: 2026-12-13（C-1）由 ``{no_result, pending}`` 扩到"一切非 passed/rejected"：
#: ``blocked``/``deferred``/``skipped`` 是"没提交"，``failed`` 是"提交/作业失败"，
#: 三种都得让 ``workflow run`` 的退出码非零，不能只看 ``no_result``。
#: ``cached`` 是"结果已在 CAS、这次没真算"，不属"没走完"，不计入退出码。
UNRESOLVED_DECISIONS = frozenset(
    set(DECISION_KINDS) - {DECISION_PASSED, DECISION_REJECTED, DECISION_CACHED}
)

#: 参数证据里摘哪些键（粗筛/升级的差别全在这几项上）
PARAMETER_KEYS: tuple[str, ...] = (
    "EDIFF",
    "EDIFFG",
    "NSW",
    "ISIF",
    "PREC",
    "ENCUT",
    "kpoints_density",
    "kpoints_grid",
)


@dataclass(frozen=True)
class WorkflowEntry:
    """一份被发现的工作流：文档 + 它在哪一层的哪个文件。"""

    workflow: Workflow
    path: Path
    layer: str

    @property
    def id(self) -> str:
        return self.workflow.id


# ---------------------------------------------------------------------------
# 发现
# ---------------------------------------------------------------------------


def discover_workflows(registry: RecipeRegistry) -> list[WorkflowEntry]:
    """扫描各配方层的 ``workflows/`` 子目录（后加载的层覆盖前一层同名工作流）。"""
    found: dict[str, WorkflowEntry] = {}
    for layer, directory in registry.layers:
        workflow_dir = Path(directory) / WORKFLOW_SUBDIR
        if not workflow_dir.is_dir():
            continue
        for path in sorted(workflow_dir.glob("*.yaml")):
            if path.name.startswith("_"):
                continue
            workflow = load_workflow_file(path, source_layer=layer)
            found[workflow.id] = WorkflowEntry(workflow=workflow, path=path, layer=layer)
    return [found[key] for key in sorted(found)]


def load_workflow(registry: RecipeRegistry, value: str | Path | None) -> WorkflowEntry:
    """按**文件路径**或**工作流 id** 取一份工作流。

    路径优先：用户指到文件就用文件（哪怕它的 id 与内置的撞名）；
    否则按 id 在各层里找（同一 id 以靠后的层为准，与配方覆盖规则一致）。
    路径落在某层的 ``workflows/`` 里时仍标出**层名**——报告里"这条规则是内置的还是
    课题组覆盖的"必须一眼可见。
    """
    if value is not None:
        candidate = Path(value)
        if candidate.is_file():
            return _entry_from_path(registry, candidate)
        text = str(value)
        if candidate.suffix in {".yaml", ".yml"} or "/" in text or "\\" in text:
            # 看起来是路径但文件不存在：报"文件不存在"，别退化成"找不到这个 id"
            raise FileNotFoundError(f"工作流文件不存在：{value}")
        known = {entry.id: entry for entry in discover_workflows(registry)}
        if text not in known:
            raise KeyError(
                f"没有工作流 {text!r}；可用：{sorted(known) or '（没有任何工作流文档）'}"
            )
        return known[text]
    entries = discover_workflows(registry)
    if not entries:
        raise KeyError(
            "没有可用的工作流：在各配方层的 workflows/ 子目录里放一份 "
            "assayer.workflow/1 文档（内置示例：recipes/builtin/workflows/high_throughput.yaml）"
        )
    return entries[0]


def _entry_from_path(registry: RecipeRegistry, path: Path) -> WorkflowEntry:
    resolved = path.resolve()
    layer: str | None = None
    for name, directory in registry.layers:
        workflow_dir = (Path(directory) / WORKFLOW_SUBDIR).resolve()
        try:
            resolved.relative_to(workflow_dir)
        except ValueError:
            continue
        layer = name
        break
    workflow = load_workflow_file(resolved, source_layer=layer or "file")
    return WorkflowEntry(workflow=workflow, path=resolved, layer=layer or "file")


# ---------------------------------------------------------------------------
# 阶段 → 请求
# ---------------------------------------------------------------------------


def stage_request(
    workflow: Workflow, stage_id: str, *, material: MaterialSpec, platform: str
) -> Request:
    """把一个阶段编译成 ``Request``（材料给定，计算来自阶段自己的 ``calculations``）。"""
    stage = workflow.stage(stage_id)
    return Request(
        material=material,
        calculations=stage.calc_specs(),
        platform=platform,
    )


def derived_material(
    material: MaterialSpec,
    *,
    properties: dict[str, Any] | None = None,
) -> Any:
    """上一阶段的 ``CONTCAR`` → 本阶段的输入材料（几何换掉，声明过的性质保留）。

    保留的是**批次声明**的材料性质（金属性/磁序/磁矩/vdW/电荷态…）：``CONTCAR``
    只携带几何，磁矩等信息不在里面。这条取舍必须显式写在报告里
    （``structure`` 字段指出几何来源），不能让人以为升级阶段重新判过磁态。
    """
    from assayer.cli.common import apply_material_properties

    return apply_material_properties(material, properties or {})


def final_step(plan: ExecutionPlan) -> Any:
    """计划里"最终结果"那一步：DAG 的**汇点**（没有下游依赖它的作业）。

    多条汇点时（分支型配方，如 scf → band/dos）取 stage 最大、id 最大的那个，
    并把选择写进报告：筛选要一个确定的"最终结果"，不能悄悄取第一个。
    """
    consumed: set[str] = set()
    for step in plan.steps:
        for _local, upstreams in (step.inputs_from or {}).items():
            consumed.update(upstreams)
    sinks = [step for step in plan.steps if step.id not in consumed]
    if not sinks:  # pragma: no cover - 计划里必有汇点
        raise ValueError(f"计划 {plan.request_id} 没有汇点作业，无法确定筛选用哪个结果")
    return max(sinks, key=lambda step: (step.stage, step.id))


def parameter_evidence(step: Any) -> dict[str, Any]:
    """摘出该作业的解析后参数（粗筛/升级的差别就在这几项上）。"""
    resolved = dict(step.resolved_parameters or {})
    return {key: resolved[key] for key in PARAMETER_KEYS if key in resolved}


# ---------------------------------------------------------------------------
# 筛选判定
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScreenDecision:
    """一条材料在一个阶段里的筛选判定（带逐条规则的实际值）。"""

    decision: str
    reason: str
    checks: list[dict[str, Any]] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.decision == DECISION_PASSED

    def as_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "reason": self.reason,
            "checks": list(self.checks),
        }


def evaluate_screen(
    rules: ScreenRules | None,
    *,
    result: ResultRecord | None,
    jobs: Iterable[JobRecord],
    failures: Iterable[dict[str, Any]] = (),
) -> ScreenDecision:
    """按筛选规则判定一条材料在这一阶段是否进入下一阶段。

    三种"不过"必须区分开（它们对应完全不同的处置）：

    * ``pending``——还有作业在飞：**不能**判定，等下一轮（重跑本命令继续）；
    * ``no_result``——作业都到终态却没有收敛结果：先修问题（复制 ``failures`` 的原因），
      不是"筛掉了"；
    * ``rejected``——有收敛结果但没通过规则：这是筛选的**正常产物**，理由逐条列出。

    规则里的字段在结果里不存在时一律**拒绝**（缺证据不判定），不会因为"没数据"就放行。
    """
    job_list = list(jobs)
    live = [job for job in job_list if job.state not in TERMINAL_STATES]
    if result is None and live:
        states = ", ".join(sorted({job.state.value for job in live}))
        return ScreenDecision(
            DECISION_PENDING,
            f"还有 {len(live)} 个作业未到终态（{states}）：粗筛结果未就绪，重跑本命令继续",
        )
    if result is None:
        failure_list = list(failures)
        detail = str(failure_list[-1].get("reason") or "") if failure_list else ""
        if job_list:
            reason = "作业已全部到终态，但没有收敛结果" + (f"：{detail}" if detail else "")
        else:
            reason = "没有任何作业记录：这一条没有真的提交过（先看批次清单）"
        return ScreenDecision(
            DECISION_NO_RESULT,
            reason,
            checks=[
                {
                    "rule": "result_present",
                    "expected": "有收敛结果",
                    "actual": None,
                    "passed": False,
                    "message": reason,
                }
            ],
        )

    checks: list[dict[str, Any]] = []
    if rules is not None:
        for name in rules.require:
            actual = _result_field(result, name)
            ok = actual is not None
            checks.append(
                {
                    "rule": f"require:{name}",
                    "expected": "结果里必须有",
                    "actual": actual,
                    "passed": ok,
                    "message": (
                        f"{name} = {actual:g}" if ok else f"结果里没有 {name}（缺证据就不放行）"
                    ),
                }
            )
        if rules.max_force_ev_per_ang is not None:
            limit = float(rules.max_force_ev_per_ang)
            actual = result.max_force_ev_per_ang
            value = float(actual) if actual is not None else None
            ok = value is not None and value <= limit
            checks.append(
                {
                    "rule": "max_force_ev_per_ang",
                    "expected": f"≤ {limit:g}",
                    "actual": actual,
                    "passed": ok,
                    "message": (
                        f"最大受力 {value:.4f} ≤ {limit:g} eV/Å"
                        if ok and value is not None
                        else (
                            "结果里没有最大受力（缺证据就不放行）"
                            if value is None
                            else f"最大受力 {value:.4f} > {limit:g} eV/Å"
                        )
                    ),
                }
            )
        band = rules.band_gap_rule()
        if band is not None:
            operator, expected_gap = band
            actual = result.band_gap_ev
            gap = float(actual) if actual is not None else None
            ok = gap is not None and compare(operator, gap, expected_gap)
            checks.append(
                {
                    "rule": "band_gap_ev",
                    "expected": f"{operator}{expected_gap:g}",
                    "actual": actual,
                    "passed": ok,
                    "message": (
                        f"带隙 {gap:.4f} {operator} {expected_gap:g} eV"
                        if ok and gap is not None
                        else (
                            "结果里没有带隙（这一步没算带隙，或解析器没给）"
                            if gap is None
                            else f"带隙 {gap:.4f} 不满足 {operator}{expected_gap:g} eV"
                        )
                    ),
                }
            )

    failed = [check for check in checks if not check["passed"]]
    if not failed:
        reason = "通过" + ("" if checks else "（本阶段未设筛选规则，全部放行）")
        return ScreenDecision(DECISION_PASSED, reason, checks)
    return ScreenDecision(
        DECISION_REJECTED,
        "；".join(str(check["message"]) for check in failed),
        checks,
    )


def _result_field(result: ResultRecord, name: str) -> float | None:
    value = getattr(result, name, None)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def decision_counts(decisions: Iterable[dict[str, Any]]) -> dict[str, int]:
    # 四个既有判定词**总是**出现在返回值里（既有调用方按这四个键取值，保持兼容）；
    # C-1 新增的 blocked/deferred/skipped/failed 只在真的出现时追加。报告里的
    # ``stages[].counts.decisions`` 需要稳定键集时由命令层补齐（见
    # ``commands/workflow._decision_counts_payload``）。
    counts = {
        DECISION_PASSED: 0,
        DECISION_REJECTED: 0,
        DECISION_NO_RESULT: 0,
        DECISION_PENDING: 0,
    }
    for item in decisions:
        key = str(item.get("decision"))
        counts[key] = counts.get(key, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------


def report_document(
    *,
    command: str,
    workflow: Workflow,
    batch: dict[str, Any],
    stages: list[dict[str, Any]],
    counts: dict[str, Any],
) -> dict[str, Any]:
    """工作流报告（``assayer.workflow.report/1``）。

    一份报告回答四件事：**用哪份工作流、跑的是哪一批、每个阶段算了什么/用了什么参数、
    每条材料在哪一步被筛掉（或升级了）**。它是 ``workflow run`` 的唯一结构化出口，
    与 ``results``/``export`` 互补：后者看结果与 provenance，前者看**流水线**。
    """
    return {
        "schema": REPORT_SCHEMA,
        "command": command,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "workflow": {
            "id": workflow.id,
            "version": workflow.version,
            "description": workflow.description,
            "source_file": workflow.source_file,
            "source_layer": workflow.source_layer,
            "stage_ids": workflow.stage_ids,
        },
        "batch": batch,
        "stages": stages,
        "counts": counts,
    }


# ---------------------------------------------------------------------------
# 汇总表（P4-05）
# ---------------------------------------------------------------------------

#: 汇总表的 schema（``workflow summary`` / ``workflow run --summary`` 的顶层标识）
SUMMARY_SCHEMA = "assayer.workflow.summary/1"

#: 汇总表支持哪些渲染格式
SUMMARY_FORMATS: tuple[str, ...] = ("markdown", "csv", "json")

#: 后缀 → 格式（``--summary out.csv`` 这类用法不用再记一遍 ``--format``）
_SUFFIX_FORMATS = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".csv": "csv",
    ".json": "json",
}


def parameters_text(parameters: dict[str, Any]) -> str:
    """把解析后参数压成一行（粗筛/升级的差别就看这一行的几个数）。"""
    if not parameters:
        return "-"
    bits: list[str] = []
    for key in ("EDIFF", "EDIFFG", "NSW", "ISIF", "ENCUT"):
        value = parameters.get(key)
        if value is not None:
            bits.append(f"{key}={_fmt(value)}")
    if parameters.get("kpoints_density") is not None:
        grid = parameters.get("kpoints_grid")
        grid_text = "×".join(str(int(value)) for value in grid) if grid else "-"
        bits.append(f"k={grid_text}@{_fmt(parameters['kpoints_density'])}")
    return " ".join(bits) or "-"


def format_for_path(path: str | Path) -> str:
    """按后缀挑渲染格式（不认识的默认 markdown）。"""
    return _SUFFIX_FORMATS.get(Path(path).suffix.lower(), "markdown")


def summary_document(report: dict[str, Any]) -> dict[str, Any]:
    """把一份工作流报告压成"一行一条材料"的汇总表。

    为什么从报告算而不是从结果库查：**报告是流水线的唯一结构化真源**（它知道每条材料
    走到哪一步、被哪条规则筛掉、升级去向）；结果库只知道"有哪些结果"。表是视图，
    随时可以从报告重算，因此不会出现"表说通过、结果库里没有"这种两个真源打架的情况。
    """
    if report.get("schema") != REPORT_SCHEMA:
        raise ValueError(
            f"不是工作流报告（schema={report.get('schema')!r}，应为 {REPORT_SCHEMA}）；"
            "汇总表只吃 `assayer workflow run` 写出的报告"
        )
    stages = list(report.get("stages") or [])
    workflow = report.get("workflow") or {}
    batch = report.get("batch") or {}
    indexes = [_stage_index(stage) for stage in stages]

    entries = list(batch.get("entries") or [])
    known = {str(entry.get("entry_id")) for entry in entries}
    extra = sorted({key for index in indexes for key in index["records"] if key not in known})
    rows = [_summary_row(entry, stages, indexes) for entry in entries]
    rows.extend(_summary_row({"entry_id": entry_id}, stages, indexes) for entry_id in extra)

    stage_counts: list[dict[str, Any]] = []
    for stage, index in zip(stages, indexes, strict=False):
        decision_totals = decision_counts(stage.get("decisions") or [])
        stage_counts.append(
            {
                "id": stage.get("id"),
                "input": stage.get("input"),
                "final": bool(stage.get("final")),
                "entries": len(stage.get("entries") or []),
                "skipped": len(stage.get("skipped") or []),
                "decisions": decision_totals,
                "parameters": dict(index["parameters"]),
                "steps": int((stage.get("counts") or {}).get("steps", 0)),
                "total_core_hours": round(
                    float((stage.get("counts") or {}).get("total_core_hours", 0.0)), 4
                ),
            }
        )

    deltas = [row["delta_mev"] for row in rows if row["delta_mev"] is not None]
    report_counts = report.get("counts") or {}
    # 判定合计从**各阶段的判定表**重算（表是报告的视图，不另存一份真源）。
    # C-1 起把 blocked/deferred/skipped/failed 单独统计：以前汇总表只有四类判定，
    # "没提交"的条目会混在 no_result 里，读表的人看不出是自己没交还是结果丢了。
    decision_totals = dict.fromkeys(DECISION_KINDS, 0)
    for item in stage_counts:
        for kind, value in (item.get("decisions") or {}).items():
            decision_totals[kind] = decision_totals.get(kind, 0) + int(value)
    counts: dict[str, Any] = {
        "entries": len(rows),
        "results": sum(1 for row in rows if row["final"] is not None),
        "upgraded": sum(
            1 for row in rows if any(cell["decision"] is not None for cell in row["stages"][1:])
        ),
        "passed": decision_totals[DECISION_PASSED],
        "rejected": decision_totals[DECISION_REJECTED],
        "no_result": decision_totals[DECISION_NO_RESULT],
        "pending": decision_totals[DECISION_PENDING],
        # 新增（C-1）：四类"没走完但也不是没结果"的判定，看板/汇总按名字取用
        "blocked": decision_totals[DECISION_BLOCKED],
        "deferred": decision_totals[DECISION_DEFERRED],
        "skipped": decision_totals[DECISION_SKIPPED],
        "failed": decision_totals[DECISION_FAILED],
        # M1：从 CAS 回放判定的条数（本运行没有提交作业）
        "cached": decision_totals[DECISION_CACHED],
        "decisions": decision_totals,
        "steps": int(report_counts.get("steps", 0)),
        "total_core_hours": round(float(report_counts.get("total_core_hours", 0.0)), 4),
        "delta_mev": {
            "count": len(deltas),
            "min": round(min(deltas), 3) if deltas else None,
            "median": round(float(statistics.median(deltas)), 3) if deltas else None,
            "max": round(max(deltas), 3) if deltas else None,
        },
    }
    return {
        "schema": SUMMARY_SCHEMA,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "workflow": {
            "id": workflow.get("id"),
            "version": workflow.get("version"),
            "source_layer": workflow.get("source_layer"),
            "source_file": workflow.get("source_file"),
        },
        "batch": {
            "id": batch.get("id"),
            "file": batch.get("file"),
            "platform": batch.get("platform"),
        },
        "report": {
            "generated_at": report.get("generated_at"),
            "state": dict(report.get("state") or {}),
        },
        "stages": stage_counts,
        "rows": rows,
        "counts": counts,
    }


def _stage_index(stage: dict[str, Any]) -> dict[str, Any]:
    """一个阶段的三种索引：逐条记录、逐条判定、未进入本阶段的材料。"""
    records = {str(item.get("entry_id")): item for item in stage.get("entries") or []}
    decisions = {str(item.get("entry_id")): item for item in stage.get("decisions") or []}
    skipped = {str(item.get("entry_id")): item for item in stage.get("skipped") or []}
    parameters: dict[str, Any] = {}
    for decision in stage.get("decisions") or []:
        if decision.get("parameters"):
            parameters = dict(decision["parameters"])
            break
    if not parameters:
        for record in stage.get("entries") or []:
            if record.get("parameters"):
                parameters = dict(record["parameters"])
                break
    if not parameters:
        # `workflow plan` 的后续阶段是"参数预览"（没有逐条记录），参数挂在阶段上
        parameters = dict(stage.get("parameters") or {})
    return {
        "records": records,
        "decisions": decisions,
        "skipped": skipped,
        "parameters": parameters,
    }


def _summary_row(
    entry: dict[str, Any],
    stages: list[dict[str, Any]],
    indexes: list[dict[str, Any]],
) -> dict[str, Any]:
    entry_id = str(entry.get("entry_id"))
    cells = [
        _summary_cell(
            str(stage.get("id")),
            index["decisions"].get(entry_id),
            index["records"].get(entry_id),
            index["skipped"].get(entry_id),
        )
        for stage, index in zip(stages, indexes, strict=False)
    ]
    with_results = [cell for cell in cells if cell["energy_ev"] is not None]
    final = with_results[-1] if with_results else None
    delta_mev = None
    if len(with_results) >= 2:
        delta_mev = round(
            (float(with_results[-1]["energy_ev"]) - float(with_results[0]["energy_ev"])) * 1000.0,
            3,
        )
    return {
        "entry_id": entry_id,
        "formula": entry.get("formula"),
        "num_sites": entry.get("num_sites"),
        "source_path": entry.get("source_path"),
        "stages": cells,
        "final": final,
        "delta_mev": delta_mev,
        "note": _row_note(cells),
    }


def _summary_cell(
    stage_id: str,
    decision: dict[str, Any] | None,
    record: dict[str, Any] | None,
    skipped: dict[str, Any] | None,
) -> dict[str, Any]:
    decision = decision or {}
    record = record or {}
    result = decision.get("result") or {}
    screen = decision.get("screen") or {}
    return {
        "stage": stage_id,
        "decision": decision.get("decision"),
        "reason": decision.get("reason"),
        # M1：``cached`` 是"从 CAS 回放、本运行没提交作业"的判定；它自己的筛选结论
        # 在 ``screen`` 里（passed/rejected）。表要把两者都摊开，不能只看到一个
        # "cached" 就以为没判定过。
        "cache_hit": bool(decision.get("cache_hit")),
        "screened": screen.get("decision"),
        "energy_ev": result.get("energy_ev"),
        "max_force_ev_per_ang": result.get("max_force_ev_per_ang"),
        "band_gap_ev": result.get("band_gap_ev"),
        "run_id": decision.get("run_id") or record.get("run_id"),
        "final_step": decision.get("final_step") or record.get("final_step"),
        "parameters": dict(decision.get("parameters") or record.get("parameters") or {}),
        "status": record.get("status"),
        "skipped": skipped.get("detail") if skipped else None,
    }


def _row_note(cells: list[dict[str, Any]]) -> str:
    """逐条备注：只写"没通过"的那些阶段（通过是常态，写进表里只会淹掉信息）。"""

    def _noisy(cell: dict[str, Any]) -> bool:
        if cell["decision"] is None or not cell["reason"]:
            return False
        if cell["decision"] == DECISION_PASSED:
            return False
        # 缓存回放且筛选通过 = 正常路径（等价于"通过"），不往备注里灌理由；
        # 缓存回放但被筛掉才要写清楚"为什么没升级"。
        return not (
            cell["decision"] == DECISION_CACHED and cell.get("screened") != DECISION_REJECTED
        )

    bits = [f"{cell['stage']}：{cell['reason']}" for cell in cells if _noisy(cell)]
    if bits:
        return "；".join(bits)
    if any(cell["energy_ev"] is not None for cell in cells):
        return "全部通过"
    return ""


def render_payload(summary: dict[str, Any], fmt: str = "markdown") -> str:
    """按格式渲染汇总表（返回字符串；写盘/打印由命令层决定）。"""
    key = (fmt or "markdown").strip().lower()
    if key in {"markdown", "md"}:
        return render_markdown(summary)
    if key == "csv":
        return render_csv(summary)
    if key == "json":
        return json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    raise ValueError(f"不支持的汇总表格式 {fmt!r}；可用：{' / '.join(SUMMARY_FORMATS)}")


def render_markdown(summary: dict[str, Any]) -> str:
    """人看的汇总表：一是各阶段漏斗，二是逐条结果（一行一条材料）。"""
    workflow = summary.get("workflow") or {}
    batch = summary.get("batch") or {}
    counts = summary.get("counts") or {}
    stages = list(summary.get("stages") or [])
    state = (summary.get("report") or {}).get("state") or {}
    source_file = _basename(workflow.get("source_file"))
    lines: list[str] = [
        f"# 分级筛选汇总表：{workflow.get('id', '?')} v{workflow.get('version', '?')}",
        "",
        "| 项 | 值 |",
        "|---|---|",
        "| 工作流 | `{}` v{}（{}：{}） |".format(
            workflow.get("id", "?"),
            workflow.get("version", "?"),
            workflow.get("source_layer", "?"),
            source_file,
        ),
        "| 批次 | `{}`（{}） |".format(batch.get("id", "?"), batch.get("file", "?")),
        "| 平台 | `{}` |".format(batch.get("platform", "?")),
        "| 材料 | {} 条（最终结果 {} 条、升级 {} 条） |".format(
            counts.get("entries", 0), counts.get("results", 0), counts.get("upgraded", 0)
        ),
        "| 生成时间 | {} |".format(summary.get("generated_at", "?")),
    ]
    if state.get("dry_run"):
        lines.append("| 运行态 | --dry-run：只渲染，没有提交任何作业 |")
    elif state.get("wait") is False:
        lines.append("| 运行态 | --no-wait：只提交，未等到终态（重跑本命令继续） |")
    lines.append("")
    lines.append("## 各阶段")
    lines.append("")
    # 漏斗列：旧四列顺序不变；C-1/M1 新增的判定词**只在报告里真的出现时才补列**
    # （复核建议 1）。这样旧报告（只有四类判定）的渲染结果一字不变，也不会为
    # 8 个全 0 的词堆一屏空列；出现 blocked/deferred/skipped/failed/cached 时
    # 表列与 `DECISION_KINDS` 对齐，不再"只出现在合计行"。
    extra_columns = [
        (kind, label)
        for kind, label in (
            (DECISION_BLOCKED, "阻断"),
            (DECISION_DEFERRED, "延迟"),
            (DECISION_SKIPPED, "跳过"),
            (DECISION_FAILED, "失败"),
            (DECISION_CACHED, "缓存命中"),
        )
        if any((stage.get("decisions") or {}).get(kind) for stage in stages)
    ]
    funnel_header = ["阶段", "输入", "进入", "通过", "筛掉", "没结果", "未就绪"]
    funnel_header.extend(label for _kind, label in extra_columns)
    funnel_header.append("参数")
    lines.append(_md_row(funnel_header))
    lines.append("|" + "---|" * len(funnel_header))
    for stage in stages:
        decisions = stage.get("decisions") or {}
        values = [
            str(stage.get("id", "?")),
            _input_label(stage.get("input")),
            str(stage.get("entries", 0)),
            str(decisions.get(DECISION_PASSED, 0)),
            str(decisions.get(DECISION_REJECTED, 0)),
            str(decisions.get(DECISION_NO_RESULT, 0)),
            str(decisions.get(DECISION_PENDING, 0)),
        ]
        values.extend(str(decisions.get(kind, 0)) for kind, _label in extra_columns)
        values.append(_md_cell(parameters_text(stage.get("parameters") or {})))
        lines.append(_md_row(values))
    lines.append("")
    lines.append("## 逐条结果")
    lines.append("")
    header = ["材料", "化学式", "原子"]
    for stage in stages:
        header.extend([f"{stage.get('id')} 判定", f"{stage.get('id')} E (eV)"])
    header.extend(["ΔE (末−首, meV)", "最终 Fmax (eV/Å)", "备注"])
    lines.append(_md_row(header))
    lines.append("|" + "---|" * len(header))
    for row in summary.get("rows") or []:
        cells = list(row.get("stages") or [])
        values = [
            row.get("entry_id", "?"),
            row.get("formula") or "-",
            str(row.get("num_sites") or "-"),
        ]
        for cell in cells:
            values.extend(
                [
                    str(cell.get("decision") or "—"),
                    _fmt_number(cell.get("energy_ev"), 6),
                ]
            )
        final = row.get("final") or {}
        values.extend(
            [
                _fmt_delta(row.get("delta_mev")),
                _fmt_number(final.get("max_force_ev_per_ang"), 4),
                _md_cell(row.get("note") or ""),
            ]
        )
        lines.append(_md_row(values))
    lines.append("")
    lines.append("## 合计")
    lines.append("")
    delta = counts.get("delta_mev") or {}
    lines.append(
        "- 判定（全部阶段合计）：通过 {}、筛掉 {}、没结果 {}、未就绪 {}".format(
            counts.get("passed", 0),
            counts.get("rejected", 0),
            counts.get("no_result", 0),
            counts.get("pending", 0),
        )
    )
    # C-1：只在这四类真的出现时才多一行（旧报告的渲染结果保持不变）
    unfinished = [
        (label, counts.get(key, 0))
        for key, label in (
            ("blocked", "阻断"),
            ("deferred", "延迟"),
            ("skipped", "跳过"),
            ("failed", "失败"),
        )
        if counts.get(key)
    ]
    if unfinished:
        lines.append(
            "- 未提交/失败（不参与分级）："
            + "、".join(f"{label} {value}" for label, value in unfinished)
        )
    # M1：从 CAS 回放的判定单独一行——它既不是"没提交也算失败"，也不是本运行真算的
    if counts.get(DECISION_CACHED):
        lines.append(f"- 缓存回放（未提交作业）：{counts.get(DECISION_CACHED, 0)} 条判定来自 CAS")
    lines.append(
        "- 作业 {} 个、计划机时 {:.1f} core·h".format(
            counts.get("steps", 0), float(counts.get("total_core_hours", 0.0))
        )
    )
    if delta.get("count"):
        lines.append(
            "- 级差（最终阶段 − 第一阶段）：{} 条，中位数 {:.2f} meV，范围 {:.2f} … {:.2f} meV".format(
                delta["count"], float(delta["median"]), float(delta["min"]), float(delta["max"])
            )
        )
    return "\n".join(lines) + "\n"


def render_csv(summary: dict[str, Any]) -> str:
    """机器用的汇总表：一行一条材料，列名带阶段前缀（``coarse_decision`` 这类）。"""
    stages = list(summary.get("stages") or [])
    header = ["entry_id", "formula", "num_sites"]
    for stage in stages:
        prefix = str(stage.get("id"))
        header.extend(
            [
                f"{prefix}_decision",
                f"{prefix}_energy_ev",
                f"{prefix}_max_force_ev_per_ang",
                f"{prefix}_run_id",
            ]
        )
    header.extend(["final_energy_ev", "delta_mev", "final_run_id", "note"])
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    for row in summary.get("rows") or []:
        cells = list(row.get("stages") or [])
        values = [
            row.get("entry_id", ""),
            row.get("formula") or "",
            "" if row.get("num_sites") is None else str(row.get("num_sites")),
        ]
        for cell in cells:
            values.extend(
                [
                    str(cell.get("decision") or ""),
                    _csv_number(cell.get("energy_ev")),
                    _csv_number(cell.get("max_force_ev_per_ang")),
                    str(cell.get("run_id") or ""),
                ]
            )
        final = row.get("final") or {}
        values.extend(
            [
                _csv_number(final.get("energy_ev")),
                _csv_number(row.get("delta_mev")),
                str(final.get("run_id") or ""),
                str(row.get("note") or ""),
            ]
        )
        writer.writerow(values)
    return buffer.getvalue()


def _input_label(value: Any) -> str:
    return "上一阶段 CONTCAR" if value == "previous" else "原始结构"


def _basename(value: Any) -> str:
    text = str(value or "")
    if not text:
        return "-"
    return text.replace("\\", "/").rstrip("/").split("/")[-1]


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _fmt_number(value: Any, digits: int) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def _fmt_delta(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value):+.2f}"


def _csv_number(value: Any) -> str:
    return "" if value is None else f"{float(value):.10g}"


def _md_cell(text: Any) -> str:
    return str(text or "").replace("|", "\\|")


def _md_row(values: list[str]) -> str:
    return "| " + " | ".join(values) + " |"
