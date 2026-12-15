"""共享工具：输入解析、计划展示、运行目录管理。

放在 ``cli/`` 是因为它要用到"所有内部包"（解析 YAML 输入 → 构造 ``Request``，
写计划 JSON → 用 ``state``），而 ``cli/`` 是唯一组合根（设计文档 §2.1 推论 1）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from assayer.engines.base import RenderOutput, ValidationContext
from assayer.models.calc import CalcPolicy, CalcSpec, Request
from assayer.models.material import (
    Dimensionality,
    MagneticOrder,
    MaterialSpec,
    Metallicity,
)
from assayer.models.plan import Diagnostic, ExecutionPlan, PlanStep, Severity

SEVERITY_STYLE = {
    Severity.INFO: "dim",
    Severity.WARNING: "yellow",
    Severity.ERROR: "bold red",
}


class InputError(ValueError):
    """输入 YAML/选项不合法（消息要能直接指出改哪一行）。"""


# ---------------------------------------------------------------------------
# 输入解析
# ---------------------------------------------------------------------------


def load_request(path: str | Path, *, platform: str | None = None) -> Request:
    """把声明式 YAML 编译成 :class:`Request`（设计文档 §3.1 A 入口）。"""
    target = Path(path)
    if not target.is_file():
        raise InputError(f"输入文件不存在：{target}")
    try:
        document = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise InputError(f"{target} 的 YAML 语法错误：{exc}") from exc
    return request_from_document(
        document,
        label=str(target),
        base_dir=target.parent,
        platform=platform,
    )


def request_from_document(
    document: Any,
    *,
    label: str,
    base_dir: Path,
    platform: str | None = None,
    material: MaterialSpec | None = None,
) -> Request:
    """把一份**已解析**的声明式文档编译成 :class:`Request`。

    ``material`` 给定时文档里的 ``material`` 段被忽略——``batch``（P4-01）就是
    这样把同一份请求模板套到每个材料上的：材料由批量入口决定，而 ``calculations`` /
    ``policy`` / ``platform`` 仍走**同一条**解析路径，单条请求与批量不会长出两套 schema。
    """
    if not isinstance(document, dict):
        raise InputError(f"{label} 的顶层必须是映射")

    resolved_material = (
        material
        if material is not None
        else _material_from_document(document, base_dir=base_dir, label=label)
    )
    calculations = calculations_from_document(document, label=label)
    platform_name = platform or document.get("platform") or ""
    if isinstance(platform_name, dict):  # 允许 platform: {name: ...} 的写法
        platform_name = platform_name.get("name", "")
    if not platform_name:
        raise InputError(
            f"{label} 没有指定平台：请在 YAML 里写 `platform: <name>`，或用 --platform 指定"
        )

    extra_policy = _policy_from_document(document.get("policy") or {})
    return Request(
        material=resolved_material,
        calculations=[
            _merge_policy(calc, extra_policy, document.get("calculations")) for calc in calculations
        ],
        platform=str(platform_name),
        project=document.get("project"),
        notes=document.get("notes"),
    )


def _material_from_document(
    document: dict[str, Any], *, base_dir: Path, label: str
) -> MaterialSpec:
    block = document.get("material")
    if not isinstance(block, dict):
        raise InputError(f"{label} 缺少 material 段")

    source = str(block.get("source") or "poscar").lower()
    structure_path = block.get("path")
    properties = dict(block.get("properties") or {})
    if source == "poscar":
        if not structure_path:
            raise InputError("material.source=poscar 时必须给 material.path")
        material = MaterialSpec.from_poscar(
            _resolve_path(str(structure_path), base_dir),
            magnetic=bool(properties.get("magnetic", False)),
        )
    elif source == "cif":
        if not structure_path:
            raise InputError("material.source=cif 时必须给 material.path")
        material = MaterialSpec.from_cif(
            _resolve_path(str(structure_path), base_dir),
            magnetic=bool(properties.get("magnetic", False)),
        )
    else:
        raise InputError(
            f"暂不支持 material.source={source!r}（单条请求支持 poscar / cif；"
            "批量材料走 `assayer batch`，见 P4-01）"
        )
    return apply_material_properties(material, properties)


def apply_material_properties(
    material: MaterialSpec, properties: dict[str, Any] | None
) -> MaterialSpec:
    """把 YAML 里的 ``material.properties`` 叠到材料上（单条请求与批量入口共用）。

    未声明的字段一律**不假设**：这里只做"用户声明了什么就覆盖什么"，推断仍由
    :class:`~assayer.models.material.MaterialSpec` 负责。
    """
    properties = dict(properties or {})
    if not properties:
        return material
    updates: dict[str, Any] = {}
    if "dimensionality" in properties:
        updates["dimensionality"] = Dimensionality(str(properties["dimensionality"]))
    if "metallicity" in properties:
        updates["metallicity"] = Metallicity(str(properties["metallicity"]))
    if "magnetic_order" in properties:
        updates["magnetic_order"] = MagneticOrder(str(properties["magnetic_order"]))
    for key in ("band_gap_ev", "magnetic", "magnetic_moments", "vdw_dominated", "charge_state"):
        if key in properties:
            updates[key] = properties[key]
    if "contains_f" in properties:
        updates["contains_f"] = bool(properties["contains_f"])
    if "contains_heavy" in properties:
        updates["contains_heavy"] = bool(properties["contains_heavy"])
    if "lattice_constant_a" in properties:
        updates["metadata"] = {
            **dict(material.metadata),
            "lattice_constant_a": properties["lattice_constant_a"],
        }
    if not updates:
        return material
    return material.model_copy(update=updates)


def calculations_from_document(document: dict[str, Any], *, label: str) -> list[CalcSpec]:
    """解析 ``calculations:`` 段（单条请求与批量模板共用同一份 schema）。"""
    block = document.get("calculations")
    if not isinstance(block, list) or not block:
        raise InputError(f"{label} 缺少 calculations 段（至少要有一项）")
    calculations: list[CalcSpec] = []
    for index, item in enumerate(block):
        if isinstance(item, str):
            calculations.append(CalcSpec(calculation_type=item))
            continue
        if not isinstance(item, dict) or "type" not in item:
            raise InputError(f"calculations[{index}] 必须是字符串或含 type 的映射")
        policy_block = dict(item.get("policy") or {})
        calculations.append(
            CalcSpec(
                calculation_type=str(item["type"]),
                requested_properties=[str(p) for p in item.get("properties") or []],
                policy=CalcPolicy.model_validate(policy_block),
                options=dict(item.get("options") or {}),
            )
        )
    return calculations


def _policy_from_document(block: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in block.items() if value is not None}


def _merge_policy(calc: CalcSpec, extra: dict[str, Any], raw_calculations: Any) -> CalcSpec:
    """顶层 ``policy:`` 作为所有计算的默认值（单条计算的 policy 优先）。"""
    if not extra:
        return calc
    merged = {**extra, **calc.policy.model_dump(exclude_none=True)}
    return calc.model_copy(update={"policy": CalcPolicy.model_validate(merged)})


def _resolve_path(value: str, base: Path) -> str:
    candidate = Path(value)
    if candidate.is_absolute():
        return str(candidate)
    relative_to_input = base / candidate
    if relative_to_input.exists():
        return str(relative_to_input)
    return str(candidate)


# ---------------------------------------------------------------------------
# 展示
# ---------------------------------------------------------------------------


def print_plan(console: Console, plan: ExecutionPlan, *, explain: bool = False) -> None:
    cache_line = ""
    if plan.cache_hits:
        cache_line = (
            f"\n[green]缓存命中[/green] {len(plan.cache_hits)} 个作业"
            f"（可省 {plan.cache_hit_core_hours:.1f} core·h；submit 默认跳过，--force 强制重算）"
        )
    console.print(
        Panel(
            Text.from_markup(
                f"[bold]计划[/bold] {plan.request_id}\n"
                f"平台 [cyan]{plan.platform}[/cyan]　"
                f"材料指纹 [dim]{plan.material_fingerprint[:16]}[/dim]\n"
                f"作业 {len(plan.steps)} 个　合计预估 "
                f"[bold]{plan.total_core_hours:.1f}[/bold] core·h\n"
                f"计划指纹 [dim]{plan.fingerprint[:16]}[/dim]" + cache_line
            ),
            title="assayer plan",
            border_style="cyan",
        )
    )

    table = Table(title="作业清单（按 stage 排序，同 stage 可并行）", show_lines=False)
    for column in ("Stage", "作业", "配方", "资源", "墙钟", "core·h", "cache_key", "缓存"):
        table.add_column(column, overflow="fold")
    for step in sorted(plan.steps, key=lambda s: (s.stage, s.id)):
        resources = f"{step.resource_request.nodes}×{step.resource_request.cores_per_node}"
        table.add_row(
            str(step.stage),
            step.id,
            f"{step.recipe_id} v{step.recipe_version}",
            resources,
            step.resource_request.walltime,
            f"{step.estimated_core_hours:.1f}",
            step.cache_key[:12],
            "[green]命中[/green]" if step.cache_hit else "",
        )
    console.print(table)

    for step in plan.steps:
        if step.modifier_reasons:
            console.print(f"[bold]{step.id}[/bold] 命中的物理修饰：")
            for reason in step.modifier_reasons:
                console.print(f"  • {reason}")

    print_diagnostics(console, plan.diagnostics)
    for step in plan.steps:
        if step.diagnostics:
            print_diagnostics(console, step.diagnostics, prefix=step.id)

    if explain:
        print_explanation(console, plan)


def print_diagnostics(
    console: Console, diagnostics: list[Diagnostic], *, prefix: str | None = None
) -> None:
    for diagnostic in diagnostics:
        style = SEVERITY_STYLE.get(diagnostic.severity, "white")
        label = f"{prefix} " if prefix else ""
        console.print(
            f"[{style}]{diagnostic.severity.value.upper()}[/{style}] "
            f"{label}[bold]{diagnostic.code}[/bold]：{diagnostic.message}"
        )
        if diagnostic.hint:
            console.print(f"    [dim]建议：{diagnostic.hint}[/dim]")


def print_explanation(console: Console, plan: ExecutionPlan) -> None:
    report = plan.selection_report
    console.print("\n[bold]选择器解释[/bold]")
    for note in report.notes:
        console.print(f"  [dim]{note}[/dim]")

    # 选择期的候选对比表（P1-06）：理由、风险、机时估计、淘汰原因
    payload = _first_selection_payload(plan)
    if payload:
        _print_selection_payload(console, payload)

    table = Table(show_header=True, header_style="bold")
    table.add_column("候选配方")
    table.add_column("版本")
    table.add_column("得分")
    table.add_column("机时")
    table.add_column("理由 / 风险")
    for score in report.ranked:
        hours = (
            f"{score.estimated_core_hours:.1f}" if score.estimated_core_hours is not None else "-"
        )
        bits = list(score.reasons[:1])
        if score.risks:
            bits.append("风险：" + score.risks[0])
        table.add_row(
            score.recipe_id,
            score.recipe_version,
            f"{score.total:.1f}",
            hours,
            "；".join(bits) or "-",
        )
    if report.ranked:
        console.print(table)
    for score in report.rejected:
        console.print(f"  [red]淘汰[/red] {score.recipe_id}：{'；'.join(score.rejection_reasons)}")
    console.print(f"  置信度 {report.confidence:.2f}")
    if report.requires_explicit_selection:
        console.print("  [yellow]候选接近，需要显式 --select 指定[/yellow]")

    console.print("\n[bold]参数解析轨迹[/bold]")
    for step in plan.steps:
        trace = (step.extra or {}).get("resolution_trace") or {}
        if not trace:
            continue
        console.print(f"  [bold]{step.id}[/bold]")
        for modifier in trace.get("modifiers", []):
            flag = "✔" if modifier.get("applied") else "✘"
            console.print(
                f"    {flag} {modifier.get('when')} → {modifier.get('set')}"
                f"  [dim]{modifier.get('reason') or '（未声明 reason）'}[/dim]"
            )
        for conflict in trace.get("conflicts", []):
            console.print(f"    ! 覆盖 {conflict['key']}：保留 {conflict['kept_from']} 的值")


def _first_selection_payload(plan: ExecutionPlan) -> dict[str, Any]:
    """计划里第一份"选择解释"载荷（``PlanStep.extra["selection"]``）。

    同一份事实被投影了两次：``selection_report``（稳定字段，可跨会话重读）与
    ``extra["selection"]``（完整视图，含打分明细与 modifier 轨迹）。
    这里用后者把 `plan --explain` 变得像 `assayer recipes list --score` 一样可审查。
    """
    for step in plan.steps:
        payload = (step.extra or {}).get("selection")
        if isinstance(payload, dict) and payload.get("candidates"):
            return payload
    return {}


def _print_selection_payload(console: Console, payload: dict[str, Any]) -> None:
    for candidate in payload["candidates"]:
        factors = candidate.get("factors") or {}
        detail = "  ".join(f"{name}={value:.2f}" for name, value in sorted(factors.items()))
        console.print(
            f"  [bold]{candidate['recipe_id']}[/bold] 得分 {candidate['total']:.1f}"
            f"　[dim]{detail}[/dim]"
        )
        for reason in candidate.get("reasons", [])[:3]:
            console.print(f"    • {reason}")
        for risk in candidate.get("risks", [])[:2]:
            console.print(f"    [yellow]风险[/yellow] {risk}")
    closure = payload.get("closure") or []
    if closure:
        console.print(f"  依赖闭包（拓扑序）：{' → '.join(closure)}")


# ---------------------------------------------------------------------------
# 渲染（``submit`` 与断点续算共用同一条路径，避免两侧分叉）
# ---------------------------------------------------------------------------


def material_of_step(step: PlanStep) -> MaterialSpec:
    """作业对应的材料（从 ``extra["render_doc"]`` 还原；``plan.json`` 往返后是 dict）。"""
    render_doc = (step.extra or {}).get("render_doc") or {}
    payload = render_doc.get("material")
    if payload is None:
        raise InputError(f"作业 {step.id} 的 render_doc 缺少材料信息，无法渲染 POSCAR")
    if isinstance(payload, MaterialSpec):
        return payload
    return MaterialSpec.model_validate(payload)


def render_step(engine: Any, step: PlanStep) -> RenderOutput:
    """把一个 ``PlanStep`` 渲染成 VASP 四件套（纯本地操作）。"""
    output: RenderOutput = engine.render(step, render_context_for(step))
    return output


def render_context_for(step: PlanStep) -> ValidationContext:
    """构造渲染/校验上下文（材料、参数、POTCAR 变体、k 密度目标）。"""
    parameters = dict(step.resolved_parameters or {})
    return ValidationContext(
        material=material_of_step(step),
        step=step,
        parameters=parameters,
        render_doc=(step.extra or {}).get("render_doc"),
        enmax=dict(parameters.get("enmax") or {}),
        pseudopotentials=dict(parameters.get("potcar_variants") or {}),
        kpoint_density_target=parameters.get("kpoints_density"),
    )


def read_heartbeat(adapter: Any, remote_dir: str, *, attempts: int = 3) -> tuple[str, str]:
    """读该作业自己目录里的 ``.assayer_status``（无调度器平台的终态信号）。

    返回 ``(心跳内容, 失败原因)``。心跳是"作业已结束"的**唯一**可靠信号：提交脚本在
    **任何**终止路径上追加 ``EXIT_CODE=``——不只是引擎算完（P1 之前只有"计算本体结束"
    那条路径写，``prepare: [geometry]``/POTCAR 拼装失败时作业实际已经停了，心跳却
    永远缺 ``EXIT_CODE``，见 PL-2/PL-3）。读不到就说明还在跑（或从未启动），两种情况
    都**不该**推进状态。

    ⚠️ 这里**不能吞掉所有异常**：第一版写成 ``except Exception: return ""``，
    结果"传输层报错"与"作业还在跑"长得一模一样，作业永远停在 QUEUED 而看不出原因。
    现在把失败原因一起返回，由调用方记进证据并提示。

    ⚠️ 还要**重试**：2026-10-01 实测到一次读空——``status --poll`` 在作业已经写出
    ``EXIT_CODE=0`` 之后仍显示 QUEUED（下一次手动读就正常）。单次失败不该等同于
    "还在跑"，否则轮询会随机漏掉已完成的作业。

    放在 ``cli/common`` 是因为 ``status --poll`` 与 ``fetch`` 都要用它：三源判定里的
    "调度器状态"在无调度器平台上只能由心跳提供，两边口径必须一致。
    """
    note = "心跳文件为空或不存在（作业可能仍在运行）"
    for attempt in range(1, max(1, attempts) + 1):
        payload = adapter.fetch_text_files(remote_dir, [".assayer_status"], full=True)
        text = str(payload.get(".assayer_status") or "")
        if text:
            # ⚠️ 只有写出 ``EXIT_CODE=`` 才算**终态**。脚本一开始就会写
            # ``STARTED_AT``/``STAGED=…``，把"文件存在"当成"作业结束"会让
            # 每个还在跑的长作业在第一次轮询时被判 FAILED（2026-11-22 真实
            # 算例：DOS 步跑了十几分钟，第一次 --poll 就落成 FAILED）。
            if "EXIT_CODE=" in text:
                return text, ""
            note = "心跳已写入（含 STARTED_AT）但尚无 EXIT_CODE：作业仍在运行"
            return "", note
        note = f"心跳文件为空或不存在（第 {attempt}/{attempts} 次尝试；作业可能仍在运行）"
    return "", note


def files_from_render_output(output: RenderOutput, step: PlanStep) -> dict[str, str | bytes]:
    """取渲染产出的文件表，并把 POTCAR 内容哈希回填进参数/额外字段。

    回填是 ``submit`` 既有的行为（provenance 与 cache_key 用它），断点续算也必须
    有同样的行为——否则同一次运行里两条路径的 provenance 会不一样。
    """
    files = dict(output.files)
    if output.pseudopotential_hash:
        step.resolved_parameters["pseudopotential_hash"] = output.pseudopotential_hash
        step.extra["pseudopotential_hash"] = output.pseudopotential_hash
    return files


# ---------------------------------------------------------------------------
# 运行目录
# ---------------------------------------------------------------------------


def write_plan_artifacts(plan: ExecutionPlan, directory: Path) -> dict[str, Path]:
    """把计划与输入写进运行目录（``.assayer/runs/<run_id>/``）。"""
    directory.mkdir(parents=True, exist_ok=True)
    plan_path = directory / "plan.json"
    plan_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    summary_path = directory / "plan.txt"
    summary_path.write_text(plan.summary() + "\n", encoding="utf-8")
    inputs_dir = directory / "inputs"
    inputs_dir.mkdir(exist_ok=True)
    for step in plan.steps:
        render_doc = (step.extra or {}).get("render_doc") or {}
        for document in render_doc.get("files", []):
            target = inputs_dir / f"{_safe(step.id)}.{document['filename']}"
            payload = json.dumps(document.get("sections"), ensure_ascii=False, indent=2)
            target.write_text(payload, encoding="utf-8")
    return {"plan": plan_path, "summary": summary_path, "inputs": inputs_dir}


def _safe(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_." else "_" for char in value)


def load_plan(path: str | Path) -> ExecutionPlan:
    return ExecutionPlan.model_validate_json(Path(path).read_text(encoding="utf-8"))
