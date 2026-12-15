"""assayer 命令行入口（设计文档 §11）。

``assayer`` = 验方：把「材料 + 想算什么 + 在哪台超算」编译成可审查的作业 DAG，
再投递、轮询，并按三源证据判定是否**真算对**。

命令按职责分族（**完整命令树以 ``assayer --help`` 为准**；这里不抄清单——
按命令逐条罗列的版本过期得比代码快）：

* **规划与提交**：``plan`` / ``submit`` / ``status`` / ``fetch`` / ``cancel`` /
  ``reconcile``（认领远端已有作业，崩溃/手工提交后用）；
* **结果消费**：``results``（看板）/ ``export``（结构化导出）/ ``plot``（出图）；
* **配方与平台**：``recipes list`` / ``platforms list``；
* **稳定性分析**：``stability formation|surface|defect|hull``；
* **批量与工作流**：``batch expand|plan|run``、``workflow list|plan|run|summary``；
* **物性分析**：按分析结果族各有一条命令（如 ``elastic`` / ``optics`` /
  ``phonon`` / ``neb`` / ``coverage``……），子命令与选项全以 ``--help`` 为准；
* **运维**：``doctor``（环境与配置自检）/ ``keyring``（凭据管理）。

全局选项（``--project`` / ``--home`` / ``--platform``）**优先于**配置文件，
对应设计文档 §10.1 的配置优先级。
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Any, cast

import typer
from rich.console import Console
from rich.traceback import install as install_rich_traceback

from assayer import __version__
from assayer.cli import common
from assayer.cli.context import AppContext, ConfigError, build_context
from assayer.state.guards import ConvergenceGuardError, PlanGuardError, QuotaExceededError


def _force_utf8_stdout() -> None:
    """Windows 控制台默认代码页（cp936/cp1252）会把中文帮助文本打成乱码。

    这里只调整 **Python 侧**的输出编码（``reconfigure`` 是 3.7+ 的标准做法），
    不改终端设置、不写任何全局环境变量；重定向到文件时同样按 UTF-8 落地。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            with contextlib.suppress(ValueError, OSError):  # pragma: no cover - 非文本流
                reconfigure(encoding="utf-8", errors="replace")


_force_utf8_stdout()

app = typer.Typer(
    name="assayer",
    help="验方 Assayer —— 配方驱动的材料 DFT 编译与验收系统",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
)
recipes_app = typer.Typer(help="配方库：浏览、过滤、查看适用条件", no_args_is_help=True)
platforms_app = typer.Typer(help="平台：已配置的集群与本地环境", no_args_is_help=True)
stability_app = typer.Typer(
    help="稳定性评估：形成能 / 表面能 / 缺陷形成能与跃迁能级 / 相图凸包（多作业相减）",
    no_args_is_help=True,
)
batch_app = typer.Typer(
    help="批量入口：批量材料（glob/目录 或 MP 本地 summary 查询）→ 请求列表 → 逐条规划（P4-01）",
    no_args_is_help=True,
)
workflow_app = typer.Typer(
    help="分级筛选工作流：先 GGA 粗筛、通过筛选的再升级（P4-04）",
    no_args_is_help=True,
)
app.add_typer(recipes_app, name="recipes")
app.add_typer(platforms_app, name="platforms")
app.add_typer(stability_app, name="stability")
app.add_typer(batch_app, name="batch")
app.add_typer(workflow_app, name="workflow")

console = Console()
install_rich_traceback(show_locals=False)

EXIT_USAGE = 2
EXIT_FAILURE = 1


def _show_version(value: bool) -> bool:
    """``--version`` 的**处理器**：必须在"缺子命令"判定之前生效。

    Typer/Click 的组命令先解析参数、再解析子命令；把打印写在回调函数体里，
    ``assayer --version``（没有子命令）会先被 Click 判成 ``Missing command``
    （实测）。``is_eager=True`` + 参数回调是在**解析阶段**执行的，
    这时退出才轮不到那条判定。
    """
    if value:
        console.print(f"assayer {__version__}")
        raise typer.Exit(code=0)
    return value


# ---------------------------------------------------------------------------
# 全局回调：装配上下文
# ---------------------------------------------------------------------------


@app.callback()
def main(
    ctx: typer.Context,
    project: Path | None = typer.Option(
        None,
        "--project",
        help="项目级目录本身（不拼 .assayer；默认 <当前目录>\\.assayer）",
        show_default=False,
    ),
    home: Path | None = typer.Option(
        None,
        "--home",
        help="用户级 .assayer 根目录；默认 %USERPROFILE%/.assayer",
        show_default=False,
    ),
    platform: str | None = typer.Option(
        None, "--platform", help="默认平台名（覆盖 YAML 里的 platform 字段）", show_default=False
    ),
    version: bool = typer.Option(
        False,
        "--version",
        help="打印版本后退出",
        is_eager=True,
        callback=_show_version,
    ),
) -> None:
    """全局选项：它们在所有子命令之前生效。"""
    if version:  # pragma: no cover - 已被 _show_version 提前拦下
        console.print(f"assayer {__version__}")
        raise typer.Exit(code=0)
    try:
        context = build_context(project_dir=project, home=home, platform=platform)
    except ConfigError as exc:
        console.print(f"[bold red]配置错误[/bold red]：{exc}")
        raise typer.Exit(code=EXIT_USAGE) from exc
    for warning in context.warnings:
        console.print(f"[yellow]配置告警[/yellow]：{warning}")
    ctx.obj = {"context": context, "default_platform": platform, "console": console}


def _context(ctx: typer.Context) -> AppContext:
    if not isinstance(ctx.obj, dict) or "context" not in ctx.obj:
        console.print("[red]内部错误：运行上下文未初始化[/red]")
        raise typer.Exit(code=EXIT_FAILURE)
    return cast(AppContext, ctx.obj["context"])


def _guard(action: str, function: Any, *args: Any, **kwargs: Any) -> int:
    """统一错误处理：把领域异常翻译成可读信息 + 稳定退出码。"""
    try:
        return int(function(*args, **kwargs))
    except (common.InputError, FileNotFoundError, KeyError, LookupError, ValueError) as exc:
        console.print(f"[bold red]{action} 失败[/bold red]：{exc}")
        return EXIT_USAGE
    except (ConfigError, PlanGuardError, ConvergenceGuardError, QuotaExceededError) as exc:
        console.print(f"[bold red]{action} 被架构判据拒绝[/bold red]：{exc}")
        return EXIT_FAILURE
    except Exception as exc:
        console.print(f"[bold red]{action} 出错[/bold red]：{type(exc).__name__}: {exc}")
        return EXIT_FAILURE


# ---------------------------------------------------------------------------
# plan / submit / status / fetch
# ---------------------------------------------------------------------------


@app.command("plan")
def plan_command(
    ctx: typer.Context,
    input_path: Path = typer.Argument(..., metavar="CALC.YAML", help="计算请求 YAML"),
    platform: str | None = typer.Option(None, "--platform", help="覆盖 YAML 里的平台"),
    explain: bool = typer.Option(False, "--explain", help="打印选择器打分明细与参数解析轨迹"),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印计划（供脚本消费）"),
    select: list[str] = typer.Option(
        None, "--select", help="显式指定，如 --select recipe=band_structure"
    ),
    force: bool = typer.Option(False, "--force", help="忽略 CAS 命中判定（计划按全部重算生成）"),
) -> None:
    """规划：产出作业 DAG 与选择理由，**不连接远端、不提交**。"""
    from assayer.cli.commands.plan import run_plan

    context = _context(ctx)
    code = _guard(
        "plan",
        run_plan,
        context,
        input_path=str(input_path),
        console=console,
        platform=platform,
        explain=explain,
        json_output=json_output,
        select=list(select or []),
        force=force,
    )
    raise typer.Exit(code=code)


@app.command("submit")
def submit_command(
    ctx: typer.Context,
    input_path: Path | None = typer.Argument(None, metavar="CALC.YAML", help="计算请求 YAML"),
    plan_path: Path | None = typer.Option(
        None, "--plan", help="复用已审查过的 plan.json（推荐：先 plan 再 submit）"
    ),
    platform: str | None = typer.Option(None, "--platform", help="覆盖 YAML 里的平台"),
    only: list[str] = typer.Option(None, "--only", help="只提交指定作业（step 名或完整 id）"),
    yes: bool = typer.Option(False, "--yes", "-y", help="跳过确认"),
    dry_run: bool = typer.Option(False, "--dry-run", help="只渲染并落盘，不连接远端"),
    force: bool = typer.Option(False, "--force", help="忽略 CAS 命中，强制重算"),
) -> None:
    """提交：必须消费 plan() 的产物（没有 --plan 就当场规划）。"""
    from assayer.cli.commands.submit import run_submit

    context = _context(ctx)
    code = _guard(
        "submit",
        run_submit,
        context,
        console=console,
        input_path=str(input_path) if input_path else None,
        plan_path=str(plan_path) if plan_path else None,
        platform=platform,
        only=list(only or []),
        yes=yes,
        dry_run=dry_run,
        force=force,
    )
    raise typer.Exit(code=code)


@app.command("status")
def status_command(
    ctx: typer.Context,
    run_id: str | None = typer.Argument(None, help="运行 id；省略则用最近一次"),
    all_runs: bool = typer.Option(
        False,
        "--all",
        help="跨运行汇总；配 --poll 会逐个运行从 SQLite 重建内存态并接管未终态作业（崩溃恢复）",
    ),
    poll: bool = typer.Option(False, "--poll", help="真正查询远端并更新状态"),
    no_write: bool = typer.Option(False, "--no-write", help="只判定不写结果库（排查用）"),
) -> None:
    """查看作业状态；``--poll`` 时执行三源交叉判定（并对 TIMEOUT/NODE_FAIL 自动续算）。

    ``--all --poll`` 是控制器崩溃/重启后的接管入口（设计文档 §6「崩溃恢复」）。
    """
    from assayer.cli.commands.status import run_status

    context = _context(ctx)
    code = _guard(
        "status",
        run_status,
        context,
        console=console,
        run_id=run_id,
        show_all=all_runs,
        poll=poll,
        write_results=not no_write,
    )
    raise typer.Exit(code=code)


@app.command("fetch")
def fetch_command(
    ctx: typer.Context,
    run_id: str | None = typer.Argument(None, help="运行 id；省略则用最近一次"),
    step: str | None = typer.Option(None, "--step", help="只处理指定作业"),
    files: list[str] = typer.Option(None, "--files", help="指定要拉回的文件名（可多次）"),
    force: bool = typer.Option(False, "--force", help="忽略缓存命中判定"),
) -> None:
    """拉回结果、落 CAS、解析能量与力（非收敛结果不写结果库）。"""
    from assayer.cli.commands.fetch import run_fetch

    context = _context(ctx)
    code = _guard(
        "fetch",
        run_fetch,
        context,
        console=console,
        run_id=run_id,
        step=step,
        files=list(files or []),
        force=force,
    )
    raise typer.Exit(code=code)


@app.command("plot")
def plot_command(
    ctx: typer.Context,
    run_id: str | None = typer.Argument(None, help="运行 id；省略则用最近一次"),
    kind: list[str] = typer.Option(
        None, "--kind", help="图类型：band / dos（可多次，或写成 band,dos）"
    ),
    step: str | None = typer.Option(None, "--step", help="只对指定作业出图"),
    out: Path | None = typer.Option(None, "--out", help="输出目录（默认 <run>/analysis）"),
    pdos: list[str] = typer.Option(
        None, "--pdos", help="要画的分元素/分轨道 PDOS，如 Si:s / Si:p / O:p（可多次）"
    ),
    window: float = typer.Option(6.0, "--window", help="能量窗口 ±eV（默认 6）"),
    dpi: int = typer.Option(150, "--dpi", help="图片分辨率"),
) -> None:
    """出图：从已拉回的 EIGENVAL/DOSCAR 生成能带图与 DOS/PDOS 图。"""
    from assayer.cli.commands.plot import run_plot

    context = _context(ctx)
    code = _guard(
        "plot",
        run_plot,
        context,
        console=console,
        run_id=run_id,
        kinds=list(kind or []),
        step=step,
        out_dir=str(out) if out else None,
        pdos=list(pdos or []),
        energy_window_ev=window,
        dpi=dpi,
    )
    raise typer.Exit(code=code)


@app.command("reconcile")
def reconcile_command(
    ctx: typer.Context,
    run_id: str | None = typer.Argument(None, help="运行 id；省略则跨全部运行"),
    adopt: list[str] = typer.Option(
        None, "--adopt", help="认领远端已有作业号：<step_id>=<job_id>（可多次）"
    ),
    resubmit: list[str] = typer.Option(
        None, "--resubmit", help="确认远端没有该作业后重提：<step_id>（可多次）"
    ),
) -> None:
    """处理"提交过但说不清"的作业（P2-07）：默认只列出，``--adopt``/``--resubmit`` 才动手。"""
    from assayer.cli.commands.reconcile import run_reconcile

    context = _context(ctx)
    code = _guard(
        "reconcile",
        run_reconcile,
        context,
        console=console,
        run_id=run_id,
        adopt=list(adopt or []),
        resubmit=list(resubmit or []),
    )
    raise typer.Exit(code=code)


@app.command("results")
def results_command(
    ctx: typer.Context,
    run_id: str | None = typer.Argument(
        None, help="运行 id；省略则用最近一次（或配 --all/--batch）"
    ),
    all_runs: bool = typer.Option(False, "--all", help="全部运行（高通量筛选的看板）"),
    batch: Path | None = typer.Option(
        None, "--batch", help="只汇总某个批次：batch plan/run 写出的清单 JSON"
    ),
    failed: bool = typer.Option(False, "--failed", help="只看失败记录（未收敛结果的去向）"),
) -> None:
    """结果看板：运行表 + 结果表 + 失败表 + 合计（只读，**不连远端**）。"""
    from assayer.cli.commands.summary import run_results

    context = _context(ctx)
    code = _guard(
        "results",
        run_results,
        context,
        console=console,
        run_id=run_id,
        show_all=all_runs,
        batch_path=batch,
        failed_only=failed,
    )
    raise typer.Exit(code=code)


@app.command("export")
def export_command(
    ctx: typer.Context,
    run_id: str | None = typer.Argument(
        None, help="运行 id；省略则用最近一次（或配 --all/--batch）"
    ),
    output: Path | None = typer.Option(None, "--output", "-o", help="输出文件（默认打印到终端）"),
    fmt: str = typer.Option(
        "json",
        "--format",
        "-f",
        help="导出格式：json（含 provenance/失败/批次信息）或 csv（一行一条结果）",
    ),
    all_runs: bool = typer.Option(False, "--all", help="导出全部运行"),
    batch: Path | None = typer.Option(
        None, "--batch", help="只导出某个批次：batch plan/run 写出的清单 JSON"
    ),
) -> None:
    """结构化导出（含 provenance 与失败记录）：单运行 / 整批 / 全部，json 或 csv。"""
    from assayer.cli.commands.summary import run_export

    context = _context(ctx)
    code = _guard(
        "export",
        run_export,
        context,
        console=console,
        run_id=run_id,
        show_all=all_runs,
        batch_path=batch,
        fmt=fmt,
        output=output,
    )
    raise typer.Exit(code=code)


@app.command("cancel")
def cancel_command(
    ctx: typer.Context,
    run_id: str = typer.Argument(..., help="运行 id"),
    step: str | None = typer.Option(None, "--step", help="只取消指定作业"),
) -> None:
    """取消远端作业（并落审计）。"""
    context = _context(ctx)
    record = context.store.load_run(run_id)
    if record is None:
        console.print(f"[red]找不到运行 {run_id}[/red]")
        raise typer.Exit(code=EXIT_FAILURE)
    adapter = context.platform_adapter(record.platform)
    from assayer.models.state import JobState
    from assayer.state.machine import JobStateMachine

    machine = JobStateMachine(run_id, context.store, platform=record.platform)
    jobs = [job for job in machine.jobs() if not step or job.step_id == step]
    if not jobs:
        console.print("[yellow]没有匹配的作业[/yellow]")
        raise typer.Exit(code=EXIT_FAILURE)
    for job in jobs:
        if not job.remote_job_id:
            continue
        adapter.cancel(
            str(job.remote_job_id),
            remote_dir=str(job.remote_dir) if job.remote_dir else None,
        )
        from assayer.models.state import can_transition

        if can_transition(job.state, JobState.CANCELLED):
            machine.transition(job.step_id, JobState.CANCELLED, reason="用户取消")
        context.store.append_audit(
            "cancel",
            {
                "run_id": run_id,
                "step_id": job.step_id,
                "platform": record.platform,
                "detail": f"远端作业 {job.remote_job_id}",
                "state_before": job.state.value,
                # 设计文档 §8.2：审计要能追到"哪个作业、拿什么参数指纹取消的"
                "cache_key": job.cache_key,
                "plan_fingerprint": record.plan_fingerprint,
                "remote_job_id": job.remote_job_id,
                "scheduler": adapter.scheduler,
            },
        )
        console.print(f"已取消 {job.step_id}（作业号 {job.remote_job_id}）")
    raise typer.Exit(code=0)


# ---------------------------------------------------------------------------
# recipes / platforms / doctor
# ---------------------------------------------------------------------------


@recipes_app.command("list")
def recipes_list_command(
    ctx: typer.Context,
    calculation_type: str | None = typer.Option(
        None, "--type", help="按计算类型过滤（设计文档 §5 的十二类）"
    ),
    poscar: Path | None = typer.Option(
        None, "--for", help="针对某个 POSCAR 判定命中/淘汰（会打印淘汰规则）"
    ),
    show: str | None = typer.Option(None, "--show", help="查看单个配方的完整定义"),
    engine: str | None = typer.Option(None, "--engine", help="按引擎过滤（默认取平台配置）"),
    layer: str | None = typer.Option(
        None, "--layer", help="按来源层过滤：builtin / user / project（设计文档 §3.2.1 分层覆盖）"
    ),
    score: bool = typer.Option(
        False,
        "--score",
        help="--for 且 --type 时打印打分明细（因子 × 权重 + 惩罚项）",
    ),
) -> None:
    """列出配方；``--for [--type]`` 时跑选择核心并输出命中/淘汰/打分的**依据**。"""
    from assayer.cli.commands.recipes import run_recipes_list

    context = _context(ctx)
    code = _guard(
        "recipes list",
        run_recipes_list,
        context,
        console=console,
        calculation_type=calculation_type,
        poscar=str(poscar) if poscar else None,
        show=show,
        engine=engine,
        layer=layer,
        scored=score,
    )
    raise typer.Exit(code=code)


@platforms_app.command("list")
def platforms_list_command(ctx: typer.Context) -> None:
    """列出已配置的平台及其来源文件（排查"我改的配置为什么没生效"）。"""
    from rich.table import Table

    context = _context(ctx)
    table = Table(title="已配置平台")
    for column in (
        "名称",
        "调度器",
        "容器",
        "引擎",
        "主机",
        "分区",
        "每节点核",
        "机时上限",
        "来源",
    ):
        table.add_column(column, overflow="fold")
    for name in context.platform_names():
        spec = context.platforms[name]
        table.add_row(
            name,
            spec.scheduler,
            # 容器是平台属性（P5-03）：列在这里，"我配的容器为什么没生效"就能一眼看到
            spec.env.container.runtime if spec.env.container else "—",
            spec.engine,
            spec.connection.target,
            spec.resources.default_partition,
            str(spec.resources.cores_per_node),
            spec.resources.walltime_max,
            context.platform_source.get(name, "?"),
        )
    console.print(table)
    raise typer.Exit(code=0)


@app.command("keyring")
def keyring_command(
    ctx: typer.Context,
    action: str = typer.Argument("status", help="status | set | remove"),
    entry: str | None = typer.Argument(None, help="索引名（默认取平台配置的 keyring_entry）"),
    platform: str | None = typer.Option(None, "--platform", help="用哪个平台配置的索引名"),
) -> None:
    """管理**密钥口令**（存进系统凭据管理器，绝不写进 YAML；设计文档 §8.2）。

    ``asyncssh`` 传输后端在进程内解密私钥，需要口令；这条命令就是给它准备凭据的。
    索引名默认取自平台配置；解析不出平台时**不猜**：请显式给索引名或用 ``--platform``。
    """
    from assayer.platforms.ssh.credentials import (
        CredentialError,
        default_keyring_entry,
        delete_key_passphrase,
        has_key_passphrase,
        store_key_passphrase,
    )

    context = _context(ctx)
    if entry is not None:
        # 显式给了索引名就用它：不解析平台，避免"在 A 平台配置下读写别的平台凭据"。
        resolved = entry
    else:
        # 索引名的唯一来源是平台配置：解析失败必须报错，**绝不猜**。旧实现这里
        # `except Exception` 静默回落到硬编码的旧默认平台名，用户配 A 平台却
        # 可能把口令写进别的平台的凭据索引——这是典型的静默降级。
        try:
            spec = context.platform(platform)
        except ConfigError as exc:
            console.print(
                f"[bold red]无法确定索引名[/bold red]：{exc}\n"
                f"请显式给出索引名（assayer keyring {action} <索引名>），"
                "或用 --platform 指定平台。"
            )
            raise typer.Exit(code=EXIT_USAGE) from exc
        resolved = spec.connection.keyring_entry or default_keyring_entry(spec.name)

    if action == "status":
        has = has_key_passphrase(resolved)
        console.print(
            f"索引 [bold]{resolved}[/bold]："
            + ("[green]已设置[/green]（口令不回显）" if has else "[yellow]未设置[/yellow]")
        )
        raise typer.Exit(code=0)

    if action == "set":
        passphrase = typer.prompt(
            f"请输入 {resolved} 的密钥口令（不回显）",
            hide_input=True,
            default="",
            show_default=False,
        )
        try:
            store_key_passphrase(resolved, passphrase)
        except CredentialError as exc:
            console.print(f"[red]写入失败[/red]：{exc}")
            raise typer.Exit(code=EXIT_FAILURE) from exc
        console.print(f"已写入系统凭据管理器：服务 assayer / 索引 {resolved}")
        raise typer.Exit(code=0)

    if action == "remove":
        removed = delete_key_passphrase(resolved)
        console.print(f"索引 {resolved}：" + ("已删除" if removed else "本来就不存在"))
        raise typer.Exit(code=0)

    console.print(f"[red]未知动作 {action!r}[/red]；可用：status / set / remove")
    raise typer.Exit(code=EXIT_USAGE)


@app.command("doctor")
def doctor_command(
    ctx: typer.Context,
    platform: str | None = typer.Option(None, "--platform", help="检查哪个平台"),
    remote: bool = typer.Option(False, "--remote", help="连接远端检查 SSH/密钥/模块/POTCAR/可写"),
    write_enmax: Path | None = typer.Option(
        None, "--write-enmax-index", help="从 POTCAR_ROOT 生成权威 ENMAX 索引（只写索引与哈希）"
    ),
) -> None:
    """自检：本机环境、配置、配方、传输后端、密钥口令、POTCAR；``--remote`` 时连远端。"""
    from assayer.cli.commands.doctor import run_doctor

    context = _context(ctx)
    code = _guard(
        "doctor",
        run_doctor,
        context,
        console=console,
        platform=platform,
        remote=remote,
        write_enmax=str(write_enmax) if write_enmax else None,
    )
    raise typer.Exit(code=code)


@stability_app.command("formation")
def stability_formation_command(
    ctx: typer.Context,
    phase: str = typer.Option(
        ..., "--phase", help="相的计算来源：run:<run_id>[@<step>] / dir:<含 OUTCAR 的目录>"
    ),
    reference: list[str] = typer.Option(
        None,
        "--reference",
        help="元素=SPEC（SPEC 为 <浮点数> 时按 eV/原子 解释，见 --mu 说明；可多次）",
    ),
    expect: float | None = typer.Option(
        None, "--expect", help="期望形成能（eV/atom）：用于与已知值对照，超出容差给诊断"
    ),
    tolerance: float = typer.Option(0.05, "--tolerance", help="--expect 的容差（eV/atom）"),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印结论（含输入与诊断）"),
    out: str | None = typer.Option(None, "--out", help="把结论 JSON 写入文件"),
) -> None:
    """形成能 ``E_f = E_相 − Σ n_i·μ_i``（相 vs 元素基态，同泛函/同 ENCUT 才可比）。"""
    from assayer.cli.commands.stability import run_stability_formation

    context = _context(ctx)
    code = _guard(
        "stability formation",
        run_stability_formation,
        context,
        console=console,
        phase=phase,
        references=list(reference or []),
        expect_per_atom=expect,
        tolerance=tolerance,
        json_output=json_output,
        out=out,
    )
    raise typer.Exit(code=code)


@stability_app.command("surface")
def stability_surface_command(
    ctx: typer.Context,
    slab: str = typer.Option(..., "--slab", help="板层的计算来源：run:<id>[@step] / dir:<path>"),
    bulk: str = typer.Option(..., "--bulk", help="体相参考：run:<id>[@step] / dir:<path>"),
    surfaces: int = typer.Option(2, "--surfaces", help="表面个数：对称板层 2，单面 1"),
    mu: list[str] = typer.Option(
        None, "--mu", help="非化学计量板层的元素化学势 元素=SPEC（eV/原子 或 run:<id>；可多次）"
    ),
    expect: float | None = typer.Option(None, "--expect", help="期望表面能（J/m²）"),
    tolerance: float = typer.Option(0.2, "--tolerance", help="--expect 的容差（J/m²）"),
    vacuum_min: float = typer.Option(15.0, "--vacuum-min", help="可接受的真空层下限（Å）"),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印结论"),
    out: str | None = typer.Option(None, "--out", help="把结论 JSON 写入文件"),
) -> None:
    """表面能 ``γ = [E_slab − Σ n_i·μ_i] / (N_surf·A)``（真空沿 c 轴，面积 |a×b|）。"""
    from assayer.cli.commands.stability import run_stability_surface

    context = _context(ctx)
    code = _guard(
        "stability surface",
        run_stability_surface,
        context,
        console=console,
        slab=slab,
        bulk=bulk,
        surfaces=surfaces,
        mu=list(mu or []),
        expect_j_per_m2=expect,
        tolerance=tolerance,
        vacuum_min=vacuum_min,
        json_output=json_output,
        out=out,
    )
    raise typer.Exit(code=code)


@stability_app.command("defect")
def stability_defect_command(
    ctx: typer.Context,
    bulk: str = typer.Option(..., "--bulk", help="体相参考：run:<id>[@step] / dir:<path>"),
    defect: list[str] = typer.Option(
        None,
        "--defect",
        help="电荷态=SPEC（如 0=run:Si-v0 / +1=run:Si-v1；可多次 = 多电荷态给跃迁能级）",
    ),
    mu: list[str] = typer.Option(
        None,
        "--mu",
        help="元素=SPEC：Δn 非零的元素都要给 μ（eV/原子 或 run:<id>；可多次）",
    ),
    e_fermi: float = typer.Option(
        0.0, "--e-fermi", help="费米能（相对体相 VBM，eV）；默认 0 = VBM"
    ),
    vbm: float | None = typer.Option(
        None, "--vbm", help="体相 VBM 的绝对能量（eV，来自 EIGENVAL/DOSCAR）：带电缺陷必填"
    ),
    align_window: str | None = typer.Option(
        None, "--align-window", help="用 LOCPOT 做势能对齐的分数窗口，如 0.4:0.6"
    ),
    align_reference: str | None = typer.Option(
        None,
        "--align-reference",
        help="提供 LOCPOT 的对齐参考（默认用 --bulk）：给中性缺陷的 run 更干净（只差电荷）",
    ),
    potential_alignment: float | None = typer.Option(
        None, "--potential-alignment", help="直接给 ΔV（eV）= V_defect(远场) − V_ref(远场)"
    ),
    epsilon: float | None = typer.Option(
        None,
        "--epsilon",
        help="静态介电常数：给定时从带电缺陷形成能中减去 Makov-Payne 一阶镜像修正 "
        "|E_corr| = q²e²α/(2εL)（修正项本身为负，方向不要搞反）",
    ),
    gap: float | None = typer.Option(
        None, "--gap", help="体相带隙（eV）：用于判定跃迁能级是否在带隙内"
    ),
    plot: str | None = typer.Option(None, "--plot", help="同时画缺陷跃迁能级图（给输出 PNG 路径）"),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印结论"),
    out: str | None = typer.Option(None, "--out", help="把结论 JSON 写入文件"),
) -> None:
    """缺陷形成能 ``E_f(q) = E_def − E_bulk − Σ Δn_i·μ_i + q(E_F + ΔV) − |E_corr|``。

    ``E_corr = −q²e²α/(2εL)`` 是**负**修正（把带电缺陷能量往下修），所以公式里是
    减去它的大小；``--epsilon`` 给的是它的输入参数，不是要加的正项。
    """
    from assayer.cli.commands.stability import run_stability_defect

    context = _context(ctx)
    code = _guard(
        "stability defect",
        run_stability_defect,
        context,
        console=console,
        bulk=bulk,
        defects=list(defect or []),
        mu=list(mu or []),
        e_fermi=e_fermi,
        vbm_ev=vbm,
        align_window=align_window,
        alignment_ev=potential_alignment,
        align_reference=align_reference,
        epsilon=epsilon,
        band_gap=gap,
        plot_path=plot,
        json_output=json_output,
        out=out,
    )
    raise typer.Exit(code=code)


@stability_app.command("hull")
def stability_hull_command(
    ctx: typer.Context,
    entry: list[str] = typer.Option(
        None, "--entry", help="相名=SPEC（每个元素都要有基态参考相；可多次）"
    ),
    target: str | None = typer.Option(None, "--target", help="目标相名：给化学势窗口与分解产物"),
    plot: str | None = typer.Option(
        None, "--plot", help="同时画形成能凸包图（给输出 PNG 路径，仅二元体系）"
    ),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印结论"),
    out: str | None = typer.Option(None, "--out", help="把结论 JSON 写入文件"),
) -> None:
    """相图凸包：谁稳定、能量高于凸包多少、分解成什么、化学势窗口（μ_i 的约束）。"""
    from assayer.cli.commands.stability import run_stability_hull

    context = _context(ctx)
    code = _guard(
        "stability hull",
        run_stability_hull,
        context,
        console=console,
        entries=list(entry or []),
        target=target,
        plot_path=plot,
        json_output=json_output,
        out=out,
    )
    raise typer.Exit(code=code)


@batch_app.command("expand")
def batch_expand_command(
    ctx: typer.Context,
    batch_file: Path = typer.Argument(..., metavar="BATCH.YAML", help="批量文件（含 batch: 段）"),
    platform: str | None = typer.Option(
        None, "--platform", help="覆盖 batch:/模板里的平台（优先级最高）"
    ),
    out: Path | None = typer.Option(
        None, "--out", "-o", help="把请求列表写成 JSON（含完整 Request，可被后续批次重读）"
    ),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印请求列表（供脚本消费）"),
    keep_duplicates: bool = typer.Option(
        False, "--keep-duplicates", help="结构指纹相同的材料也各算一条（默认去重）"
    ),
) -> None:
    """批量材料 → 请求列表：**不规划、不提交、不连接任何远端**（P4-01）。"""
    from assayer.cli.commands.batch import run_batch_expand

    context = _context(ctx)
    code = _guard(
        "batch expand",
        run_batch_expand,
        context,
        batch_path=str(batch_file),
        console=console,
        json_output=json_output,
        out=str(out) if out else None,
        keep_duplicates=keep_duplicates,
        platform=platform,
    )
    raise typer.Exit(code=code)


@batch_app.command("plan")
def batch_plan_command(
    ctx: typer.Context,
    batch_file: Path = typer.Argument(..., metavar="BATCH.YAML", help="批量文件（含 batch: 段）"),
    platform: str | None = typer.Option(None, "--platform", help="覆盖 batch:/模板里的平台"),
    explain: bool = typer.Option(False, "--explain", help="逐条打印选择器打分明细与参数轨迹"),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印批次清单（供脚本消费）"),
    force: bool = typer.Option(False, "--force", help="忽略 CAS 命中判定（计划按全部重算生成）"),
    keep_duplicates: bool = typer.Option(
        False, "--keep-duplicates", help="结构相同的材料也各算一条"
    ),
    manifest: Path | None = typer.Option(
        None,
        "--manifest",
        help="批次清单写到哪里（默认 $PROJECT/.assayer/batches/<批次>-<时间>.json）",
    ),
) -> None:
    """逐条规划并写批次清单（串行；单条失败只记录、不中断整批）。"""
    from assayer.cli.commands.batch import run_batch_plan

    context = _context(ctx)
    code = _guard(
        "batch plan",
        run_batch_plan,
        context,
        batch_path=str(batch_file),
        console=console,
        platform=platform,
        explain=explain,
        json_output=json_output,
        force=force,
        keep_duplicates=keep_duplicates,
        manifest_path=str(manifest) if manifest else None,
    )
    raise typer.Exit(code=code)


@batch_app.command("run")
def batch_run_command(
    ctx: typer.Context,
    batch_file: Path = typer.Argument(..., metavar="BATCH.YAML", help="批量文件（含 batch: 段）"),
    platform: str | None = typer.Option(None, "--platform", help="覆盖 batch:/模板里的平台"),
    max_parallel: int | None = typer.Option(
        None, "--max-parallel", help="同时在飞的作业数上限（覆盖 policy，且不受平台上限约束）"
    ),
    on_error: str | None = typer.Option(
        None,
        "--on-error",
        help="单条失败后的处置：continue（默认，继续下一条）/ stop（不再提交后续）",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="跳过整批确认"),
    dry_run: bool = typer.Option(False, "--dry-run", help="只规划并渲染，不连接远端、不写状态"),
    force: bool = typer.Option(False, "--force", help="忽略 CAS 命中，全部重算"),
    wait: bool = typer.Option(
        False, "--wait", help="配额满了就轮询等槽位（默认把剩余条目标记为延迟，重跑即续上）"
    ),
    poll_interval: float = typer.Option(60.0, "--poll-interval", help="--wait 每轮轮询间隔（秒）"),
    max_wait: float = typer.Option(None, "--max-wait", help="--wait 最多等多少秒（默认不设上限）"),
    keep_duplicates: bool = typer.Option(
        False, "--keep-duplicates", help="结构相同的材料也各算一条"
    ),
    manifest: Path | None = typer.Option(
        None,
        "--manifest",
        help="批次清单写到哪里（默认 $PROJECT/.assayer/batches/<批次>-run-<时间>.json）",
    ),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印批次清单（供脚本消费）"),
) -> None:
    """按配额提交整批材料：配额内提交、单条失败按 on_error 继续/停止（P4-02）。"""
    from assayer.cli.commands.batch_run import run_batch_run

    context = _context(ctx)
    code = _guard(
        "batch run",
        run_batch_run,
        context,
        batch_path=str(batch_file),
        console=console,
        platform=platform,
        max_parallel=max_parallel,
        on_error=on_error,
        yes=yes,
        dry_run=dry_run,
        force=force,
        wait=wait,
        poll_interval=poll_interval,
        max_wait=max_wait,
        keep_duplicates=keep_duplicates,
        manifest_path=str(manifest) if manifest else None,
        json_output=json_output,
    )
    raise typer.Exit(code=code)


@workflow_app.command("list")
def workflow_list_command(
    ctx: typer.Context,
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印工作流清单（供脚本消费）"),
) -> None:
    """列出各配方层里的工作流：阶段、筛选规则、来源文件（P4-04）。"""
    from assayer.cli.commands.workflow import run_workflow_list

    context = _context(ctx)
    code = _guard(
        "workflow list", run_workflow_list, context, console=console, json_output=json_output
    )
    raise typer.Exit(code=code)


@workflow_app.command("plan")
def workflow_plan_command(
    ctx: typer.Context,
    batch_file: Path = typer.Argument(
        ..., metavar="BATCH.YAML", help="批量文件（batch.workflow 指向工作流文档）"
    ),
    workflow: str | None = typer.Option(
        None, "--workflow", help="工作流文件或 id（覆盖批次文件里的 batch.workflow）"
    ),
    platform: str | None = typer.Option(None, "--platform", help="覆盖 batch: 里的平台"),
    max_parallel: int | None = typer.Option(
        None, "--max-parallel", help="同时在飞的作业数上限（覆盖 policy，且不受平台上限约束）"
    ),
    force: bool = typer.Option(False, "--force", help="忽略 CAS 命中判定（计划按全部重算生成）"),
    keep_duplicates: bool = typer.Option(
        False, "--keep-duplicates", help="结构相同的材料也各算一条"
    ),
    report: Path | None = typer.Option(
        None,
        "--report",
        "-o",
        help="工作流报告写到哪里（默认 $PROJECT/.assayer/workflows/<批次>-<时间>.json）",
    ),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印报告（供脚本消费）"),
) -> None:
    """逐条规划第一阶段并摊开各阶段参数：**不提交、不连接远端**。"""
    from assayer.cli.commands.workflow import run_workflow_plan

    context = _context(ctx)
    code = _guard(
        "workflow plan",
        run_workflow_plan,
        context,
        batch_path=str(batch_file),
        console=console,
        workflow_arg=workflow,
        platform=platform,
        max_parallel=max_parallel,
        force=force,
        keep_duplicates=keep_duplicates,
        report_path=str(report) if report else None,
        json_output=json_output,
    )
    raise typer.Exit(code=code)


@workflow_app.command("run")
def workflow_run_command(
    ctx: typer.Context,
    batch_file: Path = typer.Argument(
        ..., metavar="BATCH.YAML", help="批量文件（batch.workflow 指向工作流文档）"
    ),
    workflow: str | None = typer.Option(
        None, "--workflow", help="工作流文件或 id（覆盖批次文件里的 batch.workflow）"
    ),
    platform: str | None = typer.Option(None, "--platform", help="覆盖 batch: 里的平台"),
    max_parallel: int | None = typer.Option(
        None, "--max-parallel", help="同时在飞的作业数上限（覆盖 policy，且不受平台上限约束）"
    ),
    on_error: str | None = typer.Option(
        None, "--on-error", help="单条失败后的处置：continue（默认）/ stop"
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="跳过整批确认"),
    dry_run: bool = typer.Option(False, "--dry-run", help="只规划并渲染，不连接远端、不写状态"),
    force: bool = typer.Option(False, "--force", help="忽略 CAS 命中，全部重算"),
    wait: bool = typer.Option(
        True,
        "--wait/--no-wait",
        help="每阶段等作业到终态再筛选（默认开；--no-wait 只提交，重跑本命令继续）",
    ),
    poll_interval: float = typer.Option(60.0, "--poll-interval", help="每轮轮询间隔（秒）"),
    max_wait: float = typer.Option(None, "--max-wait", help="整条命令最多等多少秒（默认不设上限）"),
    keep_duplicates: bool = typer.Option(
        False, "--keep-duplicates", help="结构相同的材料也各算一条"
    ),
    report: Path | None = typer.Option(
        None,
        "--report",
        "-o",
        help="工作流报告写到哪里（默认 $PROJECT/.assayer/workflows/<批次>-<时间>.json）",
    ),
    summary: Path | None = typer.Option(
        None,
        "--summary",
        help="同时写一份汇总表（后缀定格式：.md/.csv/.json；一行一条材料）",
    ),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印报告（供脚本消费）"),
) -> None:
    """按阶段执行分级筛选：提交 → 等终态 → 筛选 → 下一阶段只用通过的材料。"""
    from assayer.cli.commands.workflow import run_workflow_run

    context = _context(ctx)
    code = _guard(
        "workflow run",
        run_workflow_run,
        context,
        batch_path=str(batch_file),
        console=console,
        workflow_arg=workflow,
        platform=platform,
        max_parallel=max_parallel,
        on_error=on_error,
        yes=yes,
        dry_run=dry_run,
        force=force,
        wait=wait,
        poll_interval=poll_interval,
        max_wait=max_wait,
        keep_duplicates=keep_duplicates,
        report_path=str(report) if report else None,
        summary_path=str(summary) if summary else None,
        json_output=json_output,
    )
    raise typer.Exit(code=code)


@workflow_app.command("summary")
def workflow_summary_command(
    ctx: typer.Context,
    report: Path | None = typer.Argument(
        None,
        metavar="[REPORT.JSON]",
        help="工作流报告；省略时取 $PROJECT/.assayer/workflows/ 里最新的一份",
    ),
    fmt: str = typer.Option(
        "auto",
        "--format",
        "-f",
        help="markdown|csv|json|auto（auto 按 --out 后缀，默认 markdown）",
    ),
    output: Path | None = typer.Option(None, "--out", "-o", help="写到哪里（默认打印到 stdout）"),
) -> None:
    """把工作流报告渲染成汇总表：一行一条材料，含各阶段判定/能量/参数与级差（P4-05）。"""
    from assayer.cli.commands.workflow import run_workflow_summary

    context = _context(ctx)
    code = _guard(
        "workflow summary",
        run_workflow_summary,
        context,
        console=console,
        report_path=str(report) if report else None,
        fmt=fmt,
        output=str(output) if output else None,
    )
    raise typer.Exit(code=code)


@app.command("elastic")
def elastic_command(
    ctx: typer.Context,
    spec: str = typer.Argument(
        ..., help="弹性作业的来源：run:<run_id>[@<step>] / dir:<含 OUTCAR 的目录>"
    ),
    crystal_system: str | None = typer.Option(
        None,
        "--crystal-system",
        help="覆盖晶系判定（cubic/hexagonal/tetragonal/orthorhombic/trigonal/monoclinic/triclinic）",
    ),
    source: str = typer.Option(
        "total", "--source", help="用哪一块张量：total（默认）或 symmetrized"
    ),
    residual_max: float = typer.Option(
        5.0, "--residual-max", help="可接受的参考态残余静水压（kB；1 kB = 0.1 GPa）"
    ),
    plot: str | None = typer.Option(
        None, "--plot", help="同时画方向杨氏模量曲面（给输出 PNG 路径）"
    ),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印结论"),
    out: str | None = typer.Option(None, "--out", help="把结论 JSON 写入文件"),
) -> None:
    """力学（弹性）：C_ij、Voigt-Reuss-Hill 模量、Born 稳定性判据（IBRION=6 的作业）。"""
    from assayer.cli.commands.elastic import run_elastic

    context = _context(ctx)
    code = _guard(
        "elastic",
        run_elastic,
        context,
        console=console,
        spec=spec,
        crystal_system=crystal_system,
        source=source,
        residual_pressure_max_kb=residual_max,
        plot=plot,
        json_output=json_output,
        out=out,
    )
    raise typer.Exit(code=code)


@app.command("optics")
def optics_command(
    ctx: typer.Context,
    spec: str = typer.Argument(
        ..., help="光学来源：run:<run_id>[@<step>] / dir:<含 OUTCAR 的目录>"
    ),
    variant: str | None = typer.Option(
        None,
        "--variant",
        help="介电函数口径：density-density（默认）/ current-current（ω→0 发散，只用来核对 f 求和）",
    ),
    reference_gap: float | None = typer.Option(
        None, "--reference-gap", help="参考带隙（eV，实验值或更高精度计算值），用于量化带隙错位"
    ),
    reference_kind: str = typer.Option(
        "direct", "--reference-kind", help="参考带隙对哪个量定义：direct（默认）/ fundamental"
    ),
    scissor: str = typer.Option(
        "auto", "--scissor", help="剪刀修正：auto（有参考带隙就自动算）/ none / 具体 eV 值"
    ),
    plot: str | None = typer.Option(
        None, "--plot", help="同时画 ε₁ε₂、n/k/α/R、f 求和三联图（PNG 路径）"
    ),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印结论"),
    out: str | None = typer.Option(None, "--out", help="把结论 JSON 写入文件"),
) -> None:
    """光学：介电函数 ε(ω)、吸收/折射率、KK 与 f 求和自检、带隙错位与剪刀修正（LOPTICS）。"""
    from assayer.cli.commands.optics import run_optics

    if reference_kind not in {"direct", "fundamental"}:
        raise typer.BadParameter("--reference-kind 只能是 direct 或 fundamental")
    context = _context(ctx)
    code = _guard(
        "optics",
        run_optics,
        context,
        console=console,
        spec=spec,
        variant=variant,
        reference_gap=reference_gap,
        reference_kind=reference_kind,
        scissor=scissor,
        plot=plot,
        json_output=json_output,
        out=out,
    )
    raise typer.Exit(code=code)


@app.command("magnetic")
def magnetic_command(
    ctx: typer.Context,
    spec: str = typer.Argument(
        ...,
        help="磁性来源：run:<run_id>[@<step>] / dir:<产物目录或装着多个方向子目录的上级目录>",
    ),
    reference_axis: str = typer.Option(
        "c", "--reference-axis", help="E(θ) 的参考轴：c（默认）/ a / b，或三个浮点数"
    ),
    axis: int = typer.Option(2, "--axis", help="平面平均自旋密度沿哪个晶轴（0/1/2）"),
    plot: str | None = typer.Option(
        None, "--plot", help="同时画 E(θ)、位点磁矩、自旋密度三联图（PNG 路径）"
    ),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印结论"),
    out: str | None = typer.Option(None, "--out", help="把结论 JSON 写入文件"),
) -> None:
    """磁性：总/逐位点磁矩、自旋密度与磁晶各向异性 MAE（SOC 非共线方向扫描）。"""
    from assayer.cli.commands.magnetic import run_magnetic

    if axis not in (0, 1, 2):
        raise typer.BadParameter("--axis 只能是 0、1、2")
    context = _context(ctx)
    code = _guard(
        "magnetic",
        run_magnetic,
        context,
        console=console,
        spec=spec,
        reference_axis=reference_axis,
        axis=axis,
        plot=plot,
        json_output=json_output,
        out=out,
    )
    raise typer.Exit(code=code)


@app.command("transport")
def transport_command(
    ctx: typer.Context,
    spec: str = typer.Argument(
        ...,
        help="输运来源：run:<run_id>[@<step>] / dir:<含 EIGENVAL 的目录或装着多套网格的上级目录>",
    ),
    mode: str = typer.Option(
        "auto", "--mode", help="auto（按 k 点布局判）/ mass（带边 patch）/ boltzmann（全网格）"
    ),
    radius: float = typer.Option(0.06, "--radius", help="有效质量的拟合窗口半径（1/Å，默认 0.06）"),
    edge: str = typer.Option(
        "electron", "--edge", help="带边类型：electron（导带底）/ hole（价带顶）"
    ),
    band: int | None = typer.Option(
        None, "--band", help="直接指定带序号（1 起）；不给就按 NELECT 推占据带数"
    ),
    temperatures: list[float] = typer.Option(
        None, "--temperature", help="温度点（K，可重复给；默认 300）"
    ),
    dopings: list[float] = typer.Option(
        None,
        "--doping",
        help="载流子浓度（cm⁻³，正=空穴/p 型、负=电子/n 型；0 = 自洽费米能，金属用）",
    ),
    tau: float | None = typer.Option(
        None, "--tau", help="弛豫时间（s）：给了才算绝对电导率与迁移率"
    ),
    smearing_scale: float = typer.Option(
        1.0,
        "--smearing-scale",
        help=(
            "费米窗宽度 = k_B·T × 该系数。⚠️ 分布函数本身也被展宽 ⇒ 这等价于"
            "把温度乘以该系数，不是数值光滑化旋钮（P3-07 实测：Al 的 S 随它线性变，"
            "因为那就是不同温度）"
        ),
    ),
    btp2_out: str | None = typer.Option(
        None, "--btp2-out", help="把 BoltzTraP2 的 case.energy / case.structure 写到该目录"
    ),
    plot: str | None = typer.Option(
        None, "--plot", help="出图：有效质量（色散+窗口）或输运（S、σ/τ、L/L₀）"
    ),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印结论"),
    out: str | None = typer.Option(None, "--out", help="把结论 JSON 写入文件"),
) -> None:
    """输运：带边有效质量张量、玻尔兹曼输运系数（σ/τ、S、κ/τ、μ/τ）（P3-07）。"""
    from assayer.cli.commands.transport import run_transport

    if mode not in {"auto", "mass", "boltzmann"}:
        raise typer.BadParameter("--mode 只能是 auto / mass / boltzmann")
    if edge not in {"electron", "hole"}:
        raise typer.BadParameter("--edge 只能是 electron 或 hole")
    context = _context(ctx)
    code = _guard(
        "transport",
        run_transport,
        context,
        console=console,
        spec=spec,
        mode=mode,
        radius=radius,
        edge=edge,
        band=band,
        temperatures=temperatures,
        dopings=dopings,
        tau=tau,
        smearing_scale=smearing_scale,
        btp2_out=btp2_out,
        plot=plot,
        json_output=json_output,
        out=out,
    )
    raise typer.Exit(code=code)


@app.command("phonon")
def phonon_command(
    ctx: typer.Context,
    spec: str = typer.Argument(
        ...,
        help="声子来源：run:<run_id>[@<step>] / dir:<目录> / dataset:<含 disp_*/OUTCAR 的目录>",
    ),
    mesh: int = typer.Option(12, "--mesh", help="热学量与虚频判据用的 q 网格（每个方向 N 个点）"),
    temperatures: str = typer.Option(
        "100,200,300,400,600,800,1000",
        "--temperatures",
        help="热学量的温度点（K，逗号分隔；0 K 的零点能单独给）",
    ),
    tolerance: float = typer.Option(
        0.1, "--tolerance", help="虚频容差（THz）：容差内的负频算数值噪声"
    ),
    symprec: float = typer.Option(1e-5, "--symprec", help="对称性判定容差（Å）"),
    points_per_segment: int = typer.Option(
        40, "--points-per-segment", help="高对称路径上每段采样的点数"
    ),
    plot: str | None = typer.Option(None, "--plot", help="同时画色散+DOS+热学三联图（PNG 路径）"),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印结论"),
    out: str | None = typer.Option(None, "--out", help="把结论 JSON 写入文件"),
) -> None:
    """热学/声子：力常数、色散、DOS、热容/自由能、虚频判据（IBRION=5 或位移数据集）。"""
    from assayer.cli.commands.phonon import run_phonon

    try:
        values = tuple(float(item) for item in temperatures.split(",") if item.strip())
    except ValueError as exc:
        raise typer.BadParameter(f"--temperatures 里有非数值：{exc}") from exc
    context = _context(ctx)
    code = _guard(
        "phonon",
        run_phonon,
        context,
        console=console,
        spec=spec,
        mesh=mesh,
        temperatures=values,
        tolerance_thz=tolerance,
        symprec=symprec,
        points_per_segment=points_per_segment,
        plot=plot,
        json_output=json_output,
        out=out,
    )
    raise typer.Exit(code=code)


@app.command("phonon-setup")
def phonon_setup_command(
    ctx: typer.Context,
    structure: str = typer.Argument(..., help="结构文件（POSCAR/CIF）"),
    out: str = typer.Option(..., "--out", "-o", help="数据集目录（会写入 POSCAR 与 disp_*/）"),
    supercell: str = typer.Option("", "--supercell", help="超胞重复数，例如 '2 2 2'；默认 1 1 1"),
    delta: float = typer.Option(0.015, "--delta", help="位移步长（Å），推荐 0.01–0.02"),
    symprec: float = typer.Option(1e-5, "--symprec", help="对称性判定容差（Å）"),
) -> None:
    """生成声子位移数据集骨架（只写 POSCAR，不提交计算）。"""
    from assayer.cli.commands.phonon import run_phonon_setup

    repeats: tuple[int, int, int] | None = None
    if supercell.strip():
        try:
            values = tuple(int(item) for item in supercell.replace(",", " ").split())
        except ValueError as exc:
            raise typer.BadParameter(f"--supercell 里有非整数：{exc}") from exc
        if len(values) != 3 or any(item < 1 for item in values):
            raise typer.BadParameter("--supercell 必须是 3 个正整数，例如 '2 2 2'")
        repeats = (values[0], values[1], values[2])

    _context(ctx)
    code = _guard(
        "phonon-setup",
        run_phonon_setup,
        console=console,
        structure_path=structure,
        out=out,
        supercell=repeats,
        delta=delta,
        symprec=symprec,
    )
    raise typer.Exit(code=code)


@app.command("adsorption")
def adsorption_command(
    ctx: typer.Context,
    slab: str = typer.Option(..., "--slab", help="清洁板层（弛豫后）的作业目录"),
    total: str = typer.Option(..., "--total", help="板层+吸附质（弛豫后）的作业目录"),
    references: list[str] = typer.Option(
        None,
        "--reference",
        "-r",
        help=(
            "气相参考：`标签=目录`，可重复给多个。按**每原子**取参考，"
            "所以一份 O2 的参考也能算单个 O 吸附"
        ),
    ),
    n_adsorbates: int = typer.Option(1, "--n-adsorbates", help="吸附质个数（默认 1）"),
    correction: float = typer.Option(
        0.0, "--correction", help="附加修正（ZPE/BSSE/溶剂化，eV/吸附质）；默认 0 = 没做"
    ),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印结论"),
    out: str | None = typer.Option(None, "--out", help="把结论 JSON 写入文件"),
) -> None:
    """催化/反应：吸附能（清洁板层、吸附构型、气相参考三项相减）（P3-08）。"""
    from assayer.cli.commands.catalysis import run_adsorption

    context = _context(ctx)
    code = _guard(
        "adsorption",
        run_adsorption,
        context,
        console=console,
        slab=slab,
        total=total,
        references=references,
        n_adsorbates=n_adsorbates,
        correction=correction,
        json_output=json_output,
        out=out,
    )
    raise typer.Exit(code=code)


@app.command("neb")
def neb_command(
    ctx: typer.Context,
    spec: str | None = typer.Argument(
        None,
        help=(
            "跑完的 NEB 目录（`dir:<路径>` 或裸路径）：里面是 00/01/… ；"
            "上级目录有多套镜像数时逐个对照。给了 --from/--to 就不需要它"
        ),
    ),
    start: str | None = typer.Option(None, "--from", help="初态作业目录（读它的 CONTCAR）"),
    stop: str | None = typer.Option(None, "--to", help="末态作业目录（读它的 CONTCAR）"),
    images: int | None = typer.Option(None, "--images", help="可动镜像数（写输入时必给）"),
    method: str = typer.Option("idpp", "--method", help="插值方法：idpp（默认）/ linear（对照用）"),
    write: str | None = typer.Option(None, "--write", help="把 NEB 目录写到该路径"),
    kpoints: str = typer.Option(
        "4 4 1",
        "--kpoints",
        help="写输入时的 k 网格（'n1 n2 n3' 或一个 KPOINTS 文件路径）；必须与端点弛豫一致",
    ),
    potcar: str | None = typer.Option(
        None, "--potcar", help="POTCAR 文件路径（不写就不带——真实 POTCAR 不入库）"
    ),
    nsw: int = typer.Option(
        60, "--nsw", help="离子步上限（IBRION=3 没有自动停机，NSW 是唯一上限）"
    ),
    potim: float = typer.Option(0.2, "--potim", help="阻尼动力学的步长（原生 NEB 常用 0.1–0.3）"),
    initial: str | None = typer.Option(
        None, "--initial", help="初态的弛豫作业目录（端点没有 OUTCAR，能量要从这里读）"
    ),
    final: str | None = typer.Option(
        None, "--final", help="末态的弛豫作业目录（端点没有 OUTCAR，能量要从这里读）"
    ),
    force_limit: float = typer.Option(
        0.05, "--force-limit", help="判路径收敛的最大力（eV/Å，默认 0.05）"
    ),
    plot: str | None = typer.Option(None, "--plot", help="出图：能量剖面 + 力（PNG 路径）"),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印结论"),
    out: str | None = typer.Option(None, "--out", help="把结论 JSON 写入文件"),
) -> None:
    """催化/反应：NEB 过渡态——写镜像输入（IDPP 插值）或判跑完的路径（P3-08）。"""
    from assayer.cli.commands.catalysis import run_neb

    if method not in {"idpp", "linear"}:
        raise typer.BadParameter("--method 只能是 idpp 或 linear")
    context = _context(ctx)
    code = _guard(
        "neb",
        run_neb,
        context,
        console=console,
        spec=spec,
        start=start,
        stop=stop,
        images=images,
        method=method,
        write=write,
        kpoints=kpoints,
        potcar=potcar,
        nsw=nsw,
        potim=potim,
        initial=initial,
        final=final,
        force_limit=force_limit,
        plot=plot,
        json_output=json_output,
        out=out,
    )
    raise typer.Exit(code=code)


@app.command("workfunction")
def workfunction_command(
    ctx: typer.Context,
    spec: str = typer.Argument(..., help="作业目录（`dir:<路径>` / `run:<id>[@step]` / 裸路径）"),
    axis: int = typer.Option(2, "--axis", help="真空方向（0/1/2 = a/b/c，默认 2）"),
    sample_width: float | None = typer.Option(
        None, "--sample-width", help="真空中央取样宽度（Å）；默认 min(25%, 4 Å)"
    ),
    plot: str | None = typer.Option(None, "--plot", help="出图：平面平均势 + 真空平台（PNG 路径）"),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印结论"),
    out: str | None = typer.Option(None, "--out", help="把结论 JSON 写入文件"),
) -> None:
    """表面/界面：功函数 W = E_vac − E_F（读 LOCPOT + OUTCAR）（P3-09）。"""
    from assayer.cli.commands.surface import run_workfunction

    if axis not in (0, 1, 2):
        raise typer.BadParameter("--axis 只能是 0/1/2")
    context = _context(ctx)
    code = _guard(
        "workfunction",
        run_workfunction,
        context,
        console=console,
        spec=spec,
        axis=axis,
        sample_width=sample_width,
        plot=plot,
        json_output=json_output,
        out=out,
    )
    raise typer.Exit(code=code)


@app.command("charge-difference")
def charge_difference_command(
    ctx: typer.Context,
    total: str = typer.Option(..., "--total", help="板层+吸附质（LCHARG=.TRUE.）的作业目录"),
    slab: str = typer.Option(..., "--slab", help="干净板层的作业目录（同一晶胞）"),
    fragment: str = typer.Option(..., "--fragment", help="吸附质碎片的作业目录（同一晶胞）"),
    axis: int = typer.Option(2, "--axis", help="积分方向（0/1/2，默认 2）"),
    plot: str | None = typer.Option(None, "--plot", help="出图：Δρ(z) 剖面 + 累积电荷"),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印结论"),
    out: str | None = typer.Option(None, "--out", help="把结论 JSON 写入文件"),
) -> None:
    """表面/界面：差分电荷 Δρ = ρ(总) − ρ(板层) − ρ(碎片)（P3-09）。"""
    from assayer.cli.commands.surface import run_charge_difference

    if axis not in (0, 1, 2):
        raise typer.BadParameter("--axis 只能是 0/1/2")
    context = _context(ctx)
    code = _guard(
        "charge-difference",
        run_charge_difference,
        context,
        console=console,
        total=total,
        slab=slab,
        fragment=fragment,
        axis=axis,
        plot=plot,
        json_output=json_output,
        out=out,
    )
    raise typer.Exit(code=code)


@app.command("cohp")
def cohp_command(
    ctx: typer.Context,
    spec: str | None = typer.Argument(None, help="作业目录（读里面的 COHPCAR.lobster）"),
    cohpcar: str | None = typer.Option(None, "--cohpcar", help="直接指定 COHPCAR.lobster"),
    icohplist: str | None = typer.Option(None, "--icohplist", help="ICOHPLIST.lobster（对账用）"),
    write_inputs: bool = typer.Option(
        False, "--write-inputs", help="写一份 lobsterin（+ README.lobster）供别处跑 LOBSTER"
    ),
    bonds: str | None = typer.Option(None, "--bonds", help="只保留标签包含该子串的键（如 O/Al）"),
    fermi: float | None = typer.Option(None, "--fermi", help="覆盖文件里的 E_F（eV）"),
    plot: str | None = typer.Option(None, "--plot", help="出图：−COHP 与积分 ICOHP"),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印结论"),
    out: str | None = typer.Option(None, "--out", help="把结论 JSON 写入文件"),
) -> None:
    """表面/界面：COHP/ICOHP 键级（读 LOBSTER 的 COHPCAR.lobster）（P3-09）。"""
    from assayer.cli.commands.surface import run_cohp

    context = _context(ctx)
    code = _guard(
        "cohp",
        run_cohp,
        context,
        console=console,
        spec=spec,
        cohpcar=cohpcar,
        icohplist=icohplist,
        write_inputs=write_inputs,
        bonds=bonds,
        fermi=fermi,
        plot=plot,
        json_output=json_output,
        out=out,
    )
    raise typer.Exit(code=code)


@app.command("interlayer")
def interlayer_command(
    ctx: typer.Context,
    specs: list[str] = typer.Argument(..., help="作业目录（一个或多个：`dir:<路径>` / 裸路径）"),
    reference: str | None = typer.Option(
        None, "--reference", help="单层参照作业目录：给了就按原子归一算结合能"
    ),
    axis: int = typer.Option(2, "--axis", help="堆垛轴（0/1/2，默认 2）"),
    layer_gap: float = typer.Option(
        2.0, "--layer-gap", help="层内面间距上限（Å）：超过它就算换一层"
    ),
    plane_tolerance: float = typer.Option(
        0.3, "--plane-tolerance", help="同一原子面的高度容差（Å）"
    ),
    plot: str | None = typer.Option(None, "--plot", help="出图：各算例层间距横条图"),
    plot_reference: float | None = typer.Option(
        None, "--plot-reference", help="图上的参考竖线（实验值/块体值，Å）"
    ),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印结论"),
    out: str | None = typer.Option(None, "--out", help="把结论 JSON 写入文件"),
) -> None:
    """vdW：分层与层间距（层心距 + 层间最近原子距离），可选结合能（P3-10）。"""
    from assayer.cli.commands.vdw import run_interlayer

    if axis not in (0, 1, 2):
        raise typer.BadParameter("--axis 只能是 0/1/2")
    if layer_gap <= 0 or plane_tolerance <= 0:
        raise typer.BadParameter("--layer-gap / --plane-tolerance 必须为正")
    context = _context(ctx)
    code = _guard(
        "interlayer",
        run_interlayer,
        context,
        console=console,
        specs=specs,
        reference=reference,
        axis=axis,
        layer_gap=layer_gap,
        plane_tolerance=plane_tolerance,
        plot=plot,
        plot_reference=plot_reference,
        json_output=json_output,
        out=out,
    )
    raise typer.Exit(code=code)


@app.command("vdw-scan")
def vdw_scan_command(
    ctx: typer.Context,
    specs: list[str] = typer.Argument(..., help="固定 c 的单点作业目录（至少 4 个）"),
    axis: int = typer.Option(2, "--axis", help="堆垛轴（默认 2）"),
    layer_gap: float = typer.Option(2.0, "--layer-gap", help="层内面间距上限（Å）"),
    relaxed: str | None = typer.Option(
        None, "--relaxed", help="弛豫完成的作业目录：与拟合出的 d0 交叉校验"
    ),
    reference_ang: float | None = typer.Option(
        None, "--reference-ang", help="实验/参考层间距（Å），画到图上"
    ),
    plot: str | None = typer.Option(None, "--plot", help="出图：E(d) 曲线 + Morse 拟合"),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印结论"),
    out: str | None = typer.Option(None, "--out", help="把结论 JSON 写入文件"),
) -> None:
    """vdW：E(d) 扫描 → Morse 拟合出层间距与势阱深度（P3-10）。"""
    from assayer.cli.commands.vdw import run_scan

    if axis not in (0, 1, 2):
        raise typer.BadParameter("--axis 只能是 0/1/2")
    context = _context(ctx)
    code = _guard(
        "vdw-scan",
        run_scan,
        context,
        console=console,
        specs=specs,
        axis=axis,
        layer_gap=layer_gap,
        relaxed=relaxed,
        reference_ang=reference_ang,
        plot=plot,
        json_output=json_output,
        out=out,
    )
    raise typer.Exit(code=code)


@app.command("vdw-check")
def vdw_check_command(
    ctx: typer.Context,
    spec: str | None = typer.Argument(None, help="作业目录（读 INCAR 与 OUTCAR）"),
    incar: str | None = typer.Option(None, "--incar", help="直接指定 INCAR 文件"),
    vdw_dominated: bool = typer.Option(
        False, "--vdw-dominated", help="声明材料是 vdW 主导：没有色散校正就报错"
    ),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印结论"),
    out: str | None = typer.Option(None, "--out", help="把结论 JSON 写入文件"),
) -> None:
    """vdW：色散设置自洽性（IVDW/LUSE_VDW/vdW-DF 参数/DFTD4）（P3-10）。"""
    from assayer.cli.commands.vdw import run_check

    context = _context(ctx)
    code = _guard(
        "vdw-check",
        run_check,
        context,
        console=console,
        spec=spec,
        incar=incar,
        vdw_dominated=vdw_dominated,
        json_output=json_output,
        out=out,
    )
    raise typer.Exit(code=code)


@app.command("heterostructure")
def heterostructure_command(
    ctx: typer.Context,
    bottom: str = typer.Option(..., "--bottom", help="底层单层的 POSCAR/CONTCAR"),
    top: str = typer.Option(..., "--top", help="顶层单层的 POSCAR/CONTCAR"),
    gap: float = typer.Option(3.4, "--gap", help="边缘到边缘的 vdW 间隙（Å）"),
    vacuum: float = typer.Option(20.0, "--vacuum", help="真空层厚度（Å）"),
    max_strain: float = typer.Option(0.05, "--max-strain", help="允许的最大面内应变（小数）"),
    shift: str = typer.Option(
        "0 0", "--shift", help="顶层相对底层的面内平移（分数坐标，空格分隔）"
    ),
    out: str = typer.Option("POSCAR", "--out", help="输出的 POSCAR 路径"),
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印结论文"),
) -> None:
    """vdW：两层层状结构拼成异质结（对角共格匹配 + 对称应变）（P3-10）。"""
    from assayer.cli.commands.vdw import run_heterostructure

    parts = shift.replace(",", " ").split()
    if len(parts) != 2:
        raise typer.BadParameter("--shift 需要两个分数（如 --shift 0.33 0.67）")
    try:
        shift_values = (float(parts[0]), float(parts[1]))
    except ValueError as exc:
        raise typer.BadParameter(f"--shift 不是两个数：{shift!r}") from exc
    context = _context(ctx)
    code = _guard(
        "heterostructure",
        run_heterostructure,
        context,
        console=console,
        bottom=bottom,
        top=top,
        gap=gap,
        vacuum=vacuum,
        max_strain=max_strain,
        shift=shift_values,
        out=out,
        json_output=json_output,
    )
    raise typer.Exit(code=code)


@app.command("coverage")
def coverage_command(
    ctx: typer.Context,
    json_output: bool = typer.Option(False, "--json", help="以 JSON 打印矩阵与问题清单"),
    allow_gaps: bool = typer.Option(
        False, "--allow-gaps", help="有缺口也按 0 退出（只用于报告场景）"
    ),
    strict_evidence: bool = typer.Option(
        False,
        "--strict-evidence",
        help="require evidence=asserted：covered 但数值只有观测记录的配方判失败",
    ),
) -> None:
    """覆盖度验收：十大类型 × 配方的真实算例与回归用例矩阵（P3-11/P3-12）。"""
    from assayer.cli.commands.coverage import run_coverage

    context = _context(ctx)
    code = _guard(
        "coverage",
        run_coverage,
        context,
        console=console,
        json_output=json_output,
        allow_gaps=allow_gaps,
        strict_evidence=strict_evidence,
    )
    raise typer.Exit(code=code)


if __name__ == "__main__":  # pragma: no cover - 便于 `python -m assayer.cli.main`
    app()
