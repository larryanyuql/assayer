"""``assayer plot`` —— 从已拉回的运行产物出能带图 / DOS 图（任务 P3-01）。

为什么单独一个命令、而不是在 ``fetch`` 里自动出图：出图是**可重复的派生动作**
（改配色、换能量窗口、只挑某些 PDOS 都要重画），把它绑在"拉回结果"上会让
``fetch`` 变慢且不可重入。``fetch`` 只负责把结构化结论（带隙、带边、E_F 处的
态密度）写进结果库；图由本命令按需生成。

数据来源是 ``<run_dir>/<step>/outputs/`` 里 fetch 拉回来的原始文件：
``EIGENVAL``（能带）、``DOSCAR``（DOS/PDOS）、``OUTCAR``（E-fermi）、
``CONTCAR``（晶格，把 k 距离换算成 1/Å；以及元素顺序，把 PDOS 归到元素上）。
"""

from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.table import Table

from assayer.analysis.band import BandGapResult, analyze_band_structure, with_kpoint_labels
from assayer.analysis.dos import summarize_dos
from assayer.analysis.plots import plot_band_structure, plot_dos
from assayer.cli.context import AppContext
from assayer.engines.vasp.doscar import DoscarFormatError, parse_doscar, species_from_poscar
from assayer.engines.vasp.eigenval import (
    EigenvalFormatError,
    lattice_matrix_from_poscar,
    parse_efermi_from_outcar,
    parse_eigenval,
)
from assayer.engines.vasp.kpoints import KpointsValidationError, parse_line_mode_vertices
from assayer.engines.vasp.parser import (
    describe_doscar_error,
    lorbit_for_doscar,
    parse_lorbit_from_outcar,
)

SUPPORTED_KINDS = ("band", "dos")

Row = tuple[str, str, str, str]


def run_plot(
    context: AppContext,
    *,
    console: Console,
    run_id: str | None = None,
    kinds: list[str] | None = None,
    step: str | None = None,
    out_dir: str | None = None,
    pdos: list[str] | None = None,
    energy_window_ev: float = 6.0,
    dpi: int = 150,
) -> int:
    try:
        requested = _normalize_kinds(kinds)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        return 2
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

    run_dir = Path(record.local_dir) if record.local_dir else context.runs(run_id)
    output_dirs = _output_dirs(run_dir, step)
    if not output_dirs:
        console.print(
            f"[red]在 {run_dir} 下找不到已拉回的产物目录[/red]；"
            "先跑 [bold]assayer fetch[/bold]，再出图"
        )
        return 1

    target_dir = Path(out_dir) if out_dir else run_dir / "analysis"
    target_dir.mkdir(parents=True, exist_ok=True)

    rows: list[Row] = []
    errors: list[str] = []
    warnings: list[str] = []
    skipped: list[str] = []
    for outputs_dir in output_dirs:
        label = outputs_dir.parent.name
        if "band" in requested:
            outcome = _plot_band(
                outputs_dir, target_dir, label, energy_window_ev, dpi, errors, warnings, skipped
            )
            if outcome is not None:
                rows.append(outcome)
        if "dos" in requested:
            outcome = _plot_dos(
                outputs_dir, target_dir, label, pdos, energy_window_ev, dpi, errors, skipped
            )
            if outcome is not None:
                rows.append(outcome)

    table = Table(title=f"出图（{run_id}）")
    for column in ("作业", "类型", "结论", "文件"):
        table.add_column(column, overflow="fold")
    for row in rows:
        table.add_row(*row)
    if rows:
        console.print(table)
    for message in warnings:
        console.print(f"[yellow]{message}[/yellow]")
    if skipped:
        console.print(
            f"[dim]跳过 {len(skipped)} 个不含目标产物的步骤（既没有 EIGENVAL 也没有 DOSCAR）[/dim]"
        )
    if errors:
        for message in errors:
            console.print(f"[yellow]{message}[/yellow]")
        return 1
    if not rows:
        console.print("[yellow]没有生成任何图：产物目录里既没有 EIGENVAL 也没有 DOSCAR[/yellow]")
        return 1
    console.print(f"图件已写入 [cyan]{target_dir}[/cyan]")
    return 0


def _plot_band(
    outputs_dir: Path,
    target_dir: Path,
    label: str,
    energy_window_ev: float,
    dpi: int,
    errors: list[str],
    warnings: list[str],
    skipped: list[str],
) -> Row | None:
    eigenval = _read_text(outputs_dir / "EIGENVAL")
    if not eigenval.strip():
        # 混合步骤的运行里 relax/scf 步没有 EIGENVAL 是**常态**：跳过并计数，
        # 不计错误（P3-12）。只有"一个图都没出"才是失败（见 run_plot 末尾）。
        skipped.append(label)
        return None
    outcar = _read_text(outputs_dir / "OUTCAR")
    contcar = _read_text(outputs_dir / "CONTCAR") or _read_text(outputs_dir / "POSCAR")
    try:
        bands = parse_eigenval(
            eigenval,
            efermi=parse_efermi_from_outcar(outcar),
            lattice=lattice_matrix_from_poscar(contcar),
        )
        gap: BandGapResult = analyze_band_structure(bands)
    except (EigenvalFormatError, ValueError) as exc:
        errors.append(f"{label}：EIGENVAL 解析/判定失败（{exc}）")
        return None
    kpoints_text = _read_text(outputs_dir / "KPOINTS")
    if kpoints_text.strip():
        try:
            vertices = parse_line_mode_vertices(kpoints_text)
            bands, notes = with_kpoint_labels(bands, vertices)
        except (KpointsValidationError, ValueError) as exc:
            warnings.append(f"{label}：KPOINTS 顶点读不了（{exc}），图上不标高对称点")
        else:
            warnings.extend(f"{label}：{note}" for note in notes)
    target = target_dir / f"band_{label}.png"
    try:
        plot_band_structure(
            bands,
            gap,
            target,
            energy_window_ev=energy_window_ev,
            dpi=dpi,
            title=_title(bands.system, label),
        )
    except Exception as exc:  # pragma: no cover - 出图失败要给出可读原因
        errors.append(f"{label}：能带图生成失败（{type(exc).__name__}: {exc}）")
        return None
    conclusion = _gap_text(gap)
    return (label, "band", conclusion, f"{target.name}")


def _plot_dos(
    outputs_dir: Path,
    target_dir: Path,
    label: str,
    pdos: list[str] | None,
    energy_window_ev: float,
    dpi: int,
    errors: list[str],
    skipped: list[str],
) -> Row | None:
    doscar = _read_text(outputs_dir / "DOSCAR")
    if not doscar.strip():
        skipped.append(label)
        return None
    contcar = _read_text(outputs_dir / "CONTCAR") or _read_text(outputs_dir / "POSCAR")
    # DOSCAR 不写 LORBIT：投影列含义从同目录 OUTCAR 的 INCAR 回显取；
    # 取不到时 4 列二义性仍由解析器明确拒绝（并把"LORBIT 从哪来"写进错误）。
    # OUTCAR 常是 10²–10³ MB：LORBIT 的 INCAR 回显在前部，只读头部即可。
    outcar_head = _read_text_head(outputs_dir / "OUTCAR")
    lorbit_echo = parse_lorbit_from_outcar(outcar_head)
    lorbit = lorbit_for_doscar(lorbit_echo)
    try:
        dos = parse_doscar(doscar, species=species_from_poscar(contcar), lorbit=lorbit)
    except DoscarFormatError as exc:
        errors.append(f"{label}：DOSCAR 解析失败（{describe_doscar_error(exc, lorbit_echo)}）")
        return None
    target = target_dir / f"dos_{label}.png"
    try:
        plot_dos(
            dos,
            target,
            energy_window_ev=energy_window_ev,
            dpi=dpi,
            projections=pdos,
            title=_title(str(dos.extra.get("system") or ""), label),
        )
    except ValueError as exc:
        errors.append(f"{label}：DOS 图生成失败（{exc}）")
        return None
    summary = summarize_dos(dos)
    return (label, "dos", _dos_text(summary), f"{target.name}")


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def _normalize_kinds(kinds: list[str] | None) -> list[str]:
    requested: list[str] = []
    for item in kinds or list(SUPPORTED_KINDS):
        for kind in str(item).split(","):
            cleaned = kind.strip().lower()
            if cleaned and cleaned not in requested:
                requested.append(cleaned)
    unknown = [kind for kind in requested if kind not in SUPPORTED_KINDS]
    if unknown:
        raise ValueError(f"未知图类型 {unknown}；支持 {list(SUPPORTED_KINDS)}")
    return requested or list(SUPPORTED_KINDS)


def _output_dirs(run_dir: Path, step: str | None) -> list[Path]:
    candidates = sorted(path for path in run_dir.glob("*/outputs") if path.is_dir())
    if step:
        wanted = _sanitize(step)
        candidates = [
            path
            for path in candidates
            if path.parent.name == wanted or path.parent.name.endswith(f"_{wanted}")
        ]
    return candidates


def _sanitize(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_." else "_" for char in value)


def _read_text(path: Path) -> str:
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


#: OUTCAR 头部读取上限（字符）。与 ``engines/vasp/parser.py::_LORBIT_SCAN_CHARS``
#: 同口径：INCAR 回显在文件前部，真实 OUTCAR 常有 10²–10³ MB，整份读进内存只为
#: 取一条 ``LORBIT`` 不值得（也容易在内存紧张的机器上把出图变成 OOM）。
_OUTCAR_HEAD_CHARS = 400_000


def _read_text_head(path: Path, *, limit: int = _OUTCAR_HEAD_CHARS) -> str:
    """只读文本文件头部 ``limit`` 个字符；文件不存在返回 ``""``，超长部分不读。"""
    if not path.is_file():
        return ""
    with path.open(encoding="utf-8", errors="replace") as handle:
        return handle.read(limit)


def _title(system: str, label: str) -> str:
    system = system.strip()
    if not system or system.lower().startswith("unknown system"):
        return label
    return f"{system}（{label}）"


def _gap_text(gap: BandGapResult) -> str:
    if gap.is_metal:
        return "金属（无带隙）"
    kind = {"direct": "直接", "indirect": "间接"}.get(gap.gap_type or "", "未判定")
    suffix = "（k 网格口径）" if gap.kpoint_sampling == "mesh" else ""
    return f"{kind}带隙 {gap.gap_ev:.4f} eV{suffix}"


def _dos_text(summary: dict) -> str:
    parts: list[str] = []
    if summary.get("efermi") is not None:
        parts.append(f"E_F={summary['efermi']:.4f} eV")
    gap = summary.get("gap_from_dos")
    if gap:
        if gap.get("undetermined"):
            # A-3：一侧无态时没有证据，不能渲染成 0.0000 eV / 非金属
            parts.append(f"DOS 带隙 不确定（{gap.get('reason') or '窗口一侧无态'}）")
        elif gap.get("gap_ev") is not None:
            parts.append(
                f"DOS 带隙 {gap['gap_ev']:.4f} eV（{'金属' if gap.get('is_metal') else '非金属'}）"
            )
    if summary.get("partial"):
        parts.append(f"PDOS {len(summary.get('projections') or [])} 组")
    return "；".join(parts) or "已生成"
