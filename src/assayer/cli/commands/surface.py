"""``assayer workfunction`` / ``charge-difference`` / ``cohp``（P3-09 表面/界面）。

任务清单 §6 P3-09 的三条验收——**功函数 / 差分电荷 / COHP 输出**——各有一个命令：

* ``workfunction``：``W = E_vac − E_F``。两个量从**同一次**计算里读（LOCPOT 的真空
  平台 + 同一份 OUTCAR 的 E-fermi）。
* ``charge-difference``：``Δρ = ρ(板层+吸附质) − ρ(板层) − ρ(吸附质)``，给平面平均
  剖面、逐层净电荷、偶极矩。
* ``cohp``：读 LOBSTER 的 ``COHPCAR.lobster``；``--write-inputs`` 则给一份能直接跑的
  ``lobsterin``。

## 三个命令各自不肯做的事

* **不给定不出出处的真空能级**：LOCPOT 里如果是 Hartree 项（``LVHAR=.TRUE.`` 会**盖掉**
  ``LVTOT``，实测这个坑很隐蔽——两份文件的头部完全一样），功函数拿不到：``E_F`` 是
  相对总势的零点，两者不同源。这种情况直接拒绝并说明怎么改。
* **不给没有守恒的差分电荷**：三项的积分必须回到 0（容差 0.02 e）。网格差一格、
  或者三次计算不是同一个晶胞，积分就会留下 0.1 e 量级的残差——那不是电荷转移。
* **不假装 VASP 能出 COHP**：VASP 6.5.0 源码里没有 COHP（集群上也没有 LOBSTER）。
  缺 ``COHPCAR.lobster`` 时拒绝判定并给出下一步，而不是把 PROCAR 的投影当 COHP 报出去。

退出码：``0`` = 正常；``2`` = 拒绝判定（缺文件 / 设置不一致 / 电荷不守恒 / 真空里还有电场）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

from assayer.analysis.surface import (
    charge_difference,
    cohp_summary,
    conservation_refusal,
    layer_boundaries,
    transfer_highlights,
    vacuum_gap,
    vacuum_level,
    work_function,
)
from assayer.cli.context import AppContext
from assayer.cli.report import emit_conclusion
from assayer.cli.spec import SpecError
from assayer.engines.vasp.chgcar import electrons_per_point, parse_chgcar_file
from assayer.engines.vasp.cohp import (
    LOBSTER_HINT,
    parse_cohpcar,
    parse_icohplist,
    write_cohp_inputs,
)
from assayer.engines.vasp.locpot import LocpotFormatError, parse_locpot, planar_average
from assayer.engines.vasp.neb import parse_incar_tags, read_geometry
from assayer.engines.vasp.parser import fermi_level
from assayer.models.surface import (
    CohpAnalysis,
    SurfaceFormatError,
    WorkFunctionResult,
)

#: 功函数结论的 schema
WORKFUNCTION_SCHEMA = "assayer.workfunction/1"

#: 差分电荷结论的 schema
CHARGE_SCHEMA = "assayer.charge_difference/1"

#: COHP 结论的 schema
COHP_SCHEMA = "assayer.cohp/1"

#: 拒绝判定的退出码
EXIT_REFUSE = 2

#: 决定 FFT 网格的 INCAR 标签：不一致时差分电荷逐点相减没有意义
GRID_TAGS = ("ENCUT", "PREC")

#: 只影响占据、不影响网格的标签（不同要提示，但不否决）
OCCUPATION_TAGS = ("ISMEAR", "SIGMA")

#: OUTCAR 正常收尾的标志
OUTCAR_FOOTER = "General timing and accounting"

#: 差分电荷三项之间晶胞一致性容差（Å）
CELL_TOLERANCE = 1e-4


# --------------------------------------------------------------------------- 读目录


@dataclass
class _Run:
    """一个作业目录里"表面/界面要用的那几样"。"""

    label: str
    directory: Path
    tags: dict[str, str]
    symbols: list[str]
    lattice: np.ndarray
    frac_coords: np.ndarray

    @property
    def axis_length(self) -> float:
        return float(np.linalg.norm(self.lattice[2]))

    @property
    def z_coords(self) -> list[float]:
        """沿 c 轴的笛卡尔坐标（Å）。"""
        return [float(row[2]) * self.axis_length for row in self.frac_coords]


def _resolve_directory(context: AppContext, spec: str, *, role: str) -> Path:
    """把 ``dir:<路径>`` / ``run:<id>[@step]`` / 裸路径 解析成目录。"""
    text = spec.strip()
    if text.startswith("run:"):
        from assayer.cli.spec import parse_spec

        parsed = parse_spec(text)
        assert parsed.run_id is not None
        record = context.store.load_run(parsed.run_id)
        base = (
            Path(record.local_dir) if record and record.local_dir else context.runs(parsed.run_id)
        )
        if parsed.step:
            candidate = base / parsed.step
            if candidate.is_dir():
                return candidate
        directories = [child for child in base.iterdir() if child.is_dir()] if base.is_dir() else []
        if len(directories) == 1:
            return directories[0]
        matches = [
            child for child in directories if parsed.step and child.name.endswith(parsed.step)
        ]
        if len(matches) == 1:
            return matches[0]
        raise SpecError(f"{role}：{spec} 解析不到唯一的作业目录（{base}）")
    if text.startswith("dir:"):
        text = text[len("dir:") :]
    path = Path(text)
    if not path.is_dir():
        raise SpecError(f"{role}：{path} 不是目录")
    markers = (
        "OUTCAR",
        "LOCPOT",
        "CHGCAR",
        "COHPCAR.lobster",
        "lobsterin",
        "POSCAR",
        "CONTCAR",
    )
    if any((path / name).is_file() for name in markers):
        return path
    outputs = path / "outputs"
    if outputs.is_dir():
        return outputs
    raise SpecError(
        f"{role}：{path} 里没有 OUTCAR/LOCPOT/CHGCAR/COHPCAR.lobster（先 `assayer fetch`）"
    )


def _load_run(context: AppContext, spec: str, *, role: str) -> _Run:
    directory = _resolve_directory(context, spec, role=role)
    poscar = directory / "CONTCAR"
    if not poscar.is_file() or poscar.stat().st_size < 8:
        poscar = directory / "POSCAR"
    if not poscar.is_file():
        raise SpecError(f"{directory}：既没有 CONTCAR 也没有 POSCAR")
    lattice, symbols, frac = read_geometry(poscar)
    tags = _read_tags(directory)
    label = Path(spec.strip().removeprefix("dir:").removeprefix("run:")).name or role
    return _Run(
        label=label,
        directory=directory,
        tags=tags,
        symbols=symbols,
        lattice=lattice,
        frac_coords=frac,
    )


def _read_tags(directory: Path) -> dict[str, str]:
    path = directory / "INCAR"
    if not path.is_file():
        return {}
    return parse_incar_tags(path.read_text(encoding="utf-8", errors="replace"))


def _read_outcar(directory: Path) -> str:
    path = directory / "OUTCAR"
    if not path.is_file():
        raise SpecError(f"{directory}：没有 OUTCAR（功函数要它的 E-fermi）")
    text = path.read_text(encoding="utf-8", errors="replace")
    if OUTCAR_FOOTER not in text:
        raise SpecError(
            f"{directory}：OUTCAR 没有正常收尾（缺 {OUTCAR_FOOTER!r}）："
            "这个作业可能还在跑或被杀掉了"
        )
    return text


def _locpot_dataset_note(n_datasets: int, *, action: str) -> str:
    """LOCPOT 多数据集时说明"只用了哪一份"（措辞按 2 份 / 4 份区分）。

    编号语义来自 ``engines/vasp/locpot.py``：ISPIN=2 的 2 份是自旋↑/↓；
    LNONCOLLINEAR 的 4 份是 **标量势 + B 场 σx/σy/σz**——``dataset[0]`` 是标量势，
    不是"自旋↑"，两种布局不能混写同一句 note。
    """
    if n_datasets == 2:
        return (
            "LOCPOT 有 2 份数据集（ISPIN=2：自旋↑/↓）："
            f"{action}只用 dataset[0]（自旋↑），自旋↓ 未参与；请确认这是要报的通道"
        )
    return (
        f"LOCPOT 有 {n_datasets} 份数据集（非共线：dataset[0]=标量势，"
        "dataset[1:]=B 场 σx/σy/σz）："
        f"{action}只用 dataset[0]（标量势），σ 分量未参与"
    )


# --------------------------------------------------------------------------- 功函数


def run_workfunction(
    context: AppContext,
    *,
    console: Console,
    spec: str,
    axis: int = 2,
    sample_width: float | None = None,
    plot: str | None = None,
    json_output: bool = False,
    out: str | None = None,
) -> int:
    run = _load_run(context, spec, role="表面")
    locpot_path = run.directory / "LOCPOT"
    if not locpot_path.is_file():
        raise SpecError(
            f"{run.directory}：没有 LOCPOT——功函数要 LVTOT=.TRUE. 的静态计算"
            "（LVTOT 只在静态/单点里有意义）"
        )

    refusals: list[str] = []
    notes: list[str] = []
    outcar = _read_outcar(run.directory)
    efermi = fermi_level(outcar)
    if efermi is None:
        refusals.append("OUTCAR 里没有 E-fermi 行：这份输出不是 VASP 正常收尾的结果")
        efermi = 0.0

    # LVHAR 会**覆盖** LVTOT：LOCPOT 只剩 Hartree 项，而 E_F 是相对总势的零点。
    # 两个证据来源都看：INCAR 里写了什么、OUTCAR 的参数块里实际生效了什么
    # （实测 LVTOT=.TRUE. 同时 LVHAR=.TRUE. 时，OUTCAR 会把 LVTOT 回显成 F）。
    outcar_lvhar = _outcar_flag(outcar, "LVHAR")
    if _flag(run.tags, "LVHAR") or outcar_lvhar:
        refusals.append(
            "INCAR 里 LVHAR=.TRUE.：LOCPOT 里只有 Hartree 项（实测 LVHAR 会盖掉 LVTOT，"
            "文件名与头部完全一样，看不出来），而 E_F 是相对总势的零点——"
            "这样算出的功函数会偏 0.1 eV 量级。改成 LVTOT=.TRUE. / LVHAR=.FALSE. 重算"
        )
    if not _flag(run.tags, "LVTOT") and not _flag(run.tags, "LVHAR"):
        notes.append("INCAR 里没看到 LVTOT/LVHAR：LOCPOT 的来源无法核对（按总势处理）")

    try:
        data = parse_locpot(locpot_path.read_text(encoding="utf-8", errors="replace"))
        average = planar_average(data, axis=axis)
    except LocpotFormatError as exc:
        raise SpecError(f"{locpot_path}：{exc}") from exc
    if data.n_datasets > 1:
        # 多数据集时 planar_average 默认 dataset=0：不能静默，且 2 份/4 份的
        # dataset[0] 含义不同（自旋↑ vs 标量势）。
        notes.append(_locpot_dataset_note(data.n_datasets, action="功函数"))

    length = average.lattice_length
    coords = [
        float(
            sum(
                data.frac_coords[atom][row] * data.scale * data.lattice[row][axis]
                for row in range(3)
            )
        )
        for atom in range(len(data.frac_coords))
    ]
    start, end, _width, crossings = vacuum_gap(coords, axis_length=length)
    gap = vacuum_level(
        average.positions,
        average.values,
        start_ang=start,
        end_ang=end,
        axis_length=length,
        sample_width=sample_width,
    )
    result = work_function(gap, efermi)
    refusals.extend(result.refusals)
    notes.extend(result.notes)

    payload = _workfunction_payload(run, gap, result, axis=axis, plot=None)
    # CLI 侧的理由（LVHAR 盖掉 LVTOT、缺 E-fermi）也必须进 JSON，否则 --json 少了判据
    payload["refusals"] = list(refusals)
    # 同理，CLI 侧的 note（多数据集只用 dataset[0]、来源无法核对）也要进 JSON；
    # 结果对象自己的 notes 已经由 _workfunction_payload 带出。
    payload["notes"] = list(dict.fromkeys([*result.notes, *notes]))
    _render_workfunction(console, run, gap, result, refusals, notes, crossings)
    if plot:
        payload["plot"] = _plot_workfunction(Path(plot), run, gap, result, console)
    verdict = "拒绝判定" if refusals else "正常"
    console.print(
        f"[bold]功函数：{verdict}[/bold]；{len(result.work_functions)} 个取值、"
        f"{len(refusals)} 条拒绝理由"
    )
    emit_conclusion(console, payload, json_output=json_output, out=out)
    return EXIT_REFUSE if refusals else 0


def _outcar_flag(text: str, name: str) -> bool:
    """OUTCAR 参数块里某个逻辑标签是否生效（``LVHAR = T   write LOCPOT...``）。"""
    import re

    pattern = re.compile(rf"^\s*{name}\s*=\s*([TF])\b", re.IGNORECASE | re.MULTILINE)
    matches = pattern.findall(text)
    return bool(matches) and matches[-1].upper() == "T"


def _flag(tags: dict[str, str], name: str) -> bool:
    value = tags.get(name, "").strip().upper().replace(".", "").replace(" ", "")
    return value in {"TRUE", "T"}


def _workfunction_payload(
    run: _Run,
    gap: Any,
    result: WorkFunctionResult,
    *,
    axis: int,
    plot: str | None,
) -> dict[str, Any]:
    return {
        "schema": WORKFUNCTION_SCHEMA,
        "run": {"label": run.label, "directory": str(run.directory), "incar": run.tags},
        "axis": axis,
        "fermi_ev": result.fermi_ev,
        "vacuum": {
            "start_ang": gap.start_ang,
            "end_ang": gap.end_ang,
            "width_ang": gap.width_ang,
            "sample_width_ang": gap.window_width_ang,
            "mean_ev": gap.mean_ev,
            "roughness_ev": gap.roughness_ev,
            "slope_ev_per_ang": gap.slope_ev_per_ang,
            "step_ev": gap.step_ev,
            "crossings": gap.crossings,
        },
        "work_functions": [
            {
                "label": point.label,
                "vacuum_ev": point.vacuum_ev,
                "fermi_ev": point.fermi_ev,
                "value_ev": point.value_ev,
                "gap_width_ang": point.gap_width_ang,
            }
            for point in result.work_functions
        ],
        "spread_ev": result.spread_ev,
        "flat": result.flat,
        "refusals": list(result.refusals),
        "notes": list(result.notes),
        "plot": plot,
    }


def _render_workfunction(
    console: Console,
    run: _Run,
    gap: Any,
    result: WorkFunctionResult,
    refusals: list[str],
    notes: list[str],
    crossings: int,
) -> None:
    table = Table(title=f"功函数（{run.label}）", header_style="bold")
    table.add_column("量", style="cyan")
    table.add_column("值", justify="right")
    table.add_row("E_F（同一份 OUTCAR）", f"{result.fermi_ev:+.4f} eV")
    table.add_row(
        "真空段",
        f"[{gap.start_ang:.2f}, {gap.end_ang:.2f}] Å｜宽 {gap.width_ang:.2f} Å"
        + ("（跨晶胞边界）" if crossings else ""),
    )
    table.add_row(
        "取样段（真空中央）",
        f"{gap.window_width_ang:.2f} Å｜起伏 {gap.roughness_ev * 1000:.0f} meV",
    )
    table.add_row("E_vac", f"{gap.mean_ev:+.4f} eV")
    table.add_row(
        "宏观台阶（斜率×厚度）",
        f"{gap.step_ev:+.3f} eV（{gap.slope_ev_per_ang * 1000:+.1f} meV/Å）",
    )
    for point in result.work_functions:
        table.add_row(f"W（{point.label}）", f"[bold]{point.value_ev:.4f} eV[/bold]")
    console.print(table)

    for refusal in refusals:
        console.print(f"[red]✗ {refusal}[/red]")
    for note in notes:
        console.print(f"[yellow]· {note}[/yellow]")


def _plot_workfunction(
    target: Path, run: _Run, gap: Any, result: WorkFunctionResult, console: Console
) -> str:
    from assayer.analysis.plots import plot_work_function

    if not result.work_functions:
        console.print("[yellow]· 没有功函数可画（先看拒绝理由）[/yellow]")
        return ""
    locpot = parse_locpot((run.directory / "LOCPOT").read_text(encoding="utf-8", errors="replace"))
    average = planar_average(locpot, axis=2)
    path = plot_work_function(
        target,
        positions=average.positions,
        values=average.values,
        vacuum_center_ang=(gap.start_ang + gap.width_ang / 2) % average.lattice_length,
        vacuum_sample_ang=gap.window_width_ang,
        fermi_ev=result.fermi_ev,
        work_function_ev=result.work_functions[0].value_ev,
        axis_length=average.lattice_length,
        title=f"{run.label}：W = {result.work_functions[0].value_ev:.2f} eV",
    )
    console.print(f"[green]图已写入 {path}[/green]")
    return str(path)


# --------------------------------------------------------------------------- 差分电荷


def run_charge_difference(
    context: AppContext,
    *,
    console: Console,
    total: str,
    slab: str,
    fragment: str,
    axis: int = 2,
    plot: str | None = None,
    json_output: bool = False,
    out: str | None = None,
) -> int:
    total_run = _load_run(context, total, role="板层+吸附质")
    slab_run = _load_run(context, slab, role="板层")
    fragment_run = _load_run(context, fragment, role="吸附质碎片")

    refusals: list[str] = []
    notes: list[str] = []
    maps = []
    for run in (total_run, slab_run, fragment_run):
        path = run.directory / "CHGCAR"
        if not path.is_file():
            raise SpecError(f"{run.directory}：没有 CHGCAR——差分电荷要三项都在 LCHARG=.TRUE. 下算")
        maps.append(parse_chgcar_file(path))

    cells = [np.asarray(item.cell, dtype=float) for item in maps]
    for index, (run, cell) in enumerate(
        zip((total_run, slab_run, fragment_run), cells, strict=True)
    ):
        if np.max(np.abs(cell - cells[0])) > CELL_TOLERANCE:
            refusals.append(
                f"{run.label}：晶胞与板层+吸附质的不一致（最大差 "
                f"{np.max(np.abs(cell - cells[0])):.2e} Å）——三项必须是同一个晶胞"
            )
        _ = index
    grids = [tuple(int(value) for value in item.grid) for item in maps]
    if len(set(grids)) != 1:
        refusals.append(
            f"三项的 FFT 网格不一致（{grids}）：换过 PREC/ADDGRID/ENCUT 就会这样，"
            "逐点相减没有意义（不能插值）"
        )
    for name in GRID_TAGS:
        values = {run.label: run.tags.get(name) for run in (total_run, slab_run, fragment_run)}
        distinct = {value for value in values.values() if value is not None}
        if len(distinct) > 1:
            refusals.append(f"三项的 {name} 不一致（{values}）：网格/基组必须一致")
    for name in OCCUPATION_TAGS:
        values = {run.label: run.tags.get(name) for run in (total_run, slab_run, fragment_run)}
        distinct = {value for value in values.values() if value is not None}
        if len(distinct) > 1:
            notes.append(f"三项的 {name} 不同（{values}）：占据方式不同会让差分里混进展宽效应")

    charges = [electrons_per_point(item) for item in maps]
    result = charge_difference(
        charges[0],
        charges[1],
        charges[2],
        cell=cells[0].tolist(),
        axis=axis,
        boundaries=_boundaries(total_run, axis=axis),
        labels=_layer_labels(total_run, axis=axis),
    )
    refusal = conservation_refusal(result)
    if refusal:
        refusals.append(refusal)
    gained, lost = transfer_highlights(result)
    if not gained and not lost:
        notes.append(
            "没有任何一层的净电荷超过门限（0.05 e）：这份差分没有可读的电荷转移"
            "（或者三个体系本来就一样）"
        )

    payload = _charge_payload(total_run, slab_run, fragment_run, result, axis=axis, plot=None)
    payload["refusals"] = list(refusals)
    _render_charge(console, total_run, slab_run, fragment_run, result, refusals, notes)
    if plot:
        payload["plot"] = _plot_charge(Path(plot), result, console)
    verdict = "拒绝判定" if refusals else "正常"
    console.print(
        f"[bold]差分电荷：{verdict}[/bold]；得电子层 {len(gained)}、失电子层 {len(lost)}、"
        f"{len(refusals)} 条拒绝理由"
    )
    emit_conclusion(console, payload, json_output=json_output, out=out)
    return EXIT_REFUSE if refusals else 0


def _boundaries(run: _Run, *, axis: int) -> tuple[float, ...]:
    coords = [
        float(sum(run.frac_coords[index][dim] * run.lattice[dim][axis] for dim in range(3)))
        for index in range(len(run.frac_coords))
    ]
    length = float(np.linalg.norm(run.lattice[axis]))
    return layer_boundaries(coords, axis_length=length)


def _layer_labels(run: _Run, *, axis: int, tolerance: float = 0.30) -> list[str]:
    """逐层的标签：元素组成 + 平均高度（排序与 ``layer_boundaries`` 一致）。"""
    coords = [
        float(sum(run.frac_coords[index][dim] * run.lattice[dim][axis] for dim in range(3)))
        for index in range(len(run.frac_coords))
    ]
    order = np.argsort(coords)
    levels: list[list[int]] = [[int(order[0])]]
    for position in order[1:]:
        if coords[int(position)] - coords[levels[-1][-1]] <= tolerance:
            levels[-1].append(int(position))
        else:
            levels.append([int(position)])
    labels: list[str] = []
    for level in levels:
        symbols = sorted({run.symbols[index] for index in level})
        composition = "".join(
            f"{symbol}{sum(1 for index in level if run.symbols[index] == symbol)}"
            for symbol in symbols
        )
        height = float(np.mean([coords[index] for index in level]))
        labels.append(f"{composition} @ {height:.2f} Å")
    return labels


def _charge_payload(
    total_run: _Run,
    slab_run: _Run,
    fragment_run: _Run,
    result: Any,
    *,
    axis: int,
    plot: str | None,
) -> dict[str, Any]:
    return {
        "schema": CHARGE_SCHEMA,
        "runs": {
            "total": {"label": total_run.label, "directory": str(total_run.directory)},
            "slab": {"label": slab_run.label, "directory": str(slab_run.directory)},
            "fragment": {"label": fragment_run.label, "directory": str(fragment_run.directory)},
        },
        "axis": axis,
        "grid": list(result.grid),
        "cell_volume": result.cell_volume,
        "total_electrons": result.total_electrons,
        "conserved": result.conserved,
        "dipole_e_ang": result.dipole_e_ang,
        "dipole_debye": result.dipole_debye,
        "max_accumulation": result.max_accumulation,
        "max_depletion": result.max_depletion,
        "layers": [
            {
                "label": layer.label,
                "z_start_ang": layer.z_start_ang,
                "z_end_ang": layer.z_end_ang,
                "delta_electrons": layer.delta_electrons,
            }
            for layer in result.layers
        ],
        "profile": [[float(z), float(value)] for z, value in result.profile],
        "plot": plot,
    }


def _render_charge(
    console: Console,
    total_run: _Run,
    slab_run: _Run,
    fragment_run: _Run,
    result: Any,
    refusals: list[str],
    notes: list[str],
) -> None:
    console.print(
        f"三项：{total_run.label} − {slab_run.label} − {fragment_run.label}"
        f"｜网格 {result.grid[0]}×{result.grid[1]}×{result.grid[2]}"
    )
    if result.layers:
        table = Table(title="逐层净电荷（正=得电子）", header_style="bold")
        table.add_column("层", style="cyan")
        table.add_column("区间 (Å)", justify="right")
        table.add_column("ΔN (e)", justify="right")
        for layer in result.layers:
            style = (
                "green"
                if layer.delta_electrons > 0
                else ("red" if layer.delta_electrons < 0 else "")
            )
            table.add_row(
                layer.label,
                f"{layer.z_start_ang:.2f}–{layer.z_end_ang:.2f}",
                f"[{style}]{layer.delta_electrons:+.4f}[/{style}]"
                if style
                else f"{layer.delta_electrons:+.4f}",
            )
        console.print(table)
    console.print(
        f"积分 {result.total_electrons:+.4f} e（应为 0）｜偶极 {result.dipole_debye:+.3f} D｜"
        f"最大累积 {result.max_accumulation:+.4f} e/Å³、最大耗减 {result.max_depletion:+.4f} e/Å³"
    )
    for refusal in refusals:
        console.print(f"[red]✗ {refusal}[/red]")
    for note in notes:
        console.print(f"[yellow]· {note}[/yellow]")


def _plot_charge(target: Path, result: Any, console: Console) -> str:
    from assayer.analysis.plots import plot_charge_difference

    path = plot_charge_difference(
        target,
        profile=result.profile,
        layers=[(layer.label, layer.z_start_ang, layer.z_end_ang) for layer in result.layers],
        dipole_debye=result.dipole_debye,
        title="差分电荷密度（板层+吸附质 − 板层 − 吸附质）",
    )
    console.print(f"[green]图已写入 {path}[/green]")
    return str(path)


# --------------------------------------------------------------------------- COHP


def run_cohp(
    context: AppContext,
    *,
    console: Console,
    spec: str | None = None,
    cohpcar: str | None = None,
    icohplist: str | None = None,
    write_inputs: bool = False,
    bonds: str | None = None,
    fermi: float | None = None,
    plot: str | None = None,
    json_output: bool = False,
    out: str | None = None,
) -> int:
    if spec is None and cohpcar is None:
        raise SpecError("要么给一个作业目录（读里面的 COHPCAR.lobster），要么用 --cohpcar")
    directory = _resolve_directory(context, spec, role="COHP") if spec else Path(".")
    run = _load_run(context, spec, role="COHP") if spec else None
    directory = run.directory if run is not None else directory

    if write_inputs:
        elements = sorted(set(run.symbols)) if run is not None else []
        if not elements:
            raise SpecError("--write-inputs 要从 POSCAR 读元素，目录里得有 POSCAR/CONTCAR")
        path = write_cohp_inputs(directory, elements=elements)
        console.print(
            f"[green]已写入 {path}[/green]：把 WAVECAR（LWAVE=.TRUE.、ISYM=-1）与 POTCAR、"
            "vasprun.xml 放在同一目录，再跑 LOBSTER；跑完用 `assayer cohp <目录>` 读结论"
        )
        payload = {
            "schema": COHP_SCHEMA,
            "directory": str(directory),
            "elements": elements,
            "lobsterin": str(path),
            "refusals": [],
            "notes": [LOBSTER_HINT],
        }
        emit_conclusion(console, payload, json_output=json_output, out=out)
        return 0

    path = Path(cohpcar) if cohpcar else directory / "COHPCAR.lobster"
    if not path.is_file():
        raise SpecError(
            f"{path}：找不到 COHPCAR.lobster。{LOBSTER_HINT}。"
            "本仓库的 VASP 6.5.0 集群上没有 LOBSTER（源码里也没有 COHP 输出），"
            "所以这一步只能读别处算好的文件——先 `assayer cohp <目录> --write-inputs` 拿 lobsterin"
        )
    parsed = parse_cohpcar(path.read_text(encoding="utf-8", errors="replace"), efermi=fermi)
    notes: list[str] = []
    if fermi is None and abs(parsed.efermi) < 1e-6:
        notes.append(
            "COHPCAR 的 E_F = 0：LOBSTER 把能量轴平移到费米能级上，"
            "所以积分上限就是 0（不是把 E_F 当 0 处理）"
        )
    selected = parsed.bonds()
    if bonds:
        pattern = bonds.lower()
        selected = [bond for bond in selected if pattern in bond.label.lower()]
        if not selected:
            raise SpecError(
                f"--bonds {bonds!r} 没有匹配到任何键（可用：{', '.join(b.label for b in parsed.bonds())}）"
            )
    analysis = cohp_summary(selected, parsed.energies.tolist(), parsed.efermi)

    icohp_path = Path(icohplist) if icohplist else directory / "ICOHPLIST.lobster"
    entries: list[Any] = []
    if icohp_path.is_file():
        try:
            entries = parse_icohplist(icohp_path.read_text(encoding="utf-8", errors="replace"))
        except SurfaceFormatError as exc:
            # 文件存在但读不了：**不能**让它冒到 _guard 变成"cohp 失败"（那会让人
            # 以为整个 COHP 结论不可用）。COHPCAR 的键级仍然成立，降级成 note，
            # 但必须明确写出"这一次没有做对账"。
            notes.append(
                f"{icohp_path.name} 存在但不可解析（{exc}）：本次只报 COHPCAR 的键级，"
                "不做 COHPCAR↔ICOHPLIST 对账"
            )
    mismatches = _icohp_mismatch(analysis, entries)
    analysis.notes = tuple(list(analysis.notes) + notes)
    payload = _cohp_payload(run, path, parsed, analysis, entries, mismatches, plot=None)
    _render_cohp(console, path, parsed, analysis, mismatches)
    if plot:
        payload["plot"] = _plot_cohp(Path(plot), parsed, analysis, console)
    verdict = "拒绝判定" if analysis.refusals else "正常"
    console.print(
        f"[bold]COHP：{verdict}[/bold]；{len(analysis.summaries)} 条键、"
        f"{len(analysis.refusals)} 条拒绝理由"
    )
    emit_conclusion(console, payload, json_output=json_output, out=out)
    return EXIT_REFUSE if analysis.refusals else 0


def _icohp_mismatch(analysis: CohpAnalysis, entries: list[Any]) -> list[str]:
    """COHPCAR 的积分末值与 ICOHPLIST 的对账（同一份数据的两个文件）。

    **不能按 label 建 dict**：同一对原子在 ICOHPLIST 里会因平移矢量不同出现多条
    记录（键长也不同），last-wins 会让总和被最后一条冒充；而 ``parse_cohpcar``
    是按原子对把同名键的列**求和**成一条 summary 的。所以这里先把 ICOHPLIST 里
    同一 pair 的 total 求和，再与 summary 比——两边的聚合口径才对得上。
    """
    if not entries:
        return []
    by_pair: dict[str, list[Any]] = {}
    for entry in entries:
        by_pair.setdefault(entry.label, []).append(entry)
    problems: list[str] = []
    for summary in analysis.summaries:
        # summary.label 可能带"（N 组轨道求和）"后缀；pair 是它的前缀。
        pair = summary.label.split("（")[0]
        group = by_pair.get(pair)
        if not group:
            continue
        total = float(sum(entry.total for entry in group))
        if abs(total - summary.icohp_at_fermi) > max(0.05, 0.05 * abs(total)):
            detail = ""
            if len(group) > 1:
                distances = "、".join(f"{entry.length:.3f} Å" for entry in group)
                multiplicities = sorted(
                    {entry.multiplicity for entry in group if entry.multiplicity != 1.0}
                )
                detail = (
                    f"（同一 pair 的 {len(group)} 条平移记录已按 ICOHPLIST 原值求和：{distances}"
                )
                if multiplicities:
                    # 2.2.1 的 6 列第 6 列是"等价键条数"，**不是 ICOHP 的倍数**：
                    # parse_cohpcar 侧没有多重度列，两边都按"每条记录一个列"的原始
                    # 口径对账；单边乘倍数会造出假不一致。
                    detail += (
                        f"；这些记录的多重度为 {multiplicities}，不参与换算"
                        "（COHPCAR 侧没有多重度列）"
                    )
                detail += "）"
            problems.append(
                f"{summary.label}：COHPCAR 积分 {summary.icohp_at_fermi:+.3f} 与 "
                f"ICOHPLIST {total:+.3f} 不一致{detail}——两个文件的 E_F 或键表可能不是同一次"
            )
    return problems


def _cohp_payload(
    run: _Run | None,
    path: Path,
    parsed: Any,
    analysis: CohpAnalysis,
    entries: list[Any],
    mismatches: list[str],
    *,
    plot: str | None,
) -> dict[str, Any]:
    return {
        "schema": COHP_SCHEMA,
        "directory": str(run.directory) if run is not None else str(path.parent),
        "cohpcar": str(path),
        "kind": parsed.kind,
        "version": parsed.version,
        "efermi": analysis.efermi,
        "spin_polarized": parsed.spin_polarized,
        "orbital_resolved": parsed.orbital_resolved,
        "sign_convention": analysis.sign_convention,
        "energies": list(analysis.energies),
        "bonds": [
            {
                "label": summary.label,
                "length_ang": summary.length_ang,
                "sites": list(summary.sites),
                "icohp_at_fermi": summary.icohp_at_fermi,
                "bonding": summary.bonding,
                "antibonding": summary.antibonding,
                "antibonding_below_fermi": summary.antibonding_below_fermi,
                "cohp": np.asarray(bond.total_cohp, dtype=float).tolist(),
                "icohp": np.asarray(bond.total_icohp, dtype=float).tolist(),
            }
            for summary, bond in zip(analysis.summaries, analysis.bonds, strict=True)
        ],
        "icohplist": [
            {
                "label": entry.label,
                "length_ang": entry.length,
                "multiplicity": entry.multiplicity,
                "total": entry.total,
            }
            for entry in entries
        ],
        "mismatches": mismatches,
        "refusals": list(analysis.refusals),
        "notes": list(analysis.notes),
        "plot": plot,
    }


def _render_cohp(
    console: Console,
    path: Path,
    parsed: Any,
    analysis: CohpAnalysis,
    mismatches: list[str],
) -> None:
    console.print(
        f"{path.name}（{parsed.kind}"
        + (f" v{parsed.version}" if parsed.version else "")
        + f"｜{'自旋极化' if parsed.spin_polarized else '非自旋极化'}"
        + f"｜{len(analysis.summaries)} 条键）｜{analysis.sign_convention}"
    )
    table = Table(title="键级（费米能级以下）", header_style="bold")
    table.add_column("键", style="cyan")
    table.add_column("键长 (Å)", justify="right")
    table.add_column("−ICOHP(E_F)", justify="right")
    table.add_column("成键", justify="right")
    table.add_column("反键", justify="right")
    table.add_column("E_F 下有反键态")
    for summary in analysis.summaries:
        table.add_row(
            summary.label,
            f"{summary.length_ang:.3f}" if summary.length_ang is not None else "—",
            f"[bold]{summary.icohp_at_fermi:+.4f}[/bold]",
            f"{summary.bonding:+.4f}",
            f"{summary.antibonding:+.4f}",
            "是" if summary.antibonding_below_fermi else "否",
        )
    console.print(table)
    for problem in mismatches:
        console.print(f"[red]✗ {problem}[/red]")
    for refusal in analysis.refusals:
        console.print(f"[red]✗ {refusal}[/red]")
    for note in analysis.notes:
        console.print(f"[yellow]· {note}[/yellow]")


def _plot_cohp(target: Path, parsed: Any, analysis: CohpAnalysis, console: Console) -> str:
    from assayer.analysis.plots import plot_cohp

    curves = [
        (
            summary.label,
            np.asarray(bond.total_cohp, dtype=float).tolist(),
            np.asarray(bond.total_icohp, dtype=float).tolist(),
        )
        for summary, bond in zip(analysis.summaries, analysis.bonds, strict=True)
    ]
    path = plot_cohp(
        target,
        energies=analysis.energies,
        curves=curves,
        fermi_ev=analysis.efermi,
        title=f"{parsed.kind}（{analysis.sign_convention}）",
    )
    console.print(f"[green]图已写入 {path}[/green]")
    return str(path)
