"""``assayer interlayer`` / ``vdw-scan`` / ``vdw-check`` / ``heterostructure``（P3-10 vdW）。

任务清单 §6 P3-10 的两条验收——**vdW 泛函与校正自洽 / 层间距正确**——各有一个
入口，外加"怎么得到层间距"的两条独立路径：

* ``interlayer``：从一次算完的结构（CONTCAR/POSCAR）量层间距，同时报**层心距**
  与**层间最近原子距离**；带 ``--reference`` 时按原子归一算结合能。
* ``vdw-scan``：一串固定 c 的单点能量 → Morse 拟合出 ``d0`` 与阱深。它与弛豫出来的
  间距是**两条独立证据**，对不上就说明有一条错了（比如扫描时冻结了内坐标）。
* ``vdw-check``：把 INCAR/OUTCAR 里实际生效的色散设置判成"自洽/不自洽"。
  三条实测过的坑：``LUSE_VDW`` 与 ``IVDW`` 双计（不报错）、``IVDW=13``（D4）在没编
  ``-DDFTD4`` 的二进制上 fatal、``GGA=MK`` 配 D3 也 fatal（D3 参数表里没有它）。
* ``heterostructure``：两套面内晶格的对角共格匹配 + 叠层 + 补真空，输出 POSCAR。
  应变超过门限就拒绝，并把候选倍数列出来。

退出码：``0`` = 正常；``2`` = 拒绝判定（设置不自洽 / 层数不足 / 应变超限 / 缺能量）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

from assayer.analysis.vdw import (
    build_heterostructure,
    consistency,
    fit_equilibrium,
    layered_stack,
)
from assayer.cli.context import AppContext
from assayer.cli.report import emit_conclusion
from assayer.cli.spec import SpecError
from assayer.engines.vasp.neb import parse_incar_tags, read_geometry
from assayer.engines.vasp.parser import RE_FREE_ENERGY_TOTEN
from assayer.engines.vasp.vdw import dftd4_state, vdw_setting_from_incar, vdw_setting_from_outcar
from assayer.models.vdw import (
    LAYER_GAP_DEFAULT,
    PLANE_TOLERANCE,
    ScanPoint,
    VdwFormatError,
    VdwSetting,
)

#: 层间距结论的 schema
INTERLAYER_SCHEMA = "assayer.interlayer/1"

#: E(d) 扫描结论的 schema
SCAN_SCHEMA = "assayer.vdw_scan/1"

#: 色散自洽结论的 schema
CHECK_SCHEMA = "assayer.vdw_check/1"

#: 异质结拼接结论的 schema
HETEROSTRUCTURE_SCHEMA = "assayer.heterostructure/1"

#: 拒绝判定的退出码
EXIT_REFUSE = 2

#: 拟合出的间距与弛豫间距超过它就算"两条证据不一致"（Å）。
SPACING_AGREEMENT_ANG = 0.05

#: OUTCAR 正常收尾的标志
OUTCAR_FOOTER = "General timing and accounting"


# --------------------------------------------------------------------------- 读目录


@dataclass
class _Run:
    """一个作业目录里"vdW 要用的那几样"。"""

    label: str
    directory: Path
    symbols: list[str]
    lattice: np.ndarray
    frac_coords: np.ndarray
    tags: dict[str, str]
    outcar: str | None

    @property
    def complete(self) -> bool:
        return self.outcar is not None and OUTCAR_FOOTER in self.outcar

    def energy(self) -> float | None:
        """最后一次 ``free  energy   TOTEN``（eV）；没有就是 ``None``。"""
        if self.outcar is None:
            return None
        matches = RE_FREE_ENERGY_TOTEN.findall(self.outcar)
        return float(matches[-1]) if matches else None

    def setting(self) -> VdwSetting:
        """实际生效的色散设置：有 OUTCAR 读 OUTCAR，否则退回 INCAR。"""
        if self.outcar is not None:
            return vdw_setting_from_outcar(self.outcar)
        return vdw_setting_from_incar(self.tags)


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
    markers = ("POSCAR", "CONTCAR", "OUTCAR", "INCAR")
    if any((path / name).is_file() for name in markers):
        return path
    outputs = path / "outputs"
    if outputs.is_dir():
        return outputs
    raise SpecError(f"{role}：{path} 里没有 POSCAR/CONTCAR/OUTCAR（先 `assayer fetch`）")


def _load_run(context: AppContext, spec: str, *, role: str) -> _Run:
    directory = _resolve_directory(context, spec, role=role)
    poscar = directory / "CONTCAR"
    if not poscar.is_file() or poscar.stat().st_size < 8:
        poscar = directory / "POSCAR"
    if not poscar.is_file():
        raise SpecError(f"{directory}：既没有 CONTCAR 也没有 POSCAR")
    lattice, symbols, frac = read_geometry(poscar)
    incar = directory / "INCAR"
    tags = (
        parse_incar_tags(incar.read_text(encoding="utf-8", errors="replace"))
        if incar.is_file()
        else {}
    )
    outcar_path = directory / "OUTCAR"
    outcar = (
        outcar_path.read_text(encoding="utf-8", errors="replace") if outcar_path.is_file() else None
    )
    label = Path(spec.strip().removeprefix("dir:").removeprefix("run:")).name or role
    return _Run(
        label=label,
        directory=directory,
        symbols=symbols,
        lattice=lattice,
        frac_coords=frac,
        tags=tags,
        outcar=outcar,
    )


def _stack_of(run: _Run, *, axis: int, layer_gap: float, plane_tolerance: float) -> Any:
    try:
        return layered_stack(
            run.lattice,
            run.frac_coords,
            run.symbols,
            axis=axis,
            layer_gap=layer_gap,
            plane_tolerance=plane_tolerance,
        )
    except VdwFormatError as exc:
        raise SpecError(f"{run.directory}：{exc}") from exc


# --------------------------------------------------------------------------- 层间距


def run_interlayer(
    context: AppContext,
    *,
    console: Console,
    specs: list[str],
    reference: str | None = None,
    axis: int = 2,
    layer_gap: float = LAYER_GAP_DEFAULT,
    plane_tolerance: float = PLANE_TOLERANCE,
    plot: str | None = None,
    plot_reference: float | None = None,
    json_output: bool = False,
    out: str | None = None,
) -> int:
    runs = [_load_run(context, spec, role="层状结构") for spec in specs]
    ref_run = _load_run(context, reference, role="单层参照") if reference else None

    refusals: list[str] = []
    notes: list[str] = []
    entries: list[dict[str, Any]] = []
    table = Table(title="层间距", header_style="bold")
    table.add_column("算例", style="cyan")
    table.add_column("色散设置")
    table.add_column("层数", justify="right")
    table.add_column("c (Å)", justify="right")
    table.add_column("层心距 (Å)", justify="right")
    table.add_column("间隙 (Å)", justify="right")
    table.add_column("极差 (Å)", justify="right")

    for run in runs:
        stack = _stack_of(run, axis=axis, layer_gap=layer_gap, plane_tolerance=plane_tolerance)
        setting = run.setting()
        verdict = consistency(setting, outcar_text=run.outcar)
        for issue in verdict.errors:
            refusals.append(f"{run.label}：{issue.message}")
        for issue in verdict.warnings:
            notes.append(f"{run.label}：{issue.message}")
        if stack.ambiguous:
            notes.append(f"{run.label}：分层结果对阈值敏感（见 notes）")
        if stack.n_layers < 2:
            notes.append(f"{run.label}：只有 {stack.n_layers} 层——没有层间距可报")

        energy = run.energy()
        n_atoms = len(run.symbols)
        binding: dict[str, Any] | None = None
        if ref_run is not None:
            ref_energy = ref_run.energy()
            n_ref = len(ref_run.symbols)
            if energy is None or ref_energy is None:
                notes.append(f"{run.label}：缺 free  energy  TOTEN，算不了结合能")
            elif n_ref <= 0 or n_atoms <= 0:
                notes.append(f"{run.label}：原子数异常，算不了结合能")
            else:
                scaled_reference = ref_energy * n_atoms / n_ref
                total = energy - scaled_reference
                binding = {
                    "total_ev": total,
                    "per_atom_ev": total / n_atoms,
                    "n_atoms": n_atoms,
                    "reference_label": ref_run.label,
                    "reference_per_atom_ev": ref_energy / n_ref,
                }
                notes.append(
                    f"{run.label}：结合能 {binding['per_atom_ev'] * 1000:+.1f} meV/atom"
                    f"（参照 {ref_run.label}，同一套设置才算数）"
                )

        mean = stack.mean_spacing_ang
        spread = stack.spacing_spread_ang
        first = stack.spacings[0] if stack.spacings else None
        table.add_row(
            run.label,
            setting.label(),
            str(stack.n_layers),
            f"{stack.period_ang:.3f}",
            f"{mean:.3f}" if mean is not None else "—",
            f"{first.gap_ang:.3f}" if first is not None else "—",
            f"{spread:.3f}" if spread is not None else "—",
        )
        entries.append(
            {
                "label": run.label,
                "directory": str(run.directory),
                "setting": _setting_payload(setting),
                "consistency": {
                    "errors": [item.message for item in verdict.errors],
                    "warnings": [item.message for item in verdict.warnings],
                },
                "period_ang": stack.period_ang,
                "n_layers": stack.n_layers,
                "layers": [
                    {
                        "index": layer.index,
                        "composition": layer.composition,
                        "center_ang": layer.center_ang,
                        "thickness_ang": layer.thickness_ang,
                        "n_atoms": layer.n_atoms,
                    }
                    for layer in stack.layers
                ],
                "spacings": [
                    {
                        "lower": item.lower,
                        "upper": item.upper,
                        "center_distance_ang": item.center_distance_ang,
                        "gap_ang": item.gap_ang,
                        "in_plane_shift_ang": item.in_plane_shift_ang,
                        "closest_pair_ang": item.closest_pair_ang,
                    }
                    for item in stack.spacings
                ],
                "mean_spacing_ang": mean,
                "spacing_spread_ang": spread,
                "energy_ev": energy,
                "n_atoms": n_atoms,
                "binding": binding,
                "notes": list(stack.notes),
            }
        )

    console.print(table)
    for refusal in refusals:
        console.print(f"[red]✗ {refusal}[/red]")
    for note in notes:
        console.print(f"[yellow]· {note}[/yellow]")

    if plot:
        entries_plot = _plot_interlayer(Path(plot), entries, console, reference_ang=plot_reference)
        if entries_plot:
            notes.append(f"图：{entries_plot}")

    payload = {
        "schema": INTERLAYER_SCHEMA,
        "axis": axis,
        "layer_gap_ang": layer_gap,
        "plane_tolerance_ang": plane_tolerance,
        "runs": entries,
        "refusals": refusals,
        "notes": notes,
        "plot": plot,
    }
    verdict_text = "拒绝判定" if refusals else "正常"
    console.print(
        f"[bold]层间距：{verdict_text}[/bold]；{len(entries)} 个算例、{len(refusals)} 条拒绝理由"
    )
    emit_conclusion(console, payload, json_output=json_output, out=out)
    return EXIT_REFUSE if refusals else 0


def _setting_payload(setting: VdwSetting) -> dict[str, Any]:
    scheme = setting.scheme
    variant = setting.variant
    return {
        "ivdw": setting.ivdw,
        "luse_vdw": setting.luse_vdw,
        "gga": setting.gga,
        "aggac": setting.aggac,
        "param1": setting.param1,
        "param2": setting.param2,
        "vdw_s8": setting.vdw_s8,
        "vdw_sr": setting.vdw_sr,
        "vdw_a1": setting.vdw_a1,
        "vdw_a2": setting.vdw_a2,
        "source": setting.source,
        "scheme": None if scheme is None else {"key": scheme.key, "label": scheme.label},
        "variant": None if variant is None else {"key": variant.key, "label": variant.label},
        "label": setting.label(),
    }


def _plot_interlayer(
    target: Path, entries: list[dict[str, Any]], console: Console, *, reference_ang: float | None
) -> str:
    from assayer.analysis.plots import plot_spacing_comparison

    rows = [
        (f"{entry['label']}（{entry['setting']['label']}）", entry["mean_spacing_ang"])
        for entry in entries
        if entry["mean_spacing_ang"] is not None
    ]
    if not rows:
        console.print("[yellow]· 没有层间距可画（都只有一层）[/yellow]")
        return ""
    reference_lines = [("参考", reference_ang)] if reference_ang is not None else []
    path = plot_spacing_comparison(
        target,
        rows=rows,
        reference_lines=reference_lines,
        title="层间距对比（层心距）",
    )
    console.print(f"[green]图已写入 {path}[/green]")
    return str(path)


# --------------------------------------------------------------------------- E(d) 扫描


def run_scan(
    context: AppContext,
    *,
    console: Console,
    specs: list[str],
    axis: int = 2,
    layer_gap: float = LAYER_GAP_DEFAULT,
    relaxed: str | None = None,
    reference_ang: float | None = None,
    plot: str | None = None,
    json_output: bool = False,
    out: str | None = None,
) -> int:
    runs = [_load_run(context, spec, role="E(d) 扫描点") for spec in specs]
    refusals: list[str] = []
    notes: list[str] = []
    points: list[ScanPoint] = []

    for run in runs:
        energy = run.energy()
        if energy is None:
            refusals.append(f"{run.label}：OUTCAR 里没有 free  energy  TOTEN（没跑到 SCF 收尾）")
            continue
        if not run.complete:
            notes.append(f"{run.label}：OUTCAR 没有正常收尾（缺 {OUTCAR_FOOTER!r}）")
        stack = _stack_of(run, axis=axis, layer_gap=layer_gap, plane_tolerance=PLANE_TOLERANCE)
        if not stack.spacings:
            refusals.append(f"{run.label}：只有 {stack.n_layers} 层，取不到层间距")
            continue
        separation = stack.spacings[0].center_distance_ang
        points.append(
            ScanPoint(
                separation_ang=separation,
                energy_ev=energy,
                n_atoms=len(run.symbols),
                label=run.label,
            )
        )

    if refusals:
        for refusal in refusals:
            console.print(f"[red]✗ {refusal}[/red]")
        payload = {
            "schema": SCAN_SCHEMA,
            "axis": axis,
            "points": [
                {
                    "label": point.label,
                    "separation_ang": point.separation_ang,
                    "energy_ev": point.energy_ev,
                    "energy_per_atom_ev": point.energy_per_atom_ev,
                }
                for point in points
            ],
            "refusals": refusals,
            "notes": notes,
        }
        emit_conclusion(console, payload, json_output=json_output, out=out)
        return EXIT_REFUSE

    try:
        fit = fit_equilibrium(points)
    except VdwFormatError as exc:
        # 数据没问题、范围没包住极小点：这是**拒绝判定**（退出码 2），不是用法错误。
        refusals.append(
            f"E(d) 拟合失败：{exc}。扫描范围 {min(point.separation_ang for point in points):.2f}–"
            f"{max(point.separation_ang for point in points):.2f} Å 里没有极小点——"
            "把 c 往两侧多扫几个点（尤其是没有色散校正的方案，极小点可能大 0.3–0.5 Å）"
        )
        payload = {
            "schema": SCAN_SCHEMA,
            "axis": axis,
            "points": [
                {
                    "label": point.label,
                    "separation_ang": point.separation_ang,
                    "energy_ev": point.energy_ev,
                    "energy_per_atom_ev": point.energy_per_atom_ev,
                }
                for point in sorted(points, key=lambda item: item.separation_ang)
            ],
            "fit": None,
            "refusals": refusals,
            "notes": notes,
        }
        for refusal in refusals:
            console.print(f"[red]✗ {refusal}[/red]")
        emit_conclusion(console, payload, json_output=json_output, out=out)
        return EXIT_REFUSE

    table = Table(title="E(d) 扫描点", header_style="bold")
    table.add_column("算例", style="cyan")
    table.add_column("层间距 (Å)", justify="right")
    table.add_column("总能量 (eV)", justify="right")
    table.add_column("每原子 (meV)", justify="right")
    for point in sorted(points, key=lambda item: item.separation_ang):
        table.add_row(
            point.label,
            f"{point.separation_ang:.3f}",
            f"{point.energy_ev:.4f}",
            f"{point.energy_per_atom_ev * 1000:+.2f}",
        )
    console.print(table)

    relaxed_ang: float | None = None
    if relaxed is not None:
        relaxed_run = _load_run(context, relaxed, role="弛豫结果")
        relaxed_stack = _stack_of(
            relaxed_run, axis=axis, layer_gap=layer_gap, plane_tolerance=PLANE_TOLERANCE
        )
        if relaxed_stack.spacings:
            relaxed_ang = relaxed_stack.spacings[0].center_distance_ang
            delta = relaxed_ang - fit.d0_ang
            if abs(delta) > SPACING_AGREEMENT_ANG:
                notes.append(
                    f"拟合 {fit.d0_ang:.3f} Å 与弛豫 {relaxed_ang:.3f} Å 差 {delta:+.3f} Å"
                    f"（门限 {SPACING_AGREEMENT_ANG:.2f} Å）：两条证据不一致——扫描时冻结的"
                    "内坐标、或弛豫没收敛"
                )
            else:
                notes.append(
                    f"拟合 {fit.d0_ang:.3f} Å 与弛豫 {relaxed_ang:.3f} Å 相差 {delta:+.3f} Å："
                    "两条独立路径一致"
                )
        else:
            notes.append(f"{relaxed_run.label}：只有一层，取不到弛豫间距")

    for note in fit.notes:
        notes.append(note)

    print_fit = Table(title="E(d) 拟合（Morse）", header_style="bold")
    print_fit.add_column("量", style="cyan")
    print_fit.add_column("值", justify="right")
    print_fit.add_row("极小点 d0", f"{fit.d0_ang:.4f} Å")
    if fit.depth_ev_per_atom is not None:
        print_fit.add_row("势阱深度", f"{fit.depth_ev_per_atom * 1000:.1f} meV/atom")
    print_fit.add_row("曲率 d²E/dd²", f"{fit.curvature_ev_per_ang2:.3f} eV/Å²/atom")
    print_fit.add_row("残差", f"{fit.residual_ev * 1000:.2f} meV/atom")
    print_fit.add_row("扫描范围", f"{fit.d_min_ang:.2f}–{fit.d_max_ang:.2f} Å")
    if fit.d0_quadratic_ang is not None:
        print_fit.add_row("抛物线交叉校验", f"{fit.d0_quadratic_ang:.4f} Å")
    console.print(print_fit)
    for note in notes:
        console.print(f"[yellow]· {note}[/yellow]")

    if plot:
        path = _plot_scan(
            Path(plot), fit, console, relaxed_ang=relaxed_ang, reference_ang=reference_ang
        )
        notes.append(f"图：{path}")

    payload = {
        "schema": SCAN_SCHEMA,
        "axis": axis,
        "points": [
            {
                "label": point.label,
                "separation_ang": point.separation_ang,
                "energy_ev": point.energy_ev,
                "energy_per_atom_ev": point.energy_per_atom_ev,
                "n_atoms": point.n_atoms,
            }
            for point in sorted(points, key=lambda item: item.separation_ang)
        ],
        "fit": {
            "method": fit.method,
            "d0_ang": fit.d0_ang,
            "e0_ev_per_atom": fit.e0_ev_per_atom,
            "depth_ev_per_atom": fit.depth_ev_per_atom,
            "curvature_ev_per_ang2": fit.curvature_ev_per_ang2,
            "residual_ev": fit.residual_ev,
            "morse_a": fit.morse_a,
            "asymptote_ev_per_atom": fit.asymptote_ev_per_atom,
            "d0_quadratic_ang": fit.d0_quadratic_ang,
            "d_min_ang": fit.d_min_ang,
            "d_max_ang": fit.d_max_ang,
        },
        "relaxed": None
        if relaxed_ang is None
        else {"label": relaxed, "spacing_ang": relaxed_ang, "delta_ang": relaxed_ang - fit.d0_ang},
        "reference_ang": reference_ang,
        "refusals": refusals,
        "notes": notes,
        "plot": plot,
    }
    console.print(
        f"[bold]E(d)：d0 = {fit.d0_ang:.3f} Å[/bold]；{len(points)} 个点、"
        f"残差 {fit.residual_ev * 1000:.1f} meV/atom"
    )
    emit_conclusion(console, payload, json_output=json_output, out=out)
    return 0


def _plot_scan(
    target: Path,
    fit: Any,
    console: Console,
    *,
    relaxed_ang: float | None,
    reference_ang: float | None,
) -> str:
    from assayer.analysis.plots import plot_interlayer_scan

    path = plot_interlayer_scan(
        target,
        separations=[point.separation_ang for point in fit.points],
        energies=[point.energy_per_atom_ev for point in fit.points],
        d0_ang=fit.d0_ang,
        depth_ev_per_atom=fit.depth_ev_per_atom,
        morse_a=fit.morse_a,
        asymptote_ev_per_atom=fit.asymptote_ev_per_atom,
        relaxed_ang=relaxed_ang,
        reference_ang=reference_ang,
        title=f"E(d)：d0 = {fit.d0_ang:.3f} Å",
    )
    console.print(f"[green]图已写入 {path}[/green]")
    return str(path)


# --------------------------------------------------------------------------- 自洽判定


def run_check(
    context: AppContext,
    *,
    console: Console,
    spec: str | None = None,
    incar: str | None = None,
    vdw_dominated: bool = False,
    json_output: bool = False,
    out: str | None = None,
) -> int:
    if spec is None and incar is None:
        raise SpecError("给一个作业目录（读 INCAR/OUTCAR），或用 --incar 直接指定 INCAR")
    if spec is not None:
        run = _load_run(context, spec, role="色散设置")
        directory = run.directory
        setting = run.setting()
        outcar_text = run.outcar
        source_file = str(run.directory / ("OUTCAR" if run.outcar else "INCAR"))
    else:
        assert incar is not None
        path = Path(incar)
        if not path.is_file():
            raise SpecError(f"{path}：找不到这个 INCAR")
        directory = path.parent
        tags = parse_incar_tags(path.read_text(encoding="utf-8", errors="replace"))
        setting = vdw_setting_from_incar(tags)
        outcar_text = None
        source_file = str(path)

    verdict = consistency(setting, outcar_text=outcar_text, vdw_dominated=vdw_dominated)
    dftd4 = dftd4_state(outcar_text) if outcar_text else None

    table = Table(title="色散设置（实际生效）", header_style="bold")
    table.add_column("项", style="cyan")
    table.add_column("值", justify="right")
    table.add_row("方案", setting.label())
    table.add_row("IVDW", str(setting.ivdw))
    table.add_row("LUSE_VDW", "是" if setting.luse_vdw else "否")
    if setting.gga:
        table.add_row("GGA", setting.gga)
    for name, value in (
        ("AGGAC", setting.aggac),
        ("PARAM1", setting.param1),
        ("PARAM2", setting.param2),
        ("VDW_S8", setting.vdw_s8),
        ("VDW_SR", setting.vdw_sr),
        ("VDW_A1", setting.vdw_a1),
        ("VDW_A2", setting.vdw_a2),
    ):
        if value is not None:
            table.add_row(name, f"{value:g}")
    table.add_row("证据来源", "OUTCAR 回显" if setting.source == "outcar" else "INCAR（无 OUTCAR）")
    if dftd4 is not None:
        table.add_row("DFTD4", {"missing": "二进制未编译", "used": "已使用"}[dftd4])
    console.print(table)

    for issue in verdict.issues:
        style = {"error": "red", "warning": "yellow", "info": "dim"}[issue.severity]
        mark = "✗" if issue.severity == "error" else "·"
        # 不用方括号包 code：rich 会把 ``[xxx]`` 当样式标签吞掉
        console.print(f"[{style}]{mark} {issue.code}：{issue.message}[/{style}]")
        if issue.hint:
            console.print(f"  [dim]→ {issue.hint}[/dim]")

    payload = {
        "schema": CHECK_SCHEMA,
        "directory": str(directory),
        "source": source_file,
        "setting": _setting_payload(setting),
        "dftd4": dftd4,
        "vdw_dominated": vdw_dominated,
        "consistent": verdict.consistent,
        "issues": [
            {
                "code": issue.code,
                "severity": issue.severity,
                "message": issue.message,
                "hint": issue.hint,
            }
            for issue in verdict.issues
        ],
    }
    verdict_text = "自洽" if verdict.consistent else "不自洽"
    console.print(
        f"[bold]色散设置：{verdict_text}[/bold]；{len(verdict.errors)} 条错误、"
        f"{len(verdict.warnings)} 条告警"
    )
    emit_conclusion(console, payload, json_output=json_output, out=out)
    return 0 if verdict.consistent else EXIT_REFUSE


# --------------------------------------------------------------------------- 异质结


def run_heterostructure(
    context: AppContext,
    *,
    console: Console,
    bottom: str,
    top: str,
    gap: float = 3.4,
    vacuum: float = 20.0,
    max_strain: float = 0.05,
    shift: tuple[float, float] = (0.0, 0.0),
    out: str | None = None,
    json_output: bool = False,
) -> int:
    from pymatgen.core import Structure
    from pymatgen.io.vasp import Poscar

    bottom_path = Path(bottom)
    top_path = Path(top)
    for path in (bottom_path, top_path):
        if not path.is_file():
            raise SpecError(f"{path}：找不到这个 POSCAR")
    bottom_structure = Structure.from_file(bottom_path)
    top_structure = Structure.from_file(top_path)
    try:
        result = build_heterostructure(
            bottom_structure,
            top_structure,
            gap=gap,
            vacuum=vacuum,
            max_strain=max_strain,
            shift=shift,
        )
    except VdwFormatError as exc:
        raise SpecError(str(exc)) from exc

    table = Table(title="异质结拼接", header_style="bold")
    table.add_column("项", style="cyan")
    table.add_column("值", justify="right")
    table.add_row(
        "面内倍数（底×顶）",
        f"{result.match.multiple_bottom_a}×{result.match.multiple_bottom_b}"
        f" : {result.match.multiple_top_a}×{result.match.multiple_top_b}",
    )
    table.add_row(
        "公共面内晶格", f"{result.match.common_a_ang:.4f} / {result.match.common_b_ang:.4f} Å"
    )
    table.add_row(
        "应变（底 / 顶）",
        f"{result.match.strain_bottom * 100:+.2f}% / {result.match.strain_top * 100:+.2f}%",
    )
    table.add_row("失配", f"{result.match.mismatch * 100:.2f}%")
    table.add_row(
        "层厚（底 / 顶）", f"{result.thickness_bottom_ang:.2f} / {result.thickness_top_ang:.2f} Å"
    )
    table.add_row("vdW 间隙（边缘到边缘）", f"{result.gap_ang:.3f} Å")
    table.add_row("真空层", f"{result.vacuum_ang:.2f} Å")
    table.add_row("c 轴", f"{result.c_ang:.3f} Å")
    table.add_row("原子数 / 化学式", f"{result.n_atoms} / {result.formula}")
    console.print(table)
    for note in result.notes:
        console.print(f"[yellow]· {note}[/yellow]")

    target = Path(out) if out else Path("POSCAR")
    target.parent.mkdir(parents=True, exist_ok=True)
    Poscar(result.structure).write_file(str(target))
    console.print(f"[green]已写入 {target}[/green]（下一步：assayer plan 里引用它，ISIF=2 弛豫）")

    payload = {
        "schema": HETEROSTRUCTURE_SCHEMA,
        "bottom": str(bottom_path),
        "top": str(top_path),
        "poscar": str(target),
        "match": {
            "multiple_bottom_a": result.match.multiple_bottom_a,
            "multiple_bottom_b": result.match.multiple_bottom_b,
            "multiple_top_a": result.match.multiple_top_a,
            "multiple_top_b": result.match.multiple_top_b,
            "common_a_ang": result.match.common_a_ang,
            "common_b_ang": result.match.common_b_ang,
            "strain_bottom": result.match.strain_bottom,
            "strain_top": result.match.strain_top,
            "mismatch": result.match.mismatch,
        },
        "gap_ang": result.gap_ang,
        "vacuum_ang": result.vacuum_ang,
        "c_ang": result.c_ang,
        "thickness_bottom_ang": result.thickness_bottom_ang,
        "thickness_top_ang": result.thickness_top_ang,
        "n_atoms": result.n_atoms,
        "formula": result.formula,
        "shift": list(result.shift),
        "notes": list(result.notes),
        "refusals": [],
    }
    emit_conclusion(console, payload, json_output=json_output, out=None)
    return 0
