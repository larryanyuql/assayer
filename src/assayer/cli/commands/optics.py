"""``assayer optics`` —— 光学：介电函数、吸收/折射率、带隙错位与剪刀修正（P3-05）。

**为什么是独立命令**：一次 ``LOPTICS`` 作业的产物是一张 ε₁/ε₂ 表（2000 个频点），
它不是"OUTCAR 里读出来的一个数"。从它到能写进报告的量，要过四道：

    ε(ω) → n/k/α/R/损失函数 → 静态主值与各向异性
         → KK 一致性 + f 求和规则（这张表本身靠不靠得住）
         → 吸收边 vs 带隙（带隙错位）→ 剪刀修正对齐吸收边

每一步都能安静地错：用了电流口径的 ε₂（ω→0 处发散）、把 ε∞ 当成静态介电常数
（少了离子贡献）、把间接带隙材料的吸收边当成基本带隙、网格欠采样却当成物理峰。
所以本命令把每一步的**可核对量**都打出来，并把"带隙错位"写成显式结论
（:class:`~assayer.analysis.optics.GapMismatch`），而不是埋在注释里。

## 数据来源（``SPEC``）

* ``run:<id>[@step]``：扫该 run 的作业目录，找 OUTCAR 里有
  ``frequency dependent ... DIELECTRIC FUNCTION`` 块的那一个；
* ``dir:<path>``：直接给产物目录（含 ``OUTCAR``，可选 ``EIGENVAL``/``POSCAR``）。

带隙来自同一目录的 ``EIGENVAL``（不是结果库）：一次光学作业的 k 网格就是
``LOPTICS`` 用的那个网格，基本带隙与**最小直接带隙**必须出自同一份采样，
否则"错位"里混进了两套网格的差异。

退出码：``0`` = 正常；``2`` = 拒绝判定（没有介电块 / 作业没正常收尾 /
静态介电常数非物理）。没有"``3`` 结论性失败"这一档——光学量没有稳定/不稳定之分。
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any, Literal

from rich.console import Console
from rich.table import Table

from assayer.analysis.band import analyze_band_structure
from assayer.analysis.optics import OpticalAnalysis, optical_analysis
from assayer.cli.context import AppContext
from assayer.cli.report import emit_conclusion
from assayer.cli.spec import (
    Spec,
    SpecError,
    composition_of,
    parse_spec,
    read_text,
    structure_from_outputs,
)
from assayer.engines.vasp.dielectric import (
    DielectricFormatError,
    DielectricFunctions,
    parse_dielectric,
    undersampling_note,
)
from assayer.engines.vasp.eigenval import EigenvalFormatError, parse_eigenval_file

OPTICS_SCHEMA = "assayer.optics/1"

#: 拒绝判定的退出码（数据不成立，不是"算出了坏结论"）
EXIT_REFUSE = 2

#: ε∞ 的物理下限：无带隙修正的 ε∞ 必须 ≥ 1（真空），低于它就是数据坏了
MIN_STATIC_DIELECTRIC = 1.0

#: 剪刀量的合理区间（eV）：超出这个范围基本是"参考带隙给错了"
SCISSOR_SANE_LIMIT_EV = 5.0


def _candidate_step_dirs(run_dir: Path) -> list[Path]:
    """一次 run 里所有"有 OUTCAR"的作业目录（按名字排序，保证可复现）。"""
    return sorted(
        directory
        for directory in run_dir.iterdir()
        if directory.is_dir() and (directory / "outputs" / "OUTCAR").is_file()
    )


def _resolve_optics_dir(context: AppContext, spec: str) -> tuple[Path, Spec, list[str]]:
    """把 SPEC 解析成"装着介电函数的那个 outputs 目录"。

    判据是**产物本身**（OUTCAR 里真有介电函数块），不是结果库：``LOPTICS`` 的
    作业同样不写 ``reached required accuracy``，"算完了"体现为 OUTCAR 正常收尾 +
    介电块完整。多作业 run 里若有两个作业都带介电块，要求显式 ``@step``。
    """
    notes: list[str] = []
    parsed = parse_spec(spec)
    if parsed.kind == "dir":
        if parsed.path is None:  # pragma: no cover - parse_spec 已保证
            raise SpecError(f"{spec}：dir: 后面没有路径")
        path = parsed.path
        if (path / "OUTCAR").is_file():
            directory = path
        elif (path / "outputs" / "OUTCAR").is_file():
            directory = path / "outputs"
        else:
            raise SpecError(f"{spec}：{path} 里没有 OUTCAR")
        try:
            blocks = parse_dielectric(read_text(directory / "OUTCAR"))
        except DielectricFormatError as exc:
            raise SpecError(f"{directory}：介电函数块读不了：{exc}") from exc
        if not blocks.has_frequency_data:
            raise SpecError(
                f"{directory}：OUTCAR 里没有频率依赖介电函数——"
                "这个作业没开 LOPTICS（或没跑到光学那一步）"
            )
        return directory, parsed, notes
    if parsed.kind == "value":
        raise SpecError(f"{spec}：光学量需要 OUTCAR 产物，不能只给一个数")
    if parsed.kind == "dataset":
        raise SpecError("dataset: 是声子用的多构型布局；光学请用 dir:<产物目录>")

    assert parsed.run_id is not None
    record = context.store.load_run(parsed.run_id)
    run_dir = Path(record.local_dir) if record and record.local_dir else context.runs(parsed.run_id)
    if not run_dir.is_dir():
        raise SpecError(f"{spec}：找不到运行目录 {run_dir}")

    candidates = _candidate_step_dirs(run_dir)
    if parsed.step:
        wanted = parsed.step
        candidates = [
            directory
            for directory in candidates
            if directory.name == wanted
            or directory.name.endswith(f"_{wanted}")
            or wanted in directory.name
        ]
        if not candidates:
            raise SpecError(f"{spec}：@{wanted} 在该 run 里找不到有 OUTCAR 的作业目录")
    with_dielectric: list[Path] = []
    for directory in candidates:
        try:
            parsed_blocks = parse_dielectric(read_text(directory / "outputs" / "OUTCAR"))
        except DielectricFormatError as exc:
            raise SpecError(f"{directory}：介电函数块读不了：{exc}") from exc
        if parsed_blocks.has_frequency_data:
            with_dielectric.append(directory)
    if not with_dielectric:
        raise SpecError(
            f"{spec}：该 run 里没有任何作业的 OUTCAR 含频率依赖介电函数——"
            "这个 run 没有用 LOPTICS 算过（或没跑到光学那一步）"
        )
    if len(with_dielectric) > 1:
        names = [directory.name for directory in with_dielectric]
        raise SpecError(
            f"{spec}：有 {len(with_dielectric)} 个作业都含介电函数块（{names}）："
            f"请写成 run:{parsed.run_id}@<step>"
        )
    return with_dielectric[0] / "outputs", parsed, notes


def _read_gap(directory: Path, *, notes: list[str]) -> dict[str, Any] | None:
    """从同目录的 EIGENVAL 判定基本带隙与最小直接带隙（采样 = 光学作业的 k 网格）。"""
    eigenval = directory / "EIGENVAL"
    if not eigenval.is_file():
        notes.append("没有 EIGENVAL：只能报吸收边，无法把'带隙错位'量化（带隙与吸收边必须同源）")
        return None
    outcar_text = read_text(directory / "OUTCAR") if (directory / "OUTCAR").is_file() else None
    poscar = directory / "POSCAR"
    try:
        bands = parse_eigenval_file(
            eigenval,
            outcar_text=outcar_text,
            poscar_text=poscar.read_text(encoding="utf-8", errors="replace")
            if poscar.is_file()
            else None,
        )
    except EigenvalFormatError as exc:
        notes.append(f"EIGENVAL 读不了（{exc}）：不报带隙")
        return None
    result = analyze_band_structure(bands)
    if result.kpoint_sampling == "mesh":
        notes.append(
            "EIGENVAL 来自 k 网格（不是线模式路径）：带隙是网格上的最小值，"
            "真实带边可能略低（网格越密越准）"
        )
    return {
        "fundamental_gap_ev": result.gap_ev,
        "direct_gap_ev": result.direct_gap_ev,
        "gap_type": result.gap_type,
        "is_metal": result.is_metal,
        "vbm_ev": result.vbm_ev,
        "cbm_ev": result.cbm_ev,
        "efermi": result.efermi,
        "kpoint_sampling": result.kpoint_sampling,
        "n_kpoints": len(bands.kpoints),
    }


def _formula(composition: dict[str, float] | None) -> str:
    """成分 → 化学式（``{"Si": 2}`` → ``Si2``）；没有成分时返回空串。"""
    if not composition:
        return ""
    parts = []
    for element, count in composition.items():
        rounded = round(count)
        parts.append(str(element) if rounded == 1 else f"{element}{rounded}")
    return "".join(parts)


def _dfpt_static(dielectric: DielectricFunctions) -> tuple[float, str] | None:
    """LEPSILON 的静态张量（取迹/3），用作 LOPTICS 的 ε∞ 的独立交叉验证。

    两条路径完全不同（DFPT 解 Sternheimer 方程 vs 带间跃迁的 KK 反演），
    一致到 1% 说明整条 ε 链没接错。只取"独立粒子/不含局域场"那一个——
    带局域场的口径是另一个物理量（ε∞ 的 RPA 修正）。
    """
    for kind, tensor in dielectric.static_tensors.items():
        if "independent particle" in kind or "excluding" in kind:
            average = sum(tensor[index][index] for index in range(3)) / 3.0
            return average, kind
    return None


def _static_table(
    analysis: OpticalAnalysis,
    settings: Any,
    step_ev: float,
    *,
    dfpt: tuple[float, str] | None = None,
) -> Table:
    table = Table(title="介电函数与光学量", show_header=True)
    table.add_column("量", justify="left")
    table.add_column("值", justify="right")
    table.add_column("说明", justify="left")
    table.add_row("口径", analysis.variant, "density-density = 密度响应；电流口径在 ω→0 发散")
    table.add_row("ε∞(0)", f"{analysis.static_real_ev:.3f}", "电子贡献（不含离子/声子）")
    if analysis.principal_static:
        values = " / ".join(f"{value:.3f}" for value in analysis.principal_static)
        table.add_row("静态主值", values, "复介电张量对角化后的三个主值")
    if analysis.anisotropy is not None:
        table.add_row(
            "各向异性",
            f"{analysis.anisotropy * 100:.1f}%",
            "(max−min)/mean；≤1% 视为各向同性",
        )
    table.add_row(
        "n(0) / k(0)",
        f"{analysis.derived.static_refractive_index:.3f} / "
        f"{analysis.derived.extinction_coefficient[0]:.3f}",
        "静态折射率与消光系数",
    )
    table.add_row(
        "R(0)",
        f"{analysis.derived.reflectivity[0]:.3f}",
        "静态反射率（真空-材料界面）",
    )
    if analysis.onset_ev is not None:
        table.add_row(
            "ε₂ 吸收边",
            f"{analysis.onset_ev:.2f} eV",
            f"分辨率 = 网格步长 {step_ev:.3f} eV（行数 = NEDOS/10）",
        )
    peak = analysis.derived.peak_of("absorption_cm")
    table.add_row(
        "主吸收峰",
        f"{peak[0]:.2f} eV，α={peak[1]:.3e} cm⁻¹",
        "吸收系数 α = 2Ek/(ħc)",
    )
    if analysis.gap is not None:
        gap = analysis.gap
        if gap.fundamental_gap_ev is not None:
            table.add_row(
                "基本带隙",
                f"{gap.fundamental_gap_ev:.3f} eV",
                f"{gap.gap_type or '未知类型'}（EIGENVAL）",
            )
        if gap.direct_gap_ev is not None:
            table.add_row("最小直接带隙", f"{gap.direct_gap_ev:.3f} eV", "独立粒子 ε₂ 的真正起点")
        if gap.reference_gap_ev is not None:
            table.add_row(
                "参考带隙",
                f"{gap.reference_gap_ev:.3f} eV",
                f"对{'直接' if gap.reference_kind == 'direct' else '基本'}带隙定义",
            )
        if gap.scissor_ev is not None:
            table.add_row("剪刀量 Δ", f"{gap.scissor_ev:+.3f} eV", "参考 − 计算（正 = 计算低估）")
    if analysis.kk is not None:
        table.add_row(
            "KK 残差",
            f"{analysis.kk.residual_rms:.3f}",
            f"ε₂→ε₁ 反演 vs VASP，窗口 {analysis.kk.window_ev[0]:g}–{analysis.kk.window_ev[1]:g} eV",
        )
    if analysis.sum_rule is not None:
        rule = analysis.sum_rule
        detail = []
        if rule.ratio_interband is not None:
            detail.append(f"带间 ω_p² 的 {rule.ratio_interband * 100:.1f}%")
        if rule.fraction_of_valence is not None:
            detail.append(f"价电子恢复 {rule.fraction_of_valence * 100:.1f}%")
        table.add_row("f 求和", "；".join(detail), "∫ωε₂dω / (π/2·ω_p²)")
    if dfpt is not None:
        value, _ = dfpt
        difference = (value - analysis.static_real_ev) / analysis.static_real_ev * 100.0
        table.add_row(
            "DFPT ε∞",
            f"{value:.3f}",
            f"LEPSILON 独立粒子值，与 LOPTICS 差 {difference:+.1f}%（两条独立算法）",
        )
    table.add_row(
        "表规格",
        f"{len(analysis.spectrum.energies_ev)} 行，0–{analysis.spectrum.energy_max_ev:.1f} eV",
        f"NBANDS={settings.nbands}，CSHIFT={settings.cshift_ev}，NEDOS={settings.nedos}",
    )
    return table


def _scissor_table(analysis: OpticalAnalysis) -> Table:
    assert analysis.scissor is not None
    scissor = analysis.scissor
    table = Table(title="剪刀修正（刚性平移 + KK 重算 ε₁）", show_header=True)
    table.add_column("量", justify="left")
    table.add_column("修正前", justify="right")
    table.add_column("修正后", justify="right")
    table.add_row(
        "ε∞(0)", f"{scissor.static_real_unshifted_ev:.3f}", f"{scissor.static_real_ev:.3f}"
    )
    table.add_row(
        "ε₂ 吸收边",
        "—" if scissor.onset_before_ev is None else f"{scissor.onset_before_ev:.2f} eV",
        "—" if scissor.onset_after_ev is None else f"{scissor.onset_after_ev:.2f} eV",
    )
    table.add_row("Δ", "", f"{scissor.delta_ev:+.3f} eV")
    return table


def run_optics(
    context: AppContext,
    *,
    console: Console,
    spec: str,
    variant: str | None = None,
    reference_gap: float | None = None,
    reference_kind: Literal["direct", "fundamental"] = "direct",
    scissor: str = "auto",
    json_output: bool = False,
    out: str | None = None,
    plot: str | None = None,
) -> int:
    """读一份 LOPTICS 产物，给出介电函数、光学量、带隙错位与剪刀修正。"""
    directory, parsed, notes = _resolve_optics_dir(context, spec)
    outcar_text = read_text(directory / "OUTCAR")
    try:
        dielectric: DielectricFunctions = parse_dielectric(outcar_text)
    except DielectricFormatError as exc:
        raise SpecError(f"{spec}：介电函数块读不了：{exc}") from exc

    settings = dielectric.settings
    gap_info = _read_gap(directory, notes=notes)

    try:
        analysis = optical_analysis(
            dielectric,
            variant=variant,
            reference_gap_ev=reference_gap,
            reference_kind=reference_kind,
            scissor_ev=_scissor_value(scissor, reference_gap, gap_info, reference_kind),
            gap_info=gap_info,
        )
    except DielectricFormatError as exc:
        raise SpecError(f"{spec}：{exc}") from exc
    notes.extend(analysis.diagnostics)
    if analysis.gap is not None:
        notes.extend(analysis.gap.notes)
    if analysis.scissor is not None:
        notes.extend(analysis.scissor.notes)

    note = undersampling_note(dielectric.pair(variant)[0], cshift_ev=settings.cshift_ev)
    if note:
        notes.append(note)
    if settings.loptics is None:
        notes.append("OUTCAR 里没找到 LOPTICS 的回显：无法确认这张表是怎么来的")
    if gap_info and gap_info.get("is_metal"):
        notes.append(
            "金属：LOPTICS 只给带间跃迁，缺 Drude 自由载流子项——静态 ε∞ 与低频吸收都不可用"
        )
    if (
        reference_gap is not None
        and analysis.gap is not None
        and analysis.gap.scissor_ev is not None
        and abs(analysis.gap.scissor_ev) > SCISSOR_SANE_LIMIT_EV
    ):
        notes.append(
            f"剪刀量 {analysis.gap.scissor_ev:+.2f} eV 超过 {SCISSOR_SANE_LIMIT_EV:g} eV："
            "先确认参考带隙给的是同一个物理量（直接/基本）、同一材料"
        )

    structure = structure_from_outputs(directory, prefer=("POSCAR", "CONTCAR"))
    composition = composition_of(structure) if structure is not None else None
    payload: dict[str, Any] = {
        "schema": OPTICS_SCHEMA,
        "input": {
            "spec": spec,
            "run_id": parsed.run_id,
            "step_id": parsed.step,
            "source_dir": str(directory),
            "variant": analysis.variant,
            "composition": composition,
            "n_atoms": len(structure) if structure is not None else None,
            "settings": settings.model_dump(mode="json"),
            "n_points": len(analysis.spectrum.energies_ev),
            "grid_step_ev": analysis.spectrum.grid_step_ev,
            "energy_max_ev": analysis.spectrum.energy_max_ev,
        },
        "dielectric_function": {
            "label": analysis.spectrum.label,
            "energies_ev": list(analysis.spectrum.energies_ev),
            "eps1": list(analysis.spectrum.real),
            "eps2": list(analysis.spectrum.imag),
        },
        "derived": {
            "refractive_index": list(analysis.derived.refractive_index),
            "extinction_coefficient": list(analysis.derived.extinction_coefficient),
            "absorption_cm": list(analysis.derived.absorption_cm),
            "reflectivity": list(analysis.derived.reflectivity),
            "loss_function": list(analysis.derived.loss_function),
        },
        "static": {
            "eps_inf": analysis.static_real_ev,
            "principal_values": list(analysis.principal_static or ()),
            "anisotropy": analysis.anisotropy,
            "refractive_index": analysis.derived.static_refractive_index,
            "reflectivity": analysis.derived.reflectivity[0],
        },
        "kk": analysis.kk.model_dump(mode="json") if analysis.kk is not None else None,
        "sum_rule": (
            analysis.sum_rule.model_dump(mode="json") if analysis.sum_rule is not None else None
        ),
        "onset_ev": analysis.onset_ev,
        "gap": analysis.gap.model_dump(mode="json") if analysis.gap is not None else None,
        "scissor": (
            {
                "delta_ev": analysis.scissor.delta_ev,
                "static_eps_inf_before": analysis.scissor.static_real_unshifted_ev,
                "static_eps_inf_after": analysis.scissor.static_real_ev,
                "onset_before_ev": analysis.scissor.onset_before_ev,
                "onset_after_ev": analysis.scissor.onset_after_ev,
                "f_sum_shift": analysis.scissor.f_sum_shift,
                "eps1": list(analysis.scissor.spectrum.real),
                "eps2": list(analysis.scissor.spectrum.imag),
                "notes": analysis.scissor.notes,
            }
            if analysis.scissor is not None
            else None
        ),
        "notes": list(dict.fromkeys(notes)),
    }

    if not json_output:
        console.print(
            f"[bold]光学[/bold] {spec} → {directory}\n"
            f"口径 [cyan]{analysis.variant}[/cyan]，"
            f"{len(analysis.spectrum.energies_ev)} 个频点（0–"
            f"{analysis.spectrum.energy_max_ev:.1f} eV，步长 "
            f"{analysis.spectrum.grid_step_ev:.3f} eV），"
            f"NBANDS={settings.nbands}，CSHIFT={settings.cshift_ev}，NEDOS={settings.nedos}"
        )
        console.print(
            _static_table(
                analysis,
                settings,
                analysis.spectrum.grid_step_ev,
                dfpt=_dfpt_static(dielectric),
            )
        )
        if analysis.scissor is not None:
            console.print(_scissor_table(analysis))
        for note in dict.fromkeys(notes):
            console.print(f"[yellow]·[/yellow] {note}")

    if plot:
        from assayer.analysis.plots import plot_optics

        target = plot_optics(
            plot,
            energies=[float(value) for value in analysis.spectrum.energies_ev],
            eps1=[float(value) for value in analysis.spectrum.real],
            eps2=[float(value) for value in analysis.spectrum.imag],
            title=(
                f"{_formula(composition) or parsed.run_id or Path(directory).name}"
                f" · {analysis.variant} 介电函数"
            ),
            absorption=[float(value) for value in analysis.derived.absorption_cm],
            refractive=[float(value) for value in analysis.derived.refractive_index],
            extinction=[float(value) for value in analysis.derived.extinction_coefficient],
            reflectivity=[float(value) for value in analysis.derived.reflectivity],
            scissor=(
                None
                if analysis.scissor is None
                else (
                    analysis.scissor.delta_ev,
                    [float(value) for value in analysis.scissor.spectrum.real],
                    [float(value) for value in analysis.scissor.spectrum.imag],
                )
            ),
            gap=_gap_markers(analysis),
            onset=analysis.onset_ev,
            f_sum_target=(
                analysis.sum_rule.expected_interband_ev2 if analysis.sum_rule is not None else None
            ),
        )
        if not json_output:
            console.print(f"图已写入 [cyan]{target}[/cyan]")
        payload["plot"] = str(target)

    emit_conclusion(console, payload, json_output=json_output, out=out)

    with contextlib.suppress(Exception):  # pragma: no cover - 审计失败不该让结论丢失
        context.store.append_audit(
            "optics",
            {
                "spec": spec,
                "variant": analysis.variant,
                "eps_inf": analysis.static_real_ev,
                "onset_ev": analysis.onset_ev,
                "scissor_ev": analysis.scissor.delta_ev if analysis.scissor else None,
            },
        )

    if "General timing and accounting" not in outcar_text:
        if not json_output:
            console.print("[red]拒绝判定：OUTCAR 没有正常收尾（作业可能被中断）[/red]")
        return EXIT_REFUSE
    if analysis.static_real_ev < MIN_STATIC_DIELECTRIC:
        if not json_output:
            console.print(
                f"[red]拒绝判定：ε∞(0) = {analysis.static_real_ev:.3f} < "
                f"{MIN_STATIC_DIELECTRIC:g}（无带隙修正的静态介电常数必须 ≥ 1）"
                "——空带不足或基态未收敛[/red]"
            )
        return EXIT_REFUSE
    return 0


def _gap_markers(analysis: OpticalAnalysis) -> list[tuple[str, float]]:
    """图上的竖线：直接带隙、基本带隙、参考带隙、吸收边。"""
    markers: list[tuple[str, float]] = []
    if analysis.gap is not None:
        if analysis.gap.direct_gap_ev:
            markers.append(("直接带隙", analysis.gap.direct_gap_ev))
        if analysis.gap.fundamental_gap_ev and analysis.gap.gap_type == "indirect":
            markers.append(("基本带隙", analysis.gap.fundamental_gap_ev))
        if analysis.gap.reference_gap_ev:
            markers.append(("参考带隙", analysis.gap.reference_gap_ev))
    return markers


def _scissor_value(
    scissor: str,
    reference_gap: float | None,
    gap_info: dict[str, Any] | None,
    reference_kind: str,
) -> float | None:
    """``--scissor`` 的三种写法：``auto``（有参考带隙就算）、``none``、具体数值。"""
    text = str(scissor).strip().lower()
    if text in {"none", "off", "no"}:
        # 显式"不做修正"：返回 0.0 而不是 None——None 在 optical_analysis 里
        # 表示"auto（有参考带隙就用）"，两者必须能区分开。
        return 0.0
    if text not in {"auto", ""}:
        try:
            return float(text)
        except ValueError:
            raise SpecError("--scissor 要写成 auto / none / 具体数值（eV）") from None
    if reference_gap is None or gap_info is None:
        return None
    if gap_info.get("is_metal"):
        # A-4：金属没有可跃迁带隙，auto 不产生剪刀量（analysis 层也会拒绝并给诊断）
        return None
    key = "direct_gap_ev" if reference_kind == "direct" else "fundamental_gap_ev"
    computed = gap_info.get(key)
    if computed is None:
        computed = gap_info.get("fundamental_gap_ev")
    if computed is None:
        return None
    return float(reference_gap) - float(computed)


__all__ = ["EXIT_REFUSE", "MIN_STATIC_DIELECTRIC", "OPTICS_SCHEMA", "run_optics"]
