"""``assayer transport`` —— 输运：有效质量张量与玻尔兹曼输运系数（P3-07）。

**为什么一个命令、两种模式**：P3-07 的验收是"有效质量拟合输入 + 迁移率/电导率输出"，
两者要的东西是同一份 EIGENVAL 数据，只是 k 点布局不同：

* **带边 patch**（几十~几百个点聚在带边附近）⇒ 三维二次型拟合出 ``m*`` 张量；
* **全网格**（``ISYM=-1``，n1×n2×n3 个点铺满布里渊区）⇒ 差分速度 + 玻尔兹曼积分。

模式按 k 点**自动判定**（能凑出完整笛卡尔积就是全网格），``--mode`` 可强制。误判的后果
不是报错而是"看起来合理的数"，所以两条路都先自检：拟合看残差与极值偏移，输运看电子数。

## 这个命令不肯做的事

* **载流子浓度必须由人给**（``--doping``）：本征半导体在 300 K 的自由载流子比 k 网格能
  分辨的下限还少，"自洽费米能"只会得到 0 电导率。金属不用给（``--doping 0`` 默认）。
* **不把 ``μ/τ`` 叫迁移率**：常数弛豫时间近似下只能给出 ``σ/τ``、``S``、``L``（都与 τ
  无关）和 ``μ/τ``；要绝对迁移率必须自己给 τ（``--tau``），此时同时报 ``σ`` 与 ``μ``。
* **不同 k 网格的点绝不混在一起**：多套网格各算一份、散布单列（P3-06 的 MAE 教训）。

退出码：``0`` = 正常；``2`` = 拒绝判定（没有 EIGENVAL / 网格被对称性约化 / 拟合不成立 /
电子数自检失败）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

from assayer.analysis.transport import (
    DEFAULT_RADIUS,
    compare,
    effective_mass,
    mesh_index,
    transport,
)
from assayer.cli.context import AppContext
from assayer.cli.report import emit_conclusion
from assayer.cli.spec import (
    Spec,
    SpecError,
    parse_spec,
    structure_from_outputs,
)
from assayer.engines.vasp.boltztrap import BoltztrapFormatError, write_inputs
from assayer.engines.vasp.eigenval import (
    EigenvalFormatError,
    lattice_matrix_from_poscar,
    parse_efermi_from_outcar,
    parse_eigenval,
    read_text_auto,
)
from assayer.models.transport import (
    BandDataSet,
    BandEdgeKind,
    EffectiveMassResult,
    TransportAssessment,
    TransportFormatError,
)

TRANSPORT_SCHEMA = "assayer.transport/1"

#: 拒绝判定的退出码
EXIT_REFUSE = 2

#: 默认温度网格（K）。输运系数是后处理量，多给几个温度不额外花机时。
DEFAULT_TEMPERATURES = (300.0,)


@dataclass
class _Entry:
    """一个 k 数据集（一次作业的 EIGENVAL）。"""

    label: str
    directory: Path
    dataset: BandDataSet
    mode: str
    mass: EffectiveMassResult | None = None
    assessment: TransportAssessment | None = None


def _has_eigenval(directory: Path) -> bool:
    return (directory / "EIGENVAL").is_file() or (directory / "outputs" / "EIGENVAL").is_file()


def _outputs_of(directory: Path) -> Path:
    return directory / "outputs" if (directory / "outputs" / "EIGENVAL").is_file() else directory


def _resolve_entries(context: AppContext, spec: str) -> tuple[list[tuple[str, Path]], Spec]:
    """SPEC → ``[(标签, 含 EIGENVAL 的目录)]``。

    多套网格是**目录并列**的情形（``dir:<上级目录>``），标签用子目录名——跨网格的散布
    要能对上是哪一套。
    """
    parsed = parse_spec(spec)
    if parsed.kind in {"value", "dataset"}:
        raise SpecError(f"{spec}：输运需要 EIGENVAL 产物，不能给单个数值或声子数据集")
    if parsed.kind == "dir":
        if parsed.path is None:  # pragma: no cover - parse_spec 已保证
            raise SpecError(f"{spec}：dir: 后面没有路径")
        root = parsed.path
        if _has_eigenval(root):
            return [(root.name, _outputs_of(root))], parsed
        found = sorted(
            (child.name, _outputs_of(child))
            for child in root.iterdir()
            if child.is_dir() and _has_eigenval(child)
        )
        if not found:
            raise SpecError(f"{spec}：{root} 及其子目录里都没有 EIGENVAL（先 `assayer fetch`）")
        return found, parsed

    assert parsed.run_id is not None
    record = context.store.load_run(parsed.run_id)
    run_dir = Path(record.local_dir) if record and record.local_dir else context.runs(parsed.run_id)
    if not run_dir.is_dir():
        raise SpecError(f"{spec}：找不到运行目录 {run_dir}")
    candidates = sorted(
        (directory.name, _outputs_of(directory))
        for directory in run_dir.iterdir()
        if directory.is_dir() and _has_eigenval(directory)
    )
    if parsed.step:
        wanted = parsed.step
        candidates = [item for item in candidates if item[0] == wanted or item[0].endswith(wanted)]
    if not candidates:
        raise SpecError(f"{spec}：运行目录 {run_dir} 里没有带 EIGENVAL 的作业")
    return candidates, parsed


def _load_dataset(directory: Path) -> tuple[BandDataSet, Any | None]:
    """读一份 EIGENVAL（+ OUTCAR 的 E_F、CONTCAR 的晶格）成 :class:`BandDataSet`。"""
    eigenval = directory / "EIGENVAL"
    if not eigenval.is_file():
        raise SpecError(f"{directory}：没有 EIGENVAL")
    outcar = directory / "OUTCAR"
    outcar_text = outcar.read_text(encoding="utf-8", errors="replace") if outcar.is_file() else None
    if outcar_text is not None and "General timing and accounting" not in outcar_text:
        raise SpecError(
            f"{directory}：OUTCAR 没有正常收尾（缺 'General timing and accounting'），"
            "这份 EIGENVAL 可能是被杀掉的作业留下的半成品"
        )
    structure = structure_from_outputs(directory)
    poscar_text = None
    for name in ("CONTCAR", "POSCAR"):
        candidate = directory / name
        if candidate.is_file():
            poscar_text = candidate.read_text(encoding="utf-8", errors="replace")
            break
    lattice = lattice_matrix_from_poscar(poscar_text)
    if lattice is None:
        raise SpecError(
            f"{directory}：读不到晶格（CONTCAR/POSCAR 缺失或损坏）："
            "没有晶格就算不出笛卡尔 k，有效质量与速度都无从谈起"
        )
    try:
        bands = parse_eigenval(
            read_text_auto(eigenval),
            efermi=parse_efermi_from_outcar(outcar_text),
            lattice=lattice,
        )
    except EigenvalFormatError as exc:
        raise SpecError(f"{directory}：EIGENVAL 解析失败——{exc}") from exc
    index = mesh_index(bands.kpoints)
    dataset = BandDataSet(
        lattice=lattice,
        kpoints=bands.kpoints,
        eigenvalues=bands.eigenvalues,
        occupancies=bands.occupancies,
        n_electrons=float(bands.n_electrons) if bands.n_electrons is not None else None,
        efermi=bands.efermi,
        n_bands=bands.n_bands,
        mesh=index.shape if index is not None else None,
    )
    return dataset, structure


def _mode_of(dataset: BandDataSet, requested: str) -> str:
    if requested != "auto":
        return requested
    return "boltzmann" if mesh_index(dataset.kpoints) is not None else "mass"


def run_transport(
    context: AppContext,
    *,
    console: Console,
    spec: str,
    mode: str = "auto",
    radius: float = DEFAULT_RADIUS,
    edge: BandEdgeKind = "electron",
    band: int | None = None,
    temperatures: list[float] | None = None,
    dopings: list[float] | None = None,
    tau: float | None = None,
    smearing_scale: float = 1.0,
    btp2_out: str | None = None,
    plot: str | None = None,
    json_output: bool = False,
    out: str | None = None,
) -> int:
    if mode not in {"auto", "mass", "boltzmann"}:
        raise SpecError(f"--mode 只能是 auto/mass/boltzmann，得到 {mode!r}")
    if edge not in {"electron", "hole"}:
        raise SpecError(f"--edge 只能是 electron/hole，得到 {edge!r}")
    if radius <= 0.0:
        raise SpecError(f"--radius 必须为正，得到 {radius}")
    temperature_grid = tuple(float(value) for value in (temperatures or DEFAULT_TEMPERATURES))
    if any(value <= 0.0 for value in temperature_grid):
        raise SpecError("温度必须为正（K）")
    doping_grid = tuple(float(value) for value in (dopings if dopings else [0.0]))
    if tau is not None and tau <= 0.0:
        raise SpecError(f"--tau 必须为正（s），得到 {tau}")

    entries, _ = _resolve_entries(context, spec)
    refusals: list[str] = []
    notes: list[str] = []
    loaded: list[_Entry] = []
    for label, directory in entries:
        dataset, _ = _load_dataset(directory)
        loaded.append(
            _Entry(label=label, directory=directory, dataset=dataset, mode=_mode_of(dataset, mode))
        )

    modes = {entry.mode for entry in loaded}
    if len(modes) > 1:
        refusals.append(
            "同一批数据里既有带边 patch 又有全网格：请分开跑"
            f"（判定结果：{ {entry.label: entry.mode for entry in loaded} }）"
        )

    # ── 有效质量 ──
    for entry in loaded:
        if entry.mode != "mass":
            continue
        entry.mass = effective_mass(entry.dataset, kind=edge, band=band, radius=radius)
        refusals.extend(f"{entry.label}：{item}" for item in entry.mass.refusals)
        notes.extend(f"{entry.label}：{item}" for item in entry.mass.notes)

    # ── 玻尔兹曼 ──
    transport_entries = [entry for entry in loaded if entry.mode == "boltzmann"]
    if transport_entries:
        results = {}
        for entry in transport_entries:
            try:
                results[entry.label] = transport(
                    entry.dataset,
                    temperatures=temperature_grid,
                    dopings=doping_grid,
                    smearing_scale=smearing_scale,
                )
            except (TransportFormatError, ValueError) as exc:
                # 判据失败要变成 refusal（退出码 2），而不是抛栈
                refusals.append(f"{entry.label}：{exc}")
        if results:
            primary = max(results, key=lambda label: results[label].nkpts)
            assessment = compare(results, primary=primary)
            assessment.tau_reference = tau
            for entry in transport_entries:
                if entry.label == primary:
                    entry.assessment = assessment
                elif entry.label in results:
                    entry.assessment = TransportAssessment(
                        primary=results[entry.label],
                        alternatives={},
                        spread={},
                        tau_reference=tau,
                    )
            for label, result in results.items():
                refusals.extend(f"{label}：{item}" for item in result.refusals)
                notes.extend(f"{label}：{item}" for item in result.notes)
            # 跨网格散布超过门限 ⇒ 未收敛。P3-06 的 MAE 教训：不同网格的点绝不混算，
            # 而且"两套网格的差"就是最便宜的收敛判据（比加密一次便宜得多）。
            if len(results) == 1:
                notes.append(
                    f"{primary}：只有一套 k 网格，未做收敛检验（收敛判据要求两套以上并列）"
                )
            for name, value in assessment.spread.items():
                if value > assessment.spread_limit:
                    refusals.append(
                        f"{primary}：跨网格 {name} 散布 {100 * value:.1f}% 超过门限 "
                        f"{100 * assessment.spread_limit:.0f}%：该量未收敛，不能当结论"
                    )

    payload = _payload(
        loaded,
        entries=[label for label, _ in entries],
        mode=mode,
        edge=edge,
        band=band,
        radius=radius,
        temperatures=temperature_grid,
        dopings=doping_grid,
        tau=tau,
        smearing_scale=smearing_scale,
        refusals=refusals,
        notes=notes,
    )
    if btp2_out is not None:
        payload["boltztrap"] = _write_btp2(loaded, Path(btp2_out), console=console)

    if plot is not None:
        payload["plot"] = _plot(Path(plot), loaded, temperature_grid, console=console)

    _render(console, loaded, payload, tau=tau)

    verdict = "拒绝判定" if refusals else "正常"
    console.print(
        f"[bold]输运（{payload['mode']}）：{verdict}[/bold]；"
        f"{len(loaded)} 份 k 数据、{len(refusals)} 条拒绝理由"
    )
    emit_conclusion(console, payload, json_output=json_output, out=out)
    return EXIT_REFUSE if refusals else 0


def _payload(
    loaded: list[_Entry],
    *,
    entries: list[str],
    mode: str,
    edge: str,
    band: int | None,
    radius: float,
    temperatures: tuple[float, ...],
    dopings: tuple[float, ...],
    tau: float | None,
    smearing_scale: float,
    refusals: list[str],
    notes: list[str],
) -> dict[str, Any]:
    mode_used = loaded[0].mode if loaded else mode
    payload: dict[str, Any] = {
        "schema": TRANSPORT_SCHEMA,
        "mode": mode_used,
        "entries": entries,
        "settings": {
            "edge": edge,
            "band": band,
            "radius_1_per_angstrom": radius,
            "temperatures_k": list(temperatures),
            "dopings_cm3": list(dopings),
            "tau_s": tau,
            "smearing_scale": smearing_scale,
        },
        "results": [],
        "refusals": refusals,
        "notes": notes,
    }
    for entry in loaded:
        block: dict[str, Any] = {
            "label": entry.label,
            "directory": str(entry.directory),
            "mode": entry.mode,
            "nkpts": len(entry.dataset.kpoints),
            "n_bands": entry.dataset.n_bands,
            "n_electrons": entry.dataset.n_electrons,
            "efermi_ev": entry.dataset.efermi,
            "cell_volume_angstrom3": entry.dataset.volume,
            "mesh": list(entry.dataset.mesh) if entry.dataset.mesh else None,
        }
        if entry.mass is not None:
            block["effective_mass"] = entry.mass.model_dump(mode="json")
        if entry.assessment is not None:
            assessment = entry.assessment
            block["transport"] = assessment.primary.model_dump(mode="json")
            block["spread"] = assessment.spread
            block["spread_limit"] = assessment.spread_limit
            block["mobility"] = _mobility_block(assessment, temperatures)
        payload["results"].append(block)
    return payload


def _mobility_block(
    assessment: TransportAssessment, temperatures: tuple[float, ...]
) -> dict[str, Any]:
    block: dict[str, Any] = {"tau_s": assessment.tau_reference, "points": []}
    for temperature in temperatures:
        point = assessment.primary.at(temperature)
        if point is None:
            continue
        block["points"].append(
            {
                "temperature_k": temperature,
                "mobility_over_tau_cm2_per_vs2": point.mobility_over_tau_cm2,
                "mobility_cm2_per_vs": None
                if assessment.tau_reference is None
                else point.mobility_cm2_vs(assessment.tau_reference),
                "conductivity_s_per_m": None
                if assessment.tau_reference is None
                else point.conductivity(assessment.tau_reference),
                "lorenz": point.lorenz,
                "lorenz_ratio": point.lorenz_ratio,
                "count_error": assessment.primary.count_error,
            }
        )
    return block


def _write_btp2(loaded: list[_Entry], directory: Path, *, console: Console) -> dict[str, Any]:
    """导出 BoltzTraP2 的 ``case.energy`` / ``case.structure``（只支持非自旋极化）。"""
    written: list[str] = []
    skipped: list[str] = []
    for entry in loaded:
        if entry.mode != "boltzmann":
            skipped.append(f"{entry.label}：不是全网格，btp2 插值需要完整网格")
            continue
        if len(entry.dataset.eigenvalues) != 1:
            skipped.append(f"{entry.label}：自旋极化数据不导出（见 boltztrap.py 的说明）")
            continue
        structure = structure_from_outputs(entry.directory)
        if structure is None:
            skipped.append(f"{entry.label}：没有 POSCAR/CONTCAR，写不出 .structure")
            continue
        target = directory / entry.label
        try:
            paths = write_inputs(
                target,
                kpoints=entry.dataset.kpoints,
                eigenvalues=entry.dataset.eigenvalues["up"],
                lattice=entry.dataset.lattice,
                species=[str(site.specie.symbol) for site in structure],
                fractional=[list(site.frac_coords) for site in structure],
            )
        except BoltztrapFormatError as exc:
            skipped.append(f"{entry.label}：{exc}")
            continue
        written.extend(str(path) for path in paths)
        console.print(f"[dim]btp2 输入：{target}[/dim]")
    for item in skipped:
        console.print(f"[yellow]跳过：{item}[/yellow]")
    return {"written": written, "skipped": skipped}


def _plot(
    target: Path, loaded: list[_Entry], temperatures: tuple[float, ...], *, console: Console
) -> str:
    from assayer.analysis.plots import plot_effective_mass, plot_transport

    # 出图只画**主结果**（k 点最多那套，与 compare() 的 primary 同口径）：
    # 多套网格各画一张会让人以为"两条曲线是两个体系"。
    candidates = [
        entry for entry in loaded if entry.mass is not None or entry.assessment is not None
    ]
    if not candidates:
        return ""
    entry = max(candidates, key=lambda item: len(item.dataset.kpoints))
    if entry.mass is not None and entry.mass.fits:
        fit = entry.mass.fits[0]
        cartesian = np.asarray(entry.dataset.cartesian_kpoints, dtype=float)
        anchor = np.asarray(fit.extremum_cartesian, dtype=float)
        distances = np.linalg.norm(cartesian - anchor, axis=1)
        energies = (
            np.asarray(entry.dataset.eigenvalues[fit.spin], dtype=float)[:, fit.band_index - 1]
            - fit.energy_at_extremum
        ) * 1e3
        windows = [(window.radius, window.mass.principal) for window in fit.windows]
        plot_effective_mass(
            target,
            distances=[float(value) for value in distances],
            energies=[float(value) for value in energies],
            principal=fit.mass.principal,
            windows=windows,
            conductivity_mass=fit.mass.conductivity_mass,
            dos_mass=fit.mass.dos_mass,
            title=f"{entry.label}：{fit.label}",
        )
        console.print(f"[dim]图：{target}[/dim]")
        return str(target)
    if entry.assessment is not None:
        points = entry.assessment.primary.points
        # 按**请求的**掺杂浓度分组：中性点的实际载流子数是网格残余（每个温度都不同），
        # 按它分组会把每个温度拆成单独的"曲线"（实测报错过）
        series = []
        for doping in sorted({point.doping_cm3 for point in points}):
            selected = [point for point in points if point.doping_cm3 == doping]
            series.append(
                (
                    # 图例字体没有上标 ³ 的字形（会渲染成方框），这里用 /cm3
                    "本征/中性" if doping == 0.0 else f"n={doping:.2e} /cm3",
                    [point.seebeck_uv for point in selected],
                    [point.sigma_over_tau_scalar for point in selected],
                    [
                        point.lorenz_ratio if point.lorenz_ratio is not None else float("nan")
                        for point in selected
                    ],
                )
            )
        plot_transport(
            target,
            temperatures=sorted({point.temperature for point in points}),
            series=series,
            title=f"{entry.label} 输运",
        )
        console.print(f"[dim]图：{target}[/dim]")
        return str(target)
    return ""


def _render(
    console: Console, loaded: list[_Entry], payload: dict[str, Any], *, tau: float | None = None
) -> None:
    for entry in loaded:
        console.print(
            f"[bold]{entry.label}[/bold]（{entry.mode}）："
            f"{len(entry.dataset.kpoints)} 个 k 点 × {entry.dataset.n_bands} 条带、"
            f"NELECT={entry.dataset.n_electrons}、E_F="
            f"{'—' if entry.dataset.efermi is None else f'{entry.dataset.efermi:.4f} eV'}、"
            f"V={entry.dataset.volume:.3f} Å³"
        )
        if entry.mass is not None and entry.mass.fits:
            _render_mass(console, entry.mass)
        if entry.assessment is not None:
            _render_transport(console, entry.assessment, tau=tau)


def _render_mass(console: Console, result: EffectiveMassResult) -> None:
    fit = result.fits[0]
    table = Table(title=f"有效质量：{fit.label}（第 {fit.band_index} 条带）", header_style="bold")
    for column in ("窗口", "点数", "m₁", "m₂", "m₃", "m*_cond", "m*_DOS", "残差 meV"):
        table.add_column(column, justify="right")
    for window in fit.windows:
        masses = window.mass.principal
        table.add_row(
            window.label,
            str(window.n_points),
            f"{masses[0]:.4f}",
            f"{masses[1]:.4f}",
            f"{masses[2]:.4f}",
            f"{window.conductivity_mass:.4f}",
            f"{window.dos_mass:.4f}",
            f"{window.rms_residual_mev:.3f}",
        )
    console.print(table)
    console.print(
        f"  极值点：{np.round(fit.extremum_cartesian, 5).tolist()} 1/Å，"
        f"偏移 {fit.extremum_offset:.4f} 1/Å，各向异性 {fit.mass.anisotropy:.2f}，"
        f"窗口散布 {100 * fit.spread:.1f}%"
    )


def _render_transport(
    console: Console, assessment: TransportAssessment, *, tau: float | None = None
) -> None:
    table = Table(
        title=f"输运系数（网格 {assessment.primary.mesh}，{assessment.primary.nkpts} 点）",
        header_style="bold",
    )
    for column in (
        "T (K)",
        "n (cm⁻³)",
        "S (μV/K)",
        "σ/τ (S/m/s)",
        "κ/τ (W/m/K/s)",
        "L/L₀",
        "μ/τ (cm²/V/s²)",
        "m*_cond",
    ):
        table.add_column(column, justify="right")
    for point in assessment.primary.points:
        mobility = point.mobility_over_tau_cm2
        mass = point.conductivity_mass
        lorenz = point.lorenz_ratio
        table.add_row(
            f"{point.temperature:.0f}",
            f"{point.carrier_density_cm3:.3e}",
            f"{point.seebeck_uv:.3f}",
            f"{point.sigma_over_tau_scalar:.4e}",
            f"{point.kappa_over_tau_scalar:.4e}",
            "—" if lorenz is None else f"{lorenz:.3f}",
            "—" if mobility is None else f"{mobility:.3e}",
            "—" if mass is None else f"{mass:.3f}",
        )
    console.print(table)
    if assessment.spread:
        console.print(
            "  跨网格散布："
            + "、".join(f"{name} {100 * value:.1f}%" for name, value in assessment.spread.items())
            + f"（门限 {100 * assessment.spread_limit:.0f}%）"
        )
    if tau is not None:
        lines = []
        for point in assessment.primary.points:
            conductivity = point.conductivity(tau)
            mobility = point.mobility_cm2_vs(tau)
            lines.append(
                f"T={point.temperature:.0f} K σ={conductivity:.3e} S/m "
                f"μ={'—' if mobility is None else f'{mobility:.1f} cm²/(V·s)'}"
            )
        console.print(f"  取 τ = {tau:.3e} s：" + "；".join(lines))
