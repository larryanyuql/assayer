"""``assayer phonon`` —— 热学/声子：力常数、色散、态密度、热容/自由能（任务 P3-04）。

**为什么是独立命令**：声子不是"OUTCAR 里读出来的一个数"。它需要

    有限位移构型（位移 + 力）→ 力常数 H（最小二乘 + 对称性 + ASR）
    → 动力学矩阵 D(q) → 频率 → 色散/态密度/热学量 → 虚频判据

每一步都可能安静地错（位移没减参考、质量用错、相位取错像、ASR 没修），
而"看起来像声子谱"的图完全可以由错误的数据画出来。所以本命令把每一步的**可核对量**
都打出来：构型数、位移矩阵的秩、拟合残差、ASR 违规量、与 VASP 自己打印的二阶导的
差值、以及虚频的确切位置。

## 两种数据来源（``SPEC``）

1. **单作业**（``run:<id>[@step]`` / ``dir:<path>``）：一份 ``IBRION=5`` 的 OUTCAR，
   VASP 自己在一个作业里做完所有位移（构型数 6N 个，大超胞很贵）。
2. **数据集**（``dataset:<path>``）：目录里每个子目录是一份一次静态计算的产物::

       dataset/
         POSCAR              # 参考结构（超胞）
         disp_000/OUTCAR     # 参考构型（未位移）
         disp_001/OUTCAR     # 原子 0 沿 +x 挪 0.015 Å
         disp_002/OUTCAR     # 原子 0 沿 −x 挪 0.015 Å
         ...

   只要算**不等价位移**（金刚石结构 2 个构型），其余靠超胞的空间群展开
   （``analysis/phonon.force_constants`` 的 ``expanded_by_symmetry``）。
   64 原子 Si 超胞用这种方式是 3 次 SCF（约 10 分钟），而不是 384 次（约 3 小时）。

退出码：``0`` = 声子稳定（无虚频）；``3`` = 有虚频（**结论**，不是程序错误）；
``2`` = 拒绝判定（构型不够/秩亏/作业没正常结束）。
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

from assayer.analysis.phonon import (
    Dynamics,
    band_path,
    dispersion,
    displacement_set,
    force_constants,
    mesh_qpoints,
)
from assayer.analysis.phonon_thermal import (
    phonon_dos,
    phonon_stability,
    thermal_properties,
)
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
from assayer.engines.vasp.phonon import (
    DisplacementContext,
    ForceConfigurationError,
    parse_displacement_context,
    parse_force_configurations,
    parse_second_derivatives,
)

PHONON_SCHEMA = "assayer.phonon/1"

#: 有虚频的退出码（结论性质，与"程序出错"区分开）
EXIT_UNSTABLE = 3

#: 虚频容差（THz）：小于这个值的负频当数值噪声（Γ 点声学支应严格为 0）。
IMAGINARY_TOLERANCE_THZ = 0.1

#: 热学量的默认温度点（K）
DEFAULT_TEMPERATURES: tuple[float, ...] = (0.0, 100.0, 200.0, 300.0, 400.0, 600.0, 800.0, 1000.0)

#: 数据集里显式标记参考构型的文件（可选）
DATASET_MARKER = "phonon.json"


def _blocks_or_error(text: str, label: str) -> list[Any]:
    """解析构型块；格式坏了要变成 ``SpecError``（命令层面的可读错误），不是栈回溯。"""
    try:
        return parse_force_configurations(text) or []
    except ForceConfigurationError as exc:
        raise SpecError(f"{label} 的有限位移构型块读不了：{exc}") from exc


def _dataset_root(path: Path) -> Path:
    """数据集目录：``POSCAR`` 或 ``phonon.json`` 所在的那一层。"""
    if (path / "POSCAR").is_file() or (path / DATASET_MARKER).is_file():
        return path
    if (path / "outputs").is_dir():
        return path
    raise SpecError(
        f"{path} 不像声子数据集：需要 POSCAR 与若干 disp_*/OUTCAR，或用 `assayer phonon-setup` 生成"
    )


def _dataset_configurations(root: Path) -> tuple[Any, list[Any], list[str]]:
    """读数据集：参考构型 + 各位移构型（每个子目录取**第一个** POSITION 块）。"""
    notes: list[str] = []
    structure = structure_from_outputs(root, prefer=("POSCAR", "CONTCAR"))
    if structure is None:
        raise SpecError(f"{root} 里没有 POSCAR：数据集必须带参考结构")

    directories = sorted(
        item for item in root.iterdir() if item.is_dir() and (item / "OUTCAR").is_file()
    )
    if not directories:
        raise SpecError(f"{root} 下没有任何含 OUTCAR 的子目录")

    configurations: list[Any] = []
    for directory in directories:
        blocks = _blocks_or_error(read_text(directory / "OUTCAR"), directory.name)
        if not blocks:
            notes.append(f"{directory.name}：OUTCAR 里没有 POSITION/TOTAL-FORCE 块，跳过")
            continue
        if len(blocks) > 1:
            notes.append(
                f"{directory.name}：有 {len(blocks)} 个构型块，取第 1 个"
                "（数据集里的每个子目录应当是**一次静态**计算）"
            )
        configurations.append(blocks[0])
    if len(configurations) < 2:
        raise SpecError(f"{root}：只有 {len(configurations)} 个可用构型，做不了有限位移")
    return structure, configurations, notes


def _single_run_configurations(
    context: AppContext, spec: Spec
) -> tuple[Any, list[Any], DisplacementContext, Path, list[str]]:
    """单作业：找一个 OUTCAR 里真有 ``IBRION=5`` 位移构型的作业目录。"""
    notes: list[str] = []
    assert spec.run_id is not None
    record = context.store.load_run(spec.run_id)
    run_dir = Path(record.local_dir) if record and record.local_dir else context.runs(spec.run_id)
    if not run_dir.is_dir():
        raise SpecError(f"{spec.raw}：找不到运行目录 {run_dir}")

    candidates = sorted(
        directory
        for directory in run_dir.iterdir()
        if directory.is_dir() and (directory / "outputs" / "OUTCAR").is_file()
    )
    if spec.step:
        wanted = spec.step
        candidates = [
            directory
            for directory in candidates
            if directory.name == wanted
            or directory.name.endswith(f"_{wanted}")
            or wanted in directory.name
        ]

    usable: list[tuple[Path, list[Any], DisplacementContext]] = []
    for directory in candidates:
        outputs = directory / "outputs"
        text = read_text(outputs / "OUTCAR")
        if not text.strip():
            continue
        blocks = _blocks_or_error(text, directory.name)
        if not blocks:
            continue
        usable.append((outputs, blocks, parse_displacement_context(text)))
    if not usable:
        raise SpecError(
            f"{spec.raw}：该 run 里没有作业的 OUTCAR 含有限位移构型——"
            "这个 run 不是用 IBRION=5（或 phonon_forces 数据集）算的"
        )
    if len(usable) > 1:
        names = [item[0].parent.name for item in usable]
        raise SpecError(
            f"{spec.raw}：有 {len(usable)} 个作业都含位移构型（{names}）："
            f"请写成 run:{spec.run_id}@<step>"
        )

    outputs, blocks, displacement_context = usable[0]
    structure = structure_from_outputs(outputs, prefer=("POSCAR", "CONTCAR"))
    if structure is None:
        raise SpecError(f"{outputs} 里没有 POSCAR/CONTCAR：无法知道原子与质量")
    if not displacement_context.finished:
        notes.append("OUTCAR 没有 'General timing and accounting'：作业可能被中断，结果不可信")
    return structure, blocks, displacement_context, outputs, notes


def _resolve_spec(
    context: AppContext, spec: str
) -> tuple[Any, list[Any], Path, DisplacementContext | None, list[str], Spec]:
    parsed = parse_spec(spec)
    if parsed.kind == "value":
        raise SpecError(f"{spec}：声子需要产物（OUTCAR/数据集），不能只给一个数")
    if parsed.kind in ("dir", "dataset"):
        assert parsed.path is not None
        if (parsed.path / "outputs" / "OUTCAR").is_file():
            text = read_text(parsed.path / "outputs" / "OUTCAR")
            blocks = _blocks_or_error(text, str(parsed.path))
            structure = structure_from_outputs(
                parsed.path / "outputs", prefer=("POSCAR", "CONTCAR")
            )
            if not blocks or structure is None:
                raise SpecError(f"{parsed.path}：OUTCAR 里没有有限位移构型")
            return (
                structure,
                blocks,
                parsed.path,
                parse_displacement_context(text),
                [],
                parsed,
            )
        root = _dataset_root(parsed.path)
        structure, configurations, notes = _dataset_configurations(root)
        return structure, configurations, root, None, notes, parsed
    # run: 走单作业路径
    structure, blocks, displacement_context, outputs, notes = _single_run_configurations(
        context, parsed
    )
    return structure, blocks, outputs, displacement_context, notes, parsed


def _frequencies_table(markers: dict[str, np.ndarray]) -> Table:
    table = Table(title="高对称点频率（THz，降序；负值=虚频）", show_header=True)
    table.add_column("点", justify="left")
    table.add_column("频率", justify="left")
    for label, values in markers.items():
        ordered = np.sort(values)[::-1]
        table.add_row(label, "  ".join(f"{value:7.2f}" for value in ordered))
    return table


def _thermal_table(thermal: Any, n_atoms: int) -> Table:
    table = Table(title="热学量（谐近似；每原胞 = 每摩尔原胞）", show_header=True)
    table.add_column("T (K)", justify="right")
    table.add_column("Cv (J/mol-atom/K)", justify="right")
    table.add_column("F (kJ/mol-cell)", justify="right")
    table.add_column("S (J/mol-cell/K)", justify="right")
    table.add_column("U (kJ/mol-cell)", justify="right")
    for point in thermal.points:
        table.add_row(
            f"{point.temperature_k:.0f}",
            f"{point.cv_j_per_mol_atom_k:.3f}",
            f"{point.free_energy_kj_per_mol_cell:.2f}",
            f"{point.entropy_j_per_mol_cell_k:.3f}",
            f"{point.internal_energy_kj_per_mol_cell:.2f}",
        )
    table.caption = f"原胞原子数 {n_atoms}；高温极限 Cv → 3R = 24.94 J/mol-atom/K"
    return table


def run_phonon_setup(
    *,
    console: Console,
    structure_path: str,
    out: str,
    supercell: tuple[int, int, int] | None = None,
    delta: float = 0.015,
    symprec: float = 1e-5,
) -> int:
    """生成"位移数据集"骨架：每个待算构型一个子目录，只写 POSCAR。

    **为什么把"生成"与"计算"分开**：位移构型的选择是**结构 + 对称性**的函数，不需要
    DFT；而每个构型是一次独立提交。分开之后，用户能先审查"到底要算几个构型、挪了
    哪个原子多远"，再决定提交——这正是"选择可审查"的做法在声子上的落地。
    """
    import json

    from pymatgen.core import Structure

    from assayer.analysis.phonon import make_displacements

    path = Path(structure_path).expanduser()
    if not path.is_file():
        raise SpecError(f"找不到结构文件：{path}")
    structure = Structure.from_file(str(path))
    plan = make_displacements(structure, delta=float(delta), supercell=supercell, symprec=symprec)

    root = Path(out).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    plan.supercell.to(filename=str(root / "POSCAR"), fmt="poscar")
    _write_lf(root / "POSCAR")

    cases: list[dict[str, Any]] = [
        {"name": "disp_000", "atom": None, "direction": None, "delta": 0.0}
    ]
    index = 0
    for displacement in plan.displacements:
        for sign in (1.0, -1.0):
            index += 1
            name = f"disp_{index:03d}"
            moved = plan.supercell.copy()
            cartesian = np.asarray(moved.cart_coords, dtype=float)
            cartesian[displacement.atom] += (
                sign * displacement.delta * np.asarray(displacement.direction)
            )
            shifted = type(moved)(
                lattice=moved.lattice,
                species=moved.species,
                coords=cartesian,
                coords_are_cartesian=True,
            )
            directory = root / name
            directory.mkdir(exist_ok=True)
            shifted.to(filename=str(directory / "POSCAR"), fmt="poscar")
            _write_lf(directory / "POSCAR")
            cases.append(
                {
                    "name": name,
                    "atom": displacement.atom,
                    "direction": list(displacement.direction),
                    "delta": sign * displacement.delta,
                }
            )

    reference = root / "disp_000"
    reference.mkdir(exist_ok=True)
    plan.supercell.to(filename=str(reference / "POSCAR"), fmt="poscar")
    _write_lf(reference / "POSCAR")

    manifest = {
        "schema": "assayer.phonon-dataset/1",
        "delta_a": float(delta),
        "supercell": list(supercell) if supercell else [1, 1, 1],
        "n_atoms_supercell": plan.n_atoms,
        "n_symmetry_operations": plan.n_operations,
        "n_displacements": plan.n_displacements,
        "n_configurations": len(cases),
        "full_count_without_symmetry": plan.full_count,
        "cases": cases,
        "notes": list(plan.notes),
    }
    (root / "phonon.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    console.print(
        f"[bold]位移数据集[/bold] {root}\n"
        f"超胞 {plan.n_atoms} 原子（{plan.n_operations} 个对称操作），"
        f"不等价位移 {plan.n_displacements} 个 → **{len(cases)} 个构型**"
        f"（不约化需要 {plan.full_count} 个）"
    )
    for case in cases:
        detail = (
            "参考构型（不位移）"
            if case["atom"] is None
            else f"原子 {case['atom']} 沿 {case['direction']} 挪 {case['delta']:+.4f} Å"
        )
        console.print(f"  · {case['name']}: {detail}")
    for note in plan.notes:
        console.print(f"[yellow]·[/yellow] {note}")
    console.print(
        "下一步：用 thermal 类型（`phonon_forces` 配方）逐个提交各 disp_*/POSCAR，"
        "把 OUTCAR 收回对应目录后跑 `assayer phonon dataset:<目录>`"
    )
    return 0


def _write_lf(path: Path) -> None:
    """pymatgen 在 Windows 上按文本模式写盘 ⇒ CRLF；VASP 读 POSCAR 会因此报错。"""
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))


def run_phonon(
    context: AppContext,
    *,
    console: Console,
    spec: str,
    mesh: int = 12,
    temperatures: tuple[float, ...] = DEFAULT_TEMPERATURES,
    tolerance_thz: float = IMAGINARY_TOLERANCE_THZ,
    symprec: float = 1e-5,
    points_per_segment: int = 40,
    plot: str | None = None,
    json_output: bool = False,
    out: str | None = None,
) -> int:
    """读一份（或一组）有限位移产物，给出色散、DOS、热学量与虚频判据。"""
    structure, configurations, source_dir, displacement_context, notes, parsed = _resolve_spec(
        context, spec
    )

    dataset = displacement_set(structure, configurations)
    notes.extend(dataset.notes)
    fitted = force_constants(dataset, structure, symprec=symprec)
    notes.extend(fitted.notes)

    dynamics = Dynamics(fitted.matrix, structure, symprec=symprec)
    path = band_path(dynamics, points_per_segment=points_per_segment, symprec=symprec)
    band = dispersion(dynamics, path)

    if int(mesh) < 1:
        raise SpecError(f"--mesh 必须是正整数，收到 {mesh}")
    qpoints = mesh_qpoints([int(mesh)] * 3)
    mesh_frequencies = dynamics.frequencies_many(qpoints)

    stability = phonon_stability(
        mesh_frequencies,
        qpoints_frac=[tuple(float(value) for value in row) for row in qpoints],
        tolerance_thz=tolerance_thz,
    )
    nonzero = tuple(float(value) for value in temperatures if float(value) > 0.0)
    thermal = thermal_properties(
        mesh_frequencies,
        temperatures_k=nonzero,
        n_atoms_primitive=dynamics.n_atoms_primitive,
        tolerance_thz=tolerance_thz,
    )
    dos = phonon_dos(mesh_frequencies)

    # 与 VASP 自己打印的二阶导对拍（只有单作业模式有）
    cross_check: dict[str, Any] | None = None
    if displacement_context is not None and source_dir is not None:
        printed = parse_second_derivatives(read_text(source_dir / "OUTCAR"))
        if printed is not None and printed.shape == fitted.matrix.shape:
            # VASP 的 SECOND DERIVATIVES 等于 −H（实测），这里按 −H 比
            difference = float(np.max(np.abs(fitted.matrix + printed)))
            cross_check = {
                "available": True,
                "max_abs_difference_ev_per_a2": difference,
                "scale_ev_per_a2": float(np.max(np.abs(fitted.matrix))),
                "note": "VASP 打印的 SECOND DERIVATIVES 等于 −H（实测 2026-11-23），比较时取负号",
            }
            if difference > 0.5:
                notes.append(
                    f"与 VASP 打印的二阶导差 {difference:.3f} eV/Å²（量级 {np.abs(fitted.matrix).max():.2f}）："
                    "位移/力/位移集可能对不上，先别相信这条声子谱"
                )
        elif printed is None:
            cross_check = {"available": False, "note": "OUTCAR 里没有 SECOND DERIVATIVES 块"}
        else:
            cross_check = {
                "available": False,
                "note": f"VASP 打印的二阶导形状 {printed.shape} 与 H {fitted.matrix.shape} 不符",
            }

    markers = path.marker_frequencies(band)
    mesh_flat = mesh_frequencies.reshape(-1)
    dos_integral = float(np.trapezoid(dos.dos, dos.frequencies_thz)) if dos.dos else 0.0

    complete = fitted.complete
    if not complete:
        notes.append(
            f"位移集秩 {fitted.rank} < 3N = {fitted.n_dof}：力常数有未定方向，"
            "这条声子谱只能当参考（不要据此判定稳定性）"
        )

    composition = composition_of(structure)
    payload: dict[str, Any] = {
        "schema": PHONON_SCHEMA,
        "input": {
            "spec": spec,
            "run_id": parsed.run_id,
            "step_id": parsed.step,
            "source_dir": str(source_dir),
            "n_atoms_supercell": fitted.n_atoms,
            "n_atoms_primitive": dynamics.n_atoms_primitive,
            "composition": composition,
            "n_configurations": dataset.n_configurations,
            "max_displacement_a": dataset.max_displacement,
            "reference_force_max_ev_per_a": dataset.reference_force_norm,
            "ibrion": displacement_context.ibrion if displacement_context else None,
            "potim": displacement_context.potim if displacement_context else None,
        },
        "force_constants": {
            "rank": fitted.rank,
            "n_dof": fitted.n_dof,
            "n_equations": fitted.n_equations,
            "complete": complete,
            "residual_ev_per_a": fitted.residual_ev_per_a,
            "asr_violation_before_ev_per_a2": fitted.asr_violation_before,
            "asr_violation_after_ev_per_a2": fitted.asr_violation_after,
            "expanded_by_symmetry": fitted.expanded_by_symmetry,
            "n_symmetry_operations": fitted.n_symmetry_operations,
            "cross_check_vasp": cross_check,
        },
        "dispersion": {
            "qpoints_frac": np.asarray(path.qpoints).tolist(),
            "distances": np.asarray(path.distances).tolist(),
            "markers": [[label, float(distance)] for label, distance in path.markers],
            "frequencies_thz": np.asarray(band).tolist(),
            "frequencies_at_markers": {
                label: np.asarray(values).tolist() for label, values in markers.items()
            },
        },
        "dos": {
            "frequencies_thz": dos.frequencies_thz,
            "dos": dos.dos,
            "integral": dos_integral,
            "n_modes": dos.n_modes,
        },
        "stability": stability.model_dump(mode="json"),
        "thermal": thermal.model_dump(mode="json"),
        "notes": notes,
    }

    console.print(
        f"[bold]声子[/bold] {spec} → {source_dir}\n"
        f"超胞 {fitted.n_atoms} 原子 → 原胞 {dynamics.n_atoms_primitive} 原子"
        f"（{3 * dynamics.n_atoms_primitive} 支）"
        + (f"，IBRION={displacement_context.ibrion}" if displacement_context else "")
        + f"，构型 {dataset.n_configurations} 个，位移 {dataset.max_displacement:.4f} Å"
    )
    console.print(
        f"力常数：秩 {fitted.rank}/{fitted.n_dof}，方程 {fitted.n_equations} 个，"
        f"拟合残差 {fitted.residual_ev_per_a:.2e} eV/Å，"
        f"ASR 违规 {fitted.asr_violation_before:.2e} → {fitted.asr_violation_after:.2e} eV/Å²"
        + ("（对称性展开补全）" if fitted.expanded_by_symmetry else "")
    )
    if cross_check and cross_check.get("available"):
        console.print(
            f"与 VASP 打印的 SECOND DERIVATIVES 对拍：max|H+H_vasp| = "
            f"{cross_check['max_abs_difference_ev_per_a2']:.3e} eV/Å²"
            f"（量级 {cross_check['scale_ev_per_a2']:.2f}）"
        )
    console.print(_frequencies_table(markers))
    console.print(
        f"网格 {int(mesh)}³ = {len(qpoints)} 个 q 点：最低频率 {stability.min_frequency_thz:+.3f} THz"
        + (
            f"，虚频模态 {stability.n_imaginary_modes} 个（容差 {stability.tolerance_thz:.2f} THz）"
            if stability.n_imaginary_modes
            else f"，负频模态 {stability.n_below_zero} 个（都在容差内）"
        )
    )
    console.print(_thermal_table(thermal, dynamics.n_atoms_primitive))
    console.print(
        f"DOS 积分 {dos_integral:.3f}（应 ≈ 3N = {3 * dynamics.n_atoms_primitive}）；"
        f"零点能 {thermal.zpe_kj_per_mol_cell:.2f} kJ/mol-cell"
    )
    for note in dict.fromkeys(notes):
        console.print(f"[yellow]·[/yellow] {note}")

    if plot:
        from assayer.analysis.plots import plot_phonon_dispersion

        cv = [point.cv_j_per_mol_atom_k for point in thermal.points]
        free_energy = [point.free_energy_kj_per_mol_cell for point in thermal.points]
        target = plot_phonon_dispersion(
            plot,
            distances=[float(value) for value in path.distances],
            frequencies=[[float(value) for value in row] for row in band],
            markers=[(label, float(distance)) for label, distance in path.markers],
            title=f"{parsed.run_id or Path(source_dir).name} 声子色散（THz）",
            dos=(dos.frequencies_thz, dos.dos),
            thermal=(nonzero, cv, free_energy),
        )
        console.print(f"图已写入 [cyan]{target}[/cyan]")
        payload["plot"] = str(target)

    emit_conclusion(console, payload, json_output=json_output, out=out)

    with contextlib.suppress(Exception):  # pragma: no cover - 审计失败不该让结论丢失
        context.store.append_audit(
            "phonon",
            {
                "spec": spec,
                "n_atoms_supercell": fitted.n_atoms,
                "n_atoms_primitive": dynamics.n_atoms_primitive,
                "stable": stability.stable,
                "min_frequency_thz": stability.min_frequency_thz,
                "max_frequency_thz": float(np.max(mesh_flat)),
            },
        )

    if displacement_context is not None and not displacement_context.finished:
        console.print("[red]拒绝判定：OUTCAR 没有正常收尾（作业可能被中断）[/red]")
        return 2
    if not complete:
        console.print("[red]拒绝判定：力常数有未定方向（位移集秩亏）[/red]")
        return 2
    return 0 if stability.stable else EXIT_UNSTABLE


__all__ = ["DEFAULT_TEMPERATURES", "EXIT_UNSTABLE", "PHONON_SCHEMA", "run_phonon"]
