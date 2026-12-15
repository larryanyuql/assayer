"""``assayer magnetic`` —— 磁性：磁矩、自旋密度与磁晶各向异性（P3-06）。

**为什么是独立命令**：磁性任务的产物不是"一个数"，是三类必须互相印证的东西：

    逐位点磁矩表（s/p/d/f，LORBIT≥1）
    自旋密度（CHGCAR 的磁化密度块）
    各方向的能量（非共线 + SOC 的方向扫描）→ MAE

三类里最容易被当成"跑完了就行"的是 MAE：它是 meV 量级的能量差，而**同一物理态换一条
数值路径就能差出几 μeV**（立方 Fe 的 [100] 与 [001] 是晶体点群等价的，真实 MAE 恒为 0，
算出来却不为零）。所以本命令强制输出两个误差估计：

* ``noise``：同一方向换 SAXIS / MAGMOM 给法重复算的能量离散；
* ``null_test``：晶体点群等价方向之间的能量差（真值 0）。

MAE 不到两倍门限就明确写"未分辨"，而不是把噪声当结论。

## 数据来源（``SPEC``）

* ``run:<id>[@step]``：扫该 run 的所有作业目录，非共线的当方向、共线的当磁矩/自旋密度参考；
* ``dir:<path>``：产物目录，或装着多个方向子目录的上级目录。

方向**不是从目录名猜的**：由 OUTCAR 回显的 ``SAXIS`` 与收敛磁矩，经 VASP 自印的
「SAXIS → cartesian」变换矩阵换到笛卡尔坐标。目录名与物理方向不一致时这是唯一可靠的信息。

退出码：``0`` = 正常；``2`` = 拒绝判定（没有磁学产物 / 作业没正常收尾 /
声明了磁性但收敛到零磁矩）。
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.console import Console
from rich.table import Table

from assayer.analysis.magnetism import (
    MomentSummary,
    SpinDensitySummary,
    anisotropy,
    direction_of,
    moment_consistency,
    moment_summary,
    spin_density_summary,
    theta_deg,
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
from assayer.engines.vasp.chgcar import parse_chgcar_file
from assayer.engines.vasp.magnetization import (
    MagneticMoments,
    MagnetismFormatError,
    parse_magnetic_moments,
    parse_nkpts,
)
from assayer.engines.vasp.parser import parse_outcar
from assayer.models.magnetism import AnisotropyDirection, MagneticAnisotropy

if TYPE_CHECKING:  # pragma: no cover - 仅为类型标注，运行期不导入
    from pymatgen.core import Structure

MAGNETIC_SCHEMA = "assayer.magnetic/1"

#: 拒绝判定的退出码
EXIT_REFUSE = 2

#: 判"真的算出了磁性"的磁矩下限（μB/原子）。低于这个数就不该拿它谈各向异性。
MIN_MOMENT_PER_ATOM = 0.05


def _candidate_step_dirs(run_dir: Path) -> list[Path]:
    """一次 run 里所有"有 OUTCAR"的 step 目录（按名字排序，保证可复现）。

    返回的是 **step 目录**（产物在 ``<step>/outputs/`` 下），因为 ``@step`` 过滤
    按 step 目录名做；调用方负责换成 outputs 目录后再读产物。
    """
    return sorted(
        directory
        for directory in run_dir.iterdir()
        if directory.is_dir() and (directory / "outputs" / "OUTCAR").is_file()
    )


def _resolve_runs(context: AppContext, spec: str) -> tuple[list[tuple[str, Path]], Spec, list[str]]:
    """SPEC → ``[(作业名, outputs 目录)]``。

    判据是**产物本身**（OUTCAR 里有磁矩行），不是结果库：非共线 SOC 作业同样不写
    ``reached required accuracy``。多作业 run 里全是磁学作业是正常的（每个方向一个），
    所以这里不做"必须唯一"的限制——``@step`` 只是缩小范围。
    """
    notes: list[str] = []
    parsed = parse_spec(spec)
    if parsed.kind in {"value", "dataset"}:
        raise SpecError(f"{spec}：磁性量需要 OUTCAR/CHGCAR 产物，不能给单个数值或声子数据集")

    if parsed.kind == "dir":
        if parsed.path is None:  # pragma: no cover - parse_spec 已保证
            raise SpecError(f"{spec}：dir: 后面没有路径")
        root = parsed.path
        if (root / "OUTCAR").is_file():
            return [(root.name, root)], parsed, notes
        if (root / "outputs" / "OUTCAR").is_file():
            return [(root.name, root / "outputs")], parsed, notes
        if not root.is_dir():
            raise SpecError(f"{spec}：{root} 不存在")
        found: list[tuple[str, Path]] = []
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            if (child / "outputs" / "OUTCAR").is_file():
                found.append((child.name, child / "outputs"))
            elif (child / "OUTCAR").is_file():
                found.append((child.name, child))
        if not found:
            raise SpecError(f"{spec}：{root} 及其子目录里都没有 OUTCAR")
        return found, parsed, notes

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
        raise SpecError(f"{spec}：该 run 里没有带 OUTCAR 的作业目录")
    # 对外契约是"outputs 目录"（与 ``dir:`` 分支、下游 ``read_text`` 与结构读取一致）；
    # step 目录只在上面做 ``@step`` 名字过滤。2026-12-13 前这里直接交出 step 目录，
    # 于是 ``run:`` 分支按 ``<step>/OUTCAR`` 去读，产物实际在 ``<step>/outputs/OUTCAR``。
    return [(directory.name, directory / "outputs") for directory in candidates], parsed, notes


class _Entry:
    """一个作业目录的磁学证据。"""

    def __init__(
        self,
        label: str,
        directory: Path,
        moments: MagneticMoments,
        facts: dict[str, Any],
        nkpts: int | None = None,
    ):
        self.label = label
        self.directory = directory
        self.moments = moments
        self.facts = facts
        #: OUTCAR 回显的不可约 k 点数：MAE 的网格收敛误差靠它分组
        self.nkpts = nkpts

    @property
    def energy(self) -> float | None:
        return self.facts.get("energy_ev")

    @property
    def noncollinear(self) -> bool:
        return self.moments.noncollinear


def _axis_from_text(value: str, structure: Structure | None) -> tuple[float, float, float]:
    """``--reference-axis``：``c``/``a``/``b`` 或三个浮点数。"""
    text = str(value).strip().lower()
    if structure is not None and text in {"a", "b", "c"}:
        index = {"a": 0, "b": 1, "c": 2}[text]
        matrix = structure.lattice.matrix
        vector = [float(v) for v in matrix[index]]
        norm = sum(component * component for component in vector) ** 0.5
        return (vector[0] / norm, vector[1] / norm, vector[2] / norm)
    if text in {"a", "b", "c"}:
        return {"a": (1.0, 0.0, 0.0), "b": (0.0, 1.0, 0.0), "c": (0.0, 0.0, 1.0)}[text]
    parts = text.replace(",", " ").split()
    if len(parts) != 3:
        raise SpecError("--reference-axis 要写成 c / a / b 或三个浮点数")
    try:
        vector = [float(part) for part in parts]
    except ValueError as exc:
        raise SpecError(f"--reference-axis 不是数值：{value!r}") from exc
    norm = sum(component * component for component in vector) ** 0.5
    if norm <= 0.0:
        raise SpecError("--reference-axis 不能是零矢量")
    return (vector[0] / norm, vector[1] / norm, vector[2] / norm)


def _axis_label(axis: tuple[float, float, float]) -> str:
    """笛卡尔方向的短标签：贴着坐标轴就叫轴名，否则给分量。"""
    for name, unit in (("x", (1.0, 0.0, 0.0)), ("y", (0.0, 1.0, 0.0)), ("z", (0.0, 0.0, 1.0))):
        if abs(abs(axis[0] * unit[0] + axis[1] * unit[1] + axis[2] * unit[2]) - 1.0) < 1e-3:
            return name
    return "(" + " ".join(f"{component:+.2f}" for component in axis) + ")"


@dataclass(frozen=True)
class _MagneticOptions:
    """``run_magnetic`` 的五个 CLI 口径（来源、输出端与上下文另行传递）。

    收在一起只是让编排函数不必把五个参数手递手传给每个 helper；默认值与
    CLI 选项默认值一致，所以 ``run_magnetic`` 的签名与行为都不变。
    """

    reference_axis: str = "c"
    axis: int = 2
    json_output: bool = False
    out: str | None = None
    plot: str | None = None


@dataclass
class _MagneticEvidence:
    """一次磁性判定的完整证据链（输入 → 磁矩/自旋密度 → 方向与 MAE）。

    ``run_magnetic`` 只做编排：收集证据（:func:`_collect_evidence`）→ 物理口径
    （:func:`_evaluate_anisotropy`）→ 输出（:func:`_build_payload` /
    :func:`_print_human` / :func:`_attach_plot`）→ 收尾判据（:func:`_finish`）。
    各段共享这一份证据，避免把同一个量算两遍，也避免排版反过来依赖物理口径的
    中间变量（审查报告 V-6 说的"排版与物理口径耦合"就是后者）。
    """

    parsed: Spec
    notes: list[str]
    structure: Structure | None
    entries: list[_Entry]
    natoms: int | None
    reference: _Entry
    reference_axis_vector: tuple[float, float, float]
    summary: MomentSummary
    density_summary: SpinDensitySummary | None
    directions: list[AnisotropyDirection] = field(default_factory=list)
    direction_rows: list[dict[str, Any]] = field(default_factory=list)
    result: MagneticAnisotropy | None = None
    #: 组成只算一次（JSON 的 ``input.composition`` 与图标题共用）
    composition: dict[str, float] | None = None


def run_magnetic(
    context: AppContext,
    *,
    console: Console,
    spec: str,
    reference_axis: str = "c",
    axis: int = 2,
    json_output: bool = False,
    out: str | None = None,
    plot: str | None = None,
) -> int:
    """读一份（或一套）磁性产物，给出磁矩、自旋密度与 MAE。"""
    options = _MagneticOptions(
        reference_axis=reference_axis,
        axis=axis,
        json_output=json_output,
        out=out,
        plot=plot,
    )
    evidence = _collect_evidence(context, spec, options)
    _evaluate_anisotropy(evidence)
    payload = _build_payload(evidence, spec, options)
    if not options.json_output:
        _print_human(console, spec, evidence)
    relative: dict[str, float] = (
        _relative_energies(evidence.result) if evidence.result is not None else {}
    )
    if options.plot:
        _attach_plot(payload, evidence, relative, options, console)
    emit_conclusion(console, payload, json_output=options.json_output, out=options.out)
    return _finish(context, console, spec, evidence, options)


def _collect_evidence(
    context: AppContext, spec: str, options: _MagneticOptions
) -> _MagneticEvidence:
    """SPEC → 结构 → 逐作业磁矩/自旋密度证据；参考作业与总磁矩也在这里定。

    这里只做"读与校验"：改口径/下结论的判断在 :func:`_evaluate_anisotropy`
    与 :func:`_finish`，排版与 JSON 组装不碰物理量。
    """
    runs, parsed, notes = _resolve_runs(context, spec)
    structure = None
    for _, directory in runs:
        structure = structure_from_outputs(directory, prefer=("POSCAR", "CONTCAR"))
        if structure is not None:
            break

    entries: list[_Entry] = []
    for label, directory in runs:
        text = read_text(directory / "OUTCAR")
        try:
            moments = parse_magnetic_moments(text)
        except MagnetismFormatError as exc:
            notes.append(f"{label}：跳过（{exc}）")
            continue
        entries.append(_Entry(label, directory, moments, parse_outcar(text), parse_nkpts(text)))
    if not entries:
        raise SpecError(f"{spec}：没有任何作业带有自旋极化的磁矩行（ISPIN=2 或非共线）")

    natoms = len(structure) if structure is not None else None
    reference_axis_vector = _axis_from_text(options.reference_axis, structure)
    notes.extend(_environment_notes(entries, structure is not None))

    # ── 参考作业：共线（有 LORBIT 位点表 / CHGCAR）优先 ──
    collinear = [entry for entry in entries if not entry.noncollinear]
    reference = next((entry for entry in collinear if entry.moments.has_site_data), None)
    if reference is None:
        reference = collinear[0] if collinear else entries[0]
    summary = moment_summary(
        reference.moments, natoms=natoms, matrix=reference.moments.cartesian_matrix
    )
    density_summary = _spin_density_evidence(
        entries, reference, structure, natoms, options.axis, summary, notes
    )
    return _MagneticEvidence(
        parsed=parsed,
        notes=notes,
        structure=structure,
        entries=entries,
        natoms=natoms,
        reference=reference,
        reference_axis_vector=reference_axis_vector,
        summary=summary,
        density_summary=density_summary,
    )


def _spin_density_evidence(
    entries: list[_Entry],
    reference: _Entry,
    structure: Structure | None,
    natoms: int | None,
    axis: int,
    summary: MomentSummary,
    notes: list[str],
) -> SpinDensitySummary | None:
    """CHGCAR 磁化密度：共线才做网格积分；非共线只按分量给 note。"""
    density_summary: SpinDensitySummary | None = None
    # 非共线 4 块 CHGCAR 没有单一磁化密度（``magnetization`` 恒为 None）：
    # 不能按"只有一块（ISPIN=1）"报，也不能让下面的"没有可用的 CHGCAR"再误导一次。
    noncollinear_density = False
    chgcar = reference.directory / "CHGCAR"
    density_owner = reference
    if not chgcar.is_file():
        for entry in entries:
            candidate = entry.directory / "CHGCAR"
            if candidate.is_file():
                chgcar, density_owner = candidate, entry
                break
    if chgcar.is_file():
        try:
            density = parse_chgcar_file(chgcar)
        except MagnetismFormatError as exc:
            notes.append(f"CHGCAR 读不了（{exc}）：自旋密度这一段跳过")
        else:
            if density.noncollinear:
                noncollinear_density = True
                components = " / ".join(
                    f"σ{component}={density.component_moment(component):+.3f}"
                    for component in ("x", "y", "z")
                )
                notes.append(
                    "CHGCAR 是非共线布局（4 块：电荷 + σx/σy/σz）：没有单一磁化密度，"
                    f"不能按共线 ρ↑−ρ↓ 报。按分量积分：{components} μB；"
                    f"∫|m|dV = {density.spinor_moment_magnitude:+.3f} μB。"
                    "非共线磁矩需要分量口径，当前命令不展开平面平均剖面"
                    "（分量接口：magnetization_component('x'/'y'/'z')、"
                    "component_moment()、spinor_moment_magnitude）"
                )
            elif density.magnetization is None:
                notes.append("CHGCAR 只有一块（ISPIN=1）：没有磁化密度")
            else:
                cell_length = None
                if structure is not None and axis in (0, 1, 2):
                    cell_length = float(structure.lattice.abc[axis])
                density_summary = spin_density_summary(
                    density,
                    natoms=natoms,
                    # 对账必须拿**同一个作业**的 OUTCAR 总磁矩，不能借别的作业的数
                    outcar_moment=density_owner.moments.series.moment.magnitude,
                    cell_length=cell_length,
                    axis=axis,
                )
                notes.extend(moment_consistency(summary, density_summary))
    if density_summary is None and not noncollinear_density and summary.site_moments is not None:
        notes.append("没有可用的 CHGCAR：自旋密度只报位点投影（逐位点磁矩），没有网格积分")
    return density_summary


def _evaluate_anisotropy(evidence: _MagneticEvidence) -> None:
    """方向扫描 → MAE，并把"这个数能不能当结论"的判定写进 notes。"""
    directions: list[AnisotropyDirection] = []
    direction_rows: list[dict[str, Any]] = []
    for entry in evidence.entries:
        if not entry.noncollinear or entry.energy is None:
            continue
        try:
            unit_axis, source = direction_of(entry.moments, matrix=entry.moments.cartesian_matrix)
        except MagnetismFormatError as exc:
            evidence.notes.append(f"{entry.label}：定不出磁化方向（{exc}）")
            continue
        drift = entry.moments.series.transverse_drift()
        moment = entry.moments.series.moment.magnitude
        direction = AnisotropyDirection(
            label=entry.label,
            axis=unit_axis,
            energy_ev=float(entry.energy),
            moment=moment,
            transverse=drift,
            theta_deg=theta_deg(unit_axis, evidence.reference_axis_vector),
        )
        directions.append(direction)
        direction_rows.append(
            {
                "label": entry.label,
                "axis": [round(value, 6) for value in unit_axis],
                "axis_label": _axis_label(unit_axis),
                "theta_deg": round(direction.theta_deg or 0.0, 3),
                "energy_ev": direction.energy_ev,
                "moment": round(moment, 6),
                "transverse": round(drift, 6),
                "direction_source": source,
            }
        )
    evidence.directions = directions
    evidence.direction_rows = direction_rows

    if len(directions) >= 2:
        # 名义方向相同的作业（重复性检验）只保留能量最低的一个代表；但两者都留在
        # 表里——它们的差值正是 noise。
        try:
            evidence.result = anisotropy(
                directions,
                natoms=evidence.natoms or 1,
                reference_axis=evidence.reference_axis_vector,
                structure=evidence.structure,
                meshes={
                    entry.label: entry.nkpts
                    for entry in evidence.entries
                    if entry.nkpts is not None
                },
            )
        except MagnetismFormatError as exc:
            evidence.notes.append(f"MAE 判定不了（{exc}）")
    elif directions:
        evidence.notes.append(
            "只有一个非共线方向：只能报磁矩与自旋密度，MAE 需要至少两个方向"
            "（配方 magnetic_anisotropy 会跑 soc_axis_z / soc_axis_x）"
        )
    _append_resolution_notes(evidence)


def _append_resolution_notes(evidence: _MagneticEvidence) -> None:
    """MAE 的两条误差判据 + "算出来非磁"的提示（文案与阈值原样保留）。"""
    result = evidence.result
    if result is None:
        return
    per_atom = evidence.summary.per_atom
    if per_atom is not None and abs(per_atom) < MIN_MOMENT_PER_ATOM:
        evidence.notes.append(
            f"每原子磁矩只有 {per_atom:.3f} μB：这个体系在这套参数下是非磁的，"
            "MAE 没有意义（先确认 MAGMOM/ISPIN 与磁序）"
        )
    spread = result.mesh_spread_mev_per_atom
    if spread is not None and spread > abs(result.mae_mev_per_atom):
        evidence.notes.append(
            f"不同 k 网格的 MAE 散布 {spread:.4f} meV/原子 大于 MAE 本身"
            f"（{result.mae_mev_per_atom:.4f}）：k 收敛远未达到，"
            "这个数只能当量级，别当定量结论"
        )
    if not result.resolved:
        evidence.notes.append(
            f"MAE {result.mae_mev_per_atom:.4f} meV/原子 未超过两倍误差门限 "
            f"{2 * (result.resolution_mev_per_atom or 0.0):.4f} meV/原子："
            "这个数还不能当结论（加密 k 网格 / 收紧 EDIFF / 加 I_CONSTRAINED_M）"
        )


def _build_payload(
    evidence: _MagneticEvidence, spec: str, options: _MagneticOptions
) -> dict[str, Any]:
    """结论 JSON（字段与顺序同原实现；``plot`` 由 :func:`_attach_plot` 追加在末尾）。"""
    evidence.composition = (
        composition_of(evidence.structure) if evidence.structure is not None else None
    )
    return {
        "schema": MAGNETIC_SCHEMA,
        "input": {
            "spec": spec,
            "run_id": evidence.parsed.run_id,
            "n_atoms": evidence.natoms,
            "composition": evidence.composition,
            "runs": [entry.label for entry in evidence.entries],
            "reference_run": evidence.reference.label,
            "reference_axis": [round(value, 6) for value in evidence.reference_axis_vector],
            "spin_density_axis": options.axis,
        },
        "moment": evidence.summary.model_dump(mode="json"),
        "spin_density": (
            evidence.density_summary.model_dump(mode="json")
            if evidence.density_summary is not None
            else None
        ),
        "directions": evidence.direction_rows,
        "anisotropy": (
            _anisotropy_payload(evidence.result) if evidence.result is not None else None
        ),
        "notes": list(dict.fromkeys(evidence.notes)),
    }


def _print_human(console: Console, spec: str, evidence: _MagneticEvidence) -> None:
    """人看的部分：标题 + 四张表 + notes（列/行/样式全部沿用原实现）。"""
    console.print(
        f"[bold]磁性[/bold] {spec} → 参考作业 [cyan]{evidence.reference.label}[/cyan]"
        + (f"，方向作业 {len(evidence.directions)} 个" if evidence.directions else "")
    )
    console.print(_moment_table(evidence.summary, evidence.reference.label))
    if evidence.summary.site_moments is not None and evidence.reference.moments.has_site_data:
        console.print(_site_table(evidence.reference.moments, evidence.structure))
    if evidence.density_summary is not None:
        console.print(_density_table(evidence.density_summary))
    if evidence.result is not None:
        console.print(_anisotropy_table(evidence.result, evidence.directions))
    for note in dict.fromkeys(evidence.notes):
        console.print(f"[yellow]·[/yellow] {note}")


def _attach_plot(
    payload: dict[str, Any],
    evidence: _MagneticEvidence,
    relative: dict[str, float],
    options: _MagneticOptions,
    console: Console,
) -> None:
    """``--plot`` 三联图（参数与原实现一一对应），路径同时写进 JSON 的 ``plot``。"""
    from assayer.analysis.plots import plot_magnetism

    plot_target = options.plot
    assert plot_target is not None  # 调用方只在 --plot 时进来
    result = evidence.result
    target = plot_magnetism(
        plot_target,
        directions=[
            (
                direction.label,
                float(direction.theta_deg or 0.0),
                relative.get(direction.label, 0.0),
            )
            for direction in (result.comparable if result is not None else evidence.directions)
        ],
        title=(
            f"{_formula(evidence.composition) or evidence.parsed.run_id} · 磁晶各向异性"
            if result is not None
            else f"{_formula(evidence.composition) or evidence.parsed.run_id} · 磁矩"
        ),
        fit=(
            (result.fit.k1, result.fit.k2, result.reference_axis)
            if result is not None and result.fit is not None
            else None
        ),
        mae_mev_per_atom=result.mae_mev_per_atom if result is not None else None,
        site_moments=evidence.summary.site_moments,
        orbitals=evidence.summary.orbitals,
        spin_profile=(
            (evidence.density_summary.profile_coords, evidence.density_summary.profile)
            if evidence.density_summary is not None
            else None
        ),
        profile_axis=options.axis,
    )
    if not options.json_output:
        console.print(f"图已写入 [cyan]{target}[/cyan]")
    payload["plot"] = str(target)


def _finish(
    context: AppContext,
    console: Console,
    spec: str,
    evidence: _MagneticEvidence,
    options: _MagneticOptions,
) -> int:
    """审计记录 + 收尾判据（作业正常收尾 / 真算出磁性）；拒绝判定返回 ``EXIT_REFUSE``。"""
    with contextlib.suppress(Exception):  # pragma: no cover - 审计失败不该让结论丢失
        context.store.append_audit(
            "magnetic",
            {
                "spec": spec,
                "moments": [entry.label for entry in evidence.entries],
                "total_moment": evidence.summary.total,
                "mae_mev_per_atom": (
                    evidence.result.mae_mev_per_atom if evidence.result is not None else None
                ),
            },
        )

    reference_text = read_text(evidence.reference.directory / "OUTCAR")
    if "General timing and accounting" not in reference_text:
        if not options.json_output:
            console.print("[red]拒绝判定：参考作业的 OUTCAR 没有正常收尾（可能被中断）[/red]")
        return EXIT_REFUSE
    per_atom = evidence.summary.per_atom
    if per_atom is not None and abs(per_atom) < MIN_MOMENT_PER_ATOM:
        if not options.json_output:
            console.print(
                f"[red]拒绝判定：每原子磁矩 {per_atom:.3f} μB < "
                f"{MIN_MOMENT_PER_ATOM} μB（声明了磁性却收敛到非磁态）[/red]"
            )
        return EXIT_REFUSE
    return 0


def _relative_energies(result: Any) -> dict[str, float]:
    """每个方向的相对能量（meV/原子），**在各自那套 k 网格内**取零。

    为什么不能全用同一个零点：换网格会让总能平移 ~10 meV，而 MAE 只有 10⁻³–10⁻⁵ eV。
    拿统一零点做差，粗网格的点会显示成"十几 meV 的各向异性"（实测 FePt 的 384 点
    两个方向就这样跳到 −9 / −11 meV/原子），看图的人会以为算错了。
    """
    groups: dict[int | None, list[Any]] = {}
    for direction in result.directions:
        groups.setdefault(result.mesh_points.get(direction.label), []).append(direction)
    relative: dict[str, float] = {}
    for members in groups.values():
        floor = min(item.energy_ev for item in members)
        for item in members:
            relative[item.label] = (item.energy_ev - floor) * 1000.0 / result.natoms
    return relative


def _anisotropy_payload(result: Any) -> dict[str, Any]:
    """MAE 的派生量（``mae_mev_per_atom``/``resolved`` 是属性，``model_dump`` 不带）。

    这些量是"结论"，必须出现在 JSON 里——不然读 JSON 的人只看到一堆方向能量，
    得自己再算一遍（而"每原子还是每原胞"正是最容易算错的地方）。
    """
    payload: dict[str, Any] = dict(result.model_dump(mode="json"))
    payload.update(
        {
            "mae_ev": result.mae_ev,
            "mae_mev_per_atom": result.mae_mev_per_atom,
            "easy": _direction_payload(result.easy),
            "hard": _direction_payload(result.hard),
            "resolved": result.resolved,
            "resolution_mev_per_atom": result.resolution_mev_per_atom,
            "mesh_mae_mev_per_atom": result.mesh_mae_mev_per_atom,
            "mesh_spread_mev_per_atom": result.mesh_spread_mev_per_atom,
        }
    )
    return payload


def _direction_payload(direction: Any) -> dict[str, Any]:
    return {
        "label": direction.label,
        "axis": list(direction.axis),
        "energy_ev": direction.energy_ev,
        "theta_deg": direction.theta_deg,
    }


def _environment_notes(entries: list[_Entry], have_structure: bool) -> list[str]:
    """把"能不能拿这套数据下结论"的前提写在结论里。"""
    del have_structure
    notes: list[str] = []
    energies = [entry.energy for entry in entries if entry.energy is not None]
    if energies and (max(energies) - min(energies)) > 50.0:
        notes.append(
            "方向作业的总能彼此差 >50 eV：不是同一体系/同一组参数，MAE 不能用"
            "（检查 POSCAR、ENCUT、POTCAR 是否一致）"
        )
    if any(entry.noncollinear and entry.moments.saxis != (0.0, 0.0, 1.0) for entry in entries):
        notes.append(
            "有作业的 SAXIS ≠ (0,0,1)：OUTCAR 里 `magnetization (x|y|z)` 是**自旋子基底**"
            "下的分量，不是笛卡尔分量（本命令用 OUTCAR 自印的变换矩阵换算方向）"
        )
    if not any(entry.moments.has_site_data for entry in entries):
        notes.append(
            "没有任何作业带逐位点磁矩表：这些 OUTCAR 没设 LORBIT（≥1 才印 `magnetization (x)` 表）"
        )
    return notes


def _moment_table(summary: MomentSummary, label: str) -> Table:
    table = Table(title=f"磁矩（{label}，单位 μB）", show_edge=False, pad_edge=False)
    table.add_column("量")
    table.add_column("数值", justify="right")
    table.add_row("总磁矩 |m|", f"{summary.total:.4f}")
    if summary.per_atom is not None:
        table.add_row("每原子", f"{summary.per_atom:.4f}")
    table.add_row(
        "磁矩矢量（自旋子基底）",
        "(" + ", ".join(f"{value:+.4f}" for value in summary.vector) + ")",
    )
    table.add_row(
        "磁矩矢量（笛卡尔）",
        "(" + ", ".join(f"{value:+.4f}" for value in summary.cartesian) + ")",
    )
    if summary.site_moments is not None:
        table.add_row("位点投影之和", f"{summary.site_sum:.4f}")
        table.add_row("间隙区（总量 − 位点）", f"{summary.interstitial:+.4f}")
    if summary.orbitals:
        table.add_row(
            "轨道分解",
            "  ".join(f"{key}={value:+.3f}" for key, value in summary.orbitals.items()),
        )
    table.add_row("横向漂移（末段最大）", f"{summary.transverse_drift:.4f}")
    if summary.magmom:
        table.add_row(
            "初始 MAGMOM",
            " ".join(f"{value:g}" for value in summary.magmom[:6])
            + (" …" if len(summary.magmom) > 6 else ""),
        )
    return table


def _site_table(moments: MagneticMoments, structure: Structure | None) -> Table:
    """逐位点磁矩（含 s/p/d/f 分解）。"""
    table = Table(title="逐位点磁矩（PAW 球内，μB）", show_edge=False, pad_edge=False)
    table.add_column("离子", justify="right")
    symbols: list[str] = []
    if structure is not None:
        symbols = [str(site.specie) for site in structure]
    if symbols:
        table.add_column("元素")
    channels = ("s", "p", "d", "f")
    table.add_column("磁矩", justify="right")
    for channel in channels:
        table.add_column(channel, justify="right")
    charge_table = None
    with contextlib.suppress(KeyError):
        charge_table = moments.table("charge")
    for index, row in enumerate(_site_rows(moments), start=1):
        cells = [str(index)]
        if symbols and index <= len(symbols):
            cells.append(symbols[index - 1])
        cells.append(f"{row['tot']:+.3f}")
        for channel in channels:
            cells.append(f"{row[channel]:+.3f}" if channel in row else "—")
        table.add_row(*cells)
    if charge_table is not None:
        table.caption = "电荷列见 OUTCAR 的 `total charge` 表；此处只列磁矩。"
    return table


def _site_rows(moments: MagneticMoments) -> list[dict[str, float]]:
    """逐位点磁矩。

    共线：直接用标量表（含 s/p/d/f 分解）。
    非共线：三个分量合成**模长**，但**不再给轨道分解**——自旋子基底下的
    ``magnetization (x|y|z)`` 三张表各自的 s/p/d/f 是"沿某个自旋子轴的分量"，
    把它们当"磁矩的 s/p/d/f 分解"报出来是错的（换 SAXIS 就会变）。
    """
    if not moments.noncollinear:
        table = moments.table("magnetization")
        return [dict(row.values) for row in table.rows]
    parts = [moments.component(name) for name in ("x", "y", "z")]
    rows: list[dict[str, float]] = []
    for index in range(len(parts[0])):
        vector = [parts[0][index], parts[1][index], parts[2][index]]
        rows.append({"tot": sum(value * value for value in vector) ** 0.5})
    return rows


def _density_table(density: SpinDensitySummary) -> Table:
    table = Table(title="自旋密度（CHGCAR 磁化密度块）", show_edge=False, pad_edge=False)
    table.add_column("量")
    table.add_column("数值", justify="right")
    table.add_row("网格", "×".join(str(value) for value in density.grid))
    table.add_row("总电荷 ∫ρ dV", f"{density.electrons:.4f} e")
    table.add_row("总磁矩 ∫m dV", f"{density.net_moment:.4f} μB")
    table.add_row("每原子", f"{density.per_atom:.4f} μB")
    if density.deviation_from_outcar is not None:
        table.add_row("与 OUTCAR 之差", f"{density.deviation_from_outcar:+.4f} μB")
    table.add_row("平面平均轴", "xyz"[density.axis])
    return table


def _anisotropy_table(result: Any, directions: list[AnisotropyDirection]) -> Table:
    table = Table(title="磁晶各向异性（能量相对易轴，meV/原子）", show_edge=False, pad_edge=False)
    table.add_column("方向")
    table.add_column("磁化方向", justify="center")
    table.add_column("θ (°)", justify="right")
    table.add_column("ΔE", justify="right")
    table.add_column("|m| (μB)", justify="right")
    table.add_column("k 点", justify="right")
    table.add_column("横向漂移", justify="right")
    relative_by_label = _relative_energies(result)
    for direction in directions:
        relative = relative_by_label[direction.label]
        points = result.mesh_points.get(direction.label)
        marker = ""
        if points is not None:
            marker = str(points) + ("*" if points == result.reference_mesh_points else "")
        table.add_row(
            direction.label,
            _axis_label(direction.axis),
            f"{direction.theta_deg:.1f}" if direction.theta_deg is not None else "—",
            f"{relative:+.4f}",
            f"{direction.moment:.3f}" if direction.moment is not None else "—",
            marker or "—",
            f"{direction.transverse:.3f}" if direction.transverse is not None else "—",
        )
    table.add_row(
        "[bold]MAE[/bold]",
        f"易轴 {_axis_label(result.easy.axis)} → 难轴 {_axis_label(result.hard.axis)}",
        "",
        f"[bold]{result.mae_mev_per_atom:+.4f}[/bold]",
        "",
        "",
    )
    if result.fit is not None:
        text = f"K₁ = {result.fit.k1:+.4f}"
        if result.fit.k2 is not None:
            text += f"，K₂ = {result.fit.k2:+.4f}"
        table.add_row("单轴拟合", text, "", "", "", "")
    if result.noise_mev_per_atom is not None:
        table.add_row("重复性噪声", f"{result.noise_mev_per_atom:.4f}", "", "", "", "")
    if result.mesh_mae_mev_per_atom:
        detail = "、".join(
            f"{points} 点 {value:+.4f}" for points, value in result.mesh_mae_mev_per_atom.items()
        )
        table.add_row("各网格的 MAE", detail, "", "", "", "", "")
    if result.mesh_spread_mev_per_atom is not None:
        table.add_row("网格散布", f"{result.mesh_spread_mev_per_atom:.4f}", "", "", "", "", "")
    if result.null_test_mev_per_atom is not None:
        pairs = "、".join(f"{left}/{right}" for left, right in result.null_pairs)
        table.add_row(
            "等价方向零点", f"{result.null_test_mev_per_atom:.4f}（{pairs}）", "", "", "", ""
        )
    table.add_row(
        "判定",
        "已分辨" if result.resolved else "未分辨（信号 ≤ 两倍噪声）",
        "",
        "",
        "",
        "",
        "",
    )
    return table


def _formula(composition: dict[str, float] | None) -> str:
    if not composition:
        return ""
    return "".join(
        f"{element}{count:.0f}" if abs(count - round(count)) < 1e-6 else f"{element}{count:.2f}"
        for element, count in sorted(composition.items())
    )


__all__ = ["EXIT_REFUSE", "MAGNETIC_SCHEMA", "MIN_MOMENT_PER_ATOM", "run_magnetic"]
