"""``assayer stability`` —— 稳定性评估（任务 P3-02）：形成能 / 表面能 / 缺陷 / 相图凸包。

**为什么是一个新命令而不是塞进 fetch/plot**：稳定性结论天生是**多作业相减**
（相 vs 元素基态、板层 vs 体相、缺陷 vs 体相），单独一次 ``fetch`` 只拿到一个数，
减不出任何东西。所以本命令的输入是"若干个已收敛作业"，输出是相减后的结论 +
口径核对（ENCUT/泛函/POTCAR 是否真的一致——形成能的误差几乎全来自这里）。

数据来源分工（谁权威就信谁）：

* **能量**：来自结果库（``store.list_results``）——只有三源判定收敛的结果才会入库，
  拿 OUTCAR 现场再读一遍等于绕过"converged=false 不写结果库"的判据；
* **结构与成分**：来自该作业 ``outputs/CONTCAR``（缺陷超胞与体相的原子数差就是
  从这里自动算的，不手工填 ``--removed``）；
* **静电势**：``outputs/LOCPOT``（带电缺陷的势能对齐，需 ``fetch --files LOCPOT``）；
* **口径指纹**：``outputs/OUTCAR`` 的回显（ENCUT/GGA/ISMEAR/ISPIN/NELECT）——
  这是 VASP **实际用了**什么，比"我们以为发过去了什么"可靠。

用法（``SPEC`` 的写法）：

```text
run:<run_id>[@<step>]   结果库里的一个作业（@step 用于一个 run 里有多个静态步时指定）
dir:<path>              一个含 OUTCAR/CONTCAR 的目录（离线/归档数据复算）
<浮点数>                直接给能量：对 --mu 是 eV/原子，对其他位置不允许（缺结构）
```
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from rich.console import Console
from rich.table import Table

from assayer.analysis.stability import (
    CalculationSignature,
    DefectFormationEnergyResult,
    PhaseEntry,
    check_consistency,
    defect_formation_energy,
    formation_energy,
    makov_payne_correction,
    phase_hull,
    surface_energy,
    transition_levels,
)
from assayer.cli.context import AppContext
from assayer.cli.report import emit_conclusion
from assayer.cli.spec import (
    Spec,
    SpecError,
    SpecKind,
    composition_of,
    parse_spec,
    pick_result,
    step_dir_name,
    structure_from_outputs,
)
from assayer.engines.vasp.locpot import (
    LocpotFormatError,
    parse_locpot,
    potential_alignment,
)
from assayer.engines.vasp.parser import parse_outcar

STABILITY_SCHEMA = "assayer.stability/1"

#: ``SPEC`` 与作业目录规则在 :mod:`assayer.cli.spec`（``elastic`` 等命令共用）。


# ---------------------------------------------------------------------------
# 装载
# ---------------------------------------------------------------------------


class LoadedCalculation(BaseModel):
    """一个已被装载的计算：能量（结果库权威）+ 结构（产物权威）+ 口径指纹。"""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    spec: str
    kind: SpecKind
    label: str = ""
    run_id: str | None = None
    step_id: str | None = None
    energy_ev: float
    composition: dict[str, float] = Field(default_factory=dict)
    structure: Any | None = None
    signature: CalculationSignature | None = None
    outputs_dir: Path | None = None
    diagnostics: list[str] = Field(default_factory=list)

    @property
    def n_atoms(self) -> float:
        return sum(self.composition.values())

    @property
    def energy_per_atom_ev(self) -> float:
        if self.n_atoms <= 0:
            raise SpecError(f"{self.spec}：成分未知，无法折算每原子能量")
        return self.energy_ev / self.n_atoms


def _signature_from(
    label: str,
    outcar_text: str,
    provenance: dict[str, Any] | None,
    elements: tuple[str, ...] = (),
) -> CalculationSignature | None:
    if not outcar_text.strip():
        return None
    facts = parse_outcar(outcar_text)
    hash_value = None
    if provenance:
        hash_value = provenance.get("pseudopotential_hash")
    return CalculationSignature(
        label=label,
        encut_ev=facts.get("encut_ev"),
        gga=facts.get("gga"),
        ismear=facts.get("ismear"),
        sigma=facts.get("sigma"),
        ispin=facts.get("ispin"),
        nelect=facts.get("nelect"),
        potcar_hash=str(hash_value) if hash_value else None,
        lda_u=facts.get("lda_u"),
        elements=tuple(elements),
    )


def load_calculation(
    context: AppContext,
    raw: str,
    *,
    label: str = "",
    need_structure: bool = True,
) -> LoadedCalculation:
    """装载一个 SPEC：能量取结果库/OUTCAR，结构与指纹取产物目录。"""
    spec = parse_spec(raw)
    if spec.kind == "value":
        raise SpecError(
            f"{label or raw}：不允许直接给能量 {spec.value}——这里需要结构来定成分/"
            "面积/原子数差。要给参考化学势请用 --mu <元素>=<eV/原子>"
        )
    diagnostics: list[str] = []
    if spec.kind == "run":
        assert spec.run_id is not None
        record = context.store.load_run(spec.run_id)
        if record is None:
            raise SpecError(f"{label or raw}：找不到运行 {spec.run_id}")
        results = context.store.list_results(spec.run_id)
        picked = pick_result(results, spec, label or raw)
        run_dir = Path(record.local_dir) if record.local_dir else context.runs(spec.run_id)
        outputs_dir = run_dir / step_dir_name(picked.step_id) / "outputs"
        if not outputs_dir.is_dir():
            raise SpecError(
                f"{label or raw}：找不到 {outputs_dir}；先 `assayer fetch {spec.run_id}`"
            )
        if picked.energy_ev is None:
            raise SpecError(f"{label or raw}：{picked.step_id} 没有记录总能（静态步才有）")
        structure = structure_from_outputs(outputs_dir)
        if structure is None and need_structure:
            raise SpecError(f"{label or raw}：{outputs_dir} 里没有 CONTCAR/POSCAR，无法确定成分")
        outcar_path = outputs_dir / "OUTCAR"
        outcar = (
            outcar_path.read_text(encoding="utf-8", errors="replace")
            if outcar_path.is_file()
            else ""
        )
        composition = composition_of(structure) if structure is not None else {}
        signature = _signature_from(
            label or spec.run_id,
            outcar,
            picked.provenance,
            tuple(sorted(composition)),
        )
        if signature is None:
            diagnostics.append("缺少 OUTCAR 回显：无法核对 ENCUT/泛函/POTCAR 是否一致")
        return LoadedCalculation(
            spec=raw,
            kind="run",
            label=label,
            run_id=spec.run_id,
            step_id=picked.step_id,
            energy_ev=float(picked.energy_ev),
            composition=composition,
            structure=structure,
            signature=signature,
            outputs_dir=outputs_dir,
            diagnostics=diagnostics,
        )

    assert spec.path is not None
    directory = spec.path
    outcar_path = directory / "OUTCAR"
    if not outcar_path.is_file():
        raise SpecError(f"{label or raw}：{directory} 里没有 OUTCAR")
    text = outcar_path.read_text(encoding="utf-8", errors="replace")
    facts = parse_outcar(text)
    if facts.get("energy_ev") is None:
        raise SpecError(f"{label or raw}：OUTCAR 里读不到 `free  energy   TOTEN`")
    if not (facts.get("accuracy_marker") or facts.get("edi_f_reached")):
        diagnostics.append(
            "OUTCAR 没有收敛标记（reached required accuracy / EDIFF is reached）："
            "这个能量可能来自未收敛的计算"
        )
    structure = structure_from_outputs(directory)
    if structure is None and need_structure:
        raise SpecError(f"{label or raw}：{directory} 里没有 CONTCAR/POSCAR")
    composition = composition_of(structure) if structure is not None else {}
    signature = _signature_from(label or directory.name, text, None, tuple(sorted(composition)))
    return LoadedCalculation(
        spec=raw,
        kind="dir",
        label=label,
        energy_ev=float(facts["energy_ev"]),
        composition=composition,
        structure=structure,
        signature=signature,
        outputs_dir=directory,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# 结果输出
# ---------------------------------------------------------------------------


def _emit(
    console: Console,
    payload: dict[str, Any],
    *,
    json_output: bool,
    out: str | None,
    table: Table | None = None,
) -> None:
    """结论输出（口径见 :func:`assayer.cli.report.emit_conclusion`）。"""
    emit_conclusion(console, payload, json_output=json_output, out=out, table=table)


def _assignments(items: list[str] | None, *, flag: str) -> dict[str, str]:
    """把 ``LABEL=SPEC`` 列表解析成有序字典（label 不许重复、不许空）。"""
    result: dict[str, str] = {}
    for item in items or []:
        text = str(item)
        label, sep, spec = text.partition("=")
        label = label.strip()
        spec = spec.strip()
        if not sep or not label or not spec:
            raise SpecError(f"{flag} 需要写成 <名字>=<SPEC>，得到 {text!r}")
        if label in result:
            raise SpecError(f"{flag} 的名字 {label!r} 重复了（名字是报告的主键）")
        result[label] = spec
    return result


def _parse_charge(text: str) -> int:
    raw = str(text).strip().replace("q=", "")
    try:
        value = int(raw)
    except ValueError as exc:
        raise SpecError(f"电荷态 {text!r} 不是整数（写 0 / +1 / -1）") from exc
    return value


def _defect_assignments(items: list[str] | None) -> dict[int, str]:
    result: dict[int, str] = {}
    for item in items or []:
        charge_text, sep, spec = str(item).partition("=")
        if not sep:
            raise SpecError(
                f"--defect 需要写成 <电荷>=<SPEC>（例如 0=run:Si-v0 / +1=run:Si-v1），得到 {item!r}"
            )
        charge = _parse_charge(charge_text)
        if charge in result:
            raise SpecError(f"--defect 的电荷态 q={charge} 给了两次")
        result[charge] = spec.strip()
    if not result:
        raise SpecError("--defect 至少给一个 <电荷>=<SPEC>")
    return result


# ---------------------------------------------------------------------------
# formation
# ---------------------------------------------------------------------------


def run_stability_formation(
    context: AppContext,
    *,
    console: Console,
    phase: str,
    references: list[str] | None,
    expect_per_atom: float | None,
    tolerance: float,
    json_output: bool = False,
    out: str | None = None,
) -> int:
    """形成能：``E_f = E_相 − Σ n_i·μ_i``。"""
    loaded_phase = load_calculation(context, phase, label="相")
    assignments = _assignments(references, flag="--reference")
    if not assignments:
        raise SpecError(
            "至少给一个 --reference <元素>=<SPEC>；每个元素都需要同一泛函/同一 ENCUT 的基态"
        )

    references_mu: dict[str, float] = {}
    signature_list: list[CalculationSignature] = [_signature_of(loaded_phase)]
    inputs: list[dict[str, Any]] = [_describe_input(loaded_phase)]
    diagnostics: list[str] = list(loaded_phase.diagnostics)
    for element, spec in assignments.items():
        parsed = parse_spec(spec)
        if parsed.kind == "value":
            # 外部给定的 μ（eV/原子）：允许，但必须说清"无法核对它的口径"
            value = float(parsed.value or 0.0)
            references_mu[element] = value
            inputs.append(
                {
                    "label": f"{element} 参考",
                    "spec": spec,
                    "kind": "value",
                    "energy_per_atom_ev": value,
                }
            )
            diagnostics.append(
                f"{element} 的参考值 {value:+.4f} eV/atom 是外部给定：无法核对它的泛函/"
                "ENCUT/POTCAR 是否与本相一致（形成能的误差几乎全来自这里）"
            )
            continue
        loaded = load_calculation(context, spec, label=f"{element} 参考", need_structure=True)
        references_mu[element] = loaded.energy_per_atom_ev
        inputs.append(_describe_input(loaded))
        diagnostics.extend(loaded.diagnostics)
        if loaded.signature is not None:
            signature_list.append(loaded.signature)

    result = formation_energy(
        energy_ev=loaded_phase.energy_ev,
        composition=loaded_phase.composition,
        references=references_mu,
        label=loaded_phase.label or "相",
    )
    consistency = check_consistency(signature_list)
    diagnostics.extend(result.diagnostics)
    diagnostics.extend(consistency)

    verdict = (
        "热力学稳定（低于元素基态的组合）"
        if result.stable_vs_elements
        else ("相对元素基态不稳定（E_f > 0：该相不能靠这些参考相稳定存在）")
    )
    if expect_per_atom is not None:
        deviation = result.formation_energy_per_atom_ev - expect_per_atom
        if abs(deviation) > tolerance:
            diagnostics.append(
                f"与期望值 {expect_per_atom:+.4f} eV/atom 相差 {deviation:+.4f} eV/atom"
                f"（容差 {tolerance}）：先核对参考相泛函/ENCUT/+U 是否一致，再怀疑物理"
            )
        else:
            verdict += f"；与期望值一致（偏差 {deviation:+.4f} eV/atom）"

    table = Table(title=f"形成能（{result.label}）")
    for column in ("项", "值"):
        table.add_column(column, overflow="fold")
    table.add_row("相总能", f"{result.energy_ev:.6f} eV（{result.n_atoms:g} 原子）")
    table.add_row(
        "参考 Σn·μ",
        f"{result.reference_total_ev:.6f} eV（"
        + ", ".join(f"{el}={mu:.4f}" for el, mu in result.references_ev_per_atom.items())
        + "）",
    )
    table.add_row("形成能", f"{result.formation_energy_per_atom_ev:+.6f} eV/atom")
    if result.formation_energy_per_formula_unit_ev is not None:
        table.add_row(
            "每化学式单位",
            f"{result.formation_energy_per_formula_unit_ev:+.6f} eV（{result.formula_units} f.u.）",
        )
    table.add_row("结论", verdict)
    for message in diagnostics:
        table.add_row("诊断", message)

    payload = {
        "schema": STABILITY_SCHEMA,
        "kind": "formation",
        "result": result.model_dump(mode="json"),
        "verdict": verdict,
        "consistency": consistency,
        "diagnostics": diagnostics,
        "inputs": inputs,
    }
    _emit(console, payload, json_output=json_output, out=out, table=table)
    _audit(
        context,
        "stability_formation",
        payload,
        console=Console(stderr=True) if json_output else console,
    )
    return 0


# ---------------------------------------------------------------------------
# surface
# ---------------------------------------------------------------------------


def run_stability_surface(
    context: AppContext,
    *,
    console: Console,
    slab: str,
    bulk: str,
    surfaces: int,
    mu: list[str] | None,
    expect_j_per_m2: float | None,
    tolerance: float,
    vacuum_min: float,
    json_output: bool = False,
    out: str | None = None,
) -> int:
    """表面能：``γ = [E_slab − Σ n_i·μ_i] / (N_surf·A)``。"""
    loaded_slab = load_calculation(context, slab, label="板层")
    loaded_bulk = load_calculation(context, bulk, label="体相")
    area, vacuum, axis = _slab_area_and_vacuum(loaded_slab.structure)

    diagnostics: list[str] = list(loaded_slab.diagnostics) + list(loaded_bulk.diagnostics)
    if vacuum < vacuum_min - 0.5:
        # 容差 0.5 Å：板层的真空是"晶格长度 − 原子跨度"算出来的，坐标舍入会让
        # 15.00 Å 变成 14.98 Å；差 0.02 Å 不该报"真空不足"（真实算例上假警报过一次）。
        diagnostics.append(
            f"板层沿 {axis} 轴的真空只有 {vacuum:.1f} Å（< {vacuum_min:.1f} Å）："
            "镜像相互作用会把 γ 系统性地算偏；先加长晶胞再算"
        )
    if axis != "c":
        diagnostics.append(
            f"真空不在 c 轴而在 {axis} 轴：本命令按 c 轴的 |a×b| 算面积，"
            "请把板层重排成沿 c 轴加真空"
        )

    mu_map: dict[str, float] | None = None
    if mu:
        mu_map = {}
        for item in mu:
            element, _, spec = str(item).partition("=")
            if not _:
                raise SpecError(f"--mu 需要写成 <元素>=<SPEC>，得到 {item!r}")
            parsed = parse_spec(spec)
            if parsed.kind == "value":
                mu_map[element.strip()] = float(parsed.value or 0.0)
            else:
                loaded = load_calculation(context, spec, label=f"{element} μ")
                mu_map[element.strip()] = loaded.energy_per_atom_ev

    result = surface_energy(
        slab_energy_ev=loaded_slab.energy_ev,
        slab_composition=loaded_slab.composition,
        reference_energy_ev=loaded_bulk.energy_ev,
        reference_composition=loaded_bulk.composition,
        area_ang2=area,
        n_surfaces=surfaces,
        mu=mu_map,
        label=loaded_slab.label or "板层",
    )
    diagnostics.extend(result.diagnostics)
    consistency = check_consistency(
        [item for item in (_signature_of(loaded_slab), _signature_of(loaded_bulk)) if item]
    )
    diagnostics.extend(consistency)

    verdict = f"γ = {result.gamma_j_per_m2:.3f} J/m²（{result.gamma_ev_per_ang2:.5f} eV/Å²）"
    if expect_j_per_m2 is not None:
        deviation = result.gamma_j_per_m2 - expect_j_per_m2
        if abs(deviation) > tolerance:
            diagnostics.append(
                f"与期望值 {expect_j_per_m2:.3f} J/m² 相差 {deviation:+.3f}（容差 {tolerance}）："
                "先核对层数/表面个数/参考相，再怀疑物理"
            )
        else:
            verdict += f"；与期望值一致（偏差 {deviation:+.3f} J/m²）"

    table = Table(title="表面能")
    for column in ("项", "值"):
        table.add_column(column, overflow="fold")
    table.add_row("板层", f"{result.slab_energy_ev:.6f} eV（{result.slab_n_atoms:g} 原子）")
    table.add_row(
        "体相", f"{result.reference_energy_ev:.6f} eV（{result.reference_n_atoms:g} 原子）"
    )
    table.add_row("体相每原子", f"{result.reference_energy_per_atom_ev:.6f} eV/atom")
    table.add_row("表面积 A", f"{result.area_ang2:.4f} Å²；真空 {vacuum:.2f} Å（沿 {axis}）")
    table.add_row("表面个数", f"{result.n_surfaces}")
    table.add_row("多余能", f"{result.excess_energy_ev:+.6f} eV")
    table.add_row("表面能", verdict)
    for message in diagnostics:
        table.add_row("诊断", message)

    payload = {
        "schema": STABILITY_SCHEMA,
        "kind": "surface",
        "result": result.model_dump(mode="json"),
        "verdict": verdict,
        "vacuum_ang": vacuum,
        "surface_normal_axis": axis,
        "consistency": consistency,
        "diagnostics": diagnostics,
        "inputs": [_describe_input(loaded_slab), _describe_input(loaded_bulk)],
    }
    _emit(console, payload, json_output=json_output, out=out, table=table)
    _audit(
        context,
        "stability_surface",
        payload,
        console=Console(stderr=True) if json_output else console,
    )
    return 0


def _slab_area_and_vacuum(structure: Any) -> tuple[float, float, str]:
    """表面积 |a×b|（Å²）与沿真空轴的间隙（Å），以及真空轴名。

    约定：板层的表面法线是 **c 轴**（VASP 的 IDIPOL=3 也是这个约定），
    所以面积取 ``|a×b|``、真空取 c 轴方向上"晶格长度 − 原子投影跨度"。
    真空不在 c 时给出提示，而不是悄悄算错面积。
    """
    import numpy as np

    matrix = np.asarray(structure.lattice.matrix, dtype=float)
    lengths = np.asarray(structure.lattice.abc, dtype=float)
    areas = [
        float(np.linalg.norm(np.cross(matrix[1], matrix[2]))),  # 垂直于 a ⇒ 法线 a
        float(np.linalg.norm(np.cross(matrix[0], matrix[2]))),  # 垂直于 b
        float(np.linalg.norm(np.cross(matrix[0], matrix[1]))),  # 垂直于 c
    ]
    gaps: list[float] = []
    for axis_index in range(3):
        frac = np.asarray(structure.frac_coords, dtype=float)
        projections = frac @ matrix[:, axis_index]
        span = float(projections.max() - projections.min()) if len(projections) else 0.0
        gaps.append(max(0.0, float(lengths[axis_index]) - span))
    axis_index = int(max(range(3), key=lambda index: gaps[index]))
    axis_name = "abc"[axis_index]
    # 面积取垂直于该轴的晶面
    return areas[axis_index], gaps[axis_index], axis_name


# ---------------------------------------------------------------------------
# defect
# ---------------------------------------------------------------------------


def run_stability_defect(
    context: AppContext,
    *,
    console: Console,
    bulk: str,
    defects: list[str] | None,
    mu: list[str] | None,
    e_fermi: float,
    vbm_ev: float | None,
    align_window: str | None,
    alignment_ev: float | None,
    epsilon: float | None,
    band_gap: float | None,
    align_reference: str | None = None,
    plot_path: str | None = None,
    json_output: bool = False,
    out: str | None = None,
) -> int:
    """缺陷形成能 + 跃迁能级。"""
    loaded_bulk = load_calculation(context, bulk, label="体相")
    assignments = _defect_assignments(defects)
    if any(charge != 0 for charge in assignments) and vbm_ev is None:
        # 缺 E_VBM 就是缺 q·E_VBM 这一整项（几个 eV）：宁可拒绝，也不给一个"看起来
        # 像数"的错结果。真实算例上正是这里把 V_Si^+ 算成了 −2.8 eV。
        raise SpecError(
            "带电缺陷必须给 --vbm <eV>：E_F 以体相 VBM 为 0，而总能差里含电子在"
            "绝对能量尺度上的位置；漏掉 q·E_VBM 会让形成能错几个 eV。"
            "取法：体相 EIGENVAL/DOSCAR 里最高占据态的能量（`assayer fetch <bulk> --files EIGENVAL`）"
        )
    diagnostics: list[str] = list(loaded_bulk.diagnostics)
    inputs = [_describe_input(loaded_bulk)]

    mu_map: dict[str, float] = {}
    for mu_item in mu or []:
        element, sep, spec = str(mu_item).partition("=")
        if not sep:
            raise SpecError(f"--mu 需要写成 <元素>=<SPEC>，得到 {mu_item!r}")
        parsed = parse_spec(spec)
        if parsed.kind == "value":
            mu_map[element.strip()] = float(parsed.value or 0.0)
        else:
            loaded = load_calculation(context, spec, label=f"{element} μ")
            mu_map[element.strip()] = loaded.energy_per_atom_ev
            inputs.append(_describe_input(loaded))

    alignment_result = None
    results: list[DefectFormationEnergyResult] = []
    bulk_volume = _cell_volume(loaded_bulk.structure)
    reference_potential = None
    if align_reference:
        # 对齐参考可以是"同一超胞的中性缺陷"（更干净：只差电荷）或"完美超胞"。
        # 两者都必须与带电侧同一网格，否则 locpot.potential_alignment 会拒绝。
        align_loaded = load_calculation(context, align_reference, label="对齐参考")
        inputs.append(_describe_input(align_loaded))
        reference_potential = _locpot_of(align_loaded)
        if reference_potential is None:
            raise SpecError(
                f"对齐参考 {align_reference} 没有 LOCPOT：请 `assayer fetch --files LOCPOT`"
            )
    else:
        reference_potential = _locpot_of(loaded_bulk)
    # 多数据集 LOCPOT 的"只用 dataset[0]"诊断只写一次（多个电荷态会重复进循环）。
    alignment_dataset_noted = False
    for charge in sorted(assignments):
        loaded = load_calculation(context, assignments[charge], label=f"缺陷 q={charge:+d}")
        inputs.append(_describe_input(loaded))
        diagnostics.extend(loaded.diagnostics)
        delta_v = 0.0
        if charge != 0:
            if alignment_ev is not None:
                delta_v = float(alignment_ev)
            elif align_window:
                defect_potential = _locpot_of(loaded)
                if defect_potential is None or reference_potential is None:
                    raise SpecError(
                        "给了 --align-window 但读不到 LOCPOT："
                        "带电缺陷与体相都必须 `assayer fetch --files LOCPOT`"
                    )
                window = _parse_window(align_window)
                alignment_result = potential_alignment(
                    defect_potential, reference_potential, window=window
                )
                datasets = max(defect_potential.n_datasets, reference_potential.n_datasets)
                if datasets > 1 and not alignment_dataset_noted:
                    alignment_dataset_noted = True
                    diagnostics.append(_locpot_dataset_note(datasets))
                delta_v = alignment_result.delta_v_ev
                if alignment_result.spread_ev > 0.05:
                    diagnostics.append(
                        f"q={charge:+d} 对齐窗口 {window} 内逐平面差值的起伏达 "
                        f"{alignment_result.spread_ev * 1000:.0f} meV：窗口没有落在平坦的远场"
                        "（区域里还有缺陷势），ΔV 不可信——换一段远离缺陷的窗口"
                    )
            else:
                diagnostics.append(
                    f"q={charge:+d} 既没给 --align-window 也没给 --potential-alignment："
                    "按 ΔV=0 处理（形成能会随超胞尺寸漂移）"
                )
        correction = 0.0
        if epsilon is not None and charge != 0:
            length = bulk_volume ** (1.0 / 3.0)
            # 返回的是**大小** |E_corr|（正值）；defect_formation_energy 会把它从
            # 形成能里减去（Makov-Payne 一阶项本身是负修正），这里不要再改成加法。
            correction = makov_payne_correction(
                charge, epsilon=float(epsilon), cell_length_ang=length
            )
        results.append(
            defect_formation_energy(
                defect_energy_ev=loaded.energy_ev,
                bulk_energy_ev=loaded_bulk.energy_ev,
                defect_composition=loaded.composition,
                bulk_composition=loaded_bulk.composition,
                mu=mu_map,
                charge=charge,
                e_fermi_ev=e_fermi,
                vbm_ev=float(vbm_ev or 0.0),
                potential_alignment_ev=delta_v,
                correction_ev=correction,
                label=f"q={charge:+d}",
            )
        )

    levels = transition_levels(results, band_gap_ev=band_gap) if len(results) > 1 else []
    consistency = check_consistency([_signature_of(loaded_bulk)])
    diagnostics.extend(consistency)

    table = Table(title="缺陷形成能")
    for column in (
        "q",
        "E_f(E_F=0) eV",
        f"E_f(E_F={e_fermi:+.3f}) eV",
        "ΔV eV",
        "|E_corr| eV（已从 E_f 扣除）",
        "Δn",
    ):
        table.add_column(column, overflow="fold")
    for defect_result in results:
        delta = ", ".join(
            f"{el}{count:+d}" for el, count in sorted(defect_result.delta_atoms.items())
        )
        table.add_row(
            f"{defect_result.charge:+d}",
            f"{defect_result.base_formation_energy_ev:+.4f}",
            f"{defect_result.formation_energy_ev:+.4f}",
            f"{defect_result.potential_alignment_ev:+.4f}",
            f"{defect_result.correction_ev:+.4f}",
            delta,
        )
        diagnostics.extend(defect_result.diagnostics)
    level_table: Table | None = None
    if levels:
        level_table = Table(title="跃迁能级（相对体相 VBM）")
        for column in ("能级", "ε (eV)", "落在带隙内"):
            level_table.add_column(column)
        for level in levels:
            level_table.add_row(
                level.label,
                f"{level.energy_ev:+.4f}",
                "—" if level.in_gap is None else ("是" if level.in_gap else "否"),
            )
            diagnostics.extend(level.diagnostics)

    for message in diagnostics:
        table.add_row("诊断", message)
    table_for_emit: Table | None = table
    if level_table is not None and not json_output:
        console.print(table)
        console.print(level_table)
        table_for_emit = None

    payload = {
        "schema": STABILITY_SCHEMA,
        "kind": "defect",
        "bulk": _describe_input(loaded_bulk),
        "defects": [item.model_dump(mode="json") for item in results],
        "transition_levels": [level.model_dump(mode="json") for level in levels],
        "potential_alignment": (
            alignment_result.model_dump(mode="json") if alignment_result is not None else None
        ),
        "e_fermi_ev": e_fermi,
        "band_gap_ev": band_gap,
        "consistency": consistency,
        "diagnostics": diagnostics,
        "inputs": inputs,
    }
    if plot_path:
        from assayer.analysis.plots import plot_defect_transition_levels

        written = plot_defect_transition_levels(
            results,
            levels,
            plot_path,
            band_gap_ev=band_gap,
            title="缺陷形成能（E_F 以体相 VBM 为 0）",
        )
        payload["plot"] = str(written)
        if not json_output:
            console.print(f"缺陷能级图已写入 [cyan]{written}[/cyan]")
    _emit(console, payload, json_output=json_output, out=out, table=table_for_emit)
    _audit(
        context,
        "stability_defect",
        payload,
        console=Console(stderr=True) if json_output else console,
    )
    return 0


def _locpot_of(loaded: LoadedCalculation) -> Any | None:
    """装载一个计算的 LOCPOT（没有就返回 None，由调用方决定是报错还是降级）。"""
    if loaded.outputs_dir is None:
        return None
    path = loaded.outputs_dir / "LOCPOT"
    if not path.is_file():
        return None
    try:
        return parse_locpot(path.read_text(encoding="utf-8", errors="replace"))
    except LocpotFormatError as exc:
        raise SpecError(f"{loaded.label or loaded.spec}：LOCPOT 解析失败（{exc}）") from exc


def _locpot_dataset_note(n_datasets: int) -> str:
    """LOCPOT 多数据集时说明"势能对齐只用了哪一份"（2 份/4 份的 dataset[0] 含义不同）。

    编号语义来自 ``engines/vasp/locpot.py``：ISPIN=2 的 2 份是自旋↑/↓；
    LNONCOLLINEAR 的 4 份是 **标量势 + B 场 σx/σy/σz**——``dataset[0]`` 是标量势，
    不是"自旋↑"。
    """
    if n_datasets == 2:
        return (
            "LOCPOT 有 2 份数据集（ISPIN=2：自旋↑/↓）：势能对齐只用 dataset[0]"
            "（自旋↑），自旋↓ 未参与；修饰磁性缺陷体系请确认这是想要的通道"
        )
    return (
        f"LOCPOT 有 {n_datasets} 份数据集（非共线：dataset[0]=标量势，"
        "dataset[1:]=B 场 σx/σy/σz）：势能对齐只用 dataset[0]（标量势），"
        "σ 分量未参与"
    )


def _parse_window(text: str) -> tuple[float, float]:
    """``0.4:0.6`` → ``(0.4, 0.6)``（沿轴的分数坐标窗口）。"""
    low, sep, high = str(text).partition(":")
    if not sep:
        raise SpecError(f"--align-window 需要写成 <下界>:<上界>（分数坐标），得到 {text!r}")
    try:
        start, stop = float(low), float(high)
    except ValueError as exc:
        raise SpecError(f"--align-window {text!r} 不是两个数") from exc
    if not 0.0 <= start < stop <= 1.0:
        raise SpecError(f"--align-window 必须满足 0 <= 下界 < 上界 <= 1，得到 {text!r}")
    return (start, stop)


def _cell_volume(structure: Any | None) -> float:
    if structure is None:
        raise SpecError("缺少结构，无法算超胞体积（Makov-Payne 修正需要）")
    volume = float(structure.lattice.volume)
    if volume <= 0:
        raise SpecError(f"晶胞体积非正：{volume}")
    return volume


# ---------------------------------------------------------------------------
# hull
# ---------------------------------------------------------------------------


def run_stability_hull(
    context: AppContext,
    *,
    console: Console,
    entries: list[str] | None,
    target: str | None,
    plot_path: str | None = None,
    json_output: bool = False,
    out: str | None = None,
) -> int:
    """相图凸包 + 化学势窗口（缺元素基态就报错，不猜）。"""
    assignments = _assignments(entries, flag="--entry")
    if len(assignments) < 2:
        raise SpecError("--entry 至少给两个（每个元素都要有基态参考相）")
    loaded: list[LoadedCalculation] = []
    for label, spec in assignments.items():
        item = load_calculation(context, spec, label=label)
        if not item.composition:
            raise SpecError(f"{label}：缺少结构，无法确定成分")
        loaded.append(item)

    phase_entries = [
        PhaseEntry(
            label=label,
            composition=item.composition,
            energy_ev=item.energy_ev,
            source=f"{item.kind}:{item.run_id or item.spec}",
        )
        for label, item in zip(assignments, loaded, strict=True)
    ]
    result = phase_hull(phase_entries, target=target)
    diagnostics = list(result.diagnostics)

    table = Table(title="相图凸包")
    for column in ("相", "E/atom (eV)", "E_f/atom (eV)", "高于凸包 (eV/atom)", "稳定", "分解"):
        table.add_column(column, overflow="fold")
    for hull_entry in result.entries:
        table.add_row(
            hull_entry.label,
            f"{hull_entry.energy_per_atom_ev:.6f}",
            "—"
            if hull_entry.formation_energy_per_atom_ev is None
            else f"{hull_entry.formation_energy_per_atom_ev:+.4f}",
            "—"
            if hull_entry.energy_above_hull_ev_per_atom is None
            else f"{hull_entry.energy_above_hull_ev_per_atom:.4f}",
            "是" if hull_entry.is_stable else "否",
            ", ".join(f"{name}×{amount:.3f}" for name, amount in hull_entry.decomposition.items())
            or "—",
        )
    if result.target:
        table.add_row(
            "目标",
            result.target,
            f"高于凸包 {result.target_energy_above_hull_ev_per_atom or 0.0:.4f} eV/atom",
            "",
            "",
            "",
        )
    mu_table: Table | None = None
    if result.mu_bounds_ev_per_atom:
        mu_table = Table(title=f"化学势窗口（{result.target} 稳定存在时，eV/atom）")
        for column in ("元素", "下界", "上界"):
            mu_table.add_column(column)
        for element, (low, high) in sorted(result.mu_bounds_ev_per_atom.items()):
            mu_table.add_row(element, f"{low:.4f}", f"{high:.4f}")
    for message in diagnostics:
        table.add_row("诊断", message)

    table_for_emit: Table | None = table
    if mu_table is not None and not json_output:
        console.print(table)
        console.print(mu_table)
        table_for_emit = None

    payload = {
        "schema": STABILITY_SCHEMA,
        "kind": "hull",
        "result": result.model_dump(mode="json"),
        "diagnostics": diagnostics,
        "inputs": [_describe_input(item) for item in loaded],
    }
    if plot_path:
        from assayer.analysis.plots import plot_formation_hull

        written = plot_formation_hull(result.entries, target, plot_path, title="形成能凸包")
        payload["plot"] = str(written)
        if not json_output:
            console.print(f"凸包图已写入 [cyan]{written}[/cyan]")
    _emit(console, payload, json_output=json_output, out=out, table=table_for_emit)
    _audit(
        context,
        "stability_hull",
        payload,
        console=Console(stderr=True) if json_output else console,
    )
    return 0


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def _signature_of(loaded: LoadedCalculation) -> CalculationSignature:
    return loaded.signature or CalculationSignature(label=loaded.label or loaded.spec)


def _describe_input(loaded: LoadedCalculation) -> dict[str, Any]:
    return {
        "label": loaded.label,
        "spec": loaded.spec,
        "kind": loaded.kind,
        "run_id": loaded.run_id,
        "step_id": loaded.step_id,
        "energy_ev": loaded.energy_ev,
        "composition": loaded.composition,
        "n_atoms": loaded.n_atoms,
    }


def _audit(context: AppContext, action: str, payload: dict[str, Any], *, console: Console) -> None:
    """把结论落审计（谁在什么时候按哪些输入得到了什么数）。

    结论本身不写结果库（它不是"一次计算的解析结果"），但**必须可追溯**：
    论文里的形成能通常是几个月后用另一个人重跑这个命令复现的。

    审计写失败**不改变退出码**（结论已经算出来了），但必须**可见**：向 ``console``
    打一条黄色告警（含 action 名与异常类型/原文），不再整段 ``except: pass`` 静默吞掉。
    """
    try:
        summarized = {
            "schema": payload.get("schema"),
            "kind": payload.get("kind"),
            "inputs": payload.get("inputs"),
            "result": payload.get("result")
            or {
                "defects": payload.get("defects"),
                "transition_levels": payload.get("transition_levels"),
            },
            "diagnostics": payload.get("diagnostics"),
        }
        context.store.append_audit(action, summarized)
    except Exception as exc:  # 审计失败不该让结论丢失，但也不该无声
        console.print(
            f"[yellow]审计告警[/yellow]：{action} 的结论已算出，但写入审计失败"
            f"（{type(exc).__name__}: {exc}）；复现记录缺这一条，退出码不变。"
        )


__all__ = [
    "STABILITY_SCHEMA",
    "LoadedCalculation",
    "Spec",
    "SpecError",
    "load_calculation",
    "parse_spec",
    "run_stability_defect",
    "run_stability_formation",
    "run_stability_hull",
    "run_stability_surface",
]
