"""``assayer elastic`` —— 力学（弹性常数）：C_ij、Voigt-Reuss-Hill 模量、Born 判据。

**为什么是独立命令**：弹性常数不是一次作业里"读出来的一个数"，而是 VASP 用
``IBRION=6`` 在 6 个独立形变方向上做有限差分得到的 **6×6 张量**，再由它派生
多晶模量（B/G/E/ν）与力学稳定性判据。``fetch`` 只负责把 OUTCAR 拉回来，
张量怎么读、对称化要不要做、判据按哪个晶系判定，都是这里的责任。

数据来源分工（谁权威就信谁）：

* **张量**：``outputs/OUTCAR`` 里的 ``TOTAL ELASTIC MODULI`` 块（VASP 6 还会印
  ``SYMMETRIZED`` 与离子贡献分解）。**不从结果库读**——结果库存的是"能量/带隙"
  这类标量，张量属于 ``properties``，而"这块 OUTCAR 到底完整不完整"只有解析一遍
  才知道（半截矩阵比没有矩阵更危险，见 :mod:`assayer.engines.vasp.elastic`）。
* **结构与晶系**：``outputs/CONTCAR``（决定用立方/六方/四方/正交哪套 Born 判据）。
* **口径指纹**：OUTCAR 回显的 ENCUT/GGA/ISMEAR/ISPIN/NELECT——"实际用了什么"
  比"我们以为发过去了什么"可靠。
* **参考态残余应力**：OUTCAR 里**第一处** ``external pressure``（那是未形变的
  参考胞，最后一处属于最后一个形变点）。

退出码：``0`` = 稳定；``3`` = 力学不稳定（这是**结论**，不是程序错误）；
``2`` = 拒绝判定（作业没正常结束/张量不完整）。
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from assayer.analysis.elastic import (
    ElasticAnalysis,
    MechanicalStability,
    elastic_analysis,
    mechanical_stability,
    symmetrized_matrix,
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
from assayer.engines.vasp.elastic import (
    TENSOR_LABELS,
    ElasticModuli,
    ElasticModuliError,
    parse_elastic_moduli,
)
from assayer.engines.vasp.parser import parse_outcar

ELASTIC_SCHEMA = "assayer.elastic/1"

#: 力学不稳定的退出码（结论性质，与"程序出错"区分开）
EXIT_UNSTABLE = 3

#: ``external pressure`` 超过这个值（kB）就认为参考态没弛豫好。
#: 1 kB = 0.1 GPa；0.5 GPa 的残余静水压会让 C_ij 带约 1 GPa 量级的系统偏差。
RESIDUAL_PRESSURE_WARN_KB = 5.0


def _select_matrix(moduli: ElasticModuli, *, prefer: str) -> tuple[Any, list[str]]:
    """挑出用于分析的矩阵：优先 ``TOTAL``（最终结构的总模量）。

    VASP 6 也印 ``SYMMETRIZED``，但它是**同一张量**的对称化版本；
    如果我们直接用对称化版本，就看不出 VASP 自己打印的矩阵有多不对称——
    而不对称度是"差分噪声有多大"的现成指标。所以默认用 TOTAL，
    只有在 TOTAL 缺失时才退回到 SYMMETRIZED，并明确记一条诊断。
    """
    notes: list[str] = []
    if prefer == "symmetrized":
        matrix = moduli.symmetrized_gpa or moduli.total_gpa
        if matrix is None:
            raise SpecError("OUTCAR 里既没有 SYMMETRIZED 也没有 TOTAL 弹性模量块")
        if moduli.total_gpa is not None:
            notes.append("按 --source symmetrized：用 VASP 对称化后的张量（不是原始差分结果）")
        return matrix, notes
    if moduli.total_gpa is not None:
        if moduli.symmetrized_gpa is not None:
            notes.append("OUTCAR 同时有 SYMMETRIZED 块：默认仍用 TOTAL，自己对称化以便量化不对称度")
        return moduli.total_gpa, notes
    if moduli.symmetrized_gpa is not None:
        notes.append("OUTCAR 只有 SYMMETRIZED 块（没有 TOTAL）：用它，但缺少原始差分张量")
        return moduli.symmetrized_gpa, notes
    raise SpecError("OUTCAR 里没有可用的弹性模量块（既无 TOTAL 也无 SYMMETRIZED）")


def _verification(text: str, facts: dict[str, Any]) -> tuple[bool, str, list[str]]:
    """判断"这份 OUTCAR 能不能拿来出结论"。

    三个必须同时成立：

    1. 没有致命错误标记（``ZBRENT``/``EDDDAV`` 之类）；
    2. 作业**正常结束**（``General timing and accounting`` 是 VASP 收尾的标志）；
    3. ``IBRION=6`` 的作业里 OUTCAR **没有** ``reached required accuracy`` 是正常的
       （它做的是有限差分，不是结构弛豫），所以这里**不能**用弛豫的收敛标记判定，
       否则一个算完的弹性作业会被判成失败。
    """
    diagnostics: list[str] = []
    markers = facts.get("failure_markers") or ()
    if markers:
        return False, f"OUTCAR 出现致命错误标记：{list(markers)}", diagnostics
    if "General timing and accounting" not in text:
        return (
            False,
            "OUTCAR 没有正常收尾（缺 'General timing and accounting'）：作业可能被中断",
            (diagnostics),
        )
    if not facts.get("accuracy_marker"):
        diagnostics.append(
            "IBRION=6 的作业不会写 'reached required accuracy'（那是结构弛豫的标记）；"
            "本命令改用'OUTCAR 正常收尾 + 张量块完整'作为完成判据"
        )
    return True, "OUTCAR 正常收尾且张量块完整", diagnostics


def _residual_pressure_kbar(text: str) -> float | None:
    """参考胞的残余静水压（OUTCAR 里**第一处** ``external pressure``，单位 kB）。

    为什么取第一处：``IBRION=6`` 会为每个形变点各印一个应力块，最后一处属于
    **最后一个形变结构**而不是零应力参考胞；把它的残余应力当成参考态质量，
    会把"形变后的应力"误读成"弛豫没做好"。
    """
    import re

    pattern = re.compile(
        r"external\s+pressure\s*=\s*(?P<value>[-+]?\d+(?:\.\d*)?(?:[EeDd][-+]?\d+)?)\s*kB",
        re.IGNORECASE,
    )
    match = pattern.search(text)
    if match is None:
        return None
    return float(match.group("value").replace("D", "E").replace("d", "e"))


def _asymmetry_gpa(cij: Any) -> float:
    """``max|C_ij − C_ji|``：VASP 不做对称化，这个数是"差分噪声有多大"的现成指标。"""
    return max(abs(float(cij[i][j]) - float(cij[j][i])) for i in range(6) for j in range(i + 1, 6))


def _cip_table(cij: Any) -> Table:
    """C_ij 的 6×6 表格（行=方向，列=方向，单位 GPa）。"""
    table = Table(title="弹性常数 C_ij（GPa，Voigt 顺序 XX YY ZZ XY YZ ZX）", show_header=True)
    table.add_column("", justify="left")
    for label in TENSOR_LABELS:
        table.add_column(label, justify="right")
    for row_label, row in zip(TENSOR_LABELS, cij, strict=True):
        table.add_row(row_label, *(f"{float(value):+.2f}" for value in row))
    return table


def _moduli_table(analysis: ElasticAnalysis) -> Table:
    """派生模量表：Voigt/Reuss/Hill 三个口径都列出来（差值就是各向异性的大小）。"""
    iso = analysis.isotropic
    table = Table(title="多晶模量（Voigt-Reuss-Hill 平均）", show_header=True)
    table.add_column("量", justify="left")
    table.add_column("值", justify="right")
    table.add_column("说明", justify="left")
    table.add_row(
        "B_V / B_R / B_H",
        f"{iso.bulk_voigt:.2f} / {iso.bulk_reuss:.2f} / {iso.bulk_hill:.2f}",
        "体积模量（GPa）",
    )
    table.add_row(
        "G_V / G_R / G_H",
        f"{iso.shear_voigt:.2f} / {iso.shear_reuss:.2f} / {iso.shear_hill:.2f}",
        "剪切模量（GPa）",
    )
    table.add_row("E_H", f"{iso.youngs_modulus_hill:.2f}", "杨氏模量（GPa）")
    table.add_row("ν_H", f"{iso.poisson_ratio_hill:.4f}", "泊松比")
    table.add_row("B/G", f"{1.0 / iso.pugh_ratio:.3f}", "Pugh 比 B/G（>1.75 韧性、<1.75 脆性）")
    table.add_row("G/B", f"{iso.pugh_ratio:.3f}", "同一判据的倒数口径（≈0.57 是韧脆经验分界）")
    table.add_row("A^U", f"{iso.universal_anisotropy:.4f}", "普适各向异性（0 = 完全各向同性）")
    table.add_row(
        "E_min / E_max",
        f"{analysis.youngs_modulus_min:.2f} / {analysis.youngs_modulus_max:.2f}",
        f"方向杨氏模量极值（GPa），比值 {analysis.youngs_modulus_anisotropy_ratio:.3f}",
    )
    table.add_row(
        "max|C_ij−C_ji|", f"{iso.maximum_asymmetry_gpa:.3f}", "VASP 原始张量的不对称度（GPa）"
    )
    return table


def _stability_table(stability: MechanicalStability) -> Table | None:
    """Born 判据表；没有命名判据时返回 ``None``（由调用方改打特征值）。"""
    if not stability.criteria:
        return None
    table = Table(title=f"力学稳定性判据（{stability.crystal_system}）", show_header=True)
    table.add_column("判据", justify="left")
    table.add_column("值", justify="right")
    table.add_column("阈值", justify="right")
    table.add_column("结论", justify="center")
    for criterion in stability.criteria:
        table.add_row(
            criterion.name,
            f"{criterion.value:+.4g}",
            f"{criterion.threshold:+.4g}",
            "[green]通过[/green]" if criterion.passed else "[red]不满足[/red]",
        )
    return table


def _candidate_step_dirs(run_dir: Path) -> list[Path]:
    """一次 run 里所有"有 OUTCAR"的作业目录（按名字排序，保证可复现）。"""
    return sorted(
        directory
        for directory in run_dir.iterdir()
        if directory.is_dir() and (directory / "outputs" / "OUTCAR").is_file()
    )


def _resolve_elastic_dir(context: AppContext, spec: str) -> tuple[Path, Spec]:
    """把 SPEC 解析成"装着弹性张量的那个目录"。

    **为什么不走结果库**：结果库只收"三源判定收敛"的结果，而 ``IBRION=6`` 的作业
    结构上**不会**写 ``reached required accuracy``（那是结构弛豫的标记）——
    它的"算完了"体现为 OUTCAR 正常收尾 + 张量块完整。拿结果库当唯一入口，
    一个算完的弹性作业会被当成"没有结果"。所以这里的判据是**产物本身**：
    扫该 run 的作业目录，找 OUTCAR 里真有 ``TOTAL/SYMMETRIZED ELASTIC MODULI``
    的那一个；``@step`` 后缀仍然优先（多作业 run 里显式指定）。
    """
    parsed = parse_spec(spec)
    if parsed.kind == "dir":
        if parsed.path is None:  # pragma: no cover - parse_spec 已保证
            raise SpecError(f"{spec}：dir: 后面没有路径")
        return parsed.path, parsed
    if parsed.kind == "value":
        raise SpecError(f"{spec}：弹性常数需要 OUTCAR 产物，不能只给一个数")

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

    with_tensor: list[Path] = []
    for directory in candidates:
        try:
            moduli = parse_elastic_moduli(read_text(directory / "outputs" / "OUTCAR"))
        except ElasticModuliError as exc:
            raise SpecError(f"{directory}：弹性模量块读不了：{exc}") from exc
        if moduli is not None:
            with_tensor.append(directory)
    if not with_tensor:
        raise SpecError(
            f"{spec}：该 run 里没有任何作业的 OUTCAR 含弹性模量块——"
            "这个 run 没用 IBRION=6 算过（或没跑到有限差分那一步）"
        )
    if len(with_tensor) > 1:
        names = [directory.name for directory in with_tensor]
        raise SpecError(
            f"{spec}：有 {len(with_tensor)} 个作业都含弹性模量块（{names}）："
            f"请写成 run:{parsed.run_id}@<step>"
        )
    return with_tensor[0] / "outputs", parsed


def run_elastic(
    context: AppContext,
    *,
    console: Console,
    spec: str,
    json_output: bool = False,
    out: str | None = None,
    plot: str | None = None,
    crystal_system: str | None = None,
    source: str = "total",
    residual_pressure_max_kb: float = RESIDUAL_PRESSURE_WARN_KB,
) -> int:
    """读一份 OUTCAR 的弹性张量并给出模量、稳定性与（可选）方向杨氏模量图。"""
    outputs_dir, parsed = _resolve_elastic_dir(context, spec)
    outcar_path = outputs_dir / "OUTCAR"
    text = read_text(outcar_path)
    if not text.strip():
        raise SpecError(f"{outputs_dir} 里没有 OUTCAR（或为空）；先 `assayer fetch`")

    try:
        moduli = parse_elastic_moduli(text)
    except ElasticModuliError as exc:
        raise SpecError(f"{outcar_path} 的弹性模量块读不了：{exc}") from exc
    if moduli is None:
        raise SpecError(
            f"{outcar_path} 里没有弹性模量块：这个作业不是用 IBRION=6 算的（或者没跑到"
            "有限差分那一步）。请用 mechanical 类型（elastic_tensor 配方）重算"
        )

    matrix, notes = _select_matrix(moduli, prefer=source)
    facts = parse_outcar(text)
    complete, reason, verification_notes = _verification(text, facts)
    notes.extend(verification_notes)

    structure = structure_from_outputs(outputs_dir, prefer=("POSCAR", "CONTCAR"))
    if structure is None:
        notes.append("找不到 POSCAR/CONTCAR：晶系只能从张量的稀疏模式推断（可能误判）")

    # 稳定性**先判**：C 非正定 ⇒ 柔度矩阵不存在 ⇒ B/G/E 与方向杨氏模量都没有定义。
    # ``elastic_analysis`` 对这种输入会抛 ``ValueError``（它拒绝给出无意义的模量），
    # 所以这里不能"先算分析再看结论"——那样不稳定相会被当成程序出错。
    stability = mechanical_stability(matrix, crystal_system=crystal_system, structure=structure)
    # 表格里打对称化后的矩阵（与判据/模量用的是同一份数），但**分析仍收原始张量**：
    # 不对称度是"差分噪声有多大"的现成证据，先自己对称化再喂进去就把它抹掉了。
    symmetrized = symmetrized_matrix(matrix)
    analysis = (
        elastic_analysis(matrix, crystal_system=crystal_system, structure=structure)
        if stability.stable
        else None
    )

    pressure = _residual_pressure_kbar(text)
    if pressure is not None and abs(pressure) > residual_pressure_max_kb:
        notes.append(
            f"参考胞残余静水压 {pressure:.2f} kB（{pressure * 0.1:.2f} GPa）超过 "
            f"{residual_pressure_max_kb:.1f} kB：C_ij 会带系统偏差，先把零应力参考态弛豫好"
        )
    elif pressure is None:
        notes.append("OUTCAR 里没找到 'external pressure'：无法核对零应力参考态")
    if not stability.stable:
        notes.append(
            "C 不是正定矩阵 ⇒ 柔度（以及 B/G/E、方向杨氏模量）在数学上不存在："
            "这不是「算不出来」，而是「该相不稳」的直接表现"
        )

    notes.extend(stability.notes)
    if analysis is not None:
        notes.extend(analysis.notes)
    # 去重但保序：分析模块里"不对称度"这类事实会被多个子步骤各记一条，
    # 报告里重复三遍只会让人以为出了三件事。
    notes = list(dict.fromkeys(notes))
    if not stability.agrees_with_eigenvalues:
        notes.append(
            "命名判据与特征值判据结论不一致：说明有判据处在数值容差边缘，不要只看其中一个结论"
        )

    n_atoms = None
    composition: dict[str, float] = {}
    if structure is not None:
        composition = composition_of(structure)
        n_atoms = sum(composition.values())

    payload: dict[str, Any] = {
        "schema": ELASTIC_SCHEMA,
        "input": {
            "spec": spec,
            "run_id": parsed.run_id,
            "step_id": parsed.step,
            "outputs_dir": str(outputs_dir),
            "blocks": sorted(moduli.blocks),
            "unit_in_outcar": moduli.unit,
            "crystal_system": stability.crystal_system,
            "composition": composition,
            "n_atoms": n_atoms,
        },
        "cij_gpa": [list(row) for row in symmetrized],
        "compliance_gpa_inv": (
            [list(row) for row in analysis.compliance_gpa_inv] if analysis is not None else None
        ),
        "isotropic": analysis.isotropic.model_dump(mode="json") if analysis is not None else None,
        "stability": stability.model_dump(mode="json"),
        "youngs_modulus": (
            {
                "min": analysis.youngs_modulus_min,
                "max": analysis.youngs_modulus_max,
                "anisotropy_ratio": analysis.youngs_modulus_anisotropy_ratio,
            }
            if analysis is not None
            else None
        ),
        "verification": {
            "converged": complete,
            "reason": reason,
            "residual_pressure_kbar": pressure,
            "asymmetry_gpa": _asymmetry_gpa(matrix),
            "outcar_echo": {
                key: facts.get(key)
                for key in ("encut_ev", "gga", "ismear", "sigma", "ispin", "nelect")
            },
        },
        "notes": notes,
    }

    console.print(
        f"[bold]弹性常数[/bold] {spec} → {outputs_dir}\n"
        f"晶系 [cyan]{stability.crystal_system}[/cyan]"
        + (f"，{int(n_atoms)} 个原子" if n_atoms else "")
        + f"，块 {sorted(moduli.blocks)}，原始单位 {moduli.unit}"
    )
    console.print(_cip_table(symmetrized))
    if analysis is not None:
        console.print(_moduli_table(analysis))
    stability_table = _stability_table(stability)
    if stability_table is not None:
        console.print(stability_table)
    else:
        console.print(
            f"[yellow]{stability.crystal_system} 没有紧凑的命名 Born 判据，改用特征值判据[/yellow]"
        )
    eigenvalues = ", ".join(f"{value:+.3f}" for value in stability.eigenvalues)
    verdict = (
        "[bold green]力学稳定[/bold green]"
        if stability.stable
        else "[bold red]力学不稳定[/bold red]（该相在 0 K 下会自发畸变，对应虚频声子）"
    )
    console.print(f"特征值（升序，GPa）: {eigenvalues} → {verdict}")
    for note in notes:
        console.print(f"[yellow]·[/yellow] {note}")

    if plot and analysis is not None:
        from assayer.analysis.plots import plot_young_modulus

        target = plot_young_modulus(
            analysis,
            plot,
            title=f"{parsed.run_id or outputs_dir.name} 方向杨氏模量（GPa）",
        )
        console.print(f"图已写入 [cyan]{target}[/cyan]")
        payload["plot"] = str(target)
    elif plot:
        console.print("[yellow]跳过出图：C 非正定，方向杨氏模量没有定义[/yellow]")

    emit_conclusion(console, payload, json_output=json_output, out=out)

    with contextlib.suppress(Exception):  # pragma: no cover - 审计失败不该让结论丢失
        context.store.append_audit(
            "elastic",
            {
                "spec": spec,
                "run_id": parsed.run_id,
                "step_id": parsed.step,
                "crystal_system": stability.crystal_system,
                "stable": stability.stable,
                "bulk_hill": analysis.isotropic.bulk_hill if analysis is not None else None,
                "shear_hill": analysis.isotropic.shear_hill if analysis is not None else None,
            },
        )

    if not complete:
        console.print(f"[red]拒绝判定：{reason}[/red]")
        return 2
    return 0 if stability.stable else EXIT_UNSTABLE


__all__ = ["ELASTIC_SCHEMA", "EXIT_UNSTABLE", "run_elastic"]
