"""``assayer adsorption`` 与 ``assayer neb`` —— 吸附能与 NEB 过渡态（P3-08）。

两条验收（任务清单 §6 P3-08）：**吸附能 / NEB 过渡态输出**。两个命令各管一条：

* ``adsorption``：三个总能量（清洁板层、吸附构型、气相参考）相减。**不做弛豫**——
  能量来自已有的 OUTCAR，这是后处理命令。
* ``neb``：两种模式。给了 ``--from/--to`` 就**写**一个可提交的 NEB 目录（IDPP 插值
  出镜像几何）；给了 ``SPEC`` 就**读**一个跑完的 NEB 目录并判活化能。

## 这个命令不肯做的事

* **不替人补参考态**：气相参考必须自己给（O₂ 的 GGA 结合能误差 0.5–1 eV 是物理事实，
  不是这里能修的）。给了多个参考就把多个吸附能并排列出来——这正是"参考态选错"被看见的地方。
* **不把弛豫没收敛的能量当结论**：结构弛豫类作业（``IBRION=1/2/3``）必须有
  ``reached required accuracy``，否则吸附能是"跑到一半"的差值。
* **不把 NEB 的"没算完"当未收敛**：原生 NEB 用阻尼动力学，本来就没有收敛标记、
  也不会自己停；判据是**力**（``--force-limit``，默认 0.05 eV/Å），
  端点用 VASP 的收敛标记，中间镜像用力。
* **不同镜像数绝不混成一条曲线**：多套镜像数各算一条、活化能极差单列（门限 0.05 eV）。

退出码：``0`` = 正常；``2`` = 拒绝判定（缺项 / 弛豫未收敛 / 设置不一致 / 力超限）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

from assayer.analysis.catalysis import (
    compare,
    idpp_images,
    linear_images,
    linear_residuals,
    minimum_pair_distance,
    path_positions,
)
from assayer.cli.context import AppContext
from assayer.cli.report import emit_conclusion
from assayer.cli.spec import SpecError
from assayer.engines.vasp.neb import (
    ImageOutput,
    NebFormatError,
    image_directories,
    read_geometry,
    read_neb_directory,
    read_neb_incar,
    write_neb_inputs,
)
from assayer.models.catalysis import (
    DEFAULT_SPRING,
    NEB_FORCE_LIMIT,
    AdsorptionEnergy,
    AdsorptionResult,
    EnergyReference,
    NebPath,
    ReferenceKind,
)

#: 吸附能结论的 schema
ADSORPTION_SCHEMA = "assayer.adsorption/1"

#: NEB 结论的 schema
NEB_SCHEMA = "assayer.neb/1"

#: 拒绝判定的退出码
EXIT_REFUSE = 2

#: 吸附能三项之间**必须一致**的 INCAR 标签。ENCUT/EDIFF 决定基组与 SCF 精度，
#: IVDW 决定色散——这三项不一致时，能量差里混着设置差，不是物理。
STRICT_TAGS = ("PREC", "ENCUT", "EDIFF", "IVDW")

#: 允许不同、但要提示的标签（气相参考天然自旋极化、k 网格也不同）。
LOOSE_TAGS = ("ISMEAR", "SIGMA")

#: 实测的 O₂ 每原子结合能（实验值，eV/atom）：½×5.12 eV 的分子结合能。
O2_EXPERIMENT_PER_ATOM = -2.56

#: 写 NEB 输入时的默认 INCAR（原生 NEB，实测可跑的设置）。
NEB_DEFAULTS: dict[str, object] = {
    "PREC": "Accurate",
    "ENCUT": 400,
    "EDIFF": 1e-5,
    "NELM": 200,
    "IBRION": 3,
    "POTIM": 0.2,
    "SPRING": DEFAULT_SPRING,
    "ISMEAR": 1,
    "SIGMA": 0.1,
    "ISYM": 0,
    "LWAVE": False,
    "LCHARG": False,
    # NCORE 要能整除"每个镜像分到的秩数"（IMAGES=3、np=30 → 每个镜像 10 秩，NCORE=2 正好）
    "NCORE": 2,
}

#: 写 NEB 输入时的默认 k 网格（必须与端点弛豫一致，否则端点与路径不在同一个离散化上）
KPOINTS_MESH = "4 4 1"


# --------------------------------------------------------------------------- 读作业


@dataclass
class _Run:
    """一个作业目录里"吸附能要用的那几样"。"""

    label: str
    directory: Path
    energy: float
    tags: dict[str, str]
    symbols: list[str]
    lattice: np.ndarray
    converged: bool
    steps: int

    @property
    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for symbol in self.symbols:
            counts[symbol] = counts.get(symbol, 0) + 1
        return counts


def _read_outcar_energy(directory: Path) -> tuple[float, bool, int]:
    path = directory / "OUTCAR"
    if not path.is_file():
        raise SpecError(f"{directory}：没有 OUTCAR")
    text = path.read_text(encoding="utf-8", errors="replace")
    if "General timing and accounting" not in text:
        raise SpecError(
            f"{directory}：OUTCAR 没有正常收尾（缺 'General timing and accounting'）："
            "这个作业可能还在跑或被杀掉了"
        )
    # VASP 的行是 ``free  energy   TOTEN  =   -56.96306126 eV``：等号后面带单位，
    # 直接 float() 会把 "eV" 一起吃进去（第一次就是这么崩的）
    energies = [
        float(line.split("=")[-1].split()[0])
        for line in text.splitlines()
        if "free  energy   TOTEN" in line
    ]
    if not energies:
        raise SpecError(f"{directory}：OUTCAR 里没有 'free  energy   TOTEN'")
    converged = "reached required accuracy" in text
    return float(energies[-1]), converged, len(energies)


def _read_incar_tags(directory: Path) -> dict[str, str]:
    from assayer.engines.vasp.neb import parse_incar_tags

    path = directory / "INCAR"
    if not path.is_file():
        return {}
    return parse_incar_tags(path.read_text(encoding="utf-8", errors="replace"))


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
    if (path / "OUTCAR").is_file():
        return path
    outputs = path / "outputs"
    if (outputs / "OUTCAR").is_file():
        return outputs
    raise SpecError(f"{role}：{path} 里没有 OUTCAR（先 `assayer fetch`）")


def _load_run(context: AppContext, spec: str, *, role: str) -> _Run:
    directory = _resolve_directory(context, spec, role=role)
    energy, converged, steps = _read_outcar_energy(directory)
    poscar = directory / "CONTCAR"
    if not poscar.is_file() or poscar.stat().st_size < 8:
        poscar = directory / "POSCAR"
    if not poscar.is_file():
        raise SpecError(f"{directory}：既没有 CONTCAR 也没有 POSCAR")
    lattice, symbols, _ = read_geometry(poscar)
    return _Run(
        label=Path(spec.strip().removeprefix("dir:").removeprefix("run:")).name or role,
        directory=directory,
        energy=energy,
        tags=_read_incar_tags(directory),
        symbols=symbols,
        lattice=lattice,
        converged=converged,
        steps=steps,
    )


def _relaxation_refusal(run: _Run) -> str | None:
    """结构弛豫类作业必须有 VASP 的收敛标记。"""
    ibrion = run.tags.get("IBRION", "-1").strip()
    try:
        value = int(ibrion)
    except ValueError:
        value = -1
    if value in {1, 2, 3} and not run.converged:
        return (
            f"{run.label}：IBRION={value} 但 OUTCAR 里没有 'reached required accuracy'"
            f"（跑了 {run.steps} 个离子步）：结构没弛豫到收敛，吸附能不成立"
        )
    return None


def _reference_ratio(
    difference: dict[str, int], reference: dict[str, int]
) -> tuple[float | None, str | None]:
    """吸附质的元素组成与参考态是否成固定比例。

    返回 ``(比例, 拒绝理由)``。比例 = 每种元素"多出来的原子数 / 参考里的原子数"，
    所有元素必须给出同一个比例（O₂ 参考配单个 O 吸附 → 0.5；CO 参考配只有 O 的
    吸附质 → 一个元素 1、另一个 0，判不一致）。
    """
    if not reference:
        return None, "参考态里没有原子"
    ratios: list[float] = []
    for element, count in reference.items():
        if count <= 0:
            continue
        ratios.append(difference.get(element, 0) / count)
    extra = sorted(set(difference) - set(reference))
    if extra:
        return None, (f"吸附质里有参考态没有的元素 {extra}——这份参考态配不上这个吸附质")
    if not ratios:
        return None, "参考态没有可比的元素"
    if max(ratios) - min(ratios) > 1e-6:
        return None, (
            "吸附质的元素比例与参考态不一致："
            + "、".join(
                f"{element} {difference.get(element, 0)}/{count}"
                for element, count in reference.items()
            )
        )
    return ratios[0], None


# --------------------------------------------------------------------------- 吸附能


def run_adsorption(
    context: AppContext,
    *,
    console: Console,
    slab: str,
    total: str,
    references: list[str] | None = None,
    n_adsorbates: int = 1,
    correction: float = 0.0,
    json_output: bool = False,
    out: str | None = None,
) -> int:
    if not references:
        raise SpecError("至少给一个气相参考：`--reference 标签=目录`（可重复给多个）")
    if n_adsorbates < 1:
        raise SpecError(f"--n-adsorbates 必须 ≥1，得到 {n_adsorbates}")

    slab_run = _load_run(context, slab, role="板层")
    total_run = _load_run(context, total, role="吸附构型")
    ref_runs: list[tuple[str, _Run, ReferenceKind]] = []
    for item in references:
        if "=" not in item:
            raise SpecError(f"--reference 要写成 标签=目录，得到 {item!r}")
        label, path = item.split("=", 1)
        run = _load_run(context, path, role=f"参考态 {label}")
        kind = ReferenceKind.ATOM if len(run.symbols) == 1 else ReferenceKind.MOLECULE
        ref_runs.append((label.strip(), run, kind))

    refusals: list[str] = []
    notes: list[str] = []

    for run in (slab_run, total_run):
        refusal = _relaxation_refusal(run)
        if refusal:
            refusals.append(refusal)

    # ── 设置一致性：三项必须同基组、同色散、同 SCF 精度 ──
    # 没有 INCAR 就没法核对——按"缺证据就拒绝判定"处理，不能因为读不到而默认一致
    for run in (slab_run, total_run, *(item[1] for item in ref_runs)):
        if not run.tags:
            refusals.append(
                f"{run.label}：目录里没有 INCAR，无法核对 ENCUT/EDIFF/IVDW 是否与其余项一致"
                "（缺证据就不判定）"
            )
    for name in STRICT_TAGS:
        values = {
            slab_run.label: slab_run.tags.get(name),
            total_run.label: total_run.tags.get(name),
        }
        distinct = {value for value in values.values() if value is not None}
        if len(distinct) > 1:
            refusals.append(
                f"板层与吸附构型的 {name} 不一致（{values}）：三项必须同基组/同色散，"
                "否则差值里混着设置差"
            )
    for name in LOOSE_TAGS:
        values = {
            slab_run.label: slab_run.tags.get(name),
            total_run.label: total_run.tags.get(name),
        }
        distinct = {value for value in values.values() if value is not None}
        if len(distinct) > 1:
            notes.append(
                f"板层与吸附构型的 {name} 不同（{values}）：金属板层用 ISMEAR=1/-5 均可，但要固定一种"
            )

    # ── 原子数守恒：多出来的原子必须就是吸附质 ──
    slab_counts = slab_run.counts
    total_counts = total_run.counts
    difference = {
        element: total_counts.get(element, 0) - slab_counts.get(element, 0)
        for element in set(slab_counts) | set(total_counts)
    }
    difference = {element: count for element, count in difference.items() if count != 0}
    missing = [element for element, count in difference.items() if count < 0]
    if missing:
        refusals.append(
            f"吸附构型比板层少了 {missing} 个原子：两个目录不是同一个体系（或 CONTCAR 读错了）"
        )
    if not difference:
        refusals.append("吸附构型与板层的元素组成完全相同：那不是一个吸附体系")

    # ── 每个参考态一个吸附能 ──
    points: list[AdsorptionEnergy] = []
    for label, run, kind in ref_runs:
        reference = EnergyReference(
            label=label,
            energy=run.energy,
            kind=kind,
            n_atoms=len(run.symbols),
            multiplicity=int(run.tags["ISPIN"]) if run.tags.get("ISPIN", "").isdigit() else None,
            directory=str(run.directory),
        )
        ratio, reason = _reference_ratio(difference, run.counts)
        if reason:
            refusals.append(f"参考态 {label}：{reason}")
            continue
        assert ratio is not None
        ads_atoms = len(total_run.symbols) - len(slab_run.symbols)
        # 比例核过之后，吸附质原子数由"异于板层的原子"决定
        points.append(
            AdsorptionEnergy(
                label=f"{label} 参考",
                energy_slab=slab_run.energy,
                energy_total=total_run.energy,
                reference=reference,
                n_adsorbates=n_adsorbates,
                ads_atoms=max(ads_atoms, 1),
                correction=correction,
                slab_atoms=len(slab_run.symbols),
                total_atoms=len(total_run.symbols),
            )
        )
        for name in ("ENCUT", "EDIFF"):
            slab_value = slab_run.tags.get(name)
            reference_value = run.tags.get(name)
            if slab_value and reference_value and slab_value != reference_value:
                refusals.append(
                    f"参考态 {label} 的 {name}={reference_value} 与板层的 {slab_value} 不同："
                    "气相参考必须与板层同 ENCUT/EDIFF"
                )

    # ── O₂ 参考态的 GGA 误差：多原子参考 vs 原子参考的每原子差 ──
    if len(ref_runs) == 2:
        per_atom = {label: run.energy / len(run.symbols) for label, run, _ in ref_runs}
        labels = sorted(per_atom)
        multi = [
            label for label in labels if len(dict(ref_runs[labels.index(label)][1].counts)) == 1
        ]
        if len(multi) == 2:
            delta = per_atom[labels[1]] - per_atom[labels[0]]
            notes.append(
                "两个参考态的每原子能量差 "
                f"{delta:+.3f} eV/atom（多原子参考 − 原子参考）：这是本泛函给出的"
                f"每原子结合能；同类实验值是 {O2_EXPERIMENT_PER_ATOM:+.2f} eV/atom（½×O₂ 的 5.12 eV），"
                "差值就是这份参考态会带进吸附能的系统误差"
            )

    result = AdsorptionResult(points=points, refusals=refusals, notes=notes)
    payload = _adsorption_payload(slab_run, total_run, ref_runs, result)
    _render_adsorption(console, slab_run, total_run, ref_runs, result)
    _render_verdict(console, refusals, notes)

    verdict = "拒绝判定" if refusals else "正常"
    console.print(
        f"[bold]吸附能：{verdict}[/bold]；{len(points)} 个参考态、{len(refusals)} 条拒绝理由"
    )
    emit_conclusion(console, payload, json_output=json_output, out=out)
    return EXIT_REFUSE if refusals else 0


def _adsorption_payload(
    slab_run: _Run,
    total_run: _Run,
    ref_runs: list[tuple[str, _Run, ReferenceKind]],
    result: AdsorptionResult,
) -> dict[str, Any]:
    return {
        "schema": ADSORPTION_SCHEMA,
        "runs": {
            "slab": {
                "directory": str(slab_run.directory),
                "energy": slab_run.energy,
                "atoms": len(slab_run.symbols),
                "formula": _formula(slab_run.counts),
                "converged": slab_run.converged,
                "incar": slab_run.tags,
            },
            "total": {
                "directory": str(total_run.directory),
                "energy": total_run.energy,
                "atoms": len(total_run.symbols),
                "formula": _formula(total_run.counts),
                "converged": total_run.converged,
                "incar": total_run.tags,
            },
            "references": [
                {
                    "label": label,
                    "directory": str(run.directory),
                    "energy": run.energy,
                    "n_atoms": len(run.symbols),
                    "formula": _formula(run.counts),
                    "converged": run.converged,
                }
                for label, run, _ in ref_runs
            ],
        },
        "points": [
            {
                **point.model_dump(mode="json"),
                "energy": point.energy,
                "binding_energy": point.binding_energy,
            }
            for point in result.points
        ],
        "refusals": result.refusals,
        "notes": result.notes,
    }


def _formula(counts: dict[str, int]) -> str:
    return "".join(
        f"{element}{count if count > 1 else ''}" for element, count in sorted(counts.items())
    )


def _render_verdict(console: Console, refusals: list[str], notes: list[str]) -> None:
    """把拒绝理由与提示打出来（只报"几条拒绝理由"是没法修的）。"""
    for item in refusals:
        console.print(f"[red]拒绝：{item}[/red]")
    for item in notes:
        console.print(f"[yellow]提示：{item}[/yellow]")


def _render_adsorption(
    console: Console,
    slab_run: _Run,
    total_run: _Run,
    ref_runs: list[tuple[str, _Run, ReferenceKind]],
    result: AdsorptionResult,
) -> None:
    table = Table(title="吸附能（三项相减）", header_style="bold")
    for column in ("项", "目录", "化学式", "原子数", "能量 (eV)", "弛豫收敛"):
        table.add_column(
            column, justify="right" if column not in {"项", "目录", "化学式"} else "left"
        )
    table.add_row(
        "清洁板层",
        str(slab_run.directory),
        _formula(slab_run.counts),
        str(len(slab_run.symbols)),
        f"{slab_run.energy:.6f}",
        "是" if slab_run.converged else "否",
    )
    table.add_row(
        "板层+吸附质",
        str(total_run.directory),
        _formula(total_run.counts),
        str(len(total_run.symbols)),
        f"{total_run.energy:.6f}",
        "是" if total_run.converged else "否",
    )
    for label, run, _ in ref_runs:
        table.add_row(
            f"参考 {label}",
            str(run.directory),
            _formula(run.counts),
            str(len(run.symbols)),
            f"{run.energy:.6f}",
            "静态" if not run.converged else "是",
        )
    console.print(table)

    if result.points:
        energies = Table(title="吸附能（每吸附质）", header_style="bold")
        for column in ("参考态", "结合能 (eV)", "吸附能 (eV)", "加修正后 (eV)"):
            energies.add_column(column, justify="right")
        for point in result.points:
            energies.add_row(
                point.reference.label,
                f"{point.binding_energy:+.4f}",
                f"{point.energy:+.4f}",
                f"{point.corrected_energy:+.4f}",
            )
        console.print(energies)


# --------------------------------------------------------------------------- NEB


def run_neb(
    context: AppContext,
    *,
    console: Console,
    spec: str | None = None,
    start: str | None = None,
    stop: str | None = None,
    images: int | None = None,
    method: str = "idpp",
    write: str | None = None,
    kpoints: str = KPOINTS_MESH,
    potcar: str | None = None,
    nsw: int = 60,
    potim: float = 0.2,
    initial: str | None = None,
    final: str | None = None,
    force_limit: float = NEB_FORCE_LIMIT,
    plot: str | None = None,
    json_output: bool = False,
    out: str | None = None,
) -> int:
    if method not in {"idpp", "linear"}:
        raise SpecError(f"--method 只能是 idpp 或 linear，得到 {method!r}")
    if force_limit <= 0:
        raise SpecError(f"--force-limit 必须为正，得到 {force_limit}")
    if start or stop or write:
        if not (start and stop and write):
            raise SpecError("写输入要同时给 --from、--to、--write")
        if images is None:
            raise SpecError("写输入要给 --images（可动镜像数）")
        return _write_path(
            console,
            start=start,
            stop=stop,
            images=images,
            method=method,
            write=write,
            kpoints=kpoints,
            potcar=potcar,
            nsw=nsw,
            potim=potim,
            force_limit=force_limit,
            json_output=json_output,
            out=out,
        )
    if not spec:
        raise SpecError("要么给 SPEC（跑完的 NEB 目录），要么给 --from/--to/--write 写输入")
    return _analyse_path(
        context,
        console,
        spec=spec,
        initial=initial,
        final=final,
        force_limit=force_limit,
        plot=plot,
        json_output=json_output,
        out=out,
    )


def _write_path(
    console: Console,
    *,
    start: str,
    stop: str,
    images: int,
    method: str,
    write: str,
    kpoints: str,
    potcar: str | None,
    nsw: int,
    potim: float,
    force_limit: float,
    json_output: bool,
    out: str | None,
) -> int:
    """从两个端点写一个可提交的 NEB 目录（镜像几何由 IDPP/线性插值给出）。"""
    if images < 1:
        raise SpecError(f"--images 必须 ≥1，得到 {images}")
    if nsw < 1:
        raise SpecError(f"--nsw 必须 ≥1，得到 {nsw}")
    if potim <= 0:
        raise SpecError(f"--potim 必须为正，得到 {potim}")
    start_path = _poscar_of(Path(start))
    stop_path = _poscar_of(Path(stop))
    lattice, symbols, fractional_start = read_geometry(start_path)
    lattice_stop, symbols_stop, fractional_stop = read_geometry(stop_path)
    if symbols_stop != symbols:
        raise SpecError(
            f"两端元素顺序不同（{symbols} vs {symbols_stop}）：NEB 要求逐原子对应，"
            "端点的 POSCAR 必须是同一体系（元素顺序也要一致）"
        )
    if not np.allclose(lattice, lattice_stop, atol=1e-6):
        raise SpecError("两端的晶格不同：NEB 的镜像必须在同一个胞里")
    # 选择性弛豫标记跟着端点走（底面固定层在整条路径上都固定）
    selective = _selective_flags(start_path)

    cartesian_start = fractional_start @ lattice
    cartesian_stop = fractional_stop @ lattice
    linear = linear_images(cartesian_start, cartesian_stop, images, lattice)
    if method == "idpp":
        intermediate, residuals = idpp_images(cartesian_start, cartesian_stop, images, lattice)
        linear_reference = linear_residuals(cartesian_start, cartesian_stop, linear, lattice)
    else:
        intermediate, residuals = (
            linear,
            linear_residuals(cartesian_start, cartesian_stop, linear, lattice),
        )
        linear_reference = residuals

    geometries: list[dict[str, object]] = []
    for index, positions in enumerate([cartesian_start, *intermediate, cartesian_stop]):
        geometries.append(
            {
                "title": f"image {index:02d}",
                "lattice": lattice,
                "symbols": symbols,
                "fractional": positions @ np.linalg.inv(lattice),
                "selective": selective,
            }
        )
    tags = dict(NEB_DEFAULTS)
    tags["IMAGES"] = images
    tags["NSW"] = nsw
    tags["POTIM"] = potim
    mesh = _kpoints_text(kpoints)
    try:
        written = write_neb_inputs(
            Path(write),
            tags=tags,
            kpoints=mesh,
            images=geometries,
            potcar=_potcar_text(potcar, start_path),
        )
    except NebFormatError as exc:
        raise SpecError(f"写 NEB 输入失败：{exc}") from exc

    distances = [minimum_pair_distance(item, lattice) for item in [*intermediate]]
    linear_distances = [minimum_pair_distance(item, lattice) for item in linear]
    payload = {
        "schema": NEB_SCHEMA,
        "mode": "write",
        "method": method,
        "images": images,
        "directory": str(Path(write)),
        "written": [str(path) for path in written],
        "endpoints": {"start": str(start_path), "stop": str(stop_path)},
        "min_pair_distance_angstrom": distances,
        "linear_min_pair_distance_angstrom": linear_distances,
        "idpp_residual_angstrom": residuals,
        "linear_residual_angstrom": linear_reference,
        "settings": {"force_limit": force_limit, "spring": tags["SPRING"]},
        "refusals": [],
        "notes": [],
    }
    _render_write(console, payload, lattice=lattice, symbols=symbols)
    emit_conclusion(console, payload, json_output=json_output, out=out)
    return 0


def _potcar_text(potcar: str | None, start_path: Path) -> str | None:
    """POTCAR 来源：``--potcar`` 显式给的文件 → 端点目录里的 POTCAR → 不写。

    **真实 POTCAR 不入库**（VASP 许可证约束，仓库只跟踪哈希索引），所以缺省是"不写"：
    写出来的目录照样可提交，POTCAR 由平台侧按清单拼装（或人自己拷）。
    """
    if potcar is not None:
        path = Path(potcar)
        if not path.is_file():
            raise SpecError(f"--potcar {path} 不存在")
        return path.read_text(encoding="utf-8", errors="replace")
    candidate = start_path.parent / "POTCAR"
    if candidate.is_file():
        return candidate.read_text(encoding="utf-8", errors="replace")
    return None


def _kpoints_text(kpoints: str) -> str:
    """``"6 6 1"`` → KPOINTS 正文；给的是文件路径就直接用那个文件。"""
    path = Path(kpoints)
    if path.is_file():
        return path.read_text(encoding="utf-8", errors="replace")
    tokens = kpoints.replace("×", " ").replace(",", " ").split()
    if len(tokens) != 3 or not all(token.isdigit() for token in tokens):
        raise SpecError(f"--kpoints 要写成 'n1 n2 n3' 或给一个 KPOINTS 文件，得到 {kpoints!r}")
    if any(int(token) < 1 for token in tokens):
        raise SpecError(f"--kpoints 的三个数必须 ≥1，得到 {kpoints!r}")
    return f"assayer neb {tokens[0]}x{tokens[1]}x{tokens[2]}\n0\nGamma\n{' '.join(tokens)}\n0 0 0\n"


def _poscar_of(directory: Path) -> Path:
    """目录 → 端点几何文件（优先 CONTCAR：弛豫后的构型才是 NEB 的端点）。"""
    if directory.is_file():
        return directory
    for name in ("CONTCAR", "POSCAR"):
        candidate = directory / name
        if candidate.is_file() and candidate.stat().st_size > 8:
            return candidate
    raise SpecError(f"{directory}：既没有 CONTCAR 也没有 POSCAR")


def _selective_flags(path: Path) -> list[list[bool]] | None:
    """读端点 POSCAR 的 Selective dynamics 标记（没有就是 None）。"""
    text = path.read_text(encoding="utf-8", errors="replace")
    if "selective" not in text.lower():
        return None
    flags: list[list[bool]] = []
    started = False
    for line in text.splitlines():
        stripped = line.strip()
        if not started:
            if stripped.lower().startswith(("direct", "cartesian")):
                started = True
            continue
        if not stripped:
            continue
        tokens = stripped.split()
        if len(tokens) < 6:
            continue
        flags.append([token.upper().startswith("T") for token in tokens[3:6]])
    return flags or None


def _render_write(
    console: Console, payload: dict[str, Any], *, lattice: np.ndarray, symbols: list[str]
) -> None:
    console.print(
        f"[bold]写出 NEB 目录[/bold]：{payload['directory']}（{payload['method']} 插值、"
        f"{payload['images']} 个可动镜像、{len(symbols)} 个原子）"
    )
    table = Table(title="镜像几何（最近原子间距越小越危险）", header_style="bold")
    for column in ("镜像", "IDPP 残差 (Å)", "线性残差 (Å)", "最近间距 (Å)", "线性最近间距 (Å)"):
        table.add_column(column, justify="right")
    for index in range(payload["images"]):
        table.add_row(
            f"{index + 1:02d}",
            f"{payload['idpp_residual_angstrom'][index]:.4f}",
            f"{payload['linear_residual_angstrom'][index]:.4f}",
            f"{payload['min_pair_distance_angstrom'][index]:.3f}",
            f"{payload['linear_min_pair_distance_angstrom'][index]:.3f}",
        )
    console.print(table)
    closest = min(payload["linear_min_pair_distance_angstrom"], default=float("inf"))
    if closest < 1.0:
        console.print(
            f"[yellow]线性插值的最短原子间距只有 {closest:.2f} Å——直接拿线性路径跑 NEB"
            "会在第一步就吃到发散力（这就是 IDPP 存在的理由）[/yellow]"
        )


def _analyse_path(
    context: AppContext,
    console: Console,
    *,
    spec: str,
    initial: str | None,
    final: str | None,
    force_limit: float,
    plot: str | None,
    json_output: bool,
    out: str | None,
) -> int:
    """读一个（或一组）跑完的 NEB 目录，判活化能。

    端点的能量**不在 NEB 目录里**：原生 NEB 固定端点、只读它们的 POSCAR，所以 00/0(N+1)
    永远没有 OUTCAR。端点的能量必须来自各自的弛豫作业——``--initial``/``--final``
    就是那两个作业目录；不给的话端点能量缺失，判据直接拒绝（不会拿中间镜像的能量顶替）。
    """
    root, candidates = _neb_directories(context, spec)
    paths: dict[int, NebPath] = {}
    problems: list[str] = []
    notes: list[str] = []
    for label, directory in candidates:
        try:
            outputs, issues = read_neb_directory(directory)
        except NebFormatError as exc:
            problems.append(f"{label}：{exc}")
            continue
        problems.extend(f"{label}：{item}" for item in issues)
        if not outputs:
            problems.append(f"{label}：一个镜像都没读到")
            continue
        outputs = _with_endpoints(
            context, label, directory, outputs, initial=initial, final=final, problems=problems
        )
        if len(outputs) < 3:
            problems.append(
                f"{label}：只凑到 {len(outputs)} 个镜像（要初态 + 至少 1 个可动镜像 + 末态）"
            )
            continue
        positions, _, lattice, _ = _geometry_positions(directory)
        if len(positions) == len(outputs):
            distances = path_positions([fractional @ lattice for fractional in positions], lattice)
        else:  # pragma: no cover - 几何与输出条数不一致时退回 0
            distances = [0.0] * len(outputs)
            problems.append(f"{label}：几何 {len(positions)} 个与 OUTCAR {len(outputs)} 个对不上")
        incar = read_neb_incar(directory)
        spring = float(incar.get("SPRING", DEFAULT_SPRING)) if incar else DEFAULT_SPRING
        try:
            path = _assemble(
                outputs, distances, spring=spring, force_limit=force_limit, label=label
            )
        except Exception as exc:
            problems.append(f"{label}：{exc}")
            continue
        paths[path.n_images] = path
    if not paths:
        # 一条路径都没凑成：把问题清单当成拒绝判定报出去（退出码 2），
        # 不要抛成"失败"——那是数据不合规，不是命令用错了。
        console.print(f"[bold]NEB：拒绝判定[/bold]（{root} 下没有可判的路径）")
        _render_verdict(console, problems, notes)
        emit_conclusion(
            console,
            {
                "schema": NEB_SCHEMA,
                "mode": "analyse",
                "root": str(root),
                "paths": {},
                "refusals": problems,
                "notes": notes,
            },
            json_output=json_output,
            out=out,
        )
        return EXIT_REFUSE

    assessment = compare(paths)
    primary = paths[assessment.primary]
    refusals = list(problems) + [f"镜像 {assessment.primary}：{item}" for item in primary.refusals]
    notes.extend(primary.notes)
    if len(paths) > 1 and assessment.spread > assessment.spread_limit:
        refusals.append(
            f"镜像数 {sorted(paths)} 的活化能极差 {assessment.spread:.3f} eV 超过门限 "
            f"{assessment.spread_limit:.2f} eV：鞍点位置还没收敛，不能当结论"
        )
    for count, path in paths.items():
        if count != assessment.primary and not path.converged:
            notes.append(f"镜像 {count}：{'; '.join(path.refusals) or '路径未收敛'}")

    payload = {
        "schema": NEB_SCHEMA,
        "mode": "analyse",
        "root": str(root),
        "primary_images": assessment.primary,
        "spread_limit_ev": assessment.spread_limit,
        "spread_ev": assessment.spread,
        "paths": {
            str(count): {
                **path.model_dump(mode="json"),
                "barrier": path.barrier,
                "reaction_energy": path.reaction_energy,
                "path_length_angstrom": path.path_length,
                "converged": path.converged,
            }
            for count, path in sorted(paths.items())
        },
        "barriers_ev": {str(count): value for count, value in assessment.barriers.items()},
        "refusals": refusals,
        "notes": notes,
    }
    if plot is not None:
        payload["plot"] = _plot_path(Path(plot), primary, console=console)

    _render_analysis(console, paths, assessment, primary)
    _render_verdict(console, refusals, notes)
    verdict = "拒绝判定" if refusals else "正常"
    console.print(f"[bold]NEB：{verdict}[/bold]；{len(paths)} 套镜像数、{len(refusals)} 条拒绝理由")
    emit_conclusion(console, payload, json_output=json_output, out=out)
    return EXIT_REFUSE if refusals else 0


def _neb_directories(context: AppContext, spec: str) -> tuple[Path, list[tuple[str, Path]]]:
    """SPEC → ``(根, [(标签, NEB 目录)])``。上级目录有多套镜像数时逐个列出。"""
    text = spec.strip()
    if text.startswith("run:"):
        root = _resolve_directory(context, text, role="NEB")
    else:
        root = Path(text[len("dir:") :] if text.startswith("dir:") else text)
    if not root.is_dir():
        raise SpecError(f"{root} 不是目录")
    if image_directories(root):
        return root, [(root.name, root)]
    found = [
        (child.name, child)
        for child in sorted(root.iterdir())
        if child.is_dir() and image_directories(child)
    ]
    if not found:
        raise SpecError(f"{root} 及其子目录里都没有镜像目录（00/01/…）")
    return root, found


def _geometry_positions(
    directory: Path,
) -> tuple[list[np.ndarray], list[str], np.ndarray, list[int]]:
    from assayer.engines.vasp.neb import image_geometries

    positions, symbols, lattice, indices = image_geometries(directory)
    return positions, symbols, lattice, indices


def _with_endpoints(
    context: AppContext,
    label: str,
    directory: Path,
    outputs: list[ImageOutput],
    *,
    initial: str | None,
    final: str | None,
    problems: list[str],
) -> list[ImageOutput]:
    """把端点的能量补进镜像列表（端点没有 OUTCAR，能量来自它们的弛豫作业）。"""
    from assayer.engines.vasp.neb import ImageOutput, image_directories

    indices = [index for index, _ in image_directories(directory)]
    by_index = {output.index: output for output in outputs}
    for endpoint_index, spec, role, option in (
        (indices[0], initial, "初态", "--initial"),
        (indices[-1], final, "末态", "--final"),
    ):
        if endpoint_index in by_index:
            continue
        if spec is None:
            problems.append(
                f"{label}：{role}（镜像 {endpoint_index:02d}）没有 OUTCAR，也没给 {option} "
                "指向它的弛豫作业——端点能量缺失，活化能无从算起"
            )
            continue
        run = _load_run(context, spec, role=role)
        by_index[endpoint_index] = ImageOutput(
            index=endpoint_index,
            directory=run.directory.name,
            energy=run.energy,
            converged=run.converged,
        )
    return [by_index[index] for index in sorted(by_index)]


def _assemble(
    outputs: list[ImageOutput],
    distances: list[float],
    *,
    spring: float,
    force_limit: float,
    label: str,
) -> NebPath:
    from assayer.analysis.catalysis import assemble_path

    path = assemble_path(
        [output.energy for output in outputs],
        indices=[output.index for output in outputs],
        forces=[output.max_force for output in outputs],
        tangent_forces=[output.tangent_force for output in outputs],
        position=distances,
        directories=[output.directory for output in outputs],
        converged=[output.converged for output in outputs],
        left=[output.left_distance for output in outputs],
        right=[output.right_distance for output in outputs],
        spring=spring,
        force_limit=force_limit,
    )
    path.notes.append(f"{label}：能量取自各镜像自己的 OUTCAR（原生 NEB 顶层没有 OUTCAR）")
    return path


def _plot_path(target: Path, path: NebPath, *, console: Console) -> str:
    from assayer.analysis.plots import plot_neb_path

    plot_neb_path(
        target,
        positions=[image.path_position for image in path.images],
        energies=[image.energy - path.initial_energy for image in path.images],
        forces=[image.max_force for image in path.images],
        tangent_forces=[image.tangent_force for image in path.images],
        force_limit=path.force_limit,
        title=f"NEB 路径（{path.n_images} 个可动镜像）",
    )
    console.print(f"[dim]图：{target}[/dim]")
    return str(target)


def _render_analysis(
    console: Console,
    paths: dict[int, NebPath],
    assessment,
    primary: NebPath,
) -> None:
    table = Table(
        title=f"反应路径（主结果：{assessment.primary} 个可动镜像，{len(primary.images)} 个镜像目录）",
        header_style="bold",
    )
    for column in (
        "镜像",
        "目录",
        "能量 (eV)",
        "相对初态 (eV)",
        "路径坐标 (Å)",
        "最大力 (eV/Å)",
        "切向力",
    ):
        table.add_column(column, justify="right")
    for image in primary.images:
        relative = image.energy - primary.initial_energy
        table.add_row(
            str(image.index),
            image.directory or "—",
            f"{image.energy:.6f}",
            f"{relative:+.4f}",
            f"{image.path_position:.3f}",
            "—" if image.max_force is None else f"{image.max_force:.4f}",
            "—" if image.tangent_force is None else f"{image.tangent_force:+.4f}",
        )
    console.print(table)
    console.print(
        f"  活化能 E_a = {primary.barrier:.4f} eV（鞍点在镜像 {primary.saddle.index}"
        f"，路径坐标 {primary.saddle.path_position:.3f} Å）；"
        f"反应能 ΔE = {primary.reaction_energy:+.4f} eV"
    )
    if len(paths) > 1:
        console.print(
            "  镜像数对照："
            + "、".join(
                f"{count} 个 → {path.barrier:.4f} eV" for count, path in sorted(paths.items())
            )
            + f"（极差 {assessment.spread:.4f} eV，门限 {assessment.spread_limit:.2f} eV）"
        )
