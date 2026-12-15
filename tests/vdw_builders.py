"""P3-10 测试用的最小 VASP 文本（不依赖任何真实算例）。

为什么全部**合成**：真实的 OUTCAR 一份 0.5–1 MB、CONTCAR/POSCAR 只是几何，仓库里
只放"能表达格式歧义的最小样本"；真实数据的回归留在本地验收留档（不随仓库分发）。

这里钉的两类格式细节：
* POSCAR 用 VASP5 格式（元素行 + 计数行）——``read_geometry`` 走 pymatgen，两条格式
  （VASP4 无元素行、带 Selective dynamics）都必须能读；
* OUTCAR 里"色散到底生效了什么"有多处回显（INCAR 回显段的 ``IVDW = 11``、
  "Van der Waals corrections" 段的 ``IVDW    =    11    specifies ...``、
  "vDW DFT" 段的 ``LUSE_VDW = T``/``PARAM1``）——测试样本按真实 OUTCAR 的
  段落名构造，而不是只塞一行正则能命中的文本。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

Cell = Sequence[Sequence[float]]

GRAPHITE_A = 2.461
GRAPHITE_C = 6.708
MOS2_A = 3.160
MOS2_C = 12.295


def poscar(
    cell: Cell,
    symbols: Sequence[str],
    fracs: Sequence[Sequence[float]],
    *,
    title: str = "synthetic",
) -> str:
    """写一个 VASP5 POSCAR（direct 坐标）。"""
    lines = [title, "    1.000000000000000"]
    lines.extend(f"  {row[0]:.10f}  {row[1]:.10f}  {row[2]:.10f}" for row in cell)
    species: list[str] = []
    counts: list[int] = []
    for symbol in symbols:
        if species and species[-1] == symbol:
            counts[-1] += 1
        else:
            species.append(symbol)
            counts.append(1)
    lines.append("   " + "   ".join(species))
    lines.append("   " + "   ".join(str(count) for count in counts))
    lines.append("Direct")
    for frac in fracs:
        lines.append(f"  {frac[0]:.10f}  {frac[1]:.10f}  {frac[2]:.10f}")
    return "\n".join(lines) + "\n"


def hexagonal(a: float, c: float) -> tuple[tuple[float, float, float], ...]:
    """六方晶胞（VASP 约定：a1 沿 x，a2 在 xy 面，c 沿 z）。"""
    return (
        (a, 0.0, 0.0),
        (-a / 2.0, a * 3**0.5 / 2.0, 0.0),
        (0.0, 0.0, c),
    )


def graphite(
    c: float = GRAPHITE_C, a: float = GRAPHITE_A
) -> tuple[Cell, list[str], list[list[float]]]:
    """石墨 AB（4 原子/晶胞）：层心距 3.354 Å，一层 2 个原子直接上下对。"""
    fracs = [
        [0.0, 0.0, 0.0],
        [1 / 3, 2 / 3, 0.0],
        [0.0, 0.0, 0.5],
        [2 / 3, 1 / 3, 0.5],
    ]
    return hexagonal(a, c), ["C"] * 4, fracs


def mos2(c: float = MOS2_C, a: float = MOS2_A) -> tuple[Cell, list[str], list[list[float]]]:
    """2H-MoS2（6 原子/晶胞）：每层 3 个面（S–Mo–S），层内厚 3.16 Å、层间 S–S 间隙 3.0 Å。"""
    z_s = 0.6214
    symbols = ["Mo", "Mo", "S", "S", "S", "S"]
    fracs = [
        [1 / 3, 2 / 3, 0.25],
        [2 / 3, 1 / 3, 0.75],
        [1 / 3, 2 / 3, z_s],
        [2 / 3, 1 / 3, z_s - 0.5],
        [2 / 3, 1 / 3, 1.5 - z_s],
        [1 / 3, 2 / 3, 1.0 - z_s],
    ]
    return hexagonal(a, c), symbols, fracs


def graphene_monolayer(
    c: float = 25.0, a: float = GRAPHITE_A
) -> tuple[Cell, list[str], list[list[float]]]:
    """石墨烯单层（2 原子）在 25 Å 真空里。"""
    return hexagonal(a, c), ["C", "C"], [[0.0, 0.0, 0.5], [1 / 3, 2 / 3, 0.5]]


def bilayer(
    gap: float = 3.35, vacuum: float = 20.0, a: float = 2.4825
) -> tuple[Cell, list[str], list[list[float]]]:
    """石墨烯/h-BN 双层（4 原子）：两个单原子面，间隔 = gap。"""
    c = gap + vacuum
    z0 = vacuum / 2.0 / c
    z1 = (vacuum / 2.0 + gap) / c
    symbols = ["C", "C", "B", "N"]
    fracs = [
        [0.0, 0.0, z0],
        [1 / 3, 2 / 3, z0],
        [0.0, 0.0, z1],
        [1 / 3, 2 / 3, z1],
    ]
    return hexagonal(a, c), symbols, fracs


def incar_text(tags: dict[str, object]) -> str:
    """把标签表写成 INCAR 文本（布尔写 ``.TRUE.``/``.FALSE.``）。"""
    lines = ["SYSTEM = synthetic"]
    for name, value in tags.items():
        if isinstance(value, bool):
            lines.append(f"{name} = {'.TRUE.' if value else '.FALSE.'}")
        else:
            lines.append(f"{name} = {value}")
    return "\n".join(lines) + "\n"


def outcar_text(
    *,
    energy: float | None = -18.12345678,
    footer: bool = True,
    ivdw: int = 0,
    luse_vdw: bool = False,
    gga: str = "PE",
    param1: float | None = None,
    param2: float | None = None,
    vdw_s8: float | None = None,
    vdw_sr: float | None = None,
    dftd4_missing: bool = False,
) -> str:
    """按真实 OUTCAR 的段落名拼一份最小输出。"""
    lines: list[str] = ["  SYSTEM = synthetic", "  ENCUT  =  520.0    eV"]
    if dftd4_missing:
        lines.append(
            "|     The code was not compiled with DFTD4 support. Please recompile the      |"
        )
    lines.append(f"  GGA     = {gga}    functional components")
    if luse_vdw:
        lines.append(" vdW DFT:")
        lines.append("   LUSE_VDW   =     T    switch on vdW DFT")
        if param1 is not None:
            lines.append(f"   PARAM1     ={param1:.4f}")
        if param2 is not None:
            lines.append(f"   PARAM2     ={param2:.4f}")
    lines.append(" Van der Waals corrections")
    lines.append(f"   IVDW    =  {ivdw:4d}    specifies the selected vdW correction")
    if ivdw == 11:
        lines.append("   VDW_S6       =    1.0000")
        lines.append("   VDW_S8       =    0.7220")
        lines.append("   VDW_SR       =    1.2170")
    if ivdw == 12:
        lines.append("   VDW_S6       =    1.0000")
        lines.append("   VDW_S8       =    0.7875")
        lines.append("   VDW_A1       =    0.4289")
        lines.append("   VDW_A2       =    4.4407")
    if vdw_s8 is not None:
        lines.append(f"   VDW_S8       ={vdw_s8:10.4f}")
    if vdw_sr is not None:
        lines.append(f"   VDW_SR       ={vdw_sr:10.4f}")
    if energy is not None:
        lines.append(f"  free  energy   TOTEN  =      {energy:12.8f} eV")
    if footer:
        lines.append(" General timing and accounting informations for this job:")
    return "\n".join(lines) + "\n"


def run_directory(
    root: Path,
    *,
    cell: Cell,
    symbols: Sequence[str],
    fracs: Sequence[Sequence[float]],
    incar: dict[str, object] | None = None,
    outcar: str | None = None,
) -> Path:
    """铺一个只含 POSCAR/INCAR/OUTCAR 的作业目录。"""
    root.mkdir(parents=True, exist_ok=True)
    (root / "POSCAR").write_text(poscar(cell, symbols, fracs), encoding="utf-8")
    if incar is not None:
        (root / "INCAR").write_text(incar_text(incar), encoding="utf-8")
    if outcar is not None:
        (root / "OUTCAR").write_text(outcar, encoding="utf-8")
    return root


__all__ = [
    "GRAPHITE_A",
    "GRAPHITE_C",
    "MOS2_A",
    "MOS2_C",
    "bilayer",
    "graphene_monolayer",
    "graphite",
    "hexagonal",
    "incar_text",
    "mos2",
    "outcar_text",
    "poscar",
    "run_directory",
]
