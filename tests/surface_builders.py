"""P3-09 测试用的最小 VASP / LOBSTER 文本（不依赖任何真实算例）。

为什么全部**合成**：LOCPOT 与 CHGCAR 的真实文件动辄 35 MB，仓库里只放"能表达
格式歧义的最小样本"。真实数据的回归在本地验收留档（不随仓库分发）。
COHPCAR 同理——本机没有 LOBSTER（VASP 6.5.0 也没有 COHP 输出），所以这份样本
按 LOBSTER 的**公开格式**构造，并在测试里用 pymatgen 的 ``Cohpcar`` 当独立解释器
交叉验证（两个实现读同一份文本必须得到同一组数）。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

Cell = Sequence[Sequence[float]]


def poscar(
    cell: Cell,
    symbols: Sequence[str],
    fracs: Sequence[Sequence[float]],
    *,
    title: str = "synthetic",
) -> str:
    """写一个 POSCAR（总是带 Selective dynamics，和渲染器一致）。"""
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
    lines.append("Selective dynamics")
    lines.append("Direct")
    for frac in fracs:
        lines.append(f"  {frac[0]:.10f}  {frac[1]:.10f}  {frac[2]:.10f}   T   T   T")
    return "\n".join(lines) + "\n"


def outcar(
    fermi: float,
    *,
    footer: bool = True,
    lvhar: bool = False,
    energy: float = -10.0,
) -> str:
    """写一个"够用"的 OUTCAR：E-fermi 行 + 能量 + 收尾标志。"""
    lines = [
        " vasp.6.5.0 synthetic",
        f"   LVHAR = .{'TRUE' if lvhar else 'FALSE'}.",
        f"   LVTOT = .{'FALSE' if lvhar else 'TRUE'}.",
        f"   LVHAR        =      {'T' if lvhar else 'F'}    write LOCPOT",
        f"   LVTOT        =      {'F' if lvhar else 'T'}    write LOCPOT, total local potential",
        f"  free  energy   TOTEN  =  {energy:.8f} eV",
        f"  E-fermi :  {fermi:.4f}     XC(G=0):  -4.9653     alpha+bet : -6.0408",
    ]
    if footer:
        lines.append(" General timing and accounting informations for this job:")
    return "\n".join(lines) + "\n"


def locpot(
    cell: Cell,
    symbols: Sequence[str],
    fracs: Sequence[Sequence[float]],
    profile: Callable[[float], float],
    *,
    grid: tuple[int, int, int] = (4, 4, 40),
    title: str = "synthetic LOCPOT",
) -> str:
    """按给定的 z 剖面函数生成 LOCPOT（数据顺序与 VASP 一致：x 变化最快）。"""

    def fmt(value: float) -> str:
        return f" {value:.6E}"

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
    nx, ny, nz = grid
    length = float(cell[2][2])
    lines.append("")
    lines.append(f"   {nx}   {ny}   {nz}")
    values: list[str] = []
    for k in range(nz):
        z = (k + 0.5) / nz * length
        level = profile(z)
        for _ in range(nx * ny):
            values.append(fmt(level))
            if len(values) % 5 == 0:
                lines.append(" " + " ".join(values[-5:]))
    if len(values) % 5:
        lines.append(" " + " ".join(values[-(len(values) % 5) :]))
    return "\n".join(lines) + "\n"


def chgcar(
    cell: Cell,
    symbols: Sequence[str],
    fracs: Sequence[Sequence[float]],
    values: np.ndarray,
    *,
    grid: tuple[int, int, int] | None = None,
    title: str = "synthetic CHGCAR",
) -> str:
    """按 VASP 的布局写 CHGCAR（``values`` 是 ``ρ·V``，行内 x 变化最快）。"""
    nx, ny, nz = grid if grid is not None else (values.shape[0], values.shape[1], values.shape[2])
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
    lines.append("")
    lines.append(f"   {nx}   {ny}   {nz}")
    flat = np.asarray(values, dtype=float).reshape(nx, ny, nz).transpose(2, 1, 0).ravel()
    tokens = [f" {value:.6E}" for value in flat]
    for start in range(0, tokens.__len__(), 5):
        lines.append("".join(tokens[start : start + 5]))
    lines.append("")
    lines.append("augmentation occupancies     1")
    lines.append("  0.0000  0.0000")
    return "\n".join(lines) + "\n"


def cohpcar(
    bonds: Sequence[tuple[str, float, np.ndarray, np.ndarray]],
    energies: Sequence[float],
    *,
    spins: int = 1,
    efermi: float = 0.0,
    kind: str = "COHP",
    version: str = "5.0.0",
    extra_header: str = "No. of k-points: 27",
) -> str:
    """按 LOBSTER 的布局写 ``COHPCAR.lobster``。

    ``bonds`` 里每项是 ``(标签, 长度, −COHP[spins, n], ICOHP[spins, n])``；
    第一列是能量，随后是"平均值"两列，再逐键两列（自旋在前、自旋向下的整块在后）。
    """
    entries = len(bonds) + 1
    energy = np.asarray(energies, dtype=float)
    lines = [
        f" {kind}CAR.lobster (version {version})",
        f"  {entries}  {spins}  {energy[0]:.6f}  {efermi:.6f}",
        f" {extra_header}",
    ]
    for label, length, _cohp, _icohp in bonds:
        lines.append(f" No.{len(lines) - 2}:{label}({length:.6f})")
    total_cohp = np.zeros((spins, energy.size), dtype=float)
    total_icohp = np.zeros((spins, energy.size), dtype=float)
    for _label, _length, cohp, icohp in bonds:
        total_cohp += np.asarray(cohp, dtype=float)
        total_icohp += np.asarray(icohp, dtype=float)
    for index in range(energy.size):
        row = [f"{energy[index]:.5f}"]
        # LOBSTER 的列序：每个自旋一整块（平均值两列 + 逐键两列），自旋块依次排开。
        # 写成"先把两个自旋的平均值都放前面"会让列索引整体错位（实测把自旋向下
        # 的平均值读成了自旋向上的第一条键）。
        for spin in range(spins):
            row.append(f"{total_cohp[spin][index] / max(len(bonds), 1):.6f}")
            row.append(f"{total_icohp[spin][index] / max(len(bonds), 1):.6f}")
            for _label, _length, cohp, icohp in bonds:
                row.append(f"{np.asarray(cohp)[spin][index]:.6f}")
                row.append(f"{np.asarray(icohp)[spin][index]:.6f}")
        lines.append("  ".join(row))
    return "\n".join(lines) + "\n"


def icohplist(
    bonds: Sequence[tuple[str, str, float, float]],
    *,
    spins: int = 1,
) -> str:
    """按 **LOBSTER 5.x 的 ICOHPLIST 真实列序**写一份键表。

    ``bonds``：``(左, 右, 长度, E_F 处的 ICOHP[单自旋或求和])``。

    列序来自 LOBSTER 官方 ICOHPLIST 定义（pymatgen ``Icohplist`` 5.1.0 分支逐列核对）：
    ``编号 atom1 atom2 距离 tx ty tz ICOHP(↑) [ICOHP(↓)]``。旧构建器写的是
    ``左 右 长度 1 ICOHP`` 的伪格式——与旧解析器错在同一假设，2026-12-13 审查
    点名的就是这一类夹具。
    """
    lines = [
        "  COHP#       atomMU       atomNU     distance     translation"
        "      ICOHP (at) eF   for spin  1"
    ]
    for index, (left, right, length, value) in enumerate(bonds, start=1):
        down = f"  {value:.6f}" if spins == 2 else ""
        lines.append(
            f"{index:7d}  {left:>10s}  {right:>10s}  {length:10.5f}"
            f"      0   0   0  {value:12.6f}{down}"
        )
    return "\n".join(lines) + "\n"


def cosine_profile(
    length: float, *, base: float, depth: float, centre: float, width: float
) -> Callable[[float], float]:
    """一个"真空平坦、板层处凹陷"的势剖面（用于功函数测试）。"""

    def profile(z: float) -> float:
        return base - depth * math.exp(-((z - centre) ** 2) / (2.0 * width**2))

    return profile
