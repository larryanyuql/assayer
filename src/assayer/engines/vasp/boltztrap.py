"""把 EIGENVAL 导出成 BoltzTraP2 的输入（GENE 格式的 ``.energy`` / ``.structure``）。

BoltzTraP2（``btp2``）自己做傅里叶插值 + 玻尔兹曼积分，需要两份文本：

``case.energy``::

    <标题>                      ← 随便写，btp2 只当注释
    <NKPTS> <NSPIN> 0           ← NSPIN=1 无自旋极化（2 表示共线极化）
    kx ky kz <NBANDS>           ← 每个 k 点一行（**分数坐标**）
    E1                          ← 每条带一行，单位 **Rydberg**
    ...
    E<NBANDS>
    （下一个 k 点……）

``case.structure``::

    <标题>
    a1x a1y a1z                 ← 三行晶格矢量，单位 Bohr
    a2x a2y a2z
    a3x a3y a3z
    <NATOMS>
    <元素> <x> <y> <z>          ← 分数坐标

**本模块只覆盖非自旋极化**（``NSPIN=1``）：共线自旋极化的 GENE 文件要把自旋向下通道
整份再列一遍，而本机没有 ``btp2`` 可以验证这个约定——写错一半的自旋通道比不写更危险，
所以直接拒绝。

格式来源与验证状态：文件布局取自 GENE/BoltzTraP 的公开格式与 PAOFLOW 的
``writers/write4bt2.py`` 实现（2026-11-24 核对）。**未做端到端验证**：测试机与
本机都装不了 ``btp2``（无外网，pip 代理拒连），所以本仓库自己算输运
（``analysis/transport.py``），``.energy`` 只作为"用户机器上装了 btp2 时可以交叉核对"
的出口。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

#: 能量换算：1 Ry = 13.605693122994 eV（CODATA 2018）。
RYDBERG_IN_EV = 13.605693122994

#: 长度换算：1 Bohr = 0.529177210903 Å。
BOHR_IN_ANGSTROM = 0.529177210903

#: BoltzTraP2 的文件名约定（``btp2 interpolate case.energy case.structure``）。
DEFAULT_PREFIX = "case"


class BoltztrapFormatError(ValueError):
    """导出 BoltzTraP2 输入时的前置条件不满足。"""


def energy_text(
    kpoints: list[list[float]],
    eigenvalues: list[list[float]],
    *,
    title: str = "assayer EIGENVAL export",
    nspin: int = 1,
) -> str:
    """``.energy`` 的正文（能量换算成 Ry，k 用分数坐标）。

    ``eigenvalues[ik][ib]``：第 ``ik`` 个 k 点的第 ``ib`` 条带（eV）。
    """
    if nspin != 1:
        raise BoltztrapFormatError(
            f"只导出非自旋极化（NSPIN=1），收到 NSPIN={nspin}："
            "共线极化的 GENE 文件要求自带向下通道的完整 k 块，本机无法验证这个约定"
        )
    if not kpoints:
        raise BoltztrapFormatError("EIGENVAL 里没有 k 点")
    if len(eigenvalues) != len(kpoints):
        raise BoltztrapFormatError(f"k 点数 {len(kpoints)} 与能带行数 {len(eigenvalues)} 不符")
    n_bands = len(eigenvalues[0])
    if n_bands < 1:
        raise BoltztrapFormatError("没有能带")
    for index, bands in enumerate(eigenvalues):
        if len(bands) != n_bands:
            raise BoltztrapFormatError(
                f"第 {index + 1} 个 k 点有 {len(bands)} 条带，应为 {n_bands}（半份能带不能用）"
            )
    lines = [title, f"{len(kpoints)} {nspin} 0"]
    for point, bands in zip(kpoints, eigenvalues, strict=True):
        lines.append(
            f"{float(point[0]):.10f} {float(point[1]):.10f} {float(point[2]):.10f} {n_bands}"
        )
        for value in bands:
            lines.append(f"{float(value) / RYDBERG_IN_EV:.10f}")
    return "\n".join(lines) + "\n"


def structure_text(
    lattice: list[list[float]],
    species: list[str],
    fractional: list[list[float]],
    *,
    title: str = "assayer structure export",
) -> str:
    """``.structure`` 的正文（晶格换算成 Bohr，坐标用分数坐标）。"""
    matrix = np.asarray(lattice, dtype=float)
    if matrix.shape != (3, 3):
        raise BoltztrapFormatError(f"晶格必须是 3×3，得到 {matrix.shape}")
    if abs(float(np.linalg.det(matrix))) < 1e-12:
        raise BoltztrapFormatError("晶格体积为 0")
    if len(species) != len(fractional):
        raise BoltztrapFormatError(
            f"原子数不一致：{len(species)} 个元素 vs {len(fractional)} 个坐标"
        )
    lines = [title]
    for row in matrix / BOHR_IN_ANGSTROM:
        lines.append(f"{row[0]:.12f} {row[1]:.12f} {row[2]:.12f}")
    lines.append(str(len(species)))
    for symbol, point in zip(species, fractional, strict=True):
        lines.append(
            f"{symbol} {float(point[0]):.10f} {float(point[1]):.10f} {float(point[2]):.10f}"
        )
    return "\n".join(lines) + "\n"


def write_inputs(
    directory: str | Path,
    *,
    kpoints: list[list[float]],
    eigenvalues: list[list[float]],
    lattice: list[list[float]],
    species: list[str],
    fractional: list[list[float]],
    prefix: str = DEFAULT_PREFIX,
) -> list[Path]:
    """把 ``case.energy`` 与 ``case.structure`` 写进 ``directory``，返回两个路径。"""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    energy = target / f"{prefix}.energy"
    structure = target / f"{prefix}.structure"
    energy.write_text(energy_text(kpoints, eigenvalues), encoding="utf-8", newline="\n")
    structure.write_text(
        structure_text(lattice, species, fractional), encoding="utf-8", newline="\n"
    )
    return [energy, structure]


def mesh_shape(
    kpoints: list[list[float]], *, tolerance: float = 1e-6
) -> tuple[int, int, int] | None:
    """k 点是否构成完整的均匀网格（BoltzTraP2 要求全网格或不可约楔形）。

    与 ``analysis/transport.py`` 的判据同源：boltz 类工具都靠"近邻差分/插值"取速度，
    缺点的网格会静默给出错的色散。这里只用来**提示**，判定仍以分析层为准。
    """
    coordinates = np.asarray(kpoints, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        return None
    axes = [
        sorted({round(float(value) % 1.0, 6) for value in coordinates[:, axis]})
        for axis in range(3)
    ]
    shape = (len(axes[0]), len(axes[1]), len(axes[2]))
    if math.prod(shape) != len(coordinates):
        return None
    present = {
        (round(float(p[0]) % 1.0, 6), round(float(p[1]) % 1.0, 6), round(float(p[2]) % 1.0, 6))
        for p in coordinates
    }
    expected = {
        (axes[0][i], axes[1][j], axes[2][k])
        for i in range(shape[0])
        for j in range(shape[1])
        for k in range(shape[2])
    }
    if present != expected:
        return None
    if any(len(axis) > 1 and abs(axis[1] - axis[0]) < tolerance for axis in axes):
        return None
    return shape


__all__ = [
    "BOHR_IN_ANGSTROM",
    "DEFAULT_PREFIX",
    "RYDBERG_IN_EV",
    "BoltztrapFormatError",
    "energy_text",
    "mesh_shape",
    "structure_text",
    "write_inputs",
]
