"""生成 ``Al4_slab_*.LOCPOT`` 合成样本（可复跑）。

样本刻意做成"物理上自洽、格式上可解析"的最小板层：4 个 Al 原子放在
c = 25 Å 的盒子里，真空区势能是严格常数（平台），板层区有一个解析定义的
势阱并在面内带一点起伏（后者在整平面上的平均为 0，所以平面平均只反映
z 方向剖面）。这样测试可以**解析地**断言平台值，而不是拿生成器的输出
反过来当期望值。

两个文件的几何/物理完全一样，只有网格布局不同：

* ``Al4_slab_ngf.LOCPOT``：粗网格 6×6×40 + 细网格 12×12×80，多一行
  ``NGXF NGYF NGZF``；11520 个值若全用科学计数法会超过 100 KB，所以这里
  写成固定 3 位小数（``float()`` 同样能读，真实 VASP 文件不受这个体积约束）；
* ``Al4_slab_no_ngf.LOCPOT``：同一粗网格、**不写**第二行网格，势能用
  ``%.9E`` 写——覆盖真实 VASP 的指数格式（``E±02``）。

数据里 ``x`` 变化最快（Fortran 顺序），每行 5 个值，与 VASP 一致。

跑法（在 ``assayer`` 目录下）::

    .\\.venv\\Scripts\\python.exe tests\\fixtures\\locpot\\make_locpot.py
"""

from __future__ import annotations

import math
from pathlib import Path

#: 真空平台（eV）。数值本身是任意的（LOCPOT 的零点由 VASP 定），
#: 关键是它在真空区严格等于常数。
VACUUM_LEVEL_EV = -4.0
#: 板层内势阱相对真空的深度（eV）。
SLAB_DEPTH_EV = 7.0
#: 面内起伏幅度（eV）；sin×sin 在整数个周期上的平均严格为 0。
MODULATION_EV = 0.6

#: 板层在分数坐标里的范围与边缘平滑宽度。
SLAB_START = 0.36
SLAB_END = 0.64
SLAB_RAMP = 0.04

LATTICE: tuple[tuple[float, float, float], ...] = (
    (8.0, 0.0, 0.0),
    (0.0, 8.0, 0.0),
    (0.0, 0.0, 25.0),
)
SPECIES = ("Al",)
COUNTS = (4,)
FRAC_COORDS = (
    (0.0, 0.0, 0.40),
    (0.5, 0.5, 0.40),
    (0.0, 0.5, 0.60),
    (0.5, 0.0, 0.60),
)

COARSE_GRID = (6, 6, 40)
FINE_GRID = (12, 12, 80)

HERE = Path(__file__).resolve().parent


def slab_window(z: float) -> float:
    """板层权重：板层内 1、真空 0，边缘用 smoothstep 过渡（C1 连续）。"""
    if z <= SLAB_START or z >= SLAB_END:
        return 0.0
    if z < SLAB_START + SLAB_RAMP:
        t = (z - SLAB_START) / SLAB_RAMP
        return t * t * (3.0 - 2.0 * t)
    if z > SLAB_END - SLAB_RAMP:
        t = (SLAB_END - z) / SLAB_RAMP
        return t * t * (3.0 - 2.0 * t)
    return 1.0


def potential_at(fx: float, fy: float, fz: float) -> float:
    """解析势：真空平台 + 板层势阱 + 板层内面内起伏。"""
    weight = slab_window(fz)
    if weight == 0.0:
        return VACUUM_LEVEL_EV
    modulation = (
        MODULATION_EV * weight * math.sin(2.0 * math.pi * fx) * math.sin(2.0 * math.pi * fy)
    )
    return VACUUM_LEVEL_EV - SLAB_DEPTH_EV * weight + modulation


def potentials_for(grid: tuple[int, int, int]) -> list[float]:
    """按 Fortran 顺序（x 最快）采样整张网格。"""
    nx, ny, nz = grid
    values: list[float] = []
    for k in range(nz):
        fz = k / nz
        for j in range(ny):
            fy = j / ny
            for i in range(nx):
                values.append(potential_at(i / nx, fy, fz))
    return values


def render_locpot(
    *,
    comment: str,
    grid: tuple[int, int, int],
    fine_grid: tuple[int, int, int] | None,
    potentials: list[float],
    number_format: str,
    blank_line_after_coords: bool,
    per_line: int = 5,
) -> str:
    """按 LOCPOT 的文本布局拼出整份文件（仅这一处与格式细节耦合）。"""
    lines: list[str] = [comment, "  1.0000000000"]
    for row in LATTICE:
        lines.append("  " + " ".join(f"{value: .10f}" for value in row))
    lines.append("  " + "  ".join(SPECIES))
    lines.append("  " + "  ".join(str(count) for count in COUNTS))
    lines.append("Direct")
    for coord in FRAC_COORDS:
        lines.append("  " + " ".join(f"{value: .10f}" for value in coord))
    if blank_line_after_coords:
        lines.append("")
    lines.append("  " + "  ".join(str(value) for value in grid))
    if fine_grid is not None:
        lines.append("  " + "  ".join(str(value) for value in fine_grid))
    for start in range(0, len(potentials), per_line):
        chunk = potentials[start : start + per_line]
        lines.append(" ".join(number_format.format(value) for value in chunk))
    return "\n".join(lines) + "\n"


def write_file(
    path: Path,
    *,
    comment: str,
    grid: tuple[int, int, int],
    fine_grid: tuple[int, int, int] | None,
    number_format: str,
    blank_line_after_coords: bool,
) -> None:
    text = render_locpot(
        comment=comment,
        grid=grid,
        fine_grid=fine_grid,
        potentials=potentials_for(grid if fine_grid is None else fine_grid),
        number_format=number_format,
        blank_line_after_coords=blank_line_after_coords,
    )
    path.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    write_file(
        HERE / "Al4_slab_ngf.LOCPOT",
        comment="Al4 slab, fine-grid line present (synthetic)",
        grid=COARSE_GRID,
        fine_grid=FINE_GRID,
        number_format="{:.3f}",
        blank_line_after_coords=True,
    )
    write_file(
        HERE / "Al4_slab_no_ngf.LOCPOT",
        comment="Al4 slab, no NGXF line (synthetic)",
        grid=COARSE_GRID,
        fine_grid=None,
        number_format="{:.9E}",
        blank_line_after_coords=False,
    )


if __name__ == "__main__":
    main()
