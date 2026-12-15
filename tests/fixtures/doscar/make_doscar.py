"""生成 DOSCAR 测试样本（任务 P3-01）。

**这是"格式忠实"的合成样本，不是某次真实 VASP 运行的产物**——仓库先前的
``fixtures/outcar``、``fixtures/benchmark`` 都是真实输出切片，DOSCAR 这一项
暂时拿不到真实样本（2026-11-22 生成时 ``test-host`` 不在线），所以改成
"脚本可复现 + 与物理一致"的样本，并把它能被抓住的错误做成断言：

* **投影之和 ≤ 总 DOS**：VASP 的 PDOS 只统计原子球内的贡献，间隙区不属于任何原子，
  所以同一能量下各离子、各 lm 分量之和**小于**总 DOS（真实 Si 样本实测约 0.18–0.45）。
  本样本按 ``CAPTURE_FRACTION = 0.8`` 构造，测试断言"和 = 0.8 × 总 DOS"这个
  已知构造关系——列错位/轨道标签错会立刻打破它。
* **投影列数 = 9（spd 的 lm 分解）**：对应配方里的 ``LORBIT=11``。
* **ISPIN=2 的投影列是"按分量交错"的**：每个 lm 先印自旋向上、紧接着印自旋向下
  （``s↑ s↓ p_y↑ p_y↓ …`` 共 18 列），**不是**"9 列↑、9 列↓"。这一点是 2026-11-22
  用真实 Fe 样本撞出来的：按块读会让 ``ΣPDOS↓`` 大于总 DOS↓（物理上不可能），
  旧版本生成本文件时按块写，等于把错误契约钉成了"事实"。
* **E_F 落在带隙里**：DOS 在 E_F 附近为 0，``gap_from_dos`` 必须报出正带隙。

合成曲线：价带两个高斯峰（−4.0 / −2.0 eV）+ 导带一个高斯峰（+3.0 eV），
E_F = 0 落在带隙里（E_F 处总 DOS ≈ 2×10⁻⁴，低于 ``gap_from_dos`` 的 1e-3 判据）。``DOSCAR.Si2_ispin2`` 是同一曲线按
0.6/0.4 分到自旋向上/向下的版本，用来覆盖 ISPIN=2 的 5 列总 DOS 与 18 列投影。

用法（在 ``assayer/`` 目录）：

    .\\.venv\\Scripts\\python.exe tests\\fixtures\\doscar\\make_doscar.py

脚本幂等：每次生成同样的字节（浮点格式固定为 6 位小数），所以改动会体现为 git diff。
"""

from __future__ import annotations

import math
from pathlib import Path

NEDOS = 101
E_MIN = -10.0
E_MAX = 10.0
E_FERMI = 0.0
SYSTEM = "Si2 assayer DOSCAR fixture (generated)"
#: 原子球内投影占总 DOS 的比例。真实 VASP 的 PDOS 只统计球内贡献（间隙区不归属任何
#: 原子），所以这个值必须 < 1：按 1 构造会让测试断言一条物理上不成立的关系。
CAPTURE_FRACTION = 0.8
#: 每个离子分到的份额（两个离子合计 = CAPTURE_FRACTION）
ION_CAPTURE = CAPTURE_FRACTION / 2.0
#: 球内份额里 s 占多少（其余给 p；d 留 0，模拟 s/p 体系）
S_SHARE = 0.2


def projection_components(dos: float) -> list[float]:
    """某能量点上**单个离子**的 9 个 lm 分量（s / p_y p_z p_x / d）。"""
    s = ION_CAPTURE * S_SHARE * dos
    p = ION_CAPTURE * (1.0 - S_SHARE) / 3.0 * dos
    return [s, p, p, p, 0.0, 0.0, 0.0, 0.0, 0.0]


def gaussian(energy: float, center: float, sigma: float) -> float:
    return math.exp(-0.5 * ((energy - center) / sigma) ** 2)


def total_dos(energy: float) -> float:
    return (
        2.0 * gaussian(energy, -4.0, 0.7)
        + 3.0 * gaussian(energy, -2.0, 0.45)
        + 2.5 * gaussian(energy, 3.0, 0.6)
    )


def energies() -> list[float]:
    step = (E_MAX - E_MIN) / (NEDOS - 1)
    return [E_MIN + index * step for index in range(NEDOS)]


def integrate(values: list[float], grid: list[float]) -> list[float]:
    result = [0.0]
    for index in range(1, len(grid)):
        area = 0.5 * (values[index] + values[index - 1]) * (grid[index] - grid[index - 1])
        result.append(result[-1] + area)
    return result


def _header(n_ions: int, partial: int, ncdij: int) -> list[str]:
    return [
        f"{n_ions:5d}{n_ions:5d}{partial:5d}{ncdij:5d}",
        "  0.4000000E+02  0.5000000E+01  0.5000000E+01  0.5000000E+01  0.1000000E-15",
        "  1.0000000E-04",
        "  CAR",
        f" {SYSTEM}",
        f" {E_MAX:.4f}  {E_MIN:.4f}  {NEDOS}  {E_FERMI:.4f}  1.0000",
    ]


def _format_row(values: list[float], width: int = 13) -> str:
    return "".join(f"{value:{width}.6f}" for value in values)


def write_nonspin(path: Path) -> None:
    grid = energies()
    total = [total_dos(energy) for energy in grid]
    integrated = integrate(total, grid)
    lines = _header(2, 1, 1)
    for energy, dos, cumulative in zip(grid, total, integrated, strict=True):
        lines.append(_format_row([energy, dos, cumulative]))

    for ion in range(2):
        # 离子序号行 + 数据块：真实 DOSCAR 在块之间可能有 "1"/空行/表头，
        # 这里两种都塞进去，专门测"按数据行形态识别块"的逻辑。
        lines.append(f"  {ion + 1}" if ion == 0 else "")
        for energy, dos in zip(grid, total, strict=True):
            lines.append(_format_row([energy, *projection_components(dos)]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_ispin2(path: Path) -> None:
    grid = energies()
    total = [total_dos(energy) for energy in grid]
    up = [0.6 * value for value in total]
    down = [0.4 * value for value in total]
    integrated_up = integrate(up, grid)
    integrated_down = integrate(down, grid)
    lines = _header(2, 1, 1)
    for energy, value_up, value_down, cumulative_up, cumulative_down in zip(
        grid, up, down, integrated_up, integrated_down, strict=True
    ):
        lines.append(_format_row([energy, value_up, value_down, cumulative_up, cumulative_down]))

    for ion in range(2):
        lines.append(f"  {ion + 1}" if ion == 0 else "  ")
        for energy, value_up, value_down in zip(grid, up, down, strict=True):
            up_components = projection_components(value_up)
            down_components = projection_components(value_down)
            # 按分量交错：s↑ s↓ p_y↑ p_y↓ …（真实 VASP 的 ISPIN=2 布局）
            components: list[float] = []
            for up_value, down_value in zip(up_components, down_components, strict=True):
                components.extend([up_value, down_value])
            lines.append(_format_row([energy, *components]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    here = Path(__file__).resolve().parent
    write_nonspin(here / "DOSCAR.Si2_lorbit11")
    write_ispin2(here / "DOSCAR.Si2_ispin2_lorbit11")
    print(f"已生成 {here / 'DOSCAR.Si2_lorbit11'}")
    print(f"已生成 {here / 'DOSCAR.Si2_ispin2_lorbit11'}")


if __name__ == "__main__":
    main()
