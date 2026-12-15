"""P3-06：CHGCAR 解析（总电荷块 + 磁化密度块）与积分口径。

样本 ``Fe_col.CHGCAR`` 是 test-host 上 bcc Fe（ISPIN=2，40³ 网格）真实产物每 2×2×2
平均降采样到 10³ 的版本：**只换了数据行**，头部与 augmentation 段逐字保留，所以
两份积分的口径仍可对照——``Σ/N`` 必须给 16 电子与 4.554 μB（OUTCAR 的总磁矩
4.5543 μB），这正是"CHGCAR 存的是 ρ·V_cell"这条约定的判据。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from assayer.engines.vasp.chgcar import parse_chgcar, parse_chgcar_file
from assayer.models.magnetism import MagnetismFormatError, SpinDensityMap

FIXTURES = Path(__file__).parent / "fixtures" / "magnetism"

HEADER = """Fe test
    1.000000000000000
     2.870000    0.000000    0.000000
     0.000000    2.870000    0.000000
     0.000000    0.000000    2.870000
   Fe
     2
Direct
   0.000000  0.000000  0.000000
   0.500000  0.500000  0.500000

"""


@pytest.fixture(scope="module")
def density() -> SpinDensityMap:
    return parse_chgcar_file(FIXTURES / "Fe_col.CHGCAR")


def test_grid_and_cell(density: SpinDensityMap) -> None:
    assert density.grid == (10, 10, 10)
    assert density.volume == pytest.approx(2.87**3, rel=1e-9)
    assert density.charge.shape == (10, 10, 10)
    assert density.magnetization is not None
    assert density.magnetization.shape == (10, 10, 10)


def test_electron_integral_is_nelect(density: SpinDensityMap) -> None:
    """``Σρ/N = 16.0000``：CHGCAR 存的是 ρ·V_cell，乘了体积就会正好差 23.64 倍。"""
    # 降采样后数据行只保留 6 位有效数字：16.000001 与 16.0 的差就是这点舍入
    assert density.electrons == pytest.approx(16.0, abs=1e-4)


def test_magnetization_integral_matches_outcar(density: SpinDensityMap) -> None:
    """``Σm/N`` 必须等于 OUTCAR 的总磁矩（4.5543 μB）——自旋密度的三源对账之一。"""
    assert density.net_moment == pytest.approx(4.5543, abs=5e-3)


def test_two_blocks_are_not_charge_up_and_down(density: SpinDensityMap) -> None:
    """第二块是**磁化密度** ρ↑−ρ↓，不是自旋向下的电荷密度。

    判据：磁化密度的积分必须远小于总电荷（若当成 ρ↓，积分会是 ~5.7 电子而
    不是 4.55 μB 这种"量级刚好"的巧合）。
    """
    assert abs(density.net_moment) < 0.5 * density.electrons


def test_single_block_means_no_magnetization() -> None:
    values = " ".join("0.016" for _ in range(10 * 10 * 10))
    text = HEADER + "   10   10   10\n" + values + "\n"
    parsed = parse_chgcar(text)
    assert parsed.magnetization is None
    with pytest.raises(MagnetismFormatError, match=r"ISPIN=1|磁化密度"):
        _ = parsed.net_moment


def test_truncated_block_raises() -> None:
    values = " ".join("0.016" for _ in range(100))  # 只给了 100 个，网格要 1000 个
    text = HEADER + "   10   10   10\n" + values + "\n"
    with pytest.raises(MagnetismFormatError, match="不完整"):
        parse_chgcar(text)


def test_second_block_with_a_different_grid_raises() -> None:
    values = " ".join("0.016" for _ in range(1000))
    text = HEADER + "   10   10   10\n" + values + "\n\n" + "    8    8    8\n" + values + "\n"
    with pytest.raises(MagnetismFormatError, match="网格"):
        parse_chgcar(text)


def test_flat_data_is_reshaped_in_vasp_order() -> None:
    """扁平数据必须按 ``(NGZ, NGY, NGX)`` 还原：x 变化最快，不是 z。

    这是 2026-11-24 实际踩到的坑：直接 ``reshape(NGX, NGY, NGZ)`` 时积分完全正常
    （求和与轴序无关），但平面平均变成一条直线——用"一个已知位置的单点"钉死轴序。
    """
    grid = (3, 4, 5)
    size = grid[0] * grid[1] * grid[2]
    values = [0.0] * size
    ix, iy, iz = 1, 2, 3
    values[(iz * grid[1] + iy) * grid[0] + ix] = 7.0
    text = HEADER + "    3    4    5\n" + " ".join(f"{value:.6f}" for value in values) + "\n"
    parsed = parse_chgcar(text)
    assert parsed.grid == grid
    assert parsed.charge[ix, iy, iz] == pytest.approx(7.0)
    assert parsed.charge.sum() == pytest.approx(7.0)  # 单点值不被拉伸：求和仍是 7.0


def test_planar_profile_peaks_where_the_atoms_are() -> None:
    """bcc Fe（原子在 z=0 与 z=½）的平面平均必须在第 0 与第 5 层最高。"""
    density = parse_chgcar_file(FIXTURES / "Fe_col.CHGCAR")
    profile = density.magnetization.mean(axis=(0, 1))  # type: ignore[union-attr]
    peak = int(profile.argmax())
    assert peak in (0, 5)
    assert profile[peak] > 2.0 * float(profile.min())


def test_missing_grid_header_raises() -> None:
    with pytest.raises(MagnetismFormatError, match="网格"):
        parse_chgcar(HEADER)


def test_uniform_map_properties() -> None:
    """等值网格的解析性质：积分与形状校验。（体积口径的独立核对）"""
    grid = (4, 5, 6)
    size = grid[0] * grid[1] * grid[2]
    charge = np.full(grid, 2.0)
    moment = np.full(grid, 0.5)
    parsed = SpinDensityMap(
        grid=grid,
        cell=((2.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 2.0)),
        charge=charge,
        magnetization=moment,
    )
    assert parsed.electrons == pytest.approx(2.0)
    assert parsed.net_moment == pytest.approx(0.5)
    assert parsed.charge.size == size


def test_shape_mismatch_is_rejected() -> None:
    # pydantic 会把模型校验器抛的 MagnetismFormatError 包成 ValidationError（ValueError 子类）
    with pytest.raises(ValueError, match="形状"):
        SpinDensityMap(
            grid=(4, 4, 4),
            cell=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            charge=np.zeros((4, 4, 3)),
        )
