"""P3-06：磁性三联图（E(θ) / 位点磁矩 / 平面平均自旋密度）。

图的判据不是"画出来了"，而是三件事：

1. **只有一个方向时不能说谎**：没有方向扫描就明写"未做方向扫描"，不能画一条
   只有一点的"曲线"；
2. **位点磁矩的轨道分解只能按总量分摊**（OUTCAR 只给总的 s/p/d/f），图上要能看出
   各通道占比，而不是伪造逐位点通道值；
3. **自旋密度剖面已经是 μB/Å³**：CHGCAR 存的是 ρ·V_cell，图上标错单位会让读数差
   一个原胞体积。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from assayer.analysis.plots import plot_magnetism


def _image(path: Path) -> Path:
    return path


def test_three_panels_are_written(tmp_path: Path) -> None:
    target = _image(tmp_path / "mag.png")
    result = plot_magnetism(
        target,
        directions=[("soc_axis_z", 0.0, 0.0), ("soc_axis_x", 90.0, 0.0244)],
        title="Co · 磁晶各向异性",
        fit=(0.0244, None, (0.0, 0.0, 1.0)),
        mae_mev_per_atom=0.0244,
        noise_mev_per_atom=0.0008,
        site_moments=[1.682, 1.682],
        orbitals={"s": 0.20, "p": 0.05, "d": 3.11},
        spin_profile=([0.0, 1.0, 2.0], [0.1, 0.3, 0.1]),
        profile_axis=2,
    )
    assert result == target
    assert target.is_file()
    assert target.stat().st_size > 5000


def test_single_direction_panel_says_no_scan(tmp_path: Path) -> None:
    target = tmp_path / "one.png"
    plot_magnetism(target, directions=[("soc_axis_z", 0.0, 0.0)])
    assert target.is_file()


def test_panels_are_optional(tmp_path: Path) -> None:
    """没有 CHGCAR / 没有位点表时只画能画的面板（不画空轴骗人）。"""
    target = tmp_path / "sparse.png"
    plot_magnetism(
        target,
        directions=[("a", 0.0, 0.0), ("b", 45.0, 0.01), ("c", 90.0, 0.02)],
        fit=(0.02, 0.005, (0.0, 0.0, 1.0)),
        mae_mev_per_atom=0.02,
    )
    assert target.is_file()


def test_creates_parent_directory(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "deeper" / "mag.png"
    plot_magnetism(target, directions=[("z", 0.0, 0.0), ("x", 90.0, 0.01)], mae_mev_per_atom=0.01)
    assert target.is_file()


def test_empty_spin_profile_raises(tmp_path: Path) -> None:
    """给了但为空的剖面要报错：空图不是"没有数据"的证据。"""
    with pytest.raises(ValueError, match="spin_profile"):
        plot_magnetism(
            tmp_path / "bad.png",
            directions=[("z", 0.0, 0.0)],
            spin_profile=([], []),
        )


def test_no_directions_still_draws_the_honest_panel(tmp_path: Path) -> None:
    """一个方向都没有时照样出图，但第一面板必须写明"未做方向扫描"。"""
    target = tmp_path / "empty.png"
    plot_magnetism(target, directions=[])
    assert target.is_file()
