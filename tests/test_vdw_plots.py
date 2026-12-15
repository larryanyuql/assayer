"""vdW 出图（P3-10）：E(d) 拟合图与层间距横条图。

图的价值在于"两条独立证据画在一起"：E(d) 图的竖线分别是拟合极小点、弛豫出来的
间距、参考值——三者重合才叫"层间距正确"。这里钉的是**图能出、坐标轴/标注不丢**
（数值的正误在 ``test_vdw.py`` 与验收档里管）。
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from assayer.analysis.plots import plot_interlayer_scan, plot_spacing_comparison


def _morse_curve(d0: float = 3.36, depth: float = 0.04, a: float = 1.6) -> tuple[list, list]:
    separations: list[float] = []
    energies: list[float] = []
    for index in range(7):
        separation = d0 - 0.3 + 0.1 * index
        basis = math.exp(-a * (separation - d0))
        separations.append(separation)
        energies.append(-9.0 + depth * (basis**2 - 2.0 * basis))
    return separations, energies


def test_interlayer_scan_plot_writes_a_png(tmp_path: Path) -> None:
    separations, energies = _morse_curve()
    target = tmp_path / "scan.png"
    path = plot_interlayer_scan(
        target,
        separations=separations,
        energies=energies,
        d0_ang=3.36,
        depth_ev_per_atom=0.04,
        morse_a=1.6,
        asymptote_ev_per_atom=-9.0,
        relaxed_ang=3.354,
        reference_ang=3.354,
        title="石墨 E(d)",
    )
    assert path == target
    assert target.is_file() and target.stat().st_size > 2000


def test_interlayer_scan_plot_works_without_a_fit(tmp_path: Path) -> None:
    separations, energies = _morse_curve()
    target = tmp_path / "no_fit.png"
    plot_interlayer_scan(
        target,
        separations=separations,
        energies=energies,
        d0_ang=3.36,
    )
    assert target.is_file()


def test_interlayer_scan_plot_refuses_mismatched_lengths(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        plot_interlayer_scan(
            tmp_path / "bad.png",
            separations=[3.0, 3.1, 3.2],
            energies=[-9.0],
            d0_ang=3.1,
        )


def test_spacing_comparison_plot_writes_a_png(tmp_path: Path) -> None:
    target = tmp_path / "spacings.png"
    path = plot_spacing_comparison(
        target,
        rows=[
            ("PBE（无校正）", 3.763),
            ("D3(0) IVDW=11", 3.441),
            ("D3(BJ) IVDW=12", 3.354),
            ("optB86b-vdW", 3.308),
        ],
        reference_lines=[("实验", 3.354)],
        title="石墨层间距",
    )
    assert path == target
    assert target.is_file() and target.stat().st_size > 2000


def test_spacing_comparison_plot_needs_rows(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        plot_spacing_comparison(tmp_path / "empty.png", rows=[])
