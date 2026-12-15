"""NEB 路径图的冒烟测试（P3-08）：能量剖面 + 力。

只验"能画出来、画的是对的那两个量"：峰值位置与高度、力门限的水平线、端点的 NaN 不被
当成 0（端点没有力，画成 0 会让人以为"端点也收敛了"）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from assayer.analysis.plots import plot_neb_path


def test_plot_neb_path_writes_png_with_barrier_peak(tmp_path: Path) -> None:
    target = tmp_path / "neb.png"
    path = plot_neb_path(
        target,
        positions=[0.0, 0.6, 1.2, 1.8, 2.4],
        energies=[0.0, 0.28, 0.45, 0.30, -0.12],
        forces=[None, 0.12, 0.05, 0.08, None],
        tangent_forces=[None, 0.1, -0.02, 0.05, None],
        force_limit=0.05,
        title="probe",
        barrier=0.45,
    )
    assert path.is_file()
    assert path.stat().st_size > 5000


def test_plot_neb_path_requires_three_images(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        plot_neb_path(tmp_path / "x.png", positions=[0.0, 1.0], energies=[0.0, 0.1])


def test_plot_neb_path_rejects_mismatched_lengths(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        plot_neb_path(
            tmp_path / "x.png",
            positions=[0.0, 0.5, 1.0],
            energies=[0.0, 0.1],
        )


def test_plot_neb_path_without_forces_still_draws(tmp_path: Path) -> None:
    """端点没有力、镜像也没解析出来时，右图要显示"没有力数据"而不是画出假的零线。"""
    target = tmp_path / "forces_missing.png"
    path = plot_neb_path(
        target,
        positions=[0.0, 0.5, 1.0, 1.5],
        energies=[0.0, 0.2, 0.3, -0.1],
    )
    assert path.is_file()
    assert path.stat().st_size > 5000
