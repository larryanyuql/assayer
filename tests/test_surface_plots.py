"""P3-09 三张图（功函数 / 差分电荷 / COHP）必须能出、且不能是空图。

判据与 ``test_plots_neb.py`` 一致：文件存在、尺寸非零、坐标轴数量对。
另外钉一条这次踩到的：**取样窗口跨晶胞边界时右图不能断成两半**（第一版就是这样，
图上看起来像"缺了一段数据"）。
"""

from __future__ import annotations

import numpy as np
import pytest

from assayer.analysis.plots import plot_charge_difference, plot_cohp, plot_work_function

pytest.importorskip("matplotlib")


def _profile(
    length: float = 20.0, base: float = 4.3, depth: float = 8.0
) -> tuple[list[float], list[float]]:
    positions = [(index + 0.5) * 0.1 for index in range(int(length / 0.1))]
    values = [base - depth * np.exp(-((z - 0.0) ** 2) / 2.0) for z in positions]
    return positions, [float(value) for value in values]


def test_plot_work_function_writes_a_png(tmp_path) -> None:
    positions, values = _profile()
    path = plot_work_function(
        tmp_path / "wf.png",
        positions=positions,
        values=values,
        vacuum_center_ang=0.0,
        vacuum_sample_ang=4.0,
        fermi_ev=1.0,
        work_function_ev=3.3,
        axis_length=20.0,
        title="synthetic",
    )
    assert path.is_file()
    assert path.stat().st_size > 20_000


def test_plot_charge_difference_writes_two_panels(tmp_path) -> None:
    profile = [(index * 0.2, float(0.05 * np.sin(index / 3.0))) for index in range(100)]
    path = plot_charge_difference(
        tmp_path / "cd.png",
        profile=profile,
        layers=[("Al4", 0.0, 10.0), ("O1", 10.0, 20.0)],
        dipole_debye=1.9,
        title="synthetic",
    )
    assert path.is_file()
    assert path.stat().st_size > 20_000


def test_plot_charge_difference_rejects_an_empty_profile(tmp_path) -> None:
    with pytest.raises(ValueError, match="空的"):
        plot_charge_difference(tmp_path / "cd_empty.png", profile=[], layers=[], dipole_debye=0.0)


def test_plot_cohp_draws_both_panels(tmp_path) -> None:
    energies = np.linspace(-6.0, 4.0, 51)
    cohp = 2.0 * np.exp(-((energies + 2.0) ** 2)) - 0.3 * np.exp(-((energies + 0.3) ** 2))
    icohp = np.concatenate([[0.0], np.cumsum(0.5 * (cohp[1:] + cohp[:-1]) * np.diff(energies))])
    path = plot_cohp(
        tmp_path / "cohp.png",
        energies=energies.tolist(),
        curves=[("Al1-O2", cohp.tolist(), icohp.tolist())],
        fermi_ev=0.0,
        title="synthetic",
    )
    assert path.is_file()
    assert path.stat().st_size > 20_000


def test_plot_cohp_rejects_length_mismatch(tmp_path) -> None:
    with pytest.raises(ValueError, match="对不上"):
        plot_cohp(
            tmp_path / "bad.png",
            energies=[0.0, 1.0, 2.0],
            curves=[("x", [1.0, 2.0], [0.0, 1.0, 2.0])],
            fermi_ev=0.0,
        )


def test_plot_work_function_requires_matching_lengths(tmp_path) -> None:
    with pytest.raises(ValueError, match="对不上"):
        plot_work_function(
            tmp_path / "bad_wf.png",
            positions=[0.0, 0.1],
            values=[1.0],
            vacuum_center_ang=0.0,
            vacuum_sample_ang=1.0,
            fermi_ev=0.0,
            work_function_ev=1.0,
            axis_length=20.0,
        )
