"""输运出图（P3-07）：有效质量双联图与输运三联图。

图只做两件事：**把误差源画出来**（窗口半径 → m* 的漂移）与**把 τ 的帽子戴在轴上**
（σ/τ、L 都明确带 /τ 或无量纲）。所以这里主要钉"输入不合法要报错"与"缺量时不画假零线"。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from assayer.analysis.plots import plot_effective_mass, plot_transport


def _mass_kwargs():
    distances = [0.0, 0.02, 0.04, 0.06]
    energies = [0.0, 1.5, 6.2, 14.0]
    return {
        "distances": distances,
        "energies": energies,
        "principal": (0.206, 0.207, 0.962),
        "windows": [
            (0.06, (0.206, 0.207, 0.962)),
            (0.045, (0.199, 0.199, 0.935)),
            (0.03, (0.199, 0.199, 0.916)),
        ],
        "conductivity_mass": 0.280,
        "dos_mass": 0.345,
    }


def test_effective_mass_plot_writes_a_figure(tmp_path: Path) -> None:
    target = tmp_path / "mass.png"
    path = plot_effective_mass(target, title="Si Δ 谷", **_mass_kwargs())
    assert path == target
    assert target.stat().st_size > 10_000


def test_effective_mass_plot_refuses_ragged_input(tmp_path: Path) -> None:
    kwargs = _mass_kwargs()
    kwargs["energies"] = kwargs["energies"][:-1]
    with pytest.raises(ValueError, match="长度"):
        plot_effective_mass(tmp_path / "bad.png", **kwargs)


def test_effective_mass_plot_refuses_empty(tmp_path: Path) -> None:
    kwargs = _mass_kwargs()
    kwargs["distances"] = []
    kwargs["energies"] = []
    with pytest.raises(ValueError, match="没有"):
        plot_effective_mass(tmp_path / "empty.png", **kwargs)


def test_effective_mass_plot_refuses_non_positive_mass(tmp_path: Path) -> None:
    kwargs = _mass_kwargs()
    kwargs["principal"] = (0.0, 0.2, 0.9)
    with pytest.raises(ValueError, match="主轴质量"):
        plot_effective_mass(tmp_path / "neg.png", **kwargs)


def test_transport_plot_writes_three_panels(tmp_path: Path) -> None:
    target = tmp_path / "transport.png"
    temperatures = [300.0, 400.0, 600.0]
    path = plot_transport(
        target,
        temperatures=temperatures,
        series=[
            (
                "n=-1e19",
                [-402.0, -413.0, -451.0],
                [3.24e20, 4.20e20, 5.16e20],
                [7.33, 7.72, 9.31],
            ),
            ("n=+1e19", [292.0, 338.0, 414.0], [5.75e20, 5.36e20, 5.37e20], [4.12, 5.61, 8.06]),
        ],
        title="Si 输运",
    )
    assert path == target
    assert target.stat().st_size > 10_000


def test_transport_plot_skips_missing_lorenz(tmp_path: Path) -> None:
    """没有 κ 时第三个面板写"没有 Lorenz 数"，不画一条假的零线。"""
    path = plot_transport(
        tmp_path / "no_lorenz.png",
        temperatures=[300.0],
        series=[("metal", [-1.6], [1.0e21], [])],
    )
    assert path.stat().st_size > 8_000


def test_transport_plot_refuses_length_mismatch(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="温度"):
        plot_transport(
            tmp_path / "bad.png",
            temperatures=[300.0, 400.0],
            series=[("x", [-1.0], [1.0], [])],
        )


def test_transport_plot_refuses_empty_series(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="曲线"):
        plot_transport(tmp_path / "empty.png", temperatures=[300.0], series=[])


def test_transport_plot_refuses_no_temperatures(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="温度点"):
        plot_transport(tmp_path / "noT.png", temperatures=[], series=[("x", [], [], [])])
