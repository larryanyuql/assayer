"""光学出图（ε₁/ε₂ + n/k/R + α 与 f 求和）回归：钉住口径，不钉像素。

图片内容不做像素断言（字体、matplotlib 版本都会漂移），但下面几件事是**物理口径**：

* ε₁ 过零是物理，**不能取绝对值**：纵轴必须真的出现负值区间；
* 吸收系数用**对数**纵轴（跨 6 个数量级，线性轴上吸收边会被压成一条直线）；
* 给了 ``f_sum_target`` 才画累计 ∫ωε₂dω 与目标线；
* 剪刀修正后的谱用虚线叠在**同一张面板**上（要看出吸收边平移了多少）；
* 长度不一致 / 能量不递增 / 空输入明确抛 ``ValueError``，不生成半张图。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from assayer.analysis.plots import plot_optics

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

ENERGIES = [index * 0.25 for index in range(104)]
EPS1 = [13.5 if energy < 2.5 else (5.0 if energy < 4.0 else -3.0) for energy in ENERGIES]
EPS2 = [0.0 if energy < 2.5 else (40.0 if energy < 4.0 else 3.0) for energy in ENERGIES]
ABSORPTION = [0.0 if energy < 2.5 else 10.0 ** (1.0 + energy) for energy in ENERGIES]
REFRACTIVE = [3.7 if energy < 2.5 else 1.2 for energy in ENERGIES]
EXTINCTION = [0.0 if energy < 2.5 else 2.0 for energy in ENERGIES]
REFLECTIVITY = [0.33 if energy < 2.5 else 0.55 for energy in ENERGIES]


def _contains_negative(values: list[float]) -> bool:
    return any(value < 0.0 for value in values)


def test_writes_png(tmp_path: Path):
    target = tmp_path / "optics.png"
    result = plot_optics(target, energies=ENERGIES, eps1=EPS1, eps2=EPS2, title="Si", onset=2.4)
    assert result == target
    assert target.read_bytes()[:8] == PNG_SIGNATURE
    assert target.stat().st_size > 10_000


def test_full_derived_panels_render(tmp_path: Path):
    target = tmp_path / "full.png"
    plot_optics(
        target,
        energies=ENERGIES,
        eps1=EPS1,
        eps2=EPS2,
        absorption=ABSORPTION,
        refractive=REFRACTIVE,
        extinction=EXTINCTION,
        reflectivity=REFLECTIVITY,
        f_sum_target=400.0,
        gap=[("直接带隙", 2.5), ("参考带隙", 3.4)],
        onset=2.4,
    )
    assert target.read_bytes()[:8] == PNG_SIGNATURE


def test_scissor_overlay_is_accepted(tmp_path: Path):
    target = tmp_path / "scissor.png"
    shifted1 = [value - 1.0 for value in EPS1]
    shifted2 = [max(value - 2.0, 0.0) for value in EPS2]
    plot_optics(
        target,
        energies=ENERGIES,
        eps1=EPS1,
        eps2=EPS2,
        scissor=(0.9, shifted1, shifted2),
        onset=2.4,
    )
    assert target.read_bytes()[:8] == PNG_SIGNATURE


def test_negative_real_part_is_plotted_not_absolute(tmp_path: Path):
    """ε₁ 的负值（等离激元区）必须保留：轴下限 < 0。"""
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    captured = {}
    original_close = plt.close

    def fake_close(figure=None):
        captured["figure"] = figure

    plt.close = fake_close
    try:
        plot_optics(tmp_path / "neg.png", energies=ENERGIES, eps1=EPS1, eps2=EPS2)
    finally:
        plt.close = original_close
    figure = captured["figure"]
    axes = figure.axes[0]
    assert axes.get_ylim()[0] < 0.0
    plt.close(figure)


def test_absorption_panel_uses_log_scale(tmp_path: Path):
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    captured = {}
    original_close = plt.close

    def fake_close(figure=None):
        captured["figure"] = figure

    plt.close = fake_close
    try:
        plot_optics(
            tmp_path / "log.png",
            energies=ENERGIES,
            eps1=EPS1,
            eps2=EPS2,
            absorption=ABSORPTION,
        )
    finally:
        plt.close = original_close
    figure = captured["figure"]
    assert figure.axes[2].get_yscale() == "log"
    plt.close(figure)


def test_energy_range_defaults_to_twenty_electronvolts(tmp_path: Path):
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    captured = {}
    original_close = plt.close

    def fake_close(figure=None):
        captured["figure"] = figure

    plt.close = fake_close
    try:
        plot_optics(tmp_path / "range.png", energies=ENERGIES, eps1=EPS1, eps2=EPS2)
    finally:
        plt.close = original_close
    figure = captured["figure"]
    assert figure.axes[0].get_xlim() == pytest.approx((0.0, 20.0))
    plt.close(figure)


def test_explicit_energy_range_is_honoured(tmp_path: Path):
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    captured = {}
    original_close = plt.close

    def fake_close(figure=None):
        captured["figure"] = figure

    plt.close = fake_close
    try:
        plot_optics(
            tmp_path / "range2.png",
            energies=ENERGIES,
            eps1=EPS1,
            eps2=EPS2,
            energy_range=(0.0, 10.0),
        )
    finally:
        plt.close = original_close
    figure = captured["figure"]
    assert figure.axes[0].get_xlim() == pytest.approx((0.0, 10.0))
    plt.close(figure)


def test_length_mismatch_is_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="长度"):
        plot_optics(tmp_path / "bad.png", energies=ENERGIES, eps1=EPS1[:-1], eps2=EPS2)


def test_non_increasing_energy_is_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="递增"):
        plot_optics(
            tmp_path / "bad.png",
            energies=[0.0, 1.0, 1.0, 2.0],
            eps1=[1.0, 1.0, 1.0, 1.0],
            eps2=[0.0, 0.0, 0.0, 0.0],
        )


def test_empty_input_is_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="为空"):
        plot_optics(tmp_path / "empty.png", energies=[], eps1=[], eps2=[])


def test_derived_length_mismatch_is_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="absorption"):
        plot_optics(
            tmp_path / "bad.png",
            energies=ENERGIES,
            eps1=EPS1,
            eps2=EPS2,
            absorption=ABSORPTION[:-1],
        )


def test_scissor_length_mismatch_is_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="等长"):
        plot_optics(
            tmp_path / "bad.png",
            energies=ENERGIES,
            eps1=EPS1,
            eps2=EPS2,
            scissor=(0.5, EPS1[:-1], EPS2),
        )
