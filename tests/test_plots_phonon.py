"""声子出图（色散 + DOS + 热学）回归：只钉"文件生成、不崩、物理口径没被改坏"。

图片内容与像素不做断言（字体、抗锯齿、matplotlib 版本都会让它随环境漂移），
但下面几件事是**物理口径**，必须钉住：

* 负频不抛异常，而且真的用红色画在 ``f = 0`` 下方（纵轴下限 < 0）；
* DOS 面板与色散共享频率轴，给了就多一个面板；
* 高对称点标签的 LaTeX 写法转成希腊字母；
* 空输入 / 长度不一致明确抛 ``ValueError``，不生成半张图。

函数内部会 ``plt.close(fig)``，所以需要看 Figure 的用例用
:func:`_captured_figure` 临时拦截 ``pyplot.close``，测试结束再真正关掉。
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path

import pytest

from assayer.analysis.plots import plot_phonon_dispersion, plot_phonon_thermal

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

DISTANCES = [0.0, 0.25, 0.5, 0.75, 1.0]
MARKERS = [("Γ", 0.0), ("X", 0.5), ("W", 1.0)]
FREQUENCIES = [
    [0.0, 4.0, 6.0, 8.0],
    [1.2, 4.6, 6.4, 8.4],
    [2.1, 5.3, 6.9, 8.9],
    [1.1, 4.8, 6.5, 8.5],
    [0.0, 4.2, 6.1, 8.1],
]
DOS = (
    [-2.0, -0.5, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
    [0.0, 0.0, 1.0, 2.0, 3.0, 2.0, 1.5, 2.5, 3.5, 2.0, 1.0, 0.5],
)
THERMAL = (
    [300.0, 600.0, 900.0],
    [8.0, 20.0, 23.5],
    [-2.0, -12.0, -30.0],
)


@contextlib.contextmanager
def _captured_figure() -> Iterator[dict[str, object]]:
    """临时拦截 ``pyplot.close``，让用例能检查 Figure；退出时恢复并清理。"""
    from assayer.analysis.plots import _load_pyplot

    pyplot = _load_pyplot()
    captured: dict[str, object] = {}
    original_close = pyplot.close

    def _capture(figure=None):
        captured["figure"] = figure

    pyplot.close = _capture
    try:
        yield captured
    finally:
        pyplot.close = original_close
        pyplot.close("all")


def _assert_png(target: Path, directory: Path, *, minimum: int = 10_000) -> bytes:
    """返回值、落盘位置、PNG magic 与非空大小。"""
    assert isinstance(target, Path)
    assert target.parent == directory
    assert target.is_file()
    payload = target.read_bytes()
    assert payload.startswith(PNG_SIGNATURE)
    assert len(payload) > minimum
    return payload


# ---------------------------------------------------------------------------
# 色散
# ---------------------------------------------------------------------------


def test_dispersion_only_writes_nonempty_png(tmp_path):
    target = plot_phonon_dispersion(
        tmp_path / "dispersion.png",
        distances=DISTANCES,
        frequencies=FREQUENCIES,
        markers=MARKERS,
    )
    _assert_png(target, tmp_path)


def test_dispersion_with_dos_and_thermal_has_three_panels(tmp_path):
    with _captured_figure() as captured:
        target = plot_phonon_dispersion(
            tmp_path / "dispersion_full.png",
            distances=DISTANCES,
            frequencies=FREQUENCIES,
            markers=MARKERS,
            dos=DOS,
            thermal=THERMAL,
        )
    _assert_png(target, tmp_path)
    figure = captured["figure"]
    assert figure is not None
    # 色散 + DOS + 热学（twinx 再算一根）
    assert len(figure.axes) >= 3


def test_dispersion_dos_output_differs_from_plain(tmp_path):
    plain = plot_phonon_dispersion(
        tmp_path / "plain.png",
        distances=DISTANCES,
        frequencies=FREQUENCIES,
        markers=MARKERS,
    )
    with_dos = plot_phonon_dispersion(
        tmp_path / "with_dos.png",
        distances=DISTANCES,
        frequencies=FREQUENCIES,
        markers=MARKERS,
        dos=DOS,
    )
    plain_payload = _assert_png(plain, tmp_path)
    dos_payload = _assert_png(with_dos, tmp_path)
    assert plain_payload != dos_payload


def test_negative_frequencies_are_drawn_below_zero(tmp_path):
    imaginary = [list(row) for row in FREQUENCIES]
    imaginary[1][0] = -1.5
    imaginary[2][0] = -3.0
    imaginary[3][0] = -1.0

    with _captured_figure() as captured:
        target = plot_phonon_dispersion(
            tmp_path / "imaginary.png",
            distances=DISTANCES,
            frequencies=imaginary,
            markers=MARKERS,
        )
    _assert_png(target, tmp_path)
    figure = captured["figure"]
    assert figure is not None
    axes = figure.axes[0]
    colors = {line.get_color() for line in axes.get_lines()}
    assert "#d62728" in colors  # imaginary modes
    assert "#1f77b4" in colors  # real modes
    assert axes.get_ylim()[0] < 0.0


def test_dispersion_rejects_mismatched_row_count(tmp_path):
    target = tmp_path / "mismatch.png"
    with pytest.raises(ValueError, match="不一致"):
        plot_phonon_dispersion(
            target,
            distances=[0.0, 0.5, 1.0],
            frequencies=[[1.0, 2.0], [1.0, 2.0]],
            markers=MARKERS,
        )
    assert not target.exists()


def test_dispersion_rejects_empty_distances(tmp_path):
    target = tmp_path / "empty_distances.png"
    with pytest.raises(ValueError, match="distances 为空"):
        plot_phonon_dispersion(
            target,
            distances=[],
            frequencies=[],
            markers=MARKERS,
        )
    assert not target.exists()


def test_dispersion_rejects_empty_frequencies(tmp_path):
    with pytest.raises(ValueError, match="frequencies 为空"):
        plot_phonon_dispersion(
            tmp_path / "empty_frequencies.png",
            distances=DISTANCES,
            frequencies=[],
            markers=MARKERS,
        )


def test_dispersion_rejects_empty_markers(tmp_path):
    with pytest.raises(ValueError, match="markers 为空"):
        plot_phonon_dispersion(
            tmp_path / "empty_markers.png",
            distances=DISTANCES,
            frequencies=FREQUENCIES,
            markers=[],
        )


def test_latex_marker_labels_become_greek(tmp_path):
    with _captured_figure() as captured:
        plot_phonon_dispersion(
            tmp_path / "labels.png",
            distances=[0.0, 0.5, 1.0],
            frequencies=[[0.0, 5.0], [1.0, 6.0], [0.0, 5.0]],
            markers=[(r"\Gamma", 0.0), (r"$\Delta$", 0.5), ("X", 1.0)],
        )
    figure = captured["figure"]
    assert figure is not None
    labels = [tick.get_text() for tick in figure.axes[0].get_xticklabels()]
    assert labels == ["Γ", "Δ", "X"]


def test_invalid_extension_raises_and_writes_nothing(tmp_path):
    target = tmp_path / "dispersion.txt"
    with pytest.raises(ValueError):
        plot_phonon_dispersion(
            target,
            distances=DISTANCES,
            frequencies=FREQUENCIES,
            markers=MARKERS,
        )
    assert not target.exists()


# ---------------------------------------------------------------------------
# 热学
# ---------------------------------------------------------------------------


def test_thermal_with_entropy_writes_png(tmp_path):
    with _captured_figure() as captured:
        target = plot_phonon_thermal(
            tmp_path / "thermal.png",
            temperatures_k=[300.0, 600.0, 900.0],
            cv_j_per_mol_atom_k=[8.0, 20.0, 23.5],
            free_energy_kj_per_mol_cell=[-2.0, -12.0, -30.0],
            entropy_j_per_mol_cell_k=[5.0, 18.0, 28.0],
            title="Si 热学",
        )
    _assert_png(target, tmp_path)
    figure = captured["figure"]
    assert figure is not None
    # Cv/F 两根轴 + S 的偏移轴
    assert len(figure.axes) >= 3


def test_thermal_without_entropy_does_not_crash(tmp_path):
    target = plot_phonon_thermal(
        tmp_path / "thermal_no_entropy.png",
        temperatures_k=[300.0, 600.0],
        cv_j_per_mol_atom_k=[8.0, 20.0],
        free_energy_kj_per_mol_cell=[-2.0, -12.0],
        entropy_j_per_mol_cell_k=None,
    )
    _assert_png(target, tmp_path)


def test_thermal_single_temperature_point(tmp_path):
    target = plot_phonon_thermal(
        tmp_path / "thermal_single.png",
        temperatures_k=[300.0],
        cv_j_per_mol_atom_k=[8.0],
        free_energy_kj_per_mol_cell=[-2.0],
    )
    _assert_png(target, tmp_path)


def test_thermal_rejects_mismatched_lengths(tmp_path):
    target = tmp_path / "thermal_mismatch.png"
    with pytest.raises(ValueError, match="长度必须一致"):
        plot_phonon_thermal(
            target,
            temperatures_k=[300.0, 600.0],
            cv_j_per_mol_atom_k=[8.0],
            free_energy_kj_per_mol_cell=[-2.0, -12.0],
        )
    assert not target.exists()


def test_thermal_rejects_empty_temperatures(tmp_path):
    with pytest.raises(ValueError, match="temperatures_k 为空"):
        plot_phonon_thermal(
            tmp_path / "thermal_empty.png",
            temperatures_k=[],
            cv_j_per_mol_atom_k=[],
            free_energy_kj_per_mol_cell=[],
        )
