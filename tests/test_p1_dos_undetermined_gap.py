"""P1-A3 回归：DOS 一侧无态时必须报"无法判定"，不再用 gap=0.0 / 非金属冒充结论。

夹具是**构造的真实形状数据**（矩形带边的总 DOS，模拟 DOSCAR 的能量网格），
预期值全部可解析手算：价带 [-3, -1] eV、导带 [1, 3] eV ⇒ 带隙 = 2.00 eV；
带边恰好落在能量网格点上，所以 `gap_from_dos` 给出的 vbm/cbm 与 2.00 都是
可手算的精确值，而不是实现自己算出来的数。
"""

from __future__ import annotations

import pytest

from assayer.analysis.dos import gap_from_dos, summarize_dos
from assayer.models.electronic import DosData

#: 能量网格：-6…6 eV，步长 0.25（-1、0、1 等带边都在网格点上）。
_ENERGIES = [round(-6.0 + 0.25 * index, 2) for index in range(49)]


def _dos(values: list[float], *, efermi: float | None = 0.0) -> DosData:
    return DosData(
        nedos=len(_ENERGIES),
        efermi=efermi,
        energies=_ENERGIES,
        total={"up": values},
        integrated={"up": [0.0] * len(_ENERGIES)},
    )


def _bands(*intervals: tuple[float, float], height: float = 0.5) -> list[float]:
    """分段常数 DOS：只有给定能量区间内有态（区间是闭区间，模拟 VASP 的采样点）。"""
    return [
        height if any(start <= energy <= stop for start, stop in intervals) else 0.0
        for energy in _ENERGIES
    ]


# ---------------------------------------------------------------------------
# 一侧无态 ⇒ undetermined（A-3 的核心断言）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "case"),
    [
        (_bands((-4.0, -1.0)), "窗口上侧无态：导带被 EMAX 截掉（宽禁带绝缘体的典型情形）"),
        (_bands((1.0, 4.0)), "窗口下侧无态：价带被 EMIN 截掉"),
    ],
)
def test_one_side_without_states_is_undetermined_not_zero(values: list[float], case: str) -> None:
    gap = gap_from_dos(_dos(values))

    assert gap.undetermined is True, case
    assert gap.gap_ev is None, "无法判定时不得回退成 0.0 eV"
    assert gap.is_metal is None, "没有证据时不得断言非金属"
    assert gap.vbm_ev is None and gap.cbm_ev is None
    assert gap.reason is not None and "窗口一侧无态" in gap.reason


def test_efermi_outside_energy_window_is_undetermined() -> None:
    """E_F 取错源落在窗口外（例如 30 eV）：同样是无法判定，不是零带隙。"""
    gap = gap_from_dos(_dos(_bands((-4.0, -1.0), (1.0, 4.0)), efermi=30.0))
    assert gap.undetermined is True
    assert gap.gap_ev is None
    assert gap.is_metal is None


# ---------------------------------------------------------------------------
# 两侧有态：解析带隙 / 金属路径不回归
# ---------------------------------------------------------------------------


def test_two_sided_states_give_analytic_gap() -> None:
    """价带 [-3,-1]、导带 [1,3]、E_F=0 ⇒ 带隙 = 1−(−1) = 2.00 eV。"""
    gap = gap_from_dos(_dos(_bands((-3.0, -1.0), (1.0, 3.0))))

    assert gap.undetermined is False
    assert gap.is_metal is False
    assert gap.gap_ev == pytest.approx(2.00)
    assert gap.vbm_ev == pytest.approx(-1.0)
    assert gap.cbm_ev == pytest.approx(1.0)


def test_fermi_surface_crossing_band_is_metal() -> None:
    """占据带跨过 E_F（[-3,1] 连续有态）⇒ 金属，gap_ev=0.0 是真实结论而不是兜底。"""
    gap = gap_from_dos(_dos(_bands((-3.0, 1.0))))

    assert gap.undetermined is False
    assert gap.is_metal is True
    assert gap.gap_ev == pytest.approx(0.0)


def test_spin_channel_view_also_reports_undetermined() -> None:
    """显式只看一个自旋通道时，契约相同（半金属/单通道核对路径）。"""
    gap = gap_from_dos(_dos(_bands((-4.0, -1.0))), spin="up")
    assert gap.undetermined is True
    assert gap.gap_ev is None


# ---------------------------------------------------------------------------
# summarize_dos / CLI 渲染：不得再出现 "0.0000 eV（非金属）"
# ---------------------------------------------------------------------------


def test_summarize_dos_writes_explicit_undetermined_marker() -> None:
    summary = summarize_dos(_dos(_bands((-4.0, -1.0))))
    gap = summary["gap_from_dos"]
    assert gap["undetermined"] is True
    assert gap["gap_ev"] is None
    assert gap["is_metal"] is None
    assert gap["reason"] and "窗口一侧无态" in gap["reason"]


def test_summarize_dos_keeps_numeric_gap_when_determined() -> None:
    gap = summarize_dos(_dos(_bands((-3.0, -1.0), (1.0, 3.0))))["gap_from_dos"]
    assert gap["undetermined"] is False
    assert gap["gap_ev"] == pytest.approx(2.00)
    assert gap["is_metal"] is False


def test_cli_dos_text_renders_uncertainty_without_zero_gap() -> None:
    """A-3 的 CLI 口径：不确定就写"不确定（窗口一侧无态）"，不给 0 值/非金属。"""
    from assayer.cli.commands.plot import _dos_text

    text = _dos_text(summarize_dos(_dos(_bands((-4.0, -1.0)))))
    assert "不确定" in text
    assert "窗口一侧无态" in text
    assert "DOS 带隙 0.0000" not in text  # E_F 本身可以是 0.0000，带隙不能
    assert "非金属" not in text

    determined = _dos_text(summarize_dos(_dos(_bands((-3.0, -1.0), (1.0, 3.0)))))
    assert "DOS 带隙 2.0000 eV（非金属）" in determined
