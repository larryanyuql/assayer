"""P1-A4 回归：金属光学谱不得被施加剪刀量。

夹具是一条**解析的 Lorentz 振子介电函数** ε(ω)=1+A·ω₀²/(ω₀²−ω²−iγω)，
ε₁/ε₂ 直接从解析式取值（不经过实现里的 KK），所以"剪没剪"可以只看
`optical_analysis(...).scissor` 是否为空以及吸收边是否移动。

口径（A-4）：
* 金属（``gap_info["is_metal"]=True``）：没有可跃迁带隙，剪刀量无定义 ⇒
  不剪（无论 Δ 来自 auto 还是显式 ``scissor_ev``），并留下"金属/无效"的诊断；
* 半导体：Δ = 参考带隙 − 直接带隙 = 1.48 − 0.5 = 0.98 eV 按定义施加；
* 非金属但没有任何带隙信息：不剪，并在 gap/mismatch note 里说明原因。
"""

from __future__ import annotations

import math

import pytest

from assayer.analysis.optics import (
    gap_mismatch,
    optical_analysis,
    spectrum_from_blocks,
)
from assayer.models.dielectric import DielectricBlock, DielectricFunctions

#: Lorentz 振子参数：ω₀=1.0 eV、γ=0.3 eV、振子强度 A=6（ε₂ 的吸收边在 0.6 eV 附近）。
_OMEGA_0 = 1.0
_GAMMA = 0.3
_STRENGTH = 6.0
_POINTS = 101
_MAXIMUM_EV = 10.0


def _lorentz_functions() -> DielectricFunctions:
    """解析 Lorentz 振子 ε₁/ε₂（独立于实现，用来做"真形状"光学数据）。"""
    energies = [round(_MAXIMUM_EV * index / (_POINTS - 1), 6) for index in range(_POINTS)]
    real: list[float] = []
    imag: list[float] = []
    for energy in energies:
        denom = (_OMEGA_0**2 - energy**2) ** 2 + (_GAMMA * energy) ** 2
        real.append(1.0 + _STRENGTH * _OMEGA_0**2 * (_OMEGA_0**2 - energy**2) / denom)
        imag.append(_STRENGTH * _OMEGA_0**2 * _GAMMA * energy / denom)
    zeros = tuple([0.0] * _POINTS)
    return DielectricFunctions(
        blocks=(
            DielectricBlock(
                kind="imag",
                variant="density-density",
                energies_ev=tuple(energies),
                components={
                    "xx": tuple(imag),
                    "yy": tuple(imag),
                    "zz": tuple(imag),
                    "xy": zeros,
                    "yz": zeros,
                    "zx": zeros,
                },
                first_line=1,
            ),
            DielectricBlock(
                kind="real",
                variant="density-density",
                energies_ev=tuple(energies),
                components={
                    "xx": tuple(real),
                    "yy": tuple(real),
                    "zz": tuple(real),
                    "xy": zeros,
                    "yz": zeros,
                    "zx": zeros,
                },
                first_line=1,
            ),
        )
    )


#: 金属的 gap_info（真实调用链 ``_read_gap`` 的形状：金属的 direct_gap 是占据数切分差）。
_METAL_GAP = {
    "fundamental_gap_ev": 0.0,
    "direct_gap_ev": 0.5,
    "gap_type": None,
    "is_metal": True,
}
#: 半导体的 gap_info：直接带隙 0.5 eV。
_SEMICONDUCTOR_GAP = {
    "fundamental_gap_ev": 0.5,
    "direct_gap_ev": 0.5,
    "gap_type": "direct",
    "is_metal": False,
}


def test_metal_does_not_get_scissor_from_direct_gap() -> None:
    """金属 + direct_gap=0.5 + 参考带隙 1.48：旧实现会剪 +0.98 eV，现在必须不剪。"""
    functions = _lorentz_functions()
    analysis = optical_analysis(functions, reference_gap_ev=1.48, gap_info=_METAL_GAP)

    assert analysis.gap is not None
    assert analysis.gap.is_metal is True
    assert analysis.gap.scissor_ev is None, "金属的剪刀量必须无定义"
    assert analysis.scissor is None, "金属谱不得被剪刀"
    assert any("金属" in note and "剪刀量无定义" in note for note in analysis.gap.notes)
    # 谱本身逐点未变（没有被刚性平移）
    assert analysis.spectrum.imag == spectrum_from_blocks(functions).imag


def test_metal_ignores_explicit_scissor_with_diagnostic() -> None:
    """显式给 scissor_ev=0.98 也一样拒绝：金属的 is_metal 压过一切剪刀来源。"""
    analysis = optical_analysis(
        _lorentz_functions(),
        scissor_ev=0.98,
        gap_info=_METAL_GAP,
    )
    assert analysis.scissor is None
    assert any("已忽略给定的" in message and "金属" in message for message in analysis.diagnostics)


def test_semiconductor_applies_scissor_of_reference_minus_direct_gap() -> None:
    """半导体 + direct_gap=0.5 + 参考 1.48 ⇒ Δ=0.98 eV 按定义施加，吸收边右移。"""
    analysis = optical_analysis(
        _lorentz_functions(), reference_gap_ev=1.48, gap_info=_SEMICONDUCTOR_GAP
    )
    assert analysis.gap is not None
    assert analysis.gap.scissor_ev == pytest.approx(1.48 - 0.5)
    assert analysis.scissor is not None
    assert analysis.scissor.delta_ev == pytest.approx(0.98)
    assert analysis.scissor.onset_before_ev is not None
    assert analysis.scissor.onset_after_ev is not None
    # 网格步长 0.1 eV：吸收边应移动约一个 Δ
    assert analysis.scissor.onset_after_ev - analysis.scissor.onset_before_ev == pytest.approx(
        0.98, abs=0.11
    )


def test_nonmetal_without_gap_does_not_scissor_and_explains() -> None:
    """非金属但没有任何带隙信息：不剪，并写明"没有可用的计算带隙"。"""
    analysis = optical_analysis(
        _lorentz_functions(),
        reference_gap_ev=1.48,
        gap_info={"is_metal": False, "gap_type": None},
    )
    assert analysis.gap is not None
    assert analysis.gap.scissor_ev is None
    assert analysis.scissor is None
    assert any("没有可用的计算带隙" in note for note in analysis.gap.notes)


def test_gap_mismatch_metal_signature_keeps_onset_comparison_off() -> None:
    """gap_mismatch 的金属路径：不给剪刀量，也不拿 ε₂ 起点去和"直接带隙"比较。"""
    mismatch = gap_mismatch(
        direct_gap_ev=0.5,
        optical_onset_ev=3.0,
        onset_resolution_ev=0.05,
        reference_gap_ev=1.48,
        is_metal=True,
    )
    assert mismatch.is_metal is True
    assert mismatch.scissor_ev is None
    assert mismatch.reference_kind == "direct"
    assert not any("超过两格" in note for note in mismatch.notes)
    assert any("金属" in note for note in mismatch.notes)


def test_cli_scissor_auto_skips_metal() -> None:
    """CLI 的 --scissor auto 调用链（A-4 的最小适配）：金属不产生剪刀量。"""
    from assayer.cli.commands.optics import _scissor_value

    assert _scissor_value("auto", 1.48, _METAL_GAP, "direct") is None
    assert _scissor_value("auto", 1.48, _SEMICONDUCTOR_GAP, "direct") == pytest.approx(0.98)
    # 显式数值仍原样透传（拒绝由 analysis 层做，并留诊断）
    assert _scissor_value("0.5", 1.48, _METAL_GAP, "direct") == pytest.approx(0.5)
    assert _scissor_value("none", 1.48, _METAL_GAP, "direct") == pytest.approx(0.0)


def test_lorentz_fixture_is_physically_shaped() -> None:
    """夹具自检：ε₂ 在 0 频为 0、峰值在 ω₀ 附近；吸收边落在 0–2 eV（真实形状，不是常数）。"""
    spectrum = spectrum_from_blocks(_lorentz_functions())
    assert spectrum.imag[0] == pytest.approx(0.0)
    peak_index = max(range(len(spectrum.imag)), key=lambda index: spectrum.imag[index])
    peak_energy = spectrum.energies_ev[peak_index]
    assert peak_energy == pytest.approx(_OMEGA_0, abs=0.3)
    assert math.isclose(spectrum.real[0], 1.0 + _STRENGTH, rel_tol=1e-6)
