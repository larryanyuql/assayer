"""光学分析（任务 P3-05）：从 ε(ω) 派生的量、KK 反演、剪刀修正、带隙错位。

这组测试盯的是**口径与自洽性**，不是"图好不好看"：

1. **n/k/α/R 的换算**：拿解析可算的 ε = (n+ik)² 反推，钉住单位（α 用 cm⁻¹）；
2. **KK 反演**：用洛伦兹振子（ε₁ 有解析式）验证——反演出来的 ε₁ 必须回到解析值。
   这条测试的价值在于：它把"网格够不够细"变成可量化的残差；
3. **剪刀修正**：吸收边必须真的移动到 Δ 处，且 ε₁ 用 KK 重算（不能平移 ε₁）；
   同时把代价（f 求和增加）显式记下来；
4. **带隙错位**：间接带隙材料必须给出"ε₂ 起点是直接带隙"的说明，剪刀量默认
   对直接带隙定义。
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from assayer.analysis.optics import (
    ABSORPTION_PER_EV_K,
    OpticalSpectrum,
    anisotropy,
    derived_optics,
    gap_mismatch,
    kk_consistency,
    kramers_kronig,
    optical_analysis,
    optical_onset,
    principal_static,
    scissor_shift,
    spectrum_from_blocks,
    sum_rule,
)
from assayer.engines.vasp.dielectric import parse_dielectric

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "optics"
SI = FIXTURES / "Si_dielectric.OUTCAR"


def _lorentz(
    *,
    omega0: float = 4.0,
    gamma: float = 0.3,
    strength: float = 10.0,
    points: int = 3001,
    maximum: float = 30.0,
) -> OpticalSpectrum:
    """单洛伦兹振子：ε = 1 + S/(ω₀²−ω²−iγω)，ε₁ 与 ε₂ 都有解析式。"""
    energies = [maximum * index / (points - 1) for index in range(points)]
    real: list[float] = []
    imag: list[float] = []
    for energy in energies:
        denominator = (omega0**2 - energy**2) ** 2 + (gamma * energy) ** 2
        real.append(1.0 + strength * (omega0**2 - energy**2) / denominator)
        imag.append(strength * gamma * energy / denominator)
    return OpticalSpectrum(
        label="lorentz", energies_ev=tuple(energies), real=tuple(real), imag=tuple(imag)
    )


def _spectrum(eps1: list[float], eps2: list[float], step: float = 0.5) -> OpticalSpectrum:
    return OpticalSpectrum(
        label="test",
        energies_ev=tuple(index * step for index in range(len(eps1))),
        real=tuple(eps1),
        imag=tuple(eps2),
    )


def _si_functions():
    from assayer.engines.vasp.dielectric import parse_dielectric_file

    return parse_dielectric_file(SI)


# ---------------------------------------------------------------------------
# n / k / α / R / 损失函数
# ---------------------------------------------------------------------------


def test_refractive_index_and_extinction_from_eps():
    spectrum = _spectrum([3.0, -3.0], [4.0, 4.0])  # n=2,k=1 与纯虚（k 大）
    derived = derived_optics(spectrum)
    assert derived.refractive_index[0] == pytest.approx(2.0)
    assert derived.extinction_coefficient[0] == pytest.approx(1.0)


def test_absorption_uses_inverse_centimetres():
    """α = 2Ek/(ħc)：n=3、k=1 时 α 应等于 1.01355e5 × E。"""
    spectrum = _spectrum([8.0, 8.0], [6.0, 6.0], step=2.0)  # ε=(3+i)²=8+6i
    derived = derived_optics(spectrum)
    assert derived.refractive_index[0] == pytest.approx(3.0, rel=1e-9)
    assert derived.extinction_coefficient[0] == pytest.approx(1.0, rel=1e-9)
    assert derived.absorption_cm[1] == pytest.approx(ABSORPTION_PER_EV_K * 2.0, rel=1e-9)


def test_reflectivity_of_transparent_dielectric():
    """ε = 4（n=2、k=0）→ R = ((2−1)/(2+1))² = 1/9。"""
    derived = derived_optics(_spectrum([4.0, 4.0], [0.0, 0.0]))
    assert derived.reflectivity[0] == pytest.approx(1.0 / 9.0)


def test_metal_like_negative_real_part_gives_large_reflectivity():
    derived = derived_optics(_spectrum([-20.0, -20.0], [1.0, 1.0]))
    assert derived.reflectivity[0] > 0.8
    assert derived.extinction_coefficient[0] > 3.0


def test_loss_function_peaks_near_zero_real_part():
    derived = derived_optics(_spectrum([0.5, 0.01, 5.0], [0.5, 0.01, 0.5]))
    assert derived.loss_function[1] > 40.0
    assert derived.loss_function[0] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Kramers-Kronig
# ---------------------------------------------------------------------------


def test_kramers_kronig_reproduces_lorentz_oscillator():
    spectrum = _lorentz()
    reconstructed = kramers_kronig(spectrum.energies_ev, spectrum.imag)
    # 只看 0–12 eV：远端是空带截断的地盘
    differences = [
        abs(reconstructed[index] - spectrum.real[index])
        for index, energy in enumerate(spectrum.energies_ev)
        if energy <= 12.0
    ]
    assert max(differences) < 0.35
    assert reconstructed[0] == pytest.approx(spectrum.real[0], abs=0.05)


def test_kk_consistency_reports_small_residual_for_smooth_spectrum():
    spectrum = _lorentz()
    check = kk_consistency(spectrum, window_ev=(0.0, 12.0))
    assert check.scaled_rms is not None
    assert check.scaled_rms < 0.05
    assert check.residual_max < 0.5


def test_kk_consistency_flags_coarse_real_data():
    """真实 0.4 eV 表的残差是 16%（网格欠采样），必须能被诊断出来。"""
    analysis = optical_analysis(_si_functions())
    assert analysis.kk is not None
    assert analysis.kk.scaled_rms is not None
    assert analysis.kk.scaled_rms > 0.1
    assert any("KK 一致性偏差" in note for note in analysis.diagnostics)


# ---------------------------------------------------------------------------
# f 求和与吸收边
# ---------------------------------------------------------------------------


def test_sum_rule_uses_outcar_plasma_frequency():
    functions = _si_functions()
    spectrum = spectrum_from_blocks(functions)
    rule = sum_rule(functions, spectrum)
    assert rule.expected_interband_ev2 == pytest.approx(math.pi / 2.0 * 253.733, rel=1e-4)
    assert rule.expected_valence_ev2 == pytest.approx(math.pi / 2.0 * 275.596, rel=1e-4)
    assert rule.ratio_interband == pytest.approx(0.964, abs=5e-3)
    assert rule.fraction_of_valence == pytest.approx(0.888, abs=5e-3)


def test_optical_onset_finds_first_threshold_crossing():
    spectrum = _spectrum([1.0] * 5, [0.0, 0.0, 8.0, 9.0, 10.0], step=1.0)
    assert optical_onset(spectrum) == pytest.approx(2.0)


def test_optical_onset_returns_none_for_flat_zero():
    assert optical_onset(_spectrum([1.0, 1.0], [0.0, 0.0])) is None


# ---------------------------------------------------------------------------
# 剪刀修正
# ---------------------------------------------------------------------------


def test_scissor_moves_absorption_edge_by_delta():
    spectrum = _spectrum([2.0] * 10, [0.0, 0.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0], step=1.0)
    shifted = scissor_shift(spectrum, 2.0)
    assert shifted.onset_before_ev == pytest.approx(2.0)
    assert shifted.onset_after_ev == pytest.approx(4.0)


def test_scissor_recomputes_real_part_by_kk():
    """ε₁ 必须是 KK 重算的，不能是平移的：平移后 ε₁(0) 要变小（带隙变大）。"""
    spectrum = _lorentz(points=801, maximum=20.0)
    shifted = scissor_shift(spectrum, 0.5)
    assert shifted.static_real_ev < shifted.static_real_unshifted_ev
    assert shifted.spectrum.real != spectrum.real
    assert shifted.derived.static_refractive_index == pytest.approx(
        math.sqrt(max(shifted.static_real_ev, 0.0)), rel=1e-6
    )


def test_scissor_records_f_sum_cost():
    spectrum = _lorentz(points=801, maximum=20.0)
    shifted = scissor_shift(spectrum, 0.5)
    assert shifted.f_sum_shift > 0.0
    assert any("f 求和增加" in note for note in shifted.notes)


# ---------------------------------------------------------------------------
# 带隙错位
# ---------------------------------------------------------------------------


def test_indirect_gap_gets_an_explanation():
    mismatch = gap_mismatch(
        fundamental_gap_ev=0.58,
        direct_gap_ev=2.57,
        gap_type="indirect",
        optical_onset_ev=2.40,
        onset_resolution_ev=0.4,
        reference_gap_ev=3.4,
    )
    assert mismatch.scissor_ev == pytest.approx(3.4 - 2.57)
    assert mismatch.reference_kind == "direct"
    assert any("声子辅助" in note for note in mismatch.notes)


def test_scissor_is_negative_when_functional_overestimates():
    mismatch = gap_mismatch(direct_gap_ev=3.0, gap_type="direct", reference_gap_ev=2.0)
    assert mismatch.scissor_ev == pytest.approx(-1.0)
    assert any("高估" in note for note in mismatch.notes)


def test_fundamental_reference_kind_uses_fundamental_gap():
    mismatch = gap_mismatch(
        fundamental_gap_ev=1.1,
        direct_gap_ev=3.4,
        gap_type="indirect",
        reference_gap_ev=1.17,
        reference_kind="fundamental",
    )
    assert mismatch.scissor_ev == pytest.approx(1.17 - 1.1, abs=1e-9)


def test_missing_direct_gap_falls_back_to_fundamental_with_note():
    mismatch = gap_mismatch(fundamental_gap_ev=1.0, reference_gap_ev=1.4)
    assert mismatch.scissor_ev == pytest.approx(0.4)
    assert any("下界" in note for note in mismatch.notes)


def test_onset_far_from_direct_gap_is_flagged():
    mismatch = gap_mismatch(
        direct_gap_ev=1.0,
        optical_onset_ev=3.0,
        onset_resolution_ev=0.4,
        gap_type="direct",
    )
    assert any("超过两格" in note for note in mismatch.notes)


# ---------------------------------------------------------------------------
# 各向异性与汇总
# ---------------------------------------------------------------------------


def test_principal_values_of_isotropic_tensor():
    values = principal_static(_si_functions())
    assert values == pytest.approx((13.517, 13.517, 13.517), abs=1e-3)
    assert anisotropy(_si_functions()) == pytest.approx(0.0, abs=1e-6)


def test_anisotropy_detected_on_diagonal_tensor():
    rows = [
        "     0.000000    1.000000    1.000000    2.000000    0.000000    0.000000    0.000000",
        "     0.500000    1.000000    1.000000    2.000000    0.000000    0.000000    0.000000",
    ]
    columns = "     E(ev)      X         Y         Z        XY        YZ        ZX"
    rule = "  " + "-" * 90
    text = "\n".join(
        [
            "   frequency dependent IMAGINARY DIELECTRIC FUNCTION (independent particle, "
            "no local field effects) density-density",
            columns,
            rule,
            *rows,
            "   frequency dependent      REAL DIELECTRIC FUNCTION (independent particle, "
            "no local field effects) density-density",
            columns,
            rule,
            *rows,
        ]
    )
    functions = parse_dielectric(text)
    values = principal_static(functions)
    assert values[0] == pytest.approx(2.0)
    assert values[-1] == pytest.approx(1.0)
    # (max−min)/mean = (2−1)/((2+1+1)/3) = 0.75
    assert anisotropy(functions) == pytest.approx(0.75, rel=1e-6)


def test_optical_analysis_on_real_si_fixture():
    analysis = optical_analysis(_si_functions())
    assert analysis.variant == "density-density"
    assert analysis.static_real_ev == pytest.approx(13.517, abs=1e-3)
    assert analysis.onset_ev == pytest.approx(2.40, abs=0.01)
    assert analysis.derived.static_refractive_index == pytest.approx(
        math.sqrt(analysis.static_real_ev), rel=1e-9
    )
    assert analysis.sum_rule is not None
    assert analysis.sum_rule.ratio_interband == pytest.approx(0.964, abs=5e-3)


def test_optical_analysis_with_reference_gap_builds_scissor():
    analysis = optical_analysis(
        _si_functions(),
        reference_gap_ev=3.4,
        gap_info={"fundamental_gap_ev": 0.578, "direct_gap_ev": 2.566, "gap_type": "indirect"},
    )
    assert analysis.gap is not None
    assert analysis.scissor is not None
    assert analysis.scissor.delta_ev == pytest.approx(3.4 - 2.566, abs=1e-6)
    assert analysis.scissor.static_real_ev < analysis.static_real_ev


def test_optical_analysis_without_reference_gap_has_no_scissor():
    analysis = optical_analysis(_si_functions())
    assert analysis.scissor is None
    assert analysis.gap is None


def test_component_spectrum_keeps_direction():
    from assayer.analysis.optics import component_spectrum

    spectrum = component_spectrum(_si_functions(), "zz")
    assert spectrum.label == "zz"
    assert spectrum.real[0] == pytest.approx(13.517, abs=1e-3)
