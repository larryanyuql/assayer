"""P3-04 声子热学与虚频判据的单元测试。

测试策略：**先钉住物理极限，再钉住数值稳定**。

* 高温回到 Dulong-Petit（``3R``）、低温 ``Cv → 0``、``T → 0`` 时 ``F → ZPE``——这三条
  能抓住频率单位（THz 少乘 ``1e12``）、``h``/``k_B`` 用错、每原胞/每摩尔原子换算错位；
* ``S = -dF/dT`` 与 ``U = F + T·S`` 是热力学恒等式，用中心差分和字段自洽性独立验证；
* 大 ``x``（ν=300 THz, T=1 K）与极小 ``x``（ν=1e-6 THz）分别钉住 ``exp`` 溢出与
  ``1-e^{-x}`` 相消这两类数值事故；
* DOS 的归一化（``∫dos df = 3N``）与 Einstein 峰位、稳定性判据的容差语义各自独立断言。

频率数组的形状统一为 ``(n_qpoints, n_branches)``，单位 THz；测试里 ``n_atoms_primitive``
与 ``n_branches = 3N`` 一致（``N=1`` 时 3 个分支）。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from assayer.analysis.phonon_thermal import (
    GAS_CONSTANT_J_PER_MOL_K,
    KB_EV_PER_K,
    ThermalProperties,
    phonon_dos,
    phonon_stability,
    thermal_properties,
)

#: 一摩尔原子的高温热容极限，J/(mol·K)。
DULONG_PETIT = 3.0 * GAS_CONSTANT_J_PER_MOL_K


def _einstein(
    frequency_thz: float = 5.0,
    n_qpoints: int = 4,
    n_branches: int = 3,
) -> np.ndarray:
    """爱因斯坦模型：所有 q 点、所有分支都是同一个频率。"""
    return np.full((n_qpoints, n_branches), frequency_thz, dtype=np.float64)


# ---------------------------------------------------------------------------
# 1–7：热学性质与数值稳定
# ---------------------------------------------------------------------------


def test_einstein_high_temperature_recovers_dulong_petit() -> None:
    """高温下每摩尔原子热容必须回到 3R（相对误差 < 2%）。"""
    result = thermal_properties(
        _einstein(frequency_thz=5.0),
        temperatures_k=[3000.0],
        n_atoms_primitive=1,
    )
    point = result.points[0]
    assert point.cv_j_per_mol_atom_k == pytest.approx(DULONG_PETIT, rel=0.02)
    # 每原胞热容是 3N·k_B（N=1 时 3k_B）
    assert point.cv_ev_per_cell_k == pytest.approx(3.0 * KB_EV_PER_K, rel=0.02)


def test_low_temperature_heat_capacity_vanishes() -> None:
    """T=1 K 时热容应比高温值小很多个数量级，且绝对值 < 1e-3 eV/K。"""
    low = thermal_properties(_einstein(), temperatures_k=[1.0], n_atoms_primitive=1).points[0]
    high = thermal_properties(_einstein(), temperatures_k=[3000.0], n_atoms_primitive=1).points[0]
    assert low.cv_ev_per_cell_k < 1e-3
    assert low.cv_ev_per_cell_k < high.cv_ev_per_cell_k * 1e-6
    assert low.cv_ev_per_cell_k >= 0.0


def test_entropy_matches_negative_free_energy_derivative() -> None:
    """数值中心差分 -dF/dT 必须与返回的熵一致（T=300 K 附近，相对误差 < 1e-3）。"""
    temperatures = [299.0, 300.0, 301.0]
    result = thermal_properties(_einstein(), temperatures_k=temperatures, n_atoms_primitive=1)
    free = [point.free_energy_kj_per_mol_cell for point in result.points]
    numerical_entropy = -(free[2] - free[0]) / (temperatures[2] - temperatures[0]) * 1000.0
    reported_entropy = result.points[1].entropy_j_per_mol_cell_k
    assert reported_entropy == pytest.approx(numerical_entropy, rel=1e-3)


def test_internal_energy_identity_u_equals_f_plus_t_s() -> None:
    """U = F + T·S（绝对误差 < 1e-9 kJ/mol）。"""
    point = thermal_properties(_einstein(), temperatures_k=[300.0], n_atoms_primitive=1).points[0]
    identity = (
        point.free_energy_kj_per_mol_cell
        + point.temperature_k * point.entropy_j_per_mol_cell_k / 1000.0
    )
    assert abs(point.internal_energy_kj_per_mol_cell - identity) < 1e-9


def test_free_energy_at_near_zero_temperature_equals_zpe() -> None:
    """T=0.1 K 时自由能几乎就是零点能（相对误差 < 1e-3）。"""
    result = thermal_properties(
        _einstein(frequency_thz=5.0),
        temperatures_k=[0.1],
        n_atoms_primitive=1,
    )
    point = result.points[0]
    assert point.free_energy_kj_per_mol_cell == pytest.approx(point.zpe_kj_per_mol_cell, rel=1e-3)
    # 与温度无关的 ZPE 字段也要与逐点字段一致
    assert result.zpe_kj_per_mol_cell == pytest.approx(
        point.zpe_kj_per_mol_cell, rel=0.0, abs=1e-12
    )
    # 三个模态的 ZPE 是 3·hν/2
    expected_zpe = 3.0 * 4.135667696e-15 * 5.0e12 * 0.5 * 96.48533212331
    assert result.zpe_kj_per_mol_cell == pytest.approx(expected_zpe, rel=1e-12)


def test_large_x_does_not_overflow() -> None:
    """ν=300 THz、T=1 K（x≈1.4e4）不产生 inf/nan，且 Cv ≈ 0。"""
    point = thermal_properties(
        np.array([[300.0]], dtype=np.float64),
        temperatures_k=[1.0],
        n_atoms_primitive=1,
    ).points[0]
    values = [
        point.cv_ev_per_cell_k,
        point.cv_j_per_mol_atom_k,
        point.free_energy_kj_per_mol_cell,
        point.entropy_j_per_mol_cell_k,
        point.internal_energy_kj_per_mol_cell,
        point.zpe_kj_per_mol_cell,
    ]
    assert all(math.isfinite(value) for value in values)
    assert abs(point.cv_ev_per_cell_k) < 1e-30
    # 只剩零点能：U = F = hν/2
    expected_zpe_ev = 4.135667696e-15 * 300.0e12 * 0.5
    assert point.internal_energy_kj_per_mol_cell == pytest.approx(
        expected_zpe_ev * 96.48533212331, rel=1e-12
    )
    assert point.free_energy_kj_per_mol_cell == pytest.approx(
        point.internal_energy_kj_per_mol_cell, rel=1e-12
    )


def test_tiny_x_heat_capacity_approaches_kb_per_mode() -> None:
    """ν=1e-6 THz、T=1000 K（x≈5e-8）时每个模态的 Cv 回到 k_B。"""
    point = thermal_properties(
        np.array([[1e-6]], dtype=np.float64),
        temperatures_k=[1000.0],
        n_atoms_primitive=1,
    ).points[0]
    # 单个分支、单个 q 点、N=1：每原胞热容就是单模态热容
    assert point.cv_ev_per_cell_k == pytest.approx(KB_EV_PER_K, rel=1e-9)
    assert math.isfinite(point.free_energy_kj_per_mol_cell)
    assert math.isfinite(point.entropy_j_per_mol_cell_k)


# ---------------------------------------------------------------------------
# 8：虚频排除
# ---------------------------------------------------------------------------


def test_imaginary_modes_are_excluded_and_reported() -> None:
    """一个负频模态必须被排除、计数，并在 notes 里说明。"""
    frequencies = np.array(
        [[-1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
        dtype=np.float64,
    )
    result = thermal_properties(frequencies, temperatures_k=[300.0], n_atoms_primitive=1)
    assert result.n_imaginary_modes == 1
    assert any("虚频模态不参与热学求和" in note for note in result.notes)
    assert any("自由能对该模态无定义" in note for note in result.notes)
    assert all(math.isfinite(value) for value in result.points[0].model_dump().values())


# ---------------------------------------------------------------------------
# 9–10：输入校验
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("temperature", [0.0, -1.0])
def test_non_positive_temperature_raises(temperature: float) -> None:
    """T ≤ 0 必须抛 ValueError（0 K 的自由能由 ZPE 字段单独给出）。"""
    with pytest.raises(ValueError, match="温度"):
        thermal_properties(_einstein(), temperatures_k=[temperature], n_atoms_primitive=1)


def test_invalid_frequency_arrays_raise_clear_errors() -> None:
    """非二维、空数组、含 NaN 的频率数组都必须抛 ValueError 并说清原因。"""
    with pytest.raises(ValueError, match="二维"):
        thermal_properties(np.array([1.0, 2.0, 3.0]), temperatures_k=[300.0], n_atoms_primitive=1)
    with pytest.raises(ValueError, match="为空"):
        thermal_properties(np.empty((0, 3)), temperatures_k=[300.0], n_atoms_primitive=1)
    with pytest.raises(ValueError, match="NaN"):
        thermal_properties(
            np.array([[1.0, np.nan, 2.0]]),
            temperatures_k=[300.0],
            n_atoms_primitive=1,
        )


# ---------------------------------------------------------------------------
# 11–12：声子态密度
# ---------------------------------------------------------------------------


def test_dos_normalization_is_three_n() -> None:
    """DOS 对频率积分必须等于 3N（这里 N=1，容差 2%）。"""
    frequencies = np.array(
        [
            [1.0, 2.0, 3.0],
            [2.0, 2.5, 3.5],
            [1.5, 2.2, 3.2],
            [0.8, 1.8, 2.8],
        ],
        dtype=np.float64,
    )
    result = phonon_dos(frequencies)
    grid = np.asarray(result.frequencies_thz)
    values = np.asarray(result.dos)
    integral = float(np.trapezoid(values, grid))
    assert integral == pytest.approx(3.0, rel=0.02)
    assert result.n_modes == pytest.approx(3.0)
    assert result.cumulative[-1] == pytest.approx(integral, rel=1e-12)


def test_dos_einstein_peak_is_at_mode_frequency() -> None:
    """Einstein 模型的 DOS 峰位必须落在 ν0（误差 < 0.2 THz）。"""
    result = phonon_dos(_einstein(frequency_thz=5.0, n_qpoints=6), sigma_thz=0.1)
    grid = np.asarray(result.frequencies_thz)
    values = np.asarray(result.dos)
    peak_frequency = float(grid[int(np.argmax(values))])
    assert abs(peak_frequency - 5.0) < 0.2
    assert float(np.max(values)) > 0.0


# ---------------------------------------------------------------------------
# 13–15：稳定性判定
# ---------------------------------------------------------------------------


def test_stability_all_positive_is_stable() -> None:
    """全正频 → stable，soft_modes 为空。"""
    result = phonon_stability(np.full((4, 3), 2.0, dtype=np.float64))
    assert result.stable is True
    assert result.min_frequency_thz == pytest.approx(2.0)
    assert result.n_imaginary_modes == 0
    assert result.n_below_zero == 0
    assert result.soft_modes == []
    assert any("容差内视为 0" in note for note in result.notes)
    assert any("声学支在" in note for note in result.notes)


def test_stability_true_imaginary_mode_is_unstable_with_branch() -> None:
    """-0.5 THz、容差 0.1 → 不稳定；n_imaginary_modes=1 且 soft_modes[0] 指向正确分支。"""
    frequencies = np.array(
        [[1.0, 2.0, 3.0], [4.0, -0.5, 6.0]],
        dtype=np.float64,
    )
    result = phonon_stability(
        frequencies,
        qpoints_frac=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        tolerance_thz=0.1,
    )
    assert result.stable is False
    assert result.n_imaginary_modes == 1
    assert result.n_below_zero == 1
    assert result.min_frequency_thz == pytest.approx(-0.5)
    assert len(result.soft_modes) == 1
    assert result.soft_modes[0].branch == 1
    assert result.soft_modes[0].frequency_thz == pytest.approx(-0.5)
    assert result.soft_modes[0].q_frac == (0.5, 0.5, 0.5)
    assert any("最低频率出现在第 2 个 q 点" in note for note in result.notes)
    assert any("第 2 个分支" in note for note in result.notes)


def test_stability_small_negative_is_numerical_noise() -> None:
    """-0.02 THz、容差 0.1 → stable，但 n_below_zero=1 且 notes 说明是数值噪声。"""
    frequencies = np.array(
        [[1.0, 2.0, 3.0], [-0.02, 2.0, 3.0]],
        dtype=np.float64,
    )
    result = phonon_stability(frequencies, tolerance_thz=0.1)
    assert result.stable is True
    assert result.n_below_zero == 1
    assert result.n_imaginary_modes == 0
    assert any("负频但在容差内" in note for note in result.notes)
    assert any("数值噪声" in note for note in result.notes)


def test_stability_qpoints_length_mismatch_sets_none_and_notes() -> None:
    """qpoints_frac 长度与 q 点数不一致 → q_frac 全 None 并记 note。"""
    frequencies = np.array(
        [[1.0, 2.0, 3.0], [4.0, -0.5, 6.0]],
        dtype=np.float64,
    )
    result = phonon_stability(frequencies, qpoints_frac=[[0.0, 0.0, 0.0]])
    assert all(mode.q_frac is None for mode in result.soft_modes)
    assert any("不一致" in note for note in result.notes)
    assert result.soft_modes[0].branch == 1


# ---------------------------------------------------------------------------
# 16：DOS 对虚频的口径
# ---------------------------------------------------------------------------


def test_dos_excludes_imaginary_modes_and_says_so() -> None:
    """虚频不进入 DOS：6 个模态里排除 1 个，积分只剩 5/2 个每原胞模态。"""
    frequencies = np.array(
        [[-1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
        dtype=np.float64,
    )
    result = phonon_dos(frequencies, sigma_thz=0.1)
    grid = np.asarray(result.frequencies_thz)
    values = np.asarray(result.dos)
    integral = float(np.trapezoid(values, grid))
    assert integral == pytest.approx(2.5, rel=0.02)
    assert result.n_modes == pytest.approx(3.0)
    assert any("虚频" in note for note in result.notes)


# ---------------------------------------------------------------------------
# 附带：返回类型与字段自洽
# ---------------------------------------------------------------------------


def test_result_types_and_shape_metadata() -> None:
    """返回值类型/形状元数据必须与输入一致（调用方按这些字段作图）。"""
    frequencies = _einstein(n_qpoints=5, n_branches=6)
    result = thermal_properties(frequencies, temperatures_k=[100.0, 200.0], n_atoms_primitive=2)
    assert isinstance(result, ThermalProperties)
    assert result.n_qpoints == 5
    assert result.n_branches == 6
    assert result.n_atoms_primitive == 2
    assert len(result.points) == 2
    assert [point.temperature_k for point in result.points] == [100.0, 200.0]
    assert result.points[0].zpe_kj_per_mol_cell == pytest.approx(
        result.points[1].zpe_kj_per_mol_cell
    )
