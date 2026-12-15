"""声子分析（力常数 / 动力学矩阵 / 色散）的回归测试。

**为什么要用解析模型当基准**：真实 VASP 数据只能告诉你"数算出来了"，不能告诉你
"数对不对"。这里用一维弹簧链的解析色散
``ω²(k) = 2K/m·(1 − cos k·a)`` 当标尺：力常数、最短像、相位、质量单位、频率换算
任何一环错了，X 点/中点的频率都会立刻偏离，而这条链的 H 可以直接写出来。
"""

from __future__ import annotations

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from assayer.analysis.phonon import (
    THZ_PER_SQRT_EV_PER_A2_AMU,
    Dynamics,
    band_path,
    commensurate_mesh,
    dispersion,
    displacement_set,
    force_constants,
    mesh_qpoints,
)


class StubConfiguration:
    """最小可用的构型（模拟 ``ForceConfiguration`` 的三个属性）。"""

    def __init__(self, positions, forces, energy=None):
        self.positions = np.asarray(positions, dtype=float)
        self.forces = np.asarray(forces, dtype=float)
        self.energy_ev = energy


#: 一维弹簧链：4 个原子沿 x 等距 a=1 Å，弹簧常数 K=1 eV/Å²，质量取 1 amu 的原子。
CHAIN_LENGTH = 4
SPRING = 1.0


def chain_structure() -> Structure:
    """4×1×1 的简单立方超胞（a = 4 Å，4 个原子沿 x 等距 1 Å）。"""
    return Structure(
        lattice=Lattice([[4.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        species=["H"] * CHAIN_LENGTH,
        coords=[[x, 0.0, 0.0] for x in (0.0, 1.0, 2.0, 3.0)],
        coords_are_cartesian=True,
    )


def chain_hessian() -> np.ndarray:
    """一维链的力常数矩阵：最近邻弹簧 K。

    符号约定：``F = −H d``，所以自作用项 **+2K**、最近邻项 **−K**（行和为零）。
    写成 −2K/+K 会让动力学矩阵的特征值全部变负、整条色散变成虚频——这正是
    本模块最初的错误，被这里的解析色散测出来。
    """
    n = CHAIN_LENGTH
    hessian = np.zeros((3 * n, 3 * n))
    for atom in range(n):
        left = (atom - 1) % n
        right = (atom + 1) % n
        hessian[3 * atom, 3 * atom] = 2.0 * SPRING
        hessian[3 * atom, 3 * left] -= SPRING
        hessian[3 * atom, 3 * right] -= SPRING
    return hessian


def force_from(hessian: np.ndarray, displacement: np.ndarray) -> np.ndarray:
    """谐振近似下的力：``F = −H d``。"""
    return -hessian @ displacement


def analytic_frequency(k_frac_x: float) -> float:
    """解析色散：``ω(k) = √(2K/m · (1 − cos 2πk))``，换成 THz。"""
    mass = 1.00794  # 结构里用的 H 的原子量（pymatgen 的 atomic_mass）
    k = 2.0 * np.pi * k_frac_x
    return float(np.sqrt(2.0 * SPRING / mass * (1.0 - np.cos(k))) * THZ_PER_SQRT_EV_PER_A2_AMU)


def unit_displacements(structure: Structure) -> list[np.ndarray]:
    """每个原子每个方向各 +δ 与 −δ（VASP IBRION=5 的做法）。"""
    delta = 0.015
    n = len(structure)
    vectors: list[np.ndarray] = []
    for atom in range(n):
        for axis in range(3):
            for sign in (1.0, -1.0):
                vector = np.zeros(3 * n)
                vector[3 * atom + axis] = sign * delta
                vectors.append(vector)
    return vectors


# --------------------------------------------------------------------------------------
# 一维链结构本身
# --------------------------------------------------------------------------------------


def test_chain_structure_is_periodic_one_dimensional_chain() -> None:
    structure = chain_structure()
    assert len(structure) == CHAIN_LENGTH
    assert structure.lattice.a == pytest.approx(4.0)


# --------------------------------------------------------------------------------------
# 位移集
# --------------------------------------------------------------------------------------


def test_displacement_set_subtracts_reference_configuration() -> None:
    structure = chain_structure()
    hessian = chain_hessian()
    reference = structure.cart_coords
    # 参考构型的残余力故意给一个非零值：它必须被减掉，否则 H 会被整体平移
    residual = np.array([[0.01, 0.0, 0.0]] * CHAIN_LENGTH)
    configurations = [StubConfiguration(reference, residual, -10.0)]
    for vector in unit_displacements(structure):
        moved = reference + vector.reshape(-1, 3)
        configurations.append(
            StubConfiguration(moved, force_from(hessian, vector).reshape(-1, 3) + residual, -9.9)
        )
    dataset = displacement_set(structure, configurations)

    assert dataset.displacements.shape == (24, 12)
    assert dataset.reference_force_norm == pytest.approx(0.01)
    # 已减去参考力：理想 H 下 F = −H d，不再带 residual 的痕迹
    expected = (force_from(hessian, dataset.displacements[0])).reshape(-1)
    assert np.allclose(dataset.forces[0], expected, atol=1e-12)


def test_displacement_set_rejects_single_configuration() -> None:
    structure = chain_structure()
    with pytest.raises(ValueError, match="有限位移至少需要"):
        displacement_set(structure, [StubConfiguration(structure.cart_coords, np.zeros((4, 3)))])


def test_displacement_set_rejects_atom_count_mismatch() -> None:
    structure = chain_structure()
    configurations = [
        StubConfiguration(np.zeros((3, 3)), np.zeros((3, 3))),
        StubConfiguration(np.ones((3, 3)) * 0.01, np.zeros((3, 3))),
    ]
    with pytest.raises(ValueError, match="原子"):
        displacement_set(structure, configurations)


def test_displacement_set_reports_duplicate_displacement() -> None:
    structure = chain_structure()
    hessian = chain_hessian()
    vector = np.zeros(12)
    vector[0] = 0.015
    reference = structure.cart_coords
    configurations = [
        StubConfiguration(reference, np.zeros((4, 3))),
        StubConfiguration(reference + vector.reshape(-1, 3), force_from(hessian, vector)),
        StubConfiguration(reference + vector.reshape(-1, 3), force_from(hessian, vector)),
    ]
    dataset = displacement_set(structure, configurations)
    assert dataset.displacements.shape[0] == 1
    assert any("重复位移" in note for note in dataset.notes)


# --------------------------------------------------------------------------------------
# 力常数：完整位移集
# --------------------------------------------------------------------------------------


def test_force_constants_recovers_exact_hessian_from_full_displacement_set() -> None:
    structure = chain_structure()
    hessian = chain_hessian()
    reference = structure.cart_coords
    configurations = [StubConfiguration(reference, np.zeros((4, 3)))]
    for vector in unit_displacements(structure):
        configurations.append(
            StubConfiguration(
                reference + vector.reshape(-1, 3),
                force_from(hessian, vector),
            )
        )
    dataset = displacement_set(structure, configurations)
    fitted = force_constants(dataset, structure)

    assert fitted.complete
    assert fitted.rank == 12
    # 解析 H 已经满足对称与 ASR，所以拟合结果应当逐元素相等
    assert np.allclose(fitted.matrix, hessian, atol=1e-10)
    assert fitted.asr_violation_before == pytest.approx(0.0, abs=1e-10)
    assert fitted.asr_violation_after == pytest.approx(0.0, abs=1e-10)
    assert fitted.residual_ev_per_a < 1e-10


def cubic_spring_hessian() -> tuple[Structure, np.ndarray]:
    """2×2×2 的简单立方超胞（a 加倍）+ 三个方向最近邻中心弹簧，作为三维基准。

    为什么需要它：一维链只沿 x 有弹簧，空间群**不可能**把 x 位移变成 y/z 位移，
    所以"只算一个原子的一个方向"在那里永远补不出横向力常数（这是物理，不是 bug）。
    立方模型里 x/y/z 由对称性等价，补全才有意义。
    """
    lattice = Lattice.cubic(2.0)
    # 分数坐标 0/0.5（a = 2 Å，所以原子间距 1 Å）；写成 0/1 会全部落在格点上
    coordinates = [[0.5 * i, 0.5 * j, 0.5 * k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    structure = Structure(lattice, ["H"] * 8, coordinates, coords_are_cartesian=False)

    n = len(structure)
    hessian = np.zeros((3 * n, 3 * n))
    fractional = np.asarray(structure.frac_coords)  # 2×2×2 超胞的分数坐标，格点间隔 0.5
    inverse = np.linalg.inv(np.asarray(lattice.matrix))  # 不需要，保留语义清晰
    del inverse
    index_of: dict[tuple[int, int, int], int] = {}
    for atom, position in enumerate(fractional):
        key = tuple(round(value * 2) % 2 for value in position)
        index_of[key] = atom

    for atom, position in enumerate(fractional):
        key = tuple(round(value * 2) % 2 for value in position)
        for axis in range(3):
            for sign in (1, -1):
                moved = list(key)
                moved[axis] = (moved[axis] + sign) % 2
                neighbor = index_of[tuple(moved)]
                delta = np.zeros(3)
                delta[axis] = sign
                hessian[3 * atom : 3 * atom + 3, 3 * neighbor : 3 * neighbor + 3] -= (
                    SPRING * np.outer(delta, delta)
                )
                hessian[3 * atom : 3 * atom + 3, 3 * atom : 3 * atom + 3] += SPRING * np.outer(
                    delta, delta
                )
    return structure, hessian


def test_force_constants_symmetry_expands_single_displaced_atom() -> None:
    """立方模型里只算"原子 0 沿 x 的 ±δ"，必须靠空间群补出完整的 24×24 H。"""
    structure, hessian = cubic_spring_hessian()
    reference = structure.cart_coords
    configurations = [StubConfiguration(reference, np.zeros((8, 3)))]
    for sign in (1.0, -1.0):
        vector = np.zeros(24)
        vector[0] = sign * 0.015
        configurations.append(
            StubConfiguration(reference + vector.reshape(-1, 3), force_from(hessian, vector))
        )
    dataset = displacement_set(structure, configurations)
    fitted = force_constants(dataset, structure)

    assert fitted.expanded_by_symmetry
    assert fitted.complete
    assert fitted.rank == 24
    assert np.allclose(fitted.matrix, hessian, atol=1e-9)


def test_symmetry_expansion_cannot_invent_missing_transverse_modes() -> None:
    """一维链只位移 x：补完仍是秩亏（横向力常数没有信息），必须如实报告而不是硬凑。"""
    structure = chain_structure()
    hessian = chain_hessian()
    reference = structure.cart_coords
    configurations = [StubConfiguration(reference, np.zeros((4, 3)))]
    for sign in (1.0, -1.0):
        vector = np.zeros(12)
        vector[0] = sign * 0.015
        configurations.append(
            StubConfiguration(reference + vector.reshape(-1, 3), force_from(hessian, vector))
        )
    dataset = displacement_set(structure, configurations)
    fitted = force_constants(dataset, structure)
    assert not fitted.complete
    assert any("秩" in note for note in fitted.notes)


def test_force_constants_reports_rank_deficiency() -> None:
    structure = chain_structure()
    reference = structure.cart_coords
    configurations = [StubConfiguration(reference, np.zeros((4, 3)))]
    vector = np.zeros(12)
    vector[0] = 0.015
    configurations.append(StubConfiguration(reference + vector.reshape(-1, 3), np.ones((4, 3))))
    dataset = displacement_set(structure, configurations)
    fitted = force_constants(dataset, structure, expand_symmetry=False)
    assert fitted.rank == 1
    assert not fitted.complete
    assert any("秩" in note for note in fitted.notes)


# --------------------------------------------------------------------------------------
# 动力学矩阵：解析色散
# --------------------------------------------------------------------------------------


def _dynamics_from_analytic_hessian() -> Dynamics:
    return Dynamics(chain_hessian(), chain_structure())


def test_dynamics_finds_one_atom_per_primitive_cell() -> None:
    dynamics = _dynamics_from_analytic_hessian()
    assert dynamics.n_atoms_supercell == 4
    assert dynamics.n_atoms_primitive == 1


def test_acoustic_modes_vanish_at_gamma() -> None:
    dynamics = _dynamics_from_analytic_hessian()
    frequencies = dynamics.frequencies([0.0, 0.0, 0.0])
    assert np.max(np.abs(frequencies)) < 1e-6


def test_dispersion_matches_analytic_spring_chain_at_x_point() -> None:
    dynamics = _dynamics_from_analytic_hessian()
    frequencies = dynamics.frequencies([0.5, 0.0, 0.0])
    # eigvalsh 升序：两支零频横模在前（这个模型没有横向弹簧），纵模在后
    assert np.allclose(frequencies[:2], 0.0, atol=1e-6)
    assert frequencies[2] == pytest.approx(analytic_frequency(0.5), rel=1e-9)


def test_dispersion_matches_analytic_spring_chain_between_gamma_and_x() -> None:
    dynamics = _dynamics_from_analytic_hessian()
    for k in (0.125, 0.25, 0.375):
        frequencies = dynamics.frequencies([k, 0.0, 0.0])
        assert frequencies[2] == pytest.approx(analytic_frequency(k), rel=1e-9)


def test_frequency_conversion_factor_is_self_consistent() -> None:
    """换算是 ν = 15.6333·√λ；用一行明文推导再核对，防止有人手改常数。"""
    import scipy.constants as consts

    ev = consts.electron_volt
    angstrom = 1e-10
    amu = consts.atomic_mass
    omega = np.sqrt(ev / (angstrom**2 * amu))  # rad/s，λ=1 时
    assert pytest.approx(omega / (2.0 * np.pi) / 1e12, rel=1e-6) == THZ_PER_SQRT_EV_PER_A2_AMU


def test_mesh_qpoints_shape_and_commensurability() -> None:
    mesh = mesh_qpoints([2, 2, 2])
    assert mesh.shape == (8, 3)
    assert np.allclose(mesh.min(axis=0), 0.0)
    dynamics = _dynamics_from_analytic_hessian()
    # 2×2×2 与 4×1×1 超胞不对易，这里只检查网格能算出实数频率且形状正确
    assert dynamics.frequencies_many(mesh).shape == (8, 3)


def test_commensurate_mesh_uses_supercell_diagonal() -> None:
    mesh = commensurate_mesh([[4, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert mesh.shape == (4, 3)


def test_band_path_has_monotonic_distances_and_labels() -> None:
    dynamics = _dynamics_from_analytic_hessian()
    path = band_path(dynamics, points_per_segment=10)
    assert np.all(np.diff(path.distances) >= -1e-12)
    assert path.labels[0] == "Γ"
    assert len(path.qpoints) == len(path.distances)
    frequencies = dispersion(dynamics, path)
    assert frequencies.shape == (len(path.qpoints), 3)


def test_band_path_marker_frequencies_are_zero_at_gamma() -> None:
    dynamics = _dynamics_from_analytic_hessian()
    path = band_path(dynamics, points_per_segment=10)
    frequencies = dispersion(dynamics, path)
    gamma = path.marker_frequencies(frequencies)["Γ"]
    assert np.max(np.abs(gamma)) < 1e-6
