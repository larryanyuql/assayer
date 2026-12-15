"""催化/反应的模型与判据（P3-08）：吸附能算术、IDPP 插值、NEB 判据。

测试的重点全在"错了不会报错"的地方：

* 吸附能的**符号与归一**：按每原子取参考，所以一份 O₂ 的参考要能算单个 O 吸附；
  用错分母（每分子而不是每原子）会得到两倍/一半的吸附能，而图上看不出异常。
* IDPP 的**解析梯度**：与有限差分对照。梯度错了优化器照样"收敛"，只是收敛到错的地方。
* IDPP 必须能解决**原子互换**（线性插值会撞出 0.3 Å 的接触）——这是它存在的唯一理由。
* 路径判据：鞍点在端点上、力超门限、路径坐标不单调，都必须判"未收敛"。
"""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from assayer.analysis.catalysis import (
    _idpp_objective,
    assemble_path,
    compare,
    idpp_images,
    linear_images,
    linear_residuals,
    minimum_pair_distance,
    pair_distances,
    path_positions,
    path_refusals,
)
from assayer.models.catalysis import (
    AdsorptionEnergy,
    CatalysisFormatError,
    EnergyReference,
    NebPath,
    ReferenceKind,
)

A = 5.493  # 一个立方胞，方便手算 MIC


def _lattice(a: float = A) -> np.ndarray:
    return np.diag([a, a, a])


# --------------------------------------------------------------------------- 吸附能


def test_adsorption_energy_per_atom_reference():
    """O₂ 的参考（2 个原子）配单个 O 吸附：每原子参考必须给出 −3.0 eV 而不是 −6.0。"""
    point = AdsorptionEnergy(
        label="O2 参考",
        energy_slab=-56.963,
        energy_total=-64.0,
        reference=EnergyReference(label="O2", energy=-9.83, n_atoms=2),
        ads_atoms=1,
    )
    # 结合能 = -64.0 + 56.963 = -7.037；减掉 1 个原子的参考 -4.915
    assert point.binding_energy == pytest.approx(-7.037, abs=1e-3)
    assert point.energy == pytest.approx(-7.037 + 4.915, abs=1e-3)
    # 若按"每分子"取参考（错），会得到 -7.037 + 9.83 = +2.79（符号都反了）
    assert point.energy < 0.0


def test_adsorption_energy_whole_molecule():
    """一个分子吸附（n_adsorbates=1、吸附质原子数 = 参考原子数）就是常见的 E_tot−E_slab−E_ref。"""
    point = AdsorptionEnergy(
        label="CO 参考",
        energy_slab=-10.0,
        energy_total=-21.5,
        reference=EnergyReference(label="CO", energy=-14.0, n_atoms=2),
        ads_atoms=2,
    )
    assert point.energy == pytest.approx(-21.5 + 10.0 + 14.0, abs=1e-9)


def test_adsorption_energy_two_adsorbates():
    """两个 O 共吸附：每吸附质的值要除以 2，参考仍按每原子。"""
    point = AdsorptionEnergy(
        label="O2 解离",
        energy_slab=-56.0,
        energy_total=-72.0,
        reference=EnergyReference(label="O2", energy=-9.0, n_atoms=2),
        n_adsorbates=2,
        ads_atoms=2,
    )
    # (E_tot−E_slab)/2 = -8.0；再减 1 个原子的参考 -4.5
    assert point.binding_energy == pytest.approx(-8.0)
    assert point.energy == pytest.approx(-8.0 + 4.5)


def test_adsorption_correction_is_added_not_assumed():
    point = AdsorptionEnergy(
        label="带 ZPE",
        energy_slab=0.0,
        energy_total=-5.0,
        reference=EnergyReference(label="O", energy=-1.0),
        ads_atoms=1,
        correction=0.35,
    )
    assert point.energy == pytest.approx(-4.0)
    assert point.corrected_energy == pytest.approx(-3.65)


def test_reference_kind_and_multiplicity_are_recorded():
    reference = EnergyReference(label="O2", energy=-9.8, n_atoms=2, multiplicity=3)
    assert reference.kind is ReferenceKind.MOLECULE
    assert reference.per_atom == pytest.approx(-4.9)


# --------------------------------------------------------------------------- 几何


def test_pair_distances_use_minimum_image():
    """跨胞的一对原子：折回最近像后是 0.1 Å，不折的话是 a−0.1。"""
    positions = np.array([[0.0, 0.0, 0.0], [A - 0.1, 0.0, 0.0]])
    distance = pair_distances(positions, _lattice())
    assert distance[0, 1] == pytest.approx(0.1)


def test_path_positions_accumulate_with_mic():
    images = [
        np.array([[0.0, 0.0, 0.0]]),
        np.array([[0.5, 0.0, 0.0]]),
        np.array([[A - 0.5, 0.0, 0.0]]),  # 再走 1.0 Å（穿过胞边界）
    ]
    positions = path_positions(images, _lattice())
    assert positions == pytest.approx([0.0, 0.5, 1.5])


def test_path_positions_of_two_atoms_adds_norms():
    images = [
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        np.array([[0.3, 0.4, 0.0], [0.0, 0.0, 2.0]]),
    ]
    positions = path_positions(images, _lattice())
    # 第一个原子走 0.5、第二个走 1.0 ⇒ 逐原子位移模的平方和开方
    assert positions[1] == pytest.approx(np.hypot(0.5, 1.0))


# --------------------------------------------------------------------------- IDPP


def test_idpp_gradient_matches_finite_difference():
    """解析梯度 vs 中心差分：IDPP 的梯度写错时优化器会"收敛"到错位置。"""
    rng = np.random.default_rng(7)
    positions = rng.uniform(0.0, A, size=(4, 3))
    targets = pair_distances(rng.uniform(0.0, A, size=(4, 3)), _lattice())
    value, gradient = _idpp_objective(positions, targets, _lattice(), 4)
    assert value > 0.0
    step = 1e-6
    for index in range(positions.size):
        shifted = positions.copy()
        shifted.flat[index] += step
        plus, _ = _idpp_objective(shifted, targets, _lattice(), 4)
        shifted.flat[index] -= 2 * step
        minus, _ = _idpp_objective(shifted, targets, _lattice(), 4)
        assert gradient.flat[index] == pytest.approx(
            (plus - minus) / (2 * step), rel=1e-5, abs=1e-6
        )


def test_idpp_reproduces_target_distances_at_endpoints():
    """初末态相同（只差一个整体平移）时，IDPP 的镜像必须与两端同构：残差 ≈ 0。"""
    start = np.array([[2.0, 2.0, 2.0], [3.5, 2.0, 2.0], [2.0, 3.6, 2.2]])
    end = start + np.array([0.4, 0.0, 0.0])
    images, residuals = idpp_images(start, end, 2, _lattice())
    assert len(images) == 2
    for _image, residual in zip(images, residuals, strict=True):
        assert residual < 0.05
    # 平移量应当按 s=1/3、2/3 分摊
    assert np.allclose(images[0] - start, np.array([0.4, 0.0, 0.0]) / 3, atol=0.02)


def test_idpp_avoids_the_atom_clash_of_linear_interpolation():
    """原子互换成键：线性插值的中点是"两个原子重合"，IDPP 必须把它推开。

    构造：两个原子在一条线上交换位置（A 从 0 走到 2.8、B 从 2.8 走到 0），
    线性中点两个原子都在 1.4 Å ⇒ 距离 0。IDPP 的目标距离在中点是 2.8 Å
    （两者始终相距 2.8），所以它会把中点撑开。
    """
    start = np.array([[2.0, 2.0, 2.0], [4.8, 2.0, 2.0]])
    end = np.array([[4.8, 2.0, 2.0], [2.0, 2.0, 2.0]])
    lattice = _lattice(10.0)
    linear = linear_images(start, end, 1, lattice)
    assert minimum_pair_distance(linear[0], lattice) < 1e-6  # 线性：完全重合
    idpp, residuals = idpp_images(start, end, 1, lattice)
    assert minimum_pair_distance(idpp[0], lattice) > 1.5
    assert residuals[0] < 1.0  # 目标距离 2.8 Å，撑开之后残差很小


def test_idpp_residual_is_below_linear_residual():
    start = np.array([[2.0, 2.0, 2.0], [4.8, 2.0, 2.0], [2.0, 4.5, 3.0]])
    end = np.array([[4.8, 2.0, 2.0], [2.0, 2.0, 2.0], [3.0, 3.5, 4.0]])
    lattice = _lattice(10.0)
    linear = linear_images(start, end, 3, lattice)
    linear_before = linear_residuals(start, end, linear, lattice)
    _idpp, idpp_after = idpp_images(start, end, 3, lattice)
    assert sum(idpp_after) < sum(linear_before)


def test_idpp_rejects_mismatched_atom_counts():
    with pytest.raises(CatalysisFormatError):
        idpp_images(np.zeros((2, 3)), np.zeros((3, 3)), 2, _lattice())


def test_linear_images_pass_through_endpoints_and_uniform_fractions():
    start = np.zeros((1, 3))
    end = np.array([[3.0, 0.0, 0.0]])
    images = linear_images(start, end, 2, _lattice(10.0))
    assert [float(image[0, 0]) for image in images] == pytest.approx([1.0, 2.0])


# --------------------------------------------------------------------------- NEB 判据


def _path(energies, forces=None, positions=None, force_limit=0.05) -> NebPath:
    return assemble_path(
        energies,
        forces=forces or [None, 0.02, 0.01, None],
        position=positions or [0.0, 0.5, 1.0, 1.5],
        force_limit=force_limit,
    )


def test_barrier_and_reaction_energy():
    path = _path([-10.0, -9.7, -9.8, -10.4])
    assert path.barrier == pytest.approx(0.3)
    assert path.reaction_energy == pytest.approx(-0.4)
    assert path.saddle.index == 1
    assert path.n_images == 2


def test_path_is_resolved_when_forces_are_small_and_saddle_interior():
    path = _path([-10.0, -9.7, -9.8, -10.4])
    assert path_refusals(path) == []
    assert path.converged is True
    assert path.resolved is True


def test_saddle_at_endpoint_is_refused():
    """能量最高点在端点 ⇒ 初/末态没弛豫到极小。这类"活化能"是假的（等于 0）。"""
    path = _path([-10.0, -10.5, -11.0, -11.2])
    assert path.saddle.index == 0
    assert path.barrier == pytest.approx(0.0)
    reasons = path_refusals(path)
    assert any("端点上" in reason for reason in reasons)
    assert path.converged is False


def test_force_above_limit_is_refused():
    path = _path([-10.0, -9.7, -9.8, -10.4], forces=[None, 0.02, 0.2, None])
    assert path.max_force == pytest.approx(0.2)
    reasons = path_refusals(path)
    assert any("超过门限" in reason for reason in reasons)


def test_missing_force_data_is_refused_not_assumed_converged():
    path = assemble_path([-10.0, -9.8, -10.2], position=[0.0, 0.5, 1.0])
    assert path.max_force is None
    assert any("没有" in reason and "力" in reason for reason in path_refusals(path))


def test_non_monotonic_path_positions_are_refused():
    path = _path([-10.0, -9.7, -9.8, -10.4], positions=[0.0, 0.9, 0.4, 1.5])
    assert any("不单调" in reason for reason in path_refusals(path))


def test_neb_path_needs_at_least_three_images():
    with pytest.raises(ValidationError):
        NebPath(images=[])


def test_compare_picks_largest_image_count_and_reports_spread():
    three = _path([-10.0, -9.7, -10.4], forces=[None, 0.01, None])
    five = _path([-10.0, -9.75, -9.72, -9.9, -10.4], forces=[None, 0.01, 0.01, 0.01, None])
    assessment = compare({2: three, 4: five})
    assert assessment.primary == 4
    assert assessment.spread == pytest.approx(0.02)
    assert assessment.converged is True


def test_compare_flags_spread_beyond_tolerance():
    three = _path([-10.0, -9.5, -10.4], forces=[None, 0.01, None])
    five = _path([-10.0, -9.75, -9.72, -9.9, -10.4], forces=[None, 0.01, 0.01, 0.01, None])
    assessment = compare({2: three, 4: five})
    assert assessment.spread > assessment.spread_limit
    assert assessment.converged is False
