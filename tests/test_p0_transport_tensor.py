"""P0-B8 回归：Seebeck 张量必须是 ``S = -(1/eT)·L0⁻¹·L1`` 的矩阵解。

背景（内部审查报告 B-8、§七 T14）：旧实现把 ``L0⁻¹L1``
写成逐元素相除 ``-l1·EV/(e·T·sigma)``，并用 ``np.where`` 掩盖除零。立方夹具上
非对角 σ 只是 1e-17 量级的求和噪声，被当分母后放大成 ~+550 μV/K 的伪非对角
分量；低对称体系的张量与 trace 标量都错，``J=0`` 残差 O(1)。

验收点（与任务说明一一对应）：

① 立方夹具：非对角 S ≈ 0（旧实现给 ±550 μV/K），对角分量与旧标量口径一致；
② 低对称夹具上的**矩阵定义不变量** ``S·L0 = -(1/eT)·L1``——这是核心断言，
   不是"非对角≈0"的弱化版；旧逐元素实现必然不满足；
③ σ 非对角只有 ~1e-17 舍入噪声时不再产生非物理的非对角 S（端到端 + 合成矩阵）；
④ 奇异 σ（行置零/秩亏/全零）→ 显式 refusal、不抛异常、该点 S 全 0。
"""

from __future__ import annotations

import numpy as np
import pytest

from assayer.analysis.transport import (
    _solve_seebeck,
    mesh_index,
    transport,
    velocities,
)
from assayer.models.transport import (
    HBAR2_OVER_ME,
    KB_EV,
    BandDataSet,
    cell_volume,
)

E_CHARGE = 1.602176634e-19
EV_JOULE = 1.602176634e-19
ANGSTROM_M = 1.0e-10


# --------------------------------------------------------------------------- 夹具


def _isotropic_dataset(
    *,
    mesh: int = 32,
    length: float = 5.0,
    mass: float = 1.0,
    n_electrons: float = 2.0,
    bands: int = 10,
) -> BandDataSet:
    """立方原胞里 ``E(k) = ħ²k²/2m`` 的各向同性抛物线带（构造同 test_transport.py）。"""
    values = (np.arange(mesh) - mesh // 2) / mesh
    kpoints = [
        [float(values[i]), float(values[j]), float(values[k])]
        for i in range(mesh)
        for j in range(mesh)
        for k in range(mesh)
    ]
    lattice = [[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]]
    blank = BandDataSet(
        lattice=lattice,
        kpoints=kpoints,
        eigenvalues={"up": [[0.0] * bands for _ in kpoints]},
        n_electrons=n_electrons,
        n_bands=bands,
    )
    cartesian = np.asarray(blank.cartesian_kpoints)
    energies = (HBAR2_OVER_ME / (2.0 * mass)) * np.sum(cartesian**2, axis=1)
    return BandDataSet(
        lattice=lattice,
        kpoints=kpoints,
        eigenvalues={"up": [[float(value)] * bands for value in energies]},
        n_electrons=n_electrons,
        n_bands=bands,
        mesh=(mesh, mesh, mesh),
    )


def _triclinic_sin_dataset(
    *, mesh: int = 24, n_electrons: float = 1.0, bands: int = 1
) -> BandDataSet:
    """三斜晶格上的周期带 ``E = Σ sin(2πx_i)``（低对称夹具）。

    分数方向的梯度 ``g`` 经 ``∇E = B⁻¹g`` 混合成笛卡尔速度 ⇒ σ 有真实的 O(1)
    非对角结构；``n_electrons=1`` 单带半满 ⇒ μ=0（带在 ``k→-k`` 下严格奇对称），
    费米窗内态数充足。带以 1 为周期，网格边界处的差分邻居也有意义。
    """
    lattice = [[3.0, 0.0, 0.0], [0.4, 2.8, 0.0], [0.7, 0.9, 2.5]]
    values = np.arange(mesh) / mesh
    kpoints = [
        [float(values[i]), float(values[j]), float(values[k])]
        for i in range(mesh)
        for j in range(mesh)
        for k in range(mesh)
    ]
    fractional = np.asarray(kpoints)
    energies = np.sum(np.sin(2.0 * np.pi * fractional), axis=1)
    return BandDataSet(
        lattice=lattice,
        kpoints=kpoints,
        eigenvalues={"up": [[float(value)] * bands for value in energies]},
        n_electrons=n_electrons,
        n_bands=bands,
        mesh=(mesh, mesh, mesh),
    )


def _z_independent_dataset(
    *, mesh: int = 16, length: float = 5.0, n_electrons: float = 1.0
) -> BandDataSet:
    """``E = sin(2πx) + sin(2πy)``：``g_z = 0`` ⇒ ``v_z = 0`` ⇒ σ 第三行/列全 0（秩 2）。"""
    values = np.arange(mesh) / mesh
    kpoints = [
        [float(values[i]), float(values[j]), float(values[k])]
        for i in range(mesh)
        for j in range(mesh)
        for k in range(mesh)
    ]
    fractional = np.asarray(kpoints)
    energies = np.sin(2.0 * np.pi * fractional[:, 0]) + np.sin(2.0 * np.pi * fractional[:, 1])
    return BandDataSet(
        lattice=[[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]],
        kpoints=kpoints,
        eigenvalues={"up": [[float(value)] for value in energies]},
        n_electrons=n_electrons,
        n_bands=1,
        mesh=(mesh, mesh, mesh),
    )


def _flat_band_dataset(
    *, mesh: int = 8, length: float = 5.0, n_electrons: float = 1.0
) -> BandDataSet:
    """``E ≡ 0``：所有速度为 0 ⇒ σ 全 0（比秩亏更彻底的奇异）。"""
    values = np.arange(mesh) / mesh
    kpoints = [
        [float(values[i]), float(values[j]), float(values[k])]
        for i in range(mesh)
        for j in range(mesh)
        for k in range(mesh)
    ]
    return BandDataSet(
        lattice=[[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]],
        kpoints=kpoints,
        eigenvalues={"up": [[0.0] for _ in kpoints]},
        n_electrons=n_electrons,
        n_bands=1,
        mesh=(mesh, mesh, mesh),
    )


def _accumulated_kernels(
    dataset: BandDataSet, mu: float, temperature: float, *, smearing_scale: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """按模块 docstring §二的公式**独立**重算 ``(L0, L1)``（不抄 transport() 内部变量）。

    不乘自旋简并因子 2：不变量 ``S·L0 = -(1/eT)·L1`` 两侧同乘同一因子，不受影响。
    """
    index = mesh_index(dataset.kpoints)
    assert index is not None, "测试夹具必须是完整网格"
    gradient = velocities(dataset, index)
    energies = np.asarray(dataset.eigenvalues["up"], dtype=float)[index.indices].reshape(-1)
    velocity = gradient["up"].reshape(-1, 3)
    kt = KB_EV * temperature * smearing_scale
    weight = (1.0 - np.tanh((energies - mu) / (2.0 * kt)) ** 2) / (4.0 * kt)  # -∂f/∂E
    kernel = weight[:, None, None] * velocity[:, :, None] * velocity[:, None, :]
    l0 = kernel.sum(axis=0)
    l1 = (kernel * (energies - mu)[:, None, None]).sum(axis=0)
    return l0, l1


def _off_diagonal(matrix: np.ndarray) -> float:
    return max(abs(matrix[i, j]) for i in range(3) for j in range(3) if i != j)


# ----------------------------------------------------------------- ① 立方夹具


def test_cubic_offdiagonal_is_zero_and_diagonal_matches_scalar_formula() -> None:
    """验收①：立方体系非对角 S ≈ 0，对角分量与旧标量口径一致（容差 1e-6）。"""
    dataset = _isotropic_dataset()
    result = transport(dataset, temperatures=(300.0,), dopings=(0.0,))
    assert not result.refusals, result.refusals
    point = result.points[0]
    seebeck = np.asarray(point.seebeck)
    scale = float(np.max(np.abs(np.diag(seebeck))))
    assert scale > 0.0
    for i in range(3):
        for j in range(3):
            if i != j:
                assert abs(seebeck[i, j]) < 1e-6 * scale, (
                    f"立方体系的 S[{i}][{j}] = {seebeck[i, j]:.3e} V/K 必须为 0"
                    "（旧逐元素实现在这里给 ±550 μV/K 量级的伪值）"
                )
    # 对角分量：矩阵解不得改变本来正确的对角口径（旧实现对角 -22.5 μV/K 是对的）
    l0, l1 = _accumulated_kernels(dataset, point.chemical_potential, 300.0)
    old_formula = -np.diag(l1) * EV_JOULE / (E_CHARGE * 300.0 * np.diag(l0))
    assert np.diag(seebeck) == pytest.approx(old_formula, rel=1e-6)


# ------------------------------------------------------------- ② 矩阵定义不变量


def test_low_symmetry_seebeck_satisfies_matrix_invariant() -> None:
    """验收②（核心）：``S·L0 = -(1/eT)·L1`` 逐元素残差 < 1e-9（相对）。

    这是矩阵定义的直接检验——旧逐元素实现必然不满足；同时证明检验本身有判别力
    （旧口径的不变量残差显著更大）。
    """
    dataset = _triclinic_sin_dataset()
    result = transport(dataset, temperatures=(300.0,), dopings=(0.0,))
    assert not result.refusals, result.refusals
    point = result.points[0]
    l0, l1 = _accumulated_kernels(dataset, point.chemical_potential, 300.0)
    # 夹具有效性：σ 必须真有 O(1) 的非对角结构，否则"低对称"检验是空转
    assert _off_diagonal(l0) > 1e-3 * float(np.max(np.abs(np.diag(l0)))), (
        "三斜夹具的 σ 非对角意外地小：检验失去意义"
    )
    seebeck = np.asarray(point.seebeck)
    target = -l1 * EV_JOULE / (E_CHARGE * point.temperature)
    # 定义直接不变量：S = -(1/eT)·L0⁻¹·L1 ⇒ **L0 从左乘** S 精确回到 -(1/eT)·L1，
    # 残差只剩 LU 分解误差（~1e-15 相对）。任务描述字面写的 "S @ σ" 是这条的
    # 转置等价形，只在 L0、L1 对易时精确——见下面两条弱化断言。
    residual = float(np.max(np.abs(l0 @ seebeck - target)))
    assert residual < 1e-9 * float(np.max(np.abs(target))), "L0·S ≠ -(1/eT)·L1：矩阵定义被违反"
    # 转置等价形（S 的对称性来自 L0/L1 的物理对称性；FP 舍入与非对易把这条
    # 压到 ~1e-8 相对）：弱化到 1e-6 仍能把逐元素口径的 O(1) 违反挡在门外。
    residual_by_s = float(np.max(np.abs(seebeck @ l0 - target)))
    assert residual_by_s < 1e-6 * float(np.max(np.abs(target)))
    residual_by_st = float(np.max(np.abs(seebeck.T @ l0 - target)))
    assert residual_by_st < 1e-6 * float(np.max(np.abs(target)))
    # 接线自证：point.sigma_over_tau 正是"2·L0/(N_k V)/eV·e²"口径 ⇒ 上面用的 L0 没用错
    index = mesh_index(dataset.kpoints)
    assert index is not None
    volume_m3 = cell_volume(dataset.lattice) * ANGSTROM_M**3
    expected_sigma = 2.0 * l0 / (index.nkpts * volume_m3) / EV_JOULE * E_CHARGE**2
    assert np.asarray(point.sigma_over_tau) == pytest.approx(expected_sigma, rel=1e-9)
    # 回归可见性：旧逐元素公式在同样的 (L0, L1) 上违反精确不变量
    with np.errstate(divide="ignore", invalid="ignore"):
        old = np.where(
            np.abs(l0) > 0.0,
            -l1 * EV_JOULE / (E_CHARGE * point.temperature * l0),
            0.0,
        )
    residual_old = float(np.max(np.abs(l0 @ old - target)))
    assert residual_old > 1e3 * residual, "旧口径的残差必须显著更大，否则本检验无判别力"


# ------------------------------------------------------- ③ 噪声不当分母（两问）


def test_roundoff_level_offdiagonal_sigma_stays_physical() -> None:
    """验收③（端到端）：σ 非对角只是舍入噪声时，S 非对角不得被放大成伪值。"""
    dataset = _isotropic_dataset()
    result = transport(dataset, temperatures=(300.0,), dopings=(0.0,))
    assert not result.refusals, result.refusals
    point = result.points[0]
    l0, _ = _accumulated_kernels(dataset, point.chemical_potential, 300.0)
    # 夹具有效性：非对角 σ 确实只是求和噪声（"1e-17 量级被当分母"的触发条件）
    assert _off_diagonal(l0) < 1e-12 * float(np.max(np.abs(np.diag(l0))))
    seebeck = np.asarray(point.seebeck)
    scale = float(np.max(np.abs(np.diag(seebeck))))
    for i in range(3):
        for j in range(3):
            if i != j:
                assert abs(seebeck[i, j]) < 1e-6 * scale


def test_synthetic_noise_denominator_is_not_amplified_by_matrix_solve() -> None:
    """验收③（合成矩阵，确定性）：逐元素相除把噪声放大成主导分量，矩阵求解不会。

    复刻审查实测的形态：对角 -22.5 μV/K（对）、非对角 +550 μV/K（伪值，比物理
    分量还大一个量级）——病根是"噪声当分母"。
    """
    l0 = np.eye(3)
    l0[0, 1] = l0[1, 0] = 1e-17  # σ 非对角的求和噪声
    l1 = 0.02 * np.eye(3)  # L1/L0 = 0.02 eV ⇒ S_ii = -0.02·EV/(eT)
    l1[0, 1] = l1[1, 0] = -3e-19  # 同量级的求和噪声
    seebeck, refusal = _solve_seebeck(l0, l1, 300.0)
    assert refusal is None
    factor = EV_JOULE / (E_CHARGE * 300.0)
    # 新口径：非对角仍由"矩阵解把噪声摁回噪声"决定，≈0
    assert abs(seebeck[0, 1]) < 1e-6 * abs(seebeck[0, 0])
    # 旧口径（同一公式）：非对角 = -l1_off·factor/l0_off，噪声比成为主导分量
    with np.errstate(divide="ignore", invalid="ignore"):  # 0/0 的位置旧实现靠 np.where 掩盖
        old = -l1 * factor / l0
    assert abs(old[0, 1]) > abs(old[0, 0]), "逐元素相除必须把噪声放大成主导分量（B-8 病根）"
    assert seebeck[0, 0] == pytest.approx(old[0, 0], rel=1e-6), "对角口径不能被矩阵解改变"


# ----------------------------------------------------------------- ④ 奇异 σ


def test_rank_deficient_sigma_refuses_instead_of_masking() -> None:
    """验收④：σ 第三行/列全 0（秩亏）→ refusal、不抛异常、该点 S 全 0。"""
    dataset = _z_independent_dataset()
    result = transport(dataset, temperatures=(300.0,), dopings=(0.0,))
    assert any("奇异" in item for item in result.refusals), result.refusals
    assert not result.resolved
    point = result.points[0]
    assert np.asarray(point.seebeck) == pytest.approx(np.zeros((3, 3)))
    # σ 本身照常报告（只拒绝 S 的求解），且确实第三行/列为 0 ⇒ 夹具如设计
    sigma = np.asarray(point.sigma_over_tau)
    assert np.allclose(sigma[2, :], 0.0)
    assert np.allclose(sigma[:, 2], 0.0)


def test_zero_sigma_refuses_with_readable_reason() -> None:
    """验收④（更彻底）：σ 全 0 → refusal 写明原因，S 全 0，不抛异常。"""
    dataset = _flat_band_dataset()
    result = transport(dataset, temperatures=(300.0,), dopings=(0.0,))
    assert any("全为 0" in item for item in result.refusals), result.refusals
    assert np.asarray(result.points[0].seebeck) == pytest.approx(np.zeros((3, 3)))


def test_solve_linalg_error_becomes_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """``LinAlgError`` 不让命令崩：落成 refusal，该点 S 置零。"""

    def _boom(*args: object, **kwargs: object) -> np.ndarray:
        raise np.linalg.LinAlgError("注入的奇异矩阵错误")

    monkeypatch.setattr(np.linalg, "solve", _boom)
    dataset = _isotropic_dataset(mesh=16, bands=4)
    result = transport(dataset, temperatures=(300.0,), dopings=(0.0,))
    assert any("求解失败" in item for item in result.refusals), result.refusals
    assert np.asarray(result.points[0].seebeck) == pytest.approx(np.zeros((3, 3)))
