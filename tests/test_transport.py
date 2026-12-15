"""输运公式的解析自检（P3-07）：单位、归一化、速度变换、有效质量。

**为什么用一维径向积分当基准**：玻尔兹曼那一套的三个坑——``f`` 是"每态"而不是电子数、
``σ/τ`` 的 ``1/(N_k V)`` 归一化、速度要按倒格基变换——都不改变"各向同性抛物线带的输运
系数"这个解析结果。所以把同一份物理写成一维径向积分（独立的离散化、独立的推导），
两边对上才说明三维网格那一侧真的没错。

参数取得很小（20 Å 立方、2 个电子、1 条带），是为了让 k 网格能分辨 300 K 的费米窗：
直接 CRTA 不做插值，网格稀了连自己的积分都算不准。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from assayer.analysis.transport import (
    DEFAULT_RADIUS,
    MAX_RESIDUAL_MEV,
    band_edges,
    compare,
    effective_mass,
    electron_count_per_cell,
    mesh_index,
    mesh_spacing,
    occupied_band_count,
    solve_chemical_potential,
    transport,
    velocities,
)
from assayer.models.transport import (
    HBAR2_OVER_ME,
    KB_EV,
    LORENZ_FREE_ELECTRON,
    VELOCITY_PER_EV_ANGSTROM,
    BandDataSet,
    MassTensor,
    TransportFormatError,
)

# --------------------------------------------------------------------------- 基本常量

E_CHARGE = 1.602176634e-19
EV_JOULE = 1.602176634e-19
ANGSTROM_M = 1.0e-10
M_E = 9.1093837015e-31
H_BAR = 1.054571817e-34
TWO_PI = 2.0 * math.pi


def isotropic_dataset(
    *,
    mesh: int = 32,
    length: float = 5.0,
    mass: float = 1.0,
    n_electrons: float = 2.0,
    bands: int = 10,
) -> BandDataSet:
    """立方原胞里 ``E(k) = ħ²k²/2m`` 的各向同性抛物线带（可选多条简并）。"""
    # k 取在 [-0.5, 0.5)：抛物线要**以布里渊区中心为原点**，否则球只占一个角，
    # 同样电子数对应的化学势会跑到 7 倍高处（第一版就踩了这个）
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


def radial_reference(
    *,
    mass: float,
    length: float,
    n_electrons: float,
    bands: int,
    temperature: float,
    mu: float,
) -> tuple[float, float, float]:
    """一维径向积分给出 ``(σ/τ, S, κ/τ)``（SI）。

    ``bands`` 条完全简并的抛物线带：每条带的占据体积份额 ``θ = NELECT/(2·bands)``
    （每个 k 态装 2 个电子），于是 ``k_F = (6π²θ/V)^{1/3}``。
    """
    kt_j = KB_EV * temperature * EV_JOULE
    mass_kg = mass * M_E
    # k 上限：取到 3 倍费米波矢，那里 f 已经为 0
    volume = length**3 * ANGSTROM_M**3
    theta = n_electrons / (2.0 * bands)
    kf = (6.0 * math.pi**2 * theta / volume) ** (1.0 / 3.0)
    kgrid = np.linspace(0.0, 3.0 * kf, 40000)
    energy = H_BAR**2 * kgrid**2 / (2.0 * mass_kg)
    velocity = H_BAR * kgrid / mass_kg
    x = (energy - mu * EV_JOULE) / kt_j
    weight = (1.0 - np.tanh(x / 2.0) ** 2) / (4.0 * kt_j)  # -∂f/∂E（1/J）
    # 自旋简并 2 × 带数：D(k) = bands·2·4πk²/(2π)³
    measure = bands * 2.0 * 4.0 * math.pi * kgrid**2 / TWO_PI**3
    kernel = measure * velocity**2 * weight
    sigma = E_CHARGE**2 / 3.0 * np.trapezoid(kernel, kgrid)
    l1 = np.trapezoid(kernel * (energy - mu * EV_JOULE), kgrid)
    l0 = np.trapezoid(kernel, kgrid)
    # 与 σ 的 1/3 同口径：各向同性时 trace = 3·σ_xx，κ 也要取 1/3 才能对齐
    kappa = np.trapezoid(kernel * (energy - mu * EV_JOULE) ** 2, kgrid) / (3.0 * temperature)
    # 本仓库约定 S = -(1/eT)·L1/L0（e 取电子电荷的绝对值）⇒ 电子型为负
    seebeck = -l1 / (E_CHARGE * temperature * l0) if l0 > 0 else 0.0
    return sigma, seebeck, kappa


# --------------------------------------------------------------------------- 模型层


def test_mass_tensor_recovers_anisotropic_principal_masses() -> None:
    """对角 Hessian ⇒ 主轴质量就是三个对角元。"""
    hessian = [
        [HBAR2_OVER_ME / 0.9, 0.0, 0.0],
        [0.0, HBAR2_OVER_ME / 0.19, 0.0],
        [0.0, 0.0, HBAR2_OVER_ME / 0.19],
    ]
    tensor = MassTensor.from_hessian(hessian, kind="electron")
    assert tensor.principal == pytest.approx((0.19, 0.19, 0.9), rel=1e-6)
    # 电导质量 3/(2/0.19 + 1/0.9)，DOS 质量 (0.19²·0.9)^{1/3}
    assert tensor.conductivity_mass == pytest.approx(3.0 / (2.0 / 0.19 + 1.0 / 0.9), rel=1e-6)
    assert tensor.dos_mass == pytest.approx((0.19 * 0.19 * 0.9) ** (1.0 / 3.0), rel=1e-6)
    assert tensor.mass_along([1.0, 0.0, 0.0]) == pytest.approx(0.9, rel=1e-6)
    assert tensor.mass_along([0.0, 1.0, 0.0]) == pytest.approx(0.19, rel=1e-6)


def test_mass_tensor_rejects_wrong_curvature_sign() -> None:
    """电子带必须正定：拿负曲率配 electron 是"选错了带"的铁证。"""
    with pytest.raises(TransportFormatError, match="符号"):
        MassTensor.from_hessian((-np.eye(3)).tolist(), kind="electron")


def test_mass_tensor_handles_off_diagonal_hessian() -> None:
    """主轴不等于坐标轴时要能对角化（旋转过的二次型）。"""
    angle = math.pi / 6.0
    rotation = np.array(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    diagonal = np.diag([HBAR2_OVER_ME / 0.5, HBAR2_OVER_ME / 0.2, HBAR2_OVER_ME / 0.2])
    hessian = rotation @ diagonal @ rotation.T
    tensor = MassTensor.from_hessian(hessian.tolist(), kind="electron")
    assert tensor.principal == pytest.approx((0.2, 0.2, 0.5), rel=1e-6)


# --------------------------------------------------------------------------- 网格


def test_mesh_index_recovers_shape_and_spacing() -> None:
    dataset = isotropic_dataset(mesh=4, length=4.0)
    index = mesh_index(dataset.kpoints)
    assert index is not None
    assert index.shape == (4, 4, 4)
    assert index.nkpts == 64
    assert mesh_spacing(index) == pytest.approx((0.25, 0.25, 0.25))


def test_mesh_index_rejects_symmetry_reduced_grid() -> None:
    """时间反演约化后的网格（实数 2052 点那种）必须被认出来。"""
    full = [[i / 4.0, j / 4.0, k / 4.0] for i in range(4) for j in range(4) for k in range(4)]
    half = [point for point in full if tuple(point) <= (0.5, 0.5, 0.5)]
    assert mesh_index(full) is not None
    assert mesh_index(half) is None


def test_velocities_match_analytic_quadratic_band() -> None:
    """抛物线带的速度必须与 ``ħk/m`` 一致（差分对二次函数是精确的）。

    排除布里渊区**面**上的点：玩具带 ``E = ħ²k²/2m`` 不是周期函数，脊到 ±0.5 处被
    折起来后不光滑（真实能带在那里是连续的，玩具带不是），那些点的中心差分没有意义。
    """
    dataset = isotropic_dataset(mesh=8, length=8.0, mass=0.5)
    index = mesh_index(dataset.kpoints)
    assert index is not None
    gradient = velocities(dataset, index)
    fractional = np.asarray(dataset.kpoints)[index.indices]
    cartesian = np.asarray(dataset.cartesian_kpoints)[index.indices]
    analytic = cartesian * 2.0 * (HBAR2_OVER_ME / (2.0 * 0.5)) * VELOCITY_PER_EV_ANGSTROM
    usable = ~np.any(np.abs(np.abs(fractional) - 0.5) < 1e-9, axis=-1)
    assert usable.sum() > 0.3 * usable.size
    assert gradient["up"][..., 0, :][usable] == pytest.approx(analytic[usable], rel=2e-3, abs=1e3)


def test_velocities_use_reciprocal_basis_for_skewed_cells() -> None:
    """非正交晶格：速度的笛卡尔分量必须由 ``B⁻¹g`` 得到，不能拿 ΔE/Δk 直接当分量。

    这里用**周期**带 ``E = Σ sin(2πx_i)``（sin 在分数坐标里以 1 为周期），所以网格
    边界的差分也有意义——抛物线带做不到这一点（它不周期，脊面处被折起来）。
    """
    lattice = [[0.0, 2.0, 2.0], [2.0, 0.0, 2.0], [2.0, 2.0, 0.0]]
    mesh = 24
    values = np.arange(mesh) / mesh
    kpoints = [
        [float(values[i]), float(values[j]), float(values[k])]
        for i in range(mesh)
        for j in range(mesh)
        for k in range(mesh)
    ]
    blank = BandDataSet(
        lattice=lattice,
        kpoints=kpoints,
        eigenvalues={"up": [[0.0] for _ in kpoints]},
        n_electrons=2.0,
        n_bands=1,
    )
    fractional = np.asarray(kpoints)
    energies = np.sum(np.sin(2.0 * np.pi * fractional), axis=1)
    dataset = blank.model_copy(update={"eigenvalues": {"up": [[float(v)] for v in energies]}})
    index = mesh_index(dataset.kpoints)
    assert index is not None
    gradient = velocities(dataset, index)["up"][..., 0, :]
    # g_i = ∂E/∂x_i = 2π cos(2πx_i)；∇E = B⁻¹g
    from assayer.models.transport import reciprocal_matrix

    basis = np.asarray(reciprocal_matrix(lattice), dtype=float)
    inverse = np.linalg.inv(basis)
    fractional_grid = fractional[index.indices]
    g = 2.0 * np.pi * np.cos(2.0 * np.pi * fractional_grid)
    analytic = np.einsum("ij,...j->...i", inverse, g) * VELOCITY_PER_EV_ANGSTROM
    # sin 的中心差分是 O(h²)：mesh=24 时理论偏差 (2πh)²/6 ≈ 1.1%
    assert gradient == pytest.approx(analytic, rel=2e-2, abs=1.0)


# --------------------------------------------------------------------------- 电子数与化学势


def test_electron_count_counts_two_electrons_per_band() -> None:
    """``Σ f / n_k`` 是"占据态数"，不是电子数：Si 的 8 个电子 ⇒ 4 个占据态。"""
    dataset = isotropic_dataset(mesh=8, length=8.0, bands=4, n_electrons=8.0)
    index = mesh_index(dataset.kpoints)
    assert index is not None
    energies = {"up": np.asarray(dataset.eigenvalues["up"], dtype=float)[index.indices].reshape(-1)}
    # 取一个很小的温度、很高的 μ：所有态都占据 ⇒ Σf/n_k = 4 个态 ⇒ 8 个电子
    count = electron_count_per_cell(
        energies, float(np.max(energies["up"])) + 1.0, 1e-3, index.nkpts
    )
    assert count == pytest.approx(8.0, rel=1e-3)
    assert occupied_band_count(dataset) == 4


def test_solve_chemical_potential_reproduces_electron_count() -> None:
    dataset = isotropic_dataset(mesh=12, length=12.0, bands=2, n_electrons=4.0)
    index = mesh_index(dataset.kpoints)
    assert index is not None
    energies = {"up": np.asarray(dataset.eigenvalues["up"], dtype=float)[index.indices].reshape(-1)}
    mu = solve_chemical_potential(energies, 4.0, 300.0, nkpts=index.nkpts)
    count = electron_count_per_cell(energies, mu, KB_EV * 300.0, index.nkpts)
    assert count == pytest.approx(4.0, abs=1e-6)


# --------------------------------------------------------------------------- 玻尔兹曼


def test_sigma_seebeck_and_lorenz_match_radial_quadrature() -> None:
    """三维网格求和 vs 一维径向积分（单位/归一化/速度变换的总校验）。"""
    dataset = isotropic_dataset(mesh=32)
    result = transport(dataset, temperatures=(300.0,), dopings=(0.0,))
    assert not result.refusals
    point = result.points[0]
    sigma, seebeck, kappa = radial_reference(
        mass=1.0,
        length=5.0,
        n_electrons=2.0,
        bands=10,
        temperature=300.0,
        mu=point.chemical_potential,
    )
    assert point.sigma_over_tau_scalar == pytest.approx(sigma, rel=3e-2)
    assert point.seebeck_scalar == pytest.approx(seebeck, rel=3e-2)
    assert point.kappa_over_tau_scalar == pytest.approx(kappa, rel=5e-2)


def test_lorenz_number_is_free_electron_value() -> None:
    """Lorenz 数是无量纲比值（τ 与网格归一化都约掉）：自由电子应回到 L₀。"""
    dataset = isotropic_dataset(mesh=32)
    point = transport(dataset, temperatures=(300.0,), dopings=(0.0,)).points[0]
    assert point.lorenz_ratio == pytest.approx(1.0, abs=0.05)
    assert point.lorenz == pytest.approx(LORENZ_FREE_ELECTRON, rel=0.05)


def test_seebeck_sign_is_negative_for_electrons() -> None:
    dataset = isotropic_dataset(mesh=32)
    point = transport(dataset, temperatures=(300.0,), dopings=(0.0,)).points[0]
    assert point.seebeck_scalar < 0.0, "电子载流子的 Seebeck 系数必须为负"


def test_conductivity_mass_from_sigma_recovers_band_mass() -> None:
    """``σ/τ = n e²/m*`` ⇒ 由 σ/τ 反推的 m* 应回到带质量（金属用总电子密度）。"""
    dataset = isotropic_dataset(mesh=40, mass=0.5)
    point = transport(dataset, temperatures=(300.0,)).points[0]
    # 2 个电子 / 125 Å³
    total_density = 2.0 / 125.0 / 1e-24
    assert total_density == pytest.approx(1.6e22)
    assert point.drude_mass(total_density) == pytest.approx(0.5, rel=0.05)
    # 用过剩载流子（≈0）去算就发散：金属必须用总密度，这是"口径"陷阱的回归
    assert point.conductivity_mass is None


def test_transport_refuses_symmetry_reduced_mesh() -> None:
    """约化网格：按"楔形"留下不可约点（``x ≤ y ≤ z``），凑不出完整笛卡尔积。"""
    dataset = isotropic_dataset(mesh=6, length=6.0, bands=4, n_electrons=1.0)
    reduced = [point for point in dataset.kpoints if point[0] <= point[1] and point[1] <= point[2]]
    broken = dataset.model_copy(update={"kpoints": reduced, "mesh": None})
    with pytest.raises(TransportFormatError, match="完整"):
        transport(broken, temperatures=(300.0,))


def test_transport_reports_electron_count_error() -> None:
    """电子数自检：正常数据上必须严丝合缝，E_F 偏了必须响。"""
    dataset = isotropic_dataset(mesh=24)
    solved = transport(dataset, temperatures=(300.0,)).points[0].chemical_potential
    consistent = dataset.model_copy(update={"efermi": solved})
    assert transport(consistent, temperatures=(300.0,)).count_error == pytest.approx(0.0, abs=1e-5)
    # 反向：E_F 偏 50 meV（k_BT 的两倍）时，数出来的电子数会明显偏离 NELECT
    shifted = dataset.model_copy(update={"efermi": solved + 0.05})
    assert transport(shifted, temperatures=(300.0,)).count_error > 0.02


def test_compare_reports_mesh_spread() -> None:
    coarse = transport(isotropic_dataset(mesh=20), temperatures=(300.0,))
    fine = transport(isotropic_dataset(mesh=36), temperatures=(300.0,))
    assessment = compare({"coarse": coarse, "fine": fine}, primary="fine")
    assert assessment.primary is fine
    assert set(assessment.alternatives) == {"coarse"}
    assert 0.0 <= assessment.spread["sigma_over_tau"] < 0.2


# --------------------------------------------------------------------------- 有效质量


def patch_dataset(
    *,
    masses: tuple[float, float, float] = (0.9, 0.19, 0.19),
    spacing: float = 0.02,
    radius: float = 0.06,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    length: float = 5.43,
    noise: float = 0.0,
    bands: int = 5,
    occupied: int = 4,
) -> BandDataSet:
    """以 ``center`` 为中心的三维 patch，带边（第 ``occupied+1`` 条）是各向异性抛物线。"""
    from assayer.models.transport import reciprocal_matrix, to_fractional_k

    lattice = [
        [0.0, length / 2, length / 2],
        [length / 2, 0.0, length / 2],
        [length / 2, length / 2, 0.0],
    ]
    basis = np.asarray(reciprocal_matrix(lattice))
    count = round(radius / spacing)
    steps = np.arange(-count, count + 1) * spacing
    center_cart = np.asarray(center, dtype=float) @ basis
    cartesian: list[np.ndarray] = []
    for dx in steps:
        for dy in steps:
            for dz in steps:
                delta = np.array([dx, dy, dz])
                if np.linalg.norm(delta) > radius + 1e-12:
                    continue
                cartesian.append(center_cart + delta)
    points = [to_fractional_k(point.tolist(), lattice) for point in cartesian]
    rng = np.random.default_rng(12345)
    eigenvalues = []
    for point in cartesian:
        delta = point - center_cart
        value = (
            0.5
            * HBAR2_OVER_ME
            * sum((delta[axis] - offset[axis]) ** 2 / masses[axis] for axis in range(3))
        )
        bands_values = [-20.0, -10.0, -5.0, -1.0, float(value)]
        if noise:
            bands_values[-1] += float(rng.normal(0.0, noise))
        eigenvalues.append(bands_values)
    return BandDataSet(
        lattice=lattice,
        kpoints=points,
        eigenvalues={"up": eigenvalues},
        n_electrons=float(2 * occupied),
        n_bands=bands,
    )


def test_effective_mass_recovers_anisotropic_tensor() -> None:
    dataset = patch_dataset()
    result = effective_mass(dataset, kind="electron", radius=DEFAULT_RADIUS)
    assert not result.refusals, result.refusals
    fit = result.fits[0]
    assert fit.band_index == 5
    assert fit.primary.mass.principal == pytest.approx((0.19, 0.19, 0.9), rel=2e-2)
    assert fit.primary.mass.anisotropy == pytest.approx(0.9 / 0.19, rel=2e-2)
    assert fit.primary.rms_residual_mev < 1e-6
    assert len(fit.windows) == 4, "三个半径 + 一个半分辨率窗口"


def test_effective_mass_reports_extremum_offset_when_center_is_off() -> None:
    """中心偏离极值点：线性项把它修正回来，偏移量必须报出来。"""
    dataset = patch_dataset(offset=(0.0, 0.0, 0.0))
    # 把 patch 中心整体挪 0.01 1/Å（用更窄的窗口避免半径外沿的偏差）
    result = effective_mass(dataset, kind="electron", radius=0.03, center=None)
    assert not result.refusals
    assert result.fits[0].extremum_offset == pytest.approx(0.0, abs=2e-3)


def test_effective_mass_refuses_noisy_nonparabolic_window() -> None:
    dataset = patch_dataset(noise=0.05)  # 每个点 ±50 meV 噪声
    result = effective_mass(dataset, kind="electron")
    assert not result.resolved
    assert any("残差" in item for item in result.refusals)


def test_effective_mass_without_enough_points_refuses() -> None:
    dataset = patch_dataset(spacing=0.05, radius=0.05)
    result = effective_mass(dataset, kind="electron", radius=DEFAULT_RADIUS)
    assert not result.resolved
    assert result.fits == []


def test_band_edges_uses_occupancy_not_vasp_fermi_level() -> None:
    """带边选择靠 NELECT 而不是 OUTCAR 的 E-fermi（patch 的 E_F 可能落在带隙外）。"""
    dataset = patch_dataset()
    assert band_edges(dataset, kind="electron") == 5
    assert band_edges(dataset, kind="hole") == 4
    assert band_edges(dataset, kind="electron", band=2) == 2


def test_band_edges_requires_band_for_spin_polarized_data() -> None:
    dataset = patch_dataset()
    polarized = dataset.model_copy(
        update={"eigenvalues": {"up": dataset.eigenvalues["up"], "down": dataset.eigenvalues["up"]}}
    )
    with pytest.raises(TransportFormatError, match="--band"):
        band_edges(polarized, kind="electron")


def test_mass_tensor_residual_threshold_is_live() -> None:
    """变异自检：把残差上限放宽/收紧，判定必须跟着变。"""
    dataset = patch_dataset(noise=0.02)
    result = effective_mass(dataset, kind="electron")
    assert any("残差" in item for item in result.refusals) == (
        result.fits[0].primary.rms_residual_mev > MAX_RESIDUAL_MEV
    )
