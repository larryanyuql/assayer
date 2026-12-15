"""P3-06：磁学分析（磁矩汇总、自旋密度、MAE 与误差地板）。

这里守的三条判据：

1. **MAE 必须带误差棒**：同一方向换数值路径的重复性噪声、以及**对称等价方向**
   （真实 MAE 恒为 0）的零点标定，两者都要能算出来；
2. **对称等价要靠结构算**：立方 Fe 的 [100] 与 [001] 是点群等价的，单轴 Co 的
   c 轴与面内不等价——同一个函数必须能分开这两件事；
3. **自旋密度要能与 OUTCAR 对账**：积分差超过 2% 就要报出来。
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from pymatgen.core import Lattice, Structure

from assayer.analysis.magnetism import (
    anisotropy,
    direction_of,
    moment_consistency,
    moment_summary,
    planar_average,
    spin_density_summary,
    symmetry_equivalent_pairs,
    theta_deg,
    uniaxial_fit,
)
from assayer.engines.vasp.chgcar import parse_chgcar_file
from assayer.engines.vasp.magnetization import (
    MagnetismFormatError,
    MomentVector,
    parse_magnetic_moments_file,
)
from assayer.models.magnetism import (
    AnisotropyDirection,
    MagneticMoments,
    MagnetizationSeries,
    MagnetizationStep,
    SiteMomentRow,
    SiteMomentTable,
    SpinDensityMap,
)

FIXTURES = Path(__file__).parent / "fixtures" / "magnetism"


def bcc_fe(a: float = 2.87) -> Structure:
    return Structure(
        lattice=Lattice.cubic(a),
        species=["Fe", "Fe"],
        coords=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        coords_are_cartesian=False,
    )


def hcp_co(a: float = 2.507, c: float = 4.069) -> Structure:
    return Structure(
        lattice=Lattice.hexagonal(a, c),
        species=["Co", "Co"],
        coords=[[1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]],
        coords_are_cartesian=False,
    )


@pytest.fixture(scope="module")
def moments() -> MagneticMoments:
    return parse_magnetic_moments_file(FIXTURES / "Fe_ncl.OUTCAR")


# ------------------------------------------------------------------ 磁矩汇总


def test_moment_summary_of_noncollinear(moments: MagneticMoments) -> None:
    summary = moment_summary(moments, natoms=2)
    assert summary.total == pytest.approx(4.5623, abs=1e-3)
    assert summary.per_atom == pytest.approx(2.2812, abs=1e-3)
    assert summary.site_moments is not None
    assert summary.site_sum == pytest.approx(4.584, abs=2e-2)
    # 位点（PAW 球内）之和略大于总量：间隙区的 s/p 磁矩是负的
    assert summary.interstitial is not None and summary.interstitial < 0.0
    assert summary.orbitals is not None and summary.orbitals["d"] > 4.0


def test_moment_summary_uses_the_vasp_matrix(moments: MagneticMoments) -> None:
    """有 OUTCAR 自印的变换矩阵时用它换算（默认 SAXIS 下与公式一致）。"""
    summary = moment_summary(moments, natoms=2, matrix=moments.cartesian_matrix)
    assert summary.cartesian[2] == pytest.approx(summary.total, abs=1e-6)


def test_direction_of_ferromagnet_is_the_total_moment(moments: MagneticMoments) -> None:
    axis, source = direction_of(moments)
    assert source == "total"
    assert axis[2] == pytest.approx(1.0, abs=1e-3)


def test_direction_of_antiferromagnet_falls_back_to_sites() -> None:
    """AFM 的总磁矩会抵消到近零：方向必须退到逐位点矢量，否则会除以零。"""

    def table(component: str, values: tuple[float, ...]) -> SiteMomentTable:
        return SiteMomentTable(
            kind="magnetization",
            component=component,
            channels=("s", "p", "d", "tot"),
            rows=tuple(
                SiteMomentRow(ion=index + 1, values={"s": 0.0, "p": 0.0, "d": value, "tot": value})
                for index, value in enumerate(values)
            ),
        )

    moments = MagneticMoments(
        series=MagnetizationSeries(
            steps=[MagnetizationStep(index=1, electrons=16.0, moment=MomentVector(z=0.02))]
        ),
        tables=[
            table("x", (0.0, 0.0)),
            table("y", (0.0, 0.0)),
            table("z", (2.1, -2.1)),
        ],
        noncollinear=True,
    )
    axis, source = direction_of(moments)
    assert source == "site"
    assert axis[2] == pytest.approx(1.0, abs=1e-6)


def test_direction_of_zero_moment_raises() -> None:
    moments = MagneticMoments(
        series=MagnetizationSeries(
            steps=[MagnetizationStep(index=1, electrons=16.0, moment=MomentVector(z=0.0))]
        ),
        noncollinear=True,
    )
    with pytest.raises(MagnetismFormatError):
        direction_of(moments)


def test_theta_deg() -> None:
    assert theta_deg((0.0, 0.0, 1.0)) == pytest.approx(0.0, abs=1e-9)
    assert theta_deg((1.0, 0.0, 0.0)) == pytest.approx(90.0, abs=1e-9)
    assert theta_deg((0.0, 0.0, -1.0)) == pytest.approx(0.0, abs=1e-9)  # 反号是同一个方向
    assert theta_deg((1.0, 0.0, 1.0)) == pytest.approx(45.0, abs=1e-9)


# ------------------------------------------------------------------ 对称等价


def test_cubic_axes_are_symmetry_equivalent() -> None:
    """立方 Fe：⟨100⟩ 内的三个方向点群等价 ⇒ 真实 MAE 恒为 0。"""
    pairs = symmetry_equivalent_pairs(bcc_fe(), [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)])
    assert len(pairs) == 3


def test_hexagonal_axis_is_not_equivalent_to_in_plane() -> None:
    """六角 Co：c 轴与面内不等价（这正是 MAE 不为零的原因）。"""
    pairs = symmetry_equivalent_pairs(hcp_co(), [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0)])
    assert pairs == []


def test_equivalent_directions_are_related_by_sixty_degrees_not_ninety() -> None:
    """六角面内的等价方向差 **60°**（六重轴），不是 90°。

    这一条是判据本身的判据：``[100]`` 与 ``[010]`` 在六角晶体里**不**点群等价
    （90° 旋转不在六重群内），它们能量相同只是因为各向异性是单轴的——把这两种
    "相同"混为一谈，零点标定就会把物理信号当成噪声。
    """
    sixty = (0.5, math.sqrt(3.0) / 2.0, 0.0)
    assert symmetry_equivalent_pairs(hcp_co(), [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]) == []
    assert symmetry_equivalent_pairs(hcp_co(), [(1.0, 0.0, 0.0), sixty]) == [(0, 1)]


# ------------------------------------------------------------------ MAE


def _direction(label: str, axis: tuple[float, float, float], energy: float) -> AnisotropyDirection:
    return AnisotropyDirection(label=label, axis=axis, energy_ev=energy, theta_deg=theta_deg(axis))


def test_mae_sign_and_easy_axis() -> None:
    """MAE = E(难) − E(易) > 0；Co 的易轴是 c。"""
    directions = [
        _direction("z", (0.0, 0.0, 1.0), -14.086629),
        _direction("x", (1.0, 0.0, 0.0), -14.086596),
    ]
    result = anisotropy(directions, natoms=2, structure=hcp_co())
    assert result.easy.label == "z"
    assert result.hard.label == "x"
    assert result.mae_mev_per_atom == pytest.approx(0.0165, abs=1e-3)
    assert result.resolved  # 没有噪声估计 → 不判"未分辨"
    assert result.null_test_mev_per_atom is None


def test_mae_repeatability_noise() -> None:
    """同一方向两种数值路径：差值就是重复性噪声。"""
    directions = [
        _direction("z1", (0.0, 0.0, 1.0), -14.0866290),
        _direction("z2", (0.0, 0.0, 1.0), -14.0866305),  # 差 1.5 μeV/cell
        _direction("x1", (1.0, 0.0, 0.0), -14.0865960),
        _direction("x2", (1.0, 0.0, 0.0), -14.0865970),
    ]
    result = anisotropy(directions, natoms=2, structure=hcp_co())
    # 1.5 μeV 每**原胞**、2 个原子 ⇒ 每原子 0.75 μeV
    assert result.noise_mev_per_atom == pytest.approx(0.00075, abs=2e-4)


def test_mae_null_test_for_cubic_iron() -> None:
    """立方 Fe 的等价方向差（真值 0）就是整条流程的零点误差。"""
    directions = [
        _direction("z", (0.0, 0.0, 1.0), -16.47722521),
        _direction("x", (1.0, 0.0, 0.0), -16.47722463),
    ]
    result = anisotropy(directions, natoms=2, structure=bcc_fe())
    assert result.null_pairs == [("z", "x")]
    assert result.null_test_mev_per_atom == pytest.approx(0.00029, abs=2e-4)
    # 信号（0.29 μeV/原子）× 小于两倍门限 ⇒ 必须判"未分辨"
    assert not result.resolved


def test_mae_needs_two_directions() -> None:
    with pytest.raises(MagnetismFormatError):
        anisotropy([_direction("z", (0.0, 0.0, 1.0), -1.0)], natoms=1)


def test_uniaxial_fit_recovers_k1_and_k2() -> None:
    """三点（0°/45°/90°）应还原 K₁ 与 K₂（meV/原子）。"""
    k1, k2 = 0.030, 0.012
    directions = []
    for angle in (0.0, 45.0, 90.0):
        radians = math.radians(angle)
        energy = -10.0 + (k1 * math.sin(radians) ** 2 + k2 * math.sin(radians) ** 4) / 1000.0
        axis = (math.sin(radians), 0.0, math.cos(radians))
        directions.append(_direction(f"{angle:g}", axis, energy))
    fit = uniaxial_fit(directions, natoms=1)
    assert fit is not None
    assert fit.k1 == pytest.approx(k1, abs=1e-6)
    assert fit.k2 == pytest.approx(k2, abs=1e-6)
    assert fit.points == 3


def test_uniaxial_fit_with_two_points_has_no_k2() -> None:
    directions = [
        _direction("z", (0.0, 0.0, 1.0), -10.0),
        _direction("x", (1.0, 0.0, 0.0), -9.99997),
    ]
    fit = uniaxial_fit(directions, natoms=1)
    assert fit is not None
    assert fit.k2 is None
    assert fit.k1 == pytest.approx(0.03, abs=1e-9)


def test_mae_is_grouped_by_k_mesh() -> None:
    """**不同 k 网格的总能不可比**：MAE 必须取自同一套网格，组间差异单独报。"""
    directions = [
        # 600 点：z 比 x 低 48.8 μeV/原胞
        _direction("z600", (0.0, 0.0, 1.0), -14.08662900),
        _direction("x600", (1.0, 0.0, 0.0), -14.08658021),
        # 1152 点：x 反而更低（15.9 μeV），但总能整体平移了 8.8 meV
        _direction("z1152", (0.0, 0.0, 1.0), -14.07780081),
        _direction("x1152", (1.0, 0.0, 0.0), -14.07781675),
    ]
    meshes = {"z600": 600, "x600": 600, "z1152": 1152, "x1152": 1152}
    result = anisotropy(directions, natoms=2, meshes=meshes)
    # 参考网格 = 最密的那套（1152）：x 比 z 低 ⇒ 易轴 = x
    assert result.reference_mesh_points == 1152
    assert result.easy.label == "x1152"
    assert result.mae_mev_per_atom == pytest.approx(0.00797, abs=1e-4)
    assert set(result.mesh_mae_mev_per_atom) == {"600", "1152"}
    assert result.mesh_mae_mev_per_atom["600"] == pytest.approx(0.02445, abs=1e-4)
    assert result.mesh_spread_mev_per_atom == pytest.approx(0.01648, abs=1e-4)
    # 网格散布大于信号 ⇒ 必须判"未分辨"
    assert not result.resolved


def test_repeatability_does_not_mix_meshes() -> None:
    """同轴但不同网格的两次不是"重复性噪声"——那是网格差（10⁻² eV 量级）。"""
    directions = [
        _direction("z600", (0.0, 0.0, 1.0), -14.08662900),
        _direction("x600", (1.0, 0.0, 0.0), -14.08658021),
        _direction("z1152", (0.0, 0.0, 1.0), -14.07780081),
        _direction("x1152", (1.0, 0.0, 0.0), -14.07781675),
    ]
    meshes = {"z600": 600, "x600": 600, "z1152": 1152, "x1152": 1152}
    result = anisotropy(directions, natoms=2, meshes=meshes)
    assert result.noise_mev_per_atom is None


def test_mae_is_reported_per_atom_not_per_cell() -> None:
    """同一个能量差，原子数变了每原子值要跟着变（最容易差 2 倍的地方）。"""
    directions = [
        _direction("z", (0.0, 0.0, 1.0), -10.0),
        _direction("x", (1.0, 0.0, 0.0), -9.9999),
    ]
    two_atoms = anisotropy(directions, natoms=2)
    four_atoms = anisotropy(directions, natoms=4)
    assert two_atoms.mae_mev_per_atom == pytest.approx(0.05, abs=1e-9)
    assert four_atoms.mae_mev_per_atom == pytest.approx(0.025, abs=1e-9)


# ------------------------------------------------------------------ 自旋密度


def test_spin_density_summary_matches_outcar() -> None:
    density = parse_chgcar_file(FIXTURES / "Fe_col.CHGCAR")
    summary = spin_density_summary(density, natoms=2, outcar_moment=4.5543, cell_length=2.87)
    assert summary.net_moment == pytest.approx(4.5549, abs=5e-3)
    assert summary.per_atom == pytest.approx(2.2775, abs=5e-3)
    assert summary.deviation_from_outcar == pytest.approx(0.0006, abs=5e-3)
    assert len(summary.profile) == 10
    assert summary.profile_coords[-1] == pytest.approx(2.87 * 0.95, abs=1e-6)


def test_spin_density_profile_is_density_per_volume() -> None:
    """剖面必须是 μB/Å³（CHGCAR 存的是 ρ·V_cell，不除体积就读不出物理量）。"""
    grid = (4, 4, 4)
    density = SpinDensityMap(
        grid=grid,
        cell=((2.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 2.0)),
        charge=[[[4.0 for _ in range(4)] for _ in range(4)] for _ in range(4)],
        magnetization=[[[2.0 for _ in range(4)] for _ in range(4)] for _ in range(4)],
    )
    summary = spin_density_summary(density, natoms=1)
    # 均匀磁化 2.0（ρ·V 口径）→ 2.0 / 8 Å³ = 0.25 μB/Å³
    assert all(value == pytest.approx(0.25) for value in summary.profile)
    assert summary.net_moment == pytest.approx(2.0)


def test_planar_average_shape() -> None:
    import numpy as np

    matrix = np.arange(24, dtype=float).reshape(2, 3, 4)
    coords, profile = planar_average(matrix, axis=2)
    assert len(coords) == 4
    assert profile[0] == pytest.approx(matrix[:, :, 0].mean())


def test_planar_average_rejects_bad_axis() -> None:
    import numpy as np

    with pytest.raises(MagnetismFormatError):
        planar_average(np.zeros((2, 2, 2)), axis=3)


# ------------------------------------------------------------------ 对账


def test_consistency_flags_chgcar_mismatch() -> None:
    density = parse_chgcar_file(FIXTURES / "Fe_col.CHGCAR")
    # 故意给一个不对的 OUTCAR 磁矩（3.0 而不是 4.554）
    summary = spin_density_summary(density, natoms=2, outcar_moment=3.0)
    moment = moment_summary(parse_magnetic_moments_file(FIXTURES / "Fe_col.OUTCAR"), natoms=2)
    notes = moment_consistency(moment, summary)
    assert any("差" in note for note in notes)


def test_consistency_is_quiet_when_sources_agree() -> None:
    density = parse_chgcar_file(FIXTURES / "Fe_col.CHGCAR")
    summary = spin_density_summary(density, natoms=2, outcar_moment=density.net_moment)
    moment = moment_summary(parse_magnetic_moments_file(FIXTURES / "Fe_col.OUTCAR"), natoms=2)
    assert moment_consistency(moment, summary) == []
