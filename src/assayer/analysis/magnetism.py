"""磁学分析：磁矩汇总、自旋密度剖面、磁晶各向异性（P3-06）。

三条判据（每条都能安静地错）：

1. **磁矩是矢量，不是标量**：非共线时总磁矩的模长才是"磁矩"，方向必须报出来；
   方向扫描有没有真的转过去，看的是**横向分量**（磁矩在目标方向上的余量），
   而不是看 INCAR 写了什么。
2. **自旋密度要三源对账**：OUTCAR 的总磁矩、CHGCAR 磁化密度的积分、逐位点投影
   之和，三者应当互相接近（差值是间隙区/FFT 网格/PAW 球的定义差异），对不上就是
   文件不配套或作业被截断。
3. **MAE 必须带误差棒**：meV 量级的能量差，同一方向换一条数值路径就能差出几 μeV。
   等价方向（对称性上真实 MAE 恒为 0）的差值是整条流程的零点误差，比"重复性"更硬。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from assayer.models.magnetism import (
    AnisotropyDirection,
    AnisotropyFit,
    MagneticAnisotropy,
    MagneticMoments,
    MagnetismFormatError,
    SpinDensityMap,
    to_cartesian,
)

if TYPE_CHECKING:  # pragma: no cover - 仅为类型标注，运行期不导入
    from pymatgen.core import Structure

__all__ = [
    "MagneticAnisotropy",
    "MagnetismAnalysis",
    "MomentSummary",
    "SpinDensitySummary",
    "anisotropy",
    "direction_of",
    "moment_summary",
    "planar_average",
    "spin_density_summary",
    "symmetry_equivalent_pairs",
    "theta_deg",
    "uniaxial_fit",
]


class MomentSummary(BaseModel):
    """一份产物的磁矩汇总（μB）。"""

    model_config = ConfigDict(frozen=True)

    total: float = Field(description="总磁矩的模长")
    vector: tuple[float, float, float] = Field(description="自旋子基底下的磁矩矢量")
    cartesian: tuple[float, float, float] = Field(description="换算到笛卡尔坐标的磁矩矢量")
    per_atom: float | None = None
    site_moments: tuple[float, ...] | None = None
    site_sum: float | None = Field(default=None, description="逐位点投影之和（PAW 球内）")
    interstitial: float | None = Field(default=None, description="总磁矩 − 位点之和 = 间隙区贡献")
    orbitals: dict[str, float] | None = None
    transverse_drift: float = 0.0
    noncollinear: bool = False
    saxis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    magmom: tuple[float, ...] | None = None


class SpinDensitySummary(BaseModel):
    """CHGCAR 磁化密度的汇总：积分、每原子磁矩、平面平均剖面。"""

    model_config = ConfigDict(frozen=True)

    grid: tuple[int, int, int]
    electrons: float
    net_moment: float
    per_atom: float
    axis: int = 2
    profile_coords: list[float] = Field(default_factory=list)
    profile: list[float] = Field(default_factory=list)
    deviation_from_outcar: float | None = Field(
        default=None, description="∫m dV − OUTCAR 总磁矩（μB）"
    )


class MagnetismAnalysis(BaseModel):
    """一次磁学分析的全部结论。"""

    model_config = ConfigDict(frozen=True)

    moment: MomentSummary
    spin_density: SpinDensitySummary | None = None
    anisotropy: MagneticAnisotropy | None = None
    diagnostics: list[str] = Field(default_factory=list)


# ------------------------------------------------------------------ 磁矩汇总


def moment_summary(
    moments: MagneticMoments,
    *,
    natoms: int | None = None,
    matrix: tuple[tuple[float, float, float], ...] | None = None,
) -> MomentSummary:
    """从一个 OUTCAR 的磁学证据汇总磁矩。"""
    vector = moments.series.moment
    rotation = np.array(matrix) if matrix is not None else None
    if rotation is not None:
        rotated = rotation @ np.array(vector.components)
        cartesian = (float(rotated[0]), float(rotated[1]), float(rotated[2]))
    else:
        cartesian = to_cartesian(vector.components, moments.saxis)

    site_moments = None
    site_sum = None
    orbitals = None
    if moments.has_site_data:
        site_moments = tuple(float(v) for v in moments.site_moment_magnitudes())
        site_sum = float(sum(site_moments))
        component = "z" if moments.noncollinear else None
        orbitals = moments.orbital_breakdown(component)

    count = natoms if natoms and natoms > 0 else (len(site_moments) if site_moments else None)
    return MomentSummary(
        total=vector.magnitude,
        vector=vector.components,
        cartesian=cartesian,
        per_atom=(vector.magnitude / count if count else None),
        site_moments=site_moments,
        site_sum=site_sum,
        interstitial=(vector.magnitude - site_sum) if site_sum is not None else None,
        orbitals=orbitals,
        transverse_drift=moments.series.transverse_drift(),
        noncollinear=moments.noncollinear,
        saxis=moments.saxis,
        magmom=moments.magmom,
    )


def direction_of(
    moments: MagneticMoments,
    *,
    matrix: tuple[tuple[float, float, float], ...] | None = None,
) -> tuple[tuple[float, float, float], str]:
    """磁化方向（笛卡尔单位矢量）+ 来源说明。

    铁磁用总磁矩；反铁磁的总磁矩会抵消到近零，此时退到**逐位点**矢量
    （取模长最大的那一个）——否则 AFM 的方向会算成"随机数除以零"。
    """
    rotation = np.array(matrix) if matrix is not None else None

    def _to_cartesian(components: tuple[float, float, float]) -> np.ndarray:
        if rotation is not None:
            return np.asarray(rotation @ np.array(components), dtype=float)
        return np.asarray(to_cartesian(components, moments.saxis), dtype=float)

    if moments.noncollinear and moments.has_site_data:
        parts = [np.array(moments.component(axis_name)) for axis_name in ("x", "y", "z")]
        stacked = np.vstack(parts).T  # (natoms, 3)，自旋子基底
        magnitudes = np.linalg.norm(stacked, axis=1)
        total = stacked.sum(axis=0)
        if np.linalg.norm(total) > 0.25 * float(magnitudes.sum() or 1.0):
            vector = _to_cartesian((float(total[0]), float(total[1]), float(total[2])))
            unit = vector / np.linalg.norm(vector)
            return ((float(unit[0]), float(unit[1]), float(unit[2])), "total")
        index = int(np.argmax(magnitudes))
        vector = _to_cartesian(tuple(stacked[index]))
        norm = float(np.linalg.norm(vector))
        if norm <= 0.0:
            raise MagnetismFormatError("逐位点磁矩全为零，无法确定磁化方向")
        unit = vector / norm
        return ((float(unit[0]), float(unit[1]), float(unit[2])), "site")

    vector = _to_cartesian(moments.series.moment.components)
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        raise MagnetismFormatError("总磁矩为零，无法确定磁化方向（磁矩互相抵消的反铁磁？）")
    unit = vector / norm
    return ((float(unit[0]), float(unit[1]), float(unit[2])), "total")


def theta_deg(
    axis: tuple[float, float, float], reference: tuple[float, float, float] = (0.0, 0.0, 1.0)
) -> float:
    """磁化方向与参考轴的夹角（度，0–90°：磁化方向反号是同一件事）。"""
    unit = np.array(axis, dtype=float)
    ref = np.array(reference, dtype=float)
    unit = unit / np.linalg.norm(unit)
    ref = ref / np.linalg.norm(ref)
    return float(math.degrees(math.acos(min(1.0, abs(float(np.dot(unit, ref)))))))


# ------------------------------------------------------------------ 自旋密度


def planar_average(matrix: np.ndarray, axis: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """沿 ``axis`` 的平面平均：``(坐标, 平均值)``。坐标单位是网格步长（分数坐标）。"""
    if axis not in (0, 1, 2):
        raise MagnetismFormatError(f"轴只能是 0/1/2，收到 {axis}")
    other = [index for index in range(3) if index != axis]
    averaged = matrix.mean(axis=tuple(other))
    count = matrix.shape[axis]
    coords = (np.arange(count) + 0.5) / count
    return coords, averaged


def spin_density_summary(
    density: SpinDensityMap,
    *,
    natoms: int | None = None,
    outcar_moment: float | None = None,
    cell_length: float | None = None,
    axis: int = 2,
) -> SpinDensitySummary:
    """磁化密度的积分与剖面。``cell_length`` 给了就把坐标换算成 Å。"""
    if density.magnetization is None:
        if getattr(density, "noncollinear", False):
            # 4 块 CHGCAR 没有单一磁化密度：不能只说"ISPIN=1"（那是错的）。
            raise MagnetismFormatError(
                "这份 CHGCAR 是非共线布局（4 块：电荷 + σx/σy/σz），没有单一磁化密度："
                "请用 magnetization_component('x'/'y'/'z') 取分量、component_moment() "
                "取分量积分，或 spinor_moment_magnitude 取 ∫|m| dV；"
                "本函数的平面平均剖面口径只对共线 ρ↑−ρ↓ 有定义"
            )
        raise MagnetismFormatError(
            "这份 CHGCAR 没有磁化密度（ISPIN=1 或不是自旋极化作业）："
            "只有 ISPIN=2 的 CHGCAR 才有第二块 ρ↑−ρ↓；非共线的 4 块请改用"
            "magnetization_component()/spinor_moment_magnitude 的分量口径"
        )
    moment = density.net_moment
    coords, profile = planar_average(np.asarray(density.magnetization, dtype=float), axis)
    # CHGCAR 存的是 ρ·V_cell（见 SpinDensityMap.electrons 的说明），除以体积才是
    # 真正的密度（μB/Å³）——图上要能读数，就不能留着"乘过体积"的数。
    profile = profile / density.volume
    if cell_length is not None:
        coords = coords * float(cell_length)
    count = natoms if natoms and natoms > 0 else 1
    return SpinDensitySummary(
        grid=density.grid,
        electrons=density.electrons,
        net_moment=moment,
        per_atom=moment / count,
        axis=axis,
        profile_coords=[float(v) for v in coords],
        profile=[float(v) for v in profile],
        deviation_from_outcar=(moment - outcar_moment) if outcar_moment is not None else None,
    )


# ------------------------------------------------------------------ 各向异性


def symmetry_equivalent_pairs(
    structure: Structure, axes: list[tuple[float, float, float]], *, tol: float = 1e-3
) -> list[tuple[int, int]]:
    """用**晶体点群**判定哪些方向对称等价。

    等价方向的真实 MAE 恒为 0，所以它们的能量差就是流程的零点误差。这里用化学结构
    的点群（不磁化）：磁序若进一步降低对称性，等价对只可能**更少**，所以判成等价
    的对要么真等价、要么是我们漏掉了磁序带来的细微差别——后者会让零点误差估计偏
    **保守**（偏大），不会把噪声当信号。
    """
    try:
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    except ImportError:  # pragma: no cover - pymatgen 是硬依赖，理论到不了这里
        return []
    try:
        analyzer = SpacegroupAnalyzer(structure, symprec=tol)
        operations = analyzer.get_point_group_operations(cartesian=True)
    except Exception:  # pragma: no cover - 结构退化（SL/超胞）时判定不了就说不判定
        return []

    units = [np.array(axis, dtype=float) / np.linalg.norm(axis) for axis in axes]
    pairs: list[tuple[int, int]] = []
    for first in range(len(units)):
        for second in range(first + 1, len(units)):
            if np.allclose(units[first], units[second], atol=tol) or np.allclose(
                units[first], -units[second], atol=tol
            ):
                continue
            if _mapped_by(operations, units[first], units[second], tol=tol):
                pairs.append((first, second))
    return pairs


def _mapped_by(
    operations: Sequence[Any], source: np.ndarray, target: np.ndarray, *, tol: float
) -> bool:
    for operation in operations:
        rotated = np.array(operation.apply_rotation_only(source))
        if np.allclose(rotated, target, atol=tol) or np.allclose(rotated, -target, atol=tol):
            return True
    return False


def uniaxial_fit(
    directions: list[AnisotropyDirection],
    reference_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
    *,
    natoms: int = 1,
) -> AnisotropyFit | None:
    """拟合 ``E(θ) = E₀ + K₁ sin²θ + K₂ sin⁴θ``（meV/原子）。

    两个方向只能定 K₁；要到 K₂ 至少需要三个不同的 sin²θ（例如 0°/45°/90°）。
    """
    if len(directions) < 2:
        return None
    sin2: list[float] = []
    energies: list[float] = []
    for direction in directions:
        unit = np.array(direction.axis, dtype=float)
        unit = unit / np.linalg.norm(unit)
        ref = np.array(reference_axis, dtype=float)
        ref = ref / np.linalg.norm(ref)
        sin2.append(1.0 - float(np.dot(unit, ref)) ** 2)
        energies.append(direction.energy_ev / natoms * 1000.0)
    distinct = sorted({round(value, 4) for value in sin2})
    if len(distinct) < 2:
        return None

    matrix = np.array([[1.0, value, value * value] for value in sin2], dtype=float)
    values = np.array(energies, dtype=float)
    k2 = None
    if len(distinct) >= 3:
        coefficients, *_ = np.linalg.lstsq(matrix, values, rcond=None)
        k1 = float(coefficients[1])
        k2 = float(coefficients[2])
        residuals = float(np.linalg.norm(matrix @ coefficients - values))
    else:
        simple = np.array([[1.0, value] for value in sin2], dtype=float)
        coefficients, *_ = np.linalg.lstsq(simple, values, rcond=None)
        k1 = float(coefficients[1])
        residuals = float(np.linalg.norm(simple @ coefficients - values))
    return AnisotropyFit(
        k1=k1,
        k2=k2,
        reference_axis=(
            float(reference_axis[0]),
            float(reference_axis[1]),
            float(reference_axis[2]),
        ),
        residuals=residuals,
        points=len(directions),
    )


def _canonical_axis(axis: tuple[float, float, float]) -> tuple[float, float, float]:
    """轴的方向规范化：绝对值最大的分量为正（``m`` 与 ``−m`` 是同一个轴）。"""
    values = [round(float(component), 3) for component in axis]
    if not values:
        return (0.0, 0.0, 0.0)
    dominant = max(range(len(values)), key=lambda index: abs(values[index]))
    if values[dominant] < 0:
        values = [-component for component in values]
    return (values[0], values[1], values[2])


def anisotropy(
    directions: list[AnisotropyDirection],
    *,
    natoms: int = 1,
    reference_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
    structure: Structure | None = None,
    meshes: dict[str, int] | None = None,
) -> MagneticAnisotropy:
    """由各方向的能量给 MAE、单轴常数与两个误差估计。"""
    if len(directions) < 2:
        raise MagnetismFormatError("MAE 至少要两个方向")
    # ① 重复性：同一方向（按轴分组）内的能量离散。
    #    m 与 −m 是同一个轴：换 SAXIS 的重复作业经常落在反向（实测 Co 的
    #    SAXIS=1 0 0 那次收敛到 (0,0,−1)），不取规范符号就会把"同一方向的重复"
    #    分成两组，噪声估计直接变成 None。
    #    分组键必须带上**网格**：不同网格的总能差 10⁻² eV，同轴但不同网格的两次
    #    会被当成"重复性噪声 4.4 meV/原子"（实测踩到），那是网格差不是噪声。
    groups: dict[tuple[tuple[float, float, float], int | None], list[float]] = {}
    for direction in directions:
        points = (meshes or {}).get(direction.label)
        key = (_canonical_axis(direction.axis), int(points) if points else None)
        groups.setdefault(key, []).append(direction.energy_ev / natoms * 1000.0)
    spreads = [max(values) - min(values) for values in groups.values() if len(values) > 1]
    noise = max(spreads) if spreads else None

    # ② 零点标定：对称等价方向对的能量差（真值 0）
    null_pairs: list[tuple[str, str]] = []
    null_values: list[float] = []
    if structure is not None:
        axes = [direction.axis for direction in directions]
        for first, second in symmetry_equivalent_pairs(structure, axes):
            left, right = directions[first], directions[second]
            null_pairs.append((left.label, right.label))
            null_values.append(abs(left.energy_ev - right.energy_ev) / natoms * 1000.0)
    null_test = max(null_values) if null_values else None

    # ③ 网格收敛：按 NKPTS 分组，各组各自算一个 MAE。
    #    **必须分组**：换 k 网格会让总能平移 10⁻² eV，而 MAE 只有 10⁻⁵ eV——
    #    把两套网格的方向混进同一个 max/min，得到的是"网格差"不是各向异性
    #    （实测：Co 混着算是 4.4 meV/原子，分组后是 0.024 / −0.008）。
    mesh_mae: dict[str, float] = {}
    mesh_points: dict[str, int] = {}
    reference_mesh: int | None = None
    if meshes:
        by_mesh: dict[int, list[AnisotropyDirection]] = {}
        for direction in directions:
            points = meshes.get(direction.label)
            if points:
                mesh_points[direction.label] = int(points)
                by_mesh.setdefault(int(points), []).append(direction)
        comparable: list[int] = []
        for points, group in sorted(by_mesh.items()):
            if len({_canonical_axis(item.axis) for item in group}) < 2:
                continue
            energies = [item.energy_ev for item in group]
            mesh_mae[str(points)] = (max(energies) - min(energies)) / natoms * 1000.0
            comparable.append(points)
        if comparable:
            reference_mesh = max(comparable)  # 最密的那套

    reference_directions = (
        [item for item in directions if mesh_points.get(item.label) == reference_mesh]
        if reference_mesh is not None
        else directions
    )
    return MagneticAnisotropy(
        natoms=natoms,
        directions=list(directions),
        fit=uniaxial_fit(reference_directions, reference_axis, natoms=natoms),
        noise_mev_per_atom=noise,
        null_test_mev_per_atom=null_test,
        null_pairs=null_pairs,
        mesh_mae_mev_per_atom=mesh_mae,
        mesh_points=mesh_points,
        reference_mesh_points=reference_mesh,
        reference_axis=(
            float(reference_axis[0]),
            float(reference_axis[1]),
            float(reference_axis[2]),
        ),
    )


def moment_consistency(
    summary: MomentSummary,
    density: SpinDensitySummary | None,
    *,
    tolerance: float = 0.02,
) -> list[str]:
    """三源对账（OUTCAR 总磁矩 / CHGCAR 积分 / 位点之和），返回诊断文字。"""
    notes: list[str] = []
    if density is not None and density.deviation_from_outcar is not None:
        deviation = density.deviation_from_outcar
        scale = max(abs(summary.total), 1e-9)
        if abs(deviation) / scale > tolerance:
            notes.append(
                f"CHGCAR 磁化密度积分 {density.net_moment:.3f} μB 与 OUTCAR 总磁矩 "
                f"{summary.total:.3f} μB 差 {deviation:+.3f} μB（>{tolerance:.0%}）："
                "两者不是同一次作业的产物，或 CHGCAR 被截断"
            )
    if summary.site_sum is not None and summary.interstitial is not None:
        scale = max(abs(summary.total), 1e-9)
        if abs(summary.interstitial) / scale > 0.25:
            notes.append(
                f"位点投影之和 {summary.site_sum:.3f} μB 占总量 {summary.total:.3f} μB 的 "
                f"{summary.site_sum / scale:.0%}：间隙区贡献异常大，检查 LORBIT 与截断半径"
            )
    if summary.transverse_drift > 0.1:
        notes.append(
            f"磁矩横向漂移 {summary.transverse_drift:.3f} μB：SCF 期间方向转过了 0.1 μB 以上，"
            "该方向的能量不再是「沿这个方向」的能量（考虑 I_CONSTRAINED_M）"
        )
    return notes
