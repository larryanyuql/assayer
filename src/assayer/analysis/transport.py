"""输运派生量：带边有效质量张量与常数弛豫时间近似（CRTA）下的玻尔兹曼输运（P3-07）。

两块内容互相独立，但**共用一个判据**：数值要能被解析解或另一条路径复核。

## 一、有效质量：二阶导，所以两件事会致命

``m*_ij = ħ² [∂²E/∂k_i∂k_j]⁻¹``。二阶导对噪声极敏感，因此：

1. **必须在带边附近取一个三维 patch**：沿高对称路径的一维采样给不出横质量（Si 的
   Δ 谷横质量要垂直于 Γ-X 方向）。拟合是**笛卡尔 k 空间的三维二次型**：
   ``E(dk) = c + b·dk + dkᵀA·dk``，其中 ``H = 2A``。
2. **中心不必正好是极值点**：线性项 ``b`` 会把它修正到 ``dk* = -½A⁻¹b``。但
   ``|dk*|`` 相对半径太大就说明中心/带选错了，此时给 refusal 而不是一个数。

窗口（半径）是唯一必须由人决定的参数，所以**同时报三个半径 + 一个半分辨率窗口**，
散布就是误差棒（与 P3-06 的"多个误差源"同一个做法）。

## 二、玻尔兹曼输运：两道硬约束

半经典输运（常数 τ）::

    σ_ij/τ = e²/(N_k V) Σ_{k,n} v_i v_j (-∂f/∂E)
    S      = -(1/eT)·L0⁻¹·L1    （**矩阵求解**；L0 即上面的 v⊗v 核，L1 带 (E-μ) 权重）
    κ_ij/τ = 1/(T N_k V) Σ v_i v_j (E-μ)²(-∂f/∂E)

    S 的逐元素相除（``l1/l0``）只在张量**严格对角且无简并**时碰巧等价：非对角
    σ 是求和噪声，当分母会放大成非物理的非对角分量（B-8）。

1. **k 网格必须是完整网格**。VASP 的 ``ISYM=0`` 仍会做时间反演约化（实测 16³ 只给
   2052 点而不是 4096），速度的差分邻居就没了。这里由 k 点本身反推网格形状，凑不出
   完整笛卡尔积就**拒绝**，绝不拿约化网格硬算。
2. **速度要按倒格基变换**：``g_i = ∂E/∂x_i``（分数坐标方向）经 ``∇E = B⁻¹g`` 才得到
   笛卡尔分量。非正交晶格上直接拿 ``ΔE/Δk`` 当分量会把各向异性算错。

**载流子浓度必须由人给**（``doping``）：本征半导体在 300 K 的载流子数远低于 k 网格
能分辨的下限，"自洽 μ"只会给出 0 电导率。金属不需要（μ 就是费米面）。

单位换算全部写成显式常量：能带数据是 eV 与 1/Å，输运量是 SI。
"""

from __future__ import annotations

import numpy as np

from assayer.models.transport import (
    KB_EV,
    BandDataSet,
    BandEdgeFit,
    BandEdgeKind,
    EffectiveMassResult,
    MassTensor,
    MassWindow,
    TransportAssessment,
    TransportFormatError,
    TransportPoint,
    TransportResult,
    cell_volume,
    reciprocal_matrix,
    to_cartesian_k,
)

#: 基本常量（SI）。1 eV·Å → 1.5193e5 m/s 已在 models 里定义，这里只做输运那一半。
ELEMENTARY_CHARGE = 1.602176634e-19
EV_IN_JOULE = 1.602176634e-19
ANGSTROM_IN_M = 1.0e-10

#: 默认温度（K）与拟合半径（1/Å）。
DEFAULT_TEMPERATURES = (300.0,)
DEFAULT_RADIUS = 0.06

#: 抛物线拟合残差上限（meV）：超过它就不是抛物线（窗口过宽/带选错）。
MAX_RESIDUAL_MEV = 5.0

#: 极值点偏移上限（相对半径）：超过它说明中心没选在带边附近。
MAX_OFFSET_FRACTION = 0.5

#: 一次拟合至少要几个 k 点（二次型有 10 个参数）。
MIN_FIT_POINTS = 12

#: 费米窗里至少要几个态：少于它，展宽后的 δ 函数根本没被采样，输运积分不可解。
MIN_WINDOW_STATES = 20

#: σ 张量按"奇异"拒绝的条件数上限。float64 的 ``1/eps≈4.5e15`` 是机器精度下的
#: 严格奇异；取 ``1e12`` 留三个半数量级的余量——cond 超过它时 ``solve`` 的相对
#: 误差已被放大到 >1e-4，解出来的 S 只是舍入噪声的重新排列。宁可拒绝（refusal
#: 会让 CLI 以 ``EXIT_REFUSE`` 退出）也不给一个看着像数的错数。
MAX_SIGMA_CONDITION = 1.0e12


# --------------------------------------------------------------------------- 网格


class MeshIndex:
    """完整均匀 k 网格：形状、``(i,j,k) → 点序号`` 映射、各轴出现的坐标值。"""

    __slots__ = ("indices", "shape", "values")

    def __init__(self, shape: tuple[int, int, int], indices: np.ndarray, values: list[list[float]]):
        self.shape = shape
        #: ``indices[i1, i2, i3]`` = 该网格点在原始 k 点列表里的序号。
        self.indices = indices
        #: 每个轴上出现的分数坐标（升序，已归到 [0,1)）。
        self.values = values

    @property
    def nkpts(self) -> int:
        return self.shape[0] * self.shape[1] * self.shape[2]


def mesh_index(kpoints: list[list[float]]) -> MeshIndex | None:
    """从分数坐标反推完整网格；不是完整网格时返回 ``None``。

    **这是"约化网格"的唯一可靠哨兵**：不完整的网格凑不出 ``n1×n2×n3`` 的笛卡尔积，
    而只看 k 点个数是看不出来的（2052 个点不一定是 16³ 的一部分，也可能是别的网格）。
    """
    coordinates = np.asarray(kpoints, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        return None
    axes: list[list[float]] = []
    for axis in range(3):
        axes.append(sorted({round(float(value) % 1.0, 6) for value in coordinates[:, axis]}))
    shape = (len(axes[0]), len(axes[1]), len(axes[2]))
    if shape[0] * shape[1] * shape[2] != len(coordinates):
        return None
    lookup = [{value: position for position, value in enumerate(axis)} for axis in axes]
    indices = np.full(shape, -1, dtype=int)
    for order, point in enumerate(coordinates):
        key = tuple(lookup[axis][round(float(point[axis]) % 1.0, 6)] for axis in range(3))
        if indices[key] != -1:
            return None
        indices[key] = order
    if bool((indices < 0).any()):
        return None
    return MeshIndex(shape, indices, axes)


def mesh_spacing(index: MeshIndex) -> tuple[float, float, float]:
    """各轴步长（分数坐标）：完整网格上必须是常数 ``1/n``。

    取"最小相邻间距"与"首尾环回缺口"的较小者——Γ 居中的偶数网格两个缺口不完全相等
    （0 到 1/n 与 (n-1)/n 到 1），用最小值才不会高估步长。
    """
    spacings: list[float] = []
    for axis_values in index.values:
        if len(axis_values) < 2:
            spacings.append(1.0)
            continue
        steps = np.diff(np.asarray(axis_values))
        gap = 1.0 - (axis_values[-1] - axis_values[0])
        spacings.append(float(min(steps.min(), gap)))
    return (spacings[0], spacings[1], spacings[2])


# --------------------------------------------------------------------------- 带边


def occupied_band_count(dataset: BandDataSet) -> int | None:
    """占据带数（非自旋极化：``NELECT/2``）。

    VASP 的 EIGENVAL 每条带装 2 个电子（ISPIN=1）。自旋极化时两条通道各占一部分，
    ``NELECT`` 推不出来 ⇒ 返回 ``None``，调用方必须用 ``--band`` 指定。

    **不用 OUTCAR 的 ``E-fermi`` 判定**：patch 计算的 E_F 只由那几十个 k 点决定，
    可能落在带隙之外（实测 Si 的 Δ patch 印 3.35 eV，比价带顶还低 2.5 eV），按它切分会
    把整条价带判成空带。这是本任务最隐蔽的一条。
    """
    if dataset.n_electrons is None:
        return None
    if len(dataset.eigenvalues) != 1:
        return None
    count = round(float(dataset.n_electrons) / 2.0)
    if count < 1 or count > dataset.n_bands:
        return None
    return count


def band_edges(dataset: BandDataSet, *, kind: BandEdgeKind, band: int | None = None) -> int:
    """带边所在带的序号（1 起）。``electron`` ⇒ 占据带数+1，``hole`` ⇒ 占据带数。"""
    if band is not None:
        if not 1 <= band <= dataset.n_bands:
            raise TransportFormatError(f"--band {band} 越界：本份数据只有 {dataset.n_bands} 条带")
        return band
    occupied = occupied_band_count(dataset)
    if occupied is None:
        raise TransportFormatError(
            "自旋极化/非共线数据无法由 NELECT 推占据带数：请用 --band 指定带序号"
        )
    edge = occupied + 1 if kind == "electron" else occupied
    if not 1 <= edge <= dataset.n_bands:
        raise TransportFormatError(
            f"{kind} 带边落在第 {edge} 条带，但只有 {dataset.n_bands} 条带（NBANDS 不够？）"
        )
    return edge


# --------------------------------------------------------------------------- 有效质量


def _design_matrix(deltas: np.ndarray) -> np.ndarray:
    """二次型的 10 列设计矩阵（含线性项，因此中心不必在极值点上）。"""
    x, y, z = deltas[:, 0], deltas[:, 1], deltas[:, 2]
    return np.column_stack([np.ones_like(x), x, y, z, x * x, y * y, z * z, x * y, x * z, y * z])


def _fit_quadratic(
    deltas: np.ndarray, energies: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """最小二乘拟合 ``E = c + b·dk + dkᵀA dk``；返回 ``(c, b, A, 残差 meV)``。"""
    design = _design_matrix(deltas)
    coefficients, *_ = np.linalg.lstsq(design, energies, rcond=None)
    c = float(coefficients[0])
    b = np.asarray(coefficients[1:4], dtype=float)
    values = np.asarray(coefficients[4:], dtype=float)
    matrix = np.zeros((3, 3), dtype=float)
    matrix[0, 0], matrix[1, 1], matrix[2, 2] = values[0], values[1], values[2]
    matrix[0, 1] = matrix[1, 0] = values[3] / 2.0
    matrix[0, 2] = matrix[2, 0] = values[4] / 2.0
    matrix[1, 2] = matrix[2, 1] = values[5] / 2.0
    residual = float(np.sqrt(np.mean((design @ coefficients - energies) ** 2))) * 1e3
    return c, b, matrix, residual


def _fit_window(
    deltas: np.ndarray, energies: np.ndarray, *, kind: BandEdgeKind, label: str, radius: float
) -> tuple[MassWindow, float, np.ndarray]:
    """在给定点上拟合一条带；返回 ``(窗口结果, 极值偏移, 极值相对中心的笛卡尔位移)``。"""
    if deltas.shape[0] < MIN_FIT_POINTS:
        raise TransportFormatError(
            f"{label}：只有 {deltas.shape[0]} 个 k 点，二次型拟合至少要 {MIN_FIT_POINTS} 个"
        )
    c, b, matrix, residual = _fit_quadratic(deltas, energies)
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError as exc:  # pragma: no cover - 退化数据
        raise TransportFormatError(f"{label}：二次型奇异，无法求极值/质量") from exc
    offset_vector = -0.5 * (inverse @ b)
    mass = MassTensor.from_hessian((2.0 * matrix).tolist(), kind=kind)
    span = float(np.max(np.abs(energies - c))) * 1e3
    window = MassWindow(
        label=label,
        radius=radius,
        n_points=int(deltas.shape[0]),
        mass=mass,
        rms_residual_mev=residual,
        energy_span_mev=span,
    )
    return window, float(np.linalg.norm(offset_vector)), offset_vector


def effective_mass(
    dataset: BandDataSet,
    *,
    kind: BandEdgeKind = "electron",
    band: int | None = None,
    spin: str = "up",
    radius: float = DEFAULT_RADIUS,
    center: list[float] | None = None,
) -> EffectiveMassResult:
    """带边有效质量张量拟合（三个窗口 + 半分辨率窗口）。

    ``center`` 是**分数坐标**的 patch 中心；不给时用所有 k 点的重心（等权采样时
    与 patch 中心一致）。
    """
    if spin not in dataset.eigenvalues:
        raise TransportFormatError(f"没有自旋通道 {spin!r}：可选 {list(dataset.eigenvalues)}")
    if radius <= 0.0:
        raise TransportFormatError(f"拟合半径必须为正，得到 {radius}")
    if kind not in {"electron", "hole"}:
        raise TransportFormatError(f"带边类型只能是 electron/hole，得到 {kind!r}")

    energies = np.asarray(dataset.eigenvalues[spin], dtype=float)
    cartesian = np.asarray(dataset.cartesian_kpoints, dtype=float)
    if center is not None:
        if len(center) != 3:
            raise TransportFormatError(f"center 必须是三个数，得到 {center!r}")
        anchor = np.asarray(to_cartesian_k(center, dataset.lattice), dtype=float)
    else:
        anchor = cartesian.mean(axis=0)
    deltas = cartesian - anchor
    distances = np.linalg.norm(deltas, axis=1)

    index = band_edges(dataset, kind=kind, band=band)
    column = energies[:, index - 1]
    refusals: list[str] = []
    notes: list[str] = []

    windows: list[MassWindow] = []
    primary_offset = 0.0
    primary_extremum = anchor
    primary_energy = 0.0
    for current in (radius, 0.75 * radius, 0.5 * radius):
        mask = distances <= current + 1e-9
        if int(mask.sum()) < MIN_FIT_POINTS:
            continue
        try:
            window, offset, offset_vector = _fit_window(
                deltas[mask],
                column[mask],
                kind=kind,
                label=f"R={current:.3f}（{int(mask.sum())} 点）",
                radius=current,
            )
        except TransportFormatError as exc:
            # 曲率符号不对 = 选错了带（或窗口里混进了带交叉）：这是判据，不是异常
            refusals.append(f"R={current:.3f} 1/Å：{exc}")
            continue
        if not windows:
            primary_offset = offset
            primary_extremum = anchor + offset_vector
            primary_energy = _extremum_energy(deltas[mask], column[mask], offset_vector)
        windows.append(window)

    spacing = _infer_spacing(deltas)
    if spacing is not None and spacing > 0.0:
        steps = np.rint(deltas / spacing)
        coarse = (np.all(np.abs(steps) % 2 < 0.5, axis=1)) & (distances <= radius + 1e-9)
        if int(coarse.sum()) >= MIN_FIT_POINTS:
            try:
                window, _, _ = _fit_window(
                    deltas[coarse],
                    column[coarse],
                    kind=kind,
                    label=f"半分辨率 2h（{int(coarse.sum())} 点）",
                    radius=radius,
                )
            except TransportFormatError as exc:
                refusals.append(f"半分辨率窗口：{exc}")
            else:
                windows.append(window)

    if not windows:
        refusals.append(
            f"半径 {radius:.3f} 1/Å 内可用 k 点不足 {MIN_FIT_POINTS} 个：无法做三维二次型拟合"
        )
        return EffectiveMassResult(
            fits=[],
            efermi=dataset.efermi,
            refusals=refusals,
            notes=notes,
            lattice=dataset.lattice,
            n_kpoints=len(dataset.kpoints),
        )

    fit = BandEdgeFit(
        spin=spin,
        band_index=index,
        kind=kind,
        center=[float(value) for value in (center or [0.0, 0.0, 0.0])],
        center_cartesian=[float(value) for value in anchor],
        extremum_cartesian=[float(value) for value in primary_extremum],
        extremum_offset=primary_offset,
        energy_at_extremum=primary_energy,
        windows=windows,
        n_points_total=int((distances <= radius + 1e-9).sum()),
    )

    for window in windows:
        if window.rms_residual_mev > MAX_RESIDUAL_MEV:
            refusals.append(
                f"{window.label} 的抛物线拟合残差 {window.rms_residual_mev:.2f} meV 超过 "
                f"{MAX_RESIDUAL_MEV:.1f} meV：窗口过宽或选错了带"
            )
    if primary_offset > MAX_OFFSET_FRACTION * windows[0].radius:
        refusals.append(
            f"拟合出的极值点偏离 patch 中心 {primary_offset:.4f} 1/Å"
            f"（半径 {windows[0].radius:.3f}）：中心没选在带边附近"
        )
    if windows[0].energy_span_mev > 200.0:
        notes.append(
            f"主窗口内能量跨度 {windows[0].energy_span_mev:.0f} meV："
            "非抛物线项可能已污染曲率，看窗口散布"
        )

    return EffectiveMassResult(
        fits=[fit],
        efermi=dataset.efermi,
        refusals=refusals,
        notes=notes,
        lattice=dataset.lattice,
        n_kpoints=len(dataset.kpoints),
    )


def _extremum_energy(deltas: np.ndarray, energies: np.ndarray, offset: np.ndarray) -> float:
    """二次型在极值点处的能量（绝对零点同 EIGENVAL，不含费米能参考）。"""
    c, b, matrix, _ = _fit_quadratic(deltas, energies)
    return float(c + float(b @ offset) + float(offset @ matrix @ offset))


def _infer_spacing(deltas: np.ndarray) -> float | None:
    """从 patch 的偏移量反推 k 步长（最小的非零分量）。

    重心的微小漂移会给出 1e-17 量级的"非零"分量，所以先滤掉近零值——否则步长会被
    估成 0，``deltas/spacing`` 直接除零。
    """
    magnitudes = np.abs(deltas)
    magnitudes = magnitudes[magnitudes > 1e-3 * float(magnitudes.max(initial=0.0))]
    if magnitudes.size == 0:
        return None
    return float(magnitudes.min())


# --------------------------------------------------------------------------- 玻尔兹曼输运


def velocities(dataset: BandDataSet, index: MeshIndex) -> dict[str, np.ndarray]:
    """``v = ∇_k E/ħ``（m/s），形状 ``(n1, n2, n3, n_bands, 3)``。

    分数坐标方向的差分 ``g_i = ∂E/∂x_i`` 经 ``∇E = B⁻¹g`` 换成笛卡尔分量。网格是
    周期的，所以差分用 ``np.roll`` 环回（布里渊区边界处的邻居是另一侧的点）。
    """
    basis = np.asarray(reciprocal_matrix(dataset.lattice), dtype=float)
    inverse = np.linalg.inv(basis)
    spacing = mesh_spacing(index)
    shape = index.shape
    result: dict[str, np.ndarray] = {}
    for spin, values in dataset.eigenvalues.items():
        energies = np.asarray(values, dtype=float)
        gradient = np.zeros((*shape, dataset.n_bands, 3), dtype=float)
        for band in range(dataset.n_bands):
            field = energies[index.indices, band]
            for axis in range(3):
                forward = np.roll(field, -1, axis=axis)
                backward = np.roll(field, 1, axis=axis)
                gradient[..., band, axis] = (forward - backward) / (2.0 * spacing[axis])
        cartesian = np.einsum("ij,...j->...i", inverse, gradient)
        result[spin] = cartesian * 1.51926744e5
    return result


def _fermi(energy: np.ndarray, mu: float, kt: float) -> np.ndarray:
    """费米分布（用 ``tanh`` 写，避免 ``exp`` 溢出）。"""
    return 0.5 * (1.0 - np.tanh((energy - mu) / (2.0 * kt)))


def _fermi_derivative(energy: np.ndarray, mu: float, kt: float) -> np.ndarray:
    """``-∂f/∂E``（1/eV）：``(1/4kT)·sech²(x/2)``。"""
    return (1.0 - np.tanh((energy - mu) / (2.0 * kt)) ** 2) / (4.0 * kt)


def electron_count_per_cell(
    energies: dict[str, np.ndarray], mu: float, kt: float, nkpts: int
) -> float:
    """每原胞电子数：``(2/n_spin) · Σ_spin Σ_kb f / n_k``。

    ⚠️ **``f`` 是"每个态"的占据数，不是电子数**：ISPIN=1 时一条带装 2 个电子（自旋简并），
    所以 ``Σ_kb f / n_k`` 等于 ``NELECT/2`` 而不是 ``NELECT``。少了这个 2，玻尔兹曼的
    载流子浓度与费米能会整体错一倍（而且电导率看起来仍然"像个数字"）。
    """
    total = 0.0
    for values in energies.values():
        total += float(np.sum(_fermi(np.ravel(values), mu, kt)))
    return (2.0 / max(1, len(energies))) * total / nkpts


def solve_chemical_potential(
    energies: dict[str, np.ndarray],
    n_electrons: float,
    temperature: float,
    *,
    offset: float = 0.0,
    nkpts: int = 1,
    tolerance: float = 1e-10,
) -> float:
    """解出满足电子数的化学势（eV）。

    ``offset`` 是**每原胞的额外电子数**：0 = 自洽（中性），负值 = 电子掺杂（n 型），
    正值 = 空穴掺杂（p 型）。
    """
    stacked = np.concatenate([np.ravel(values) for values in energies.values()])
    kt = KB_EV * temperature
    target = float(n_electrons) + float(offset)
    low = float(np.min(stacked)) - 1.0
    high = float(np.max(stacked)) + 1.0
    for _ in range(300):
        middle = 0.5 * (low + high)
        if electron_count_per_cell(energies, middle, kt, nkpts) > target:
            high = middle
        else:
            low = middle
        if high - low < tolerance:
            break
    return 0.5 * (low + high)


def _solve_seebeck(
    sigma: np.ndarray, l1: np.ndarray, temperature: float
) -> tuple[np.ndarray, str | None]:
    """Seebeck 张量 ``S = -(1/eT)·L0⁻¹·L1``（玻尔兹曼输运定义，矩阵求解）。

    ``sigma`` 是 L0（``v⊗v·(-∂f/∂E)`` 的求和，eV 世界），``l1`` 是 L1（带
    ``(E-μ)`` 权重的同款核）。**不能逐元素相除**：那只在张量严格对角且无简并时
    等价——非对角 σ 是 1e-17 量级的求和噪声，被当分母会放大成非物理的非对角
    分量（B-8：立方夹具实测 +550 μV/K 的伪值）。

    σ 为零/奇异/近奇异时返回 ``(零矩阵, 拒绝理由)``——调用方把理由放进
    ``refusals``，绝不静默掩零。``LinAlgError`` 也走同一条拒绝路径，不让命令崩。
    """
    try:
        singular_values = np.linalg.svd(sigma, compute_uv=False)
    except np.linalg.LinAlgError:
        return np.zeros((3, 3)), "σ 张量含 NaN/Inf，无法做 SVD，该点 Seebeck 置零"
    largest = float(singular_values.max(initial=0.0))
    if largest == 0.0:
        return np.zeros((3, 3)), "σ 张量全为 0（费米窗里没有可用载流子），该点 Seebeck 置零"
    smallest = float(singular_values.min())
    # 秩亏矩阵的最小奇异值恰为 0.0：Python 的 float 除法会直接 ZeroDivisionError，
    # 必须显式落成 inf 走下面的拒绝路径。
    condition = largest / smallest if smallest > 0.0 else float("inf")
    if not bool(np.isfinite(condition)) or condition > MAX_SIGMA_CONDITION:
        return (
            np.zeros((3, 3)),
            f"σ 张量奇异/近奇异（cond={condition:.3g}，上限 {MAX_SIGMA_CONDITION:.3g}）："
            "L0⁻¹L1 的解被舍入噪声支配，该点 Seebeck 置零",
        )
    try:
        solved = np.linalg.solve(sigma, l1)
    except np.linalg.LinAlgError as exc:
        return np.zeros((3, 3)), f"σ 张量求解失败（LinAlgError: {exc}），该点 Seebeck 置零"
    # e 取电子电荷的绝对值（n 型为负）；L1·L0⁻¹ 量纲是 eV，乘 eV→J 再除以 e·T
    # ⇒ V/K，与旧标量实现同一量纲口径。
    return -(EV_IN_JOULE / (ELEMENTARY_CHARGE * temperature)) * solved, None


def transport(
    dataset: BandDataSet,
    *,
    temperatures: tuple[float, ...] | list[float] = DEFAULT_TEMPERATURES,
    dopings: tuple[float, ...] | list[float] = (0.0,),
    smearing_scale: float = 1.0,
) -> TransportResult:
    """常数弛豫时间近似下的输运系数（每个温度 × 每个 ``doping`` 一个点）。

    ``dopings`` 单位 cm⁻³，**正 = 空穴（p 型）、负 = 电子（n 型）**，``0.0`` = 自洽费米能
    （金属的物理情形）。
    """
    if smearing_scale <= 0.0:
        raise TransportFormatError(f"展宽系数必须为正，得到 {smearing_scale}")
    index = mesh_index(dataset.kpoints)
    if index is None:
        raise TransportFormatError(
            "k 点不是完整的均匀网格（对称性约化过？）：玻尔兹曼输运需要速度的差分邻居，"
            "请用 ISYM=-1 生成全网格"
        )
    n_electrons = dataset.n_electrons
    if n_electrons is None:
        raise TransportFormatError("缺少 NELECT：无法确定费米能")
    volume = cell_volume(dataset.lattice)
    if volume <= 0.0:
        raise TransportFormatError("原胞体积为 0")

    nkpts = index.nkpts
    gradient = velocities(dataset, index)
    energy_by_spin = {
        spin: np.asarray(values, dtype=float)[index.indices].reshape(nkpts * dataset.n_bands)
        for spin, values in dataset.eigenvalues.items()
    }
    velocity_by_spin = {
        spin: gradient[spin].reshape(nkpts * dataset.n_bands, 3) for spin in gradient
    }
    volume_m3 = volume * ANGSTROM_IN_M**3
    notes: list[str] = []
    refusals: list[str] = []

    # 电子数自检：在 VASP 自印的 E_F 上数一遍电子（权重/网格归一化的哨兵）
    count_error: float | None = None
    if dataset.efermi is not None:
        counted = electron_count_per_cell(energy_by_spin, dataset.efermi, KB_EV * 300.0, nkpts)
        count_error = abs(counted - n_electrons)

    points: list[TransportPoint] = []
    window_counts: list[int] = []
    for temperature in temperatures:
        kt = KB_EV * temperature * smearing_scale
        for doping in dopings:
            # cm⁻³ → 每原胞的额外电子数（负 = 电子掺杂）
            target_offset = -float(doping) * 1e6 * volume_m3
            mu = solve_chemical_potential(
                energy_by_spin,
                n_electrons,
                temperature * smearing_scale,
                offset=target_offset,
                nkpts=nkpts,
            )
            sigma = np.zeros((3, 3))
            l1 = np.zeros((3, 3))
            l2 = np.zeros((3, 3))
            for spin, values in energy_by_spin.items():
                weight = _fermi_derivative(values, mu, kt)
                velocity = velocity_by_spin[spin]
                kernel = weight[:, None, None] * velocity[:, :, None] * velocity[:, None, :]
                sigma += kernel.sum(axis=0)
                delta = values - mu  # eV
                l1 += (kernel * delta[:, None, None]).sum(axis=0)
                l2 += (kernel * (delta * delta)[:, None, None]).sum(axis=0)
            # 自旋简并：ISPIN=1 时每个 (k, 带) 态装 2 个电子 ⇒ 求和乘 2/n_spin
            # （与 electron_count_per_cell 同一个因子；漏掉它 σ 会小一半）
            degeneracy = 2.0 / max(1, len(energy_by_spin))
            sigma *= degeneracy
            l1 *= degeneracy
            l2 *= degeneracy
            cells = nkpts * volume_m3
            # σ/τ：e²/(N V) Σ v v (-∂f/∂E)[1/eV] / (eV→J)
            sigma_si = sigma / cells / EV_IN_JOULE * ELEMENTARY_CHARGE**2
            # S = -(1/eT)·L0⁻¹·L1（模块 docstring §二）：矩阵求解，不是逐元素相除
            # （B-8）。σ 奇异/近奇异时 _solve_seebeck 显式拒绝，不静默掩零。
            seebeck, seebeck_refusal = _solve_seebeck(sigma, l1, temperature)
            if seebeck_refusal is not None:
                refusals.append(
                    f"T={temperature:g} K、doping={doping:+.3g} cm⁻³：{seebeck_refusal}"
                )
            # κ/τ：1/(T N V) Σ v v (ΔE)²(-∂f/∂E)，(ΔE_J)²·W_J = (ΔE_eV)²·W_eV·(eV→J)
            kappa_si = l2 / cells / temperature * EV_IN_JOULE
            window_states = sum(
                int(np.sum(np.abs(np.ravel(values) - mu) < kt))
                for values in energy_by_spin.values()
            )
            window_counts.append(window_states)
            electrons = electron_count_per_cell(energy_by_spin, mu, kt, nkpts)
            # 载流子浓度：正 = 空穴（p 型）、负 = 电子（n 型），与 --doping 的符号同向
            carrier = (n_electrons - electrons) / volume_m3
            points.append(
                TransportPoint(
                    temperature=temperature,
                    doping_cm3=float(doping),
                    chemical_potential=mu,
                    mu_shift=None if dataset.efermi is None else mu - dataset.efermi,
                    carrier_density_cm3=carrier / 1e6,
                    electron_count=electrons,
                    sigma_over_tau=sigma_si.tolist(),
                    seebeck=seebeck.tolist(),
                    kappa_over_tau=kappa_si.tolist(),
                )
            )

    if count_error is not None and count_error > 0.02:
        refusals.append(
            f"电子数自检失败：在 VASP 的 E-fermi 上数出 "
            f"{n_electrons + count_error:.4f} 个电子，应为 {n_electrons:.4f}"
            "（k 点权重/网格不完整？）"
        )
    if all(abs(point.carrier_density_cm3) < 1e15 for point in points):
        notes.append(
            "载流子浓度接近 0（中性/本征）：金属读的就是费米面（σ/τ 与 S 有意义），"
            "半导体在这一点的自由载流子比 k 网格能分辨的下限还少；"
            "要迁移率请用 --doping 指定载流子浓度（μ 与 m*_cond 都要求 n ≠ 0）"
        )
    if window_counts and min(window_counts) < MIN_WINDOW_STATES:
        refusals.append(
            f"费米窗（|E-μ|<kT）里只有 {min(window_counts)} 个态，少于 {MIN_WINDOW_STATES}："
            "展宽后的 δ 函数没被采样，σ/τ 与 S 都是网格噪声。加密 k 网格（提高配方里的 "
            "kpoints density）或加大 --smearing-scale"
        )
    if dataset.efermi is None:
        notes.append("没有 OUTCAR 的 E-fermi：只有自洽化学势，无法做 E_F 对照")

    return TransportResult(
        mesh=index.shape,
        nkpts=nkpts,
        volume=volume,
        n_electrons=n_electrons,
        efermi_vasp=dataset.efermi,
        points=points,
        notes=notes,
        refusals=refusals,
        count_error=count_error,
        window_states=min(window_counts) if window_counts else None,
    )


def compare(
    results: dict[str, TransportResult],
    *,
    primary: str,
    spread_limit: float = 0.05,
) -> TransportAssessment:
    """多套网格的对照：同 ``(温度, 掺杂)`` 逐点比较相对偏差，取最大值作为散布。"""
    if primary not in results:
        raise TransportFormatError(f"主结果 {primary!r} 不在 {list(results)} 里")
    main = results[primary]
    alternatives = {label: value for label, value in results.items() if label != primary}
    getters = {
        "sigma_over_tau": lambda point: point.sigma_over_tau_scalar,
        "seebeck": lambda point: point.seebeck_scalar,
        "kappa_over_tau": lambda point: point.kappa_over_tau_scalar,
    }
    spread: dict[str, float] = {}
    for name, getter in getters.items():
        worst = 0.0
        for alternative in alternatives.values():
            for point in main.points:
                other = _matching(alternative, point.temperature, point.carrier_density_cm3)
                if other is None:
                    continue
                mine, theirs = getter(point), getter(other)
                scale = max(abs(mine), abs(theirs))
                if scale <= 0.0:
                    continue
                worst = max(worst, abs(mine - theirs) / scale)
        spread[name] = worst
    return TransportAssessment(
        primary=main,
        alternatives=alternatives,
        spread=spread,
        spread_limit=spread_limit,
    )


def _matching(result: TransportResult, temperature: float, carrier: float) -> TransportPoint | None:
    """找同一温度、同一载流子浓度的点（跨网格比的是同一个物理态）。"""
    best: TransportPoint | None = None
    for point in result.points:
        if abs(point.temperature - temperature) > 1e-6:
            continue
        if best is None or abs(point.carrier_density_cm3 - carrier) < abs(
            best.carrier_density_cm3 - carrier
        ):
            best = point
    return best


__all__ = [
    "DEFAULT_RADIUS",
    "DEFAULT_TEMPERATURES",
    "MAX_OFFSET_FRACTION",
    "MAX_RESIDUAL_MEV",
    "MAX_SIGMA_CONDITION",
    "MIN_FIT_POINTS",
    "MeshIndex",
    "band_edges",
    "compare",
    "effective_mass",
    "electron_count_per_cell",
    "mesh_index",
    "mesh_spacing",
    "occupied_band_count",
    "solve_chemical_potential",
    "transport",
    "velocities",
]
