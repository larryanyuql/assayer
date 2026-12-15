"""声子热学性质与虚频稳定性判据（任务 P3-04）。

本模块只做**纯数学**：输入是声子动力学矩阵给出的频率数组（单位 THz，按
``(n_qpoints, n_branches)`` 排列，负值表示虚频——频率平方为负，上游没有用复数表示），
输出每原胞/每摩尔原子的热容、自由能、熵、内能、零点能、声子态密度，以及力学稳定性
判据。不读文件、不打印、不做 I/O。

## 单位口径（容易混，先看这里）

* 频率：**THz**。单模态能量 ``ε = hν`` 用 eV（``H_EV_S`` 的单位是 eV·s，乘 ``1e12``
  把 THz 换成 Hz）。负频率表示虚频，不是数学上的负能量。
* **每原胞**（per primitive cell）：一个 q 点上有 ``n_branches = 3N`` 个模态，对全部
  模态求和即该原胞的振动自由度总量；再对 q 点等权平均（``1/n_qpoints``）就得到每原胞
  的期望值。本模块的 ``*_per_cell`` 字段都是这个口径。
* **每摩尔原子**：把每原胞量除以 ``n_atoms_primitive`` 得到每原子量，再乘
  ``EV_TO_KJMOL * 1000`` 换成 J/mol。因此高温极限是
  ``cv_j_per_mol_atom_k → 3R``（Dulong-Petit），而每原胞热容是 ``3N·k_B``。
  注意：**不能在 q 平均之后再额外乘一次 N**，否则每摩尔原子会得到 ``3N·R`` 而不是
  ``3R``；``n_atoms_primitive`` 只用于"每原胞 ↔ 每摩尔原子"的换算。
* 自由能/内能/零点能：每摩尔**原胞**，kJ/mol；熵：每摩尔原胞，J/(mol·K)。
* DOS：每原胞每 THz 的模态数，积分为 ``3N``。

## 为什么用解析等价形式，而不是直接写 ``exp(x)``

``x = ε/(k_B T)`` 在低温或高频时可达 10³–10⁴ 量级，直接 ``exp(x)`` 会溢出成 ``inf``，
随后 ``inf/inf`` 产生 ``nan``。本模块按区间用代数等价形式：

* ``x > 200``：``1/(e^x-1) = e^{-x}/(1-e^{-x})``，
  ``ln(2sinh(x/2)) = x/2 + ln(1-e^{-x})``，
  ``Cv = k_B x² e^{-x}/(1-e^{-x})²``——只出现会下溢到 0 的 ``e^{-x}``，不会溢出。
* ``x < 1e-6``：两级数 ``1/(e^x-1) = 1/x - 1/2 + x/12``、
  ``Cv = k_B(1 - x²/12)``，避免 ``1-e^{-x}`` 的灾难性相消。
* 中间区：直接形式在 ``e^200 ≈ 7e86`` 以内是安全的。

这三段在数学上完全等价，只是把浮点误差挡在物理量之外；测试里用大 x / 小 x 两个极端
钉住这一点。

## 虚频为什么不计入热学求和

自由能 ``F = k_B T ln(2sinh(x/2))`` 只对实数频率有定义；把负频率代进去等于对负数取
对数（``sinh`` 为负），结果是 ``nan`` 或无意义的复数。虚频模态的物理含义是"该方向上
没有恢复力"，不是"能量为负的振子"，所以正确做法是**把它排除在热学求和之外并计数**
（:attr:`ThermalProperties.n_imaginary_modes`），而不是给它编一个数。DOS 同理只描述
实的振动谱。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

# ---- 物理常数（模块级常量，注释写单位） ----
H_EV_S = 4.135667696e-15  # 普朗克常数，eV·s
KB_EV_PER_K = 8.617333262145e-5  # 玻尔兹曼常数，eV/K
EV_TO_KJMOL = 96.48533212331  # eV → kJ/mol
GAS_CONSTANT_J_PER_MOL_K = 8.31446261815324  # 理想气体常数，J/(mol·K)

#: ``x = hν/(k_B T)`` 低于此值时用级数展开（避免 ``1-e^{-x}`` 相消）。
_SMALL_X = 1e-6
#: ``x`` 高于此值时改用只含 ``e^{-x}`` 的等价形式（避免 ``e^x`` 溢出）。
_LARGE_X = 200.0
#: 稳定性判据最多回报的 soft mode 个数。
_MAX_SOFT_MODES = 8
#: 高斯 DOS 分批累加时每批的目标元素数（避免 (npoints × n_modes) 大矩阵）。
_DOS_CHUNK_ELEMENTS = 4_000_000


class ThermalPoint(BaseModel):
    """一个温度下的热学量。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    temperature_k: float
    cv_ev_per_cell_k: float  # 每原胞热容，eV/K
    cv_j_per_mol_atom_k: float  # 每摩尔原子热容，J/(mol·K)（Dulong-Petit 高温极限 = 3R）
    free_energy_kj_per_mol_cell: float  # 每摩尔"原胞"的赫尔姆霍兹自由能，kJ/mol
    entropy_j_per_mol_cell_k: float  # 每摩尔原胞的熵，J/(mol·K)
    internal_energy_kj_per_mol_cell: float
    zpe_kj_per_mol_cell: float  # 零点能（与温度无关，每行重复给出便于作图）


class ThermalProperties(BaseModel):
    """一条温度扫描上的热学性质汇总。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    points: list[ThermalPoint]
    zpe_kj_per_mol_cell: float
    n_atoms_primitive: int
    n_qpoints: int
    n_branches: int
    n_imaginary_modes: int  # 被**排除**在热学求和之外的虚频模态总数（含权重）
    notes: list[str]


class DensityOfStates(BaseModel):
    """高斯展宽后的声子态密度。

    ``notes`` 是调用方规格里要求"虚频不进 DOS 时说明口径"的落点；规格给出的字段列表
    没有它，这里以**带默认值的附加字段**实现，保证只按那四个字段构造的调用方不被破坏。
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    frequencies_thz: list[float]  # 频率网格（升序）
    dos: list[float]  # 每原胞每 THz 的模态数（积分 ≈ 3N）
    cumulative: list[float]  # 累积模态数（积分到该频率）
    n_modes: float  # 名义模态数 3N（用于核对归一化）
    notes: list[str] = Field(default_factory=list)  # 口径说明（虚频/零频/网格截断）


class SoftMode(BaseModel):
    """一个"软"模态（负频或落在容差内的模态）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    q_frac: tuple[float, float, float] | None  # 该 q 点的分数坐标（调用方给不出就是 None）
    branch: int
    frequency_thz: float


class PhononStability(BaseModel):
    """虚频/力学稳定性判定。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stable: bool
    tolerance_thz: float
    min_frequency_thz: float
    n_imaginary_modes: int  # 严格低于 -tolerance 的模态数
    n_below_zero: int  # 所有负频模态数（含容差内的数值噪声）
    n_qpoints: int
    soft_modes: list[SoftMode]  # 最软的若干个（升序），最多 8 个
    notes: list[str]


# ---------------------------------------------------------------------------
# 输入校验与内部工具
# ---------------------------------------------------------------------------


def _as_frequency_array(frequencies_thz: NDArray[np.float64]) -> NDArray[np.float64]:
    """校验并规范化频率数组，返回 ``float64`` 的二维数组。"""
    array = np.asarray(frequencies_thz, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(
            f"频率数组必须是二维 (n_qpoints, n_branches)，实际 ndim={array.ndim}、"
            f"shape={array.shape}"
        )
    if array.size == 0:
        raise ValueError(f"频率数组为空（shape={array.shape}）：至少要有 1 个 q 点和 1 个分支")
    if not np.all(np.isfinite(array)):
        bad = int(np.count_nonzero(~np.isfinite(array)))
        raise ValueError(
            f"频率数组包含 {bad} 个 NaN/Inf；上游声子动力学矩阵求解可能失败，请先修数据再做热学分析"
        )
    return array


def _check_non_negative_tolerance(tolerance_thz: float, *, name: str) -> float:
    """容差必须有限且非负。"""
    tolerance = float(tolerance_thz)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(f"{name} 必须是有限的非负数，得到 {tolerance_thz!r}")
    return tolerance


def _mode_thermodynamics(
    nu_thz: NDArray[np.float64],
    temperature_k: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """单模态内能 U、自由能 F（均 eV）、热容 Cv（eV/K）。

    调用方保证 ``nu_thz`` 全部为正；这里负责把 ``x = hν/(k_B T)`` 分成大/中/小
    三段，避开 ``exp`` 溢出与 ``1-e^{-x}`` 相消（见模块 docstring）。
    """
    eps = H_EV_S * nu_thz * 1e12  # 单模态能量 hν，eV
    kbt = KB_EV_PER_K * temperature_k
    x = eps / kbt

    energy = np.empty_like(x)
    free_energy = np.empty_like(x)
    heat_capacity = np.empty_like(x)

    small = x < _SMALL_X
    large = x > _LARGE_X
    middle = ~(small | large)

    if np.any(small):
        xs = x[small]
        es = eps[small]
        # 1/(e^x-1) = 1/x - 1/2 + x/12 + O(x^3)
        energy[small] = es * (1.0 / xs + xs / 12.0)
        # ln(2sinh(x/2)) = ln x - x/2 + x²/24 + O(x³)
        free_energy[small] = es * 0.5 + kbt * (np.log(xs) - xs * 0.5 + xs * xs / 24.0)
        # Cv = k_B(1 - x²/12 + O(x⁴))
        heat_capacity[small] = KB_EV_PER_K * (1.0 - xs * xs / 12.0)

    if np.any(middle):
        xm = x[middle]
        em = eps[middle]
        exp_x = np.exp(xm)
        denominator = exp_x - 1.0
        energy[middle] = em * (0.5 + 1.0 / denominator)
        free_energy[middle] = kbt * np.log(2.0 * np.sinh(0.5 * xm))
        heat_capacity[middle] = KB_EV_PER_K * xm * xm * exp_x / (denominator * denominator)

    if np.any(large):
        xl = x[large]
        el = eps[large]
        exp_neg = np.exp(-xl)  # 只会下溢到 0，不会溢出
        one_minus = 1.0 - exp_neg
        energy[large] = el * (0.5 + exp_neg / one_minus)
        free_energy[large] = el * 0.5 + kbt * np.log1p(-exp_neg)
        heat_capacity[large] = KB_EV_PER_K * xl * xl * exp_neg / (one_minus * one_minus)

    return energy, free_energy, heat_capacity


def _as_qfrac(row: Sequence[float]) -> tuple[float, float, float] | None:
    """把一行 q 点分数坐标转成三元组；长度不为 3 时返回 ``None``。"""
    values = [float(component) for component in row]
    if len(values) != 3:
        return None
    return (values[0], values[1], values[2])


# ---------------------------------------------------------------------------
# 热学性质
# ---------------------------------------------------------------------------


def thermal_properties(
    frequencies_thz: NDArray[np.float64],
    *,
    temperatures_k: Sequence[float],
    n_atoms_primitive: int,
    tolerance_thz: float = 0.05,
) -> ThermalProperties:
    """计算声子热容、自由能、熵、内能与零点能。

    Parameters
    ----------
    frequencies_thz
        形状 ``(n_qpoints, n_branches)``，单位 THz；负值表示虚频。
    temperatures_k
        温度扫描点，单位 K；必须 ``> 0``（0 K 的自由能就是 ZPE，单独由
        :attr:`ThermalProperties.zpe_kj_per_mol_cell` 给出，本函数不返回 inf/nan）。
    n_atoms_primitive
        原胞原子数，用于"每原胞 ↔ 每摩尔原子"换算；与 ``n_branches`` 不一致时会记 note。
    tolerance_thz
        判定"负频是数值噪声还是真虚频"的容差，单位 THz。**注意**：无论容差多大，
        ``ν ≤ 0`` 的模态都不进入热学求和（自由能对它无定义），容差只影响诊断文字。

    Returns
    -------
    ThermalProperties
        ``points`` 与输入温度一一对应（保持原顺序）。
    """
    frequencies = _as_frequency_array(frequencies_thz)
    n_qpoints, n_branches = frequencies.shape

    n_atoms = int(n_atoms_primitive)
    if n_atoms != n_atoms_primitive or n_atoms < 1:
        raise ValueError(f"n_atoms_primitive 必须是正整数，得到 {n_atoms_primitive!r}")
    tolerance = _check_non_negative_tolerance(tolerance_thz, name="tolerance_thz")

    if len(temperatures_k) == 0:
        raise ValueError("温度列表为空：至少给出一个 T > 0 的温度（K）")
    temperatures = [float(value) for value in temperatures_k]
    for temperature in temperatures:
        if not np.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"温度必须是有限正数（T > 0 K），得到 {temperature!r}")

    # ν ≤ 0 一律排除：负频（虚频）的自由能无定义，严格 0 的对数发散。
    excluded_mask = frequencies <= 0.0
    n_excluded = int(np.count_nonzero(excluded_mask))
    n_strict_zero = int(np.count_nonzero(frequencies == 0.0))
    real_frequencies = frequencies[~excluded_mask]

    if real_frequencies.size:
        real_eps = H_EV_S * real_frequencies * 1e12
        zpe_ev_per_cell = float(np.sum(real_eps * 0.5)) / n_qpoints
    else:
        zpe_ev_per_cell = 0.0
    zpe_kj_per_cell = zpe_ev_per_cell * EV_TO_KJMOL

    points: list[ThermalPoint] = []
    for temperature in temperatures:
        if real_frequencies.size:
            energy, free_energy, heat_capacity = _mode_thermodynamics(real_frequencies, temperature)
            internal_ev = float(np.sum(energy)) / n_qpoints
            free_ev = float(np.sum(free_energy)) / n_qpoints
            cv_ev = float(np.sum(heat_capacity)) / n_qpoints
        else:
            internal_ev = 0.0
            free_ev = 0.0
            cv_ev = 0.0

        entropy_ev_per_k = (internal_ev - free_ev) / temperature
        points.append(
            ThermalPoint(
                temperature_k=temperature,
                cv_ev_per_cell_k=cv_ev,
                cv_j_per_mol_atom_k=cv_ev * EV_TO_KJMOL * 1000.0 / n_atoms,
                free_energy_kj_per_mol_cell=free_ev * EV_TO_KJMOL,
                entropy_j_per_mol_cell_k=entropy_ev_per_k * EV_TO_KJMOL * 1000.0,
                internal_energy_kj_per_mol_cell=internal_ev * EV_TO_KJMOL,
                zpe_kj_per_mol_cell=zpe_kj_per_cell,
            )
        )

    notes: list[str] = []
    if n_excluded:
        notes.append(
            f"有 {n_excluded} 个 ν ≤ 0 的模态未计入热学求和："
            "虚频模态不参与热学求和（自由能对该模态无定义）。"
        )
    if n_strict_zero:
        notes.append(
            f"其中 {n_strict_zero} 个是严格 0 频（声学支在 Γ 点应严格为 0）："
            "它们同样不参与求和，因为自由能含 ln(ν) 会发散。"
        )
    negative = frequencies[frequencies < 0.0]
    if tolerance > 0.0 and negative.size:
        in_tolerance = int(np.count_nonzero(np.abs(negative) <= tolerance))
        if in_tolerance:
            notes.append(
                f"负频中有 {in_tolerance} 个落在容差 {tolerance:g} THz 内，"
                "属数值噪声；但按定义仍不参与热学求和。"
            )
    if n_branches != 3 * n_atoms:
        notes.append(
            f"n_branches={n_branches} 与 3×n_atoms_primitive={3 * n_atoms} 不一致："
            "每原胞量按实际分支数求和，每摩尔原子量按 n_atoms_primitive 换算，"
            "请核对上游频率数组的口径。"
        )

    return ThermalProperties(
        points=points,
        zpe_kj_per_mol_cell=zpe_kj_per_cell,
        n_atoms_primitive=n_atoms,
        n_qpoints=n_qpoints,
        n_branches=n_branches,
        n_imaginary_modes=n_excluded,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# 声子态密度
# ---------------------------------------------------------------------------


def phonon_dos(
    frequencies_thz: NDArray[np.float64],
    *,
    sigma_thz: float = 0.1,
    npoints: int = 600,
    max_frequency_thz: float | None = None,
) -> DensityOfStates:
    """用高斯展宽计算声子态密度（每原胞模态数）。

    每个模态 ``ν`` 贡献核 ``exp(-(f-ν)²/(2σ²))/(σ√(2π))``；核本身积分为 1，对 q 点
    等权平均后 ``∫ dos df = n_branches = 3N``。**注意**：``n_branches`` 必须是 ``3N``
    （声子动力学矩阵的常规输出），否则 ``n_modes`` 只是实际分支数。

    Parameters
    ----------
    frequencies_thz
        形状 ``(n_qpoints, n_branches)``，单位 THz；``ν < 0`` 的虚频不进入 DOS。
    sigma_thz
        高斯展宽宽度，单位 THz；必须为正。
    npoints
        频率网格点数（≥ 2）。
    max_frequency_thz
        网格上限；``None`` 时取 ``最大频率 + 6σ``，且不低于 1 THz。

    Returns
    -------
    DensityOfStates
        升序网格及对应的 DOS、累积模态数。
    """
    frequencies = _as_frequency_array(frequencies_thz)
    n_qpoints, n_branches = frequencies.shape

    sigma = float(sigma_thz)
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"sigma_thz 必须是有限正数，得到 {sigma_thz!r}")

    n_grid = int(npoints)
    if n_grid != npoints or n_grid < 2:
        raise ValueError(f"npoints 必须是 ≥ 2 的整数，得到 {npoints!r}")

    # 只保留实的振动谱：虚频（ν < 0）没有实的振动模式可数。
    n_imaginary = int(np.count_nonzero(frequencies < 0.0))
    n_zero = int(np.count_nonzero(frequencies == 0.0))
    real_frequencies = frequencies[frequencies >= 0.0]

    if max_frequency_thz is None:
        highest = float(np.max(real_frequencies)) if real_frequencies.size else 0.0
        fmax = max(highest + 6.0 * sigma, 1.0)
        truncated = False
    else:
        fmax = float(max_frequency_thz)
        if not np.isfinite(fmax) or fmax <= 0.0:
            raise ValueError(f"max_frequency_thz 必须是有限正数，得到 {max_frequency_thz!r}")
        highest = float(np.max(real_frequencies)) if real_frequencies.size else 0.0
        truncated = fmax < highest

    grid = np.linspace(0.0, fmax, n_grid)
    dos = np.zeros(n_grid, dtype=np.float64)

    if real_frequencies.size:
        centers = real_frequencies.reshape(-1)
        chunk_size = max(1, _DOS_CHUNK_ELEMENTS // n_grid)
        for start in range(0, centers.size, chunk_size):
            block = centers[start : start + chunk_size]
            offsets = (grid[:, None] - block[None, :]) / sigma
            dos += np.exp(-0.5 * offsets * offsets).sum(axis=1)
        dos /= sigma * np.sqrt(2.0 * np.pi)

    # 对 q 点等权平均：n_branches = 3N 时这已经是"每原胞"的模态数。
    dos /= n_qpoints

    increments = 0.5 * (dos[1:] + dos[:-1]) * np.diff(grid)
    cumulative = np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(increments)))

    notes: list[str] = []
    if n_imaginary:
        notes.append(f"有 {n_imaginary} 个虚频（ν < 0）模态未计入 DOS：DOS 只描述实的振动谱。")
    if real_frequencies.size == 0:
        notes.append("所有模态都是虚频，DOS 与累积模态数全为 0。")
    if n_zero:
        notes.append(
            f"有 {n_zero} 个严格 0 频模态（声学支在 Γ 点）：其高斯核有一半落在 f<0，"
            "所以数值积分会略低于 3N；这是网格从 0 开始的边界效应。"
        )
    if truncated:
        notes.append(
            f"网格上限 {fmax:g} THz 低于最大频率 {highest:g} THz："
            "高能尾部被截断，DOS 积分会低于 3N。"
        )
    if n_branches % 3:
        notes.append(
            f"n_branches={n_branches} 不是 3 的整数倍，无法对应 3N 个模态；n_modes 取实际分支数。"
        )

    return DensityOfStates(
        frequencies_thz=grid.tolist(),
        dos=dos.tolist(),
        cumulative=cumulative.tolist(),
        n_modes=float(n_branches),
        notes=notes,
    )


# ---------------------------------------------------------------------------
# 稳定性判定
# ---------------------------------------------------------------------------


def phonon_stability(
    frequencies_thz: NDArray[np.float64],
    *,
    qpoints_frac: Sequence[Sequence[float]] | None = None,
    tolerance_thz: float = 0.1,
) -> PhononStability:
    """按最低频率与容差判定声子谱是否力学稳定。

    ``stable = min(ν) >= -tolerance_thz``；严格低于 ``-tolerance_thz`` 的模态算真虚频，
    所有负频（含容差内的）另计 :attr:`PhononStability.n_below_zero`，以便把"真不稳定"
    与"声学支 Γ 点的数值零漂移"分开。

    Parameters
    ----------
    frequencies_thz
        形状 ``(n_qpoints, n_branches)``，单位 THz；负值表示虚频。
    qpoints_frac
        可选的 q 点分数坐标，长度须为 ``n_qpoints``、每行 3 个数；给不出时
        ``soft_modes[*].q_frac`` 全为 ``None``。
    tolerance_thz
        容差，单位 THz（必须非负）；容差内视为 0。

    Returns
    -------
    PhononStability
        判据、计数、最软模态（升序，最多 8 个）与诊断。
    """
    frequencies = _as_frequency_array(frequencies_thz)
    n_qpoints, n_branches = frequencies.shape
    tolerance = _check_non_negative_tolerance(tolerance_thz, name="tolerance_thz")

    minimum = float(np.min(frequencies))
    flat_index = int(np.argmin(frequencies))
    min_q, min_branch = divmod(flat_index, n_branches)

    n_imaginary = int(np.count_nonzero(frequencies < -tolerance))
    n_below_zero = int(np.count_nonzero(frequencies < 0.0))
    stable = minimum >= -tolerance

    notes: list[str] = [f"容差 {tolerance:g} THz：容差内视为 0（声学支在 Γ 点应严格为 0）。"]

    qfracs: list[tuple[float, float, float] | None] | None
    if qpoints_frac is None:
        qfracs = None
    else:
        raw_rows = list(qpoints_frac)
        if len(raw_rows) != n_qpoints:
            qfracs = [None] * n_qpoints
            notes.append(
                f"qpoints_frac 长度 {len(raw_rows)} 与 q 点数 {n_qpoints} 不一致："
                "soft_modes 的 q_frac 全部置 None。"
            )
        else:
            qfracs = [_as_qfrac(row) for row in raw_rows]
            if any(item is None for item in qfracs):
                notes.append("qpoints_frac 中有行不是 3 个分量：对应的 q_frac 置 None。")

    soft_modes: list[SoftMode] = []
    if minimum < 0.0:
        flat = frequencies.reshape(-1)
        candidates = [int(index) for index in np.flatnonzero(frequencies < tolerance)]
        candidates.sort(key=lambda index: float(flat[index]))
        for index in candidates[:_MAX_SOFT_MODES]:
            q_index, branch_index = divmod(index, n_branches)
            soft_modes.append(
                SoftMode(
                    q_frac=qfracs[q_index] if qfracs is not None else None,
                    branch=branch_index,
                    frequency_thz=float(flat[index]),
                )
            )
        if len(candidates) > _MAX_SOFT_MODES:
            notes.append(
                f"低于容差的候选软模态共 {len(candidates)} 个，只回报最低的 {_MAX_SOFT_MODES} 个。"
            )

    if not stable:
        notes.append(
            f"最低频率出现在第 {min_q + 1} 个 q 点、第 {min_branch + 1} 个分支"
            f"（均从 1 计）：{minimum:.6g} THz，低于 -{tolerance:g} THz，"
            "判为力学不稳定（虚频意味着该 q 方向没有恢复力）。"
        )
    elif n_below_zero:
        notes.append(f"有负频但在容差内，属数值噪声（共 {n_below_zero} 个）。")
    elif n_imaginary:
        notes.append(f"有 {n_imaginary} 个模态严格低于 -{tolerance:g} THz。")

    return PhononStability(
        stable=stable,
        tolerance_thz=tolerance,
        min_frequency_thz=minimum,
        n_imaginary_modes=n_imaginary,
        n_below_zero=n_below_zero,
        n_qpoints=n_qpoints,
        soft_modes=soft_modes,
        notes=notes,
    )
