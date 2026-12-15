"""输运数据模型：有效质量张量与玻尔兹曼输运系数（设计文档 §5「输运性质」）。

与 ``models/magnetism.py`` 同样的理由单独成模块：``analysis/`` 只许依赖 ``models/``，
而 EIGENVAL 的解析在 ``engines/``。**数据与判据分家**：这里只放"能带数据长什么样"与
"输运结果怎么存"，抛物线拟合与玻尔兹曼积分在 ``analysis/transport.py``。

## 单位约定（三处最容易错的地方，全部在字段名里写清）

1. **质量**一律以电子质量 ``m_e`` 为单位；把二阶导换成质量的常数是
   ``ħ²/m_e = 7.6199641 eV·Å²``（:data:`HBAR2_OVER_ME`）。
2. **速度**：``v = ∇_k E / ħ``。能带数据给的是 eV 与 1/Å，所以
   ``1 (eV·Å) → 1.5193e5 m/s``（:data:`VELOCITY_PER_EV_ANGSTROM`）。
3. **σ、κ 都带"除以 τ"的帽子**：常数弛豫时间近似下只能给出 ``σ/τ``、``κ/τ`` 与
   无量纲的 Lorenz 数。把 ``σ/τ`` 当电导率报出去是本任务最容易犯的错
   （差 14 个数量级，而且看起来很像一个数）。

玻尔兹曼那一套公式与单位见 :mod:`assayer.analysis.transport`。
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

#: ``ħ²/m_e``：把 ``∂²E/∂k²``（eV·Å²）换成质量的常数。
HBAR2_OVER_ME = 7.6199641

#: ``1 (eV·Å)`` 对应的速度（m/s）：``e·1e-10 / ħ``。
VELOCITY_PER_EV_ANGSTROM = 1.51926744e5

#: 自由电子的 Lorenz 数 ``π²k_B²/(3e²)``（W·Ω/K²）。
LORENZ_FREE_ELECTRON = 2.44295e-8

#: 判"没有载流子"的密度下限（cm⁻³）。低于它 μ 与 m* 都不可定义：
#: 金属的中性点只剩 k 网格能分辨的残余（实测 ~1e9），未掺杂半导体的本征浓度更低。
UNDOPED_DENSITY_CM3 = 1.0e15

#: ``k_B``（eV/K）。
KB_EV = 8.617333262e-5

#: 带边类型：导带底（电子）与价带顶（空穴）。
BandEdgeKind = Literal["electron", "hole"]


class TransportFormatError(ValueError):
    """输运输入不合法（能带数据形状不符、k 网格不是完整网格、张量不可对角化）。"""


# --------------------------------------------------------------------------- 坐标


def reciprocal_matrix(lattice: list[list[float]]) -> list[list[float]]:
    """倒格基（行向量 ``b_i = 2π (A⁻¹)ᵀ``，单位 1/Å）。

    与 ``engines/vasp/eigenval.py`` 的私有实现同源：两份都在各自的层里（``models``
    与 ``engines`` 不能互相 import），口径必须一致——``k`` 的笛卡尔长度直接决定
    有效质量的数值，差一个 ``2π`` 就是 6.28 倍的错。
    """
    matrix = np.asarray(lattice, dtype=float)
    if matrix.shape != (3, 3):
        raise TransportFormatError(f"晶格必须是 3×3 矩阵，得到 {matrix.shape}")
    determinant = float(np.linalg.det(matrix))
    if abs(determinant) < 1e-12:
        raise TransportFormatError("晶格体积为 0，无法求倒格矢")
    inverse = np.linalg.inv(matrix)
    return [[float(2.0 * math.pi * inverse[j][i]) for j in range(3)] for i in range(3)]


def to_cartesian_k(
    kpoint: list[float] | tuple[float, ...], lattice: list[list[float]]
) -> list[float]:
    """分数坐标 → 倒空间笛卡尔坐标（1/Å，含 2π）。"""
    basis = np.asarray(reciprocal_matrix(lattice), dtype=float)
    return [float(value) for value in np.asarray(kpoint, dtype=float) @ basis]


def to_fractional_k(
    kpoint: list[float] | tuple[float, ...], lattice: list[list[float]]
) -> list[float]:
    """倒空间笛卡尔坐标（1/Å）→ 分数坐标。"""
    basis = np.asarray(reciprocal_matrix(lattice), dtype=float)
    return [float(value) for value in np.asarray(kpoint, dtype=float) @ np.linalg.inv(basis)]


def cell_volume(lattice: list[list[float]]) -> float:
    """原胞体积（Å³）。"""
    return abs(float(np.linalg.det(np.asarray(lattice, dtype=float))))


# --------------------------------------------------------------------------- 有效质量


class MassTensor(BaseModel):
    """有效质量张量 ``m*_ij``（单位 ``m_e``），带主轴分解。

    ``matrix`` 由带边附近的抛物线拟合给出（:meth:`from_hessian`），主轴质量
    ``eigenvalues`` 是实验/文献里常引用的"纵/横有效质量"。三个主质量都为正才算
    物理上成立——出现负值说明拟合窗口跨过了带交叉，或者把"极大"当成了"极小"。
    """

    model_config = ConfigDict(extra="forbid")

    matrix: list[list[float]]
    eigenvalues: list[float]
    #: 行 = 主轴单位矢量（与 ``eigenvalues`` 一一对应，笛卡尔坐标）。
    eigenvectors: list[list[float]]

    @classmethod
    def from_hessian(cls, hessian: list[list[float]], *, kind: BandEdgeKind) -> MassTensor:
        """由 ``∂²E/∂k²``（eV·Å²）求质量张量。

        定义 ``E(k) = ħ²k²/(2m*)`` ⇒ ``m* = ħ²/H``。空穴带曲率为负，取绝对值后
        质量为正（文献里的空穴质量也是正数）。
        """
        matrix = np.asarray(hessian, dtype=float)
        if matrix.shape != (3, 3):
            raise TransportFormatError(f"Hessian 必须是 3×3，得到 {matrix.shape}")
        symmetric = 0.5 * (matrix + matrix.T)
        # 电子带：H > 0；空穴带：H < 0。统一成"主轴质量为正"的口径。
        sign = 1.0 if kind == "electron" else -1.0
        signed = sign * symmetric
        eigenvalues_h, _ = np.linalg.eigh(signed)
        if float(np.min(eigenvalues_h)) <= 0.0:
            raise TransportFormatError(
                "曲率的符号与带边类型不符（电子带的 H 应为正定、空穴带为负定）："
                f"特征值 {np.round(eigenvalues_h, 6).tolist()}"
            )
        mass_matrix = sign * HBAR2_OVER_ME * np.linalg.inv(symmetric)
        eigenvalues_m, eigenvectors_m = np.linalg.eigh(0.5 * (mass_matrix + mass_matrix.T))
        order = np.argsort(eigenvalues_m)
        return cls(
            matrix=[[float(value) for value in row] for row in mass_matrix.tolist()],
            eigenvalues=[float(eigenvalues_m[index]) for index in order],
            eigenvectors=[[float(value) for value in eigenvectors_m[:, index]] for index in order],
        )

    @property
    def principal(self) -> tuple[float, float, float]:
        """三个主轴质量（升序，``m_e``）。"""
        first, second, third = self.eigenvalues
        return (first, second, third)

    @property
    def isotropic(self) -> bool:
        """主轴质量是否落在 ±2% 内（立方对称的带边应当各向同性）。"""
        values = [abs(value) for value in self.eigenvalues]
        return max(values) / min(values) < 1.02

    @property
    def anisotropy(self) -> float:
        """最大/最小主轴质量之比。"""
        return self.eigenvalues[-1] / self.eigenvalues[0]

    @property
    def conductivity_mass(self) -> float:
        """电导有效质量 ``3 / (1/m₁ + 1/m₂ + 1/m₃)``。

        与玻尔兹曼的 ``σ/τ`` 对照时用的就是它：``σ/τ = n e²/m*_cond``。
        """
        return 3.0 / sum(1.0 / value for value in self.eigenvalues)

    @property
    def dos_mass(self) -> float:
        """态密度有效质量 ``(m₁m₂m₃)^{1/3}``。"""
        return float(np.cbrt(self.eigenvalues[0] * self.eigenvalues[1] * self.eigenvalues[2]))

    def mass_along(self, direction: list[float] | tuple[float, ...]) -> float:
        """沿任意方向 ``u`` 的质量 ``1/(uᵀM⁻¹u)``（``u`` 不必归一）。"""
        vector = np.asarray(direction, dtype=float)
        norm = float(np.linalg.norm(vector))
        if norm <= 0.0:
            raise TransportFormatError("方向不能是零矢量")
        unit = vector / norm
        inverse = np.linalg.inv(np.asarray(self.matrix, dtype=float))
        return float(1.0 / (unit @ inverse @ unit))


class MassWindow(BaseModel):
    """某个拟合窗口下的质量结果（一列"m* 随窗口变化"的点）。

    窗口半径是**唯一必须由人决定的参数**：太宽会混入非抛物线项，太窄被数值噪声
    吃掉。所以这里不藏一个默认值，而是把几个窗口一起报出来，散布就是误差棒。
    """

    model_config = ConfigDict(extra="forbid")

    #: 人类可读标签（如 ``R=0.060 1/Å``）。
    label: str
    radius: float
    n_points: int
    mass: MassTensor
    rms_residual_mev: float
    #: 窗口内能量范围（相对极值，eV）——宽窗口的非抛物线程度看这个数。
    energy_span_mev: float

    @property
    def conductivity_mass(self) -> float:
        return self.mass.conductivity_mass

    @property
    def dos_mass(self) -> float:
        return self.mass.dos_mass


class BandEdgeFit(BaseModel):
    """一个带边（导带底/价带顶）的有效质量拟合。

    ``windows`` 按半径**从大到小**排列，第 0 个是主结果；``spread`` 给出窗口之间的
    相对散布（误差源之一）。
    """

    model_config = ConfigDict(extra="forbid")

    spin: str
    #: 带序号（1 起，与 EIGENVAL 一致，便于回查）。
    band_index: int
    kind: BandEdgeKind
    center: list[float]
    center_cartesian: list[float]
    extremum_cartesian: list[float]
    #: 拟合出的极值离 patch 中心多远（1/Å）。远大于 k 步长就说明中心选错了。
    extremum_offset: float
    energy_at_extremum: float
    windows: list[MassWindow]
    n_points_total: int

    @property
    def primary(self) -> MassWindow:
        return self.windows[0]

    @property
    def mass(self) -> MassTensor:
        return self.primary.mass

    @property
    def spread(self) -> float:
        """窗口之间电导有效质量的相对散布 ``max/min - 1``。"""
        values = [window.conductivity_mass for window in self.windows]
        return max(values) / min(values) - 1.0 if values else 0.0

    @property
    def label(self) -> str:
        name = "导带底" if self.kind == "electron" else "价带顶"
        return f"{name}（{self.spin} 带 {self.band_index}）"


class EffectiveMassResult(BaseModel):
    """有效质量判定的完整结果。"""

    model_config = ConfigDict(extra="forbid")

    fits: list[BandEdgeFit]
    efermi: float | None = None
    #: 判据没通过的原因（为空才允许把数值当成结论）。
    refusals: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    lattice: list[list[float]] | None = None
    n_kpoints: int = 0

    @property
    def resolved(self) -> bool:
        return not self.refusals and bool(self.fits)


# --------------------------------------------------------------------------- 玻尔兹曼输运


class BandDataSet(BaseModel):
    """一份能带数据（k 点 + 本征值 + 晶格），是两种分析共用的输入。

    ``mesh`` 非空表示"这是一套完整的均匀网格"（玻尔兹曼输运要求）；``None`` 表示
    一般的 k 点集合（带边 patch、能带路径）。网格判定不靠猜配置，而是由
    ``analysis/transport.py`` 从 k 点本身反推——**对称性约化过的网格必须被认出来**，
    否则速度的差分邻居缺失，算出来的电导率是错的且不会报错。
    """

    model_config = ConfigDict(extra="forbid")

    lattice: list[list[float]]
    #: 分数坐标（EIGENVAL 原样）。
    kpoints: list[list[float]]
    eigenvalues: dict[str, list[list[float]]]
    occupancies: dict[str, list[list[float]]] | None = None
    n_electrons: float | None = None
    efermi: float | None = None
    n_bands: int = Field(ge=1)
    mesh: tuple[int, int, int] | None = None

    @model_validator(mode="after")
    def _check_shapes(self) -> BandDataSet:
        if not self.eigenvalues:
            raise TransportFormatError("能带数据为空")
        for spin, values in self.eigenvalues.items():
            if len(values) != len(self.kpoints):
                raise TransportFormatError(
                    f"{spin} 通道 k 点数 {len(values)} 与 kpoints {len(self.kpoints)} 不符"
                )
            for index, bands in enumerate(values):
                if len(bands) != self.n_bands:
                    raise TransportFormatError(
                        f"{spin} 通道第 {index + 1} 个 k 点有 {len(bands)} 条带，应为 {self.n_bands}"
                    )
        return self

    @property
    def spins(self) -> tuple[str, ...]:
        return tuple(self.eigenvalues)

    @property
    def volume(self) -> float:
        return cell_volume(self.lattice)

    @property
    def cartesian_kpoints(self) -> list[list[float]]:
        basis = np.asarray(reciprocal_matrix(self.lattice), dtype=float)
        return [
            [float(value) for value in np.asarray(point, dtype=float) @ basis]
            for point in self.kpoints
        ]


class TransportPoint(BaseModel):
    """固定温度与化学势下的一组输运系数（全部以 SI 为单位，带 τ 的帽子）。

    * ``carrier_density_cm3``：**有符号**，电子为负、空穴为正（与 BoltzTraP 的 ``N``
      同口径）；金属里这个数是"相对中性"的载流子数，不是总电子数。
    * ``sigma_over_tau``、``kappa_over_tau``：除以弛豫时间 τ 的值。想把它们变成
      电导率，必须自己给 τ（:meth:`conductivity`）。
    """

    model_config = ConfigDict(extra="forbid")

    temperature: float
    #: 调用方**请求**的掺杂浓度（cm⁻³，正=空穴）；与 `carrier_density_cm3`（求解得到的
    #: 实际值）不同的唯一地方是中性点：那里的实际值是 k 网格的残余（~10¹² cm⁻³）。
    doping_cm3: float = 0.0
    chemical_potential: float
    #: 与本份能带 VASP 自印的 ``E-fermi`` 之差（eV）——非零说明两边的展宽口径不同。
    mu_shift: float | None = None
    carrier_density_cm3: float
    #: Σ_k f（每原胞电子数），与 ``n_electrons`` 对照用。
    electron_count: float
    sigma_over_tau: list[list[float]]
    seebeck: list[list[float]]
    kappa_over_tau: list[list[float]]

    @property
    def sigma_over_tau_scalar(self) -> float:
        """``σ/τ`` 的各向同性平均（S/(m·s)）。"""
        return sum(self.sigma_over_tau[i][i] for i in range(3)) / 3.0

    @property
    def seebeck_scalar(self) -> float:
        """Seebeck 系数的各向同性平均（V/K）。"""
        return sum(self.seebeck[i][i] for i in range(3)) / 3.0

    @property
    def seebeck_uv(self) -> float:
        """Seebeck 系数（μV/K）。"""
        return self.seebeck_scalar * 1.0e6

    @property
    def kappa_over_tau_scalar(self) -> float:
        return sum(self.kappa_over_tau[i][i] for i in range(3)) / 3.0

    @property
    def lorenz(self) -> float | None:
        """电子 Lorenz 数 ``κ/(σT)``（W·Ω/K²），与 τ 无关。"""
        denominator = self.sigma_over_tau_scalar * self.temperature
        if abs(denominator) < 1e-300:
            return None
        return self.kappa_over_tau_scalar / denominator

    @property
    def lorenz_ratio(self) -> float | None:
        """``L/L₀``：金属在弹性散射极限下应接近 1。"""
        lorenz = self.lorenz
        return None if lorenz is None else lorenz / LORENZ_FREE_ELECTRON

    @property
    def mobility_over_tau_cm2(self) -> float | None:
        """``μ/τ``（cm²/(V·s²)）：``σ/τ / (n e)``。

        **这不是迁移率**：真实迁移率还要乘 τ。单位里的 ``s²`` 就是提醒。
        载流子少到 ``|n| < 1e15 cm⁻³``（金属的中性点、未掺杂半导体）时返回 ``None``：
        此时 ``σ/τ`` 由费米面给出而 ``n`` ≈ 0，两者相除没有物理意义。
        """
        if abs(self.carrier_density_cm3) < UNDOPED_DENSITY_CM3:
            return None
        density = abs(self.carrier_density_cm3) * 1.0e6  # 1/m³
        return self.sigma_over_tau_scalar / (density * 1.602176634e-19) * 1.0e4

    @property
    def conductivity_mass(self) -> float | None:
        """由 ``σ/τ = n e²/m*`` 反推的**电导有效质量**（``m_e``），``n`` 取过剩载流子。

        与带边抛物线拟合给出的 ``m*_cond`` 是两条完全独立的路径，两者一致才说明
        能带曲率、k 网格与输运积分三处口径都对上了。

        ⚠️ 这里的 ``n`` 是**过剩**载流子（相对中性）。金属里它≈0、σ/τ 却来自整个
        费米面 ⇒ 金属必须用 :meth:`drude_mass` 传**总**电子密度，否则差 1–2 个数量级。
        """
        return self.drude_mass(abs(self.carrier_density_cm3))

    def drude_mass(self, electron_density_cm3: float) -> float | None:
        """给定电子密度（cm⁻³）时的电导有效质量（``m_e``）。

        金属用总价电子密度（``NELECT/原胞体积``），掺杂半导体用过剩载流子密度。
        """
        if (
            abs(electron_density_cm3) < UNDOPED_DENSITY_CM3
            or abs(self.sigma_over_tau_scalar) < 1e-300
        ):
            return None
        density = abs(electron_density_cm3) * 1.0e6  # 1/m³
        charge = 1.602176634e-19
        mass_kg = density * charge * charge / self.sigma_over_tau_scalar
        return mass_kg / 9.1093837015e-31

    def conductivity(self, tau: float) -> float:
        """给出 τ（s）后的电导率（S/m）。"""
        return self.sigma_over_tau_scalar * tau

    def mobility_cm2_vs(self, tau: float) -> float | None:
        """给出 τ（s）后的迁移率（cm²/(V·s)）。"""
        over_tau = self.mobility_over_tau_cm2
        return None if over_tau is None else over_tau * tau


class TransportResult(BaseModel):
    """一套网格、一组温度下的输运结果。"""

    model_config = ConfigDict(extra="forbid")

    mesh: tuple[int, int, int]
    nkpts: int
    volume: float
    n_electrons: float | None = None
    efermi_vasp: float | None = None
    points: list[TransportPoint]
    notes: list[str] = Field(default_factory=list)
    refusals: list[str] = Field(default_factory=list)
    #: ``max|Σ_k f / N_k - NELECT|``：电子数守恒自检（归一化错误的头号哨兵）。
    count_error: float | None = None
    #: 费米窗（``|E-μ| < kT``）里最少有几个态：少于 20 个时展宽后的 δ 函数没被采样，
    #: 输运积分不可解——这是"网格太稀"唯一能自动判出来的信号。
    window_states: int | None = None

    @property
    def resolved(self) -> bool:
        return not self.refusals and bool(self.points)

    def at(self, temperature: float) -> TransportPoint | None:
        for point in self.points:
            if abs(point.temperature - temperature) < 1e-6:
                return point
        return None


class TransportAssessment(BaseModel):
    """多套网格的对照：主结果 + 网格散布（本任务的误差源之一）。

    与 P3-06 的 MAE 同一个教训：**跨网格比较会混进网格本身的系统差**，所以每套网格
    各算一份、散布单独报，绝不把不同网格的点混进同一个平均。
    """

    model_config = ConfigDict(extra="forbid")

    primary: TransportResult
    alternatives: dict[str, TransportResult] = Field(default_factory=dict)
    #: 量名 → 跨网格的相对散布（主结果与各备选的最大相对差）。
    spread: dict[str, float] = Field(default_factory=dict)
    spread_limit: float = 0.05
    tau_reference: float | None = None

    def spread_of(self, quantity: str) -> float | None:
        return self.spread.get(quantity)

    def resolved_for(self, quantity: str) -> bool:
        value = self.spread.get(quantity)
        return value is not None and value <= self.spread_limit

    def mobility_cm2_vs(self, temperature: float) -> float | None:
        """参考 τ 下的迁移率（``tau_reference`` 未给时返回 ``None``）。"""
        if self.tau_reference is None:
            return None
        point = self.primary.at(temperature)
        return None if point is None else point.mobility_cm2_vs(self.tau_reference)

    def conductivity(self, temperature: float) -> float | None:
        if self.tau_reference is None:
            return None
        point = self.primary.at(temperature)
        return None if point is None else point.conductivity(self.tau_reference)
