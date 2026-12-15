"""光学性质分析（P3-05）：从 ε(ω) 到吸收系数、折射率、f 求和规则与剪刀修正。

这一层只做**数学与物理**，不读文件：介电张量由
:mod:`assayer.engines.vasp.dielectric` 解析，带隙由 ``analysis.band`` 判定，
本模块把它们变成"能写进报告"的量。

四个决定（都是踩过或算过才定的）
--------------------------------
1. **用密度口径的 ε₂，不用电流口径**：电流口径在 ω→0 处把同带跃迁算成 δ 函数，
   ε₂(0) 是个有限大值（Si 实测 62.5），画出来吸收边就在 0 eV——用它定带隙会
   直接错。密度口径的 ε₂(0)=0（无带隙时才非零），是唯一能定吸收边的。
2. **吸收系数按 α = 2ωk/c 算，不用 α = 4πk/λ 的另一套单位**：k 是无量纲消光
   系数，``α[cm⁻¹] = 2 E[eV] k / (ħc)``，``ħc = 1.9733e-5 eV·cm``。写成
   ``α = 1.0136e5 × E[eV] × k``，别在调用处再乘 10⁷。
3. **KK 一致性是做出来的检验，不是装饰**：由 ε₂ 反演 ε₁ 再与 VASP 的 ε₁ 比，
   残差同时反映"网格够不够细"和"空带够不够多"。实测 Si：0.4 eV 网格残差
   rms 2.1（共振区 15%），0.2 eV 网格 rms 1.2，0.04 eV 网格 rms 0.3。
   所以它是个**诊断量**，不是通过/不通过的门。
4. **剪刀修正是"刚性平移 + KK 重算 ε₁"**，不是把 ε₁ 也一起平移：ε₁ 与 ε₂ 必须
   互相满足 KK，否则折射率、反射率、损失函数全是错的。代价是平移后 f 求和
   会多出 Δ∫ε₂dω——这是刚性剪刀的已知缺陷（真实带隙修正会重正化振子强度），
   在 :attr:`ScissorResult.f_sum_shift` 里明写出来，不藏着。

关于"带隙错位"（验收标准里点名的那条）
--------------------------------------
* 独立粒子近似下 ε₂ 的起点是**直接**跃迁阈值，不是基本带隙：间接带隙材料
  （Si、Ge）的实验吸收边在基本带隙处，但那是由声子辅助的弱吸收，LOPTICS
  根本不含它。把 Si 的 ε₂ 起点跟 1.17 eV 比是**比错了对象**。
* 所以剪刀量 Δ 默认对**直接**带隙定义（``reference_kind="direct"``）；
  只给了基本带隙时才退回基本带隙，并在 notes 里写明这是下界。
* GGA 的带隙低估会把吸收边整体红移，Δ 通常 0.5–1.0 eV；HSE06 把 Δ 压到
  0.1–0.3 eV。两种都留下，别只报一个数。
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from assayer.models.dielectric import (
    DIELECTRIC_COMPONENTS,
    DielectricBlock,
    DielectricFormatError,
    DielectricFunctions,
)

#: ħc，单位 eV·cm（CODATA 2018：197.3269804 eV·nm）
HBAR_C_EV_CM = 1.973269804e-5

#: α[cm⁻¹] = 2Ek/(ħc) 的合并系数：2/1.973269804e-5 = 1.01355e5
ABSORPTION_PER_EV_K = 2.0 / HBAR_C_EV_CM

#: 默认的 KK 检验窗口（eV）。再往上是空带截断与求和规则的地盘，VASP 的
#: 200 行表在那儿已经没有分辨率，硬比只会得到"网格不够"这一个结论。
DEFAULT_KK_WINDOW_EV: tuple[float, float] = (0.0, 15.0)

#: 判断"各向同性"的相对容差：对角三个分量两两相对差 < 1% 就算各向同性
ISOTROPY_TOLERANCE = 0.01


class OpticalSpectrum(BaseModel):
    """一个标量介电谱：ε₁(ω) 与 ε₂(ω) 同一条能量网格。"""

    model_config = ConfigDict(extra="forbid")

    label: str
    energies_ev: tuple[float, ...]
    real: tuple[float, ...]
    imag: tuple[float, ...]

    @model_validator(mode="after")
    def _check_lengths(self) -> OpticalSpectrum:
        if not (len(self.real) == len(self.imag) == len(self.energies_ev)):
            raise ValueError(
                f"{self.label}: 网格 {len(self.energies_ev)} 点、ε₁ {len(self.real)} 点、"
                f"ε₂ {len(self.imag)} 点，长度不一致"
            )
        return self

    @property
    def grid_step_ev(self) -> float:
        steps = sorted(
            self.energies_ev[index] - self.energies_ev[index - 1]
            for index in range(1, len(self.energies_ev))
        )
        return steps[len(steps) // 2] if steps else 0.0

    @property
    def energy_max_ev(self) -> float:
        return self.energies_ev[-1]

    @property
    def static_real(self) -> float:
        """ε₁(0)：网格第一个点（VASP 的网格从 0 开始）。"""
        return self.real[0]

    def sample(self, energy_ev: float, *, series: str = "real") -> float:
        """线性插值取某能量处的值（越界按端点值）。"""
        values = self.real if series == "real" else self.imag
        return float(np.interp(energy_ev, self.energies_ev, values))

    def shifted_imag(self, delta_ev: float) -> tuple[float, ...]:
        """把 ε₂ 沿能量轴刚性平移（跃迁能量整体 +Δ）；Δ 以下是 0。"""
        grid = np.asarray(self.energies_ev, dtype=float)
        values = np.asarray(self.imag, dtype=float)
        shifted = np.interp(grid - delta_ev, grid, values, left=0.0, right=values[-1])
        return tuple(float(value) for value in shifted)


class DerivedOptics(BaseModel):
    """由 ε₁/ε₂ 派生的宏观光学量（每条都要求 ε₁、ε₂ 自洽）。"""

    model_config = ConfigDict(extra="forbid")

    label: str
    energies_ev: tuple[float, ...]
    refractive_index: tuple[float, ...]
    extinction_coefficient: tuple[float, ...]
    absorption_cm: tuple[float, ...]
    reflectivity: tuple[float, ...]
    loss_function: tuple[float, ...]

    @property
    def static_refractive_index(self) -> float:
        return self.refractive_index[0]

    def peak_of(self, series: str) -> tuple[float, float]:
        """某条曲线的峰值 (能量, 值)；用来给报告里的"主吸收峰"定位。"""
        values = np.asarray(getattr(self, series), dtype=float)
        index = int(np.argmax(values))
        return self.energies_ev[index], float(values[index])


class KkConsistency(BaseModel):
    """由 ε₂ 反演 ε₁ 的一致性检验（诊断量，不是通过/不通过）。"""

    model_config = ConfigDict(extra="forbid")

    window_ev: tuple[float, float]
    reconstructed: tuple[float, ...]
    residual_rms: float
    residual_max: float
    #: 只在 |ε₁| ≥ 0.2·|ε₁(0)| 的点上算的相对残差（ε₁ 过零处相除没有意义）
    relative_rms: float | None
    #: 残差相对静态介电常数的比例——报告里引用的就是它（"KK 一致性 6.5%"）
    scaled_rms: float | None
    eps_inf: float

    @property
    def residual_rms_percent(self) -> float:
        return self.residual_rms * 100.0


class SumRule(BaseModel):
    """f 求和规则（∫ωε₂dω = π/2·ω_p²）：检验空带数量与截断能量。"""

    model_config = ConfigDict(extra="forbid")

    integral_ev2: float
    #: OUTCAR 给的带间 ω_p²（3×3 张量迹/3）折算成 ∫ωε₂dω 的目标值
    expected_interband_ev2: float | None
    #: OUTCAR 给的"should yield (valence only)"折算值
    expected_valence_ev2: float | None
    ratio_interband: float | None
    fraction_of_valence: float | None


class ScissorResult(BaseModel):
    """刚性剪刀修正的结果与它的代价。"""

    model_config = ConfigDict(extra="forbid")

    delta_ev: float
    spectrum: OpticalSpectrum
    derived: DerivedOptics
    static_real_ev: float
    static_real_unshifted_ev: float
    onset_before_ev: float | None
    onset_after_ev: float | None
    #: f 求和因为平移而多出来的量（刚性剪刀的已知缺陷，明写出来）
    f_sum_shift: float
    notes: list[str] = Field(default_factory=list)


class GapMismatch(BaseModel):
    """ "带隙错位"的完整说明：计算值、参考值、剪刀量与它成立的条件。"""

    model_config = ConfigDict(extra="forbid")

    fundamental_gap_ev: float | None = None
    direct_gap_ev: float | None = None
    gap_type: str | None = None
    #: 从 ε₂ 起点读出的光学吸收边（分辨率 = 网格步长）
    optical_onset_ev: float | None = None
    onset_resolution_ev: float | None = None
    reference_gap_ev: float | None = None
    reference_kind: Literal["direct", "fundamental"] | None = None
    #: 金属时没有可跃迁带隙，剪刀量无定义（A-4）；None = 调用方没给金属信息
    is_metal: bool | None = None
    #: 剪刀量 Δ = 参考带隙 − 计算带隙（正值 = 计算低估了带隙）
    scissor_ev: float | None = None
    notes: list[str] = Field(default_factory=list)


class OpticalAnalysis(BaseModel):
    """``assayer optics`` 的全部结论（JSON 直出）。"""

    model_config = ConfigDict(extra="forbid")

    variant: str
    spectrum: OpticalSpectrum
    derived: DerivedOptics
    #: 静态介电常数 ε∞（电子贡献，不含离子/声子贡献）
    static_real_ev: float
    #: 三个主值的相对离散度 (max−min)/mean；≤1% 视为各向同性
    anisotropy: float | None = None
    principal_static: tuple[float, ...] | None = None
    kk: KkConsistency | None = None
    sum_rule: SumRule | None = None
    onset_ev: float | None = None
    gap: GapMismatch | None = None
    scissor: ScissorResult | None = None
    diagnostics: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 谱的构造
# ---------------------------------------------------------------------------


def spectrum_from_blocks(
    dielectric: DielectricFunctions, *, variant: str | None = None, label: str | None = None
) -> OpticalSpectrum:
    """把一对（虚部, 实部）表变成 :class:`OpticalSpectrum`（缺省口径 = 密度口径）。"""
    imag_block, real_block = dielectric.pair(variant)
    return OpticalSpectrum(
        label=label or f"{imag_block.variant} 各向同性平均",
        energies_ev=imag_block.energies_ev,
        real=real_block.isotropic(),
        imag=imag_block.isotropic(),
    )


def component_spectrum(
    dielectric: DielectricFunctions, component: str, *, variant: str | None = None
) -> OpticalSpectrum:
    """取单一分量（``xx``/``yy``/``zz``）的谱；各向异性体系要逐方向看。"""
    if component not in DIELECTRIC_COMPONENTS:
        raise DielectricFormatError(f"未知分量 {component!r}；可选 {list(DIELECTRIC_COMPONENTS)}")
    imag_block, real_block = dielectric.pair(variant)
    return OpticalSpectrum(
        label=component,
        energies_ev=imag_block.energies_ev,
        real=real_block.component(component),
        imag=imag_block.component(component),
    )


def principal_static(
    dielectric: DielectricFunctions, *, variant: str | None = None
) -> tuple[float, ...]:
    """零频处三个主值（对角化复介电张量的实部）。

    有非对角分量时，"对角三个数的平均"不是各向异性体系的介电常数——必须对角化。
    """
    imag_block, real_block = dielectric.pair(variant)
    return _principal_values(_complex_tensor(real_block, imag_block, 0))


def anisotropy(dielectric: DielectricFunctions, *, variant: str | None = None) -> float:
    """静态主值的相对离散度 (max−min)/|mean|；0 表示各向同性。"""
    values = principal_static(dielectric, variant=variant)
    mean = sum(values) / len(values)
    if abs(mean) < 1e-12:
        return float("inf")
    return (max(values) - min(values)) / abs(mean)


def derived_optics(spectrum: OpticalSpectrum) -> DerivedOptics:
    """n、k、α、R、损失函数；全部由 ε₁/ε₂ 直接算出。"""
    eps1 = np.asarray(spectrum.real, dtype=float)
    eps2 = np.asarray(spectrum.imag, dtype=float)
    energy = np.asarray(spectrum.energies_ev, dtype=float)
    magnitude = np.hypot(eps1, eps2)
    # n, k 是 ε = (n + ik)² 的解：n² = (|ε|+ε₁)/2，k² = (|ε|−ε₁)/2。
    # 金属的 ε₁ < 0 时 |ε| > |ε₁|，k² 仍为正——用 max(...,0) 挡住浮点负零。
    refractive = np.sqrt(np.maximum((magnitude + eps1) / 2.0, 0.0))
    extinction = np.sqrt(np.maximum((magnitude - eps1) / 2.0, 0.0))
    absorption = ABSORPTION_PER_EV_K * energy * extinction
    denominator = (refractive + 1.0) ** 2 + extinction**2
    reflectivity = ((refractive - 1.0) ** 2 + extinction**2) / np.maximum(denominator, 1e-30)
    loss = eps2 / np.maximum(eps1**2 + eps2**2, 1e-30)
    return DerivedOptics(
        label=spectrum.label,
        energies_ev=spectrum.energies_ev,
        refractive_index=_floats(refractive),
        extinction_coefficient=_floats(extinction),
        absorption_cm=_floats(absorption),
        reflectivity=_floats(reflectivity),
        loss_function=_floats(loss),
    )


# ---------------------------------------------------------------------------
# Kramers-Kronig
# ---------------------------------------------------------------------------


def kramers_kronig(
    energies_ev: tuple[float, ...] | list[float],
    imag: tuple[float, ...] | list[float],
    *,
    eps_inf: float = 1.0,
    tail_factor: float = 4.0,
) -> tuple[float, ...]:
    """由 ε₂ 反演 ε₁：``ε₁(ω) = ε∞ + (2/π) P∫₀^∞ ω'ε₂(ω')/(ω'²−ω²) dω'``。

    实现要点（三条都会让残差差一个量级）：

    1. 极点用**减除法**：被积函数写成 ``(f(ω')−f(ω))/(ω'²−ω²)`` 加上
       ``f(ω)·PV∫dω'/(ω'²−ω²)``，前者奇点可去（极限 ``f'(ω)/(2ω)``），
       后者有解析式 ``(1/2ω)ln|(ω_max−ω)/(ω_max+ω)|``。跳过 i=j 那一项
       会系统性低估低频 ε₁。
    2. **网格要在高能端延长**：截断在 ``ω_max`` 处的表，其末端频点的极点正好
       落在积分边界上，PV 积分在那里对数发散（``ln 0``）。把网格按 ``ε₂≈0``
       延到 ``tail_factor×ω_max`` 再取原来的频点，极点就都成了内点。
       实测 ε₂ 在 80 eV 处是 1e-4 量级，零延长的物理误差远小于网格误差。
    3. 网格要够密：ε₂ 的峰被抽样削低时，反演的 ε₁ 也会跟着低。
    """
    grid = np.asarray(energies_ev, dtype=float)
    values = np.asarray(imag, dtype=float)
    if grid.shape != values.shape:
        raise ValueError(f"网格 {grid.shape} 与 ε₂ {values.shape} 形状不一致")
    if len(grid) < 3:
        raise ValueError("至少需要 3 个频点才能做 KK 变换")
    upper = float(grid[-1])
    tail = np.linspace(upper, upper * tail_factor, 48)[1:]
    extended = np.concatenate([grid, tail])
    weight = np.concatenate([grid * values, np.zeros_like(tail)])
    derivative = np.gradient(weight, extended)
    result = np.empty_like(grid)
    for index, energy in enumerate(grid):
        denominator = extended**2 - energy**2
        integrand = np.empty_like(extended)
        regular = ~np.isclose(denominator, 0.0)
        integrand[regular] = (weight[regular] - weight[index]) / denominator[regular]
        integrand[index] = derivative[index] / (2.0 * energy) if energy > 1e-12 else 0.0
        value = float(np.trapezoid(integrand, extended))
        if energy > 1e-9:
            far = upper * tail_factor
            jump = 0.5 / energy * math.log(abs((far - energy) / (far + energy)))
        else:
            jump = 0.0
        result[index] = eps_inf + 2.0 / math.pi * (value + weight[index] * jump)
    return _floats(result)


def kk_consistency(
    spectrum: OpticalSpectrum,
    *,
    window_ev: tuple[float, float] = DEFAULT_KK_WINDOW_EV,
    relative_floor: float | None = None,
) -> KkConsistency:
    """在 ``window_ev`` 内比较 KK 反演的 ε₁ 与 VASP 的 ε₁。

    残差是**诊断量**：0.4 eV 的默认表在共振区能到 15%（那是网格欠采样，
    不是物理错误），0.04 eV 的表能到 1% 以下。
    """
    reconstructed = kramers_kronig(spectrum.energies_ev, spectrum.imag)
    grid = np.asarray(spectrum.energies_ev, dtype=float)
    actual = np.asarray(spectrum.real, dtype=float)
    predicted = np.asarray(reconstructed, dtype=float)
    mask = (grid >= window_ev[0] - 1e-12) & (grid <= window_ev[1] + 1e-12)
    if not mask.any():
        raise ValueError(f"KK 窗口 {window_ev} 里没有频点")
    difference = predicted[mask] - actual[mask]
    scale = abs(spectrum.static_real)
    floor = relative_floor if relative_floor is not None else max(1.0, 0.2 * scale)
    usable = np.abs(actual[mask]) >= floor
    relative = (
        float(np.sqrt(np.mean((difference[usable] / actual[mask][usable]) ** 2)))
        if usable.any()
        else None
    )
    return KkConsistency(
        window_ev=window_ev,
        reconstructed=tuple(reconstructed),
        residual_rms=float(np.sqrt(np.mean(difference**2))),
        residual_max=float(np.max(np.abs(difference))),
        relative_rms=relative,
        scaled_rms=float(np.sqrt(np.mean(difference**2)) / scale) if scale > 0 else None,
        eps_inf=1.0,
    )


# ---------------------------------------------------------------------------
# f 求和规则、吸收边
# ---------------------------------------------------------------------------


def sum_rule(dielectric: DielectricFunctions, spectrum: OpticalSpectrum) -> SumRule:
    """∫ωε₂dω 与 OUTCAR 的 ω_p² 对比：空带够不够、截断吃掉了多少。"""
    grid = np.asarray(spectrum.energies_ev, dtype=float)
    values = np.asarray(spectrum.imag, dtype=float)
    integral = float(np.trapezoid(grid * values, grid))
    interband = _tensor_average(dielectric.plasma_interband)
    expected_interband = math.pi / 2.0 * interband if interband is not None else None
    expected_valence = (
        math.pi / 2.0 * dielectric.sum_rule_expected
        if dielectric.sum_rule_expected is not None
        else None
    )
    ratio = integral / expected_interband if expected_interband else None
    fraction = integral / expected_valence if expected_valence else None
    return SumRule(
        integral_ev2=integral,
        expected_interband_ev2=expected_interband,
        expected_valence_ev2=expected_valence,
        ratio_interband=ratio,
        fraction_of_valence=fraction,
    )


def optical_onset(
    spectrum: OpticalSpectrum, *, fraction: float = 0.05, absolute: float = 0.0
) -> float | None:
    """ε₂ 的吸收边：首次超过 ``max(fraction×峰值, absolute)`` 的能量。

    分辨率就是网格步长（打印表 = NEDOS/10 行），所以这个数的可信位只有
    一两格；要精确的吸收边得靠 EIGENVAL 的直接带隙，不是靠这张表。
    """
    values = np.asarray(spectrum.imag, dtype=float)
    peak = float(np.max(values)) if values.size else 0.0
    threshold = max(fraction * peak, absolute)
    if threshold <= 0.0:
        return None
    above = np.nonzero(values >= threshold)[0]
    if above.size == 0:
        return None
    return float(spectrum.energies_ev[int(above[0])])


# ---------------------------------------------------------------------------
# 剪刀修正
# ---------------------------------------------------------------------------


def scissor_shift(
    spectrum: OpticalSpectrum,
    delta_ev: float,
    *,
    label: str | None = None,
    notes: list[str] | None = None,
) -> ScissorResult:
    """刚性剪刀：ε₂(ω) → ε₂(ω−Δ)，再按 KK 重算 ε₁（保持两者自洽）。

    ``delta_ev`` 为正表示"计算低估了带隙，把跃迁整体往高能推"。代价是
    f 求和会变：``∫ωε₂' dω = ∫ωε₂ dω + Δ∫ε₂ dω``，见
    :attr:`ScissorResult.f_sum_shift`。真实的带隙修正会重正化振子强度，
    不是刚性平移——所以这个结果只能用来对齐吸收边，不能用来报绝对强度。
    """
    shifted = spectrum.shifted_imag(delta_ev)
    reconstructed = kramers_kronig(spectrum.energies_ev, shifted)
    new_spectrum = OpticalSpectrum(
        label=label or f"{spectrum.label}（剪刀 +{delta_ev:g} eV）",
        energies_ev=spectrum.energies_ev,
        real=reconstructed,
        imag=shifted,
    )
    old_grid = np.asarray(spectrum.energies_ev, dtype=float)
    old_imag = np.asarray(spectrum.imag, dtype=float)
    f_sum_before = float(np.trapezoid(old_grid * old_imag, old_grid))
    f_sum_after = float(np.trapezoid(old_grid * np.asarray(shifted, dtype=float), old_grid))
    messages = list(notes or [])
    messages.append(
        "刚性剪刀只平移跃迁能量、不改振子强度：吸收边对齐了，绝对强度与 f 求和不再严格守恒"
    )
    if delta_ev > 0.0:
        messages.append(f"f 求和增加 {f_sum_after - f_sum_before:.1f} eV²（Δ∫ε₂dω 的代价）")
    return ScissorResult(
        delta_ev=delta_ev,
        spectrum=new_spectrum,
        derived=derived_optics(new_spectrum),
        static_real_ev=new_spectrum.static_real,
        static_real_unshifted_ev=spectrum.static_real,
        onset_before_ev=optical_onset(spectrum),
        onset_after_ev=optical_onset(new_spectrum),
        f_sum_shift=f_sum_after - f_sum_before,
        notes=messages,
    )


# ---------------------------------------------------------------------------
# 带隙错位
# ---------------------------------------------------------------------------


def gap_mismatch(
    *,
    fundamental_gap_ev: float | None = None,
    direct_gap_ev: float | None = None,
    gap_type: str | None = None,
    optical_onset_ev: float | None = None,
    onset_resolution_ev: float | None = None,
    reference_gap_ev: float | None = None,
    reference_kind: Literal["direct", "fundamental"] = "direct",
    is_metal: bool | None = None,
) -> GapMismatch:
    """把"计算的带隙 / 光学吸收边 / 参考带隙"三者的错位写成结论。

    ``is_metal=True`` 时（A-4）：金属没有可跃迁带隙，剪刀量无定义——``computed`` 与
    ``scissor_ev`` 都必须是 ``None``，只留一条"金属不剪"的 note。旧实现忽略该信息，
    只要 ``direct_gap_ev`` 非 None 就拿它算 Δ（金属分支给出的那个数只是占据数切分差，
    不是可跃迁带隙），于是刚性剪刀被错误施加到金属的 ε₂ 上。
    """
    notes: list[str] = []
    metal = bool(is_metal) if is_metal is not None else None
    computed = direct_gap_ev if reference_kind == "direct" else fundamental_gap_ev
    if metal:
        notes.append(
            "金属：没有可跃迁带隙（is_metal=True），剪刀量无定义——不施加刚性剪刀；"
            "fundamental/direct 字段在这里不是物理带隙，ε₂ 起点也不能与它比较"
        )
        computed = None
    elif reference_kind == "direct" and direct_gap_ev is None:
        missing = "EIGENVAL 缺失" if metal is False else "EIGENVAL 缺失或金属"
        notes.append(f"没有直接带隙（{missing}），剪刀量按基本带隙算，只是下界")
        computed = fundamental_gap_ev
    scissor = None
    if reference_gap_ev is not None and computed is not None:
        scissor = reference_gap_ev - computed
        if scissor < 0.0:
            notes.append(
                f"参考带隙 {reference_gap_ev:g} eV 低于计算值 {computed:g} eV："
                "该泛函高估了带隙，剪刀量为负（向下修正）"
            )
    elif reference_gap_ev is not None:
        notes.append("没有可用的计算带隙，无法给剪刀量")

    if gap_type == "indirect" and not metal:
        notes.append(
            "间接带隙：LOPTICS 的 ε₂ 起点是直接跃迁阈值，不含声子辅助的基本带隙吸收；"
            "拿它与基本带隙比会系统性偏大，剪刀量默认对直接带隙定义"
        )
    if not metal and optical_onset_ev is not None and direct_gap_ev is not None:
        difference = abs(optical_onset_ev - direct_gap_ev)
        limit = 2.0 * (onset_resolution_ev or 0.0)
        if difference > limit:
            notes.append(
                f"ε₂ 起点 {optical_onset_ev:.2f} eV 与直接带隙 {direct_gap_ev:.2f} eV 差 "
                f"{difference:.2f} eV（超过两格 {limit:.2f} eV）：查空带数量与 k 网格，"
                "或该材料的跃迁被矩阵元压低"
            )
    return GapMismatch(
        fundamental_gap_ev=fundamental_gap_ev,
        direct_gap_ev=direct_gap_ev,
        gap_type=gap_type,
        optical_onset_ev=optical_onset_ev,
        onset_resolution_ev=onset_resolution_ev,
        reference_gap_ev=reference_gap_ev,
        reference_kind=reference_kind if reference_gap_ev is not None else None,
        is_metal=is_metal,
        scissor_ev=scissor,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------


def optical_analysis(
    dielectric: DielectricFunctions,
    *,
    variant: str | None = None,
    reference_gap_ev: float | None = None,
    reference_kind: Literal["direct", "fundamental"] = "direct",
    scissor_ev: float | None = None,
    gap_info: dict[str, float | str | None] | None = None,
    kk_window_ev: tuple[float, float] = DEFAULT_KK_WINDOW_EV,
) -> OpticalAnalysis:
    """一条龙：选谱 → 派生量 → 主值/各向异性 → KK → 求和规则 → 带隙 → 剪刀。

    调用方契约（A-4）：``gap_info["is_metal"]=True`` 时金属没有可跃迁带隙，
    :class:`GapMismatch.scissor_ev` 为 ``None``，且**任何**来源的 Δ（``scissor_ev``
    参数或 auto 计算值）都不施加到谱上，只在 ``diagnostics`` 里说明被忽略的原因。
    """
    imag_block, _ = dielectric.pair(variant)
    spectrum = spectrum_from_blocks(dielectric, variant=variant)
    derived = derived_optics(spectrum)
    diagnostics: list[str] = []

    try:
        values = principal_static(dielectric, variant=variant)
        spread = anisotropy(dielectric, variant=variant)
    except (DielectricFormatError, ValueError):
        values, spread = None, None

    kk = kk_consistency(spectrum, window_ev=kk_window_ev)
    if kk.scaled_rms is not None and kk.scaled_rms > 0.05:
        diagnostics.append(
            f"KK 一致性偏差 {kk.scaled_rms * 100:.1f}%（残差 {kk.residual_rms:.3f} 相对 ε∞"
            f"，窗口 {kk_window_ev[0]:g}–{kk_window_ev[1]:g} eV）：表被抽稀或空带不足，"
            "见 NEDOS 建议"
        )

    rule = sum_rule(dielectric, spectrum)
    if rule.ratio_interband is not None and rule.ratio_interband < 0.9:
        diagnostics.append(
            f"f 求和只到 {rule.ratio_interband * 100:.0f}% 的带间 ω_p²："
            "空带数或能量截断不足（高频介电函数被削）"
        )

    onset = optical_onset(spectrum)
    gap: GapMismatch | None = None
    metal = False
    if gap_info is not None:
        fundamental = gap_info.get("fundamental_gap_ev")
        direct = gap_info.get("direct_gap_ev")
        gap_type = gap_info.get("gap_type")
        metal_flag = gap_info.get("is_metal")
        is_metal = bool(metal_flag) if metal_flag is not None else None
        metal = bool(is_metal)
        gap = gap_mismatch(
            fundamental_gap_ev=float(fundamental) if fundamental is not None else None,
            direct_gap_ev=float(direct) if direct is not None else None,
            gap_type=str(gap_type) if gap_type is not None else None,
            optical_onset_ev=onset,
            onset_resolution_ev=spectrum.grid_step_ev,
            reference_gap_ev=reference_gap_ev,
            reference_kind=reference_kind,
            is_metal=is_metal,
        )

    scissor: ScissorResult | None = None
    delta = scissor_ev
    if metal:
        # A-4：金属的 is_metal 必须压过一切剪刀来源（auto 值或显式 scissor_ev）。
        if delta is not None and abs(delta) > 1e-9:
            diagnostics.append(
                f"金属：剪刀量无定义，已忽略给定的 Δ={delta:+.3f} eV"
                "（LOPTICS 只给带间跃迁，缺 Drude 项）"
            )
        delta = None
    elif delta is None and gap is not None:
        delta = gap.scissor_ev
    if delta is not None and abs(delta) > 1e-9:
        scissor = scissor_shift(spectrum, delta)

    if spread is not None and spread > ISOTROPY_TOLERANCE:
        diagnostics.append(
            f"各向异性：静态主值 {tuple(round(value, 3) for value in values or ())}，"
            f"相对离散度 {spread * 100:.1f}%——报告 ε∞ 时要给方向，不能只给一个数"
        )
    if not dielectric.settings.loptics:
        diagnostics.append("OUTCAR 里 LOPTICS 不是 T：这张表可能来自 LEPSILON 或别的路径")

    return OpticalAnalysis(
        variant=imag_block.variant,
        spectrum=spectrum,
        derived=derived,
        static_real_ev=spectrum.static_real,
        anisotropy=spread,
        principal_static=values,
        kk=kk,
        sum_rule=rule,
        onset_ev=onset,
        gap=gap,
        scissor=scissor,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def _complex_tensor(
    real_block: DielectricBlock, imag_block: DielectricBlock, index: int
) -> np.ndarray:
    """第 ``index`` 个频点上的复介电张量（对称化后的 3×3）。"""
    matrix = np.zeros((3, 3), dtype=complex)
    diagonal = ("xx", "yy", "zz")
    off_diagonal = (("xy", 0, 1), ("yz", 1, 2), ("zx", 2, 0))
    for position, name in enumerate(diagonal):
        matrix[position, position] = complex(
            real_block.component(name)[index], imag_block.component(name)[index]
        )
    for name, row, column in off_diagonal:
        value = complex(real_block.component(name)[index], imag_block.component(name)[index])
        matrix[row, column] = value
        matrix[column, row] = value
    return matrix


def _principal_values(matrix: np.ndarray) -> tuple[float, ...]:
    """复对称矩阵的主值（取实部、降序）。"""
    eigenvalues = np.linalg.eigvals(matrix)
    return tuple(sorted((float(value.real) for value in eigenvalues), reverse=True))


def _tensor_average(tensor: tuple[tuple[float, ...], ...] | None) -> float | None:
    if tensor is None:
        return None
    return sum(tensor[index][index] for index in range(3)) / 3.0


def _floats(values: object) -> tuple[float, ...]:
    return tuple(float(value) for value in np.asarray(values, dtype=float))
