"""表面/界面数据模型：功函数、差分电荷、COHP（设计文档 §5「表面/界面」）。

三件东西共用一套板层计算，但取证链条完全不同，所以分成三组模型：

1. **功函数** ``W = E_vac − E_F``。两个量必须**同一次**计算：``E_vac`` 来自
   ``LOCPOT`` 的真空平台，``E_F`` 来自同一份 ``OUTCAR``。分开两次算就会带进
   设置差（ISMEAR 不同时 E_F 能差 0.05 eV 量级，功函数跟着漂）。
   平台不平（未开偶极修正的不对称板层、真空太薄）时功函数没有唯一值——
   :class:`WorkFunctionResult` 用 ``roughness_ev`` 与 ``spread_ev`` 把这件事
   摆出来，而不是给一个"看起来很像"的数。
2. **差分电荷** ``Δρ = ρ(板层+吸附质) − ρ(板层) − ρ(吸附质)``。三项必须在
   **同一个晶胞、同一个 FFT 网格**上；否则逐点相减的残差是网格噪声，
   量级能把真实的电荷转移淹没（实测见 ``engines/vasp/chgcar.py`` 的网格还原注释）。
   ``total_electrons`` 因此是**第一道自检**：三个中性体系相减必须给出 0。
3. **COHP**：能量分辨的键级。LOBSTER 的约定是输出 ``−COHP``（成键为正），
   本模型沿用并**显式记录约定**（``sign_convention``）——各工具符号不同，
   不说清楚就会把成键/反键讲反。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

#: 真空平台判据：以某平面为中心、宽 ``VACUUM_RIPPLE_WINDOW`` 的窗口内 max−min
#: 不得超过它（eV）。0.05 eV 是从真实数据定出来的：Al(111) 的平台内起伏 20–30 meV
#: （真空里那圈波纹是总势的 Friedel 样振荡），而收敛尾巴与偶极倾斜 >100 meV。
VACUUM_RIPPLE_LIMIT = 0.05

#: 平台判据的滑窗宽度（Å）。3 Å 一个窗口：比波纹周期（~1 Å）宽，
#: 比收敛尾巴（~5 Å）窄。
VACUUM_RIPPLE_WINDOW = 3.0

#: 可用的真空平台至少要这么宽（Å）。2 Å 是"平台"与"两点巧合"的分界：
#: 更窄就无法区分"真的平"与"拐点正好在附近"。
MIN_VACUUM_PLATEAU = 2.0

#: **几何**真空层的最小厚度（Å，由原子坐标算出，与势平台是两件事）。
#: 薄于它时真空能级会被周期镜像污染，平台再平也不可信。
MIN_VACUUM_THICKNESS = 10.0

#: 平台自身的起伏上限（eV）。超过它就说明真空区其实是斜的：功函数没有唯一值。
VACUUM_PLATEAU_ROUGHNESS_LIMIT = 0.05

#: 真空段首末两端的势差超过它（eV）就当成"两侧真空能级不同"（偶极没修正/不对称），
#: 报告两个功函数而不是一个平均值。0.05 eV 是功函数比较的常用精度。
VACUUM_SIDE_STEP_LIMIT = 0.05

#: 板层两侧功函数之差的提醒门限（eV）。不对称板层开偶极修正后两侧应当相等。
WORK_FUNCTION_SIDE_SPREAD_LIMIT = 0.10

#: 差分电荷"总量守恒"的容差（e）。三个中性体系相减，积分应当是 0。
CHARGE_CONSERVATION_TOLERANCE = 0.02

#: 差分电荷里"某层净得电子"的判定门限（e）。低于它不算转移，只算数值残差。
CHARGE_TRANSFER_TOLERANCE = 0.05

#: COHP 判"费米能级以下还有反键态"的强度门限（−COHP 值，每 eV）。0.01 是
#: pymatgen 的同类默认值：更小会把数值尾巴当成反键态。
COHP_ANTIBONDING_LIMIT = 0.01


class SurfaceFormatError(ValueError):
    """表面/界面计算的输入不合法（缺 LOCPOT、网格不一致、COHP 列数与键数对不上）。"""


class VacuumGap(BaseModel):
    """一段真空：**几何**范围 + 取样窗口内的势统计。

    为什么要把几何与统计分开：真空里那圈 20–30 meV 的波纹（总势的 Friedel 样振荡）
    与靠近表面的收敛尾巴（5 Å、上百 meV），让"找一段绝对平的区间"变成一个脆弱的
    判据。这里的做法是：**先用原子坐标定真空**（哪段没原子），再在这段的中部取样
    求平均（``window_*``），再把**取样窗口**前后两半的电平（``half_*``）记下来看窗内
    倾斜。

    **``half_low_ev``/``half_high_ev`` 不是"真空段起点侧/终点侧的真空能级"**（M-6）：
    它们是真空中央 ≤4 Å 取样窗口的前/后两半平均，跨窗的电平差只有
    ``半宽 × 斜率``；真空段的宏观台阶是 :attr:`step_ev`（``斜率 × 真空厚度``），
    两者可以差一个数量级（28 Å 真空、0.1 eV/Å 的合成斜坡：half 电平差 0.2 eV，
    真实台阶 2.8 eV）。有宏观台阶时"两侧真空能级"没有唯一值，应该看
    :attr:`step_ev`/``flat``，而不是把 ``half_*`` 当两端能级。
    """

    model_config = ConfigDict(extra="forbid")

    #: 几何真空段的起止（沿轴笛卡尔坐标，Å）；跨边界时 ``end < start``。
    start_ang: float
    end_ang: float
    width_ang: float
    #: 去掉两端 ``trim`` 之后的取样窗口。
    window_start_ang: float
    window_end_ang: float
    window_width_ang: float
    #: 窗口内平面平均势的平均值（eV）——这就是 E_vac。
    mean_ev: float
    #: 窗口内 max−min（eV）：平台的平整度量级。
    roughness_ev: float
    #: 窗口内一阶拟合斜率（eV/Å）。理想真空是 0；未修正的偶极会留下宏观电场。
    slope_ev_per_ang: float
    half_low_ev: float = Field(
        description=(
            "取样**窗口内**前一半（沿轴坐标较小的一侧，约 window_half_width_ang 宽）的"
            "平均势（eV）。它与 half_high_ev 是同一段真空中央取样窗口里的局部电平，"
            "用来量窗内倾斜；**不是真空段起点侧的真空能级**（宏观台阶见 step_ev）"
        )
    )
    half_high_ev: float = Field(
        description=(
            "取样**窗口内**后一半的平均势（eV）。语义同 half_low_ev：窗内局部电平，"
            "不是真空段终点侧的能级"
        )
    )
    crossings: int = 0

    @model_validator(mode="after")
    def _check_sampling_window(self) -> VacuumGap:
        """守住 ``half_*`` 的取样窗口语义（M-6）。

        两条契约：① 取样窗口必须窄于真空段；② ``half_*`` 必须是 ``mean_ev`` 所对应
        那个窗口的前后两半——两半均值与窗口均值之差不可能超过窗口内起伏的一半。
        违反任一条说明调用方把"真空段两端的电平"塞进了这两个字段（旧注释正是这样
        误导的），直接拒绝而不是让 spread/两侧功函数带错物理量。
        """
        if self.window_width_ang <= 0:
            raise ValueError(f"取样窗口宽度必须为正，得到 {self.window_width_ang}")
        if self.window_width_ang > self.width_ang:
            raise ValueError(
                f"取样窗口 {self.window_width_ang:.2f} Å 比真空段 {self.width_ang:.2f} Å 还宽"
            )
        midpoint = (self.half_low_ev + self.half_high_ev) / 2.0
        if abs(midpoint - self.mean_ev) > self.roughness_ev / 2.0 + 1e-6:
            raise ValueError(
                "half_low_ev/half_high_ev 必须是取样窗口（mean_ev 所在窗口）前后两半的"
                f"平均：两半均值 {midpoint:.4f} eV 与窗口均值 {self.mean_ev:.4f} eV 相差 "
                f"{abs(midpoint - self.mean_ev):.4f} eV，超过窗口起伏的一半 "
                f"({self.roughness_ev / 2.0:.4f} eV)。它们不是真空段两端的能级"
            )
        return self

    @property
    def window_half_width_ang(self) -> float:
        """取样窗口的半宽（Å）：:attr:`half_low_ev`/:attr:`half_high_ev` 各覆盖的长度。"""
        return self.window_width_ang / 2.0

    @property
    def half_step_ev(self) -> float:
        """取样窗口**内部**前后两半的电平差（eV）：窗内倾斜，不是真空段的宏观台阶。

        对线性势它约等于 ``slope_ev_per_ang × window_half_width_ang``；真空段的
        真实台阶是 :attr:`step_ev`（``斜率 × 真空厚度``）。README/JSON 里报"两侧
        功函数"时用的是这两个窗内电平（见 ``analysis/surface.py``），所以必须区分。
        """
        return self.half_high_ev - self.half_low_ev

    @property
    def step_ev(self) -> float:
        """真空里的宏观台阶（eV）：斜率 × 真空厚度。

        不用"两端电平之差"：真空的起点/终点就贴着最外层原子，那里是收敛尾巴的
        最陡处（实测两端差 2 eV 量级，全是尾巴，不是偶极）。
        """
        return self.slope_ev_per_ang * self.width_ang

    @property
    def flat(self) -> bool:
        """台阶是否在偶极门限以内（"两侧是同一个真空能级"）。"""
        return abs(self.step_ev) <= VACUUM_SIDE_STEP_LIMIT


class WorkFunction(BaseModel):
    """一个"侧"的功函数：``W = vacuum_ev − fermi_ev``（eV）。"""

    model_config = ConfigDict(extra="forbid")

    label: str
    vacuum_ev: float
    fermi_ev: float
    value_ev: float
    #: 这一侧对应的真空段（可追溯）。
    gap_width_ang: float
    gap_roughness_ev: float


class WorkFunctionResult(BaseModel):
    """一次功函数判定的完整结论。"""

    model_config = ConfigDict(extra="forbid")

    fermi_ev: float
    vacuum_gaps: tuple[VacuumGap, ...] = ()
    work_functions: tuple[WorkFunction, ...] = ()
    #: 各输出功函数的极差（eV）。对称板层应当 ≈0。注意有宏观台阶时这些功函数
    #: 取自**取样窗口的两半**（:attr:`VacuumGap.half_low_ev`/:attr:`half_high_ev`），
    #: 不等于真空段起点侧/终点侧的真实能级差——真实宏观台阶见
    #: :attr:`VacuumGap.step_ev`（M-6）。
    spread_ev: float | None = None
    #: 判定是否成立：真空段足够厚、且每一侧的段都平。
    flat: bool = False
    refusals: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


class ChargeLayer(BaseModel):
    """两段原子平面之间的电荷积分（e）。

    ``delta_electrons`` 是该区间内 Δρ 的体积分：**正=得电子**（电子密度增加）。
    """

    model_config = ConfigDict(extra="forbid")

    label: str
    z_start_ang: float
    z_end_ang: float
    delta_electrons: float


class ChargeDifference(BaseModel):
    """差分电荷密度 Δρ 的标量与一维剖面。

    三维数组放在 ``grid`` 里（不序列化），标量与剖面才是结论。
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    grid: tuple[int, int, int]
    cell_volume: float
    #: ``∫Δρ dV``（e）。三个中性体系相减必须 ≈0；明显不为 0 就说明三项不同源。
    total_electrons: float
    #: ``∫ z Δρ dV``（e·Å）；换成 Debye 由 :attr:`dipole_debye` 给。
    dipole_e_ang: float
    #: 最大累积/最大耗减（e/Å³）。
    max_accumulation: float
    max_depletion: float
    #: 沿轴（默认 z）的平面平均 Δρ：``(z_ang, e/Å)``。
    profile: tuple[tuple[float, float], ...] = ()
    layers: tuple[ChargeLayer, ...] = ()
    #: 三维网格（e/Å³），供出图/二次分析；不参与序列化。
    density: Any = Field(default=None, repr=False)

    @model_validator(mode="after")
    def _check_density(self) -> ChargeDifference:
        if self.density is None:
            return self
        array = np.asarray(self.density, dtype=float)
        if array.ndim != 3:
            raise SurfaceFormatError(f"差分电荷应是三维网格，收到 {array.shape}")
        if tuple(array.shape) != tuple(self.grid):
            raise SurfaceFormatError(f"差分电荷形状 {array.shape} 与网格 {self.grid} 不符")
        return self

    @property
    def dipole_debye(self) -> float:
        """偶极矩（Debye）：``1 e·Å = 4.8032 D``。"""
        return self.dipole_e_ang * 4.8032047

    @property
    def conserved(self) -> bool:
        """三个中性体系相减后电子数是否守恒（差分的自检）。"""
        return abs(self.total_electrons) <= CHARGE_CONSERVATION_TOLERANCE


class CohpBond(BaseModel):
    """一条键的 COHP 曲线（多边形数组，按能量升序）。

    ``cohp``/``icohp`` 的形状是 ``(n_spin, n_energy)``：非自旋极化时只有一行。
    数组**已经是 −COHP**（LOBSTER 约定，成键为正），见
    :attr:`CohpAnalysis.sign_convention`。
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    label: str
    length_ang: float | None = None
    sites: tuple[int, ...] = ()
    cohp: Any = Field(repr=False)
    icohp: Any = Field(repr=False)

    @property
    def total_cohp(self) -> Any:
        """对所有自旋求和后的 −COHP（eV⁻¹）。"""
        return np.sum(np.asarray(self.cohp, dtype=float), axis=0)

    @property
    def total_icohp(self) -> Any:
        """对所有自旋求和后的积分 −COHP（无量纲，按"每对键"计）。"""
        return np.sum(np.asarray(self.icohp, dtype=float), axis=0)


class CohpBondSummary(BaseModel):
    """一条键折成的标量结论（COHP 曲线的"读法"）。

    ``bonding``/``antibonding`` 是费米能级以下正/负部分的积分（反键部分取负值），
    两者之和约等于 ``icohp_at_fermi``（同一份曲线的积分与插值，自检用）。
    """

    model_config = ConfigDict(extra="forbid")

    label: str
    length_ang: float | None = None
    sites: tuple[int, ...] = ()
    #: 费米能级处的积分 −COHP（无量纲，按"每对键"计；越负 = 成键越强）。
    icohp_at_fermi: float
    #: 费米能级以下成键部分（−COHP > 0）的积分。
    bonding: float
    #: 费米能级以下反键部分（−COHP < 0）的积分（≤0）。
    antibonding: float
    #: 费米能级以下是否还有强度超过门限的反键态。
    antibonding_below_fermi: bool = False


class CohpAnalysis(BaseModel):
    """一份 COHPCAR 的判定结论：键级、成键/反键分解、费米能级处的 ICOHP。"""

    model_config = ConfigDict(extra="forbid")

    efermi: float
    energies: tuple[float, ...]
    bonds: tuple[CohpBond, ...] = ()
    summaries: tuple[CohpBondSummary, ...] = ()
    spin_polarized: bool = False
    #: 文件的符号约定（写进结论，防止成键/反键被读反）。
    sign_convention: str = "−COHP（LOBSTER 约定：成键为正）"
    refusals: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
