"""vdW 主导体系的数据模型：色散方案、层间距、E(d) 拟合、自洽判据（设计文档 §5「vdW」）。

本模块只放**表**与**判据**，不放物理决策：哪套方案该用、参数怎么配，全部来自
``recipes/*.yaml`` 与这里的登记表（全局判据 1：核心代码不出现元素/泛函分支）。

三条从真实集群上量出来的事实（2026-11-25，VASP 6.5.0 实测）：

1. **``IVDW`` 的编号容易反着记**：本机源码 ``src/subdftd3.F`` 的派发表是
   ``CASE(11) version=3`` / ``CASE(12) version=4``，而 ``setfuncpar`` 里
   ``version==4`` 才是 Becke-Johnson 阻尼、``version==3`` 是零阻尼。实测
   ``IVDW=11`` 的 OUTCAR 打出 ``VDW_S8=0.7220 / VDW_SR=1.2170``（PBE 零阻尼），
   ``IVDW=12`` 打出 ``VDW_S8=0.7875 / VDW_A1=0.4289 / VDW_A2=4.4407``（PBE-BJ）。
   所以 **11 = D3(零阻尼)、12 = D3(BJ)**，写反了不会报错，只是层间距偏 0.05–0.1 Å。
2. **D4（``IVDW=13``）需要 ``-DDFTD4`` 编译**：本机二进制没有，VASP 直接
   fatal（"The code was not compiled with DFTD4 support"）。``engines/vasp/vdw.py``
   会把这个回显认出来；配方层面则用 :data:`DFTD4_IVDW` + :attr:`DispersionScheme.requires`
   提前拦。
3. **``LUSE_VDW`` 与 ``IVDW`` 同时开不会报错**：实测两者都进能量（Al 体相：
   只开 D3 −0.4691 eV、只开 vdW-DF +0.7631 eV、两个都开 +0.7171 eV），
   这就是双重计数。:func:`~assayer.analysis.vdw.consistency_issues` 的第一条就是它。

层间距的两种口径必须分开写：``center_distance``（层心距，石墨 3.354 Å）与
``gap``（层间**最近原子**之间的距离，MoS2 的 S–S 间隙 3.0 Å）。混用会让"层间距
正确"这句话失去意义——石墨的 gap 与 center_distance 相等只是因为层是单原子面。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# 阈值（每个都来自实测或明确的物理判据）
# ---------------------------------------------------------------------------

#: 同一个原子面内允许的起伏（Å）。0.30 Å 能容下热振动量级的面内起伏，
#: 又不会把 MoS2 的 S 面与 Mo 面（相距 1.58 Å）并成一层。
PLANE_TOLERANCE = 0.30

#: 相邻原子面之间超过这个距离就算"层间"而不是"层内"（Å）。
#: 2.0 Å 的依据：实测的层内面间距（MoS2 的 S–S 1.58 Å、石墨烯单层 0）
#: 与层间间隙（石墨 3.35、MoS2 3.0、异质结 3.3–3.7）之间有明显的空档。
LAYER_GAP_DEFAULT = 2.0

#: 层间判据的模糊带（相对）。某个面间距落在阈值 ±10% 内时，分层结果不可信，
#: 要报出来而不是默默分类。
LAYER_GAP_AMBIGUITY = 0.10

#: 层间距的均匀性门限（Å）：同一块体里各层间距的极差超过它，说明堆垛不是
#: 均匀的（或分层判据错了）。
SPACING_SPREAD_LIMIT = 0.10

#: ``LUSE_VDW=.TRUE.`` 时 ``AGGAC`` 与 ``PARAM1/2`` 的比对容差——
#: 用来把 INCAR 里的参数组合认成某个已知 vdW-DF 变体。
VARIANT_TOLERANCE = 1.0e-3

#: 判"两个层在面内几乎重合"（AA 堆垛）的面内位移门限（Å）。
AA_OFFSET_LIMIT = 0.10

#: D4 的 ``IVDW`` 编号。
DFTD4_IVDW = 13

#: 双重计数判据：非局域泛函与成对色散校正**不能同时开**。
NONLOCAL_FAMILY: Literal["nonlocal"] = "nonlocal"
PAIRWISE_FAMILY: Literal["pairwise"] = "pairwise"
NO_FAMILY: Literal["none"] = "none"


class VdwFormatError(ValueError):
    """vdW 计算的输入不合法（层数不足、E(d) 点不够、参数组合认不出来）。"""


# ---------------------------------------------------------------------------
# 色散方案登记表
# ---------------------------------------------------------------------------


class DispersionScheme(BaseModel):
    """一套色散校正方案：``IVDW`` 编号 + 由它隐含的 INCAR 标签。

    ``requires`` 是**运行期能力**（不是软件包）：``("dftd4",)`` 表示这个方案
    要求 VASP 用 ``-DDFTD4`` 编译。能力不满足时 VASP 会 fatal，所以配方与
    ``vdw-check`` 都要提前说清楚。
    """

    model_config = ConfigDict(extra="forbid")

    key: str
    label: str
    family: Literal["none", "pairwise", "nonlocal"]
    ivdw: int | None = None
    tags: dict[str, Any] = Field(default_factory=dict)
    requires: tuple[str, ...] = ()
    note: str = ""


#: 登记在册的成对校正（编号与阻尼的对应关系见模块头第 1 条）。
SCHEMES: dict[str, DispersionScheme] = {
    "none": DispersionScheme(
        key="none",
        label="不加法向色散校正",
        family="none",
        ivdw=0,
        note="纯 GGA 对层状体系会把层间距高估 0.3–0.6 Å（石墨实测见 review §3.1）",
    ),
    "d3_zero": DispersionScheme(
        key="d3_zero",
        label="Grimme D3（零阻尼，IVDW=11）",
        family=PAIRWISE_FAMILY,
        ivdw=11,
        tags={"IVDW": 11},
        note="零阻尼对短程更硬；参数由 VASP 按泛函查表（PBE: s8=0.7220, sr8=1.2170）",
    ),
    "d3_bj": DispersionScheme(
        key="d3_bj",
        label="Grimme D3（Becke-Johnson 阻尼，IVDW=12）",
        family=PAIRWISE_FAMILY,
        ivdw=12,
        tags={"IVDW": 12},
        note="BJ 阻尼在中等距离更平滑，层状体系常用（PBE: s8=0.7875, a1=0.4289, a2=4.4407）",
    ),
    "d4": DispersionScheme(
        key="d4",
        label="Grimme D4（IVDW=13）",
        family=PAIRWISE_FAMILY,
        ivdw=DFTD4_IVDW,
        tags={"IVDW": DFTD4_IVDW},
        requires=("dftd4",),
        note="D4 是外部库：VASP 必须用 -DDFTD4 编译，否则启动即 fatal（实测本机没有）",
    ),
}


class NonlocalVariant(BaseModel):
    """非局域 vdW-DF 的一个变体：``LUSE_VDW`` + 交换泛函 + 核参数。"""

    model_config = ConfigDict(extra="forbid")

    key: str
    label: str
    gga: str
    aggac: float
    param1: float
    param2: float
    note: str = ""


#: 认识的 vdW-DF 变体。**只登记能核对参数来源的**：认不出来的组合一律报
#: "非标准组合"，而不是猜一个名字（猜错比不猜更糟）。
NONLOCAL_VARIANTS: dict[str, NonlocalVariant] = {
    "optb86b": NonlocalVariant(
        key="optb86b",
        label="optB86b-vdW",
        gga="MK",
        aggac=0.0,
        param1=0.1234,
        param2=1.0,
        note="optB86b 交换 + vdW-DF1 核；本机实测 PARAM1=0.1234 / PARAM2=1.0 时 "
        "OUTCAR 回显 ZAB_VDW=-0.8491、GAMMA_VDW=1.3963",
    ),
}

#: ``GGA`` 标签 → VASP 内部 D3 泛函名（``src/subdftd3.F`` 的 ``SELECT CASE (DFTmethod)``）。
#: **不在表里的泛函 VASP 会 fatal**（"Unsupported xc functional, please specify
#: VDW_S8 and VDW_SR"）——实测 ``GGA=MK`` 就是这条路。
D3_GGA_METHODS: dict[str, str] = {
    "PE": "pbe",
    "RE": "revpbe",
    "RP": "rpbe",
    "PS": "pbesol",
    "B": "bp",
    "TPSS": "tpss",
    "SCAN": "scan",
}


def scheme_for_ivdw(ivdw: int | None) -> DispersionScheme | None:
    """``IVDW`` 编号 → 登记表里的方案（未登记返回 ``None``，不猜）。"""
    if not ivdw:
        return None
    for scheme in SCHEMES.values():
        if scheme.ivdw == ivdw:
            return scheme
    return None


def identify_nonlocal(
    gga: str | None, aggac: float | None, param1: float | None, param2: float | None
) -> NonlocalVariant | None:
    """把 INCAR 的参数组合认成某个已知 vdW-DF 变体（认不出返回 ``None``）。

    ``aggac=None`` 表示"没有这个证据"（OUTCAR **不回显** ``AGGAC``，只回显
    ``GGA``/``PARAM1``/``PARAM2``）——此时跳过 AGGAC 的比对，结论里要注明
    "AGGAC 未核对"，而不是因此判成"非标准组合"。
    """
    if gga is None:
        return None
    gga_key = gga.strip().upper()
    for variant in NONLOCAL_VARIANTS.values():
        if variant.gga.upper() != gga_key:
            continue
        if aggac is not None and abs(aggac - variant.aggac) > VARIANT_TOLERANCE:
            continue
        if param1 is None or abs(param1 - variant.param1) > VARIANT_TOLERANCE:
            continue
        if param2 is None or abs(param2 - variant.param2) > VARIANT_TOLERANCE:
            continue
        return variant
    return None


# ---------------------------------------------------------------------------
# 运行期实际生效的色散设置
# ---------------------------------------------------------------------------


class VdwSetting(BaseModel):
    """一次计算**实际生效**的色散设置（以 OUTCAR 回显为准，INCAR 只作补充）。

    为什么两者都要：``LVHAR`` 那种"INCAR 写了一个值、OUTCAR 回显另一个值"的
    静默覆盖在色散里也有（``LUSE_VDW`` 会把 ``IVDW`` 顶掉一栏、``IVDW`` 的
    缺省标签会被 VASP 填成默认值），只读 INCAR 会漏掉这一层。
    """

    model_config = ConfigDict(extra="forbid")

    ivdw: int = 0
    luse_vdw: bool = False
    gga: str | None = None
    aggac: float | None = None
    param1: float | None = None
    param2: float | None = None
    vdw_s6: float | None = None
    vdw_s8: float | None = None
    vdw_sr: float | None = None
    vdw_a1: float | None = None
    vdw_a2: float | None = None
    #: 证据来源：``outcar``（有回显）或 ``incar``（只读到输入）。
    source: str = "incar"

    @property
    def scheme(self) -> DispersionScheme | None:
        return scheme_for_ivdw(self.ivdw)

    @property
    def variant(self) -> NonlocalVariant | None:
        if not self.luse_vdw:
            return None
        return identify_nonlocal(self.gga, self.aggac, self.param1, self.param2)

    @property
    def is_pairwise(self) -> bool:
        return bool(self.ivdw) and not self.luse_vdw

    @property
    def damping(self) -> str | None:
        """``IVDW=11`` → 零阻尼；``12`` → BJ；其余按登记表。"""
        scheme = self.scheme
        return scheme.key if scheme is not None else None

    def label(self) -> str:
        """一句话描述（报告与 JSON 共用）。"""
        if self.luse_vdw:
            variant = self.variant
            if variant is not None:
                return f"{variant.label}（LUSE_VDW + GGA={variant.gga}）"
            return (
                "非标准 vdW-DF 组合"
                f"（GGA={self.gga or '?'}, AGGAC={self.aggac}, "
                f"PARAM1={self.param1}, PARAM2={self.param2}）"
            )
        if not self.ivdw:
            return "无色散校正（IVDW=0）"
        scheme = self.scheme
        if scheme is not None:
            return scheme.label
        return f"未登记的色散方案（IVDW={self.ivdw}）"


# ---------------------------------------------------------------------------
# 分层与层间距
# ---------------------------------------------------------------------------


class AtomPlane(BaseModel):
    """沿轴的一个原子面（同一高度附近的原子集合）。"""

    model_config = ConfigDict(extra="forbid")

    height_ang: float
    symbols: tuple[str, ...] = ()
    n_atoms: int = 0


class Layer(BaseModel):
    """一层：由若干个面组成（石墨 1 个面、MoS2 3 个面）。"""

    model_config = ConfigDict(extra="forbid")

    index: int
    planes: tuple[float, ...] = ()
    center_ang: float
    thickness_ang: float
    composition: str = ""
    n_atoms: int = 0


class InterlayerSpacing(BaseModel):
    """相邻两层之间的距离——**两种口径都给**。

    ``center_distance_ang`` 是层心距（文献里石墨的 3.354 Å），``gap_ang`` 是
    两层的最近原子平面之间的距离（MoS2 的 S–S 间隙）。哪个才是"层间距"取决于
    材料：单原子层（石墨烯、h-BN）两者相等，TMD 必须用 gap。
    """

    model_config = ConfigDict(extra="forbid")

    lower: int
    upper: int
    center_distance_ang: float
    gap_ang: float
    #: 两层最近原子对的**面内**位移（Å）：0 = 有原子正对着（石墨 AB 就有一半原子
    #: 正对），不是"AA/AB"的分类量——分类要看有多少原子正对，这里只报事实。
    in_plane_shift_ang: float | None = None
    #: 两层最近原子对的**三维**距离（Å）：判断"有没有原子正对着"。
    closest_pair_ang: float | None = None
    #: 这一对是否跨过周期边界（最后一个层间距是"最后一层 → 第一层+周期"）。
    wraps: bool = False

    @property
    def directly_stacked(self) -> bool:
        """是否存在正对着的原子对（面内位移 ≈ 0）。"""
        return self.in_plane_shift_ang is not None and (self.in_plane_shift_ang <= AA_OFFSET_LIMIT)


class LayeredStack(BaseModel):
    """沿某个轴分层后的完整几何结论。"""

    model_config = ConfigDict(extra="forbid")

    axis: int = 2
    period_ang: float
    layers: tuple[Layer, ...] = ()
    spacings: tuple[InterlayerSpacing, ...] = ()
    #: 层间判据用的阈值（Å）与"有没有面间距落在模糊带里"。
    layer_gap_ang: float = LAYER_GAP_DEFAULT
    ambiguous: bool = False
    notes: tuple[str, ...] = ()

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def mean_spacing_ang(self) -> float | None:
        if not self.spacings:
            return None
        return sum(item.center_distance_ang for item in self.spacings) / len(self.spacings)

    @property
    def spacing_spread_ang(self) -> float | None:
        if not self.spacings:
            return None
        values = [item.center_distance_ang for item in self.spacings]
        return max(values) - min(values)

    @property
    def uniform(self) -> bool:
        spread = self.spacing_spread_ang
        return spread is not None and spread <= SPACING_SPREAD_LIMIT


# ---------------------------------------------------------------------------
# 结合能与 E(d) 拟合
# ---------------------------------------------------------------------------


class ScanPoint(BaseModel):
    """E(d) 扫描的一个点。"""

    model_config = ConfigDict(extra="forbid")

    separation_ang: float
    energy_ev: float
    n_atoms: int = 1
    label: str = ""

    @property
    def energy_per_atom_ev(self) -> float:
        return self.energy_ev / self.n_atoms if self.n_atoms else self.energy_ev


class EquilibriumFit(BaseModel):
    """E(d) 曲线的极小点（层间距的**独立**来源：与弛豫出来的 c 互相校验）。"""

    model_config = ConfigDict(extra="forbid")

    method: str
    d0_ang: float
    e0_ev_per_atom: float
    #: ``d²E/dd²``（eV/Å²，按每个原子）。Morse 拟合给 2·D·a²；二次拟合给 2·c2。
    curvature_ev_per_ang2: float
    #: 拟合残差（eV/atom，均方根）。
    residual_ev: float
    points: tuple[ScanPoint, ...] = ()
    #: 扫描范围（Å）与点间距——外推出来的极小点不可信，要报出来。
    d_min_ang: float | None = None
    d_max_ang: float | None = None
    #: 拟合出的势阱深度（eV/atom）——就是"结合能"（带符号前的正数）。
    depth_ev_per_atom: float | None = None
    #: 抛物线交叉校验给的极小点（Å）。
    d0_quadratic_ang: float | None = None
    #: Morse 的宽度参数 a（Å⁻¹）与渐近能量（eV/atom）——出图时要重画曲线。
    morse_a: float | None = None
    asymptote_ev_per_atom: float | None = None
    notes: tuple[str, ...] = ()

    @property
    def well_inside(self) -> bool:
        """极小点是否落在扫描范围内（而不是靠外推）。"""
        if self.d_min_ang is None or self.d_max_ang is None:
            return False
        return self.d_min_ang < self.d0_ang < self.d_max_ang


class BindingEnergy(BaseModel):
    """层间结合能：``E(层叠) − Σ E(单层)``，按原子与按面积两种口径。"""

    model_config = ConfigDict(extra="forbid")

    total_ev: float
    n_atoms: int
    per_atom_ev: float
    per_area_ev_ang2: float | None = None
    notes: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# 自洽判据
# ---------------------------------------------------------------------------


class ConsistencyIssue(BaseModel):
    """一条自洽性判据的结果。``severity`` 决定退出码（error → 2）。"""

    model_config = ConfigDict(extra="forbid")

    code: str
    severity: Literal["error", "warning", "info"]
    message: str
    hint: str | None = None


class VdwConsistency(BaseModel):
    """一份色散设置的完整自洽性结论。"""

    model_config = ConfigDict(extra="forbid")

    setting: VdwSetting
    issues: tuple[ConsistencyIssue, ...] = ()

    @property
    def errors(self) -> tuple[ConsistencyIssue, ...]:
        return tuple(item for item in self.issues if item.severity == "error")

    @property
    def warnings(self) -> tuple[ConsistencyIssue, ...]:
        return tuple(item for item in self.issues if item.severity == "warning")

    @property
    def consistent(self) -> bool:
        return not self.errors


class HeterostructureMatch(BaseModel):
    """两层晶格的对角共格匹配结果（每个面内方向一个倍数）。"""

    model_config = ConfigDict(extra="forbid")

    multiple_bottom_a: int
    multiple_bottom_b: int
    multiple_top_a: int
    multiple_top_b: int
    #: 匹配后的公共面内晶格常数（Å），两个方向各一个。
    common_a_ang: float
    common_b_ang: float
    strain_bottom: float
    strain_top: float
    mismatch: float

    @property
    def max_strain(self) -> float:
        return max(abs(self.strain_bottom), abs(self.strain_top))


class HeterostructureResult(BaseModel):
    """拼好的异质结（结构本身不参与序列化，报告参与）。"""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    match: HeterostructureMatch
    structure: Any = Field(repr=False)
    gap_ang: float
    vacuum_ang: float
    c_ang: float
    thickness_bottom_ang: float
    thickness_top_ang: float
    n_atoms: int
    formula: str
    shift: tuple[float, float] = (0.0, 0.0)
    notes: tuple[str, ...] = ()
