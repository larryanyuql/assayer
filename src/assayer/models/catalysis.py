"""催化/反应数据模型：吸附能与 NEB 反应路径（设计文档 §5「催化/反应」）。

与 ``models/transport.py`` 同样的分工：这里只放"结果长什么样"，读 OUTCAR 在
``engines/``、插值与判据在 ``analysis/``。

## 三条单位与符号约定

1. **吸附能一律是"负=有利"**（放热吸附）：``E_ads = [E(板层+吸附质) − E(板层) − n·E(参考态)] / n``。
   参考态是气相分子（或原子）时，这个量就是通常说的结合能；三项**必须同晶胞、同设置**，
   否则基组与色散的不一致会直接变成 0.1–0.3 eV 的假差值（:class:`AdsorptionEnergy`
   只做算术，设置一致性由 CLI 侧核对并写进 ``refusals``）。
2. **活化能 ``barrier = max(E) − E(初态)``**，永远 ≥0 才有物理意义；鞍点落在端点上是
   拒绝判据（不是"算出了一个很小的势垒"）。``reaction_energy = E(末态) − E(初态)``
   与 ``ΔE_site``（两个吸附位的能量差）应当对得上——两者不一致说明端点没弛豫干净。
3. **NEB 的收敛判据是力**，不是 ``EDIFFG``：VASP 原生 NEB 用 ``IBRION=3``（阻尼动力学），
   这条路**没有"reached required accuracy"**，也不会自己停（``NSW`` 是唯一上限）。
   所以本模块的 ``converged`` 由"所有可动镜像的最大力 ≤ :data:`NEB_FORCE_LIMIT`"判定，
   而 ``NebImage.converged`` 只表示那个目录里有没有 VASP 的收敛标记（端点弛豫用）。

原生 NEB 的机制细节（镜像目录 ``00``…``0(N+1)``、能量只在各镜像自己的 OUTCAR 里）见
:mod:`assayer.engines.vasp.neb`。
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: NEB 判"路径已收敛"的最大力（eV/Å）。0.05 是 NEB 的常规口径：更松会把鞍点位置的
#: 漂移当成路径差异，更紧则机时翻倍（力的收敛是二次的）。
NEB_FORCE_LIMIT = 0.05

#: 镜像数少于此值时"路径"没有信息量（一个可动镜像 = 只知道中点，不会被弹簧拉直）。
MIN_NEB_IMAGES = 2

#: 原生 NEB 的弹簧常数默认值（VASP 的 ``SPRING`` 默认也是 -5；负值 = 经典 NEB 投影，
#: 0 = hyper-NEB，正值 = 纯弹性带）。
DEFAULT_SPRING = -5.0

#: 不同镜像数之间"活化能一致"的容差（eV）：0.05 eV 是催化里常说的化学精度量级。
BARRIER_SPREAD_LIMIT = 0.05


class CatalysisFormatError(ValueError):
    """催化/反应的输入不合法（能量缺项、镜像缺失、吸附质原子数对不上）。"""


class ReferenceKind(str, Enum):
    """气相参考态的种类。"""

    MOLECULE = "molecule"
    #: 单个原子（O、N、H）。相对原子参考的吸附能不含 O₂/N₂ 的 GGA 结合能误差，
    #: 但也**不能**直接与实验比——实验给的是相对分子参考的值。
    ATOM = "atom"
    #: 人给定的值（实验生成焓、更高阶理论）。
    CUSTOM = "custom"


class EnergyReference(BaseModel):
    """一个气相参考态：能量 + 它由几个原子组成。

    吸附能按**每原子**取参考：``E_ref/atom = energy / n_atoms``。这样一份 O₂ 的参考
    既能算单个 O 吸附（乘 1/2），也能算 O₂ 分子吸附（乘 2）——不必为"参考态的化学计量"
    准备两份计算，也不会把"½O₂"这种半分子写成魔法数。
    """

    model_config = ConfigDict(extra="forbid")

    label: str
    #: 参考态**整个胞**的总能量（eV）。
    energy: float
    kind: ReferenceKind = ReferenceKind.MOLECULE
    #: 参考胞里有几个原子（O₂ → 2，O 原子 → 1）。吸附能按 ``energy / n_atoms`` 取每原子值。
    n_atoms: int = Field(default=1, ge=1)
    #: 自旋多重度（O₂ 三重态 = 3）；没记录时为 ``None``——不是 1。
    multiplicity: int | None = Field(default=None, ge=1)
    #: 能量从哪个目录读到（可追溯）。
    directory: str | None = None

    @property
    def per_atom(self) -> float:
        """每原子能量（eV/atom）。"""
        return self.energy / self.n_atoms


class AdsorptionEnergy(BaseModel):
    """一个吸附构型的吸附能（算术容器）。

    吸附能由**三个总能量**与吸附质的原子数决定，本模型只负责相减与记来源；
    "三项是不是同一套设置"这类判断在 CLI 侧（那里才拿得到 INCAR/KPOINTS 的原文）。

    公式（``n`` = 吸附质个数，``m`` = 吸附质里的原子数）：

        E_ads = (E_tot − E_slab)/n − (m/n) · E_ref/atom

    对"一个分子"的特殊情形（``m = n·n_atoms``）它就退化成常见的
    ``E_tot − E_slab − E_ref``。
    """

    model_config = ConfigDict(extra="forbid")

    label: str
    #: 清洁板层（弛豫后）的总能量（eV）。
    energy_slab: float
    #: 板层 + 吸附质（弛豫后）的总能量（eV）。
    energy_total: float
    reference: EnergyReference
    #: 吸附质个数，默认 1。
    n_adsorbates: int = Field(default=1, ge=1)
    #: 吸附质里的原子数。``None`` 时退回 ``n_adsorbates × reference.n_atoms``。
    ads_atoms: int | None = Field(default=None, ge=1)
    #: 附加修正（ZPE、BSSE、溶剂化）。默认 0——**不填就是没做**，不要假设为 0 是"已修正"。
    correction: float = 0.0
    #: 原子数（用来核对"多出来的原子确实等于吸附质"）。
    slab_atoms: int | None = None
    total_atoms: int | None = None

    @property
    def adsorbate_atoms(self) -> int:
        """吸附质原子数：优先用显式给的值，否则按参考态的化学计量推。"""
        if self.ads_atoms is not None:
            return self.ads_atoms
        return self.n_adsorbates * self.reference.n_atoms

    @property
    def binding_energy(self) -> float:
        """吸附质与板层的结合能（不扣气相参考）：``(E_tot − E_slab)/n``。"""
        return (self.energy_total - self.energy_slab) / self.n_adsorbates

    @property
    def energy(self) -> float:
        """吸附能（eV/吸附质）：负 = 放热有利。见类文档的公式。"""
        return self.binding_energy - (self.adsorbate_atoms / self.n_adsorbates) * (
            self.reference.per_atom
        )

    @property
    def corrected_energy(self) -> float:
        """加上修正项之后的吸附能（eV/吸附质）。"""
        return self.energy + self.correction

    @model_validator(mode="after")
    def _check_reference(self) -> AdsorptionEnergy:
        if self.n_adsorbates < 1:
            raise CatalysisFormatError("吸附质个数必须 ≥1")
        return self


class AdsorptionResult(BaseModel):
    """一次吸附能评估的全部内容。"""

    model_config = ConfigDict(extra="forbid")

    points: list[AdsorptionEnergy]
    #: 判据没通过的原因（为空才允许把数值当结论）。
    refusals: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @property
    def resolved(self) -> bool:
        return not self.refusals and bool(self.points)

    def at(self, label: str) -> AdsorptionEnergy | None:
        for point in self.points:
            if point.label == label:
                return point
        return None


# --------------------------------------------------------------------------- NEB


class NebImage(BaseModel):
    """NEB 路径上的一个镜像。

    ``index`` 与目录名同口径：``0`` = 初态（``00``）、``n_images+1`` = 末态。
    端点是**固定的**，VASP 不会算它们（目录里只有 POSCAR）；所以它们的能量来自
    单独做的弛豫作业，``tangent_force``/``left_distance``/``right_distance`` 为 ``None``。
    """

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    #: 总能量（eV），取自该镜像自己的 OUTCAR 里最后一条 ``free  energy   TOTEN``。
    energy: float
    #: 该镜像的最大原子力（eV/Å）。
    max_force: float | None = None
    #: NEB 块里的切向力（eV/Å）：收敛到 0 就说明弹簧与真实力平衡了。
    tangent_force: float | None = None
    #: 到左/右邻镜像的距离（Å，VASP 印在 NEB 块里）。
    left_distance: float | None = None
    right_distance: float | None = None
    #: 沿路径的累积距离（Å）。**由几何算出来**（:func:`assayer.analysis.catalysis.path_positions`），
    #: 不是 VASP 给的；画图与"镜像是不是均匀分布"的判断都用它。
    path_position: float = 0.0
    #: 该镜像的目录名（``00``、``01``…），便于回查。
    directory: str | None = None
    #: 目录里有没有 VASP 的 ``reached required accuracy``（端点弛豫会有，NEB 镜像不会有）。
    converged: bool | None = None


class NebPath(BaseModel):
    """一条 NEB（或弹性带）路径。"""

    model_config = ConfigDict(extra="forbid")

    images: list[NebImage]
    #: ``SPRING`` 的值：负 = 经典 NEB、0 = hyper-NEB、正 = 纯弹性带。
    spring: float = DEFAULT_SPRING
    #: 判"路径已收敛"的力门限（eV/Å）。
    force_limit: float = NEB_FORCE_LIMIT
    refusals: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_images(self) -> NebPath:
        if len(self.images) < 3:
            raise CatalysisFormatError(
                f"一条路径至少要 3 个镜像（初态 + 至少 1 个可动镜像 + 末态），得到 {len(self.images)}"
            )
        indices = [image.index for image in self.images]
        if indices != sorted(indices):
            raise CatalysisFormatError(f"镜像序号必须递增，得到 {indices}")
        if len(set(indices)) != len(indices):
            raise CatalysisFormatError(f"镜像序号有重复：{indices}")
        return self

    @property
    def n_images(self) -> int:
        """可动镜像数（不含两个端点）。"""
        return len(self.images) - 2

    @property
    def energies(self) -> list[float]:
        return [image.energy for image in self.images]

    @property
    def initial_energy(self) -> float:
        return self.images[0].energy

    @property
    def final_energy(self) -> float:
        return self.images[-1].energy

    @property
    def saddle(self) -> NebImage:
        """能量最高的镜像（= 鞍点近似）。"""
        return max(self.images, key=lambda image: image.energy)

    @property
    def barrier(self) -> float:
        """活化能（eV）：``max(E) − E(初态)``。"""
        return self.saddle.energy - self.initial_energy

    @property
    def reaction_energy(self) -> float:
        """反应能（eV）：``E(末态) − E(初态)``。正 = 吸热。"""
        return self.final_energy - self.initial_energy

    @property
    def path_length(self) -> float:
        """路径总长（Å）：最后一个镜像的 ``path_position``。"""
        return self.images[-1].path_position

    @property
    def max_force(self) -> float | None:
        """所有可动镜像里最大的原子力（eV/Å）。端点为 ``None`` 时不参与。"""
        values = [image.max_force for image in self.images if image.max_force is not None]
        return max(values) if values else None

    @property
    def converged(self) -> bool:
        """路径是否收敛：力低于门限，**且**鞍点不在端点上。"""
        force = self.max_force
        return (
            force is not None
            and force <= self.force_limit
            and 0 < self.saddle.index < len(self.images) - 1
        )

    @property
    def resolved(self) -> bool:
        return not self.refusals and self.converged

    def at(self, index: int) -> NebImage | None:
        for image in self.images:
            if image.index == index:
                return image
        return None


class NebAssessment(BaseModel):
    """多套镜像数的活化能对照——NEB 最便宜的收敛判据。"""

    model_config = ConfigDict(extra="forbid")

    #: 镜像数 → 路径。键是可动镜像数（不含端点）。
    paths: dict[int, NebPath]
    #: 主结果用哪套镜像数（通常是最大的那套）。
    primary: int
    #: 活化能一致的容差（eV）。
    spread_limit: float = BARRIER_SPREAD_LIMIT

    @property
    def barriers(self) -> dict[int, float]:
        return {count: path.barrier for count, path in sorted(self.paths.items())}

    @property
    def spread(self) -> float:
        """各套镜像数的活化能极差（eV）。"""
        values = list(self.barriers.values())
        return max(values) - min(values) if len(values) > 1 else 0.0

    @property
    def converged(self) -> bool:
        """镜像数收敛：每套路径自身收敛，且活化能极差 ≤ 容差。"""
        return all(path.converged for path in self.paths.values()) and (
            self.spread <= self.spread_limit
        )
