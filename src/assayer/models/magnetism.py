"""磁学数据模型：磁矩、逐位点磁矩、自旋密度与磁晶各向异性（设计文档 §5「磁性」）。

为什么这些类型单独成模块（与 ``models/dielectric.py`` 同样的理由）：``analysis/`` 只许
依赖 ``models/``，而 OUTCAR 的解析在 ``engines/``——把数据模型放在解析器里会让
``analysis → engines`` 的非法依赖**跑得通**，``lint-imports`` 会直接拦下。

**自旋参考系（最容易错的一条）**：VASP 的 ``MAGMOM``、OUTCAR 里的总/局域磁矩、
``PROCAR`` 与 ``CHGCAR`` 里的磁化密度，全部给在**自旋子基底** ``{σ₁, σ₂, σ₃}`` 里，
而 ``σ₃`` 指向 ``SAXIS``。所以 ``SAXIS ≠ 0 0 1`` 时，OUTCAR 印的
``magnetization (x/y/z)`` **不是笛卡尔分量**。换算见 :func:`to_cartesian`
（VASP Wiki「SAXIS」：``m' = R_z(α) R_y(β) m``，α = atan2(sy, sx)、
β = atan2(√(sx²+sy²), sz)）。
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class MagnetismFormatError(ValueError):
    """OUTCAR/CHGCAR 的磁学段与约定不符（缺段、列数不对、张量不全）。"""


#: 自旋子基底的分量名（VASP 在 OUTCAR 里仍写作 x/y/z，别被标签骗了）。
SPINOR_COMPONENTS = ("x", "y", "z")

#: PAW 球内的通道名（``# of ion s p d tot``；含 f 电子时多一列）。
ORBITAL_CHANNELS = ("s", "p", "d", "f")


# --------------------------------------------------------------------------- 参考系


def euler_angles(saxis: tuple[float, float, float] | list[float]) -> tuple[float, float]:
    """``SAXIS`` → 两个欧拉角 (α, β)（弧度）。VASP Wiki 的定义，默认 (0,0,1) → (0,0)。"""
    sx, sy, sz = (float(v) for v in saxis)
    norm = math.sqrt(sx * sx + sy * sy + sz * sz)
    if norm <= 0.0:
        raise MagnetismFormatError(f"SAXIS 不能是零矢量：{saxis}")
    alpha = math.atan2(sy, sx)
    beta = math.atan2(math.hypot(sx, sy), sz)
    return alpha, beta


def to_cartesian(
    moment: tuple[float, float, float] | list[float],
    saxis: tuple[float, float, float] | list[float] = (0.0, 0.0, 1.0),
) -> tuple[float, float, float]:
    """自旋子基底的分量 → 笛卡尔分量：``m' = R_z(α) R_y(β) m``。"""
    mx, my, mz = (float(v) for v in moment)
    alpha, beta = euler_angles(saxis)
    ca, sa = math.cos(alpha), math.sin(alpha)
    cb, sb = math.cos(beta), math.sin(beta)
    # R_z(α) R_y(β) 展开（先绕 y 再绕 z）
    x = ca * cb * mx + ca * sb * mz - sa * my
    y = sa * cb * mx + sa * sb * mz + ca * my
    z = -sb * mx + cb * mz
    return (x, y, z)


def from_cartesian(
    moment: tuple[float, float, float] | list[float],
    saxis: tuple[float, float, float] | list[float] = (0.0, 0.0, 1.0),
) -> tuple[float, float, float]:
    """笛卡尔分量 → 自旋子基底（``R_y(-β) R_z(-α)``）。

    ``MAGMOM`` 要按**自旋子基底**给（VASP 的约定），所以"我想让磁矩沿笛卡尔方向
    ``d``"时必须先做这一步；直接把 ``d`` 抄进 ``MAGMOM`` 只在 ``SAXIS=0 0 1`` 时才对。
    """
    mx, my, mz = (float(v) for v in moment)
    alpha, beta = euler_angles(saxis)
    ca, sa = math.cos(alpha), math.sin(alpha)
    cb, sb = math.cos(beta), math.sin(beta)
    # (R_z R_y)^T = R_y^T R_z^T
    x = ca * cb * mx + sa * cb * my - sb * mz
    y = -sa * mx + ca * my
    z = ca * sb * mx + sa * sb * my + cb * mz
    return (x, y, z)


# --------------------------------------------------------------------------- 磁矩


class MomentVector(BaseModel):
    """磁矩矢量（默认单位 μB）。共线计算只有 ``z`` 分量有意义。"""

    model_config = ConfigDict(frozen=True)

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    @classmethod
    def from_components(cls, values: list[float] | tuple[float, ...]) -> MomentVector:
        """VASP 的 1 个（共线）或 3 个（非共线）数 → 矢量。"""
        numbers = [float(v) for v in values]
        if len(numbers) == 1:
            return cls(z=numbers[0])
        if len(numbers) == 3:
            return cls(x=numbers[0], y=numbers[1], z=numbers[2])
        raise MagnetismFormatError(f"磁矩应是 1 个或 3 个数，收到 {len(numbers)} 个：{values}")

    @property
    def magnitude(self) -> float:
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    @property
    def components(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def cartesian(self, saxis: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> MomentVector:
        return MomentVector.from_components(list(to_cartesian(self.components, saxis)))

    def normalized(self) -> tuple[float, float, float]:
        size = self.magnitude
        if size <= 0.0:
            raise MagnetismFormatError("磁矩为零，方向无定义")
        return (self.x / size, self.y / size, self.z / size)


class MagnetizationStep(BaseModel):
    """一个电子步的磁矩（OUTCAR ``number of electron ... magnetization`` 那一行）。"""

    model_config = ConfigDict(frozen=True)

    index: int = Field(ge=1, description="电子步序号（1 起）")
    electrons: float
    moment: MomentVector
    augmentation: MomentVector | None = Field(
        default=None, description="PAW 球内的部分（``augmentation part`` 那一行）"
    )


class MagnetizationSeries(BaseModel):
    """逐电子步的磁矩序列；``final`` 就是收敛磁矩。"""

    model_config = ConfigDict(frozen=True)

    steps: list[MagnetizationStep] = Field(default_factory=list)
    spin_polarized: bool = True

    @property
    def final(self) -> MagnetizationStep:
        if not self.steps:
            raise MagnetismFormatError("没有解析到任何磁矩行")
        return self.steps[-1]

    @property
    def moment(self) -> MomentVector:
        return self.final.moment

    def transverse_drift(self, *, skip: int = 3) -> float:
        """磁矩的"横向漂移"：投影到 ``final`` 方向后剩下的垂直分量。

        MAE 的方向扫描**没有**约束磁矩方向（VASP 的非共线 SCF 允许转动），所以
        "起始方向是否真的保住了"必须用数据说话：这个数就是证据。取后段电子步里
        垂直分量的最大值（跳过前 ``skip`` 步，那时磁矩还在从初值收敛）。
        """
        if not self.steps:
            return 0.0
        if self.final.moment.magnitude <= 1e-9:
            # 磁矩为零时"方向"不存在，但这不是崩溃的理由：调用方（CLI）另有
            # "声明了磁性却收敛到非磁态"的拒绝判定，别在这里先把整条分析打断。
            return 0.0
        direction = np.array(self.final.moment.normalized())
        worst = 0.0
        for step in self.steps[skip:]:
            vector = np.array(step.moment.components)
            perpendicular = vector - np.dot(vector, direction) * direction
            worst = max(worst, float(np.linalg.norm(perpendicular)))
        return worst

    @property
    def resolved_components(self) -> int:
        return (
            3
            if self.spin_polarized
            and any(abs(step.moment.x) + abs(step.moment.y) > 0.0 for step in self.steps)
            else 1
        )


# --------------------------------------------------------------------- 逐位点磁矩


class SiteMomentRow(BaseModel):
    """``# of ion  s  p  d  [f]  tot`` 表里的一行。"""

    model_config = ConfigDict(frozen=True)

    ion: int = Field(ge=1)
    values: dict[str, float]

    @property
    def total(self) -> float:
        return float(self.values.get("tot", sum(self.values.values())))


class SiteMomentTable(BaseModel):
    """一张位点投影表：``total charge`` 或 ``magnetization (x|y|z)``。"""

    model_config = ConfigDict(frozen=True)

    kind: Literal["charge", "magnetization"]
    component: str = Field(description='"x"/"y"/"z"（非共线）或 "total"（共线）')
    channels: tuple[str, ...]
    rows: tuple[SiteMomentRow, ...]
    totals: dict[str, float] = Field(default_factory=dict)

    @property
    def site_totals(self) -> tuple[float, ...]:
        return tuple(row.total for row in self.rows)


class MagneticMoments(BaseModel):
    """一个作业的全部磁学证据：总磁矩序列 + 位点投影表（依 ``LORBIT`` 而定）。"""

    model_config = ConfigDict(frozen=True)

    series: MagnetizationSeries
    tables: list[SiteMomentTable] = Field(default_factory=list)
    saxis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    noncollinear: bool = False
    magmom: tuple[float, ...] | None = Field(
        default=None,
        description="INCAR 里的初始 MAGMOM 回显（自旋子基底）；用来核对方向是否真的换了",
    )
    cartesian_matrix: tuple[tuple[float, float, float], ...] | None = Field(
        default=None,
        description=(
            "OUTCAR 自己印的「SAXIS → cartesian」变换矩阵；用它换算比重新推导可靠"
            "（重推的公式在 tests 里与它逐元素对照）"
        ),
    )

    @property
    def total_moment(self) -> float:
        return self.series.moment.magnitude

    def table(self, kind: str, component: str | None = None) -> SiteMomentTable:
        for entry in self.tables:
            if entry.kind != kind:
                continue
            if component is None or entry.component == component:
                return entry
        raise KeyError(
            f"没有 {kind}/{component} 表（共解析到 {[t.component for t in self.tables]}）"
        )

    @property
    def has_site_data(self) -> bool:
        return any(table.kind == "magnetization" for table in self.tables)

    def component(self, name: str) -> tuple[float, ...]:
        """某一自旋分量的逐位点磁矩（``name`` 为 ``x``/``y``/``z``/``total``）。"""
        table = self.table("magnetization", name)
        return table.site_totals

    def site_moment_magnitudes(self) -> tuple[float, ...]:
        """逐位点磁矩的**大小**（非共线时由三个分量合成）。"""
        if not self.noncollinear:
            return self.component("total")
        parts = [np.array(self.component(axis)) for axis in SPINOR_COMPONENTS]
        return tuple(float(v) for v in np.linalg.norm(np.vstack(parts), axis=0))

    def orbital_breakdown(self, component: str | None = None) -> dict[str, float]:
        """按 s/p/d/f 汇总的磁矩（只统计表里有的通道，不含 ``tot``）。"""
        table = self.table("magnetization", component)
        return {key: float(value) for key, value in table.totals.items() if key not in {"tot"}}


# --------------------------------------------------------------------- 自旋密度


class SpinDensityMap(BaseModel):
    """CHGCAR 的网格块：总电荷密度与（ISPIN=2 时）**共线**磁化密度。

    数组按 ``(NGX, NGY, NGZ)`` 存放。**文件里存的不是 ρ(r)（e/Å³），而是
    ρ(r)·V_cell**——VASP 把密度乘了原胞体积，所以"网格值求和 / 网格点数"直接
    等于电子数（见 :attr:`electrons`），磁矩同理（见 :attr:`net_moment`）；
    乘体积会差一个原胞体积因子（实测 bcc Fe 40³ 差 23.64 倍）。

    **块数口径**：1 块 = 只有总电荷；2 块 = 电荷 + 共线磁化密度 ``ρ↑−ρ↓``
    （``magnetization`` 只在这时非空）；4 块 = 非共线（电荷 + σx/σy/σz），
    由子类 :class:`~assayer.engines.vasp.chgcar.ChgcarDensity` 的
    ``block_count`` / ``magnetization_components`` 表示，**不会**把 σx 塞进
    ``magnetization``（那个字段的语义固定是 ρ↑−ρ↓）。
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    grid: tuple[int, int, int]
    cell: tuple[tuple[float, float, float], ...]
    charge: Any = Field(repr=False)
    magnetization: Any | None = Field(default=None, repr=False)

    @field_validator("charge")
    @classmethod
    def _check_charge_shape(cls, value: Any) -> Any:
        array = np.asarray(value, dtype=float)
        if array.ndim != 3:
            raise MagnetismFormatError(f"电荷密度应是三维网格，收到 {array.shape}")
        return array

    @field_validator("magnetization")
    @classmethod
    def _check_magnetization_shape(cls, value: Any) -> Any:
        if value is None:
            return None
        array = np.asarray(value, dtype=float)
        if array.ndim != 3:
            raise MagnetismFormatError(f"磁化密度应是三维网格，收到 {array.shape}")
        return array

    @model_validator(mode="after")
    def _check_shapes(self) -> SpinDensityMap:
        if tuple(self.charge.shape) != tuple(self.grid):
            raise MagnetismFormatError(f"电荷密度形状 {self.charge.shape} 与网格 {self.grid} 不符")
        if self.magnetization is not None and tuple(self.magnetization.shape) != tuple(self.grid):
            raise MagnetismFormatError(
                f"磁化密度形状 {self.magnetization.shape} 与网格 {self.grid} 不符"
            )
        return self

    @property
    def volume(self) -> float:
        matrix = np.array(self.cell, dtype=float)
        return float(abs(np.linalg.det(matrix)))

    @property
    def electrons(self) -> float:
        """∫ρ dV（单位：电子数）。

        ⚠️ CHGCAR 里存的**不是** ρ(r)（e/Å³），而是 ``ρ(r)·V_cell``——VASP 把密度乘了
        原胞体积，好让"网格值求和 / 网格点数"直接等于电子数。所以这里**不乘体积**：
        实测 bcc Fe 40³ 的 ``Σ/N`` = 16.0000、``Σm/N`` = 4.5543，与 OUTCAR 的
        ``NELECT=16`` 与总磁矩 4.5543 一一对上（乘了体积会正好差 23.64 倍 = 原胞体积）。
        """
        return float(self.charge.sum() / self.charge.size)

    @property
    def net_moment(self) -> float:
        """∫m dV = 总磁矩（μB）。与 OUTCAR 的总磁矩互为交叉验证（体积口径同上）。"""
        if self.magnetization is None:
            raise MagnetismFormatError("这份 CHGCAR 没有磁化密度（ISPIN=1）")
        return float(self.magnetization.sum() / self.magnetization.size)


# ------------------------------------------------------------------ 磁晶各向异性


class AnisotropyDirection(BaseModel):
    """一个磁化方向的结果（``label`` 即作业名，便于回到产物）。"""

    model_config = ConfigDict(frozen=True)

    label: str
    axis: tuple[float, float, float] = Field(description="笛卡尔单位矢量（磁化方向）")
    energy_ev: float
    moment: float | None = Field(default=None, description="总磁矩大小（μB）")
    transverse: float | None = Field(
        default=None, description="磁矩相对该方向的横向分量（μB）：方向是否真被保住的证据"
    )
    theta_deg: float | None = Field(default=None, description="与参考轴（默认 c 轴）的夹角（度）")

    @property
    def axis_key(self) -> tuple[float, float, float]:
        x, y, z = self.axis
        return (round(x, 6), round(y, 6), round(z, 6))


class AnisotropyFit(BaseModel):
    """单轴拟合 ``E(θ) = E₀ + K₁ sin²θ + K₂ sin⁴θ`` 的系数（meV/原子）。"""

    model_config = ConfigDict(frozen=True)

    k1: float
    k2: float | None = None
    reference_axis: tuple[float, float, float]
    residuals: float = 0.0
    points: int = 0


class MagneticAnisotropy(BaseModel):
    """MAE = E(难磁化方向) − E(易磁化方向)。**符号约定写死在字段名里**。

    两个不同的"误差"必须分开报，否则读数会被误读：

    * :attr:`noise_mev_per_atom`：**同一方向、不同数值路径**（换 SAXIS / 换 MAGMOM
      给法）算两次的能量离散度——纯粹的重复性噪声；
    * :attr:`null_test_mev_per_atom`：**对称等价方向**之间的能量差。等价方向的真实
      MAE 恒为 0，所以这个数就是整条流程（k 采样、对称性、收敛判据）的总误差，
      是比重复性更硬的零点标定。
    """

    model_config = ConfigDict(frozen=True)

    natoms: int = Field(ge=1)
    directions: list[AnisotropyDirection]
    fit: AnisotropyFit | None = None
    noise_mev_per_atom: float | None = Field(
        default=None, description="同方向重复的离散度（meV/原子）"
    )
    null_test_mev_per_atom: float | None = Field(
        default=None, description="对称等价方向对的能量差（真值 0，meV/原子）"
    )
    null_pairs: list[tuple[str, str]] = Field(default_factory=list)
    mesh_mae_mev_per_atom: dict[str, float] = Field(
        default_factory=dict,
        description="按 k 网格分组（键为 NKPTS）算出的 MAE（meV/原子）；组间差异即网格收敛误差",
    )
    mesh_points: dict[str, int] = Field(
        default_factory=dict, description="作业名 → NKPTS（哪个方向是哪套采样）"
    )
    reference_mesh_points: int | None = Field(
        default=None,
        description=(
            "MAE 取自哪套 k 网格（通常是最密的那套）。**不同网格的总能不可比**："
            "网格一换，总能就差 10⁻² eV，而 MAE 是 10⁻⁵ eV——把两套网格混进同一个"
            "max/min 会得出毫无意义的数（实测过：Co 的 4.4 meV/原子）"
        ),
    )
    reference_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)

    @property
    def comparable(self) -> list[AnisotropyDirection]:
        """能量**互相可比**的那一组方向（同一套 k 网格）。

        三种情形必须区分（复核必修 2——只堵"匹配不到"会漏掉 ``reference=None`` 的
        静默回退分支）：

        * ``mesh_points`` 为空：**完全无网格信息**，按"全部可比"处理（单网格作业的
          常规情形，没有理由排除任何方向）；
        * ``mesh_points`` 非空且全部方向网格值相同：同一套网格，全部可比（只是调用方
          没显式填 ``reference_mesh_points``）；
        * ``mesh_points`` 非空但登记了**多套网格**、``reference_mesh_points`` 又没给：
          无法判定哪一组可比 → 抛 :class:`ValueError`（不能回退成"全部方向"）；
        * 给了 ``reference_mesh_points``：只返回网格等于它的方向，匹配不到 →
          :class:`ValueError`。

        跨 6/10 网格把总能相减会得到假 MAE（``reference_mesh_points`` 的 field
        description 已警告过这种数无意义）。``easy``/``hard``/``mae_*`` 全部经由本
        属性，因此畸形模型会明确失败而不是给假数。
        """
        if not self.mesh_points:
            return self.directions
        registered = {
            direction.label: self.mesh_points.get(direction.label) for direction in self.directions
        }
        known = {points for points in registered.values() if points is not None}
        if self.reference_mesh_points is None:
            missing = sorted(label for label, points in registered.items() if points is None)
            if len(known) == 1 and not missing:
                # 所有方向都登记到同一套网格：全体可比（只是没显式写 reference）。
                return self.directions
            detail = (
                f"登记了多套网格 {sorted(known)}"
                if len(known) > 1
                else f"有方向的 NKPTS 未登记 {missing}"
            )
            raise ValueError(
                f"mesh_points 非空但没有可判定的参考网格（{detail}）："
                f"mesh_points={self.mesh_points}、directions={sorted(registered)}。"
                "无法判定哪些方向能量可比；不同 k 网格的总能不可比（MAE 是 10⁻⁵ eV 量级、"
                "网格差是 10⁻² eV 量级），拒绝把不可比的方向混进同一个 max/min；"
                "请显式指定参考网格（reference_mesh_points）"
            )
        selected = [
            direction
            for direction in self.directions
            if registered.get(direction.label) == self.reference_mesh_points
        ]
        if not selected:
            labeled = {direction.label for direction in self.directions}
            raise ValueError(
                f"没有方向的 k 网格等于 reference_mesh_points={self.reference_mesh_points}："
                f"mesh_points={self.mesh_points}、directions={sorted(labeled)}。"
                "不同 k 网格的总能不可比（MAE 是 10⁻⁵ eV 量级、网格差是 10⁻² eV 量级），"
                "拒绝把不可比的方向混进同一个 max/min；请显式指定参考网格或重算网格一致的作业"
            )
        return selected

    @property
    def easy(self) -> AnisotropyDirection:
        return min(self.comparable, key=lambda d: d.energy_ev)

    @property
    def hard(self) -> AnisotropyDirection:
        return max(self.comparable, key=lambda d: d.energy_ev)

    @property
    def mae_ev(self) -> float:
        return self.hard.energy_ev - self.easy.energy_ev

    @property
    def mae_mev_per_atom(self) -> float:
        return self.mae_ev / self.natoms * 1000.0

    @property
    def mesh_spread_mev_per_atom(self) -> float | None:
        """不同 k 网格下 MAE 的散布（``max − min``）：**网格收敛误差**。

        为什么必须单列：MAE 对 k 采样极其敏感，而"同方向重复"与"等价方向"两个误差
        都是**同一套网格**上的数值噪声，量到的是 μeV 以下；网格不够密带来的
        10⁻² meV/原子级偏差它们完全看不见（实测 hcp Co：6×6×4 → 10×10×6 → 12×12×8
        给出 +0.034 / +0.024 / −0.008 meV/原子，符号都变了）。
        """
        values = list(self.mesh_mae_mev_per_atom.values())
        if len(values) < 2:
            return None
        return max(values) - min(values)

    @property
    def resolution_mev_per_atom(self) -> float | None:
        """判定门限：三个误差源里最大的那个。"""
        candidates = [
            value
            for value in (
                self.noise_mev_per_atom,
                self.null_test_mev_per_atom,
                self.mesh_spread_mev_per_atom,
            )
            if value is not None
        ]
        return max(candidates) if candidates else None

    @property
    def resolved(self) -> bool:
        """信号是否明显高于噪声地板（没有噪声估计时按"未判定"处理 → True）。"""
        floor = self.resolution_mev_per_atom
        if floor is None:
            return True
        return abs(self.mae_mev_per_atom) > 2.0 * floor
