"""介电函数的数据模型（P3-05：光学）——**只放数据，不放解析**。

为什么单独一层：`analysis/` 只许依赖 `models/`（`lint-imports` 的硬契约）。
介电函数表、静态张量、f 求和规则数字都是**数据**，所以模型放这里，
OUTCAR 怎么把它们读出来是 `engines/vasp/dielectric.py` 的事。
数据模型一旦跟着解析器走，分析层就只能反向依赖引擎层——2026-11-23 实测被
`lint-imports` 拦下（`assayer.analysis.optics -> assayer.engines.vasp.dielectric`）。

三种口径（`density-density` / `current-current` / VASP 5 的 `unspecified`）
与"取最后一次"的语义都在 :class:DielectricFunctions 上，见各自文档。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DielectricFormatError(ValueError):
    """介电函数数据不完整/不自洽（行号与原因在消息里）。

    放在 ``models`` 而不是解析器里：:meth:`DielectricFunctions.pair` 自己就要抛它
    （实部与虚部网格不一致），模型层不能反向依赖引擎层。
    """


#: 介电张量的六个独立分量（对称张量：xx/yy/zz 对角，xy/yz/zx 反对称前三个）。
DIELECTRIC_COMPONENTS: tuple[str, ...] = ("xx", "yy", "zz", "xy", "yz", "zx")

#: 3×3 张量的类型别名（外层行、内层列），单位见字段名。
Tensor = tuple[tuple[float, ...], ...]

#: 静态张量的三种口径：带/不带局域场，以及离子贡献（**已含在带局域场里面**）。
STATIC_TENSOR_KINDS: tuple[str, ...] = (
    "including local field effects in DFT",
    "excluding local field effects",
    "ionic contribution",
)


class OpticsSettings(BaseModel):
    """从 OUTCAR 的 INCAR 回显里取出的光学口径（"实际用了什么"）。"""

    model_config = ConfigDict(extra="forbid")

    loptics: bool | None = None
    lepsilon: bool | None = None
    nbands: int | None = None
    cshift_ev: float | None = None
    nedos: int | None = None
    omegamax_ev: float | None = None
    ismear: int | None = None
    sigma: float | None = None

    @property
    def interband_only(self) -> bool:
        """LOPTICS 只给带间跃迁（金属还缺 Drude 项）。"""
        return bool(self.loptics)


class DielectricBlock(BaseModel):
    """一张频率依赖介电函数表（一种口径、实部或虚部）。"""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["real", "imag"]
    #: 响应口径：``density-density`` / ``current-current`` / ``unspecified``（VASP 5）
    variant: str
    energies_ev: tuple[float, ...]
    #: 分量名 → 该分量的取值（与 ``energies_ev`` 等长）
    components: dict[str, tuple[float, ...]]
    #: 头行在文件里的行号（1 起），报错与溯源用
    first_line: int

    @model_validator(mode="after")
    def _check_grid(self) -> DielectricBlock:
        if len(self.energies_ev) < 2:
            raise ValueError(f"行 {self.first_line}: 只有 {len(self.energies_ev)} 行数据")
        steps = [
            self.energies_ev[index] - self.energies_ev[index - 1]
            for index in range(1, len(self.energies_ev))
        ]
        if min(steps) <= 0.0:
            raise ValueError(f"行 {self.first_line}: 能量网格不是严格递增")
        for name, values in self.components.items():
            if len(values) != len(self.energies_ev):
                raise ValueError(
                    f"行 {self.first_line}: 分量 {name} 有 {len(values)} 个值，"
                    f"与能量网格 {len(self.energies_ev)} 不等长"
                )
        return self

    @property
    def grid_step_ev(self) -> float:
        """网格步长（中位数；VASP 的网格是等距的）。"""
        steps = sorted(
            self.energies_ev[index] - self.energies_ev[index - 1]
            for index in range(1, len(self.energies_ev))
        )
        return steps[len(steps) // 2]

    @property
    def energy_max_ev(self) -> float:
        return self.energies_ev[-1]

    def component(self, name: str) -> tuple[float, ...]:
        try:
            return self.components[name]
        except KeyError:
            raise DielectricFormatError(
                f"行 {self.first_line}: 没有分量 {name!r}；只有 {sorted(self.components)}"
            ) from None

    def isotropic(self) -> tuple[float, ...]:
        """对角平均 (ε_xx+ε_yy+ε_zz)/3；立方/各向同性体系就是唯一的那个值。"""
        return tuple(
            (
                self.components["xx"][index]
                + self.components["yy"][index]
                + self.components["zz"][index]
            )
            / 3.0
            for index in range(len(self.energies_ev))
        )

    def static(self, name: str | None = None) -> float:
        """零频值（网格第一个点，VASP 的网格从 0 开始）。"""
        if name is None:
            return self.isotropic()[0]
        return self.component(name)[0]


class DielectricFunctions(BaseModel):
    """一次 LOPTICS/LEPSILON 作业能拿到的全部介电信息。"""

    model_config = ConfigDict(extra="forbid")

    blocks: tuple[DielectricBlock, ...] = ()
    #: LEPSILON 的静态张量：口径名 → 3×3 张量
    static_tensors: dict[str, Tensor] = Field(default_factory=dict)
    #: 带间跃迁的等离子体频率平方张量（eV²），f 求和规则的被除数
    plasma_interband: Tensor | None = None
    #: 带内（金属）等离子体频率平方张量（eV²）
    plasma_intraband: Tensor | None = None
    #: VASP 自己给的求和规则目标（"should yield (valence only)"，eV²）
    sum_rule_expected: float | None = None
    outer_node_ev: float | None = None
    settings: OpticsSettings = Field(default_factory=OpticsSettings)

    @property
    def variants(self) -> tuple[str, ...]:
        seen: list[str] = []
        for block in self.blocks:
            if block.variant not in seen:
                seen.append(block.variant)
        return tuple(seen)

    @property
    def has_frequency_data(self) -> bool:
        return bool(self.blocks)

    def block(self, kind: Literal["real", "imag"], variant: str | None = None) -> DielectricBlock:
        """取单张表（只要 ε₂ 时用；同口径同类型多份时取最后一次）。"""
        candidates = [
            block
            for block in self.blocks
            if block.kind == kind and (variant is None or block.variant == variant)
        ]
        if not candidates:
            raise DielectricFormatError(
                f"没有 {'实部' if kind == 'real' else '虚部'}表"
                f"{'' if variant is None else f'（口径 {variant!r}）'}；"
                f"现有块：{[(b.variant, b.kind) for b in self.blocks]}"
            )
        if variant is None and len(candidates) > 1:
            preferred = [block for block in candidates if block.variant == "density-density"]
            return preferred[-1] if preferred else candidates[-1]
        return candidates[-1]

    def pair(self, variant: str | None = None) -> tuple[DielectricBlock, DielectricBlock]:
        """取出同口径的（虚部, 实部）两张表。

        ``variant`` 缺省时优先 ``density-density``（见模块文档第 1 条），
        没有则取第一组同时具备实部与虚部的口径。
        """
        order: list[str] = []
        if variant is not None:
            if variant not in self.variants:
                raise DielectricFormatError(
                    f"没有口径 {variant!r}；OUTCAR 里只有 {list(self.variants)}"
                )
            order = [variant]
        else:
            preferred = "density-density"
            order = ([preferred] if preferred in self.variants else []) + [
                name for name in self.variants if name != preferred
            ]
        for name in order:
            imag = [b for b in self.blocks if b.variant == name and b.kind == "imag"]
            real = [b for b in self.blocks if b.variant == name and b.kind == "real"]
            if imag and real:
                require_same_grid(imag[-1], real[-1])
                return imag[-1], real[-1]
        raise DielectricFormatError(
            f"口径 {order} 里没有成对的（实部, 虚部）；现有块："
            f"{[(b.variant, b.kind) for b in self.blocks]}"
        )

    def static_tensor(self, kind: str) -> Tensor | None:
        """按口径取静态张量（大小写与多余空白不敏感）。"""
        return self.static_tensors.get(" ".join(kind.lower().split()))


def require_same_grid(imag: DielectricBlock, real: DielectricBlock) -> None:
    """实部与虚部必须同网格：半对数据算不出折射率，也做不了 KK 一致性检查。"""
    if len(imag.energies_ev) != len(real.energies_ev):
        raise DielectricFormatError(
            f"实部 {len(real.energies_ev)} 个频点、虚部 {len(imag.energies_ev)} 个："
            "两张表的网格不一致，不能配对"
        )
    for index, (left, right) in enumerate(zip(imag.energies_ev, real.energies_ev, strict=True)):
        if abs(left - right) > 1e-6 * max(1.0, abs(left)):
            raise DielectricFormatError(
                f"实部与虚部的能量网格在第 {index + 1} 个点不一致：{left} vs {right}"
            )
