"""电子结构数据模型（任务 P3-01：能带 / DOS / PDOS）。

这里只放**数据**（能带的本征值网格、DOS 的能量网格与投影），不放解析逻辑，
也不做物理判定：

* 解析器（``engines/vasp/eigenval.py``、``engines/vasp/doscar.py``）负责把
  VASP 的文本格式读成这里的模型；
* 派生分析（``analysis/band.py`` 的带隙/直接性、``analysis/dos.py`` 的费米面
  附近统计）在此基础上做物理判定；
* 出图（``analysis/plots.py``）只消费本模型的读数。

**依赖方向**（设计文档 §2.1）：``models/`` 是地基，只依赖标准库 + pydantic。
``analysis/`` 允许依赖 ``models/``，因此"出图/分析能读到什么"必须定义在这里，
否则 ``analysis/`` 会被迫 import ``engines/``（那是被 import-linter 禁止的方向）。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: 自旋通道标签。VASP 的 ISPIN=1 只有 ``up``，ISPIN=2 才有 ``down``。
SpinLabel = Literal["up", "down"]

#: 能带横坐标单位：有晶格时是 1/Å，没有晶格时退化为"分数坐标路径长度"。
DistanceUnit = Literal["fractional", "1/angstrom"]


class BandStructure(BaseModel):
    """一条能带路径上的本征值（EIGENVAL 的语义模型）。

    ``eigenvalues[spin][ik][ib]`` 是第 ``ik`` 个 k 点、第 ``ib`` 条带的能量（eV），
    与 VASP EIGENVAL 的排列一致；``occupancies`` 同形（ISPIN=1 时 VASP 只印一列
    占据数，这里仍然给每条件一格，便于统一处理）。
    """

    model_config = ConfigDict(extra="forbid")

    n_kpoints: int = Field(ge=1)
    n_bands: int = Field(ge=1)
    n_electrons: int | None = Field(default=None, ge=0)
    system: str = ""
    #: k 点的分数倒格矢坐标（EIGENVAL 原样，求和时按路径顺序）。
    kpoints: list[list[float]]
    kpoint_weights: list[float]
    #: 沿路径的累计距离；单位见 ``distance_unit``。
    kpoint_distances: list[float]
    distance_unit: DistanceUnit = "fractional"
    eigenvalues: dict[str, list[list[float]]]
    occupancies: dict[str, list[list[float]]] | None = None
    #: 费米能（来自 OUTCAR 的 ``E-fermi``）；EIGENVAL 本身不写它。
    efermi: float | None = None
    #: 高对称点标签（与 ``kpoints`` 同长，空串表示该点没有标签）。EIGENVAL 不写标签，
    #: 只能从线模式 KPOINTS 的顶点名反推——所以它是**可选**信息：没有就画不出 Γ/X/L，
    #: 但带隙结论一个字都不受影响。
    kpoint_labels: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_shapes(self) -> BandStructure:
        if len(self.kpoints) != self.n_kpoints:
            raise ValueError(f"kpoints 个数 {len(self.kpoints)} 与 n_kpoints {self.n_kpoints} 不符")
        if len(self.kpoint_weights) != self.n_kpoints:
            raise ValueError("kpoint_weights 长度必须等于 k 点数")
        if len(self.kpoint_distances) != self.n_kpoints:
            raise ValueError("kpoint_distances 长度必须等于 k 点数")
        if self.kpoint_labels and len(self.kpoint_labels) != self.n_kpoints:
            raise ValueError(
                f"kpoint_labels 长度 {len(self.kpoint_labels)} 与 k 点数 {self.n_kpoints} 不符"
            )
        if not self.eigenvalues:
            raise ValueError("eigenvalues 不能为空")
        for spin, values in self.eigenvalues.items():
            if len(values) != self.n_kpoints:
                raise ValueError(f"{spin} 通道的 k 点数 {len(values)} 与 n_kpoints 不符")
            for ik, bands in enumerate(values):
                if len(bands) != self.n_bands:
                    raise ValueError(
                        f"{spin} 通道第 {ik} 个 k 点有 {len(bands)} 条带，应为 {self.n_bands}"
                    )
        if self.occupancies is not None:
            for spin, values in self.occupancies.items():
                if spin not in self.eigenvalues:
                    raise ValueError(f"占据数里有未知自旋通道 {spin!r}")
                if len(values) != self.n_kpoints:
                    raise ValueError(f"{spin} 通道的占据数 k 点数不符")
                for ik, bands in enumerate(values):
                    if len(bands) != self.n_bands:
                        raise ValueError(
                            f"{spin} 通道第 {ik} 个 k 点的占据数个数 {len(bands)} 与 n_bands 不符"
                        )
        return self

    @property
    def spins(self) -> tuple[str, ...]:
        return tuple(self.eigenvalues)

    @property
    def is_spin_polarized(self) -> bool:
        return len(self.eigenvalues) > 1

    @property
    def k_range(self) -> float:
        """路径总长度（用于判断线模式是否真的走了一条路径）。"""
        return self.kpoint_distances[-1] if self.kpoint_distances else 0.0


class DosData(BaseModel):
    """DOS / PDOS（DOSCAR 的语义模型）。

    ``total`` 与 ``integrated`` 以自旋通道为键；``projected`` 是**按元素 + 轨道
    聚合后**的 PDOS（键形如 ``"Si:s"``、``"O:p"``），每个离子对同一元素同一轨道的
    贡献先求和再除以原子数没有意义（VASP 的 PDOS 本身就是每原子态数），所以这里
    保留"该元素所有离子之和"的口径，并在 ``extra`` 里记下离子数，出图时说明清楚。
    """

    model_config = ConfigDict(extra="forbid")

    nedos: int = Field(ge=1)
    efermi: float | None = None
    energies: list[float]
    total: dict[str, list[float]]
    integrated: dict[str, list[float]] = Field(default_factory=dict)
    #: 自旋 → {元素 + 轨道: 每能量点的 PDOS}
    projected: dict[str, dict[str, list[float]]] = Field(default_factory=dict)
    #: 每个离子的元素符号（顺序 = DOSCAR 的离子顺序 = POSCAR 顺序）。
    species: list[str] = Field(default_factory=list)
    #: 投影块每个分量的标签（如 ``["s", "p_y", "p_z", ...]``）。
    orbital_labels: list[str] = Field(default_factory=list)
    n_ions: int = 0
    partial: bool = False
    energy_units: str = "eV"
    extra: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_lengths(self) -> DosData:
        if len(self.energies) != self.nedos:
            raise ValueError(f"energies 长度 {len(self.energies)} 与 nedos {self.nedos} 不符")
        for spin, values in self.total.items():
            if len(values) != self.nedos:
                raise ValueError(f"{spin} 通道的总 DOS 长度与 nedos 不符")
        for spin, values in self.integrated.items():
            if len(values) != self.nedos:
                raise ValueError(f"{spin} 通道的积分 DOS 长度与 nedos 不符")
        for spin, projections in self.projected.items():
            for key, values in projections.items():
                if len(values) != self.nedos:
                    raise ValueError(f"{spin} 通道 {key!r} 的 PDOS 长度与 nedos 不符")
        return self

    @property
    def spins(self) -> tuple[str, ...]:
        return tuple(self.total)

    @property
    def is_spin_polarized(self) -> bool:
        return len(self.total) > 1

    @property
    def elements(self) -> tuple[str, ...]:
        """按出现顺序去重的元素列表（画 PDOS 时给默认选择）。"""
        seen: list[str] = []
        for symbol in self.species:
            if symbol not in seen:
                seen.append(symbol)
        return tuple(seen)

    def projection_keys(self, element: str | None = None) -> tuple[str, ...]:
        """可用的 PDOS 键；给 ``element`` 时只返回该元素的。"""
        if not self.projected:
            return ()
        keys = sorted(next(iter(self.projected.values())))
        if element is None:
            return tuple(keys)
        return tuple(key for key in keys if key.startswith(f"{element}:"))
