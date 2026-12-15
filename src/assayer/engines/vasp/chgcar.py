"""解析 CHGCAR 的网格数据块：总电荷密度、（共线）磁化密度、非共线 σ 分量。

**格式依据**：VASP Wiki 的 CHGCAR 页（2026-09 版本，§ Format / § Magnetic calculations）
+ 本地真实产物 ``tests/fixtures/magnetism/Fe_col.CHGCAR``（VASP 6.5.0，bcc Fe，
ISPIN=2，数据行降采样到 10³、头部与 augmentation 段逐字保留）。真实布局是：

```
Fe collinear              ← 注释
    1.000000000000000     ← 缩放
    （3 行晶格）
   Fe                     ← 物种
     2                    ← 计数
Direct                    ← 坐标类型
    （NIONS 行坐标）
（空行）
   40   40   40           ← 数据集 1 的 FFT 网格（NGXF/NGYF/NGZF）
   （NGXF*NGYF*NGZF 个数，每行 5 个）
（空行）
augmentation occupancies  1
   （逐离子的 lm 占据；行数随元素/LMAXMIX 变化，不可按固定行数跳）
（空行）
   40   40   40           ← 数据集 2 的网格头（后面的数据集才有）
   （数据）
augmentation occupancies  ...
```

**块数与含义（VASP 约定，由块数而不是“猜”决定）**：

* 1 块 = 总电荷密度 ``ρ``（ISPIN=1；``∫ρ dV`` 应等于 ``NELECT``）；
* 2 块 = 总电荷密度 + 共线磁化密度 ``ρ↑ − ρ↓``（ISPIN=2，
  ``∫m dV`` 应等于 OUTCAR 的总磁矩；**第二块不是自旋向下的电荷密度**）；
* 4 块 = 总电荷密度 + 自旋算符三个分量 ``σ1/σ2/σ3``（LNONCOLLINEAR，
  由 SAXIS 定义的 x/y/z 方向）。**σ1 不是共线磁化密度**：把第 2 块当 ``magnetization``
  会把 ``∫m_x dV``（可能为 0 或负）报成总磁矩。
* 其它块数（3、>4）在 VASP 的格式里没有定义 ⇒ 一律抛
  :class:`~assayer.models.magnetism.MagnetismFormatError`，不做“取前两块”的猜测。

返回类型 :class:`ChgcarDensity` 是 :class:`~assayer.models.magnetism.SpinDensityMap`
的子类，**旧字段语义不变**（``charge`` 恒为第一块；``magnetization`` 只在 1/2 块时
有意义），新增显式字段 ``block_count`` 与 ``magnetization_components``，并按分量提供
``magnetization_component()`` / ``component_moment()`` / ``spinor_moment_magnitude``。

**轴序**：VASP 的三重循环是 ``DO NGZ; DO NGY; DO NGX``（x 变化最快），所以扁平下标
``= (iz*NGY + iy)*NGX + ix``；:func:`_as_grid` 按此还原成 ``(NGX, NGY, NGZ)``。

**单位口径**：CHGCAR 存的是 ``ρ(r)·V_cell``（见 :attr:`SpinDensityMap.electrons`），
本模块原样保留；每网格点电子数用 :func:`electrons_per_point`。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from pydantic import ConfigDict, Field, field_validator, model_validator

from assayer.models.magnetism import MagnetismFormatError, SpinDensityMap

__all__ = [
    "ChgcarDensity",
    "SpinDensityMap",
    "electrons_per_point",
    "parse_chgcar",
    "parse_chgcar_file",
]

#: 块数 → 每块含义（只列 VASP 定义过的布局）。
_BLOCK_KINDS: dict[int, tuple[str, ...]] = {
    1: ("charge",),
    2: ("charge", "magnetization"),
    4: ("charge", "sigma_x", "sigma_y", "sigma_z"),
}

#: 非共线 CHGCAR 三个自旋分量的名字（顺序 = 文件里块的顺序）。
_SIGMA_NAMES: tuple[str, str, str] = ("x", "y", "z")


class ChgcarDensity(SpinDensityMap):
    """CHGCAR 的完整网格数据（电荷 + 共线磁化 或 非共线 σx/σy/σz）。

    ``block_count`` 是**文件里实际读到的数据块数**（1/2/4）。``charge`` 恒为第一块；
    ``magnetization`` 只在 ``block_count == 2`` 时非空，保持旧字段“第二块 = ρ↑−ρ↓”
    的语义；``block_count == 4`` 时三个分量放在 ``magnetization_components``
    （顺序 = σx, σy, σz），**不会**把 σx 塞进 ``magnetization``。
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    block_count: int = Field(default=1, description="文件里读到的网格数据块数（1/2/4）")
    magnetization_components: tuple[Any, Any, Any] | None = Field(
        default=None,
        repr=False,
        description="非共线 CHGCAR 的 (σx, σy, σz) 三个网格，各为 (NGX, NGY, NGZ)",
    )

    @field_validator("magnetization_components")
    @classmethod
    def _check_component_shapes(cls, value: Any) -> Any:
        if value is None:
            return None
        import numpy as np

        arrays = tuple(np.asarray(item, dtype=float) for item in value)
        if len(arrays) != 3:
            raise MagnetismFormatError(f"非共线 CHGCAR 应有 3 个 σ 分量，收到 {len(arrays)} 个")
        if any(array.ndim != 3 for array in arrays):
            raise MagnetismFormatError(
                f"σ 分量应是三维网格，收到 {[array.shape for array in arrays]}"
            )
        return arrays

    @model_validator(mode="after")
    def _validate_block_layout(self) -> ChgcarDensity:
        if self.block_count not in _BLOCK_KINDS:
            raise MagnetismFormatError(
                f"CHGCAR 有 {self.block_count} 个数据块；VASP 只定义了 1/2/4 块"
                "（电荷 / 电荷+共线磁化 / 电荷+σxσyσz），不做猜测"
            )
        grid = tuple(int(value) for value in self.grid)
        if self.block_count == 4:
            if self.magnetization is not None:
                raise MagnetismFormatError(
                    "非共线 CHGCAR（4 块）的 σ 分量不能填进 magnetization（那是 ρ↑−ρ↓ 的字段）"
                )
            if self.magnetization_components is None:
                raise MagnetismFormatError("非共线 CHGCAR（4 块）缺少 σx/σy/σz 分量")
            for axis, array in zip(_SIGMA_NAMES, self.magnetization_components, strict=True):
                if tuple(array.shape) != grid:
                    raise MagnetismFormatError(f"σ{axis} 分量形状 {array.shape} 与网格 {grid} 不符")
        elif self.block_count == 2:
            if self.magnetization is None:
                raise MagnetismFormatError("2 块 CHGCAR 的第二块应是共线磁化密度，但为空")
            if self.magnetization_components is not None:
                raise MagnetismFormatError("2 块 CHGCAR 不应用 σ 分量字段表示磁化密度")
        else:
            if self.magnetization is not None or self.magnetization_components is not None:
                raise MagnetismFormatError("1 块 CHGCAR 只有总电荷密度，不应带磁化数据")
        return self

    @property
    def noncollinear(self) -> bool:
        """是否是 4 块（LNONCOLLINEAR，σx/σy/σz）布局。"""
        return self.block_count == 4

    def magnetization_component(self, axis: str | int) -> Any:
        """按分量取非共线磁化密度网格；``axis`` 为 ``"x"``/``"y"``/``"z"`` 或 0/1/2。"""
        if self.magnetization_components is None:
            raise MagnetismFormatError(
                "这份 CHGCAR 没有 σx/σy/σz 分量（只有 4 块的非共线 CHGCAR 才有）；"
                f"block_count={self.block_count}"
            )
        if isinstance(axis, str):
            try:
                index = _SIGMA_NAMES.index(axis.lower())
            except ValueError as exc:
                raise MagnetismFormatError(f"σ 分量名只能是 x/y/z，收到 {axis!r}") from exc
        else:
            index = int(axis)
            if not 0 <= index <= 2:
                raise MagnetismFormatError(f"σ 分量下标只能是 0/1/2，收到 {axis!r}")
        return self.magnetization_components[index]

    def component_moment(self, axis: str | int) -> float:
        """∫σ_axis dV（μB）：``Σσ_axis / N``（体积口径同 :attr:`net_moment`）。"""
        return float(
            self.magnetization_component(axis).sum() / self.magnetization_component(axis).size
        )

    @property
    def spinor_moment_magnitude(self) -> float:
        """非共线磁矩大小的积分 ``∫|m| dV``（μB）：逐点 ``sqrt(σx²+σy²+σz²)`` 的平均。

        ``∫|m| dV`` 不是三个分量积分的模长（那会把反平行区域相加），必须逐点合成。
        """
        if self.magnetization_components is None:
            raise MagnetismFormatError(
                "这份 CHGCAR 没有 σx/σy/σz 分量（只有 4 块的非共线 CHGCAR 才有）"
            )
        import numpy as np

        x, y, z = (np.asarray(item, dtype=float) for item in self.magnetization_components)
        magnitude = np.sqrt(x * x + y * y + z * z)
        return float(magnitude.sum() / magnitude.size)

    @property
    def net_moment(self) -> float:
        """∫m dV = 总磁矩（μB）。非共线布局没有单一磁化密度，直接拒绝并指路。"""
        if self.noncollinear:
            raise MagnetismFormatError(
                "非共线 CHGCAR（4 块）没有单一的磁化密度：请用 "
                "magnetization_component('x'/'y'/'z') 取分量、component_moment() 取分量积分，"
                "或 spinor_moment_magnitude 取 ∫|m| dV；不要拿 σ1 当共线磁矩"
            )
        return super().net_moment


def _grid_header(line: str) -> tuple[int, int, int] | None:
    """一行是否是 ``NGX NGY NGZ``（三个正整数且都 >1）。"""
    parts = line.split()
    if len(parts) != 3:
        return None
    if any("." in part for part in parts):
        return None
    try:
        values = (int(parts[0]), int(parts[1]), int(parts[2]))
    except ValueError:
        return None
    if any(value <= 1 for value in values):
        return None
    return values


def parse_chgcar(text: str) -> ChgcarDensity:
    """解析 CHGCAR 文本 → :class:`ChgcarDensity`。"""
    lines = text.splitlines()
    if len(lines) < 8:
        raise MagnetismFormatError("CHGCAR 太短，连头部都不完整")
    try:
        scale = float(lines[1].split()[0])
    except (IndexError, ValueError) as exc:
        raise MagnetismFormatError(f"CHGCAR 第 2 行不是缩放因子：{lines[1]!r}") from exc
    # cast 只把"每行三个数"这个由下面的 len(row) != 3 检查保证的形状告诉类型系统：
    # 改写成显式 (x, y, z) 会让不完整晶格行先抛 IndexError，这里必须保留
    # 原有的 MagnetismFormatError 路径。
    cell = cast(
        tuple[tuple[float, float, float], ...],
        tuple(
            tuple(float(value) * scale for value in lines[index].split()[:3]) for index in (2, 3, 4)
        ),
    )
    if any(len(row) != 3 for row in cell):
        raise MagnetismFormatError(f"CHGCAR 的晶格行不完整：{lines[2:5]!r}")

    # 跳过坐标：物种行/计数行/坐标类型/坐标。VASP 4 没有物种行（计数行直接跟在晶格后）。
    index = 5
    parts = lines[index].split()
    if parts and not all(part.lstrip("-").isdigit() for part in parts):
        index += 1  # 物种名行
        parts = lines[index].split()
    try:
        counts = [int(part) for part in parts]
    except ValueError as exc:
        raise MagnetismFormatError(f"CHGCAR 的原子计数行无法解析：{lines[index]!r}") from exc
    ions = sum(counts)
    index += 2  # 计数行 + 坐标类型行
    index += ions  # 坐标
    while index < len(lines) and not lines[index].strip():
        index += 1

    blocks: list[tuple[tuple[int, int, int], list[float]]] = []
    grid = _grid_header(lines[index]) if index < len(lines) else None
    while grid is not None:
        index += 1
        size = grid[0] * grid[1] * grid[2]
        values, index = _read_block_values(lines, index, size, grid)
        blocks.append((grid, values))
        if len(blocks) > 4:
            raise MagnetismFormatError(
                f"CHGCAR 里找到超过 4 个网格数据块（已读 {len(blocks)} 个）："
                "VASP 只定义 1/2/4 块布局，这不是可识别的 CHGCAR"
            )
        grid, index = _next_grid_header(lines, index, blocks[0][0])

    if not blocks:
        raise MagnetismFormatError("CHGCAR 里没有找到网格尺寸行（NGX NGY NGZ）")

    block_count = len(blocks)
    if block_count not in _BLOCK_KINDS:
        raise MagnetismFormatError(
            f"CHGCAR 有 {block_count} 个数据块；VASP 只定义了 1 块（电荷）、"
            "2 块（电荷+共线磁化）、4 块（电荷+σx/σy/σz）三种布局，拒绝猜测"
        )

    first_grid, first_values = blocks[0]
    charge = _as_grid(first_values, first_grid)
    magnetization = None
    components = None
    if block_count == 2:
        magnetization = _as_grid(blocks[1][1], first_grid)
    elif block_count == 4:
        components = tuple(_as_grid(blocks[position][1], first_grid) for position in (1, 2, 3))
    return ChgcarDensity(
        grid=first_grid,
        cell=cell,
        charge=charge,
        magnetization=magnetization,
        block_count=block_count,
        magnetization_components=components,
    )


def _read_block_values(
    lines: list[str], index: int, size: int, grid: tuple[int, int, int]
) -> tuple[list[float], int]:
    """从 ``index`` 起读恰好 ``size`` 个浮点数（块之间没有固定行数，但块内只有数字）。

    非数值 token 直接报错：旧实现把 ``ValueError`` 吞掉继续读，块被截断时会把
    augmentation 段的浮点数补进电荷数据，凑出“长度正确、数值错位”的网格。
    """
    values: list[float] = []
    while len(values) < size:
        if index >= len(lines):
            raise MagnetismFormatError(
                f"CHGCAR 数据块不完整：网格 {grid} 需要 {size} 个数，只读到 {len(values)} 个"
            )
        line = lines[index]
        index += 1
        tokens = line.split()
        if not tokens:
            continue
        try:
            values.extend(float(token) for token in tokens)
        except ValueError as exc:
            raise MagnetismFormatError(
                f"CHGCAR 数据块第 {index} 行出现非数值 token（网格 {grid} 需要 {size} 个数，"
                f"已读到 {len(values)} 个）：{line.strip()!r}"
            ) from exc
    if len(values) > size:
        # 一行里多出来的数不属于本块：说明网格头认错了（例如 augmentation 段被当成数据）
        raise MagnetismFormatError(
            f"CHGCAR 数据块的行结构与网格 {grid} 不符：本块第 {index} 行有 "
            f"{len(values) - size} 个数据属于下一段"
        )
    return values, index


def _next_grid_header(
    lines: list[str], index: int, expected: tuple[int, int, int]
) -> tuple[tuple[int, int, int] | None, int]:
    """从块末尾向后找下一个网格头（中间是 augmentation occupancies 段）。

    augmentation 段的数都带小数点/指数，误判概率极低；仍校验网格必须与第一块同形。
    找不到就返回 ``(None, index)``——文件在这个块之后结束。
    """
    for offset in range(index, len(lines)):
        header = _grid_header(lines[offset])
        if header is None:
            continue
        if header != expected:
            raise MagnetismFormatError(
                f"CHGCAR 的后续数据块网格 {header} 与第一块的 {expected} 不符"
            )
        return header, offset
    return None, index


def _as_grid(values: list[float], grid: tuple[int, int, int]) -> Any:
    """扁平数据 → ``(NGX, NGY, NGZ)`` 三维数组，**按 VASP 的写入顺序**还原。

    VASP 的三重循环是 ``DO NGZ; DO NGY; DO NGX``（x 变化最快），所以扁平下标
    ``= (iz*NGY + iy)*NGX + ix``：直接 ``reshape(NGX, NGY, NGZ)`` 会把三个轴**全错位**
    （2026-11-24 实测踩到：积分不受影响——求和与形状无关——但平面平均变成一条直线，
    因为每个"z 平面"其实是数据的错位切片）。

    正确做法是先按 ``(NGZ, NGY, NGX)`` 还原，再转置成 ``(NGX, NGY, NGZ)``。
    自检判据：hcp Co 的两个原子在 z=¼、¾，平面平均必须在第 14 与第 42 层（共 56 层）
    出现峰——这条写进了 tests。
    """
    import numpy as np

    nx, ny, nz = grid
    array = np.array(values, dtype=float).reshape((nz, ny, nx))
    return array.transpose(2, 1, 0)


def parse_chgcar_file(path: str | Path) -> ChgcarDensity:
    return parse_chgcar(Path(path).read_text(encoding="utf-8", errors="replace"))


def electrons_per_point(data: SpinDensityMap) -> Any:
    """把 CHGCAR 的原值换成**每网格点的电子数**（= 原值 / 网格点数）。

    CHGCAR 存的是 ``ρ(r)·V_cell``（见 :attr:`SpinDensityMap.electrons` 的实测说明），
    所以 ``Σ原值 / N`` 才是电子数、``原值 / N`` 才是"这一格有几个电子"。
    差分电荷逐点相减必须用后者：直接减原值会把 V_cell 倍带进积分
    （实测 80×80×300 的板层算例：原值和的量级是 1e8，差分积分会给出 1e5 "电子"）。
    """
    import numpy as np

    charge = np.asarray(data.charge, dtype=float)
    return charge / charge.size
