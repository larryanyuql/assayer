"""LOCPOT 解析与平面平均（VASP 总静电势）。

物理背景
--------
``LVTOT = .TRUE.`` 时 VASP 额外写出 ``LOCPOT``，内容是**总静电势**
（离子 + 电子，单位 eV）在实空间网格上的采样。它**不含费米能**，所以
"功函数 = 真空能级 − E_F" 还需要从 OUTCAR/EIGENVAL 取 E_F；本模块只负责
势这一半。

缺陷物理里的两类问题都归结为同一个操作——**沿某个轴的平面平均**：

* 板层/表面：真空区里势沿真空方向是平的，平台值就是真空能级；
* 带电缺陷：把带电超胞与中性/参考超胞在**同一段远场（通常是真空）**的
  平面平均势相减，得到 ΔV（eV），补进形成能公式。

格式与数据集的划分
------------------
``LOCPOT`` 与 ``POSCAR``/``CHGCAR`` 同源，但数据划分不同（VASP wiki LOCPOT +
VASP 论坛官方回复对 VASP 6.x 的逐项描述）：**一份数据集 = 一个网格头 + 一整块
势能值**；坐标块只在文件开头出现一次，后面的数据集从自己的网格头开始
（中间可能夹着逐离子的"initial local spin density"数值段，或某些版本/工具重复
写的坐标块——本解析器把这类纯数值段跳过，不假设它的行数）。

* ``ISPIN=1``：1 份数据集（标量势）；
* ``ISPIN=2``：2 份数据集（自旋↑、自旋↓）；
* ``LNONCOLLINEAR``：4 份数据集（标量势 + B 场的三个分量，见 SAXIS）。

页面上"网格头是否带第二行 NGXF/NGYF/NGZF"的另一种写法也要容忍：文件本身没有
标志位，只有"网格头之后的数字个数"能区分——数据个数等于 ``NX*NY*NZ`` 是单行
网格布局，等于 ``NGXF*NGYF*NGZF`` 是双行布局。真实 VASP 6.5.0 的单数据集
LOCPOT 实测**只写一行**网格（而且那一行就是实际数据网格，典型是 ``NGXF``）；
双行写法是旧版本/后处理工具/合成样本的兼容路径。多数据集时每一份都按同一
判据独立解析，个数对不上就拒绝，绝不"按行数猜"。

另外，**坐标行可能带额外列**（选择性动力学的 ``T T T``、速度等）。只取每行前
三个数、用"元素计数之和"决定读多少行，不假设坐标块之后紧跟空行。

数据按 **Fortran 顺序**存放：``x`` 变化最快，其次 ``y``，最后 ``z``，即
``potentials[i + NX * (j + NY * k)]`` 对应网格点 ``(i, j, k)``。

为什么平面平均的横坐标取"平面中心"
----------------------------------
VASP 的网格点 ``k`` 在分数坐标 ``k/NZ`` 处，但一整个平面覆盖
``[k/NZ, (k+1)/NZ]``；把平均值标在平面中心 ``(k + 0.5)/NZ`` 才能让
"真空平台"与几何上的真空区对齐（标在节点上会让平台整体偏移半格）。
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict


class LocpotFormatError(ValueError):
    """LOCPOT 格式不合法/信息不足；消息必须能指出下一步。"""


class LocpotDataset(BaseModel):
    """LOCPOT 里的一份数据集（一个自旋通道 / 非共线的一个分量）。

    ``grid`` 是文件里该数据集**第一行**网格头；``fine_grid`` 只在"双行网格"
    布局（旧版本/后处理工具）时非空。``potentials`` 是扁平数组，索引顺序见
    模块文档（x 最快），长度 = 实际数据网格（``fine_grid or grid``）的乘积。
    """

    model_config = ConfigDict(extra="forbid")

    index: int = 0
    grid: tuple[int, int, int]
    fine_grid: tuple[int, int, int] | None = None
    potentials: tuple[float, ...]

    @property
    def active_grid(self) -> tuple[int, int, int]:
        """势能数组实际所在的网格（有细网格就用细网格）。"""
        return self.fine_grid if self.fine_grid is not None else self.grid


class LocpotData(BaseModel):
    """一份 LOCPOT 的结构化内容。

    ``frac_coords`` 保留文件里的分数坐标（含 ``scale`` 之前的值），
    ``cell_lengths`` 才乘上 ``scale``；``potentials`` 是扁平数组，
    索引顺序见模块文档（x 最快）。

    **多数据集（ISPIN=2 / LNONCOLLINEAR）**：顶层字段仍描述**第一份**数据集
    （``grid``/``fine_grid``/``potentials``，向后兼容旧调用方），全部数据集
    另存于 ``datasets``（单数据集时为空元组，避免同一份大数据存两遍）。
    用 :meth:`n_datasets` 数个数、:meth:`dataset` 按分量取用，``planar_average``
    与 ``potential_alignment`` 都有 ``dataset=`` 参数（默认 0）。

    **势能数据在哪个网格上**：VASP 把 LOCPOT 的数值写在细 FFT 网格上，
    所以 ``fine_grid`` 存在时 ``potentials`` 的长度是
    ``NGXF*NGYF*NGZF``、索引也按细网格；``grid`` 仍是文件头的粗网格
    （``NX NY NZ``），它只用于记录和一致性检查。``value_at`` 与
    ``planar_average`` 都按"实际数据网格"工作。
    """

    model_config = ConfigDict(extra="forbid")

    comment: str = ""
    scale: float = 1.0
    lattice: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
    species: tuple[str, ...] = ()
    counts: tuple[int, ...] = ()
    frac_coords: tuple[tuple[float, float, float], ...] = ()
    grid: tuple[int, int, int]
    fine_grid: tuple[int, int, int] | None = None
    potentials: tuple[float, ...]
    datasets: tuple[LocpotDataset, ...] = ()
    #: 最后一个数据集之后被当作"逐离子初始自旋密度段"跳过的数值个数（诊断用）。
    trailing_value_count: int = 0

    @property
    def n_datasets(self) -> int:
        """数据集份数：1（非自旋）/ 2（ISPIN=2）/ 4（非共线）。"""
        return len(self.datasets) if self.datasets else 1

    def dataset(self, index: int = 0) -> LocpotDataset:
        """按份号取数据集；越界抛 :class:`LocpotFormatError`（附份数说明）。"""
        if self.datasets:
            try:
                return self.datasets[index]
            except IndexError as exc:
                raise LocpotFormatError(
                    f"LOCPOT 有 {self.n_datasets} 份数据集，没有第 {index + 1} 份"
                ) from exc
        if index in (0, -1):
            return LocpotDataset(
                index=0, grid=self.grid, fine_grid=self.fine_grid, potentials=self.potentials
            )
        raise LocpotFormatError(f"这份 LOCPOT 只有 1 份数据集，没有第 {index + 1} 份")

    @property
    def n_atoms(self) -> int:
        """原子数（= 坐标行数；解析时已校验它等于元素计数之和）。"""
        return len(self.frac_coords)

    @property
    def cell_lengths(self) -> tuple[float, float, float]:
        """三个晶格矢量的长度（Å），**已乘统一缩放因子**。"""
        return (
            _vector_length(self.lattice[0]) * self.scale,
            _vector_length(self.lattice[1]) * self.scale,
            _vector_length(self.lattice[2]) * self.scale,
        )

    def value_at(self, i: int, j: int, k: int) -> float:
        """取实际数据网格上 ``(i, j, k)`` 的势（eV）；越界抛 ``IndexError``。"""
        nx, ny, nz = self._active_grid()
        if not (0 <= i < nx and 0 <= j < ny and 0 <= k < nz):
            raise IndexError(f"网格索引越界：(i={i}, j={j}, k={k}) 超出 {nx}×{ny}×{nz}")
        return self.potentials[i + nx * (j + ny * k)]

    def _active_grid(self) -> tuple[int, int, int]:
        """势能数组实际所在的网格：有细网格就用细网格（VASP 写在细 FFT 网格）。"""
        return self.fine_grid if self.fine_grid is not None else self.grid


class PlanarAverage(BaseModel):
    """沿某个轴的平面平均。

    ``positions`` 是每个网格平面的**中心**笛卡尔坐标（Å），从
    ``0.5/n * L`` 到 ``(n - 0.5)/n * L``；``values`` 是该平面上所有点势能的
    算术平均（eV）。轴长 ``L`` 来自 ``LocpotData.cell_lengths``（已乘 scale）。
    ``dataset`` 记录这份平均取自哪个数据集（0 = 第一份，磁性体系里是自旋↑）。
    """

    model_config = ConfigDict(extra="forbid")

    axis: int = 2
    dataset: int = 0
    positions: tuple[float, ...]
    values: tuple[float, ...]
    lattice_length: float


class PotentialAlignment(BaseModel):
    """两个 LOCPOT 之间的势能对齐（ΔV，eV）。

    ``delta_v_ev`` 是窗口内逐平面差值的算术平均，符号约定为
    ``defect - reference``；``spread_ev`` 是同一批差值的 max−min，用来判断
    窗口是否真的落在远场平台（越小越可信）；``positions_ev`` 保留逐平面
    数据供出图/排查。
    """

    model_config = ConfigDict(extra="forbid")

    delta_v_ev: float
    window: tuple[float, float]
    defect_mean_ev: float
    reference_mean_ev: float
    spread_ev: float
    positions_ev: tuple[tuple[float, float], ...] = ()


def parse_locpot(text: str) -> LocpotData:
    """把 LOCPOT 文本解析成 :class:`LocpotData`（纯函数，不做 I/O）。

    支持/容忍：

    * 粗网格（只有 ``NX NY NZ``）与细网格（多一行 ``NGXF NGYF NGZF``）
      两种布局，按网格头之后的数字个数区分；
    * 坐标行带额外列（只取前 3 个数）、坐标块后有无空行；
    * 行尾 CRLF、``0.123456789E+02`` / ``-0.123456E+02`` / ``1.2345E+02``
      等指数写法；
    * 势能数据按 token 流读，不依赖"每行 5 个数"。

    空文本、缺少网格/数据、数字个数与两种网格都对不上时抛
    :class:`LocpotFormatError`，而不是让 ``IndexError``/``ValueError`` 漏出去。
    """
    lines = text.replace("\ufeff", "").splitlines()
    if not any(line.strip() for line in lines):
        raise LocpotFormatError(
            "LOCPOT 文本为空（没有任何非空行）；请确认读了正确的文件、"
            "且 VASP 计算设置了 LVTOT = .TRUE."
        )

    comment = lines[0].strip()
    cursor, line = _next_line(lines, 1, "统一缩放因子")
    scale = _to_float(line.split()[0], "统一缩放因子")

    lattice_rows: list[tuple[float, float, float]] = []
    for index in range(3):
        cursor, line = _next_line(lines, cursor, f"第 {index + 1} 条晶格矢量")
        tokens = line.split()
        if len(tokens) < 3:
            raise LocpotFormatError(f"第 {index + 1} 条晶格矢量不足 3 个数：{line.strip()!r}")
        lattice_rows.append(
            (
                _to_float(tokens[0], "晶格矢量"),
                _to_float(tokens[1], "晶格矢量"),
                _to_float(tokens[2], "晶格矢量"),
            )
        )
    lattice = (lattice_rows[0], lattice_rows[1], lattice_rows[2])

    cursor, line = _next_line(lines, cursor, "元素名行")
    species = tuple(line.split())
    if not species:
        raise LocpotFormatError("元素名行为空；LOCPOT 应当像 POSCAR 一样先写元素名")

    cursor, line = _next_line(lines, cursor, "每种元素的原子数行")
    count_tokens = line.split()
    if len(count_tokens) != len(species):
        raise LocpotFormatError(
            f"元素名有 {len(species)} 个（{species!r}），但原子数行有 "
            f"{len(count_tokens)} 个数（{line.strip()!r}）；两者必须一一对应"
        )
    counts = tuple(_to_int(token, "原子数") for token in count_tokens)
    if any(count < 0 for count in counts):
        raise LocpotFormatError(f"元素计数不能为负：{counts!r}")
    n_atoms = sum(counts)

    cursor, line = _next_line(lines, cursor, "Direct 行")
    if line.strip().lower().startswith("selective"):
        # 真实 LOCPOT 通常没有这一行（那是 POSCAR 的写法），但有的后处理工具会
        # 原样搬过来；把它当可选行跳过，避免整份文件解析失败。
        cursor, line = _next_line(lines, cursor, "Direct 行")
    if line.strip().lower() != "direct":
        raise LocpotFormatError(
            f"坐标块前应为 Direct（LOCPOT 只写分数坐标），实际是 {line.strip()!r}；"
            "请确认文件没有混入 Cartesian 布局"
        )

    frac_coords: list[tuple[float, float, float]] = []
    while len(frac_coords) < n_atoms:
        if cursor >= len(lines):
            raise LocpotFormatError(
                f"坐标块只读到 {len(frac_coords)} 个原子就结束了（元素计数之和为 "
                f"{n_atoms}）；文件可能被截断"
            )
        raw = lines[cursor]
        cursor += 1
        tokens = raw.split()
        if not tokens:
            continue  # 容忍坐标块里的空行
        if len(tokens) < 3:
            raise LocpotFormatError(
                f"第 {len(frac_coords) + 1} 个原子的坐标行不足 3 个数：{raw.strip()!r}"
            )
        # 只取前 3 列：第 4 列起可能是选择性动力学标志/速度，物理上不属于几何。
        frac_coords.append(
            (
                _to_float(tokens[0], f"第 {len(frac_coords) + 1} 个原子的坐标"),
                _to_float(tokens[1], f"第 {len(frac_coords) + 1} 个原子的坐标"),
                _to_float(tokens[2], f"第 {len(frac_coords) + 1} 个原子的坐标"),
            )
        )

    remaining = " ".join(lines[cursor:]).split()
    if len(remaining) < 3:
        raise LocpotFormatError("坐标块之后没有网格头（NX NY NZ）与势能数据；LOCPOT 可能被截断")
    if _grid_or_none(remaining[:3]) is None:
        raise LocpotFormatError(f"网格头必须是 3 个正整数 NX NY NZ，实际读到 {remaining[:3]!r}")

    layouts = _enumerate_layouts(remaining)
    if not layouts:
        raise LocpotFormatError(_layout_failure_message(remaining))
    # 选择顺序（稳定排序，同分时保留 DFS 的"单行网格优先"）：
    #   ① 没有尾部数值段（精确消费完）的优先——把"数据个数错位"挡在门外；
    #   ② 数据集多的优先（ISPIN=2/非共线的第二份不能被当成尾部数值段）；
    # 同分时保留 DFS 顺序：每个数据集先试"只有一行网格"，再试"两行网格"。
    chosen, trailing = sorted(layouts, key=lambda item: (item[1] > 0, -len(item[0])))[0]

    if len(chosen) not in (1, 2, 4):
        raise LocpotFormatError(
            f"LOCPOT 里解析出 {len(chosen)} 份数据集；VASP 只定义 1 份（ISPIN=1）、"
            "2 份（ISPIN=2）、4 份（LNONCOLLINEAR），拒绝猜测"
        )
    grids = {item[0] for item in chosen}
    if len(grids) != 1:
        raise LocpotFormatError(
            f"LOCPOT 的多个数据集用了不同网格头 {sorted(grids)}：同一作业的各分量必须同网格"
        )
    if trailing and trailing >= len(chosen[0][2]):
        # 尾部数值段比一整份数据集还大：不可能是逐离子初始自旋密度段，
        # 说明没有任何布局能完整解释这份文件（截断/拼接/网格头损坏）。
        raise LocpotFormatError(_layout_failure_message(remaining))

    datasets = tuple(
        LocpotDataset(index=position, grid=grid, fine_grid=fine_grid, potentials=tuple(values))
        for position, (grid, fine_grid, values) in enumerate(chosen)
    )
    first = datasets[0]
    return LocpotData(
        comment=comment,
        scale=scale,
        lattice=lattice,
        species=species,
        counts=counts,
        frac_coords=tuple(frac_coords),
        grid=first.grid,
        fine_grid=first.fine_grid,
        potentials=first.potentials,
        # 单数据集不重复存（LOCPOT 动辄几十 MB）：顶层字段已经就是它。
        datasets=datasets if len(datasets) > 1 else (),
        trailing_value_count=trailing,
    )


def planar_average(data: LocpotData, *, axis: int = 2, dataset: int = 0) -> PlanarAverage:
    """沿 ``axis`` 做平面平均：固定该轴的一个网格平面，对另外两轴取算术平均。

    ``positions[i] = (i + 0.5) / n * L``（平面中心，Å），
    ``values[i]`` 为该平面上所有点的算术平均（eV）。``axis=2`` 即固定 ``k``、
    对 ``i, j`` 求和——板层用真空方向、界面用界面法向。

    为什么要用平面中心而不是网格节点：VASP 第 ``k`` 个平面覆盖
    ``[k/NZ, (k+1)/NZ]``，节点坐标 ``k/NZ`` 会让真空平台整体偏半格，
    和结构里的原子位置对不上。

    用**实际数据网格**（有 ``fine_grid`` 时就是细网格）而不是文件头的粗网格：
    VASP 把 LOCPOT 的数值写在细 FFT 网格上，按粗网格索引会把 11520 个数
    当成 1440 个用。

    ``dataset`` 选哪一份数据集（ISPIN=2 的 0=↑、1=↓；非共线 0=标量势、
    1/2/3=B 场分量），默认第一份。多份数据集**必须显式选**才知道要哪一份，
    但为了向后兼容默认仍给第一份并把它记进 :attr:`PlanarAverage.dataset`。
    """
    if axis not in (0, 1, 2):
        raise LocpotFormatError(f"axis 必须是 0/1/2（分别对应 a/b/c），实际是 {axis}")
    selected = data.dataset(dataset)
    nx, ny, nz = selected.active_grid
    expected = nx * ny * nz
    if len(selected.potentials) != expected:
        raise LocpotFormatError(
            f"potentials 有 {len(selected.potentials)} 个值，与网格 {nx}×{ny}×{nz}"
            f"={expected} 不一致；这份 LocpotData 可能不是 parse_locpot 解析出来的"
        )

    lengths = data.cell_lengths
    n_planes = (nx, ny, nz)[axis]
    length = lengths[axis]
    positions = tuple((index + 0.5) / n_planes * length for index in range(n_planes))
    values: list[float] = []
    potentials = selected.potentials
    if axis == 0:
        for i in range(nx):
            total = math.fsum(
                potentials[i + nx * (j + ny * k)] for k in range(nz) for j in range(ny)
            )
            values.append(total / (ny * nz))
    elif axis == 1:
        for j in range(ny):
            total = math.fsum(
                potentials[i + nx * (j + ny * k)] for k in range(nz) for i in range(nx)
            )
            values.append(total / (nx * nz))
    else:
        for k in range(nz):
            total = math.fsum(
                potentials[i + nx * (j + ny * k)] for j in range(ny) for i in range(nx)
            )
            values.append(total / (nx * ny))
    return PlanarAverage(
        axis=axis,
        dataset=dataset,
        positions=positions,
        values=tuple(values),
        lattice_length=length,
    )


def potential_alignment(
    defect: LocpotData,
    reference: LocpotData,
    *,
    axis: int = 2,
    window: tuple[float, float] = (0.0, 0.25),
    dataset: int = 0,
) -> PotentialAlignment:
    """带电超胞（``defect``）相对参考超胞（``reference``）的势能对齐 ΔV。

    返回 ``delta_v_ev = mean(defect − reference)``，只在 ``window``（该轴上的
    **分数坐标**区间）内的平面上计算；窗口按闭区间 ``[start, end]`` 取平面
    中心。``spread_ev`` 是这些差值的 max−min，窗口若落在真空中它应当接近 0，
    否则说明窗口里还有缺陷势、对齐不可信。

    为什么要求网格、晶格、原子数完全一致：平面平均是按网格平面逐层对应的，
    换过 k 网格、NGXF 或晶胞后两层势根本不在同一组平面上，"相减"会得到一个
    看起来正常、实际上毫无意义的数。真实踩坑点是"带电/参考两次算用了不同
    的 NGXF"，所以这里直接拒绝，而不是插值掩盖。

    窗口必须是 ``0 ≤ start < end ≤ 1`` 且至少覆盖一个平面中心；否则抛
    :class:`LocpotFormatError`（空窗口最容易在 ``(0.0, 0.0)`` 这种笔误里出现）。

    ``dataset`` 指定用哪一份数据集对齐（默认第一份）；两边的数据集份数必须
    相同（磁性 vs 非磁性不能直接相减），否则抛 ``LocpotFormatError``。
    """
    if axis not in (0, 1, 2):
        raise LocpotFormatError(f"axis 必须是 0/1/2（分别对应 a/b/c），实际是 {axis}")

    if defect.n_datasets != reference.n_datasets:
        raise LocpotFormatError(
            "带电/参考 LOCPOT 的数据集份数不一致（"
            f"{defect.n_datasets} vs {reference.n_datasets}）：磁性（ISPIN=2/非共线）"
            "与非磁性作业的势不能直接相减；请用同一套自旋设置重算，或用 dataset= "
            "选择同一份通道"
        )
    defect_dataset = defect.dataset(dataset)
    reference_dataset = reference.dataset(dataset)
    if (
        defect_dataset.grid != reference_dataset.grid
        or defect_dataset.fine_grid != reference_dataset.fine_grid
    ):
        raise LocpotFormatError(
            "带电/参考超胞必须同一网格："
            f"defect 粗网格={defect_dataset.grid}、细网格={defect_dataset.fine_grid}；"
            f"reference 粗网格={reference_dataset.grid}、细网格={reference_dataset.fine_grid}。"
            "换过 k 网格或 NGXF 后两份 LOCPOT 的平面平均无法逐平面对齐，"
            "请用同一套 INCAR/KPOINTS/NGXF 重算后再对齐"
        )
    if defect.n_atoms != reference.n_atoms:
        raise LocpotFormatError(
            f"带电/参考超胞的原子数不一致（{defect.n_atoms} vs "
            f"{reference.n_atoms}）；势能对齐要求同一超胞、只改变电荷态"
        )
    if not _lattices_close(defect.lattice, reference.lattice):
        raise LocpotFormatError(
            "带电/参考超胞的晶格不一致；请先确认两次计算用的是同一个（未弛豫或"
            "同样弛豫后的）晶胞，否则平面平均势不能逐平面对齐"
        )

    if len(window) != 2:
        raise LocpotFormatError(f"window 必须是 (start, end) 两个分数，实际是 {window!r}")
    start, end = float(window[0]), float(window[1])
    if not (0.0 <= start < end <= 1.0):
        raise LocpotFormatError(
            f"对齐窗口 {window!r} 越界或为空：需要 0 ≤ start < end ≤ 1 的"
            f"分数坐标区间（沿 axis={axis}）"
        )

    defect_avg = planar_average(defect, axis=axis, dataset=dataset)
    reference_avg = planar_average(reference, axis=axis, dataset=dataset)
    n_planes = len(defect_avg.positions)
    indices = [index for index in range(n_planes) if start <= (index + 0.5) / n_planes <= end]
    if not indices:
        raise LocpotFormatError(
            f"对齐窗口 {window!r} 内没有平面：沿 axis={axis} 共有 {n_planes} 个"
            f"平面中心，从 {(0.5 / n_planes):.6f} 到 "
            f"{((n_planes - 0.5) / n_planes):.6f}（分数坐标）；"
            "请把窗口移到至少覆盖一个平面中心的区间"
        )

    differences = [defect_avg.values[index] - reference_avg.values[index] for index in indices]
    delta_v = math.fsum(differences) / len(differences)
    defect_mean = math.fsum(defect_avg.values[index] for index in indices) / len(indices)
    reference_mean = math.fsum(reference_avg.values[index] for index in indices) / len(indices)
    spread = max(differences) - min(differences)
    return PotentialAlignment(
        delta_v_ev=delta_v,
        window=(start, end),
        defect_mean_ev=defect_mean,
        reference_mean_ev=reference_mean,
        spread_ev=spread,
        positions_ev=tuple(
            (defect_avg.positions[index], difference)
            for index, difference in zip(indices, differences, strict=True)
        ),
    )


# ---------------------------------------------------------------------------
# 实现细节
# ---------------------------------------------------------------------------


def _next_line(lines: Sequence[str], cursor: int, what: str) -> tuple[int, str]:
    """跳过空行取下一行；返回 ``(下一行下标, 该行原文)``。"""
    while cursor < len(lines) and not lines[cursor].strip():
        cursor += 1
    if cursor >= len(lines):
        raise LocpotFormatError(f"读取{what}时文件已结束（LOCPOT 可能被截断）；请检查文件完整性")
    return cursor + 1, lines[cursor]


def _to_float(token: str, what: str) -> float:
    """``float()`` 兜住 ``E``/``D`` 指数；失败或非有限值抛领域异常。"""
    try:
        value = float(token.replace("D", "E").replace("d", "e"))
    except (TypeError, ValueError) as exc:
        raise LocpotFormatError(f"{what}不是浮点数：{token!r}") from exc
    if not math.isfinite(value):
        raise LocpotFormatError(f"{what}不是有限浮点数：{token!r}")
    return value


def _to_int(token: str, what: str) -> int:
    try:
        return int(token)
    except (TypeError, ValueError) as exc:
        raise LocpotFormatError(f"{what}不是整数：{token!r}") from exc


def _grid_or_none(tokens: Sequence[str]) -> tuple[int, int, int] | None:
    """三个 token 全是正整数时返回网格；否则 ``None``（用于"尝试细网格行"）。"""
    if len(tokens) < 3:
        return None
    values: list[int] = []
    for token in tokens[:3]:
        try:
            value = int(token)
        except ValueError:
            return None
        if value <= 0:
            return None
        values.append(value)
    return (values[0], values[1], values[2])


def _float_tokens(tokens: Sequence[str]) -> list[float] | None:
    """整段 token 全是有限浮点数时返回数组，否则 ``None``（只用于候选布局剪枝）。"""
    values: list[float] = []
    for token in tokens:
        try:
            value = float(token.replace("D", "E").replace("d", "e"))
        except ValueError:
            return None
        if not math.isfinite(value):
            return None
        values.append(value)
    return values


def _dataset_headers(
    tokens: Sequence[str], position: int
) -> list[tuple[tuple[int, int, int], tuple[int, int, int] | None, int]]:
    """``position`` 处一个数据集网格头的候选：``(grid, fine_grid, 数据起点)``。

    单行网格（真实 VASP 6.x 的 LOCPOT：那一行就是实际数据网格）排在双行网格
    之前；双行网格是旧版本/后处理工具的兼容布局。两种都先列出，由是否为
    "完整消费"决定谁成立。
    """
    grid = _grid_or_none(tokens[position : position + 3])
    if grid is None:
        return []
    candidates: list[tuple[tuple[int, int, int], tuple[int, int, int] | None, int]] = [
        (grid, None, position + 3)
    ]
    fine = _grid_or_none(tokens[position + 3 : position + 6])
    if fine is not None:
        candidates.append((grid, fine, position + 6))
    return candidates


def _next_grid_start(tokens: Sequence[str], position: int) -> tuple[int | None, str | None]:
    """从 ``position`` 起跳过纯数值段（初始自旋密度/重复坐标块），找下一个网格头。

    返回 ``(网格头的 token 下标, 失败原因)``：找到返回 ``(j, None)``；碰到非数值
    token 返回 ``(None, "..."）``；走到文件尾返回 ``(None, None)``。
    判据是"连续三个不带小数点的正整数"——VASP 的数据/占据数一律写指数形式，
    不会误判；这条与 CHGCAR 的块分隔判据同源。
    """
    cursor = position
    while cursor < len(tokens):
        if _grid_or_none(tokens[cursor : cursor + 3]) is not None:
            return cursor, None
        if _float_tokens(tokens[cursor : cursor + 1]) is None:
            return None, f"第 {cursor + 1} 个数（{tokens[cursor]!r}）不是数值，也不是网格头"
        cursor += 1
    return None, None


def _enumerate_layouts(
    tokens: Sequence[str],
) -> list[tuple[list[tuple[tuple[int, int, int], tuple[int, int, int] | None, list[float]]], int]]:
    """枚举所有"把 token 流完整解释成 1/2/4 份数据集"的布局。

    每份数据集 = 网格头（可带第二行）+ 恰好 ``N`` 个势能值；数据集之间允许
    纯数值段（逐离子初始自旋密度/重复坐标块）。返回
    ``[(数据集列表, 尾部数值个数), ...]``，按 DFS 顺序（单行网格优先）。
    """
    results: list[
        tuple[list[tuple[tuple[int, int, int], tuple[int, int, int] | None, list[float]]], int]
    ] = []
    stack: list[tuple[tuple[int, int, int], tuple[int, int, int] | None, list[float]]] = []

    def visit(position: int) -> None:
        if len(results) >= 16:
            return
        for grid, fine_grid, data_start in _dataset_headers(tokens, position):
            size = fine_grid if fine_grid is not None else grid
            expected = size[0] * size[1] * size[2]
            end = data_start + expected
            if end > len(tokens):
                continue
            values = _float_tokens(tokens[data_start:end])
            if values is None:
                continue
            stack.append((grid, fine_grid, values))
            if end == len(tokens):
                results.append((list(stack), 0))
            else:
                next_start, reason = _next_grid_start(tokens, end)
                if next_start is not None:
                    visit(next_start)
                elif reason is None:
                    tail = _float_tokens(tokens[end:])
                    if tail is not None:
                        results.append((list(stack), len(tail)))
            stack.pop()

    visit(0)
    return results


def _layout_failure_message(tokens: Sequence[str]) -> str:
    """构造"没有任何布局能完整解释"的可执行报错（保留两个期望数）。"""
    grid = _grid_or_none(tokens[:3])
    assert grid is not None  # parse_locpot 已在调用前校验
    coarse_expected = grid[0] * grid[1] * grid[2]
    head = (
        f"读到 {len(tokens)} 个数字：按单行网格解释有 {len(tokens) - 3} 个"
        f"势能值，期望 {coarse_expected}（{grid[0]}×{grid[1]}×{grid[2]}）"
    )
    fine = _grid_or_none(tokens[3:6])
    if fine is not None:
        fine_expected = fine[0] * fine[1] * fine[2]
        tail = (
            f"；按两行网格解释有 {len(tokens) - 6} 个势能值，期望 {fine_expected}"
            f"（{fine[0]}×{fine[1]}×{fine[2]}）。两种布局都对不上，"
            "文件可能被截断或网格头损坏"
        )
    else:
        tail = (
            "；文件中也没有可识别的第二行网格（NGXF/NGYF/NGZF）。"
            "两种布局都对不上，文件可能被截断或网格头损坏"
        )
    return (
        head + tail + "；注意多数据集 LOCPOT（ISPIN=2 两份 / 非共线四份）要求每一份的数据个数"
        "都精确匹配，中间允许夹纯数值的逐离子初始自旋密度段"
    )


def _vector_length(vector: tuple[float, float, float]) -> float:
    return math.sqrt(vector[0] ** 2 + vector[1] ** 2 + vector[2] ** 2)


def _lattices_close(
    left: tuple[tuple[float, float, float], ...],
    right: tuple[tuple[float, float, float], ...],
    *,
    tolerance: float = 1e-6,
) -> bool:
    return all(
        abs(a - b) <= tolerance
        for row_left, row_right in zip(left, right, strict=True)
        for a, b in zip(row_left, row_right, strict=True)
    )
