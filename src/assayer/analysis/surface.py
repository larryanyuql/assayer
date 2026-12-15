"""功函数、差分电荷与 COHP 的物理计算（设计文档 §5「表面/界面」，P3-09）。

本模块只依赖 ``models/``（import 契约）。所以它**不接收** ``engines`` 里的
``LocpotData``/``SpinDensityMap``，只接收纯数组——引擎读格式，分析算物理。

## 三个容易算错的地方，决定了这里的实现方式

1. **真空段是环形的**。板层在一个周期胞里，上下两侧的真空是**同一段**
   跨越 ``z=0``/``z=L`` 的连续区间。按线性数组找"平台"会把它切成两半，
   每半都不到 10 Å 而被判"真空太薄"——这是纯粹的表示错误，不是物理。
   这里的游程检测在**环形**下标上做（:func:`vacuum_gaps`）。
2. **判平坦要看段内起伏，不能只看逐层差分**。缓慢倾斜（每层 5 meV，跨
   16 Å 就是 0.08 eV）会骗过"相邻平面差 < 阈值"的判据。所以每段都算
   ``roughness_ev``（max−min）与斜率，平坦与否由起伏决定。
3. **差分电荷的网格必须一致**。三项的 FFT 网格由晶胞与 ENCUT 决定，看起来
   自动一致，但换过 PREC/ADDGRID/NGXF 的作业网格会差一格——差一格时逐点
   相减的积分不再守恒（:func:`charge_difference` 的 ``total_electrons`` 就是
   这道自检；超过 :data:`~assayer.models.surface.CHARGE_CONSERVATION_TOLERANCE`
   直接拒绝，不给"看起来像电荷转移"的噪声）。

坐标约定：沿轴方向一律用**笛卡尔**坐标（Å），平面标在其中心——
与 :mod:`assayer.engines.vasp.locpot` 的平面平均一致（标在节点上会让平台整体偏半格）。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from assayer.models.surface import (
    CHARGE_CONSERVATION_TOLERANCE,
    CHARGE_TRANSFER_TOLERANCE,
    COHP_ANTIBONDING_LIMIT,
    MIN_VACUUM_THICKNESS,
    VACUUM_PLATEAU_ROUGHNESS_LIMIT,
    VACUUM_SIDE_STEP_LIMIT,
    WORK_FUNCTION_SIDE_SPREAD_LIMIT,
    ChargeDifference,
    ChargeLayer,
    CohpAnalysis,
    CohpBond,
    CohpBondSummary,
    SurfaceFormatError,
    VacuumGap,
    WorkFunction,
    WorkFunctionResult,
)

__all__ = [
    "charge_difference",
    "cohp_summary",
    "conservation_refusal",
    "layer_boundaries",
    "plane_levels",
    "transfer_highlights",
    "vacuum_gap",
    "vacuum_level",
    "work_function",
]


# --------------------------------------------------------------------------- 环形游程


def _circular_runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """环形布尔数组上的连续 ``True`` 段，返回半开区间 ``[start, end)``（可能跨 0）。

    跨边界的段用"起点大于终点"的区间表示（例如 ``(58, 3)`` 表示 58…n-1 与 0…2）。
    全 ``True`` 时返回 ``(0, n)``；全 ``False`` 返回空表。
    """
    size = int(flags.size)
    if size == 0:
        return []
    if bool(flags.all()):
        return [(0, size)]
    if not bool(flags.any()):
        return []
    # 从一个"翻转点"起始，这样跨边界的段不会被切成两段
    start = int(np.argmin(flags))  # 第一个 False 的位置
    order = np.roll(np.arange(size), -start)
    rolled = flags[order]
    runs: list[tuple[int, int]] = []
    index = 0
    while index < size:
        if not rolled[index]:
            index += 1
            continue
        end = index
        while end < size and rolled[end]:
            end += 1
        first = int(order[index])
        last = int(order[end - 1])
        runs.append((first, (last + 1) % size if last + 1 != size else size))
        index = end
    return runs


def _segment_positions(run: tuple[int, int], size: int) -> np.ndarray:
    """把 ``[start, end)`` 段展开成环形下标数组（跨边界时自动接上 0…）。"""
    start, end = run
    if start < end:
        return np.arange(start, end)
    return np.concatenate([np.arange(start, size), np.arange(0, end)])


# --------------------------------------------------------------------------- 真空与功函数


def plane_levels(
    positions: Sequence[float], values: Sequence[float], *, axis_length: float
) -> tuple[np.ndarray, np.ndarray]:
    """校验并规范化平面平均数据（长度一致、升序、间距均匀）。"""
    z = np.asarray(positions, dtype=float)
    v = np.asarray(values, dtype=float)
    if z.size != v.size:
        raise SurfaceFormatError(f"平面坐标 {z.size} 个与势值 {v.size} 个对不上")
    if z.size < 3:
        raise SurfaceFormatError("平面平均至少要有 3 层才谈得上'真空'")
    if axis_length <= 0:
        raise SurfaceFormatError(f"轴向长度必须为正，得到 {axis_length}")
    if np.any(np.diff(z) <= 0):
        raise SurfaceFormatError("平面坐标必须严格升序（按轴向格点顺序给）")
    return z, v


def vacuum_gap(coords: Sequence[float], *, axis_length: float) -> tuple[float, float, float, int]:
    """由原子坐标定真空段：返回 ``(起点, 终点, 宽度, 跨边界次数)``（环形）。

    真空 = 沿轴最大的**无原子**空档。板层上下两侧的真空在周期胞里是同一段
    （跨越 ``z=0``/``z=L`` 的连续区间），所以这里在环形坐标上找最大值；
    返回值时 ``起点 > 终点`` 表示跨了边界——按线性数组切会把它切成两半，
    两半都不够厚，于是"真空太薄"这种假结论就出来了。
    """
    values = np.sort(np.asarray(coords, dtype=float) % axis_length)
    if values.size == 0:
        return (0.0, axis_length, float(axis_length), 0)
    spans = np.diff(np.concatenate([values, [values[0] + axis_length]]))
    index = int(np.argmax(spans))
    width = float(spans[index])
    start = float(values[index])
    end = float((start + width) % axis_length)
    return (start, end, width, 0 if index < values.size - 1 else 1)


def vacuum_level(
    positions: Sequence[float],
    values: Sequence[float],
    *,
    start_ang: float,
    end_ang: float,
    axis_length: float,
    sample_width: float | None = None,
) -> VacuumGap:
    """在一段真空里取 E_vac：**取真空中央**的一段平均（默认 ``min(25%, 4 Å)``）。

    为什么取中央：总势在真空里的收敛尾巴很长（实测 Al(111) 要 7 Å 才平，
    靠近表面 100 meV/Å 以上）。整段平均会把尾巴算进去，实测会让功函数低
    0.06–0.10 eV 且随真空厚度漂。取中央后 4/6/8 层与 30 Å 真空四个算例
    给出 3.97–4.01 eV（极差 0.03 eV），这就是这套做法的精度。

    取样段的**前后两半**各自留一个平均电平（``half_low_ev``/``half_high_ev``）：
    没有偶极电场时它们应当一致；有电场时它们是"两侧的真空能级"。
    宏观台阶用 ``斜率 × 真空厚度`` 估（不是两端差——两端贴着最外层原子，
    那里是尾巴最陡的地方，实测两端差能到 2 eV，全是尾巴）。
    """
    z, v = plane_levels(positions, values, axis_length=axis_length)
    step = float(z[1] - z[0])
    width = (end_ang - start_ang) % axis_length
    if width <= 0:
        width = float(axis_length)
    if sample_width is None:
        sample_width = float(min(max(0.25 * width, 1.0), 4.0))
    if sample_width >= width:
        raise SurfaceFormatError(f"取样宽度 {sample_width:.2f} Å 不小于真空段 {width:.2f} Å")
    center = float((start_ang + width / 2) % axis_length)

    def _indices(low: float, high: float) -> np.ndarray:
        mask = (z >= low) & (z <= high) if high > low else (z >= low) | (z <= high)
        return np.where(mask)[0]

    sample = _indices(
        (center - sample_width / 2) % axis_length, (center + sample_width / 2) % axis_length
    )
    if sample.size < 2:
        raise SurfaceFormatError(
            f"真空段 [{start_ang:.2f},{end_ang:.2f}] 中央只落到 {sample.size} 个平面"
        )
    window = v[sample]
    middle = sample.size // 2
    half_low = float(window[:middle].mean()) if middle else float(window[0])
    half_high = float(window[middle:].mean()) if middle < sample.size else float(window[-1])
    local = np.arange(sample.size, dtype=float) * step
    slope = float(np.polyfit(local, window, 1)[0]) if sample.size >= 3 else 0.0
    return VacuumGap(
        start_ang=start_ang,
        end_ang=end_ang,
        width_ang=width,
        window_start_ang=float((center - sample_width / 2) % axis_length),
        window_end_ang=float((center + sample_width / 2) % axis_length),
        window_width_ang=float(sample_width),
        mean_ev=float(window.mean()),
        roughness_ev=float(window.max() - window.min()),
        slope_ev_per_ang=slope,
        half_low_ev=half_low,
        half_high_ev=half_high,
        crossings=0 if end_ang > start_ang else 1,
    )


def work_function(
    gap: VacuumGap,
    fermi_ev: float,
    *,
    roughness_limit: float = VACUUM_PLATEAU_ROUGHNESS_LIMIT,
    side_spread_limit: float = WORK_FUNCTION_SIDE_SPREAD_LIMIT,
) -> WorkFunctionResult:
    """由一段真空与费米能级判功函数（``W = E_vac − E_F``）。

    三个判据，各自带拒绝理由：

    * 真空厚度 < :data:`MIN_VACUUM_THICKNESS` ⇒ 拒绝（周期镜像污染）；
    * 取样段的宏观台阶（斜率 × 真空厚度）> :data:`VACUUM_SIDE_STEP_LIMIT` ⇒
      真空里还有电场，功函数取决于在真空哪一头取 E_vac；
    * 取样段起伏 > ``roughness_limit`` ⇒ 仍给数，但注明有效位数。
    """
    refusals: list[str] = []
    notes: list[str] = []
    step = gap.slope_ev_per_ang * gap.width_ang
    if gap.width_ang < MIN_VACUUM_THICKNESS:
        refusals.append(
            f"几何真空层只有 {gap.width_ang:.1f} Å（门限 {MIN_VACUUM_THICKNESS:g} Å）："
            "真空能级会被周期镜像污染，先补真空层再谈功函数"
        )
    if abs(step) > VACUUM_SIDE_STEP_LIMIT:
        refusals.append(
            f"真空里的宏观台阶 {step:+.3f} eV（斜率 {gap.slope_ev_per_ang * 1000:+.1f} meV/Å "
            f"× {gap.width_ang:.1f} Å，门限 {VACUUM_SIDE_STEP_LIMIT:.2f} eV）："
            "板层不对称且偶极没修正（LDIPOL=.TRUE. / IDIPOL=3）时真空能级没有唯一值"
        )
        notes.append(
            f"取样段平均给出的 W = {gap.mean_ev - fermi_ev:.3f} eV 仅作对照："
            "真空倾斜时单个位置的电平不可信，但中央平均值通常仍与平坦时一致"
        )
        points = tuple(
            WorkFunction(
                label=f"真空段 {suffix}",
                vacuum_ev=level,
                fermi_ev=fermi_ev,
                value_ev=level - fermi_ev,
                gap_width_ang=gap.width_ang,
                gap_roughness_ev=gap.roughness_ev,
            )
            for suffix, level in (
                ("起点侧", gap.half_low_ev),
                ("终点侧", gap.half_high_ev),
            )
        )
    else:
        points = (
            WorkFunction(
                label="真空段中央",
                vacuum_ev=gap.mean_ev,
                fermi_ev=fermi_ev,
                value_ev=gap.mean_ev - fermi_ev,
                gap_width_ang=gap.width_ang,
                gap_roughness_ev=gap.roughness_ev,
            ),
        )
    if gap.roughness_ev > roughness_limit:
        notes.append(
            f"取样段内起伏 {gap.roughness_ev * 1000:.0f} meV（> {roughness_limit * 1000:.0f} meV）："
            "E_vac 的有效位数只到这个量级（真空里的势本就带着波纹）"
        )
    notes.append(
        f"取样段 {gap.window_width_ang:.1f} Å，取在 {gap.width_ang:.1f} Å 真空的中央："
        "总势的收敛尾巴（实测约 7 Å）已经被让开"
    )
    values = [point.value_ev for point in points]
    spread = float(max(values) - min(values)) if len(values) > 1 else 0.0
    if spread > side_spread_limit and len(points) > 1:
        refusals.append(
            f"两侧功函数差 {spread:.3f} eV（门限 {side_spread_limit:.2f} eV）："
            "不对称板层本来就该两侧不同，比较时必须说清楚在哪一侧"
        )
    return WorkFunctionResult(
        fermi_ev=fermi_ev,
        vacuum_gaps=(gap,),
        work_functions=points,
        spread_ev=spread,
        flat=gap.flat and gap.width_ang >= MIN_VACUUM_THICKNESS,
        refusals=tuple(refusals),
        notes=tuple(notes),
    )


# --------------------------------------------------------------------------- 差分电荷


def _along_last_axis(array: np.ndarray, axis: int) -> np.ndarray:
    """把指定轴挪到最后（后面所有"平面"运算都按最后一轴做）。"""
    if axis < 0 or axis > 2:
        raise SurfaceFormatError(f"轴只能是 0/1/2，得到 {axis}")
    return np.moveaxis(np.asarray(array, dtype=float), axis, -1)


def layer_boundaries(
    coords: Sequence[float], *, axis_length: float, tolerance: float = 0.30
) -> tuple[float, ...]:
    """把原子沿轴的坐标分成"原子层"，返回层间分界坐标（含 ``0`` 与 ``axis_length``）。

    分界取相邻两层坐标的**中点**：这样每一层的积分区间恰好覆盖到层间空隙的一半，
    吸附质层与板层顶层之间也就有了一个不含原子的分隔面。
    ``tolerance`` 是"同一层"的判定宽度（Å）——弛豫后的板层会有 0.1–0.2 Å 的起伏，
    按精确坐标分组会得到一堆"层"其实只有 1 层。
    """
    values = np.sort(np.asarray(coords, dtype=float))
    if values.size == 0:
        return (0.0, axis_length)
    levels: list[list[float]] = [[float(values[0])]]
    for value in values[1:]:
        if float(value) - levels[-1][-1] <= tolerance:
            levels[-1].append(float(value))
        else:
            levels.append([float(value)])
    centers = [float(np.mean(level)) for level in levels]
    boundaries = [0.0]
    boundaries.extend(
        (centers[index] + centers[index + 1]) / 2 for index in range(len(centers) - 1)
    )
    boundaries.append(axis_length)
    return tuple(boundaries)


def charge_difference(
    total: np.ndarray,
    slab: np.ndarray,
    fragment: np.ndarray,
    *,
    cell: Sequence[Sequence[float]],
    axis: int = 2,
    boundaries: Sequence[float] | None = None,
    labels: Sequence[str] | None = None,
) -> ChargeDifference:
    """``Δρ = ρ(板层+吸附质) − ρ(板层) − ρ(吸附质)``，并给出积分、偶极与逐层电荷。

    三个数组的单位是"每网格点的电子数"（VASP CHGCAR 的原样，见
    :mod:`assayer.engines.vasp.chgcar`），所以积分就是求和、不用乘体积元；
    换成 e/Å³ 时才除以胞体积。

    **网格不同就直接抛错**，不做插值：插值出来的"差分电荷"是插值误差的差分，
    比噪声还难解释。三项的网格必须由同一次晶胞+ENCUT 得到。
    """
    arrays = [np.asarray(item, dtype=float) for item in (total, slab, fragment)]
    shapes = {array.shape for array in arrays}
    if len(shapes) != 1:
        raise SurfaceFormatError(
            f"三项的网格不一致：{sorted(shapes)}——差分电荷要求同一个 FFT 网格，"
            "不能插值（插值误差会被当成电荷转移）"
        )
    grid_array = arrays[0]
    if grid_array.ndim != 3:
        raise SurfaceFormatError(f"电荷密度应是三维网格，收到 {grid_array.shape}")
    cell_array = np.asarray(cell, dtype=float)
    if cell_array.shape != (3, 3):
        raise SurfaceFormatError(f"晶胞应是 3×3，得到 {cell_array.shape}")
    volume = float(abs(np.linalg.det(cell_array)))
    if volume <= 0:
        raise SurfaceFormatError("晶胞体积不为正：晶格矢量共面了")

    # 单位守卫：每格电子数的阵列均值是 ρ·dV（1e-4–1e-1 量级）；CHGCAR 原值（ρ·V）
    # 的均值正好是 NELECT（几十到几百）。两者差 3 个数量级，门限放在 2.0 上。
    means = [float(abs(array.mean())) for array in arrays]
    if max(means) > 2.0:
        raise SurfaceFormatError(
            f"输入的量级不对（三项的平均值 {means}，都应当 << 1）："
            "这看起来是 CHGCAR 的原值（ρ·V），先除以网格点数换成'每格电子数'"
            "（engines/vasp/chgcar.py 的 electrons_per_point）"
        )
    delta = arrays[0] - arrays[1] - arrays[2]
    total_electrons = float(delta.sum())
    density = delta * (delta.size / volume)

    planar_delta = _along_last_axis(delta, axis)
    planar_density = _along_last_axis(density, axis)
    n_planes = planar_delta.shape[-1]
    axis_length = float(np.linalg.norm(cell_array[axis]))
    step = axis_length / n_planes
    plane_electrons = planar_delta.sum(axis=(0, 1))
    # 剖面单位 e/Å：∫ profile dz = 总电子数
    profile = plane_electrons / step
    centers = (np.arange(n_planes, dtype=float) + 0.5) * step

    # 偶极矩沿轴：∫ z Δρ dV。z 取平面中心（与平面平均同一约定）。
    dipole = float(np.dot(plane_electrons, centers))

    layers: list[ChargeLayer] = []
    if boundaries is not None:
        edges = np.asarray(sorted(float(value) for value in boundaries), dtype=float)
        if np.any(np.diff(edges) <= 0):
            raise SurfaceFormatError("层分界必须严格升序")
        for index in range(edges.size - 1):
            mask = (centers >= edges[index]) & (centers < edges[index + 1])
            if not bool(mask.any()):
                continue
            name = (
                labels[index]
                if labels is not None and index < len(labels)
                else f"{edges[index]:.2f}–{edges[index + 1]:.2f} Å"
            )
            layers.append(
                ChargeLayer(
                    label=name,
                    z_start_ang=float(edges[index]),
                    z_end_ang=float(edges[index + 1]),
                    delta_electrons=float(plane_electrons[mask].sum()),
                )
            )

    return ChargeDifference(
        grid=(grid_array.shape[0], grid_array.shape[1], grid_array.shape[2]),
        cell_volume=volume,
        total_electrons=total_electrons,
        dipole_e_ang=dipole,
        max_accumulation=float(planar_density.max()),
        max_depletion=float(planar_density.min()),
        profile=tuple((float(z), float(value)) for z, value in zip(centers, profile, strict=True)),
        layers=tuple(layers),
        density=np.moveaxis(planar_density, -1, axis),
    )


def transfer_highlights(
    result: ChargeDifference,
) -> tuple[list[ChargeLayer], list[ChargeLayer]]:
    """逐层电荷里"真的转移了"的得电子层与失电子层（按门限筛）。"""
    gained = [layer for layer in result.layers if layer.delta_electrons > CHARGE_TRANSFER_TOLERANCE]
    lost = [layer for layer in result.layers if layer.delta_electrons < -CHARGE_TRANSFER_TOLERANCE]
    return gained, lost


def conservation_refusal(result: ChargeDifference) -> str | None:
    """电子数不守恒时给出拒绝理由（说明三项不同源）。"""
    if result.conserved:
        return None
    return (
        f"差分电荷的积分是 {result.total_electrons:+.4f} e（应为 0，容差 "
        f"{CHARGE_CONSERVATION_TOLERANCE:.2f} e）：三项的网格/晶胞/占据不一致，"
        "这个差分不是电荷转移"
    )


# --------------------------------------------------------------------------- COHP


def cohp_summary(
    bonds: Sequence[CohpBond],
    energies: Sequence[float],
    fermi_ev: float,
    *,
    antibonding_limit: float = COHP_ANTIBONDING_LIMIT,
) -> CohpAnalysis:
    """把 COHP 曲线折成结论：费米能级处的 ICOHP、成键/反键分解、反键态告警。

    曲线的读法是 **−COHP**：成键为正、反键为负。所以
    "费米能级以下还有反键态" = 存在 ``E ≤ E_F`` 且 ``−COHP < −limit`` 的点。
    ``bonding``/``antibonding`` 分别是费米能级以下正/负部分的积分（反键取负值）。
    """
    energy = np.asarray(energies, dtype=float)
    if energy.ndim != 1 or energy.size < 2:
        raise SurfaceFormatError("COHP 至少要两个能量点")
    if np.any(np.diff(energy) <= 0):
        raise SurfaceFormatError("COHP 的能量必须严格升序")
    below = energy <= fermi_ev
    if not bool(below.any()):
        raise SurfaceFormatError(
            f"费米能级 {fermi_ev:.3f} eV 低于所有能量点（{energy.min():.3f}）：E_F 给错了"
        )

    summaries: list[CohpBondSummary] = []
    notes: list[str] = []
    refusals: list[str] = []
    for bond in bonds:
        curve = np.asarray(bond.total_cohp, dtype=float)
        integral = np.asarray(bond.total_icohp, dtype=float)
        if curve.size != energy.size:
            raise SurfaceFormatError(
                f"{bond.label}：COHP 曲线 {curve.size} 点与能量 {energy.size} 点对不上"
            )
        icohp_at_fermi = float(np.interp(fermi_ev, energy, integral))
        positive = np.clip(curve, 0.0, None)
        negative = np.clip(curve, None, 0.0)
        bonding = float(np.trapezoid(positive[below], energy[below]))
        antibonding = float(np.trapezoid(negative[below], energy[below]))
        # 积分曲线的末值应当与费米能级处的插值一致（同一份数据的两个视角）
        end = float(integral[below][-1])
        if abs(end - icohp_at_fermi) > max(0.05, 0.05 * abs(end)):
            notes.append(
                f"{bond.label}：ICOHP 曲线末值与 E_F 处插值差 {end - icohp_at_fermi:+.3f}"
                "（能量网格没覆盖到 E_F 时会这样，必要时加密网格）"
            )
        antibonding_below = bool(np.any(curve[below] < -antibonding_limit))
        if antibonding_below:
            notes.append(
                f"{bond.label}：费米能级以下有反键态（−COHP 最低 "
                f"{float(curve[below].min()):+.3f} eV⁻¹）——费米能级以下的占据态里混着"
                "这条键的反键部分"
            )
        summaries.append(
            CohpBondSummary(
                label=bond.label,
                length_ang=bond.length_ang,
                sites=bond.sites,
                icohp_at_fermi=icohp_at_fermi,
                bonding=bonding,
                antibonding=antibonding,
                antibonding_below_fermi=antibonding_below,
            )
        )
    if not summaries:
        refusals.append("COHPCAR 里没有解析到任何键（只有平均值列？）")
    return CohpAnalysis(
        efermi=fermi_ev,
        energies=tuple(float(value) for value in energy),
        bonds=tuple(bonds),
        summaries=tuple(summaries),
        refusals=tuple(refusals),
        notes=tuple(notes),
    )
