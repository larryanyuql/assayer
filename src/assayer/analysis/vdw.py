"""vdW 主导体系的分析：分层/层间距、E(d) 拟合、自洽判据、异质结拼接。

四件事，各自的"不肯做"写在函数文档里。要点：

* **分层靠几何，不靠化学式**：先按沿轴坐标把原子聚成"面"（容差 0.30 Å），再把
  相邻面按间隙并成"层"（间隙 ≤ 2.0 Å 算层内）。分界处落在模糊带（±10%）时
  :class:`~assayer.models.vdw.LayeredStack` 置 ``ambiguous``，而不是硬分。
* **层间距给两种口径**：层心距与层间最近原子距离。石墨两者都 3.354 Å（单原子面），
  MoS2 是 6.15 Å（层心）对 3.0 Å（S–S 间隙）——只报一个必然有人读错。
* **E(d) 拟合要有渐近线**：分开算的单点能量零点任意，Morse 形式必须带一个常数项，
  否则"D"会去吸收零点差，拟合出的结合能是假的。
* **异质结只做无转角的对角共格匹配**：认不出、或需要的应变超过门限就拒绝，
  并列出候选倍数的失配率——旋转/斜切匹配不在本函数的能力范围内。
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from assayer.models.vdw import (
    D3_GGA_METHODS,
    DFTD4_IVDW,
    LAYER_GAP_AMBIGUITY,
    LAYER_GAP_DEFAULT,
    NONLOCAL_VARIANTS,
    PLANE_TOLERANCE,
    SCHEMES,
    SPACING_SPREAD_LIMIT,
    BindingEnergy,
    ConsistencyIssue,
    DispersionScheme,
    EquilibriumFit,
    HeterostructureMatch,
    HeterostructureResult,
    InterlayerSpacing,
    Layer,
    LayeredStack,
    ScanPoint,
    VdwConsistency,
    VdwFormatError,
    VdwSetting,
)

# --------------------------------------------------------------------------- 几何


def _heights(lattice: np.ndarray, frac_coords: np.ndarray, axis: int) -> list[float]:
    """沿轴的笛卡尔坐标：``frac · lattice[:, axis]``（与 surface 模块同一口径）。"""
    matrix = np.asarray(lattice, dtype=float)
    frac = np.asarray(frac_coords, dtype=float)
    return [float(value) for value in frac @ matrix[:, axis]]


def _planar_groups(heights: list[float], tolerance: float) -> list[list[int]]:
    """按高度把原子聚成面（同面内相邻原子 |Δ| ≤ tolerance）。"""
    order = sorted(range(len(heights)), key=lambda index: heights[index])
    groups: list[list[int]] = [[order[0]]]
    for position in order[1:]:
        if abs(heights[position] - heights[groups[-1][-1]]) <= tolerance:
            groups[-1].append(position)
        else:
            groups.append([position])
    return groups


def _composition(symbols: list[str]) -> str:
    counts: dict[str, int] = {}
    for symbol in symbols:
        counts[symbol] = counts.get(symbol, 0) + 1
    return "".join(f"{key}{counts[key]}" for key in sorted(counts))


def layered_stack(
    lattice: Any,
    frac_coords: Any,
    symbols: list[str],
    *,
    axis: int = 2,
    layer_gap: float = LAYER_GAP_DEFAULT,
    plane_tolerance: float = PLANE_TOLERANCE,
) -> LayeredStack:
    """沿 ``axis`` 分层并算层间距。

    ``layer_gap`` 是"层内面间距"的上限：相邻面间隙超过它就算换了一层。
    分层结果对真空段不敏感（真空里没有原子），但对层内面间距接近该阈值的材料
    （层间氢键、插层）敏感——所以模糊带要报出来。
    """
    matrix = np.asarray(lattice, dtype=float)
    coords = np.asarray(frac_coords, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise VdwFormatError(f"分数坐标应是 (n, 3)，收到 {coords.shape}")
    if len(coords) == 0:
        raise VdwFormatError("结构里没有原子")
    if len(symbols) != len(coords):
        raise VdwFormatError(f"元素数 {len(symbols)} 与坐标数 {len(coords)} 不一致")

    period = float(np.linalg.norm(matrix[axis]))
    heights = _heights(matrix, coords, axis)
    plane_groups = _planar_groups(heights, plane_tolerance)

    # 面 → 层：间隙 > layer_gap 处断开
    layer_plane_groups: list[list[list[int]]] = [[plane_groups[0]]]
    ambiguous = False
    for previous, current in itertools.pairwise(plane_groups):
        gap = heights[current[0]] - heights[previous[0]]
        if abs(gap - layer_gap) <= layer_gap * LAYER_GAP_AMBIGUITY:
            ambiguous = True
        if gap > layer_gap:
            layer_plane_groups.append([current])
        else:
            layer_plane_groups[-1].append(current)

    layers: list[Layer] = []
    layer_atoms: list[list[int]] = []
    for position, group in enumerate(layer_plane_groups):
        atoms = [index for plane in group for index in plane]
        group_heights = [float(np.mean([heights[index] for index in plane])) for plane in group]
        low, high = min(group_heights), max(group_heights)
        layers.append(
            Layer(
                index=position,
                planes=tuple(round(value, 4) for value in group_heights),
                center_ang=float(np.mean(group_heights)),
                thickness_ang=float(high - low),
                composition=_composition([symbols[index] for index in atoms]),
                n_atoms=len(atoms),
            )
        )
        layer_atoms.append(atoms)

    spacings: list[InterlayerSpacing] = []
    for position in range(len(layers) - 1):
        spacings.append(
            _spacing(
                matrix,
                coords,
                layer_atoms[position],
                layer_atoms[position + 1],
                layers[position],
                layers[position + 1],
                axis=axis,
            )
        )

    notes: list[str] = []
    if len(layers) == 1:
        notes.append(
            "只有一层：没有层间距可报（真空里的单层/薄膜）；若这是 1 层/晶胞的块体，"
            "请把周期长度当层间距"
        )
    if ambiguous:
        notes.append(
            f"有面间距落在分层阈值 {layer_gap:.2f} Å 的 ±{LAYER_GAP_AMBIGUITY:.0%} 内："
            "分层结果对阈值敏感，请用 --layer-gap 显式指定"
        )
    if len(layers) >= 2:
        wrap_gap = float(layers[0].center_ang + period - layers[-1].center_ang)
        mean = float(np.mean([item.center_distance_ang for item in spacings]))
        if abs(wrap_gap - mean) > 0.2 * mean and wrap_gap > LAYER_GAP_DEFAULT:
            notes.append(
                f"周期闭合间隙 {wrap_gap:.2f} Å 与层内相邻间距 {mean:.2f} Å 不同："
                "要么是真空层（板层/双层模型），要么堆垛不均"
            )
    spread = (
        max(item.center_distance_ang for item in spacings)
        - min(item.center_distance_ang for item in spacings)
        if spacings
        else None
    )
    if spread is not None and spread > SPACING_SPREAD_LIMIT:
        notes.append(f"层间距不均匀：极差 {spread:.3f} Å")

    return LayeredStack(
        axis=axis,
        period_ang=period,
        layers=tuple(layers),
        spacings=tuple(spacings),
        layer_gap_ang=layer_gap,
        ambiguous=ambiguous,
        notes=tuple(notes),
    )


def _spacing(
    matrix: np.ndarray,
    coords: np.ndarray,
    lower_atoms: list[int],
    upper_atoms: list[int],
    lower: Layer,
    upper: Layer,
    *,
    axis: int,
) -> InterlayerSpacing:
    """相邻两层：层心距、间隙、最近原子对的面内位移与三维距离。"""
    shift, distance = interlayer_offset(matrix, coords, lower_atoms, upper_atoms, axis=axis)
    center_distance = upper.center_ang - lower.center_ang
    gap = center_distance - lower.thickness_ang / 2 - upper.thickness_ang / 2
    return InterlayerSpacing(
        lower=lower.index,
        upper=upper.index,
        center_distance_ang=float(center_distance),
        gap_ang=float(gap),
        in_plane_shift_ang=shift,
        closest_pair_ang=distance,
    )


# --------------------------------------------------------------------------- 能量


def binding_energy(
    total_ev: float,
    reference_ev: float,
    n_atoms: int,
    *,
    area_ang2: float | None = None,
    notes: tuple[str, ...] = (),
) -> BindingEnergy:
    """``E_bind = E(层叠) − Σ E(单层)``（负值 = 结合）。

    参考能量必须来自**同一套设置**（同一 ENCUT/泛函/色散方案）的单层计算；
    混用设置时这个差值里有一部分是方法差，不是结合能。
    """
    if n_atoms <= 0:
        raise VdwFormatError("n_atoms 必须为正")
    total = float(total_ev) - float(reference_ev)
    return BindingEnergy(
        total_ev=total,
        n_atoms=n_atoms,
        per_atom_ev=total / n_atoms,
        per_area_ev_ang2=total / area_ang2 if area_ang2 else None,
        notes=notes,
    )


def fit_equilibrium(points: list[ScanPoint], *, method: str = "morse") -> EquilibriumFit:
    """E(d) 曲线的极小点。

    ``morse``：``E(d) = E_∞ + D[(1 − e^{−a(d−d0)})² − 1]``，``(E_∞, D)`` 用线性最小
    二乘解、``(a, d0)`` 用网格搜索。带 ``E_∞`` 是必须的：分开算的单点能量零点任意，
    不带常数项时 ``D`` 会把零点差当成结合能。

    ``quadratic``：对最小值附近 3 点做抛物线（只作交叉校验，点少时脆弱）。
    """
    if len(points) < 4:
        raise VdwFormatError(f"E(d) 至少 4 个点才能拟合（收到 {len(points)}）")
    ordered = sorted(points, key=lambda item: item.separation_ang)
    separations = np.array([item.separation_ang for item in ordered], dtype=float)
    energies = np.array([item.energy_per_atom_ev for item in ordered], dtype=float)
    if np.ptp(separations) < 0.2:
        raise VdwFormatError("扫描范围太窄（<0.2 Å）：极小点无法定位")

    if method == "quadratic":
        return _quadratic_fit(ordered, separations)

    best: tuple[float, float, float, float, float] | None = None
    d_lo, d_hi = float(separations.min()) - 0.4, float(separations.max()) + 0.4
    for a_value in np.arange(0.4, 4.01, 0.02):
        for d0_value in np.arange(d_lo, d_hi, 0.01):
            residual, depth, intercept = _morse_least_squares(
                separations, energies, float(a_value), float(d0_value)
            )
            if best is None or residual < best[0]:
                best = (residual, float(a_value), float(d0_value), depth, intercept)
    if best is None:  # pragma: no cover - 数值退化
        raise VdwFormatError("Morse 拟合失败（基函数退化）")
    best = _refine_morse(separations, energies, best)
    residual, a_best, d0_best, depth, intercept = best
    if depth <= 0:
        raise VdwFormatError("拟合出的势阱深度 ≤ 0：这条 E(d) 曲线没有极小点")

    quadratic_d0 = _quadratic_minimum(ordered)
    notes: list[str] = []
    if not (separations.min() < d0_best < separations.max()):
        notes.append(
            f"拟合的极小点 {d0_best:.3f} Å 落在扫描范围 "
            f"[{separations.min():.2f}, {separations.max():.2f}] 之外（外推，不可信）"
        )
    if quadratic_d0 is not None and abs(quadratic_d0 - d0_best) > 0.05:
        notes.append(
            f"抛物线交叉校验给 {quadratic_d0:.3f} Å，与 Morse 差 "
            f"{abs(quadratic_d0 - d0_best):.3f} Å——扫描点间距太粗或曲线不对称"
        )
    return EquilibriumFit(
        method="morse",
        d0_ang=d0_best,
        e0_ev_per_atom=float(intercept - depth),
        curvature_ev_per_ang2=float(2.0 * depth * a_best**2),
        residual_ev=residual,
        points=tuple(ordered),
        d_min_ang=float(separations.min()),
        d_max_ang=float(separations.max()),
        notes=tuple(notes),
        depth_ev_per_atom=float(depth),
        d0_quadratic_ang=quadratic_d0,
        morse_a=a_best,
        asymptote_ev_per_atom=intercept,
    )


def _morse_least_squares(
    separations: np.ndarray, energies: np.ndarray, a_value: float, d0_value: float
) -> tuple[float, float, float]:
    """固定 (a, d0) 时对 (E_∞, D) 做**带截距**的最小二乘，返回 (残差, D, E_∞)。"""
    basis = np.exp(-2.0 * a_value * (separations - d0_value)) - 2.0 * np.exp(
        -a_value * (separations - d0_value)
    )
    centered = basis - float(np.mean(basis))
    norm = float(np.dot(centered, centered))
    if norm <= 0:
        return math.inf, 0.0, 0.0
    depth = float(np.dot(centered, energies - float(np.mean(energies)))) / norm
    intercept = float(np.mean(energies)) - depth * float(np.mean(basis))
    residual = float(np.sqrt(np.mean((intercept + depth * basis - energies) ** 2)))
    return residual, depth, intercept


def _refine_morse(
    separations: np.ndarray,
    energies: np.ndarray,
    coarse: tuple[float, float, float, float, float],
) -> tuple[float, float, float, float, float]:
    """粗网格（a 0.02 / d0 0.01）之后在 ±0.04 内细搜（a 0.002 / d0 0.001）。

    为什么需要：粗网格的最小值附近往往是一条**平谷**（a 与 d0 互相补偿），
    0.01 Å 的格点会让 d0 偏 0.01–0.02 Å——而层间距的结论就落在这一位。
    """
    residual, a_best, d0_best, depth, intercept = coarse
    best = (residual, a_best, d0_best, depth, intercept)
    for a_value in np.arange(a_best - 0.04, a_best + 0.0401, 0.002):
        for d0_value in np.arange(d0_best - 0.04, d0_best + 0.0401, 0.001):
            candidate, depth_value, intercept_value = _morse_least_squares(
                separations, energies, float(a_value), float(d0_value)
            )
            if candidate < best[0]:
                best = (
                    candidate,
                    float(a_value),
                    float(d0_value),
                    depth_value,
                    intercept_value,
                )
    return best


def _quadratic_minimum(points: list[ScanPoint]) -> float | None:
    if len(points) < 3:
        return None
    lowest = sorted(points, key=lambda item: item.energy_per_atom_ev)[:3]
    selected = sorted(lowest, key=lambda item: item.separation_ang)
    x = np.array([item.separation_ang for item in selected], dtype=float)
    y = np.array([item.energy_per_atom_ev for item in selected], dtype=float)
    if len(set(x.tolist())) < 3:
        return None
    coefficients = np.polyfit(x, y, 2)
    if coefficients[0] <= 0:
        return None
    return float(-coefficients[1] / (2.0 * coefficients[0]))


def _quadratic_fit(ordered: list[ScanPoint], separations: np.ndarray) -> EquilibriumFit:
    d0 = _quadratic_minimum(ordered)
    if d0 is None:
        raise VdwFormatError("抛物线拟合失败（曲率非正）")
    energies = np.array([item.energy_per_atom_ev for item in ordered], dtype=float)
    coefficients = np.polyfit(separations, energies, 2)
    fit = np.polyval(coefficients, separations)
    return EquilibriumFit(
        method="quadratic",
        d0_ang=d0,
        e0_ev_per_atom=float(np.polyval(coefficients, d0)),
        curvature_ev_per_ang2=float(2.0 * coefficients[0]),
        residual_ev=float(np.sqrt(np.mean((fit - energies) ** 2))),
        points=tuple(ordered),
        d_min_ang=float(separations.min()),
        d_max_ang=float(separations.max()),
        notes=("抛物线只是交叉校验：它假设曲线对称，真实 E(d) 在压缩侧更陡",),
        d0_quadratic_ang=d0,
    )


# --------------------------------------------------------------------------- 自洽判据


def consistency_issues(
    setting: VdwSetting,
    *,
    outcar_text: str | None = None,
    binary_features: tuple[str, ...] | None = None,
    vdw_dominated: bool = False,
) -> list[ConsistencyIssue]:
    """把一份色散设置判成"自洽/不自洽"，逐条给判据。

    判据全部来自登记表（``models/vdw.py``）与 VASP 源码里量出来的行为，本函数
    不含元素/泛函分支。
    """
    issues: list[ConsistencyIssue] = []
    scheme = setting.scheme
    has_nonlocal = setting.luse_vdw
    has_pairwise = bool(setting.ivdw)

    # ① 双重计数：非局域相关 + 成对色散同时开。VASP 不报错，两项都进能量。
    if has_nonlocal and has_pairwise:
        issues.append(
            ConsistencyIssue(
                code="vdw_double_counting",
                severity="error",
                message=(
                    f"LUSE_VDW=.TRUE. 与 IVDW={setting.ivdw} 同时生效：非局域相关与成对色散"
                    "都被加进了能量（VASP 不报错；实测 Al 体相两者都进能量）"
                ),
                hint="二选一：vdW-DF 泛函写 LUSE_VDW=.TRUE. + IVDW=0；"
                "成对校正写 IVDW=11/12 + LUSE_VDW=.FALSE.",
            )
        )

    # ② D4 需要 -DDFTD4 编译
    if setting.ivdw == DFTD4_IVDW:
        build_missing = bool(outcar_text and "not compiled with DFTD4" in outcar_text)
        if build_missing:
            issues.append(
                ConsistencyIssue(
                    code="dftd4_not_compiled",
                    severity="error",
                    message="IVDW=13（D4）要求 VASP 用 -DDFTD4 编译；这份 OUTCAR 里就是该 fatal",
                    hint="换 D3（IVDW=11/12）或改用编译了 DFTD4 的二进制",
                )
            )
        elif binary_features is not None and "dftd4" not in binary_features:
            issues.append(
                ConsistencyIssue(
                    code="dftd4_not_compiled",
                    severity="error",
                    message="部署里登记的二进制没有 DFTD4 能力，IVDW=13 会在启动时 fatal",
                    hint="换 D3 或在平台配置里登记支持 DFTD4 的二进制",
                )
            )
        else:
            issues.append(
                ConsistencyIssue(
                    code="dftd4_build_unverified",
                    severity="warning",
                    message="D4（IVDW=13）需要 -DDFTD4 编译的二进制：没有 OUTCAR 证据时无法确认",
                    hint="跑一次空算例看 OUTCAR 是否 fatal；本机实测的 6.5.0 二进制没有 DFTD4",
                )
            )

    # ③ D3 的泛函参数表：不在表里 VASP 直接 fatal
    if setting.ivdw in (11, 12) and not has_nonlocal:
        gga = (setting.gga or "").strip().upper()
        manual = bool(setting.vdw_s8 or setting.vdw_sr)
        if gga and gga not in D3_GGA_METHODS and not manual:
            issues.append(
                ConsistencyIssue(
                    code="d3_unsupported_functional",
                    severity="error",
                    message=(
                        f"IVDW={setting.ivdw} 的 D3 参数表里没有 GGA={gga}：VASP 会 fatal"
                        "（'Unsupported xc functional, please specify VDW_S8 and VDW_SR'）"
                    ),
                    hint="换 GGA=PE/RE/RP/PS，或显式给 VDW_S8/VDW_SR（此时参数由你负责）",
                )
            )
        elif gga and gga not in D3_GGA_METHODS and manual:
            issues.append(
                ConsistencyIssue(
                    code="d3_manual_parameters",
                    severity="warning",
                    message=(
                        f"GGA={gga} 不在 D3 参数表里，靠显式 VDW_S8/VDW_SR 绕过："
                        "这组参数没有出处，跨体系比较时不可比"
                    ),
                    hint="记下来源（如 D3 原论文的表），或在报告里写明是自定参数",
                )
            )
        elif not gga and not manual:
            issues.append(
                ConsistencyIssue(
                    code="d3_functional_unknown",
                    severity="warning",
                    message="INCAR 里没有 GGA：D3 参数按 VASP 的默认泛函表取（PBE）",
                    hint="显式写 GGA，或在报告里注明层间距对应的泛函",
                )
            )

    # ④ 非局域组合认不出来
    if has_nonlocal:
        if setting.variant is None:
            issues.append(
                ConsistencyIssue(
                    code="vdw_df_nonstandard",
                    severity="warning",
                    message=(
                        "LUSE_VDW=.TRUE. 但 (GGA, AGGAC, PARAM1, PARAM2) 不匹配任何登记变体："
                        f"GGA={setting.gga}, AGGAC={setting.aggac}, "
                        f"PARAM1={setting.param1}, PARAM2={setting.param2}"
                    ),
                    hint="按 optB86b-vdW 写 GGA=MK / AGGAC=0.0 / PARAM1=0.1234 / PARAM2=1.0，"
                    "或在报告里注明这是自定组合",
                )
            )
        elif setting.aggac is None and setting.source == "outcar":
            issues.append(
                ConsistencyIssue(
                    code="vdw_df_aggac_not_echoed",
                    severity="info",
                    message=(
                        f"识别为 {setting.variant.label} 靠的是 GGA+PARAM1+PARAM2；"
                        "OUTCAR 不回显 AGGAC，所以这一项没有核对"
                    ),
                )
            )
    elif setting.param1 is not None or setting.param2 is not None or setting.aggac is not None:
        issues.append(
            ConsistencyIssue(
                code="vdw_df_params_ignored",
                severity="warning",
                message="写了 PARAM1/PARAM2/AGGAC 但没开 LUSE_VDW：VASP 只在 vdW-DF 下读这些标签",
                hint="要么加 LUSE_VDW=.TRUE. 并配套 GGA，要么删掉这些标签",
            )
        )

    # ⑤ 没有任何色散校正
    if not has_nonlocal and not has_pairwise:
        if vdw_dominated:
            issues.append(
                ConsistencyIssue(
                    code="vdw_missing",
                    severity="warning",
                    message="材料声明为 vdW 主导，但设置里既没有 LUSE_VDW 也没有 IVDW：层间距会高估",
                    hint="成对校正用 IVDW=12（D3-BJ），或换 vdW-DF 泛函",
                )
            )
        else:
            issues.append(
                ConsistencyIssue(
                    code="vdw_none",
                    severity="info",
                    message="没有色散校正（IVDW=0、LUSE_VDW=.FALSE.）：非层状体系可以接受",
                )
            )

    # ⑥ 未登记的方案编号
    if has_pairwise and scheme is None:
        issues.append(
            ConsistencyIssue(
                code="vdw_scheme_unknown",
                severity="info",
                message=f"IVDW={setting.ivdw} 不在登记表里，assayer 不解释它的参数来源",
                hint="已登记："
                + str(sorted(int(item.ivdw) for item in SCHEMES.values() if item.ivdw)),
            )
        )
    return issues


def consistency(
    setting: VdwSetting,
    *,
    outcar_text: str | None = None,
    binary_features: tuple[str, ...] | None = None,
    vdw_dominated: bool = False,
) -> VdwConsistency:
    return VdwConsistency(
        setting=setting,
        issues=tuple(
            consistency_issues(
                setting,
                outcar_text=outcar_text,
                binary_features=binary_features,
                vdw_dominated=vdw_dominated,
            )
        ),
    )


def scheme_tags(scheme_key: str) -> dict[str, Any]:
    """方案 → INCAR 标签（供配方/CLI 生成输入）。"""
    try:
        scheme: DispersionScheme = SCHEMES[scheme_key]
    except KeyError as exc:
        raise VdwFormatError(f"未知色散方案 {scheme_key!r}；已登记：{sorted(SCHEMES)}") from exc
    return dict(scheme.tags)


def nonlocal_tags(variant_key: str) -> dict[str, Any]:
    """vdW-DF 变体 → INCAR 标签。"""
    try:
        variant = NONLOCAL_VARIANTS[variant_key]
    except KeyError as exc:
        raise VdwFormatError(
            f"未登记的 vdW-DF 变体 {variant_key!r}；已登记：{sorted(NONLOCAL_VARIANTS)}"
        ) from exc
    return {
        "LUSE_VDW": True,
        "GGA": variant.gga,
        "AGGAC": variant.aggac,
        "PARAM1": variant.param1,
        "PARAM2": variant.param2,
        "IVDW": 0,
    }


# --------------------------------------------------------------------------- 异质结


def lattice_match(
    a_bottom: float,
    a_top: float,
    *,
    max_multiple: int = 6,
    angle_bottom: float | None = None,
    angle_top: float | None = None,
    tolerance_deg: float = 2.0,
) -> dict[str, Any]:
    """两套六方/正方面内晶格的对角共格匹配：找 ``p·a_bottom ≈ q·a_top``。

    返回一个报告字典：最优倍数、公共晶格常数、两层各自的应变、失配率，
    以及前 8 个候选（``candidates``）。
    """
    if a_bottom <= 0 or a_top <= 0:
        raise VdwFormatError("晶格常数必须为正")
    if (
        angle_bottom is not None
        and angle_top is not None
        and abs(angle_bottom - angle_top) > tolerance_deg
    ):
        raise VdwFormatError(
            f"两层晶胞夹角不同（{angle_bottom:.1f}° vs {angle_top:.1f}°）："
            "对角共格匹配要求夹角相同（旋转/斜切匹配不在本函数能力内）"
        )
    candidates: list[dict[str, float]] = []
    for p in range(1, max_multiple + 1):
        for q in range(1, max_multiple + 1):
            common = (p * a_bottom + q * a_top) / 2.0
            candidates.append(
                {
                    "multiple_bottom": float(p),
                    "multiple_top": float(q),
                    "common_ang": common,
                    "strain_bottom": (common - p * a_bottom) / (p * a_bottom),
                    "strain_top": (common - q * a_top) / (q * a_top),
                    "mismatch": abs(p * a_bottom - q * a_top) / common,
                }
            )
    candidates.sort(key=lambda item: (item["mismatch"], item["multiple_bottom"]))
    if not candidates:  # pragma: no cover - max_multiple ≥ 1 保证非空
        raise VdwFormatError("没有可用的共格匹配候选")
    # 相对失配随倍数不变（5:5 与 1:1 的失配率相同），浮点噪声会让大倍数"赢"。
    # 所以先在"与最优失配差 ≤ 0.1%"的候选里取**最小超胞**。
    best_mismatch = candidates[0]["mismatch"]
    tied = [item for item in candidates if item["mismatch"] <= best_mismatch + 1e-3]
    tied.sort(
        key=lambda item: (item["multiple_bottom"] * item["multiple_top"], item["multiple_bottom"])
    )
    best = tied[0]
    return {
        "multiple_bottom": int(best["multiple_bottom"]),
        "multiple_top": int(best["multiple_top"]),
        "common_ang": best["common_ang"],
        "strain_bottom": best["strain_bottom"],
        "strain_top": best["strain_top"],
        "mismatch": best["mismatch"],
        "candidates": tied[:8],
    }


def layer_thickness_and_center(
    lattice: Any, frac_coords: Any, axis: int = 2
) -> tuple[float, float]:
    """单层的厚度（Å）与层心高度（Å）。"""
    heights = _heights(np.asarray(lattice, dtype=float), np.asarray(frac_coords, dtype=float), axis)
    return float(max(heights) - min(heights)), float(np.mean(heights))


def _in_plane_shift(matrix: np.ndarray, delta_frac: np.ndarray, axis: int) -> float:
    """面内位移的最小像（Å）：只取垂直于 ``axis`` 的两个分量。

    最小像必须用**完整晶格矢量**平移（``delta + n1·a1 + n2·a2``），不能按两个
    面内分量各自减去 ``n·|a_i|``——后者只对正交晶胞成立。六方晶胞里 ``a2`` 同时
    改变 x 与 y，按分量独立平移会走到晶格上不存在的点（理想 AB 堆垛真值
    ``a/√3``=1.420 Å，旧写法给 1.040 Å；P3-12 修）。
    """
    other = [index for index in range(3) if index != axis]
    best = math.inf
    for n1 in (-1, 0, 1):
        for n2 in (-1, 0, 1):
            shift_frac = np.zeros(3, dtype=float)
            shift_frac[other[0]] = n1
            shift_frac[other[1]] = n2
            shifted = (delta_frac + shift_frac) @ matrix
            best = min(best, math.hypot(shifted[other[0]], shifted[other[1]]))
    return float(best)


def interlayer_offset(
    lattice: Any, frac_coords: Any, lower: list[int], upper: list[int], axis: int = 2
) -> tuple[float | None, float | None]:
    """两层"最近原子对"的面内位移与三维距离（判断 AA/AB 堆垛）。"""
    if not lower or not upper:
        return None, None
    matrix = np.asarray(lattice, dtype=float)
    coords = np.asarray(frac_coords, dtype=float)
    best_distance = math.inf
    best_shift: float | None = None
    for i in lower:
        for j in upper:
            delta = coords[j] - coords[i]
            distance = float(np.linalg.norm(delta @ matrix))
            if distance < best_distance:
                best_distance = distance
                best_shift = _in_plane_shift(matrix, delta, axis)
    return best_shift, float(best_distance)


# --------------------------------------------------------------------------- 异质结拼接


def _in_plane_cell(structure: Any, axis: int = 2) -> tuple[float, float, float]:
    """结构的 (|a1|, |a2|, 夹角°)；同时要求堆垛轴垂直于面内两向量。"""
    lattice = np.asarray(structure.lattice.matrix, dtype=float)
    if axis != 2:
        raise VdwFormatError("异质结拼接只支持沿 c 轴（axis=2）堆垛")
    c_vector = lattice[2]
    for row in (0, 1):
        cosine = abs(float(np.dot(lattice[row], c_vector))) / (
            float(np.linalg.norm(lattice[row])) * float(np.linalg.norm(c_vector))
        )
        if cosine > 1e-3:
            raise VdwFormatError(
                "c 轴不垂直于面内两个向量：这个晶胞不是「面内 + 真空」的层状模型，不能直接拼接"
            )
    a1 = float(np.linalg.norm(lattice[0]))
    a2 = float(np.linalg.norm(lattice[1]))
    cosine = float(np.dot(lattice[0], lattice[1])) / (a1 * a2)
    gamma = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
    return a1, a2, gamma


def build_heterostructure(
    bottom: Any,
    top: Any,
    *,
    gap: float = 3.4,
    vacuum: float = 20.0,
    max_strain: float = 0.05,
    shift: tuple[float, float] = (0.0, 0.0),
    max_multiple: int = 6,
) -> HeterostructureResult:
    """把两层单层结构拼成一个**无转角**的双层异质结晶胞。

    做法：两个面内方向各自做对角共格匹配（``p·a_bottom ≈ q·a_top``），取公共长度、
    两层各承担一半失配（对称应变），然后沿 c 叠起来并补真空。

    **不肯做的事**：不猜转角、不做斜切匹配、不给"失配 8% 也勉强拼"的晶胞——
    超过 ``max_strain`` 直接拒绝，并把候选倍数与各自的失配率列出来。
    """
    from pymatgen.core import Lattice, Structure

    bottom_stack = layered_stack(
        bottom.lattice.matrix, bottom.frac_coords, [str(site.specie) for site in bottom]
    )
    top_stack = layered_stack(
        top.lattice.matrix, top.frac_coords, [str(site.specie) for site in top]
    )
    for name, stack in (("底", bottom_stack), ("顶", top_stack)):
        if stack.n_layers != 1:
            raise VdwFormatError(
                f"{name}层有 {stack.n_layers} 层：异质结拼接要求每层都是单层"
                "（先把块体/多层拆成单层再加真空）"
            )

    a1_b, a2_b, gamma_b = _in_plane_cell(bottom)
    a1_t, a2_t, gamma_t = _in_plane_cell(top)
    match_a = lattice_match(
        a1_b, a1_t, max_multiple=max_multiple, angle_bottom=gamma_b, angle_top=gamma_t
    )
    match_b = lattice_match(
        a2_b, a2_t, max_multiple=max_multiple, angle_bottom=gamma_b, angle_top=gamma_t
    )
    strain_bottom = max(abs(match_a["strain_bottom"]), abs(match_b["strain_bottom"]))
    strain_top = max(abs(match_a["strain_top"]), abs(match_b["strain_top"]))
    if max(strain_bottom, strain_top) > max_strain:
        candidates = "；".join(
            f"{int(item['multiple_bottom'])}:{int(item['multiple_top'])} "
            f"失配 {item['mismatch'] * 100:.2f}%"
            for item in match_a["candidates"][:5]
        )
        raise VdwFormatError(
            f"最优共格匹配需要应变 {max(strain_bottom, strain_top) * 100:.2f}%，"
            f"超过门限 {max_strain * 100:.1f}%（候选：{candidates}）。"
            "要么放宽 --max-strain，要么换一对面内晶格更接近的单层"
        )

    match = HeterostructureMatch(
        multiple_bottom_a=int(match_a["multiple_bottom"]),
        multiple_bottom_b=int(match_b["multiple_bottom"]),
        multiple_top_a=int(match_a["multiple_top"]),
        multiple_top_b=int(match_b["multiple_top"]),
        common_a_ang=float(match_a["common_ang"]),
        common_b_ang=float(match_b["common_ang"]),
        strain_bottom=float(strain_bottom),
        strain_top=float(strain_top),
        mismatch=float(max(match_a["mismatch"], match_b["mismatch"])),
    )

    bottom_cell = bottom * (match.multiple_bottom_a, match.multiple_bottom_b, 1)
    top_cell = top * (match.multiple_top_a, match.multiple_top_b, 1)

    # 面内缩放：保持原来的矢量方向，只改长度（各方向独立）
    def _scaled_rows(cell: Any) -> np.ndarray:
        matrix = np.asarray(cell.lattice.matrix, dtype=float)
        row_a = matrix[0] / np.linalg.norm(matrix[0]) * match.common_a_ang
        row_b = matrix[1] / np.linalg.norm(matrix[1]) * match.common_b_ang
        return np.array([row_a, row_b], dtype=float)

    rows_bottom = _scaled_rows(bottom_cell)

    def _layer_heights(cell: Any) -> tuple[float, float]:
        values = np.asarray(cell.cart_coords, dtype=float)[:, 2]
        return float(values.min()), float(values.max())

    low_b, high_b = _layer_heights(bottom_cell)
    low_t, high_t = _layer_heights(top_cell)
    thickness_bottom = high_b - low_b
    thickness_top = high_t - low_t
    c_new = vacuum + thickness_bottom + gap + thickness_top

    species: list[str] = []
    frac: list[list[float]] = []
    base_bottom = vacuum / 2.0
    base_top = base_bottom + thickness_bottom + gap
    for cell, base, shift_vector in (
        (bottom_cell, base_bottom, (0.0, 0.0)),
        (top_cell, base_top, shift),
    ):
        cart = np.asarray(cell.cart_coords, dtype=float)
        z = cart[:, 2]
        z_min = float(z.min())
        for index, site in enumerate(cell):
            species.append(str(site.specie))
            coords = np.asarray(site.frac_coords, dtype=float).copy()
            coords[0] = (coords[0] + shift_vector[0]) % 1.0
            coords[1] = (coords[1] + shift_vector[1]) % 1.0
            coords[2] = (base + (z[index] - z_min)) / c_new
            frac.append([float(value) for value in coords])

    lattice = Lattice(
        [
            [float(rows_bottom[0][0]), float(rows_bottom[0][1]), 0.0],
            [float(rows_bottom[1][0]), float(rows_bottom[1][1]), 0.0],
            [0.0, 0.0, c_new],
        ]
    )
    structure = Structure(lattice, species, frac, coords_are_cartesian=False)

    notes = [
        f"面内应变冻结：底 {match.strain_bottom * 100:+.2f}%、顶 {match.strain_top * 100:+.2f}%"
        "（对称分摊失配），弛豫用 ISIF=2",
        f"gap 是**边缘到边缘**的 vdW 间隙；层心距 = "
        f"{gap + thickness_bottom / 2 + thickness_top / 2:.2f} Å",
    ]
    if shift == (0.0, 0.0):
        notes.append(
            "堆垛方式是给定的（--shift 0 0）：异质结的层间距离对配准敏感 0.05–0.1 Å，"
            "正式计算请按物理配准给 --shift"
        )
    return HeterostructureResult(
        match=match,
        structure=structure,
        gap_ang=gap,
        vacuum_ang=vacuum,
        c_ang=c_new,
        thickness_bottom_ang=thickness_bottom,
        thickness_top_ang=thickness_top,
        n_atoms=len(structure),
        formula=str(structure.composition.reduced_formula),
        shift=shift,
        notes=tuple(notes),
    )


__all__ = [
    "binding_energy",
    "build_heterostructure",
    "consistency",
    "consistency_issues",
    "fit_equilibrium",
    "interlayer_offset",
    "lattice_match",
    "layer_thickness_and_center",
    "layered_stack",
    "nonlocal_tags",
    "scheme_tags",
]
