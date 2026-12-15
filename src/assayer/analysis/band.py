"""能带的本征值 → 带隙 / 带边 / 直接性判定（任务 P3-01）。

判据按固体物理的标准定义写，不沿用"VBM 与 CBM 是否同一个 k 点"这种近似
（近似在简并带边、等价谷、以及 k 点采样不经过极值点时都会给出错误结论）：

* **VBM** = 所有 k 点里"最高占据态"的最大值；
* **CBM** = 所有 k 点里"最低未占据态"的最小值；
* **基本带隙** = CBM − VBM（间接带隙口径）；
* **最小直接跃迁** = min_k [LUMO(k) − HOMO(k)]，只在同一个 k 点内比较；
* **直接带隙** ⇔ 基本带隙与最小直接跃迁在容差内相等（带边落在同一个 k 点）。
  等价于"VBM 与 CBM 出现在同一个 k 点"，但用能量差判定能顺带处理简并谷。
* **金属** ⇔ 任一 k 点出现 LUMO(k) < HOMO(k)（能带重叠），或极限占据数明显
  介于 0 与 1 之间（展宽法下费米面被切开的证据）。金属的 ``gap_ev`` 报 0，
  ``gap_type`` 为 ``None``——把金属硬报成"间接带隙"是错的。

占据与否用 ``occupancy_tolerance``（默认 0.5）做二分：这不是精度参数，而是
"半占据算占据"的口径；对 ISMEAR=-5（四面体）得到的 0/1 占据数完全无歧义。
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from assayer.models.electronic import BandStructure

GapType = Literal["direct", "indirect"]
KpointSampling = Literal["line_path", "mesh"]


class SpinGap(BaseModel):
    """单个自旋通道的带边与带隙。"""

    model_config = ConfigDict(extra="forbid")

    spin: str
    is_metal: bool
    gap_ev: float = Field(ge=0.0)
    gap_type: GapType | None = None
    vbm_ev: float | None = None
    cbm_ev: float | None = None
    vbm_kpoint_index: int | None = None
    cbm_kpoint_index: int | None = None
    direct_gap_ev: float | None = None
    direct_kpoint_index: int | None = None


class BandGapResult(BaseModel):
    """能带结构的带隙结论（多自旋时按**跨自旋带边**给总体值，见 ``_choose_channel``）。"""

    model_config = ConfigDict(extra="forbid")

    gap_ev: float = Field(ge=0.0)
    gap_type: GapType | None = None
    is_metal: bool
    vbm_ev: float | None = None
    cbm_ev: float | None = None
    vbm_kpoint_index: int | None = None
    cbm_kpoint_index: int | None = None
    direct_gap_ev: float | None = None
    spin: str | None = None
    per_spin: dict[str, SpinGap] = Field(default_factory=dict)
    occupancy_tolerance: float = 0.5
    direct_tolerance_ev: float = 1e-3
    efermi: float | None = None
    n_occupied_bands: int | None = None
    #: k 点采样形态：线模式路径 / 等权网格（决定能否把横轴当"能带路径"看）
    kpoint_sampling: KpointSampling = "line_path"
    diagnostics: list[str] = Field(default_factory=list)


def kpoint_sampling(bands: BandStructure, *, jump_ratio: float = 4.0) -> KpointSampling:
    """判断 EIGENVAL 的 k 点是不是**线模式路径**。

    静态/DOS 步也写 EIGENVAL，但那是布满布里渊区的等权 k 网格；把它当路径画会
    得到"横轴毫无意义"的锯齿图。判据是**步长分布**：线模式的相邻 k 点步长几乎
    均匀（段边界只换方向、不换步长），而网格在某个分量回绕时会出现远大于中位数
    的跳步（实测样本：中位 0.022、最大 0.896，约 40 倍）。
    """
    points = bands.kpoints
    steps = [
        sum((points[index][axis] - points[index - 1][axis]) ** 2 for axis in range(3)) ** 0.5
        for index in range(1, len(points))
    ]
    steps = [step for step in steps if step > 1e-9]
    if len(steps) < 10:
        return "line_path"  # 点太少，无法判断；按路径处理更安全（不会误标）
    median = statistics.median(steps)
    if median <= 0.0:
        return "mesh"
    return "mesh" if max(steps) > jump_ratio * median else "line_path"


def analyze_band_structure(
    bands: BandStructure,
    *,
    occupancy_tolerance: float = 0.5,
    direct_tolerance_ev: float = 1e-3,
    fractional_occupancy_tolerance: float = 1e-3,
) -> BandGapResult:
    """对 :class:`BandStructure` 做带隙/带边/直接性判定。"""
    if not 0.0 < occupancy_tolerance < 1.0:
        raise ValueError("occupancy_tolerance 必须在 (0, 1) 之间")
    diagnostics: list[str] = []
    per_spin: dict[str, SpinGap] = {}

    for spin in bands.spins:
        per_spin[spin] = _analyze_spin(
            bands,
            spin,
            occupancy_tolerance=occupancy_tolerance,
            direct_tolerance_ev=direct_tolerance_ev,
            fractional_occupancy_tolerance=fractional_occupancy_tolerance,
            diagnostics=diagnostics,
        )

    _check_electron_count(bands, diagnostics)
    chosen_spin, chosen, occupancy_spin = _choose_channel(
        per_spin, diagnostics, direct_tolerance_ev=direct_tolerance_ev
    )
    return BandGapResult(
        gap_ev=chosen.gap_ev,
        gap_type=chosen.gap_type,
        is_metal=chosen.is_metal,
        vbm_ev=chosen.vbm_ev,
        cbm_ev=chosen.cbm_ev,
        vbm_kpoint_index=chosen.vbm_kpoint_index,
        cbm_kpoint_index=chosen.cbm_kpoint_index,
        direct_gap_ev=chosen.direct_gap_ev,
        spin=chosen_spin,
        per_spin=per_spin,
        occupancy_tolerance=occupancy_tolerance,
        direct_tolerance_ev=direct_tolerance_ev,
        efermi=bands.efermi,
        n_occupied_bands=_occupied_band_count(bands, occupancy_spin),
        kpoint_sampling=kpoint_sampling(bands),
        diagnostics=diagnostics,
    )


def _analyze_spin(
    bands: BandStructure,
    spin: str,
    *,
    occupancy_tolerance: float,
    direct_tolerance_ev: float,
    fractional_occupancy_tolerance: float,
    diagnostics: list[str],
) -> SpinGap:
    energies = bands.eigenvalues[spin]
    occupancies = (bands.occupancies or {}).get(spin)
    if occupancies is None:
        occupancies = _fallback_occupancies(bands, spin)
        diagnostics.append(
            f"{spin} 通道缺占据数，按 NELECT={bands.n_electrons} 推断占据带数（结论降级）"
        )

    per_k: list[tuple[float, float] | None] = []
    fractional_occupancy = False
    for row_energies, row_occupancies in zip(energies, occupancies, strict=True):
        occupied = [
            energy
            for energy, occupancy in zip(row_energies, row_occupancies, strict=True)
            if occupancy > occupancy_tolerance
        ]
        empty = [
            energy
            for energy, occupancy in zip(row_energies, row_occupancies, strict=True)
            if occupancy <= occupancy_tolerance
        ]
        if any(
            fractional_occupancy_tolerance < occupancy < 1.0 - fractional_occupancy_tolerance
            for occupancy in row_occupancies
        ):
            fractional_occupancy = True
        if not occupied or not empty:
            per_k.append(None)
            continue
        per_k.append((max(occupied), min(empty)))

    valid = [item for item in per_k if item is not None]
    if not valid:
        # 所有 k 点要么全占据要么全空：NELECT 与 NBANDS 不匹配，无法给带边
        diagnostics.append(f"{spin} 通道没有可用的占据/未占据分界（NELECT 与 NBANDS 不匹配？）")
        return SpinGap(spin=spin, is_metal=True, gap_ev=0.0)

    vbm = max(homo for homo, _ in valid)
    cbm = min(lumo for _, lumo in valid)
    vbm_index = next(
        index for index, item in enumerate(per_k) if item is not None and item[0] == vbm
    )
    cbm_index = next(
        index for index, item in enumerate(per_k) if item is not None and item[1] == cbm
    )

    overlap = any(homo > lumo for homo, lumo in valid)
    is_metal = bool(overlap or fractional_occupancy)
    if overlap:
        diagnostics.append(f"{spin} 通道存在能带重叠（某 k 点 LUMO < HOMO）：金属")
    elif fractional_occupancy:
        diagnostics.append(f"{spin} 通道存在分数占据（展宽法切过费米面）：金属")

    if is_metal:
        return SpinGap(
            spin=spin,
            is_metal=True,
            gap_ev=0.0,
            gap_type=None,
            vbm_ev=vbm,
            cbm_ev=cbm,
            vbm_kpoint_index=vbm_index,
            cbm_kpoint_index=cbm_index,
            direct_gap_ev=_direct_gap(per_k),
            direct_kpoint_index=_direct_index(per_k),
        )

    gap = max(cbm - vbm, 0.0)
    direct_gap = _direct_gap(per_k)
    direct_index = _direct_index(per_k)
    gap_type: GapType | None = None
    if gap <= direct_tolerance_ev:
        gap_type = None  # 零带隙但非金属：按"带隙为零"处理，不标直接/间接
    elif direct_gap is not None and abs(gap - direct_gap) <= direct_tolerance_ev:
        gap_type = "direct"
    else:
        gap_type = "indirect"
    return SpinGap(
        spin=spin,
        is_metal=False,
        gap_ev=gap,
        gap_type=gap_type,
        vbm_ev=vbm,
        cbm_ev=cbm,
        vbm_kpoint_index=vbm_index,
        cbm_kpoint_index=cbm_index,
        direct_gap_ev=direct_gap,
        direct_kpoint_index=direct_index,
    )


def _direct_gap(per_k: list[tuple[float, float] | None]) -> float | None:
    values = [lumo - homo for homo, lumo in (item for item in per_k if item is not None)]
    return min(values) if values else None


def _direct_index(per_k: list[tuple[float, float] | None]) -> int | None:
    candidates = [
        (item[1] - item[0], index) for index, item in enumerate(per_k) if item is not None
    ]
    if not candidates:
        return None
    return min(candidates)[1]


def _fallback_occupancies(bands: BandStructure, spin: str) -> list[list[float]]:
    """缺占据数时按电子数推断（每通道 NELECT/2 条带算占据，自旋极化时是近似）。"""
    electrons = bands.n_electrons or 0
    n_occupied = round(electrons / 2.0)
    result: list[list[float]] = []
    for _ in range(bands.n_kpoints):
        result.append([1.0 if index < n_occupied else 0.0 for index in range(bands.n_bands)])
    return result


def _check_electron_count(bands: BandStructure, diagnostics: list[str]) -> None:
    """用占据数校验 NELECT（能抓到截断、NBANDS 不足、以及自旋列错位）。

    EIGENVAL 的占据数是"每个 k 点、每条带"的口径：ISPIN=1 时一条带能放 2 个电子，
    所以占据数之和 = NELECT/2；ISPIN=2 时一条带在一个自旋通道里只放 1 个电子，
    两个通道之和 = NELECT。**自旋通道也要查**：列错位（把 E↓ 读成占据↑）同样会
    让电子数对不上，这是没有真实自旋样本时唯一能自动抓到的物理约束。
    """
    if not bands.n_electrons or not bands.occupancies:
        return
    total = sum(
        weight * sum(row)
        for rows in bands.occupancies.values()
        for row, weight in zip(rows, bands.kpoint_weights, strict=True)
    )
    expected = float(bands.n_electrons) / (2.0 if not bands.is_spin_polarized else 1.0)
    if abs(total - expected) > max(0.05, 0.01 * expected):
        diagnostics.append(
            f"占据数（按 k 权重归一）之和 {total:.3f} 与期望电子数 "
            f"{expected:.1f}（NELECT={bands.n_electrons}，"
            f"{'ISPIN=2 两通道之和' if bands.is_spin_polarized else 'ISPIN=1 之和 = NELECT/2'}）"
            "不一致：EIGENVAL 可能被截断、NBANDS 不足，或自旋列错位"
        )


def _occupied_band_count(bands: BandStructure, spin: str) -> int | None:
    occupancies = (bands.occupancies or {}).get(spin)
    if not occupancies:
        return None
    # 与 _check_electron_count 同口径：占据数是每 k 点 0..1，乘权重后求和即占据带数
    total = sum(
        weight * sum(row) for row, weight in zip(occupancies, bands.kpoint_weights, strict=True)
    )
    return round(total)


def _choose_channel(
    per_spin: dict[str, SpinGap],
    diagnostics: list[str],
    *,
    direct_tolerance_ev: float,
) -> tuple[str, SpinGap, str]:
    """多自旋合成：金属优先，否则按**跨自旋带边**给总体带隙。

    为什么不是"取两个通道各自带隙的较小者"（P3-12 修）：VBM 与 CBM 分属不同
    自旋时，真正的基态带隙是 ``min(CBM) − max(VBM)``，会小于任一通道的带隙；
    按通道取小会把自旋翻转体系的带隙**高估**（最小复现：两通道 1.0/1.5 eV，
    跨自旋 0.5 eV）。每个通道的细节仍完整保留在 ``per_spin`` 里。

    返回 ``(标签, 总体结论, 用于数占据带的通道)``。跨自旋边沿来自两个通道时，
    标签写成 ``"up/down"``，占据带数取 CBM 所在通道。
    """
    if not per_spin:
        raise ValueError("没有任何自旋通道可分析")
    if len(per_spin) == 1:
        spin, gap = next(iter(per_spin.items()))
        return spin, gap, spin
    metal = [item for item in per_spin.items() if item[1].is_metal]
    if metal:
        spin, gap = min(metal, key=lambda item: item[1].gap_ev)
        diagnostics.append("存在金属性自旋通道：总体按金属处理")
        return spin, gap, spin
    vbm_spin = max(per_spin, key=lambda name: per_spin[name].vbm_ev or float("-inf"))
    cbm_spin = min(per_spin, key=lambda name: per_spin[name].cbm_ev or float("inf"))
    vbm = per_spin[vbm_spin].vbm_ev
    cbm = per_spin[cbm_spin].cbm_ev
    if vbm is None or cbm is None:  # pragma: no cover - 非金属通道一定有带边
        spin, gap = min(per_spin.items(), key=lambda item: item[1].gap_ev)
        return spin, gap, spin
    gap_ev = max(cbm - vbm, 0.0)
    direct_values = [
        item.direct_gap_ev for item in per_spin.values() if item.direct_gap_ev is not None
    ]
    direct_gap = min(direct_values) if direct_values else None
    direct_spin = min(
        (item for item in per_spin.values() if item.direct_gap_ev is not None),
        key=lambda item: item.direct_gap_ev or float("inf"),
        default=None,
    )
    gap_type: GapType | None = None
    if gap_ev <= direct_tolerance_ev:
        gap_type = None
    elif direct_gap is not None and abs(gap_ev - direct_gap) <= direct_tolerance_ev:
        gap_type = "direct"
    else:
        gap_type = "indirect"
    overlap = cbm < vbm
    if overlap:
        diagnostics.append(f"跨自旋带边重叠（VBM 在 {vbm_spin}、CBM 在 {cbm_spin}）：按金属处理")
    label = vbm_spin if vbm_spin == cbm_spin else f"{vbm_spin}/{cbm_spin}"
    combined = SpinGap(
        spin=label,
        is_metal=overlap,
        gap_ev=gap_ev,
        gap_type=gap_type,
        vbm_ev=vbm,
        cbm_ev=cbm,
        vbm_kpoint_index=per_spin[vbm_spin].vbm_kpoint_index,
        cbm_kpoint_index=per_spin[cbm_spin].cbm_kpoint_index,
        direct_gap_ev=direct_gap,
        direct_kpoint_index=direct_spin.direct_kpoint_index if direct_spin else None,
    )
    return label, combined, cbm_spin


def assign_kpoint_labels(
    bands: BandStructure,
    vertices: Sequence[tuple[Sequence[float], str]],
    *,
    tolerance: float = 1e-4,
) -> tuple[list[str], list[str]]:
    """把线模式 KPOINTS 的高对称顶点名**按坐标**贴到 EIGENVAL 的 k 点上。

    EIGENVAL 不写 Γ/X/L，所以标签只能从 KPOINTS 反推；两边靠**分数坐标**对齐，
    不靠"第几个转向处"——VASP 每段的点数由密度取整，按序号切片迟早错位（段与段
    衔接处的重复顶点会把计数整体推后一格）。

    返回 ``(labels, notes)``：``labels`` 与 ``bands.kpoints`` 同长、无标签处是空串；
    ``notes`` 记录对不上的顶点（例如用户 KPOINTS 与 EIGENVAL 不是同一次计算）。
    一个顶点都对不上时抛 ``ValueError``——那说明两份文件根本不配套，静默画一张
    没有标签的图会把问题藏起来。
    """
    labels = ["" for _ in range(bands.n_kpoints)]
    notes: list[str] = []
    matched = 0
    # 顶点必须**按路径顺序**落位：Γ 在一条路径里出现多次（Γ→X…→Γ→L…），全局找
    # "最近的 k 点"会让每个 Γ 都贴到第 0 个点上（重复标签静默丢一半）。所以用游标
    # 只往后找——这也正好是"KPOINTS 顶点序列 = 路径顺序"这个前提的直接表达。
    cursor = 0
    for coordinate, label in vertices:
        best_index, best_error = -1, float("inf")
        for index in range(cursor, bands.n_kpoints):
            point = bands.kpoints[index]
            error = max(
                abs(float(point[axis]) - float(coordinate[axis]))
                for axis in range(min(3, len(point), len(coordinate)))
            )
            if error < best_error:
                best_index, best_error = index, error
        if best_index >= 0 and best_error <= tolerance:
            matched += 1
            cursor = best_index + 1
            if not labels[best_index]:
                labels[best_index] = label or f"k{best_index}"
            elif labels[best_index] != label:
                notes.append(
                    f"k 点 {best_index} 同时被标成 {labels[best_index]} 与 {label}"
                    "（等价顶点，保留第一个标签）"
                )
        else:
            notes.append(
                f"顶点 {label or '?'}（{', '.join(f'{value:.4f}' for value in coordinate[:3])}）"
                f"在 EIGENVAL 里找不到对应 k 点（最近差 {best_error:.2e}）"
            )
    if matched == 0:
        raise ValueError(
            "KPOINTS 的高对称顶点与 EIGENVAL 的 k 点一个都对不上："
            "两份文件不是同一次计算（或 KPOINTS 不是线模式）"
        )
    return labels, notes


def with_kpoint_labels(
    bands: BandStructure,
    vertices: Sequence[tuple[Sequence[float], str]],
    *,
    tolerance: float = 1e-4,
) -> tuple[BandStructure, list[str]]:
    """返回带标签的新 ``BandStructure``（原对象不改）+ 对齐说明。"""
    labels, notes = assign_kpoint_labels(bands, vertices, tolerance=tolerance)
    return bands.model_copy(update={"kpoint_labels": labels}), notes
