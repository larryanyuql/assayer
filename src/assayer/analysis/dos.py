"""DOS 的派生量（任务 P3-01）：费米能级处的态密度、积分态数、DOS 口径的带隙。

为什么 DOS 还要单独算一次带隙：能带路径只采样高对称线，带边极值可能落在两条
路径之间；DOS 是在整个布里渊区上积分的，两者给出一致结论才算"带隙判定被交叉
验证"。这个函数不替代 ``analysis/band.py``，它的用途是**核对**。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from assayer.models.electronic import DosData


class DosGap(BaseModel):
    """DOS 口径的带隙（带边能量 + 是否金属），或者**显式的"无法判定"**。

    调用方契约（A-3）：``gap_ev=0.0`` 只表示"确实测到带隙为零"（金属/零带隙，
    此时 ``is_metal`` 为真或为假但带边都落在窗口内）；"能量窗口一侧没有态"这类
    **没有证据**的情形一律给 ``undetermined=True`` + ``reason``，此时
    ``gap_ev``/``is_metal``/``vbm_ev``/``cbm_ev`` 全为 ``None``——绝不再用
    ``0.0``/``False`` 冒充结论（旧实现会把宽禁带绝缘体报成"DOS 带隙 0.0000 eV（非金属）"）。
    """

    model_config = ConfigDict(extra="forbid")

    gap_ev: float | None = Field(
        ge=0.0, description="DOS 口径的带隙（eV）；undetermined 时为 None，不是 0"
    )
    is_metal: bool | None = Field(
        default=None, description="是否金属；undetermined 时为 None（无证据不下结论）"
    )
    undetermined: bool = Field(
        default=False, description="无法判定（能量窗口一侧无态）：此时其余结论字段均为 None"
    )
    reason: str | None = Field(default=None, description="undetermined 的原因（给 CLI/JSON 渲染）")
    vbm_ev: float | None = None
    cbm_ev: float | None = None
    efermi: float | None = None
    density_at_efermi: float | None = None
    tolerance: float = 1e-3


def dos_at_energy(dos: DosData, energy: float, *, spin: str = "up") -> float:
    """线性插值取 ``energy`` 处某自旋通道的总 DOS（越界返回 0）。"""
    values = dos.total.get(spin)
    if not values:
        return 0.0
    energies = dos.energies
    if energy <= energies[0] or energy >= energies[-1]:
        return 0.0
    index = _bisect(energies, energy)
    left = max(index - 1, 0)
    right = min(index, len(energies) - 1)
    if right == left:
        return float(values[left])
    span = energies[right] - energies[left]
    if span <= 0:
        return float(values[left])
    weight = (energy - energies[left]) / span
    return float(values[left] * (1.0 - weight) + values[right] * weight)


def integrated_at(dos: DosData, energy: float, *, spin: str = "up") -> float:
    """取 ``energy`` 处的积分 DOS（用 VASP 写出的积分列插值，不重新积分）。"""
    values = dos.integrated.get(spin)
    if not values:
        return 0.0
    energies = dos.energies
    if energy <= energies[0]:
        return float(values[0])
    if energy >= energies[-1]:
        return float(values[-1])
    index = _bisect(energies, energy)
    left = max(index - 1, 0)
    right = min(index, len(energies) - 1)
    if right == left:
        return float(values[left])
    span = energies[right] - energies[left]
    weight = 0.0 if span <= 0 else (energy - energies[left]) / span
    return float(values[left] * (1.0 - weight) + values[right] * weight)


def total_dos_across_spins(dos: DosData) -> list[float]:
    """两通道求和后的总态密度（自旋极化时判金属/带隙都该看这个）。

    为什么不能只看 ``up``：**半金属**（如 CrO2、部分 Heusler）在一个通道里是绝缘的、
    另一个通道有费米面——只看 ``up`` 会把它判成绝缘体。真实 Fe 样本两个通道都是金属，
    所以这个错在 bcc Fe 上看不出来，换一个半金属就会错。
    """
    channels = list(dos.total.values())
    if not channels:
        return []
    if len(channels) == 1:
        return list(channels[0])
    return [sum(values[index] for values in channels) for index in range(dos.nedos)]


def _interp_series(energies: list[float], values: list[float], energy: float) -> float:
    """在给定能量网格上线性插值（越界返回 0，与 :func:`dos_at_energy` 同口径）。"""
    if not values or not energies:
        return 0.0
    if energy <= energies[0] or energy >= energies[-1]:
        return 0.0
    index = _bisect(energies, energy)
    left = max(index - 1, 0)
    right = min(index, len(energies) - 1)
    if right == left:
        return float(values[left])
    span = energies[right] - energies[left]
    if span <= 0:
        return float(values[left])
    weight = (energy - energies[left]) / span
    return float(values[left] * (1.0 - weight) + values[right] * weight)


def gap_from_dos(
    dos: DosData,
    *,
    tolerance: float = 1e-3,
    spin: str | None = None,
) -> DosGap:
    """从总 DOS 判带隙：从费米能级向两侧找第一处态密度超过 ``tolerance`` 的能量。

    ``spin=None``（默认）用**两通道求和**作为总量：这是判"金属/绝缘"的正确口径。
    显式给 ``spin`` 时只看那一个通道（半金属分析、单通道核对时用）。

    调用方契约（A-3）：能量窗口在费米能级任一**侧**完全没有态时，返回
    ``DosGap(undetermined=True, reason=..., gap_ev=None, is_metal=None)``；
    这种情形说明 DOSCAR 的 EMIN/EMAX 截断了带边、或费米能落在窗口外，
    不能给出带隙数值，也不能据此断言"非金属"。CLI 必须把它渲染成"不确定"，
    不得回退成 0.0 eV（见 ``summarize_dos`` 的 ``undetermined`` 字段）。
    """
    if dos.efermi is None:
        raise ValueError("DOSCAR 没有可信的费米能，无法用 DOS 判带隙")
    efermi = float(dos.efermi)
    if spin is None:
        values = total_dos_across_spins(dos)
        at_fermi = _interp_series(dos.energies, values, efermi)
    else:
        if spin not in dos.total:
            raise ValueError(f"DOS 里没有自旋通道 {spin!r}；可用 {sorted(dos.total)}")
        values = dos.total[spin]
        at_fermi = dos_at_energy(dos, efermi, spin=spin)
    if at_fermi > tolerance:
        return DosGap(
            gap_ev=0.0,
            is_metal=True,
            efermi=efermi,
            density_at_efermi=at_fermi,
            tolerance=tolerance,
        )

    occupied_indices = [
        index
        for index, energy in enumerate(dos.energies)
        if energy < efermi and values[index] > tolerance
    ]
    empty_indices = [
        index
        for index, energy in enumerate(dos.energies)
        if energy > efermi and values[index] > tolerance
    ]
    if not occupied_indices or not empty_indices:
        # 一侧完全无态：能量窗口被 EMIN/EMAX 截断，或 E_F 落在窗口外。
        # 没有证据能判带隙，也不能据此说"非金属"——显式返回"无法判定"。
        return DosGap(
            gap_ev=None,
            is_metal=None,
            undetermined=True,
            reason="窗口一侧无态：能量窗口被 EMIN/EMAX 截断，或 E_F 落在窗口外",
            efermi=efermi,
            density_at_efermi=at_fermi,
            tolerance=tolerance,
        )
    vbm = dos.energies[max(occupied_indices)]
    cbm = dos.energies[min(empty_indices)]
    return DosGap(
        gap_ev=max(cbm - vbm, 0.0),
        is_metal=False,
        vbm_ev=vbm,
        cbm_ev=cbm,
        efermi=efermi,
        density_at_efermi=at_fermi,
        tolerance=tolerance,
    )


def summarize_dos(dos: DosData, *, tolerance: float = 1e-3) -> dict[str, Any]:
    """给 ``ParsedResult.properties`` 的 DOS 摘要（小、可入库、不放大数组）。

    ``gap_from_dos`` 子字典始终带 ``undetermined``/``reason`` 两个键（A-3）：
    一侧无态时 ``gap_ev``/``is_metal`` 为 ``None`` 且 ``undetermined=True``，
    下游（CLI/看板）必须据此渲染"不确定"，不得当 0 带隙使用。
    """
    summary: dict[str, Any] = {
        "nedos": dos.nedos,
        "n_ions": dos.n_ions,
        "partial": dos.partial,
        "efermi": dos.efermi,
        "energy_range": [dos.energies[0], dos.energies[-1]] if dos.energies else None,
        "projections": sorted(dos.projection_keys()),
        "species": list(dos.elements),
    }
    if dos.efermi is not None:
        summary["dos_at_efermi"] = {
            spin: dos_at_energy(dos, float(dos.efermi), spin=spin) for spin in dos.spins
        }
        summary["states_at_efermi"] = {
            spin: integrated_at(dos, float(dos.efermi), spin=spin) for spin in dos.spins
        }
        if len(dos.spins) == 2:
            up = summary["dos_at_efermi"].get("up", 0.0)
            down = summary["dos_at_efermi"].get("down", 0.0)
            total = up + down
            summary["spin_polarization_at_efermi"] = 0.0 if total <= 0 else (up - down) / total
        try:
            gap = gap_from_dos(dos, tolerance=tolerance)
        except ValueError:
            gap = None
        if gap is not None:
            summary["gap_from_dos"] = {
                "gap_ev": gap.gap_ev,
                "is_metal": gap.is_metal,
                "undetermined": gap.undetermined,
                "reason": gap.reason,
                "vbm_ev": gap.vbm_ev,
                "cbm_ev": gap.cbm_ev,
            }
    return summary


def _bisect(values: list[float], target: float) -> int:
    """标准库二分（列表已按能量单调递增）。"""
    low, high = 0, len(values) - 1
    while low < high:
        middle = (low + high) // 2
        if values[middle] < target:
            low = middle + 1
        else:
            high = middle
    return low
