"""校验器：``kpoint_density`` —— k 点密度不足（设计文档 §3.4）。

**跨引擎共享**（P5-01 从 ``engines/vasp/validators/kpoints.py`` 移来，原位保留
re-export）：判据与"密度怎么算"都来自 ``engines/kpoints.py`` 的同一个公式，与引擎无关。

拦截的科研事故：**k 网格太稀导致总能未收敛**。它比截断能更阴：能量看起来
"收敛了"（SCF 残差达标），但网格加密后总能还会继续降，于是同一材料在不同
论文里差几十 meV。

判据：用与渲染器**同一个公式**（``N_i = ceil(density × |a_i*|)``）反算实际
达到的密度，低于目标就报。倒格矢长度直接**复用**
:func:`assayer.engines.kpoints.reciprocal_lengths`（B-2 之前这里复制过同一份
取错矩阵方向的公式：渲染器算错、校验器用同一错长度复核，错网格恰好
"自洽"放行——单一实现正是共享模块存在的理由）。线模式（能带）不做密度
判据——它的点数由路径决定。

网格的读取顺序（两条都保留，因为它们在渲染期可能不同）：

1. 渲染文档里任一截面带的 ``grid``（VASP 的 ``kpoints`` / QE 的 ``k_points``）；
2. 没有时退回引擎写在**已解析参数**里的 ``kpoints_grid``。
"""

from __future__ import annotations

from typing import Any

from assayer.engines.base import ValidationContext
from assayer.engines.kpoints import reciprocal_lengths
from assayer.models.material import Dimensionality
from assayer.models.plan import Diagnostic, Severity

#: 低于目标密度的这个比例就报 error（而不是"差一点也放过"）
HARD_TOLERANCE = 0.75


def validate_kpoint_density(context: ValidationContext) -> list[Diagnostic]:
    """用渲染器同一公式反算 k 网格的实际密度，低于目标就报。

    ``line`` / ``explicit`` 方案跳过（点数由路径或显式列表决定）；读不到网格时只报
    ``warning`` 而不是假装通过。
    """
    diagnostics: list[Diagnostic] = []
    target = context.kpoint_density_target
    if target is None or target <= 0:
        return diagnostics

    render_doc = context.render_doc or {}
    payload = _kpoints_payload(render_doc)
    scheme = str(
        payload.get("scheme") or context.parameters.get("kpoints_scheme") or "auto_density"
    )
    if scheme in {"line", "explicit"}:
        return diagnostics

    grid = _grid_from_payload(payload) or _grid_from_parameters(context.parameters)
    if grid is None:
        diagnostics.append(
            Diagnostic(
                code="kpoint_density_unknown",
                severity=Severity.WARNING,
                message="无法从渲染文档或参数里读出 k 网格，跳过密度校验",
                context={"scheme": scheme},
            )
        )
        return diagnostics

    lengths = _reciprocal_lengths(context)
    if lengths is None:
        return diagnostics
    axes = [0, 1, 2]
    if context.material.dimensionality is Dimensionality.LAYER_2D:
        # 板层：真空方向**不应该**有 k 点（那个方向没有色散），拿它去比密度
        # 等于要求给真空采样。只按面内两个方向判（渲染器也把该方向的网格设成 1）。
        lattice_lengths = [float(v) for v in context.material.structure.lattice.abc]
        axes.remove(max(range(3), key=lambda index: lattice_lengths[index]))
    effective = min(grid[i] / lengths[i] if lengths[i] > 0 else float("inf") for i in axes)
    if effective + 1e-9 >= target:
        return diagnostics

    severity = Severity.ERROR if effective < target * HARD_TOLERANCE else Severity.WARNING
    requested = _number(payload.get("density"))
    hint = "提高配方里的 kpoints.density"
    if requested:
        hint = (
            f"把 kpoints.density 从 {requested:.0f} 提到约 "
            f"{requested * target / max(effective, 1e-9):.0f} Å⁻¹"
        )
    diagnostics.append(
        Diagnostic(
            code="kpoint_density",
            severity=severity,
            message=(
                f"k 网格 {grid} 的实际密度 {effective:.1f} Å⁻¹ 低于目标 {target:.1f} Å⁻¹"
                "；k 点不足会让总能系统性偏高（且 SCF 残差看不出问题）"
            ),
            hint=hint,
            context={
                "grid": list(grid),
                "effective_density": round(effective, 3),
                "target": target,
                "reciprocal_lengths": [round(v, 4) for v in lengths],
            },
        )
    )
    return diagnostics


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _kpoints_payload(render_doc: dict[str, Any]) -> dict[str, Any]:
    """找渲染文档里承载 k 点的那个截面（按 kind 名认，不按文件顺序）。"""
    for document in render_doc.get("files", []):
        for section in document.get("sections", []):
            if section.get("kind") in {"kpoints", "k_points"}:
                return dict(section.get("payload") or {})
    return {}


def _grid_from_payload(payload: dict[str, Any]) -> tuple[int, int, int] | None:
    grid = payload.get("grid")
    if isinstance(grid, (list, tuple)) and len(grid) == 3:
        try:
            return (int(grid[0]), int(grid[1]), int(grid[2]))
        except (TypeError, ValueError):
            return None
    return None


def _grid_from_parameters(parameters: dict[str, Any]) -> tuple[int, int, int] | None:
    grid = parameters.get("kpoints_grid")
    if isinstance(grid, (list, tuple)) and len(grid) == 3:
        try:
            return (int(grid[0]), int(grid[1]), int(grid[2]))
        except (TypeError, ValueError):
            return None
    return None


def _reciprocal_lengths(context: ValidationContext) -> tuple[float, float, float] | None:
    """复用 :func:`assayer.engines.kpoints.reciprocal_lengths`（单一实现）。

    只保留 try/except 的退化保护：数值退化（奇异矩阵等）时返回 ``None``，
    校验器跳过密度判据并已有各自的告警路径，而不是把校验器变成崩溃点。
    """
    try:
        return reciprocal_lengths(context.material.structure)
    except Exception:  # pragma: no cover - 数值退化
        return None


__all__ = ["HARD_TOLERANCE", "validate_kpoint_density"]
