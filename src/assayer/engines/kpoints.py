"""引擎无关的 k 点网格：倒格矢长度 → Monkhorst-Pack 网格（共享公式）。

**为什么要有这个模块（P5-01）**：公式 ``N_i = max(1, ceil(density × |a_i*|))``
不是一个引擎的实现细节，而是**全系统对"k 点密度"的定义**——``kpoint_density``
校验器、选择器打分、以及两个引擎的输入渲染必须用同一个公式，否则"打分说够密、
渲出来的网格却不够"这种分叉会静默发生（``registry/schema.py`` 的注释里把这类
"两套略有差异的规则"列为明确要避免的反模式）。

VASP 侧的 ``engines/vasp/kpoints.py`` 与 QE 侧的 ``engines/plugins/qe/adapter.py``
（``_resolve_kpoint_grid``）都从这里取网格；``KpointsValidationError`` 的类身份
也保持不变（VASP 那边是 re-export，所以既有 ``except`` 子句照旧生效）。
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from assayer.models.plan import Diagnostic, Severity

#: 网格上限：单方向超过这个值几乎总是写错了密度（比如把 1/Å 当成 nm⁻¹）
MAX_GRID = 64


class KpointsValidationError(ValueError):
    """k 点参数不合法。"""


class KpointGrid(BaseModel):
    """一次 k 网格计算的结果与依据。"""

    model_config = ConfigDict(extra="forbid")

    grid: tuple[int, int, int]
    reciprocal_lengths: tuple[float, float, float]
    density: float
    scheme: str
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0)
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def effective_density(self) -> float:
        """实际达到的密度（每 Å⁻¹）——用于校验器复核是否达标。"""
        return min(
            grid_value / length if length > 0 else float("inf")
            for grid_value, length in zip(self.grid, self.reciprocal_lengths, strict=True)
        )


def reciprocal_lengths(structure: Any) -> tuple[float, float, float]:
    """倒格矢长度（Å⁻¹，不含 2π）。

    **矩阵方向（B-2 修复）**：``lattice.matrix`` 的**行**是正格矢 ``a_i``。
    倒格矢 ``b_k`` 由 ``a_i · b_k = δ_ik`` 定义；若 ``B`` 的行是 ``b_k``，则
    ``A · Bᵀ = I``，即 ``B = inv(A)ᵀ`` —— **inv(A)ᵀ 的行**才是倒格矢
    （等价地说，inv(A) 的列）。因此 ``|b_i|`` 是**行**范数
    ``norm(reciprocal[i, :])``，与 pymatgen 的 ``reciprocal_lattice.abc / 2π``
    以及 ``1 / d_hkl(e_i)``（(100)/(010)/(001) 面间距的倒数）一致。

    旧实现取的是**列**范数 ``norm(reciprocal[:, i])``（= inv(A) 的行），把不同
    倒格矢的分量错位拼接成"长度"。立方/四方/正交晶胞的 ``inv(A)`` 是对角阵，
    行列范数相同 ⇒ 只用 Si/Al 这类正交基准永远发现不了；六方（a=b 等价轴
    拿到不同网格数）、单斜、三斜则系统性偏斜，且校验器曾复制同一错公式，
    错网格复核时"自洽"放行——既算错又查不出来。

    用 ``np.atleast_2d`` 包一层：不同 pymatgen/numpy 组合下
    ``Lattice.matrix`` 可能是 (3,3)、可能是嵌套的 object 数组，
    甚至退化成 0 维；这里统一成二维再求逆，避免"看起来成功的静默错误"。
    """
    import numpy as np

    matrix = np.atleast_2d(np.asarray(structure.lattice.matrix, dtype=float))
    if matrix.shape != (3, 3):
        matrix = np.array(
            [[float(v) for v in row] for row in np.asarray(structure.lattice.matrix).tolist()],
            dtype=float,
        )
    reciprocal = np.linalg.inv(matrix).T
    # reciprocal 的第 i 行才是倒格矢 b_i（推导见 docstring）；取列范数会把
    # b_1/b_2/b_3 的分量错位拼接，六方/单斜晶胞的 k 网格因此系统性偏斜。
    return (
        float(np.linalg.norm(reciprocal[0, :])),
        float(np.linalg.norm(reciprocal[1, :])),
        float(np.linalg.norm(reciprocal[2, :])),
    )


def densify_grid(
    structure: Any,
    density: float,
    *,
    scheme: str = "auto_density",
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
    gamma_centered: bool = True,
    grid_override: tuple[int, int, int] | None = None,
) -> KpointGrid:
    """把 k 点密度（Å⁻¹）换算成 Monkhorst-Pack 网格。"""
    if density <= 0:
        raise KpointsValidationError(f"k 点密度必须为正，得到 {density}")
    lengths = reciprocal_lengths(structure)
    diagnostics: list[Diagnostic] = []
    if grid_override is not None:
        grid = (
            max(1, int(grid_override[0])),
            max(1, int(grid_override[1])),
            max(1, int(grid_override[2])),
        )
    else:
        grid = (
            max(1, math.ceil(density * lengths[0])),
            max(1, math.ceil(density * lengths[1])),
            max(1, math.ceil(density * lengths[2])),
        )

    capped = (
        min(MAX_GRID, grid[0]),
        min(MAX_GRID, grid[1]),
        min(MAX_GRID, grid[2]),
    )
    if capped != grid:
        diagnostics.append(
            Diagnostic(
                code="kpoint_grid_capped",
                severity=Severity.WARNING,
                message=f"k 网格 {grid} 超过单方向上限 {MAX_GRID}，已裁剪",
                hint="检查密度的量纲（本系统用 Å⁻¹，不是 nm⁻¹）",
                context={"requested": grid, "capped": capped},
            )
        )
    grid = capped

    # Γ 居中（gamma_centered=False）时，偶数网格用 0.5 位移，避免采样点全落在
    # 高对称面上；奇数网格不加位移。
    final_shift = (
        0.5 if (grid[0] % 2 == 0 and not gamma_centered) else shift[0],
        0.5 if (grid[1] % 2 == 0 and not gamma_centered) else shift[1],
        0.5 if (grid[2] % 2 == 0 and not gamma_centered) else shift[2],
    )
    return KpointGrid(
        grid=grid,
        reciprocal_lengths=lengths,
        density=density,
        scheme=scheme,
        shift=final_shift,
        diagnostics=diagnostics,
    )


__all__ = [
    "MAX_GRID",
    "KpointGrid",
    "KpointsValidationError",
    "densify_grid",
    "reciprocal_lengths",
]
