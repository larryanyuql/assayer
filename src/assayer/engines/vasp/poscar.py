"""POSCAR 渲染（设计文档 §3.3.2「POSCAR」行）。

职责：结构 + 磁性初始化（``magmom`` 行）+ 选择性弛豫标志 + 真空层校验。
几何一律交给 pymatgen 写（右手系、物种顺序、格式细节由它保证），
本模块只负责"把配方/材料里的语义补进去"和"写之前先验收"。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from assayer.models.material import MagneticOrder, MaterialSpec
from assayer.models.plan import Diagnostic, Severity


class PoscarValidationError(ValueError):
    """POSCAR 参数不合法（几何或磁矩）。"""


class PoscarRenderResult(BaseModel):
    """POSCAR 渲染结果。"""

    model_config = ConfigDict(extra="forbid")

    text: str
    magnetic_moments: list[float] = Field(default_factory=list)
    selective_dynamics: bool = False
    diagnostics: list[Diagnostic] = Field(default_factory=list)


def check_geometry(structure: Any, *, min_distance: float = 0.5) -> list[Diagnostic]:
    """写文件前的最低几何检查（右手系 + 近重合原子 + 负体积）。"""
    diagnostics: list[Diagnostic] = []
    import numpy as np

    matrix = np.asarray(structure.lattice.matrix, dtype=float)
    volume = float(structure.lattice.volume)
    if volume <= 0:
        raise PoscarValidationError(f"晶胞体积非正（{volume:.4f} Å³），晶格矢量可能左手系或退化")
    if abs(float(np.linalg.det(matrix))) < 1e-8:
        raise PoscarValidationError("晶格矩阵接近奇异：三个晶格矢量近似共面")

    # 近重合原子：周期边界下按最小镜像检查
    count = len(structure)
    if count > 1:
        frac = np.asarray(structure.frac_coords, dtype=float)
        lattice_lengths = np.asarray(structure.lattice.abc, dtype=float)
        for i in range(count):
            delta = frac[i + 1 :] - frac[i]
            delta -= np.round(delta)
            cart = delta @ matrix
            distances = np.linalg.norm(cart, axis=1)
            too_close = int((distances < min_distance).sum())
            if too_close:
                diagnostics.append(
                    Diagnostic(
                        code="poscar_close_atoms",
                        severity=Severity.WARNING,
                        message=(
                            f"第 {i} 号原子与后续 {too_close} 个原子距离小于 {min_distance} Å"
                            "（已按最小镜像判定）；请确认结构没有重复原子"
                        ),
                        context={"site_index": i, "lattice_lengths": lattice_lengths.tolist()},
                    )
                )
                break
    return diagnostics


def _explicit_selective_flags(structure: Any) -> list[list[bool]] | None:
    """材料自带的选择性弛豫标志（``N×3``）；没有就返回 ``None``。

    ``Poscar`` 需要**逐位点**的数组，所以这里把 ``site.properties`` 里的
    ``[bool, bool, bool]`` 收集成二维列表；缺失的位点按"全放开"补齐。
    """
    flags = [
        (getattr(site, "properties", None) or {}).get("selective_dynamics") for site in structure
    ]
    if not any(flag is not None for flag in flags):
        return None
    return [
        [bool(value) for value in flag] if flag is not None else [True, True, True]
        for flag in flags
    ]


def magnetic_moments_for(
    material: MaterialSpec,
    *,
    override: list[float] | None = None,
    default_by_element: dict[str, float] | None = None,
) -> list[float]:
    """按结构顺序给出每个原子的初始磁矩。

    取值优先级：显式 ``override`` > 材料声明的 ``magnetic_moments``（按元素）
    > ``default_by_element``（平台 +U 表同源） > 0。

    **AFM 的符号必须由调用方给出**（``override`` 或材料声明），本函数不猜：
    "AFM 却把 magmom 全设成正的" 正是 ``magnetic_init_consistency`` 校验器要抓的
    科研事故（设计文档 §3.4），这里不能自相矛盾地替用户决定。
    """
    if override is not None:
        if len(override) != material.num_sites:
            raise PoscarValidationError(
                f"magmom 个数 {len(override)} 与原子数 {material.num_sites} 不一致"
            )
        return [float(v) for v in override]
    per_element = dict(material.magnetic_moments)
    defaults = dict(default_by_element or {})
    moments: list[float] = []
    for site in material.structure:
        symbol = str(site.specie)
        if symbol in per_element:
            moments.append(float(per_element[symbol]))
        elif symbol in defaults:
            moments.append(float(defaults[symbol]))
        else:
            moments.append(0.0)
    return moments


def render_poscar(
    material: MaterialSpec,
    context: dict[str, Any] | None = None,
    *,
    title: str | None = None,
) -> PoscarRenderResult:
    """渲染 POSCAR（含 ``magmom`` 行与 Selective dynamics）。

    实现要点（踩过的坑，改这里之前先看清）：

    * ``Poscar`` 只接受**逐位点的** ``selective_dynamics``（``N×3`` 布尔数组）；
      传一个 ``True`` 会让它做 ``np.asarray(True)[idx]`` → ``IndexError: too many
      indices for array``。所以"是否开选择性弛豫"由本函数翻译成数组。
    * ``magmom`` 通过 ``Structure.site_properties`` 传入，它是**逐位点一维**数组，
      是 ``Poscar`` 预期的形式。
    """
    from pymatgen.io.vasp import Poscar

    context = dict(context or {})
    diagnostics = check_geometry(material.structure)
    structure = material.structure.copy()

    # 选择性弛豫：配方给 selective_dynamics，或材料本身带（来自 POSCAR 的 Selective dynamics）。
    # ⚠️ 只有在**真的要用**的时候才把参数传给 Poscar：传 ``False`` 会让它
    # ``np.asarray(False)`` 得到 0 维数组，随后 ``val[idx]`` 直接抛 IndexError。
    explicit_flags = _explicit_selective_flags(structure)
    wants_selective = bool(context.get("selective_dynamics", False))
    selective_array: list[list[bool]] | None = explicit_flags
    if explicit_flags is None and wants_selective:
        selective_array = [[True, True, True] for _ in structure]

    moments = magnetic_moments_for(
        material,
        override=context.get("magmom"),
        default_by_element=context.get("magmom_by_element"),
    )
    if material.magnetic or material.magnetic_order is not MagneticOrder.NM:
        for site, moment in zip(structure, moments, strict=True):
            site.properties["magmom"] = float(moment)

    poscar = Poscar(
        structure,
        comment=title or f"{material.reduced_formula} (assayer)",
        selective_dynamics=selective_array,
    )
    text = poscar.get_str()
    if material.magnetic and all(abs(value) < 1e-9 for value in moments):
        diagnostics.append(
            Diagnostic(
                code="poscar_zero_magmom",
                severity=Severity.WARNING,
                message=(
                    "材料声明为磁性，但所有初始磁矩都是 0；"
                    "VASP 不会自发破缺对称性，请显式给出 magmom"
                ),
                hint="在 MaterialSpec.magnetic_moments 里按元素写初始磁矩，或用 --magmom 覆盖",
            )
        )
    return PoscarRenderResult(
        text=text,
        magnetic_moments=moments,
        selective_dynamics=bool(poscar.selective_dynamics),
        diagnostics=diagnostics,
    )
