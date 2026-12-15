"""校验器：``slab_vacuum`` —— 二维/板层模型真空层不足或未做偶极修正（设计文档 §3.4）。

**跨引擎共享**（P5-01 从 ``engines/vasp/validators/slab.py`` 移来，原位保留
re-export）：判据读的是**结构几何**与配方声明，与引擎无关——VASP 的 POSCAR 与
QE 的 ``CELL_PARAMETERS`` 描述的是同一个板层，真空不够对两者一样致命。

拦截的科研事故：**板层厚度方向没留够真空**。周期性镜像之间的虚假相互作用会让
功函数、吸附能、表面能系统性偏移，而 DFT 程序完全不报错；另一个常见疏漏是漏了
偶极/孤立板层修正（极性表面上下不对称 ⇒ 真空能级倾斜 ⇒ 功函数错）。

判据（阈值可由配方通过 ``vacuum_min`` / ``smear_vacuum_min`` 覆盖，不写死在代码里）：

* 声明为 2D 且 c 轴方向没有 ≥ ``vacuum_min``（默认 15 Å）的真空 → ``error``
* 配方声明的 ``vacuum_thickness`` 大于结构里**实际**的间隙 → ``error``：
  assayer **不会**替你补真空（补了会静默改变结构、连带改变 cache_key 与结果），
  真空必须已经在 POSCAR 里
* 2D 未开偶极修正（``dipole_correction`` / ``LDIPOL``）→ ``warning``
"""

from __future__ import annotations

from typing import Any

from assayer.engines.base import ValidationContext
from assayer.models.material import Dimensionality
from assayer.models.plan import Diagnostic, Severity

#: 板层模型的最小真空层（Å）。设计文档 §5「表面/界面」行：真空层 ≥15 Å
DEFAULT_VACUUM_MIN = 15.0


def validate_slab_vacuum(context: ValidationContext) -> list[Diagnostic]:
    """检查板层模型的真空层是否足够、声明值是否与实际间隙一致、偶极修正是否开。

    只对 ``Dimensionality.LAYER_2D`` 生效；判据读结构几何与配方声明，与引擎无关。
    """
    diagnostics: list[Diagnostic] = []
    material = context.material
    parameters = context.parameters
    if material.dimensionality is not Dimensionality.LAYER_2D:
        return diagnostics

    vacuum_min = _number(parameters.get("vacuum_min")) or DEFAULT_VACUUM_MIN
    declared_vacuum = _number(parameters.get("vacuum_thickness"))
    lattice = material.structure.lattice
    lengths = [float(v) for v in lattice.abc]
    # 真空沿着"最长的那个周期方向"（板层模型的 c 轴）；用实际间隙而不是晶格常数，
    # 因为初始 POSCAR 里可能已经含真空，也可能不含。
    axis = max(range(3), key=lambda i: lengths[i])
    structural_gap = _structural_gap(material, axis)

    if declared_vacuum is not None and declared_vacuum > structural_gap + 0.5:
        # 以前这里取 max(结构间隙, 声明值)，等于"声明多少就通过多少"——而渲染器
        # 从来不会补真空，于是配方写 15 Å、结构只有 3 Å 也照样放行（2026-11-22 修）。
        diagnostics.append(
            Diagnostic(
                code="slab_vacuum_declared_exceeds_structure",
                severity=Severity.ERROR,
                message=(
                    f"配方声明真空 {declared_vacuum:.1f} Å，但结构沿 {('abc'[axis])} 轴的实际间隙"
                    f"只有 {structural_gap:.1f} Å：assayer **不会**替你补真空"
                    "（补了会静默改变结构，cache_key 与结果都对不上）"
                ),
                hint="把板层 POSCAR 的对应晶格常数拉长到「原子厚度 + 真空」，或在建模阶段就补好",
                context={
                    "declared_vacuum": declared_vacuum,
                    "structural_gap": round(structural_gap, 3),
                    "axis": "abc"[axis],
                },
            )
        )

    if structural_gap + 1e-6 < vacuum_min:
        diagnostics.append(
            Diagnostic(
                code="slab_vacuum_insufficient",
                severity=Severity.ERROR,
                message=(
                    f"板层模型沿 {('abc'[axis])} 轴的有效真空约 {structural_gap:.1f} Å，"
                    f"低于要求的 {vacuum_min:.1f} Å：周期镜像间的虚假相互作用会污染"
                    "功函数/吸附能/表面能（VASP 不会报错）"
                ),
                hint=(
                    f"把板层的 POSCAR 相应晶格常数加长到留出 ≥ {vacuum_min:.0f} Å 真空；"
                    "配方里的 vacuum_thickness 只是**要求**，不会替你补"
                ),
                context={
                    "effective_vacuum": round(structural_gap, 3),
                    "declared_vacuum": declared_vacuum,
                    "vacuum_min": vacuum_min,
                    "axis": "abc"[axis],
                },
            )
        )
    elif declared_vacuum is not None and declared_vacuum + 1e-6 < vacuum_min:
        diagnostics.append(
            Diagnostic(
                code="slab_vacuum_declared_small",
                severity=Severity.ERROR,
                message=(
                    f"配方声明的真空层 {declared_vacuum:.1f} Å 低于 {vacuum_min:.1f} Å"
                    "（虽然当前结构本身够宽，但补齐逻辑会按声明值来）"
                ),
                hint=f"把 vacuum_thickness 提到 ≥ {vacuum_min:.0f} Å",
                context={"declared_vacuum": declared_vacuum, "vacuum_min": vacuum_min},
            )
        )

    dipole = parameters.get("dipole_correction")
    ldipol = parameters.get("LDIPOL")
    if not _truthy(dipole) and not _truthy(ldipol):
        diagnostics.append(
            Diagnostic(
                code="slab_dipole_correction_missing",
                severity=Severity.WARNING,
                message=(
                    "板层模型未开偶极修正：上下表面不等价时真空能级会倾斜，"
                    "功函数与吸附能会系统性偏移"
                ),
                hint=(
                    "非对称板层建议 dipole_correction: true"
                    "（VASP 渲染成 LDIPOL/IDIPOL，QE 渲染成 assume_isolated='2D'）"
                ),
                context={"dipole_correction": dipole, "LDIPOL": ldipol},
            )
        )
    return diagnostics


def _structural_gap(material: Any, axis: int) -> float:
    """沿该轴方向的"实空间间隙"：晶格长度 − 原子在该方向的投影跨度。"""
    try:
        matrix = material.structure.lattice.matrix
        projections = [
            sum(float(site.frac_coords[i]) * float(matrix[i][axis]) for i in range(3))
            for site in material.structure
        ]
    except Exception:  # pragma: no cover - 结构退化
        return float(material.structure.lattice.abc[axis])
    if not projections:
        return float(material.structure.lattice.abc[axis])
    span = max(projections) - min(projections)
    return max(0.0, float(material.structure.lattice.abc[axis]) - span)


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"true", "t", ".true.", "1", "yes", "on"}


__all__ = ["DEFAULT_VACUUM_MIN", "validate_slab_vacuum"]
