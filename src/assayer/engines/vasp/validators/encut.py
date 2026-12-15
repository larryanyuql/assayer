"""校验器：``encut_sufficiency`` —— ENCUT 低于赝势推荐 ENMAX（设计文档 §3.4）。

拦截的科研事故：**ENCUT 不足会让能量/应力系统性错误，而 VASP 只打一行 warning**。
典型现象是"同一体系换台机器结果差几十 meV"，因为两边 INCAR 的 ENCUT 不同。

判据（正例必须通过、反例必须被拦）：

* ``ENCUT < max(ENMAX)`` → ``error``（必须阻断）
* ``ENCUT < 1.0 × ENMAX`` 但 ≥ ENMAX 且 < 1.3 × ENMAX → ``warning``（体积弛豫建议 1.3）
* 缺 ENMAX 数据 → ``warning``（不能假装通过）
"""

from __future__ import annotations

from typing import Any

from assayer.engines.base import ValidationContext
from assayer.models.plan import Diagnostic, Severity

#: 体积弛豫（ISIF ≥ 3）建议的 ENCUT 余量（设计文档 §5 结构优化行的陷阱说明）
RELAX_ENCUT_FACTOR = 1.3


def validate_encut_sufficiency(context: ValidationContext) -> list[Diagnostic]:
    """检查 ``ENCUT`` 是否达到赝势推荐 ``ENMAX``（体积弛豫要求 1.3 倍）。

    低于 ``ENMAX`` 报 ``error``，介于 1.0–1.3 倍报 ``warning``，缺 ``ENMAX`` 数据
    报 ``warning``——最后一条是"不能假装通过"：没有数据不等于数值足够。
    """
    diagnostics: list[Diagnostic] = []
    parameters: dict[str, Any] = context.parameters
    encut = _number(_get(parameters, "ENCUT"))
    if encut is None or (isinstance(_get(parameters, "ENCUT"), str)):
        diagnostics.append(
            Diagnostic(
                code="encut_unresolved",
                severity=Severity.ERROR,
                message="ENCUT 未解析成确定值（渲染前必须由引擎把 auto 解析掉）",
                hint="检查 ENMAX 索引是否覆盖了所有元素",
                context={"step": context.step.id if context.step else None},
            )
        )
        return diagnostics

    if not context.enmax:
        diagnostics.append(
            Diagnostic(
                code="encut_no_enmax_reference",
                severity=Severity.WARNING,
                message=f"没有 ENMAX 参照数据，无法确认 ENCUT={encut} 是否充分",
                hint="配置 POTCAR_ROOT 或用 assayer doctor --write-enmax-index 生成索引",
                context={"encut": encut},
            )
        )
        return diagnostics

    highest = max(context.enmax.values())
    worst_element = max(context.enmax, key=lambda k: context.enmax[k])
    if encut + 1e-9 < highest:
        diagnostics.append(
            Diagnostic(
                code="encut_sufficiency",
                severity=Severity.ERROR,
                message=(
                    f"ENCUT={encut:.0f} eV 低于赝势推荐值 {highest:.0f} eV"
                    f"（元素 {worst_element}）；截断能不足会让能量与应力系统性错误"
                ),
                hint=f"把 ENCUT 提到 ≥ {highest:.0f} eV（建议 {highest * RELAX_ENCUT_FACTOR:.0f} eV）",
                context={"encut": encut, "enmax_max": highest, "element": worst_element},
            )
        )
    elif encut + 1e-9 < highest * RELAX_ENCUT_FACTOR and _is_relaxation(parameters):
        diagnostics.append(
            Diagnostic(
                code="encut_relax_margin",
                severity=Severity.WARNING,
                message=(
                    f"体系在放开晶胞弛豫（ISIF={_get(parameters, 'ISIF')}），"
                    f"ENCUT={encut:.0f} eV 低于建议的 {highest * RELAX_ENCUT_FACTOR:.0f} eV"
                    "（1.3×ENMAX）：Pulay 应力误差会影响晶格常数"
                ),
                hint="体积弛豫建议 ENCUT ≥ 1.3×ENMAX",
                context={"encut": encut, "recommended": highest * RELAX_ENCUT_FACTOR},
            )
        )
    return diagnostics


def _is_relaxation(parameters: dict[str, Any]) -> bool:
    isif = _number(_get(parameters, "ISIF"))
    nsw = _number(_get(parameters, "NSW"))
    if isif is not None and isif >= 3:
        return True
    return bool(nsw is not None and nsw > 0 and isif is not None)


def _get(parameters: dict[str, Any], name: str) -> Any:
    for key, value in parameters.items():
        if key.upper() == name.upper():
            return value
    return None


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
