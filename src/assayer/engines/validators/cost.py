"""校验器：``cost_guard`` —— 单作业机时预估越界（设计文档 §3.4、§8.1）。

**这是跨引擎共享的实现**（P5-01 起从 ``engines/vasp/validators/cost.py`` 移来，
原位置保留 re-export）：判据读的是平台配额与作业机时预估，与用哪个引擎无关。

与 :mod:`assayer.planner.plan` 里那个同名守卫的**分工**必须清楚，否则两边会打架：

* **本校验器**（引擎侧、单作业、规划期早期）：按 ``resource_profile`` 与平台
  ``resources`` 估算这一个作业的 core·h，超过 ``max_cost_core_hours``
  （平台配额或用户在策略里给的上限，取较小者）就报。
* **planner 的 ``_cost_guard``**（计划侧）：按整份计划的 ``total_core_hours`` 与配额比。
  它能发现"每个作业都不超、加起来超了"的情形，而本校验器看不见总和。

``max_cost_core_hours`` 的用户覆盖来自 :class:`assayer.models.calc.CalcPolicy`，
经参数解析进入 ``parameters``——这样"这次计算最多花多少机时"是可审查的。
"""

from __future__ import annotations

from typing import Any

from assayer.engines.base import ValidationContext
from assayer.models.plan import Diagnostic, Severity


def validate_cost_guard(context: ValidationContext) -> list[Diagnostic]:
    """单作业机时预估是否超过平台配额或用户上限（取两者较小值）。

    与 planner 侧的整计划 ``_cost_guard`` 分工见模块 docstring：这里只看一个作业，
    看不见"每个作业都不超、加起来超了"。
    """
    diagnostics: list[Diagnostic] = []
    limits = dict(context.platform_limits or {})
    counter_hours = _number(context.parameters.get("estimated_core_hours"))
    if counter_hours is None and context.step is not None:
        counter_hours = float(context.step.estimated_core_hours or 0.0)
    if counter_hours is None or counter_hours <= 0:
        return diagnostics

    platform_limit = _number(limits.get("max_cost_core_hours"))
    user_limit = _number(context.parameters.get("max_cost_core_hours"))
    effective = _min_defined(platform_limit, user_limit)
    if effective is None:
        return diagnostics

    if counter_hours > effective:
        source = (
            "用户策略"
            if user_limit is not None and user_limit <= (platform_limit or 1e30)
            else "平台配额"
        )
        diagnostics.append(
            Diagnostic(
                code="cost_guard",
                severity=Severity.ERROR,
                message=(
                    f"单作业预估 {counter_hours:.1f} core·h，超过{source}上限 {effective:.1f} core·h"
                ),
                hint="降低精度档（accuracy=fast）、减少 walltime/节点数，或提高配额",
                context={
                    "estimated_core_hours": round(counter_hours, 4),
                    "limit": effective,
                    "limit_source": source,
                },
            )
        )
    elif counter_hours > 0.8 * effective:
        diagnostics.append(
            Diagnostic(
                code="cost_guard_near_limit",
                severity=Severity.WARNING,
                message=(
                    f"单作业预估 {counter_hours:.1f} core·h 已用掉上限 {effective:.1f} core·h "
                    "的 80%：留给前置/重算的余量不多"
                ),
                hint="如需重试或续算，请预留配额",
                context={"estimated_core_hours": round(counter_hours, 4), "limit": effective},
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


def _min_defined(*values: float | None) -> float | None:
    defined = [v for v in values if v is not None]
    return min(defined) if defined else None


__all__ = ["validate_cost_guard"]
