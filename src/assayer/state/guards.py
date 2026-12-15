"""架构判据的运行时守卫（把"规矩"变成会抛异常的代码）。

这里集中两条最容易在压力下被绕过的判据：

* **全局判据 4**：``converged = false`` 一律不写结果库
  （:func:`require_converged`，被 ``state.store`` 与 ``state.cache`` 共同调用）；
* **全局判据 2**：任何提交路径都不得绕过 ``plan()``
  （:func:`require_planned`，提交前检查计划确实存在且没有阻断性诊断）。
"""

from __future__ import annotations

from typing import Any

from assayer.models.result import ParsedResult


class ConvergenceGuardError(ValueError):
    """试图把未收敛结果写入结果库（CAS 或 SQLite）。"""


class PlanGuardError(RuntimeError):
    """提交路径试图绕过 plan()，或计划带阻断性诊断。"""


class QuotaExceededError(RuntimeError):
    """本次要提交的作业预估机时超出平台配额（P2-04「超配额直接拒绝」）。"""


def require_converged(result: ParsedResult, *, where: str) -> None:
    """非收敛结果一律拒绝（全局判据 4）。

    ``failure_reason`` 会被带进异常消息——失败也要**可解释**，
    否则使用者只会看到"没写库"，却不知道为什么。
    """
    if not result.is_cacheable:
        reason = getattr(result, "failure_reason", None) or "未收敛"
        raise ConvergenceGuardError(
            f"{where}：作业 {getattr(result, 'step_id', '<unknown>')} 未收敛（{reason}）；"
            "converged=false 的结果不得写入结果库（设计文档 §8.1、全局判据 4）"
        )


def require_planned(plan: Any, *, where: str) -> None:
    """提交前的计划守卫（全局判据 2）。"""
    if plan is None:
        raise PlanGuardError(
            f"{where}：没有可用的计划；submit 必须消费 plan() 的产物，"
            "不允许直接拼远端命令（全局判据 2）"
        )
    blocking = list(getattr(plan, "blocking_diagnostics", []) or [])
    if blocking:
        messages = "；".join(f"[{d.code}] {d.message}" for d in blocking)
        raise PlanGuardError(f"{where}：计划含阻断性诊断，拒绝提交：{messages}")
    if not getattr(plan, "steps", None):
        raise PlanGuardError(f"{where}：计划里没有任何作业")


def require_within_quota(
    *,
    estimated_core_hours: float,
    limit: float | None,
    where: str,
    platform: str = "",
    skipped_cached: int = 0,
) -> None:
    """提交前的配额守卫（P2-04；设计文档 §8.1 ``max_cost_core_hours``）。

    规划期 :meth:`assayer.planner.plan.Planner._cost_guard` 已经把"整份计划超配额"
    挡在计划诊断里；这里再做一次**提交时**判定，覆盖三条规划期挡不住的路：

    * ``submit --plan`` 复用了旧计划，而平台配额后来被调小；
    * ``--only`` 只提交子集：整份计划超标不代表本次要提交的超标；
    * 计划是别处产出/手改的（``require_planned`` 只检查诊断，不重算机时）。

    只比"本次**实际要提交**的作业"的机时（缓存命中的作业不提交、不花机时）。
    超了就**直接拒绝，不连接远端**。
    """
    if limit is None or estimated_core_hours <= limit:
        return
    message = (
        f"{where}：本次预估 {estimated_core_hours:.1f} core·h 超出平台 "
        f"{platform or '?'} 的配额 {limit:.1f} core·h（max_cost_core_hours），"
        "已拒绝提交、未连接远端。"
        "可 --only 分片提交、降低精度档（accuracy=fast）或提高平台配额"
    )
    if skipped_cached:
        message += f"（{skipped_cached} 个作业命中缓存，已不计入本次配额）"
    raise QuotaExceededError(message)
