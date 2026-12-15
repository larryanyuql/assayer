"""资源估算与成本预估（设计文档 §3.3.1 职责 3/6、P0-04 验收、P1-05 platform_fit）。

估算公式全部由配方的 ``resource_profile`` 与平台的 ``resources`` 驱动，
**不写死任何体系相关的魔法数**（全局判据 1）。当前是最小可用版本：
按原子数线性外推 + 平台上限裁剪；P4 高通量阶段再用真实回填数据校准。

明确记录这是**模型估计**而非测量值：``ResourceEstimate.basis`` 写清用到了哪些系数，
这样 ``plan`` 打印的 core·h 可以被质疑、被复核。

**为什么在 `selector/` 而不是 `planner/`**：打分器（``score.py`` 的 platform_fit）
必须在同一处拿到"这个配方在这台平台上跑不跑得动"的判据；把它留在 ``planner/``
会让选择器反向依赖规划器（违反设计文档 §2.1）。``planner/resources.py`` 只做转发。
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from assayer.models.plan import ResourceRequest
from assayer.models.platform import PlatformSpec
from assayer.registry.schema import EngineStep, Recipe

#: 每个原子大约配几个 MPI 进程：小体系并行效率的拐点（见 :func:`estimate_resources`）
CORES_PER_ATOM = 1.0

#: resource_profile 里可识别的键（未知键不报错，只忽略——保持配方可演进）
#: 分两类，语义严格区分（拿捏错了会大面积误杀）：
#:
#: * **假设/画像**：``cores_per_node`` / ``nodes_per_100_atoms`` /
#:   ``walltime_hours_per_100_atoms`` / ``memory_gb_per_node`` / ``min_nodes`` /
#:   ``max_nodes`` —— 用于估算资源申请，**不是**硬需求；超出平台上限时
#:   :func:`estimate_resources` 会裁剪并给告警。
#: * **硬需求**：``cores_min`` / ``memory_gb_required`` / ``min_walltime_hours`` /
#:   ``license_tokens`` —— 不满足即"装不下"，选择器的硬约束会淘汰该候选。
KNOWN_PROFILE_KEYS: frozenset[str] = frozenset(
    {
        "cores_per_node",
        "nodes_per_100_atoms",
        "walltime_hours_per_100_atoms",
        "memory_gb_per_node",
        "min_nodes",
        "max_nodes",
        "cores_min",
        "memory_gb_required",
        "min_walltime_hours",
        "license_tokens",
    }
)


class ResourceEstimate(BaseModel):
    """一次资源估算的结果与依据。"""

    model_config = ConfigDict(extra="forbid")

    request: ResourceRequest
    estimated_core_hours: float = Field(ge=0.0)
    basis: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class PlatformFit(BaseModel):
    """配方需求 vs 平台资源的**可审查**对比（P1-05 的 platform_fit 项）。

    ``ratio`` 是归一化适配度（1.0 = 完全装得下，0.0 = 完全装不下），
    ``risks`` 逐条说明"哪里装不下"——解释报告直接引用它。
    """

    model_config = ConfigDict(extra="forbid")

    ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    fits_cores: bool = True
    fits_memory: bool = True
    fits_walltime: bool = True
    fits_license: bool = True
    estimate: ResourceEstimate | None = None
    risks: list[str] = Field(default_factory=list)


def estimate_resources(
    recipe: Recipe,
    step: EngineStep,
    *,
    platform: PlatformSpec,
    num_sites: int,
    step_overrides: dict[str, Any] | None = None,
) -> ResourceEstimate:
    """估算一个作业的 ``nodes × cores × walltime`` 与 core·h。"""
    if num_sites <= 0:
        raise ValueError("num_sites 必须为正")

    profile = dict(recipe.resource_profile)
    profile.update(step.resources)
    profile.update(step_overrides or {})
    unknown = sorted(set(profile) - KNOWN_PROFILE_KEYS)
    pool = platform.resources
    warnings: list[str] = []
    if unknown:
        warnings.append(f"resource_profile 里未识别的键被忽略：{unknown}")

    cores_per_node = int(profile.get("cores_per_node", pool.cores_per_node))
    cores_per_node = max(1, min(cores_per_node, pool.cores_per_node))

    # 小体系**不要**占满整节点：VASP 在"每核约 1 个原子"附近并行效率最好，把 1 原子的
    # 原胞摊到 32 个 MPI 进程上，时间几乎全花在通信延迟上（2026-11-22 实测：Al 原胞
    # 32 核十几分钟还没跑完一个 SCF，8 核几十秒）。下限取配方的 ``cores_min``，
    # 所以大体系仍按 resource_profile 拿满。
    cores_min = max(1, int(profile.get("cores_min", 1)))
    cores_per_node = max(cores_min, min(cores_per_node, math.ceil(num_sites * CORES_PER_ATOM)))

    # 节点数：按「每 100 原子 1 节点」线性外推，向上取整
    per_100 = float(profile.get("nodes_per_100_atoms", 1.0))
    nodes = max(1, math.ceil(num_sites / 100.0 * per_100))
    nodes = max(nodes, int(profile.get("min_nodes", 1)))
    nodes = min(nodes, int(profile.get("max_nodes", pool.nodes_max)), pool.nodes_max)
    if nodes >= pool.nodes_max and num_sites > 100 * pool.nodes_max / max(per_100, 1e-9):
        warnings.append(
            f"体系 {num_sites} 原子已达平台 {pool.nodes_max} 节点上限，"
            "实际单节点工作量偏大，墙钟时间可能不足"
        )

    # 墙钟：按「每 100 原子的小时数」线性外推，裁剪到平台上限
    hours_per_100 = float(profile.get("walltime_hours_per_100_atoms", 12.0))
    walltime_hours = max(0.5, num_sites / 100.0 * hours_per_100)
    walltime_hours = min(walltime_hours, pool.walltime_seconds / 3600.0)

    memory = profile.get("memory_gb_per_node", pool.memory_gb_per_node)
    request = ResourceRequest(
        nodes=nodes,
        cores_per_node=cores_per_node,
        memory_gb=float(memory) if memory else None,
        walltime=_format_walltime(walltime_hours),
        partition=pool.default_partition,
    )
    core_hours = request.total_cores * (request.walltime_seconds / 3600.0)
    return ResourceEstimate(
        request=request,
        estimated_core_hours=round(core_hours, 4),
        basis={
            "num_sites": num_sites,
            "nodes_per_100_atoms": per_100,
            "walltime_hours_per_100_atoms": hours_per_100,
            "cores_per_node": cores_per_node,
            "capped_by_platform": {
                "nodes_max": pool.nodes_max,
                "walltime_max": pool.walltime_max,
            },
            "formula": "cores_total × walltime_hours",
        },
        warnings=warnings,
    )


def platform_fit(
    recipe: Recipe,
    step: EngineStep,
    *,
    platform: PlatformSpec,
    num_sites: int,
    required_cores: int | None = None,
    license_tokens: int | None = None,
) -> PlatformFit:
    """把"配方/步骤声明的资源需求"与平台资源池逐项对比。

    **两条刻意的语义**（拿捏错了会大面积误杀——2026-10-11 实测踩到过）：

    1. ``resource_profile.memory_gb_per_node`` 是配方**假设的节点内存**，不是硬需求。
       它超出平台时不是"跑不了"，而是 :func:`estimate_resources` 会把它夹到平台上限、
       并给一条"大体系可能内存不足"的告警。**硬需求**只能是显式声明的
       ``resource_profile.memory_gb_required``。
    2. ``required_cores`` 比的是**最小可用核数**（``resource_profile.cores_min``，
       配方要求的最低并行度），不是估算出来的核数——估算值本身已被平台上限裁剪，
       拿它去比永远成立，等于没判。
    """
    pool = platform.resources
    estimate = estimate_resources(recipe, step, platform=platform, num_sites=num_sites)
    profile = dict(recipe.resource_profile)
    profile.update(step.resources)

    risks: list[str] = []
    fits_cores = True
    fits_memory = True
    fits_walltime = True
    fits_license = True

    cores = required_cores
    if cores is not None and cores > pool.cores_per_node * pool.nodes_max:
        fits_cores = False
        risks.append(
            f"需要至少 {cores} 核，平台单节点 {pool.cores_per_node} 核 × 最多 "
            f"{pool.nodes_max} 节点 = {pool.cores_per_node * pool.nodes_max} 核"
        )
    elif cores is not None and cores > pool.cores_per_node and cores % pool.cores_per_node != 0:
        risks.append(
            f"需要 {cores} 核，不是平台单节点 {pool.cores_per_node} 核的整数倍：并行效率会下降"
        )

    assumed_memory = _number(profile.get("memory_gb_per_node"))
    if assumed_memory is not None and assumed_memory > pool.memory_gb_per_node:
        risks.append(
            f"配方的资源假设是 {assumed_memory:.0f} GB/节点，平台只有 "
            f"{pool.memory_gb_per_node:.0f} GB/节点：作业会被夹到平台上限，大体系可能内存不足"
        )
    required_memory = _number(profile.get("memory_gb_required"))
    if required_memory is not None and required_memory > pool.memory_gb_per_node:
        fits_memory = False
        risks.append(
            f"需要 {required_memory:.0f} GB/节点，平台只有 {pool.memory_gb_per_node:.0f} GB/节点"
        )

    declared_hours = _number(profile.get("min_walltime_hours"))
    if declared_hours is not None and declared_hours * 3600.0 > pool.walltime_seconds:
        fits_walltime = False
        risks.append(
            f"需要墙钟 {declared_hours:.1f} h，平台上限 {pool.walltime_seconds / 3600.0:.1f} h"
        )
    if pool.max_cost_core_hours and estimate.estimated_core_hours >= pool.max_cost_core_hours:
        risks.append(
            f"单作业机时估计 {estimate.estimated_core_hours:.1f} core·h 已触及平台配额上限："
            "整份计划很可能超配额"
        )

    if (
        license_tokens is not None
        and pool.license_tokens is not None
        and license_tokens > pool.license_tokens
    ):
        fits_license = False
        risks.append(f"需要 {license_tokens} 个许可证，平台只有 {pool.license_tokens} 个")

    # 归一化：四个维度等权，硬性不可行记 0
    dimensions = [
        1.0 if fits_cores else 0.0,
        1.0 if fits_memory else 0.0,
        1.0 if fits_walltime else 0.0,
        1.0 if fits_license else 0.0,
    ]
    ratio = sum(dimensions) / len(dimensions)
    if risks and ratio == 1.0:
        ratio = 0.75  # 有告警但都装得下：不判零，但也不给满分

    return PlatformFit(
        ratio=round(ratio, 4),
        fits_cores=fits_cores,
        fits_memory=fits_memory,
        fits_walltime=fits_walltime,
        fits_license=fits_license,
        estimate=estimate,
        risks=risks,
    )


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_walltime(hours: float) -> str:
    """小时（浮点）→ ``HH:MM:SS``，向上取整到分钟。"""
    total_minutes = max(1, math.ceil(hours * 60.0))
    hh, remainder = divmod(total_minutes, 60)
    return f"{hh:02d}:{remainder:02d}:00"


__all__ = [
    "KNOWN_PROFILE_KEYS",
    "PlatformFit",
    "ResourceEstimate",
    "estimate_resources",
    "platform_fit",
]
