"""持久化的作业记录与状态事件（设计文档 §6「状态机落地要点」）。

放在 ``models/`` 是因为 ``state/`` 的持久层需要它，而 ``models/`` 是零内部依赖的地基；
格式选 ``dict``/``str`` 而非业务对象，是为了让 ``state/`` 不反向 import 任何业务包
（设计文档 §2.1 推论 3）。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from assayer.models.plan import PlanStep
from assayer.models.result import ConvergenceReport, ParsedResult
from assayer.models.state import JobState


def utc_now() -> str:
    """统一的 UTC ISO8601 时间戳（``2026-10-02T03:04:05Z``）。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class StateEvent(BaseModel):
    """一次状态转移（落库一行，设计文档 §6）。"""

    model_config = ConfigDict(extra="forbid")

    id: int | None = None
    run_id: str
    step_id: str
    from_state: JobState | None = None
    to_state: JobState
    attempt: int = 1
    reason: str = ""
    evidence: dict[str, Any] = Field(default_factory=dict)
    actor: str = "assayer"
    recorded_at: str = Field(default_factory=utc_now)

    def describe(self) -> str:
        source = self.from_state.value if self.from_state else "∅"
        return (
            f"{self.recorded_at} {self.step_id}: {source} → {self.to_state.value}（{self.reason}）"
        )


class JobRecord(BaseModel):
    """``job_state`` 表的一行：某个作业的**当前**状态与证据。"""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    step_id: str
    state: JobState = JobState.CREATED
    attempt: int = 1
    remote_job_id: str | None = None
    remote_dir: str | None = None
    cache_key: str | None = None
    platform: str | None = None
    last_poll: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    evidence: dict[str, Any] = Field(default_factory=dict)
    diagnostics: list[str] = Field(default_factory=list)

    @property
    def scheduler_state(self) -> str | None:
        value = self.evidence.get("scheduler_state")
        return str(value) if value is not None else None


class RunRecord(BaseModel):
    """一次运行（一份计划的一次执行）的元信息。"""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    platform: str
    material_fingerprint: str
    plan_fingerprint: str = ""
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)
    request_path: str | None = None
    local_dir: str | None = None
    notes: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    plan: dict[str, Any] | None = Field(
        default=None, description="整份计划的 JSON（``plan()`` 与 ``submit()`` 分离的凭据）"
    )

    @field_validator("run_id")
    @classmethod
    def _safe_run_id(cls, value: str) -> str:
        if not value or any(char in value for char in ("/", "\\", "..")):
            raise ValueError(f"run_id 不能包含路径分隔符：{value!r}")
        return value


class ResultRecord(BaseModel):
    """写进结果库的一条记录（**只有 ``converged=True`` 才会存在**）。"""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    step_id: str
    cache_key: str
    energy_ev: float | None = None
    band_gap_ev: float | None = None
    max_force_ev_per_ang: float | None = None
    walltime_seconds: float | None = None
    properties: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)
    convergence: dict[str, Any] = Field(default_factory=dict)
    recorded_at: str = Field(default_factory=utc_now)

    @classmethod
    def from_parsed(
        cls,
        result: ParsedResult,
        *,
        run_id: str,
        extra_properties: dict[str, Any] | None = None,
    ) -> ResultRecord:
        """从 :class:`ParsedResult` 构造——**非收敛结果直接拒绝**（全局判据 4）。"""
        if not result.is_cacheable:
            raise ValueError(
                f"作业 {result.step_id} 未收敛（{result.failure_reason}）："
                "按全局判据 4，非收敛结果不得写入结果库"
            )
        return cls(
            run_id=run_id,
            step_id=result.step_id,
            cache_key=result.cache_key,
            energy_ev=result.energy_ev,
            band_gap_ev=result.band_gap_ev,
            max_force_ev_per_ang=result.max_force_ev_per_ang,
            walltime_seconds=result.walltime_seconds,
            properties={**result.properties, **(extra_properties or {})},
            provenance=result.provenance.model_dump(mode="json") if result.provenance else {},
            convergence=result.convergence.model_dump(mode="json") if result.convergence else {},
        )


def plan_to_json(plan: Any) -> str:
    """计划序列化（``plan.json`` 落盘）。"""
    if hasattr(plan, "model_dump_json"):
        return str(plan.model_dump_json(indent=2))
    return json.dumps(plan, indent=2, ensure_ascii=False, default=str)


def steps_from_plan_payload(payload: dict[str, Any]) -> list[PlanStep]:
    """从落盘的计划 JSON 里恢复 ``PlanStep`` 列表（``submit`` 复用 ``plan`` 的产物）。"""
    return [PlanStep.model_validate(step) for step in payload.get("steps", [])]


def convergence_from_evidence(evidence: dict[str, Any]) -> ConvergenceReport | None:
    payload = evidence.get("convergence")
    if not payload:
        return None
    return ConvergenceReport.model_validate(payload)
