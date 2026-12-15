"""结果与证据模型（设计文档 §4「结果」、§3.5 三源交叉判定）。

**全局判据 4**：``converged = false`` 一律不写结果库。这里把"为什么没收敛"
和"证据在哪"显式建模，使该判据可由代码断言，而不是靠调用方自觉。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

EvidenceSource = Literal[
    "scheduler",
    "exit_code",
    "outcar",
    "banner",
    "eigenval",
    "doscar",
    #: 引擎自己的**主输出文件**（P5-01）：VASP 是 OUTCAR（沿用 ``outcar`` 这个历史值），
    #: QE 是 ``pw.out``。三源判定的第三源只要求"引擎给出主输出里的收敛/致命标记"，
    #: 文件名是引擎事实，不进这个枚举。
    "output",
    "unknown",
]


class ConvergenceEvidence(BaseModel):
    """一条收敛证据（来自三源之一）。"""

    model_config = ConfigDict(frozen=True)

    source: EvidenceSource
    detail: str
    value: Any = None
    positive: bool = False


class ConvergenceReport(BaseModel):
    """三源交叉判定结果（调度器状态 + 退出码 + 引擎主输出证据）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    converged: bool
    sources_used: tuple[EvidenceSource, ...] = ()
    evidence: tuple[ConvergenceEvidence, ...] = ()
    reason: str = ""
    incomplete_sources: tuple[str, ...] = Field(
        default=(),
        description="缺失的来源；缺失本身就是可疑信号，必须显式记录",
    )

    @property
    def source_count(self) -> int:
        return len(set(self.sources_used))

    @property
    def is_cross_checked(self) -> bool:
        """是否真的做到了三源交叉（只看单一来源视为未完成，全局判据 3）。"""
        return self.source_count >= 3


class Provenance(BaseModel):
    """结果的可追溯信息（设计文档 §8.1「结果不可追溯」对策）。"""

    model_config = ConfigDict(extra="forbid")

    recipe_id: str
    recipe_version: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    pseudopotential_hash: str | None = None
    pseudopotentials: dict[str, str] = Field(
        default_factory=dict, description="元素 → POTCAR 变体名/路径"
    )
    engine: str = "vasp"
    engine_version: str | None = None
    platform: str | None = None
    remote_job_id: str | None = None
    material_fingerprint: str | None = None
    #: 容器化运行的事实（P5-03）：``runtime`` / ``image`` / ``digest`` / ``runtime_version``。
    #: 没有容器就是 ``None``——**不填假值**，否则"没容器"与"容器信息丢了"分不开。
    container: dict[str, str] | None = Field(
        default=None, description="容器运行时/镜像/内容哈希（可复现的锚点）"
    )
    submitted_at: str | None = Field(default=None, description="ISO8601")
    finished_at: str | None = Field(default=None, description="ISO8601")
    assayer_version: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class ParsedResult(BaseModel):
    """解析器产物（设计文档 §4 ``ParsedResult``）。"""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    step_id: str
    cache_key: str = ""
    converged: bool = False
    energy_ev: float | None = None
    band_gap_ev: float | None = None
    band_gap_type: Literal["direct", "indirect"] | None = None
    max_force_ev_per_ang: float | None = None
    properties: dict[str, Any] = Field(default_factory=dict)
    walltime_seconds: float | None = Field(default=None, ge=0.0)
    convergence: ConvergenceReport | None = None
    provenance: Provenance | None = None
    failure_reason: str | None = Field(
        default=None, description="converged=False 时必填：失败原因（只记证据，不入结果库）"
    )

    @model_validator(mode="after")
    def _require_failure_reason(self) -> ParsedResult:
        if not self.converged and not self.failure_reason:
            self.failure_reason = "未收敛或未通过三源判定（原因待补）"
        return self

    @property
    def is_cacheable(self) -> bool:
        """**全局判据 4**：只有 converged 的结果才允许进 CAS / SQLite。"""
        return bool(self.converged)
