"""计划与作业数据模型（设计文档 §4「计划与作业」、§3.3）。

``PlanStep`` 是 ``engines/`` 与 ``platforms/`` 之间**唯一**的交接对象——
二者不得互相 import（设计文档 §2.1 推论 2）。
"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

#: 语义输入名 → 作业目录里的文件名（步骤间产物传递用）。
#:
#: 语义键与 ``planner/dag.py::DEFAULT_PASS_TO`` 的值一致（``poscar``/``chgcar``/
#: ``wavecar``）；平台层按本表把上游产物拷成下游要读的文件名。
PRODUCT_INPUT_FILENAMES: dict[str, str] = {
    "poscar": "POSCAR",
    "contcar": "CONTCAR",
    "chgcar": "CHGCAR",
    "wavecar": "WAVECAR",
    "potcar": "POTCAR",
    "outcar": "OUTCAR",
    "eigenval": "EIGENVAL",
    "doscar": "DOSCAR",
    "vasprun": "vasprun.xml",
}

#: 真正会被引擎当输入读的语义项（其余上游产物如 OUTCAR 不参与计算输入，
#: 在步骤间复制它们既费带宽又没有意义）。
STAGED_INPUT_FILENAMES: dict[str, str] = {
    "poscar": "POSCAR",
    "chgcar": "CHGCAR",
    "wavecar": "WAVECAR",
    "contcar": "CONTCAR",
    #: ``structure`` = **上游弛豫作业的最终结构**，落成本地这个文件名（P5-04）。
    #: 与 ``poscar`` 的区别：VASP 直接读 ``POSCAR`` 这个文件，而 QE 的几何**内联**在
    #: ``qe.in`` 里，拷过来的结构要由引擎的前置步骤（``prepare: geometry``）写回去，
    #: 所以它不能占 ``POSCAR`` 这个名字（那会让人以为 pw.x 会读它）。
    "structure": "ASSAYER_STRUCTURE",
}


class Severity(str, Enum):
    """诊断级别。``error`` 阻断提交，其余只提示。"""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class Diagnostic(BaseModel):
    """一条可审查的诊断（校验器/选择器/规划器都产出它）。"""

    model_config = ConfigDict(frozen=True)

    code: str = Field(description="稳定标识，如 encut_sufficiency")
    severity: Severity = Severity.WARNING
    message: str
    hint: str | None = None
    context: dict[str, Any] = Field(default_factory=dict)

    @property
    def blocks_submission(self) -> bool:
        return self.severity is Severity.ERROR


class ResourceRequest(BaseModel):
    """单个作业的资源申请。"""

    model_config = ConfigDict(extra="forbid")

    nodes: int = Field(default=1, ge=1)
    cores_per_node: int = Field(default=32, ge=1)
    memory_gb: float | None = Field(default=None, gt=0)
    walltime: str = Field(default="08:00:00", description="HH:MM:SS")
    partition: str | None = None

    @property
    def total_cores(self) -> int:
        return self.nodes * self.cores_per_node

    @property
    def walltime_seconds(self) -> int:
        hours, minutes, seconds = (int(p) for p in str(self.walltime).split(":"))
        return hours * 3600 + minutes * 60 + seconds


class RecipeScore(BaseModel):
    """某个候选配方的打分明细（设计文档 §3.2.2 Step 4/5）。"""

    model_config = ConfigDict(frozen=True)

    recipe_id: str
    recipe_version: str
    total: float
    breakdown: dict[str, float] = Field(default_factory=dict)
    reasons: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    rejected: bool = False
    rejection_reasons: list[str] = Field(default_factory=list)
    estimated_core_hours: float | None = None


class SelectionReport(BaseModel):
    """选择器解释报告（设计文档 §3.2.2 Step 5、§3.3 的 ``selection_report``）。"""

    model_config = ConfigDict(extra="forbid")

    scores: list[RecipeScore] = Field(default_factory=list)
    chosen_recipe_id: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    requires_explicit_selection: bool = False
    notes: list[str] = Field(default_factory=list)

    @property
    def ranked(self) -> list[RecipeScore]:
        return sorted(
            (s for s in self.scores if not s.rejected), key=lambda s: s.total, reverse=True
        )

    @property
    def rejected(self) -> list[RecipeScore]:
        return [s for s in self.scores if s.rejected]


class PlanStep(BaseModel):
    """可执行作业 DAG 的一个节点（设计文档 §4 ``PlanStep``）。"""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    id: str = Field(min_length=1, description='如 "LiFePO4/opt_cell"')
    recipe_id: str
    recipe_version: str
    step_name: str
    engine: str
    stage: int = Field(default=0, ge=0)
    resolved_parameters: dict[str, Any] = Field(default_factory=dict)
    resource_request: ResourceRequest = Field(default_factory=ResourceRequest)
    inputs_from: dict[str, list[str]] = Field(default_factory=dict)
    outputs: list[str] = Field(default_factory=list)
    restart_from: dict[str, str] = Field(default_factory=dict)
    cache_key: str = ""
    cache_hit: bool = Field(
        default=False,
        description=(
            "CAS 命中：该作业已有收敛结果，submit 默认跳过；--force 强制重算。"
            "命中证据（能量/来源/缓存时间）在 extra['cache']。"
        ),
    )
    estimated_core_hours: float = Field(default=0.0, ge=0.0)
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    modifier_reasons: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("extra")
    @classmethod
    def _rehydrate_render_material(cls, value: dict[str, Any]) -> dict[str, Any]:
        """``extra["render_doc"]["material"]`` 从 JSON 反序列化后是普通 dict，还原成
        :class:`~assayer.models.material.MaterialSpec`。

        为什么必须有这一步：``plan.json`` 是**落盘再重读**的对象（``submit --plan``、
        ``status``、``fetch`` 都走这条路）。JSON 里 ``Structure`` 只能是 dict，
        而 ``render_doc`` 是自由格式的 ``extra``，pydantic 不会替我们还原它——
        于是重读后的计划一到渲染期就报 ``'dict' object has no attribute 'structure'``。
        校验器在建对象时统一还原，调用方不必各自记得。
        """
        render_doc = value.get("render_doc")
        if not isinstance(render_doc, dict):
            return value
        material = render_doc.get("material")
        if material is None or hasattr(material, "structure"):
            return value
        if not isinstance(material, dict):  # pragma: no cover - 防御
            return value
        from assayer.models.material import MaterialSpec

        repaired = dict(value)
        render_doc = dict(render_doc)
        render_doc["material"] = MaterialSpec.model_validate(material)
        repaired["render_doc"] = render_doc
        return repaired

    @property
    def has_blocking_diagnostics(self) -> bool:
        return any(d.blocks_submission for d in self.diagnostics)

    @property
    def label(self) -> str:
        return f"{self.recipe_id}:{self.step_name}"


class ExecutionPlan(BaseModel):
    """规划产物：可打印、可审查、可提交（设计文档 §4 ``ExecutionPlan``）。"""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    material_fingerprint: str
    platform: str
    steps: list[PlanStep] = Field(default_factory=list)
    stages: list[list[str]] = Field(default_factory=list)
    total_core_hours: float = Field(default=0.0, ge=0.0)
    selection_report: SelectionReport = Field(default_factory=SelectionReport)
    fingerprint: str = ""
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _autofill_stages(self) -> ExecutionPlan:
        if not self.stages and self.steps:
            by_stage: dict[int, list[str]] = {}
            for step in self.steps:
                by_stage.setdefault(step.stage, []).append(step.id)
            self.stages = [by_stage[k] for k in sorted(by_stage)]
        return self

    # ------------------------------------------------------------------ 查询

    def step(self, step_id: str) -> PlanStep:
        for s in self.steps:
            if s.id == step_id:
                return s
        raise KeyError(f"计划里没有 step：{step_id}")

    def step_by_name(self, step_name: str) -> PlanStep:
        for s in self.steps:
            if s.step_name == step_name:
                return s
        raise KeyError(f"计划里没有 step_name：{step_name}")

    @property
    def blocking_diagnostics(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.blocks_submission] + [
            d for s in self.steps for d in s.diagnostics if d.blocks_submission
        ]

    @property
    def cache_hits(self) -> list[PlanStep]:
        """命中 CAS 的作业（P2-01：``submit`` 默认跳过它们，``--force`` 强制重算）。"""
        return [step for step in self.steps if step.cache_hit]

    @property
    def cache_hit_core_hours(self) -> float:
        """命中缓存可省下的机时（按每个作业的 ``estimated_core_hours`` 计）。"""
        return round(sum(step.estimated_core_hours for step in self.cache_hits), 4)

    def compute_fingerprint(self) -> str:
        """整个计划的输入指纹：请求 + 每个作业的 cache_key。"""
        payload = {
            "schema": "assayer.plan/1",
            "request_id": self.request_id,
            "material_fingerprint": self.material_fingerprint,
            "platform": self.platform,
            "steps": [{"id": s.id, "cache_key": s.cache_key, "stage": s.stage} for s in self.steps],
        }
        text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def summary(self) -> str:
        """人类可读的作业清单（``assayer plan`` 打印它）。"""
        lines = [
            f"计划 {self.request_id}  平台={self.platform}  作业 {len(self.steps)} 个",
            f"合计预估 {self.total_core_hours:.1f} core·h"
            + (
                f"（{len(self.cache_hits)} 个命中缓存，可省 "
                f"{self.cache_hit_core_hours:.1f} core·h；--force 强制重算）"
                if self.cache_hits
                else ""
            ),
        ]
        for index, stage in enumerate(self.stages):
            members = ", ".join(stage)
            lines.append(f"  Stage {index}: {members}")
        for step in self.steps:
            lines.append(
                f"    - {step.id:<28} {step.engine}/{step.recipe_id}"
                f"  {step.resource_request.nodes}×{step.resource_request.cores_per_node}"
                f"  {step.resource_request.walltime}"
                f"  {step.estimated_core_hours:.1f} core·h"
                f"  cache={step.cache_key[:12] or '-'}"
                + ("  [命中，跳过]" if step.cache_hit else "")
            )
        return "\n".join(lines)
