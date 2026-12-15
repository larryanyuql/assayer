"""``assayer models`` 子包。

models/ 是整个系统的地基：只允许依赖标准库 + pydantic + pymatgen，
不允许 import 任何其它 ``assayer`` 内部包（设计文档 §2.1）。
"""

from __future__ import annotations

from assayer.models.calc import CalcPolicy, CalcSpec, Request
from assayer.models.material import (
    Dimensionality,
    MagneticOrder,
    MaterialSpec,
    Metallicity,
    Source,
    SymmetryTolerance,
)
from assayer.models.plan import (
    Diagnostic,
    ExecutionPlan,
    PlanStep,
    RecipeScore,
    ResourceRequest,
    SelectionReport,
    Severity,
)
from assayer.models.platform import (
    EnvConfig,
    PlatformSpec,
    PreferenceConfig,
    ResourcePool,
    SSHConfig,
)
from assayer.models.records import (
    JobRecord,
    ResultRecord,
    RunRecord,
    StateEvent,
    plan_to_json,
    steps_from_plan_payload,
    utc_now,
)
from assayer.models.result import (
    ConvergenceEvidence,
    ConvergenceReport,
    ParsedResult,
    Provenance,
)
from assayer.models.state import TERMINAL_STATES, JobState

__all__ = [
    "TERMINAL_STATES",
    "CalcPolicy",
    "CalcSpec",
    "ConvergenceEvidence",
    "ConvergenceReport",
    "Diagnostic",
    "Dimensionality",
    "EnvConfig",
    "ExecutionPlan",
    "JobRecord",
    "JobState",
    "MagneticOrder",
    "MaterialSpec",
    "Metallicity",
    "ParsedResult",
    "PlanStep",
    "PlatformSpec",
    "PreferenceConfig",
    "Provenance",
    "RecipeScore",
    "Request",
    "ResourcePool",
    "ResourceRequest",
    "ResultRecord",
    "RunRecord",
    "SSHConfig",
    "SelectionReport",
    "Severity",
    "Source",
    "StateEvent",
    "SymmetryTolerance",
    "plan_to_json",
    "steps_from_plan_payload",
    "utc_now",
]
