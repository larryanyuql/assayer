"""计算请求侧数据模型（设计文档 §4「计算请求」）。

``CalcPolicy`` 承接"精度/泛函/+U/SOC/vdW"等用户意图；``Recipe`` 用
``applicability`` 与 ``modifiers`` 消费这些字段。物理参数本身**不在这里**——
它们住在 ``recipes/*.yaml``（全局判据 1：计算类型抽象成配方而非脚本）。
"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from assayer.models.material import MagneticOrder, MaterialSpec

Accuracy = Literal["fast", "balanced", "accurate"]


class VdwCorrection(str, Enum):
    """色散校正方案；``None`` 表示不校正（由配方/选择器决定）。"""

    NONE = "none"
    D2 = "D2"
    D3 = "D3"
    D3BJ = "D3BJ"
    D4 = "D4"
    VDW_DF = "vdW-DF"
    VDW_DF2 = "vdW-DF2"
    OPTB86B = "optB86b-vdW"


class CalcPolicy(BaseModel):
    """用户意图与硬边界（设计文档 §4 ``CalcPolicy``）。"""

    model_config = ConfigDict(extra="forbid")

    accuracy: Accuracy = "balanced"
    functional: str | None = Field(default=None, description="None = 交给选择器决定（默认行为）")
    hubbard_u: dict[str, float] | None = Field(
        default=None, description="元素 → U_eff (eV)，如 {'Fe': 4.0}"
    )
    spin_orbit: bool = False
    vdw_correction: VdwCorrection | None = None
    allow_relax: bool = Field(
        default=True,
        description=(
            "是否允许为**本次请求直接指定的计算类型**规划会弛豫离子/晶胞的步骤。"
            "判据是配方步骤模板的弛豫声明（IBRION≠-1、ISIF、NSW>0、"
            "calculation=relax 类；启发式，真值仍由引擎校验器兜底）。"
            "False 时规划期对该步骤发 ERROR 级诊断并阻断提交，不是静默忽略。"
        ),
    )
    max_cost_core_hours: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "本次计算的机时上限（core·h）。规划期注入参数空间（键名与平台配额同名），"
            "cost_guard 校验器、规划期整计划守卫与提交守卫按「平台与用户取较小值」执行。"
        ),
    )
    select_recipe: str | None = Field(
        default=None, description="用户强制指定配方 id（--select recipe=...）"
    )

    # 说明（M-3c）：设计文档 §4 的 CalcPolicy 没有 ``extra`` 字段，旧实现留了一个
    # 全仓无读取方的 ``extra: dict``——用户按字段名写入以为能扩展策略，实际静默
    # no-op。这里直接删除（``extra="forbid"`` 会让旧输入显式报错，而不是被丢弃）。

    @model_validator(mode="after")
    def _check_hubbard_u(self) -> CalcPolicy:
        if self.hubbard_u:
            bad = {k: v for k, v in self.hubbard_u.items() if v < 0}
            if bad:
                raise ValueError(f"hubbard_u 不能为负值：{bad}")
        return self


class CalcSpec(BaseModel):
    """一次计算请求：算什么 + 要哪些性质 + 策略（设计文档 §4 ``CalcSpec``）。

    ``requested_properties`` 为空表示"**该计算类型的常规产出都要**"——
    此时不得把计算类型名当成性质名去匹配配方的 ``provides``
    （配方的 ``provides`` 是粗粒度性质，如 ``total_energy``/``forces``）。
    """

    model_config = ConfigDict(extra="forbid")

    calculation_type: str = Field(min_length=1, description="对应设计文档 §5 映射表的计算类型")
    requested_properties: list[str] = Field(default_factory=list)
    policy: CalcPolicy = Field(default_factory=CalcPolicy)
    options: dict[str, Any] = Field(
        default_factory=dict, description="配方自定义选项（如 relax_ions/relax_cell）"
    )

    def requirement_key(self) -> str:
        """请求指纹的一部分：只含科学意图，不含成本上限等运维字段。"""
        payload = {
            "schema": "assayer.calc.requirement/1",
            "calculation_type": self.calculation_type,
            "requested_properties": sorted(set(self.requested_properties)),
            "accuracy": self.policy.accuracy,
            "functional": self.policy.functional,
            "hubbard_u": (
                {k: float(v) for k, v in sorted(self.policy.hubbard_u.items())}
                if self.policy.hubbard_u
                else None
            ),
            "spin_orbit": self.policy.spin_orbit,
            "vdw_correction": (
                self.policy.vdw_correction.value if self.policy.vdw_correction else None
            ),
            "options": self.options,
        }
        text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Request(BaseModel):
    """一次"材料 + 计算 + 平台"的完整请求（设计文档 §4，Python API 的 ``Request``）。"""

    model_config = ConfigDict(extra="forbid")

    material: MaterialSpec
    calculations: list[CalcSpec] = Field(min_length=1)
    platform: str = Field(min_length=1, description="平台上配置名（config/platforms/*.yaml）")
    project: str | None = None
    magnetic_order: MagneticOrder | None = Field(
        default=None, description="覆盖 MaterialSpec.magnetic_order（便于临时改磁序对比）"
    )
    notes: str | None = None

    @model_validator(mode="after")
    def _unique_calculation_types(self) -> Request:
        """拒绝同一 ``calculation_type`` 出现多次（P-1，禁止静默 last-wins）。

        为什么必须报错：规划器按 ``calculation_type`` 把配方步骤映射回请求里的
        :class:`CalcSpec`（``planner/plan.py`` 的 ``calc_by_type``），重复类型会让
        前一条的 ``accuracy``/``functional``/``requested_properties``/``select_recipe``
        **无诊断丢弃**——用户写两条同类型（一快一准）只算后者，却看不出意图被吞。
        一条类型只能对应一次计算；要两种设置就拆成多个请求（或把差异放进
        :attr:`CalcSpec.options`）。
        """
        seen: set[str] = set()
        duplicates: list[str] = []
        for calc in self.calculations:
            if calc.calculation_type in seen and calc.calculation_type not in duplicates:
                duplicates.append(calc.calculation_type)
            seen.add(calc.calculation_type)
        if duplicates:
            names = "、".join(repr(name) for name in duplicates)
            raise ValueError(
                f"calculations 里同一个 calculation_type 出现了多次：{names}。"
                "同一类型只允许一条计算（否则后一条会静默覆盖前一条的意图）；"
                "需要两种设置请拆成多个请求，或用同一条计算的 options/policy 表达"
            )
        return self

    def model_post_init(self, __context: Any) -> None:
        if self.magnetic_order is not None:
            object.__setattr__(
                self,
                "material",
                self.material.model_copy(
                    update={"magnetic_order": self.magnetic_order, "magnetic": True}
                ),
            )

    @property
    def calculation_types(self) -> list[str]:
        return [c.calculation_type for c in self.calculations]

    def request_fingerprint(self) -> str:
        """整个请求的输入指纹：材料内容 + 每条计算意图 + 平台名。"""
        payload = {
            "schema": "assayer.request/1",
            "material": self.material.content_fingerprint(),
            "calculations": [c.requirement_key() for c in self.calculations],
            "platform": self.platform,
            "project": self.project,
        }
        text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
