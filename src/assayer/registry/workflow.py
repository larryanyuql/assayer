"""工作流文档（``assayer.workflow/1``）：**阶段 + 筛选规则**的组合声明（P4-04）。

为什么工作流不是配方
------------------
配方回答"一种计算该用哪些参数"（``engines``/``provides``/``modifiers``/``validation``）；
工作流回答"**分几步算、哪一步算完要筛掉谁、筛掉的凭什么**"。两者放进同一个 schema 会让
"配方"这个词同时指两种东西，所以工作流是**另一种文档**，住在每个配方层的 ``workflows/``
子目录里（设计文档 §10：``recipes/builtin/workflows/``）——分层覆盖规则与配方相同，
因此用户/课题组能在 ``$PROJECT/.assayer/recipes/workflows/`` 里覆盖内置工作流。

字段口径
--------
``stages[]``
    有序阶段。每个阶段声明：

    * ``id``——阶段名（``^[a-z][a-z0-9_]*$``），报告与清单里用它指认"这是哪一步"；
    * ``calculations``——该阶段算什么（与请求文档的 ``calculations:`` **同一套字段**：
      ``type`` / ``properties`` / ``policy`` / ``options``）。**粗筛参数就写在这里的
      ``options`` 里**（``EDIFF``/``EDIFFG``/``kpoints_density``/``NSW`` …），它们会以
      "用户显式意图"的最高优先级进入参数解析（``selector/parameters.py``）；
    * ``input``——这一阶段的输入结构从哪来：``original``（批次里的原始结构）或
      ``previous``（上一阶段最后一个作业的 ``CONTCAR``）。**省略时的默认值按位置定**：
      第一阶段 ``original``、其后 ``previous``——写出来才叫明确，所以
      :func:`validate_workflow_document` 会把它固化进文档再校验；
    * ``screen``——**通过本阶段才能进入下一阶段**的判据（最后一阶段的 ``screen`` 只是
      终选记录，没有下一阶段可进）。省略 = 全部放行。

``screen``
    现在只支持"结果字段 + 阈值"这类**可复算**的判据（不引入表达式语言）：

    * ``require: [energy_ev]``——结果里必须有这些字段，缺一个就拒绝（"缺证据就拒绝
      判定"的落地：拿不到受力就不许说"通过"）；
    * ``max_force_ev_per_ang: 0.1``——最大受力 ≤ 阈值才通过；
    * ``band_gap_ev: ">=0.5"``——带隙比较式（与 ``applicability.conditions`` 同一套
      比较语法：``> >= < <= == !=``）。

    结果本身是**收敛结果**（``converged=false`` 从不入库，全局判据 4），所以
    "有没有结果"已经包含了收敛判定；``screen`` 只回答"这个收敛结果够不够好"。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from assayer.models.calc import CalcPolicy, CalcSpec
from assayer.registry.schema import CALCULATION_TYPES

#: 工作流文档的 schema 标识
WORKFLOW_SCHEMA = "assayer.workflow/1"

#: 阶段输入结构的来源
STAGE_INPUTS: tuple[str, ...] = ("original", "previous")

#: ``screen.require`` 允许点名的结果字段（写错就报错，绝不静默忽略）
SCREEN_FIELDS: tuple[str, ...] = ("energy_ev", "band_gap_ev", "max_force_ev_per_ang")

#: ``screen.band_gap_ev`` 的比较语法（与 ``registry.schema`` 的 applicability 一致）
_COMPARISON_RE = re.compile(r"^\s*(?P<op>>=|<=|>|<|==|!=)\s*(?P<value>-?\d+(?:\.\d+)?)\s*$")

_ALLOWED_DOCUMENT_KEYS = {"schema", "id", "version", "description", "stages", "notes"}
_ALLOWED_STAGE_KEYS = {"id", "description", "input", "calculations", "screen"}
_ALLOWED_CALC_KEYS = {"type", "properties", "policy", "options"}
_ALLOWED_SCREEN_KEYS = {"require", "max_force_ev_per_ang", "band_gap_ev"}


class WorkflowValidationError(ValueError):
    """工作流文档不合法（schema / 语义）。消息必须指出改哪个阶段的哪个字段。"""

    def __init__(
        self, message: str, *, workflow_id: str | None = None, errors: list[str] | None = None
    ):
        self.workflow_id = workflow_id
        self.errors = errors or []
        prefix = f"工作流 {workflow_id!r} 校验失败" if workflow_id else "工作流校验失败"
        detail = "；".join(self.errors) if self.errors else message
        super().__init__(f"{prefix}：{detail}")


# ---------------------------------------------------------------------------
# 各段落模型
# ---------------------------------------------------------------------------


def parse_comparison(expression: str) -> tuple[str, float]:
    """``">=0.5"`` → ``(">=", 0.5)``；不合语法就报错（调用方负责包错误信息）。"""
    match = _COMPARISON_RE.match(str(expression))
    if match is None:
        raise ValueError(f"不是合法的比较式：{expression!r}（要写成 >=0.5 / <3 / ==0 这种）")
    return match.group("op"), float(match.group("value"))


def compare(operator: str, actual: float, expected: float) -> bool:
    """按比较式求值（与配方条件 ``applicability.conditions`` 的比较同一套语义）。"""
    if operator == ">":
        return actual > expected
    if operator == ">=":
        return actual >= expected
    if operator == "<":
        return actual < expected
    if operator == "<=":
        return actual <= expected
    if operator == "==":
        return actual == expected
    if operator == "!=":
        return actual != expected
    raise ValueError(f"未知比较运算符：{operator!r}")  # pragma: no cover - parse_comparison 已限制


class ScreenRules(BaseModel):
    """一个阶段的筛选判据（省略 = 全部放行）。"""

    model_config = ConfigDict(extra="forbid")

    require: list[str] = Field(default_factory=list)
    max_force_ev_per_ang: float | None = Field(default=None, ge=0.0)
    band_gap_ev: str | None = None

    @field_validator("require")
    @classmethod
    def _known_fields(cls, value: list[str]) -> list[str]:
        unknown = sorted(set(value) - set(SCREEN_FIELDS))
        if unknown:
            raise ValueError(
                f"require 里有未知字段 {unknown}；支持：{list(SCREEN_FIELDS)}"
                "（拼错不会被静默忽略，否则一条筛选规则会静默失效）"
            )
        return value

    @field_validator("band_gap_ev")
    @classmethod
    def _valid_comparison(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parse_comparison(value)  # 不合语法直接抛
        return value

    def band_gap_rule(self) -> tuple[str, float] | None:
        return parse_comparison(self.band_gap_ev) if self.band_gap_ev else None

    def as_dict(self) -> dict[str, Any]:
        return {
            "require": list(self.require),
            "max_force_ev_per_ang": self.max_force_ev_per_ang,
            "band_gap_ev": self.band_gap_ev,
        }


class StageCalculation(BaseModel):
    """阶段里的一条计算（与请求文档 ``calculations[]`` 同一套字段）。"""

    model_config = ConfigDict(extra="forbid")

    type: str = Field(min_length=1)
    properties: list[str] = Field(default_factory=list)
    policy: CalcPolicy = Field(default_factory=CalcPolicy)
    options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("type")
    @classmethod
    def _known_type(cls, value: str) -> str:
        if value not in CALCULATION_TYPES:
            raise ValueError(
                f"未知 calculation_type {value!r}；合法值见设计文档 §5：{list(CALCULATION_TYPES)}"
            )
        return value

    def to_calc_spec(self) -> CalcSpec:
        return CalcSpec(
            calculation_type=self.type,
            requested_properties=list(self.properties),
            policy=self.policy,
            options=dict(self.options),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "properties": list(self.properties),
            "policy": self.policy.model_dump(exclude_none=True),
            "options": dict(self.options),
        }


class WorkflowStage(BaseModel):
    """一个阶段：算什么 + 输入从哪来 + 通过它的判据。"""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_]*$")
    description: str | None = None
    input: Literal["original", "previous"]
    calculations: list[StageCalculation] = Field(min_length=1)
    screen: ScreenRules | None = None

    @property
    def calculation_types(self) -> list[str]:
        return [calc.type for calc in self.calculations]

    def calc_specs(self) -> list[CalcSpec]:
        return [calc.to_calc_spec() for calc in self.calculations]

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "input": self.input,
            "calculations": [calc.as_dict() for calc in self.calculations],
            "screen": self.screen.as_dict() if self.screen else None,
        }


class Workflow(BaseModel):
    """一份工作流文档（``assayer.workflow/1``）。"""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_id: str = Field(default=WORKFLOW_SCHEMA, alias="schema")
    id: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_]*$")
    version: str = Field(min_length=1)
    description: str | None = None
    stages: list[WorkflowStage] = Field(min_length=1)
    notes: list[str] = Field(default_factory=list)
    source_file: str | None = None
    source_layer: str | None = None

    @model_validator(mode="after")
    def _check_stages(self) -> Workflow:
        seen: set[str] = set()
        for index, stage in enumerate(self.stages):
            if stage.id in seen:
                raise ValueError(f"阶段 id 重复：{stage.id!r}（报告靠它指认步骤，必须唯一）")
            seen.add(stage.id)
            if index == 0 and stage.input == "previous":
                raise ValueError(f"第一阶段 {stage.id!r} 不能 input: previous——它前面没有阶段")
        return self

    @property
    def stage_ids(self) -> list[str]:
        return [stage.id for stage in self.stages]

    def stage(self, stage_id: str) -> WorkflowStage:
        for stage in self.stages:
            if stage.id == stage_id:
                return stage
        raise KeyError(f"工作流 {self.id!r} 没有阶段 {stage_id!r}；现有：{self.stage_ids}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema_id,
            "id": self.id,
            "version": self.version,
            "description": self.description,
            "source_file": self.source_file,
            "source_layer": self.source_layer,
            "stages": [stage.as_dict() for stage in self.stages],
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# 读取与校验
# ---------------------------------------------------------------------------


def validate_workflow_document(
    document: Any,
    *,
    source_file: str | None = None,
    source_layer: str | None = None,
) -> Workflow:
    """把一份已解析的 YAML 文档校验成 :class:`Workflow`。

    校验前先固化"位置相关的默认值"（``input`` 按阶段位置补 ``original``/``previous``），
    这样读出来的对象里每个阶段都**明确写了**输入来源，报告与复核不会有两套解释。
    """
    if not isinstance(document, dict):
        raise WorkflowValidationError(f"{source_file or '工作流文档'} 的顶层必须是映射")

    workflow_id = document.get("id") if isinstance(document.get("id"), str) else None
    unknown = set(document) - _ALLOWED_DOCUMENT_KEYS
    if unknown:
        raise WorkflowValidationError(
            f"顶层有未知键 {sorted(unknown)}；支持：{sorted(_ALLOWED_DOCUMENT_KEYS)}",
            workflow_id=workflow_id,
        )
    schema_id = document.get("schema")
    if schema_id != WORKFLOW_SCHEMA:
        raise WorkflowValidationError(
            f"schema 必须是 {WORKFLOW_SCHEMA!r}，得到 {schema_id!r}"
            "（工作流与配方是两种文档，别把配方文件写进 workflows/）",
            workflow_id=workflow_id,
        )

    raw_stages = document.get("stages")
    if not isinstance(raw_stages, list) or not raw_stages:
        raise WorkflowValidationError("缺少 stages（至少一个阶段）", workflow_id=workflow_id)
    stages: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_stages):
        if not isinstance(raw, dict):
            raise WorkflowValidationError(
                f"stages[{index}] 必须是映射（id/input/calculations/screen）",
                workflow_id=workflow_id,
            )
        stage_unknown = set(raw) - _ALLOWED_STAGE_KEYS
        if stage_unknown:
            raise WorkflowValidationError(
                f"stages[{index}] 有未知键 {sorted(stage_unknown)}；"
                f"支持：{sorted(_ALLOWED_STAGE_KEYS)}",
                workflow_id=workflow_id,
            )
        stage = dict(raw)
        stage_id = stage.get("id")
        if not isinstance(stage_id, str) or not stage_id:
            raise WorkflowValidationError(f"stages[{index}] 缺少 id", workflow_id=workflow_id)
        if "input" not in stage:
            # 默认值按位置定：第一阶段用原始结构，其后默认接上一阶段的 CONTCAR
            stage["input"] = "original" if index == 0 else "previous"
        if stage["input"] not in STAGE_INPUTS:
            raise WorkflowValidationError(
                f"阶段 {stage_id!r} 的 input 只能是 {list(STAGE_INPUTS)}，得到 {stage['input']!r}",
                workflow_id=workflow_id,
            )
        calculations = stage.get("calculations")
        if not isinstance(calculations, list) or not calculations:
            raise WorkflowValidationError(
                f"阶段 {stage_id!r} 缺少 calculations（至少一条）", workflow_id=workflow_id
            )
        for calc_index, calc in enumerate(calculations):
            if not isinstance(calc, dict):
                raise WorkflowValidationError(
                    f"阶段 {stage_id!r} 的 calculations[{calc_index}] 必须是映射",
                    workflow_id=workflow_id,
                )
            calc_unknown = set(calc) - _ALLOWED_CALC_KEYS
            if calc_unknown:
                raise WorkflowValidationError(
                    f"阶段 {stage_id!r} 的 calculations[{calc_index}] 有未知键 "
                    f"{sorted(calc_unknown)}；支持：{sorted(_ALLOWED_CALC_KEYS)}",
                    workflow_id=workflow_id,
                )
        screen = stage.get("screen")
        if screen is not None:
            if not isinstance(screen, dict):
                raise WorkflowValidationError(
                    f"阶段 {stage_id!r} 的 screen 必须是映射", workflow_id=workflow_id
                )
            screen_unknown = set(screen) - _ALLOWED_SCREEN_KEYS
            if screen_unknown:
                raise WorkflowValidationError(
                    f"阶段 {stage_id!r} 的 screen 有未知键 {sorted(screen_unknown)}；"
                    f"支持：{sorted(_ALLOWED_SCREEN_KEYS)}",
                    workflow_id=workflow_id,
                )
        stages.append(stage)

    normalized = {**document, "stages": stages}
    try:
        return Workflow.model_validate(
            {
                **normalized,
                "source_file": source_file,
                "source_layer": source_layer,
            }
        )
    except ValidationError as exc:
        # 只捕获 pydantic 字段校验错误。validator 里漏出的 TypeError/AttributeError
        # 是真代码 bug，让它照常上抛（不包装成"工作流字段问题"）。
        raise WorkflowValidationError(_validation_message(exc), workflow_id=workflow_id) from exc


def _validation_message(exc: ValidationError) -> str:
    """把 pydantic 的 ``ValidationError`` 压成一句人话（带字段位置）。

    默认的 ``str(exc)`` 第一行是"1 validation error for Workflow"，真正的理由在下面几行；
    只取第一行等于把"阶段 id 重复"这种关键信息丢掉。
    """
    messages: list[str] = []
    for item in exc.errors():
        message = str(item.get("msg") or "").strip()
        if message.startswith("Value error, "):
            message = message[len("Value error, ") :]
        location = ".".join(str(part) for part in (item.get("loc") or ()))
        messages.append(f"{location}：{message}" if location else message)
    return "；".join(messages) if messages else str(exc).splitlines()[0]


def load_workflow_file(path: str | Path, *, source_layer: str | None = None) -> Workflow:
    """读取一个工作流 YAML 文件并校验。"""
    target = Path(path)
    try:
        document = yaml.safe_load(target.read_text(encoding="utf-8"))
    except OSError as exc:
        raise WorkflowValidationError(f"读不到工作流文件 {target}：{exc}") from exc
    except yaml.YAMLError as exc:
        raise WorkflowValidationError(f"{target} 的 YAML 语法错误：{exc}") from exc
    if document is None:
        raise WorkflowValidationError(f"{target} 是空的")
    return validate_workflow_document(document, source_file=str(target), source_layer=source_layer)
