"""配方 Schema（设计文档 §3.2.1）。

这里是"配方的语法"：一个 YAML 要成为合法配方必须有什么。
物理内容一律不在此处——本模块不出现任何泛函/元素的硬编码分支（全局判据 1）。

**逐字段 JSON Schema 校验**在加载时执行（任务 P0-02 验收：缺 ``provides``/``engines``
的 YAML 必须报错）；``modifiers`` 的 ``when`` 表达式语法也在这里静态校验，
使"配方写错"在加载期就暴露，而不是等到选择器运行。
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from assayer.models.material import Dimensionality, MagneticOrder, MaterialSpec, Metallicity

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

CALCULATION_TYPES: tuple[str, ...] = (
    # 设计文档 §5 映射表的 12 行（十大类 + vdW 体系 + 高通量筛选）
    "electronic_structure",
    "structure_optimization",
    "stability",
    "mechanical",
    "thermal",
    "optical",
    "magnetic",
    "transport",
    "catalysis",
    "surface",
    "vdw",
    "high_throughput",
)

KPOINT_SCHEMES: tuple[str, ...] = (
    "auto_density",
    "line",
    "gamma",
    "explicit",
    "mps",
    "patch",
)

# ``band_gap_ev: ">3.0"`` 这类比较表达式
_COMPARISON_RE = re.compile(r"^\s*(?P<op>>=|<=|>|<|==|!=)\s*(?P<value>-?\d+(?:\.\d+)?)\s*$")
# ``{"element:Fe": ">=1"}`` 这类比值表达式
_RATIO_RE = re.compile(r"^\s*(?P<op>>=|<=|>|<|==)\s*(?P<value>-?\d+(?:\.\d+)?)\s*$")
_MATERIAL_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "dimensionality",
        "metallicity",
        "magnetic",
        "magnetic_order",
        "band_gap_ev",
        "contains_f",
        "contains_heavy",
        "contains_element",
        "contains_magnetic_element",
        "vdw_dominated",
        "charge_state",
        # charge_state 是 int | None：None = "这不是缺陷超胞"。光靠数值条件（==0 / !=0）
        # 区分不出"完整晶体"和"中性缺陷"（两者的数值都是 0/未设），所以要一个
        # 显式的布尔判据：这个字段到底有没有被声明。
        "charge_state_declared",
        "num_sites",
        # 扩展：conditions/when 里也能直接写位点数条件。registry 旧字段表已认这两个
        # 名字，但旧实现 getattr(material, "min_sites") 会 AttributeError——统一实现
        # 把它们映射到 ``material.num_sites``（表达式自带比较方向）。
        "min_sites",
        "max_sites",
        "lattice_constant_a",
        "is_metal",
        "is_insulator",
        "is_semiconductor",
    }
)

#: 这些字段接受**枚举字符串或列表**（``metallicity: metal`` / ``metallicity: [metal, insulator]``），
#: 不做比较表达式校验；其余字段的字符串值必须是 ``>3.0`` 这类比较式。
_ENUM_LIKE_FIELDS: frozenset[str] = frozenset(
    {
        "dimensionality",
        "metallicity",
        "magnetic_order",
        "contains_element",
        "element",
    }
)

#: 这些字段只接受布尔
_BOOLEAN_FIELDS: frozenset[str] = frozenset(
    {
        "magnetic",
        "contains_f",
        "contains_heavy",
        "contains_magnetic_element",
        "vdw_dominated",
        "charge_state_declared",
        "is_metal",
        "is_insulator",
        "is_semiconductor",
    }
)

# ---------------------------------------------------------------------------
# 条件判定的运行时字段表（:func:`match_material_field` 单一实现使用）
# ---------------------------------------------------------------------------

#: 直接读同名布尔属性的字段。``contains_magnetic_element`` 不在表内：材料侧的名字是
#: 派生属性 ``has_magnetic_element``，单独处理。
_BOOL_MATERIAL_FIELDS: frozenset[str] = frozenset(
    {"vdw_dominated", "contains_f", "contains_heavy", "magnetic"}
)

#: 枚举材料字段：实际值取 ``<Enum>.value`` 的字符串形式，None = 不满足。
_ENUM_MATERIAL_FIELDS: frozenset[str] = frozenset(
    {"dimensionality", "metallicity", "magnetic_order"}
)

#: 直接读同名数值属性的字段（None = 不满足）。
_NUMERIC_MATERIAL_FIELDS: frozenset[str] = frozenset({"band_gap_ev", "num_sites", "charge_state"})

#: ``is_*`` 布尔字段 → 由 ``metallicity`` 派生。schema 的 ``_BOOLEAN_FIELDS`` 认这些键，
#: 统一判定实现也必须认得——否则又是"配方能加载、却永远选不中"（旧实现里
#: ``when_matches``/``_condition_matches`` 都直接落到 unknown，静默不匹配）。
_METALLICITY_BOOL_FIELDS: dict[str, str] = {
    "is_metal": "metal",
    "is_insulator": "insulator",
    "is_semiconductor": "semiconductor",
}


class RecipeValidationError(ValueError):
    """配方不合法（Schema 或语义）。消息里必须带上 ``recipe id`` 与出错字段。"""

    def __init__(
        self, message: str, *, recipe_id: str | None = None, errors: list[str] | None = None
    ):
        self.recipe_id = recipe_id
        self.errors = errors or []
        prefix = f"配方 {recipe_id!r} 校验失败" if recipe_id else "配方校验失败"
        detail = "；".join(self.errors) if self.errors else message
        super().__init__(f"{prefix}：{detail}")


# ---------------------------------------------------------------------------
# 各段落模型
# ---------------------------------------------------------------------------


class Applicability(BaseModel):
    """适用条件：决定选择器是否认为它"能算"（设计文档 §3.2.1）。"""

    model_config = ConfigDict(extra="forbid")

    dimensionality: list[Dimensionality] | None = None
    metallicity: list[Metallicity] | None = None
    magnetic_order: list[MagneticOrder] | None = None
    calculation_types: list[str] | None = None
    requires_prerequisite: list[str] = Field(default_factory=list)
    excludes: list[str] = Field(default_factory=list)
    requires_elements: list[str] = Field(default_factory=list)
    min_sites: int | None = Field(default=None, ge=1)
    max_sites: int | None = Field(default=None, ge=1)
    engine: list[str] | None = None
    conditions: dict[str, Any] = Field(
        default_factory=dict,
        description='材料字段上的条件，如 {"band_gap_ev": ">3.0"} 或 {"contains_f": true}',
    )

    @field_validator("calculation_types")
    @classmethod
    def _known_calc_types(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        unknown = [v for v in value if v not in CALCULATION_TYPES]
        if unknown:
            raise ValueError(
                f"未知 calculation_type：{unknown}；合法值见设计文档 §5：{list(CALCULATION_TYPES)}"
            )
        return value

    @field_validator("conditions")
    @classmethod
    def _known_condition_keys(cls, value: dict[str, Any]) -> dict[str, Any]:
        _check_condition_map(value, label="conditions")
        return value

    @model_validator(mode="after")
    def _check_ranges(self) -> Applicability:
        if (
            self.min_sites is not None
            and self.max_sites is not None
            and self.min_sites > self.max_sites
        ):
            raise ValueError("min_sites 不能大于 max_sites")
        return self


class Modifier(BaseModel):
    """修饰符：按材料性质改写参数——**物理知识的载体**（设计文档 §3.2.1）。

    ``when`` 为真时把 ``set`` 合并进已解析参数，并把 ``reason`` 记进解释报告。

    ``steps`` 是**步骤作用域**（可选）：只对列名的步骤生效，空表示所有步骤。
    为什么需要它：同一个配方里的各步骤物理性质可以不同——最典型的是
    ``ISMEAR``：金属的 SCF/DOS 该用四面体法（``-5``），但**线模式能带步**的 k 点
    不是网格，四面体积分在那里没有意义（2026-11-22 跑 Fe 前发现的真实问题：
    金属修饰会把 ``-5`` 带进线模式带步）。用作用域表达比让模板"打赢"修饰符安全
    ——后者会破坏"用户 > 修饰符 > 模板"的既有优先级。
    """

    model_config = ConfigDict(extra="forbid")

    when: dict[str, Any] = Field(min_length=1)
    set: dict[str, Any] = Field(min_length=1)
    reason: str | None = None
    #: 仅对这些步骤名生效（空 = 全部步骤）。
    steps: list[str] = Field(default_factory=list)

    @field_validator("when")
    @classmethod
    def _known_when_keys(cls, value: dict[str, Any]) -> dict[str, Any]:
        _check_condition_map(value, label="when")  # 与 applicability.conditions 同一套语法
        return value

    @field_validator("set")
    @classmethod
    def _set_is_flat(cls, value: dict[str, Any]) -> dict[str, Any]:
        """``set`` 里的键是 INCAR 标签或已解析参数名，值必须是标量或简单列表。"""
        for key, item in value.items():
            if isinstance(item, dict):
                raise ValueError(
                    f"set.{key} 不能是嵌套字典；请用顶层参数名（如 encut/ncore/ismear）"
                )
        return value

    @field_validator("steps")
    @classmethod
    def _steps_are_clean(cls, value: list[str]) -> list[str]:
        """步骤名不能为空、不能重复（重复是小笔误，但会让"为什么没生效"难查）。"""
        cleaned = [str(item).strip() for item in value]
        if any(not item for item in cleaned):
            raise ValueError("modifier.steps 里不能有空步骤名")
        duplicated = sorted({item for item in cleaned if cleaned.count(item) > 1})
        if duplicated:
            raise ValueError(f"modifier.steps 有重复步骤名：{duplicated}")
        return cleaned


class ValidationCheck(BaseModel):
    """配方声明的验收判据（设计文档 §3.2.1 validation 段）。"""

    model_config = ConfigDict(extra="forbid")

    check: str
    value: float | None = None
    tolerance: float | None = None
    severity: Literal["info", "warning", "error"] = "error"
    message: str | None = None


class EngineStep(BaseModel):
    """一个引擎步骤（引擎自己的参数渲染模板，设计文档 §3.2.1 engines 段）。"""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str | None = None
    incar: dict[str, Any] = Field(default_factory=dict)
    kpoints: dict[str, Any] = Field(default_factory=lambda: {"scheme": "auto_density"})
    poscar: dict[str, Any] = Field(default_factory=dict)
    potcar: dict[str, Any] = Field(default_factory=dict)
    depends_on_step: str | None = Field(
        default=None, description="同配方内前置步骤名（配方内的串行链）"
    )
    resources: dict[str, Any] = Field(default_factory=dict)
    restart_from: dict[str, str] = Field(default_factory=dict)

    @field_validator("kpoints")
    @classmethod
    def _known_scheme(cls, value: dict[str, Any]) -> dict[str, Any]:
        scheme = value.get("scheme", "auto_density")
        if scheme not in KPOINT_SCHEMES:
            raise ValueError(f"kpoints.scheme 未知：{scheme!r}；合法值：{list(KPOINT_SCHEMES)}")
        return value


class EngineRecipe(BaseModel):
    """某个引擎（vasp/qe/...）下的完整步骤序列与指纹键。"""

    model_config = ConfigDict(extra="forbid")

    functional: str | None = None
    steps: list[EngineStep] = Field(min_length=1)
    fingerprint_keys: list[str] = Field(
        default_factory=list, description="参与 cache_key 的参数名（设计文档 §3.6）"
    )
    parsers: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_step_names(self) -> EngineRecipe:
        names = [s.name for s in self.steps]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"步骤名重复：{duplicates}")
        for step in self.steps:
            if step.depends_on_step and step.depends_on_step not in names:
                raise ValueError(
                    f"步骤 {step.name!r} 的 depends_on_step={step.depends_on_step!r} 不存在"
                )
        return self


class Recipe(BaseModel):
    """一个配方（设计文档 §3.2.1）。"""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_]*$")
    version: str = Field(min_length=1)
    calculation_type: str
    provides: list[str] = Field(min_length=1)
    description: str | None = None
    # 客观事实：复杂度（可解释，不参与"打分玄学"）
    accuracy: Literal["fast", "balanced", "accurate"] = "balanced"
    method: str | None = Field(default=None, description="方法标签，如 GGA / GGA+U / hybrid")
    # 主观偏好：越高越优先（设计文档 §3.2.1 method_bias）
    method_bias: dict[str, float] = Field(default_factory=dict)
    applicability: Applicability = Field(default_factory=Applicability)
    modifiers: list[Modifier] = Field(default_factory=list)
    depends_on: list[dict[str, Any]] = Field(default_factory=list)
    engines: dict[str, EngineRecipe] = Field(min_length=1)
    validation: list[ValidationCheck] = Field(default_factory=list)
    parsers: list[str] = Field(default_factory=list)
    resource_profile: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    source_file: str | None = None
    source_layer: str | None = None

    @field_validator("calculation_type")
    @classmethod
    def _known_calculation_type(cls, value: str) -> str:
        if value not in CALCULATION_TYPES:
            raise ValueError(
                f"未知 calculation_type：{value!r}；合法值见设计文档 §5：{list(CALCULATION_TYPES)}"
            )
        return value

    @model_validator(mode="after")
    def _check_provides_and_engines(self) -> Recipe:
        """P0-02 验收：缺 ``provides`` / ``engines`` 必须报错（不是警告）。"""
        if not self.provides:
            raise ValueError("缺少 provides：配方必须声明它产出哪些性质")
        if not self.engines:
            raise ValueError("缺少 engines：配方必须声明至少一个引擎的渲染模板")
        for dep in self.depends_on:
            if "recipe" not in dep:
                raise ValueError(f"depends_on 条目缺少 recipe 字段：{dep!r}")
        return self

    # ------------------------------------------------------------ 便捷视图

    @property
    def version_tuple(self) -> tuple[int, ...]:
        parts: list[int] = []
        for chunk in str(self.version).split("."):
            digits = re.sub(r"\D", "", chunk)
            parts.append(int(digits) if digits else 0)
        return tuple(parts)

    def engine_recipe(self, engine: str) -> EngineRecipe:
        try:
            return self.engines[engine]
        except KeyError as exc:
            raise KeyError(
                f"配方 {self.id!r} 不支持引擎 {engine!r}；它支持 {sorted(self.engines)}"
            ) from exc

    def prerequisite_recipes(self) -> list[str]:
        return [str(dep["recipe"]) for dep in self.depends_on]

    def matcher_summary(self) -> str:
        """一行描述适用条件（``recipes list`` 用）。"""
        bits: list[str] = []
        app = self.applicability
        if app.dimensionality:
            bits.append("dim=" + "/".join(d.value for d in app.dimensionality))
        if app.metallicity:
            bits.append("metal=" + "/".join(m.value for m in app.metallicity))
        if app.magnetic_order:
            bits.append("mag=" + "/".join(m.value for m in app.magnetic_order))
        for key, expected in sorted(app.conditions.items()):
            bits.append(f"{key}{expected}" if isinstance(expected, str) else f"{key}={expected}")
        if app.requires_prerequisite:
            bits.append("needs=" + ",".join(app.requires_prerequisite))
        if app.excludes:
            bits.append("excludes=" + ",".join(app.excludes))
        return " ".join(bits) or "（无条件）"


# ---------------------------------------------------------------------------
# 表达式静态校验
# ---------------------------------------------------------------------------


def _check_condition_expression(name: str, expected: Any) -> None:
    """条件表达式的语法检查：字符串只允许 ``>3.0`` 这类比较，列表必须是数字。"""
    if isinstance(expected, str) and not _COMPARISON_RE.match(expected):
        raise ValueError(
            f"{name} 的字符串值 {expected!r} 不是合法比较表达式"
            "（形如 '>3.0' / '<=0.5'）；要枚举请用列表"
        )
    if isinstance(expected, (list, tuple)):
        if not expected:
            raise ValueError(f"{name} 的列表不能为空")
        # 走到这里的字段都是数值字段（element:/布尔/枚举/contains_element 在前面分支
        # 就 continue 了）。列表里出现字符串会在匹配期 ``float(...)`` 崩掉——那是
        # "配方加载通过、选择时崩"，所以在加载期就拒绝。
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float)) for value in expected
        ):
            raise ValueError(
                f"{name} 的列表值必须全是数字，得到 {expected!r}；"
                "元素/枚举字段请直接用字符串或字符串列表"
            )


def _check_ratio_expression(name: str, expected: Any) -> None:
    if isinstance(expected, str) and not _RATIO_RE.match(expected):
        raise ValueError(f"{name} 的值 {expected!r} 不是合法比值表达式（形如 '>=1'）")


def _check_condition_map(value: dict[str, Any], *, label: str) -> None:
    """校验一张"材料字段 → 期望值"的映射（``applicability.conditions`` 与 ``modifiers.when``）。

    四条规则（与唯一判定实现 :func:`match_material_field` 的语义一一对应，不存在
    第二份字段表需要手工同步）：

    * ``element:X`` → 比值表达式（``>=0.25``）；
    * 布尔字段 → 只接受 ``true``/``false``；
    * 枚举字段（dimensionality/metallicity/magnetic_order）→ 接受字符串或列表；
    * 其余字段的字符串 → 必须是比较表达式（``>3.0``）。
    """
    for key, expected in value.items():
        if not isinstance(key, str):
            raise ValueError(f"{label} 的键必须是字符串，得到 {key!r}")
        if key.startswith("element:"):
            _check_ratio_expression(f"{label}.{key}", expected)
            continue
        if key not in _MATERIAL_FIELD_NAMES:
            raise ValueError(
                f"{label} 里的键 {key!r} 不是已知材料字段；"
                f"已知字段：{sorted(_MATERIAL_FIELD_NAMES)}；元素比值请写 'element:Fe'"
            )
        if key in _BOOLEAN_FIELDS:
            if not isinstance(expected, bool):
                raise ValueError(
                    f"{label}.{key} 是布尔字段，取值必须是 true/false，得到 {expected!r}"
                )
            continue
        if key in _ENUM_LIKE_FIELDS:
            if isinstance(expected, str):
                if not expected.strip():
                    raise ValueError(f"{label}.{key} 的取值不能为空")
            elif isinstance(expected, (list, tuple)):
                if not expected:
                    raise ValueError(f"{label}.{key} 的列表不能为空")
            else:
                raise ValueError(f"{label}.{key} 需要字符串或列表，得到 {type(expected).__name__}")
            continue
        _check_condition_expression(f"{label}.{key}", expected)


# ---------------------------------------------------------------------------
# 入口函数
# ---------------------------------------------------------------------------


def validate_recipe_document(
    document: dict[str, Any],
    *,
    source_file: str | None = None,
    source_layer: str | None = None,
) -> Recipe:
    """校验一份配方文档并返回 :class:`Recipe`。

    出错时抛 :class:`RecipeValidationError`，消息里逐条列出**所有**问题
    （而不是第一个）——配方作者一次就能改完。
    """
    if not isinstance(document, dict):
        raise RecipeValidationError(f"配方顶层必须是映射，得到 {type(document).__name__}")

    payload = dict(document)
    payload.pop("schema", None)
    missing = [
        key
        for key in ("id", "version", "calculation_type", "provides", "engines")
        if key not in payload or payload[key] in (None, "", [], {})
    ]
    if missing:
        recipe_id = payload.get("id")
        raise RecipeValidationError(
            f"缺少必填字段：{missing}", recipe_id=recipe_id if isinstance(recipe_id, str) else None
        )

    payload.setdefault("source_file", source_file)
    payload.setdefault("source_layer", source_layer)
    try:
        return Recipe.model_validate(payload)
    except ValidationError as exc:
        # 只捕获 pydantic 字段校验错误 → 统一异常类型。validator 里漏出的
        # TypeError/AttributeError 是真代码 bug，让它照常上抛（不包装成"配方字段问题"）。
        errors = _format_pydantic_errors(exc)
        recipe_id = payload.get("id")
        raise RecipeValidationError(
            "见下列字段问题",
            recipe_id=recipe_id if isinstance(recipe_id, str) else None,
            errors=errors,
        ) from exc


def _format_pydantic_errors(exc: ValidationError) -> list[str]:
    """把 pydantic 字段错误逐条渲染成 ``<字段位置>: <理由>``。"""
    formatted: list[str] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ()))
        formatted.append(f"{location or '<root>'}: {error.get('msg')}")
    return formatted


def depends_on_edges(recipe: Recipe) -> list[str]:
    """``depends_on`` 里的配方 id 列表（用于拓扑排序/环检测）。"""
    return recipe.prerequisite_recipes()


def match_material_field(
    field_name: str, expected: Any, material: MaterialSpec
) -> tuple[bool, Any]:
    """判定单条"材料字段 → 期望值"条件；返回 ``(是否满足, 实际值)``。

    **这是唯一实现**：``modifiers[].when``（:func:`when_matches`）与
    ``applicability.conditions`` / ``applicability.excludes``
    （``registry/registry.py`` 的 ``_condition_matches`` / ``_exclude_matches``）都
    委托到这里，不再有第二份字段表需要手工同步（2026-11-25 曾因两套字段表不同步
    导致"配方能加载、却永远选不中"）。

    支持的全部字段：

    * ``element:<X>``：元素占比与比值表达式比较（实际值 = 占比）；
    * 布尔字段：``vdw_dominated`` / ``contains_f`` / ``contains_heavy`` / ``magnetic`` /
      ``contains_magnetic_element``（后者读材料侧的派生属性 ``has_magnetic_element``）；
      以及由 ``metallicity`` 派生的 ``is_metal`` / ``is_insulator`` / ``is_semiconductor``
      （金属性未判定时这三个字段判不满足，避免 ``is_metal: false`` 把未知当绝缘体）；
    * 枚举字段：``dimensionality`` / ``metallicity`` / ``magnetic_order``——实际值为
      ``None`` 时判不满足；
    * ``contains_element``：期望列表/单值里任一元素在材料元素表里（实际值 = 命中的元素）；
    * 数值字段：``band_gap_ev`` / ``num_sites`` / ``charge_state`` /
      ``lattice_constant_a``，以及 ``min_sites`` / ``max_sites``（registry 旧字段表
      就认这两个名字，这里映射到 ``material.num_sites``，由表达式自带比较方向）；
    * 其余字段一律返回 ``(False, "unknown_field")``——**绝不静默通过**：宁可少选一个
      候选，也不静默套用一条作者没打算命中的物理修饰。
    """
    if not isinstance(field_name, str):  # pragma: no cover - schema 已限制
        return False, "unknown_field"

    if field_name.startswith("element:"):
        element = field_name.split(":", 1)[1]
        actual = _element_ratio(element, material)
        return _ratio_expression_matches(expected, actual), actual

    if field_name == "charge_state_declared":
        # 派生字段：charge_state 是否**被声明**（不是它的数值）
        declared = material.charge_state is not None
        return declared is bool(expected), declared

    if field_name == "contains_magnetic_element":
        magnetic = material.has_magnetic_element
        return bool(magnetic) is bool(expected), magnetic

    if field_name in _BOOL_MATERIAL_FIELDS:
        raw_value = getattr(material, field_name, None)
        return bool(raw_value) is bool(expected), raw_value

    if field_name in _METALLICITY_BOOL_FIELDS:
        wanted_metallicity = _METALLICITY_BOOL_FIELDS[field_name]
        raw_metallicity = material.metallicity
        if raw_metallicity is None:
            # 金属性未知：既不匹配 "是"、也**不匹配 "不是"**——否则
            # ``is_metal: false`` 会把"还没判定金属性"的材料当成绝缘体选出来。
            return False, None
        actual_metallicity = str(getattr(raw_metallicity, "value", raw_metallicity))
        return (actual_metallicity == wanted_metallicity) is bool(expected), actual_metallicity

    if field_name in _ENUM_MATERIAL_FIELDS:
        raw = getattr(material, field_name, None)
        if raw is None:
            return False, None
        enum_value = str(getattr(raw, "value", raw))
        wanted_enum = _as_list(expected)
        return enum_value in [str(value) for value in wanted_enum], enum_value

    if field_name == "contains_element":
        wanted_elements = [str(value) for value in _as_list(expected)]
        present = [element for element in wanted_elements if element in material.elements]
        return bool(present), present

    if field_name in _NUMERIC_MATERIAL_FIELDS:
        numeric_value = getattr(material, field_name)
        if numeric_value is None:
            return False, None
        return _numeric_expression_matches(expected, float(numeric_value)), numeric_value

    if field_name == "lattice_constant_a":
        actual_a = float(material.structure.lattice.a)
        return _numeric_expression_matches(expected, actual_a), actual_a

    if field_name in {"min_sites", "max_sites"}:
        actual_sites = material.num_sites
        # 字段名自带方向：``min_sites: 2`` = "至少 2 个位点"、``max_sites: 8`` = "至多 8 个"。
        # 但字段表与 ``Applicability.min_sites``（>=）是两处语义——裸数字绝不能当成等值，
        # 否则 ``min_sites: 2`` 会在 16 位点的超胞上静默不命中（复核 2026-12-13 抓出）。
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            if field_name == "min_sites":
                return actual_sites >= expected, actual_sites
            return actual_sites <= expected, actual_sites
        return _numeric_expression_matches(expected, float(actual_sites)), actual_sites

    return False, "unknown_field"


def when_matches(when: dict[str, Any], material: MaterialSpec) -> bool:
    """``modifiers[].when`` 的匹配判定（``selector`` 解析参数时调用）。

    这里只做一层循环，每条条件都交给唯一实现 :func:`match_material_field`；因此
    ``applicability.conditions``（``RecipeRegistry.explain_exclusion``）与
    ``modifiers[].when`` 的语义**天然一致**，无需再维护两份字段表。合并后这里也
    顺带支持 ``min_sites`` / ``max_sites``（按 ``num_sites`` 比较），属于可接受的扩展。

    任一条不满足即整体不匹配；未覆盖的字段由 :func:`match_material_field` 判为
    不满足——宁可少选一个候选，也不静默套用一条作者没打算命中的物理修饰
    （全局判据 1 的反面：物理分支必须来自配方）。
    """
    if not isinstance(material, MaterialSpec):  # pragma: no cover - 防御
        return False
    return all(match_material_field(key, expected, material)[0] for key, expected in when.items())


def _element_ratio(element: str, material: MaterialSpec) -> float:
    """元素占比 = 该元素位点数 / 总位点数（空结构为 0.0，MaterialSpec 已挡住空结构）。"""
    total = material.num_sites
    if total == 0:  # pragma: no cover - 空结构已被 MaterialSpec 拒绝
        return 0.0
    count = sum(1 for site in material.structure if str(site.specie) == element)
    return count / total


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _ratio_expression_matches(expected: Any, actual: float) -> bool:
    if isinstance(expected, str):
        match = _RATIO_RE.match(expected)
        if match is None:
            return False
        return _apply_op(match.group("op"), actual, float(match.group("value")))
    if isinstance(expected, (int, float)):
        return actual == float(expected)
    return False


def _numeric_expression_matches(expected: Any, actual: float) -> bool:
    if isinstance(expected, str):
        match = _COMPARISON_RE.match(expected)
        if match is None:
            return False
        return _apply_op(match.group("op"), actual, float(match.group("value")))
    if isinstance(expected, (list, tuple, set)):
        try:
            wanted_values = [float(value) for value in expected]
        except (TypeError, ValueError):
            # 加载期已由 ``_check_condition_expression`` 拒绝；这里只是防御
            # 程序化调用（未过 schema 的 dict）——不静默套用、也不崩。
            return False
        return actual in wanted_values
    if isinstance(expected, bool):
        return bool(actual) is expected
    if isinstance(expected, (int, float)):
        return actual == float(expected)
    return False


def _apply_op(op: str, left: float, right: float) -> bool:
    if op == ">":
        return left > right
    if op == ">=":
        return left >= right
    if op == "<":
        return left < right
    if op == "<=":
        return left <= right
    if op == "==":
        return left == right
    if op == "!=":
        return left != right
    raise ValueError(f"未知比较运算符：{op!r}")  # pragma: no cover - schema 已限制
