"""配方注册表：分层覆盖 + 发现（设计文档 §3.2.1、§10.1）。

分层顺序固定为 ``builtin`` → ``user`` → ``project``，**后加载覆盖前者**；
同一 ``id`` 出现在多层时按层深合并（规则见 :mod:`assayer.registry.loader`）。

发现（``--type`` / ``--for``）只做**可审查的候选筛选**：命中的返回，被排除的
也要能说出"被哪条规则排除"（设计文档 §3.2.1「可发现性」与 §3.2.2 Step 1）。
真正带打分的决策在 ``selector/``（P1），本模块不替它做选择。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from assayer.models.material import Dimensionality, MagneticOrder, MaterialSpec, Metallicity
from assayer.registry.loader import (
    BUILTIN_RECIPES_DIR,
    LAYER_BUILTIN,
    LAYER_PROJECT,
    LAYER_USER,
    RecipeLoadError,
    deep_merge,
    is_workflow_path,
    read_yaml_file,
    resolve_user_recipes_dir,
)
from assayer.registry.schema import (
    Applicability,
    Recipe,
    RecipeValidationError,
    match_material_field,
    validate_recipe_document,
)

logger = logging.getLogger(__name__)

#: 被排除的原因（可审查）
EXCLUSION_UNKNOWN_FIELD = "unknown_material_field"
EXCLUSION_DIMENSIONALITY = "dimensionality_mismatch"
EXCLUSION_METALLICITY = "metallicity_mismatch"
EXCLUSION_MAGNETIC_ORDER = "magnetic_order_mismatch"
EXCLUSION_CONDITION = "condition_not_met"
EXCLUSION_ELEMENT = "required_element_missing"
EXCLUSION_SITES = "site_count_out_of_range"
EXCLUSION_ENGINE = "engine_unsupported"
EXCLUSION_USER = "excluded_by_recipe_rule"


@dataclass(frozen=True)
class RecipeLoadProblem:
    """一份没能进入注册表的配方文件的加载问题（**带层与文件路径**）。"""

    layer: str
    path: Path | None
    message: str

    def render(self) -> str:
        """渲染成可读的一行；文件路径与层必须出现（用户要知道改哪份文件）。

        注意**不要**在消息里用 ``[layer]`` 这种方括号写法：这些消息会经 Rich
        ``console.print`` 输出，方括号会被当成样式标记吞掉（层名就看不见了）。
        """
        location = str(self.path) if self.path is not None else "（未知文件）"
        text = self.message
        if location not in text:
            text = f"{location}：{text}"
        return f"{self.layer} 层：{text}"


class RecipeRegistry:
    """分层配方注册表。"""

    def __init__(
        self,
        *,
        builtin_dir: Path | None = None,
        user_dir: Path | None = None,
        project_dir: Path | None = None,
        strictly: bool = False,
        tolerate_layer_errors: bool = False,
    ) -> None:
        """构造注册表。

        ``strictly``：任何层加载失败都直接抛异常（``-Verify`` 式自检用）。

        ``tolerate_layer_errors``：**查看型命令**（``doctor`` / ``recipes list``）置
        ``True``——它们要能把这些错误展示出来。其余命令保持 ``False``：用户/项目层
        有覆盖文件加载失败时，访问注册表即拒绝继续（``RecipeLoadError``，CLI 退出码 2），
        避免"覆盖没生效却静默回退内置配方"。内置层错误不触发该阻断（与接线前一致，
        由 ``errors``/``doctor`` 展示）。
        """
        #: 真正被加载的层（按加载顺序，后者覆盖前者）
        self.layers: list[tuple[str, Path]] = []
        for layer, directory in (
            (LAYER_BUILTIN, builtin_dir if builtin_dir is not None else BUILTIN_RECIPES_DIR),
            (LAYER_USER, user_dir),
            (LAYER_PROJECT, project_dir),
        ):
            if directory is not None:
                self.layers.append((layer, Path(directory)))
        self.strictly = strictly
        self.tolerate_layer_errors = tolerate_layer_errors
        self._recipes: dict[str, Recipe] = {}
        self._contributions: dict[str, list[tuple[str, Path]]] = {}
        self._errors: list[str] = []
        self._problems: list[RecipeLoadProblem] = []
        self.reload()

    # ------------------------------------------------------------------ 加载

    def reload(self) -> None:
        """重新扫描所有层。幂等：可反复调用（``-Verify`` 式自检需要）。"""
        self._recipes = {}
        self._contributions = {}
        self._errors = []
        self._problems = []
        documents: dict[str, dict[str, Any]] = {}
        for layer, directory in self.layers:
            if not directory.exists():
                logger.debug("配方层 %s 目录不存在，跳过：%s", layer, directory)
                continue
            for path in sorted(directory.rglob("*.yaml")):
                if path.name.startswith("_"):
                    continue
                if is_workflow_path(path, directory):
                    # ``workflows/`` 里是工作流文档（P4-04），不是配方：跳过，
                    # 免得每个工作流都被记成一条"配方校验失败"。
                    continue
                try:
                    document = read_yaml_file(path)
                except RecipeLoadError as exc:
                    self._record_error(str(exc), layer=layer, path=path)
                    continue
                recipe_id = document.get("id")
                if not isinstance(recipe_id, str) or not recipe_id:
                    self._record_error("配方缺少 id，无法归入注册表", layer=layer, path=path)
                    continue
                if path.stem != recipe_id:
                    self._record_error(
                        f"配方 id={recipe_id!r} 与文件名 {path.stem!r} 不一致",
                        layer=layer,
                        path=path,
                    )
                    continue
                if recipe_id in documents:
                    documents[recipe_id] = deep_merge(documents[recipe_id], document)
                else:
                    documents[recipe_id] = dict(document)
                self._contributions.setdefault(recipe_id, []).append((layer, path))

        for recipe_id, document in documents.items():
            layers = self._contributions[recipe_id]
            try:
                recipe = validate_recipe_document(
                    document,
                    source_file=str(layers[-1][1]),
                    source_layer=layers[-1][0],
                )
            except RecipeValidationError as exc:
                # schema 非法：出错文档由所有贡献层深合并而来；把合并来源一起写进
                # 消息（最高层即用户最后编辑的那份覆盖文件），否则用户不知道改哪份。
                contributors = "、".join(f"{layer}={path}" for layer, path in layers)
                self._record_error(
                    f"{exc}（合并来源：{contributors}）",
                    layer=layers[-1][0],
                    path=layers[-1][1],
                )
                continue
            self._recipes[recipe_id] = recipe

        if self.strictly and self._errors:
            raise RecipeValidationError("严格模式下配方加载失败", errors=self._errors)

    def _record_error(self, message: str, *, layer: str, path: Path) -> None:
        problem = RecipeLoadProblem(layer=layer, path=Path(path), message=message)
        self._problems.append(problem)
        self._errors.append(problem.render())
        logger.warning("配方加载问题：%s", problem.render())

    # -------------------------------------------------------------- 基本访问

    @property
    def errors(self) -> list[str]:
        """加载期问题清单（不是异常——注册表要能让 ``recipes list`` 展示它们）。"""
        return list(self._errors)

    @property
    def problems(self) -> list[RecipeLoadProblem]:
        """结构化的加载问题（层 + 文件 + 原因）；``errors`` 是它的可读渲染。"""
        return list(self._problems)

    @property
    def non_builtin_problems(self) -> list[RecipeLoadProblem]:
        """用户/项目层的问题：这些覆盖**没有生效**，必须阻断依赖注册表的命令。"""
        return [problem for problem in self._problems if problem.layer != LAYER_BUILTIN]

    def _assert_no_blocking_problems(self) -> None:
        """用户/项目层加载失败 → 拒绝继续（不静默回退到内置配方）。"""
        if self.tolerate_layer_errors:
            return
        problems = self.non_builtin_problems
        if not problems:
            return
        lines = "\n".join(f"  - {problem.render()}" for problem in problems)
        raise RecipeLoadError(
            f"用户/项目配方层有 {len(problems)} 个文件未生效——覆盖没有加载，继续执行"
            f"只会静默使用内置配方，因此拒绝继续：\n{lines}\n"
            "处理：修好或删掉这些覆盖文件后重跑（内置配方本身不受影响；"
            "`assayer recipes list` 与 `assayer doctor` 可查看完整清单）"
        )

    def __len__(self) -> int:
        self._assert_no_blocking_problems()
        return len(self._recipes)

    def __contains__(self, recipe_id: object) -> bool:
        self._assert_no_blocking_problems()
        return recipe_id in self._recipes

    def ids(self) -> list[str]:
        self._assert_no_blocking_problems()
        return sorted(self._recipes)

    def all(self) -> list[Recipe]:
        self._assert_no_blocking_problems()
        return [self._recipes[k] for k in self.ids()]

    def get(self, recipe_id: str) -> Recipe:
        self._assert_no_blocking_problems()
        try:
            return self._recipes[recipe_id]
        except KeyError as exc:
            known = ", ".join(self.ids()) or "（空）"
            raise KeyError(f"注册表里没有配方 {recipe_id!r}；现有：{known}") from exc

    def layers_of(self, recipe_id: str) -> list[tuple[str, Path]]:
        """该配方由哪些层的哪些文件贡献（排查"为什么参数和我写的不一样"）。"""
        return list(self._contributions.get(recipe_id, []))

    # ------------------------------------------------------------------ 发现

    def filter_by_type(self, calculation_type: str | None = None) -> list[Recipe]:
        self._assert_no_blocking_problems()
        if calculation_type is None:
            return self.all()
        return [r for r in self.all() if r.calculation_type == calculation_type]

    def provides(self, property_name: str) -> list[Recipe]:
        self._assert_no_blocking_problems()
        return [r for r in self.all() if property_name in r.provides]

    def candidates_for(
        self,
        material: MaterialSpec,
        *,
        calculation_type: str | None = None,
        engine: str | None = None,
        requested_properties: list[str] | None = None,
    ) -> list[Recipe]:
        """返回"能算"的候选配方（硬约束过滤的最小版本，P1-02 会扩展成独立模块）。"""
        return [
            recipe
            for recipe in self.filter_by_type(calculation_type)
            if not self.explain_exclusion(
                recipe,
                material,
                engine=engine,
                requested_properties=requested_properties,
            )
        ]

    def explain_exclusion(
        self,
        recipe: Recipe,
        material: MaterialSpec,
        *,
        engine: str | None = None,
        requested_properties: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """该配方被哪些规则排除；返回空列表即"命中"。

        每条排除都带 ``rule`` / ``expected`` / ``actual``，直接用于 ``plan --explain``
        与报错解释（任务 P1-01 的"显示命中/排除的规则"）。
        """
        reasons: list[dict[str, Any]] = []
        app = recipe.applicability

        if engine is not None and app.engine and engine not in app.engine:
            reasons.append(_reason(EXCLUSION_ENGINE, "applicability.engine", app.engine, engine))
        if engine is not None and engine not in recipe.engines:
            reasons.append(_reason(EXCLUSION_ENGINE, "engines", sorted(recipe.engines), engine))
        reasons.extend(_applicability_reasons(app, material))

        if requested_properties:
            missing = sorted(set(requested_properties) - set(recipe.provides))
            if missing:
                reasons.append(
                    _reason(
                        EXCLUSION_CONDITION,
                        "provides",
                        sorted(recipe.provides),
                        dict.fromkeys(missing, "not provided"),
                    )
                )
        return reasons


def _reason(rule: str, field: str, expected: Any, actual: Any) -> dict[str, Any]:
    return {"rule": rule, "field": field, "expected": expected, "actual": actual}


def _is_saturated(values: Any, enum_type: Any) -> bool:
    """该约束是否"全枚举"（列出全部取值 = 等于没约束）。"""
    if not values:
        return False
    return set(values) >= set(enum_type)


def _applicability_reasons(app: Applicability, material: MaterialSpec) -> list[dict[str, Any]]:
    """逐条判定适用条件，返回被排除的原因（空列表 = 命中）。

    **一条重要语义**：``applicability`` 里某个字段列出的取值等于"全部取值"时，
    它等于没有约束（例如结构优化配方对 dimensionality 列出 3D/2D/1D/0D）。
    这种"全枚举"不应因材料**未声明**该属性而淘汰它——否则用户必须把每个字段
    都写全，与"未声明 = 不假设"的设计相矛盾。真正未知的情况交给渲染期的
    物理校验器与配方 modifiers 处理。
    """
    reasons: list[dict[str, Any]] = []
    if (
        app.dimensionality
        and not _is_saturated(app.dimensionality, Dimensionality)
        and material.dimensionality not in app.dimensionality
    ):
        reasons.append(
            _reason(
                EXCLUSION_DIMENSIONALITY,
                "applicability.dimensionality",
                [d.value for d in app.dimensionality],
                material.dimensionality.value,
            )
        )
    if app.metallicity and not _is_saturated(app.metallicity, Metallicity):
        if material.metallicity is None:
            reasons.append(
                _reason(
                    EXCLUSION_METALLICITY,
                    "applicability.metallicity",
                    [m.value for m in app.metallicity],
                    None,
                )
            )
        elif material.metallicity not in app.metallicity:
            reasons.append(
                _reason(
                    EXCLUSION_METALLICITY,
                    "applicability.metallicity",
                    [m.value for m in app.metallicity],
                    material.metallicity.value,
                )
            )
    if (
        app.magnetic_order
        and not _is_saturated(app.magnetic_order, MagneticOrder)
        and material.magnetic_order not in app.magnetic_order
    ):
        reasons.append(
            _reason(
                EXCLUSION_MAGNETIC_ORDER,
                "applicability.magnetic_order",
                [m.value for m in app.magnetic_order],
                material.magnetic_order.value,
            )
        )
    if app.requires_elements:
        missing = [e for e in app.requires_elements if e not in material.elements]
        if missing:
            reasons.append(
                _reason(
                    EXCLUSION_ELEMENT,
                    "applicability.requires_elements",
                    missing,
                    list(material.elements),
                )
            )
    if app.min_sites is not None and material.num_sites < app.min_sites:
        reasons.append(
            _reason(EXCLUSION_SITES, "applicability.min_sites", app.min_sites, material.num_sites)
        )
    if app.max_sites is not None and material.num_sites > app.max_sites:
        reasons.append(
            _reason(EXCLUSION_SITES, "applicability.max_sites", app.max_sites, material.num_sites)
        )
    for exclude in app.excludes:
        if _exclude_matches(exclude, material):
            reasons.append(
                _reason(EXCLUSION_USER, "applicability.excludes", exclude, "material matches")
            )
    for field_name, expected in app.conditions.items():
        ok, actual = _condition_matches(field_name, expected, material)
        if not ok:
            reasons.append(
                _reason(
                    EXCLUSION_CONDITION, f"applicability.conditions.{field_name}", expected, actual
                )
            )
    return reasons


def _exclude_matches(exclude: str, material: MaterialSpec) -> bool:
    """``excludes: [vdw_dominated]`` 这类排除项。

    判定语义与 ``conditions`` 共用唯一实现 :func:`match_material_field`；未知的
    排除项返回 ``False``（不认识就不生效，不影响配方可用性）。
    """
    return match_material_field(exclude, True, material)[0]


def _condition_matches(field_name: str, expected: Any, material: MaterialSpec) -> tuple[bool, Any]:
    """单条 ``conditions`` 判定；返回 ``(是否满足, 实际值)``。

    薄委托：语义住在唯一实现 :func:`assayer.registry.schema.match_material_field`，
    这里只保留旧函数名与签名供既有调用点/测试使用。
    """
    return match_material_field(field_name, expected, material)


def default_registry(project_dir: Path | None = None) -> RecipeRegistry:
    """按设计文档 §10.1 的优先级构造注册表（内置 + 用户 + 项目三层）。

    用户层取 ``<安装目录>/recipes/user/``（:func:`resolve_user_recipes_dir`）：
    仓库里是 ``assayer/recipes/user/``，装成 wheel 后是包内数据目录。目录不存在时
    该层被注册表跳过（与接线前完全一致），不报错。
    """
    return RecipeRegistry(user_dir=resolve_user_recipes_dir(), project_dir=project_dir)
