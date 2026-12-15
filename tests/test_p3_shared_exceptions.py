"""P3 修复回归：共享异常类（V-1）与 ``Planner`` 跨 ``plan()`` 状态复位（P2 遗留 ②）。

两条修复对应内部审查报告：

* §五 V-1：``DependencyCycleError`` / ``MissingPrerequisiteError`` 曾在
  ``selector/closure.py`` 与 ``planner/dag.py`` **各定义一份**（同名不同类），
  ``except`` 一侧的类抓不到另一侧抛出的错误。现在两者都从 :mod:`assayer.errors`
  导入同一个类对象，本文件同时钉住"身份相同"与"跨包可捕获"。
* §6.3 docstring S-2 / §四 P-3：``Planner`` 的 ``selections`` 与 ``_resolved_cache``
  跨 ``plan()`` 调用保留，复用实例规划不同请求会串入上一请求的配方选择与已解析
  参数。现在 ``plan()`` 入口复位这两个字典；本文件钉住"第二份计划只来自第二份
  请求"，且一次 ``plan()`` 内部的参数复用语义不受影响（现有 ``test_planner.py``
  等用例继续覆盖）。
"""

from __future__ import annotations

import pytest

import assayer.planner as planner_pkg
import assayer.selector as selector_pkg
from assayer.cli.context import build_context
from assayer.errors import DependencyCycleError, MissingPrerequisiteError
from assayer.models.calc import CalcPolicy, CalcSpec, Request
from assayer.models.material import MaterialSpec
from assayer.planner.plan import Planner
from assayer.registry.schema import validate_recipe_document

# ---------------------------------------------------------------------------
# fixtures / 辅助
# ---------------------------------------------------------------------------


@pytest.fixture
def context():
    return build_context(platform="local")


def _cycle_recipe(recipe_id: str, depends_on: str):
    """造一个最小配方：``depends_on`` 指向另一份配方（用于构造成环）。"""
    document = {
        "id": recipe_id,
        "version": "1.0.0",
        "calculation_type": "structure_optimization",
        "provides": ["total_energy"],
        "depends_on": [{"recipe": depends_on, "outputs": ["CONTCAR"]}],
        "engines": {"vasp": {"steps": [{"name": "scf"}]}},
    }
    return validate_recipe_document(
        document, source_file=f"{recipe_id}.yaml", source_layer="builtin"
    )


class _RecipeTable:
    """``selector.resolve_closure`` 需要的最小注册表替身：``in`` / ``get`` / ``ids``。"""

    def __init__(self, recipes) -> None:
        self._by_id = {recipe.id: recipe for recipe in recipes}

    def __contains__(self, recipe_id: str) -> bool:
        return recipe_id in self._by_id

    def get(self, recipe_id: str):
        return self._by_id[recipe_id]

    def ids(self) -> list[str]:
        return sorted(self._by_id)


def _material(fixtures_dir, name: str) -> MaterialSpec:
    return MaterialSpec.from_poscar(str(fixtures_dir / "structures" / name))


def _request(material: MaterialSpec, calculation_type: str, select_recipe: str | None = None):
    policy = CalcPolicy(select_recipe=select_recipe) if select_recipe else CalcPolicy()
    return Request(
        material=material,
        calculations=[CalcSpec(calculation_type=calculation_type, policy=policy)],
        platform="local",
    )


def _planner(context) -> Planner:
    return Planner(
        context.registry,
        context.platform("local"),
        context.engine("vasp", platform="local"),
        scoring=context.scoring,
    )


# ---------------------------------------------------------------------------
# V-1：同名异体异常类 → 共享唯一定义
# ---------------------------------------------------------------------------


def test_exception_classes_are_shared_across_packages():
    """两个包导出的必须是**同一个类对象**（而不是碰巧同名）。"""
    assert selector_pkg.DependencyCycleError is planner_pkg.DependencyCycleError
    assert selector_pkg.MissingPrerequisiteError is planner_pkg.MissingPrerequisiteError
    # 共享定义本身也必须是同一个对象（防止包 __init__ 里再包一层别名）
    assert selector_pkg.DependencyCycleError is DependencyCycleError
    assert planner_pkg.MissingPrerequisiteError is MissingPrerequisiteError
    assert issubclass(DependencyCycleError, ValueError)
    assert issubclass(MissingPrerequisiteError, ValueError)


def test_planner_cycle_error_is_caught_with_selector_class():
    """规划期（planner.dag）抛的环错误，用 ``assayer.selector`` 导出的类能抓到。"""
    table = {
        recipe.id: recipe
        for recipe in (
            _cycle_recipe("toy_a", "toy_b"),
            _cycle_recipe("toy_b", "toy_a"),
        )
    }
    with pytest.raises(selector_pkg.DependencyCycleError) as excinfo:
        planner_pkg.resolve_recipe_closure(["toy_a"], table.__getitem__)
    message = str(excinfo.value)
    assert "成环" in message
    assert " → " in message  # 环路径仍然带在消息里
    assert "toy_a" in message and "toy_b" in message


def test_selector_cycle_error_is_caught_with_planner_class():
    """选择期（selector.closure）抛的环错误，用 ``assayer.planner`` 导出的类能抓到。"""
    registry = _RecipeTable([_cycle_recipe("toy_a", "toy_b"), _cycle_recipe("toy_b", "toy_a")])
    with pytest.raises(planner_pkg.DependencyCycleError) as excinfo:
        selector_pkg.resolve_closure(["toy_a"], registry=registry)
    message = str(excinfo.value)
    assert "成环" in message
    assert " → " in message
    assert "toy_a" in message and "toy_b" in message


def test_missing_prerequisite_errors_are_cross_capturable():
    """``MissingPrerequisiteError`` 同理：两个入口抛的都能被任一包导出的类抓到。"""
    with pytest.raises(selector_pkg.MissingPrerequisiteError):
        planner_pkg.resolve_recipe_closure(
            ["absent"], lambda key: (_ for _ in ()).throw(KeyError(key))
        )
    with pytest.raises(planner_pkg.MissingPrerequisiteError):
        selector_pkg.resolve_closure(["absent"], registry=_RecipeTable([]))


# ---------------------------------------------------------------------------
# P2 遗留 ②：Planner 跨 plan() 不复位状态
# ---------------------------------------------------------------------------


def test_reused_planner_only_plans_current_request(context, fixtures_dir):
    """先规划 A（stability/surface_energy），再规划 B（structure_optimization）。

    未复位时 ``selections`` 会把 A 的计算类型一起带进 ``_expand_closure``，
    B 的计划里混入 A 的配方（``surface_energy``）。
    """
    material = _material(fixtures_dir, "Si2.POSCAR")
    planner = _planner(context)
    first = planner.plan(_request(material, "stability", "surface_energy"))
    assert "surface_energy" in {step.recipe_id for step in first.steps}

    second = planner.plan(_request(material, "structure_optimization"))
    recipes = {step.recipe_id for step in second.steps}
    assert recipes == {"structure_optimization"}, f"第二份计划串入了上一请求的配方：{recipes}"
    assert set(planner.selections) == {"structure_optimization"}

    # 与全新实例规划 B 的结果逐步骤一致（复位后复用 == 新建）
    fresh = _planner(context).plan(_request(material, "structure_optimization"))
    assert [(step.recipe_id, step.step_name) for step in second.steps] == [
        (step.recipe_id, step.step_name) for step in fresh.steps
    ]
    assert second.material_fingerprint == fresh.material_fingerprint == material.fingerprint()


def test_reused_planner_does_not_leak_previous_material_parameters(context, fixtures_dir):
    """A 用磁性 Fe，B 用非磁性 Si；B 的闭包前置步骤不能带上 A 的 ISPIN/MAGMOM。

    未复位时 A 的 ``structure_optimization`` 选择仍留在 ``selections`` 里，
    B（band_structure 的依赖闭包会展开同一个前置配方）在
    ``_resolved_parameters`` 里会命中 A 的选择，把 Fe 的磁矩参数写进 Si 的计划。
    """
    planner = _planner(context)
    iron = _material(fixtures_dir, "Fe2.POSCAR")
    silicon = _material(fixtures_dir, "Si2.POSCAR")

    first = planner.plan(_request(iron, "structure_optimization"))
    assert first.steps[0].resolved_parameters.get("ISPIN") == 2, "Fe 应判为磁性材料"

    second = planner.plan(_request(silicon, "electronic_structure", "band_structure"))
    fresh = _planner(context).plan(_request(silicon, "electronic_structure", "band_structure"))

    assert set(planner.selections) == {"electronic_structure"}
    assert second.material_fingerprint == silicon.fingerprint()
    for step in second.steps:
        assert step.resolved_parameters.get("ISPIN") == 1, (
            f"步骤 {step.id} 带上了上一请求（Fe）的 ISPIN：{step.resolved_parameters.get('ISPIN')}"
        )
        assert step.resolved_parameters.get("MAGMOM") is None
    # 完整参数也一致：复位后的复用实例与新建实例等价
    assert [(step.id, step.resolved_parameters) for step in second.steps] == [
        (step.id, step.resolved_parameters) for step in fresh.steps
    ]
