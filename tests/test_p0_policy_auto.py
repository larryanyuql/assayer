"""P0/B-5 回归：用户策略里的 dict/list 值不得让参数解析崩溃。

缺陷（内部审查报告，B-5）：
``auto_parameters = sorted(k for k, v in physical.items() if v in AUTO_VALUES)``
—— 集合成员判定要求值**可哈希**，而 ``CalcPolicy.hubbard_u`` 是 dict、
``options`` 里的显式 k 网格是 list，``assayer plan`` 因此在参数解析第一步就
``TypeError: unhashable type: 'dict'``，+U 的用户策略通道整个不可用。

修复口径：显式谓词（``None`` 或字符串 ``"AUTO"``，大小写不敏感）；
``AUTO_VALUES`` 常量与既有语义保留。断言不止于"不抛异常"：用户显式意图
必须**原样**进入解析结果与计划，且 ``trace.auto_parameters`` 只含真正
待引擎解析的 auto 项（值是字符串/None）。
"""

from __future__ import annotations

import pytest
from pymatgen.core import Lattice, Structure

from assayer.models.calc import CalcPolicy, CalcSpec, Request
from assayer.models.material import (
    Dimensionality,
    MagneticOrder,
    MaterialSpec,
    Metallicity,
)
from assayer.planner.plan import Planner
from assayer.selector.parameters import resolve_parameters


@pytest.fixture
def fe_material() -> MaterialSpec:
    """bcc Fe（+U 的典型用户：d 区磁性金属）。"""
    structure = Structure(
        Lattice.cubic(2.83),
        ["Fe", "Fe"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    return MaterialSpec(
        structure=structure,
        dimensionality=Dimensionality.BULK_3D,
        metallicity=Metallicity.METAL,
        magnetic=True,
        magnetic_order=MagneticOrder.FM,
        magnetic_moments={"Fe": 2.2},
    )


def _calc() -> CalcSpec:
    """+U 官方通道（``policy.hubbard_u``，dict）+ options 里的显式 k 网格（list）。"""
    return CalcSpec(
        calculation_type="structure_optimization",
        policy=CalcPolicy(hubbard_u={"Fe": 3.0}),
        options={"kpoints_grid": [11, 11, 11], "kpoints_scheme": "explicit"},
    )


# ---------------------------------------------------------------------------
# resolve_parameters：参数解析第一步不再崩，意图原样落位
# ---------------------------------------------------------------------------


def test_resolve_parameters_accepts_hubbard_u_dict_and_explicit_grid(context, fe_material):
    """修复前这条调用直接 ``TypeError: unhashable type: 'dict'``。"""
    recipe = context.registry.get("structure_optimization")
    step = recipe.engines["vasp"].steps[0]

    resolved = resolve_parameters(
        recipe,
        step,
        engine="vasp",
        material=fe_material,
        calc=_calc(),
        platform=context.platform("local"),
    )

    # 用户显式意图原样落位（+U 通道与显式网格都不得被解析过程吞掉）
    assert resolved.flattened()["hubbard_u"] == {"Fe": 3.0}
    assert resolved.physical["lda_u"] is True
    assert resolved.physical["kpoints_grid"] == [11, 11, 11]
    # 字符串 auto 仍然登记（配方模板里的 ENCUT: auto）
    assert "ENCUT" in resolved.trace.auto_parameters
    # auto 项只能是 None / "AUTO" 字符串值的键；dict/list 值绝不进这张表
    for key in resolved.trace.auto_parameters:
        value = resolved.physical[key]
        assert value is None or (isinstance(value, str) and value.upper() == "AUTO")
    assert "hubbard_u" not in resolved.trace.auto_parameters
    assert "kpoints_grid" not in resolved.trace.auto_parameters


def test_auto_value_classification_survives_unhashable_and_mixed_case(context, fe_material):
    """分类口径：None 与任意大小写 "Auto" 记为 auto；数值/布尔不记。"""
    recipe = context.registry.get("structure_optimization")
    step = recipe.engines["vasp"].steps[0]
    calc = CalcSpec(
        calculation_type="structure_optimization",
        options={"label": "Auto", "placeholder": None, "nsw_budget": 60, "flag": True},
    )

    resolved = resolve_parameters(
        recipe,
        step,
        engine="vasp",
        material=fe_material,
        calc=calc,
        platform=context.platform("local"),
    )

    assert "label" in resolved.trace.auto_parameters
    assert "placeholder" in resolved.trace.auto_parameters
    assert "nsw_budget" not in resolved.trace.auto_parameters
    assert "flag" not in resolved.trace.auto_parameters


# ---------------------------------------------------------------------------
# Planner.plan：完整链路端到端
# ---------------------------------------------------------------------------


def test_plan_with_hubbard_u_and_explicit_grid_end_to_end(context, fe_material):
    """完整 ``Planner.plan``：修复前这条链路在参数解析第一步抛 TypeError
    （+U 用户拿不到任何可用计划）。"""
    spec = context.platform("local")
    engine = context.engine("vasp", platform="local")
    planner = Planner(context.registry, spec, engine, scoring=context.scoring)

    plan = planner.plan(Request(material=fe_material, calculations=[_calc()], platform="local"))

    assert plan.steps, "计划必须真的产出作业，而不是空计划"
    step = next(s for s in plan.steps if s.step_name == "relax_ions")
    # 用户意图进审计轨迹（解释报告能回答"我的 U 值去哪了"）
    trace = step.extra["resolution_trace"]
    assert trace["user_overrides"]["hubbard_u"] == {"Fe": 3.0}
    assert trace["user_overrides"]["kpoints_grid"] == [11, 11, 11]
    # 引擎按物种展开后，Fe 的 U 值必须真的落到渲染参数里
    assert step.resolved_parameters["hubbard_u"] == {"Fe": 3.0}
    # 显式网格（scheme=explicit）不被密度重算覆盖
    assert step.resolved_parameters["kpoints_grid"] == [11, 11, 11]
