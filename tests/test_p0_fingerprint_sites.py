"""P0 回归（审查报告 B-3 / 测试缺口 T3）：渲染用的位点属性必须进指纹。

同一套几何、只有 ``Selective dynamics``（固定层）不同，是两个**不同的科学输入**：
它们会渲染出不同的 POSCAR、要求不同的弛豫约束，因此不能命中同一个 CAS 条目。
旧实现的结构指纹只含 species/frac/occupancy，导致"固定底层弛豫"命中"全放开弛豫"
的结果并静默复用。这里同时守住缓存键层面（``Planner`` 产出的 ``cache_key``），
因为用户真正会踩到的是缓存命中，而不是指纹函数本身。
"""

from __future__ import annotations

import pytest
from pymatgen.core import Lattice, Structure

from assayer.cli.context import build_context
from assayer.models.calc import CalcSpec, Request
from assayer.models.material import MaterialSpec
from assayer.planner.plan import Planner


def _base_structure() -> Structure:
    """三层六方位点：足够区分"底固定/全放开/全固定"。"""
    return Structure(
        Lattice.hexagonal(3.16, 20.0),
        ["Si", "Si", "Si"],
        [[0.0, 0.0, 0.0], [1 / 3, 2 / 3, 0.1], [2 / 3, 1 / 3, 0.2]],
    )


def _with_site_properties(**per_site: list) -> MaterialSpec:
    """按位点属性构造材料；``per_site`` 的值是"逐位点、按顺序"的列表。"""
    structure = _base_structure()
    names = list(per_site)
    for index, site in enumerate(structure):
        for name in names:
            values = per_site[name]
            if values[index] is not None:
                site.properties[name] = values[index]
    return MaterialSpec(structure=structure)


@pytest.fixture
def context():
    return build_context(platform="local")


# ---------------------------------------------------------------------------
# 指纹层面
# ---------------------------------------------------------------------------


def test_selective_dynamics_changes_fingerprint():
    """三种约束（无标志 / 全放开 / 底固定）的指纹必须两两不同。"""
    no_flags = _with_site_properties(selective_dynamics=[None, None, None])
    all_free = _with_site_properties(
        selective_dynamics=[[True, True, True], [True, True, True], [True, True, True]]
    )
    bottom_fixed = _with_site_properties(
        selective_dynamics=[[False, False, False], [True, True, True], [True, True, True]]
    )

    fingerprints = {
        no_flags.fingerprint(),
        all_free.fingerprint(),
        bottom_fixed.fingerprint(),
    }
    assert len(fingerprints) == 3, "不同 Selective dynamics 必须是不同指纹"
    assert len({m.content_fingerprint() for m in (no_flags, all_free, bottom_fixed)}) == 3


def test_same_selective_dynamics_gives_same_fingerprint():
    """同一个约束写两遍（不同对象）→ 指纹必须完全相同（可复现性）。"""
    flags = [[False, False, False], [True, True, True], [True, True, True]]
    first = _with_site_properties(selective_dynamics=flags)
    second = _with_site_properties(selective_dynamics=flags)
    assert first.fingerprint() == second.fingerprint()
    assert first.content_fingerprint() == second.content_fingerprint()


def test_site_order_does_not_change_fingerprint_with_flags():
    """位点顺序不影响指纹：同几何、同约束、只是输入顺序不同必须同指纹。"""
    forward = _with_site_properties(
        selective_dynamics=[[False, False, False], [True, True, True], [True, True, True]]
    )
    structure = _base_structure()
    # 逆序重建：species/坐标/标志一起倒过来
    reversed_structure = Structure(
        structure.lattice,
        ["Si", "Si", "Si"],
        [
            structure[2].frac_coords,
            structure[1].frac_coords,
            structure[0].frac_coords,
        ],
    )
    reversed_structure[0].properties["selective_dynamics"] = [True, True, True]
    reversed_structure[1].properties["selective_dynamics"] = [True, True, True]
    reversed_structure[2].properties["selective_dynamics"] = [False, False, False]
    backward = MaterialSpec(structure=reversed_structure)

    assert forward.fingerprint() == backward.fingerprint()


def test_other_render_site_properties_change_fingerprint():
    """magmom / vel 同样参与渲染，也必须进指纹（B-3 的同族问题）。"""
    plain = _with_site_properties(
        magmom=[None, None, None],
        vel=[None, None, None],
    )
    with_moment = _with_site_properties(
        magmom=[2.0, -2.0, 0.0],
        vel=[None, None, None],
    )
    with_velocity = _with_site_properties(
        magmom=[None, None, None],
        vel=[[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.0, 0.0]],
    )

    assert plain.fingerprint() != with_moment.fingerprint()
    assert plain.fingerprint() != with_velocity.fingerprint()
    assert with_moment.fingerprint() != with_velocity.fingerprint()


# ---------------------------------------------------------------------------
# 缓存键层面（用户真正会踩到的地方）
# ---------------------------------------------------------------------------


def _plan(context, material: MaterialSpec):
    return Planner(
        context.registry,
        context.platform("local"),
        context.engine("vasp", platform="local"),
        scoring=context.scoring,
    ).plan(
        Request(
            material=material,
            calculations=[CalcSpec(calculation_type="structure_optimization")],
            platform="local",
        )
    )


def test_cache_key_distinguishes_selective_dynamics(context):
    """固定底层 vs 全放开：cache_key 必须不同，否则第二次 plan 会 cache_hit。"""
    all_free = _with_site_properties(
        selective_dynamics=[[True, True, True], [True, True, True], [True, True, True]]
    )
    bottom_fixed = _with_site_properties(
        selective_dynamics=[[False, False, False], [True, True, True], [True, True, True]]
    )

    free_plan = _plan(context, all_free)
    fixed_plan = _plan(context, bottom_fixed)
    assert free_plan.steps[0].cache_key != fixed_plan.steps[0].cache_key


def test_cache_key_is_reproducible_for_same_constraints(context):
    """同一输入两次规划 → cache_key 一致（缓存正确性前提不能被本修复破坏）。"""
    flags = [[False, False, False], [True, True, True], [True, True, True]]
    first = _plan(context, _with_site_properties(selective_dynamics=flags))
    second = _plan(context, _with_site_properties(selective_dynamics=flags))
    assert [step.cache_key for step in first.steps] == [step.cache_key for step in second.steps]
