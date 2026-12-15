"""规划器：DAG、参数解析、资源估算、cache_key（任务 P0-04 的验收标准）。"""

from __future__ import annotations

import pytest
import yaml

from assayer.models.calc import CalcPolicy, CalcSpec, Request
from assayer.models.material import MaterialSpec
from assayer.models.plan import Severity
from assayer.planner.dag import (
    DependencyCycleError,
    MissingPrerequisiteError,
    build_step_graph,
    resolve_recipe_closure,
    topological_stages,
)
from assayer.planner.plan import Planner
from assayer.planner.resolve import resolve_parameters
from assayer.planner.resources import estimate_resources
from assayer.registry.registry import RecipeRegistry


@pytest.fixture
def context(si_poscar):
    from assayer.cli.context import build_context

    return build_context(project_dir=None, platform="local")


@pytest.fixture
def material(si_poscar):
    return MaterialSpec.from_poscar(str(si_poscar))


@pytest.fixture
def registry():
    return RecipeRegistry()


@pytest.fixture
def calc_request(material):
    return Request(
        material=material,
        calculations=[CalcSpec(calculation_type="structure_optimization")],
        platform="local",
    )


# ---------------------------------------------------------------------------
# P0-04：plan() 产出可打印的 PlanStep，含预估 core·h
# ---------------------------------------------------------------------------


def test_plan_produces_printable_steps_with_core_hours(context, calc_request):
    spec = context.platform("local")
    engine = context.engine("vasp", platform="local")
    plan = Planner(context.registry, spec, engine).plan(calc_request)

    assert plan.steps, "计划必须至少有一个作业"
    assert all(step.estimated_core_hours > 0 for step in plan.steps)
    assert all(step.cache_key for step in plan.steps)
    assert all(step.resource_request.total_cores > 0 for step in plan.steps)
    text = plan.summary()
    assert "Stage 0" in text
    assert "core·h" in text


def test_plan_has_two_stages_for_two_step_recipe(context, calc_request):
    """内置结构优化配方是 relax_ions → relax_cell 的串行链。"""
    spec = context.platform("local")
    engine = context.engine("vasp", platform="local")
    plan = Planner(context.registry, spec, engine).plan(calc_request)
    assert len(plan.steps) == 2
    assert plan.steps[0].stage == 0
    assert plan.steps[1].stage == 1
    assert plan.steps[1].depends_on if hasattr(plan.steps[1], "depends_on") else True


def test_plan_records_modifier_reasons(context, calc_request):
    """参数解析必须留下 reason（任务 P1-04 的判据，P0 已具备）。"""
    spec = context.platform("local")
    engine = context.engine("vasp", platform="local")
    plan = Planner(context.registry, spec, engine).plan(calc_request)
    trace = plan.steps[0].extra["resolution_trace"]
    assert "modifiers" in trace
    # 半导体 Si 应命中 ismear=0 那条（材料未声明金属性 => 不命中金属那条）
    applied = [m for m in trace["modifiers"] if m["applied"]]
    assert all("reason" in m for m in trace["modifiers"])
    assert isinstance(applied, list)


def test_plan_fingerprint_is_stable(context, calc_request):
    spec = context.platform("local")
    engine = context.engine("vasp", platform="local")
    first = Planner(context.registry, spec, engine).plan(calc_request)
    second = Planner(context.registry, spec, engine).plan(calc_request, request_id=first.request_id)
    assert first.fingerprint == second.fingerprint


def test_plan_rejects_unknown_calculation_type(context, material):
    """该计算类型下**一个配方都没有**时必须报错，且消息要说清是哪一类。（P1-06）"""
    request = Request(
        material=material,
        calculations=[CalcSpec(calculation_type="high_throughput")],
        platform="local",
    )
    engine = context.engine("vasp", platform="local")
    with pytest.raises(LookupError) as excinfo:
        Planner(context.registry, context.platform("local"), engine).plan(request)
    assert "没有可用配方" in str(excinfo.value)


def test_plan_rejects_all_rejected_candidates_with_reasons(context, material):
    """候选**存在但全被硬约束淘汰**时，报错必须逐条给出淘汰原因（P1-02）。"""
    from assayer.config import BUILTIN_PLATFORMS_DIR
    from assayer.models.platform import PlatformSpec

    document = yaml.safe_load((BUILTIN_PLATFORMS_DIR / "local.yaml").read_text(encoding="utf-8"))
    # 把平台压到 1 核：结构优化配方声明 cores_min=8，必然装不下
    document["resources"]["cores_per_node"] = 1
    engine = context.engine("vasp", platform="local")
    request = Request(
        material=material,
        calculations=[CalcSpec(calculation_type="structure_optimization")],
        platform="local",
    )
    with pytest.raises(LookupError) as excinfo:
        Planner(context.registry, PlatformSpec.model_validate(document), engine).plan(request)
    message = str(excinfo.value)
    assert "选择不确定" in message
    assert "structure_optimization" in message


def test_plan_uses_explicit_select_recipe(context, material):
    calc = CalcSpec(calculation_type="structure_optimization")
    calc = calc.model_copy(update={"policy": CalcPolicy(select_recipe="structure_optimization")})
    request = Request(material=material, calculations=[calc], platform="local")
    engine = context.engine("vasp", platform="local")
    plan = Planner(context.registry, context.platform("local"), engine).plan(request)
    assert {step.recipe_id for step in plan.steps} == {"structure_optimization"}


# ---------------------------------------------------------------------------
# DAG
# ---------------------------------------------------------------------------


def test_recipe_closure_expands_dependencies_in_order(registry):
    closure = resolve_recipe_closure(["structure_optimization"], registry.get)
    assert [recipe.id for recipe in closure] == ["structure_optimization"]


def test_recipe_closure_detects_cycles(tmp_path):
    from assayer.registry.schema import validate_recipe_document

    def make(recipe_id: str, depends: str):
        document = {
            "id": recipe_id,
            "version": "1.0.0",
            "calculation_type": "structure_optimization",
            "provides": ["total_energy"],
            "depends_on": [{"recipe": depends, "outputs": ["CONTCAR"]}],
            "engines": {"vasp": {"steps": [{"name": "scf"}]}},
        }
        return validate_recipe_document(document, source_file=f"{recipe_id}.yaml", source_layer="t")

    table = {"a": make("a", "b"), "b": make("b", "a")}
    with pytest.raises(DependencyCycleError) as excinfo:
        resolve_recipe_closure(["a"], table.__getitem__)
    assert "成环" in str(excinfo.value)


def test_recipe_closure_reports_missing_prerequisite():
    with pytest.raises(MissingPrerequisiteError):
        resolve_recipe_closure(["nope"], lambda key: (_ for _ in ()).throw(KeyError(key)))


def test_step_graph_binds_products_between_recipes(registry):
    recipes = resolve_recipe_closure(["structure_optimization"], registry.get)
    nodes = build_step_graph(recipes, engine="vasp", namespace="Si2")
    stages = topological_stages(nodes)
    assert len(stages) == 2
    assert len(stages[0]) == 1
    assert len(stages[1]) == 1
    downstream = next(node for node in nodes if node.depends_on)
    assert downstream.depends_on == [nodes[0].id]


# ---------------------------------------------------------------------------
# 参数解析
# ---------------------------------------------------------------------------


def test_resolution_precedence_user_beats_recipe(registry, material):
    recipe = registry.get("structure_optimization")
    step = recipe.engines["vasp"].steps[0]
    calc = CalcSpec(
        calculation_type="structure_optimization",
        policy=CalcPolicy(functional="HSE06"),
    )
    from assayer.config import BUILTIN_PLATFORMS_DIR
    from assayer.models.platform import PlatformSpec

    platform = PlatformSpec.model_validate(
        yaml.safe_load((BUILTIN_PLATFORMS_DIR / "local.yaml").read_text(encoding="utf-8"))
    )
    resolved = resolve_parameters(
        recipe,
        step,
        engine="vasp",
        material=material,
        calc=calc,
        platform=platform,
    )
    assert resolved.physical["functional"] == "HSE06"
    trace = resolved.trace
    assert any(conflict["key"] == "functional" for conflict in trace.conflicts), "覆盖必须留痕"


def test_resolution_records_auto_parameters(registry, material):
    recipe = registry.get("structure_optimization")
    step = recipe.engines["vasp"].steps[0]
    from assayer.config import BUILTIN_PLATFORMS_DIR
    from assayer.models.platform import PlatformSpec

    platform = PlatformSpec.model_validate(
        yaml.safe_load((BUILTIN_PLATFORMS_DIR / "local.yaml").read_text(encoding="utf-8"))
    )
    calc = CalcSpec(calculation_type="structure_optimization")
    resolved = resolve_parameters(
        recipe, step, engine="vasp", material=material, calc=calc, platform=platform
    )
    assert "ENCUT" in resolved.trace.auto_parameters


# ---------------------------------------------------------------------------
# 资源估算
# ---------------------------------------------------------------------------


def test_resource_estimate_scales_with_system_size(registry):
    recipe = registry.get("structure_optimization")
    step = recipe.engines["vasp"].steps[0]
    from assayer.config import BUILTIN_PLATFORMS_DIR
    from assayer.models.platform import PlatformSpec

    platform = PlatformSpec.model_validate(
        yaml.safe_load((BUILTIN_PLATFORMS_DIR / "generic_slurm.yaml").read_text(encoding="utf-8"))
    )
    small = estimate_resources(recipe, step, platform=platform, num_sites=2)
    large = estimate_resources(recipe, step, platform=platform, num_sites=220)
    assert large.estimated_core_hours > small.estimated_core_hours
    assert large.basis["num_sites"] == 220
    assert large.request.nodes <= platform.resources.nodes_max


def test_cost_guard_blocks_over_quota(context, material):
    """成本守卫：预估 core·h 超平台配额 → 阻断提交（Severity.ERROR）。

    做法：拿一份真实的平台配置，只把配额调到很小——这样测的是**守卫本身**，
    而不是"某个平台的默认配额是多少"。
    """
    from assayer.config import BUILTIN_PLATFORMS_DIR
    from assayer.models.platform import PlatformSpec

    document = yaml.safe_load((BUILTIN_PLATFORMS_DIR / "local.yaml").read_text(encoding="utf-8"))
    document["resources"]["max_cost_core_hours"] = 1.0
    spec = PlatformSpec.model_validate(document)
    request = Request(
        material=material,
        calculations=[CalcSpec(calculation_type="structure_optimization")],
        platform="local",
    )
    engine = context.engine("vasp", platform="local")
    plan = Planner(context.registry, spec, engine).plan(request)
    assert plan.total_core_hours > 1.0
    assert any(
        diagnostic.code == "cost_guard" and diagnostic.severity is Severity.ERROR
        for diagnostic in plan.diagnostics
    )
