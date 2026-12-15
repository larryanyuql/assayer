"""选择核心：硬约束过滤 / 依赖闭包 / 参数解析 / 加权打分 / 解释报告。

每个测试对应任务清单 P1-02…P1-06 与 P1-08/P1-09 的**验收标准**，
断言的是可复现的行为（分数、决策档位、淘汰原因、闭包顺序），不是实现细节。
"""

from __future__ import annotations

import pytest

from assayer.cli.context import build_context
from assayer.models.calc import CalcPolicy, CalcSpec, Request
from assayer.models.material import (
    Dimensionality,
    MagneticOrder,
    MaterialSpec,
    Metallicity,
)
from assayer.models.platform import PlatformSpec
from assayer.planner.plan import Planner, normalise_incar_keys
from assayer.registry.registry import RecipeRegistry
from assayer.registry.schema import validate_recipe_document
from assayer.selector import (
    SELECT_HINT,
    DependencyCycleError,
    MissingPrerequisiteError,
    ScoreBreakdown,
    ScoringConfig,
    Selector,
    closure,
    explain_selection,
    filter_candidates,
    filter_one,
    resolve_closure,
    resolve_parameters,
    resolve_step_parameters,
    score_recipe,
    scoring_config_from_mapping,
)

# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def context():
    return build_context(platform="local")


@pytest.fixture
def platform(context) -> PlatformSpec:
    return context.platform("local")


@pytest.fixture
def engine(context):
    return context.engine("vasp", platform="local")


@pytest.fixture
def scoring(context) -> ScoringConfig:
    return context.scoring


@pytest.fixture
def material(si_poscar) -> MaterialSpec:
    return MaterialSpec.from_poscar(str(si_poscar))


def _ce_material() -> MaterialSpec:
    """含 f 电子的顺磁绝缘体（Ce2O3 型小胞）：驱动 +U 选择的关键输入。"""
    from pymatgen.core import Lattice, Structure

    structure = Structure(
        Lattice.hexagonal(3.89, 6.05),
        ["Ce", "Ce", "O", "O", "O"],
        [
            [1 / 3, 2 / 3, 0.25],
            [2 / 3, 1 / 3, 0.75],
            [0.3, 0.0, 0.25],
            [0.7, 0.0, 0.75],
            [0.0, 0.0, 0.0],
        ],
    )
    return MaterialSpec(
        structure=structure,
        dimensionality=Dimensionality.BULK_3D,
        metallicity=Metallicity.INSULATOR,
        magnetic=True,
        magnetic_order=MagneticOrder.FM,
        magnetic_moments={"Ce": 1.0},
    )


def _toy_document(recipe_id: str, **overrides) -> dict:
    document: dict = {
        "id": recipe_id,
        "version": "1.2.3",
        "calculation_type": "structure_optimization",
        "provides": ["total_energy", "forces"],
        "accuracy": "balanced",
        "method": "GGA",
        "method_bias": {"GGA": 0, "hybrid": 30},
        "applicability": {
            "dimensionality": ["3D", "2D", "1D", "0D"],
            "metallicity": ["metal", "semiconductor", "insulator"],
            "magnetic_order": ["NM", "FM", "AFM", "FiM"],
            "engine": ["vasp"],
        },
        "engines": {
            "vasp": {
                "functional": "PBE",
                "steps": [
                    {
                        "name": "relax_ions",
                        "incar": {"ENCUT": "auto", "ISMEAR": 0, "SIGMA": 0.05},
                        "kpoints": {"scheme": "auto_density", "density": 40},
                    }
                ],
            }
        },
        "validation": [{"check": "scf_converged"}],
        "resource_profile": {"cores_per_node": 8, "memory_gb_per_node": 32},
    }
    document.update(overrides)
    return document


def _write_recipe(directory, document: dict):
    import yaml

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{document['id']}.yaml"
    path.write_text(yaml.safe_dump(document, allow_unicode=True), encoding="utf-8")
    return validate_recipe_document({**document}, source_file=str(path), source_layer="builtin")


@pytest.fixture
def toy_registry(tmp_path):
    """只有 toy 配方的注册表（分层覆盖、闭包、打分测试用）。"""
    builtin = tmp_path / "builtin"
    builtin.mkdir()
    _write_recipe(builtin, _toy_document("toy_gga"))
    _write_recipe(
        builtin,
        _toy_document(
            "toy_hybrid",
            method="hybrid",
            accuracy="accurate",
            engines={
                "vasp": {
                    "functional": "HSE06",
                    "steps": [
                        {
                            "name": "scf",
                            "incar": {"ENCUT": "auto", "AEXX": 0.25, "HFSCREEN": 0.2},
                            "kpoints": {"scheme": "auto_density", "density": 40},
                        }
                    ],
                }
            },
        ),
    )
    return RecipeRegistry(builtin_dir=builtin)


# ---------------------------------------------------------------------------
# P1-02 硬约束过滤
# ---------------------------------------------------------------------------


def test_filter_keeps_compatible_recipe_and_reports_hit(context, material):
    result = filter_candidates(
        context.registry,
        material=material,
        calc=CalcSpec(calculation_type="structure_optimization"),
        platform=context.platform("local"),
        engine="vasp",
    )
    assert [o.recipe_id for o in result.hits] == ["structure_optimization"]
    assert result.hits[0].estimated_core_hours is not None


def test_filter_rejects_on_calculation_type_with_no_recipe(context, material):
    result = filter_candidates(
        context.registry,
        material=material,
        calc=CalcSpec(calculation_type="high_throughput"),
        platform=context.platform("local"),
        engine="vasp",
    )
    assert result.outcomes == []


def test_filter_records_metallicity_mismatch_reason(context):
    """适用条件只允许金属时，半导体材料必须被淘汰且原因可读。"""
    toy = _write_recipe(
        context.project_recipes,
        _toy_document(
            "toy_metal_only", applicability={"metallicity": ["metal"], "engine": ["vasp"]}
        ),
    )
    registry = RecipeRegistry()
    registry._recipes[toy.id] = toy  # 直接注入，避免污染其他用例
    from pymatgen.core import Lattice, Structure

    semiconductor = MaterialSpec(
        structure=Structure(Lattice.cubic(5.4), ["Si"], [[0, 0, 0]]),
        metallicity=Metallicity.SEMICONDUCTOR,
    )
    outcome = filter_one(
        registry,
        toy,
        material=semiconductor,
        calc=CalcSpec(calculation_type="structure_optimization"),
        platform=context.platform("local"),
        engine="vasp",
    )
    assert outcome.rejected
    assert any("metallicity" in reason for reason in outcome.reasons)
    assert "metallicity_mismatch" in outcome.rules


def test_filter_rejects_missing_requested_property(context, material):
    """点名要 band_gap，但结构优化配方的 provides 里没有 → 淘汰并说明。"""
    outcome = filter_one(
        context.registry,
        context.registry.get("structure_optimization"),
        material=material,
        calc=CalcSpec(calculation_type="structure_optimization", requested_properties=["band_gap"]),
        platform=context.platform("local"),
        engine="vasp",
    )
    assert outcome.rejected
    assert "property_coverage" in outcome.rules
    assert "band_gap" in " ".join(outcome.reasons)


def test_filter_rejects_engine_that_recipe_does_not_support(context, material):
    outcome = filter_one(
        context.registry,
        context.registry.get("structure_optimization"),
        material=material,
        calc=CalcSpec(calculation_type="structure_optimization"),
        platform=context.platform("local"),
        engine="cp2k",
    )
    assert outcome.rejected
    assert any("engine" in item["field"] for item in outcome.details)


def test_filter_rejects_unresolvable_prerequisite(context, material, tmp_path):
    document = _toy_document(
        "toy_needs_ghost",
        applicability={
            "engine": ["vasp"],
            "requires_prerequisite": ["ghost_recipe"],
        },
    )
    recipe = _write_recipe(tmp_path, document)
    registry = RecipeRegistry()
    registry._recipes[recipe.id] = recipe
    outcome = filter_one(
        registry,
        recipe,
        material=material,
        calc=CalcSpec(calculation_type="structure_optimization"),
        platform=context.platform("local"),
        engine="vasp",
    )
    assert outcome.rejected
    assert "prerequisite_unavailable" in outcome.rules


def test_filter_rejects_when_platform_cores_are_insufficient(context, material):
    """平台只有 1 核，配方要求 cores_min=8 → 淘汰（P1-02 的平台资源硬约束）。"""
    import yaml as _yaml

    from assayer.config import BUILTIN_PLATFORMS_DIR

    document = _yaml.safe_load((BUILTIN_PLATFORMS_DIR / "local.yaml").read_text(encoding="utf-8"))
    document["resources"]["cores_per_node"] = 1
    document["resources"]["nodes_max"] = 1
    tiny = PlatformSpec.model_validate(document)
    outcome = filter_one(
        context.registry,
        context.registry.get("structure_optimization"),
        material=material,
        calc=CalcSpec(calculation_type="structure_optimization"),
        platform=tiny,
        engine="vasp",
    )
    assert outcome.rejected
    assert "platform_resource" in outcome.rules


def test_platform_memory_assumption_is_a_warning_not_a_disqualification(context, material):
    """``memory_gb_per_node`` 是资源**假设**：超出平台只告警，不得淘汰（真实踩过的误杀）。"""
    import yaml as _yaml

    from assayer.config import BUILTIN_PLATFORMS_DIR

    document = _yaml.safe_load((BUILTIN_PLATFORMS_DIR / "local.yaml").read_text(encoding="utf-8"))
    document["resources"]["memory_gb_per_node"] = 8.0  # 远低于配方的 128 GB 假设
    small = PlatformSpec.model_validate(document)
    outcome = filter_one(
        context.registry,
        context.registry.get("structure_optimization"),
        material=material,
        calc=CalcSpec(calculation_type="structure_optimization"),
        platform=small,
        engine="vasp",
    )
    assert not outcome.rejected, outcome.reasons
    assert any("GB/节点" in risk for risk in outcome.platform_risks)


# ---------------------------------------------------------------------------
# P1-03 依赖闭包
# ---------------------------------------------------------------------------


def test_closure_expands_requires_prerequisite_automatically(context, tmp_path):
    parent = _write_recipe(
        tmp_path,
        _toy_document(
            "toy_child",
            applicability={"engine": ["vasp"], "requires_prerequisite": ["toy_parent"]},
        ),
    )
    child = _write_recipe(tmp_path, _toy_document("toy_parent"))
    registry = RecipeRegistry()
    registry._recipes[parent.id] = parent
    registry._recipes[child.id] = child

    result = resolve_closure(["toy_child"], registry=registry)
    assert result.recipe_ids == ["toy_parent", "toy_child"]
    assert [node.recipe_id for node in result.added] == ["toy_parent"]
    assert any(item["code"] == "prerequisite_added" for item in result.diagnostics)
    assert result.prerequisites_of("toy_child") == ["toy_parent"]
    assert result.prerequisites_of("toy_parent") == []
    # "谁把它拉进来的"记在被拉进来的一方（toy_parent 由 toy_child 要求）
    by_id = {node.recipe_id: node for node in result.nodes}
    assert by_id["toy_parent"].required_by == ("toy_child",)
    assert by_id["toy_child"].requested is True
    assert result.stages[0] == ["toy_parent"] and result.stages[1] == ["toy_child"]


def test_closure_binds_products_through_pass_to(tmp_path):
    upstream = _write_recipe(tmp_path, _toy_document("toy_opt"))
    downstream = _write_recipe(
        tmp_path,
        _toy_document(
            "toy_bands",
            depends_on=[
                {
                    "recipe": "toy_opt",
                    "outputs": ["CONTCAR", "CHGCAR"],
                    "pass_to": {"CONTCAR": "poscar"},
                }
            ],
        ),
    )
    registry = RecipeRegistry()
    registry._recipes[upstream.id] = upstream
    registry._recipes[downstream.id] = downstream

    result = resolve_closure(["toy_bands"], registry=registry)
    assert result.recipe_ids == ["toy_opt", "toy_bands"]
    node = result.nodes[-1]
    assert node.inputs_from["poscar"] == ["toy_opt:CONTCAR"]
    assert node.inputs_from["chgcar"] == ["toy_opt:CHGCAR"]  # 未在 pass_to 里 → 用默认映射


def test_closure_detects_cycle_with_path(tmp_path):
    a = _write_recipe(tmp_path, _toy_document("toy_a", depends_on=[{"recipe": "toy_b"}]))
    b = _write_recipe(tmp_path, _toy_document("toy_b", depends_on=[{"recipe": "toy_a"}]))
    registry = RecipeRegistry()
    registry._recipes[a.id] = a
    registry._recipes[b.id] = b
    with pytest.raises(DependencyCycleError) as excinfo:
        resolve_closure(["toy_a"], registry=registry)
    assert "成环" in str(excinfo.value)
    assert "toy_a" in str(excinfo.value) and "toy_b" in str(excinfo.value)


def test_closure_detects_self_cycle(tmp_path):
    a = _write_recipe(tmp_path, _toy_document("toy_self", depends_on=[{"recipe": "toy_self"}]))
    registry = RecipeRegistry()
    registry._recipes[a.id] = a
    with pytest.raises(DependencyCycleError):
        resolve_closure(["toy_self"], registry=registry)


def test_closure_reports_missing_prerequisite(tmp_path):
    a = _write_recipe(
        tmp_path, _toy_document("toy_needs_absent", depends_on=[{"recipe": "absent"}])
    )
    registry = RecipeRegistry()
    registry._recipes[a.id] = a
    with pytest.raises(MissingPrerequisiteError) as excinfo:
        resolve_closure(["toy_needs_absent"], registry=registry)
    assert "absent" in str(excinfo.value)


def test_closure_skips_prerequisite_already_requested(tmp_path):
    """用户已经点名了前置配方时不应重复登记（也不该报"自动补齐"）。"""
    parent = _write_recipe(tmp_path, _toy_document("toy_base"))
    child = _write_recipe(
        tmp_path,
        _toy_document(
            "toy_uses", applicability={"engine": ["vasp"], "requires_prerequisite": ["toy_base"]}
        ),
    )
    registry = RecipeRegistry()
    registry._recipes[parent.id] = parent
    registry._recipes[child.id] = child

    result = resolve_closure(
        ["toy_base", "toy_uses"],
        registry=registry,
        requested_types={"structure_optimization": "toy_base"},
    )
    assert result.recipe_ids == ["toy_base", "toy_uses"]
    assert result.added == []


def test_closure_of_single_recipe_is_stable(context):
    result = resolve_closure(["structure_optimization"], registry=context.registry)
    assert result.recipe_ids == ["structure_optimization"]
    assert result.stages == [["structure_optimization"]]


# ---------------------------------------------------------------------------
# P1-04 参数解析
# ---------------------------------------------------------------------------


def _resolve(context, material, recipe_id="structure_optimization", **policy):
    recipe = context.registry.get(recipe_id)
    step = recipe.engines["vasp"].steps[0]
    calc = CalcSpec(calculation_type=recipe.calculation_type, policy=CalcPolicy(**policy))
    return resolve_parameters(
        recipe,
        step,
        engine="vasp",
        material=material,
        calc=calc,
        platform=context.platform("local"),
    )


def test_resolve_priority_user_beats_modifier_and_platform(context, material):
    resolved = _resolve(context, material, functional="HSE06")
    assert resolved.physical["functional"] == "HSE06"
    kept = [c for c in resolved.trace.conflicts if c["key"] == "functional"]
    assert kept, "覆盖必须留痕（谁压过谁）"
    assert kept[-1]["kept_from"] == "user_overrides"


def test_resolve_applies_modifier_with_reason(context):
    """含 f 电子 → 命中 +U modifier，且 reason 必须进轨迹（P1-04 判据）。"""
    resolved = _resolve(context, _ce_material())
    applied = resolved.trace.applied_modifiers
    assert applied, "含 f 电子必须命中至少一条 modifier"
    reasons = resolved.trace.reasons
    assert any("f 电子" in reason for reason in reasons)
    assert resolved.physical.get("lda_u") is True


def test_resolve_keeps_unmatched_modifiers_in_trace(context, material):
    """没命中的 modifier 也要留痕（否则用户无法判断"为什么没生效"）。"""
    resolved = _resolve(context, material)
    assert resolved.trace.modifiers
    assert any(not item["applied"] for item in resolved.trace.modifiers)


def test_resolve_records_auto_values_for_engine(context, material):
    resolved = _resolve(context, material)
    assert "ENCUT" in resolved.trace.auto_parameters


def test_resolve_step_parameters_lets_engine_resolve_auto(context, material, engine):
    """经过引擎解析后不应再残留 ``auto``（渲染期不允许 auto）。"""
    recipe = context.registry.get("structure_optimization")
    step = recipe.engines["vasp"].steps[0]
    resolved = resolve_step_parameters(
        recipe,
        step,
        engine="vasp",
        material=material,
        calc=CalcSpec(calculation_type="structure_optimization"),
        platform=context.platform("local"),
        resolver=engine,
    )
    flattened = resolved.flattened()
    assert isinstance(flattened["ENCUT"], (int, float))
    assert flattened["ENCUT"] >= 245  # Si 的 ENMAX 是 245 eV
    assert flattened["kpoints_grid"]


def test_resolve_trace_is_json_serialisable(context, material):
    resolved = _resolve(context, material)
    payload = resolved.trace.model_dump(mode="json")
    assert payload["step_name"] == "relax_ions"
    assert "modifiers" in payload


# ---------------------------------------------------------------------------
# P1-05 打分
# ---------------------------------------------------------------------------


def _score(context, material, recipe_id, *, scoring=None, fit=None):
    registry = context.registry
    recipe = registry.get(recipe_id)
    return score_recipe(
        recipe,
        material=material,
        calc=CalcSpec(calculation_type=recipe.calculation_type),
        platform=context.platform("local"),
        config=scoring or context.scoring,
        fit=fit,
        engine="vasp",
    )


def test_scoring_weights_come_from_yaml(context):
    config = scoring_config_from_mapping(
        {
            "weights": {
                "method_fitness": 1.0,
                "recipe_coverage": 0.0,
                "accuracy_alignment": 0.0,
                "platform_fit": 0.0,
                "cache_reuse": 0.0,
                "preference_match": 0.0,
            },
            "penalties": {"unvalidated_recipe": 0.0},
        }
    )
    assert config.weights.method_fitness == 1.0
    assert config.maximum_score == 1.0
    # 权重为 0 的项不得再贡献分数
    assert config.weights.recipe_coverage == 0.0


def test_scoring_is_reproducible(context, material):
    first = _score(context, material, "structure_optimization")
    second = _score(context, material, "structure_optimization")
    assert first.total == second.total
    assert first.factors == second.factors


def test_scoring_penalises_missing_validation(context, material, tmp_path):
    recipe = _write_recipe(tmp_path, _toy_document("toy_unvalidated", validation=[]))
    registry = RecipeRegistry()
    registry._recipes[recipe.id] = recipe
    score = score_recipe(
        recipe,
        material=material,
        calc=CalcSpec(calculation_type="structure_optimization"),
        platform=context.platform("local"),
        config=context.scoring,
        engine="vasp",
    )
    assert score.penalties["unvalidated_recipe"] > 0
    assert any("验收判据" in risk for risk in score.risks)


def test_scoring_penalises_unsupported_engine(context, material):
    score = _score(context, material, "structure_optimization")
    assert score.penalties["unsupported_engine"] == 0.0
    recipe = context.registry.get("structure_optimization")
    bad = score_recipe(
        recipe,
        material=material,
        calc=CalcSpec(calculation_type="structure_optimization"),
        platform=context.platform("local"),
        config=context.scoring,
        engine="cp2k",
    )
    assert bad.penalties["unsupported_engine"] > 0


def test_method_fitness_zero_for_f_electrons_without_u(toy_registry, context, material):
    """含 f 电子却用纯 GGA → method_fitness = 0（设计文档 §5 泛函分层决策）。"""
    ce = _ce_material()
    for recipe in toy_registry.all():
        score = score_recipe(
            recipe,
            material=ce,
            calc=CalcSpec(calculation_type="structure_optimization"),
            platform=context.platform("local"),
            config=context.scoring,
            engine="vasp",
        )
        if recipe.method == "GGA":
            assert score.factors["method_fitness"] == 0.0
            assert score.risks
        else:
            assert score.factors["method_fitness"] > 0.0


def test_method_fitness_rewards_u_for_f_electrons(context):
    """配方给出 +U modifier 时，含 f 电子的材料应当拿到非零 method_fitness。"""
    ce = _ce_material()
    recipe = context.registry.get("structure_optimization")
    step = recipe.engines["vasp"].steps[0]
    resolved = resolve_parameters(
        recipe,
        step,
        engine="vasp",
        material=ce,
        calc=CalcSpec(calculation_type="structure_optimization"),
        platform=context.platform("local"),
    )
    score = score_recipe(
        recipe,
        material=ce,
        calc=CalcSpec(calculation_type="structure_optimization"),
        platform=context.platform("local"),
        config=context.scoring,
        resolved=resolved,
        engine="vasp",
    )
    assert score.factors["method_fitness"] > 0.0
    assert any("f 电子" in reason for reason in score.reasons)


def test_platform_fitness_drops_with_risks(context, material):
    from assayer.selector.resources import platform_fit

    recipe = context.registry.get("structure_optimization")
    step = recipe.engines["vasp"].steps[0]
    fit = platform_fit(recipe, step, platform=context.platform("local"), num_sites=2)
    assert 0.0 < fit.ratio <= 1.0
    assert fit.estimate is not None


def test_scoring_config_rejects_unknown_weight_keys():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        scoring_config_from_mapping({"weights": {"not_a_factor": 1.0}})


# ---------------------------------------------------------------------------
# P1-06 解释报告与"拒绝静默选择"
# ---------------------------------------------------------------------------


def test_decision_selects_when_one_candidate_dominates(context, material):
    selection = Selector(
        context.registry, context.platform("local"), engine=context.engine("vasp", platform="local")
    ).select(material=material, calc=CalcSpec(calculation_type="structure_optimization"))
    assert selection.decision.status == "selected"
    assert selection.chosen == "structure_optimization"
    assert not selection.requires_explicit_selection
    assert selection.decision.confidence > 0.0


def test_decision_requires_select_when_top_two_are_close(context, toy_registry, material):
    """前两名分差小于阈值 → ambiguous，必须给出对比表与 --select 提示（P1-06 判据）。"""
    config = scoring_config_from_mapping(
        {
            "decision": {"confidence_threshold": 0.0, "top_gap_threshold": 1000.0},
        }
    )
    selection = Selector(
        toy_registry,
        context.platform("local"),
        engine=context.engine("vasp", platform="local"),
        scoring=config,
    ).select(material=material, calc=CalcSpec(calculation_type="structure_optimization"))
    assert selection.decision.status == "ambiguous"
    assert selection.requires_explicit_selection
    assert selection.decision.hint == SELECT_HINT
    rendered = selection.explanation.render()
    assert "分差" in rendered
    assert "--select" in rendered
    assert len(selection.explanation.candidates) == 2


def test_decision_requires_select_when_confidence_is_low(context, toy_registry, material):
    config = scoring_config_from_mapping(
        {
            "decision": {"confidence_threshold": 0.999, "top_gap_threshold": 0.0},
            "weights": {"method_fitness": 1.0},
        }
    )
    selection = Selector(
        toy_registry,
        context.platform("local"),
        engine=context.engine("vasp", platform="local"),
        scoring=config,
    ).select(material=material, calc=CalcSpec(calculation_type="structure_optimization"))
    assert selection.decision.status == "low_confidence"
    assert selection.requires_explicit_selection
    assert selection.decision.chosen_recipe_id is None


def test_decision_forced_by_user_select(context, material):
    selection = Selector(
        context.registry, context.platform("local"), engine=context.engine("vasp", platform="local")
    ).select(
        material=material,
        calc=CalcSpec(calculation_type="structure_optimization"),
        requested_recipe="structure_optimization",
    )
    assert selection.decision.status == "forced"
    assert selection.chosen == "structure_optimization"
    assert selection.chosen_by == "user"


def test_explanation_reports_rejected_candidates_with_rules(context, material):
    """被淘汰的候选必须出现在报告里，且带规则与原因。"""
    result = filter_candidates(
        context.registry,
        material=material,
        calc=CalcSpec(calculation_type="structure_optimization", requested_properties=["band_gap"]),
        platform=context.platform("local"),
        engine="vasp",
    )
    explanation = explain_selection(
        filter_result=result,
        scores=[ScoreBreakdown(recipe_id="structure_optimization", total=0.0)],
        config=context.scoring,
    )
    assert explanation.decision.status == "no_candidate"
    assert explanation.rejected
    assert "band_gap" in " ".join(explanation.rejected[0].rejection_reasons)


def test_pipeline_does_not_expand_closure_when_ambiguous(context, toy_registry, material):
    """歧义场景不允许凭空展开闭包（等于替用户加了机时预算）。"""
    config = scoring_config_from_mapping(
        {"decision": {"confidence_threshold": 0.0, "top_gap_threshold": 1000.0}}
    )
    selection = Selector(
        toy_registry,
        context.platform("local"),
        engine=context.engine("vasp", platform="local"),
        scoring=config,
    ).select(material=material, calc=CalcSpec(calculation_type="structure_optimization"))
    assert selection.requires_explicit_selection
    assert selection.closure.nodes == []


# ---------------------------------------------------------------------------
# P1-09 选择核心验收（经规划器走真实链路）
# ---------------------------------------------------------------------------


def test_planner_refuses_to_guess_when_candidates_tie(context, toy_registry, material):
    spec = context.platform("local")
    engine = context.engine("vasp", platform="local")
    config = scoring_config_from_mapping(
        {"decision": {"confidence_threshold": 0.0, "top_gap_threshold": 1000.0}}
    )
    planner = Planner(toy_registry, spec, engine, scoring=config)
    request = Request(
        material=material,
        calculations=[CalcSpec(calculation_type="structure_optimization")],
        platform="local",
    )
    with pytest.raises(LookupError) as excinfo:
        planner.plan(request)
    message = str(excinfo.value)
    assert "选择不确定" in message
    assert "--select" in message
    assert "toy_gga" in message and "toy_hybrid" in message


def test_planner_uses_selector_scores_in_report(context, material):
    spec = context.platform("local")
    engine = context.engine("vasp", platform="local")
    planner = Planner(context.registry, spec, engine, scoring=context.scoring)
    plan = planner.plan(
        Request(
            material=material,
            calculations=[CalcSpec(calculation_type="structure_optimization")],
            platform="local",
        )
    )
    report = plan.selection_report
    assert report.chosen_recipe_id == "structure_optimization"
    assert report.scores[0].breakdown, "打分明细必须进计划（可审查、可复现）"
    assert 0.0 < report.confidence <= 1.0
    assert any("闭包顺序" in note for note in report.notes)


def test_plan_step_carries_selection_explanation(context, material):
    spec = context.platform("local")
    engine = context.engine("vasp", platform="local")
    plan = Planner(context.registry, spec, engine, scoring=context.scoring).plan(
        Request(
            material=material,
            calculations=[CalcSpec(calculation_type="structure_optimization")],
            platform="local",
        )
    )
    payload = plan.steps[0].extra["selection"]
    assert payload["chosen"] == "structure_optimization"
    assert payload["status"] == "selected"
    assert payload["candidates"]
    assert payload["modifier_traces"]


def test_plan_resolves_parameters_once_and_reuses_them(context, material):
    """选择期与规划期的参数必须是同一份（否则"打分时的参数"会与"提交的参数"分叉）。"""
    spec = context.platform("local")
    engine = context.engine("vasp", platform="local")
    planner = Planner(context.registry, spec, engine, scoring=context.scoring)
    plan = planner.plan(
        Request(
            material=material,
            calculations=[CalcSpec(calculation_type="structure_optimization")],
            platform="local",
        )
    )
    selection = planner.selections["structure_optimization"]
    chosen = selection.resolved_by_recipe["structure_optimization"]
    first_step = plan.steps[0]
    for key in ("ENCUT", "kpoints_grid", "functional"):
        assert first_step.resolved_parameters[key] == chosen[key]


def test_f_electron_material_selects_recipe_with_u_and_explains(context):
    """P1-09 的核心判据：含 f 电子体系选中 +U 并解释理由。"""
    ce = _ce_material()
    selection = Selector(
        context.registry,
        context.platform("local"),
        engine=context.engine("vasp", platform="local"),
        scoring=context.scoring,
    ).select(material=ce, calc=CalcSpec(calculation_type="structure_optimization"))
    assert selection.chosen == "structure_optimization"

    traces = selection.resolved_traces["structure_optimization"]["modifiers"]
    applied = [m for m in traces if m.get("applied") and m.get("reason")]
    assert any("f 电子" in m["reason"] for m in applied), applied

    resolved = selection.resolved_by_recipe["structure_optimization"]
    assert resolved.get("lda_u") is True
    # LDAUL 是 l 量子数：Ce 有 4f 电子 → 3（f 通道）；O 不加 U → -1
    assert resolved.get("ldaul") == {"Ce": 3, "O": -1}

    score = next(s for s in selection.scores if s.recipe_id == selection.chosen)
    assert score.factors["method_fitness"] > 0.0
    assert any("f 电子" in reason for reason in score.reasons)
    assert selection.decision.confidence > 0.0


def test_f_electron_selection_has_explainable_dissent_when_two_methods_tie(context, toy_registry):
    """分歧场景必须输出对比表并要求显式指定（P1-09 第二条判据）。"""
    ce = _ce_material()
    config = scoring_config_from_mapping(
        {"decision": {"confidence_threshold": 0.0, "top_gap_threshold": 1000.0}}
    )
    selection = Selector(
        toy_registry,
        context.platform("local"),
        engine=context.engine("vasp", platform="local"),
        scoring=config,
    ).select(material=ce, calc=CalcSpec(calculation_type="structure_optimization"))
    assert selection.requires_explicit_selection
    table = selection.explanation.table_rows()
    assert len(table) == 2
    assert all(row[3].replace(".", "").isdigit() for row in table)  # 第 4 列是得分
    assert selection.explanation.render()


def test_method_fitness_is_driven_by_recipe_data_not_code(context, material, tmp_path):
    """全局判据 1 的行为化验证：同 method、不同 method_bias 的两个配方必须得到不同分数。

    如果 selector 里硬编码了"哪个方法好"，改 YAML 就不会有反应——这个测试专门
    守住"物理知识住在 recipes/*.yaml"。
    """
    low = _write_recipe(tmp_path, _toy_document("toy_bias_low", method_bias={"GGA": -20}))
    high = _write_recipe(tmp_path, _toy_document("toy_bias_high", method_bias={"GGA": 40}))
    low_score = score_recipe(
        low,
        material=material,
        calc=CalcSpec(calculation_type="structure_optimization"),
        platform=context.platform("local"),
        config=context.scoring,
        engine="vasp",
    )
    high_score = score_recipe(
        high,
        material=material,
        calc=CalcSpec(calculation_type="structure_optimization"),
        platform=context.platform("local"),
        config=context.scoring,
        engine="vasp",
    )
    assert high_score.factors["method_fitness"] > low_score.factors["method_fitness"]
    assert high_score.total > low_score.total


def test_closure_module_exports_are_wired():
    assert closure.DEFAULT_PASS_TO["CONTCAR"] == "poscar"
    assert "auto" in closure.ClosurePolicyName.__args__  # type: ignore[attr-defined]


def test_engine_resolves_ldauu_and_ldaul_from_platform_table(context, engine):
    """``ldauu: auto`` 必须解析成**平台 U 表里的数字**，f 物种走 f 通道（LDAUL=3）。"""
    ce = _ce_material()
    recipe = context.registry.get("structure_optimization")
    step = recipe.engines["vasp"].steps[0]
    resolved = resolve_step_parameters(
        recipe,
        step,
        engine="vasp",
        material=ce,
        calc=CalcSpec(calculation_type="structure_optimization"),
        platform=context.platform("local"),
        resolver=engine,
    )
    flattened = resolved.flattened()
    assert flattened["ldaul"] == {"Ce": 3, "O": -1}
    assert flattened["ldauu"] == {"Ce": 4.5, "O": 0.0}  # 4.5 来自 local.yaml 的 U 表
    assert flattened["LDAUU"] == [4.5, 0.0]
    assert flattened["LDAUL"] == [3, -1]


def test_f_electron_plan_renders_numeric_ldau_lines(context):
    """端到端：含 f 电子体系的计划里，INCAR 不得残留 ``auto``，且带具体 U 值。"""
    ce = _ce_material()
    spec = context.platform("local")
    engine = context.engine("vasp", platform="local")
    plan = Planner(context.registry, spec, engine, scoring=context.scoring).plan(
        Request(
            material=ce,
            calculations=[CalcSpec(calculation_type="structure_optimization")],
            platform="local",
        )
    )
    step = plan.steps[0]
    assert step.resolved_parameters["lda_u"] is True
    semantic = _incar_semantic(step)
    assert semantic["hubbard_u"] == {"Ce": 4.5, "O": 0.0}
    assert semantic["ldaul"] == {"Ce": 3, "O": -1}

    from assayer.engines.base import ValidationContext

    rendered = engine.render(
        step,
        ValidationContext(material=ce, step=step, parameters=step.resolved_parameters),
    )
    incar = rendered.files["INCAR"]
    assert isinstance(incar, str)
    assert "LDAU         = .TRUE." in incar
    assert "LDAUL        = 3 -1" in incar
    assert "LDAUU        = 4.5 0" in incar
    assert "auto" not in incar


def _incar_semantic(step) -> dict:
    for document in step.extra["render_doc"]["files"]:
        for section in document["sections"]:
            if section["kind"] == "incar":
                return dict(section["payload"].get("semantic") or {})
    raise AssertionError("render_doc 里没有 INCAR 截面")


# ---------------------------------------------------------------------------
# 回归：INCAR 同义大小写键不得互相遮蔽（P1-08 配方实测暴露的引擎缺陷）
# ---------------------------------------------------------------------------


def _neutral_recipe(tmp_path, *, incar: dict):
    """值中性的单步配方：模板里写什么就是什么（ENCUT/k 方案都不与平台偏好撞车），
    另加一条"金属 → 小写 ismear"的物理修饰，用来验证大小写归一。
    """
    document = _toy_document(
        "toy_neutral_ismear",
        modifiers=[
            {
                "when": {"metallicity": "metal"},
                "set": {"ismear": -5, "sigma": 0.05},
                "reason": "金属：用 Methfessel-Paxton 展宽",
            }
        ],
        engines={
            "vasp": {
                "functional": "PBE",
                "steps": [
                    {
                        "name": "relax_ions",
                        "incar": {"ENCUT": 500, "NELM": 60, **incar},
                        "kpoints": {"scheme": "gamma"},
                    }
                ],
            }
        },
    )
    return _write_recipe(tmp_path, document)


def test_modifier_beats_template_even_when_case_differs(context, tmp_path, material):
    """模板写 ``ISMEAR: 0``、modifier 要设 ``ismear: -5``（金属）→ 必须渲染出 -5。

    这是"看起来算对了"的典型来源：两个键在 dict 里并存，渲染器按插入序取值，
    模板先插入 ⇒ 物理修饰被静默丢弃（金属被当半导体处理）。
    """
    recipe = _neutral_recipe(tmp_path, incar={"ISMEAR": 0, "SIGMA": 0.05})
    metal = material.model_copy(update={"metallicity": Metallicity.METAL})
    resolved = resolve_step_parameters(
        recipe,
        recipe.engines["vasp"].steps[0],
        engine="vasp",
        material=metal,
        calc=CalcSpec(calculation_type="structure_optimization"),
        platform=context.platform("local"),
        resolver=context.engine("vasp", platform="local"),
    )
    from assayer.engines.vasp.incar import render_incar

    parameters = normalise_incar_keys(
        resolved.flattened(), is_engine_tag=context.engine("vasp", platform="local").is_known_tag
    )
    incar_keys = {key.upper() for key in parameters}
    assert not ({"ISMEAR", "ismear"} <= set(parameters)), "同义键必须已合并"
    assert "ISMEAR" in incar_keys or "ismear" in incar_keys

    payload = {
        key: value
        for key, value in parameters.items()
        if key.upper() in {"ISMEAR", "SIGMA", "ENCUT", "NELM"} or key in {"ISMEAR", "ismear"}
    }
    text = render_incar(payload, strict=False).text
    assert "ISMEAR       = -5" in text or "ismear       = -5" in text, text


def test_normalise_incar_keys_keeps_the_last_written_value():
    from assayer.engines.vasp.incar import is_known_tag

    merged = normalise_incar_keys(
        {"ENCUT": 400, "functional": "PBE", "ISMEAR": 0, "kpoints_density": 40, "ismear": -5},
        is_engine_tag=is_known_tag,
    )
    assert merged["ismear"] == -5
    assert "ISMEAR" not in merged
    # 非 INCAR 参数名（小写）原样保留
    assert merged["functional"] == "PBE"
    assert merged["kpoints_density"] == 40


def test_normalise_incar_keys_is_a_noop_without_duplicates():
    from assayer.engines.vasp.incar import is_known_tag

    original = {"ENCUT": 500, "functional": "PBE"}
    assert normalise_incar_keys(original, is_engine_tag=is_known_tag) == original


# ---------------------------------------------------------------------------
# 回归：modifier 的步骤作用域（steps）——金属的 ISMEAR=-5 不许进线模式能带步
# ---------------------------------------------------------------------------


def _two_step_recipe(tmp_path, *, steps_scope: list[str] | None):
    """scf + band 两步，模板都写 ISMEAR=0；金属修饰符可选地限定到某些步骤。"""
    modifier: dict = {
        "when": {"metallicity": "metal"},
        "set": {"ismear": -5, "sigma": 0.05},
        "reason": "金属：四面体法（ISMEAR=-5，带 Blöchl 修正）",
    }
    if steps_scope is not None:
        modifier["steps"] = steps_scope
    return _write_recipe(
        tmp_path,
        _toy_document(
            "toy_step_scope",
            modifiers=[modifier],
            engines={
                "vasp": {
                    "functional": "PBE",
                    "steps": [
                        {
                            "name": "scf",
                            "incar": {"ENCUT": 500, "ISMEAR": 0, "SIGMA": 0.05},
                            "kpoints": {"scheme": "auto_density", "density": 40},
                        },
                        {
                            "name": "band",
                            "incar": {"ENCUT": 500, "ISMEAR": 0, "SIGMA": 0.05},
                            "kpoints": {"scheme": "auto_density", "density": 40},
                        },
                    ],
                }
            },
        ),
    )


def _resolve_two_steps(context, recipe, material):
    from assayer.models.material import Metallicity

    metal = material.model_copy(update={"metallicity": Metallicity.METAL})
    engine = context.engine("vasp", platform="local")
    is_engine_tag = engine.is_known_tag

    def resolve(step):
        resolved = resolve_step_parameters(
            recipe,
            step,
            engine="vasp",
            material=metal,
            calc=CalcSpec(calculation_type="structure_optimization"),
            platform=context.platform("local"),
            resolver=engine,
        )
        parameters = normalise_incar_keys(resolved.flattened(), is_engine_tag=is_engine_tag)
        # 键可能是 ISMEAR 或 ismear（往返顺序决定），断言前统一成大写
        return (
            {key.upper(): value for key, value in parameters.items()},
            resolved.trace.modifiers,
        )

    scf_step, band_step = recipe.engines["vasp"].steps
    return resolve(scf_step), resolve(band_step)


def test_modifier_step_scope_only_touches_named_steps(context, tmp_path, material):
    """``steps: [scf]`` 的金属修饰符只改 scf：线模式能带步必须留住高斯展宽。

    这是 2026-11-22 跑 Fe（ISPIN=2）前发现的问题：金属修饰符把四面体法
    （ISMEAR=-5）带进了线模式能带步，而路径 k 点不是网格，四面体积分在那里没有意义。
    """
    recipe = _two_step_recipe(tmp_path, steps_scope=["scf"])
    (scf_parameters, _), (band_parameters, band_modifiers) = _resolve_two_steps(
        context, recipe, material
    )

    assert scf_parameters["ISMEAR"] == -5
    assert band_parameters["ISMEAR"] == 0, "线模式能带步不能被 ISMEAR=-5 覆盖"

    band_record = next(item for item in band_modifiers if item["steps"] == ["scf"])
    assert band_record["applied"] is False
    # 材料命中了、只是步骤不在作用域内：必须解释清楚，否则用户只能去读源码
    assert "scf" in band_record["skipped"]


def test_modifier_without_step_scope_applies_everywhere(context, tmp_path, material):
    """不写 ``steps`` 时行为不变（老配方的兼容性）。"""
    recipe = _two_step_recipe(tmp_path, steps_scope=None)
    (scf_parameters, _), (band_parameters, _) = _resolve_two_steps(context, recipe, material)
    assert scf_parameters["ISMEAR"] == -5
    assert band_parameters["ISMEAR"] == -5


# ---------------------------------------------------------------------------
# 回归：plan.json 往返后必须仍可渲染（submit --plan / --dry-run 依赖它）
# ---------------------------------------------------------------------------


def test_plan_json_roundtrip_keeps_renderable_material(context, material):
    """``ExecutionPlan.model_validate_json`` 之后 render_doc.material 必须还是

    :class:`MaterialSpec`——否则 ``submit --plan`` 与 ``--dry-run`` 一渲染就报
    ``'dict' object has no attribute 'structure'``（P1-08 实测暴露）。
    """
    from assayer.models.material import MaterialSpec

    spec = context.platform("local")
    engine = context.engine("vasp", platform="local")
    plan = Planner(context.registry, spec, engine, scoring=context.scoring).plan(
        Request(
            material=material,
            calculations=[CalcSpec(calculation_type="structure_optimization")],
            platform="local",
        )
    )
    reloaded = type(plan).model_validate_json(plan.model_dump_json())
    step = reloaded.steps[0]
    assert isinstance(step.extra["render_doc"]["material"], MaterialSpec)

    from assayer.engines.base import ValidationContext

    rendered = engine.render(
        step,
        ValidationContext(material=material, step=step, parameters=step.resolved_parameters),
    )
    assert set(rendered.files) >= {"INCAR", "KPOINTS", "POSCAR"}
