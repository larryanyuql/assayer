"""配方注册表：加载、分层覆盖、Schema 校验、发现（任务 P0-02 的验收标准）。"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from assayer.models.calc import CalcSpec
from assayer.models.material import MaterialSpec
from assayer.registry.loader import deep_merge, load_recipe_document
from assayer.registry.registry import RecipeRegistry
from assayer.registry.schema import RecipeValidationError, validate_recipe_document

RECIPE_MINIMAL = """
id: toy
version: 1.0.0
calculation_type: structure_optimization
provides: [total_energy]
engines:
  vasp:
    steps:
      - name: scf
        incar: {ENCUT: 400}
"""


def _write(directory: Path, name: str, document: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.yaml"
    path.write_text(yaml.safe_dump(document, allow_unicode=True), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def test_missing_provides_is_rejected():
    """P0-02 验收：缺 ``provides`` 的 YAML 必须报错。"""
    document = yaml.safe_load(RECIPE_MINIMAL)
    document.pop("provides")
    with pytest.raises(RecipeValidationError) as excinfo:
        validate_recipe_document(document)
    assert "provides" in str(excinfo.value)


def test_missing_engines_is_rejected():
    """P0-02 验收：缺 ``engines`` 的 YAML 必须报错。"""
    document = yaml.safe_load(RECIPE_MINIMAL)
    document.pop("engines")
    with pytest.raises(RecipeValidationError) as excinfo:
        validate_recipe_document(document)
    assert "engines" in str(excinfo.value)


def test_unknown_incar_tag_in_recipe_is_not_validated_here():
    """配方里允许写任何 INCAR 标签名；白名单校验在引擎渲染期（engines/vasp/incar.py）。"""
    document = yaml.safe_load(RECIPE_MINIMAL)
    document["engines"]["vasp"]["steps"][0]["incar"] = {"NOT_A_TAG": 1}
    recipe = validate_recipe_document(document)
    assert recipe.engines["vasp"].steps[0].incar == {"NOT_A_TAG": 1}


def test_unknown_calculation_type_is_rejected():
    document = yaml.safe_load(RECIPE_MINIMAL)
    document["calculation_type"] = "magic"
    with pytest.raises(RecipeValidationError):
        validate_recipe_document(document)


def test_unknown_kpoints_scheme_is_rejected():
    document = yaml.safe_load(RECIPE_MINIMAL)
    document["engines"]["vasp"]["steps"][0]["kpoints"] = {"scheme": "wishful"}
    with pytest.raises(RecipeValidationError):
        validate_recipe_document(document)


def test_modifier_when_expression_is_validated():
    document = yaml.safe_load(RECIPE_MINIMAL)
    document["modifiers"] = [{"when": {"band_gap_ev": "large"}, "set": {"ENCUT": 500}}]
    with pytest.raises(RecipeValidationError):
        validate_recipe_document(document)


def test_modifier_rejects_nested_set():
    document = yaml.safe_load(RECIPE_MINIMAL)
    document["modifiers"] = [{"when": {"contains_f": True}, "set": {"incar": {"LDAU": True}}}]
    with pytest.raises(RecipeValidationError):
        validate_recipe_document(document)


def test_modifier_accepts_step_scope():
    """``steps`` 是步骤作用域：金属的 ISMEAR=-5 只该给 k 网格步（2026-11-22 Fe 前加的）。"""
    document = yaml.safe_load(RECIPE_MINIMAL)
    document["modifiers"] = [
        {"when": {"metallicity": "metal"}, "set": {"ismear": -5}, "steps": ["scf"]}
    ]
    recipe = validate_recipe_document(document)
    assert recipe.modifiers[0].steps == ["scf"]


def test_modifier_rejects_duplicate_step_names():
    """重复步骤名是笔误，但会让"为什么没生效"难查——直接报错。"""
    document = yaml.safe_load(RECIPE_MINIMAL)
    document["modifiers"] = [
        {"when": {"metallicity": "metal"}, "set": {"ismear": -5}, "steps": ["scf", "scf"]}
    ]
    with pytest.raises(RecipeValidationError):
        validate_recipe_document(document)


def test_duplicate_step_names_are_rejected():
    document = yaml.safe_load(RECIPE_MINIMAL)
    document["engines"]["vasp"]["steps"] = [{"name": "scf"}, {"name": "scf"}]
    with pytest.raises(RecipeValidationError):
        validate_recipe_document(document)


# ---------------------------------------------------------------------------
# 深合并
# ---------------------------------------------------------------------------


def test_deep_merge_replaces_lists_and_recurses_maps():
    base = {"a": {"b": 1, "c": 2}, "list": [1, 2, 3]}
    overlay = {"a": {"c": 3}, "list": [9]}
    merged = deep_merge(base, overlay)
    assert merged == {"a": {"b": 1, "c": 3}, "list": [9]}


def test_deep_merge_none_deletes_key():
    merged = deep_merge({"a": 1, "b": 2}, {"b": None})
    assert merged == {"a": 1}


# ---------------------------------------------------------------------------
# 注册表与分层覆盖
# ---------------------------------------------------------------------------


def test_registry_loads_builtin_recipes():
    """P0-02 验收：``assayer recipes list`` 至少显示 1 个配方（内置层）。"""
    registry = RecipeRegistry()
    assert len(registry) >= 1
    assert "structure_optimization" in registry
    assert not registry.errors, registry.errors


def test_builtin_recipes_dir_prefers_repository():
    """仓库内开发时：内置层指向仓库 recipes/builtin（改配方立刻生效）。"""
    from assayer.registry import loader

    resolved = loader._resolve_builtin_recipes_dir()
    assert (resolved / "structure_optimization.yaml").is_file()
    assert (resolved / "workflows" / "high_throughput.yaml").is_file()


def test_builtin_recipes_dir_falls_back_to_package_data(tmp_path, monkeypatch):
    """装成 wheel 时没有仓库锚点：内置层必须回退到包数据（0.1.0 重打包的判据）。

    首次发布时 wheel 里没有 recipes/，装完 ``assayer recipes list`` 是 0 个配方；
    现在 pyproject 的 force-include 把 recipes/ 打进 assayer/recipes/，这里钉住解析顺序。
    """
    from assayer.registry import loader

    packaged = tmp_path / "site-packages" / "assayer" / "recipes" / "builtin"
    packaged.mkdir(parents=True)
    monkeypatch.setattr(loader, "_repository_root", lambda: None)
    monkeypatch.setattr(loader, "_packaged_recipes_dir", lambda: packaged)

    assert loader._resolve_builtin_recipes_dir() == packaged


def test_registry_reports_broken_recipe_without_crashing(tmp_path):
    _write(tmp_path, "broken", {"id": "broken", "version": "1", "calculation_type": "stability"})
    registry = RecipeRegistry(builtin_dir=tmp_path)
    assert len(registry) == 0
    assert registry.errors
    assert "provides" in registry.errors[0]


def test_id_must_match_filename(tmp_path):
    path = _write(tmp_path, "file_name", {**yaml.safe_load(RECIPE_MINIMAL), "id": "other"})
    with pytest.raises(Exception) as excinfo:
        load_recipe_document(path, layer="builtin")
    assert "一致" in str(excinfo.value)


def test_project_layer_overrides_builtin(tmp_path):
    builtin = tmp_path / "builtin"
    project = tmp_path / "project"
    _write(builtin, "toy", yaml.safe_load(RECIPE_MINIMAL))
    overlay = yaml.safe_load(RECIPE_MINIMAL)
    overlay["version"] = "2.0.0"
    overlay["engines"]["vasp"]["steps"][0]["incar"]["ENCUT"] = 800
    _write(project, "toy", overlay)

    registry = RecipeRegistry(builtin_dir=builtin, project_dir=project)
    recipe = registry.get("toy")
    assert recipe.version == "2.0.0"
    # 深合并：没被覆盖的键保留（provides 来自内置层）
    assert recipe.provides == ["total_energy"]
    assert recipe.engines["vasp"].steps[0].incar["ENCUT"] == 800
    layers = [layer for layer, _ in registry.layers_of("toy")]
    assert layers == ["builtin", "project"]


def test_candidates_for_filters_by_engine_and_properties(si_poscar):
    registry = RecipeRegistry()
    material = MaterialSpec.from_poscar(str(si_poscar))
    hits = registry.candidates_for(
        material,
        calculation_type="structure_optimization",
        engine="vasp",
        requested_properties=["total_energy"],
    )
    assert [recipe.id for recipe in hits] == ["structure_optimization"]
    misses = registry.candidates_for(
        material, calculation_type="structure_optimization", engine="cp2k"
    )
    assert misses == []


def test_explain_exclusion_reports_rules(si_poscar):
    registry = RecipeRegistry()
    material = MaterialSpec.from_poscar(str(si_poscar))
    recipe = registry.get("structure_optimization")
    reasons = registry.explain_exclusion(recipe, material, engine="cp2k")
    assert reasons
    assert all({"rule", "field", "expected", "actual"} <= set(reason) for reason in reasons)


def test_filter_by_type_returns_only_requested_type():
    registry = RecipeRegistry()
    for recipe in registry.filter_by_type("structure_optimization"):
        assert recipe.calculation_type == "structure_optimization"


def test_vdw_modifier_matches_only_vdw_materials(si_poscar):
    """配方里的条件匹配是选择器与规划器共用的同一套语义。"""
    from assayer.registry.schema import when_matches

    material = MaterialSpec.from_poscar(str(si_poscar))
    assert when_matches({"vdw_dominated": True}, material) is False
    assert (
        when_matches({"metallicity": ["semiconductor", "insulator"]}, material) is False
    )  # 未声明
    assert when_matches({"num_sites": "<=4"}, material) is True
    assert when_matches({"element:Si": ">=0.9"}, material) is True
    assert when_matches({"element:Fe": ">=0.1"}, material) is False


def test_calc_spec_select_recipe_field_exists():
    calc = CalcSpec(calculation_type="structure_optimization")
    assert calc.policy.select_recipe is None
