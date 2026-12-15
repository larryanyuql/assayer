"""条件匹配单实现（P2 遗留 ⑤ / S-7）与 pydantic 异常捕获收窄（V-2 ④）的回归。

对应内部审查报告：

* §五 V-2 ④：``validate_recipe_document`` / ``validate_workflow_document`` 曾用
  ``except Exception`` 捕获 pydantic 校验，把 validator 里漏出的 ``TypeError``
  （真代码 bug）也包装成"配方/工作流字段问题"；现在只捕获
  ``pydantic.ValidationError``，字段错误仍逐条汇总；
* P2 遗留 ⑤（S-7）：``when_matches`` 与 ``registry._condition_matches`` 曾是两套
  实现（两套字段表）。现在都委托 ``schema.match_material_field``。

**这些用例在修复前会失败**，因此文件本身就是回归护栏：

* ``contains_element`` 只在 ``when_matches`` 侧实现，旧 registry 字段表没有它
  → 两个入口结论不一致；
* ``contains_magnetic_element`` 旧 registry 读同名属性 ``contains_magnetic_element``
  （``MaterialSpec`` 上不存在，恒为 None/False），而 ``when_matches`` 读派生属性
  ``has_magnetic_element`` → 有磁性元素的材料上结论不一致；
* ``min_sites``/``max_sites`` 旧 registry 走 ``getattr(material, "min_sites")``
  → 直接 ``AttributeError``。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from assayer.models.material import MagneticOrder, MaterialSpec, Metallicity
from assayer.registry.registry import RecipeRegistry, _condition_matches
from assayer.registry.schema import (
    RecipeValidationError,
    match_material_field,
    validate_recipe_document,
    when_matches,
)
from assayer.registry.workflow import WorkflowValidationError, validate_workflow_document

# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ce_o_material() -> MaterialSpec:
    """CeO2 型材料（参考 ``tests/test_validators.py`` 的 ``ce_material``）。

    Ce 同时落在 f 区 / 磁性元素表里，O 不落；带隙 3.2 eV 用于数值比较。
    """
    from pymatgen.core import Lattice, Structure

    return MaterialSpec(
        structure=Structure(
            Lattice.hexagonal(3.89, 6.05),
            ["Ce", "O"],
            [[1 / 3, 2 / 3, 0.25], [0.0, 0.0, 0.0]],
        ),
        metallicity=Metallicity.INSULATOR,
        magnetic=True,
        magnetic_order=MagneticOrder.FM,
        band_gap_ev=3.2,
    )


@pytest.fixture
def charged_material(ce_o_material: MaterialSpec) -> MaterialSpec:
    """同一结构 + 显式缺陷电荷：覆盖 ``charge_state`` / ``charge_state_declared``。"""
    return ce_o_material.model_copy(update={"charge_state": 2})


#: 共享键的判定应当两个入口完全一致（含正例与反例；不预设真假，只断言一致）。
SHARED_CASES: list[tuple[str, object]] = [
    # 元素占比（比值表达式）
    ("element:Ce", ">=0.25"),
    ("element:Ce", ">=0.9"),
    ("element:Ce", "==0.5"),
    ("element:Fe", ">=0.1"),
    # contains_element：旧 registry 完全没有这个字段
    ("contains_element", "Ce"),
    ("contains_element", ["O", "Si"]),
    ("contains_element", ["Si", "Fe"]),
    # 布尔字段
    ("contains_f", True),
    ("contains_heavy", False),
    ("magnetic", True),
    ("vdw_dominated", False),
    # contains_magnetic_element：旧 registry 读错属性
    ("contains_magnetic_element", True),
    ("contains_magnetic_element", False),
    # 枚举字段（单值与列表）
    ("dimensionality", "3D"),
    ("dimensionality", ["2D", "3D"]),
    ("metallicity", "insulator"),
    ("metallicity", ["metal", "semiconductor"]),
    ("magnetic_order", ["FM", "AFM"]),
    ("magnetic_order", "NM"),
    # 派生字段：charge_state 是否被声明
    ("charge_state_declared", False),
    ("charge_state_declared", True),
    # 数值字段（> / <= / 列表 / 精确值）
    ("band_gap_ev", ">3.0"),
    ("band_gap_ev", "<=3.0"),
    ("band_gap_ev", [3.2]),
    ("num_sites", ">1"),
    ("num_sites", "<=1"),
    ("num_sites", 2),
    # registry 旧字段表里的位点数别名
    ("min_sites", ">=2"),
    ("min_sites", ">2"),
    ("max_sites", "<=2"),
    # 晶格常数
    ("lattice_constant_a", ">3.0"),
    ("lattice_constant_a", "<=3.0"),
    # charge_state 数值（本材料未声明 → 不满足）
    ("charge_state", "==0"),
    # 由 metallicity 派生的布尔字段（schema 一直认这些键，旧判定实现落到 unknown）
    ("is_metal", True),
    ("is_metal", False),
    ("is_insulator", True),
    ("is_semiconductor", True),
    # 未知字段：仍然不静默通过
    ("bogus_material_field", 1),
]


@pytest.mark.parametrize(("field_name", "expected"), SHARED_CASES)
def test_when_and_registry_agree_on_shared_keys(
    ce_o_material: MaterialSpec,
    charged_material: MaterialSpec,
    field_name: str,
    expected: object,
) -> None:
    """``when_matches`` 与 ``registry._condition_matches`` 对共享键结论/实际值一致。"""
    for material in (ce_o_material, charged_material):
        ok, actual = match_material_field(field_name, expected, material)
        assert when_matches({field_name: expected}, material) is ok, field_name
        registry_ok, registry_actual = _condition_matches(field_name, expected, material)
        assert registry_ok is ok, field_name
        assert registry_actual == actual, field_name


# ---------------------------------------------------------------------------
# 明确的正例/反例（固定语义，不只是"两边一样"）
# ---------------------------------------------------------------------------


def test_element_ratio_positive_and_negative(ce_o_material: MaterialSpec) -> None:
    """CeO2 里 Ce 占比 = 0.5；比值表达式按同一套比较语义。"""
    assert when_matches({"element:Ce": ">=0.5"}, ce_o_material) is True
    assert when_matches({"element:Ce": ">0.5"}, ce_o_material) is False
    assert when_matches({"element:Ce": "<=0.5"}, ce_o_material) is True
    assert when_matches({"element:Fe": ">=0.1"}, ce_o_material) is False
    # 数值期望也支持（等于占比）
    assert when_matches({"element:Ce": 0.5}, ce_o_material) is True
    # 实际值也提供给解释路径
    assert match_material_field("element:Ce", ">=0", ce_o_material) == (True, 0.5)


def test_contains_element_positive_and_negative(ce_o_material: MaterialSpec) -> None:
    assert when_matches({"contains_element": "Ce"}, ce_o_material) is True
    assert when_matches({"contains_element": ["Si", "Ce"]}, ce_o_material) is True
    assert when_matches({"contains_element": ["Si", "Fe"]}, ce_o_material) is False
    ok, present = match_material_field("contains_element", ["Ce", "Fe"], ce_o_material)
    assert ok is True
    assert present == ["Ce"]


def test_contains_magnetic_element_uses_derived_property(ce_o_material: MaterialSpec) -> None:
    """材料侧只有派生属性 ``has_magnetic_element``；两个入口都必须认它。"""
    assert ce_o_material.has_magnetic_element is True
    assert when_matches({"contains_magnetic_element": True}, ce_o_material) is True
    assert _condition_matches("contains_magnetic_element", True, ce_o_material)[0] is True
    assert _condition_matches("contains_magnetic_element", False, ce_o_material)[0] is False


def test_unknown_field_never_matches(ce_o_material: MaterialSpec) -> None:
    """未知字段绝不静默通过——包括与已知字段混写的映射。"""
    assert match_material_field("bogus_material_field", 1, ce_o_material) == (
        False,
        "unknown_field",
    )
    assert when_matches({"bogus_material_field": 1}, ce_o_material) is False
    assert when_matches({"element:Ce": ">=0.5", "bogus_material_field": 1}, ce_o_material) is False
    assert _condition_matches("bogus_material_field", 1, ce_o_material)[0] is False


def test_numeric_comparison_operators(ce_o_material: MaterialSpec) -> None:
    """至少覆盖 ``>`` 与 ``<=``：方向反了必须在反例上失败。"""
    assert when_matches({"num_sites": ">1"}, ce_o_material) is True
    assert when_matches({"num_sites": "<=1"}, ce_o_material) is False
    assert when_matches({"band_gap_ev": ">3.0"}, ce_o_material) is True
    assert when_matches({"band_gap_ev": "<=3.0"}, ce_o_material) is False


def test_numeric_none_is_not_a_match(ce_o_material: MaterialSpec) -> None:
    """``charge_state`` 未声明（None）时数值条件恒不满足，哪怕写 ``!=0``。"""
    assert ce_o_material.charge_state is None
    assert when_matches({"charge_state": "!=0"}, ce_o_material) is False
    assert _condition_matches("charge_state", "!=0", ce_o_material) == (False, None)
    # 显式声明后按数值比较
    charged = ce_o_material.model_copy(update={"charge_state": 2})
    assert when_matches({"charge_state": ">0"}, charged) is True
    assert when_matches({"charge_state_declared": True}, charged) is True


def test_undeclared_enum_property_is_not_a_match(si_material: MaterialSpec) -> None:
    """``metallicity`` 未声明（None）→ 枚举条件不满足（旧 when 侧也如此）。"""
    assert si_material.metallicity is None
    assert when_matches({"metallicity": "metal"}, si_material) is False
    assert _condition_matches("metallicity", "metal", si_material) == (False, None)


# ---------------------------------------------------------------------------
# 公开路径接线：RecipeRegistry 的 applicability.conditions 真的走同一实现
# ---------------------------------------------------------------------------


def _write_condition_probe(tmp_path: Path) -> RecipeRegistry:
    """写一个只用共享条件键的配方：命中/排除都靠 ``match_material_field``。"""
    builtin = tmp_path / "builtin"
    builtin.mkdir()
    document = {
        "id": "condition_probe",
        "version": "1.0.0",
        "calculation_type": "structure_optimization",
        "provides": ["total_energy"],
        "applicability": {
            "conditions": {
                "contains_element": "Ce",
                "element:Ce": ">=0.25",
                "min_sites": ">=2",
            }
        },
        "engines": {"vasp": {"steps": [{"name": "scf"}]}},
    }
    (builtin / "condition_probe.yaml").write_text(
        yaml.safe_dump(document, allow_unicode=True), encoding="utf-8"
    )
    return RecipeRegistry(builtin_dir=builtin)


def test_registry_conditions_hit_through_public_path(
    tmp_path: Path, ce_o_material: MaterialSpec
) -> None:
    """修复前 ``contains_element``/``min_sites`` 会让配方"能加载但永远选不中"。"""
    registry = _write_condition_probe(tmp_path)
    recipe = registry.get("condition_probe")
    reasons = registry.explain_exclusion(recipe, ce_o_material)
    assert [r for r in reasons if r["rule"] == "condition_not_met"] == []
    assert "condition_probe" in [hit.id for hit in registry.candidates_for(ce_o_material)]


def test_registry_conditions_miss_is_explained_with_actual(
    tmp_path: Path, si_material: MaterialSpec
) -> None:
    """反例：Si 不含 Ce，必须逐条给出排除原因（实际值来自同一实现）。"""
    registry = _write_condition_probe(tmp_path)
    recipe = registry.get("condition_probe")
    condition_reasons = {
        reason["field"]: reason
        for reason in registry.explain_exclusion(recipe, si_material)
        if reason["rule"] == "condition_not_met"
    }
    assert "applicability.conditions.contains_element" in condition_reasons
    assert "applicability.conditions.element:Ce" in condition_reasons
    # min_sites >= 2 对 Si2 成立，不应出现在排除里
    assert "applicability.conditions.min_sites" not in condition_reasons
    assert condition_reasons["applicability.conditions.contains_element"]["actual"] == []


# ---------------------------------------------------------------------------
# V-2 ④：validator 里的 TypeError 不再被包装成"字段问题"
# ---------------------------------------------------------------------------


def test_recipe_validator_type_error_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    """旧代码 ``except Exception`` 会把 TypeError 包装成 RecipeValidationError。"""
    from assayer.registry import schema

    def _bug(*_args: object, **_kwargs: object) -> None:
        raise TypeError("模拟 validator 里的真代码 bug")

    monkeypatch.setattr(schema, "_check_condition_map", _bug)
    document = {
        "id": "toy",
        "version": "1.0.0",
        "calculation_type": "structure_optimization",
        "provides": ["total_energy"],
        "modifiers": [{"when": {"contains_f": True}, "set": {"ENCUT": 500}}],
        "engines": {"vasp": {"steps": [{"name": "scf"}]}},
    }
    with pytest.raises(TypeError, match="真代码 bug"):
        validate_recipe_document(document)


def test_workflow_validator_type_error_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    """工作流侧同理：validator 漏出的 TypeError 必须照常上抛。"""
    from assayer.registry import workflow

    def _bug(_expression: str) -> tuple[str, float]:
        raise TypeError("模拟 validator 里的真代码 bug")

    monkeypatch.setattr(workflow, "parse_comparison", _bug)
    document = {
        "schema": "assayer.workflow/1",
        "id": "toy",
        "version": "1.0.0",
        "stages": [
            {
                "id": "coarse",
                "calculations": [{"type": "structure_optimization"}],
                "screen": {"band_gap_ev": ">=0.5"},
            }
        ],
    }
    with pytest.raises(TypeError, match="真代码 bug"):
        validate_workflow_document(document)


def test_pydantic_field_errors_still_aggregated() -> None:
    """收窄捕获后，真正的字段错误仍逐条汇总成 RecipeValidationError（行为不退化）。"""
    document = {
        "id": "toy",
        "version": "1.0.0",
        "calculation_type": "structure_optimization",
        "provides": ["total_energy"],
        "engines": {"vasp": {"steps": [{"name": "scf", "kpoints": {"scheme": "wishful"}}]}},
    }
    document["calculation_type"] = "magic"
    with pytest.raises(RecipeValidationError) as excinfo:
        validate_recipe_document(document)
    assert len(excinfo.value.errors) >= 2
    assert any("calculation_type" in error for error in excinfo.value.errors)
    assert any("kpoints" in error for error in excinfo.value.errors)


def test_workflow_field_error_message_keeps_reason() -> None:
    """收窄捕获后，工作流字段错误消息仍带字段位置与理由（不是 pydantic 首行）。"""
    document = {
        "schema": "assayer.workflow/1",
        "id": "toy",
        "version": "1.0.0",
        "stages": [
            {"id": "a", "calculations": [{"type": "structure_optimization"}]},
            {"id": "a", "calculations": [{"type": "structure_optimization"}]},
        ],
    }
    with pytest.raises(WorkflowValidationError) as excinfo:
        validate_workflow_document(document)
    assert "阶段 id 重复" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 补充（主代理收尾）：is_* 派生布尔字段真的接线；数值列表在加载期拒绝
# ---------------------------------------------------------------------------


def test_metallicity_derived_boolean_fields(ce_o_material: MaterialSpec) -> None:
    """``is_metal`` / ``is_insulator`` / ``is_semiconductor`` 由 metallicity 派生。

    这三个键一直在 schema 的布尔字段表里（配方能加载），但两个旧判定实现都不认识
    → 永远不匹配。统一实现必须真正接线，否则仍是"加载通过、永远选不中"。
    """
    assert ce_o_material.metallicity is Metallicity.INSULATOR
    assert when_matches({"is_insulator": True}, ce_o_material) is True
    assert when_matches({"is_metal": False}, ce_o_material) is True
    assert when_matches({"is_metal": True}, ce_o_material) is False
    assert _condition_matches("is_insulator", True, ce_o_material) == (True, "insulator")

    metal = ce_o_material.model_copy(update={"metallicity": Metallicity.METAL})
    assert when_matches({"is_metal": True}, metal) is True
    assert when_matches({"is_insulator": False}, metal) is True


def test_metallicity_unknown_never_matches_is_flags(si_material: MaterialSpec) -> None:
    """金属性未知时 ``is_metal: false`` **不能**匹配——未知不是"不是金属"。"""
    assert si_material.metallicity is None
    assert when_matches({"is_metal": False}, si_material) is False
    assert _condition_matches("is_metal", False, si_material) == (False, None)


def test_numeric_condition_list_must_be_numbers() -> None:
    """数值字段的列表值含字符串 → **加载期**拒绝，别留到选择时 float() 崩。"""
    document = {
        "id": "toy",
        "version": "1.0.0",
        "calculation_type": "structure_optimization",
        "provides": ["total_energy"],
        "engines": {"vasp": {"steps": [{"name": "scf"}]}},
        "applicability": {"conditions": {"num_sites": ["4", "8"]}},
    }
    with pytest.raises(RecipeValidationError) as excinfo:
        validate_recipe_document(document)
    assert "必须全是数字" in str(excinfo.value.errors)


def test_numeric_condition_list_of_numbers_still_accepted() -> None:
    document = {
        "id": "toy",
        "version": "1.0.0",
        "calculation_type": "structure_optimization",
        "provides": ["total_energy"],
        "engines": {"vasp": {"steps": [{"name": "scf"}]}},
        "applicability": {"conditions": {"num_sites": [4, 8]}},
    }
    recipe = validate_recipe_document(document)
    assert recipe.applicability.conditions["num_sites"] == [4, 8]


def test_min_max_sites_bare_number_has_direction(ce_o_material: MaterialSpec) -> None:
    """``min_sites: 2`` = 至少 2 个位点（≥），``max_sites: 2`` = 至多 2 个（≤）。

    裸数字曾走通用数值比较（==）：字段名说 "min_"，却只匹配"恰好 2 个位点"，
    16 位点超胞静默不命中（2026-12-13 独立复核抓出）。
    """
    assert ce_o_material.num_sites == 2
    assert when_matches({"min_sites": 2}, ce_o_material) is True
    assert when_matches({"max_sites": 2}, ce_o_material) is True

    big = ce_o_material.model_copy(update={"structure": ce_o_material.structure * [2, 2, 2]})
    assert big.num_sites == 16
    assert when_matches({"min_sites": 2}, big) is True
    assert when_matches({"max_sites": 2}, big) is False
    assert _condition_matches("min_sites", 2, big) == (True, 16)
    # 比较表达式写法不受影响
    assert when_matches({"min_sites": ">=3"}, big) is True
    assert when_matches({"max_sites": "<=8"}, big) is False
