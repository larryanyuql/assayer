"""vdW 的两条配方（P3-10）：``vdw_structure`` v1.0.0 与 ``heterostructure`` v1.0.0。

不看 YAML 文本，走注册表与引擎渲染，钉住几个**错了不会报错**的地方：

* ``IVDW`` 的编号（11 = 零阻尼、12 = BJ、13 = D4）——写反了照样跑完，层间距偏
  0.05–0.1 Å；
* 异质结的 ``ISIF`` 必须是 2：``ISIF=3`` 会让面内应变自己跑掉，拼接时的共格匹配
  随之失效；
* 二维修饰符必须把真空层与"冻结晶胞"一起给（只给真空不改 ISIF，c 会被力拉回去）；
* 指纹键必须含色散参数：换方案而指纹不变，缓存就会把 A 方案的层间距当 B 方案的。
"""

from __future__ import annotations

from assayer.engines.vasp.incar import INCAR_TAGS
from assayer.registry.registry import default_registry


def _recipe(recipe_id: str):
    return next(item for item in default_registry().all() if item.id == recipe_id)


def _step(recipe_id: str, name: str):
    steps = _recipe(recipe_id).engines["vasp"].steps
    return next(step for step in steps if step.name == name)


# --------------------------------------------------------------------------- 存在性


def test_both_vdw_recipes_are_registered() -> None:
    ids = [recipe.id for recipe in default_registry().all()]
    assert "vdw_structure" in ids
    assert "heterostructure" in ids


def test_vdw_structure_recipe_metadata() -> None:
    recipe = _recipe("vdw_structure")
    assert recipe.version == "1.0.0"
    assert recipe.calculation_type == "vdw"
    assert "interlayer_spacing" in recipe.provides
    assert "binding_energy" in recipe.provides
    assert recipe.applicability.conditions.get("vdw_dominated") is True
    names = [step.name for step in recipe.engines["vasp"].steps]
    assert names == ["relax", "static"]


def test_heterostructure_recipe_metadata() -> None:
    recipe = _recipe("heterostructure")
    assert recipe.version == "1.0.0"
    assert recipe.calculation_type == "vdw"
    assert "interlayer_spacing" in recipe.provides
    names = [step.name for step in recipe.engines["vasp"].steps]
    assert names == ["relax_bilayer", "static"]


# --------------------------------------------------------------------------- 色散设置


def test_vdw_structure_relaxes_the_cell_with_d3_bj() -> None:
    step = _step("vdw_structure", "relax")
    assert step.incar["ISIF"] == 3
    assert step.incar["IVDW"] == 12  # BJ；11 是零阻尼
    assert "LUSE_VDW" not in step.incar  # 两条路不能同时开


def test_static_step_inherits_the_dispersion_scheme() -> None:
    """静态步换方案会让结合能里混进方法差：两步的 IVDW 必须一致。"""
    relax = _step("vdw_structure", "relax")
    static = _step("vdw_structure", "static")
    assert relax.incar["IVDW"] == static.incar["IVDW"]
    assert static.incar["NSW"] == 0
    assert static.restart_from.get("poscar") == "CONTCAR"


def test_heterostructure_freezes_the_in_plane_cell() -> None:
    step = _step("heterostructure", "relax_bilayer")
    assert step.incar["ISIF"] == 2
    assert step.incar["IVDW"] == 12
    assert step.incar["NSW"] >= 100


def test_fingerprint_keys_carry_the_dispersion_parameters() -> None:
    for recipe_id in ("vdw_structure", "heterostructure"):
        keys = _recipe(recipe_id).engines["vasp"].fingerprint_keys
        assert "IVDW" in keys
        assert "LUSE_VDW" in keys


def test_all_vdw_incar_tags_are_whitelisted() -> None:
    """配方里写的每个标签都必须在 INCAR 白名单里，否则渲染期才炸。"""
    for recipe_id in ("vdw_structure", "heterostructure"):
        for step in _recipe(recipe_id).engines["vasp"].steps:
            for name in step.incar:
                if name in {"encut", "ncore", "ismear", "sigma", "lda_u", "ldauu", "ldaul"}:
                    continue
                assert name.upper() in INCAR_TAGS, f"{recipe_id}/{step.name}: {name}"


# --------------------------------------------------------------------------- 二维修饰符


def test_two_dimensional_modifier_adds_vacuum_and_freezes_the_cell() -> None:
    recipe = _recipe("vdw_structure")
    modifiers = [item for item in recipe.modifiers if item.when.get("dimensionality") == "2D"]
    assert modifiers, "二维修饰符缺失"
    payload = modifiers[0].set
    assert payload["vacuum_thickness"] >= 15.0
    assert payload["relax_cell"] is False


def test_validation_declares_the_dispersion_consistency_check() -> None:
    for recipe_id in ("vdw_structure", "heterostructure"):
        checks = {item.check: item for item in _recipe(recipe_id).validation}
        assert "vdw_scheme_consistent" in checks
        assert checks["vdw_scheme_consistent"].severity == "error"


def test_heterostructure_declares_the_isif_guard() -> None:
    checks = {item.check: item for item in _recipe("heterostructure").validation}
    assert "isif_frozen_in_plane" in checks


# --------------------------------------------------------------------------- 选择器可见性


def test_dispersion_modifier_is_visible_to_the_selector() -> None:
    """``dispersion`` 是选择器认的语义参数：只写 INCAR 标签 ``IVDW`` 会被判成"没启用色散"。

    实测：缺这条修饰符时 ``method_fitness`` 被压到 0.25（置信度 0.65 < 0.72），
    每次都要 ``--select``。
    """
    for recipe_id in ("vdw_structure", "heterostructure"):
        modifiers = [item for item in _recipe(recipe_id).modifiers if "dispersion" in item.set]
        assert modifiers, f"{recipe_id} 缺 dispersion 修饰符"
        assert modifiers[0].set["dispersion"] == "D3BJ"


def test_dispersion_semantic_maps_to_ivdw_12() -> None:
    """``D3BJ`` → ``IVDW=12`` 的映射必须与 P3-10 量出来的编号一致（11 是零阻尼）。"""
    from assayer.engines.vasp.adapter import VaspAdapter

    adapter = VaspAdapter.__new__(VaspAdapter)
    assert adapter._resolve_dispersion({"dispersion": "D3BJ"})["IVDW"] == 12
    assert adapter._resolve_dispersion({"dispersion": "D3"})["IVDW"] == 11
    assert adapter._resolve_dispersion({"dispersion": "D4"})["IVDW"] == 13


def test_vdw_conditions_are_matched_by_the_registry() -> None:
    """``applicability.conditions.vdw_dominated`` 必须真的能被注册表判定（不是 unknown_field）。"""
    from pathlib import Path

    from assayer.models.material import MaterialSpec
    from assayer.registry.registry import default_registry

    fixture = Path(__file__).resolve().parent / "fixtures" / "structures" / "graphite_AB.POSCAR"
    registry = default_registry()
    recipe = _recipe("vdw_structure")

    vdw_material = MaterialSpec.from_poscar(str(fixture), vdw_dominated=True)
    assert registry.explain_exclusion(recipe, vdw_material) == []

    plain = MaterialSpec.from_poscar(str(fixture))
    reasons = registry.explain_exclusion(recipe, plain)
    assert reasons, "非 vdW 材料不该被这条配方接受"
    assert all("unknown_field" not in str(reason) for reason in reasons)


def test_tmd_heterostructure_example_is_selectable() -> None:
    """示例请求要能真的走到 plan（2D 双层会 ties 两条配方，所以示例用 --select）。"""
    from pathlib import Path

    from assayer.models.material import MaterialSpec
    from assayer.registry.registry import default_registry

    fixture = Path(__file__).resolve().parent / "fixtures" / "structures" / "grhbn_bilayer.POSCAR"
    material = MaterialSpec.from_poscar(str(fixture), dimensionality="2D", vdw_dominated=True)
    registry = default_registry()
    accepted = [
        recipe.id
        for recipe in registry.all()
        if recipe.calculation_type == "vdw"
        and not registry.explain_exclusion(recipe, material, engine="vasp")
    ]
    assert "heterostructure" in accepted
    assert "vdw_structure" in accepted
