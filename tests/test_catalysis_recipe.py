"""催化/反应的配方（P3-08）：``adsorption`` v2.0.0 与 ``neb`` v1.0.0。

验收标准是"``adsorption``/``neb`` 配方｜吸附能/NEB 过渡态输出"，所以这里不看 YAML
文本，而是走引擎渲染，钉住几个**错了不会报错**的地方：

* NEB 的开关必须是**原生** ``IMAGES``/``SPRING``（VASP 6.5.0 的 chain.F），而
  ``IBRION=3 + POTIM`` 是原生 NEB 的标准组合——旧配方写的 ``IOPT=7``（VTST 的 LBFGS）
  在这份二进制上根本没有对应实现；
* ``ISYM = 0``：镜像路径破坏对称性，开对称化会把力的方向信息抹掉；
* 吸附能的三项必须同 EDIFF：静态步用 1e-6、弛豫步用 1e-5，两组之间不能混。
"""

from __future__ import annotations

from pathlib import Path

from assayer.engines.vasp.adapter import VaspAdapter
from assayer.engines.vasp.incar import INCAR_TAGS, NON_INCAR_KEYS
from assayer.models.material import MaterialSpec
from assayer.registry.registry import default_registry

FIXTURES = Path(__file__).resolve().parent / "fixtures"
AL111_O = FIXTURES / "catalysis" / "adsorption" / "al111_o_fcc" / "POSCAR"


def _recipe(recipe_id: str):
    return next(item for item in default_registry().all() if item.id == recipe_id)


def _step(recipe_id: str, name: str):
    steps = _recipe(recipe_id).engines["vasp"].steps
    return next(step for step in steps if step.name == name)


def _material() -> MaterialSpec:
    return MaterialSpec.from_poscar(str(AL111_O), dimensionality="2D")


# --------------------------------------------------------------------------- 配方骨架


def test_recipes_split_from_the_old_combined_one() -> None:
    """旧的一条 `adsorption_neb` 拆成两条：吸附能是后处理，NEB 是路径搜索。"""
    registry = default_registry()
    ids = [recipe.id for recipe in registry.all()]
    assert "adsorption" in ids and "neb" in ids
    assert "adsorption_neb" not in ids


def test_adsorption_recipe_steps() -> None:
    recipe = _recipe("adsorption")
    assert recipe.version == "2.0.0"
    assert recipe.calculation_type == "catalysis"
    names = [step.name for step in recipe.engines["vasp"].steps]
    assert names == ["relax_slab", "static_slab", "relax_adsorbate", "static_ads"]


def test_neb_recipe_steps() -> None:
    recipe = _recipe("neb")
    assert recipe.version == "1.0.0"
    names = [step.name for step in recipe.engines["vasp"].steps]
    assert names == ["relax_initial", "relax_final", "neb_band"]


def test_every_incar_key_is_whitelisted_or_semantic() -> None:
    """配方里出现的键必须要么是 INCAR 白名单标签，要么是 planner 消费的语义参数。

    这条是"静默忽略"的防线：未识别的标签 VASP 不报错，只是当你没写。
    """
    for recipe_id in ("adsorption", "neb"):
        for step in _recipe(recipe_id).engines["vasp"].steps:
            for key in step.incar:
                upper = key.upper()
                assert upper in INCAR_TAGS or key in NON_INCAR_KEYS, (
                    f"{recipe_id}.{step.name}: {key}"
                )


# --------------------------------------------------------------------------- NEB


def test_neb_band_uses_native_images_and_spring() -> None:
    step = _step("neb", "neb_band")
    parameters = VaspAdapter().resolve_parameters(dict(step.incar), _material())
    incar = {key: value for key, value in parameters.items() if key.upper() in INCAR_TAGS}
    assert incar["IMAGES"] == 4, "原生 NEB 的镜像数"
    assert incar["SPRING"] == -5, "负值 = 经典 NEB 切向投影（0 会变成 hyper-NEB）"
    assert "IOPT" not in incar, "IOPT=7 是 VTST 的 LBFGS，这份二进制里没有对应实现"
    assert "LCLIMB" not in incar, "LCLIMB 是 VTST 的爬坡像，会被静默忽略"
    assert incar["IBRION"] == 3 and incar["POTIM"] > 0
    assert incar["ISYM"] == 0, "镜像路径破坏对称性，开对称化会抹掉力的方向信息"


def test_neb_band_does_not_rely_on_ediffg_for_convergence() -> None:
    """IBRION=3 的 NEB 不印收敛标记、不吃 EDIFFG——收敛只能事后按力判。"""
    step = _step("neb", "neb_band")
    assert "EDIFFG" not in step.incar
    checks = {check.check for check in _recipe("neb").validation}
    assert "neb_forces_below" in checks
    assert "neb_barrier_image_convergence" in checks


def test_neb_endpoints_use_identical_settings() -> None:
    initial = _step("neb", "relax_initial").incar
    final = _step("neb", "relax_final").incar
    for key in ("ENCUT", "EDIFF", "ISIF", "IVDW", "ISMEAR", "SIGMA"):
        assert initial.get(key) == final.get(key), f"两个端点的 {key} 必须一致"


# --------------------------------------------------------------------------- 吸附能


def test_adsorption_static_steps_share_one_ediif() -> None:
    """板层与吸附构型的静态单点必须同 EDIFF，否则吸附能里混着 SCF 噪声。"""
    static_slab = _step("adsorption", "static_slab").incar
    static_ads = _step("adsorption", "static_ads").incar
    assert static_slab["EDIFF"] == static_ads["EDIFF"] == 1.0e-6
    assert static_slab["IBRION"] == static_ads["IBRION"] == -1


def test_adsorption_relaxation_steps_share_one_ediif() -> None:
    relax_slab = _step("adsorption", "relax_slab").incar
    relax_ads = _step("adsorption", "relax_adsorbate").incar
    assert relax_slab["EDIFF"] == relax_ads["EDIFF"] == 1.0e-5
    assert relax_slab["EDIFFG"] == relax_ads["EDIFFG"] == -0.02


def test_adsorption_turns_on_dispersion_everywhere() -> None:
    """吸附能必须带色散校正（PBE 会低估 0.2–0.5 eV），四个步骤一个都不能漏。"""
    for step in _recipe("adsorption").engines["vasp"].steps:
        assert step.incar["IVDW"] == 11, f"{step.name} 没有开 D3(BJ)"


def test_adsorption_declares_the_energy_gate() -> None:
    checks = {check.check for check in _recipe("adsorption").validation}
    assert "ionic_converged" in checks
    assert "adsorption_energy_negative" in checks


def test_metal_slab_uses_methfessel_paxton() -> None:
    """金属板层：ISMEAR=1（-5 的四面体法在只有一个 k 方向的板层上会给出很差的 E_F）。"""
    _ = _material()  # 只为确认夹具能被 MaterialSpec 读出来
    for recipe_id in ("adsorption", "neb"):
        recipe = _recipe(recipe_id)
        modifiers = [m for m in recipe.modifiers if m.when.get("metallicity") == "metal"]
        assert modifiers, f"{recipe_id} 缺金属的展宽修正"
        assert modifiers[0].set["ismear"] == 1


def test_slab_models_get_vacuum_and_dipole_correction() -> None:
    recipe = _recipe("adsorption")
    modifiers = [m for m in recipe.modifiers if m.when.get("dimensionality") == "2D"]
    assert modifiers
    assert modifiers[0].set["dipole_correction"] is True
    assert modifiers[0].set["vacuum_thickness"] >= 15.0
