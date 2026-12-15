"""输运配方（P3-07）：``effective_mass`` v2.0.0 的三维 patch 与 ``boltztrap`` 的全网格。

验收标准是"``effective_mass``/``boltztrap`` 配方｜有效质量拟合输入；迁移率/电导率输出"，
所以这里不看 YAML 文本，而是走引擎渲染，钉住三个**错了不会报错**的数：

* patch 的**中心**：``center_point: X`` + ``center_fraction: 0.85`` 必须真的落在 0.85 Γ→X
  （渲染成 Γ 点上的球也能跑完，但算出来的是 Γ 点的曲率，不是 Δ 谷的）；
* patch 的**点数**：三维二次型至少要 12 个点，Si 的 0.06 Å⁻¹/0.02 Å⁻¹ 是 123 个；
* ``ISYM = -1``：``ISYM=0`` 仍会做时间反演约化（16³ → 2052 点），速度的差分邻居就没了。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from assayer.engines.vasp.adapter import VaspAdapter
from assayer.engines.vasp.incar import INCAR_TAGS
from assayer.engines.vasp.kpoints import KpointsValidationError, render_kpoints
from assayer.models.material import MaterialSpec, Metallicity
from assayer.registry.registry import default_registry

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SI2 = FIXTURES / "structures" / "Si2.POSCAR"


def _si() -> MaterialSpec:
    return MaterialSpec.from_poscar(str(SI2), metallicity=Metallicity.SEMICONDUCTOR)


def _recipe(recipe_id: str):
    return next(item for item in default_registry().all() if item.id == recipe_id)


def _patch_step():
    steps = _recipe("effective_mass").engines["vasp"].steps
    return next(step for step in steps if step.name == "band_patch")


def _mesh_step():
    return _recipe("boltztrap").engines["vasp"].steps[-1]


# --------------------------------------------------------------------------- patch


def test_effective_mass_recipe_has_three_steps_with_patch() -> None:
    recipe = _recipe("effective_mass")
    assert recipe.version == "2.0.0"
    names = [step.name for step in recipe.engines["vasp"].steps]
    assert names == ["scf_dense", "band_fine", "band_patch"]


def test_patch_kpoints_are_a_3d_ball_at_the_delta_valley() -> None:
    step = _patch_step()
    assert step.kpoints["scheme"] == "patch"
    rendered = render_kpoints(dict(step.kpoints), _si(), title="patch")
    lines = rendered.text.splitlines()
    count = int(lines[1])
    assert count == 123, "0.06 Å⁻¹ / 0.02 Å⁻¹ 的球 = 123 个 k 点（Si 的 Δ 谷实测值）"
    assert lines[2] == "Reciprocal", "分数坐标（不是 Cartesian）"
    assert rendered.diagnostics[0].context["center_cartesian"] == pytest.approx(
        [0.0, 0.9836, 0.0], abs=1e-3
    ), "中心必须在 0.85 Γ→X（0.984 1/Å），不是 Γ"
    # 每个点都是四列（kx ky kz 权重）
    for line in lines[3:]:
        assert len(line.split()) == 4


def test_patch_center_rejects_unknown_label() -> None:
    with pytest.raises(KpointsValidationError, match="高对称点"):
        render_kpoints(
            {"scheme": "patch", "center_point": "Q9", "radius": 0.06, "spacing": 0.02}, _si()
        )


def test_patch_rejects_radius_smaller_than_spacing() -> None:
    with pytest.raises(KpointsValidationError, match="spacing"):
        render_kpoints(
            {"scheme": "patch", "center_point": "X", "radius": 0.01, "spacing": 0.02}, _si()
        )


def test_patch_rejects_too_few_points() -> None:
    with pytest.raises(KpointsValidationError, match="12"):
        render_kpoints(
            {"scheme": "patch", "center_point": [0.4, 0.0, 0.4], "radius": 0.02, "spacing": 0.02},
            _si(),
        )


def test_patch_radius_is_cartesian_not_fractional() -> None:
    """半径按笛卡尔距离卡：非正交晶格里分数坐标的"球"点数会明显不同。"""
    rendered = render_kpoints(
        {
            "scheme": "patch",
            "center_point": "X",
            "center_fraction": 0.85,
            "radius": 0.06,
            "spacing": 0.02,
        },
        _si(),
    )
    points = [
        [float(value) for value in line.split()[:3]] for line in rendered.text.splitlines()[3:]
    ]
    structure = _si().structure
    basis = structure.lattice.reciprocal_lattice.matrix
    cartesian = [
        [sum(point[i] * basis[i][j] for i in range(3)) for j in range(3)] for point in points
    ]
    center = rendered.diagnostics[0].context["center_cartesian"]
    distances = [
        sum((value - center[index]) ** 2 for index, value in enumerate(point)) ** 0.5
        for point in cartesian
    ]
    assert max(distances) <= 0.06 + 1e-6
    # 分数坐标上的等距球会给出不同的点数：这里钉住"按笛卡尔卡"的结果
    fractional_distances = [
        sum((value - center[index]) ** 2 for index, value in enumerate(point)) ** 0.5
        for point in points
    ]
    assert max(fractional_distances) > 0.18, "分数坐标的球半径与笛卡尔差 3 倍以上"


# --------------------------------------------------------------------------- 全网格


def test_boltztrap_recipe_renders_full_grid_with_isym_minus_one() -> None:
    step = _mesh_step()
    assert step.name == "transport_mesh"
    parameters = VaspAdapter().resolve_parameters(dict(step.incar), _si())
    incar_only = {key: value for key, value in parameters.items() if key.upper() in INCAR_TAGS}
    assert incar_only["ISYM"] == -1, "ISYM=0 会做时间反演约化，差分邻居缺失"
    assert incar_only["ICHARG"] == 11, "非自洽（固定电荷密度）"
    kpoints = render_kpoints(dict(step.kpoints), _si(), title="mesh")
    grid = kpoints.grid
    assert grid is not None
    assert grid == (24, 24, 24), f"密度 75 Å⁻¹ 在 Si2 上应给 24³，实际 {grid}"
    assert grid[0] * grid[1] * grid[2] == 13824


def test_boltztrap_recipe_provides_transport_quantities() -> None:
    recipe = _recipe("boltztrap")
    assert recipe.calculation_type == "transport"
    for item in ("conductivity", "seebeck_coefficient", "mobility", "carrier_density"):
        assert item in recipe.provides
    assert recipe.version == "1.0.0"


def test_boltztrap_metal_modifier_uses_tetrahedron_smearing() -> None:
    """金属 + 全网格：ISMEAR=-5（四面体法），否则费米能不准。"""
    recipe = _recipe("boltztrap")
    metal = next(
        modifier for modifier in recipe.modifiers if modifier.when.get("metallicity") == "metal"
    )
    assert metal.set["ismear"] == -5
