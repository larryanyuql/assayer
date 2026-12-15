"""P1 模型契约：M-2 磁各向异性可比性、M-3 死策略字段、M-6 真空取样窗语义。

三个缺陷的共同点是"模型承诺与行为不一致、且失败是静默的"：

* **M-2**：``MagneticAnisotropy.comparable`` 在网格对不上时回退成"全部方向"，
  跨 6/10 网格的总能相减出假 MAE（``reference_mesh_points`` 的字段说明自己
  警告过这种数无意义）。
* **M-3**：``CalcPolicy.allow_relax``/``max_cost_core_hours`` 全仓无读取方
  （用户以为收紧了配额/禁止弛豫，实际 no-op）；``extra`` 是设计文档没有、
  也无读取方的死字段。
* **M-6**：``VacuumGap.half_low_ev``/``half_high_ev`` 实为"真空中央 ≤4 Å 取样窗
  的前后两半"，旧注释却称"一侧的真空能级"；有宏观台阶时会被当成两侧能级。

这里只钉**模型/规划期契约**（M-6 不改 ``analysis/surface.py`` 的算法——那是 A-10）。
"""

from __future__ import annotations

import pytest
import yaml
from pydantic import ValidationError

from assayer.analysis.magnetism import anisotropy
from assayer.analysis.surface import vacuum_level
from assayer.cli.context import build_context
from assayer.config import BUILTIN_PLATFORMS_DIR
from assayer.models.calc import CalcPolicy, CalcSpec, Request
from assayer.models.magnetism import AnisotropyDirection, MagneticAnisotropy
from assayer.models.material import MaterialSpec
from assayer.models.plan import Severity
from assayer.models.platform import PlatformSpec
from assayer.models.surface import VacuumGap
from assayer.planner.plan import Planner, relaxation_declarations
from assayer.registry.registry import RecipeRegistry


@pytest.fixture
def context():
    return build_context(project_dir=None, platform="local")


@pytest.fixture
def material(si_poscar) -> MaterialSpec:
    return MaterialSpec.from_poscar(str(si_poscar))


def _plan(context, material: MaterialSpec, calc: CalcSpec, *, platform=None):
    request = Request(material=material, calculations=[calc], platform="local")
    return Planner(
        context.registry,
        platform or context.platform("local"),
        context.engine("vasp", platform="local"),
        scoring=context.scoring,
    ).plan(request)


# ---------------------------------------------------------------------------
# M-2：不同 k 网格的总能不可比 —— 匹配不到就拒绝，绝不回退成全部方向
# ---------------------------------------------------------------------------


def _direction(label: str, axis: tuple[float, float, float], energy: float):
    return AnisotropyDirection(label=label, axis=axis, energy_ev=energy)


def test_comparable_refuses_directions_from_another_mesh():
    """reference_mesh_points=12 但只登记了 6/10 网格 → 必须抛错（不得静默回退）。"""
    model = MagneticAnisotropy(
        natoms=2,
        directions=[
            _direction("z6", (0.0, 0.0, 1.0), -10.0),
            _direction("x6", (1.0, 0.0, 0.0), -9.99),
            _direction("z10", (0.0, 0.0, 1.0), -10.02),
            _direction("x10", (1.0, 0.0, 0.0), -10.01),
        ],
        mesh_points={"z6": 6, "x6": 6, "z10": 10, "x10": 10},
        reference_mesh_points=12,
    )
    with pytest.raises(ValueError, match="reference_mesh_points"):
        _ = model.comparable
    with pytest.raises(ValueError):
        _ = model.easy
    with pytest.raises(ValueError):
        _ = model.mae_mev_per_atom


def test_comparable_selects_only_the_reference_mesh_group():
    """网格一致时只取参考网格那一组；MAE 不得混入另一套网格的总能。"""
    model = MagneticAnisotropy(
        natoms=2,
        directions=[
            # 6 网格：z 比 x 低 90 μeV/cell（若混算会误导 easy/hard）
            _direction("z6", (0.0, 0.0, 1.0), -10.0),
            _direction("x6", (1.0, 0.0, 0.0), -9.99991),
            # 10 网格：整体平移 -20 meV，z 比 x 低 20 μeV/cell
            _direction("z10", (0.0, 0.0, 1.0), -10.02),
            _direction("x10", (1.0, 0.0, 0.0), -10.01998),
        ],
        mesh_points={"z6": 6, "x6": 6, "z10": 10, "x10": 10},
        reference_mesh_points=10,
    )
    assert [item.label for item in model.comparable] == ["z10", "x10"]
    assert model.easy.label == "z10"
    assert model.hard.label == "x10"
    # 20 μeV/cell ÷ 2 atoms = 0.01 meV/atom（若混入 6 网格会得到 ~0.05）
    assert model.mae_mev_per_atom == pytest.approx(0.01, abs=1e-6)


def test_comparable_without_mesh_information_returns_all_directions():
    """没给网格信息 = 单网格常规情形，按全部可比处理（旧行为保留）。"""
    model = MagneticAnisotropy(
        natoms=1,
        directions=[
            _direction("z", (0.0, 0.0, 1.0), -10.0),
            _direction("x", (1.0, 0.0, 0.0), -9.999),
        ],
    )
    assert [item.label for item in model.comparable] == ["z", "x"]
    assert model.easy.label == "z"
    # 0.001 eV/cell ÷ 1 atom = 1.0 meV/atom
    assert model.mae_mev_per_atom == pytest.approx(1.0, abs=1e-9)


def test_comparable_refuses_mixed_meshes_without_a_reference():
    """有网格信息、多套网格、但没给 reference → 必须拒绝（复核必修 2）。

    ``anisotropy(..., meshes=...)`` 是 CLI 的真实构造路径：各方向 NKPTS 不同、
    又没有一组凑够两个各向异性方向时 ``reference_mesh_points`` 会是 ``None``；
    旧实现此时 ``return self.directions``，跨 6/10 网格相减出假 MAE。
    """
    directions = [
        AnisotropyDirection(label="z6", axis=(0.0, 0.0, 1.0), energy_ev=-10.0),
        AnisotropyDirection(label="x10", axis=(1.0, 0.0, 0.0), energy_ev=-9.999),
    ]
    model = anisotropy(directions, natoms=1, meshes={"z6": 6, "x10": 10})
    assert model.reference_mesh_points is None
    with pytest.raises(ValueError, match="没有可判定的参考网格"):
        _ = model.comparable
    with pytest.raises(ValueError):
        _ = model.mae_mev_per_atom


def test_comparable_accepts_single_mesh_even_without_explicit_reference():
    """所有方向登记到**同一套**网格：没有 reference 也全体可比（不是静默回退）。"""
    model = MagneticAnisotropy(
        natoms=1,
        directions=[
            _direction("z", (0.0, 0.0, 1.0), -10.0),
            _direction("x", (1.0, 0.0, 0.0), -9.999),
        ],
        mesh_points={"z": 6, "x": 6},
    )
    assert model.reference_mesh_points is None
    assert [item.label for item in model.comparable] == ["z", "x"]
    assert model.mae_mev_per_atom == pytest.approx(1.0, abs=1e-9)


def test_comparable_refuses_partially_registered_meshes():
    """有网格信息但某个方向的 NKPTS 没登记 → 无法证明可比，拒绝。"""
    model = MagneticAnisotropy(
        natoms=1,
        directions=[
            _direction("z", (0.0, 0.0, 1.0), -10.0),
            _direction("x", (1.0, 0.0, 0.0), -9.999),
        ],
        mesh_points={"z": 6},
    )
    with pytest.raises(ValueError, match="未登记"):
        _ = model.comparable


# ---------------------------------------------------------------------------
# M-3a：CalcPolicy.max_cost_core_hours 真正接线（与 cores_total 同级注入）
# ---------------------------------------------------------------------------


def test_policy_cost_limit_is_injected_and_enforced(context, material):
    """policy 上限很小 → 规划期 cost_guard 报 ERROR，并写明生效上限。"""
    plan = _plan(
        context,
        material,
        CalcSpec(
            calculation_type="structure_optimization",
            policy=CalcPolicy(max_cost_core_hours=0.5),
        ),
    )
    assert all(step.resolved_parameters.get("max_cost_core_hours") == 0.5 for step in plan.steps)
    blocking = [
        item
        for item in plan.diagnostics
        if item.code == "cost_guard" and item.severity is Severity.ERROR
    ]
    assert blocking, "用户机时上限必须真正生效（不能静默 no-op）"
    assert any(item.context.get("limit") == 0.5 for item in blocking)


def test_policy_cost_limit_takes_the_smaller_of_platform_and_user(context, material):
    """平台配额更小时取平台值：诊断里的 limit 必须是两者较小者。"""
    document = yaml.safe_load((BUILTIN_PLATFORMS_DIR / "local.yaml").read_text(encoding="utf-8"))
    document["resources"]["max_cost_core_hours"] = 1.0
    platform = PlatformSpec.model_validate(document)

    plan = _plan(
        context,
        material,
        CalcSpec(
            calculation_type="structure_optimization",
            policy=CalcPolicy(max_cost_core_hours=10_000.0),
        ),
        platform=platform,
    )
    blocking = [
        item
        for item in plan.diagnostics
        if item.code == "cost_guard" and item.severity is Severity.ERROR
    ]
    assert blocking
    assert all(item.context.get("limit") == 1.0 for item in blocking)


def test_policy_cost_limit_does_not_leak_into_incar(context, material):
    """机时上限是运维参数：引擎看得到（与 cores_total 同级），但绝不能写进 INCAR。

    回归：``max_cost_core_hours`` 若随参数进入渲染骨架，VASP 的严格标签检查会把它
    当未知 INCAR 标签直接拒绝——用户一设策略，render/submit 就崩。
    """
    from assayer.cli.common import render_step

    plan = _plan(
        context,
        material,
        CalcSpec(
            calculation_type="structure_optimization",
            policy=CalcPolicy(max_cost_core_hours=150.0),
        ),
    )
    step = plan.steps[0]
    assert step.resolved_parameters["max_cost_core_hours"] == 150.0
    assert "max_cost_core_hours" not in step.extra["render_doc"]["parameters"]

    output = render_step(context.engine("vasp", platform="local"), step)
    incar = output.files["INCAR"]
    text = incar.decode("utf-8") if isinstance(incar, bytes) else incar
    assert "MAX_COST" not in text and "max_cost" not in text


# ---------------------------------------------------------------------------
# M-3b：allow_relax=False 在规划期拒绝（直接请求）/ 告警（闭包补齐的前置弛豫）
# ---------------------------------------------------------------------------


def _relax_errors(plan):
    return [
        item
        for item in plan.diagnostics
        if item.code == "allow_relax_disabled" and item.severity is Severity.ERROR
    ]


def test_allow_relax_false_blocks_a_relaxation_request(context, material):
    """structure_optimization 是弛豫配方 → ERROR，且诊断指明是哪一步。"""
    plan = _plan(
        context,
        material,
        CalcSpec(
            calculation_type="structure_optimization",
            policy=CalcPolicy(allow_relax=False),
        ),
    )
    errors = _relax_errors(plan)
    assert errors
    step_ids = {item.context.get("step") for item in errors}
    assert step_ids <= {step.id for step in plan.steps}
    assert any(item.context.get("recipe") == "structure_optimization" for item in errors)
    assert any(step_id and "relax" in step_id for step_id in step_ids)
    assert plan.blocking_diagnostics, "ERROR 必须进入阻断集合"


def test_allow_relax_false_lets_a_static_request_through(context, material):
    """band_structure/dos 本身是静态步骤 → 不因 allow_relax=false 被 ERROR 拦下。

    它们的依赖闭包仍会补上前置 ``structure_optimization``（真会弛豫），所以规划器
    给 WARNING（指出是哪一步），但不阻断——否则任何依赖结构优化的静态配方都无法
    规划。这是"策略只约束直接请求的计算类型"的取舍，写在 planner 的 docstring 里。
    """
    for recipe_id in ("band_structure", "dos_projected"):
        plan = _plan(
            context,
            material,
            CalcSpec(
                calculation_type="electronic_structure",
                policy=CalcPolicy(select_recipe=recipe_id, allow_relax=False),
            ),
        )
        assert not _relax_errors(plan), f"{recipe_id} 的静态步骤不应被 allow_relax=false 拦下"
        warnings = [
            item
            for item in plan.diagnostics
            if item.code == "allow_relax_disabled" and item.severity is Severity.WARNING
        ]
        assert warnings, f"{recipe_id} 的前置弛豫步骤必须被告知（不能静默执行弛豫）"
        assert all(item.context.get("step") for item in warnings)


# ---------------------------------------------------------------------------
# M-3c：CalcPolicy.extra 是死字段 → 删除（public model 变更，旧输入显式报错）
# ---------------------------------------------------------------------------


def test_calc_policy_extra_field_is_removed():
    """设计文档 §4 没有 ``extra``，全仓无读取方 → 不再接受该字段（显式报错）。"""
    with pytest.raises(ValidationError) as excinfo:
        CalcPolicy.model_validate({"extra": {"foo": 1}})
    assert "extra" in str(excinfo.value)
    assert "extra" not in CalcPolicy.model_fields


# ---------------------------------------------------------------------------
# M-6：VacuumGap.half_* 是"取样窗口前后两半"，不是真空段两端能级
# ---------------------------------------------------------------------------


def _sloped_gap(*, slope: float = 0.1, width: float = 28.0) -> VacuumGap:
    """合成线性势（斜率 eV/Å）：真空里存在宏观台阶的真实情形。"""
    positions = [index * 0.1 for index in range(int(width / 0.1))]
    values = [5.0 + slope * z for z in positions]
    return vacuum_level(positions, values, start_ang=0.0, end_ang=width, axis_length=width)


def test_vacuum_half_levels_are_sampling_window_halves_not_side_levels():
    """28 Å 真空、0.1 eV/Å：真实台阶 2.8 eV，而 half 电平差只有约半宽×斜率。"""
    gap = _sloped_gap(slope=0.1, width=28.0)

    assert gap.window_half_width_ang == pytest.approx(gap.window_width_ang / 2.0)
    assert gap.half_step_ev == pytest.approx(0.1 * gap.window_half_width_ang, abs=0.05)
    assert gap.step_ev == pytest.approx(2.8, rel=0.05)
    # 关键契约：half 电平差量的是窗内倾斜，比宏观台阶小一个数量级
    assert abs(gap.half_step_ev) < abs(gap.step_ev) / 5.0


def test_vacuum_half_field_documentation_says_sampling_window():
    """字段说明必须写清"取样窗口"，不能再说成"一侧的真空能级"。"""
    description = VacuumGap.model_fields["half_low_ev"].description or ""
    assert "取样" in description and "窗口" in description
    assert "一侧的真空能级" not in description


def test_vacuum_gap_rejects_side_levels_masquerading_as_halves():
    """把真空段两端的电平塞进 half_* → 模型校验拒绝（语义契约不是装饰）。"""
    with pytest.raises(ValueError, match="前后两半"):
        VacuumGap(
            start_ang=0.0,
            end_ang=28.0,
            width_ang=28.0,
            window_start_ang=12.0,
            window_end_ang=16.0,
            window_width_ang=4.0,
            mean_ev=0.2,
            roughness_ev=0.05,
            slope_ev_per_ang=0.1,
            half_low_ev=0.0,
            half_high_ev=2.8,
        )


# ---------------------------------------------------------------------------
# 复核建议 3：allow_relax 启发式不得误拦位移/响应类静态步骤
# ---------------------------------------------------------------------------


def test_relaxation_declarations_match_builtin_recipe_classification():
    """逐条核 20 个内置配方的 48 个 VASP 步骤：弛豫判定必须与清单一致。

    这份清单就是 :func:`relaxation_declarations` docstring 里"逐条核过"的落地：
    ``phonon_forces``（IBRION=-1/ISIF=2/NSW=1）与
    ``phonon_finite_displacement`` 的 ``born_charges``（IBRION=8）/
    ``frozen_phonon_forces``（IBRION=5）都**不是弛豫**。
    """
    expected: dict[str, set[str]] = {
        "adsorption": {"relax_slab", "relax_adsorbate"},
        "cohp": {"relax_slab"},
        "defect_charged": {"relax_defect"},
        "defect_neutral": {"relax_defect"},
        "elastic_tensor": {"relax_reference"},
        "formation_energy": {"relax_ions", "relax_cell"},
        "heterostructure": {"relax_bilayer"},
        "neb": {"relax_initial", "relax_final", "neb_band"},
        "phonon_finite_displacement": {"relax_supercell"},
        "structure_optimization": {"relax_ions", "relax_cell"},
        "surface_energy": {"relax_slab"},
        "vdw_structure": {"relax"},
        "workfunction": {"relax_slab"},
    }
    registry = RecipeRegistry()
    mismatches: list[str] = []
    for recipe in registry.all():
        if "vasp" not in recipe.engines:
            continue
        for step in recipe.engines["vasp"].steps:
            actual = bool(relaxation_declarations(step, calculation_type=recipe.calculation_type))
            wanted = step.name in expected.get(recipe.id, set())
            if actual != wanted:
                mismatches.append(f"{recipe.id}:{step.name}（实际弛豫={actual}，期望={wanted}）")
    assert not mismatches, "弛豫判定与内置配方清单不符：" + "；".join(mismatches)


def test_phonon_response_steps_are_not_mistaken_for_relaxation():
    """点名三个曾误拦的步骤：``phonon_forces``/``born_charges``/``frozen_phonon_forces``。"""
    registry = RecipeRegistry()
    for recipe_id, step_name in (
        ("phonon_forces", "static_forces"),
        ("phonon_finite_displacement", "born_charges"),
        ("phonon_finite_displacement", "frozen_phonon_forces"),
    ):
        recipe = registry.get(recipe_id)
        step = next(item for item in recipe.engines["vasp"].steps if item.name == step_name)
        assert relaxation_declarations(step, calculation_type=recipe.calculation_type) == []


def test_allow_relax_false_does_not_block_static_phonon_forces(context, material):
    """``phonon_forces`` 是静态力计算（IBRION=-1）→ allow_relax=false 不得拦。"""
    plan = _plan(
        context,
        material,
        CalcSpec(
            calculation_type="thermal",
            policy=CalcPolicy(select_recipe="phonon_forces", allow_relax=False),
        ),
    )
    assert not _relax_errors(plan)


def test_allow_relax_false_flags_only_real_relaxation_in_finite_displacement(context, material):
    """``phonon_finite_displacement``：只有 ``relax_supercell`` 是弛豫，位移步不拦。"""
    plan = _plan(
        context,
        material,
        CalcSpec(
            calculation_type="thermal",
            policy=CalcPolicy(select_recipe="phonon_finite_displacement", allow_relax=False),
        ),
    )
    errors = _relax_errors(plan)
    assert errors, "relax_supercell 是真实弛豫，必须被 allow_relax=false 拦下"
    flagged = {str(item.context.get("step", "")) for item in errors}
    assert any("relax_supercell" in step_id for step_id in flagged)
    assert not any("born_charges" in step_id or "frozen_phonon" in step_id for step_id in flagged)


# ---------------------------------------------------------------------------
# 复核建议 4：用户机时上限按 CalcSpec 分组；闭包前置归属依赖它的计算
# ---------------------------------------------------------------------------


def _write_budget_recipes(directory) -> RecipeRegistry:
    """三个骨架配方：alpha（无前置）、prereq（前置）、beta（依赖 prereq）。"""

    def document(recipe_id: str, calculation_type: str, *, depends: tuple[str, ...] = ()):
        return {
            "schema": "assayer.recipe/1",
            "id": recipe_id,
            "version": "1.0.0",
            "calculation_type": calculation_type,
            "description": f"P1 预算测试配方 {recipe_id}",
            "provides": ["total_energy"],
            "accuracy": "fast",
            "method": "GGA",
            "applicability": {"engine": ["vasp"]},
            "resource_profile": {"cores_min": 1},
            "depends_on": [{"recipe": item} for item in depends],
            "engines": {
                "vasp": {
                    "functional": "PBE",
                    "fingerprint_keys": ["ENCUT"],
                    "steps": [
                        {
                            "name": "scf",
                            "incar": {
                                "ENCUT": "auto",
                                "EDIFF": 1.0e-6,
                                "IBRION": -1,
                                "NSW": 0,
                            },
                            "kpoints": {"scheme": "auto_density", "density": 40},
                        }
                    ],
                }
            },
        }

    documents = [
        document("p1_budget_alpha", "mechanical"),
        document("p1_budget_prereq", "structure_optimization"),
        document("p1_budget_beta", "thermal", depends=("p1_budget_prereq",)),
    ]
    for payload in documents:
        (directory / f"{payload['id']}.yaml").write_text(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
    return RecipeRegistry(project_dir=directory)


def _plan_budget(context, material, registry, *, alpha_cap: float, beta_cap: float):
    request = Request(
        material=material,
        calculations=[
            CalcSpec(
                calculation_type="mechanical",
                policy=CalcPolicy(select_recipe="p1_budget_alpha", max_cost_core_hours=alpha_cap),
            ),
            CalcSpec(
                calculation_type="thermal",
                policy=CalcPolicy(select_recipe="p1_budget_beta", max_cost_core_hours=beta_cap),
            ),
        ],
        platform="local",
    )
    return Planner(
        registry,
        context.platform("local"),
        context.engine("vasp", platform="local"),
        scoring=context.scoring,
    ).plan(request)


def test_per_calculation_cost_caps_do_not_reject_the_whole_plan(context, material, tmp_path):
    """两条计算各自低于自己的上限 → 不得用"最小上限 vs 计划总额"误拒整份计划。"""
    registry = _write_budget_recipes(tmp_path)
    plan = _plan_budget(context, material, registry, alpha_cap=1.5, beta_cap=100.0)
    errors = [
        item
        for item in plan.diagnostics
        if item.code == "cost_guard" and item.severity is Severity.ERROR
    ]
    plan_total = sum(step.estimated_core_hours for step in plan.steps)
    assert plan_total > 1.5, "前提：旧口径（min 上限 vs 计划总额）确实会误报"
    assert not errors, f"每个计算都在各自上限内，不应拒绝：{[e.message for e in errors]}"


def test_cost_cap_of_dependent_calculation_covers_its_prerequisite(context, material, tmp_path):
    """前置步骤的预算归到依赖它的计算：beta 的 2 core·h（含前置）超 1.5 必须报。"""
    registry = _write_budget_recipes(tmp_path)
    plan = _plan_budget(context, material, registry, alpha_cap=100.0, beta_cap=1.5)
    errors = [
        item
        for item in plan.diagnostics
        if item.code == "cost_guard" and item.severity is Severity.ERROR
    ]
    assert len(errors) == 1, [item.message for item in errors]
    diagnostic = errors[0]
    assert diagnostic.context["scope"] == "calculation"
    assert diagnostic.context["calculation_type"] == "thermal"
    assert diagnostic.context["estimated_core_hours"] == pytest.approx(2.0)
    owned = set(diagnostic.context["steps"])
    assert owned == {
        step.id for step in plan.steps if step.recipe_id in {"p1_budget_beta", "p1_budget_prereq"}
    }
    # alpha 自己 1 core·h，远低于它的 100 上限：不得被牵连
    assert not any("p1_budget_alpha" in step_id for step_id in owned)
