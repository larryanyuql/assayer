"""P1 / 审查报告 T10：``cache_key`` 只由科学输入决定（``fingerprint_keys`` 白名单生效）。

缺陷（P-2）：``planner/plan.py`` 把资源估算的 ``cores_total`` 回灌进
``resolved_parameters`` 后**整体**送进 ``step_cache_key``，而配方
``engines.<engine>.fingerprint_keys`` 声明的白名单从未被消费 ⇒ 同材料换核数布局/
平台 → 全体缓存失效（白算机时）。``engines/vasp/adapter.py`` 里"不在 fingerprint_keys
里所以不改 cache_key"的注释与实现相反。

本文件钉的是**不变量**，不引用实现常量：

* 同科学输入、不同核数布局 → 同一 ``cache_key``；同时断言运维参数确实不同（防用例空转）；
* 改一个白名单里的科学参数 → 不同 ``cache_key``；
* 同一请求两次规划 → 键稳定；
* 运维策略（机时上限）不改变键；
* 引擎的 ``fingerprint_view`` 被调用、且返回值就是进键的参数视图；
* 引擎没实现该方法时按"大小写不敏感按名取键"兜底，而不是退化成全参数；
* 配方没声明 ``fingerprint_keys`` 时退回全参数并**发 WARNING**（不静默）。
"""

from __future__ import annotations

from typing import Any

import pytest
import yaml

from assayer.cli.context import build_context
from assayer.config import BUILTIN_PLATFORMS_DIR
from assayer.models.calc import CalcPolicy, CalcSpec, Request
from assayer.models.material import MaterialSpec
from assayer.models.plan import Severity
from assayer.models.platform import PlatformSpec
from assayer.planner.plan import Planner
from assayer.registry.registry import RecipeRegistry


@pytest.fixture
def context():
    return build_context(project_dir=None, platform="local")


@pytest.fixture
def material(si_poscar) -> MaterialSpec:
    return MaterialSpec.from_poscar(str(si_poscar))


def _supercell(material: MaterialSpec) -> MaterialSpec:
    """2×2×2 超胞：原子数够多，``cores_per_node`` 的变化才会真的改变 ``cores_total``。"""
    structure = material.structure.copy()
    structure.make_supercell([2, 2, 2])
    return material.model_copy(update={"structure": structure})


def _platform(cores_per_node: int) -> PlatformSpec:
    """内置 local 平台的核数布局变体（其余配置不变）。"""
    document = yaml.safe_load((BUILTIN_PLATFORMS_DIR / "local.yaml").read_text(encoding="utf-8"))
    document["resources"]["cores_per_node"] = cores_per_node
    return PlatformSpec.model_validate(document)


def _plan(context, material: MaterialSpec, *, platform=None, calc=None, engine=None):
    request = Request(
        material=material,
        calculations=[calc or CalcSpec(calculation_type="structure_optimization")],
        platform="local",
    )
    return Planner(
        context.registry,
        platform or context.platform("local"),
        engine or context.engine("vasp", platform="local"),
        scoring=context.scoring,
    ).plan(request)


class _RecordingEngine:
    """代理真实引擎并记录 planner 传给 ``fingerprint_view`` 的调用。"""

    def __init__(self, engine: Any, project) -> None:
        self._engine = engine
        self._project = project
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def fingerprint_view(self, parameters: dict[str, Any], keys: list[str]) -> dict[str, Any]:
        self.calls.append((list(keys), dict(parameters)))
        return self._project(dict(parameters), list(keys))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._engine, name)


class _EngineWithoutFingerprintView:
    """隐藏 ``fingerprint_view`` 的代理：验证 planner 的本地兜底仍可用。"""

    def __init__(self, engine: Any) -> None:
        self._engine = engine

    def __getattr__(self, name: str) -> Any:
        if name == "fingerprint_view":
            raise AttributeError(name)
        return getattr(self._engine, name)


def _constant_projection(parameters: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    """只回一个常量的投影：若 planner 用全参数算键，改 EDIFFG 时键必变。"""
    del parameters, keys
    return {"probe": "constant"}


def _cores_projection(parameters: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    """把 cores_total 放进投影：若 planner 用引擎返回的视图，换核数布局键必变。"""
    del keys
    return {"probe_cores": parameters.get("cores_total")}


# ---------------------------------------------------------------------------
# 核心不变量
# ---------------------------------------------------------------------------


def test_cache_key_ignores_core_layout(context, material):
    """同材料 + 同科学参数，换平台核数布局 → cache_key 必须相同。"""
    big = _supercell(material)
    low = _plan(context, big, platform=_platform(8))
    high = _plan(context, big, platform=_platform(16))

    low_cores = {step.resolved_parameters["cores_total"] for step in low.steps}
    high_cores = {step.resolved_parameters["cores_total"] for step in high.steps}
    assert low_cores and high_cores
    assert low_cores != high_cores, "前提：两份计划的运维核数确实不同，否则用例空转"
    assert [step.cache_key for step in low.steps] == [step.cache_key for step in high.steps]


def test_cache_key_changes_with_whitelisted_scientific_parameter(context, material):
    """改白名单里的科学参数（EDIFFG）→ cache_key 必须不同。"""
    base = _plan(context, material)
    tightened = _plan(
        context,
        material,
        calc=CalcSpec(
            calculation_type="structure_optimization",
            options={"EDIFFG": -0.005},
        ),
    )

    for before, after in zip(base.steps, tightened.steps, strict=True):
        assert before.resolved_parameters["EDIFFG"] != after.resolved_parameters["EDIFFG"]
        assert before.cache_key != after.cache_key


def test_cache_key_is_stable_for_the_same_request(context, material):
    """同一请求两次规划（两个新 Planner）→ 键逐一相同。"""
    first = _plan(context, material)
    second = _plan(context, material)
    assert [step.cache_key for step in first.steps] == [step.cache_key for step in second.steps]


def test_operational_cost_policy_does_not_change_cache_key(context, material):
    """机时上限是运维参数（不进白名单）→ 不改变 cache_key。"""
    base = _plan(context, material)
    limited = _plan(
        context,
        material,
        calc=CalcSpec(
            calculation_type="structure_optimization",
            policy=CalcPolicy(max_cost_core_hours=150.0),
        ),
    )
    assert all(
        step.resolved_parameters.get("max_cost_core_hours") == 150.0 for step in limited.steps
    )
    assert [step.cache_key for step in base.steps] == [step.cache_key for step in limited.steps]


# ---------------------------------------------------------------------------
# 与引擎的契约（p1-engines-incar 的 fingerprint_view）
# ---------------------------------------------------------------------------


def test_planner_passes_recipe_whitelist_to_engine(context, material):
    """planner 必须把配方声明的 fingerprint_keys **原样**传给引擎投影。"""
    recording = _RecordingEngine(context.engine("vasp", platform="local"), _constant_projection)
    plan = _plan(context, material, engine=recording)

    assert len(recording.calls) == len(plan.steps)
    for step, (keys, parameters) in zip(plan.steps, recording.calls, strict=True):
        recipe = context.registry.get(step.recipe_id)
        assert keys == list(recipe.engine_recipe("vasp").fingerprint_keys)
        assert "cores_total" in parameters, "投影输入必须是引擎解析后的完整已解析参数"


def test_cache_key_uses_the_projection_returned_by_the_engine(context, material):
    """进键的参数视图必须是引擎返回的投影，而不是 ``resolved_parameters``。

    投影只回一个常量：若 planner 仍用全参数，改 EDIFFG 会让键不同（反证）。
    """
    engine = context.engine("vasp", platform="local")
    base = _plan(context, material, engine=_RecordingEngine(engine, _constant_projection))
    changed = _plan(
        context,
        material,
        calc=CalcSpec(calculation_type="structure_optimization", options={"EDIFFG": -0.005}),
        engine=_RecordingEngine(engine, _constant_projection),
    )
    assert (
        base.steps[0].resolved_parameters["EDIFFG"]
        != changed.steps[0].resolved_parameters["EDIFFG"]
    )
    assert [step.cache_key for step in base.steps] == [step.cache_key for step in changed.steps]


def test_engine_projection_can_change_the_key(context, material):
    """反向：引擎投影里含运维参数时，键就应跟着变（证明返回值真的参与了哈希）。"""
    big = _supercell(material)
    engine = context.engine("vasp", platform="local")
    low = _plan(
        context,
        big,
        platform=_platform(8),
        engine=_RecordingEngine(engine, _cores_projection),
    )
    high = _plan(
        context,
        big,
        platform=_platform(16),
        engine=_RecordingEngine(engine, _cores_projection),
    )
    assert low.steps[0].cache_key != high.steps[0].cache_key


def test_engine_without_fingerprint_view_falls_back_to_whitelist(context, material):
    """引擎没实现 fingerprint_view：本地兜底仍按白名单过滤，不退化成全参数。"""
    big = _supercell(material)
    engine = context.engine("vasp", platform="local")
    low = _plan(
        context,
        big,
        platform=_platform(8),
        engine=_EngineWithoutFingerprintView(engine),
    )
    high = _plan(
        context,
        big,
        platform=_platform(16),
        engine=_EngineWithoutFingerprintView(engine),
    )
    assert all(
        before.resolved_parameters["cores_total"] != after.resolved_parameters["cores_total"]
        for before, after in zip(low.steps, high.steps, strict=True)
    )
    assert [step.cache_key for step in low.steps] == [step.cache_key for step in high.steps]

    base = _plan(context, material, engine=_EngineWithoutFingerprintView(engine))
    changed = _plan(
        context,
        material,
        calc=CalcSpec(calculation_type="structure_optimization", options={"EDIFFG": -0.005}),
        engine=_EngineWithoutFingerprintView(engine),
    )
    assert base.steps[0].cache_key != changed.steps[0].cache_key


def test_real_engine_fingerprint_view_resolves_declared_keys(context):
    """集成契约：真实 VASP 适配器若实现了 fingerprint_view，必须展开声明键。"""
    engine = context.engine("vasp", platform="local")
    view = getattr(engine, "fingerprint_view", None)
    if view is None:
        pytest.skip("EngineAdapter.fingerprint_view 尚未落地（p1-engines-incar 批次）")

    parameters = {
        "functional": "PBE",
        "ENCUT": 520.0,
        "kpoints_grid": [4, 4, 4],
        "pseudopotential_hash": "abc123",
        "cores_total": 8,
        "NCORE": 8,
    }
    projected = view(dict(parameters), ["functional", "ENCUT", "KPOINTS_density", "POTCAR_hash"])
    assert projected["functional"] == "PBE"
    assert projected["ENCUT"] == 520.0
    assert projected["KPOINTS_density"] is not None
    assert projected["POTCAR_hash"] is not None
    assert "cores_total" not in projected, "未声明的运维参数不得进投影"


# ---------------------------------------------------------------------------
# 配方未声明 fingerprint_keys：退化为全参数 + WARNING（不静默）
# ---------------------------------------------------------------------------


def _write_no_whitelist_recipe(directory) -> RecipeRegistry:
    document = {
        "schema": "assayer.recipe/1",
        "id": "p1_probe_no_whitelist",
        "version": "1.0.0",
        "calculation_type": "structure_optimization",
        "description": "P1 测试配方：故意不声明 fingerprint_keys",
        "provides": ["total_energy"],
        "accuracy": "fast",
        "method": "GGA",
        "applicability": {"engine": ["vasp"]},
        "resource_profile": {"cores_min": 1},
        "engines": {
            "vasp": {
                "functional": "PBE",
                "fingerprint_keys": [],
                "steps": [
                    {
                        "name": "scf",
                        "incar": {
                            "ENCUT": "auto",
                            "EDIFF": 1.0e-6,
                            "IBRION": -1,
                            "NSW": 0,
                            "NCORE": "auto",
                        },
                        "kpoints": {"scheme": "auto_density", "density": 40},
                    },
                    {
                        "name": "post",
                        "depends_on_step": "scf",
                        "incar": {
                            "ENCUT": "auto",
                            "EDIFF": 1.0e-6,
                            "IBRION": -1,
                            "NSW": 0,
                            "NCORE": "auto",
                        },
                        "kpoints": {"scheme": "auto_density", "density": 40},
                    },
                ],
            }
        },
    }
    (directory / "p1_probe_no_whitelist.yaml").write_text(
        yaml.safe_dump(document, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return RecipeRegistry(project_dir=directory)


def test_missing_fingerprint_keys_warns_and_falls_back_to_all_parameters(
    context, material, tmp_path
):
    registry = _write_no_whitelist_recipe(tmp_path)
    big = _supercell(material)
    calc = CalcSpec(
        calculation_type="structure_optimization",
        policy=CalcPolicy(select_recipe="p1_probe_no_whitelist"),
    )

    def _custom_plan(platform: PlatformSpec):
        request = Request(material=big, calculations=[calc], platform="local")
        return Planner(
            registry,
            platform,
            context.engine("vasp", platform="local"),
            scoring=context.scoring,
        ).plan(request)

    low = _custom_plan(_platform(8))
    high = _custom_plan(_platform(16))

    warnings = [item for item in low.diagnostics if item.code == "fingerprint_keys_missing"]
    assert len(warnings) == 1, "同一配方只报一次（两个步骤不重复刷屏）"
    assert warnings[0].severity is Severity.WARNING
    assert "p1_probe_no_whitelist" in warnings[0].message

    assert all(
        before.resolved_parameters["cores_total"] != after.resolved_parameters["cores_total"]
        for before, after in zip(low.steps, high.steps, strict=True)
    )
    assert [step.cache_key for step in low.steps] != [step.cache_key for step in high.steps], (
        "未声明 fingerprint_keys 时退化为全参数：运维参数变化必须改变键（并已发 WARNING）"
    )


# ---------------------------------------------------------------------------
# 复核必修 1：白名单之外、但用户显式给出的科学参数必须改变 cache_key
# ---------------------------------------------------------------------------


def test_user_explicit_parameter_outside_whitelist_changes_key(context, material):
    """``options`` 改白名单外的科学参数（EDIFF/SIGMA/NSW/IVDW）→ 键必须不同。

    这些键都不在 ``structure_optimization`` 的 ``fingerprint_keys`` 里；旧实现只投影
    白名单，用户改了参数仍命中旧缓存——**复用错结果**，比缓存失效更严重。
    """
    base = _plan(context, material)
    for label, options in (
        ("EDIFF", {"EDIFF": 1.0e-8}),
        ("SIGMA", {"SIGMA": 0.2}),
        ("NSW", {"NSW": 60}),
        ("IVDW", {"IVDW": 11}),
    ):
        changed = _plan(
            context,
            material,
            calc=CalcSpec(calculation_type="structure_optimization", options=options),
        )
        for before, after in zip(base.steps, changed.steps, strict=True):
            assert before.resolved_parameters.get(label) != after.resolved_parameters.get(label), (
                f"前提：{label} 确实被用户改到了已解析参数里"
            )
            assert before.cache_key != after.cache_key, f"用户显式改 {label} 后 cache_key 不得相同"


def test_user_policy_vdw_correction_changes_key(context, material):
    """``policy.vdw_correction`` 是用户显式科学意图（semantic→IVDW 引擎翻译）→ 键不同。"""
    base = _plan(context, material)
    vdw = _plan(
        context,
        material,
        calc=CalcSpec(
            calculation_type="structure_optimization",
            policy=CalcPolicy(vdw_correction="D3BJ"),
        ),
    )
    assert all(step.resolved_parameters.get("IVDW") == 12 for step in vdw.steps)
    assert all(
        before.cache_key != after.cache_key
        for before, after in zip(base.steps, vdw.steps, strict=True)
    )


def test_user_explicit_ismear_changes_key_for_static_recipe(context, material):
    """白名单外的 ``ISMEAR``（态密度配方）也必须进键。"""
    calc = CalcSpec(
        calculation_type="electronic_structure",
        policy=CalcPolicy(select_recipe="dos_projected"),
    )
    base = _plan(context, material, calc=calc)
    changed = _plan(
        context,
        material,
        calc=calc.model_copy(update={"options": {"ISMEAR": -5}}),
    )
    assert any(
        before.resolved_parameters.get("ISMEAR") != after.resolved_parameters.get("ISMEAR")
        for before, after in zip(base.steps, changed.steps, strict=True)
    )
    assert all(
        before.cache_key != after.cache_key
        for before, after in zip(base.steps, changed.steps, strict=True)
    )


def test_user_explicit_operational_key_still_not_in_key(context, material):
    """用户显式调 ``NCORE`` 是调度选择，不是物理 → 不得改变 cache_key。"""
    base = _plan(context, material)
    ncore = _plan(
        context,
        material,
        calc=CalcSpec(calculation_type="structure_optimization", options={"NCORE": 4}),
    )
    assert all(step.resolved_parameters.get("NCORE") == 4 for step in ncore.steps)
    assert [step.cache_key for step in base.steps] == [step.cache_key for step in ncore.steps]


def test_qe_user_explicit_overrides_change_key(context, material):
    """QE 的语义键（``sigma``/``spin_orbit``/``nstep``）同样是用户显式科学输入。"""

    def plan_qe(calc):
        platform = context.platform("qe_local")
        engine = context.engine(platform.engine, platform=platform.name)
        request = Request(material=material, calculations=[calc], platform=platform.name)
        return Planner(context.registry, platform, engine, scoring=context.scoring).plan(request)

    base = plan_qe(CalcSpec(calculation_type="structure_optimization"))
    for label, calc in (
        ("sigma", CalcSpec(calculation_type="structure_optimization", options={"sigma": 0.2})),
        ("nstep", CalcSpec(calculation_type="structure_optimization", options={"nstep": 60})),
        (
            "spin_orbit",
            CalcSpec(
                calculation_type="structure_optimization",
                policy=CalcPolicy(spin_orbit=True),
            ),
        ),
    ):
        changed = plan_qe(calc)
        assert all(
            before.cache_key != after.cache_key
            for before, after in zip(base.steps, changed.steps, strict=True)
        ), f"QE 用户显式改 {label} 后 cache_key 不得相同"


def test_planner_passes_user_explicit_keys_to_engine_projection(context, material):
    """投影白名单 = 配方白名单 ∪ 用户显式键（planner 侧扩展，不改引擎契约）。"""
    recording = _RecordingEngine(context.engine("vasp", platform="local"), _constant_projection)
    plan = _plan(
        context,
        material,
        calc=CalcSpec(calculation_type="structure_optimization", options={"EDIFF": 1.0e-8}),
        engine=recording,
    )
    recipe = context.registry.get(plan.steps[0].recipe_id)
    declared = list(recipe.engine_recipe("vasp").fingerprint_keys)
    for keys, _parameters in recording.calls:
        assert keys[: len(declared)] == declared, "配方白名单顺序保持不变"
        assert any(key.upper() == "EDIFF" for key in keys), "用户显式键必须追加进投影"
        assert not any(key.upper() == "CORES_TOTAL" for key in keys)


# ---------------------------------------------------------------------------
# 复核建议 7：白名单键拼错（解析后完全没有该键）→ WARNING，不静默
# ---------------------------------------------------------------------------


def test_unresolved_declared_fingerprint_key_warns(context, material, tmp_path):
    """配方声明 ``ENCUTT``（拼错）→ plan 发 ``fingerprint_key_unresolved`` WARNING。"""
    document = {
        "schema": "assayer.recipe/1",
        "id": "p1_probe_typo_key",
        "version": "1.0.0",
        "calculation_type": "structure_optimization",
        "description": "P1 测试配方：fingerprint_keys 里有拼错的键",
        "provides": ["total_energy"],
        "accuracy": "fast",
        "method": "GGA",
        "applicability": {"engine": ["vasp"]},
        "resource_profile": {"cores_min": 1},
        "engines": {
            "vasp": {
                "functional": "PBE",
                "fingerprint_keys": ["ENCUT", "ENCUTT"],
                "steps": [
                    {
                        "name": "scf",
                        "incar": {"ENCUT": "auto", "EDIFF": 1.0e-6, "IBRION": -1, "NSW": 0},
                        "kpoints": {"scheme": "auto_density", "density": 40},
                    }
                ],
            }
        },
    }
    (tmp_path / "p1_probe_typo_key.yaml").write_text(
        yaml.safe_dump(document, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    registry = RecipeRegistry(project_dir=tmp_path)
    request = Request(
        material=material,
        calculations=[
            CalcSpec(
                calculation_type="structure_optimization",
                policy=CalcPolicy(select_recipe="p1_probe_typo_key"),
            )
        ],
        platform="local",
    )
    plan = Planner(
        registry,
        context.platform("local"),
        context.engine("vasp", platform="local"),
        scoring=context.scoring,
    ).plan(request)

    warnings = [item for item in plan.diagnostics if item.code == "fingerprint_key_unresolved"]
    assert len(warnings) == 1
    assert warnings[0].severity is Severity.WARNING
    assert "ENCUTT" in warnings[0].message and "ENCUT" not in warnings[0].context["keys"]
