"""数据模型与结构指纹（任务 P0-01 的验收标准）。"""

from __future__ import annotations

import json

import pytest

from assayer.models.calc import CalcPolicy, CalcSpec, Request
from assayer.models.material import Dimensionality, MagneticOrder, MaterialSpec, Metallicity
from assayer.models.plan import (
    Diagnostic,
    ExecutionPlan,
    PlanStep,
    ResourceRequest,
    Severity,
)
from assayer.models.platform import EnvConfig, PlatformSpec, ResourcePool, SSHConfig
from assayer.models.result import ConvergenceEvidence, ConvergenceReport, ParsedResult
from assayer.models.state import JobState, can_transition, map_scheduler_state


def test_fingerprint_is_stable_for_same_poscar(si_poscar):
    """P0-01 验收：同一 POSCAR 读两次 fingerprint 一致。"""
    first = MaterialSpec.from_poscar(str(si_poscar))
    second = MaterialSpec.from_poscar(str(si_poscar))
    assert first.fingerprint() == second.fingerprint()
    assert first.content_fingerprint() == second.content_fingerprint()


def test_fingerprint_changes_with_symmetry_tolerance(si_poscar):
    """容差参与哈希：改了容差必须换指纹（否则缓存会跨判据复用）。"""
    material = MaterialSpec.from_poscar(str(si_poscar))
    relaxed = material.model_copy(
        update={"tolerance": material.tolerance.model_copy(update={"symprec": 0.1})}
    )
    assert material.fingerprint() != relaxed.fingerprint()


def test_fingerprint_changes_with_structure(si_poscar):
    material = MaterialSpec.from_poscar(str(si_poscar))
    structure = material.structure.copy()
    structure.translate_sites([1], [0.01, 0.0, 0.0], frac_coords=True)
    moved = material.model_copy(update={"structure": structure})
    assert material.fingerprint() != moved.fingerprint()


def test_material_roundtrip_through_json(si_poscar):
    """序列化往返：``model_dump_json`` → ``model_validate_json`` 后指纹不变。"""
    material = MaterialSpec.from_poscar(str(si_poscar))
    payload = material.model_dump_json()
    restored = MaterialSpec.model_validate_json(payload)
    assert restored.fingerprint() == material.fingerprint()
    assert restored.reduced_formula == material.reduced_formula
    assert restored.num_sites == material.num_sites


def test_material_infers_f_and_heavy_flags():
    from pymatgen.core import Lattice, Structure

    lattice = Lattice.cubic(5.0)
    ceria = Structure(lattice, ["Ce", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    material = MaterialSpec(structure=ceria)
    assert material.contains_f is True
    gold = Structure(lattice, ["Au"], [[0, 0, 0]])
    assert MaterialSpec(structure=gold).contains_heavy is True


def test_material_rejects_empty_structure():
    with pytest.raises(Exception):
        MaterialSpec(structure=None)


def test_calc_spec_keeps_requested_properties_empty_by_default():
    """留空表示"该类型的常规产出都要"——不得拿计算类型名当性质名去匹配 provides。"""
    calc = CalcSpec(calculation_type="structure_optimization")
    assert calc.requested_properties == []


def test_calc_policy_rejects_negative_hubbard_u():
    with pytest.raises(Exception):
        CalcPolicy(hubbard_u={"Fe": -1.0})


def test_calc_spec_requirement_key_is_stable_and_sensitive():
    base = CalcSpec(calculation_type="electronic_structure", requested_properties=["dos"])
    same = CalcSpec(calculation_type="electronic_structure", requested_properties=["dos"])
    other = CalcSpec(
        calculation_type="electronic_structure", requested_properties=["band_structure"]
    )
    assert base.requirement_key() == same.requirement_key()
    assert base.requirement_key() != other.requirement_key()


def test_request_fingerprint_covers_platform_and_calculations(si_poscar):
    material = MaterialSpec.from_poscar(str(si_poscar))
    calc = CalcSpec(calculation_type="structure_optimization")
    first = Request(material=material, calculations=[calc], platform="local")
    second = Request(material=material, calculations=[calc], platform="generic_slurm")
    assert first.request_fingerprint() != second.request_fingerprint()


def test_magnetic_order_override_marks_material_magnetic(si_poscar):
    material = MaterialSpec.from_poscar(str(si_poscar))
    request = Request(
        material=material,
        calculations=[CalcSpec(calculation_type="structure_optimization")],
        platform="local",
        magnetic_order=MagneticOrder.AFM,
    )
    assert request.material.magnetic is True
    assert request.material.magnetic_order is MagneticOrder.AFM


def test_platform_spec_merges_default_partition():
    spec = PlatformSpec(
        name="t",
        connection=SSHConfig(host="h"),
        resources=ResourcePool(partitions=["debug"], default_partition="compute"),
    )
    assert spec.resources.partitions[0] == "compute"


def test_resource_pool_walltime_seconds():
    pool = ResourcePool(walltime_max="02:30:00")
    assert pool.walltime_seconds == 9000
    # 单段数字按"分钟"解释（与 SLURM --time 一致）
    assert ResourcePool.walltime_to_seconds("90") == 5400
    assert ResourcePool.walltime_to_seconds("30:00") == 1800


def test_env_config_accepts_POTCAR_ROOT_alias():
    env = EnvConfig.model_validate({"POTCAR_ROOT": "/opt/pot", "modules": ["vasp"]})
    assert env.potcar_root == "/opt/pot"


def test_plan_blocking_diagnostics_detects_errors():
    plan = ExecutionPlan(
        request_id="r",
        material_fingerprint="f",
        platform="local",
        diagnostics=[
            Diagnostic(code="a", severity=Severity.WARNING, message="w"),
            Diagnostic(code="b", severity=Severity.ERROR, message="e"),
        ],
    )
    assert len(plan.blocking_diagnostics) == 1


def test_plan_step_resource_request_math():
    request = ResourceRequest(nodes=2, cores_per_node=32, walltime="01:00:00")
    assert request.total_cores == 64
    assert request.walltime_seconds == 3600


def test_parsed_result_requires_failure_reason_when_not_converged():
    result = ParsedResult(step_id="s")
    assert result.converged is False
    assert result.failure_reason
    assert result.is_cacheable is False


def test_convergence_report_cross_check_flag():
    report = ConvergenceReport(
        converged=True,
        sources_used=("scheduler", "exit_code"),
        evidence=(ConvergenceEvidence(source="scheduler", detail="COMPLETED", positive=True),),
    )
    assert report.is_cross_checked is False
    full = report.model_copy(update={"sources_used": ("scheduler", "exit_code", "outcar")})
    assert full.is_cross_checked is True


def test_state_machine_transitions_follow_design_document():
    assert can_transition(JobState.CREATED, JobState.PLANNED)
    assert not can_transition(JobState.CREATED, JobState.SUCCEEDED)
    assert not can_transition(JobState.SUCCEEDED, JobState.RUNNING)
    assert map_scheduler_state("COMPLETED") is JobState.SUCCEEDED
    assert map_scheduler_state("PREEMPTED") is JobState.SUSPENDED
    assert map_scheduler_state("something-new") is None


def test_plan_json_roundtrip_keeps_structure(si_poscar):
    """计划 JSON 往返后仍能还原材料结构（submit 复用计划的关键前提）。"""
    material = MaterialSpec.from_poscar(str(si_poscar))
    step = PlanStep(
        id="Si2:scf",
        recipe_id="structure_optimization",
        recipe_version="1.0.0",
        step_name="scf",
        engine="vasp",
        extra={"render_doc": {"material": material, "files": []}},
    )
    plan = ExecutionPlan(
        request_id="r", material_fingerprint=material.fingerprint(), platform="local", steps=[step]
    )
    payload = json.loads(plan.model_dump_json())
    restored = ExecutionPlan.model_validate(payload)
    restored_material = MaterialSpec.model_validate(
        restored.steps[0].extra["render_doc"]["material"]
    )
    assert restored_material.fingerprint() == material.fingerprint()
    assert restored_material.dimensionality is material.dimensionality
    assert isinstance(restored_material.metallicity, (Metallicity, type(None)))
    assert restored_material.dimensionality in set(Dimensionality)
