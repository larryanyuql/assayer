"""P2-02 断点续算的验收：兼容性判定、自动续算、不兼容降级、TIMEOUT 检测。

任务清单 P2-02 的判据：**续算前校验 NBANDS/KPOINTS/ENCUT 兼容，不兼容则拒绝续算
并降级重算**；交付物里还要求 **TIMEOUT/NODE_FAIL 检测**。

三层验收，全部离线可跑：

1. ``engines/vasp/restart.py`` 的纯函数判定（兼容/三种不兼容/无断点/几何续算）；
2. 引擎适配器的续算渲染（``ISTART``/``ICHARG``/POSCAR←CONTCAR）与判定接线；
3. 控制器（``cli/commands/resume.py``）在假远端上真的重新提交：可续算 → RESUMING；
   不兼容 → TO_RETRY→RETRY→QUEUED（全新计算）；``status --poll`` 遇到调度器
   ``TIMEOUT`` 也不再把状态机卡死在终态，而是续算。
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import pytest
from rich.console import Console

from assayer.cli.commands.resume import MAX_RESUME_ATTEMPTS, resume_suspended_jobs
from assayer.cli.common import files_from_render_output, load_request, render_step
from assayer.engines.vasp.restart import assess_resume
from assayer.models.plan import ExecutionPlan
from assayer.models.records import RunRecord
from assayer.models.result import ConvergenceEvidence, ConvergenceReport
from assayer.models.state import JobState
from assayer.planner.plan import Planner
from assayer.state.machine import JobStateMachine
from assayer.state.store import JobStore

REQUEST = Path(__file__).resolve().parent.parent / "examples" / "Si2_relax.yaml"

STOPPED_REPORT = ConvergenceReport(
    converged=False,
    sources_used=("scheduler", "exit_code", "outcar"),
    evidence=(
        ConvergenceEvidence(source="scheduler", detail="TIMEOUT", positive=False),
        ConvergenceEvidence(source="exit_code", detail="0", value=0, positive=True),
        ConvergenceEvidence(
            source="outcar", detail="没有 reached required accuracy", positive=False
        ),
    ),
    reason="墙钟耗尽：OUTCAR 有轨迹但未收敛",
)

CONVERGED_REPORT = ConvergenceReport(
    converged=True,
    sources_used=("scheduler", "exit_code", "outcar"),
    evidence=(
        ConvergenceEvidence(source="scheduler", detail="COMPLETED", positive=True),
        ConvergenceEvidence(source="exit_code", detail="0", value=0, positive=True),
        ConvergenceEvidence(source="outcar", detail="reached required accuracy", positive=True),
    ),
    reason="三源一致",
)


def _console() -> Console:
    return Console(file=io.StringIO(), width=160, force_terminal=False)


def _make_plan(context, *, platform: str = "local", run_id: str = "resume-run"):
    request = load_request(REQUEST, platform=platform)
    spec = context.platform(request.platform)
    engine = context.engine(spec.engine, platform=spec.name)
    plan = Planner(context.registry, spec, engine, scoring=context.scoring).plan(
        request, request_id=run_id
    )
    return plan, engine


def _fresh_files(engine, step) -> dict[str, str | bytes]:
    return files_from_render_output(render_step(engine, step), step)


def _write_remote(
    transport,
    remote_dir: str,
    files: dict[str, str | bytes],
    *,
    previous_incar: str | None = None,
    previous_kpoints: str | None = None,
    contcar: str | None = None,
    electronic: bool = True,
) -> Path:
    """在假远端写一份"失败的那次运行"的作业目录。"""
    directory = transport.root / remote_dir
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "INCAR").write_text(previous_incar or str(files["INCAR"]), encoding="utf-8")
    (directory / "KPOINTS").write_text(previous_kpoints or str(files["KPOINTS"]), encoding="utf-8")
    (directory / "CONTCAR").write_text(contcar or str(files["POSCAR"]), encoding="utf-8")
    if electronic:
        (directory / "CHGCAR").write_text(" CHGCAR: charge density\n", encoding="utf-8")
        (directory / "WAVECAR").write_bytes(b"WAVECAR-binary-placeholder")
    (directory / "OUTCAR").write_text(
        " vasp.6.5.0 fixture\n free  energy   TOTEN  =       -10.80000000 eV\n",
        encoding="utf-8",
    )
    (directory / ".assayer_status").write_text(
        "STARTED_AT=2026-11-20T00:00:00Z\nEXIT_CODE=0\nCONVERGED=0\n", encoding="utf-8"
    )
    return directory


def _register_suspended_job(context, plan: ExecutionPlan, *, run_id: str, remote_dir: str):
    """把一个作业登记成"运行中被墙钟掐掉"的 SUSPENDED 状态。"""
    step = plan.steps[0]
    machine = JobStateMachine(run_id, context.store, platform=plan.platform)
    for target, reason in (
        (JobState.PLANNED, "计划已产出"),
        (JobState.RENDERED, "渲染完成"),
        (JobState.UPLOADED, "上传完成"),
        (JobState.QUEUED, "已提交"),
        (JobState.RUNNING, "调度器：RUNNING"),
    ):
        machine.transition(step.id, target, reason=reason)
    record = machine.record(step.id)
    record.cache_key = step.cache_key
    record.remote_dir = remote_dir
    context.store.upsert_job(record)
    machine.merge_evidence(step.id, {"scheduler_state": "TIMEOUT"})
    machine.apply_convergence(step.id, STOPPED_REPORT)
    context.store.save_run(
        RunRecord(
            run_id=run_id,
            platform=plan.platform,
            material_fingerprint=plan.material_fingerprint,
            plan_fingerprint=plan.fingerprint,
            local_dir=str(context.runs(run_id)),
            plan=json.loads(plan.model_dump_json()),
        )
    )
    return machine, step


# ---------------------------------------------------------------------------
# 1) 纯函数：兼容性判定
# ---------------------------------------------------------------------------


def test_assess_resume_compatible_electronic():
    incar = " PREC = Accurate\n ENCUT = 400\n NBANDS = 12\n"
    kpoints = "k\n1\nGamma\n8 8 8\n0 0 0\n"
    assessment = assess_resume(
        current_nbands=12,
        current_encut_ev=400.0,
        current_kpoints=kpoints,
        previous_incar=incar,
        previous_kpoints=kpoints,
        artifacts={"WAVECAR": 1024, "CHGCAR": 512, "CONTCAR": 300},
    )
    assert assessment.resumable is True
    assert assessment.mode == "electronic"
    assert assessment.previous.nbands == 12
    assert assessment.previous.encut_ev == pytest.approx(400.0)
    assert assessment.previous.kpoints_grid == (8, 8, 8)
    assert "NBANDS=12" in assessment.summary


def test_assess_resume_rejects_encut_mismatch():
    incar = " ENCUT = 400\n NBANDS = 12\n"
    kpoints = "k\n1\nGamma\n8 8 8\n0 0 0\n"
    assessment = assess_resume(
        current_nbands=12,
        current_encut_ev=520.0,
        current_kpoints=kpoints,
        previous_incar=incar,
        previous_kpoints=kpoints,
        artifacts={"WAVECAR": 1024},
    )
    assert assessment.resumable is False
    assert any("ENCUT" in reason for reason in assessment.reasons)


def test_assess_resume_rejects_nbands_mismatch():
    incar = " ENCUT = 400\n NBANDS = 24\n"
    kpoints = "k\n1\nGamma\n8 8 8\n0 0 0\n"
    assessment = assess_resume(
        current_nbands=12,
        current_encut_ev=400.0,
        current_kpoints=kpoints,
        previous_incar=incar,
        previous_kpoints=kpoints,
        artifacts={"WAVECAR": 1024},
    )
    assert assessment.resumable is False
    assert any("NBANDS" in reason for reason in assessment.reasons)


def test_assess_resume_rejects_kpoints_mismatch():
    incar = " ENCUT = 400\n NBANDS = 12\n"
    previous_kpoints = "k\n1\nGamma\n12 12 12\n0 0 0\n"
    assessment = assess_resume(
        current_nbands=12,
        current_encut_ev=400.0,
        current_kpoints="k\n1\nGamma\n8 8 8\n0 0 0\n",
        previous_incar=incar,
        previous_kpoints=previous_kpoints,
        artifacts={"CHGCAR": 1024},
    )
    assert assessment.resumable is False
    assert any("KPOINTS" in reason for reason in assessment.reasons)


def test_assess_resume_rejects_when_previous_inputs_missing():
    """有电子断点、但拿不到上次 INCAR/KPOINTS ⇒ 无法证明兼容 ⇒ 拒绝续算。"""
    assessment = assess_resume(
        current_nbands=12,
        current_encut_ev=400.0,
        current_kpoints="k\n1\nGamma\n8 8 8\n0 0 0\n",
        previous_incar="",
        previous_kpoints="",
        artifacts={"WAVECAR": 1024},
    )
    assert assessment.resumable is False
    assert any("INCAR" in reason for reason in assessment.reasons)
    assert any("KPOINTS" in reason for reason in assessment.reasons)


def test_assess_resume_geometry_only_without_electronic_checkpoint():
    """没有 WAVECAR/CHGCAR 但有 CONTCAR：从最新几何续算（不读电子断点，不要求 ENCUT 相同）。"""
    assessment = assess_resume(
        current_nbands=12,
        current_encut_ev=520.0,
        current_kpoints="k\n1\nGamma\n8 8 8\n0 0 0\n",
        previous_incar=" ENCUT = 400\n NBANDS = 12\n",
        previous_kpoints="",
        artifacts={"CONTCAR": 300},
    )
    assert assessment.resumable is True
    assert assessment.mode == "geometry"
    assert any("CONTCAR" in warning for warning in assessment.warnings)


def test_assess_resume_without_any_artifact_is_rejected():
    assessment = assess_resume(
        current_nbands=12,
        current_encut_ev=400.0,
        current_kpoints="k\n1\nGamma\n8 8 8\n0 0 0\n",
        previous_incar="",
        previous_kpoints="",
        artifacts={},
    )
    assert assessment.resumable is False
    assert assessment.mode == "none"
    assert any("断点" in reason for reason in assessment.reasons)


def test_assess_resume_encut_uses_tolerance():
    """INCAR 里 ``400`` / ``400.000000`` 是同一个 ENCUT；容差内的差异不算不兼容。

    真正的边界在 ``1e-3`` eV：``400.0005`` 应可续算，``400.5`` 必须判不兼容——
    否则这条用例只证明了"解析 float 相等"，没有证明容差存在。
    """

    def _assess(previous_incar: str):
        return assess_resume(
            current_nbands=12,
            current_encut_ev=400.0,
            current_kpoints="k\n1\nGamma\n8 8 8\n0 0 0\n",
            previous_incar=previous_incar,
            previous_kpoints="k\n1\nGamma\n8 8 8\n0 0 0\n",
            artifacts={"WAVECAR": 1024},
        )

    assert _assess(" ENCUT = 400.000000\n NBANDS = 12\n").resumable is True
    assert _assess(" ENCUT = 400.0005\n NBANDS = 12\n").resumable is True, (
        "1e-3 eV 容差内的差异不该判不兼容"
    )
    outside = _assess(" ENCUT = 400.5\n NBANDS = 12\n")
    assert outside.resumable is False, "超过容差必须判不兼容（不能拿断点硬续）"
    assert any("ENCUT" in reason for reason in outside.reasons)


# ---------------------------------------------------------------------------
# 2) 引擎：续算渲染 + 判定接线
# ---------------------------------------------------------------------------


def test_render_resume_sets_istart_icharg_and_contcar(context):
    plan, engine = _make_plan(context)
    step = plan.steps[0]
    contcar = "Si2 from contcar\n1.0\n0.0 2.715 2.715\n"
    output = engine.render_resume(step, has_wavecar=True, has_chgcar=True, contcar_text=contcar)
    incar = str(output.files["INCAR"])
    assert re.search(r"^ISTART\s*=\s*1", incar, re.MULTILINE)
    assert re.search(r"^ICHARG\s*=\s*1", incar, re.MULTILINE)
    assert output.files["POSCAR"] == contcar


def test_render_resume_omits_istart_without_wavecar(context):
    plan, engine = _make_plan(context)
    step = plan.steps[0]
    output = engine.render_resume(step, has_wavecar=False, has_chgcar=True)
    incar = str(output.files["INCAR"])
    assert not re.search(r"^ISTART", incar, re.MULTILINE)
    assert re.search(r"^ICHARG\s*=\s*1", incar, re.MULTILINE)


def test_engine_check_resume_uses_plan_parameters(context):
    plan, engine = _make_plan(context)
    step = plan.steps[0]
    files = _fresh_files(engine, step)
    compatible = engine.check_resume(
        step,
        previous_incar=str(files["INCAR"]),
        previous_kpoints=str(files["KPOINTS"]),
        current_kpoints=str(files["KPOINTS"]),
        artifacts={"WAVECAR": 1, "CHGCAR": 1},
    )
    assert compatible.resumable is True

    changed = re.sub(r"ENCUT\s*=\s*[0-9.]+", "ENCUT        = 999.0", str(files["INCAR"]))
    rejected = engine.check_resume(
        step,
        previous_incar=changed,
        previous_kpoints=str(files["KPOINTS"]),
        current_kpoints=str(files["KPOINTS"]),
        artifacts={"WAVECAR": 1},
    )
    assert rejected.resumable is False
    assert any("ENCUT" in reason for reason in rejected.reasons)


# ---------------------------------------------------------------------------
# 3) 控制器：在假远端上真的重新提交 / 降级
# ---------------------------------------------------------------------------


@pytest.fixture
def remote(tmp_path):
    from fake_remote import FakeTransport

    return FakeTransport(tmp_path / "remote")


@pytest.fixture
def local_adapter(context, remote):
    from assayer.platforms.local.adapter import LocalAdapter

    return LocalAdapter(context.platform("local"), name="local", transport=remote)


def _run_resume(context, machine, adapter):
    return resume_suspended_jobs(context, machine, console=_console(), adapter=adapter)


def test_resume_resubmits_with_electronic_checkpoint(context, remote, local_adapter):
    plan, engine = _make_plan(context)
    files = _fresh_files(engine, plan.steps[0])
    remote_dir = "runs/resume-run/relax_ions"
    _write_remote(remote, remote_dir, files)
    machine, step = _register_suspended_job(
        context, plan, run_id="resume-run", remote_dir=remote_dir
    )

    outcomes = _run_resume(context, machine, local_adapter)

    assert [outcome.action for outcome in outcomes] == ["resumed"]
    job = context.store.load_job("resume-run", step.id)
    assert job is not None and job.state is JobState.RUNNING
    assert job.attempt == 2
    directory = remote.root / remote_dir
    incar = (directory / "INCAR").read_text(encoding="utf-8")
    assert re.search(r"^ISTART\s*=\s*1", incar, re.MULTILINE)
    assert re.search(r"^ICHARG\s*=\s*1", incar, re.MULTILINE)
    assert (directory / "POSCAR").read_text(encoding="utf-8") == str(files["POSCAR"])
    assert any("nohup" in command for command in remote.commands), "续算要真的重新提交"
    events = context.store.events("resume-run")
    assert any(event.reason.startswith("resume_submitted") for event in events)
    assert len(job.evidence["resume_attempts"]) == 1
    assert job.evidence["resume"]["mode"] == "electronic"


def test_resume_downgrades_on_incompatible_encut(context, remote, local_adapter):
    plan, engine = _make_plan(context)
    step = plan.steps[0]
    files = _fresh_files(engine, step)
    remote_dir = "runs/resume-run/relax_ions"
    changed_incar = re.sub(r"ENCUT\s*=\s*[0-9.]+", "ENCUT        = 999.0", str(files["INCAR"]))
    _write_remote(remote, remote_dir, files, previous_incar=changed_incar)
    machine, step = _register_suspended_job(
        context, plan, run_id="resume-run", remote_dir=remote_dir
    )

    outcomes = _run_resume(context, machine, local_adapter)

    assert [outcome.action for outcome in outcomes] == ["restarted"]
    job = context.store.load_job("resume-run", step.id)
    assert job is not None and job.state is JobState.QUEUED
    directory = remote.root / remote_dir
    incar = (directory / "INCAR").read_text(encoding="utf-8")
    assert not re.search(r"^ISTART", incar, re.MULTILINE), "降级重算不得读断点"
    events = context.store.events("resume-run")
    assert any(event.reason.startswith("resume_rejected") for event in events)
    assert any("ENCUT" in reason for reason in job.evidence["resume_rejection"]["reasons"])


def test_resume_downgrades_without_checkpoint_files(context, remote, local_adapter):
    plan, engine = _make_plan(context)
    files = _fresh_files(engine, plan.steps[0])
    remote_dir = "runs/resume-run/relax_ions"
    _write_remote(remote, remote_dir, files, electronic=False)
    # 连 CONTCAR 也要没有：这才是"没有任何断点"
    (remote.root / remote_dir / "CONTCAR").unlink()
    machine, step = _register_suspended_job(
        context, plan, run_id="resume-run", remote_dir=remote_dir
    )

    outcomes = _run_resume(context, machine, local_adapter)

    assert [outcome.action for outcome in outcomes] == ["restarted"]
    assert "断点" in outcomes[0].detail
    job = context.store.load_job("resume-run", step.id)
    assert job is not None and job.state is JobState.QUEUED


def test_resume_attempt_cap_forces_fresh_computation(context, remote, local_adapter):
    plan, engine = _make_plan(context)
    files = _fresh_files(engine, plan.steps[0])
    remote_dir = "runs/resume-run/relax_ions"
    _write_remote(remote, remote_dir, files, electronic=False)  # 只有 CONTCAR
    machine, step = _register_suspended_job(
        context, plan, run_id="resume-run", remote_dir=remote_dir
    )
    machine.merge_evidence(
        step.id, {"resume_attempts": [{"at": "2026-11-20T00:00:00Z"}] * MAX_RESUME_ATTEMPTS}
    )

    outcomes = _run_resume(context, machine, local_adapter)

    assert [outcome.action for outcome in outcomes] == ["restarted"]
    assert "上限" in outcomes[0].detail
    job = context.store.load_job("resume-run", step.id)
    assert job is not None and job.state is JobState.QUEUED


# ---------------------------------------------------------------------------
# 4) 状态机 / status：TIMEOUT 检测与续算接线
# ---------------------------------------------------------------------------


def test_convergence_from_resuming_goes_through_running(tmp_path):
    """续算后的作业若直接拿到"已完成"，也要先从 RESUMING 过 RUNNING 才落终态。"""
    with JobStore(tmp_path / "state.db") as store:
        machine = JobStateMachine("r", store)
        for target in (
            JobState.PLANNED,
            JobState.RENDERED,
            JobState.UPLOADED,
            JobState.QUEUED,
            JobState.RUNNING,
        ):
            machine.transition("a", target, reason="x")
        machine.merge_evidence("a", {"scheduler_state": "TIMEOUT"})
        machine.apply_convergence("a", STOPPED_REPORT)
        assert machine.record("a").state is JobState.SUSPENDED
        machine.transition("a", JobState.RESUMING, reason="续算")
        machine.merge_evidence("a", {"scheduler_state": "COMPLETED"})
        result = machine.apply_convergence("a", CONVERGED_REPORT)
        assert result.state is JobState.SUCCEEDED


def test_status_poll_timeout_resumes_job(context, tmp_path, monkeypatch):
    """调度器 TIMEOUT：先把作业标成 SUSPENDED（不卡死在 TIMEOUT 终态），再自动续算。"""
    from assayer.platforms.slurm.adapter import SlurmAdapter
    from fake_remote import FakeTransport

    platform = "generic_slurm"
    plan, engine = _make_plan(context, platform=platform, run_id="resume-timeout")
    step = plan.steps[0]
    files = _fresh_files(engine, step)
    remote_dir = "runs/resume-timeout/relax_ions"
    remote = FakeTransport(tmp_path / "remote", scheduler_states={"777": "TIMEOUT"})
    _write_remote(remote, remote_dir, files)

    machine = JobStateMachine("resume-timeout", context.store, platform=platform)
    for target in (
        JobState.PLANNED,
        JobState.RENDERED,
        JobState.UPLOADED,
        JobState.QUEUED,
        JobState.RUNNING,
    ):
        machine.transition(step.id, target, reason="x")
    record = machine.record(step.id)
    record.cache_key = step.cache_key
    record.remote_dir = remote_dir
    record.remote_job_id = "777"
    context.store.upsert_job(record)
    context.store.save_run(
        RunRecord(
            run_id="resume-timeout",
            platform=platform,
            material_fingerprint=plan.material_fingerprint,
            plan_fingerprint=plan.fingerprint,
            local_dir=str(context.runs("resume-timeout")),
            plan=json.loads(plan.model_dump_json()),
        )
    )

    original = SlurmAdapter.__init__

    def patched(self, spec, *, name="slurm", transport=None):
        original(self, spec, name=name, transport=transport or remote)

    monkeypatch.setattr(SlurmAdapter, "__init__", patched, raising=True)

    from assayer.cli.commands.status import run_status

    assert (
        run_status(
            context,
            console=_console(),
            run_id="resume-timeout",
            poll=True,
            write_results=False,
        )
        == 0
    )
    job = context.store.load_job("resume-timeout", step.id)
    assert job is not None
    assert job.state is JobState.RUNNING, f"应自动续算并重新提交，实际 {job.state}"
    events = context.store.events("resume-timeout")
    assert any(event.reason.startswith("resume_submitted") for event in events)
    incar = (remote.root / remote_dir / "INCAR").read_text(encoding="utf-8")
    assert re.search(r"^ISTART\s*=\s*1", incar, re.MULTILINE)


# ---------------------------------------------------------------------------
# 4) 容错：断点探测/取输入断网 → 记 resume_error、状态不动、不提交（T5）
# ---------------------------------------------------------------------------


def _audit_actions(context) -> list[dict]:
    path = context.audit_log
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_resume_decision_error_is_audited_without_state_change(
    context, remote, local_adapter, monkeypatch
):
    plan, engine = _make_plan(context)
    files = _fresh_files(engine, plan.steps[0])
    remote_dir = "runs/resume-run/relax_ions"
    _write_remote(remote, remote_dir, files)
    machine, step = _register_suspended_job(
        context, plan, run_id="resume-run", remote_dir=remote_dir
    )

    def _boom(*_args, **_kwargs):
        raise ConnectionError("断网（注入）")

    monkeypatch.setattr(local_adapter, "stat_remote_files", _boom)
    outcomes = _run_resume(context, machine, local_adapter)

    assert [outcome.action for outcome in outcomes] == ["skipped"]
    job = context.store.load_job("resume-run", step.id)
    assert job is not None and job.state is JobState.SUSPENDED, "断网时状态不该推进"
    actions = [entry["action"] for entry in _audit_actions(context)]
    assert "resume_error" in actions, "每作业的续算决策失败必须留审计"
    assert not any("nohup" in command for command in remote.commands), "断网时不该提交"
