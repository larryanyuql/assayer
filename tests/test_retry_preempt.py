"""P2-03 抢占识别 + 可配置重试配额的验收。

任务清单 P2-03 的判据：**抢占重排不占用重试配额；重试上限生效**。交付物要求
「重试策略 + ``scontrol show job`` Preempted 检测」。

四层验收，全部离线可跑：

1. **配置层**：``PlatformSpec.retry`` 的三个预算（默认值 + YAML 覆盖 + 平台实例）；
2. **抢占识别**：``scontrol show job`` 解析（值里有空格也切得对）、当前抢占与历史
   PreemptTime 的区分、``local`` 平台没有这一路证据；
3. **控制器**：抢占重排不吃重试配额、重试配额用尽落 ``FAILED``、就地续算上限可配置、
   抢占安全阀单独生效；
4. **``status --poll`` 接线**：``squeues`` 说 RUNNING 但 ``scontrol`` 说 PREEMPTED 时
   能正确归到 SUSPENDED 并自动重排（且记审计）；只有历史 PreemptTime 时不误判。
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import pytest
from rich.console import Console

from assayer.cli.commands.resume import resume_suspended_jobs
from assayer.cli.common import files_from_render_output, load_request, render_step
from assayer.models.plan import ExecutionPlan, PlanStep
from assayer.models.platform import PlatformSpec, RetryPolicy, SSHConfig
from assayer.models.records import RunRecord
from assayer.models.result import ConvergenceEvidence, ConvergenceReport
from assayer.models.state import JobState
from assayer.planner.plan import Planner
from assayer.state.machine import JobStateMachine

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

#: 一段真实的 ``scontrol show job`` 输出（字段值里带空格，专测解析器；用户名已脱敏）。
SCONTROL_PREEMPTED = (
    "JobId=777 JobName=Si2_relax\n"
    "   UserId=user(1000) GroupId=user(1000) MCS_label=N/A\n"
    "   JobState=PREEMPTED Reason=Preempted Dependency=(null)\n"
    "   Requeue=1 Restarts=0 RestartCnt=1 ExitCode=0:15\n"
    "   PreemptTime=2026-11-20T12:00:00 SuspendTime=None\n"
)

SCONTROL_RUNNING_WITH_HISTORY = (
    "JobId=888 JobName=Si2_scf\n"
    "   JobState=RUNNING Reason=None Dependency=(null)\n"
    "   Requeue=1 Restarts=2 RestartCnt=2 ExitCode=0:0\n"
    "   PreemptTime=2026-11-19T08:30:00 SuspendTime=None\n"
)


def _console() -> Console:
    return Console(file=io.StringIO(), width=160, force_terminal=False)


def _make_plan(context, *, platform: str = "local", run_id: str = "retry-run"):
    request = load_request(REQUEST, platform=platform)
    spec = context.platform(request.platform)
    engine = context.engine(spec.engine, platform=spec.name)
    plan = Planner(context.registry, spec, engine, scoring=context.scoring).plan(
        request, request_id=run_id
    )
    return plan, engine


def _fresh_files(engine, step: PlanStep) -> dict[str, str | bytes]:
    return files_from_render_output(render_step(engine, step), step)


def _write_remote(
    transport,
    remote_dir: str,
    files: dict[str, str | bytes],
    *,
    previous_incar: str | None = None,
) -> Path:
    directory = transport.root / remote_dir
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "INCAR").write_text(previous_incar or str(files["INCAR"]), encoding="utf-8")
    (directory / "KPOINTS").write_text(str(files["KPOINTS"]), encoding="utf-8")
    (directory / "CONTCAR").write_text(str(files["POSCAR"]), encoding="utf-8")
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


def _save_run(context, plan: ExecutionPlan, run_id: str) -> None:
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


def _register_suspended(
    context,
    plan: ExecutionPlan,
    *,
    run_id: str,
    remote_dir: str,
    scheduler_state: str,
    evidence: dict | None = None,
    remote_job_id: str | None = None,
) -> tuple[JobStateMachine, PlanStep]:
    """把一个作业登记成"运行中被打断"的 ``SUSPENDED`` 状态（原因由调度器状态决定）。"""
    step = plan.steps[0]
    machine = JobStateMachine(run_id, context.store, platform=plan.platform)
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
    if remote_job_id:
        record.remote_job_id = remote_job_id
    context.store.upsert_job(record)
    machine.merge_evidence(step.id, {"scheduler_state": scheduler_state})
    machine.apply_convergence(step.id, STOPPED_REPORT)
    assert machine.record(step.id).state is JobState.SUSPENDED, "前置条件：作业应停在 SUSPENDED"
    if evidence:
        machine.merge_evidence(step.id, evidence)
    _save_run(context, plan, run_id)
    return machine, step


@pytest.fixture
def remote(tmp_path):
    from fake_remote import FakeTransport

    return FakeTransport(tmp_path / "remote")


def _register_running(
    context,
    plan: ExecutionPlan,
    *,
    run_id: str,
    remote_dir: str,
    remote_job_id: str,
    scheduler_state: str = "RUNNING",
) -> tuple[JobStateMachine, PlanStep]:
    """把一个作业登记成"提交后正在跑"的 ``RUNNING`` 状态（status 轮询用）。"""
    step = plan.steps[0]
    machine = JobStateMachine(run_id, context.store, platform=plan.platform)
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
    record.remote_job_id = remote_job_id
    context.store.upsert_job(record)
    machine.merge_evidence(step.id, {"scheduler_state": scheduler_state})
    _save_run(context, plan, run_id)
    return machine, step


@pytest.fixture
def local_adapter(context, remote):
    from assayer.platforms.local.adapter import LocalAdapter

    return LocalAdapter(context.platform("local"), name="local", transport=remote)


def _run_resume(context, machine, adapter, *, policy: RetryPolicy | None, spec=None):
    return resume_suspended_jobs(
        context,
        machine,
        console=_console(),
        adapter=adapter,
        policy=policy,
        spec=spec,
    )


# ---------------------------------------------------------------------------
# 1) 配置：可配置配额
# ---------------------------------------------------------------------------


def test_retry_policy_defaults_are_conservative():
    policy = RetryPolicy()
    assert policy.max_retries == 3
    assert policy.max_resume_attempts == 3
    # 抢占安全阀比重试配额大：正常抢占不该很快触发人工介入
    assert policy.max_preemption_resumes == 20


def test_platform_spec_carries_retry_policy():
    spec = PlatformSpec(
        name="t",
        connection=SSHConfig(host="h"),
        retry=RetryPolicy(max_retries=1, max_resume_attempts=2, max_preemption_resumes=5),
    )
    assert spec.retry.max_retries == 1
    assert spec.retry.max_resume_attempts == 2
    assert spec.retry.max_preemption_resumes == 5

    # 不写 retry: 段也要有默认值（存量平台配置不必改）
    bare = PlatformSpec(name="bare", connection=SSHConfig(host="h"))
    assert bare.retry == RetryPolicy()


def test_builtin_platform_yaml_exposes_retry_policy(context):
    assert not context.warnings, f"平台配置应全部可解析：{context.warnings}"
    for name in ("generic_slurm", "generic_pbs", "local"):
        spec = context.platform(name)
        assert spec.retry.max_retries == 3, name
        assert spec.retry.max_resume_attempts == 3, name
        assert spec.retry.max_preemption_resumes == 20, name


def test_retry_policy_rejects_negative_quota():
    with pytest.raises(ValueError):
        RetryPolicy(max_retries=-1)
    with pytest.raises(ValueError):
        RetryPolicy(max_preemption_resumes=0)


# ---------------------------------------------------------------------------
# 2) 抢占识别：scontrol show job
# ---------------------------------------------------------------------------


def test_parse_scontrol_keeps_values_with_spaces():
    from assayer.platforms.slurm.adapter import parse_scontrol

    fields = parse_scontrol(
        "JobId=1 JobState=RUNNING Reason=JobHeldUser by admin Dependency=(null) PreemptTime=None"
    )
    assert fields["JobId"] == "1"
    assert fields["JobState"] == "RUNNING"
    assert fields["Reason"] == "JobHeldUser by admin"
    assert fields["PreemptTime"] == "None"


def test_inspect_job_detects_current_preemption(remote):
    from assayer.platforms.slurm.adapter import SlurmAdapter

    remote.scontrol_records["777"] = SCONTROL_PREEMPTED
    spec = PlatformSpec(name="s", connection=SSHConfig(host="h"), scheduler="slurm")
    adapter = SlurmAdapter(spec, name="s", transport=remote)

    details = adapter.inspect_job("777")

    assert details is not None
    assert details.state == "PREEMPTED"
    assert details.preempted is True
    assert details.preempt_time == "2026-11-20T12:00:00"
    assert details.restart_count == 1
    assert details.exit_code == "0:15"
    assert "抢占" in details.summary


def test_inspect_job_treats_preempt_time_as_history_when_running(remote):
    """``PreemptTime`` 有值但作业已被调度器拉起（RUNNING）⇒ 不算"当前被抢占"。"""
    from assayer.platforms.slurm.adapter import SlurmAdapter

    remote.scontrol_records["888"] = SCONTROL_RUNNING_WITH_HISTORY
    spec = PlatformSpec(name="s", connection=SSHConfig(host="h"), scheduler="slurm")
    adapter = SlurmAdapter(spec, name="s", transport=remote)

    details = adapter.inspect_job("888")

    assert details is not None
    assert details.state == "RUNNING"
    assert details.preempted is False
    assert details.preempt_time == "2026-11-19T08:30:00"
    assert details.restart_count == 2


def test_inspect_job_returns_none_without_scontrol_output(remote):
    from assayer.platforms.slurm.adapter import SlurmAdapter

    spec = PlatformSpec(name="s", connection=SSHConfig(host="h"), scheduler="slurm")
    adapter = SlurmAdapter(spec, name="s", transport=remote)
    assert adapter.inspect_job("999") is None


def test_local_adapter_has_no_scheduler_details(local_adapter):
    """没有调度器的平台拿不到 scontrol 证据：返回 None，调用方不许据此推断。"""
    assert local_adapter.inspect_job("1") is None


# ---------------------------------------------------------------------------
# 3) 控制器：抢占不占重试配额 / 重试上限生效
# ---------------------------------------------------------------------------


def test_preemption_resume_does_not_consume_retry_quota(context, remote, local_adapter):
    """重试配额已用尽（3/3）时，被抢占的作业仍然可以重排——抢占不占该配额。"""
    plan, engine = _make_plan(context)
    files = _fresh_files(engine, plan.steps[0])
    remote_dir = "runs/preempt/relax_ions"
    _write_remote(remote, remote_dir, files)
    machine, step = _register_suspended(
        context,
        plan,
        run_id="preempt",
        remote_dir=remote_dir,
        scheduler_state="PREEMPTED",
        evidence={"retry_events": [{"at": "2026-11-20T00:00:00Z"}] * 3},
    )

    outcomes = _run_resume(context, machine, local_adapter, policy=RetryPolicy(max_retries=3))

    assert [outcome.action for outcome in outcomes] == ["resumed"]
    assert outcomes[0].trigger == "preempted"
    job = context.store.load_job("preempt", step.id)
    assert job is not None and job.state is JobState.RUNNING
    assert len(job.evidence["preemption_resumes"]) == 1
    assert len(job.evidence["retry_events"]) == 3, "抢占重排不得追加 retry_events"
    attempts = job.evidence["resume_attempts"]
    assert attempts[-1]["trigger"] == "preempted"
    events = context.store.events("preempt")
    assert any(event.reason.startswith("resume_submitted") for event in events)


def test_preemption_downgrade_is_charged_to_preemption_budget(context, remote, local_adapter):
    """抢占打断、但断点不兼容 ⇒ 降级重算：算一次抢占重排，仍不吃重试配额。"""
    plan, engine = _make_plan(context)
    step = plan.steps[0]
    files = _fresh_files(engine, step)
    remote_dir = "runs/preempt-bad/relax_ions"
    changed = re.sub(r"ENCUT\s*=\s*[0-9.]+", "ENCUT        = 999.0", str(files["INCAR"]))
    _write_remote(remote, remote_dir, files, previous_incar=changed)
    machine, step = _register_suspended(
        context, plan, run_id="preempt-bad", remote_dir=remote_dir, scheduler_state="PREEMPTED"
    )

    outcomes = _run_resume(context, machine, local_adapter, policy=RetryPolicy(max_retries=0))

    assert [outcome.action for outcome in outcomes] == ["restarted"]
    job = context.store.load_job("preempt-bad", step.id)
    assert job is not None and job.state is JobState.QUEUED
    assert len(job.evidence["preemption_resumes"]) == 1
    assert not job.evidence.get("retry_events"), "抢占触发的降级重算不得消耗重试配额"


def test_retry_quota_exhausted_fails_terminally(context, remote, local_adapter):
    """非抢占原因把重试配额用尽 ⇒ 落 FAILED + 失败记录 + 审计，不无限重排。"""
    plan, engine = _make_plan(context)
    files = _fresh_files(engine, plan.steps[0])
    remote_dir = "runs/exhausted/relax_ions"
    _write_remote(remote, remote_dir, files)
    machine, step = _register_suspended(
        context,
        plan,
        run_id="exhausted",
        remote_dir=remote_dir,
        scheduler_state="TIMEOUT",
        evidence={"retry_events": [{"at": "2026-11-20T00:00:00Z"}] * 2},
    )

    outcomes = _run_resume(context, machine, local_adapter, policy=RetryPolicy(max_retries=2))

    assert [outcome.action for outcome in outcomes] == ["failed"]
    assert "重试配额" in outcomes[0].detail
    job = context.store.load_job("exhausted", step.id)
    assert job is not None and job.state is JobState.FAILED
    failures = context.store.list_failures("exhausted")
    assert failures and "重试配额" in failures[0]["reason"]
    events = context.store.events("exhausted")
    assert any(event.reason.startswith("retry_exhausted") for event in events)
    assert not (remote.root / remote_dir / "job.slurm").exists(), "超限后不得再提交"


def test_retry_quota_is_configurable(context, remote, local_adapter):
    """``max_retries=0`` ⇒ 第一次被打断就直接停（配置真的生效，而不是写死 3）。"""
    plan, engine = _make_plan(context)
    files = _fresh_files(engine, plan.steps[0])
    remote_dir = "runs/quota-zero/relax_ions"
    _write_remote(remote, remote_dir, files)
    machine, step = _register_suspended(
        context, plan, run_id="quota-zero", remote_dir=remote_dir, scheduler_state="TIMEOUT"
    )

    outcomes = _run_resume(context, machine, local_adapter, policy=RetryPolicy(max_retries=0))

    assert [outcome.action for outcome in outcomes] == ["failed"]
    assert context.store.load_job("quota-zero", step.id).state is JobState.FAILED


def test_platform_retry_policy_governs_resume(context, remote, local_adapter):
    """不显式传 policy 时，用的是平台配置里的 ``retry``（而不是模块默认值）。"""
    plan, engine = _make_plan(context)
    files = _fresh_files(engine, plan.steps[0])
    remote_dir = "runs/spec-policy/relax_ions"
    _write_remote(remote, remote_dir, files)
    machine, step = _register_suspended(
        context, plan, run_id="spec-policy", remote_dir=remote_dir, scheduler_state="TIMEOUT"
    )
    spec = context.platform("local").model_copy(update={"retry": RetryPolicy(max_retries=0)})

    outcomes = _run_resume(context, machine, local_adapter, policy=None, spec=spec)

    assert [outcome.action for outcome in outcomes] == ["failed"]
    assert context.store.load_job("spec-policy", step.id).state is JobState.FAILED


def test_max_resume_attempts_is_configurable(context, remote, local_adapter):
    """就地续算上限可配置：``max_resume_attempts=1`` 时第二次被打断就降级重算。"""
    plan, engine = _make_plan(context)
    files = _fresh_files(engine, plan.steps[0])
    remote_dir = "runs/resume-cap/relax_ions"
    _write_remote(remote, remote_dir, files)
    machine, step = _register_suspended(
        context,
        plan,
        run_id="resume-cap",
        remote_dir=remote_dir,
        scheduler_state="TIMEOUT",
        evidence={"resume_attempts": [{"at": "2026-11-20T00:00:00Z", "trigger": "other"}]},
    )

    outcomes = _run_resume(
        context,
        machine,
        local_adapter,
        policy=RetryPolicy(max_retries=3, max_resume_attempts=1),
    )

    assert [outcome.action for outcome in outcomes] == ["restarted"]
    assert "上限" in outcomes[0].detail
    job = context.store.load_job("resume-cap", step.id)
    assert job is not None and job.state is JobState.QUEUED
    assert len(job.evidence["retry_events"]) == 1, "降级重算也要记一次重试"


def test_preemption_safety_valve_fails_after_limit(context, remote, local_adapter):
    """抢占安全阀是独立预算：超过 ``max_preemption_resumes`` 才停，且审计写明。"""
    plan, engine = _make_plan(context)
    files = _fresh_files(engine, plan.steps[0])
    remote_dir = "runs/preempt-cap/relax_ions"
    _write_remote(remote, remote_dir, files)
    machine, step = _register_suspended(
        context,
        plan,
        run_id="preempt-cap",
        remote_dir=remote_dir,
        scheduler_state="PREEMPTED",
        evidence={"preemption_resumes": [{"at": "2026-11-20T00:00:00Z", "action": "resume"}] * 2},
    )

    outcomes = _run_resume(
        context,
        machine,
        local_adapter,
        policy=RetryPolicy(max_retries=3, max_preemption_resumes=2),
    )

    assert [outcome.action for outcome in outcomes] == ["failed"]
    assert "安全阀" in outcomes[0].detail
    job = context.store.load_job("preempt-cap", step.id)
    assert job is not None and job.state is JobState.FAILED
    events = context.store.events("preempt-cap")
    assert any(event.reason.startswith("preemption_cap") for event in events)


# ---------------------------------------------------------------------------
# 4) status --poll：scontrol 抢占检测接线
# ---------------------------------------------------------------------------


def _install_fake_slurm(monkeypatch, remote) -> None:
    from assayer.platforms.slurm.adapter import SlurmAdapter

    original = SlurmAdapter.__init__

    def patched(self, spec, *, name="slurm", transport=None):
        original(self, spec, name=name, transport=transport or remote)

    monkeypatch.setattr(SlurmAdapter, "__init__", patched, raising=True)


def test_status_poll_detects_preemption_via_scontrol(context, tmp_path, monkeypatch):
    """``squeue`` 说 RUNNING，但 ``scontrol`` 说 PREEMPTED ⇒ 归 SUSPENDED 并自动重排。"""
    from assayer.cli.commands.status import run_status
    from fake_remote import FakeTransport

    platform = "generic_slurm"
    plan, engine = _make_plan(context, platform=platform, run_id="preempt-poll")
    step = plan.steps[0]
    files = _fresh_files(engine, step)
    remote_dir = "runs/preempt-poll/relax_ions"
    remote = FakeTransport(
        tmp_path / "remote",
        scheduler_states={"777": "RUNNING"},
        scontrol_records={"777": SCONTROL_PREEMPTED},
    )
    _write_remote(remote, remote_dir, files)
    _register_running(
        context,
        plan,
        run_id="preempt-poll",
        remote_dir=remote_dir,
        remote_job_id="777",
    )
    _install_fake_slurm(monkeypatch, remote)

    assert (
        run_status(
            context,
            console=_console(),
            run_id="preempt-poll",
            poll=True,
            write_results=False,
        )
        == 0
    )

    job = context.store.load_job("preempt-poll", step.id)
    assert job is not None
    assert job.evidence["scontrol"]["preempted"] is True
    assert job.evidence["preempted"]["scheduler_state"] == "PREEMPTED"
    attempts = job.evidence.get("resume_attempts") or []
    assert attempts and attempts[-1]["trigger"] == "preempted", "抢占触发应走抢占预算"
    assert job.state is JobState.RUNNING, "抢占后应自动重排并重新提交"
    events = context.store.events("preempt-poll")
    assert any(event.reason.startswith("preemption_detected") for event in events)
    assert any(event.reason.startswith("resume_submitted") for event in events)


def test_status_poll_does_not_mistake_history_for_preemption(context, tmp_path, monkeypatch):
    """``PreemptTime`` 只是历史（作业已被 SLURM 拉起为 RUNNING）⇒ 不得挂起它。"""
    from assayer.cli.commands.status import run_status
    from fake_remote import FakeTransport

    platform = "generic_slurm"
    plan, engine = _make_plan(context, platform=platform, run_id="preempt-history")
    step = plan.steps[0]
    files = _fresh_files(engine, step)
    remote_dir = "runs/preempt-history/relax_ions"
    remote = FakeTransport(
        tmp_path / "remote",
        scheduler_states={"888": "RUNNING"},
        scontrol_records={"888": SCONTROL_RUNNING_WITH_HISTORY},
    )
    _write_remote(remote, remote_dir, files)
    _register_running(
        context,
        plan,
        run_id="preempt-history",
        remote_dir=remote_dir,
        remote_job_id="888",
    )
    _install_fake_slurm(monkeypatch, remote)

    assert (
        run_status(
            context,
            console=_console(),
            run_id="preempt-history",
            poll=True,
            write_results=False,
        )
        == 0
    )

    job = context.store.load_job("preempt-history", step.id)
    assert job is not None
    assert job.state is JobState.RUNNING
    assert job.evidence["scontrol"]["preempted"] is False
    assert "preempted" not in job.evidence
    assert not job.evidence.get("resume_attempts"), "历史 PreemptTime 不得触发续算"


# ---------------------------------------------------------------------------
# 6) scontrol 抢占细节：suspend 式抢占与 Preempted=Yes 两条分支（T6）
# ---------------------------------------------------------------------------


def test_job_details_detects_suspend_style_preemption():
    from assayer.platforms.slurm.adapter import job_details_from_record, parse_scontrol

    record = parse_scontrol(
        "JobId=777 JobState=SUSPENDED PreemptTime=2026-11-20T12:00:00 Reason=Preempted RestartCnt=0"
    )
    details = job_details_from_record(record, job_id="777")

    assert details.preempted is True, "SUSPENDED + PreemptTime 是 suspend 式抢占"
    assert details.preempt_time == "2026-11-20T12:00:00"
    assert details.state == "SUSPENDED"


def test_job_details_detects_preempted_flag():
    from assayer.platforms.slurm.adapter import job_details_from_record, parse_scontrol

    record = parse_scontrol("JobId=778 JobState=RUNNING Preempted=Yes Reason=Preempted")
    details = job_details_from_record(record, job_id="778")

    assert details.preempted is True, "Preempted=Yes 单独也要认"


def test_job_details_ignores_historical_preempt_time():
    from assayer.platforms.slurm.adapter import job_details_from_record, parse_scontrol

    record = parse_scontrol(
        "JobId=779 JobState=RUNNING PreemptTime=2026-11-20T12:00:00 RestartCnt=1 Reason=None"
    )
    details = job_details_from_record(record, job_id="779")

    assert details.preempted is False, "作业已被重新拉起，历史 PreemptTime 不该误判"
    assert details.preempt_time == "2026-11-20T12:00:00", "历史仍然要留证据"
