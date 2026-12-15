"""P2-06 故障注入验收：kill 作业 / 断网注入 → 自动恢复且不重复计算。

任务清单 P2-06 的判据：**人为 kill 作业与断网注入，均能自动恢复且不产生重复计算**。
交付物：故障注入脚本/清单（``assayer/scripts/fault_injection.py`` 按场景跑这里的用例）。

四类注入，全部离线可跑（假远端 + 调度器状态 + 按命令注入异常）：

1. **kill 作业**：调度器报 TIMEOUT / NODE_FAIL / PREEMPTED → ``SUSPENDED`` →
   断点续算（就地重提、**不**重传 GB 级 WAVECAR/CHGCAR、每个作业只提交一次）；
2. **轮询期断网**：一次网络错误不把控制器带崩——状态不推进、留 ``poll_failed``
   审计与 ``poll_error`` 证据，下一轮 ``status --poll`` 自动恢复并只写一次结果；
3. **续算提交期断网**：提交失败落 ``TO_RETRY``（不算重复提交），下一轮降级为
   全新计算并恢复，全程每个作业只有**一次成功提交**；
4. **重复提交保护**：相同输入二次提交命中 CAS ⇒ 0 个作业被提交（不重复计算）。
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from rich.console import Console

from assayer.cli.commands.reconcile import run_reconcile
from assayer.cli.commands.status import run_status
from assayer.cli.commands.submit import run_submit
from assayer.cli.common import load_request
from assayer.cli.context import AppContext
from assayer.models.plan import ExecutionPlan
from assayer.models.state import JobState
from assayer.planner.plan import Planner
from fake_remote import FakeTransport
from fault_injection import Fault, FaultyTransport

REQUEST = Path(__file__).resolve().parent.parent / "examples" / "Si2_relax.yaml"


def _console() -> Console:
    return Console(file=io.StringIO(), width=160, force_terminal=False)


def _plan(
    context: AppContext,
    *,
    platform: str,
    run_id: str,
    use_cache: bool = True,
) -> ExecutionPlan:
    request = load_request(REQUEST, platform=platform)
    spec = context.platform(platform)
    engine = context.engine(spec.engine, platform=spec.name)
    return Planner(
        context.registry,
        spec,
        engine,
        scoring=context.scoring,
        cache_lookup=context.cached_result,
    ).plan(request, request_id=run_id, use_cache=use_cache)


def _write_plan(plan: ExecutionPlan, directory: Path) -> Path:
    path = directory / f"{plan.request_id}.plan.json"
    path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    return path


def _submit(context: AppContext, plan: ExecutionPlan, tmp_path: Path) -> int:
    plan_path = _write_plan(plan, tmp_path)
    return run_submit(
        context,
        console=_console(),
        input_path=None,
        plan_path=str(plan_path),
        platform=None,
        only=None,
        yes=True,
        dry_run=False,
        force=False,
    )


def _patch_transport(monkeypatch, transports: dict[str, FakeTransport]) -> None:
    """让所有 local 系适配器（含 SlurmAdapter）用 ``transports[平台名]``。"""
    from assayer.platforms.local.adapter import LocalAdapter

    original = LocalAdapter.__init__

    def patched(self, spec, *, name="local", transport=None):
        original(self, spec, name=name, transport=transport or transports[spec.name])

    monkeypatch.setattr(LocalAdapter, "__init__", patched, raising=True)


def _mark_running(context: AppContext, run_id: str, plan: ExecutionPlan) -> None:
    """把作业推到 RUNNING（模拟"调度器已经看到它跑起来"，kill 都发生在运行中）。"""
    from assayer.state.machine import JobStateMachine

    machine = JobStateMachine(run_id, context.store, platform=plan.platform)
    for step in plan.steps:
        machine.transition(step.id, JobState.RUNNING, reason="测试前置：调度器已看到 RUNNING")


def _remote_outputs(transport: FakeTransport, remote_dir: str, *, outcar: str, status: str) -> None:
    directory = transport._resolve(remote_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "OUTCAR").write_text(outcar, encoding="utf-8")
    (directory / ".assayer_status").write_text(status, encoding="utf-8")


def _write_checkpoints(transport: FakeTransport, remote_dir: str) -> None:
    """造断点文件：CONTCAR + 电子断点（WAVECAR/CHGCAR）；INCAR/KPOINTS 由 submit 上传过。"""
    directory = transport._resolve(remote_dir)
    (directory / "CONTCAR").write_text("Si2 contcar (placeholder)\n1.0\n0 2.7 2.7\n", "utf-8")
    (directory / "WAVECAR").write_bytes(b"WAVECAR-placeholder")
    (directory / "CHGCAR").write_text("CHGCAR\n", encoding="utf-8")


def _job_of(context: AppContext, run_id: str, step_id: str):
    return context.store.load_job(run_id, step_id)


def _audit_actions(context: AppContext) -> list[dict]:
    path = context.audit_log
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# ---------------------------------------------------------------------------
# 1) kill 作业 → 断点续算，不重传断点、不重复提交
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scheduler_state", "expected_trigger"),
    [("TIMEOUT", "other"), ("NODE_FAIL", "other"), ("PREEMPTED", "preempted")],
)
def test_kill_job_resumes_in_place_without_reuploading_checkpoints(
    context, tmp_path, monkeypatch, scheduler_state, expected_trigger
):
    transport = FaultyTransport(tmp_path / "remote", scheduler_states={"424242": scheduler_state})
    _patch_transport(monkeypatch, {"generic_slurm": transport})
    run_id = f"kill-{scheduler_state.lower()}"
    plan = _plan(context, platform="generic_slurm", run_id=run_id)
    assert _submit(context, plan, tmp_path) == 0
    _mark_running(context, run_id, plan)
    for step in plan.steps:
        job = _job_of(context, run_id, step.id)
        assert job is not None and job.remote_dir
        _write_checkpoints(transport, job.remote_dir)

    transport.uploads.clear()
    transport.submits.clear()
    code = run_status(context, console=_console(), run_id=run_id, poll=True)

    assert code == 0, "kill 后的自动续算不应失败"
    for step in plan.steps:
        job = _job_of(context, run_id, step.id)
        assert job is not None and job.state is JobState.RUNNING, step.id
        attempts = job.evidence.get("resume_attempts") or []
        assert attempts and attempts[-1]["trigger"] == expected_trigger
        assert not job.evidence.get("restart"), "能续算就不该降级为全新计算"
        assert not context.cache.has(step.cache_key), "作业还没算完，不应有 CAS 条目"
        incar = (transport._resolve(job.remote_dir) / "INCAR").read_text(encoding="utf-8")
        assert "ISTART" in incar, "续算必须带 ISTART（读 WAVECAR）"

    # 不重传断点：续算上传只含输入/脚本/请求清单，不含 GB 级 WAVECAR/CHGCAR
    assert transport.uploads, "续算应重新上传输入"
    for upload in transport.uploads:
        assert "WAVECAR" not in upload["files"], upload
        assert "CHGCAR" not in upload["files"], upload
        assert "INCAR" in upload["files"], upload
    # 不重复提交：每个作业只重新提交一次
    assert len(transport.submits) == len(plan.steps)


# ---------------------------------------------------------------------------
# 2) 轮询期断网 → 不崩，下一轮自动恢复并只写一次结果
# ---------------------------------------------------------------------------


def test_network_drop_during_poll_recovers_on_next_round(
    context, tmp_path, monkeypatch, outcar_converged, assayer_status_ok
):
    transport = FaultyTransport(
        tmp_path / "remote", faults=[Fault(match=".assayer_status", remaining=1)]
    )
    _patch_transport(monkeypatch, {"local": transport})
    run_id = "net-poll"
    plan = _plan(context, platform="local", run_id=run_id)
    assert _submit(context, plan, tmp_path) == 0
    for step in plan.steps:
        job = _job_of(context, run_id, step.id)
        assert job is not None and job.remote_dir
        _remote_outputs(
            transport, job.remote_dir, outcar=outcar_converged, status=assayer_status_ok
        )

    code1 = run_status(context, console=_console(), run_id=run_id, poll=True)

    assert code1 == 1, "断网的那一轮要以非 0 退出（让人看得见），但不能崩"
    assert transport.injected, "故障必须真的注入到轮询路径"
    assert any(entry["action"] == "poll_failed" for entry in _audit_actions(context))
    jobs = [_job_of(context, run_id, step.id) for step in plan.steps]
    assert any(job is not None and "poll_error" in job.evidence for job in jobs)

    code2 = run_status(context, console=_console(), run_id=run_id, poll=True)

    assert code2 == 0, "下一轮断网恢复后应正常收敛"
    final = [_job_of(context, run_id, step.id) for step in plan.steps]
    assert all(job is not None and job.state is JobState.SUCCEEDED for job in final)
    results = context.store.list_results(run_id)
    assert len(results) == len(plan.steps), "每个作业只写一次结果（不重复计算）"
    for step in plan.steps:
        assert context.cache.has(step.cache_key)


# ---------------------------------------------------------------------------
# 3) 续算提交期断网 → TO_RETRY → 标记无作业号 → 停手待对账 → reconcile 重提一次
# ---------------------------------------------------------------------------


def test_network_drop_during_resume_submit_stops_and_waits_for_reconcile(
    context, tmp_path, monkeypatch
):
    transport = FaultyTransport(tmp_path / "remote", scheduler_states={"424242": "TIMEOUT"})
    _patch_transport(monkeypatch, {"generic_slurm": transport})
    run_id = "net-resume"
    plan = _plan(context, platform="generic_slurm", run_id=run_id)
    assert _submit(context, plan, tmp_path) == 0
    for step in plan.steps:
        job = _job_of(context, run_id, step.id)
        assert job is not None and job.remote_dir
        _write_checkpoints(transport, job.remote_dir)
    # 提交成功之后才注入：续算的 sbatch 全部断网（初始提交已经完成）
    transport.submits.clear()
    transport.faults.append(Fault(match="sbatch --parsable", remaining=len(plan.steps)))

    code1 = run_status(context, console=_console(), run_id=run_id, poll=True)

    assert code1 == 0, "续算提交失败由控制器内部消化（记审计），不该把轮询打崩"
    for step in plan.steps:
        job = _job_of(context, run_id, step.id)
        assert job is not None and job.state is JobState.TO_RETRY, step.id
    assert transport.submits == [], "失败的提交不算一次（不产生重复作业）"
    actions = [entry["action"] for entry in _audit_actions(context)]
    assert actions.count("resume_failed") == len(plan.steps)

    # P2-07：sbatch 报错但响应可能已丢——提交标记里没有作业号，控制器**不得**自动重提，
    # 而是记 reconcile_required、以退出码 1 交给操作者裁决。
    code2 = run_status(context, console=_console(), run_id=run_id, poll=True)

    assert code2 == 1, "提交状态不明的作业必须让命令以非零退出码报出来"
    for step in plan.steps:
        job = _job_of(context, run_id, step.id)
        assert job is not None and job.state is JobState.TO_RETRY, step.id
        assert job.evidence.get("submit_uncertain"), step.id
    assert transport.submits == [], "状态不明时一次都不许自动重提"
    actions = [entry["action"] for entry in _audit_actions(context)]
    assert actions.count("reconcile_required") == len(plan.steps)

    # 操作者确认远端没有这些作业 → reconcile --resubmit → 每个作业恰好一次成功提交
    for step in plan.steps:
        assert run_reconcile(context, console=_console(), run_id=run_id, resubmit=[step.id]) == 0
    for step in plan.steps:
        job = _job_of(context, run_id, step.id)
        assert job is not None and job.state is JobState.QUEUED, step.id
        assert not job.evidence.get("submit_uncertain"), step.id
        incar = (transport._resolve(job.remote_dir) / "INCAR").read_text(encoding="utf-8")
        assert "ISTART" not in incar, "降级后必须是不读断点的全新计算"
    assert len(transport.submits) == len(plan.steps), "每个作业只有一次成功提交（无重复）"
    actions = [entry["action"] for entry in _audit_actions(context)]
    assert actions.count("reconcile_resubmit") == len(plan.steps)


# ---------------------------------------------------------------------------
# 4) 重复提交保护：命中 CAS ⇒ 0 个作业被提交
# ---------------------------------------------------------------------------


def test_cache_hit_prevents_duplicate_computation(
    context, tmp_path, monkeypatch, outcar_converged, assayer_status_ok
):
    transport = FakeTransport(tmp_path / "remote")
    _patch_transport(monkeypatch, {"local": transport})
    first = _plan(context, platform="local", run_id="dup-a")
    assert _submit(context, first, tmp_path) == 0
    for step in first.steps:
        job = _job_of(context, "dup-a", step.id)
        assert job is not None and job.remote_dir
        _remote_outputs(
            transport, job.remote_dir, outcar=outcar_converged, status=assayer_status_ok
        )
    assert run_status(context, console=_console(), run_id="dup-a", poll=True) == 0
    assert len(context.store.list_results("dup-a")) == len(first.steps)
    submits_before = len(transport.submits)

    second = _plan(context, platform="local", run_id="dup-b")
    assert all(step.cache_hit for step in second.steps), "相同输入应全部命中 CAS"
    assert _submit(context, second, tmp_path) == 0

    assert len(transport.submits) == submits_before, "命中 CAS 时不得再提交（不重复计算）"
    assert context.store.list_results("dup-b") == [], "没有新计算就不该有新结果"


# ---------------------------------------------------------------------------
# 5) 拉回期断网 → fetch_failed 审计、退出码 1、状态与结果不变（T5）
# ---------------------------------------------------------------------------


def test_fetch_collect_failure_is_audited_and_retryable(
    context, tmp_path, monkeypatch, outcar_converged, assayer_status_ok
):
    from assayer.cli.commands.fetch import run_fetch
    from assayer.platforms.slurm.adapter import SlurmAdapter

    transport = FaultyTransport(tmp_path / "remote", scheduler_states={"424242": "COMPLETED"})
    _patch_transport(monkeypatch, {"generic_slurm": transport})
    run_id = "fetch-drop"
    plan = _plan(context, platform="generic_slurm", run_id=run_id)
    assert _submit(context, plan, tmp_path) == 0
    for step in plan.steps:
        job = _job_of(context, run_id, step.id)
        assert job is not None and job.remote_dir
        _remote_outputs(
            transport, job.remote_dir, outcar=outcar_converged, status=assayer_status_ok
        )

    def _drop(self, *_args, **_kwargs):
        raise ConnectionError("断网（注入）")

    monkeypatch.setattr(SlurmAdapter, "collect_outputs", _drop)
    code = run_fetch(context, console=_console(), run_id=run_id)

    assert code == 1, "拉回失败要让命令以非零退出码报出来"
    actions = [entry["action"] for entry in _audit_actions(context)]
    assert actions.count("fetch_failed") == len(plan.steps)
    for step in plan.steps:
        job = _job_of(context, run_id, step.id)
        assert job is not None and job.state is JobState.QUEUED, "拉回失败不该推进状态"
    assert context.store.list_results(run_id) == [], "没拉回文件就不该写结果库"
