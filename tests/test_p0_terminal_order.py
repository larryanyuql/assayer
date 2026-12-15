"""P0 终态判定顺序的端到端验收（代码审查 2026-12-13 的 B-4/B-7，任务清单 T4）。

钉住三条纪律，全部走"假远端 + 真命令链路"（复用 ``fake_remote.py`` 与
``test_e2e_integration.py``/``test_fault_injection.py`` 的夹具口径）：

1. **B-4**：调度器 ``COMPLETED`` 不抢先落 ``SUCCEEDED``——终态一律延后给三源
   判定（``apply_convergence``），所以"COMPLETED + 未收敛 OUTCAR"最终是
   ``FAILED``、失败记录 1 条、退出码非 0、**没有任何被吞掉的非法转移**；
   ``CANCELLED`` 直接落 ``CANCELLED`` 且跳过三源判定；``NODE_FAIL`` 归
   ``SUSPENDED`` 走续算/重排（不能被 ``except`` 静默吞掉）。
2. **B-7**：作业还在 ``RUNNING`` 时 ``fetch`` **拒绝判定**（状态不变、退出码
   1、失败记录写明"拒绝"而不是"判死"），随后调度器 ``COMPLETED`` + 收敛
   OUTCAR 时 ``status --poll`` + ``fetch`` 仍能把结果收回来。
3. **同族**：``fetch`` 未收敛不再绕过 ``apply_convergence`` 直接落 FAILED——
   ``TIMEOUT`` 归 ``SUSPENDED``（断点续算归因保留）。

断言的不是状态字段本身，而是"失败记录条数、退出码、审计证据、结果可回收"
这条完整链路（审查 §七 T4 的口径）。
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from rich.console import Console

from assayer.cli.commands.fetch import run_fetch
from assayer.cli.commands.status import run_status
from assayer.cli.commands.submit import run_submit
from assayer.cli.common import load_request
from assayer.cli.context import AppContext, build_context
from assayer.models.plan import ExecutionPlan
from assayer.models.state import JobState
from assayer.planner.plan import Planner
from assayer.state.machine import JobStateMachine
from fake_remote import FakeTransport

REQUEST = Path(__file__).resolve().parent.parent / "examples" / "Si2_relax.yaml"


def _console() -> Console:
    return Console(file=io.StringIO(), width=160, force_terminal=False)


def _plan(context: AppContext, *, platform: str, run_id: str) -> ExecutionPlan:
    request = load_request(REQUEST, platform=platform)
    spec = context.platform(platform)
    engine = context.engine(spec.engine, platform=spec.name)
    return Planner(context.registry, spec, engine).plan(request, request_id=run_id)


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
    """把作业推到 RUNNING——B-4 的真实场景是"运行中拿到调度器终态"。"""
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


def _audit_actions(context: AppContext) -> list[dict[str, Any]]:
    path = context.audit_log
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _assert_no_swallowed_illegal_transition(job) -> None:
    """旧缺陷的指纹：非法转移被吞成 poll_error/skipped_transition 证据。

    B-4 修复后这两类证据都不该出现在"调度器报终态"的路径上——终态判定要么
    成功落库，要么以失败记录 + 审计 + 非零退出码报出来。
    """
    assert "poll_error" not in (job.evidence or {}), job.evidence.get("poll_error")
    assert "skipped_transition" not in (job.evidence or {}), job.evidence.get("skipped_transition")


def _transition_states(context: AppContext, run_id: str, step_id: str) -> list[JobState]:
    """状态转移轨迹（剔除 P2-04 双落盘混进同一张表的审计行）。"""
    return [
        event.to_state
        for event in context.store.events(run_id, step_id)
        if "action" not in (event.evidence or {})
    ]


# ---------------------------------------------------------------------------
# B-4①：调度器 COMPLETED + 未收敛 OUTCAR → FAILED、失败记录 1 条、退出码非 0
# ---------------------------------------------------------------------------


def test_scheduler_completed_not_converged_fails_terminally(
    context, tmp_path, monkeypatch, outcar_not_converged, assayer_status_ok
):
    transport = FakeTransport(tmp_path / "remote", scheduler_states={"424242": "COMPLETED"})
    _patch_transport(monkeypatch, {"generic_slurm": transport})
    run_id = "b4-completed"
    plan = _plan(context, platform="generic_slurm", run_id=run_id)
    assert _submit(context, plan, tmp_path) == 0
    _mark_running(context, run_id, plan)
    for step in plan.steps:
        job = _job_of(context, run_id, step.id)
        assert job is not None and job.remote_dir
        _remote_outputs(
            transport, job.remote_dir, outcar=outcar_not_converged, status=assayer_status_ok
        )

    code = run_status(context, console=_console(), run_id=run_id, poll=True)

    assert code != 0, "未收敛落 FAILED 必须从退出码上看得见（无人值守判据）"
    failures = context.store.list_failures(run_id)
    assert len(failures) == len(plan.steps), "每个未收敛作业恰好一条失败记录"
    assert context.store.list_results(run_id) == [], "未收敛不写结果库（全局判据 4）"
    for step in plan.steps:
        job = _job_of(context, run_id, step.id)
        assert job is not None
        assert job.state is JobState.FAILED, (step.id, job.state)
        _assert_no_swallowed_illegal_transition(job)
        # 延后判定的证据链：终态被记下来、交给三源判定裁决
        assert job.evidence.get("scheduler_terminal") == "COMPLETED"
        assert job.evidence.get("deferred_to_convergence") is True
        assert job.evidence.get("convergence", {}).get("converged") is False
        # 轨迹：… → QUEUED → RUNNING → FAILED（终态只能从运行态给出）
        to_states = _transition_states(context, run_id, step.id)
        assert to_states[-2:] == [JobState.RUNNING, JobState.FAILED]
        assert JobState.SUCCEEDED not in to_states, "不得先落 SUCCEEDED 再改判"
    assert any("收敛" in entry["reason"] for entry in failures)


# ---------------------------------------------------------------------------
# B-4②：调度器 CANCELLED → 直接落 CANCELLED、跳过三源判定、不撞非法转移
# ---------------------------------------------------------------------------


def test_scheduler_cancelled_lands_cancelled_without_judging(
    context, tmp_path, monkeypatch, outcar_not_converged, assayer_status_ok
):
    transport = FakeTransport(tmp_path / "remote", scheduler_states={"424242": "CANCELLED"})
    _patch_transport(monkeypatch, {"generic_slurm": transport})
    run_id = "b4-cancelled"
    plan = _plan(context, platform="generic_slurm", run_id=run_id)
    assert _submit(context, plan, tmp_path) == 0
    _mark_running(context, run_id, plan)
    for step in plan.steps:
        job = _job_of(context, run_id, step.id)
        assert job is not None and job.remote_dir
        # 远端就算有输出也不该被拿来判定：取消的作业没有完整证据
        _remote_outputs(
            transport, job.remote_dir, outcar=outcar_not_converged, status=assayer_status_ok
        )

    code = run_status(context, console=_console(), run_id=run_id, poll=True)

    assert code != 0, "被取消的作业要以非零退出码报出来"
    for step in plan.steps:
        job = _job_of(context, run_id, step.id)
        assert job is not None
        assert job.state is JobState.CANCELLED, (step.id, job.state)
        _assert_no_swallowed_illegal_transition(job)
        # 跳过三源判定的证据：没有 convergence 记录，失败原因写明"取消"
        assert "convergence" not in (job.evidence or {})
        to_states = _transition_states(context, run_id, step.id)
        assert to_states[-1] is JobState.CANCELLED
        assert JobState.FAILED not in to_states
    failures = context.store.list_failures(run_id)
    assert len(failures) == len(plan.steps)
    assert all("CANCELLED" in entry["reason"] for entry in failures)
    actions = [entry["action"] for entry in _audit_actions(context)]
    assert actions.count("job_cancelled") == len(plan.steps)
    assert context.store.list_results(run_id) == []


# ---------------------------------------------------------------------------
# B-4③：调度器 NODE_FAIL → SUSPENDED 续算/重排，有审计、不被 except 吞掉
# ---------------------------------------------------------------------------


def test_scheduler_node_fail_suspends_and_resumes(
    context, tmp_path, monkeypatch, outcar_not_converged, assayer_status_ok
):
    transport = FakeTransport(tmp_path / "remote", scheduler_states={"424242": "NODE_FAIL"})
    _patch_transport(monkeypatch, {"generic_slurm": transport})
    run_id = "b4-nodefail"
    plan = _plan(context, platform="generic_slurm", run_id=run_id)
    assert _submit(context, plan, tmp_path) == 0
    _mark_running(context, run_id, plan)
    for step in plan.steps:
        job = _job_of(context, run_id, step.id)
        assert job is not None and job.remote_dir
        _remote_outputs(
            transport, job.remote_dir, outcar=outcar_not_converged, status=assayer_status_ok
        )
        _write_checkpoints(transport, job.remote_dir)

    code = run_status(context, console=_console(), run_id=run_id, poll=True)

    assert code == 0, "NODE_FAIL 归 SUSPENDED 由自动续算接管，不算本轮失败"
    actions = [entry["action"] for entry in _audit_actions(context)]
    assert "resume_submitted" in actions, "续算/重排必须有审计"
    for step in plan.steps:
        job = _job_of(context, run_id, step.id)
        assert job is not None
        # 可续算/重排状态：断点兼容 → 原地续算（RUNNING）；不兼容也会走
        # TO_RETRY → RETRY → QUEUED。禁止的是"停在原地一动不动"。
        assert job.state in {JobState.RUNNING, JobState.QUEUED, JobState.RETRY}, (
            step.id,
            job.state,
        )
        assert job.state is not JobState.FAILED, "节点故障先续算/重排，不直接判死"
        _assert_no_swallowed_illegal_transition(job)
        assert job.evidence.get("scheduler_terminal") == "NODE_FAIL"
        assert job.evidence.get("deferred_to_convergence") is True
        assert job.evidence.get("resume_attempts"), "续算痕迹要落证据"
        to_states = _transition_states(context, run_id, step.id)
        # 轨迹经过 SUSPENDED（设计文档 §6：被抢占/墙钟耗尽/节点故障 → SUSPENDED）
        assert JobState.SUSPENDED in to_states, to_states
        assert JobState.FAILED not in to_states


# ---------------------------------------------------------------------------
# B-7：作业 RUNNING 时 fetch 拒绝判定；随后 COMPLETED + 收敛仍能收回结果
# ---------------------------------------------------------------------------


def test_fetch_refuses_running_job_then_recovers_result(
    context, tmp_path, monkeypatch, outcar_converged, assayer_status_ok
):
    transport = FakeTransport(tmp_path / "remote", scheduler_states={"424242": "RUNNING"})
    _patch_transport(monkeypatch, {"generic_slurm": transport})
    run_id = "b7-fetch"
    plan = _plan(context, platform="generic_slurm", run_id=run_id)
    assert _submit(context, plan, tmp_path) == 0
    _mark_running(context, run_id, plan)
    for step in plan.steps:
        job = _job_of(context, run_id, step.id)
        assert job is not None and job.remote_dir
        _remote_outputs(
            transport, job.remote_dir, outcar=outcar_converged, status=assayer_status_ok
        )

    # ── 作业还在跑：fetch 必须拒绝判定，不许把本地账本写死 ──
    code = run_fetch(context, console=_console(), run_id=run_id)

    assert code == 1, "拒绝判定要以非零退出码报出来"
    actions = [entry["action"] for entry in _audit_actions(context)]
    assert actions.count("fetch_not_terminal") == len(plan.steps)
    for step in plan.steps:
        job = _job_of(context, run_id, step.id)
        assert job is not None
        assert job.state is JobState.RUNNING, (step.id, job.state)
        assert "convergence" not in (job.evidence or {}), "没判定过就不该有判定证据"
    failures = context.store.list_failures(run_id)
    assert len(failures) == len(plan.steps)
    for entry in failures:
        evidence = json.loads(entry.get("evidence") or "{}")
        assert evidence.get("refused") == "not_terminal", entry
        assert "拒绝判定" in entry["reason"], entry
    assert context.store.list_results(run_id) == []
    for step in plan.steps:
        assert not context.cache.has(step.cache_key), "没判定就不写 CAS"

    # ── 远端算完了（调度器 COMPLETED + 收敛 OUTCAR 已在远端）→ 结果要能收回 ──
    transport.scheduler_states["424242"] = "COMPLETED"
    code = run_status(context, console=_console(), run_id=run_id, poll=True)

    assert code == 0
    for step in plan.steps:
        job = _job_of(context, run_id, step.id)
        assert job is not None and job.state is JobState.SUCCEEDED, (step.id, job.state)
        _assert_no_swallowed_illegal_transition(job)
    results = context.store.list_results(run_id)
    assert len(results) == len(plan.steps), "被拒绝过的作业随后必须能收回结果"
    for step in plan.steps:
        assert context.cache.has(step.cache_key)

    # fetch 复跑：合法路径复核 + 产物回放，不产生重复结果
    assert run_fetch(context, console=_console(), run_id=run_id) == 0
    assert len(context.store.list_results(run_id)) == len(plan.steps)


# ---------------------------------------------------------------------------
# B-7 同族：fetch 未收敛走 apply_convergence——TIMEOUT 归 SUSPENDED（续算归因）
# ---------------------------------------------------------------------------


def test_fetch_not_converged_timeout_goes_suspended_not_failed(
    context, tmp_path, monkeypatch, outcar_not_converged, assayer_status_ok
):
    transport = FakeTransport(tmp_path / "remote", scheduler_states={"424242": "TIMEOUT"})
    _patch_transport(monkeypatch, {"generic_slurm": transport})
    run_id = "b7-timeout"
    plan = _plan(context, platform="generic_slurm", run_id=run_id)
    assert _submit(context, plan, tmp_path) == 0
    _mark_running(context, run_id, plan)
    for step in plan.steps:
        job = _job_of(context, run_id, step.id)
        assert job is not None and job.remote_dir
        _remote_outputs(
            transport, job.remote_dir, outcar=outcar_not_converged, status=assayer_status_ok
        )

    code = run_fetch(context, console=_console(), run_id=run_id)

    assert code == 0, "SUSPENDED 是可续算中间态，不算 fetch 失败"
    for step in plan.steps:
        job = _job_of(context, run_id, step.id)
        assert job is not None
        assert job.state is JobState.SUSPENDED, (step.id, job.state)
        assert job.evidence.get("scheduler_state") == "TIMEOUT"
        assert job.evidence.get("convergence", {}).get("converged") is False
        assert "skipped_transition" not in (job.evidence or {})
    assert context.store.list_results(run_id) == []
    assert len(context.store.list_failures(run_id)) == len(plan.steps)
    actions = [entry["action"] for entry in _audit_actions(context)]
    assert actions.count("fetch_not_converged") == len(plan.steps)


# ---------------------------------------------------------------------------
# 状态机层：调度器已报终态、作业仍停在 QUEUED —— apply_convergence 兜住
# ---------------------------------------------------------------------------


def test_apply_convergence_decides_from_queued_with_scheduler_terminal(tmp_path):
    """无调度器平台（心跳一次就绪）最常见的形状：作业还在 QUEUED，心跳说 COMPLETED。"""
    from assayer.models.result import ConvergenceEvidence, ConvergenceReport
    from assayer.state.store import JobStore

    with JobStore(tmp_path / "state.db") as store:
        machine = JobStateMachine("defer-run", store)
        machine.ensure_job("relax", cache_key="a" * 64)
        for target in (JobState.PLANNED, JobState.RENDERED, JobState.UPLOADED, JobState.QUEUED):
            machine.transition("relax", target, reason="x")
        machine.merge_evidence("relax", {"scheduler_state": "COMPLETED"})

        converged = ConvergenceReport(
            converged=True,
            sources_used=("scheduler", "exit_code", "outcar"),
            evidence=(
                ConvergenceEvidence(source="scheduler", detail="COMPLETED", positive=True),
                ConvergenceEvidence(source="exit_code", detail="0", value=0, positive=True),
                ConvergenceEvidence(source="outcar", detail="收敛", positive=True),
            ),
            reason="三源一致",
        )
        result = machine.apply_convergence("relax", converged)
        assert result.state is JobState.SUCCEEDED
        to_states = [event.to_state for event in store.events("defer-run", "relax")]
        # 轨迹补一条带原因的 RUNNING（设计文档 §6：终态只能从运行态给出）
        assert to_states[-2:] == [JobState.RUNNING, JobState.SUCCEEDED]

        # 未收敛的同一个形状 → FAILED，同样从 RUNNING 落，不撞非法转移
        machine2 = JobStateMachine("defer-run2", store)
        machine2.ensure_job("relax", cache_key="b" * 64)
        for target in (JobState.PLANNED, JobState.RENDERED, JobState.UPLOADED, JobState.QUEUED):
            machine2.transition("relax", target, reason="x")
        machine2.merge_evidence("relax", {"scheduler_state": "COMPLETED"})
        not_converged = converged.model_copy(update={"converged": False, "reason": "OUTCAR 未收敛"})
        result2 = machine2.apply_convergence("relax", not_converged)
        assert result2.state is JobState.FAILED
        to_states2 = [event.to_state for event in store.events("defer-run2", "relax")]
        assert to_states2[-2:] == [JobState.RUNNING, JobState.FAILED]
        assert JobState.SUCCEEDED not in to_states2


def test_crash_restarted_controller_still_recovers_after_refused_fetch(
    context, tmp_path, monkeypatch, outcar_converged, assayer_status_ok
):
    """被拒绝的 fetch 不留终态 ⇒ 控制器重启（--all --poll）也能接管并收回结果。"""
    transport = FakeTransport(tmp_path / "remote", scheduler_states={"424242": "RUNNING"})
    _patch_transport(monkeypatch, {"generic_slurm": transport})
    run_id = "b7-restart"
    plan = _plan(context, platform="generic_slurm", run_id=run_id)
    assert _submit(context, plan, tmp_path) == 0
    _mark_running(context, run_id, plan)
    for step in plan.steps:
        job = _job_of(context, run_id, step.id)
        assert job is not None and job.remote_dir
        _remote_outputs(
            transport, job.remote_dir, outcar=outcar_converged, status=assayer_status_ok
        )

    assert run_fetch(context, console=_console(), run_id=run_id) == 1

    # 控制器"重启"：全新 AppContext（新 SQLite 连接 / 空内存态），调度器已 COMPLETED
    transport.scheduler_states["424242"] = "COMPLETED"
    restarted = build_context()
    code = run_status(restarted, console=_console(), show_all=True, poll=True)

    assert code == 0
    for step in plan.steps:
        job = _job_of(restarted, run_id, step.id)
        assert job is not None and job.state is JobState.SUCCEEDED, (step.id, job.state)
    assert len(restarted.store.list_results(run_id)) == len(plan.steps)
