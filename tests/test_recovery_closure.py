"""P2-07 恢复闭环的验收：提交窗口崩溃后"自动补提交 / 认领 / 待对账"三条路。

判据（对应 P2 阶段审查报告 D1/D2/D3）：

1. ``--dry-run`` **不写**状态库（以前会留下没有运行记录的 RENDERED 作业）；
2. 崩溃在 ``sbatch`` **之前**（远端没有提交标记）→ ``status --all --poll`` 自动补提交，
   每个作业恰好一次成功提交；
3. 崩溃在 ``sbatch`` **之后**（标记里有作业号、本地没写）→ 自动认领，不重复提交；
4. ``sbatch`` 结果不明（标记里没有作业号）→ **不许**自动重提，记
   ``reconcile_required``、退出码 1，由 ``assayer reconcile`` 认领或明确重提；
5. ``reconcile`` 是唯一的人工出口：默认只列清单，``--adopt``/``--resubmit`` 才动手。
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from assayer.cli.commands.fetch import run_fetch
from assayer.cli.commands.reconcile import run_reconcile
from assayer.cli.commands.status import run_status
from assayer.cli.commands.submit import remote_dir_for, run_submit
from assayer.cli.common import load_request
from assayer.cli.context import AppContext
from assayer.models.plan import ExecutionPlan
from assayer.models.records import RunRecord
from assayer.models.state import JobState
from assayer.planner.plan import Planner
from assayer.state.machine import ConcurrentTransitionError, JobStateMachine
from fake_remote import FakeTransport

REQUEST = Path(__file__).resolve().parent.parent / "examples" / "Si2_relax.yaml"


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def _console() -> Console:
    return Console(file=io.StringIO(), width=160, force_terminal=False)


def _plan(context: AppContext, *, platform: str = "local", run_id: str) -> ExecutionPlan:
    request = load_request(REQUEST, platform=platform)
    spec = context.platform(platform)
    engine = context.engine(spec.engine, platform=spec.name)
    return Planner(context.registry, spec, engine, scoring=context.scoring).plan(
        request, request_id=run_id
    )


def _write_plan(plan: ExecutionPlan, directory: Path) -> Path:
    path = directory / f"{plan.request_id}.plan.json"
    path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    return path


def _patch_local_transport(monkeypatch, transports: dict[str, FakeTransport]) -> None:
    from assayer.platforms.local.adapter import LocalAdapter

    original = LocalAdapter.__init__

    def patched(self, spec, *, name="local", transport=None):
        original(self, spec, name=name, transport=transport or transports[spec.name])

    monkeypatch.setattr(LocalAdapter, "__init__", patched, raising=True)


def _seed_run(context: AppContext, plan: ExecutionPlan, states: dict[str, JobState]) -> None:
    """造出"控制器在提交中途被杀"留下的库内状态（运行行已写、作业停在半路）。"""
    spec = context.platform(plan.platform)
    context.store.save_run(
        RunRecord(
            run_id=plan.request_id,
            platform=plan.platform,
            material_fingerprint=plan.material_fingerprint,
            plan_fingerprint=plan.fingerprint,
            local_dir=str(context.runs(plan.request_id)),
            plan=json.loads(plan.model_dump_json()),
            metadata={},
        )
    )
    machine = JobStateMachine(plan.request_id, context.store, platform=spec.name)
    for step in plan.steps:
        machine.ensure_job(step.id, cache_key=step.cache_key)
        machine.transition(step.id, JobState.PLANNED, reason="seed：计划已产出")
        machine.transition(step.id, JobState.RENDERED, reason="seed：已经渲染")
        if states[step.id] is JobState.UPLOADED:
            machine.transition(step.id, JobState.UPLOADED, reason="seed：上传完成")
        record = machine.record(step.id)
        record.remote_dir = remote_dir_for(spec, plan.request_id, step)
        context.store.upsert_job(record)


def _write_marker(
    transport: FakeTransport,
    remote_dir: str,
    *,
    token: str,
    job_id: str | None,
    action: str = "restart",
) -> None:
    payload = {
        "schema": "assayer.submit/1",
        "token": token,
        "run_id": "seed",
        "step_id": "seed",
        "action": action,
        "attempt": 2,
        "plan_fingerprint": "",
        "remote_job_id": job_id,
        "at": "2026-11-21T00:00:00Z",
    }
    directory = transport._resolve(remote_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / ".assayer_submit.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _audit_actions(context: AppContext) -> list[dict[str, Any]]:
    path = context.audit_log
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _poll_all(context: AppContext) -> int:
    return run_status(context, console=_console(), show_all=True, poll=True)


def _job_of(context: AppContext, run_id: str, step_id: str) -> Any:
    return context.store.load_job(run_id, step_id)


def _seed_submitted(
    context: AppContext,
    plan: ExecutionPlan,
    *,
    state: JobState = JobState.RUNNING,
    job_id: str = "777",
) -> None:
    """造出"作业已经提交、还没判定"的库内状态（RUNNING，带远端作业号）。"""
    _seed_run(context, plan, {step.id: JobState.UPLOADED for step in plan.steps})
    machine = JobStateMachine(plan.request_id, context.store, platform=plan.platform)
    for step in plan.steps:
        machine.transition(
            step.id, state, remote_job_id=job_id, reason="seed：已在远端运行", evidence={}
        )


def _write_outputs(transport: FakeTransport, remote_dir: str, *, outcar: str, status: str) -> None:
    directory = transport._resolve(remote_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "OUTCAR").write_text(outcar, encoding="utf-8")
    (directory / ".assayer_status").write_text(status, encoding="utf-8")


# ---------------------------------------------------------------------------
# 1) --dry-run 不写状态
# ---------------------------------------------------------------------------


def test_dry_run_writes_no_state(context, tmp_path, monkeypatch):
    transport = FakeTransport(tmp_path / "remote")
    _patch_local_transport(monkeypatch, {"local": transport})
    plan = _plan(context, run_id="dry-run-clean")
    plan_path = _write_plan(plan, tmp_path)

    code = run_submit(
        context,
        console=_console(),
        plan_path=str(plan_path),
        yes=True,
        dry_run=True,
    )

    assert code == 0
    assert context.store.list_runs() == [], "--dry-run 不该写运行记录"
    assert context.store.load_all_jobs() == [], "--dry-run 不该写作业状态"
    assert transport.submits == [] and transport.uploads == [], "--dry-run 不该碰远端"
    # 渲染产物仍然落在本地运行目录里（dry-run 的意义）
    rendered = list(context.runs(plan.request_id).iterdir())
    assert rendered, "dry-run 应该把渲染结果落盘"
    # 之后再跑 --all --poll 是干净的（以前这里会永久报"运行记录缺失"）
    assert _poll_all(context) == 0


# ---------------------------------------------------------------------------
# 2) sbatch 之前崩溃 → 自动补提交
# ---------------------------------------------------------------------------


def test_crash_before_sbatch_is_resubmitted_on_takeover(context, tmp_path, monkeypatch):
    transport = FakeTransport(tmp_path / "remote")
    _patch_local_transport(monkeypatch, {"local": transport})
    plan = _plan(context, run_id="crash-before-sbatch")
    _seed_run(context, plan, {step.id: JobState.RENDERED for step in plan.steps})

    code = _poll_all(context)

    assert code == 0, "运行记录已在，接管不该再报失败"
    jobs = context.store.load_jobs(plan.request_id)
    assert len(jobs) == len(plan.steps)
    for job in jobs:
        assert job.state is JobState.QUEUED, job.step_id
        assert job.remote_job_id, "补提交后必须记下远端作业号"
    assert len(transport.submits) == len(plan.steps), "每个作业恰好提交一次"
    actions = [entry["action"] for entry in _audit_actions(context)]
    assert actions.count("submit_recovered") == len(plan.steps)


# ---------------------------------------------------------------------------
# 3) sbatch 之后崩溃（标记里有作业号）→ 自动认领
# ---------------------------------------------------------------------------


def test_marker_with_job_id_is_adopted_without_resubmitting(context, tmp_path, monkeypatch):
    transport = FakeTransport(tmp_path / "remote")
    _patch_local_transport(monkeypatch, {"local": transport})
    plan = _plan(context, run_id="crash-after-sbatch")
    _seed_run(context, plan, {step.id: JobState.UPLOADED for step in plan.steps})
    spec = context.platform("local")
    for step in plan.steps:
        _write_marker(
            transport,
            remote_dir_for(spec, plan.request_id, step),
            token=f"tok-{step.step_name}",
            job_id="555",
        )

    code = _poll_all(context)

    assert code == 0
    for step in plan.steps:
        job = _job_of(context, plan.request_id, step.id)
        assert job is not None
        assert job.state is JobState.QUEUED, step.id
        assert job.remote_job_id == "555", step.id
        assert job.evidence.get("adopted"), step.id
        assert not job.evidence.get("submit_uncertain"), step.id
    assert transport.submits == [], "认领已有作业时一次都不许再提交"
    actions = [entry["action"] for entry in _audit_actions(context)]
    assert actions.count("submit_adopted") == len(plan.steps)


# ---------------------------------------------------------------------------
# 4) sbatch 结果不明（标记里没有作业号）→ 停手待对账
# ---------------------------------------------------------------------------


def test_marker_without_job_id_blocks_auto_resubmit_until_reconcile(context, tmp_path, monkeypatch):
    transport = FakeTransport(tmp_path / "remote")
    _patch_local_transport(monkeypatch, {"local": transport})
    plan = _plan(context, run_id="uncertain-submit")
    _seed_run(context, plan, {step.id: JobState.UPLOADED for step in plan.steps})
    spec = context.platform("local")
    for step in plan.steps:
        _write_marker(
            transport,
            remote_dir_for(spec, plan.request_id, step),
            token=f"tok-{step.step_name}",
            job_id=None,
        )

    code = _poll_all(context)

    assert code == 1, "提交状态不明必须以非零退出码报出来"
    assert transport.submits == [], "状态不明时一次都不许自动重提"
    for step in plan.steps:
        job = _job_of(context, plan.request_id, step.id)
        assert job is not None and job.state is JobState.UPLOADED, step.id
        assert job.evidence.get("submit_uncertain", {}).get("token") == f"tok-{step.step_name}"
    actions = [entry["action"] for entry in _audit_actions(context)]
    assert actions.count("reconcile_required") == len(plan.steps)

    # 同一状态再轮询：仍然报 1，但不重复刷审计
    assert _poll_all(context) == 1
    actions = [entry["action"] for entry in _audit_actions(context)]
    assert actions.count("reconcile_required") == len(plan.steps)

    # reconcile 默认只列清单（返回 1 表示有待裁决项），不动状态、不提交
    assert run_reconcile(context, console=_console(), run_id=plan.request_id) == 1
    assert transport.submits == []

    # 操作者查到远端作业号 → --adopt 认领
    step = plan.steps[0]
    assert (
        run_reconcile(
            context,
            console=_console(),
            run_id=plan.request_id,
            adopt=[f"{step.id}=777"],
        )
        == 0
    )
    adopted = _job_of(context, plan.request_id, step.id)
    assert adopted is not None
    assert adopted.state is JobState.QUEUED
    assert adopted.remote_job_id == "777"
    assert not adopted.evidence.get("submit_uncertain")
    assert transport.submits == [], "认领仍不许重新提交"


# ---------------------------------------------------------------------------
# 5) reconcile --resubmit：操作者确认远端没有作业 → 恰好提交一次
# ---------------------------------------------------------------------------


def test_reconcile_resubmit_submits_exactly_once(context, tmp_path, monkeypatch):
    transport = FakeTransport(tmp_path / "remote")
    _patch_local_transport(monkeypatch, {"local": transport})
    plan = _plan(context, run_id="reconcile-resubmit")
    _seed_run(context, plan, {step.id: JobState.RENDERED for step in plan.steps})
    step = plan.steps[0]

    code = run_reconcile(context, console=_console(), run_id=plan.request_id, resubmit=[step.id])

    assert code == 0
    job = _job_of(context, plan.request_id, step.id)
    assert job is not None and job.state is JobState.QUEUED
    assert job.remote_job_id
    assert len(transport.submits) == 1, "重提只提交这一个作业"
    actions = [entry["action"] for entry in _audit_actions(context)]
    assert actions.count("reconcile_resubmit") == 1
    # 其余作业没被碰
    others = [j for j in context.store.load_jobs(plan.request_id) if j.step_id != step.id]
    assert all(other.state is JobState.RENDERED for other in others)


# ---------------------------------------------------------------------------
# 6) fetch：没有调度器证据时**拒绝判定**，不再把收敛作业判成 FAILED
# ---------------------------------------------------------------------------


def test_fetch_refuses_to_judge_without_scheduler_state(
    context, tmp_path, monkeypatch, outcar_converged, assayer_status_ok
):
    transport = FakeTransport(tmp_path / "remote")  # 调度器一律 UNKNOWN
    _patch_local_transport(monkeypatch, {"generic_slurm": transport})
    plan = _plan(context, platform="generic_slurm", run_id="fetch-unknown")
    _seed_submitted(context, plan)
    spec = context.platform("generic_slurm")
    for step in plan.steps:
        _write_outputs(
            transport,
            remote_dir_for(spec, plan.request_id, step),
            outcar=outcar_converged,
            status=assayer_status_ok,
        )

    code = run_fetch(context, console=_console(), run_id=plan.request_id)

    assert code == 1, "拿不到调度器状态时必须报失败，而不是猜"
    for step in plan.steps:
        job = _job_of(context, plan.request_id, step.id)
        assert job is not None and job.state is JobState.RUNNING, "不许落 FAILED 终态"
    assert context.store.list_results(plan.request_id) == [], "状态不明时不写结果库"
    actions = [entry["action"] for entry in _audit_actions(context)]
    assert actions.count("fetch_state_unknown") == len(plan.steps)
    assert context.store.list_failures(plan.request_id), "失败原因要落库，便于排查"


def test_fetch_prefers_fresh_scheduler_state_over_stale_evidence(
    context, tmp_path, monkeypatch, outcar_converged, assayer_status_ok
):
    transport = FakeTransport(tmp_path / "remote", scheduler_states={"777": "COMPLETED"})
    _patch_local_transport(monkeypatch, {"generic_slurm": transport})
    plan = _plan(context, platform="generic_slurm", run_id="fetch-fresh")
    _seed_submitted(context, plan)
    machine = JobStateMachine(plan.request_id, context.store, platform=plan.platform)
    for step in plan.steps:
        # 上一次轮询留下的旧证据与事实相反；fetch 应信"现查"的调度器状态
        _write_outputs(
            transport,
            remote_dir_for(context.platform("generic_slurm"), plan.request_id, step),
            outcar=outcar_converged,
            status=assayer_status_ok,
        )
        machine.merge_evidence(step.id, {"scheduler_state": "FAILED"})

    code = run_fetch(context, console=_console(), run_id=plan.request_id)

    assert code == 0
    for step in plan.steps:
        job = _job_of(context, plan.request_id, step.id)
        assert job is not None and job.state is JobState.SUCCEEDED, step.id
        assert context.cache.has(step.cache_key), "收敛结果应写入 CAS"


# ---------------------------------------------------------------------------
# 7) 并发互斥：运行级租约 + 条件更新
# ---------------------------------------------------------------------------


def test_lease_is_exclusive_and_expires(context):
    assert context.store.acquire_lease("run-lease", owner="a", ttl_seconds=600) is True
    assert context.store.acquire_lease("run-lease", owner="b", ttl_seconds=600) is False
    assert context.store.lease_owner("run-lease") == "a"
    # 同一个持有者可以续租
    assert context.store.acquire_lease("run-lease", owner="a", ttl_seconds=600) is True

    assert context.store.acquire_lease("run-expired", owner="a", ttl_seconds=-1) is True
    assert context.store.acquire_lease("run-expired", owner="b", ttl_seconds=600) is True
    assert context.store.lease_owner("run-expired") == "b"
    context.store.release_lease("run-expired", owner="b")
    assert context.store.lease_owner("run-expired") is None


def test_conditional_job_update_detects_concurrent_writer(context, monkeypatch):
    plan = _plan(context, run_id="concurrent-write")
    _seed_run(context, plan, {step.id: JobState.RENDERED for step in plan.steps})
    step = plan.steps[0]
    stale = context.store.load_job(plan.request_id, step.id)
    assert stale is not None
    winner = context.store.load_job(plan.request_id, step.id)
    assert winner is not None
    winner.state = JobState.UPLOADED
    context.store.upsert_job(winner)  # 另一个控制器抢先写了
    stale.state = JobState.UPLOADED
    assert context.store.update_job(stale, expected_state=JobState.RENDERED) is False

    # 状态机走的就是这条条件更新：写不进去就抛并发异常，而不是覆盖别人的结果
    machine = JobStateMachine(plan.request_id, context.store)
    monkeypatch.setattr(context.store, "update_job", lambda *a, **k: False)
    with pytest.raises(ConcurrentTransitionError):
        machine.transition(step.id, JobState.QUEUED, reason="应被并发检测拦下")


def test_status_all_poll_skips_run_with_live_lease(context, tmp_path, monkeypatch):
    transport = FakeTransport(tmp_path / "remote")
    _patch_local_transport(monkeypatch, {"local": transport})
    plan = _plan(context, run_id="leased-run")
    _seed_run(context, plan, {step.id: JobState.RENDERED for step in plan.steps})
    assert context.store.acquire_lease(plan.request_id, owner="other-controller", ttl_seconds=600)

    code = _poll_all(context)

    assert code == 0, "别人正在接管不是失败，只是本轮让路"
    assert transport.commands == [], "跳过时不该连远端"
    assert transport.submits == []
    for step in plan.steps:
        job = _job_of(context, plan.request_id, step.id)
        assert job is not None and job.state is JobState.RENDERED, "别人的运行不该被我们改"
    actions = [entry["action"] for entry in _audit_actions(context)]
    assert actions.count("takeover_skipped") == 1


def test_orphan_jobs_without_run_record_are_reported_not_ignored(context, tmp_path, monkeypatch):
    """旧版本崩在提交中途留下的"作业有行、运行无行"：必须报出来，不能静默。"""
    transport = FakeTransport(tmp_path / "remote")
    _patch_local_transport(monkeypatch, {"local": transport})
    plan = _plan(context, run_id="orphan-run")
    _seed_run(context, plan, {step.id: JobState.RENDERED for step in plan.steps})
    with context.store.transaction() as cursor:
        cursor.execute("DELETE FROM runs WHERE run_id = ?", (plan.request_id,))

    code = _poll_all(context)

    assert code == 1, "运行记录缺失是结构性失败，必须以非零退出码报出来"
    assert transport.commands == [], "运行记录都没有，不该去连远端"
    actions = [entry["action"] for entry in _audit_actions(context)]
    assert actions.count("takeover_failed") == 1
