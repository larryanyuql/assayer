"""P2-05 崩溃恢复的验收：控制器重启后 ``status --all`` 从 SQLite 重建并接管。

任务清单 P2-05 的判据：**控制器重启后从 SQLite 重建内存态并接管（未终态作业）**。
交付物：``status --all`` 接管路径。

这里的"重启"是**真的换一个进程**：测试先在一个 ``AppContext`` 里提交作业、把远端
造好，然后 ``build_context()`` 造一份**全新的**上下文（新的 SQLite 连接 / 新内存态，
与 CLI 下一次启动等价），再跑 ``status --all --poll``。验收四件事：

1. 不带 ``--poll`` 时**只读**：列出未终态作业，不连任何远端；
2. ``--all --poll`` 从库重建、接管并走完整条判定/落库链路（SUCCEEDED + 结果库 + CAS）；
3. 跨运行、跨平台各用**自己的**适配器（local 与 generic_slurm 混在一个命令里）；
4. 单个运行接管失败不拖垮其它运行，且失败会进审计；重复接管是幂等的。
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from rich.console import Console

from assayer.cli.commands.status import run_status
from assayer.cli.commands.submit import run_submit
from assayer.cli.common import load_request
from assayer.cli.context import AppContext, build_context
from assayer.models.plan import ExecutionPlan
from assayer.models.result import ConvergenceEvidence, ConvergenceReport
from assayer.models.state import JobState
from assayer.planner.plan import Planner
from assayer.state.machine import JobStateMachine
from fake_remote import FakeTransport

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


def _console() -> Console:
    return Console(file=io.StringIO(), width=160, force_terminal=False)


def _plan(context: AppContext, *, platform: str, run_id: str) -> ExecutionPlan:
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


def _submit(context: AppContext, plan: ExecutionPlan, tmp_path: Path) -> None:
    plan_path = _write_plan(plan, tmp_path)
    code = run_submit(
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
    assert code == 0, f"提交失败（exit {code}）"


def _patch_local_transport(monkeypatch, transports: dict[str, FakeTransport]) -> None:
    """让所有 local 系适配器（含 SlurmAdapter）用 ``transports[平台名]``。"""
    from assayer.platforms.local.adapter import LocalAdapter

    original = LocalAdapter.__init__

    def patched(self, spec, *, name="local", transport=None):
        original(self, spec, name=name, transport=transport or transports[spec.name])

    monkeypatch.setattr(LocalAdapter, "__init__", patched, raising=True)


def _remote_outputs(transport: FakeTransport, remote_dir: str, *, outcar: str, status: str) -> None:
    directory = transport._resolve(remote_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "OUTCAR").write_text(outcar, encoding="utf-8")
    (directory / ".assayer_status").write_text(status, encoding="utf-8")


def _restart(context: AppContext) -> AppContext:
    """模拟"控制器进程重启"：新 AppContext / 新 SQLite 连接 / 空内存态。"""
    return build_context()


def _audit_actions(context: AppContext) -> list[dict[str, Any]]:
    path = context.audit_log
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _poll_all(context: AppContext) -> int:
    return run_status(context, console=_console(), show_all=True, poll=True)


# ---------------------------------------------------------------------------
# 1) 只读：不带 --poll 不碰远端
# ---------------------------------------------------------------------------


def test_status_all_without_poll_is_read_only(context, tmp_path, monkeypatch):
    transport = FakeTransport(tmp_path / "remote-local")
    _patch_local_transport(monkeypatch, {"local": transport})
    plan = _plan(context, platform="local", run_id="crash-readonly")
    _submit(context, plan, tmp_path)
    before = list(transport.commands)

    restarted = _restart(context)
    code = run_status(restarted, console=_console(), show_all=True, poll=False)

    assert code == 0
    assert transport.commands == before, "不带 --poll 的 --all 不得连接远端"
    job = restarted.store.load_job("crash-readonly", plan.steps[0].id)
    assert job is not None and job.state is JobState.QUEUED, "只读汇总不得推进状态"
    assert not [
        entry for entry in _audit_actions(restarted) if entry["action"] == "controller_takeover"
    ], "没有接管动作就不该记接管审计"


# ---------------------------------------------------------------------------
# 2) --all --poll：重建 + 接管 + 走完整条判定/落库链路
# ---------------------------------------------------------------------------


def test_status_all_poll_takes_over_and_finishes_job(
    context, tmp_path, monkeypatch, outcar_converged, assayer_status_ok
):
    transport = FakeTransport(tmp_path / "remote-local")
    _patch_local_transport(monkeypatch, {"local": transport})
    plan = _plan(context, platform="local", run_id="crash-takeover")
    _submit(context, plan, tmp_path)
    for step in plan.steps:
        job_before = context.store.load_job("crash-takeover", step.id)
        assert job_before is not None and job_before.remote_dir
        _remote_outputs(
            transport,
            job_before.remote_dir,
            outcar=outcar_converged,
            status=assayer_status_ok,
        )

    restarted = _restart(context)
    code = _poll_all(restarted)

    assert code == 0
    for step in plan.steps:
        job = restarted.store.load_job("crash-takeover", step.id)
        assert job is not None and job.state is JobState.SUCCEEDED, step.id
    results = restarted.store.list_results("crash-takeover")
    assert {record.step_id for record in results} == {step.id for step in plan.steps}
    for step in plan.steps:
        assert restarted.cache.has(step.cache_key), f"接管后也必须把 {step.id} 写进 CAS"

    takeover = [
        entry for entry in _audit_actions(restarted) if entry["action"] == "controller_takeover"
    ]
    assert takeover, "接管动作要进审计（P2-04 双落盘）"
    assert takeover[0]["run_id"] == "crash-takeover"
    assert takeover[0]["jobs"] == sorted(step.id for step in plan.steps)
    assert takeover[0]["platform"] == "local"

    events = restarted.store.events("crash-takeover", plan.steps[0].id)
    assert any("接管" in event.reason for event in events), "接管要在状态事件里留痕"


# ---------------------------------------------------------------------------
# 3) 跨运行、跨平台：每个运行用自己的适配器
# ---------------------------------------------------------------------------


def test_status_all_poll_handles_multiple_runs_and_platforms(
    context, tmp_path, monkeypatch, outcar_converged, assayer_status_ok
):
    transport_local = FakeTransport(tmp_path / "remote-local")
    transport_slurm = FakeTransport(
        tmp_path / "remote-slurm", scheduler_states={"424242": "COMPLETED"}
    )
    _patch_local_transport(
        monkeypatch, {"local": transport_local, "generic_slurm": transport_slurm}
    )

    plan_local = _plan(context, platform="local", run_id="crash-local")
    plan_slurm = _plan(context, platform="generic_slurm", run_id="crash-slurm")
    _submit(context, plan_local, tmp_path)
    _submit(context, plan_slurm, tmp_path)

    for run_id, plan, transport in (
        ("crash-local", plan_local, transport_local),
        ("crash-slurm", plan_slurm, transport_slurm),
    ):
        for step in plan.steps:
            job = context.store.load_job(run_id, step.id)
            assert job is not None and job.remote_dir
            _remote_outputs(
                transport, job.remote_dir, outcar=outcar_converged, status=assayer_status_ok
            )

    restarted = _restart(context)
    code = _poll_all(restarted)

    assert code == 0
    for run_id, plan in (("crash-local", plan_local), ("crash-slurm", plan_slurm)):
        for step in plan.steps:
            job = restarted.store.load_job(run_id, step.id)
            assert job is not None and job.state is JobState.SUCCEEDED, f"{run_id}/{step.id}"
        assert len(restarted.store.list_results(run_id)) == len(plan.steps), run_id
    takeover_runs = {
        entry["run_id"]
        for entry in _audit_actions(restarted)
        if entry["action"] == "controller_takeover"
    }
    assert {"crash-local", "crash-slurm"} <= takeover_runs


# ---------------------------------------------------------------------------
# 4) 幂等 + 失败隔离
# ---------------------------------------------------------------------------


def test_status_all_poll_is_idempotent(
    context, tmp_path, monkeypatch, outcar_converged, assayer_status_ok
):
    """连续两轮接管：每轮都真的接管（不是"无事可做"早退），但状态与结果不重复。"""
    transport = FakeTransport(tmp_path / "remote-local")
    _patch_local_transport(monkeypatch, {"local": transport})
    plan = _plan(context, platform="local", run_id="crash-idempotent")
    _submit(context, plan, tmp_path)
    # 刻意不写远端输出：作业停在 QUEUED，两轮轮询都必须真的接管并查一次远端
    restarted = _restart(context)

    assert _poll_all(restarted) == 0
    commands_after_first = list(transport.commands)
    assert commands_after_first, "第一轮必须查远端（否则这条用例又是空转）"
    takeovers_first = len(
        [e for e in _audit_actions(restarted) if e["action"] == "controller_takeover"]
    )
    assert takeovers_first == 1

    assert _poll_all(restarted) == 0
    assert len(transport.commands) > len(commands_after_first), "第二轮仍要接管同一运行"
    takeovers_second = len(
        [e for e in _audit_actions(restarted) if e["action"] == "controller_takeover"]
    )
    assert takeovers_second == 2, "每个真的接管轮次记一条，既不少记也不重复记"
    jobs = restarted.store.load_jobs(plan.request_id)
    assert all(job.state is JobState.QUEUED for job in jobs), "没有新证据就不该推进状态"
    assert restarted.store.list_results(plan.request_id) == [], "没有收敛证据就不该写结果"


def test_takeover_failure_is_isolated_and_audited(
    context, tmp_path, monkeypatch, outcar_converged, assayer_status_ok
):
    transport_local = FakeTransport(tmp_path / "remote-local")
    transport_broken = FakeTransport(
        tmp_path / "remote-broken", scheduler_states={"424242": "COMPLETED"}
    )

    def _explode(*args, **kwargs):
        raise RuntimeError("传输层断了（故障注入）")

    _patch_local_transport(
        monkeypatch, {"local": transport_local, "generic_slurm": transport_broken}
    )

    plan_ok = _plan(context, platform="local", run_id="crash-ok")
    plan_bad = _plan(context, platform="generic_slurm", run_id="crash-bad")
    _submit(context, plan_ok, tmp_path)
    _submit(context, plan_bad, tmp_path)
    # 提交成功之后才注入传输故障：模拟"远端连不上了"，而不是提不上去
    transport_broken.run = _explode  # type: ignore[assignment]
    job_ok = context.store.load_job("crash-ok", plan_ok.steps[0].id)
    job_bad = context.store.load_job("crash-bad", plan_bad.steps[0].id)
    assert job_ok and job_ok.remote_dir and job_bad and job_bad.remote_dir
    for step in plan_ok.steps:
        record = context.store.load_job("crash-ok", step.id)
        assert record is not None and record.remote_dir
        _remote_outputs(
            transport_local, record.remote_dir, outcar=outcar_converged, status=assayer_status_ok
        )
    for step in plan_bad.steps:
        record = context.store.load_job("crash-bad", step.id)
        assert record is not None and record.remote_dir
        _remote_outputs(
            transport_broken, record.remote_dir, outcar=outcar_converged, status=assayer_status_ok
        )

    restarted = _restart(context)
    code = _poll_all(restarted)

    assert code == 1, "有运行接管失败时退出码必须是非 0"
    for step in plan_ok.steps:
        ok_job = restarted.store.load_job("crash-ok", step.id)
        assert ok_job is not None and ok_job.state is JobState.SUCCEEDED, "别的运行要正常接管"
    # 轮询期断网由 P2-06 降级为"本轮失败、状态不推进"：审计是 poll_failed；
    # 结构性接管失败（记录缺失/未知平台）才是 takeover_failed。两者都算"接管没完成"。
    failures = [
        entry
        for entry in _audit_actions(restarted)
        if entry["action"] in {"takeover_failed", "poll_failed"}
    ]
    assert failures and failures[0]["run_id"] == "crash-bad"
    assert "故障注入" in failures[0]["detail"]


# ---------------------------------------------------------------------------
# 5) 接管不只"看状态"：SUSPENDED 作业在重启后继续走续算
# ---------------------------------------------------------------------------


def test_status_all_poll_resumes_suspended_job_after_restart(context, tmp_path, monkeypatch):
    transport = FakeTransport(tmp_path / "remote-local")
    _patch_local_transport(monkeypatch, {"local": transport})
    plan = _plan(context, platform="local", run_id="crash-resume")
    _submit(context, plan, tmp_path)
    step = plan.steps[0]
    job = context.store.load_job("crash-resume", step.id)
    assert job is not None and job.remote_dir
    directory = transport._resolve(job.remote_dir)
    # 造断点：CONTCAR + 电子断点（WAVECAR/CHGCAR）；INCAR/KPOINTS 由 submit 上传过
    (directory / "CONTCAR").write_text("Si2 contcar (placeholder)\n1.0\n0 2.7 2.7\n", "utf-8")
    (directory / "WAVECAR").write_bytes(b"WAVECAR-placeholder")
    (directory / "CHGCAR").write_text("CHGCAR\n", encoding="utf-8")

    # 把作业推进到"运行中被墙钟掐掉"的 SUSPENDED（模拟崩溃前最后一次落库）
    machine = JobStateMachine("crash-resume", context.store, platform="local")
    machine.merge_evidence(step.id, {"scheduler_state": "TIMEOUT"})
    machine.apply_convergence(step.id, STOPPED_REPORT)
    assert machine.record(step.id).state is JobState.SUSPENDED

    restarted = _restart(context)
    transport.commands.clear()
    code = _poll_all(restarted)

    assert code == 0
    resumed = restarted.store.load_job("crash-resume", step.id)
    assert resumed is not None and resumed.state is JobState.RUNNING, "重启后接管要继续续算"
    # local 平台的作业号按秒生成，可能与原作业号相同——用"重新提交"证据判断，而不是比 id
    assert resumed.evidence.get("resubmitted") is True, "续算应重新提交"
    assert resumed.evidence.get("resume_attempts"), "续算痕迹要落证据"
    actions = {entry["action"] for entry in _audit_actions(restarted)}
    assert {"controller_takeover", "resume_submitted"} <= actions
