"""SLURM 步骤依赖：``sbatch --dependency=afterok``（P3-01 未决项 3）。

**问题**：没有调度器依赖时，下游作业**已经在跑**，只是在一个 ``sleep`` 循环里等上游
产物（``platforms/base.py::render_staging_script``）。这在本机（``test-host`` 直连
``mpirun``、没有调度器）看不出来，但在真集群上是白占一个队列槽：多作业时互相卡死，
而"卡死"看起来只是"还在排队"。

**做法（方案 B：调度器依赖 + 脚本内等待兜底）**：

* ``sbatch --dependency=afterok:<上游作业号>`` 让**调度器**负责等待，不占槽位；
* 脚本里的等待块**保留**——它才是正确性闸门（``CONVERGED=1`` + 产物非空）；
* 依赖只放在 ``sbatch`` 命令行：模板渲染是纯函数，dry-run 期根本没有作业号；
* 依赖记进提交标记与审计，崩溃/续算后能回答"这个下游在等谁"；
* 上游作业号不全（``--only``、CAS 命中跳过、跨 run）就整体退回脚本等待；
* 上游失败/取消后 ``afterok`` 永不满足，调度器给 ``Reason=DependencyNeverSatisfied``，
  必须落 FAILED，不能让作业永远 PENDING。
"""

from __future__ import annotations

import io
import json

import pytest
from rich.console import Console

from assayer.cli.commands.status import run_status
from assayer.cli.commands.submit import remote_dir_for, run_submit
from assayer.cli.common import load_request
from assayer.cli.recovery import MARKER_NAME
from assayer.models.state import JobState
from assayer.planner.plan import Planner
from assayer.platforms.base import PlatformError, staged_products, step_dir_name
from assayer.platforms.slurm.adapter import SlurmAdapter, _dependency_option
from fake_remote import FakeTransport

#: 能带配方是"静态 SCF → 非自洽能带"的两段链，正好是要钉依赖的形状。
BAND_REQUEST = "examples/Si2_band.yaml"


def _console() -> Console:
    return Console(file=io.StringIO(), width=200, force_terminal=False)


def _plan(context, *, run_id: str):
    from pathlib import Path

    request = load_request(
        Path(__file__).resolve().parent.parent / BAND_REQUEST, platform="generic_slurm"
    )
    spec = context.platform("generic_slurm")
    engine = context.engine(spec.engine, platform=spec.name)
    return Planner(
        context.registry,
        spec,
        engine,
        scoring=context.scoring,
        cache_lookup=context.cached_result,
    ).plan(request, request_id=run_id, use_cache=False)


def _submit(context, plan, tmp_path, *, only=None) -> int:
    plan_path = tmp_path / f"{plan.request_id}.plan.json"
    plan_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    return run_submit(
        context,
        console=_console(),
        input_path=None,
        plan_path=str(plan_path),
        platform=None,
        only=only,
        yes=True,
        dry_run=False,
        force=False,
    )


def _patch_transport(monkeypatch, transports: dict[str, FakeTransport]) -> None:
    """让所有 local 系适配器（含 ``SlurmAdapter``）用 ``transports[平台名]``。"""
    from assayer.platforms.local.adapter import LocalAdapter

    original = LocalAdapter.__init__

    def patched(self, spec, *, name="local", transport=None):
        original(self, spec, name=name, transport=transport or transports[spec.name])

    monkeypatch.setattr(LocalAdapter, "__init__", patched, raising=True)


def _sbatch_commands(transport: FakeTransport) -> list[str]:
    return [command for command in transport.submits if "sbatch" in command]


def _command_for(transport: FakeTransport, run_id: str, step) -> str:
    """按远端目录后缀 ``/<run_id>/<step_id>`` 找那一步的 sbatch 命令。

    目录按 **step.id**（含配方名）而不是 step_name：一个 DAG 里同名步骤很常见
    （``structure_optimization:relax_ions`` 与 ``formation_energy:relax_ions``），
    按 step_name 建目录会让两个作业写同一个远端目录（2026-11-22 真实事故）。

    不走 ``str(Path)``：假远端的家目录是 Windows 路径，而远端命令是 POSIX 形态，
    两者混在一起只能按"规范化后的路径后缀"匹配（真实 Linux 上本来就是纯 POSIX）。
    """
    safe_id = "".join(char if char.isalnum() or char in "-_." else "_" for char in step.id)
    wanted = f"/{run_id}/{safe_id}"
    matches = [
        command for command in _sbatch_commands(transport) if wanted in command.replace("\\", "/")
    ]
    assert len(matches) == 1, f"{step.id} 应该只有一条 sbatch 命令，实际 {matches}"
    return matches[0]


def _job_ids(context, plan) -> dict[str, str]:
    return {
        step.step_name: str(context.store.load_job(plan.request_id, step.id).remote_job_id)
        for step in plan.steps
    }


# ---------------------------------------------------------------------------
# 1) 下游的 sbatch 带上游作业号
# ---------------------------------------------------------------------------


def test_sbatch_pins_downstream_to_upstream_job_id(context, tmp_path, monkeypatch):
    """第一个作业没有依赖；需要上游产物的作业带 ``--dependency=afterok:<id>``。"""
    transport = FakeTransport(tmp_path / "remote", job_id_start=1000)
    _patch_transport(monkeypatch, {"generic_slurm": transport})
    plan = _plan(context, run_id="dep-pinned")

    assert _submit(context, plan, tmp_path) == 0
    ids = _job_ids(context, plan)
    commands = _sbatch_commands(transport)
    assert len(commands) == len(plan.steps)

    with_staging = [step for step in plan.steps if staged_products(step)]
    assert with_staging, "能带配方里应有需要上游产物的步骤"
    for step in plan.steps:
        command = _command_for(transport, plan.request_id, step)
        if not staged_products(step):
            assert "--dependency" not in command, f"{step.id} 没有上游产物，不该带依赖"
            continue
        upstream_dirs = {pair.upstream_step for pair in staged_products(step)}
        expected = [
            ids[entry.step_name] for entry in plan.steps if step_dir_name(entry.id) in upstream_dirs
        ]
        assert f"--dependency=afterok:{':'.join(expected)}" in command, command


def test_sbatch_runs_in_an_absolute_workdir(context, tmp_path, monkeypatch):
    """``cd '~/…'`` 里的 ``~`` 不会被 shell 展开：提交前必须先展开成绝对路径。

    这一条是写依赖时顺手抓到的真缺陷（SLURM 侧从没跑过真集群，本地适配器早就
    用 ``_absolute_dir`` 处理过同一个问题）。不做这一步，``sbatch`` 会在一个
    不存在的目录上失败——或者被记成"提交失败"却看不出原因。
    """
    import re

    transport = FakeTransport(tmp_path / "remote", job_id_start=1500)
    _patch_transport(monkeypatch, {"generic_slurm": transport})
    plan = _plan(context, run_id="dep-absolute")
    assert _submit(context, plan, tmp_path) == 0

    for step in plan.steps:
        command = _command_for(transport, plan.request_id, step)
        assert not re.search(r"cd\s+'?~", command), f"作业目录没有展开：{command}"


def test_afterok_is_passed_through_the_adapter_contract(context, tmp_path):
    """适配器层：``depends_on`` 真的变成 sbatch 参数（不依赖 CLI 才能单独验）。"""
    transport = FakeTransport(tmp_path / "remote", job_id_start=7000)
    spec = context.platform("generic_slurm")
    adapter = SlurmAdapter(spec, name="generic_slurm", transport=transport)

    handle = adapter.submit("runs/run/scf", "job.slurm", depends_on=["7001", "7002"])
    assert handle.remote_job_id == "7000"
    command = _sbatch_commands(transport)[-1]
    assert "--dependency=afterok:7001:7002" in command
    # 脚本名仍在命令末尾（sbatch 的最后一个位置参数）
    assert command.rstrip().endswith("job.slurm")

    transport.submits.clear()
    adapter.submit("runs/run/scf", "job.slurm")
    assert "--dependency" not in _sbatch_commands(transport)[-1]


def test_local_adapter_ignores_depends_on(context, tmp_path):
    """无调度器平台收到依赖也不该报错：正确性由脚本内等待块负责。"""
    transport = FakeTransport(tmp_path / "remote")
    adapter = context.platform_adapter("local")
    adapter._transport = lambda: transport  # type: ignore[method-assign]

    handle = adapter.submit("runs/run/scf", "run.sh", depends_on=["1234"])
    assert handle.remote_job_id.startswith("local-")
    assert "setsid" in transport.submits[-1]


# ---------------------------------------------------------------------------
# 2) 标记与审计留痕
# ---------------------------------------------------------------------------


def test_marker_and_audit_record_the_dependency(context, tmp_path, monkeypatch):
    """依赖要能事后解释：标记里有、审计里也有。"""
    transport = FakeTransport(tmp_path / "remote", job_id_start=2000)
    _patch_transport(monkeypatch, {"generic_slurm": transport})
    plan = _plan(context, run_id="dep-marker")
    spec = context.platform("generic_slurm")

    assert _submit(context, plan, tmp_path) == 0
    ids = _job_ids(context, plan)

    downstream = next(step for step in plan.steps if staged_products(step))
    remote_dir = remote_dir_for(spec, plan.request_id, downstream)
    marker_path = transport._resolve(remote_dir) / MARKER_NAME
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    upstream_dirs = {pair.upstream_step for pair in staged_products(downstream)}
    assert marker["depends_on"] == {
        step.id: [ids[step.step_name]]
        for step in plan.steps
        if step_dir_name(step.id) in upstream_dirs
    }

    audits = [
        json.loads(line)
        for line in context.audit_log.read_text(encoding="utf-8").splitlines()
        if line
    ]
    submit_audits = [
        item for item in audits if item["action"] == "submit" and item["step_id"] == downstream.id
    ]
    assert len(submit_audits) == 1, "提交应留审计"
    assert submit_audits[0]["depends_on"] == marker["depends_on"]
    assert not [item for item in audits if item["action"] == "dependency_unpinned"]


# ---------------------------------------------------------------------------
# 3) 钉不上就退回脚本等待
# ---------------------------------------------------------------------------


def test_unpinned_dependency_falls_back_to_script_wait(context, tmp_path, monkeypatch):
    """``--only band``：上游没提交 → 没有作业号可钉 → 不带依赖、留审计、脚本仍等待。"""
    transport = FakeTransport(tmp_path / "remote", job_id_start=3000)
    _patch_transport(monkeypatch, {"generic_slurm": transport})
    plan = _plan(context, run_id="dep-unpinned")
    spec = context.platform("generic_slurm")
    downstream = next(step for step in plan.steps if staged_products(step))

    assert _submit(context, plan, tmp_path, only=[downstream.step_name]) == 0

    command = _command_for(transport, plan.request_id, downstream)
    assert "--dependency" not in command, "上游没有作业号时不能钉依赖"

    audits = [
        json.loads(line)
        for line in context.audit_log.read_text(encoding="utf-8").splitlines()
        if line
    ]
    unpinned = [item for item in audits if item["action"] == "dependency_unpinned"]
    assert len(unpinned) == 1
    # 审计要说清**哪个上游**缺作业号（不是只记一句"钉不上"）
    upstream_names = {pair.upstream_step for pair in staged_products(downstream)}
    # 审计里写的是步骤 id（``Si/structure_optimization:relax_ions``），所以既要能对上
    # 目录名派生的上游，也要能在 detail 里看到步骤 id
    assert all(
        name in unpinned[0]["detail"]
        or any(
            step_dir_name(step.id) == name and step.id in unpinned[0]["detail"]
            for step in plan.steps
        )
        for name in upstream_names
    ), unpinned[0]["detail"]
    assert unpinned[0]["step_id"] == downstream.id

    # 脚本里的等待块必须还在（它才是正确性闸门）
    script = transport._resolve(remote_dir_for(spec, plan.request_id, downstream)) / "job.slurm"
    assert "assayer_stage_product" in script.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 4) 依赖永远满足不了 → FAILED，不许永远 PENDING
# ---------------------------------------------------------------------------


def _scontrol_pending(job_id: str, reason: str) -> str:
    return (
        f"JobId={job_id} JobName=band_structure_band JobState=PENDING "
        f"Reason={reason} RunTime=00:00:00"
    )


def _poll(context, run_id: str) -> int:
    return run_status(context, console=_console(), run_id=run_id, poll=True)


def test_never_satisfied_dependency_fails_downstream(context, tmp_path, monkeypatch):
    """``afterok`` 的上游失败了：SLURM 挂 PENDING + 该 Reason → 落 FAILED 并审计。"""
    transport = FakeTransport(tmp_path / "remote", job_id_start=4000)
    _patch_transport(monkeypatch, {"generic_slurm": transport})
    plan = _plan(context, run_id="dep-never")
    downstream = next(step for step in plan.steps if staged_products(step))
    assert _submit(context, plan, tmp_path) == 0
    job_id = _job_ids(context, plan)[downstream.step_name]

    transport.scheduler_states[job_id] = "PENDING"
    transport.scontrol_records[job_id] = _scontrol_pending(job_id, "DependencyNeverSatisfied")

    # B-4：判定落 FAILED 终态必须顶起退出码——"轮询成功"与"作业没算对"是两回事，
    # 无人值守时后者只能从退出码上看见（旧的 == 0 把这条信息吞掉了）。
    assert _poll(context, plan.request_id) != 0
    job = context.store.load_job(plan.request_id, downstream.id)
    assert job.state is JobState.FAILED

    audits = [
        json.loads(line)
        for line in context.audit_log.read_text(encoding="utf-8").splitlines()
        if line
    ]
    events = [item for item in audits if item["action"] == "dependency_never_satisfied"]
    assert len(events) == 1
    assert events[0]["step_id"] == downstream.id
    assert "DependencyNeverSatisfied" in events[0]["detail"]


def test_pending_on_satisfiable_dependency_stays_queued(context, tmp_path, monkeypatch):
    """``Reason=Dependency`` 只是"正在等依赖"，属正常排队：不能误判成失败。"""
    transport = FakeTransport(tmp_path / "remote", job_id_start=5000)
    _patch_transport(monkeypatch, {"generic_slurm": transport})
    plan = _plan(context, run_id="dep-still-waiting")
    downstream = next(step for step in plan.steps if staged_products(step))
    assert _submit(context, plan, tmp_path) == 0
    job_id = _job_ids(context, plan)[downstream.step_name]

    transport.scheduler_states[job_id] = "PENDING"
    transport.scontrol_records[job_id] = _scontrol_pending(job_id, "Dependency")

    assert _poll(context, plan.request_id) == 0
    assert context.store.load_job(plan.request_id, downstream.id).state is JobState.QUEUED
    audits = [
        json.loads(line)
        for line in context.audit_log.read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert not [item for item in audits if item["action"] == "dependency_never_satisfied"]


# ---------------------------------------------------------------------------
# 5) 依赖串本身的边界
# ---------------------------------------------------------------------------


def test_dependency_option_dedupes_and_keeps_order():
    assert _dependency_option(["12", "13", "12"]) == "--dependency=afterok:12:13"
    assert _dependency_option([]) == ""
    assert _dependency_option(None) == ""


def test_dependency_option_rejects_non_numeric_job_ids():
    """无调度器平台的 id 形如 ``local-…``：拼进 sbatch 只会得到一个难懂的失败。"""
    with pytest.raises(PlatformError, match="不是纯数字"):
        _dependency_option(["local-1699999999"])
