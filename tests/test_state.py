"""状态机、SQLite、CAS 与架构判据守卫（任务 P0-07 / P0-08 的验收标准）。

P0-07 的验收：**一次提交的状态序列落库**；``status --all`` 能从库重建内存态。
另外这里的测试把两条全局判据钉成可执行断言：

* 判据 3：三源证据缺一不可（只承认 ``scheduler`` + ``exit_code`` + ``outcar`` 一致）；
* 判据 4：``converged=false`` 不写结果库（SQLite 与 CAS 都不写）。
"""

from __future__ import annotations

import pytest

from assayer.models.records import JobRecord, ResultRecord, RunRecord, utc_now
from assayer.models.result import ConvergenceEvidence, ConvergenceReport, ParsedResult
from assayer.models.state import JobState, can_transition, map_scheduler_state
from assayer.state.cache import ResultCache
from assayer.state.guards import (
    ConvergenceGuardError,
    PlanGuardError,
    require_converged,
    require_planned,
)
from assayer.state.machine import (
    IllegalTransitionError,
    JobStateMachine,
    resume_from_store,
)
from assayer.state.store import JobStore, ResultNotCacheableError


@pytest.fixture
def store(tmp_path):
    with JobStore(tmp_path / "state.db") as instance:
        yield instance


def _converged_report() -> ConvergenceReport:
    return ConvergenceReport(
        converged=True,
        sources_used=("scheduler", "exit_code", "outcar"),
        evidence=(
            ConvergenceEvidence(source="scheduler", detail="COMPLETED", positive=True),
            ConvergenceEvidence(source="exit_code", detail="0", value=0, positive=True),
            ConvergenceEvidence(source="outcar", detail="reached required accuracy", positive=True),
        ),
        reason="三源一致：调度器正常结束、退出码 0、OUTCAR 有收敛标记",
    )


# ---------------------------------------------------------------------------
# P0-07：状态序列落库 + 从库重建
# ---------------------------------------------------------------------------


def test_state_sequence_is_persisted(store):
    machine = JobStateMachine("run-1", store, platform="local")
    machine.ensure_job("Si2/opt:relax_ions", cache_key="abc")
    for target, reason in (
        (JobState.PLANNED, "计划已产出"),
        (JobState.RENDERED, "渲染完成"),
        (JobState.UPLOADED, "上传完成"),
        (JobState.QUEUED, "已提交"),
        (JobState.RUNNING, "开始运行"),
        (JobState.SUCCEEDED, "三源判定收敛"),
    ):
        machine.transition("Si2/opt:relax_ions", target, reason=reason)

    events = store.events("run-1", "Si2/opt:relax_ions")
    assert [event.to_state for event in events] == [
        JobState.CREATED,
        JobState.PLANNED,
        JobState.RENDERED,
        JobState.UPLOADED,
        JobState.QUEUED,
        JobState.RUNNING,
        JobState.SUCCEEDED,
    ]
    record = store.load_job("run-1", "Si2/opt:relax_ions")
    assert record is not None
    assert record.state is JobState.SUCCEEDED
    assert record.finished_at is not None


def test_illegal_transition_is_rejected(store):
    machine = JobStateMachine("run-1", store)
    machine.ensure_job("step")
    with pytest.raises(IllegalTransitionError):
        machine.transition("step", JobState.SUCCEEDED)


def test_status_all_rebuilds_state_from_sqlite(store):
    """P0-07 验收：``status --all`` 从库重建内存态。"""
    machine = JobStateMachine("run-1", store)
    machine.ensure_job("a")
    machine.ensure_job("b")
    machine.transition("a", JobState.PLANNED, reason="计划已产出")

    resumed = resume_from_store(store, "run-1")
    states = {record.step_id: record.state for record in resumed.jobs()}
    assert states == {"a": JobState.PLANNED, "b": JobState.CREATED}
    assert resumed.pending_steps() == ["a", "b"]
    # 接管动作留痕
    assert any("接管" in event.reason for event in store.events("run-1", "a"))


def test_load_all_jobs_excludes_terminal(store):
    machine = JobStateMachine("run-1", store)
    for step in ("a", "b"):
        machine.ensure_job(step)
    machine.transition("a", JobState.PLANNED, reason="x")
    machine.transition("a", JobState.RENDERED, reason="x")
    machine.transition("a", JobState.VALIDATION_FAILED, reason="校验失败")
    pending = store.load_all_jobs(exclude_terminal=True)
    assert [record.step_id for record in pending] == ["b"]


def test_merge_evidence_keeps_history(store):
    machine = JobStateMachine("run-1", store)
    machine.ensure_job("a")
    machine.merge_evidence("a", {"scheduler_state": "RUNNING"})
    machine.merge_evidence("a", {"scheduler_state": "COMPLETED"})
    record = store.load_job("run-1", "a")
    assert record is not None
    assert record.scheduler_state == "COMPLETED"
    assert len(record.evidence["evidence_history"]) == 2


def test_apply_convergence_marks_success(store):
    machine = JobStateMachine("run-1", store)
    machine.ensure_job("a")
    machine.transition("a", JobState.PLANNED, reason="x")
    machine.transition("a", JobState.RENDERED, reason="x")
    machine.transition("a", JobState.UPLOADED, reason="x")
    machine.transition("a", JobState.QUEUED, reason="x")
    machine.transition("a", JobState.RUNNING, reason="x")
    machine.merge_evidence("a", {"scheduler_state": "COMPLETED"})
    result = machine.apply_convergence("a", _converged_report())
    assert result.state is JobState.SUCCEEDED
    assert result.record.evidence["convergence"]["converged"] is True


def test_apply_convergence_marks_suspended_for_preemption(store):
    """抢占/墙钟耗尽 → SUSPENDED（可断点续算），而不是直接 FAILED。"""
    machine = JobStateMachine("run-1", store)
    for target in (
        JobState.PLANNED,
        JobState.RENDERED,
        JobState.UPLOADED,
        JobState.QUEUED,
        JobState.RUNNING,
    ):
        machine.ensure_job("a") if target is JobState.PLANNED else None
        machine.transition("a", target, reason="x")
    machine.merge_evidence("a", {"scheduler_state": "TIMEOUT"})
    failed = _converged_report().model_copy(update={"converged": False, "reason": "墙钟耗尽"})
    result = machine.apply_convergence("a", failed)
    assert result.state is JobState.SUSPENDED


def test_scheduler_state_map_sends_node_fail_to_suspend_not_to_retry(store):
    """B-4：``RUNNING → TO_RETRY`` 不是设计文档 §6 图上的边。

    节点故障与墙钟耗尽同走"断点续算/重排"路径（SUSPENDED → RESUMING /
    TO_RETRY），调度器词汇表必须把 ``NODE_FAIL`` 归到 SUSPENDED，控制器不得
    拿它直接走 TO_RETRY（那会在 RUNNING 上撞非法转移、被吞成静默不变）。
    """
    assert map_scheduler_state("NODE_FAIL") is JobState.SUSPENDED
    assert not can_transition(JobState.RUNNING, JobState.TO_RETRY)
    assert can_transition(JobState.RUNNING, JobState.SUSPENDED)


# ---------------------------------------------------------------------------
# 结果库与 CAS：全局判据 4
# ---------------------------------------------------------------------------


def test_write_parsed_result_requires_convergence(store):
    not_converged = ParsedResult(step_id="a", converged=False, failure_reason="没收敛")
    with pytest.raises(ResultNotCacheableError):
        store.write_parsed_result("run-1", not_converged)
    # 失败也要留下证据
    assert store.list_failures("run-1")[0]["reason"] == "没收敛"
    assert store.list_results("run-1") == []


def test_write_parsed_result_stores_converged_values(store):
    result = ParsedResult(
        step_id="a",
        cache_key="abc",
        converged=True,
        energy_ev=-10.846,
        max_force_ev_per_ang=0.0089,
        convergence=_converged_report(),
    )
    record = store.write_parsed_result("run-1", result)
    assert record.energy_ev == pytest.approx(-10.846)
    stored = store.list_results("run-1")
    assert len(stored) == 1
    assert stored[0].convergence["converged"] is True


def test_result_record_from_parsed_rejects_non_converged():
    with pytest.raises(ValueError):
        ResultRecord.from_parsed(ParsedResult(step_id="a"), run_id="r")


def test_cache_put_result_rejects_non_converged(tmp_path):
    cache = ResultCache(tmp_path / "cache")
    with pytest.raises(ConvergenceGuardError):
        cache.put_result("a" * 64, ParsedResult(step_id="a", converged=False))
    assert cache.keys() == []


def test_cache_hit_requires_converged_result(tmp_path):
    cache = ResultCache(tmp_path / "cache")
    key = "b" * 64
    assert cache.has(key) is False
    cache.put_result(
        key,
        ParsedResult(step_id="a", cache_key=key, converged=True, energy_ev=-1.0),
        provenance={"recipe": "structure_optimization@1.0.0"},
    )
    assert cache.has(key) is True
    entry = cache.get(key)
    assert entry is not None
    assert entry.result["energy_ev"] == pytest.approx(-1.0)
    assert entry.provenance["recipe"] == "structure_optimization@1.0.0"
    # 目录结构：cache/<前两位>/<完整键>
    assert entry.path.parent.name == key[:2]
    stats = cache.stats()
    assert stats["entries"] == 1


def test_cache_invalidate(tmp_path):
    cache = ResultCache(tmp_path / "cache")
    key = "c" * 64
    cache.put_result(key, ParsedResult(step_id="a", cache_key=key, converged=True, energy_ev=-1.0))
    assert cache.invalidate(key) is True
    assert cache.has(key) is False


def test_cache_put_outputs_and_manifest(tmp_path):
    cache = ResultCache(tmp_path / "cache")
    key = "d" * 64
    cache.put_outputs(key, {"OUTCAR": "reached required accuracy\n"})
    entry = cache.entry(key)
    assert "accuracy" in entry.outputs()["OUTCAR"]


# ---------------------------------------------------------------------------
# 守卫
# ---------------------------------------------------------------------------


def test_require_converged_message_names_the_step():
    with pytest.raises(ConvergenceGuardError) as excinfo:
        require_converged(ParsedResult(step_id="Si2/x", failure_reason="未收敛"), where="test")
    message = str(excinfo.value)
    assert "Si2/x" in message
    assert "全局判据 4" in message or "不得写入结果库" in message


def test_require_planned_rejects_empty_plan():
    with pytest.raises(PlanGuardError):
        require_planned(None, where="test")


def test_require_planned_rejects_blocking_diagnostics():
    from assayer.models.plan import Diagnostic, ExecutionPlan, PlanStep, Severity

    plan = ExecutionPlan(
        request_id="r",
        material_fingerprint="f",
        platform="local",
        steps=[
            PlanStep(
                id="s",
                recipe_id="structure_optimization",
                recipe_version="1.0.0",
                step_name="relax_ions",
                engine="vasp",
            )
        ],
        diagnostics=[Diagnostic(code="cost_guard", severity=Severity.ERROR, message="超配额")],
    )
    with pytest.raises(PlanGuardError) as excinfo:
        require_planned(plan, where="submit")
    assert "cost_guard" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 运行记录与审计
# ---------------------------------------------------------------------------


def test_run_record_roundtrip(store):
    run = RunRecord(
        run_id="run-1",
        platform="local",
        material_fingerprint="mf",
        plan_fingerprint="pf",
        plan={"steps": []},
        metadata={"note": "test"},
    )
    store.save_run(run)
    loaded = store.load_run("run-1")
    assert loaded is not None
    assert loaded.platform == "local"
    assert loaded.plan == {"steps": []}
    assert loaded.metadata["note"] == "test"
    assert [record.run_id for record in store.list_runs()] == ["run-1"]


def test_run_id_rejects_path_separators():
    with pytest.raises(Exception):
        RunRecord(run_id="../evil", platform="local", material_fingerprint="mf")


def test_list_runs_with_large_plans_does_not_spill_to_temp_files(tmp_path):
    """100 结构规模下 ``list_runs`` 的排序不许落磁盘临时文件（P4-05 验收踩到的坑）。

    ``SELECT * FROM runs ORDER BY updated_at DESC`` 选中带 plan 的大行时，SQLite 会把
    排序溢出到磁盘临时文件；在 TEMP 不可写的受限环境里，报出来的是误导性的
    ``OperationalError: unable to open database file``（`assayer results --all` 因此
    在 200 个运行时挂掉）。口径：``temp_store = MEMORY`` + ``runs(updated_at)`` 索引。
    """
    with JobStore(tmp_path / "state.db") as store:
        assert store._connection.execute("PRAGMA temp_store").fetchone()[0] == 2
        plan = {
            "steps": [
                {"id": f"step-{index}", "resolved_parameters": {"ENCUT": 400.0, "pad": "x" * 200}}
                for index in range(200)
            ]
        }
        for index in range(60):
            store.save_run(
                RunRecord(
                    run_id=f"run-{index}",
                    platform="local",
                    material_fingerprint="mf",
                    plan=plan,
                )
            )
        assert len(store.list_runs(limit=None)) == 60


def test_audit_events_are_recorded(store):
    store.append_audit(
        "submit", {"run_id": "run-1", "step_id": "a", "platform": "local", "detail": "job 123"}
    )
    events = store.events("run-1")
    assert events
    assert events[-1].evidence["action"] == "submit"
    assert "job 123" in events[-1].reason


def test_counts_by_state(store):
    machine = JobStateMachine("run-1", store)
    machine.ensure_job("a")
    machine.ensure_job("b")
    machine.transition("a", JobState.PLANNED, reason="x")
    assert store.counts_by_state() == {JobState.CREATED.value: 1, JobState.PLANNED.value: 1}


def test_job_record_defaults():
    record = JobRecord(run_id="r", step_id="s")
    assert record.state is JobState.CREATED
    assert record.attempt == 1
    assert record.evidence == {}
    assert utc_now().endswith("Z")
