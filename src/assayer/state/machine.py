"""作业状态机（设计文档 §6）。

这一层只做三件事：

1. **合法性**：只允许设计文档 §6 图上的边（``models.state.ALLOWED_TRANSITIONS``），
   非法转移抛异常而不是"顺手改掉"；
2. **落库**：每次转移同时更新 ``job_state`` 的当前行、追加 ``job_state_events``；
3. **证据累积**：调度器状态、退出码、OUTCAR 证据都进 ``evidence``，
   供三源交叉判定（全局判据 3）与事后审计。

它**不做物理/工程决策**：不知道 SSH 怎么连、不知道 INCAR 怎么渲染、不解析
引擎输出，也不判断"是否收敛"——三源判定的结论由调用方算好，以
:class:`ConvergenceReport` 传进来。上述三件事之外只多一件**机械映射**：
:meth:`JobStateMachine.apply_convergence` 把"已算好的判定 + 调度器证据"翻成
终态（收敛 → SUCCEEDED / 抢占或墙钟 → SUSPENDED / 其余 → FAILED），它是
**唯一**的终态裁决点；但"算不算收敛"仍不由本层决定。
谁来决定"下一步查什么、何时查"是 ``cli/`` 侧的控制器（设计文档 §2.1 推论 3）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from assayer.models.records import JobRecord, StateEvent, utc_now
from assayer.models.result import ConvergenceReport, ParsedResult
from assayer.models.state import TERMINAL_STATES, JobState, can_transition
from assayer.state.store import JobStore


class IllegalTransitionError(ValueError):
    """非法的状态转移（设计文档 §6 图之外的边）。"""


class ConcurrentTransitionError(IllegalTransitionError):
    """写库时状态已被另一个控制器改掉（P2-07 乐观并发检测）。

    继承 :class:`IllegalTransitionError`：对调用方来说它同样是"这次转移没生效"，
    既有的跳过/记证据逻辑不需要为它单独开分支。
    """


@dataclass
class TransitionResult:
    """一次转移的结果。"""

    record: JobRecord
    event: StateEvent
    changed: bool

    @property
    def state(self) -> JobState:
        return self.record.state


class JobStateMachine:
    """把 :class:`JobStore` 包成状态机（一个运行一个实例）。"""

    def __init__(self, run_id: str, store: JobStore, *, platform: str | None = None) -> None:
        self.run_id = run_id
        self.store = store
        self.platform = platform

    # ------------------------------------------------------------------ 创建/读取

    def ensure_job(
        self,
        step_id: str,
        *,
        cache_key: str | None = None,
        remote_dir: str | None = None,
    ) -> JobRecord:
        """取出作业；不存在则以 ``CREATED`` 建一条（幂等）。"""
        existing = self.store.load_job(self.run_id, step_id)
        if existing is not None:
            if cache_key and not existing.cache_key:
                existing.cache_key = cache_key
                self.store.upsert_job(existing)
            return existing
        record = JobRecord(
            run_id=self.run_id,
            step_id=step_id,
            state=JobState.CREATED,
            cache_key=cache_key,
            remote_dir=remote_dir,
            platform=self.platform,
        )
        self.store.upsert_job(record)
        self.store.append_event(
            StateEvent(
                run_id=self.run_id,
                step_id=step_id,
                from_state=None,
                to_state=JobState.CREATED,
                reason="作业登记（计划已产出）",
            )
        )
        return record

    def record(self, step_id: str) -> JobRecord:
        """读回作业记录；不存在即抛 ``KeyError``（调用方应先 :meth:`ensure_job`）。"""
        record = self.store.load_job(self.run_id, step_id)
        if record is None:
            raise KeyError(f"运行 {self.run_id} 里没有作业 {step_id}；请先 ensure_job")
        return record

    def jobs(self) -> list[JobRecord]:
        return self.store.load_jobs(self.run_id)

    # ------------------------------------------------------------------ 转移

    def transition(
        self,
        step_id: str,
        target: JobState,
        *,
        reason: str = "",
        evidence: dict[str, Any] | None = None,
        attempt: int | None = None,
        remote_job_id: str | None = None,
        allow_same: bool = True,
    ) -> TransitionResult:
        """执行一次状态转移（非法则抛 :class:`IllegalTransitionError`）。"""
        record = self.ensure_job(step_id)
        source = record.state
        if source is target:
            if not allow_same:
                raise IllegalTransitionError(f"作业 {step_id} 已经在 {target.value}")
            record.last_poll = utc_now()
            if evidence:
                record.evidence.update(evidence)
            self.store.upsert_job(record)
            event = StateEvent(
                run_id=self.run_id,
                step_id=step_id,
                from_state=source,
                to_state=target,
                attempt=record.attempt,
                reason=reason or "状态复核（无变化）",
                evidence=evidence or {},
            )
            self.store.append_event(event)
            return TransitionResult(record=record, event=event, changed=False)

        if not can_transition(source, target):
            raise IllegalTransitionError(
                f"作业 {step_id}：{source.value} → {target.value} 不是合法转移"
                f"（设计文档 §6 状态机）；如需重试请先转到 TO_RETRY/RETRY"
            )

        record.state = target
        record.last_poll = utc_now()
        if attempt is not None:
            record.attempt = attempt
        if remote_job_id:
            record.remote_job_id = remote_job_id
        if evidence:
            record.evidence.update(evidence)
        if target is JobState.RUNNING and not record.started_at:
            record.started_at = utc_now()
        if target in TERMINAL_STATES:
            record.finished_at = utc_now()
        # 条件更新（WHERE state = source）：两个控制器同时推进同一作业时，只有一个能写成功；
        # 另一个拿到 False 并抛并发异常，而不是把对方的状态覆盖掉。
        if not self.store.update_job(record, expected_state=source):
            raise ConcurrentTransitionError(
                f"作业 {step_id}：{source.value} → {target.value} 写库时状态已被另一个控制器改掉"
            )
        event = StateEvent(
            run_id=self.run_id,
            step_id=step_id,
            from_state=source,
            to_state=target,
            attempt=record.attempt,
            reason=reason,
            evidence=evidence or {},
        )
        self.store.append_event(event)
        return TransitionResult(record=record, event=event, changed=True)

    # ------------------------------------------------------------------ 证据

    def merge_evidence(self, step_id: str, evidence: dict[str, Any]) -> JobRecord:
        """合并证据（不改状态）。同一键后写覆盖先写，并保留 ``evidence_history``。"""
        record = self.ensure_job(step_id)
        history = record.evidence.setdefault("evidence_history", [])
        if isinstance(history, list):
            history.append({"at": utc_now(), "evidence": evidence})
        record.evidence.update(evidence)
        self.store.upsert_job(record)
        return record

    def apply_convergence(
        self,
        step_id: str,
        report: ConvergenceReport,
        *,
        result: ParsedResult | None = None,
    ) -> TransitionResult:
        """按三源判定结果推进到终态。

        这是调度器报出终态（COMPLETED/TIMEOUT/NODE_FAIL/…）之后**唯一**的
        终态裁决点（B-4）：控制器不得在调用它之前用 ``map_scheduler_state``
        的提示值抢先落 SUCCEEDED/FAILED/TIMEOUT——那条路会让"已 SUCCEEDED
        但未收敛"在这里撞上非法转移，被上层吞掉后作业永远停在假终态。

        * 三者一致 → ``SUCCEEDED``；
        * 证据里有"作业被抢占/墙钟耗尽/节点故障" → ``SUSPENDED``（可断点续算）；
        * 其余 → ``FAILED``。
        """
        evidence = {
            "convergence": report.model_dump(mode="json"),
            "incomplete_sources": list(report.incomplete_sources),
            "sources_used": list(report.sources_used),
        }
        if result is not None:
            evidence["parsed"] = {
                "energy_ev": result.energy_ev,
                "max_force_ev_per_ang": result.max_force_ev_per_ang,
                "failure_reason": result.failure_reason,
            }
        record = self.record(step_id)
        if report.converged:
            self._ensure_running(step_id, reason="判定前观察到的终态：作业确已运行")
            return self.transition(
                step_id, JobState.SUCCEEDED, reason=report.reason, evidence=evidence
            )
        scheduler_state = str(record.evidence.get("scheduler_state") or "").upper()
        # SUSPENDED 归因集 = 设计文档 §6「被抢占/墙钟耗尽 → SUSPENDED」：
        # TIMEOUT/NODE_FAIL/PREEMPTED（P2-02/P2-03）+ 调度器自己的 SUSPENDED
        # （suspend 式抢占）+ DEADLINE（墙钟家族，SCHEDULER_STATE_MAP 里
        # 同样映射到 TIMEOUT）。
        if scheduler_state in {"TIMEOUT", "NODE_FAIL", "PREEMPTED", "SUSPENDED", "DEADLINE"}:
            self._ensure_running(step_id, reason="判定前观察到的终态：作业确已运行")
            return self.transition(
                step_id,
                JobState.SUSPENDED,
                reason=f"{report.reason}（调度器：{scheduler_state}）",
                evidence=evidence,
            )
        self._ensure_running(step_id, reason="判定前观察到的终态：作业确已运行")
        return self.transition(step_id, JobState.FAILED, reason=report.reason, evidence=evidence)

    def _ensure_running(self, step_id: str, *, reason: str) -> None:
        """把作业推进到 ``RUNNING``——终端结论只能从运行态给出（设计文档 §6）。

        为什么需要它：无调度器平台没有 ``squeue`` 可查，作业可能从 ``QUEUED`` 直接
        跨到终态（心跳文件一次就绪）。状态机不许 ``QUEUED → SUCCEEDED`` 这条跳步，
        所以这里**补一条带原因的 RUNNING 事件**，而不是放宽状态机——轨迹仍然只有
        设计文档 §6 图上的边，事后看历史也能看出"我们没观察到中间的 RUNNING"。

        ``RESUMING`` 也在内：续算重新提交后我们把它推到 ``RUNNING``（设计文档 §6），
        若下一轮轮询直接从调度器拿到"已完成"，同样要先经过 ``RUNNING`` 才能落终态。
        """
        record = self.record(step_id)
        if record.state in {JobState.QUEUED, JobState.RETRY, JobState.RESUMING}:
            self.transition(step_id, JobState.RUNNING, reason=reason, evidence={"inferred": True})

    # ------------------------------------------------------------------ 查询

    def is_terminal(self, step_id: str) -> bool:
        return self.record(step_id).state in TERMINAL_STATES

    def pending_steps(self) -> list[str]:
        return [record.step_id for record in self.jobs() if record.state not in TERMINAL_STATES]

    def summary(self) -> dict[str, Any]:
        jobs = self.jobs()
        return {
            "run_id": self.run_id,
            "total": len(jobs),
            "terminal": sum(1 for job in jobs if job.state in TERMINAL_STATES),
            "by_state": _count_by_state(jobs),
        }


def _count_by_state(jobs: list[JobRecord]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for job in jobs:
        counts[job.state.value] = counts.get(job.state.value, 0) + 1
    return counts


def resume_from_store(store: JobStore, run_id: str) -> JobStateMachine:
    """崩溃恢复：从 SQLite 建状态机，并给未终态作业补一条"接管"事件。

    ``JobStateMachine`` 的状态本来就**按需**从 store 读，没有独立的"内存态"要
    重建。这里实际只做两件事：建实例，然后为每个未终态作业追加一条自转移事件
    （``from_state == to_state``，原因"控制器重启：从 SQLite 接管未终态作业"），
    让审计轨迹能看出"控制器换了、作业被接着推进"。真正的接管（查调度器、
    推进状态）由 ``cli`` 的轮询逻辑拿到实例后再做。
    """
    machine = JobStateMachine(run_id, store)
    for record in store.load_jobs(run_id):
        if record.state not in TERMINAL_STATES:
            machine.store.append_event(
                StateEvent(
                    run_id=run_id,
                    step_id=record.step_id,
                    from_state=record.state,
                    to_state=record.state,
                    reason="控制器重启：从 SQLite 接管未终态作业",
                    actor="assayer.controller",
                )
            )
    return machine
