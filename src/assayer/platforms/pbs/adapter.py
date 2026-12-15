"""PBS / Torque 平台适配器（P5-02）。

与 :class:`~assayer.platforms.slurm.adapter.SlurmAdapter` 是**同一层的孪生实现**，
共用 :class:`~assayer.platforms.scheduler.SchedulerAdapter` 的骨架；本模块只保留
PBS 的差异：渲染 ``job.pbs``（``#PBS`` 指令 + 共用主体 ``_body.j2``）、``qsub``
提交、``-W depend=afterok:`` 依赖、``qstat -f`` 查询、``qdel`` 取消。

三处**必须**与 SLURM 不同、也不能照抄的地方：

1. **作业号带服务器后缀**（``42.test-host``），不是纯数字。所以依赖校验、状态回填
   都按"数字 + 可选 ``.host``"处理；SLURM 的 ``isdigit()`` 判据在这里是错的。
2. **``C`` 状态不等于成功**。Torque/PBS 把"跑完了"一律记成 ``job_state = C``，
   成败只在 ``exit_status`` 里。所以 ``C`` + 非 0 退出码要映射成 ``FAILED``，
   ``C`` 但**没有** ``exit_status`` 字段则映射成 ``UNKNOWN``——"不知道"比
   "猜成功"安全（与 :meth:`LocalAdapter.stat_remote_files` 同一条原则）。
3. **历史作业要看 ``qstat -x``**。作业结束并从队列里清除后，普通 ``qstat`` 查不到；
   PBS Pro 提供 ``-x`` 查历史（Torque 不支持，会报错——当作"这一路查不到"处理，
   绝不因此把作业判成完成）。

额外模板键是 ``queue`` + ``account``（不传 ``qos``：PBS 模板没有这个语义）。
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Mapping, Sequence
from typing import Any

from assayer.models.plan import ResourceRequest
from assayer.platforms.base import (
    EnvProbe,
    JobDetails,
    PlatformError,
    SchedulerState,
)
from assayer.platforms.scheduler import SchedulerAdapter

SUBMIT_TEMPLATE = "job.pbs.j2"
SUBMIT_SCRIPT_NAME = "job.pbs"

#: PBS 的 ``job_state`` 单字母 → 通用调度器状态。
#:
#: 取值来自 Torque/PBS Pro 的状态表（Q 排队、W 等依赖/等待、H 挂起、T 迁移、
#: S 挂起、R 运行、E 退出中、B 刚开始、C 完成、F 结束、X 已删除、U 未知）。
#: ``C``/``F`` 的"成不成"要看 ``exit_status``，在 :func:`pbs_state_from_record` 里判。
_PBS_STATE_MAP: dict[str, SchedulerState] = {
    "Q": SchedulerState.PENDING,
    "W": SchedulerState.PENDING,
    "T": SchedulerState.PENDING,
    "M": SchedulerState.PENDING,
    "H": SchedulerState.SUSPENDED,
    "S": SchedulerState.SUSPENDED,
    "R": SchedulerState.RUNNING,
    "E": SchedulerState.RUNNING,
    "B": SchedulerState.RUNNING,
    "C": SchedulerState.COMPLETED,
    "F": SchedulerState.COMPLETED,
    "X": SchedulerState.FAILED,
    "U": SchedulerState.UNKNOWN,
}

#: 记录头：``Job Id: 42.test-host``（Torque/PBS Pro 都是这一行，冒号不是等号）
_JOB_ID_LINE = re.compile(r"^\s*Job Id:\s*(\S+)\s*$")
#: 字段行：``    job_state = C``（值里可能有空格，原样保留）
_FIELD_LINE = re.compile(r"^\s*([\w.\[\]-]+)\s*=\s*(.*)$")
#: ``qsub`` 返回的作业号：``42.test-host`` / ``42``
_JOB_ID_TOKEN = re.compile(r"^\d+(\.\S+)?$")


class PbsAdapter(SchedulerAdapter):
    """PBS / Torque 平台适配器（``qsub`` / ``qstat`` / ``qdel``）。"""

    scheduler = "pbs"
    submit_script_name = SUBMIT_SCRIPT_NAME
    #: ``-W depend=afterok:…`` 能真正表达依赖。
    supports_dependencies = True
    submit_binary = "qsub"
    cancel_binary = "qdel"
    submit_template = SUBMIT_TEMPLATE
    #: PBS 的默认并行启动器通常是 ``mpirun``（配置里没写时用它）。
    default_launcher = "mpirun"

    # ------------------------------------------------------------------ 平台差异

    def _scheduler_context(self, resources: ResourceRequest) -> dict[str, Any]:
        """PBS 模板的额外键：``queue`` + ``account``（``partition`` 对应队列名）。"""
        return {
            "queue": resources.partition or self.spec.resources.default_partition,
            "account": self.spec.resources.account,
        }

    def _dependency_option(self, depends_on: Sequence[str] | None) -> str:
        return _dependency_option(depends_on)

    def _parse_job_id(self, stdout: str) -> str:
        # ``qsub`` 输出可能带提示行，作业号取最后一行；形如 ``42`` 或 ``42.server``。
        job_id = _last_token(stdout)
        if not _JOB_ID_TOKEN.match(job_id):
            raise PlatformError(
                f"qsub 未返回可解析的作业号：{stdout.strip()[:200]!r}（期望形如 ``42.server``）"
            )
        return job_id

    # ------------------------------------------------------------------ 查询

    def query(self, job_ids: list[str]) -> dict[str, SchedulerState]:
        """``qstat -f`` 查在队列里的作业；剩下的再用 ``qstat -x -f`` 查历史。"""
        states: dict[str, SchedulerState] = {}
        if not job_ids:
            return states
        records = self._qstat_records(job_ids, history=False)
        for job_id in job_ids:
            record = _find_record(records, job_id)
            if record is not None:
                states[job_id] = pbs_state_from_record(record)
        remaining = [job_id for job_id in job_ids if job_id not in states]
        if remaining:
            for job_id in remaining:
                record = _find_record(self._qstat_records(remaining, history=True), job_id)
                if record is not None:
                    states[job_id] = pbs_state_from_record(record)
        for job_id in job_ids:
            states.setdefault(job_id, SchedulerState.UNKNOWN)
        return states

    def inspect_job(self, job_id: str) -> JobDetails | None:
        """``qstat -f`` 的完整记录 → :class:`JobDetails`（抢占检测，P2-03）。

        查不到（作业已被清出队列）返回 ``None`` = 这一路证据缺失，调用方不得据此
        推断"没被抢占"。
        """
        record = _find_record(self._qstat_records([job_id], history=False), job_id)
        if record is None:
            record = _find_record(self._qstat_records([job_id], history=True), job_id)
        if record is None:
            return None
        return job_details_from_record(record, job_id=job_id)

    # ------------------------------------------------------------------ 诊断

    def probe_environment(self) -> EnvProbe:
        """先按无调度器平台探一遍（SSH/目录/可执行），再把调度器一栏改准。"""
        probe = super().probe_environment()
        return self._probe_scheduler_environment(
            probe,
            warning=(
                "找不到 qsub：该平台要么没装 PBS/Torque，要么需要先 module load / "
                "source 环境脚本（检查 env.modules 与 env.source_scripts）"
            ),
        )

    # ------------------------------------------------------------------ 内部

    def _qstat_records(self, job_ids: Sequence[str], *, history: bool) -> dict[str, dict[str, str]]:
        """跑一次 ``qstat -f``（``history=True`` 时加 ``-x``）并解析。

        查询失败**不抛异常**：``qstat`` 在"作业已不在队列"时返回非零，那是正常情况
        （与 SLURM 的 ``squeue`` 空结果同义）。调用方拿不到记录就当 ``UNKNOWN``。
        """
        flag = "-x -f" if history else "-f"
        quoted = " ".join(shlex.quote(job_id) for job_id in job_ids)
        result = self._transport().run(f"{self._env_prefix()}qstat {flag} {quoted}", timeout=45.0)
        return parse_qstat_records(result.stdout)


# ---------------------------------------------------------------------------
# 解析（纯函数，便于离线验收）
# ---------------------------------------------------------------------------


def parse_qstat_records(text: str) -> dict[str, dict[str, str]]:
    """把 ``qstat -f`` 的输出解析成 ``作业号 → {字段: 值}``。

    记录之间用空行分隔，记录头是 ``Job Id: 42.server``，字段是 ``key = value``
    （``Variable_List`` 这类值里可能有 ``=`` 与空格，按第一个 ``=`` 切）。
    """
    records: dict[str, dict[str, str]] = {}
    current: dict[str, str] | None = None
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            current = None
            continue
        header = _JOB_ID_LINE.match(line)
        if header:
            current = records.setdefault(header.group(1), {})
            continue
        if current is None:
            continue
        field = _FIELD_LINE.match(line)
        if field:
            current[field.group(1)] = field.group(2).strip()
    return records


def pbs_state_from_record(record: Mapping[str, str]) -> SchedulerState:
    """PBS 记录 → 通用调度器状态（``C``/``F`` 要看 ``exit_status``）。"""
    raw = str(record.get("job_state", "")).strip().upper()
    state = _PBS_STATE_MAP.get(raw, SchedulerState.UNKNOWN)
    if state is SchedulerState.COMPLETED:
        exit_status = _exit_status(record)
        if exit_status is None:
            # 作业"跑完了"但调度器没给退出码：可能是刚结束还没落字段，也可能是
            # 队列实现不提供。**不知道就说不知道**——猜"成功"会写出错的结果库。
            return SchedulerState.UNKNOWN
        return SchedulerState.COMPLETED if exit_status == 0 else SchedulerState.FAILED
    return state


def job_details_from_record(record: Mapping[str, str], *, job_id: str = "") -> JobDetails:
    """PBS 记录 → :class:`JobDetails`。

    抢占判定只看 ``comment``/``sched_hint`` 里有没有 ``preempt``：Torque 本身不做
    抢占（靠 Maui/Moab 外部调度器），PBS Pro 抢占时会把原因写进 ``comment``。
    这里**只认字面证据**，不根据状态字母猜（``S`` 挂起也可能是用户自己挂的）。
    """
    comment = str(record.get("comment") or "").strip()
    hint = str(record.get("sched_hint") or "").strip()
    reason = comment or hint
    exit_status = _exit_status(record)
    return JobDetails(
        job_id=job_id or str(record.get("Job_Id", "")),
        state=str(record.get("job_state", "")).strip().upper(),
        reason=reason,
        preempted="preempt" in reason.lower(),
        exit_code=None if exit_status is None else str(exit_status),
        raw={str(key): str(value) for key, value in record.items()},
    )


def _exit_status(record: Mapping[str, str]) -> int | None:
    """退出码：Torque 写 ``exit_status``，PBS Pro 写 ``Exit_status``——两个都认。"""
    for key in ("exit_status", "Exit_status"):
        raw = record.get(key)
        if raw is None:
            continue
        text = str(raw).strip()
        if not text:
            continue
        try:
            return int(text)
        except ValueError:
            return None
    return None


def _find_record(records: Mapping[str, dict[str, str]], job_id: str) -> dict[str, str] | None:
    """按作业号取记录：精确匹配，退一步再按数字部分匹配（``42`` ↔ ``42.server``）。"""
    if job_id in records:
        return records[job_id]
    wanted = _numeric(job_id)
    if not wanted:
        return None
    for key, record in records.items():
        if _numeric(key) == wanted:
            return record
    return None


def _numeric(job_id: str) -> str:
    match = re.match(r"^(\d+)", str(job_id).strip())
    return match.group(1) if match else ""


def _last_token(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


#: ``-W depend=`` 的类型：只在上游**成功**（退出码 0）后才放行。
DEPENDENCY_TYPE = "afterok"


def _dependency_option(depends_on: Sequence[str] | None) -> str:
    """把上游作业号列表拼成 ``-W depend=afterok:<id1>:<id2>``。

    PBS 的作业号是 ``42.server`` 形式（**不是**纯数字，这点与 SLURM 相反），
    所以校验用"数字 + 可选 ``.host``"；记录里的 ``local-1699…`` 这类脏值必须报错，
    不能悄悄拼进命令（``qsub`` 会拒收，看起来像"提交失败"，真实原因是上游选错了）。
    """
    if not depends_on:
        return ""
    ids = list(dict.fromkeys(str(item).strip() for item in depends_on if str(item).strip()))
    if not ids:
        return ""
    bad = [item for item in ids if not _JOB_ID_TOKEN.match(item)]
    if bad:
        raise PlatformError(
            f"上游作业号不是 PBS 形式，无法作为依赖：{bad}"
            "（期望 ``42`` 或 ``42.server``；无调度器平台的 id 形如 local-…）"
        )
    return f"-W depend={DEPENDENCY_TYPE}:{':'.join(ids)}"


__all__ = [
    "DEPENDENCY_TYPE",
    "SUBMIT_SCRIPT_NAME",
    "SUBMIT_TEMPLATE",
    "PbsAdapter",
    "job_details_from_record",
    "parse_qstat_records",
    "pbs_state_from_record",
]
