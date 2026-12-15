"""SLURM 平台适配器（设计文档 §3.5）。

与兄弟适配器（PBS/LSF）共用
:class:`~assayer.platforms.scheduler.SchedulerAdapter` 的"本地通道 + 调度器"骨架
（渲染公共上下文、``submit`` 流程、``cancel``、作业名/日志前缀）；本模块只保留
SLURM 的差异：

* **渲染**：产出 ``job.slurm``（Jinja2 模板 + ``#SBATCH`` 指令），而不是 ``run.sh``；
  额外模板键是 ``partition`` + ``account`` + ``qos``；
* **提交**：``sbatch --parsable``（作业号是纯数字，多作业输出以 ``;`` 分隔）；
* **依赖**：``--dependency=afterok:<id1>:<id2>``（作业号必须纯数字）；
* **查询/取消**：走 ``squeue`` + ``sacct`` / ``scancel``，因此调度器是**真实存在的
  第三个证据来源**（三源交叉判定里的 ``scheduler``）。

提交脚本模板在 ``platforms/templates/job.slurm.j2``；模板里既有资源指令，
也有自检片段（退出码 + 收敛标记写回 ``.assayer_status``），
所以"作业成功但计算未收敛"可以被区分出来。
"""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Sequence
from typing import Any

from assayer.models.plan import PlanStep, ResourceRequest
from assayer.models.platform import EnvConfig
from assayer.platforms.base import (
    JobDetails,
    PlatformError,
    SchedulerState,
)
from assayer.platforms.scheduler import SchedulerAdapter

#: ``scontrol show job`` 是 ``key=value`` 平铺，值里可能有空格（Reason/Comment……），
#: 所以按"下一个 `` key=`` 之前"切分，而不是 ``split()``。
_SCONTROL_FIELD = re.compile(r"(\w+)=(.*?)(?=\s+\w+=|$)")

SUBMIT_TEMPLATE = "job.slurm.j2"
SUBMIT_SCRIPT_NAME = "job.slurm"

#: ``sacct`` 里这些状态映射成 SchedulerState（其余归 UNKNOWN，绝不猜"成功"）
_SACCT_MAP: dict[str, SchedulerState] = {
    "PENDING": SchedulerState.PENDING,
    "CONFIGURING": SchedulerState.PENDING,
    "REQUEUED": SchedulerState.PENDING,
    "RESIZING": SchedulerState.PENDING,
    "RUNNING": SchedulerState.RUNNING,
    "COMPLETING": SchedulerState.RUNNING,
    "COMPLETED": SchedulerState.COMPLETED,
    "FAILED": SchedulerState.FAILED,
    "TIMEOUT": SchedulerState.TIMEOUT,
    "CANCELLED": SchedulerState.CANCELLED,
    "NODE_FAIL": SchedulerState.NODE_FAIL,
    "PREEMPTED": SchedulerState.PREEMPTED,
    "SUSPENDED": SchedulerState.SUSPENDED,
    "OUT_OF_MEMORY": SchedulerState.FAILED,
    "BOOT_FAIL": SchedulerState.FAILED,
    "DEADLINE": SchedulerState.TIMEOUT,
}


class SlurmAdapter(SchedulerAdapter):
    """SLURM 平台适配器（``sbatch`` / ``squeue`` + ``sacct`` / ``scancel``）。"""

    scheduler = "slurm"
    submit_script_name = SUBMIT_SCRIPT_NAME
    #: 能真正表达任务依赖（见 :func:`_dependency_option`）。
    supports_dependencies = True
    submit_binary = "sbatch --parsable"
    cancel_binary = "scancel"
    submit_template = SUBMIT_TEMPLATE
    #: SLURM 的默认并行启动器是 ``srun``（配置里没写 ``mpi_launcher`` 时用它）。
    default_launcher = "srun"
    #: SLURM 的提交/取消命令不拼 ``_env_prefix()``（保持原行为，本轮只收敛重复）。
    scheduler_commands_use_env_prefix = False

    def __init__(self, spec, *, name: str = "slurm", transport=None):
        super().__init__(spec, name=name, transport=transport)

    # ------------------------------------------------------------------ 平台差异

    def _mpi_flags(self, env_config: EnvConfig, resources: ResourceRequest) -> str:
        # SLURM 用 ``srun -n`` 表达核数，``mpi_flags`` 里不放 ``{cores}``（保持原行为）。
        del resources
        return " ".join(env_config.mpi_flags)

    def _scheduler_context(self, resources: ResourceRequest) -> dict[str, Any]:
        """SLURM 模板的额外键：``partition`` + ``account`` + ``qos``。"""
        return {
            "partition": resources.partition or self.spec.resources.default_partition,
            "account": self.spec.resources.account,
            "qos": self.spec.resources.qos,
        }

    def _dependency_option(self, depends_on: Sequence[str] | None) -> str:
        return _dependency_option(depends_on)

    def _parse_job_id(self, stdout: str) -> str:
        # ``sbatch --parsable`` 可能输出 ``12345;cluster``，作业号是纯数字。
        job_id = stdout.strip().split(";")[0].strip()
        if not job_id.isdigit():
            raise PlatformError(f"sbatch 未返回可解析的 job_id：{stdout.strip()[:200]!r}")
        return job_id

    # ------------------------------------------------------------------ 查询

    def query(self, job_ids: list[str]) -> dict[str, SchedulerState]:
        """先查 ``squeue``（在跑/在排队），再查 ``sacct``（已结束）。"""
        states: dict[str, SchedulerState] = {}
        if not job_ids:
            return states
        ids = ",".join(job_ids)
        squeue = self._transport().run(f"squeue -h -j {shlex.quote(ids)} -o '%i %T'", timeout=30.0)
        if squeue.ok:
            for line in squeue.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    states[parts[0]] = _SACCT_MAP.get(parts[1].upper(), SchedulerState.UNKNOWN)
        remaining = [job_id for job_id in job_ids if job_id not in states]
        if remaining:
            sacct = self._transport().run(
                "sacct -n -P -j " + shlex.quote(",".join(remaining)) + " -o JobID,State,ExitCode",
                timeout=45.0,
            )
            if sacct.ok:
                for line in sacct.stdout.splitlines():
                    parts = line.strip().split("|")
                    if len(parts) < 2 or "." in parts[0]:
                        continue
                    raw_state = parts[1].split()[0].upper()
                    states[parts[0]] = _SACCT_MAP.get(raw_state, SchedulerState.UNKNOWN)
        for job_id in job_ids:
            states.setdefault(job_id, SchedulerState.UNKNOWN)
        return states

    def job_record(self, job_id: str) -> dict[str, str]:
        """``scontrol show job`` 的原始记录（抢占检测 ``Preempted`` 会用到）。"""
        result = self._transport().run(f"scontrol show job {shlex.quote(job_id)}", timeout=30.0)
        if not result.ok and not result.stdout.strip():
            return {}
        return parse_scontrol(result.stdout)

    def inspect_job(self, job_id: str) -> JobDetails | None:
        """读 ``scontrol show job`` 并解析出抢占字段（P2-03）。

        ``scontrol`` 不可用/作业已不在调度器里时返回 ``None``——调用方把"查不到"
        当成证据缺失，继续按 ``squeues``/``sacct`` 的粗粒度状态办事。
        """
        record = self.job_record(job_id)
        if not record:
            return None
        return job_details_from_record(record, job_id=job_id)

    # ------------------------------------------------------------------ 诊断

    def render_diagnostics(self, step: PlanStep) -> str:
        """把本平台的作业描述渲染成 JSON（写进运行目录，便于事后核对）。"""
        return json.dumps(self.describe(), indent=2, ensure_ascii=False)


#: ``sbatch --dependency`` 用的类型：只在上游**成功**（退出码 0）后才放行。
DEPENDENCY_TYPE = "afterok"


def _dependency_option(depends_on: Sequence[str] | None) -> str:
    """把上游作业号列表拼成 ``--dependency=afterok:<id1>:<id2>``（SLURM 用冒号分隔）。

    作业号必须是**纯数字**：它会被原样拼进远端命令行，而记录里的 id 可能是
    ``local-1699…``（无调度器平台）或别的脏值——那种情况必须报错，不能悄悄拼进
    命令里（拼坏了 ``sbatch`` 会拒收，看起来像"提交失败"，真实原因却是上游选错了）。
    重复 id 去重但保留顺序，便于人读。
    """
    if not depends_on:
        return ""
    ids = list(dict.fromkeys(str(item).strip() for item in depends_on if str(item).strip()))
    if not ids:
        return ""
    bad = [item for item in ids if not item.isdigit()]
    if bad:
        raise PlatformError(
            f"上游作业号不是纯数字，无法作为 SLURM 依赖：{bad}"
            "（无调度器平台的 id 形如 local-…；上游必须由同一 SLURM 集群提交）"
        )
    return f"--dependency={DEPENDENCY_TYPE}:{':'.join(ids)}"


# ---------------------------------------------------------------------------
# ``scontrol show job`` 解析（抢占检测，P2-03）
# ---------------------------------------------------------------------------

#: ``PreemptTime`` 这类字段在"没有值"时 SLURM 会写 ``None``/``Unknown``。
_BLANK_VALUES = frozenset({"", "none", "unknown", "n/a", "(null)", "null"})


def parse_scontrol(text: str) -> dict[str, str]:
    """把 ``scontrol show job`` 的 ``key=value`` 平铺输出解析成字典。

    SLURM 的值里可能有空格（``Reason=...``、``Comment=...``），所以不能简单
    ``split()``：这里按"下一个 `` key=`` 之前"切分。多作业输出（换行分隔）也能解析，
    后出现的同名字段覆盖先出现的——控制器一次只查一个作业，够用。
    """
    fields: dict[str, str] = {}
    if not text:
        return fields
    for key, value in _SCONTROL_FIELD.findall(text.replace("\n", " ").strip()):
        fields[key] = value.strip()
    return fields


def job_details_from_record(record: dict[str, str], *, job_id: str = "") -> JobDetails:
    """把 :func:`parse_scontrol` 的字典整理成 :class:`JobDetails`（纯函数，便于单测）。"""
    state = record.get("JobState", "").strip().upper()
    preempt_time = _none_if_blank(record.get("PreemptTime"))
    preempted = state == "PREEMPTED" or _truthy(record.get("Preempted"))
    if not preempted and preempt_time and state in {"PREEMPTED", "SUSPENDED"}:
        # SLURM 以 suspend 方式抢占：JobState=SUSPENDED + PreemptTime 有值
        preempted = True
    return JobDetails(
        job_id=job_id or record.get("JobId", ""),
        state=state,
        reason=record.get("Reason", ""),
        preempted=preempted,
        preempt_time=preempt_time,
        restart_count=_as_int(record.get("RestartCnt")),
        exit_code=_none_if_blank(record.get("ExitCode")),
        raw=dict(record),
    )


def _none_if_blank(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = str(value).strip()
    return None if stripped.lower() in _BLANK_VALUES else stripped


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"yes", "true", "1", "y"}


def _as_int(value: str | None) -> int:
    try:
        return int(str(value or "0").strip() or "0")
    except (TypeError, ValueError):
        return 0


__all__ = [
    "SUBMIT_SCRIPT_NAME",
    "SlurmAdapter",
    "job_details_from_record",
    "parse_scontrol",
]
