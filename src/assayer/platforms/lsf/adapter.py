"""LSF（IBM Spectrum LSF）平台适配器（P5-02）。

与 SLURM/PBS 的差别都在"命令的形状"上，不在契约上；三者的公共骨架在
:class:`~assayer.platforms.scheduler.SchedulerAdapter` 里，本模块只保留 LSF 的差异：

* **提交**：``bsub < job.lsf``——LSF 从**标准输入**读脚本，把文件名当参数是错的
  （``bsub job.lsf`` 会把 ``job.lsf`` 当命令去执行）。作业号从
  ``Job <1234> is submitted to queue <normal>.`` 里取。
* **查询**：``bjobs -a -o 'jobid stat exit_code'``。用 ``-o`` 指定列而不是解析
  ``bjobs`` 的默认表格——默认表格的列宽随终端与字段内容变化，解析它必然在某天坏掉。
  ``-a`` 让"刚结束的作业"还在列表里（否则一结束就查不到，三源判定拿不到调度器一源）。
* **状态字母**：``DONE`` 只表示"跑完了"，成败看 ``exit_code``；``SSUSP`` 是
  LSF 的"系统挂起"，也就是抢占的表现形式（:attr:`JobDetails.preempted`）。
* **墙钟**：``#BSUB -W`` 要 ``[hour:]minute``，**不接受秒**。``24:00:00`` 要写成
  ``24:00``，直接照抄 SLURM 的 ``HH:MM:SS`` 会被 ``bsub`` 拒收。

额外模板键是 ``queue`` + ``account`` + ``lsf_walltime`` + ``lsf_memory_kb``。
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Sequence
from typing import Any

from assayer.models.plan import ResourceRequest
from assayer.models.platform import ResourcePool
from assayer.platforms.base import (
    EnvProbe,
    JobDetails,
    PlatformError,
    SchedulerState,
)
from assayer.platforms.scheduler import SchedulerAdapter

SUBMIT_TEMPLATE = "job.lsf.j2"
SUBMIT_SCRIPT_NAME = "job.lsf"

#: ``bjobs -o`` 的列（LSF 文档的字段名，小写即可；输出按空白分列）
BJOBS_FORMAT = "jobid stat exit_code"

#: LSF 的 ``STAT`` → 通用调度器状态。
#:
#: ``DONE`` 的成败要看 ``exit_code``（在 :func:`lsf_state_from_row` 里判）；
#: ``SSUSP`` 是系统挂起（抢占），``USUSP`` 是用户挂起，两者都映射成 ``SUSPENDED``，
#: 但只有前者会被标成抢占——两者的重试预算不同（设计文档 §6）。
_LSF_STATE_MAP: dict[str, SchedulerState] = {
    "PEND": SchedulerState.PENDING,
    "WAIT": SchedulerState.PENDING,
    "RUN": SchedulerState.RUNNING,
    "DONE": SchedulerState.COMPLETED,
    "EXIT": SchedulerState.FAILED,
    "ZOMBI": SchedulerState.FAILED,
    "PSUSP": SchedulerState.SUSPENDED,
    "USUSP": SchedulerState.SUSPENDED,
    "SSUSP": SchedulerState.SUSPENDED,
    "UNKWN": SchedulerState.UNKNOWN,
}

#: ``bsub`` 的确认行：``Job <1234> is submitted to queue <normal>.``
_SUBMITTED = re.compile(r"Job\s*<(\d+)>\s*is submitted", re.IGNORECASE)


class LsfAdapter(SchedulerAdapter):
    """LSF 平台适配器（``bsub`` / ``bjobs`` / ``bkill``）。"""

    scheduler = "lsf"
    submit_script_name = SUBMIT_SCRIPT_NAME
    #: ``-w "done(…) && done(…)"`` 能真正表达依赖。
    supports_dependencies = True
    submit_binary = "bsub"
    cancel_binary = "bkill"
    submit_template = SUBMIT_TEMPLATE
    #: LSF 的默认并行启动器通常是 ``mpirun``（配置里没写时用它）。
    default_launcher = "mpirun"

    # ------------------------------------------------------------------ 平台差异

    def _scheduler_context(self, resources: ResourceRequest) -> dict[str, Any]:
        """LSF 模板的额外键：``queue`` + ``account`` + 墙钟/内存（``#BSUB -W``/``-M``）。

        ``#BSUB -W`` 不接受秒，所以墙钟要按 :func:`lsf_walltime` 转成
        ``[hour:]minute``；内存用 KB。
        """
        return {
            "queue": resources.partition or self.spec.resources.default_partition,
            "account": self.spec.resources.account,
            "lsf_walltime": lsf_walltime(resources.walltime),
            "lsf_memory_kb": (int(resources.memory_gb * 1024 * 1024) if resources.memory_gb else 0),
        }

    def _dependency_option(self, depends_on: Sequence[str] | None) -> str:
        return _dependency_option(depends_on)

    def _parse_job_id(self, stdout: str) -> str:
        match = _SUBMITTED.search(stdout)
        if match is None:
            raise PlatformError(
                f"bsub 未返回可解析的作业号：{stdout.strip()[:200]!r}"
                "（期望形如 ``Job <1234> is submitted to queue <normal>.``）"
            )
        return match.group(1)

    def _script_argument(self, script_name: str) -> str:
        """LSF 从标准输入读脚本：``< job.lsf``（把文件名当参数会被当成命令执行）。"""
        return f"< {shlex.quote(script_name)}"

    # ------------------------------------------------------------------ 查询

    def query(self, job_ids: list[str]) -> dict[str, SchedulerState]:
        """``bjobs -a -o 'jobid stat exit_code'`` 批量查（含刚结束的作业）。"""
        states: dict[str, SchedulerState] = {}
        if not job_ids:
            return states
        rows = self._bjobs_rows(job_ids)
        for job_id, (stat, exit_code) in rows.items():
            states[job_id] = lsf_state_from_row(stat, exit_code)
        for job_id in job_ids:
            states.setdefault(job_id, SchedulerState.UNKNOWN)
        return states

    def inspect_job(self, job_id: str) -> JobDetails | None:
        """读一行 ``bjobs -o 'jobid stat exit_code'``（抢占检测，P2-03）。

        查不到返回 ``None`` = 这一路证据缺失。LSF 的 ``SSUSP`` 就是"被系统挂起"，
        在本项目里按抢占处理（PBS 那边则只认 ``comment`` 里的字面证据）。
        """
        rows = self._bjobs_rows([job_id])
        row = rows.get(job_id)
        if row is None:
            return None
        stat, exit_code = row
        return JobDetails(
            job_id=job_id,
            state=stat,
            reason="",
            preempted=stat == "SSUSP",
            exit_code=exit_code,
            raw={"jobid": job_id, "stat": stat, "exit_code": exit_code or ""},
        )

    # ------------------------------------------------------------------ 诊断

    def probe_environment(self) -> EnvProbe:
        probe = super().probe_environment()
        return self._probe_scheduler_environment(
            probe,
            warning=(
                "找不到 bsub：该平台要么没装 LSF，要么需要先 source LSF 的 profile"
                "（检查 env.source_scripts，通常是 /etc/profile.d/lsf.sh）"
            ),
        )

    # ------------------------------------------------------------------ 内部

    def _bjobs_rows(self, job_ids: Sequence[str]) -> dict[str, tuple[str, str | None]]:
        """跑一次 ``bjobs -a -o …``，返回 ``作业号 → (STAT, exit_code)``。

        ``-a`` 与 ``-o`` 都用上：前者保证刚结束的作业还在列表里，后者保证列序稳定。
        查询失败（作业已被清出、``-o`` 不被支持）不抛异常——当作"查不到"。
        """
        quoted = " ".join(shlex.quote(job_id) for job_id in job_ids)
        result = self._transport().run(
            f"{self._env_prefix()}bjobs -a -o {shlex.quote(BJOBS_FORMAT)} {quoted}", timeout=45.0
        )
        return parse_bjobs_rows(result.stdout)


# ---------------------------------------------------------------------------
# 解析（纯函数，便于离线验收）
# ---------------------------------------------------------------------------


def parse_bjobs_rows(text: str) -> dict[str, tuple[str, str | None]]:
    """把 ``bjobs -o 'jobid stat exit_code'`` 的输出解析成 ``作业号 → (STAT, exit)``。

    LSF 对查不到的作业会在 stderr 打 ``Job <123> is not found``，stdout 里只有
    有效行；这里按空白分列，第一列必须是纯数字作业号，否则忽略该行。
    """
    rows: dict[str, tuple[str, str | None]] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        stat = parts[1].upper()
        exit_code = parts[2] if len(parts) >= 3 else None
        if exit_code is not None and (not exit_code.lstrip("-").isdigit()):
            exit_code = None
        rows[parts[0]] = (stat, exit_code)
    return rows


def lsf_state_from_row(stat: str, exit_code: str | None) -> SchedulerState:
    """``(STAT, exit_code)`` → 通用调度器状态（``DONE`` 要看退出码）。"""
    state = _LSF_STATE_MAP.get(str(stat).strip().upper(), SchedulerState.UNKNOWN)
    if state is SchedulerState.COMPLETED:
        if exit_code is None:
            # 跑完了但没给退出码：不知道比猜成功安全（同 PBS 侧的理由）
            return SchedulerState.UNKNOWN
        return SchedulerState.COMPLETED if exit_code.strip() in {"0"} else SchedulerState.FAILED
    return state


def lsf_walltime(walltime: str) -> str:
    """``HH:MM:SS`` → LSF 的 ``[hour:]minute``（**不接受秒**，向上取整到分钟）。

    ``24:00:00`` → ``24:00``；``00:30:00`` → ``0:30``；``90``（= 90 分钟）→ ``1:30``。
    向上取整是保守的：作业宁可多排一分钟，也不要因为少排一秒被墙钟杀掉。
    """
    seconds = ResourcePool.walltime_to_seconds(walltime)
    minutes = max(1, -(-seconds // 60))
    return f"{minutes // 60}:{minutes % 60:02d}"


#: ``-w`` 的依赖函数：``done(id)`` = 上游**成功结束**（等价于 SLURM 的 ``afterok``）。
DEPENDENCY_TYPE = "done"


def _dependency_option(depends_on: Sequence[str] | None) -> str:
    """把上游作业号列表拼成 ``-w "done(1) && done(2)"``。

    LSF 的 ``-w`` 接受一整个**表达式**（``&&``/``||``/``!`` 与括号），所以用
    ``&&`` 连接多个 ``done()``：全部成功才放行。作业号必须是纯数字（LSF 的
    ``Job <1234>`` 就是数字），``local-…`` 这类脏值必须报错而不是拼进表达式。
    """
    if not depends_on:
        return ""
    ids = list(dict.fromkeys(str(item).strip() for item in depends_on if str(item).strip()))
    if not ids:
        return ""
    bad = [item for item in ids if not item.isdigit()]
    if bad:
        raise PlatformError(
            f"上游作业号不是纯数字，无法作为 LSF 依赖：{bad}"
            "（无调度器平台的 id 形如 local-…；上游必须由同一 LSF 集群提交）"
        )
    expression = " && ".join(f"{DEPENDENCY_TYPE}({job_id})" for job_id in ids)
    return f"-w {shlex.quote(expression)}"


__all__ = [
    "BJOBS_FORMAT",
    "DEPENDENCY_TYPE",
    "SUBMIT_SCRIPT_NAME",
    "SUBMIT_TEMPLATE",
    "LsfAdapter",
    "lsf_state_from_row",
    "lsf_walltime",
    "parse_bjobs_rows",
]
