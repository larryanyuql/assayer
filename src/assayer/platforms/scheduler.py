"""调度器平台适配器基类：**本地通道之上再加一层调度器**。

## 为什么 ``is-a LocalAdapter`` 不等于"这是一个本地平台"

:class:`SchedulerAdapter` 继承 :class:`~assayer.platforms.local.adapter.LocalAdapter`，
但这不是语义上的"调度器平台就是一种本地平台"——恰恰相反，继承是为了**复用本地
通道的实现**（SFTP/SSH 传输、上传输入、拉回产物、远端目录展开、环境探测）：

* 调度器平台与本地平台在"怎么把文件送到远端、怎么把结果拿回来"上是**同一件事**；
* 差别只在"作业怎么启动、怎么查、怎么取消"——那是本类与三个子类负责的部分。

所以这里的 ``is-a`` 是**实现复用关系**，不是分类学断言。把这条写清楚是有原因的：
审查报告 V-7 指出 `SlurmAdapter is-a LocalAdapter` 会让读者以为"SLURM 是一个本地
平台"，而真正的语义是"SLURM 用本地通道 + 调度器"。**"本地"描述的是通道，不是平台。**

## 公共部分与子类 hook 的分工

本类承载三个调度器适配器（SLURM / PBS / LSF）**逐字相同或结构相同**的部分：

* :meth:`render_submit_script`：模板上下文的公共键（29 个）逐键构造，平台额外键由
  :meth:`_scheduler_context` 提供（**不合并语义不同的键**：SLURM 是
  ``partition``+``account``+``qos``，PBS 是 ``queue``+``account``，LSF 是
  ``queue``+``account``+``lsf_walltime``+``lsf_memory_kb``——每个平台模板拿到的
  键集合与重构前完全一致）；
* :meth:`submit`：``绝对路径 → 拼命令 → 失败抛 PlatformError（带各自二进制名）→
  解析 job_id → JobHandle`` 的公共流程；
* :meth:`cancel`：``<二进制> <job_id>`` 的公共取消流程（调度器按作业号精确取消）；
* :meth:`_job_name`：作业名净化（``recipe_id_step_name``，只留安全字符，截断 60）；
* :meth:`_log_prefix`：日志前缀（= :attr:`scheduler`，与重构前各模块常量逐字一致）；
* :meth:`_probe_scheduler_environment`：PBS/LSF 共用的 doctor 探针收尾。

差异用**子类 hook**表达，子类只实现差异：

* 类属性：:attr:`submit_binary` / :attr:`cancel_binary` / :attr:`submit_template` /
  :attr:`submit_script_name` / :attr:`default_launcher` /
  :attr:`scheduler_commands_use_env_prefix`；
* :meth:`_dependency_option`：上游作业号 → 各调度器的依赖表达式（文案各不相同）；
* :meth:`_parse_job_id`：提交输出 → 作业号（SBATCH 纯数字 / PBS ``42.server`` /
  LSF ``Job <1234>``）；
* :meth:`_scheduler_context`：该平台**额外**的模板键；
* :meth:`_mpi_flags`：MPI 参数串（SLURM 不替换 ``{cores}``，PBS/LSF 替换）；
* :meth:`_script_argument`：脚本名在命令行里的形态（LSF 走标准输入 ``< job.lsf``）。

**行为不变**是这层抽象的硬约束：脚本内容、命令字符串、异常类型与文案、JobHandle
字段、日志一律与重构前逐字一致（见 ``tests/`` 与审查报告 V-7 的验收口径）。
"""

from __future__ import annotations

import shlex
from abc import abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from assayer.models.plan import PlanStep, ResourceRequest
from assayer.models.platform import EnvConfig
from assayer.platforms.base import (
    EnvProbe,
    JobHandle,
    PlatformError,
    convergence_lines,
    job_spec_for,
    prepare_lines,
    resolve_executable,
    summary_lines,
    version_probe_line,
)
from assayer.platforms.container import launch_prefix
from assayer.platforms.local.adapter import LocalAdapter
from assayer.platforms.potcar_assembly import potcar_assembly_program as _potcar_assembly_program
from assayer.platforms.render import render_template


class SchedulerAdapter(LocalAdapter):
    """在本地通道（SFTP/SSH）之上加一层调度器的适配器基类。

    ``is-a LocalAdapter`` 表示**复用通道实现**（上传/收产物/远端目录），不代表
    "这是一个本地平台"——"本地"描述的是通道，不是平台（见模块 docstring）。
    """

    #: 提交/取消二进制在命令行里的写法（可含固定参数，如 ``sbatch --parsable``）。
    submit_binary: str = ""
    #: 取消作业的二进制（``scancel`` / ``qdel`` / ``bkill``）。
    cancel_binary: str = ""
    #: 提交脚本模板名（``job.slurm.j2`` / ``job.pbs.j2`` / ``job.lsf.j2``）。
    submit_template: str = ""
    #: 提交脚本文件名（由平台自己声明，组合根不再按 scheduler 分支硬编码）。
    submit_script_name: str = ""
    #: 配置里没写 ``env.mpi_launcher`` 时的默认并行启动器。
    default_launcher: str = "mpirun"
    #: 真调度器平台能表达任务依赖（``submit(depends_on=…)`` 真会生效）。
    supports_dependencies: bool = True
    #: 提交/取消命令前是否拼 ``_env_prefix()``（source 环境脚本 + export 变量）。
    #:
    #: PBS/LSF 的 ``qsub``/``qdel``/``bsub``/``bkill`` 常常不在非交互 ssh 的默认
    #: PATH 上，必须先 source；SLURM 的现行实现**不**拼前缀（保持原行为，
    #: 本轮重构只收敛重复、不改行为）。
    scheduler_commands_use_env_prefix: bool = True

    # ------------------------------------------------------------------ 渲染

    def render_submit_script(
        self,
        step: PlanStep,
        *,
        files: Mapping[str, str | bytes] | None = None,
        env: dict[str, str] | None = None,
        satisfied: Iterable[tuple[str, str]] = (),
        skipped: Iterable[tuple[str, str]] = (),
    ) -> str:
        """渲染本平台的提交脚本（公共模板上下文 + 平台额外键）。

        公共键**逐键复制**，平台键由 :meth:`_scheduler_context` 追加：三个模板拿到的
        键集合与重构前**完全相同**（少了会 ``StrictUndefined`` 报错，多了是静默变化，
        两者都不允许）。
        """
        spec = job_spec_for(step, files)
        resources = step.resource_request
        env_config = self.spec.env
        merged_env = {**env_config.env_vars, **(env or {})}
        executable = resolve_executable(spec.executable, env_config)
        flags = self._mpi_flags(env_config, resources)
        launcher = env_config.mpi_launcher or self.default_launcher
        arguments = " ".join(shlex.quote(str(value)) for value in spec.arguments)
        context: dict[str, Any] = {
            "step": step,
            "engine": spec.engine,
            "scheduler": self.scheduler,
            "resources": resources,
            "job_name": self._job_name(step),
            "log_prefix": self._log_prefix(step),
            "mail_type": None,
            "mail_user": None,
            "module_purge": env_config.module_purge,
            "modules": list(env_config.modules),
            "source_scripts": list(env_config.source_scripts),
            "env_vars": merged_env,
            "potcar_root": env_config.potcar_root,
            "pseudo_root": env_config.pseudo_root,
            # P5-01：POTCAR 拼装是**引擎的运行规范里要求**的前置步骤，不是平台的假设
            "potcar_prepare": "potcar" in spec.prepare,
            "potcar_assembly_program": _potcar_assembly_program(),
            "scratch_dir": env_config.scratch_dir,
            "executable": executable,
            "arguments": arguments,
            "stdout": spec.stdout,
            "launcher": launch_prefix(
                launcher=launcher, flags=flags, container=env_config.container
            ),
            "convergence_block": "\n".join("  " + line for line in convergence_lines(spec)),
            "version_probe": version_probe_line(spec),
            "summary_block": summary_lines(spec, title=step.id),
            "scratch_files": " ".join(shlex.quote(name) for name in spec.scratch_files),
            "prepare_lines": prepare_lines(spec, step, satisfied=satisfied, skipped=skipped),
            "remote_dir": self.spec.connection.remote_workdir,
            "plan_fingerprint": (step.extra or {}).get("plan_fingerprint", ""),
            "rendered_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        context.update(self._scheduler_context(resources))
        return render_template(self.submit_template, **context)

    # ------------------------------------------------------------------ 提交

    def submit(
        self,
        remote_dir: str,
        script_name: str | None = None,
        *,
        depends_on: Sequence[str] | None = None,
    ) -> JobHandle:
        """提交作业：``cd <绝对路径> && <提交二进制> [依赖] <脚本>``。

        公共流程只有一条：**先展开成绝对路径再拼命令**（``remote_workdir`` 默认是
        ``~/assayer_runs``，而 ``cd '~/x'`` 里的 ``~`` 不会被 shell 展开），然后拼
        依赖与脚本名、失败抛 :class:`PlatformError`（文案带各平台二进制名）、解析
        job_id、返回 :class:`JobHandle`。三个平台的差异分别落在
        :meth:`_submit_command` / :meth:`_dependency_option` / :meth:`_script_argument`
        / :meth:`_parse_job_id`。

        **依赖只放在命令行、不写进调度器指令头**：模板渲染是纯函数，dry-run 期还没有
        任何作业号；命令行是唯一能拿到真实 id 的位置。``afterok`` 让下游在调度器里
        "等上游成功"——不占槽、不吃机时；脚本内的等待块仍然保留，它才是正确性闸门
        （``CONVERGED=1`` + 产物非空），调度器依赖只是"不占槽"的优化。
        """
        if script_name is None:
            script_name = self.submit_script_name
        absolute = self._absolute_dir(remote_dir)
        command = self._submit_command(absolute)
        dependency = self._dependency_option(depends_on)
        if dependency:
            command += f" {dependency}"
        command += f" {self._script_argument(script_name)}"
        result = self._transport().run(command, timeout=60.0)
        if not result.ok:
            binary = self.submit_binary.split()[0]
            raise PlatformError(
                f"{binary} 提交失败：{result.stderr.strip()[:400] or result.stdout.strip()[:400]}"
            )
        job_id = self._parse_job_id(result.stdout)
        return JobHandle(
            remote_job_id=job_id,
            remote_dir=absolute,
            submitted_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            raw_output=result.stdout.strip(),
        )

    # ------------------------------------------------------------------ 取消

    def cancel(self, job_id: str, *, remote_dir: str | None = None) -> None:
        """``<取消二进制> <job_id>``：调度器平台按作业号精确取消。

        不需要也不应该用作业目录（P3-11 加了可选参数让无调度器平台能按 pid 文件杀
        进程组；调度器平台保持原有行为，忽略它）。
        """
        del remote_dir
        prefix = self._env_prefix() if self.scheduler_commands_use_env_prefix else ""
        result = self._transport().run(
            f"{prefix}{self.cancel_binary} {shlex.quote(job_id)}", timeout=30.0
        )
        if not result.ok:
            raise PlatformError(
                f"{self.cancel_binary} {job_id} 失败：{result.stderr.strip()[:300]}"
            )

    # ------------------------------------------------------------------ 子类 hook：命令形状

    def _submit_command(self, absolute: str) -> str:
        """提交命令的前半段：``[env 前缀]cd <绝对路径> && <提交二进制>``。"""
        prefix = self._env_prefix() if self.scheduler_commands_use_env_prefix else ""
        return f"{prefix}cd {shlex.quote(absolute)} && {self.submit_binary}"

    def _script_argument(self, script_name: str) -> str:
        """脚本名在命令行里的形态（默认是普通位置参数；LSF 覆写成 ``< file``）。"""
        return shlex.quote(script_name)

    def _mpi_flags(self, env_config: EnvConfig, resources: ResourceRequest) -> str:
        """MPI 参数串：把 ``{cores}`` 替换成本作业申请的总核数（PBS/LSF 的实现）。"""
        return " ".join(
            str(flag).replace("{cores}", str(resources.total_cores))
            for flag in env_config.mpi_flags
        )

    @abstractmethod
    def _dependency_option(self, depends_on: Sequence[str] | None) -> str:
        """把上游作业号列表拼成**该调度器**的依赖表达式（空表示没有依赖）。"""

    @abstractmethod
    def _parse_job_id(self, stdout: str) -> str:
        """从提交输出里解析作业号；解析不出来必须抛 :class:`PlatformError`。"""

    @abstractmethod
    def _scheduler_context(self, resources: ResourceRequest) -> dict[str, Any]:
        """该平台**额外**的模板键（键集合必须与重构前逐平台一致）。"""

    # ------------------------------------------------------------------ 公共小件

    @staticmethod
    def _job_name(step: PlanStep) -> str:
        """作业名：``{recipe_id}_{step_name}``，只保留安全字符，截断到 60。"""
        raw = f"{step.recipe_id}_{step.step_name}" if step.step_name else step.recipe_id
        safe = "".join(char if char.isalnum() or char in "._-" else "_" for char in raw)
        return safe[:60] or "assayer"

    def _log_prefix(self, step: PlanStep) -> str:
        """日志前缀：与 :attr:`scheduler` 一致（``slurm`` / ``pbs`` / ``lsf``）。"""
        del step
        return self.scheduler

    def _probe_scheduler_environment(self, probe: EnvProbe, *, warning: str) -> EnvProbe:
        """PBS/LSF 共用的 doctor 收尾：把调度器一栏改准（本地探针没有调度器概念）。

        ``warning`` 是该平台找不到提交二进制时的提示（各平台的环境加载方式不同）。
        """
        probe.warnings = [item for item in probe.warnings if "没有调度器" not in item]
        probe.scheduler_name = self.scheduler
        binary = self.submit_binary.split()[0]
        check = self._transport().run(f"{self._env_prefix()}command -v {binary}", timeout=30.0)
        probe.scheduler_available = check.ok
        if not check.ok:
            probe.warnings.append(warning)
        return probe


__all__ = ["SchedulerAdapter"]
