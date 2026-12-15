"""无调度器平台适配器（``scheduler: local`` / ``none``）。

对应 :file:`config/platforms/local.yaml`（以及用户自己在项目/用户层声明的 `scheduler: local` 平台）：
没有 SLURM/PBS，只有 SSH + ``mpirun``（直连的 ``test-host`` 就是这样）。
提交 = 后台 ``nohup`` 跑一个 ``run.sh``，因此"提交 → 查询 → 拉回"三源里的
``scheduler`` 一源由**心跳文件**（``.assayer_status`` 里的 ``EXIT_CODE``）代理，
:meth:`query` 会明确告诉调用方这一点，避免把"没有调度器"误当成"作业已完成"。
"""

from __future__ import annotations

import contextlib
import re
import shlex
import time
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel, ConfigDict

from assayer.models.plan import PlanStep
from assayer.platforms.base import (
    OUTCAR_SUMMARY_HEAD,
    OUTCAR_SUMMARY_PATTERN,
    OUTCAR_SUMMARY_TAIL,
    CommandResult,
    EnvProbe,
    JobHandle,
    PlatformAdapter,
    PlatformError,
    SchedulerState,
    TransferReport,
    convergence_lines,
    job_spec_for,
    prepare_lines,
    resolve_executable,
    summary_lines,
    version_probe_line,
)
from assayer.platforms.container import (
    ContainerProbe,
    container_digest_command,
    container_prefix,
    container_presence_command,
    container_version_command,
    launch_prefix,
    normalize_digest,
    parse_container_digest,
)

#: 无调度器时"作业 id"由 assayer 自己生成，前缀便于与 SLURM 数字 id 区分
LOCAL_JOB_PREFIX = "local"

#: 作业脚本写下的进程组号。cancel 只杀这个组（见 :meth:`LocalAdapter.cancel`）。
PID_FILE = ".assayer.pid"

#: POTCAR 拼装失败后的闸门（PL-3）：与 ``templates/_body.j2`` 里的同名片段保持**同口径**
#: （两处都是"平台层拼嵌一段 Python"的路径，只在引号/heredoc 细节上不同）。
#: 拼装程序自己已写 ``EXIT_CODE=3``；这里只保证：① 退出码非零就**中止**，绝不继续跑
#: 一个没有 POTCAR 的引擎；② 万一程序在写证据前就崩了（如解释器错误），补写
#: ``EXIT_CODE=3``——否则 ``read_heartbeat`` 会把作业永远当成"仍在运行"。
_POTCAR_ABORT_LINES = [
    "# PL-3：拼装失败必须停在 3，不能继续跑一个没有 POTCAR 的引擎",
    "ASSAYER_POTCAR_EXIT=$?",
    'if [ "$ASSAYER_POTCAR_EXIT" -ne 0 ]; then',
    '  if ! grep -q "^EXIT_CODE=" .assayer_status 2>/dev/null; then',
    '    { echo "EXIT_CODE=3"; echo "FINISHED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ)"; }'
    " >> .assayer_status",
    "  fi",
    "  exit 3",
    "fi",
]


class ProbeCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    command: str
    timeout: float = 30.0


#: 拼进远端命令的路径里不允许出现的字符（空白、引号、通配符、命令分隔符……）。
#: 见 ``LocalAdapter._remote_path``：这里宁可报错，也不要拼出一条语义不明的命令。
_UNSAFE_PATH_CHARS = re.compile(r"""[\s"'`$();&|<>*?\[\]{}!\\]""")

#: 探针路径里可以**原样**出现的字面字符（空白/引号/命令分隔符等一律交给
#: ``shlex.quote``；``$`` 由 :data:`_SHELL_VAR` 单独识别成变量）。
#: ⚠️ 判定用 :meth:`re.Pattern.fullmatch`，不能用 ``match`` + ``$``：Python 的
#: ``$`` 也匹配**末尾换行前**，``"/tmp/a\n"`` 会被当成安全字面量原样拼进命令
#: （实测未转义；``"abc\n$USER"`` 还能让前半段留在引号外）。
_SAFE_PROBE_PATH_CHARS = re.compile(r"[A-Za-z0-9/_.+:@%,=~-]+")

#: 只在这种简单形态下把 ``$VAR``/``${VAR}`` 交给远端 shell 展开；``${VAR:-x}``
#: 这类带默认值的写法当字面量处理（否则后半段会被拆出来拼成别的命令）。
_SHELL_VAR = re.compile(
    r"\$(?:\{(?P<braced>[A-Za-z_][A-Za-z0-9_]*)\}|(?P<bare>[A-Za-z_][A-Za-z0-9_]*))"
)


def _probe_path_expr(path: str, *, expand_variables: bool = True) -> str:
    """把远端路径变成探针命令里的**一个词**（PL-1）。

    ``probe_environment`` 曾经直接 ``shlex.quote`` 配置原串：``~/assayer_runs``
    变成 ``'~/assayer_runs'``、``/scratch/$USER`` 变成 ``'/scratch/$USER'``。单引号会
    阻止 ``~``/变量展开，于是远端 ``mkdir -p`` 建出字面量 ``~/assayer_runs`` 目录
    （workdir 假报可写）、scratch 永远假告警——三份内置平台配置默认就触发。

    现在的口径与执行路径**同一套**（见 :meth:`LocalAdapter._expand_remote_path`）：
    调用方先把 ``~``/``$HOME``/远端可查变量解析成**执行时真正会用的字符串**，再交给
    这里转义。``expand_variables=False`` 用于"执行侧按字面量处理、残留 ``$`` 不会被
    远端 shell 展开"的路径（如 ``remote_workdir``）：剩余 ``$`` 整段 quote 成字面量，
    让探针与执行给出一致结论。

    转义规则：

    * ``expand_variables=True`` 时开头 ``~/`` → ``$HOME/``（裸 ``~`` → ``$HOME``），
      ``$VAR``/``${VAR}`` → ``"${VAR}"``（双引号防词分割，但仍展开）；
    * 字面段能安全原样出现就原样，含空白等字符才 ``shlex.quote``（路径里的空格
      不会被拆成两个词）；安全判定用 ``fullmatch``（末尾换行不算安全）；
    * 含换行/其它控制字符的路径直接拒绝：它们不是合法路径，却足以把命令断成两行。

    例：``/home/u/assayer_runs`` → 原样；``/scratch/$USER``（未在本地解析时）→
    ``/scratch/"${USER}"``；``/tmp/a b`` → ``'/tmp/a b'``。
    """
    if not path:
        raise PlatformError("平台路径为空，无法在远端探测")
    if any(ord(char) < 32 or ord(char) == 127 for char in path):
        raise PlatformError(f"平台路径含控制字符（换行等），无法安全拼进远端命令：{path!r}")
    if not expand_variables:
        # 执行侧把这里当**字面量**（`_absolute_dir` 之后仍残留的 `$` 不会被展开）
        if _SAFE_PROBE_PATH_CHARS.fullmatch(path):
            return path
        return shlex.quote(path)
    if path == "~":
        path = "$HOME"
    elif path.startswith("~/"):
        path = "$HOME/" + path[2:]
    pieces: list[str] = []
    position = 0
    for match in _SHELL_VAR.finditer(path):
        literal = path[position : match.start()]
        if literal:
            pieces.append(
                literal if _SAFE_PROBE_PATH_CHARS.fullmatch(literal) else shlex.quote(literal)
            )
        name = match.group("braced") or match.group("bare")
        pieces.append(f'"${{{name}}}"')
        position = match.end()
    tail = path[position:]
    if tail:
        pieces.append(tail if _SAFE_PROBE_PATH_CHARS.fullmatch(tail) else shlex.quote(tail))
    return "".join(pieces)


def _exportable_remote_path(value: str) -> str:
    """把要写进 ``export X="…"`` 的路径里开头的 ``~`` 换成 ``$HOME``（PL-1）。

    双引号内 ``~`` **不会**展开，而 ``$HOME`` 会在远端 shell 里展开；不换的话
    ``potcar_root: ~/potcars`` 会让作业脚本导出字面量 ``~/potcars``，POTCAR 拼装
    直接 ``EXIT_CODE=3``（探针却因为按远端 shell 展开而报绿）。与
    :meth:`LocalAdapter._expand_remote_path` 解析出的值语义一致。
    """
    if value == "~":
        return "$HOME"
    if value.startswith("~/"):
        return "$HOME/" + value[2:]
    return value


class LocalAdapter(PlatformAdapter):
    """直连 ``mpirun`` 的平台适配器。"""

    scheduler = "local"

    def __init__(self, spec: Any, *, name: str = "local", transport: Any | None = None):
        super().__init__(spec)
        self.name = name
        self.transport = transport
        #: 远端 shell 变量名 → 解析值（``None`` = 查不到，路径里保持字面量）。见
        #: :meth:`_expand_remote_path`：只在路径真的含 ``$`` 时才查，且每个名字只查一次。
        self._remote_vars: dict[str, str | None] = {}

    # ------------------------------------------------------------------ 内部

    def _transport(self) -> Any:
        """取传输后端（惰性构造一次）。

        走 :func:`~assayer.platforms.ssh.factory.make_transport`，因此平台配置里的
        ``transport: auto|system|asyncssh`` 会生效；选中的后端记在
        :attr:`transport_backend`，由 ``doctor`` 打印（不靠猜"到底用了哪条"）。
        """
        if self.transport is None:
            from assayer.platforms.ssh.factory import make_transport

            self.transport = make_transport(self.spec.connection, platform_name=self.name)
        return self.transport

    @property
    def transport_backend(self) -> str:
        """当前（或将要）使用的传输后端标识；未构造时按配置推断。"""
        if self.transport is not None:
            return str(getattr(self.transport, "kind", "system"))
        requested = getattr(self.spec.connection, "transport", "auto")
        if requested == "asyncssh":
            return "asyncssh"
        if requested == "system":
            return "system"
        from assayer.platforms.ssh.factory import asyncssh_available

        ok, _reason = asyncssh_available(self.spec.connection, platform_name=self.name)
        return "asyncssh" if ok else "system"

    def _env_prefix(self) -> str:
        """在命令前拼上"source 环境脚本 + export 变量"的前缀（没有就是空串）。

        为什么探针必须带上它：这台机器的 ``vasp_std`` / ``POTCAR_ROOT`` 全靠
        ``~/.env/env.sh`` 提供，而**非交互 ssh 默认不读** ``~/.bashrc``，
        不 source 就会得到"未找到"的**假告警**（2026-10-01 踩过）。

        ``|| true`` 是有意的：脚本里个别检查失败不该让整条探针命令变成失败，
        否则"可执行文件找不到"会被"source 报错"掩盖。
        """
        parts: list[str] = []
        for script in self.spec.env.source_scripts or []:
            if not script:
                continue
            path = self._remote_path(script)
            parts.append(f". {path} >/dev/null 2>&1 || true; ")
        for key, value in (self.spec.env.env_vars or {}).items():
            parts.append(f"export {key}={shlex.quote(str(value))}; ")
        return "".join(parts)

    @staticmethod
    def _remote_path(path: str) -> str:
        """把路径安全地放进远端命令里。

        ⚠️ **不要用 ``shlex.quote`` 包这种路径**：它会产出单引号形式
        （``'$HOME/.env/env.sh'``），而单引号会阻止 ``$HOME`` **和 ``~``** 展开，
        实测（2026-10-01）在 asyncssh 下直接导致 `exit 1` 且没有任何输出——
        排查起来非常费劲。所以这里改口径：**只接受安全的字面路径**，
        或恰好以 ``$HOME/`` 开头的路径；其余一律报错（这种配置本来就该修）。
        """
        if path.startswith("~/"):
            path = "$HOME/" + path[2:]
        if path.startswith("$HOME/"):
            remainder = path[len("$HOME/") :]
            if remainder and not _UNSAFE_PATH_CHARS.search(remainder):
                return path
        elif path and not _UNSAFE_PATH_CHARS.search(path):
            return path
        raise PlatformError(
            f"平台环境脚本路径含不安全字符，无法安全拼进远端命令：{path!r}；"
            "请写成不含空白/引号/通配符的形式，或用 ~/ 开头的用户目录路径"
        )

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
        """生成 ``run.sh``（无调度器：直接 mpirun，退出码写回 ``.assayer_status``）。

        **P5-01 起平台只认 ``assayer.job.json``**：执行什么、标准输出落哪个文件、
        怎么算收敛、作业结束后留哪些证据，全部来自引擎渲染出的运行规范。以前这些
        事实（``> vasp.out``、``grep "reached required accuracy" OUTCAR``、POTCAR
        拼装块）硬编码在本函数里，于是"支持第二个引擎"必须改平台层。
        """
        spec = job_spec_for(step, files)
        env_config = self.spec.env
        resources = step.resource_request
        cores = resources.total_cores
        launcher = env_config.mpi_launcher or "mpirun"
        flags = " ".join(str(flag).replace("{cores}", str(cores)) for flag in env_config.mpi_flags)
        # P5-03：容器是平台属性，套在"启动器 + 可执行文件"外面（见 platforms/container.py）
        launch = launch_prefix(launcher=launcher, flags=flags, container=env_config.container)
        executable = resolve_executable(spec.executable, env_config)
        plan_fingerprint = (step.extra or {}).get("plan_fingerprint", "")
        arguments = " ".join(shlex.quote(str(value)) for value in spec.arguments)

        lines = [
            "#!/bin/bash",
            f"# assayer 无调度器运行脚本：{step.id}",
            f"# 配方：{step.recipe_id} v{step.recipe_version}",
            f"# 引擎：{spec.engine}（运行规范 {spec.executable}{' ' + arguments if arguments else ''}）",
            f"# 计划指纹：{plan_fingerprint}",
            f"# 渲染时间：{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
            "set -u",
            # ⚠️ 这里**不能**写 `cd <remote_workdir>`：两个原因
            #   ① 渲染期没有远端可查，`~` 展不开，`shlex.quote('~/x')` 会变成
            #      `cd '~/x'`——单引号阻止波浪号展开，于是 `cd` 直接失败
            #      （2026-10-01 的真实故障：``run.sh: line 7: cd: ~/assayer_runs:
            #      No such file or directory``，作业没跑却"提交成功"）；
            #   ② 作业本来就在自己的目录里启动（``submit`` 已经 ``cd`` 到作业目录），
            #      `cd` 到全局工作目录反而会把 `.assayer_status` 写到别处。
            #      所以：用 ``BASH_SOURCE`` 定位**脚本自己所在目录**，与调用方的 cwd 无关。
            'cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || exit 2',
            "{",
            '  echo "STARTED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ)"',
            '  echo "HOST=$(hostname)"',
            f'  echo "ASSAYER_STEP_ID={step.id}"',
            f'  echo "ASSAYER_ENGINE={spec.engine}"',
            '  echo "ASSAYER_TEMPLATE_VERSION=1"',
            "} > .assayer_status",
        ]
        if env_config.module_purge:
            lines.append("module purge 2>/dev/null || true")
        for script in env_config.source_scripts:
            lines.append(f"source {script}")
        for module in env_config.modules:
            lines.append(f"module load {module}")
        merged_env = {**env_config.env_vars, **(env or {})}
        for key, value in merged_env.items():
            lines.append(f'export {key}="{value}"')
        if env_config.potcar_root:
            lines.append(f'export POTCAR_ROOT="{_exportable_remote_path(env_config.potcar_root)}"')
        if env_config.pseudo_root:
            lines.append(f'export PSEUDO_ROOT="{_exportable_remote_path(env_config.pseudo_root)}"')
        if env_config.scratch_dir:
            lines.append(
                f'export ASSAYER_SCRATCH="{_exportable_remote_path(env_config.scratch_dir)}"'
            )

        if "potcar" in spec.prepare:
            # 赝势：本地没持有 POTCAR 时由远端按清单精确拼装（见 potcar_assembly_command）。
            # 用 `bash -s` + 引号 heredoc 包一层：整个片段作为脚本 stdin 喂给 bash，
            # 内部再嵌 Python heredoc 也不会与 generate 的 shell 引号规则打架。
            lines.append("bash -s <<'ASSAYER_POTCAR_BLOCK'")
            lines.append(potcar_assembly_command())
            lines.append("ASSAYER_POTCAR_BLOCK")
            lines.extend(_POTCAR_ABORT_LINES)
        # P3-01：上游产物就位（等上游 .assayer_status 的 EXIT_CODE，再拷 CONTCAR/CHGCAR）
        # P5-04：再加引擎要求的前置步骤（QE 的"把上游结构写回 qe.in"）——两者都在
        # "跑引擎之前"、都靠 `.assayer_status` 留证，所以走同一个函数
        lines.extend(prepare_lines(spec, step, satisfied=satisfied, skipped=skipped))
        lines.extend(
            [
                f'ASSAYER_EXEC="{executable}"',
                f'ASSAYER_LAUNCH="{launch}"',
                "set +e",
                f"$ASSAYER_LAUNCH $ASSAYER_EXEC {arguments} > {shlex.quote(spec.stdout)} 2>&1",
                "ASSAYER_EXIT=$?",
                "set -e",
                "{",
                '  echo "EXIT_CODE=$ASSAYER_EXIT"',
                '  echo "FINISHED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ)"',
                '  echo "ELAPSED_SECONDS=${SECONDS:-0}"',
            ]
        )
        lines.extend("  " + line for line in convergence_lines(spec))
        lines.append('  echo "CONVERGED=$ASSAYER_CONVERGED"')
        probe = version_probe_line(spec)
        if probe:
            lines.append("  " + probe)
        lines.append("} >> .assayer_status")
        lines.extend(summary_lines(spec, title=step.id))
        if spec.scratch_files:
            scratch_list = " ".join(shlex.quote(name) for name in spec.scratch_files)
            lines.extend(
                [
                    "# 把结果目录里的关键产物复制到 scratch（若配置了），避免 home 配额被打满",
                    'if [ -n "${ASSAYER_SCRATCH:-}" ] && [ -d "${ASSAYER_SCRATCH}" ]; then',
                    f'  cp -f {scratch_list} "${{ASSAYER_SCRATCH}}/" 2>/dev/null || true',
                    "fi",
                ]
            )
        lines.append("exit $ASSAYER_EXIT")
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------------ 远端

    def probe_environment(self) -> EnvProbe:
        probe = EnvProbe(host=self.spec.connection.target)
        try:
            result = self._transport().run("echo assayer-probe", timeout=20.0)
        except PlatformError as exc:
            probe.errors.append(str(exc))
            return probe
        if not result.ok:
            probe.errors.append(
                f"SSH 连接失败：{result.stderr.strip()[:300] or f'exit={result.exit_code}'}"
            )
            return probe
        probe.reachable = True

        workdir = self.spec.connection.remote_workdir
        # PL-1 口径统一：探针测的必须是**执行路径真正会用**的字符串
        # （`_absolute_dir` 会先展开 ~/$HOME/$VAR，随后 quote 成字面量）。
        # 因此这里用同一个 `_expand_remote_path`，残留 `$` 按字面量判断。
        workdir_expr = _probe_path_expr(self._expand_remote_path(workdir), expand_variables=False)
        mkdir = self._transport().run(
            f'ASSAYER_WD={workdir_expr}; mkdir -p "$ASSAYER_WD" && test -w "$ASSAYER_WD"'
        )
        probe.workdir_writable = mkdir.ok
        if not mkdir.ok:
            probe.errors.append(f"工作目录不可写：{workdir}")

        if self.spec.env.scratch_dir:
            scratch_dir = self.spec.env.scratch_dir
            # 执行侧走 `export ASSAYER_SCRATCH="…"`（远端 shell 运行时展开）：
            # 先按同一口径解析一遍，解析不了的残留变量仍交给远端 shell。
            scratch_expr = _probe_path_expr(self._expand_remote_path(scratch_dir))
            scratch = self._transport().run(
                f"ASSAYER_SCRATCH_PROBE={scratch_expr}; "
                'test -d "$ASSAYER_SCRATCH_PROBE" && test -w "$ASSAYER_SCRATCH_PROBE"'
            )
            probe.scratch_writable = scratch.ok
            if not scratch.ok:
                probe.warnings.append(f"scratch 不可写：{scratch_dir}")

        if self.spec.env.potcar_root:
            probe.potcar_root = self.spec.env.potcar_root
            potcar_expr = _probe_path_expr(self._expand_remote_path(self.spec.env.potcar_root))
            potcar = self._transport().run(f"{self._env_prefix()}test -r {potcar_expr}")
            probe.potcar_readable = potcar.ok
            if not potcar.ok:
                probe.errors.append(f"POTCAR_ROOT 不可读：{self.spec.env.potcar_root}")

        for module in self.spec.env.modules:
            check = self._transport().run(
                f"bash -lc {shlex.quote('module avail ' + module)} 2>/dev/null | grep -q . "
            )
            probe.modules_available[module] = check.ok

        for logical, executable in self.spec.env.executables.items():
            if self.container is not None:
                # 引擎在容器里跑时，**宿主机上没有这个可执行文件是正常的**——它该来自镜像。
                # 所以在宿主机上 `command -v` 只会得到一个假告警；真正的检查是
                # "镜像里有没有它"（见 _probe_engine_in_container）。
                # 这里先记成空串 = **未确认**，绝不能在没进过镜像之前报 OK
                # （2026-12-03：先写成 `executable`，doctor 就报了一个什么都没验证过的
                # "可执行 qe OK pw.x"）。
                probe.executables[logical] = ""
                continue
            # ⚠️ 必须先 source 环境脚本再查可执行文件：这台机器的 vasp_std 只在
            # `~/.env/env.sh` 之后才在 PATH 上，直接 `command -v` 会得到"未找到"
            # 的假告警（2026-10-01 踩过）
            check = self._transport().run(
                f"{self._env_prefix()}command -v {shlex.quote(executable)}"
            )
            probe.executables[logical] = executable if check.ok else ""
            if not check.ok:
                probe.warnings.append(
                    f"可执行文件 {executable} 不在 PATH 上"
                    "（已按平台配置 source 环境脚本后仍找不到，请检查 modules/source_scripts）"
                )
        probe.container = self.probe_container()
        if probe.container is not None:
            probe.errors.extend(probe.container.errors)
            probe.warnings.extend(probe.container.warnings)
            if probe.container.ok:
                self._probe_engine_in_container(probe)
        probe.scheduler_name = "none"
        probe.scheduler_available = False
        probe.warnings.append(
            "该平台没有调度器：作业以 nohup 方式直跑；"
            "「提交成功」只代表进程已启动，判定必须依赖 .assayer_status 与 OUTCAR"
        )

        df = self._transport().run(f"df -Pk {workdir_expr} | tail -n1")
        if df.ok:
            parts = df.stdout.split()
            if len(parts) >= 4:
                with contextlib.suppress(ValueError):
                    probe.disk_free_gb = round(int(parts[3]) / 1024 / 1024, 2)
        return probe

    def probe_container(self) -> ContainerProbe | None:
        """探测容器运行时、镜像与内容哈希（P5-03；没配容器返回 ``None``）。

        三件事分开查，因为它们失败的后果不同：运行时不在 = 这条平台根本跑不了；
        镜像不在 = 少了一次 ``pull``/``build``；哈希对不上 = **配置与镜像已经脱钩**，
        那是硬错误（"可复现"的锚点没了）。
        """
        container = self.container
        if container is None:
            return None
        probe = ContainerProbe(
            runtime=container.runtime,
            image=container.image,
            digest_expected=normalize_digest(container.image_digest),
        )
        version = self._transport().run(container_version_command(container), timeout=30.0)
        probe.runtime_version = version.stdout.strip() or None
        probe.runtime_available = version.ok
        if not version.ok:
            probe.errors.append(
                f"容器运行时 {container.runtime} 不可用："
                f"{version.stderr.strip()[:200] or f'exit={version.exit_code}'}"
                "（在远端 `command -v` 找不到，或当前用户没有访问守护进程的权限）"
            )
            return probe
        presence = self._transport().run(container_presence_command(container), timeout=60.0)
        probe.image_present = presence.ok and "image-ok" in presence.stdout
        if not probe.image_present:
            probe.errors.append(f"镜像不存在：{container.image}")
            return probe
        if container.apptainer_like and not container.image_is_file:
            # URI/registry 引用的 apptainer 镜像：presence 只验证了**运行时**在
            # （宿主机没有文件可 test -e），镜像本身要到首跑/runtime 解析时才知道。
            probe.warnings.append(
                f"镜像存在性未在宿主机验证（{container.runtime} 直接解析 URI/镜像名）："
                "探测只确认运行时可用，镜像能否拉取/解析要到首次运行才知道"
            )
        digest_command = container_digest_command(container)
        if digest_command is None:
            message = (
                "这个镜像引用取不到本地内容哈希（如 apptainer 直接跑 docker://…）："
                "溯源里不会写 digest，结果只能追到镜像名"
            )
            if container.image_digest:
                message += "；配置里的 image_digest 也因此未核对"
            probe.warnings.append(message)
            return probe
        digest = self._transport().run(digest_command, timeout=60.0)
        probe.digest = parse_container_digest(container, digest.stdout) if digest.ok else None
        if probe.digest is None:
            message = f"取镜像内容哈希失败：{digest.stderr.strip()[:200] or '没有输出'}"
            if container.image_digest:
                message += "；配置里的 image_digest 未核对"
            probe.warnings.append(message)
        elif probe.digest_expected and probe.digest != probe.digest_expected:
            probe.errors.append(
                f"镜像内容哈希与配置不符：配置 {probe.digest_expected}，实测 {probe.digest}"
                "（镜像被换过而配置没改：这条平台算出来的结果不可复现）"
            )
        return probe

    def container_facts(self) -> dict[str, str]:
        """进溯源的容器事实（提交时调用一次）。"""
        probe = self.probe_container()
        return probe.facts() if probe is not None else {}

    def _probe_engine_in_container(self, probe: EnvProbe) -> None:
        """在镜像里查一遍引擎可执行文件（``command -v`` 要在容器里跑）。

        为什么要真的起一个容器：镜像是"可复现运行"的锚点，而"镜像里到底有没有这个
        引擎、在不在 PATH 上"只有进去看才知道。失败只是**告警**——镜像可能故意不带
        引擎（比如把引擎 bind 进去），那由使用者负责。
        """
        container = self.container
        if container is None:
            return
        prefix = container_prefix(container)
        for logical, executable in self.spec.env.executables.items():
            result = self._transport().run(
                f"{prefix} sh -c {shlex.quote('command -v ' + executable)}", timeout=180.0
            )
            found = bool(result.ok and result.stdout.strip())
            probe.executables[logical] = executable if found else ""
            if not found:
                probe.warnings.append(
                    f"镜像 {container.image} 里找不到 {executable}"
                    "（容器里跑引擎要靠镜像自带它，或路径不在镜像的 PATH 上）"
                )

    def _remote_variable_value(self, name: str) -> str | None:
        """查一次远端 shell 变量的值（缓存；查不到返回 ``None``）。

        为什么执行路径要自己解析远端变量：``_absolute_dir`` 的结果随后会被
        ``shlex.quote`` 成**字面量**交给远端命令/传输层，远端 shell 不再有机会展开
        ``$USER``。不解析就会出现"探针按远端展开测到一个可写目录、作业却落在
        ``$USER`` 字面量目录"的分裂（PL-1）。变量名已经在 :data:`_SHELL_VAR` 里限定
        成 shell 标识符，拼进 ``printf`` 是安全的。
        """
        if name not in self._remote_vars:
            result = self._transport().run(f'printf %s "${{{name}}}"', timeout=30.0)
            value = result.stdout.strip() if result.ok else ""
            self._remote_vars[name] = value or None
        return self._remote_vars[name]

    def _expand_remote_path(self, path: str) -> str:
        """把配置路径展开成**执行时真正会用的字符串**（PL-1 口径统一）。

        展开顺序与 :meth:`_absolute_dir`/探针共用：

        1. ``~``/``~/x``：交给传输后端的 ``absolute()``（它用远端家目录展开）；
        2. ``$HOME``/``${HOME}`` 与其它 ``$VAR``/``${VAR}``：查远端 shell 的值后替换
           （每个变量只查一次）；查不到的变量**保持字面量**——执行路径随后会 quote
           成字面量，探针也按字面量判断（:func:`_probe_path_expr` 的
           ``expand_variables=False``），两边结论一致；
        3. 残留的引号/空白等交给调用方转义。

        注意：作业脚本里 ``export X="…"`` 的路径由**远端 shell 在运行时**展开，所以
        那里只要求"开头的 ``~`` 换成 ``$HOME``"（见 :func:`_exportable_remote_path`），
        解析值与这里一致。
        """
        transport = self._transport()
        absolute = getattr(transport, "absolute", None)
        expanded = str(absolute(path)) if callable(absolute) else path
        if "$" not in expanded:
            return expanded

        def replace(match: re.Match[str]) -> str:
            name = match.group("braced") or match.group("bare")
            value = self._remote_variable_value(name)
            return value if value else match.group(0)

        return _SHELL_VAR.sub(replace, expanded)

    def _absolute_dir(self, remote_dir: str) -> str:
        """把作业目录规范成**远端绝对路径**（``~``/``$HOME``/远端变量都展开）。

        ⚠️ 这一步不能省。``~`` 只在**会被 shell 展开的位置**（``cd ~/x``）有效；
        重定向（``> assayer-nohup.log``）与 SFTP 都不展开它。混用的后果是
        2026-10-01 在测试机上遇到的静默失败：``cd ~/...`` **命令成功了**，
        于是 submit 报告"已提交"，但 ``nohup`` 那条复合命令其实在错误的 cwd 下
        执行 / 根本没起来，远端既没有 ``assayer-nohup.log`` 也没有进程。
        所以：**进入任何命令或传输之前，先展开成绝对路径。**

        PL-1 起展开口径与探针统一：``$HOME``/``$VAR`` 也在这里解析（见
        :meth:`_expand_remote_path`），否则 ``remote_workdir: /scratch/$USER/x``
        会"探针绿、作业落字面量目录"。
        """
        return self._expand_remote_path(remote_dir)

    def ensure_remote_dir(self, remote_dir: str) -> CommandResult:
        return cast(
            CommandResult,
            self._transport().run(
                f"mkdir -p {shlex.quote(self._absolute_dir(remote_dir))}", timeout=30.0
            ),
        )

    def upload_files(self, remote_dir: str, files: Mapping[str, str | bytes]) -> TransferReport:
        return cast(
            TransferReport, self._transport().upload_files(self._absolute_dir(remote_dir), files)
        )

    def submit(
        self,
        remote_dir: str,
        script_name: str = "run.sh",
        *,
        depends_on: Sequence[str] | None = None,
    ) -> JobHandle:
        """直接起进程（无调度器）。

        ``depends_on`` 在这里**没有意义**：没有调度器就没有"排队等上游"这个概念，
        传进来只会被忽略——上游就绪由作业脚本的"产物就位"块等待（见
        ``platforms/base.py::render_staging_script``）。保留参数只为满足契约。
        """
        del depends_on
        job_id = f"{LOCAL_JOB_PREFIX}-{int(time.time())}"
        absolute = self._absolute_dir(remote_dir)
        # ``setsid`` 起独立会话，作业脚本自己把会话首进程（= 进程组号）写进
        # ``.assayer.pid``：cancel 靠它只杀**这个作业**的进程组，不再按进程名
        # 把同一台机器上别人的 vasp 一起杀掉（P3-11 补的粗粒度缺陷）。
        # 必须留 ``-f``：不带它时 setsid 会把 ssh 会话按在整个作业时长上（实测
        # ``nohup sleep 12 &`` 要等 12 秒）。``-f`` 只 fork 出 setsid 的父进程，
        # 真正跑作业的是被 setsid 提为会话首进程的子进程，所以 ``$$`` 记下的
        # 仍然是作业进程组号。
        inner = f"echo $$ > {PID_FILE}; exec bash {shlex.quote(script_name)}"
        # PL-4：末尾必须是 ``&&`` 而不是 ``;``。旧写法
        # ``(setsid …); echo <job_id>`` 会把 cd/chmod/setsid 的失败**掩盖**掉
        # （echo 永远成功 → 远端返回 0 → submit 记下 job_id、状态永远 QUEUED）。
        # 现在任一前置步骤失败，整条命令就是非零，``submit`` 据此抛 PlatformError。
        # 注意 ``setsid -f`` 本身只证明"作业进程已 fork 出去"，不证明引擎启动成功
        # ——后者仍由作业目录里的 ``.assayer_status`` 三源判定兜底。
        command = (
            f"cd {shlex.quote(absolute)} && "
            f"chmod +x {shlex.quote(script_name)} && "
            f"(setsid -f bash -c {shlex.quote(inner)} > assayer-nohup.log 2>&1 < /dev/null) && "
            f"echo {shlex.quote(job_id)}"
        )
        result = self._transport().run(command, timeout=45.0)
        if not result.ok:
            raise PlatformError(
                f"启动远端作业失败：{result.stderr.strip()[:300] or result.stdout.strip()[:300]}"
            )
        return JobHandle(
            remote_job_id=job_id,
            remote_dir=absolute,
            submitted_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            raw_output=result.stdout.strip(),
        )

    def query(self, job_ids: list[str]) -> dict[str, SchedulerState]:
        """无调度器平台：**没有**调度器状态可查，一律返回 ``UNKNOWN``。

        为什么不在平台层猜：作业的终态信号是**每个作业自己目录**里的
        ``.assayer_status``（EXIT_CODE 写回即结束），而 ``query`` 只拿得到 job_id、
        拿不到作业目录，只能去看那个共享工作目录——多作业时必然张冠李戴。
        所以这里如实承认"不知道"，由 ``status --poll`` 用 ``job.remote_dir``
        逐个探测心跳（见 ``cli/commands/status.py::_read_heartbeat``）。

        后果是严格正确的：``scheduler_state=UNKNOWN`` 不会映射成任何作业状态，
        判定会显式记录"调度器来源缺失"而不是假装 ``COMPLETED``（全局判据 3）。
        """
        return dict.fromkeys(job_ids, SchedulerState.UNKNOWN)

    def cancel(self, job_id: str, *, remote_dir: str | None = None) -> None:
        """取消作业：**按 pid 文件杀那个作业自己的进程组**，不按进程名扫全机。

        2026-11-23 的 P3-03 记录里这是明列的待办：旧实现 ``pkill -f vasp_std``
        会在同一台机器上把**所有** assayer 作业（甚至别人手工跑的 vasp）一起杀掉。
        现在 ``submit`` 让作业脚本把会话首进程（= 进程组号）写进 ``.assayer.pid``，
        这里 ``kill -TERM -PGID`` / ``-KILL -PGID`` 只动这一组。

        两个必须保留的细节：

        * **先核对命令行**：pid 文件可能属于已经结束的作业，而 pid 会被系统复用；
          只对 ``cmdline`` 里仍有 ``run.sh`` 或 ``vasp`` 的进程组动手，否则什么也
          不做（作业已经结束，取消本来就是幂等的）。
        * **没有 pid 文件的老作业**才退回按进程名杀：那是 2026-11 之前提交的作业，
          宁可粗粒度也不能让"取消"变成空操作；同时把这条退化写进日志由调用方看到。
        """
        if remote_dir:
            absolute = self._absolute_dir(remote_dir).rstrip("/")
            pidfile = f"{absolute}/{PID_FILE}"
            command = (
                f"if [ -s {shlex.quote(pidfile)} ]; then "
                f"  PGID=$(cat {shlex.quote(pidfile)}); "
                f'  if [ -r "/proc/$PGID/cmdline" ] && '
                f'tr "\\0" " " < "/proc/$PGID/cmdline" | grep -Eq "run\\.sh|vasp"; then '
                f'    kill -TERM -- "-$PGID" 2>/dev/null || true; '
                f"    sleep 1; "
                f'    kill -KILL -- "-$PGID" 2>/dev/null || true; '
                f"  fi; "
                f"  true; "
                f"else "
                f"  echo 'no-pid-file' >&2; "
                f"  pkill -9 -f 'vasp[_]std' 2>/dev/null || true; "
                f"  pkill -9 -f 'vasp[_]gam' 2>/dev/null || true; "
                f"fi"
            )
        else:
            # 兼容老调用方（没有作业目录可查）：保留原来的粗粒度行为。
            command = (
                "pkill -9 -f 'vasp[_]std' 2>/dev/null; pkill -9 -f 'vasp[_]gam' 2>/dev/null; true"
            )
        result = self._transport().run(command, timeout=30.0)
        # 退出码 1 = "没有匹配的进程"：取消幂等，不算失败。其余非零（尤其 -1 =
        # 会话中断）必须报出来，否则"取消没生效"会被静默吞掉。
        if not result.ok and result.exit_code != 1:
            raise PlatformError(f"取消作业 {job_id} 时远端返回 {result.exit_code}")

    def collect_outputs(self, remote_dir: str, files: list[str], local_dir: str) -> TransferReport:
        return cast(
            TransferReport,
            self._transport().download_files(self._absolute_dir(remote_dir), files, local_dir),
        )

    def stat_remote_files(self, remote_dir: str, files: list[str]) -> dict[str, int]:
        """远端文件大小批量探测（断点续算用；一次远端往返）。

        ``stat -c '%s %n'`` 输出 ``<size> <name>``；缺失的文件由 ``2>/dev/null``
        吞掉、``|| true`` 保证不会因为某个断点缺失而整条命令失败——"没有"是正常
        情况（``LWAVE=false`` 的配方本来就不写 WAVECAR）。
        """
        names = [Path(name).name for name in files]
        if not names:
            return {}
        quoted = " ".join(shlex.quote(name) for name in names)
        command = (
            f"cd {shlex.quote(self._absolute_dir(remote_dir))} && "
            f"stat -c '%s %n' {quoted} 2>/dev/null || true"
        )
        result = self._transport().run(command, timeout=60.0)
        sizes: dict[str, int] = {}
        for line in result.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].isdigit():
                sizes[parts[1]] = int(parts[0])
        return sizes

    def fetch_text_files(
        self, remote_dir: str, files: list[str], *, full: bool = False
    ) -> dict[str, str]:
        """把文本文件读回来（不落盘）。

        ``full=False``（默认）时 OUTCAR 只取"关键行摘要"：三源判定需要的就是
        ``reached required accuracy`` / ``FORCES`` / 能量 / 机时这几类行，
        把几十 MB 的 OUTCAR 整份读过来是浪费。

        ``full=True`` 用于 ``assayer fetch``：解析器要算最大受力与能量，
        必须拿到**完整** OUTCAR——摘要会丢掉最后一段 TOTAL-FORCE 块。
        """
        payload: dict[str, str] = {}
        absolute_dir = self._absolute_dir(remote_dir)
        for name in files:
            quoted_dir = shlex.quote(absolute_dir)
            quoted_name = shlex.quote(name)
            if name == "OUTCAR" and not full:
                # 摘要口径与基类 ``summarize_outcar_text`` 共用同一份正则与行数上限
                # （``platforms/base.py`` 的 ``OUTCAR_SUMMARY_*``）；这里只是把它算在远端。
                command = (
                    f"cd {quoted_dir} && "
                    f"(head -n {OUTCAR_SUMMARY_HEAD} {quoted_name}; "
                    f"grep -E '{OUTCAR_SUMMARY_PATTERN}' {quoted_name} | "
                    f"tail -n {OUTCAR_SUMMARY_TAIL})"
                )
            else:
                command = f"cd {quoted_dir} && (cat {quoted_name} 2>/dev/null || true)"
            result = self._transport().run(command, timeout=120.0 if full else 60.0)
            payload[name] = result.stdout
        return payload


def _potcar_elements(step: PlanStep) -> list[str]:
    """元素顺序（= POSCAR 的物种顺序，VASP 要求 POTCAR 与之一致）。"""
    doc = (step.extra or {}).get("render_doc") or {}
    variants = (step.resolved_parameters or {}).get("potcar_variants") or {}
    if variants:
        return [str(element) for element in variants]
    material = doc.get("material")
    if material is None:
        return []
    order: list[str] = []
    for site in material.structure:
        symbol = str(site.specie)
        if symbol not in order:
            order.append(symbol)
    return order


def manifest_variants(step: PlanStep) -> dict[str, str]:
    """元素 → 变体（来自规划期解析结果；远端拼装与 doctor 都用它）。"""
    return {
        str(k): str(v)
        for k, v in ((step.resolved_parameters or {}).get("potcar_variants") or {}).items()
    }


def potcar_assembly_command() -> str:
    """远端按 ``POTCAR.manifest.json`` **精确拼装** POTCAR 的命令片段。

    实现与理由见 :mod:`assayer.platforms.potcar_assembly`——两个平台共用同一段程序，
    避免"SLURM 拼对了、local 拼错了"这种只在某条路径上出现的事故。
    """
    from assayer.platforms.potcar_assembly import potcar_assembly_command as _command

    return _command()


def render_env_probe_script(probe: EnvProbe) -> str:
    """把探测结论渲染成人类可读报告（``assayer doctor`` 用）。"""
    lines = [f"平台 {probe.host}：" + ("可达" if probe.reachable else "不可达")]
    if probe.potcar_root:
        lines.append(
            f"  POTCAR_ROOT={probe.potcar_root} " + ("可读" if probe.potcar_readable else "不可读")
        )
    for name, available in probe.modules_available.items():
        lines.append(f"  module {name}: {'可用' if available else '不可用'}")
    for logical, executable in probe.executables.items():
        lines.append(f"  可执行 {logical}: {executable or '未找到'}")
    if probe.disk_free_gb is not None:
        lines.append(f"  剩余空间: {probe.disk_free_gb} GB")
    if probe.container is not None:
        info = probe.container
        lines.append(
            f"  容器 {info.runtime} "
            + ("可用" if info.runtime_available else "不可用")
            + f"；镜像 {info.image} "
            + ("在" if info.image_present else "不在")
            + (f"（{info.digest}）" if info.digest else "")
        )
    for warning in probe.warnings:
        lines.append(f"  ! {warning}")
    for error in probe.errors:
        lines.append(f"  ✗ {error}")
    return "\n".join(lines)


def local_paths(remote_dir: str, base: Path | None = None) -> Path:
    """把远端目录映射成本地运行目录（``.assayer/runs/<step>/``）。"""
    base = base or Path(".assayer") / "runs"
    return base / remote_dir.strip("/").replace("/", "_")
