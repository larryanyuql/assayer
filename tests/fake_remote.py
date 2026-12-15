"""离线测试用的"假远端"（把远端实现成 ``tmp_path`` 下的目录树）。

从 ``test_e2e_integration.py`` 抽出来（P2-02 的续算测试也要用同一套假远端），
只实现 assayer 真正会发出的那几类远端命令，并记进 ``commands``，让测试可以断言
"到底调了哪些命令"。

**未实现的远端命令一律失败**（``exit_code=127``，stderr 写明"未实现"，命令同时记进
``unimplemented_commands``）。旧实现（V-10 ③）对未知命令返回 exit 0 + 空输出，
导致远端契约不可证伪：适配器把命令拼错、或改了命令形状，e2e 照样绿。所以这里宁可
红——新出现的命令要么是真实链路（在下面按真实语义补分支），要么是测试写错了命令。

覆盖的命令：``cd ... && <rest>``、``sha256sum``、``head``/``grep`` 摘要、``cat``、
``mkdir -p``、``stat -c '%s %n'``（断点文件探测）、``nohup``（local 提交）、
``sbatch``（slurm 提交）、``squeue``/``sacct``（调度器状态，可配置）、
``scontrol show job``（抢占检测，原始输出由 ``scontrol_records`` 提供）、
``qsub``/``qstat``/``qdel``（PBS）与 ``bsub``/``bjobs``/``bkill``（LSF，P5-02）。
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
from pathlib import Path
from types import SimpleNamespace

from assayer.platforms.base import summarize_outcar_text
from assayer.platforms.ssh.transport import SSHTransport

#: 命令前面可能带"先 source 环境脚本 / export 变量"的前缀（P5-02）：真集群上
#: ``qsub``/``bsub`` 常常不在非交互 ssh 的默认 PATH 上，适配器会先 source 再调。
#: 假远端要像 bash 一样把这层前缀**吃掉**，只看真正的命令。
_ENV_PREFIX = re.compile(r"^(?:\.\s+\S+|source\s+\S+|export\s+\S+=\S*)[^;]*;\s*")

#: 容器运行时（P5-03）：以运行时名字开头的命令按容器语义解释
_CONTAINER_RUNTIMES = ("docker", "podman", "apptainer", "singularity")


def _strip_env_prefix(command: str) -> str:
    text = command.strip()
    while True:
        match = _ENV_PREFIX.match(text)
        if match is None:
            return text
        text = text[match.end() :].strip()


#: 本测试进程创建过的假远端（``tests/conftest.py`` 的 autouse 夹具在用例结束后检查：
#: 没有用例静默吞掉"未实现的远端命令"）。用强引用列表是有意的——测试进程短命，泄漏无意义。
CREATED_TRANSPORTS: list[FakeTransport] = []


class FakeTransport(SSHTransport):
    """把远端实现成 ``tmp_path`` 下的一个目录树。"""

    #: 只写恢复元数据、不算业务输入上传的文件名（P2-07 提交标记）。
    METADATA_FILES = frozenset({".assayer_submit.json"})

    #: 测"未实现对未知命令失败"本身的用例在发未建模命令前把它设为 True；
    #: 其余用例保持 False：conftest 会在 teardown 断言没有未实现命令被静默吞掉。
    allow_unimplemented_commands = False

    def __init__(
        self,
        root: Path,
        *,
        scheduler_states: dict[str, str] | None = None,
        scontrol_records: dict[str, str] | None = None,
        job_id_start: int | None = None,
        exit_codes: dict[str, int] | None = None,
        binaries: set[str] | None = None,
        container_runtime: str | None = None,
        container_version: str = "29.0.0",
        container_images: dict[str, str] | None = None,
        container_sif: dict[str, str] | None = None,
        container_binaries: set[str] | None = None,
    ) -> None:
        self.root = root
        CREATED_TRANSPORTS.append(self)
        self.commands: list[str] = []
        #: 假远端**不认识**的远端命令（V-10 ③）：它们现在都按 127 失败。
        #: 用例可以断言"这条链路没有发出未建模的命令"；也为排查"该补哪个分支"留证据。
        self.unimplemented_commands: list[str] = []
        #: 作业号 → 调度器状态（``squeue``/``sacct``/``qstat``/``bjobs`` 用；
        #: 默认空 = 一律 UNKNOWN）。PBS 侧填状态字母（``R``/``C``…），LSF 侧填
        #: ``RUN``/``DONE`` 这类词——两边共用这一个字典，各自按自己的词汇解释。
        self.scheduler_states: dict[str, str] = dict(scheduler_states or {})
        #: 作业号 → 退出码（PBS 的 ``exit_status`` / LSF 的 ``exit_code`` 列）
        self.exit_codes: dict[str, int] = dict(exit_codes or {})
        #: 作业号 → ``scontrol show job`` 的原始输出（抢占检测用；默认没有输出）
        self.scontrol_records: dict[str, str] = dict(scontrol_records or {})
        #: 每次上传的记录（P2-06 故障注入验收用：断言"没重传 WAVECAR/CHGCAR"）
        self.uploads: list[dict] = []
        #: 每次提交的命令（``nohup`` / ``sbatch``；断言"没有重复提交"）
        self.submits: list[str] = []
        #: 每次取消的命令（``scancel`` / ``qdel`` / ``bkill``）
        self.cancelled: list[str] = []
        #: ``command -v <名字>`` 的答案（``None`` = 用例没声明假 PATH：假远端对
        #: ``command -v`` 一律回 exit 1 "不在 PATH"，不再静默成功）。
        #: ``assayer doctor`` 用它判断调度器命令在不在 PATH 上。
        self.binaries: set[str] | None = None if binaries is None else set(binaries)
        #: 容器运行时（P5-03）：``None`` = 这台机器上没有任何运行时。
        self.container_runtime = container_runtime
        self.container_version = container_version
        #: 镜像引用 → 内容哈希（docker/podman 的 ``image inspect``）
        self.container_images: dict[str, str] = dict(container_images or {})
        #: ``.sif`` 路径 → sha256（apptainer/singularity 用 ``sha256sum``）
        self.container_sif: dict[str, str] = dict(container_sif or {})
        #: 镜像里**有**的可执行文件（``<runtime> run … sh -c 'command -v x'`` 的答案）
        self.container_binaries: set[str] = set(container_binaries or ())
        #: 给 ``sbatch`` 分配**递增**作业号（P3-01 依赖测试要区分"上游/下游"）。
        #: ``None`` = 老行为：每次都返回同一个 424242（多数用例只提交一个作业）。
        self._job_id_start = job_id_start
        self._job_id_seq = 0
        self._ssh_binary = "fake-ssh"
        # 真实传输层会缓存家目录（用于把 `~` 展开成绝对路径）；假远端同样要给出，
        # 否则 `_absolute_dir` 会走 `printf %s "$HOME"` 那条真命令
        self._home = str(root)
        self.config = SimpleNamespace(connect_timeout=10, target="fake@localhost")

    # ------------------------------------------------------------------ 路径

    def home_dir(self) -> str:
        return str(self.root)

    def absolute(self, path: str) -> str:
        from assayer.platforms.ssh.base import expand_remote_path

        return expand_remote_path(path, self.home_dir())

    def _resolve(self, token: str) -> Path:
        token = token.strip().strip("'\"")
        token = token.replace("~/", "")
        if token.startswith("/"):
            return Path(token)
        return self.root / token

    @property
    def remote_root(self) -> Path:
        """远端"家目录"（测试里直接往 ``remote_root/<remote_dir>`` 写文件）。"""
        return self.root

    # ------------------------------------------------------------------ 命令解释

    def run(self, remote_command, options=None, *, timeout=None):  # type: ignore[override]
        """真的**解释**我们生成的那几种远端命令。"""
        from assayer.platforms.base import CommandResult

        self.commands.append(remote_command)
        cwd = self.root
        rest = _strip_env_prefix(remote_command)
        match = re.match(r"^cd\s+('(?:[^']*)'|\S+)\s+&&\s+(.*)$", rest, re.DOTALL)
        if match:
            cwd = self._resolve(match.group(1))
            rest = match.group(2)
        rest = rest.strip()
        if rest.startswith("(") and rest.endswith(")"):
            rest = rest[1:-1].strip()

        # 容器探测（P5-03）：`<runtime> version` / `<runtime> --version` /
        # `<runtime> image inspect` / `<runtime> run … sh -c 'command -v x'`，
        # 以及 `command -v <runtime> && … echo image-ok` 这种复合形式。
        # 必须排在 `command -v` 的通用分支**前面**：复合命令里也含 `command -v`。
        if "echo image-ok" in rest:
            return self._container_presence(remote_command, rest)
        if rest.startswith(_CONTAINER_RUNTIMES):
            if self.container_runtime and rest.startswith(self.container_runtime):
                return self._container_command(remote_command, rest)
            # 这台机器上没装这个运行时：`command not found` 的真实形状
            return CommandResult(
                command=remote_command,
                exit_code=127,
                stderr=f"{rest.split()[0]}: command not found",
            )

        # ``command -v <名字>``（doctor 探调度器/可执行文件在不在 PATH 上）
        # ``binaries is None`` = 用例没声明假 PATH：**不再**静默返回 0（旧行为让
        # "可执行文件拼错"也探绿），而是按真实 ``command -v`` 找不到的结论回 exit 1。
        # 命令本身是认得的，只是假远端没有 PATH 信息，所以不记进 ``unimplemented_commands``。
        binary_probe = re.search(r"command -v (\S+)", rest)
        if binary_probe:
            if self.binaries is None:
                return CommandResult(command=remote_command, exit_code=1)
            name = binary_probe.group(1).strip("'\"")
            return CommandResult(
                command=remote_command, exit_code=0 if name in self.binaries else 1
            )

        # 可达性探针：local 适配器 ``probe_environment`` 先发 ``echo assayer-probe``
        # （platforms/local/adapter.py:380）。容器探测的 ``echo image-ok`` 已在上面
        # 单独处理；这里按真实 echo 语义回显参数。
        echo = re.match(r"^echo\s+(.+)$", rest, re.DOTALL)
        if echo:
            return CommandResult(
                command=remote_command,
                exit_code=0,
                stdout=" ".join(shlex.split(echo.group(1))),
            )

        # 文件/目录探针：``probe_environment`` 会发
        # ``VAR=<path>; mkdir -p "$VAR" && test -w "$VAR"``、``test -r <path>``、
        # ``df -Pk <path> | tail -n1``（platforms/local/adapter.py:396-470）。
        # 假远端要按真实 shell 语义读 ``root`` 下的目录树，不能一律回 exit 0：
        # 否则"工作目录不可写"这类真实失败在 e2e 里永远测不出来。
        file_probe = self._file_probe(remote_command, rest, cwd)
        if file_probe is not None:
            return file_probe

        # 远端 shell 变量查询：local 适配器展开 ``…/$USER/…`` 前先问远端
        # （platforms/local/adapter.py:572 ``printf %s "${USER}"``；传输层探家目录
        # 也用 ``printf %s "$HOME"``）。假远端给出自己的一小组变量；**未定义的变量
        # 按真实 shell 行为回空串 + exit 0**——调用方据此保留字面量路径。
        printf = re.match(r"^printf\s+%s\s+(.+)$", rest)
        if printf:
            name = printf.group(1).strip("'\"").strip("${}")
            values = {"HOME": str(self.root), "USER": "fakeuser", "LOGNAME": "fakeuser"}
            return CommandResult(command=remote_command, exit_code=0, stdout=values.get(name, ""))

        # 模块探测：``bash -lc 'module avail <模块>' … | grep -q .``
        # （platforms/local/adapter.py:425，probe_environment 逐个模块问）。
        # 假远端没有 module 系统 ⇒ 一律"模块不可用"（与真实远端没装该模块同结论）；
        # 回 exit 0 会让"环境没配好"在 doctor/e2e 里永远看不见。
        if rest.startswith("bash -lc") and "module avail" in rest:
            return CommandResult(
                command=remote_command,
                exit_code=1,
                stderr="fake_remote：假远端没有 module 系统（模块一律不可用）",
            )

        # 调度器查询（slurm 适配器用；状态由 scheduler_states 配）
        if rest.startswith("squeue"):
            return CommandResult(command=remote_command, exit_code=0, stdout=self._squeue(rest))
        if rest.startswith("sacct"):
            return CommandResult(command=remote_command, exit_code=0, stdout=self._sacct(rest))
        if rest.startswith("scontrol"):
            # ``scontrol show job 777``：原始输出由 scontrol_records 提供（没有就失败）
            tokens = shlex.split(rest)
            job_id = tokens[-1].strip("'\"") if tokens else ""
            output = self.scontrol_records.get(job_id, "")
            return CommandResult(
                command=remote_command, exit_code=0 if output else 1, stdout=output
            )

        # PBS：``qstat [-x] -f <ids>``（在队列里的 / 历史记录）
        if rest.startswith("qstat"):
            return CommandResult(
                command=remote_command, exit_code=0, stdout=self._qstat(rest, history="-x" in rest)
            )
        if rest.startswith("qdel"):
            self.cancelled.append(rest)
            return CommandResult(command=remote_command, exit_code=0)
        # LSF：``bjobs -a -o 'jobid stat exit_code' <ids>``
        if rest.startswith("bjobs"):
            return CommandResult(command=remote_command, exit_code=0, stdout=self._bjobs(rest))
        if rest.startswith("bkill"):
            self.cancelled.append(rest)
            return CommandResult(command=remote_command, exit_code=0)

        # stat -c '%s %n' <files...>（断点文件探测）
        if rest.startswith("stat"):
            lines = []
            for token in shlex.split(rest.replace("|| true", "")):
                if token.startswith("-") or "%" in token or token.endswith("2>/dev/null"):
                    continue
                path = cwd / Path(token).name
                if path.is_file():
                    lines.append(f"{path.stat().st_size} {Path(token).name}")
            return CommandResult(command=remote_command, exit_code=0, stdout="\n".join(lines))

        # sha256sum <files...>（容器 .sif 的内容哈希）。真实 sha256sum 遇到缺失文件
        # 会继续算其它文件、但**整体 exit 1**——这里照做，不再"缺文件也 exit 0"。
        if rest.startswith("sha256sum"):
            names = shlex.split(rest)[1:]
            lines = []
            missing: list[str] = []
            for name in names:
                if name in self.container_sif:  # `.sif` 的哈希由用例直接给
                    lines.append(f"{self.container_sif[name]}  {name}")
                    continue
                path = cwd / Path(name).name
                if path.is_file():
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    lines.append(f"{digest}  {name}")
                else:
                    missing.append(name)
            return CommandResult(
                command=remote_command,
                exit_code=1 if missing else 0,
                stdout="\n".join(lines),
                stderr="\n".join(
                    f"sha256sum: {name}: No such file or directory" for name in missing
                ),
            )

        # local 适配器的取消命令（platforms/local/adapter.py:697-741）：有作业目录时
        # 是 ``if [ -s .assayer.pid ]; then … kill … PGID; … else pkill …``，没有时是
        # 裸 ``pkill …; true``。假远端没有真实进程 ⇒ 取消按"幂等成功"建模（与真实
        # 远端"作业已经结束"同结论），但命令要显式进 ``cancelled``。
        # ⚠️ 必须排在 OUTCAR 摘要分支**前面**：取消命令里含 ``grep -Eq``，以前会被
        # "含 grep -E 就回摘要"的宽条件误当成 fetch 摘要而静默成功。
        if rest.startswith("if [ -s ") or rest.startswith("pkill"):
            self.cancelled.append(rest)
            return CommandResult(command=remote_command, exit_code=0)

        # head/grep 组合（OUTCAR 摘要）：真实命令是
        # ``(head -n 60 X; grep -E '…' X | tail -n 200)``——整条命令的退出码取自
        # 末尾的 ``tail``（永远 0），所以"文件不存在也 exit 0"与真实 shell 一致。
        # 摘要口径**直接复用生产实现** ``summarize_outcar_text``（同一份正则与行数，
        # 不在这里维护第三套硬编码 pattern——否则 pattern 漂移时 e2e 发现不了）。
        if rest.startswith("head"):
            target = cwd / "OUTCAR"
            if not target.is_file():
                return CommandResult(command=remote_command, exit_code=0, stdout="")
            text = summarize_outcar_text(target.read_text(encoding="utf-8", errors="replace"))
            return CommandResult(command=remote_command, exit_code=0, stdout=text)

        # cat [-file] / cat file
        # 真实命令形如 ``(cat X 2>/dev/null || true)``：文件不存在也是 exit 0（``|| true``），
        # 所以这里缺文件回 0 与真实 shell 一致，不是"兜底成功"。
        if rest.startswith("cat"):
            names = [token for token in shlex.split(rest)[1:] if not token.startswith("-")]
            payload = []
            for name in names:
                path = cwd / Path(name).name
                if path.is_file():
                    payload.append(path.read_text(encoding="utf-8", errors="replace"))
            return CommandResult(command=remote_command, exit_code=0, stdout="".join(payload))

        if rest.startswith("mkdir -p"):
            try:
                self._resolve(shlex.split(rest)[-1]).mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                return CommandResult(command=remote_command, exit_code=1, stderr=f"mkdir: {exc}")
            return CommandResult(command=remote_command, exit_code=0)

        # local 平台提交命令：``… && (setsid -f bash -c '…' > assayer-nohup.log …) && echo <id>``。
        # 按 **setsid 命令词**识别，不按子串 "nohup"：旧写法命中的其实是日志文件名
        # ``assayer-nohup.log``——换个日志名就漏判，任何含该子串的命令也会被误当成提交。
        if re.search(r"\bsetsid\b", rest):
            self.submits.append(remote_command)
            return CommandResult(command=remote_command, exit_code=0, stdout="local-fake-1")
        # 调度器提交按命令词识别（sbatch/qsub/bsub 不会作为参数值出现在真实命令里）；
        # 子串匹配会让 ``cat job.slurm`` 之类含这些词的命令被误当成提交。
        if re.search(r"\bsbatch\b", rest):
            self.submits.append(remote_command)
            # SLURM 适配器要求 job_id 是纯数字
            if self._job_id_start is None:
                return CommandResult(command=remote_command, exit_code=0, stdout="424242")
            job_id = self._job_id_start + self._job_id_seq
            self._job_id_seq += 1
            return CommandResult(command=remote_command, exit_code=0, stdout=str(job_id))
        if re.search(r"\bqsub\b", rest):
            self.submits.append(remote_command)
            # PBS 的作业号带服务器后缀（``42.test-host``），不是纯数字
            if self._job_id_start is None:
                return CommandResult(command=remote_command, exit_code=0, stdout="424242.fake")
            job_id = self._job_id_start + self._job_id_seq
            self._job_id_seq += 1
            return CommandResult(command=remote_command, exit_code=0, stdout=f"{job_id}.fake")
        if re.search(r"\bbsub\b", rest):
            self.submits.append(remote_command)
            if self._job_id_start is None:
                return CommandResult(
                    command=remote_command,
                    exit_code=0,
                    stdout="Job <424242> is submitted to queue <normal>.",
                )
            job_id = self._job_id_start + self._job_id_seq
            self._job_id_seq += 1
            return CommandResult(
                command=remote_command,
                exit_code=0,
                stdout=f"Job <{job_id}> is submitted to queue <normal>.",
            )
        # 未建模的远端命令：**失败**（V-10 ③）。
        # 取 127 而不是 1：127 是 shell 的"命令找不到"口径，与"命令正确执行了、
        # 但远端返回业务失败（1）"在语义上可以区分；容器运行时缺失的分支也用 127
        # （见上），口径一致。空输出 + exit 0 是旧行为，它让"拼错命令"也能过 e2e。
        self.unimplemented_commands.append(remote_command)
        return CommandResult(
            command=remote_command,
            exit_code=127,
            stderr=f"fake_remote：未实现的远端命令：{remote_command}",
        )

    # ------------------------------------------------------------------ 文件探针

    def _probe_path(self, expr: str, cwd: Path, variables: dict[str, str]) -> Path:
        """把探针命令里的一个路径词解析成假远端目录树里的路径。

        真实远端会让 shell 展开 ``~``/``$VAR``；假远端只模拟 probe_environment
        真正会用的那几类：``ASSAYER_WD``/``ASSAYER_SCRATCH_PROBE`` 这类赋值、
        ``$HOME``（= 假远端 root）与相对路径（相对 ``cwd``）。
        """
        text = expr.strip().strip("'\"")
        for name, value in variables.items():
            text = text.replace("${" + name + "}", value).replace("$" + name, value)
        text = text.replace("${HOME}", str(self.root)).replace("$HOME", str(self.root))
        if text == "~":
            text = str(self.root)
        elif text.startswith("~/"):
            text = str(self.root / text[2:])
        path = Path(text)
        return path if path.is_absolute() else cwd / path

    def _file_probe(self, remote_command: str, rest: str, cwd: Path):
        """解释 ``test``/``mkdir -p``/``df`` 探针；不认识返回 ``None``。"""
        from assayer.platforms.base import CommandResult

        variables: dict[str, str] = {}
        assignment = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)=(.+?);\s*(.+)$", rest, re.DOTALL)
        if assignment:
            variables[assignment.group(1)] = assignment.group(2)
            rest = assignment.group(3).strip()

        def probe(expr: str) -> Path:
            return self._probe_path(expr, cwd, variables)

        # ``mkdir -p X``（可带 ``&& test -w X``：临时目录建好后必须可写）
        mkdir = re.match(r"^mkdir\s+-p\s+(.+?)(?:\s*&&\s*test\s+-w\s+(.+))?$", rest)
        if mkdir:
            path = probe(mkdir.group(1))
            try:
                path.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                return CommandResult(command=remote_command, exit_code=1, stderr=f"mkdir: {exc}")
            if mkdir.group(2) is not None and not os.access(probe(mkdir.group(2)), os.W_OK):
                return CommandResult(
                    command=remote_command, exit_code=1, stderr=f"test: 不可写：{path}"
                )
            return CommandResult(command=remote_command, exit_code=0)

        # ``test -X X``（可带 ``&& test -w X``：目录必须在且可写）
        test_match = re.match(r"^test\s+(-[a-zA-Z])\s+(.+?)(?:\s*&&\s*test\s+-w\s+(.+))?$", rest)
        if test_match:
            flag, expr, writable = test_match.group(1), test_match.group(2), test_match.group(3)
            path = probe(expr)
            ok = self._test_flag(flag, path)
            if ok and writable is not None:
                ok = os.access(probe(writable), os.W_OK)
            return CommandResult(command=remote_command, exit_code=0 if ok else 1)

        # ``df -Pk <path> | tail -n1``：只取最后一行，磁盘余量本身离线不可知，
        # 给一个能解析的合理值（``disk_free_gb`` 只用于告警展示）。
        if re.match(r"^df\s+-Pk\b", rest):
            return CommandResult(
                command=remote_command,
                exit_code=0,
                stdout="fakefs 104857600 1024 104856576 1% /",
            )
        return None

    @staticmethod
    def _test_flag(flag: str, path: Path) -> bool:
        """``test`` 的单目判断（只实现 probe 真正会用到的几个）。"""
        match flag:
            case "-e":
                return path.exists()
            case "-f":
                return path.is_file()
            case "-d":
                return path.is_dir()
            case "-r":
                return path.exists() and os.access(path, os.R_OK)
            case "-w":
                return path.exists() and os.access(path, os.W_OK)
            case _:
                return False

    # ------------------------------------------------------------------ 容器

    def _container_presence(self, remote_command: str, rest: str):
        """``command -v <runtime> && <查镜像> && echo image-ok`` 的答案。"""
        from assayer.platforms.base import CommandResult

        runtime = self.container_runtime
        # ``binaries is None`` = 用例没声明假 PATH：这时以 ``container_runtime``
        # 为准（"运行时配了就算在"），不再额外要求 ``docker`` 出现在假 PATH 里。
        ok = runtime is not None and (self.binaries is None or runtime in self.binaries)
        known = {**self.container_images, **self.container_sif}
        if ok:
            ok = any(image in rest for image in known)
        return CommandResult(
            command=remote_command, exit_code=0 if ok else 1, stdout="image-ok" if ok else ""
        )

    def _container_command(self, remote_command: str, rest: str):
        """运行时命令的答案：版本、镜像哈希、容器里的可执行文件。"""
        from assayer.platforms.base import CommandResult

        tokens = shlex.split(rest)
        if "version" in tokens or "--version" in tokens:
            return CommandResult(command=remote_command, exit_code=0, stdout=self.container_version)
        if "inspect" in tokens:
            image = tokens[-1].strip("'\"")
            digest = self.container_images.get(image)
            if digest is None:
                return CommandResult(
                    command=remote_command, exit_code=1, stderr=f"No such image: {image}"
                )
            return CommandResult(command=remote_command, exit_code=0, stdout=digest)
        if "-c" in tokens:
            script = tokens[tokens.index("-c") + 1]
            name = script.removeprefix("command -v ").strip()
            if name in self.container_binaries:
                return CommandResult(command=remote_command, exit_code=0, stdout=f"/usr/bin/{name}")
            return CommandResult(command=remote_command, exit_code=1)
        # 运行时的其它子命令（``run``/``exec``/``inspect --format`` 以外的形状）没有
        # 建模：真实 docker/podman 对未知子命令是非零退出，这里同样**失败**，
        # 不能悄悄回 0 让"容器命令拼错"在 e2e 里看不出来。
        self.unimplemented_commands.append(remote_command)
        return CommandResult(
            command=remote_command,
            exit_code=127,
            stderr=f"fake_remote：未实现的容器命令：{remote_command}",
        )

    # ------------------------------------------------------------------ PBS / LSF
    #: PBS 的"还在队列里"状态字母（其余视为已结束、只在 ``qstat -x`` 里出现）
    _PBS_ACTIVE = frozenset({"Q", "W", "T", "M", "H", "S", "R", "E", "B"})

    @staticmethod
    def _scheduler_ids(rest: str) -> list[str]:
        """取命令里的作业号：跳过选项与 ``-o`` 的格式串。"""
        tokens = shlex.split(rest.replace("|| true", ""))
        ids: list[str] = []
        skip_next = False
        for token in tokens[1:]:
            if skip_next:
                skip_next = False
                continue
            if token == "-o":
                skip_next = True
                continue
            if token.startswith("-"):
                continue
            ids.append(token.strip("'\""))
        return ids

    def _qstat(self, rest: str, *, history: bool) -> str:
        chunks: list[str] = []
        for job_id in self._scheduler_ids(rest):
            state = self.scheduler_states.get(job_id)
            if state is None:
                continue
            if not history and state.upper() not in self._PBS_ACTIVE:
                continue  # 结束的作业从队列里消失了，只有 ``-x`` 查得到
            lines = [f"Job Id: {job_id}", f"    job_state = {state}", "    queue = batch"]
            if job_id in self.exit_codes:
                lines.append(f"    exit_status = {self.exit_codes[job_id]}")
            chunks.append("\n".join(lines))
        return "\n\n".join(chunks)

    def _bjobs(self, rest: str) -> str:
        lines: list[str] = []
        for job_id in self._scheduler_ids(rest):
            stat = self.scheduler_states.get(job_id)
            if stat is None:
                continue
            code = self.exit_codes.get(job_id)
            lines.append(f"{job_id} {stat} {code if code is not None else '-'}")
        return "\n".join(lines)

    def _job_ids(self, rest: str) -> list[str]:
        # ``-j 424242`` / ``-j '424242,424243'``（非贪婪，避免把后面的 ``-o ...`` 吞掉）
        match = re.search(r"-j\s+(['\"]?)([^'\"]+?)\1(?:\s|$)", rest)
        if not match:
            return []
        return [item.strip() for item in match.group(2).split(",") if item.strip()]

    def _squeue(self, rest: str) -> str:
        lines = [
            f"{job_id} {state}"
            for job_id in self._job_ids(rest)
            for state in [self.scheduler_states.get(job_id, "UNKNOWN")]
            if state in {"PENDING", "RUNNING"}
        ]
        return "\n".join(lines)

    def _sacct(self, rest: str) -> str:
        lines = [
            f"{job_id}|{state}|0:0"
            for job_id in self._job_ids(rest)
            for state in [self.scheduler_states.get(job_id, "UNKNOWN")]
            if state not in {"PENDING", "RUNNING", "UNKNOWN"}
        ]
        return "\n".join(lines)

    # ------------------------------------------------------------------ 真实行为

    def run_script(self, remote_dir: str, script: str, *, job_id: str = "local-1") -> str:
        """ "执行"提交脚本：模拟远端跑完 VASP，产出 OUTCAR/.assayer_status。

        这不是远端命令通道（不走 :meth:`run`），而是 e2e 里"作业已经跑完"的显式
        模拟：返回值 ``job_id`` 是调用契约（job_id 由测试传入），不是兜底成功。
        """
        directory = self._resolve(remote_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self.commands.append(f"[job {job_id}] {script.splitlines()[0]}")
        return job_id

    def write_remote_text(self, remote_dir: str, name: str, text: str) -> None:  # type: ignore[override]
        """写提交标记这类恢复元数据：落盘但**不**记进 ``uploads``（不算业务输入上传）。"""
        directory = self._resolve(remote_dir)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / Path(name).name).write_text(text, encoding="utf-8")

    def upload_files(self, remote_dir: str, files, *, verify: bool = True):  # type: ignore[override]
        from assayer.platforms.base import TransferReport

        directory = self._resolve(remote_dir)
        directory.mkdir(parents=True, exist_ok=True)
        report = TransferReport(method="fake")
        # 恢复元数据（提交标记）不算"业务输入上传"：测试断言"没重传 WAVECAR/CHGCAR"
        # 时不该被这类旁路写入干扰。
        if not all(str(name) in self.METADATA_FILES for name in files):
            self.uploads.append(
                {"remote_dir": remote_dir, "files": sorted(str(name) for name in files)}
            )
        for name, content in files.items():
            data = content.encode("utf-8") if isinstance(content, str) else content
            path = directory / Path(name).name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            report.files[name] = len(data)
            report.hashes[name] = hashlib.sha256(data).hexdigest()
        report.verified = True
        return report

    def download_files(self, remote_dir: str, files, local_dir, *, verify: bool = True):  # type: ignore[override]
        from assayer.platforms.base import TransferReport

        source = self._resolve(remote_dir)
        target = Path(local_dir)
        target.mkdir(parents=True, exist_ok=True)
        report = TransferReport(method="fake")
        for name in files:
            path = source / Path(name).name
            if not path.is_file():
                report.diagnostics.append(f"{name}：远端不存在（跳过）")
                continue
            data = path.read_bytes()
            (target / Path(name).name).write_bytes(data)
            report.files[name] = len(data)
            report.hashes[name] = hashlib.sha256(data).hexdigest()
        report.verified = True
        return report

    def fetch_text_files(self, remote_dir: str, files, *, full: bool = False):  # type: ignore[override]
        directory = self._resolve(remote_dir)
        payload: dict[str, str] = {}
        for name in files:
            path = directory / Path(name).name
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if name == "OUTCAR" and not full:
                # 摘要口径与生产实现同一份（``summarize_outcar_text``），不另维护正则
                text = summarize_outcar_text(text)
            payload[name] = text
        return payload


__all__ = ["FakeTransport"]
