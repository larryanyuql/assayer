"""SSH/SFTP 传输层（设计文档 §3.5、§8.1）。

实现选择（与设计文档的偏差要写清楚）：

* **早期设计**写过 ``asyncssh`` 异步连接池 + ``rsync`` 优先/SFTP 回退；实现没有走那条路：
  现在是两条可互换后端——**系统 OpenSSH 客户端**（``ssh``/``scp``，默认）与 ``asyncssh``
  （**同步外观**、每次操作 ``asyncio.run``）——**没有常驻连接池、没有 rsync**。
  P0 先做系统 ssh 的理由：
  理由是：① 本机私钥带口令，解密副本只存在于 Windows ssh-agent，系统 ssh 直接可用；
  ② 出错时 stderr 原样可读（异步栈的报错最难排查）；
  ③ P0 只有单作业、少量小文件，异步池没有收益。
  接口（``run`` / ``upload`` / ``download`` / ``probe``）与异步实现同形，
  P2 换成 ``asyncssh`` 池时不需要改调用方。
* **引号纪律**：所有远端命令都在这里用 :func:`shlex.quote` 逐参数拼装，
  绝不把 PowerShell 的引号规则带进远端 shell。
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shlex
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from assayer.models.platform import SSHConfig
from assayer.platforms.base import CommandResult, PlatformError, TransferReport


class SSHRunOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    check: bool = False
    timeout: float = 120.0
    input_text: str | None = None
    binary: bool = False


class SSHTransport:
    """基于系统 OpenSSH 的传输层。"""

    #: 后端标识（``doctor``/诊断输出用它区分两条后端）
    kind = "system"

    def __init__(self, config: SSHConfig, *, ssh_binary: str | None = None) -> None:
        self.config = config
        self._home: str | None = None
        self.ssh_binary = ssh_binary or shutil.which("ssh") or "ssh"
        self.scp_binary = shutil.which("scp") or "scp"
        self._base_options = self._build_options()

    # ------------------------------------------------------------------ 命令构造

    def _build_options(self) -> list[str]:
        """``ssh`` 的连接选项（端口用 ssh 的小写 ``-p``）。"""
        options = self._common_options()
        if self.config.port and self.config.port != 22:
            options += ["-p", str(self.config.port)]
        return options

    def _common_options(self) -> list[str]:
        """``ssh``/``scp`` 共用、且与端口表示无关的连接选项。

        端口单独拼的原因见 :meth:`scp_argv`：两条命令的端口选项字母不同
        （``ssh -p`` / ``scp -P``），共用列表里混进端口就会在另一边变成游离参数。
        """
        cfg = self.config
        options: list[str] = [
            "-o",
            f"ConnectTimeout={int(cfg.connect_timeout)}",
            "-o",
            f"ServerAliveInterval={int(cfg.keepalive_interval)}",
            "-o",
            "BatchMode=yes",
        ]
        if cfg.strict_host_key_checking:
            options += ["-o", "StrictHostKeyChecking=yes"]
            if cfg.known_hosts:
                options += ["-o", f"UserKnownHostsFile={cfg.known_hosts}"]
        else:
            options += ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null"]
        if cfg.key_path:
            options += ["-i", str(Path(cfg.key_path).expanduser())]
        if cfg.jump_host:
            options += ["-J", cfg.jump_host]
        return options

    def ssh_argv(self, remote_command: str) -> list[str]:
        return [self.ssh_binary, *self._base_options, self.config.target, remote_command]

    def scp_argv(self, local: str, remote: str, *, direction: str = "up") -> list[str]:
        """构造 ``scp`` 的完整 argv（本类只用于下载；``up`` 方向保持同形以备复用）。

        ⚠️ 端口选项在 ``ssh`` 与 ``scp`` 里**不是同一个字母**：``ssh`` 是小写 ``-p``，
        ``scp`` 是大写 ``-P``（``scp -p`` 是"保留时间戳"）。历史实现只是从 ssh 的
        选项里删掉 ``-p`` 这个 flag、把端口值 ``2222`` 留成了游离位置参数，于是
        ``port != 22`` 时 scp 把端口当源文件（``2222: No such file``）——上传正常、
        ``fetch`` 拉回全失败（PL-5）。这里改成"共用选项 + 各自的端口选项"重建，
        不再从 ssh argv 里过滤。

        路径能力边界：

        * IPv6 主机按 scp 语法包成 ``user@[2001:db8::1]:path``（见 :meth:`_remote_spec`）；
        * 本地/远端路径**逐项放进 argv**（不拼 shell 字符串），含空格的路径在这一层
          不会被拆开；远端一侧的空格由 scp 自己负责转义（本层不做额外引号，也**未在
          真机长期验证**含空格远路径的互通性）。
        """
        options = self._common_options()
        if self.config.port and self.config.port != 22:
            options += ["-P", str(self.config.port)]
        if direction == "up":
            return [self.scp_binary, *options, local, self._remote_spec(remote)]
        return [self.scp_binary, *options, self._remote_spec(remote), local]

    def _remote_spec(self, remote: str) -> str:
        """``scp`` 的远端规格 ``user@host:path``。

        IPv6 主机必须写成 ``user@[2001:db8::1]:path``：方括号把地址里的冒号与
        "地址:路径"的分隔冒号区分开。配置里已带方括号的主机不再重复加。
        """
        host = self.config.host
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        prefix = f"{self.config.user}@{host}" if self.config.user else host
        return f"{prefix}:{remote}"

    def describe(self) -> dict[str, Any]:
        return {
            "target": self.config.target,
            "port": self.config.port,
            "jump_host": self.config.jump_host,
            "key_path": self.config.key_path,
            "ssh_binary": self.ssh_binary,
            "strict_host_key_checking": self.config.strict_host_key_checking,
        }

    # ------------------------------------------------------------------ 执行

    def run(
        self,
        remote_command: str,
        options: SSHRunOptions | None = None,
        *,
        timeout: float | None = None,
    ) -> CommandResult:
        """执行一条远端命令（``remote_command`` 已经是完整的 shell 命令字符串）。

        ``timeout`` 是给常见用法的便捷参数：``run(cmd, timeout=30)`` 等价于
        ``run(cmd, SSHRunOptions(timeout=30))``。
        """
        opts = options or SSHRunOptions()
        if timeout is not None:
            opts = opts.model_copy(update={"timeout": timeout})
        argv = self.ssh_argv(remote_command)
        try:
            completed = subprocess.run(
                argv,
                capture_output=True,
                timeout=opts.timeout,
                input=(opts.input_text.encode("utf-8") if opts.input_text is not None else None),
                check=False,
            )
        except FileNotFoundError as exc:
            raise PlatformError(
                f"找不到 ssh 客户端（{self.ssh_binary}）；Windows 上用 "
                "C:/Windows/System32/OpenSSH/ssh.exe，或检查 PATH"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise PlatformError(f"远端命令超时（{opts.timeout}s）：{remote_command[:200]}") from exc

        result = CommandResult(
            command=remote_command,
            exit_code=completed.returncode,
            stdout=completed.stdout.decode("utf-8", errors="replace"),
            stderr=completed.stderr.decode("utf-8", errors="replace"),
        )
        if opts.check and not result.ok:
            result.raise_for_status()
        return result

    def home_dir(self) -> str:
        """远端家目录的绝对路径（缓存）。

        为什么系统 ssh 后端也需要它：**远端路径必须以绝对路径使用**。
        作业目录里的 ``~`` 在 ``cd ~/...`` 里会被 shell 展开，但在重定向
        （``> assayer-nohup.log``）和 SFTP 里**不会**——混用就会得到"命令成功、
        文件却没生成"的静默失败（2026-10-01 在测试机上踩过）。
        """
        if self._home is None:
            # 超时给足余量（见 asyncssh 后端同名方法的说明）
            probe_timeout = max(float(self.config.connect_timeout) * 3, 45.0)
            result = self.run('printf %s "$HOME"', timeout=probe_timeout)
            home = result.stdout.strip().strip('"')
            if not result.ok or not _looks_absolute(home):
                result = self.run("echo %HOME%", timeout=probe_timeout)
                home = result.stdout.strip().strip('"')
            if not _looks_absolute(home):
                raise PlatformError(
                    f"取不到 {self.config.target} 的家目录："
                    f"{result.stderr.strip()[:200] or result.stdout.strip()[:120]}"
                )
            self._home = home.replace("\\", "/")
        return self._home

    def absolute(self, path: str) -> str:
        """把远端路径规范成绝对路径（``~`` 用 :meth:`home_dir` 展开）。"""
        from assayer.platforms.ssh.base import expand_remote_path

        return expand_remote_path(path, self.home_dir())

    def run_argv(self, *parts: str, options: SSHRunOptions | None = None) -> CommandResult:
        """按参数列表拼远端命令（**自动 shlex 转义**，优先用这个）。"""
        return self.run(" ".join(shlex.quote(str(part)) for part in parts), options)

    # ------------------------------------------------------------------ 传输

    def upload_files(
        self, remote_dir: str, files: Mapping[str, str | bytes], *, verify: bool = True
    ) -> TransferReport:
        """上传文件并（默认）用 sha256 校验（设计文档 §8.1「传输不完整」对策）。

        上传的"校验尝试过但失败"一律**硬失败**（内容可能是错的）：哈希不一致、
        请求文件缺哈希、`sha256sum` 命令不可用都会抛 :class:`PlatformError`；
        远端 ``sha256sum`` 输出里的无关噪声行（HPC 登录 shell 打的
        ``Lmod: loaded …`` 等）只进 ``diagnostics``，不参与失败判定（M1）。
        """
        report = TransferReport(method="scp")
        if not files:
            return report
        payload: dict[str, str] = {}
        for name, content in files.items():
            data = content.encode("utf-8") if isinstance(content, str) else content
            payload[name] = base64.b64encode(data).decode("ascii")
            report.files[name] = len(data)
            report.hashes[name] = hashlib.sha256(data).hexdigest()

        # 用一条 ssh 会话把全部文件按 base64 落盘：避免多次建连、避免远端转义问题
        remote_script = _upload_script(remote_dir, payload)
        result = self.run(remote_script, SSHRunOptions(timeout=max(60.0, 30.0 + len(files) * 10.0)))
        if not result.ok:
            raise PlatformError(
                f"上传到 {self.config.target}:{remote_dir} 失败：{result.stderr.strip()[:500]}"
            )
        if verify:
            diagnostics, failures = self._verify_remote_hashes(remote_dir, report.hashes)
            report.diagnostics.extend(diagnostics)
            report.verified = not failures
            if failures:
                raise PlatformError("上传后哈希校验未通过：" + "; ".join(failures))
        else:
            report.verified = False
        return report

    def _verify_remote_hashes(
        self, remote_dir: str, expected: Mapping[str, str]
    ) -> tuple[list[str], list[str]]:
        """远端 ``sha256sum`` ↔ 本地哈希逐文件比对，返回 ``(诊断, 失败原因)``。

        失败原因只包含三类：哈希不一致、请求文件缺哈希、校验手段不可用
        （见 :func:`evaluate_upload_verification`）；噪声行只进诊断。
        """
        names = " ".join(shlex.quote(name) for name in expected)
        command = f"cd {shlex.quote(remote_dir)} && sha256sum {names}"
        result = self.run(command, SSHRunOptions(timeout=60.0))
        actual, noise = parse_sha256sum_output(result.stdout)
        tool_error = sha256sum_tool_error(result.exit_code, result.stderr, parsed_any=bool(actual))
        if result.exit_code != 0 and tool_error is None:
            noise.append(
                f"远端 sha256sum 退出码非零（exit={result.exit_code}，"
                f"部分文件缺失/不可读；已取得哈希的文件照常比对）："
                f"{result.stderr.strip()[:200]}"
            )
        return evaluate_upload_verification(expected, actual, noise=noise, tool_error=tool_error)

    def download_files(
        self, remote_dir: str, files: list[str], local_dir: str | Path, *, verify: bool = True
    ) -> TransferReport:
        """拉回远端文件，并用"远端 ``sha256sum`` ↔ 本地 sha256"逐文件校验。

        ``verified`` 的判据是**显式的哈希比对结论**（:func:`evaluate_download_verification`），
        不是诊断文本里有没有某个子串：远端没有 ``sha256sum``（命令失败）、输出格式
        无法解析、文件缺失、本地对拉回内容算的哈希与远端不一致，都会让
        ``verified=False`` 并在 ``diagnostics`` 里写明是哪一类原因（PL-7）。
        """
        report = TransferReport(method="scp")
        target_dir = Path(local_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        # 先取远端哈希，再下载，最后用本地哈希比对。拿不到远端哈希不能当成"校验通过"，
        # 但"文件缺失"与"校验手段不可用"必须分开报告（前者是产物问题，后者是环境问题）。
        remote_hashes: dict[str, str | None] = {}
        noise: list[str] = []
        tool_error: str | None = None
        if verify and files:
            names = " ".join(shlex.quote(name) for name in files)
            result = self.run(
                f"cd {shlex.quote(remote_dir)} && sha256sum {names}",
                SSHRunOptions(timeout=60.0),
            )
            parsed, noise = parse_sha256sum_output(result.stdout)
            remote_hashes.update(parsed)
            tool_error = sha256sum_tool_error(
                result.exit_code, result.stderr, parsed_any=bool(parsed)
            )
            if result.exit_code != 0 and tool_error is None:
                # 有哈希输出（或至少命令本身可用）而退出码非零 = 部分文件缺失/不可读；
                # 逐文件缺失由结论函数分类，这里只留事实，不谎报"命令执行失败"。
                noise.append(
                    f"远端 sha256sum 退出码非零（exit={result.exit_code}，"
                    f"部分文件缺失/不可读）：{result.stderr.strip()[:200]}"
                )

        local_hashes: dict[str, str | None] = {}
        for name in files:
            remote_path = f"{remote_dir.rstrip('/')}/{name}"
            argv = self.scp_argv(str(target_dir / Path(name).name), remote_path, direction="down")
            completed = subprocess.run(argv, capture_output=True, check=False)
            if completed.returncode != 0:
                message = completed.stderr.decode("utf-8", errors="replace").strip()
                if "No such file" in message or "not found" in message.lower():
                    report.diagnostics.append(f"{name}：远端不存在（跳过）")
                    local_hashes[name] = None
                    continue
                raise PlatformError(f"下载 {name} 失败：{message[:300]}")
            local_path = target_dir / Path(name).name
            data = local_path.read_bytes()
            report.files[name] = len(data)
            digest = hashlib.sha256(data).hexdigest()
            report.hashes[name] = digest
            local_hashes[name] = digest
        diagnostics, verified = evaluate_download_verification(
            local_hashes,
            remote_hashes,
            verify=verify,
            noise=noise,
            tool_error=tool_error,
        )
        report.diagnostics.extend(diagnostics)
        report.verified = verified
        return report


#: ``sha256sum`` 输出的一行：``<64 位十六进制>␠␠<文件名>``（二进制模式是 ``*文件名``）。
#: 单独解析而不是 ``line.split()``：不对上格式的行（HPC 登录 shell 往 stdout 打的
#: ``Lmod: loaded …``、BSD/macOS 的 ``SHA256 (f) = …``）要能被识别成**噪声**——只进
#: 诊断，绝不参与"哈希不一致"判定（M1：否则一台本来能用的集群会整条 submit 失败）。
_SHA256SUM_LINE = re.compile(r"^(?P<digest>[0-9a-fA-F]{64})[ \t]+\*?(?P<name>.+)$")


def parse_sha256sum_output(stdout: str) -> tuple[dict[str, str], list[str]]:
    """解析远端 ``sha256sum`` 的输出，返回 ``(文件名 → sha256, 噪声行诊断)``。

    噪声是"对不上 ``sha256sum`` 行格式、但也不说明传输有问题"的内容：只进
    ``TransferReport.diagnostics``，**不判失败**。真正的失败由调用方按"请求文件
    缺哈希 / 哈希不一致 / 校验手段不可用"三类判断。
    文件名允许含空格（取第一段空白之后的全部内容），二进制模式的 ``*`` 前缀会剥掉。
    """
    hashes: dict[str, str] = {}
    noise: list[str] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        match = _SHA256SUM_LINE.match(line)
        if match is None:
            noise.append(f"已忽略 sha256sum 输出中的噪声行：{line[:120]}")
            continue
        hashes[match.group("name")] = match.group("digest").lower()
    return hashes, noise


def sha256sum_tool_error(exit_code: int, stderr: str, *, parsed_any: bool) -> str | None:
    """判断远端 ``sha256sum`` 是否"校验手段不可用"（而不是文件缺失）。

    返回说明文字 = 不可用；``None`` = 命令本身可用，缺输出/退出码归因到具体文件
    （由逐文件比对分类）。判据：

    * 已经解析出至少一行哈希 → 命令可用；
    * ``exit`` 126/127 或 stderr 出现 ``command not found``/``not recognized``
      （POSIX shell / cmd.exe 的两种典型措辞）→ 命令不存在/不可执行；
    * ``exit=0`` 却没有任何可解析输出 → 输出被吞/被包装，同样视为手段不可用。
    """
    if parsed_any:
        return None
    text = stderr.strip()[:200]
    if exit_code == 0:
        return "sha256sum 无任何可解析输出（校验手段不可用）"
    lowered = stderr.lower()
    if exit_code in (126, 127) or "command not found" in lowered or "not recognized" in lowered:
        return f"sha256sum 命令不可用（exit={exit_code}）：{text}"
    return None


def evaluate_upload_verification(
    expected: Mapping[str, str],
    remote_hashes: Mapping[str, str | None],
    *,
    noise: Sequence[str] = (),
    tool_error: str | None = None,
) -> tuple[list[str], list[str]]:
    """上传校验结论：返回 ``(诊断, 失败原因)``。

    失败原因只有三类：哈希不一致、请求文件缺哈希、校验手段不可用（``tool_error``）。
    ``noise``（输出里的无关行）只进诊断——**不参与失败判定**（M1）。
    """
    diagnostics = list(noise)
    failures: list[str] = []
    if tool_error is not None:
        failures.append(f"校验手段不可用：{tool_error}")
    for name, digest in expected.items():
        remote = remote_hashes.get(name)
        if remote is None:
            if tool_error is None:
                failures.append(f"{name}（缺哈希：远端 sha256sum 未给出该文件）")
        elif remote != digest:
            failures.append(f"{name}（哈希不一致：远端 {remote[:12]} ≠ 本地 {digest[:12]}）")
    return diagnostics, failures


def evaluate_download_verification(
    local_hashes: Mapping[str, str | None],
    remote_hashes: Mapping[str, str | None],
    *,
    verify: bool,
    noise: Sequence[str] = (),
    tool_error: str | None = None,
    hash_errors: Mapping[str, str] | None = None,
) -> tuple[list[str], bool]:
    """给出下载的 ``(诊断, verified)`` 结论（纯函数，两条后端共用）。

    ``local_hashes``：请求拉回的每个文件 → 本地 sha256（下载失败/缺失为 ``None``）；
    ``remote_hashes``：同名文件 → 远端 sha256（拿不到为 ``None``）；
    ``noise``：远端输出里的无关行（只进诊断，不判失败）；
    ``tool_error``：校验手段整体不可用（如远端没有 ``sha256sum``）；
    ``hash_errors``：逐文件拿不到远端哈希的原因（如 asyncssh 的 SFTP 读回失败）。

    只有"每个请求的文件都拿到了远端与本地哈希、两者相等、且校验手段可用"才返回
    ``verified=True``；``verify=False``、没有文件、或有任何缺失/不一致都是 ``False``。
    诊断按原因分开写："远端缺失（产物未生成/未拉回）"与"校验手段不可用"不混为一谈，
    噪声行更不会被说成"执行失败"。
    """
    if not verify:
        return [], False
    diagnostics: list[str] = list(noise)
    failed = False
    if tool_error is not None:
        failed = True
        diagnostics.append(f"远端校验手段不可用：{tool_error}")
    hash_errors = hash_errors or {}
    for name, local in local_hashes.items():
        if local is None:
            failed = True
            diagnostics.append(
                f"{name}：未下载成功（远端缺失或拉取失败，产物未生成/未拉回），无法校验完整性"
            )
            continue
        if name in hash_errors:
            failed = True
            diagnostics.append(f"{name}：拿不到远端哈希（{hash_errors[name]}），无法校验完整性")
            continue
        remote = remote_hashes.get(name)
        if remote is None:
            failed = True
            if tool_error is None:
                diagnostics.append(f"{name}：远端缺失（sha256sum 未给出该文件，产物未生成/未拉回）")
        elif remote != local:
            failed = True
            diagnostics.append(f"{name}：本地 {local[:12]} ≠ 远端 {remote[:12]}（哈希不匹配）")
    verified = bool(local_hashes) and not failed
    return diagnostics, verified


def _upload_script(remote_dir: str, payload: dict[str, str]) -> str:
    """生成"按 base64 落盘"的远端脚本。

    用 heredoc + base64 的原因：文件内容里可能有 ``$``、反引号、换行、引号，
    任何"直接 echo 内容"的做法都会在某个配方上炸掉。
    """
    lines = [
        "set -e",
        f"mkdir -p {shlex.quote(remote_dir)}",
        f"cd {shlex.quote(remote_dir)}",
    ]
    for name, encoded in payload.items():
        safe_name = shlex.quote(name)
        # base64 只含 [A-Za-z0-9+/=]，可安全地不转义地写进脚本
        lines.append(f"printf '%s' '{encoded}' | base64 -d > {safe_name}")
    lines.append("sha256sum " + " ".join(shlex.quote(name) for name in payload))
    return "\n".join(lines)


def _looks_absolute(path: str) -> bool:
    """判断字符串像不像远端绝对路径（``/home/x`` 或 ``C:/x``）。

    ``"$HOME"`` / ``"%HOME%"`` 这类"变量没被展开"的结果必须判为不合格。
    """
    if not path or path.startswith("$") or path.startswith("%"):
        return False
    if path.startswith("/"):
        return True
    return len(path) > 2 and path[1] == ":" and path[2] in "\\/"


def payload_manifest(files: dict[str, str | bytes]) -> str:
    """上传清单（写进项目运行目录，便于事后核对"当时到底传了什么"）。"""
    manifest = {
        name: hashlib.sha256(
            content.encode("utf-8") if isinstance(content, str) else content
        ).hexdigest()
        for name, content in files.items()
    }
    return json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False)
