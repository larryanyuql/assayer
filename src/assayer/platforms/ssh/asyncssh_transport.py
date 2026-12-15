"""``asyncssh`` 传输后端：**不经过 ssh-agent**，因此不受受限沙箱环境命名管道的限制。

为什么要这条后端（实测结论）：受限环境里的子进程打不开
``\\.\\pipe\\openssh-ssh-agent``，系统 ``ssh`` 拿不到任何解密后的密钥；而纯 Python
的 ``asyncssh`` 在**本进程内**读私钥文件、自己做握手，完全不碰命名管道。

唯一的格式前提：``asyncssh`` 要求算法可用。**OpenSSH 的新格式（bcrypt KDF）它读不了**
（``ssh-keygen -m PEM`` 对 ed25519 也无效），所以要用**传统 PEM** 的 RSA 密钥；
口令从系统凭据管理器取（:mod:`assayer.platforms.ssh.credentials`），不写进 YAML。

接口与 :class:`assayer.platforms.ssh.transport.SSHTransport` 一致，可互换使用。
"""

from __future__ import annotations

import asyncio
import hashlib
import shlex
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from assayer.models.platform import SSHConfig
from assayer.platforms.base import CommandResult, PlatformError, TransferReport
from assayer.platforms.ssh.base import expand_remote_path
from assayer.platforms.ssh.credentials import CredentialError, key_passphrase
from assayer.platforms.ssh.transport import (
    SSHRunOptions,
    evaluate_download_verification,
)


class AsyncSSHTransport:
    """``asyncssh`` 后端（同步外观，内部用 ``asyncio.run`` 驱动）。"""

    kind = "asyncssh"

    def __init__(
        self,
        config: SSHConfig,
        *,
        platform_name: str = "?",
        connect_timeout: float | None = None,
    ) -> None:
        self.config = config
        self.platform_name = platform_name
        self.connect_timeout = connect_timeout or config.connect_timeout
        self._home: str | None = None
        self._passphrase: str | None = key_passphrase(
            config.keyring_entry, platform_name=platform_name
        )

    # ------------------------------------------------------------------ 连接

    def _client_keys(self) -> list[Any]:
        """读私钥；口令来自凭据管理器/环境变量（缺失时给出可执行的补救命令）。"""
        import asyncssh

        key_path = self.config.key_path
        if not key_path:
            raise CredentialError(
                f"平台 {self.platform_name} 没有配置 key_path；"
                "asyncssh 后端必须有一份可读的私钥文件（它不使用 ssh-agent）"
            )
        resolved = Path(key_path).expanduser()
        if not resolved.is_file():
            raise CredentialError(f"私钥文件不存在：{resolved}")
        try:
            key = asyncssh.read_private_key(str(resolved), passphrase=self._passphrase)
        except Exception as exc:
            # 把 asyncssh 的报错翻译成"下一步做什么"——bcrypt 那条是最常见的坑
            hint = ""
            message = str(exc)
            if "bcrypt" in message:
                hint = (
                    "；该密钥是 OpenSSH 新格式（bcrypt KDF），asyncssh 不支持。"
                    "请改用传统 PEM 的 RSA 密钥（可用 ssh-keygen -m PEM 生成）"
                )
            elif "Passphrase" in message or "passphrase" in message:
                hint = (
                    "；私钥有口令，但凭据里没有。请运行 `assayer keyring set "
                    f"{self.config.keyring_entry or 'assayer-key'}` 或设 "
                    "ASSAYER_KEY_PASSPHRASE"
                )
            raise CredentialError(f"读取私钥 {resolved} 失败：{message}{hint}") from exc
        return [key]

    def _known_hosts(self) -> str | None:
        """传给 ``asyncssh.connect(known_hosts=...)`` 的值（见 :func:`resolve_known_hosts`）。

        风险说明：``strict_host_key_checking: false`` 时返回 ``None``，在 asyncssh 里
        的含义是**关闭主机密钥校验**——任何主机密钥都会被接受，中间人可注入；只有
        用户在平台配置里**显式**关了严格校验才允许，默认路径（严格）永远不会静默
        跳过校验。
        """
        return resolve_known_hosts(self.config)

    async def _connect(self) -> Any:
        import asyncssh

        # 先取私钥：CredentialError 要原样抛给调用方（它带着"下一步怎么做"的提示），
        # 不要被下面的宽 except 包成 PlatformError（踩过：错误信息就丢了）
        keys = self._client_keys()
        # known_hosts 同理：严格模式下缺文件是"配置/安全前提不满足"，要带着补救提示
        # 原样抛给用户，不能被包成一句"连接失败"（PL-8 失败闭合）。
        known_hosts = self._known_hosts()
        try:
            return await asyncssh.connect(
                self.config.host,
                port=self.config.port,
                username=self.config.user or None,
                client_keys=keys,
                known_hosts=known_hosts,
                connect_timeout=self.connect_timeout,
                keepalive_interval=int(self.config.keepalive_interval),
            )
        except Exception as exc:
            raise PlatformError(
                f"asyncssh 连接 {self.config.target} 失败：{type(exc).__name__}: {exc}"
            ) from exc

    # ------------------------------------------------------------------ 执行

    def run(
        self,
        remote_command: str,
        options: SSHRunOptions | None = None,
        *,
        timeout: float | None = None,
    ) -> CommandResult:
        """执行一条远端命令（语义与系统 ssh 后端一致）。"""
        opts = options or SSHRunOptions()
        if timeout is not None:
            opts = opts.model_copy(update={"timeout": timeout})

        async def _go() -> CommandResult:
            async with await self._connect() as conn:
                # 真正干活的是远端**登录 shell**（与系统 ssh 的行为对齐；
                # 集群的环境常在 ~/.bashrc 里，非交互 ssh 默认不读）。
                # ⚠️ 只能给 ``conn.run`` **一个字符串**：传序列时 asyncssh 会把它
                # 当成"命令 + 参数列表"并与自身的 padding 拼接，触发
                # `TypeError: can't concat list to bytes`（踩过）。
                result = await conn.run(
                    self._shell_command(remote_command),
                    input=opts.input_text,
                    check=False,
                    timeout=opts.timeout,
                )
                return CommandResult(
                    command=remote_command,
                    exit_code=int(result.exit_status or 0),
                    stdout=_text(result.stdout),
                    stderr=_text(result.stderr),
                )

        return cast(CommandResult, _run_sync(_go()))

    def run_argv(self, *parts: str, options: SSHRunOptions | None = None) -> CommandResult:
        return self.run(" ".join(shlex.quote(str(part)) for part in parts), options)

    def _shell_command(self, remote_command: str) -> str:
        """把命令包进配置指定的登录 shell。

        ``connection.shell: ""`` 表示**不包**（直接用远端默认 shell）——测试服务器
        跑在 Windows 上没有 ``bash``，就需要这个开关；真实集群保持默认的 ``bash``。
        """
        shell = (self.config.shell or "").strip()
        if not shell:
            return remote_command
        flag = "-lc" if self.config.shell_login else "-c"
        return f"{shell} {flag} " + shlex.quote(remote_command)

    # ------------------------------------------------------------------ 传输

    def home_dir(self) -> str:
        """远端家目录的绝对路径（缓存；用于展开 ``~``）。

        ⚠️ SFTP 是协议，**不会**像 shell 那样展开 ``~``：把 ``~/assayer_runs`` 直接交给
        SFTP 会创建字面量目录 ``/home/user/~/assayer_runs``，而作业脚本在真正的家目录下
        找不到输入文件——submit 却报告"上传完成、已提交"（2026-10-01 踩过）。
        """
        if self._home is None:
            # 取家目录要兼容两种远端 shell：
            #   * POSIX：`printf %s "$HOME"`（无换行，最干净）
            #   * Windows cmd：没有 printf，而 `echo "$HOME"` 会把 `$HOME` **原样打印**
            #     （cmd 只认 `%HOME%`）——所以必须做"结果看起来像绝对路径"的校验，
            #     否则会把字面量 `"$HOME"` 当成家目录（踩过）
            #
            # ⚠️ 超时不能沿用 connect_timeout：那次超时是"建连"的上限，
            # 而这条命令还要等一个**新连接 + 远端 shell 启动**，实测会在
            # 机器繁忙时踩线（`远端命令超时（15.0s）：printf %s "$HOME"`），
            # 于是整条 status 直接报错。给足余量。
            probe_timeout = max(float(self.connect_timeout) * 3, 45.0)
            last = None
            for probe in ('printf %s "$HOME"', 'printf "%s" "$HOME"', "echo %HOME%"):
                last = self.run(probe, timeout=probe_timeout)
                home = last.stdout.strip().strip('"')
                if last.ok and _looks_absolute(home):
                    # 统一成 POSIX 风格（`C:/Users/x`）：SFTP 路径拼接一律用 `/`，
                    # 混用反斜杠在真实服务器上会被当成转义字符（测试服务器上实测
                    # 得到 `SFTPFailure: Invalid argument`）
                    self._home = home.replace("\\", "/")
                    break
            else:
                raise PlatformError(
                    f"取不到 {self.config.target} 的家目录（$HOME 为空或不是绝对路径）："
                    f"{(last.stdout if last else '').strip()[:120]} "
                    f"{(last.stderr if last else '').strip()[:160]}"
                )
        return self._home

    def _absolute(self, path: str) -> str:
        """把远端路径规范成绝对路径（SFTP 用；``~`` 必须在这里展开）。"""
        return expand_remote_path(path, self.home_dir())

    def absolute(self, path: str) -> str:
        """公开版本（两条后端同签名）：把 ``~`` 展开成家目录绝对路径。

        名字与 :meth:`assayer.platforms.ssh.transport.SSHTransport.absolute` 一致，
        这样平台适配器可以只认 "有没有这个方法"，不必知道用的是哪条后端。
        """
        return self._absolute(path)

    def upload_files(
        self, remote_dir: str, files: Mapping[str, str | bytes], *, verify: bool = True
    ) -> TransferReport:
        """上传输入文件；``verify=True`` 时逐文件读回远端内容算 sha256 比对。

        与系统 ssh 后端（远端 ``sha256sum``）的**契约相同**：``verified`` 是内容哈希
        结论，不是"字节数一致"（PL-6）。读回走 SFTP（协议级、跨平台，不依赖远端有
        GNU ``sha256sum``），代价是上传后要多读一遍远端文件。读回失败（拿不到哈希
        证据）按**硬失败**处理，与系统后端统一策略——不允许"标未校验后继续提交"。
        """
        report = TransferReport(method="asyncssh-sftp")
        if not files:
            return report
        target_dir = self._absolute(remote_dir)
        payload: dict[str, bytes] = {}
        for name, content in files.items():
            data = content.encode("utf-8") if isinstance(content, str) else content
            payload[name] = data
            report.files[name] = len(data)
            report.hashes[name] = hashlib.sha256(data).hexdigest()

        async def _go() -> tuple[list[str], list[str]]:
            mismatched: list[str] = []
            unverified: list[str] = []
            async with await self._connect() as conn, conn.start_sftp_client() as sftp:
                # 用 SFTP 建目录（而不是远端 ``mkdir -p``）：命令语法依赖远端是
                # POSIX，而 SFTP 是协议级的、跨平台一致（测试服务器跑在 Windows 上）
                await _ensure_remote_dir(sftp, target_dir)
                for name, data in payload.items():
                    target = target_dir.rstrip("/") + "/" + _basename(name)
                    # 内容里可能有任意字节 ⇒ 一律二进制写，不做文本换行转换
                    async with sftp.open(target, "wb") as handle:
                        await handle.write(data)
                    if not verify:
                        continue
                    expected = report.hashes[name]
                    try:
                        info = await sftp.stat(target)
                        if info.size != len(data):
                            mismatched.append(
                                f"{name}（远端 {info.size} 字节 ≠ 本地 {len(data)} 字节）"
                            )
                            continue
                        remote_digest = await _sftp_sha256(sftp, target)
                    except Exception as exc:
                        # 拿不到远端内容 ≠ 内容不对：留"未校验"诊断，不要谎报 verified=True
                        unverified.append(f"{name}：拿不到远端哈希（{type(exc).__name__}: {exc}）")
                        continue
                    if remote_digest != expected:
                        mismatched.append(
                            f"{name}（远端 sha256 {remote_digest[:12]} ≠ 本地 {expected[:12]}）"
                        )
            return mismatched, unverified

        mismatched, unverified = _run_sync(_go())
        report.diagnostics.extend(mismatched)
        report.diagnostics.extend(unverified)
        report.verified = bool(verify and payload and not mismatched and not unverified)
        if mismatched:
            raise PlatformError("上传后哈希校验不一致（传输不完整）：" + "; ".join(mismatched))
        if unverified:
            # 与系统 ssh 后端统一策略：上传后拿不到哈希证据 = 硬失败（内容可能是错的），
            # 不能"标未校验后继续提交"。
            raise PlatformError(
                "上传后无法取得哈希证据（校验手段不可用，按失败处理）：" + "; ".join(unverified)
            )
        return report

    def download_files(
        self,
        remote_dir: str,
        files: list[str],
        local_dir: str | Path,
        *,
        verify: bool = True,
    ) -> TransferReport:
        """拉回远端文件；``verify=True`` 时用远端内容 sha256 与本地文件比对。

        与系统 ssh 后端同一判据（:func:`evaluate_download_verification`）：
        ``verified=True`` 只表示"每个请求的文件都拉回、远端与本地 sha256 相等"；
        拉取失败、拿不到远端哈希都算未校验，不再用"诊断里有没有『不完整』"推结论；
        "文件缺失（产物未生成/未拉回）"与"校验手段不可用"分开报告。
        """
        report = TransferReport(method="asyncssh-sftp")
        target_dir = Path(local_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        # 同样要展开 ``~``（下拉方向也会踩同一个坑）
        absolute_dir = self._absolute(remote_dir)

        async def _go() -> tuple[
            dict[str, int],
            dict[str, str],
            dict[str, str | None],
            dict[str, str],
            list[str],
        ]:
            sizes: dict[str, int] = {}
            digests: dict[str, str] = {}
            remote_digests: dict[str, str | None] = {}
            hash_errors: dict[str, str] = {}
            diagnostics: list[str] = []
            async with await self._connect() as conn, conn.start_sftp_client() as sftp:
                for name in files:
                    remote_path = f"{absolute_dir.rstrip('/')}/{_basename(name)}"
                    local_path = target_dir / _basename(name)
                    try:
                        await sftp.get(remote_path, str(local_path))
                    except Exception as exc:
                        diagnostics.append(f"{name}：拉取失败（{type(exc).__name__}: {exc}）")
                        continue
                    data = local_path.read_bytes()
                    sizes[name] = len(data)
                    digests[name] = hashlib.sha256(data).hexdigest()
                    if not verify:
                        continue
                    try:
                        remote_digests[name] = await _sftp_sha256(sftp, remote_path)
                    except Exception as exc:
                        # 已拉回但拿不到远端哈希 ⇒ 未校验（不能报 True）；原因交给结论函数
                        hash_errors[name] = f"{type(exc).__name__}: {exc}"
            return sizes, digests, remote_digests, hash_errors, diagnostics

        sizes, digests, remote_digests, hash_errors, diagnostics = _run_sync(_go())
        report.files.update(sizes)
        report.hashes.update(digests)
        report.diagnostics.extend(diagnostics)
        local_hashes: dict[str, str | None] = {name: digests.get(name) for name in files}
        remote_hashes: dict[str, str | None] = {name: remote_digests.get(name) for name in files}
        verification_diagnostics, verified = evaluate_download_verification(
            local_hashes, remote_hashes, verify=verify, hash_errors=hash_errors
        )
        report.diagnostics.extend(verification_diagnostics)
        report.verified = verified
        return report

    # ------------------------------------------------------------------ 诊断

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.kind,
            "target": self.config.target,
            "port": self.config.port,
            "key_path": self.config.key_path,
            "keyring_entry": self.config.keyring_entry,
            "has_passphrase": self._passphrase is not None,
            "uses_ssh_agent": False,
            "strict_host_key_checking": self.config.strict_host_key_checking,
        }


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def resolve_known_hosts(config: SSHConfig, *, home: Path | str | None = None) -> str | None:
    """决定传给 ``asyncssh.connect(known_hosts=...)`` 的值（PL-8）。

    * ``strict_host_key_checking: false`` → 返回 ``None``。⚠️ 这是 asyncssh 的
      **关闭主机密钥校验**语义（不是"用默认文件"）：任何主机密钥都会被接受，
      存在中间人风险；只有用户在配置里**显式**关闭时才允许，绝不在严格模式下
      用它"兜底"。
    * 严格模式（默认）→ 必须有一份**非空**的 known_hosts：配置里的
      ``connection.known_hosts``，或 ``~/.ssh/known_hosts``（``home`` 可注入，
      便于测试）。都没有就抛 :class:`PlatformError` 并给出 ``ssh-keyscan``/手工
      注册/显式关闭三条补救路径——安全检查失败必须**失败闭合**。

    路径约定：``connection.known_hosts`` 里的**相对路径按进程当前工作目录（CWD）**
    解析（不按平台 YAML 所在目录）；建议写绝对路径或 ``~`` 开头。配置路径指向
    **目录**时单独报"是目录"，不混成"不存在"。
    """
    if not config.strict_host_key_checking:
        return None
    if config.known_hosts:
        path = Path(config.known_hosts).expanduser()
        source = "平台配置的 known_hosts"
    else:
        base = Path(home).expanduser() if home is not None else Path.home()
        path = base / ".ssh" / "known_hosts"
        source = "默认的 ~/.ssh/known_hosts"
    if path.is_dir():
        raise PlatformError(_known_hosts_error(config, path, source, "是目录（需要指向文件）"))
    if not path.is_file():
        raise PlatformError(_known_hosts_error(config, path, source, "不存在"))
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise PlatformError(f"读取 known_hosts 失败：{path}（{exc}）") from exc
    if not content.strip():
        raise PlatformError(_known_hosts_error(config, path, source, "内容为空"))
    return str(path)


def _known_hosts_error(config: SSHConfig, path: Path, source: str, state: str) -> str:
    """严格模式缺 known_hosts 时的报错文案（给出可执行的补救命令）。"""
    port_option = "" if config.port == 22 else f" -p {config.port}"
    return (
        f"{config.target} 启用了 strict_host_key_checking=true，"
        f"但{source} {state}：{path}。\n"
        "严格模式不会静默跳过主机密钥校验（跳过等于向中间人开放），请任选一条：\n"
        f"  1) 先注册主机密钥：ssh-keyscan{port_option} {config.host} >> {path}\n"
        "  2) 在平台 YAML 的 connection.known_hosts 指向一份已注册的文件\n"
        "  3) 确需关闭校验请显式写 strict_host_key_checking: false（有中间人风险）"
    )


#: SFTP 读回算哈希时的块大小（大文件也逐块读，不一次性进内存）。
_HASH_CHUNK = 1024 * 1024


async def _sftp_sha256(sftp: Any, remote_path: str) -> str:
    """通过 SFTP 读远端文件内容算 sha256。

    为什么不用远端 ``sha256sum`` 命令：两条后端必须"可互换"，而 SFTP 是协议级、
    跨平台一致的（测试服务器跑在 Windows 上，远端根本没有 GNU ``sha256sum``）。
    """
    digest = hashlib.sha256()
    async with sftp.open(remote_path, "rb") as handle:
        while True:
            chunk = await handle.read(_HASH_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


#: asyncssh ``SFTPAttrs.type`` 里"目录"的取值（``FILEXFER_TYPE_DIRECTORY``，SFTPv4+）。
_SFTP_TYPE_DIRECTORY = 2


def _attrs_is_directory(attrs: Any) -> bool:
    """``sftp.stat`` 的返回是不是目录（兼容 SFTP v3 的 ``permissions`` 与 v4+ 的 ``type``）。"""
    if getattr(attrs, "type", None) == _SFTP_TYPE_DIRECTORY:
        return True
    permissions = getattr(attrs, "permissions", None)
    return permissions is not None and stat.S_ISDIR(int(permissions))


async def _ensure_remote_dir(sftp: Any, remote_dir: str) -> None:
    """确保远端目录存在（逐级建，已存在不报错）。

    优先用 SFTP 的 ``makedirs``（协议级、跨平台）；服务器没有该扩展时退回逐级 ``mkdir``。

    **失败必须在建目录这一步暴露**：``mkdir`` 报错后一律用 ``stat`` 复核该路径是否
    已经是目录——asyncssh 的 SFTP 在"目录已存在"时可能报 ``code=4``（``FX_FAILURE``）
    而不是 EEXIST，所以只能靠 ``stat`` 判定，不能靠错误码。复核不通过（``stat`` 也抛错、
    或路径存在但不是目录）就抛 :class:`PlatformError`，把"权限不足/只读 FS"暴露在这里，
    而不是留给后续上传报一个看似无关的错误。
    """

    async def _confirm_directory(level: str, failure: BaseException) -> None:
        """``mkdir`` 失败后的复核：确已是目录则放过，否则抛带上下文的 ``PlatformError``。"""
        try:
            attrs = await sftp.stat(level)
        except Exception as stat_exc:
            detail = f"；stat 复核也失败（{type(stat_exc).__name__}: {stat_exc}）"
        else:
            if _attrs_is_directory(attrs):
                return
            detail = "；但该路径已存在且不是目录"
        raise PlatformError(
            f"远端建目录失败：{level}（{type(failure).__name__}: {failure}{detail}）"
        ) from failure

    makedirs = getattr(sftp, "makedirs", None)
    if callable(makedirs):
        try:
            await makedirs(remote_dir, exist_ok=True)
            return
        except Exception:
            # makedirs 可能整个不可用（旧服务器/旧客户端没有该扩展），也可能真的失败
            # （权限/只读 FS）。交给下面的逐级 mkdir + stat 复核判定，不能在这里静默当成功。
            pass
    parts = [part for part in remote_dir.strip("/").split("/") if part]
    current = "/" if remote_dir.startswith("/") else ""
    for part in parts:
        # 拼接时去掉 current 末尾的 "/"：否则绝对路径会变成 "//runs"（旧实现就是这样）
        current = f"{current.rstrip('/')}/{part}" if current else part
        try:
            await sftp.mkdir(current)
        except Exception as exc:
            await _confirm_directory(current, exc)


def _looks_absolute(path: str) -> bool:
    """判断一个字符串像不像**远端绝对路径**。

    用途：校验家目录探测结果。POSIX 上是 ``/home/user``；Windows 上是 ``C:\\Users\\x``。
    ``"$HOME"`` 这种"变量没被展开"的结果必须被判为不合格——否则 SFTP 会照着它建目录。
    """
    if not path or path.startswith("$") or path.startswith("%"):
        return False
    if path.startswith("/"):
        return True
    return len(path) > 2 and path[1] == ":" and path[2] in "\\/"


def _basename(name: str) -> str:
    """远端文件名的末段（远程路径是 POSIX，不能直接用 ``Path``——它会把 `.x` 吃掉）。"""
    return name.rsplit("/", 1)[-1]


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _run_sync(coroutine: Any) -> Any:
    """在同步代码里跑一段协程。

    为什么用 ``asyncio.run`` 而不是常驻事件循环：assayer 的调用面是**同步**的
    （CLI、状态机、适配器都是同步函数），每次操作独立建连、独立收敛，
    出错时的栈也干净。连接复用放到将来需要时再做（P2 的并发轮询）。
    """
    try:
        return asyncio.run(coroutine)
    except (CredentialError, PlatformError):
        raise
    except Exception as exc:
        raise PlatformError(f"asyncssh 操作失败：{type(exc).__name__}: {exc}") from exc
