"""测试用的进程内 SSH/SFTP 服务器（离线验证 assayer 的 asyncssh 传输后端）。

映射关系
--------
服务器把"远端文件系统"映射到**一个测试目录**（*root*）：

* **shell**：每条 exec 命令以 root 为 cwd 起一个真实的 shell
  （``asyncio.create_subprocess_shell``）——``&&``、重定向、``$?`` 都能用，
  与真实服务器一致；
* **SFTP**：以 root 为 chroot，远端绝对路径 ``/runs/x`` 落在 ``root/runs/x``。

测试通过 :meth:`EchoServer.remote` / :meth:`EchoServer.local` 在两个视角之间换算，
避免两边各写一套路径。

踩过的四个坑（写在这里免得重犯）
--------------------------------

1. ``server_factory`` 必须是**同步**函数：写成 ``async`` 会让 asyncssh 拿到一个未 await
   的协程，现象是"连上后立刻 ConnectionLost"（还附 RuntimeWarning）；
2. ``create_server`` 的 ``session_factory`` 会被带 **3 个参数**调用
   （connection, channel, command）——写成零参函数会得到
   ``TypeError: ... takes 0 positional arguments but 3 were given``，
   而错误只体现在"连接被关掉"上，很难看出来；
3. ``ssh-keygen -y -f <带口令私钥>`` 会**从 stdin 等口令**，非交互调用表现为永久挂起
   ——取公钥一律读生成时一并写出的 ``.pub``；
4. ``ssh-keygen -N`` 的口令**至少 5 字符**，短了报 ``passphrase is too short``。
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import asyncssh

# ssh-keygen 的位置随平台不同：Linux/macOS 在 PATH 里（openssh-client），Windows 是
# OpenSSH 客户端组件（默认装到 System32\OpenSSH，不一定在 PATH）。**写死 Windows 路径**
# 会让整个传输后端用例在 Linux 上 23 个 ERROR（2026-12-05 在 test-host 上演练时实测，
# GitHub Actions 的 ubuntu-latest 同样会红）。
_WINDOWS_SSH_KEYGEN = Path("C:/Windows/System32/OpenSSH/ssh-keygen.exe")


def ssh_keygen() -> str:
    """ssh-keygen 可执行文件路径。

    **Windows 上优先 OpenSSH 客户端（System32\\OpenSSH），不是 PATH 第一个**：PATH 里
    常先命中 Git 自带的 MSYS2 版 ssh-keygen，它在受限令牌下起不来——
    `NtCreateDirectoryObject(...): 0xC0000022`（2026-12-05 在 pre-commit 钩子里实测；
    与 git 用 MSYS2 ssh 读不到 ssh-agent 是同一个坑）。Linux/macOS 上没有这个二分法，走 PATH。

    找不到时抛 RuntimeError——调用方（测试夹具）据此 skip，而不是报一个看不懂的
    FileNotFoundError。
    """
    if os.name == "nt" and _WINDOWS_SSH_KEYGEN.is_file():
        return str(_WINDOWS_SSH_KEYGEN)
    found = shutil.which("ssh-keygen")
    if found:
        return found
    if _WINDOWS_SSH_KEYGEN.is_file():
        return str(_WINDOWS_SSH_KEYGEN)
    raise RuntimeError(
        "找不到 ssh-keygen：Linux 装 openssh-client，Windows 装 OpenSSH 客户端（或把其目录加进 PATH）"
    )


# ---------------------------------------------------------------------------
# 密钥
# ---------------------------------------------------------------------------


def generate_rsa_pem(directory: Path, name: str, passphrase: str = "") -> Path:
    """生成**传统 PEM** 的 RSA 私钥（asyncssh 能读；ed25519 的新格式它读不了）。"""
    key = directory / name
    for stale in (key, Path(str(key) + ".pub")):
        if stale.exists():
            stale.unlink()
    result = subprocess.run(
        [
            ssh_keygen(),
            "-t",
            "rsa",
            "-b",
            "2048",
            "-m",
            "PEM",
            "-N",
            passphrase,
            "-q",
            "-f",
            str(key),
        ],
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ssh-keygen 失败（exit {result.returncode}）："
            f"{result.stderr.decode(errors='replace').strip()[:300]}"
        )
    return key


def public_key_line(private_key: Path) -> str:
    """取公钥行（用于 ``authorized_keys``）；优先读 ``.pub``（见文件头坑 3）。"""
    public = Path(str(private_key) + ".pub")
    if public.is_file():
        return public.read_text(encoding="utf-8").strip()
    result = subprocess.run(
        [ssh_keygen(), "-y", "-f", str(private_key)],
        check=True,
        capture_output=True,
        stdin=subprocess.DEVNULL,
    )
    return result.stdout.decode("utf-8").strip()


# ---------------------------------------------------------------------------
# 会话与服务器
# ---------------------------------------------------------------------------


async def _handle_client(process: asyncssh.SSHServerProcess) -> None:
    """在测试目录里跑客户端的命令，并把 stdout/stderr/退出码回传。

    ⚠️ ``asyncssh.SSHServerProcess`` **没有** ``run()`` 方法（写成 ``process.run()``
    会得到 ``AttributeError``，现象同样是"连接被关掉"）。自己 ``create_subprocess_shell``
    才是正解：这样 ``&&``、重定向、``$?`` 都由真实 shell 处理。
    """
    root = getattr(process, "_assayer_root", None) or Path.cwd()
    try:
        child = await asyncio.create_subprocess_shell(
            process.command or "",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(root),
        )
        stdout, stderr = await child.communicate()
        exit_code = child.returncode or 0
    except Exception as exc:
        process.stderr.write(f"echo-server error: {type(exc).__name__}: {exc}\n")
        process.exit(127)
        return
    if stdout:
        process.stdout.write(stdout.decode("utf-8", errors="replace"))
    if stderr:
        process.stderr.write(stderr.decode("utf-8", errors="replace"))
    process.exit(exit_code)


def _make_process_handler(root: Path) -> Any:
    """把 ``root`` 绑进 process_factory（asyncssh 不会传额外上下文）。"""

    async def handler(process: asyncssh.SSHServerProcess) -> None:
        process._assayer_root = root  # type: ignore[attr-defined]
        await _handle_client(process)

    return handler


class _AcceptingServer(asyncssh.SSHServer):
    """接受任意用户名的公钥认证（只在回环上监听，供测试使用）。"""

    def begin_auth(self, username: str) -> bool:
        return True

    def public_key_auth_supported(self) -> bool:
        return True

    def validate_public_key(self, username: str, key: asyncssh.SSHKey) -> bool:
        return True

    def connection_lost(self, exc: Exception | None) -> None:
        if exc is not None:
            print(
                f"[echo] connection_lost: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True
            )


class EchoServer:
    """在后台线程里跑的 asyncssh 服务器；``root`` 是 SFTP 根与 shell 的 cwd。"""

    def __init__(self, root: Path, *, passphrase: str = "") -> None:
        self.root = Path(root)
        self.passphrase = passphrase
        self.port = 0
        self.host_key: Path | None = None
        self.authorized_keys: Path | None = None
        self.error: BaseException | None = None
        self.traceback: str = ""
        self._ready = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server: asyncssh.SSHAcceptor | None = None
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ 路径映射

    def remote(self, relative: str) -> str:
        """本地相对路径 → **远端绝对路径**（相对 SFTP chroot 根）。"""
        return "/" + relative.strip("/")

    def local(self, remote: str) -> Path:
        """远端绝对路径 → 本地测试路径。"""
        return self.root / remote.strip("/")

    # ------------------------------------------------------------------ 生命周期

    def start(self, *, timeout: float = 30.0) -> None:
        self._thread = threading.Thread(target=self._run, name="assayer-echo-server", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout):
            raise RuntimeError(f"asyncssh 测试服务器未能在 {timeout}s 内就绪：{self.error}")
        if self.error is not None:
            raise RuntimeError(f"asyncssh 测试服务器启动失败：{self.error!r}\n{self.traceback}")

    def stop(self) -> None:
        if self._loop is not None and self._server is not None:
            loop, server = self._loop, self._server

            async def _close() -> None:
                server.close()
                await server.wait_closed()

            with contextlib.suppress(Exception):
                asyncio.run_coroutine_threadsafe(_close(), loop).result(timeout=10)
            loop.call_soon_threadsafe(loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=10)

    def execute(self, command: str) -> tuple[int, str, str]:
        """在服务器同一事件循环里跑一条命令（调试/自检用）。"""
        if self._loop is None:
            raise RuntimeError("服务器未启动")

        async def _go() -> tuple[int, str, str]:
            async with asyncssh.connect(
                "127.0.0.1",
                port=self.port,
                username="tester",
                client_keys=[
                    asyncssh.read_private_key(
                        str(self.root / "client_rsa"), passphrase=self.passphrase
                    )
                ],
                known_hosts=None,
            ) as conn:
                result = await conn.run(command, check=False)
                return int(result.exit_status or 0), str(result.stdout), str(result.stderr)

        return asyncio.run_coroutine_threadsafe(_go(), self._loop).result(timeout=30)

    # ------------------------------------------------------------------ 内部

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._serve())
        except BaseException as exc:
            import traceback

            self.error = exc
            self.traceback = traceback.format_exc()
            self._ready.set()
        finally:
            with contextlib.suppress(Exception):
                loop.close()

    async def _serve(self) -> None:
        self.host_key = generate_rsa_pem(self.root, "host_rsa")
        client_key = generate_rsa_pem(self.root, "client_rsa", self.passphrase)
        self.authorized_keys = self.root / "authorized_keys"
        self.authorized_keys.write_text(public_key_line(client_key) + "\n", encoding="utf-8")

        root = self.root

        # ⚠️ 两个 factory 都必须是**同步**函数（见文件头坑 1）
        def server_factory() -> asyncssh.SSHServer:
            server = _AcceptingServer()
            server.root = root  # type: ignore[attr-defined]
            return server

        def sftp_factory(chan: asyncssh.SSHServerChannel) -> asyncssh.SFTPServer:
            return asyncssh.SFTPServer(chan, chroot=str(root))

        self._server = await asyncssh.create_server(
            server_factory,
            "127.0.0.1",
            0,
            server_host_keys=[str(self.host_key)],
            authorized_client_keys=str(self.authorized_keys),
            process_factory=_make_process_handler(root),
            sftp_factory=sftp_factory,
        )
        self.port = self._server.get_port()
        self._ready.set()
        await asyncio.Event().wait()  # 一直服务到 stop()
