"""传输后端的统一入口（``SSHConfig.transport`` 决定用哪一个）。

两条后端、一套接口：

============================  ==========================================  ==============================
后端                          适用场景                                     前提
============================  ==========================================  ==============================
``system``（系统 OpenSSH）     普通终端（有 ssh-agent 可用，凭据不进进程）   系统装 ssh
``asyncssh``（纯 Python）      **受限沙箱内**（打不开 ssh-agent 的命名管道）  密钥是传统 PEM + 口令在 keyring
============================  ==========================================  ==============================

``auto``（默认）先把两条都探一遍：asyncssh 可用就用它（受限环境内唯一能用的），
否则退回系统 ssh。这样同一份平台配置在沙箱内外都能工作，而**选择结果会写进
``doctor`` 的输出**，不靠猜。
"""

from __future__ import annotations

from typing import Any, Literal

from assayer.models.platform import SSHConfig
from assayer.platforms.ssh.asyncssh_transport import AsyncSSHTransport
from assayer.platforms.ssh.credentials import CredentialError, key_passphrase
from assayer.platforms.ssh.transport import SSHTransport

TransportKind = Literal["auto", "system", "asyncssh"]

#: 后端能力差异，写在这里以免调用方"以为两条后端完全一样"
BACKEND_NOTES: dict[str, str] = {
    "system": "调用系统 ssh/scp；依赖外部二进制与（可选的）ssh-agent",
    "asyncssh": "纯 Python，进程内读私钥；不依赖 ssh-agent，但要求非 bcrypt 格式的密钥",
}


class TransportSelectionError(RuntimeError):
    """两条后端都不可用；消息里必须说明各自为什么不行。"""


def asyncssh_available(config: SSHConfig, *, platform_name: str = "?") -> tuple[bool, str]:
    """探测 asyncssh 后端能否用；返回 ``(可用, 原因)``。"""
    try:
        import asyncssh
    except ImportError as exc:  # pragma: no cover - 依赖缺失
        return False, f"未安装 asyncssh（{exc}）"
    if not config.key_path:
        return False, "平台配置没有 key_path（asyncssh 不使用 ssh-agent，必须有密钥文件）"
    from pathlib import Path

    resolved = Path(config.key_path).expanduser()
    if not resolved.is_file():
        return False, f"私钥文件不存在：{resolved}"
    passphrase = key_passphrase(config.keyring_entry, platform_name=platform_name)
    try:
        asyncssh.read_private_key(str(resolved), passphrase=passphrase)
    except Exception as exc:
        return False, f"读取私钥失败：{type(exc).__name__}: {exc}"
    return True, "ok"


def system_ssh_available() -> tuple[bool, str]:
    import shutil

    path = shutil.which("ssh")
    return (True, path or "ssh") if path else (False, "PATH 上没有 ssh")


def make_transport(
    config: SSHConfig,
    *,
    platform_name: str = "?",
    kind: TransportKind | None = None,
    transport: Any = None,
) -> Any:
    """按配置（或显式 ``kind``）造一个传输后端。

    ``transport`` 非空时原样返回（测试注入假远端用）。
    """
    if transport is not None:
        return transport
    requested: str = kind or str(getattr(config, "transport", "auto"))

    if requested == "system":
        return SSHTransport(config)
    if requested == "asyncssh":
        ok, reason = asyncssh_available(config, platform_name=platform_name)
        if not ok:
            raise TransportSelectionError(
                f"平台 {platform_name} 指定了 asyncssh 后端但不可用：{reason}"
            )
        return AsyncSSHTransport(config, platform_name=platform_name)

    # auto
    ssh_ok, _ssh_reason = system_ssh_available()
    asyncssh_ok, asyncssh_reason = asyncssh_available(config, platform_name=platform_name)
    if asyncssh_ok:
        return AsyncSSHTransport(config, platform_name=platform_name)
    if ssh_ok:
        return SSHTransport(config)
    raise TransportSelectionError(
        f"平台 {platform_name} 没有可用的传输后端：\n"
        f"  - asyncssh：{asyncssh_reason}\n"
        f"  - system ：{_ssh_reason}\n"
        f"提示：跑 `assayer doctor --platform {platform_name} --remote` 看逐项结论"
    )


__all__ = [
    "BACKEND_NOTES",
    "AsyncSSHTransport",
    "CredentialError",
    "SSHTransport",
    "TransportKind",
    "TransportSelectionError",
    "asyncssh_available",
    "make_transport",
    "system_ssh_available",
]
