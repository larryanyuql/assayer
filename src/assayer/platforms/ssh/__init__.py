"""SSH 传输层：系统 OpenSSH 后端、asyncssh 后端与选择工厂。

* :mod:`assayer.platforms.ssh.transport` —— 系统 ``ssh``/``scp`` 后端；
* :mod:`assayer.platforms.ssh.asyncssh_transport` —— 纯 Python 后端（沙箱内可用）；
* :mod:`assayer.platforms.ssh.credentials` —— 口令走系统凭据管理器，绝不进 YAML；
* :mod:`assayer.platforms.ssh.factory` —— 按平台配置选后端。

分层的意义：``platforms/`` 只依赖 ``models/``，所以这些模块都不知道 VASP/配方，
只负责"把命令和文件送到远端"。
"""

from __future__ import annotations

from assayer.platforms.ssh.asyncssh_transport import AsyncSSHTransport
from assayer.platforms.ssh.credentials import (
    CredentialError,
    delete_key_passphrase,
    key_passphrase,
    store_key_passphrase,
)
from assayer.platforms.ssh.factory import (
    BACKEND_NOTES,
    TransportSelectionError,
    asyncssh_available,
    make_transport,
    system_ssh_available,
)
from assayer.platforms.ssh.transport import SSHRunOptions, SSHTransport, payload_manifest

__all__ = [
    "BACKEND_NOTES",
    "AsyncSSHTransport",
    "CredentialError",
    "SSHRunOptions",
    "SSHTransport",
    "TransportSelectionError",
    "asyncssh_available",
    "delete_key_passphrase",
    "key_passphrase",
    "make_transport",
    "payload_manifest",
    "store_key_passphrase",
    "system_ssh_available",
]
