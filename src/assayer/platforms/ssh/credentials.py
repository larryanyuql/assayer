"""凭据读取：**绝不把口令写进 YAML**（设计文档 §8.2）。

密钥口令的取用顺序（高 → 低）：

1. **环境变量** ``ASSAYER_KEY_PASSPHRASE``——只建议临时/CI 用（进程环境可见）；
2. **系统凭据管理器**（Windows Credential Manager / macOS Keychain / Secret Service），
   通过 ``keyring`` 访问——这是设计文档指定的正式途径，密文由操作系统保护；
3. 都没有 ⇒ 报错并给出**可复制的下一步命令**（不要说"认证失败"就完事）。

为什么需要"密钥口令"这一层：本机的私钥是口令保护的，而受限沙箱环境里的子进程
拿不到 ssh-agent（命名管道被拒绝），所以在这种环境里要让 assayer 连集群，
只能让**进程自己**用口令解密一份密钥文件。这与"凭据不进 YAML"
并不矛盾：YAML 里只有 keyring 的**索引名**，口令本体在凭据管理器里。
"""

from __future__ import annotations

import os
from typing import Final

#: 服务名（keyring 里按 (service, username) 索引）
KEYRING_SERVICE: Final[str] = "assayer"
#: 环境变量名（临时/CI 用；优先级最高）
PASSPHRASE_ENV_VAR: Final[str] = "ASSAYER_KEY_PASSPHRASE"


class CredentialError(RuntimeError):
    """凭据缺失或后端不可用（消息里必须给出"怎么补"的下一步）。"""


def default_keyring_entry(platform_name: str) -> str:
    """平台名 → 默认 keyring 索引名（``my-cluster`` → ``my-cluster-key``）。"""
    return f"{platform_name}-key"


def store_key_passphrase(entry: str, passphrase: str) -> None:
    """把口令写进系统凭据管理器（幂等：同索引覆盖）。"""
    import keyring
    from keyring.errors import KeyringError

    try:
        keyring.set_password(KEYRING_SERVICE, entry, passphrase)
    except KeyringError as exc:  # pragma: no cover - 依赖具体后端
        raise CredentialError(
            f"写不进系统凭据管理器（索引 {entry}）：{exc}；"
            f"可改用环境变量 {PASSPHRASE_ENV_VAR} 临时提供口令"
        ) from exc


def delete_key_passphrase(entry: str) -> bool:
    """删除凭据；不存在返回 ``False``。"""
    import keyring
    from keyring.errors import KeyringError, PasswordDeleteError

    try:
        keyring.delete_password(KEYRING_SERVICE, entry)
        return True
    except PasswordDeleteError:
        return False
    except KeyringError as exc:  # pragma: no cover
        raise CredentialError(f"从系统凭据管理器删除 {entry} 失败：{exc}") from exc


def key_passphrase(
    entry: str | None,
    *,
    platform_name: str = "?",
    required: bool = False,
) -> str | None:
    """取密钥口令。``entry`` 为 ``None`` 时只查环境变量。

    ``required=True`` 且取不到时抛 :class:`CredentialError`，消息里带上
    **可直接执行**的补救命令（而不是让使用者去猜）。
    """
    from_env = os.environ.get(PASSPHRASE_ENV_VAR)
    if from_env:
        return from_env
    if entry:
        try:
            import keyring
            from keyring.errors import KeyringError

            value = keyring.get_password(KEYRING_SERVICE, entry)
            if value:
                return value
        except KeyringError as exc:  # pragma: no cover
            if required:
                # headless Linux / CI 上没有 Secret Service，keyring 会退化成 fail 后端：
                # 这时"存进凭据管理器"这条路本身走不通，必须指向环境变量通道（2026-12-05
                # 在测试机上演练时实测：只报"不可用"会让人以为密钥坏了）。
                raise CredentialError(
                    f"系统凭据管理器不可用（{exc}）；在没有凭据管理器的机器（headless Linux / CI）上"
                    f"改用环境变量 {PASSPHRASE_ENV_VAR} 临时提供口令"
                ) from exc
        except ImportError as exc:  # pragma: no cover
            if required:
                raise CredentialError(
                    "缺少 keyring 包，无法从系统凭据管理器取口令；"
                    "请安装 `keyring` 或用环境变量 " + PASSPHRASE_ENV_VAR
                ) from exc
    if required:
        raise CredentialError(
            f"平台 {platform_name} 的私钥需要口令，但凭据里没有。请任选其一：\n"
            f"  1) 存进系统凭据管理器（推荐）：\n"
            f"     assayer keyring set {entry or default_keyring_entry(platform_name)}\n"
            f"  2) 临时用环境变量：$env:{PASSPHRASE_ENV_VAR} = '<口令>'"
        )
    return None


def has_key_passphrase(entry: str | None) -> bool:
    """只判断"能不能拿到"，不把口令带出来（用于诊断输出）。"""
    return key_passphrase(entry) is not None
