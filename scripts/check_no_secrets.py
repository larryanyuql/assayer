"""守卫：**绝不提交私钥与凭据**。

为什么需要它（2026-10-01 真踩了）：做 ssh 排查时我复制了一份私钥副本做对照实验，
放进 `assayer/.tmp-keytest/k` 并用 `git add -A` 提交了——`main` 的这个提交
**尚未推送**，属于"侥幸没出门"，但流程上完全不该发生。
POTCAR 有 `check_no_potcar.py` 守，私钥同样必须有。

判定口径（两条任一命中就拒绝）：

1. **文件名**像凭据：``id_rsa`` / ``id_dsa`` / ``id_ecdsa`` / ``id_ed25519`` /
   ``*.pem`` / ``*.ppk`` / ``*.key`` / ``credentials`` / ``secrets``；
2. **内容**是私钥：出现 PEM 私钥块首行（``BEGIN`` + 算法名 + ``PRIVATE KEY``，含
   OPENSSH/RSA/EC/DSA 各变体），或 ``PuTTY-User-Key-File``（PPK），
   或 ``aws_secret_access_key`` 这类凭据行。

允许的例外：公钥（``*.pub``）、``*.spec`` 之类的索引文件，以及**本文件自身**
（它必须写出这些模式才知道要拦什么）。所以本文件在检查时会被跳过——
判据是"文件名 == check_no_secrets.py"。

用法（pre-commit 会把待检查文件路径作为参数传进来）：

```powershell
python scripts/check_no_secrets.py <file> [<file> ...]
```
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

SUSPICIOUS_NAMES = re.compile(
    r"^(id_rsa|id_dsa|id_ecdsa|id_ed25519|identity|credentials|secrets)$"
    r"|\.(pem|ppk|key|p12|pfx|jks)$",
    re.IGNORECASE,
)
ALLOWED_NAMES = re.compile(r"\.pub$|\.spec$|\.md$|\.example$", re.IGNORECASE)

#: 私钥块首行（OpenSSH / RSA / EC / DSA / PGP）。
#:
#: ⚠️ 要求**行首**就是 ``-----BEGIN``：真实 PEM 文件一定是这个形状，而"代码里拼
#: 字符串"（``begin = "-----BEGIN ... PRIVATE KEY-----"``）不会命中。
#: 2026-10-01 这条守卫（正确地）拦下过一次真私钥，但随后把测试里那句**假**密钥
#: 字面量也拦了——加上行首锚点即可两全。
PRIVATE_KEY_BLOCK = re.compile(
    r"^-----BEGIN (?:OPENSSH|RSA|DSA|EC|PGP|PRIVATE) *PRIVATE KEY-----"
    r"|^PuTTY-User-Key-File",
    re.IGNORECASE | re.MULTILINE,
)
#: 常见凭据赋值（只报"明显是密钥值"的形式，避免把文档里的示例当违规）
CREDENTIAL_ASSIGNMENT = re.compile(
    r"(aws_secret_access_key|client_secret|api_key|private_token)\s*[:=]\s*['\"]?[A-Za-z0-9/+_-]{20,}",
    re.IGNORECASE,
)

MAX_SCAN_BYTES = 16_000


def looks_like_secret(path: Path) -> str | None:
    """返回拒绝原因；通过检查返回 ``None``。"""
    name = path.name
    if name == Path(__file__).name:
        # 守卫自身必须写出被拦的模式，否则它没法工作——跳过自己
        return None
    try:
        text = path.read_text(encoding="utf-8", errors="replace")[:MAX_SCAN_BYTES]
    except OSError:
        return None

    if PRIVATE_KEY_BLOCK.search(text):
        return f"{path} 的内容是私钥（出现了 PRIVATE KEY 块首行），不得入库"
    if CREDENTIAL_ASSIGNMENT.search(text):
        return f"{path} 的内容里有明文凭据赋值，不得入库"
    if SUSPICIOUS_NAMES.search(name) and not ALLOWED_NAMES.search(name):
        return f"文件名 {name!r} 像凭据（id_*/​*.pem/*.key/*.ppk）"
    return None


def main(argv: list[str]) -> int:
    problems: list[str] = []
    for argument in argv:
        path = Path(argument)
        if not path.is_file():
            continue
        reason = looks_like_secret(path)
        if reason:
            problems.append(reason)
    if problems:
        print("禁止提交私钥/凭据：", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        print(
            "私钥请放在 ~/.ssh 或 %USERPROFILE%\\.dsh\\ssh 下，用平台配置的 key_path 引用；"
            "需要样本请放公钥（*.pub）。",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
