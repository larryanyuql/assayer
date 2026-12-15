"""CLI 测试的文本断言工具。

为什么需要：Typer/rich 会在某些环境（例如带 ``FORCE_COLOR`` 的 CI runner）给输出加
ANSI 样式，而且会把 ``--shift`` 这类选项**拆成两段样式**（``-`` 与 ``-shift`` 各包一层转义），
于是 ``"--shift" in result.output`` 在本地绿、在 GitHub CI 红（2026-12-08 实测）。
断言前一律先去掉 ANSI 转义。
"""

from __future__ import annotations

import re

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def plain(text: str) -> str:
    """去掉 ANSI 转义序列（颜色/加粗），只留可见文本。"""
    return ANSI_RE.sub("", text)
