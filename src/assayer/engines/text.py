"""引擎产物的文本解码：``str``/``bytes``/``None`` → ``str``。

**为什么单独一个模块**：VASP 主解析器、QE 主输出解析器、跨引擎心跳解析曾各带
一份逐字相同的 ``decode``（其中一份直接返回 ``content``、两份用 ``str(content)``，
对 ``str`` 输入等价），三份实现迟早分叉。解码口径属于"所有引擎产物共用"的一层，
放在 ``engines`` 顶层、零内部依赖，任何引擎子包都可以 import 而不用跨引擎依赖。

字节一律按 UTF-8 解码且**不抛**（``errors="replace"``）：引擎输出里出现非法字节
是常态（编码/终端截断），解析器不能因此崩；替换字符保留在原来的位置，后续
"缺证据/不可解析"的判定才能照常工作。``None`` 视为空文本（心跳文件可能不存在）。
"""

from __future__ import annotations


def decode(content: str | bytes | None) -> str:
    """``str``/``bytes``/``None`` → 文本（解码失败用替换字符，不抛）。"""
    if content is None:
        return ""
    if isinstance(content, bytes):
        return content.decode("utf-8", errors="replace")
    return str(content)


__all__ = ["decode"]
