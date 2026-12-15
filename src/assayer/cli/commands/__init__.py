"""``assayer`` 的子命令实现。

每个模块暴露一个 ``run_*(context, ...)`` 函数，返回退出码；
``cli/main.py`` 是唯一把它们暴露成 Typer 命令的地方（便于单测直接调用函数）。
"""

from __future__ import annotations

__all__: list[str] = []
