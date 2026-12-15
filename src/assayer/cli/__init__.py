"""assayer CLI（唯一组合根，设计文档 §2.1 推论 1）。

只有 ``cli/`` 允许 import 全部内部包：它负责把注册表、选择器、规划器、
引擎、平台、状态机装配起来。业务包之间不互相组装。
"""

from __future__ import annotations

from assayer.cli.context import AppContext, build_context

__all__ = ["AppContext", "build_context"]
