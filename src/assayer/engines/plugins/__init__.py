"""引擎插件位（设计文档 §10 的 ``engines/plugins/``）。

每个子包实现一套"引擎 + 它的输入格式 + 它的输出解析"，**只依赖**
``engines/base.py``、``engines/{kpoints,heartbeat,validators}`` 与 ``models/``。
新增引擎不该改 ``selector/`` ``planner/`` ``state/``（设计文档 §13）——这条承诺
在 P5-01 之前并不成立，补齐的接口见 ``engines/registry.py`` 的模块文档。
"""

from __future__ import annotations

from assayer.engines.plugins.qe.adapter import QEAdapter

__all__ = ["QEAdapter"]
