"""assayer analysis —— L5 派生分析。

输入是引擎解析出的结构化结果，输出是"能下结论的量"与图：能带/DOS/弹性/稳定性/
磁性/光学/声子/热学/输运/催化/表面/范德华，图统一走 :mod:`assayer.analysis.plots`。
中间数据结构一律来自 ``models``。

依赖方向：``analysis/`` 允许依赖 ``models/`` 与 ``state/``，
**不得**依赖 ``selector/`` ``planner/`` ``engines/`` ``platforms/`` ``cli/``
（设计文档 §2.1，由 import-linter 契约保证）。
"""

from __future__ import annotations

__all__: list[str] = []
