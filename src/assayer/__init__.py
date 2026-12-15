"""assayer —— 配方驱动的材料 DFT 编译与验收系统（验方）。

分层与依赖方向见设计文档 §2.1；``import-linter`` 契约写在 ``pyproject.toml``。

代码 docstring 里的「全局判据 N」（N=1…8）指项目约定里的八条全局施工判据
（设计文档有对应表述）。

本模块刻意保持极简：只暴露版本号。业务包之间不互相组装，唯一组合根是
:mod:`assayer.cli`（设计文档 §2.1 推论 1）。
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.2.1"
