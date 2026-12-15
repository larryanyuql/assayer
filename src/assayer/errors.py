"""共享的领域异常：依赖闭包相关的错误**只有这一处定义**。

这是一个**共享叶子模块**：不 import 任何 ``assayer`` 内部包，也不 import 第三方
依赖。``selector/`` 与 ``planner/`` 都可以依赖它，但两者之间仍然互不依赖——
依赖方向仍是设计文档 §2.1 规定的 ``selector`` / ``planner`` 各自只向下依赖
``models`` / ``registry`` / ``config``；新增的只是"两条分支共同指向一个零内部依赖
的叶子"，而不是让一方 import 另一方。

为什么必须唯一：``selector/closure.py``（选择期）与 ``planner/dag.py``（规划期）
都会检测同样的两类失败——配方依赖成环、前置配方不在注册表里。此前两个包各定义了
一份同名异常（同名同 docstring、不同类对象），于是
``except assayer.selector.DependencyCycleError`` 抓不到 planner 抛出的同类错误
（反之亦然），调用方（尤其 ``cli/`` 这个唯一组合根）必须同时 import 两个类并各写
一支 ``except``，很容易漏掉一侧。把定义收拢到这里后，两个包导出的是同一个类对象。
"""

from __future__ import annotations


class DependencyCycleError(ValueError):
    """配方依赖成环。消息里带上环路径，便于直接定位。"""


class MissingPrerequisiteError(ValueError):
    """``depends_on`` / ``requires_prerequisite`` 指向的配方不在注册表里。"""


__all__ = [
    "DependencyCycleError",
    "MissingPrerequisiteError",
]
