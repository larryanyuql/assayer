"""源码级守卫的共享工具：只扫**代码行**（注释与 docstring 不算硬编码）。

``tests/test_scheduler_registry.py``（调度器插件位）与 ``tests/test_plugin_slot.py``
（引擎插件位）回答的是同一个问题："核心层有没有按名字分支？"。两条守卫必须用同一条
口径，否则一处放宽、另一处收紧，读的人无从判断到底哪条成立。

为什么排除注释与 docstring：它们是在**解释历史与理由**（``cli/context.py``、
``platforms/registry.py`` 都写了"以前是 ``if spec.scheduler == "slurm"``"）。
把解释算成硬编码只会逼人删掉解释——那才是把缺陷藏起来。
"""

from __future__ import annotations

import ast
from pathlib import Path

#: 被测源码根（``assayer/src/assayer``）
SRC = Path(__file__).resolve().parent.parent / "src" / "assayer"


def docstring_lines(tree: ast.AST) -> set[int]:
    """模块/类/函数的 docstring 占用的行号（1-based）。"""
    lines: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        body = getattr(node, "body", [])
        if not body:
            continue
        first = body[0]
        if not isinstance(first, ast.Expr) or not isinstance(first.value, ast.Constant):
            continue
        if not isinstance(first.value.value, str):
            continue
        end = getattr(first, "end_lineno", None) or first.lineno
        lines.update(range(first.lineno, end + 1))
    return lines


def code_lines(path: Path) -> list[tuple[int, str]]:
    """该文件里**参与执行**的行：``(行号, 原文)``，已去掉注释行与 docstring。"""
    text = path.read_text(encoding="utf-8")
    skip = docstring_lines(ast.parse(text))
    result: list[tuple[int, str]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if line_no in skip:
            continue
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        result.append((line_no, line))
    return result


def sources(*packages: str) -> list[Path]:
    """若干个包目录下的全部 ``*.py``（按路径排序，报错时顺序稳定）。"""
    files: list[Path] = []
    for package in packages:
        files.extend(sorted((SRC / package).rglob("*.py")))
    return files
